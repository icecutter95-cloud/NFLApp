"""
Prove the NFL side is untouched. Run before and after any CFB work.

Why this exists
---------------
College football is being added alongside the NFL app, and the NFL half is the
part with a validated track record behind it. This session alone turned up a
playoff join that silently duplicated rows, a lookahead bias worth a fake +1.94
CLV, a decimal/American odds mismatch, and a team-pair collision that joined 32
predictions to zero books. Every one of those was found by checking rather than
assuming.

So CFB work is additive only -- new cfb_ tables, new scripts, no edits to NFL
tables, views, models or components -- and this script is the tripwire that
proves it, instead of asking anyone to take it on faith.

Usage:
    python check_nfl_invariants.py --save     # snapshot the current good state
    python check_nfl_invariants.py            # compare against the snapshot
"""

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from score_week import supabase

SNAPSHOT = Path(__file__).parent / "nfl_invariants.json"

# Row counts that must not move, and the views the UI depends on. A CFB change
# that alters any of these has reached into the NFL pipeline.
TABLES = [
    "line_predictions", "clv_tracking", "movement_history", "game_results",
    "line_history", "book_lines", "best_book_lines", "line_open_close",
    "preseason_predictions", "preseason_lines",
]

# line_history is append-only and refresh-odds writes a full 272-row NFL slate
# on a cron, so an exact-count check false-positives every few hours. What
# actually matters is that it only GROWS and never contains a non-NFL team --
# a CFB key like ALABAMA appearing there is the contamination we care about.
GROW_ONLY = {"line_history"}

# Counts that legitimately move in BOTH directions, so an exact match is not a
# meaningful invariant. best_book_lines became time-dependent on 2026-12-09
# when it was fixed to show only games that have not kicked off (it was
# serving in-play prices for finished games); it shrinks as a slate completes
# and grows as the next one posts. The view is still checked for being
# queryable -- a count of None or an ERROR string still fails below.
VOLATILE = {"best_book_lines"}

# --- provenance of the frozen line (added 2026-12-09) ------------------------
# These are ABSOLUTE assertions, not snapshot values: the new-regime pick count
# grows every week, so comparing it against a baseline would false-positive
# constantly. They guard the three fixes in log_clv_predictions.py, which exist
# because the logger spent weeks 7-15 freezing picks against offseason
# lookahead lines 43-85 days old while nothing in the record could show it.
GUARD_DATE = "2026-12-09"        # when the guards landed; earlier rows exempt
MAX_LINE_AGE_DAYS = 7            # must match log_clv_predictions.py
WEEKLY_WINDOW_DAYS = 10          # must match log_clv_predictions.py
# Guard 1 filters on the DATE of kickoff, not the timestamp, so a game on the
# tenth day can legitimately sit up to ~11 days out when measured in hours.
# Allowing a day of slack keeps this from firing on that granularity.
WINDOW_SLACK_DAYS = 1

NFL_TEAMS = {
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET",
    "GB", "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE",
    "NO", "NYG", "NYJ", "PHI", "PIT", "SF", "SEA", "TB", "TEN", "WAS",
}


def counts() -> dict:
    out = {}
    for t in TABLES:
        try:
            r = supabase.table(t).select("*", count="exact", head=True).execute()
            out[t] = r.count
        except Exception as exc:
            out[t] = f"ERROR: {str(exc)[:80]}"
    return out


def track_record() -> dict:
    """The published holdout figures. These are the numbers on the Model page."""
    rows = []
    for frm in range(0, 4000, 1000):
        r = supabase.table("movement_history").select(
            "bet_type, period, qualifies, result").range(frm, frm + 999).execute()
        if not r.data:
            break
        rows += r.data

    out = {}
    for bt in ("spread", "total"):
        for per in ("select", "holdout"):
            s = [x for x in rows if x["bet_type"] == bt and x["period"] == per and x["qualifies"]]
            w = sum(x["result"] == "win" for x in s)
            l = sum(x["result"] == "loss" for x in s)
            out[f"{bt}_{per}_qualifying"] = f"{w}-{l}"
    return out


def provenance_violations() -> list:
    """Assert every pick frozen since GUARD_DATE has a verified fresh line.

    A regression here means the logger has gone back to freezing picks against
    whatever the newest row happened to be, however old -- the exact failure
    that made weeks 7-15 of 2026 untestable.
    """
    bad = []
    try:
        r = (supabase.table("line_predictions")
             .select("game_id, bet_type, week, commence_time, predicted_at, "
                     "line_recorded_at")
             .gte("predicted_at", GUARD_DATE)
             .limit(2000).execute())
        rows = r.data or []
    except Exception as exc:
        return [f"  provenance check failed: {str(exc)[:70]}"]

    if not rows:
        return []

    missing = [x for x in rows if not x.get("line_recorded_at")]
    if missing:
        bad.append(f"  {len(missing)} pick(s) frozen since {GUARD_DATE} with "
                   f"NO line_recorded_at -- guard 3 regressed "
                   f"(e.g. wk{missing[0]['week']} {missing[0]['game_id']})")

    stale, early = [], []
    for x in rows:
        if not x.get("line_recorded_at"):
            continue
        lr = pd.to_datetime(x["line_recorded_at"], utc=True, errors="coerce")
        pa = pd.to_datetime(x["predicted_at"], utc=True, errors="coerce")
        ck = pd.to_datetime(x["commence_time"], utc=True, errors="coerce")
        if pd.isna(lr) or pd.isna(pa):
            continue
        if (pa - lr).total_seconds() / 86400 > MAX_LINE_AGE_DAYS:
            stale.append(x)
        if pd.notna(ck) and ((ck - pa).total_seconds() / 86400
                             > WEEKLY_WINDOW_DAYS + WINDOW_SLACK_DAYS):
            early.append(x)

    if stale:
        bad.append(f"  {len(stale)} pick(s) frozen against a line older than "
                   f"{MAX_LINE_AGE_DAYS}d -- guard 2 regressed "
                   f"(e.g. wk{stale[0]['week']} {stale[0]['game_id']})")
    if early:
        bad.append(f"  {len(early)} pick(s) frozen more than "
                   f"{WEEKLY_WINDOW_DAYS + WINDOW_SLACK_DAYS}d before kickoff "
                   f"-- guard 1 regressed "
                   f"(e.g. wk{early[0]['week']} {early[0]['game_id']})")
    return bad


def main():
    state = {"counts": counts(), "track_record": track_record()}

    if "--save" in sys.argv:
        SNAPSHOT.write_text(json.dumps(state, indent=2))
        print(f"saved baseline -> {SNAPSHOT.name}")
        for k, v in state["counts"].items():
            print(f"  {k:<26}{v}")
        for k, v in state["track_record"].items():
            print(f"  {k:<26}{v}")
        return

    if not SNAPSHOT.exists():
        print("No baseline. Run: python check_nfl_invariants.py --save")
        return

    old = json.loads(SNAPSHOT.read_text())
    drift = []
    for section in ("counts", "track_record"):
        for k, v in old[section].items():
            now = state[section].get(k)
            if now == v:
                continue
            if section == "counts" and k in VOLATILE:
                if isinstance(now, int):
                    print(f"  note: {k} {v} -> {now} (time-dependent, not "
                          f"an invariant)")
                    continue
                drift.append(f"  {section}.{k}: {v} -> {now} (NOT QUERYABLE)")
                continue
            if section == "counts" and k in GROW_ONLY:
                if isinstance(now, int) and isinstance(v, int) and now >= v:
                    print(f"  note: {k} grew {v} -> {now} (append-only, expected)")
                    continue
                drift.append(f"  {section}.{k}: {v} -> {now} (SHRANK)")
            else:
                drift.append(f"  {section}.{k}: {v} -> {now}")

    # The check that matters for the append-only table: nothing but NFL teams.
    for t in GROW_ONLY:
        try:
            rows = supabase.table(t).select("home_team").limit(5000).execute()
            foreign = sorted({r["home_team"] for r in (rows.data or [])
                              if r["home_team"] and r["home_team"] not in NFL_TEAMS})
            if foreign:
                drift.append(f"  {t} contains non-NFL teams: {foreign[:10]}")
        except Exception as exc:
            drift.append(f"  {t} team check failed: {str(exc)[:60]}")

    # Guards on the frozen line's provenance. Absolute, not snapshot-based.
    drift += provenance_violations()

    # A new key is fine (a table added); a changed value is not.
    if drift:
        print("NFL STATE CHANGED -- CFB work has reached into the NFL pipeline:")
        for d in drift:
            print(d)
        raise SystemExit(1)

    print(f"NFL side unchanged ({len(old['counts'])} tables, "
          f"{len(old['track_record'])} track-record figures verified)")
    for k, v in old["track_record"].items():
        print(f"  {k:<26}{v}")


if __name__ == "__main__":
    main()
