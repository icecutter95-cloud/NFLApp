"""
Log a line-movement prediction for EVERY upcoming game, so closing line value
is captured automatically and completely.

Why every game, not just bets
-----------------------------
CLV is the fastest honest read on whether the movement model works -- it
resolves in weeks, where win rate needs a full season of coin flips. But it is
only trustworthy if it is measured on the complete slate. Logging only games we
liked would bias the sample toward whatever the model happened to feel strongly
about, which is exactly the kind of selection that has produced false positives
in this project before.

How it works
------------
- One row per game, written the FIRST time we see it inside the weekly window
  (UNIQUE(game_id) in the DB enforces this). That freezes the number that was
  actually available when the board posted.
- CLV itself is NOT stored. The clv_tracking view derives it by joining the
  frozen prediction to the current closing line, so it stays correct as the
  line firms up and needs no backfill job.

Only games kicking off within WEEKLY_WINDOW_DAYS are logged, matching the
"weekly opener" definition the model was trained and validated against -- the
lookahead lines posted months out are a different, much noisier animal.

That paragraph was aspirational until 2026-12-09, and both halves of it were
false in practice. THREE GUARDS now make it true; see the constants and the
GUARD comments in run_week() for the measurements behind each.

  1. The window is applied per GAME. It was applied per WEEK -- a week was
     visited because one game in it was close, and then every game in that
     week was frozen. Week N+1's Sunday and Monday games were therefore
     frozen 13-16 days out, which is BEFORE their weekly line exists.
  2. The line must be CURRENT, not merely non-null. fetch_latest_lines()
     returns the newest row at any age, so the offseason lookahead number
     sailed through the old has_line check.
  3. line_recorded_at is written, so the age of the number behind open_line
     is visible in the record. Nothing stored it before, which is why this
     went unnoticed for nine weeks.

CONSEQUENCE, STATED PLAINLY: weeks 7-13 of 2026 were frozen against lines 43
to 85 days old, and that cannot be repaired. The input line determines the
prediction, so re-running would produce different picks, and line_predictions
is never overwritten by design. Those 200 rows stand as logged. They carry
line_recorded_at IS NULL; anything written from here carries a value. Split on
that before pooling the two, and read nfl_record_by_movement.py, which shows
the movement result is 3-3 on the fresh weeks against 32-13 on the stale ones.

It also fed the model an out-of-distribution input, not just a bad grading
reference: run_week sets week_open_spread_home from the line on the board, and
movement_v2 trains on the real weekly opener.

Usage:
    python log_clv_predictions.py            # current season, auto week
    python log_clv_predictions.py 2026 1      # explicit
    python log_clv_predictions.py --dry-run   # show, write nothing
"""

import sys
import warnings
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from config import MODELS_DIR, CURRENT_SEASON

# Stamped on every row rather than left to the column default, which was
# 'movement_v1'. v1 rows were served with team metrics that held no 2026 data
# at all -- compute_metrics stopped at 2025 and the Update Metrics workflow had
# no schedule -- so weeks 4-6 of 2026 were predicted from end-of-2025 form.
# Fixed 2026-10-08; everything logged from here carries real current-season
# metrics and real injuries. See scripts/rebuild_predictions_v2.py for the
# point-in-time reconstruction of the affected weeks, and note that a row is
# never updated: a changed model gets a new version string.
MODEL_VERSION = "movement_v2"
from score_week import (supabase, fetch_all, fetch_current_schedule,
                        current_week_number, weeks_in_window, fetch_team_metrics,
                        fetch_latest_lines, fetch_weather,
                        fetch_injury_aggregates, build_feature_matrix,
                        assert_feature_parity)

WEEKLY_WINDOW_DAYS = 10
# DO NOT CHANGE THIS ALONE. It must equal WEEKLY_OPEN_WINDOW_DAYS in
# fetch_historical_lines.py (line 56), which is what BUILT the training
# feature: week_open_spread_home is "the first snapshot inside
# WEEKLY_OPEN_WINDOW_DAYS of kickoff" (line 255 there, and the comment above
# it already names the lookahead-line trap this logger fell into). Serving a
# price from outside that window is a train/serve mismatch whichever
# direction you move it -- including moving it EARLIER to catch the weekly
# line sooner, which was considered and rejected on 2026-12-09. The weekly
# line appears 8.2-13.2 days out, so widening this to 12 would serve
# movement_v2 openers it never saw in training. Note that training's opener
# is not "the instant the line posted" either: for a game whose line appears
# at 12.5 days it takes the first snapshot inside 10, i.e. 2.5 days later.
# Locking at 10 reproduces that construction exactly.
# log_cfb_predictions.py:553 has always done this correctly for CFB.
#
# Applied PER GAME since 2026-12-09. It used to be applied per WEEK --
# weeks_in_window() returns week numbers with any game inside the window, and
# run_week() then logged every game in those weeks. So week N+1's Sunday and
# Monday games were frozen 13-16 days out because its Thursday game was 9 days
# out. Measured across weeks 8-13 of 2026: picks froze a mean 13.4-13.7 days
# before kickoff.

# A line older than this is not a weekly opener and will not be frozen against.
# The feed's coverage of a game has a HOLE from 14 to 30 days before kickoff
# (measured 2026-12-09 over the 86 games kicking 10-20 to 12-01: 5,555
# snapshots at >60d, 1,796 at 30-60d covering half the games, ZERO at 14-30d,
# then 8,330 at 7-14d covering all of them). The weekly line first appears a
# median 11.9 days out, range 8.2 to 13.2. Because a game can sit inside
# WEEKLY_WINDOW_DAYS before its line posts, the per-game window alone is not
# enough -- without this guard fetch_latest_lines() hands back the newest row
# regardless of age, and the offseason lookahead passes as a valid line. That
# is how weeks 7-13 of 2026 came to be priced against numbers 43-85 days old,
# and it also fed the model an out-of-distribution week_open_spread_home:
# movement_v2 trains on the real weekly opener.
#
# HOW BIG THE ERROR WAS, AND WHY IT POISONED THE GATE. Measured 2026-12-09
# over the 320 movement_v2 pre-kickoff picks of weeks 5-15. 262 of them (82%)
# used a line older than this constant -- EVERY pick from week 7 on, while
# weeks 5-6 ran at a line age of 0.0 days. Comparing the lookahead number the
# pick used against the first line inside 14 days of kickoff:
#
#                 n   mean |drift|  median   max   net toward the pick
#     spreads   131       3.05       2.00    16.0        +0.31
#     totals    131       2.09       2.00     9.0        +1.34
#
# AND THEY WERE NOT LIVE MARKETS. All 272 games of 2026 carried a lookahead
# number, but taking every snapshot more than 30 days before kickoff, 244 of
# the 272 (90%) show exactly ONE distinct spread across an average of 74
# snapshots. Mean range 0.10 pts, and only 28 games moved at all. So this was
# a full-season price sheet sitting untouched for months, not a market with
# money in it -- which is precisely why it was off by a median 2 points once
# the real one opened. A pick frozen against it was frozen against a
# placeholder.
#
# THE MEDIAN LOOKAHEAD ERROR IS 2.00 POINTS AND MOVE_BAR IS 1.5. The typical
# correction from lookahead to weekly opener was LARGER than the whole
# threshold used to call a pick "confirmed by the market", and on 42% of those
# picks >= 1.5 points of favourable movement had already happened before the
# weekly market opened at all. So do not re-derive a movement gate from weeks
# 7-15: the movement in them is mostly this correction. The lookahead was
# already right only 10% of the time and off by 3+ points on 37%.
#
# The drift is near-unbiased on spreads (+0.31, noise both ways) but
# systematically favourable on totals (+1.34), so totals' apparent edge is
# partly the lookahead sitting soft in one direction rather than the model
# reading the market. nfl_record_by_movement.py carries the win-rate side:
# peak movement >= +1.5 goes 3-3 on the fresh weeks against 32-13 on stale.
MAX_LINE_AGE_DAYS = 7
# Totals need a much larger predicted move to qualify. They have only ONE
# working signal (movement) where spreads have two independent ones, and the
# next threshold up (1.5) inverted on the holdout -- 63.0% -> 47.4%.
TOTALS_MOVE_THRESHOLD = 1.25
# Spreads qualify on margin disagreement plus direction agreement. There is
# deliberately no movement-magnitude bar -- see the note in the loop below.
# Totals are unchanged: nothing in the spread analysis transfers to them, and
# they still ride on movement alone.
SPREAD_DISAGREE_MIN = 3.0     # shadow rule only, kept for comparison
# PRIMARY spread rule as of 2026-08-04: the residual model, which predicts
# home_margin + week_open_spread_home -- how wrong the opener is -- instead of
# predicting the game and subtracting. It beat the old approach at every
# threshold, clears break-even on a clustered interval, and sits +3.5 sd above
# its permutation null against the old rule's +2.7.
RESIDUAL_MIN = 1.5


def run_week(season: int, week: int, dry: bool) -> None:
    """Freeze predictions for one week's games. Idempotent: games already in
    line_predictions are skipped, so calling this for a week that is fully
    logged writes nothing."""

    model_path = MODELS_DIR / "movement_model.joblib"
    if not model_path.exists():
        print("No movement_model.joblib — run: python model_line_movement.py --save")
        return
    model = joblib.load(model_path)
    feat_order = joblib.load(MODELS_DIR / "movement_features.joblib")

    # Second, independent signal: the margin model's disagreement with the
    # opener. A bet only qualifies when BOTH agree, which held up in each
    # period separately (61.5% / 60.0%) where either alone was weaker.
    # Totals movement model. Tracked alongside spreads but held to a higher bar
    # (TOTALS_MOVE_THRESHOLD) and flagged lower-confidence in the UI: totals have
    # only ONE working signal where spreads have two, and the threshold above the
    # one we use inverted on the holdout.
    total_model = total_feats = None
    tm_path = MODELS_DIR / "total_movement_model.joblib"
    if tm_path.exists():
        total_model = joblib.load(tm_path)
        total_feats = joblib.load(MODELS_DIR / "total_movement_features.joblib")

    res_model = res_feats = None
    rp = MODELS_DIR / "nfl_residual_model.joblib"
    if rp.exists():
        res_model = joblib.load(rp)
        res_feats = joblib.load(MODELS_DIR / "nfl_residual_features.joblib")
    else:
        print("  WARNING: no nfl_residual_model.joblib — spreads cannot qualify")

    margin_model = margin_feats = None
    mm_path = MODELS_DIR / "margin_model.joblib"
    if mm_path.exists():
        margin_model = joblib.load(mm_path)
        margin_feats = joblib.load(MODELS_DIR / "margin_features.joblib")
    else:
        print("  WARNING: no margin_model.joblib — 'qualifies' cannot be computed")

    print(f"\n--- week {week} ---")
    games = fetch_current_schedule(season, week)
    if games.empty:
        print("  no regular-season games this week")
        return

    # GUARD 1: the window is per GAME, not per week. Same date arithmetic as
    # weeks_in_window() so the two agree. A week is visited because one of its
    # games is close; that is not a reason to freeze the rest of it.
    today = date.today()
    gd = pd.to_datetime(games["gameday"]).dt.date
    in_window = (gd >= today) & (gd <= today + timedelta(days=WEEKLY_WINDOW_DAYS))
    if not in_window.all():
        far = games[~in_window]
        print(f"  {len(far)} game(s) beyond {WEEKLY_WINDOW_DAYS}d, not yet "
              f"frozen: {', '.join(f'{r.away_team} @ {r.home_team}' for r in far.itertuples())[:120]}")
        games = games[in_window].reset_index(drop=True)
        if games.empty:
            print("  no games inside the window yet")
            return
    pairs = list(zip(games["home_team"], games["away_team"]))

    metrics = fetch_team_metrics(season, week)
    lines = fetch_latest_lines(pairs)

    # Never freeze a prediction on a line that does not exist. build_feature_matrix
    # substitutes spread 0 / total 45 for a missing line, and a row written from
    # that would sit in line_predictions -- which is never overwritten -- as a
    # real opener. Now that more than one week is visited per run, a week whose
    # board is not fully posted yet is a normal state, not a rare one.
    # GUARD 2: and the line must be CURRENT. A non-null line is not enough --
    # see MAX_LINE_AGE_DAYS. A game rejected here is simply logged on a later
    # run once its weekly line posts, which is a normal state, not an error.
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=MAX_LINE_AGE_DAYS)

    def line_age_days(rec):
        if not rec:
            return None
        t = pd.to_datetime(rec, utc=True, errors="coerce")
        return None if pd.isna(t) else (pd.Timestamp.now(tz="UTC") - t).days

    def usable(h, a):
        row = lines.get((h, a))
        if not row or row.get("spread_home") is None:
            return False
        t = pd.to_datetime(row.get("recorded_at"), utc=True, errors="coerce")
        return bool(pd.notna(t) and t >= cutoff)

    has_line = [usable(h, a) for h, a in pairs]
    if not all(has_line):
        missing = []
        for (h, a), ok in zip(pairs, has_line):
            if ok:
                continue
            row = lines.get((h, a)) or {}
            age = line_age_days(row.get("recorded_at"))
            why = ("no line" if row.get("spread_home") is None
                   else f"line {age}d old")
            missing.append(f"{a} @ {h} ({why})")
        print(f"  {len(missing)} game(s) without a current line, skipped: "
              f"{', '.join(missing[:4])}"
              + (" ..." if len(missing) > 4 else ""))
        games = games[has_line].reset_index(drop=True)
        pairs = list(zip(games["home_team"], games["away_team"]))
        if games.empty:
            print("  nothing on the board for this week yet")
            return
    weather = fetch_weather(pairs)
    injuries = fetch_injury_aggregates()
    feats = build_feature_matrix(games, metrics, lines, weather, injuries)

    # The movement model's extra input: the number currently on the board.
    # dk_spread already uses the standard convention (negative = home favored),
    # matching week_open_spread_home in training.
    feats["week_open_spread_home"] = feats["dk_spread"].astype(float)
    feats["week_open_total"] = feats["dk_total"].astype(float)

    assert_feature_parity(feats, feat_order, "movement")
    preds = model.predict(feats[feat_order].fillna(0))

    if margin_model is not None:
        assert_feature_parity(feats, margin_feats, "margin")
        pred_margin = margin_model.predict(feats[margin_feats].fillna(0))
        # >0 means the model rates home above what the opener implies.
        disagreement = pred_margin + feats["week_open_spread_home"].values
    else:
        disagreement = np.full(len(feats), np.nan)

    if res_model is not None:
        assert_feature_parity(feats, res_feats, "residual")
        residual = res_model.predict(feats[res_feats].fillna(0))
    else:
        residual = np.full(len(feats), np.nan)

    if total_model is not None:
        assert_feature_parity(feats, total_feats, "total_movement")
        tot_preds = total_model.predict(feats[total_feats].fillna(0))
    else:
        tot_preds = None

    # Which games already have a frozen prediction? Never overwrite: the whole
    # point is to hold the number from when the board first posted.
    # Version-aware: a v1 row for the same game must not stop v2 being frozen,
    # and the unique index is now (game_id, bet_type, model_version).
    existing = (supabase.table("line_predictions").select("game_id, bet_type")
                .eq("season", season).eq("week", week)
                .eq("model_version", MODEL_VERSION).execute())
    already = {(r["game_id"], r["bet_type"]) for r in (existing.data or [])}

    def make_row(gid, g, bet_type, opener, movement, side, disagree,
                 resid=None, line_rec=None):
        return {
            "game_id": gid,
            "bet_type": bet_type,
            "season": int(g["season"]),
            "week": int(g["week"]),
            "home_team": g["home_team"],
            "away_team": g["away_team"],
            "commence_time": g["game_time"],
            "open_line": opener,
            # Legacy spread-specific column, kept populated for spreads only.
            "open_spread_home": opener if bet_type == "spread" else None,
            "predicted_movement": round(movement, 3),
            "predicted_side": side,
            # 'home' and 'under' take the number as-is; 'away' and 'over' take
            # the mirrored side of the spread. Totals are quoted as one number,
            # so over/under both sit at the same line.
            "taken_line": (-opener if (bet_type == "spread" and side == "away") else opener),
            "margin_disagreement": disagree,
            "residual_pred": resid,
            # GUARD 3: which snapshot this was frozen against. NULL on every
            # row written before 2026-12-09 and non-null after, so it doubles
            # as the marker separating the two serving regimes. model_version
            # is deliberately NOT bumped -- the model binary is unchanged, and
            # conflating a serving change with a model change would break
            # every by-version comparison.
            "line_recorded_at": line_rec,
            "model_version": MODEL_VERSION,
        }

    # game_id must match line_open_close (The Odds API event id) so the view can
    # join; fall back to the team pair if a line row is missing.
    rows, skipped = [], 0
    for i, ((_, g), pred, dis) in enumerate(zip(feats.iterrows(), preds, disagreement)):
        line = lines.get((g["home_team"], g["away_team"]), {})
        gid = line.get("game_id") or f"{season}_{week}_{g['away_team']}_{g['home_team']}"

        if (gid, "spread") in already:
            skipped += 1
        else:
            opener = float(g["dk_spread"])
            rv = residual[i]
            # The residual model picks the side: positive means it expects the
            # home side to beat the opener. The movement model is still logged
            # (it powers the shadow rule and the direction indicator).
            side = ("home" if rv > 0 else "away") if not np.isnan(rv) else (
                   "home" if pred < 0 else "away")
            rows.append(make_row(gid, g, "spread", opener, float(pred), side,
                                 None if np.isnan(dis) else round(float(dis), 3),
                                 None if np.isnan(rv) else round(float(rv), 3),
                                 line_rec=line.get("recorded_at")))

        # Totals ride on movement alone -- the disagreement signal is worthless
        # there (49-51% at every threshold), so margin_disagreement stays null.
        if tot_preds is not None:
            if (gid, "total") in already:
                skipped += 1
            else:
                tp = float(tot_preds[i])
                rows.append(make_row(gid, g, "total", float(g["dk_total"]), tp,
                                     "over" if tp > 0 else "under", None,
                                     line_rec=line.get("recorded_at")))

    n_spread = sum(1 for r in rows if r["bet_type"] == "spread")
    n_total  = sum(1 for r in rows if r["bet_type"] == "total")
    print(f"  {len(games)} games | {skipped} already logged | "
          f"{len(rows)} new ({n_spread} spread, {n_total} total)")

    for r in rows:
        d = r["margin_disagreement"]
        if r["bet_type"] == "spread":
            # PRIMARY rule: the residual model's call on how wrong the opener
            # is. Read from the row rather than a loop variable -- an earlier
            # version referenced `rv` from the enclosing scope, which silently
            # printed the LAST game's residual against every row.
            rv = r.get("residual_pred")
            q = rv is not None and abs(rv) >= RESIDUAL_MIN
            extra = (f"resid {rv:+6.2f}  " if rv is not None
                     else f"disagree {0.0 if d is None else d:+6.2f}  ")
        else:
            q = abs(r["predicted_movement"]) >= TOTALS_MOVE_THRESHOLD
            extra = " " * 17
        print(f"    [{r['bet_type'][:3].upper()}] {r['away_team']:>3} @ {r['home_team']:<3}  "
              f"open {r['open_line']:+6.1f}  move {r['predicted_movement']:+6.2f}  {extra}"
              f"-> {r['predicted_side']:<5} at {r['taken_line']:+6.1f}"
              f"{'   *** QUALIFIES' if q else ''}")

    if dry:
        print("  --dry-run: nothing written")
        return
    if rows:
        # The conflict target must name the index that actually exists. On
        # 2026-10-08 line_predictions went from UNIQUE (game_id, bet_type) to
        # UNIQUE (game_id, bet_type, model_version) so a corrected prediction
        # could sit beside the one it corrects, and this call was left pointing
        # at the old one: every run from then until 2026-10-12 died with
        # "there is no unique or exclusion constraint matching the ON CONFLICT
        # specification" AFTER printing the picks it had computed, so the logs
        # looked like work being done. Week 7 was in the freeze window for four
        # days and never got frozen.
        #
        # ignore_duplicates makes this ON CONFLICT DO NOTHING. The `already`
        # check above is what normally keeps a frozen pick from being rewritten,
        # but that is a read-then-write and nothing stops a second run slipping
        # between the two. An upsert would silently overwrite the opener in that
        # window, which is the one thing this table must never do; DO NOTHING
        # makes the invariant a property of the write instead of a property of
        # the control flow.
        supabase.table("line_predictions").upsert(
            rows, on_conflict="game_id,bet_type,model_version",
            ignore_duplicates=True).execute()
        print(f"  wrote {len(rows)} predictions")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    season = int(args[0]) if args else CURRENT_SEASON

    # Every week with a game inside the window, not just the earliest unplayed
    # one. This was documented (WEEKLY_WINDOW_DAYS) but never implemented: the
    # logger took current_week_number(), which stays on week N until N's last
    # game -- Monday night -- has kicked off. So week N+1's opener, posted the
    # previous Tuesday, went unlogged for six days, and the model's timing
    # edge lives in that opener's first six hours. Week 2 of 2026 was missed
    # this way. An explicit week argument still runs just that week.
    if len(args) > 1:
        weeks = [int(args[1])]
    else:
        weeks = weeks_in_window(season, WEEKLY_WINDOW_DAYS)
        if not weeks:
            weeks = [current_week_number(season)]
    print(f"CLV logging: season={season} weeks={weeks} "
          f"(games within {WEEKLY_WINDOW_DAYS} days)")

    for week in weeks:
        run_week(season, week, dry)

    if dry:
        return

    # Show CLV so far for this season.
    df = pd.DataFrame(fetch_all("clv_tracking", season=season))
    if not df.empty and df["clv_points"].notna().any():
        c = df["clv_points"].dropna()
        d = df["direction_correct"].dropna()
        print(f"\n  CLV so far ({len(c)} closed games): mean {c.mean():+.2f} pts, "
              f"positive on {(c > 0).mean()*100:.0f}%"
              + (f", direction right {d.mean()*100:.0f}%" if len(d) else ""))
    else:
        print("\n  CLV pending — no closing lines yet for these games")


if __name__ == "__main__":
    main()
