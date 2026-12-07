"""
Score upcoming college games and freeze a prediction per (game, bet_type).

Mirrors log_clv_predictions.py but writes to the cfb_ tables and, importantly,
flags NOTHING as qualifying. CFB spreads sit at p = 0.077 on label permutation
and CFB totals at p = 0.192, so neither has evidence behind a recommendation.
The models' opinions get shown; the user decides.

Week 1 feature construction
---------------------------
The season has not started, so there is no in-season form. Every rolling
feature is zero, exactly as the training data has it for a team's first game,
and `games_played` is zero so the model knows how much evidence backs that.
What carries the prediction is the preseason block, which is what the CFB
ablation showed matters most anyway:

    SP+ and FPI from the PRIOR season (2025)
    returning production, published preseason
    recruiting talent
    Elo, carried over from the end of last season

Two honest compromises:
  * 2026 talent composites are not published yet, so 2025 is used for both
    talent and talent_prev. The composite is a multi-year rolling average, so
    it moves slowly, but it is a substitution and worth knowing about.
  * rest_days defaults to 7 in week 1 because there is no previous game.

Every run also appends to cfb_prediction_log, which is append-only. This table
upserts on (game_id, bet_type) and re-stamps predicted_at, so it holds only the
CURRENT prediction and cannot evidence what was on screen before a kickoff --
see the migration cfb_prediction_log_append_only for why that matters and what
the log records instead.

BOWL AND PLAYOFF GAMES ARE EXTRAPOLATION -- accepted deliberately 2026-12-07
build_cfb_dataset.py fetches seasonType="regular" in three places and drops
anything else outright, so the models have never seen a postseason game. The
training set is 3,791 games over six seasons with only 59 rows past week 14,
and those are conference championships; six bowl seasons would be ~240 games.
neutral_site=1 is 3.1% of training and never once appears with
travel_miles=0, which is the exact combination a bowl game presents until
CFBD publishes its postseason schedule.

So every number this script produces for a bowl is an extrapolation to a game
type with zero training examples, and the out-of-sample rates measured in
two_rule_filter_check.py were all computed on regular-season games. None of
that validation carries over.

The call was to log them with a side anyway, because rule 1 and rule 2 are
the actual filter on what gets bet, and this script flags nothing as
qualifying in the first place (see above) -- a shown side is an opinion, not
a recommendation. Measured costs of the missing metadata, for the record:
zeroing all four venue features moves the margin a mean of 1.30 and a p95 of
3.07 points, though neutral_site alone is nearly inert at a 0.18-point max
swing over 3,675 real games, and travel_miles carries 1.2% of the margin
model's importance. Whether travel matters less on bowl-length rest is not
answerable from this data: the correlations run -0.00 to +0.09 with no trend.

First-round playoff games are the exception and need no caveat -- they are
hosted on campus by the higher seed, so they are true home games and
neutral_site=0 is correct. Quarterfinals onward are at neutral sites, and
those are the same games held back as conditional matchups in main().

Usage:
    python log_cfb_predictions.py
    python log_cfb_predictions.py --dry-run
"""

import hashlib
import os
import subprocess
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

from config import DATA_DIR, MODELS_DIR
from cfb_teams import cfbd_to_key
from score_week import supabase, fetch_all
from fetch_cfb_odds import ANCHOR

# Per-game fallback when ANCHOR does not price a game. See
# anchor_history() for the measured basis this accepts and why.
FALLBACK_BOOK = "fanduel"
from build_cfb_dataset import (FEATURE_COLS, PRESEASON_COLS, INSEASON_COLS,
                               haversine)

load_dotenv(DATA_DIR.parent / ".env")
API = "https://api.collegefootballdata.com"
HDRS = {"Authorization": f"Bearer {os.environ['CFBD_API_KEY']}"}
SEASON = 2026
PRIOR = SEASON - 1
# Same definition training uses (scripts/fetch_cfb_lines.py) and the NFL side
# uses: a snapshot inside this window is the actionable weekly opener rather
# than a lookahead number posted months out.
WEEKLY_OPEN_WINDOW_DAYS = 10

# Two snapshots of the same pairing more than this far apart are two different
# MEETINGS, not one game. Same number and same purpose as the lineage rule in
# the cfb_open_close view, which treats two game_ids as one game only when
# their kickoffs are within 4 days; the two must agree on what "a game" is.
MEETING_GAP_DAYS = 4


# Every CFBD endpoint below returns data that is fixed for the season: final
# prior-season SP+/FPI/talent/Elo, the venue list, and the schedule. This job
# runs every 3 hours, so it was refetching all seven of them ~56 times a day for
# values that never changed, and on 2026-08-11 that exhausted the monthly call
# quota and took the logger down entirely.
#
# TTL controls when a refresh is ATTEMPTED. It is not an expiry: if CFBD is
# unreachable or out of quota, a stale row is always served instead of raising.
# Month-old SP+ is identical to today's SP+, and a run that produces predictions
# beats a run that dies on a 429.
CACHE_TTL_DAYS = {
    "/ratings/sp": 365,        # final prior-season ratings, never change
    "/ratings/fpi": 365,
    "/ratings/elo": 365,
    "/talent": 365,
    "/venues": 365,
    "/player/returning": 30,   # preseason figure, occasionally revised
    "/games": 7,               # kick times and venues do shift
}
_cache_stats = {"hit": 0, "miss": 0, "stale": 0}


def _cache_key(path, params):
    return path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))


def _cache_read(key):
    try:
        r = (supabase.table("cfb_api_cache").select("payload, fetched_at")
             .eq("cache_key", key).limit(1).execute())
        return (r.data or [None])[0]
    except Exception:
        return None


def get(path, **params):
    key = _cache_key(path, params)
    row = _cache_read(key)
    fresh = False
    if row:
        age = (pd.Timestamp.now(tz="UTC")
               - pd.to_datetime(row["fetched_at"], utc=True)).days
        fresh = age <= CACHE_TTL_DAYS.get(path, 7)
    if row and fresh:
        _cache_stats["hit"] += 1
        return row["payload"]

    try:
        r = requests.get(f"{API}{path}", headers=HDRS, params=params, timeout=120)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        # Serve stale rather than fail. This is the path that keeps the job
        # alive through a quota outage.
        if row is not None:
            _cache_stats["stale"] += 1
            print(f"  CFBD {path} failed ({type(e).__name__}) — using cached copy")
            return row["payload"]
        raise

    _cache_stats["miss"] += 1
    try:
        supabase.table("cfb_api_cache").upsert(
            {"cache_key": key, "payload": payload,
             "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()},
            on_conflict="cache_key").execute()
    except Exception as e:
        print(f"  warning: could not cache {path} ({type(e).__name__})")
    return payload


def preseason_block() -> pd.DataFrame:
    """Team-level strength priors, all knowable before week 1."""
    rows = {}
    for r in get("/ratings/sp", year=PRIOR):
        k = cfbd_to_key(r.get("team"))
        if k:
            off, dfn = r.get("offense") or {}, r.get("defense") or {}
            rows.setdefault(k, {}).update({
                "sp_prev": r.get("rating"), "sp_off_prev": off.get("rating"),
                "sp_def_prev": dfn.get("rating")})
    for r in get("/ratings/fpi", year=PRIOR):
        k = cfbd_to_key(r.get("team"))
        if k:
            eff = r.get("efficiencies") or {}
            rows.setdefault(k, {}).update({
                "fpi_prev": r.get("fpi"), "fpi_off_prev": eff.get("offense"),
                "fpi_def_prev": eff.get("defense"),
                "fpi_st_prev": eff.get("specialTeams")})
    for r in get("/player/returning", year=SEASON):
        k = cfbd_to_key(r.get("team"))
        if k:
            rows.setdefault(k, {})["returning_ppa"] = r.get("percentPPA")
    # 2026 talent is unpublished; the prior year stands in for both columns.
    tal = get("/talent", year=PRIOR)
    for r in tal:
        k = cfbd_to_key(r.get("team"))
        if k:
            rows.setdefault(k, {}).update({"talent": r.get("talent"),
                                           "talent_prev": r.get("talent")})
    # Elo entering the season: each team's final rating from last year.
    elo = {}
    for w in range(16, 0, -1):
        try:
            for r in get("/ratings/elo", year=PRIOR, week=w):
                k = cfbd_to_key(r.get("team"))
                if k and k not in elo and r.get("elo") is not None:
                    elo[k] = float(r["elo"])
        except Exception:
            continue
        if len(elo) > 100:
            break
    for k, v in elo.items():
        rows.setdefault(k, {})["elo"] = v

    d = pd.DataFrame([{"team": t, **v} for t, v in rows.items()])
    for c in PRESEASON_COLS + INSEASON_COLS:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
            d[c] = d[c].fillna(d[c].median())
        else:
            d[c] = 0.0
    return d


def anchor_history():
    """cfb_line_history on ONE book per game: ANCHOR where it prices the game,
    FALLBACK_BOOK where it does not.

    THE INVARIANT: for any game the anchor prices at all, the rows returned are
    exactly the anchor's and nothing else. The fallback can only ever ADD games
    that had no prediction, never restate one that did. Verified 2026-12-07 by
    diffing every stored prediction across the change: zero rows moved.

    Why a fallback exists. The anchor is DraftKings and must stay a single book
    per game -- all four books in a pull share an identical recorded_at, so an
    unfiltered "latest line" sort picks one at random, and the gate's horizons
    were all measured on DK. But DraftKings priced only 13 of 48 bowl and
    playoff games on 2026-12-07 against BetOnline's 48 and FanDuel's 40, so 35
    games had real lines on the board and could not be predicted at all.

    Why FanDuel and not BetOnline, which covers more: FanDuel and DraftKings
    are the two largest public books, so their numbers answer to the same kind
    of flow. That is a judgement, not a measurement.

    What it costs, measured. Over 4,474 spreads paired at the same pull instant,
    FanDuel sits a median of 0.00 and a mean of 0.33 points from DraftKings --
    but 17.9% of the time a full point or more, and once six. That basis is
    LARGER than the Action Network one log_gate_readings.py explicitly refuses
    to use for the gate, for exactly this reason: a point of source
    disagreement can push a market across the 1.5-point bar on its own.

    What saves it is that movement is measured WITHIN one book. open_line and
    the live line for a fallback game both come from FanDuel, so the basis
    cancels in move_toward_us, which is what rule 1 reads. It does NOT cancel
    in the absolute line level fed to the model, nor in CLV compared across
    games -- so line_book is stored on every row and a record that mixes the
    two bases must say so.
    """
    dk = pd.DataFrame(fetch_all("cfb_line_history", book=ANCHOR))
    priced = set(dk["game_id"]) if not dk.empty else set()
    fb = pd.DataFrame(fetch_all("cfb_line_history", book=FALLBACK_BOOK))
    if not fb.empty:
        fb = fb[~fb["game_id"].isin(priced)]
    if fb.empty:
        return dk
    n = fb["game_id"].nunique()
    print(f"  {FALLBACK_BOOK} fallback: {n} game(s) the anchor does not price")
    return pd.concat([dk, fb], ignore_index=True)


def _schedule_rows() -> list:
    """CFBD games for the season, BOTH season types.

    seasonType="regular" alone returned nothing for bowl and playoff games, so
    every one of them fell through the "no CFBD schedule row" guard in main()
    and had neutral_site, conference_game, travel_miles, elev_change and
    is_dome filled with 0. That told the margin model the bracket's nominal
    home team was playing a true home game, at sea level, having travelled
    nowhere. EVERY bowl game is neutral-site, so the error ran one way -- in
    favour of the designated home side -- across the entire slate, and a
    home-field edge is worth more than the 1.5-point bar rule 1 is measured
    on. Found 2026-12-07.

    CFBD files conference championships under "regular" (see the rematch
    collapse in main()) and bowls and the playoff under "postseason", so both
    calls are needed. On 2026-12-02 postseason returned zero games; by
    2026-12-07 it carried the full bowl slate.

    A postseason failure is tolerated rather than fatal. This call is new, it
    runs on a 3-hourly cron, and a regular-season board that worked yesterday
    must not start failing because an endpoint never called before is down.
    429 still propagates, so main()'s quota handling is unchanged.
    """
    rows = list(get("/games", year=SEASON, seasonType="regular"))
    try:
        post = list(get("/games", year=SEASON, seasonType="postseason"))
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 429:
            raise
        print(f"  CFBD postseason schedule unavailable ({e}) -- bowl games "
              f"will have no venue features this run")
        return rows
    except Exception as e:
        print(f"  CFBD postseason schedule unavailable ({e}) -- bowl games "
              f"will have no venue features this run")
        return rows
    print(f"  CFBD schedule: {len(rows)} regular + {len(post)} postseason")
    rows.extend(post)
    return rows


def venue_block() -> tuple:
    v = pd.DataFrame([{"venue_id": x.get("id"), "lat": x.get("latitude"),
                       "lon": x.get("longitude"), "elevation": x.get("elevation"),
                       "is_dome": int(bool(x.get("dome")))} for x in get("/venues")])
    for c in ("lat", "lon", "elevation"):
        v[c] = pd.to_numeric(v[c], errors="coerce")
    g = pd.DataFrame([{"home_raw": x.get("homeTeam"), "away_raw": x.get("awayTeam"),
                       "venue_id": x.get("venueId"),
                       "neutral_site": int(bool(x.get("neutralSite"))),
                       "conference_game": int(bool(x.get("conferenceGame"))),
                       "week": x.get("week"),
                       # Needed to tell a championship rematch from the
                       # regular-season meeting; see the collapse in main().
                       "start_date": x.get("startDate")}
                      for x in _schedule_rows()])
    g["home_team"] = g.home_raw.map(cfbd_to_key)
    g["away_team"] = g.away_raw.map(cfbd_to_key)
    return g.dropna(subset=["home_team", "away_team"]), v


def model_hash() -> str:
    """Digest of the model files actually loaded, so a retrain is visible.

    A prediction is only reproducible against the weights that produced it.
    cfb_predictions cannot show that those weights changed; a hash in the
    append-only log can.
    """
    h = hashlib.sha256()
    for name in sorted(("cfb_movement", "cfb_margin", "cfb_total_residual")):
        f = MODELS_DIR / f"{name}_model.joblib"
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def code_version() -> str:
    """Short git sha, or 'dirty' when the tree has uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10,
                             cwd=str(DATA_DIR.parent)).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "scripts"],
                               capture_output=True, text=True, timeout=10,
                               cwd=str(DATA_DIR.parent)).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


# Fields that make one logged observation different from another. A run that
# changes none of them writes nothing: the 3-hourly cron would otherwise append
# ~1,600 identical rows a day and bury the changes that matter.
LOG_KEYS = ("open_line", "predicted_movement", "projected_value",
            "margin_disagreement", "predicted_side", "line_now")


def _num(v):
    """Plain Python float, or None. numpy scalars are not JSON serialisable."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def write_prediction_log(rows, model_h, code_v):
    """Append what the model said, plus the live line and splits beside it.

    Returns the number of rows written. Never updates or deletes -- the point of
    the table is that history here cannot be restated.
    """
    if not rows:
        return 0
    now = pd.Timestamp.now(tz="UTC")

    # The live line, and the most recent splits capture, per game.
    # ANCHOR ONLY. cfb_line_history holds one row per book since
    # 2026-11-20, and all four books in a pull share an identical
    # recorded_at (Postgres now() is transaction time), so an unfiltered
    # sort_values("recorded_at") + .iloc[-1] below would take an
    # arbitrary book as "the live line".
    hist = anchor_history()
    live = {}
    if not hist.empty:
        hist = hist.sort_values("recorded_at")
        # The odds refresh does not stop at kickoff, so the newest snapshot for a
        # played game is a LIVE number -- TULSA opened +13.5 and the last row
        # says -13.5, recorded 90 minutes into the game. Take the last snapshot
        # before kickoff, the same rule cfb_open_close uses for its close.
        kick = pd.to_datetime(hist["commence_time"], utc=True, errors="coerce")
        rec_at = pd.to_datetime(hist["recorded_at"], utc=True, errors="coerce")
        hist = hist.assign(_pre=(rec_at < kick) | kick.isna())
        for gid, g in hist.groupby("game_id"):
            pre = g[g._pre]
            last = (pre if len(pre) else g).iloc[-1]
            # spread_home is signed relative to whichever side the feed called
            # home in THAT snapshot, and neutral-site games flip mid-week. Store
            # the orientation so it can be matched to the prediction's.
            live[gid] = (last.get("spread_home"), last.get("total"),
                         last.get("recorded_at"), last.get("home_team"))
    splits = {}
    sp = pd.DataFrame(fetch_all("cfb_public_splits"))
    if not sp.empty:
        sp = sp.sort_values("captured_at")
        for (gid, bt), g in sp.groupby(["game_id", "bet_type"]):
            splits[(gid, bt)] = g.iloc[-1]

    # The latest logged row per game, to log changes only.
    prev = {}
    for r in fetch_all("cfb_prediction_log"):
        k = (r["game_id"], r["bet_type"])
        if k not in prev or r["logged_at"] > prev[k]["logged_at"]:
            prev[k] = r

    out = []
    for r in rows:
        gid, bt = r["game_id"], r["bet_type"]
        sh, tot, at, live_home = live.get(gid, (None, None, None, None))
        if sh is not None and live_home and live_home != r["home_team"]:
            sh = -float(sh)          # feed flipped home/away since the opener
        line_now = sh if bt == "spread" else tot
        s = splits.get((gid, bt))
        kick = pd.to_datetime(r["commence_time"], utc=True, errors="coerce")
        rec = {
            "game_id": gid, "bet_type": bt,
            "season": None if r["season"] is None else int(r["season"]),
            "week": None if r["week"] is None else int(r["week"]),
            "home_team": r["home_team"],
            "away_team": r["away_team"], "commence_time": r["commence_time"],
            "hours_to_kickoff": (None if pd.isna(kick) else
                                 round((kick - now).total_seconds() / 3600, 2)),
            "line_book": r.get("line_book"),
            "open_line": _num(r["open_line"]),
            "predicted_movement": _num(r["predicted_movement"]),
            "projected_value": _num(r["projected_value"]),
            "margin_disagreement": _num(r["margin_disagreement"]),
            "predicted_side": r["predicted_side"],
            "taken_line": _num(r["taken_line"]),
            "line_now": _num(line_now),
            "line_now_at": at,
            "splits_captured_at": None if s is None else s["captured_at"],
            "home_bets_pct": None if s is None else _num(s["home_bets_pct"]),
            "away_bets_pct": None if s is None else _num(s["away_bets_pct"]),
            "home_money_pct": None if s is None else _num(s["home_money_pct"]),
            "away_money_pct": None if s is None else _num(s["away_money_pct"]),
            "model_hash": model_h, "code_version": code_v,
        }
        p = prev.get((gid, bt))
        if p is not None:
            same = all((p.get(k) is None and rec[k] is None) or
                       (p.get(k) is not None and rec[k] is not None and
                        abs(float(p[k]) - float(rec[k])) < 1e-6)
                       if k != "predicted_side" else p.get(k) == rec[k]
                       for k in LOG_KEYS)
            if same and p.get("model_hash") == model_h:
                continue
            rec["note"] = "changed"
        elif (rec["hours_to_kickoff"] or 0) < 0:
            # An entry created after the game started proves only that the
            # prediction is reproducible, NOT that it was on screen in time.
            # Say so in the row rather than letting it read as a live pick.
            rec["note"] = "backfill after kickoff"
        else:
            rec["note"] = "first observation"
        out.append(rec)

    for i in range(0, len(out), 500):
        supabase.table("cfb_prediction_log").insert(out[i:i + 500]).execute()
    return len(out)


def main():
    dry = "--dry-run" in sys.argv

    # ANCHOR ONLY -- see the note on hist above. The .first() after
    # sort_values("recorded_at") further down picks the opener, and with
    # four books tied on recorded_at it would pick one at random,
    # silently restating every graded college number.
    lines = anchor_history()
    if lines.empty:
        print("No rows in cfb_line_history — run fetch_cfb_odds.py first")
        return
    lines["ct"] = pd.to_datetime(lines["commence_time"], utc=True)

    # The opener is the first snapshot INSIDE THE WEEKLY WINDOW, not the first
    # one ever recorded.
    #
    # fetch_cfb_lines.py has built the training set this way from the start --
    # WEEKLY_OPEN_WINDOW_DAYS = 10, "snapshots inside this window represent the
    # actionable weekly opener, not a lookahead number posted months out" --
    # and this script ignored the rule, taking .first() over all of history.
    # Another train/serve mismatch, the same shape as the zeroed form features.
    #
    # The cost was not theoretical. 111 of 469 games had their "opener" set
    # more than 10 days out; TEXAS_AM @ ALABAMA stored -2.5 from September 1
    # against a real weekly open of -15.5 on October 15, a 13-point error, and
    # its first three snapshots that day were -2.5, -3.5, -10.0 -- a futures
    # number being discovered in real time. Median error across the 84 affected
    # games with a weekly line is 0.75 points, but 13 are off by 3+ and 5 by 7+.
    #
    # Falls back to the earliest snapshot when nothing lands inside the window,
    # which is the honest answer for a game whose board posted late.
    lines["lead_days"] = (lines["ct"] - pd.to_datetime(
        lines["recorded_at"], utc=True)).dt.total_seconds() / 86400
    # A pairing can meet TWICE in one season -- the regular-season game and
    # then a conference championship rematch -- and grouping on the pairing
    # alone folds both into one row. .first() then returns the EARLIER
    # meeting, whose kickoff has passed, and the "never re-predict a finished
    # game" filter below drops it, so the upcoming title game is never
    # predicted and is silently counted as finished.
    #
    # Found 2026-12-02: NORTH_TEXAS @ UTSA had 19 anchor snapshots spanning
    # both meetings and collapsed to the 11-15 game, so the 12-06 American
    # championship game had no prediction row at all.
    #
    # Split on a gap in kickoff time, using the same 4-day rule cfb_open_close
    # uses to decide whether two game_ids are the same game. A pairing that
    # meets once is one meeting and is unaffected. A single game whose kickoff
    # is rescheduled by more than 4 days splits in two, but both halves carry
    # one game_id and the drop_duplicates("game_id") below collapses them
    # again, keeping the orientation the feed used most.
    lines = lines.sort_values(["home_team", "away_team", "ct"])
    new_meeting = (lines.groupby(["home_team", "away_team"])["ct"].diff()
                   > pd.Timedelta(days=MEETING_GAP_DAYS))
    lines["meeting"] = (new_meeting.groupby([lines["home_team"], lines["away_team"]])
                        .cumsum().astype(int))

    KEY = ["home_team", "away_team", "meeting"]
    lines = lines.sort_values("recorded_at")
    weekly = lines[lines["lead_days"] <= WEEKLY_OPEN_WINDOW_DAYS]
    games = weekly.groupby(KEY, as_index=False).first()
    # The book the opener was read from, carried through to the stored row so a
    # record spanning both bases can be split apart later. anchor_history()
    # guarantees one book per game, so .first() cannot straddle two.
    games["line_book"] = games["book"]
    skipped_early = (lines.groupby(KEY).ngroups - games.groupby(KEY).ngroups)
    if skipped_early:
        # A game whose board has not posted inside the window has no actionable
        # opener, only a futures number. Predicting against it is the exact bug
        # being fixed, so the game waits -- it joins the board when its week
        # arrives, and nothing is lost because the rows are rewritten until
        # kickoff anyway.
        print(f"  {skipped_early} game(s) not yet inside the "
              f"{WEEKLY_OPEN_WINDOW_DAYS}-day window — no actionable opener, "
              f"skipped until their board posts")

    # One row per GAME, not per orientation. A neutral-site game can arrive with
    # its home and away sides swapped partway through -- OKLAHOMA @ TEXAS did
    # exactly that, 33 snapshots one way then one the other -- which makes two
    # groups above sharing a single game_id, and cfb_predictions is keyed on
    # (game_id, bet_type). The upsert then fails outright with "ON CONFLICT DO
    # UPDATE command cannot affect row a second time". Keep the orientation the
    # feed used most, which is the same rule cfb_open_close applies.
    counts = (lines.groupby(["game_id", "home_team", "away_team"])
              .size().rename("n").reset_index())
    games = games.merge(counts, on=["game_id", "home_team", "away_team"], how="left")
    before = len(games)
    games = (games.sort_values("n", ascending=False)
             .drop_duplicates("game_id", keep="first")
             .drop(columns="n").reset_index(drop=True))
    if before != len(games):
        print(f"  collapsed {before - len(games)} flipped-orientation duplicate(s)")
    # Never re-predict a game that has already kicked off.
    #
    # cfb_predictions upserts on (game_id, bet_type), so every 3-hourly run
    # rewrote every finished game with TODAY's inputs. After in-season form was
    # wired in on 2026-10-20 that became outright look-ahead: a week-3 game was
    # being predicted from form that includes its own result and everything
    # since. Measured before this guard: 381 finished games re-stamped after
    # kickoff and 158 of them changed side, which makes any record graded from
    # this table meaningless -- it is the model marking its own homework.
    #
    # The pre-kickoff predictions survive in cfb_prediction_log, which is what
    # that table was built for.
    now_ts = pd.Timestamp.now(tz="UTC")
    before_kick = len(games)
    games = games[games["ct"] > now_ts].reset_index(drop=True)
    if before_kick != len(games):
        print(f"  {before_kick - len(games)} finished game(s) left alone "
              f"(frozen predictions are not rewritten)")
    if games.empty:
        print("  no upcoming games on the board")
        return

    # CONDITIONAL MATCHUPS -- the playoff is priced before its participants
    # are known, and a prediction on a game that cannot be played is worse
    # than no prediction at all.
    #
    # Books list BOTH possible opponents for a bracket slot. On 2026-12-07
    # MIAMI_FL @ UTAH and TEXAS_TECH @ UTAH were both priced for 12-31, one
    # for each side of TEXAS_TECH @ MIAMI_FL on 12-19; likewise BYU/INDIANA @
    # GEORGIA, IOWA/TENNESSEE @ NOTRE_DAME and BOISE_ST/TEXAS @ WAKE_FOREST.
    # Exactly one of each pair will be played. Nothing downstream knows a game
    # can be cancelled by another game's result, so the dead one shows on the
    # board as a live pick and then sits ungraded forever -- ESPN never returns
    # a result for a game that did not happen.
    #
    # No team plays twice inside MEETING_GAP_DAYS, so a team appearing in two
    # upcoming games that close together is proof the slate is conditional.
    # Drop EVERY game in the cluster, not just one: which survives is exactly
    # what is not yet known.
    #
    # Self-healing and fail-safe. Once the first round is played the book drops
    # the dead matchup and the survivor predicts on the next run. If a book
    # leaves both listed, this keeps waiting -- erring toward no pick, which is
    # the safe direction.
    appearances = pd.concat([
        games[["game_id", "ct"]].assign(team=games["home_team"]),
        games[["game_id", "ct"]].assign(team=games["away_team"])])
    conditional = set()
    for team, grp in appearances.groupby("team"):
        if len(grp) < 2:
            continue
        g = grp.sort_values("ct").reset_index(drop=True)
        for i in range(len(g) - 1):
            if g["ct"][i + 1] - g["ct"][i] <= pd.Timedelta(days=MEETING_GAP_DAYS):
                conditional.update([g["game_id"][i], g["game_id"][i + 1]])
    if conditional:
        held = games[games["game_id"].isin(conditional)]
        print(f"  {len(held)} conditional matchup(s) held back -- participants "
              f"not decided yet:")
        for _, g in held.sort_values("ct").iterrows():
            print(f"    {g['away_team']} @ {g['home_team']} ({g['ct']:%m-%d})")
        games = games[~games["game_id"].isin(conditional)].reset_index(drop=True)
        if games.empty:
            print("  every upcoming game is conditional; nothing to predict")
            return
    print(f"CFB: {len(games)} upcoming games with a line")

    # A quota outage with nothing cached is an external condition, not a code
    # fault, and it self-heals when the allowance resets. Exit cleanly so the
    # 3-hourly cron does not raise an alert every run for days on end -- but say
    # so loudly, because the visible symptom is that predictions stop updating
    # while the odds keep flowing.
    try:
        pre = preseason_block()
        sched, ven = venue_block()
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 429:
            print("\n  !! CFBD monthly call quota exhausted and nothing cached.")
            print("     Odds and line history are unaffected; CFB predictions")
            print("     will not refresh until the allowance resets.")
            print("     Existing logged predictions are frozen and still valid.\n")
            return
        raise
    games = games.merge(sched.drop(columns=["home_raw", "away_raw"]),
                        on=["home_team", "away_team"], how="left")

    # A conference championship REMATCH shares (home_team, away_team) with the
    # regular-season meeting, and CFBD files it under seasonType=regular, so
    # the merge above fans one board game into TWO rows. The merge key has no
    # date in it and nothing else separates them -- same teams, same venue.
    #
    # Found 2026-11-29, when log-cfb failed four scheduled runs in a row on
    # "ON CONFLICT DO UPDATE command cannot affect row a second time":
    # cfb_predictions is keyed (game_id, bet_type) and both rows carry the one
    # board game_id. Mountain West title week put three pairs on the schedule
    # at once -- SAN_DIEGO_ST @ BOISE_ST (wk 12 completed 22-20, wk 14 on
    # 12-05), BOISE_ST @ COLORADO_ST and OREGON_ST @ FRESNO_ST.
    #
    # The crash was the loud half. `week`, neutral_site and conference_game
    # are read off this row and stored on the prediction, so whichever row the
    # merge happened to return first could have attached the wrong week and
    # the wrong conference flag to a prediction on any run that did NOT crash.
    #
    # The board row knows its own kickoff, so keep the schedule row whose
    # start_date is nearest it: the title game for the title game, the
    # regular-season game for the regular-season game. A game with no schedule
    # match has start_date NaT, sorts last, and survives as the only row for
    # its game_id, so the left-join semantics are unchanged.
    sd = pd.to_datetime(games["start_date"], utc=True, errors="coerce")
    games["_sched_gap"] = (sd - games["ct"]).abs()
    before = len(games)
    games = (games.sort_values("_sched_gap", na_position="last")
             .drop_duplicates("game_id", keep="first")
             .sort_index().reset_index(drop=True))
    if before != len(games):
        print(f"  collapsed {before - len(games)} schedule rematch "
              f"duplicate(s) (kept the row nearest each board kickoff)")

    # "Nearest" is only an answer if something is actually near. CFBD had not
    # published either the SEC or the American championship game on
    # 2026-12-02 -- seasonType=postseason returned zero games and the only
    # UTSA/NORTH_TEXAS row was their 11-15 regular-season meeting -- so
    # nearest-kickoff reached 21 days back and dressed the 12-06 title game in
    # week 11, that night's venue and conference_game=1.
    #
    # Wrong metadata that looks right is worse than none: week is stored on
    # the prediction, and neutral_site, conference_game and the venue-derived
    # travel/altitude features are read by the margin model. Past the same
    # 4-day rule that separates two meetings, treat it as no schedule row --
    # empty, and said out loud, rather than quietly borrowed from another game.
    sched_cols = ["week", "venue_id", "neutral_site", "conference_game"]
    stale = (games["_sched_gap"].isna()
             | (games["_sched_gap"] > pd.Timedelta(days=MEETING_GAP_DAYS)))
    if stale.any():
        for _, g in games[stale].iterrows():
            print(f"  no CFBD schedule row for {g['away_team']} @ "
                  f"{g['home_team']} ({g['ct']:%m-%d}) -- week and venue "
                  f"features left empty")
        games.loc[stale, sched_cols] = np.nan
    games = games.drop(columns=["_sched_gap", "start_date"])

    games = games.merge(ven, on="venue_id", how="left")

    # Travel and altitude, from each team's usual home venue.
    homes = sched.dropna(subset=["venue_id"]).groupby("home_team")["venue_id"].agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan)
    base = ven.set_index("venue_id")[["lat", "lon", "elevation"]]
    a_lat = games.away_team.map(homes).map(base["lat"])
    a_lon = games.away_team.map(homes).map(base["lon"])
    games["travel_miles"] = [haversine(la, lo, gl, gn) for la, lo, gl, gn
                             in zip(a_lat, a_lon, games["lat"], games["lon"])]
    games["elev_change"] = games["elevation"] - games.away_team.map(homes).map(base["elevation"])
    for c in ("travel_miles", "elev_change"):
        games[c] = pd.to_numeric(games[c], errors="coerce").fillna(0.0)
    for c in ("is_dome", "neutral_site", "conference_game"):
        games[c] = pd.to_numeric(games[c], errors="coerce").fillna(0).astype(int)

    # Feature matrix. Rolling form is zero in week 1, matching how the training
    # data represents a team's first game.
    X = pd.DataFrame(index=games.index)
    for side in ("home", "away"):
        p = pre.rename(columns={"team": f"{side}_team"})
        games = games.merge(p, on=f"{side}_team", how="left", suffixes=("", f"_{side}"))
    for c in PRESEASON_COLS + INSEASON_COLS:
        h = games[c] if c in games else 0.0
        a = games[f"{c}_away"] if f"{c}_away" in games else 0.0
        X[f"diff_{c}"] = pd.to_numeric(h, errors="coerce").fillna(0) - \
                         pd.to_numeric(a, errors="coerce").fillna(0)
    # In-season form, from cfb_team_form (scripts/fetch_cfb_form.py).
    #
    # These were hardcoded to 0.0 from 2026-08-06 to 2026-10-20 on the belief
    # that zero is neutral for a difference feature. It is not. Measured on the
    # training frame, rows where all 27 form columns are zero carry a totals
    # residual of -3.26 and go under 60.7% of the time, against +0.20 and 50.8%
    # for rows with real form -- because in training, all-zero form IS a week-1
    # game, and week-1 college games go under by 2.93 points on average. Served
    # that input the totals model predicted -1.91 at a 38 total and -3.70 at
    # 65, which is the right answer to the wrong question. Spreads were equally
    # uninformed; being differences, they were just less obviously wrong.
    #
    # Column names are lowercased on the way out of the table: Postgres folds
    # unquoted identifiers, so off_ppa_adj_L4 is stored as off_ppa_adj_l4. The
    # writer lowercases to match; this is the other half of that mapping.
    #
    # A team with no row (an FCS opponent, or a board posted before the first
    # form refresh of a season) falls back to 0.0 -- the same value as before,
    # for the same honest reason: week 1 really has no in-season form.
    form = {}
    try:
        for r in fetch_all("cfb_team_form", season=SEASON):
            form[r["team"]] = r
    except Exception as e:
        print(f"  cfb_team_form unavailable ({type(e).__name__}) — form "
              f"features fall back to zero, which the models read as week 1")
    hit = sum(1 for t in games["home_team"] if t in form) +           sum(1 for t in games["away_team"] if t in form)
    print(f"  form: {len(form)} teams on file, {hit}/{2 * len(games)} sides matched")
    for c in FEATURE_COLS:
        lc = c.lower()
        h = [float((form.get(t) or {}).get(lc) or 0.0) for t in games["home_team"]]
        a = [float((form.get(t) or {}).get(lc) or 0.0) for t in games["away_team"]]
        X[f"diff_{c}"] = np.asarray(h) - np.asarray(a)
    gp = {t: float((form.get(t) or {}).get("games_played") or 0.0)
          for t in set(games["home_team"]) | set(games["away_team"])}
    X["diff_games_played"] = np.asarray([gp.get(t, 0.0) for t in games["home_team"]]) -                              np.asarray([gp.get(t, 0.0) for t in games["away_team"]])
    X["diff_rest_days"] = 0.0
    for c in ("neutral_site", "conference_game", "travel_miles",
              "elev_change", "is_dome"):
        X[c] = games[c].astype(float)

    # Are the rolling-form features actually carrying information? Right now the
    # block above hardcodes every one of them to 0.0, so this is False for every
    # game in every week. Detecting it rather than hardcoding a week number means
    # totals switch back on by themselves the moment in-season form is wired in,
    # and cannot be re-enabled by the calendar alone.
    form_cols = [f"diff_{c}" for c in FEATURE_COLS if f"diff_{c}" in X.columns]
    form_populated = bool(X[form_cols].abs().to_numpy().sum() > 0) if form_cols else False

    # Stamped explicitly, not left to the column default. cfb_predictions upserts
    # on (game_id, bet_type) and a DB default only fires on INSERT, so every
    # re-run refreshed the numbers while predicted_at stayed pinned to the first
    # run forever -- the tab could not report how fresh it was, and the Refresh
    # button has nothing to poll for completion. Same bug preseason had.
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()

    rows = []
    withheld = 0
    for kind, model_name, line_col, market in [
            ("spread", "cfb_movement", "spread_home", "spread"),
            ("total", "cfb_total_residual", "total", "total")]:
        mp = MODELS_DIR / f"{model_name}_model.joblib"
        if not mp.exists():
            print(f"  missing {mp.name} — run build_production_models.py")
            continue
        model = joblib.load(mp)
        feats = joblib.load(MODELS_DIR / f"{model_name}_features.joblib")
        Xa = X.copy()
        Xa["week_open_spread_home"] = pd.to_numeric(games["spread_home"], errors="coerce").fillna(0)
        Xa["week_open_total"] = pd.to_numeric(games["total"], errors="coerce").fillna(0)
        missing = [c for c in feats if c not in Xa.columns]
        assert not missing, f"{market}: missing features {missing[:5]}"
        pred = model.predict(Xa[feats].fillna(0))

        if market == "spread":
            mm = joblib.load(MODELS_DIR / "cfb_margin_model.joblib")
            mf = joblib.load(MODELS_DIR / "cfb_margin_features.joblib")
            margin = mm.predict(Xa[mf].fillna(0))
        for i, g in games.iterrows():
            line = pd.to_numeric(g[line_col], errors="coerce")
            if pd.isna(line):
                continue
            if market == "spread":
                # The tested CFB spread rule is DIRECTION AGREEMENT between the
                # two models (see build_production_models.py) -- that is the
                # configuration the 54.7% walk-forward figure was measured on.
                # This previously took the movement model's sign alone, which is
                # a different and untested rule: the two disagree on roughly a
                # third of the board, and the movement model's median |pred| here
                # is 0.22 points, so on its own it was mostly signing noise.
                # Rows are still written for every game so the panel can show
                # what both models think; games without agreement simply carry no
                # side rather than a coin flip dressed as a pick.
                dis = float(margin[i] + line)
                mv_side = "home" if pred[i] < 0 else "away"
                dis_side = "home" if dis > 0 else "away"
                side = mv_side if mv_side == dis_side else None
                rows.append({
                    "game_id": g["game_id"], "bet_type": "spread", "season": SEASON,
                    "week": int(g["week"]) if pd.notna(g.get("week")) else None,
                    "home_team": g["home_team"], "away_team": g["away_team"],
                    "commence_time": g["commence_time"], "open_line": float(line),
                    "predicted_movement": round(float(pred[i]), 3),
                    "projected_value": round(float(margin[i]), 2),
                    "margin_disagreement": round(float(margin[i] + line), 3),
                    "predicted_side": side,
                    "predicted_at": now_iso,
                    "taken_line": None if side is None else
                                  (float(line) if side == "home" else -float(line))})
            else:
                # Totals are LOGGED but labelled, not withheld -- changed
                # 2026-10-16 on request, so a record starts accruing.
                #
                # They were suppressed because the rolling form features are
                # hardcoded to zero at serve time (see above) and a total is a
                # LEVEL rather than a difference, so the zeros do not cancel the
                # way they do for spreads. Measured on week-1 training games the
                # model called over 12% of the time against a true rate of 38%,
                # and on the live board it called 68 of 73 games under. That is
                # a degenerate output, not a weak edge.
                #
                # Dropping the rows meant no record could ever accumulate, so
                # the question "is it still broken?" had no answer. They now go
                # in under bet_type 'total_shadow', which keeps them out of
                # every consumer that reads 'spread' or 'total', cannot collide
                # with a real row on the (game_id, bet_type) key, and is
                # unmistakable in a query. cfb_tracking grades them correctly
                # anyway: its CASE sends anything that is not 'spread' to
                # closing_total and the over/under result branch.
                #
                # The gate is still the gate. The moment in-season form is wired
                # in, form_populated flips and these become ordinary 'total'
                # rows with no further change here -- which is the behaviour the
                # original comment promised.
                bet_type = "total" if form_populated else "total_shadow"
                if not form_populated:
                    withheld += 1
                side = "over" if pred[i] > 0 else "under"
                rows.append({
                    "game_id": g["game_id"], "bet_type": bet_type, "season": SEASON,
                    "week": int(g["week"]) if pd.notna(g.get("week")) else None,
                    "home_team": g["home_team"], "away_team": g["away_team"],
                    "commence_time": g["commence_time"], "open_line": float(line),
                    "predicted_movement": None,
                    "projected_value": round(float(line + pred[i]), 2),
                    "margin_disagreement": None,
                    "predicted_side": side, "taken_line": float(line),
                    "predicted_at": now_iso})

    # Which book each number came from. Stamped here rather than inside the
    # two rows.append blocks so a third block can never be added without it.
    book_of = dict(zip(games["game_id"], games["line_book"]))
    for r in rows:
        r["line_book"] = book_of.get(r["game_id"])

    print(f"  CFBD calls: {_cache_stats['miss']} live, "
          f"{_cache_stats['hit']} cached, {_cache_stats['stale']} served stale")

    ns = sum(1 for r in rows if r["bet_type"] == "spread")
    print(f"  {len(rows)} predictions ({ns} spread, {len(rows)-ns} total)")
    agree = sum(1 for r in rows
                if r["bet_type"] == "spread" and r["predicted_side"] is not None)
    if ns:
        print(f"  {agree}/{ns} spreads have a side (movement and margin models "
              f"agree); {ns-agree} shown without a pick")
    if withheld:
        print(f"  {withheld} totals logged as 'total_shadow' (rolling form all "
              f"zero — a level-valued prediction cannot be trusted without it)")
    # The over/under split, printed every run whether the totals are shadowed or
    # not. This is the number that exposed the train/serve skew -- 94% under
    # while form was zeroed -- so it is worth watching permanently rather than
    # rediscovering. A healthy board sits near 50/50.
    tot = [r for r in rows if r["bet_type"] in ("total", "total_shadow")]
    if tot:
        unders = sum(1 for r in tot if r["predicted_side"] == "under")
        print(f"  totals split: {unders} under / {len(tot) - unders} over "
              f"({unders / len(tot):.0%} under)"
              + ("  <-- near 50/50 is healthy" if 0.35 <= unders / len(tot) <= 0.65
                 else "  <-- LOPSIDED, check the form features"))
    # The side is decided by predicted_movement (which way the line is expected
    # to go), not by projected_value (the margin model's view of the game). Those
    # are two different models and they disagree often, so print the one that
    # actually drives the pick -- showing only the margin made every line look
    # like the sign was inverted.
    for r in rows[:10]:
        mv = r["predicted_movement"]
        drv = f"move {mv:+6.2f}" if mv is not None else "resid    n/a"
        print(f"    [{r['bet_type'][:3].upper()}] {r['away_team']:>16} @ "
              f"{r['home_team']:<16} line {r['open_line']:+7.1f}  {drv}  "
              f"margin {r['projected_value']:+7.2f}  -> "
              f"{r['predicted_side'] or 'no pick (models split)'}")

    if dry:
        print("  --dry-run: nothing written")
        return
    if rows:
        supabase.table("cfb_predictions").upsert(
            rows, on_conflict="game_id,bet_type").execute()
        print(f"  wrote {len(rows)} CFB predictions (nothing flagged as qualifying)")
        # The upsert above overwrote the previous state. This does not.
        mh, cv = model_hash(), code_version()
        n = write_prediction_log(rows, mh, cv)
        print(f"  prediction log: +{n} row(s) (models {mh}, code {cv})"
              if n else f"  prediction log: no change (models {mh})")


if __name__ == "__main__":
    main()
