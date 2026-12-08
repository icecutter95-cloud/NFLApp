"""
Phase 1 — Step 1: Pull nfl_data_py PBP data and compute rolling team efficiency metrics.

Run once per season during the offseason build, or weekly in-season to update the
most recent week. Output is one row per (team, season, week) representing metrics
*going into* that week (i.e., the current game is excluded from its own rolling window).

Usage:
    python compute_metrics.py              # all historical seasons
    python compute_metrics.py 2024         # single season
    python compute_metrics.py --force      # recompute all seasons (ignores cache)
    python compute_metrics.py 2024 --force # recompute single season
"""

import ast
import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import time
import warnings
import numpy as np
import pandas as pd
import nfl_data_py as nfl
# habitatring.com, the only schedule URL nfl-data-py 0.3.3 knows, began
# returning 404 on 2026-11-28. See scripts/nfl_schedule.py.
from nfl_schedule import import_schedules

# tqdm is a progress bar and nothing else -- it wraps one loop over weeks. It is
# not in requirements-ci.txt, so every Update Metrics run since 2026-08-03 died
# on this import before computing anything, and the upload step behind it never
# ran once. Rather than add a package (which would change that file's hash, and
# with it the pip cache key for the workflows that produce every validated
# number here), degrade to a plain iterator. A progress bar in a non-interactive
# CI log was never doing any work anyway.
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

warnings.filterwarnings("ignore")


class SeasonNotPlayedYet(RuntimeError):
    """No play-by-play exists for this season yet.

    Raised when nflverse 404s or returns nothing, which is what happens for the
    current season before week 1. It is a normal state, not a fault, so callers
    skip the season rather than aborting the whole run.
    """

from config import (DATA_DIR, ALL_HISTORICAL_SEASONS, CURRENT_SEASON,
                    PBP_MAX_AGE_DAYS)


# ---------------------------------------------------------------------------
# Cache versioning
# ---------------------------------------------------------------------------
# A finished season's DATA is immutable. The computation over it is not, and
# the per-season caches recorded nothing about which version of this code
# produced them, so a 2018 cache was served forever across every change to
# the metric definitions.
#
# Measured 2026-12-08: every historical value in the local caches disagreed
# with the same row in Supabase, which a CI run had rebuilt with current code.
# KC 2018 week 5 epa_per_play_off_adj_L4 was 0.245813 on disk against
# 0.203551 in the database; BUF 2021 week 10, DET 2024 week 18 and PHI 2025
# week 22 all differed too. The files date from 2026-07-31. build_dataset.py
# trains from them, so a local training run was using July's feature
# definitions while the live board used December's.
CACHE_MANIFEST = DATA_DIR / "team_metrics_cache.json"

# Files whose code decides what a metric row contains. nfl_schedule is in
# because build_team_metrics_for_season calls import_schedules for the
# schedule-derived features. config.py is deliberately OUT: the only thing
# taken from it here is DATA_DIR and the season lists, so including it would
# invalidate all eight historical caches every time CURRENT_SEASON is bumped,
# for a change that cannot alter a single historical value.
_FINGERPRINT_FILES = ("compute_metrics.py", "nfl_schedule.py")


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Drop every docstring so prose edits do not invalidate a cache."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        body = getattr(node, "body", None)
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return tree


def _code_fingerprint() -> str:
    """Hash of the CODE that computes a metric row, prose excluded.

    Taken from the AST with docstrings stripped, and comments never reach the
    AST at all, so rewording either costs nothing while any real change to the
    computation invalidates every cache. Conservative in the safe direction:
    a spurious recompute wastes minutes, a missed one silently trains and bets
    on numbers that no longer match their own definitions.
    """
    h = hashlib.sha256()
    here = pathlib.Path(__file__).resolve().parent
    for name in _FINGERPRINT_FILES:
        f = here / name
        if not f.exists():
            # Never hash a file that is not there into the same value as an
            # empty one -- that would make a missing dependency look like a
            # cache hit.
            h.update(f"MISSING:{name}".encode())
            continue
        tree = _strip_docstrings(ast.parse(f.read_text(encoding="utf-8")))
        h.update(f"{name}:".encode())
        h.update(ast.dump(tree).encode())
    return h.hexdigest()[:16]


def _read_manifest() -> dict:
    if not CACHE_MANIFEST.exists():
        return {}
    try:
        m = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
        return m if isinstance(m, dict) else {}
    except (ValueError, OSError):
        print(f"  {CACHE_MANIFEST.name} unreadable — every cache counts as "
              f"unverified and will be recomputed")
        return {}


def _write_manifest(m: dict):
    CACHE_MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True),
                              encoding="utf-8")


def _combined_seasons(path) -> list:
    """Seasons present in an existing combined file, for the shrink check."""
    if not path.exists():
        return []
    try:
        s = pd.read_parquet(path, columns=["season"]).season.unique()
        return sorted(int(x) for x in s)
    except Exception:
        # Best-effort diagnostic only. An unreadable old file must not stop
        # a good one being written over it.
        return []


# ---------------------------------------------------------------------------
# Per-game metric computation
# ---------------------------------------------------------------------------

# Garbage-time filter. Plays run at win probabilities outside this band are
# systematically distorted -- prevent defense, clock-killing runs, backups in --
# and describe game state rather than team quality. Restricting to competitive
# situations is standard practice for efficiency metrics.
# `wp` is pure in-game win probability (no betting line as an input), so this
# introduces no dependence on the market.
# DEFAULT OFF -- measured, not assumed. Filtering to competitive plays is
# standard advice, but on held-out 2023-2025 it made margin prediction WORSE
# (corr 0.360 -> 0.337, MAE 10.42 -> 10.48). It discards ~23% of plays, and an
# NFL rolling window is only 4-8 games; the added variance in each game's EPA
# estimate outweighs the bias it removes. Set METRICS_GARBAGE_FILTER=1 to
# re-test (e.g. with a wider band via METRICS_WP_BAND).
GARBAGE_TIME_ENABLED = os.getenv("METRICS_GARBAGE_FILTER", "0") == "1"
_WP_BAND = float(os.getenv("METRICS_WP_BAND", "0.10"))
GARBAGE_TIME_WP_LOW = _WP_BAND
GARBAGE_TIME_WP_HIGH = 1.0 - _WP_BAND


def _plays(pbp: pd.DataFrame, competitive_only: bool = True) -> pd.DataFrame:
    """Scoreable pass/run plays with valid EPA, optionally competitive-only.

    Plays with a missing win probability are KEPT: absent evidence that a snap
    was garbage time, dropping it would throw away real data.
    """
    p = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()].copy()
    if not (competitive_only and GARBAGE_TIME_ENABLED) or "wp" not in p.columns:
        return p

    wp = p["wp"]
    keep = wp.isna() | ((wp >= GARBAGE_TIME_WP_LOW) & (wp <= GARBAGE_TIME_WP_HIGH))
    return p[keep].copy()


def _matchups(pbp: pd.DataFrame) -> pd.DataFrame:
    """(game_id, team, opponent) for every team-game -- needed to adjust a
    team's efficiency for the quality of the units it actually faced."""
    m = (pbp[["game_id", "posteam", "defteam"]]
         .dropna()
         .drop_duplicates()
         .rename(columns={"posteam": "team", "defteam": "opponent"}))
    return m[m["team"] != m["opponent"]]


def compute_epa_metrics(pbp: pd.DataFrame) -> pd.DataFrame:
    """EPA/play (off + def), pass EPA, rush EPA, success rate per team per game."""
    p = _plays(pbp)

    # Offensive EPA — all plays
    off = (p.groupby(["game_id", "posteam", "season", "week"])
           .agg(epa_sum=("epa", "sum"), n=("epa", "count"), success=("success", "sum"))
           .reset_index()
           .rename(columns={"posteam": "team"}))
    off["epa_per_play_off"] = off["epa_sum"] / off["n"]
    off["success_rate_off"] = off["success"] / off["n"]

    # Pass EPA
    pass_p = p[p["play_type"] == "pass"]
    pass_off = (pass_p.groupby(["game_id", "posteam", "season", "week"])
                .agg(epa_pass_sum=("epa", "sum"), n_pass=("epa", "count"))
                .reset_index()
                .rename(columns={"posteam": "team"}))
    pass_off["epa_pass_off"] = pass_off["epa_pass_sum"] / pass_off["n_pass"]

    # Rush EPA
    run_p = p[p["play_type"] == "run"]
    rush_off = (run_p.groupby(["game_id", "posteam", "season", "week"])
                .agg(epa_rush_sum=("epa", "sum"), n_rush=("epa", "count"))
                .reset_index()
                .rename(columns={"posteam": "team"}))
    rush_off["epa_rush_off"] = rush_off["epa_rush_sum"] / rush_off["n_rush"]

    # Defensive EPA (what was allowed — higher = worse defense)
    def_epa = (p.groupby(["game_id", "defteam", "season", "week"])
               .agg(epa_def_sum=("epa", "sum"), n_def=("epa", "count"), success_def=("success", "sum"))
               .reset_index()
               .rename(columns={"defteam": "team"}))
    def_epa["epa_per_play_def"] = def_epa["epa_def_sum"] / def_epa["n_def"]
    def_epa["success_rate_def"] = def_epa["success_def"] / def_epa["n_def"]

    result = (off[["game_id", "team", "season", "week", "epa_per_play_off", "success_rate_off"]]
              .merge(pass_off[["game_id", "team", "season", "week", "epa_pass_off"]],
                     on=["game_id", "team", "season", "week"], how="left")
              .merge(rush_off[["game_id", "team", "season", "week", "epa_rush_off"]],
                     on=["game_id", "team", "season", "week"], how="left")
              .merge(def_epa[["game_id", "team", "season", "week", "epa_per_play_def", "success_rate_def"]],
                     on=["game_id", "team", "season", "week"], how="left"))
    return result


def compute_cpoe(pbp: pd.DataFrame) -> pd.DataFrame:
    """Completion % over expected per team per game (passing plays only, no sacks)."""
    pass_p = pbp[
        (pbp["play_type"] == "pass") &
        pbp["cpoe"].notna() &
        (pbp.get("sack", pd.Series(0, index=pbp.index)) == 0)
    ]
    cpoe = (pass_p.groupby(["game_id", "posteam", "season", "week"])
            .agg(cpoe=("cpoe", "mean"))
            .reset_index()
            .rename(columns={"posteam": "team"}))
    return cpoe


def compute_third_down(pbp: pd.DataFrame) -> pd.DataFrame:
    """Third-down conversion rate (off) and stop rate (def) per team per game."""
    td = pbp[pbp["down"] == 3].copy()
    if "first_down" not in td.columns:
        td["first_down"] = (td["first_down_rush"].fillna(0) + td["first_down_pass"].fillna(0)).clip(upper=1)

    off = (td.groupby(["game_id", "posteam", "season", "week"])
           .agg(attempts=("first_down", "count"), conv=("first_down", "sum"))
           .reset_index()
           .rename(columns={"posteam": "team"}))
    off["third_down_conv_off"] = off["conv"] / off["attempts"].clip(lower=1)

    def_ = (td.groupby(["game_id", "defteam", "season", "week"])
            .agg(attempts_d=("first_down", "count"), conv_d=("first_down", "sum"))
            .reset_index()
            .rename(columns={"defteam": "team"}))
    def_["third_down_stop_def"] = 1 - (def_["conv_d"] / def_["attempts_d"].clip(lower=1))

    return (off[["game_id", "team", "season", "week", "third_down_conv_off"]]
            .merge(def_[["game_id", "team", "season", "week", "third_down_stop_def"]],
                   on=["game_id", "team", "season", "week"], how="outer"))


def compute_redzone(pbp: pd.DataFrame) -> pd.DataFrame:
    """Red zone TD% per team per game (plays inside opponent 20)."""
    rz = pbp[pbp["yardline_100"] <= 20].copy()
    result = (rz.groupby(["game_id", "posteam", "season", "week"])
              .agg(rz_plays=("play_type", "count"), rz_tds=("touchdown", "sum"))
              .reset_index()
              .rename(columns={"posteam": "team"}))
    result["rz_td_pct_off"] = result["rz_tds"] / result["rz_plays"].clip(lower=1)
    return result[["game_id", "team", "season", "week", "rz_td_pct_off"]]


def compute_pace(pbp: pd.DataFrame) -> pd.DataFrame:
    """Plays per game (pace) per team."""
    pace = (pbp[pbp["play_type"].isin(["pass", "run"])]
            .groupby(["game_id", "posteam", "season", "week"])
            .agg(plays_per_game=("play_type", "count"))
            .reset_index()
            .rename(columns={"posteam": "team"}))
    return pace


def compute_pressure(pbp: pd.DataFrame) -> pd.DataFrame:
    """Sack rate and QB-hit rate, both generated (defense) and allowed (offense).

    Trench play is a strong, relatively stable team signal we previously had no
    coverage of at all. Rates are per DROPBACK (qb_dropback), not per play, so
    they aren't confounded by how pass-heavy a team is.
    """
    for c in ["qb_dropback", "sack", "qb_hit"]:
        if c not in pbp.columns:
            return pd.DataFrame()

    db = pbp[pbp["qb_dropback"] == 1].copy()
    db["sack"] = db["sack"].fillna(0)
    db["qb_hit"] = db["qb_hit"].fillna(0)

    off = (db.groupby(["game_id", "posteam", "season", "week"])
           .agg(dropbacks=("qb_dropback", "count"),
                sacks_allowed=("sack", "sum"),
                hits_allowed=("qb_hit", "sum"))
           .reset_index()
           .rename(columns={"posteam": "team"}))
    off["sack_rate_off"] = off["sacks_allowed"] / off["dropbacks"].clip(lower=1)
    off["qb_hit_rate_off"] = off["hits_allowed"] / off["dropbacks"].clip(lower=1)

    dfn = (db.groupby(["game_id", "defteam", "season", "week"])
           .agg(dropbacks_faced=("qb_dropback", "count"),
                sacks_made=("sack", "sum"),
                hits_made=("qb_hit", "sum"))
           .reset_index()
           .rename(columns={"defteam": "team"}))
    dfn["sack_rate_def"] = dfn["sacks_made"] / dfn["dropbacks_faced"].clip(lower=1)
    dfn["qb_hit_rate_def"] = dfn["hits_made"] / dfn["dropbacks_faced"].clip(lower=1)

    return (off[["game_id", "team", "season", "week", "sack_rate_off", "qb_hit_rate_off"]]
            .merge(dfn[["game_id", "team", "season", "week", "sack_rate_def", "qb_hit_rate_def"]],
                   on=["game_id", "team", "season", "week"], how="outer"))


def compute_expected_turnovers(pbp: pd.DataFrame) -> pd.DataFrame:
    """Turnover margin with fumble-recovery LUCK stripped out.

    How often a team fumbles (and how often its defense forces fumbles) is a
    repeatable team trait. WHO FALLS ON THE BALL is close to a coin flip -- in
    2024, offenses retained 57% of 663 fumbles. Raw turnover margin therefore
    mixes a real signal with a large amount of noise, and `turnover_margin` has
    been a model feature all along.

    So instead of counting fumbles actually lost, we count fumbles OCCURRED and
    multiply by the league-wide loss rate:

        expected_committed = own_fumbles   * league_loss_rate + interceptions_thrown
        expected_forced    = forced_fumbles * league_loss_rate + interceptions_made

    Interceptions are left as-is: they carry far more skill (pressure, coverage,
    ball skills) than fumble recoveries, though they are not noise-free either.

    Also emits `turnover_luck` = actual - expected, which is itself a
    regression signal: a team well above its expected margin has been getting
    bounces it should not count on repeating.

    The league loss rate is a single leaguewide constant (~0.43) computed over
    hundreds of fumbles, so deriving it within-season carries no meaningful
    team-level leakage.
    """
    needed = ["fumble", "fumble_lost", "interception", "posteam", "defteam"]
    if any(c not in pbp.columns for c in needed):
        return pd.DataFrame()

    fum = pbp[pbp["fumble"] == 1]
    if fum.empty:
        return pd.DataFrame()
    league_loss_rate = float(fum["fumble_lost"].sum() / len(fum))

    keys = ["game_id", "season", "week"]

    off_fum = (fum.groupby(keys + ["posteam"]).size()
               .reset_index(name="own_fumbles").rename(columns={"posteam": "team"}))
    def_fum = (fum.groupby(keys + ["defteam"]).size()
               .reset_index(name="forced_fumbles").rename(columns={"defteam": "team"}))

    ints = pbp[pbp["interception"] == 1]
    int_thrown = (ints.groupby(keys + ["posteam"]).size()
                  .reset_index(name="ints_thrown").rename(columns={"posteam": "team"}))
    int_made = (ints.groupby(keys + ["defteam"]).size()
                .reset_index(name="ints_made").rename(columns={"defteam": "team"}))

    out = off_fum
    for frame in (def_fum, int_thrown, int_made):
        out = out.merge(frame, on=keys + ["team"], how="outer")
    out = out.fillna(0)

    out["exp_to_committed"] = out["own_fumbles"] * league_loss_rate + out["ints_thrown"]
    out["exp_to_forced"] = out["forced_fumbles"] * league_loss_rate + out["ints_made"]
    out["expected_turnover_margin"] = out["exp_to_forced"] - out["exp_to_committed"]
    return out[keys + ["team", "expected_turnover_margin"]]


def compute_turnovers(pbp: pd.DataFrame) -> pd.DataFrame:
    """Turnover margin per team per game."""
    cols = ["game_id", "posteam", "defteam", "season", "week"]
    for c in ["fumble_lost", "interception"]:
        if c not in pbp.columns:
            pbp[c] = 0

    off_to = (pbp.groupby(["game_id", "posteam", "season", "week"])
              .agg(fumbles_lost=("fumble_lost", "sum"), ints_thrown=("interception", "sum"))
              .reset_index()
              .rename(columns={"posteam": "team"}))
    off_to["turnovers_committed"] = off_to["fumbles_lost"] + off_to["ints_thrown"]

    def_to = (pbp.groupby(["game_id", "defteam", "season", "week"])
              .agg(fumbles_forced=("fumble_lost", "sum"), ints_forced=("interception", "sum"))
              .reset_index()
              .rename(columns={"defteam": "team"}))
    def_to["turnovers_forced"] = def_to["fumbles_forced"] + def_to["ints_forced"]

    merged = (off_to[["game_id", "team", "season", "week", "turnovers_committed"]]
              .merge(def_to[["game_id", "team", "season", "week", "turnovers_forced"]],
                     on=["game_id", "team", "season", "week"], how="outer")
              .fillna(0))
    merged["turnover_margin"] = merged["turnovers_forced"] - merged["turnovers_committed"]
    return merged[["game_id", "team", "season", "week", "turnover_margin"]]


def compute_ngs(season: int) -> pd.DataFrame:
    """Next Gen Stats aggregated from player-week to team-week.

    These are tracking-derived signals EPA cannot express: how long the QB
    holds the ball, how much separation receivers create, how many yards a back
    gains above what the blocking/box justified. Player rows are volume-weighted
    (attempts / targets) so a backup's small sample doesn't swing the team mean.

    NGS covers 2018+ — unlike FTN charting, which starts in 2022 and therefore
    can't be used with a 2018-2022 training window.
    """
    # Same rule as load_pbp_cached below, and for the same reason: a finished
    # season's NGS is immutable, the season being bet is not. This cache had
    # NO current-season exception, so ngs_2026.parquet -- written 2026-10-08
    # with weeks 1-4 -- would have been served to a week-13 rebuild. The merge
    # at the call site is how="left", so weeks 5-13 would have taken NaN for
    # all seven ngs_* features and the upload would have overwritten the good
    # values CI had already computed. Found 2026-12-08 while rebuilding after
    # week 13; the same bug was fixed the same day in grade_td_props.load_pbp.
    #
    # CI never hit any of the three: data/ is gitignored, so a runner has no
    # cache to go stale. Every instance was local-only and silent.
    cache = DATA_DIR / f"ngs_{season}.parquet"
    if cache.exists() and season != CURRENT_SEASON:
        return pd.read_parquet(cache)
    if cache.exists():
        print(f"  NGS: {season} is in progress — refetching rather than "
              f"serving a cache through week {_cached_week(cache)}")

    def agg(kind, weight_col, spec):
        try:
            d = nfl.import_ngs_data(kind, [season])
        except Exception as exc:
            print(f"  WARNING: NGS {kind} unavailable for {season}: {exc}")
            return pd.DataFrame()
        d = d[(d["week"] > 0) & (d.get("season_type", "REG") == "REG")].copy()
        if d.empty:
            return pd.DataFrame()
        d = d.rename(columns={"team_abbr": "team"})
        d[weight_col] = pd.to_numeric(d[weight_col], errors="coerce").fillna(0)
        out = []
        for (team, week), g in d.groupby(["team", "week"]):
            w = g[weight_col]
            row = {"team": team, "season": season, "week": int(week)}
            for src, dest in spec.items():
                if src not in g.columns:
                    continue
                v = pd.to_numeric(g[src], errors="coerce")
                m = v.notna() & (w > 0)
                row[dest] = float(np.average(v[m], weights=w[m])) if m.any() else np.nan
            out.append(row)
        return pd.DataFrame(out)

    p = agg("passing", "attempts", {
        "avg_time_to_throw": "ngs_time_to_throw",
        "aggressiveness": "ngs_aggressiveness",
        "avg_air_yards_differential": "ngs_air_yards_diff",
    })
    r = agg("rushing", "rush_attempts", {
        "rush_yards_over_expected_per_att": "ngs_ryoe_per_att",
        "percent_attempts_gte_eight_defenders": "ngs_eight_def_pct",
    })
    c = agg("receiving", "targets", {
        "avg_separation": "ngs_separation",
        "avg_yac_above_expectation": "ngs_yac_oe",
    })

    frames = [f for f in (p, r, c) if not f.empty]
    if not frames:
        return pd.DataFrame()
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=["team", "season", "week"], how="outer")
    merged.to_parquet(cache, index=False)
    print(f"  NGS: {len(merged)} team-week rows cached")
    return merged


def compute_scoring_decomposition(pbp: pd.DataFrame) -> pd.DataFrame:
    """Split scoring into what the OFFENSE earned vs what came from elsewhere,
    and compare offensive points to what the drive-level EPA implied.

    points_scored_off currently comes from the FINAL SCORE, so a defensive or
    special-teams touchdown is credited to the offense as if it were offensive
    production. In 2024 that was 60 of 1461 touchdowns (4.1%). Those scores are
    both not the offense's doing and famously high-variance -- exactly the kind
    of thing a luck adjustment is meant to strip out.

    Produces per team-game:
      points_off          points the offense actually earned (TD/XP/2pt/FG)
      points_def_st       points from defensive/ST TDs and safeties
      points_off_allowed  offensive points surrendered by this team's defense
      expected_points_off EPA-implied offensive points (see below)
      points_luck_off     points_off - expected_points_off

    Expected points come from regressing offensive points on summed offensive
    EPA across all team-games in the season. EPA is already denominated in
    expected points, so this is close to a units conversion; fitting it per
    season is a two-parameter leaguewide aggregate over ~550 team-games and
    carries no meaningful team-level leakage.
    """
    need = ["touchdown", "td_team", "posteam", "defteam", "field_goal_result",
            "extra_point_result", "epa"]
    if any(c not in pbp.columns for c in need):
        return pd.DataFrame()

    keys = ["game_id", "season", "week"]
    p = pbp.copy()

    # Points earned by the team currently on offense.
    off_pts = np.where((p["touchdown"] == 1) & (p["td_team"] == p["posteam"]), 6.0, 0.0)
    off_pts += np.where(p["extra_point_result"].eq("good"), 1.0, 0.0)
    if "two_point_conv_result" in p.columns:
        off_pts += np.where(p["two_point_conv_result"].eq("success"), 2.0, 0.0)
    off_pts += np.where(p["field_goal_result"].eq("made"), 3.0, 0.0)
    p["_off_pts"] = off_pts

    # Points earned by the team currently on defense (returns, safeties).
    def_pts = np.where((p["touchdown"] == 1) & (p["td_team"] == p["defteam"]), 6.0, 0.0)
    if "safety" in p.columns:
        def_pts += np.where(p["safety"] == 1, 2.0, 0.0)
    p["_def_pts"] = def_pts

    off = (p.groupby(keys + ["posteam"])
           .agg(points_off=("_off_pts", "sum"),
                points_conceded_by_own_D=("_def_pts", "sum"),
                epa_sum_off=("epa", "sum"))
           .reset_index().rename(columns={"posteam": "team"}))

    dfn = (p.groupby(keys + ["defteam"])
           .agg(points_off_allowed=("_off_pts", "sum"),
                points_def_st=("_def_pts", "sum"))
           .reset_index().rename(columns={"defteam": "team"}))

    out = off.merge(dfn, on=keys + ["team"], how="outer").fillna(0)

    # EPA-implied offensive points, then the residual as the luck term.
    fit = out[out["epa_sum_off"].notna() & out["points_off"].notna()]
    if len(fit) > 50:
        b, a = np.polyfit(fit["epa_sum_off"], fit["points_off"], 1)
        out["expected_points_off"] = a + b * out["epa_sum_off"]
    else:
        out["expected_points_off"] = np.nan
    out["points_luck_off"] = out["points_off"] - out["expected_points_off"]

    return out[keys + ["team", "points_off", "points_def_st", "points_off_allowed",
                       "expected_points_off", "points_luck_off"]]


def compute_scoring_from_schedule(season: int) -> pd.DataFrame:
    """
    Points scored and allowed per team per game, pulled from schedule final scores.
    These are the most direct predictors of combined scoring (totals) that EPA doesn't capture:
    a team can have high EPA/play but low scoring volume (e.g., slow pace, missed FGs).
    """
    try:
        sched = import_schedules([season])
        needed = ["game_id", "home_team", "away_team", "home_score", "away_score", "season", "week"]
        sched = sched[[c for c in needed if c in sched.columns]].dropna(subset=["home_score", "away_score"])

        home_rows = sched[["game_id", "home_team", "home_score", "away_score", "season", "week"]].copy()
        home_rows.rename(columns={"home_team": "team"}, inplace=True)
        home_rows["points_scored_off"] = home_rows["home_score"].astype(float)
        home_rows["points_allowed_def"] = home_rows["away_score"].astype(float)

        away_rows = sched[["game_id", "away_team", "away_score", "home_score", "season", "week"]].copy()
        away_rows.rename(columns={"away_team": "team"}, inplace=True)
        away_rows["points_scored_off"] = away_rows["away_score"].astype(float)
        away_rows["points_allowed_def"] = away_rows["home_score"].astype(float)

        result = pd.concat([
            home_rows[["game_id", "team", "season", "week", "points_scored_off", "points_allowed_def"]],
            away_rows[["game_id", "team", "season", "week", "points_scored_off", "points_allowed_def"]],
        ], ignore_index=True)
        print(f"  Scoring metrics: {len(result)} team-game rows")
        return result
    except Exception as e:
        print(f"  WARNING: Could not compute scoring metrics: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Rolling window aggregation
# ---------------------------------------------------------------------------

METRIC_COLS = [
    "epa_per_play_off", "epa_per_play_def",
    "epa_pass_off", "epa_rush_off",
    "success_rate_off", "success_rate_def",
    "cpoe",
    "third_down_conv_off", "third_down_stop_def",
    "rz_td_pct_off",
    "plays_per_game",
    "turnover_margin",
    "expected_turnover_margin", "turnover_luck",
    # Trench play (per dropback) — previously no coverage at all
    "sack_rate_off", "sack_rate_def",
    "qb_hit_rate_off", "qb_hit_rate_def",
    # Next Gen Stats (tracking-derived, offense only)
    "ngs_time_to_throw", "ngs_aggressiveness", "ngs_air_yards_diff",
    "ngs_ryoe_per_att", "ngs_eight_def_pct",
    "ngs_separation", "ngs_yac_oe",
    # Scoring volume — critical for totals model
    "points_scored_off", "points_allowed_def",
    # Luck-decomposed scoring (offense-only, EPA-implied, residual)
    "points_off", "points_def_st", "points_off_allowed",
    "expected_points_off", "points_luck_off",
]

# Opponent-adjusted counterparts, produced inside build_rolling_metrics.
ADJUSTED_COLS = [
    "epa_per_play_off_adj", "epa_per_play_def_adj",
    "success_rate_off_adj", "success_rate_def_adj",
]

# Recency decay inside a rolling window. A flat L4 average treats a game four
# weeks ago exactly like last week; with a 2-game half-life the most recent
# game carries ~4x the weight of the 4th-most-recent.
# DEFAULT OFF (0 = flat unweighted mean) -- measured, not assumed. Recency
# weighting sounds obviously right but was the single most harmful of the three
# changes tried: corr 0.360 -> 0.329, MAE 10.42 -> 10.54. Same reason as the
# garbage-time filter: concentrating weight on the newest 1-2 games shrinks the
# effective sample of an already-tiny window, and the extra variance costs more
# than the staleness it fixes. Set METRICS_DECAY_HALFLIFE=2.0 to re-test.
DECAY_HALFLIFE_GAMES = float(os.getenv("METRICS_DECAY_HALFLIFE", "0"))


def _decay_mean(values: np.ndarray) -> float | None:
    """Exponentially recency-weighted mean. `values` must be oldest-first."""
    n = len(values)
    if n == 0:
        return None
    if DECAY_HALFLIFE_GAMES <= 0 or not np.isfinite(DECAY_HALFLIFE_GAMES):
        return float(np.mean(values))
    ages = np.arange(n - 1, -1, -1, dtype=float)   # newest gets age 0
    weights = 0.5 ** (ages / DECAY_HALFLIFE_GAMES)
    return float(np.average(values, weights=weights))


def _apply_opponent_adjustment(history: pd.DataFrame) -> pd.DataFrame:
    """Adjust each team-game's efficiency for the strength of the unit faced.

    Raw EPA treats +0.15/play against the worst defense in the league the same
    as +0.15 against the best. This subtracts the opponent's established
    tendency (relative to league average) from each observation:

        adj_off = raw_off - (opponent defense's EPA allowed vs league avg)
        adj_def = raw_def - (opponent offense's EPA gained vs league avg)

    Strengths are derived ONLY from `history`, which the caller has already
    restricted to weeks strictly before the week being computed -- so this
    stays leakage-free. It is a single-pass adjustment (opponent strengths are
    themselves unadjusted), which captures most of the effect; a full iterative
    or ridge-regression solve would be the next refinement.
    """
    h = history.copy()
    if "opponent" not in h.columns:
        for c in ADJUSTED_COLS:
            h[c] = np.nan
        return h

    # EPA allowed league-wide equals EPA gained league-wide (same plays, other
    # side of the ball), so one baseline serves both directions.
    league_epa = h["epa_per_play_off"].mean()
    league_sr = h["success_rate_off"].mean()

    def_epa_str = (h.groupby("team")["epa_per_play_def"].mean() - league_epa)
    off_epa_str = (h.groupby("team")["epa_per_play_off"].mean() - league_epa)
    def_sr_str = (h.groupby("team")["success_rate_def"].mean() - league_sr)
    off_sr_str = (h.groupby("team")["success_rate_off"].mean() - league_sr)

    opp = h["opponent"]
    h["epa_per_play_off_adj"] = h["epa_per_play_off"] - opp.map(def_epa_str).fillna(0.0)
    h["epa_per_play_def_adj"] = h["epa_per_play_def"] - opp.map(off_epa_str).fillna(0.0)
    h["success_rate_off_adj"] = h["success_rate_off"] - opp.map(def_sr_str).fillna(0.0)
    h["success_rate_def_adj"] = h["success_rate_def"] - opp.map(off_sr_str).fillna(0.0)
    return h


def build_rolling_metrics(game_level: pd.DataFrame, season: int) -> pd.DataFrame:
    """
    For each (team, week), compute rolling L4 / L8 / season averages
    using only games *before* that week (no data leakage).

    Windows are recency-weighted (see _decay_mean) and EPA/success-rate values
    are additionally produced in opponent-adjusted form.

    Loops week-outer so the opponent adjustment can be fit once per week on the
    whole league's prior games, then applied to every team.
    """
    rows = []
    teams = sorted(game_level["team"].unique())
    weeks = sorted(game_level["week"].unique())
    all_cols = METRIC_COLS + ADJUSTED_COLS

    # The week-W row is built from games strictly BEFORE W, so with games
    # through week 4 the newest row this produced was week 4 -- built from
    # weeks 1-3. Scoring week 5 then fell back to the week-4 row and the model
    # saw metrics a week staler than it trained on, discarding the week just
    # played. For a finished season there is no next week and nothing changes;
    # for the season in progress, emit the row for the upcoming week too.
    #
    # Deliberately restricted to CURRENT_SEASON: adding a trailing week to a
    # historical season would change team_metrics_all.parquet, which
    # build_dataset merges on `week` to build the training set. Live serving
    # gets the extra row; training parity is untouched.
    if season == CURRENT_SEASON and weeks:
        weeks = weeks + [int(max(weeks)) + 1]

    for week in tqdm(weeks, desc=f"{season} weeks", leave=False):
        history_all = game_level[game_level["week"] < week]
        if history_all.empty:
            continue

        history_all = _apply_opponent_adjustment(history_all)

        for team in teams:
            history = history_all[history_all["team"] == team].sort_values("week")
            if history.empty:
                continue

            row: dict = {"team": team, "season": season, "week": week}
            for col in all_cols:
                if col not in history.columns:
                    continue
                series = history[col].dropna()
                if len(series) == 0:
                    row[f"{col}_L4"] = None
                    row[f"{col}_L8"] = None
                    row[f"{col}_season"] = None
                    continue
                row[f"{col}_L4"] = _decay_mean(series.tail(4).values)
                row[f"{col}_L8"] = _decay_mean(series.tail(8).values)
                row[f"{col}_season"] = float(series.mean())
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main per-season function
# ---------------------------------------------------------------------------

def _load_pbp(season: int) -> pd.DataFrame:
    """Download PBP for a season and cache it locally as Parquet.

    The CURRENT season gains a week of plays every week, so a cache hit would
    freeze it at whatever week it was first written -- the same staleness that
    left team_metrics with no 2026 rows at all, one layer further down. The
    in-progress season is always re-downloaded.

    A finished season's GAMES never change. Its nflverse FILE does: they
    rebuild the EPA and win-probability models and republish history, which
    moves every derived metric. So a finished season is cached for at most
    PBP_MAX_AGE_DAYS -- see config.py for what serving a seven-month-old
    cache cost.
    """
    cache_path = DATA_DIR / f"pbp_{season}.parquet"
    if cache_path.exists() and season != CURRENT_SEASON:
        age = _cache_age_days(cache_path)
        if age <= PBP_MAX_AGE_DAYS:
            print(f"  Loading {season} PBP from local cache ({age:.0f}d old)...")
            return pd.read_parquet(cache_path)
        print(f"  {season} PBP cache is {age:.0f}d old, over the "
              f"{PBP_MAX_AGE_DAYS}d limit — nflverse republishes finished "
              f"seasons, so re-downloading")
    elif cache_path.exists():
        print(f"  {season} is in progress — re-downloading PBP rather than "
              f"serving a cache from week {_cached_week(cache_path)}")
    print(f"  Downloading {season} PBP from nfl_data_py (first run, this takes a few minutes)...")
    try:
        pbp = nfl.import_pbp_data([season], downcast=True, cache=False,
                                  include_participation=False)
    except Exception as e:
        # nflverse 404s a season that has not started. Surface that as the
        # ordinary situation it is rather than a download stack trace.
        raise SeasonNotPlayedYet(
            f"{season} play-by-play is not published yet ({type(e).__name__})") from e

    # Never cache an empty or column-less frame. Doing so poisons the cache: the
    # next run finds the file, skips the download, and fails on a missing column
    # forever -- including after the real data lands.
    if pbp is None or pbp.empty or "play_type" not in pbp.columns:
        raise SeasonNotPlayedYet(
            f"{season} play-by-play came back empty "
            f"({0 if pbp is None else len(pbp):,} plays)")

    pbp.to_parquet(cache_path, index=False)
    print(f"  Cached -> {cache_path.name}")
    return pbp


def _cache_age_days(path) -> float:
    """Age of a cache file in days, by mtime."""
    return (time.time() - path.stat().st_mtime) / 86400.0


def _cached_week(path) -> str:
    """Highest week in a cached PBP file, for the log line only."""
    try:
        return str(int(pd.read_parquet(path, columns=["week"]).week.max()))
    except Exception:
        return "?"


def build_game_level(season: int, verbose: bool = True) -> pd.DataFrame:
    """Per-team-per-game metrics for a season, before any rolling.

    Split out from build_team_metrics_for_season so diagnostics can work with
    RAW per-game values. Rolled L4/L8 columns are smoothed, which inflates any
    autocorrelation you measure on them -- so a repeatability screen has to run
    on these unsmoothed numbers to mean anything.
    """
    if verbose:
        print(f"\n=== Season {season} ===")
    pbp = _load_pbp(season)
    if verbose:
        print(f"  {len(pbp):,} plays loaded")

    # Compute per-game metrics and merge
    epa = compute_epa_metrics(pbp)
    cpoe = compute_cpoe(pbp)
    td = compute_third_down(pbp)
    rz = compute_redzone(pbp)
    pace = compute_pace(pbp)
    to = compute_turnovers(pbp)
    exp_to = compute_expected_turnovers(pbp)
    scoredec = compute_scoring_decomposition(pbp)
    press = compute_pressure(pbp)
    ngs = compute_ngs(season)
    scoring = compute_scoring_from_schedule(season)

    game_level = (epa
                  .merge(cpoe,    on=["game_id", "team", "season", "week"], how="left")
                  .merge(td,      on=["game_id", "team", "season", "week"], how="left")
                  .merge(rz,      on=["game_id", "team", "season", "week"], how="left")
                  .merge(pace,    on=["game_id", "team", "season", "week"], how="left")
                  .merge(to,      on=["game_id", "team", "season", "week"], how="left"))

    if not press.empty:
        game_level = game_level.merge(press, on=["game_id", "team", "season", "week"], how="left")

    if not exp_to.empty:
        game_level = game_level.merge(exp_to, on=["game_id", "team", "season", "week"], how="left")
        # Luck = what you got minus what you deserved. Positive means bounces
        # went your way and should not be projected forward.
        game_level["turnover_luck"] = (
            game_level["turnover_margin"] - game_level["expected_turnover_margin"])

    if not scoredec.empty:
        game_level = game_level.merge(scoredec, on=["game_id", "team", "season", "week"], how="left")

    # NGS is keyed team-week (one game per team per week), not game_id.
    if not ngs.empty:
        game_level = game_level.merge(ngs, on=["team", "season", "week"], how="left")

    if not scoring.empty:
        game_level = game_level.merge(
            scoring, on=["game_id", "team", "season", "week"], how="left")

    # Who each team actually played — required for opponent adjustment.
    game_level = game_level.merge(_matchups(pbp), on=["game_id", "team"], how="left")
    missing_opp = game_level["opponent"].isna().sum()
    if missing_opp and verbose:
        print(f"  WARNING: {missing_opp} team-game rows have no opponent mapped")
    return game_level


def build_team_metrics_for_season(season: int) -> pd.DataFrame:
    game_level = build_game_level(season)
    print(f"  {len(game_level)} team-game rows. Computing rolling windows...")
    weekly = build_rolling_metrics(game_level, season)
    print(f"  {len(weekly)} team-week rows produced")
    return weekly


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv

    # CURRENT_SEASON belongs in the default list. ALL_HISTORICAL_SEASONS stops
    # at 2025, so a scheduled run with no argument computed 2018-2025 and never
    # touched the season being bet. team_metrics held nothing for 2026 five
    # weeks into it, score_week printed "no 2026 data yet -- using end of 2025
    # (pure prior)", and every projection on the board was a 2025 model wearing
    # a 2026 label. The only way 2026 ever got built was someone typing it into
    # the workflow's dispatch box, which nobody had.
    seasons = [int(args[0])] if args else ALL_HISTORICAL_SEASONS + [CURRENT_SEASON]
    seasons = sorted(dict.fromkeys(seasons))

    fingerprint = _code_fingerprint()
    manifest = _read_manifest()
    print(f"metric code fingerprint {fingerprint}")

    for season in seasons:
        out_path = DATA_DIR / f"team_metrics_{season}.parquet"
        # A finished season is immutable, so caching it is right. The CURRENT
        # season gains games every week, so serving it from cache would freeze
        # it at whatever week it was first built -- the same bug one layer down,
        # and it would have bitten the moment the line above was fixed.
        stale_ok = season != CURRENT_SEASON and not force
        # ...and immutable data is not enough. The cache must also have been
        # built by the code now running. See CACHE_MANIFEST above for what
        # this missed for four months.
        cached_fp = manifest.get(str(season), {}).get("fingerprint")
        if stale_ok and cached_fp != fingerprint:
            stale_ok = False
            print(f"{season}: cache built by metric code "
                  f"{cached_fp or 'unrecorded'}, now {fingerprint}")
        if out_path.exists() and stale_ok:
            print(f"Skipping {season} — already cached (use --force to recompute)")
            continue
        elif out_path.exists():
            why = ("--force" if force
                   else f"{season} is in progress" if season == CURRENT_SEASON
                   else "metric code changed")
            print(f"{why}: recomputing {season} (deleting cached file)")
            out_path.unlink()

        try:
            df = build_team_metrics_for_season(season)
        except SeasonNotPlayedYet as e:
            # Asking for the current season before week 1 is a normal thing to
            # do, not an error. Skip it and carry on with the seasons that do
            # exist, so the upload step still runs.
            print(f"  {e} — skipping. Until it is played, the model correctly "
                  f"carries prior-season strength.")
            continue
        if df.empty:
            # Play-by-play exists but not enough of it: one Thursday game gives
            # every team at most a single row, and the rolling windows need
            # more than that to emit anything. Treat it exactly like an
            # unplayed season -- and do NOT save the empty frame, or the next
            # run finds the file, skips the rebuild, and stays empty forever.
            print(f"  {season}: play-by-play exists but too little to roll a "
                  f"window yet — skipping until more games are in.")
            continue
        df.to_parquet(out_path, index=False)
        print(f"  Saved -> {out_path}")
        # Recorded per season, not once at the end, so a run that dies partway
        # leaves every finished season verifiable. A file written without its
        # manifest entry is recomputed next time, which is the safe direction.
        manifest[str(season)] = {
            "fingerprint": fingerprint,
            "rows": int(len(df)),
            "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        _write_manifest(manifest)

    combined_path = DATA_DIR / "team_metrics_all.parquet"
    before = _combined_seasons(combined_path)

    # Assembled from EVERY per-season file on disk, never from the seasons this
    # invocation happened to touch. The old pd.concat(all_frames) meant
    # `compute_metrics.py 2026` REPLACED the nine-season training file with a
    # one-season one, silently. Not hypothetical: on 2026-12-08
    # team_metrics_all.parquet held 128 rows -- 2026 through week 5 -- written
    # by a single-season run on 2026-10-08, and build_dataset.py,
    # calibrate_metric_blend.py, calibrate_prior_trust.py and
    # upload_metrics_to_supabase.py all read that file.
    #
    # CI behaviour is unchanged: a runner starts with an empty data/, so a
    # single-season CI run still finds exactly that one file on disk and the
    # upload step still uploads exactly that season.
    frames, have = [], []
    for s in sorted(dict.fromkeys(ALL_HISTORICAL_SEASONS + [CURRENT_SEASON])):
        f = DATA_DIR / f"team_metrics_{s}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
            have.append(s)

    if not frames:
        print("\nNo per-season files on disk. Nothing written.")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(combined_path, index=False)
    print(f"\nCombined {len(have)} season(s) "
          f"{have[0]}-{have[-1]}: {len(combined):,} rows -> {combined_path.name}")

    # Shrinking is the signature of the clobber above. It can be legitimate --
    # a per-season file deleted on purpose -- so say so loudly rather than
    # abort, but never let it pass unremarked.
    lost = sorted(set(before) - set(have))
    if lost:
        print(f"  WARNING: {combined_path.name} covered "
              f"{', '.join(str(s) for s in lost)} before this run and no "
              f"longer does.")

    # Quick sanity check
    print("\nSample (KC, 2023, week 5):")
    sample = combined[(combined["team"] == "KC") & (combined["season"] == 2023) & (combined["week"] == 5)]
    if not sample.empty:
        print(sample[["team", "season", "week", "epa_per_play_off_L4", "epa_per_play_def_L4"]].to_string(index=False))


if __name__ == "__main__":
    main()
