"""
nfl_data_py.import_schedules(), against a source that still exists.

WHAT BROKE, 2026-11-28
nfl-data-py==0.3.3 reads the schedule from one hardcoded URL:

    scheds = pandas.read_csv(r'http://www.habitatring.com/games.csv')
    scheds = scheds[scheds['season'].isin(years)]
    return scheds

That is the whole function. Between 04:00 and 08:13 UTC on 2026-11-28 that
host began returning 404, and since eleven call sites across eight scripts go
through it, most of the NFL pipeline stopped: log-clv failed outright, and the
NFL splits step in collect-splits.yml crashed inside a continue-on-error, so
the workflow kept reporting success while nfl_public_splits took no row after
04:00 (the local .bat's last good run).

The file itself is Lee Sharpe's nfldata, and habitatring was only ever one
host for it. The nflverse repository is the canonical copy and is live, with
the same schema -- game_id, season, game_type, week, gameday, home_team,
away_team, spread_line, total_line, result, total, old_game_id, gsis.

WHY A HELPER AND NOT A LIBRARY UPGRADE
Repointing one URL is the whole fix. Upgrading nfl-data-py, or moving to
nflreadpy, changes behaviour across every NFL script to cure a dead hostname,
and the NFL spread rule is the only validated edge in the project. This is
also deliberately NOT a monkeypatch of nfl.import_schedules: code that calls
the library directly should not get a different function than it asked for.
Call sites import this instead, explicitly.

LOUD, NOT SILENT
Every failure here raises. The recurring bug in this project is a data source
that quietly returns nothing -- three dead crons in one week, a 1000-row
PostgREST cap that hid 58 games, this very outage reporting success for six
hours. An empty or malformed schedule now stops the run instead of letting a
caller infer "no games this week".
"""

import io

import pandas as pd
import requests

# Canonical nflverse copy of the same file habitatring served.
URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# Columns the eleven call sites rely on between them. Checked on every load so
# that a schema change upstream is an error here rather than a KeyError or, far
# worse, a silently absent column somewhere downstream.
REQUIRED = ("game_id", "season", "game_type", "week", "gameday",
            "home_team", "away_team")

# One download per process. The library re-read the CSV on every call, and
# score_week.py alone calls it three times; the file is ~2.2 MB.
_cache = None


def _load() -> pd.DataFrame:
    global _cache
    if _cache is not None:
        return _cache
    try:
        r = requests.get(URL, timeout=60)
    except requests.RequestException as e:
        raise RuntimeError(f"schedule fetch failed: {URL}: {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"schedule fetch returned HTTP {r.status_code}: {URL}")
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise RuntimeError(f"schedule is missing {missing}: {URL}")
    if df.empty:
        raise RuntimeError(f"schedule is empty: {URL}")
    _cache = df
    return df


def import_schedules(years) -> pd.DataFrame:
    """Every scheduled game for `years`. Drop-in for nfl.import_schedules.

    Same signature, same validation and the same returned frame as
    nfl-data-py 0.3.3, which is why call sites need no other change.
    """
    if not isinstance(years, (list, range)):
        raise ValueError("Input must be list or range.")
    years = list(years)
    if not years:
        raise ValueError("No years requested.")
    if min(years) < 1999:
        raise ValueError("Data not available before 1999.")

    df = _load()
    out = df[df["season"].isin(years)]
    if out.empty:
        # A season with no rows means the wrong file or a season that has not
        # been published, not "no games". Either way the caller cannot tell a
        # genuinely empty week from a broken source, so refuse to be the one
        # that decides.
        raise RuntimeError(
            f"schedule has no rows for {years} (source has "
            f"{int(df['season'].min())}-{int(df['season'].max())}): {URL}")
    return out
