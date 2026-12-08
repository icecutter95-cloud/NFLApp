"""
Phase 1 — Step 2: Snapshot historical closing lines to disk.

DESPITE THE NAME, NOTHING HERE TOUCHES PRO-FOOTBALL-REFERENCE. It calls
nfl_data_py's import_schedules() -- the same call build_dataset.py makes for
its primary line source -- and renames spread_line -> pfr_spread_home,
total_line -> pfr_total. PFR blocks bots, which is why it was never scraped.
The file name and the pfr_ prefix are leftovers from a plan that was dropped,
kept because the artifact is referenced by that name.

So this is NOT an independent second source, and build_dataset's "fallback"
could never rescue a row: whenever the primary was null, the "fallback" was
null in the same row, from the same call. Measured 2026-12-08 --
spread_line == pfr_spread_home in 1,942 of 1,942 joined rows, max abs
difference 0.000000, 0 rows rescued in any season ever.

What it IS, and the only reason to keep it: an on-disk SNAPSHOT of nflverse's
own closing lines. If import_schedules stops returning the columns -- which
is not hypothetical, habitatring 404'd out from under this project on
2026-11-28 -- build_dataset falls back to this file and still has lines for
the seasons it holds. That is a cache against an outage, not a second
opinion, and it is only worth what it covers: it held 2018-2024 and not 2025
until 2026-12-08, so the backstop had a season-sized hole in it and nothing
said so.

Output: data/pfr_lines_all.parquet  (the name build_dataset.py looks for)

Usage:
    python scrape_pfr_lines.py              # all historical seasons
    python scrape_pfr_lines.py 2022         # single year
"""

import sys
import pandas as pd
import nfl_data_py as nfl
# habitatring.com, the only schedule URL nfl-data-py 0.3.3 knows, began
# returning 404 on 2026-11-28. See scripts/nfl_schedule.py.
from nfl_schedule import import_schedules

from config import DATA_DIR, ALL_HISTORICAL_SEASONS

# nfl_data_py team abbrevs already match what the rest of the pipeline uses
# No mapping needed.


def pull_lines_for_seasons(seasons: list) -> pd.DataFrame:
    print(f"Pulling schedules + lines for seasons: {seasons}")
    sched = import_schedules(seasons)

    keep = [
        "season", "week", "game_id", "home_team", "away_team",
        "gameday", "game_type",
        "spread_line", "total_line",
        "home_score", "away_score",
    ]
    cols = [c for c in keep if c in sched.columns]
    df = sched[cols].copy()

    # Rename to match the column names build_dataset.py expects from this file
    df = df.rename(columns={
        "spread_line": "pfr_spread_home",
        "total_line":  "pfr_total",
    })

    # Regular season only (weeks 1–18)
    # Keep playoffs too so build_dataset can choose
    df = df[df["week"].notna()].copy()

    coverage = df["pfr_spread_home"].notna().mean() * 100
    print(f"  {len(df)} games loaded, spread coverage: {coverage:.1f}%")
    return df


def main():
    seasons = [int(sys.argv[1])] if len(sys.argv) > 1 else ALL_HISTORICAL_SEASONS

    out_all = DATA_DIR / "pfr_lines_all.parquet"

    for season in seasons:
        out_path = DATA_DIR / f"pfr_lines_{season}.parquet"
        if out_path.exists():
            print(f"Skipping {season} — cached")
            continue

        df = pull_lines_for_seasons([season])
        df.to_parquet(out_path, index=False)
        print(f"  Saved -> {out_path.name}")

    # Assembled from EVERY per-season file on disk, not from the seasons this
    # invocation touched. The old pd.concat over this run's frames meant
    # `scrape_pfr_lines.py 2025` would have REPLACED the whole snapshot with
    # one season -- the same defect fixed in compute_metrics.py on 2026-12-08,
    # and the reason the file build_dataset reads must never be built from a
    # partial run.
    before = []
    if out_all.exists():
        try:
            before = sorted(int(s) for s in
                            pd.read_parquet(out_all, columns=["season"])
                            .season.unique())
        except Exception:
            before = []

    frames, have = [], []
    for s in ALL_HISTORICAL_SEASONS:
        f = DATA_DIR / f"pfr_lines_{s}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))
            have.append(s)

    if not frames:
        print("\nNo per-season files on disk. Nothing written.")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(out_all, index=False)
    print(f"\nAll seasons: {len(combined)} games -> {out_all.name}")

    # A backstop is worth exactly what it covers, so name the gaps. The file
    # sat on 2018-2024 while ALL_HISTORICAL_SEASONS had moved to 2018-2025,
    # and nothing anywhere said the 2025 backstop was missing.
    gaps = [s for s in ALL_HISTORICAL_SEASONS if s not in have]
    if gaps:
        print(f"  WARNING: no snapshot for "
              f"{', '.join(str(s) for s in gaps)} — build_dataset has no "
              f"line backstop for those seasons")

    # A season in the old combined file with no per-season file behind it
    # would silently vanish from the backstop. Legitimate if someone deleted
    # it on purpose; never silent either way.
    lost = sorted(set(before) - set(have))
    if lost:
        print(f"  WARNING: {out_all.name} covered "
              f"{', '.join(str(s) for s in lost)} before this run and no "
              f"longer does")

    # Coverage by season
    print("\nSpread coverage by season:")
    cov = (combined.groupby("season")["pfr_spread_home"]
           .apply(lambda x: f"{x.notna().sum()}/{len(x)}")
           .reset_index()
           .rename(columns={"pfr_spread_home": "coverage"}))
    print(cov.to_string(index=False))


if __name__ == "__main__":
    main()
