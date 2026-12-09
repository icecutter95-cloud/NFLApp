"""
NFL 2026: the record by how far the line moved toward our side.

The plain matrix -- market x (official pick / not) x degree of movement. No
pricing, no execution, no shopping: every bet is graded at the OPENER, the
number the model was frozen against, and the question is only "what is the
record when the line moved N points toward the side we were on".

MOVEMENT means open -> close, toward our side (clv_tracking.clv_points, which
is already sign-adjusted: for a home or under pick it is open - close, and for
away or over it is close - open). That is the FULL move, closing line
included, so it is not a filter anyone could have bet on in advance. That is
deliberate here -- see nfl_confirmation_backtest.py for the version that
charges you a real price. This file answers the descriptive question.

OFFICIAL PICK means clv_tracking.qualifies -- the gate the app presents:
|residual_pred| >= 1.5 for spreads, |predicted_movement| >= 1.25 for totals.

WHAT IS COUNTED
The 258 graded picks whose predicted_at is at or before kickoff. The 128
backfilled rows (weeks 1-4, all stamped 2026-10-08, generated after those
games finished) are excluded -- they win at 57.0% against 48.4% for real
picks, so no split over them means anything.

Usage:
    python scripts/nfl_record_by_movement.py
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from season_record import BREAK_EVEN, VIG_RETURN

INF = float("inf")
EDGES = [(-INF, -3), (-3, -1.5), (-1.5, -0.5), (-0.5, 0.5),
         (0.5, 1.5), (1.5, 3), (3, INF)]


def label(lo, hi):
    if lo == -INF:
        return f"{hi:+.1f} or worse"
    if hi == INF:
        return f"{lo:+.1f} and better"
    return f"{lo:+.1f} to {hi:+.1f}"


def rec(g):
    """W-L-P, win rate, ROI for one group."""
    w = int((g.result == "win").sum())
    l = int((g.result == "loss").sum())
    p = int((g.result == "push").sum())
    if w + l == 0:
        return f"{'--':>22}"
    rate = w / (w + l)
    roi = (w * VIG_RETURN - l) / (w + l)
    wl = f"{w}-{l}" + (f"-{p}" if p else "")
    return f"{wl:>9} {rate:>5.1%} {roi:>+6.1%}"


def load():
    d = pd.DataFrame(fetch_all("clv_tracking"))
    d = d[d.bet_type.isin(["spread", "total"])].copy()
    d["kick"] = ts(d.commence_time)
    d["pred"] = ts(d.predicted_at)
    d = d[d.result.isin(["win", "loss", "push"]) & d.predicted_side.notna()]
    d = d[d.pred <= d.kick].copy()
    d["pick"] = d.qualifies == True          # noqa: E712
    d["move"] = d.clv_points
    return d


def block(d, bt):
    sub = d[d.bet_type == bt]
    print()
    print(f"  {bt.upper()}S")
    print(f"  {'line moved toward us':<22} "
          f"{'OFFICIAL PICKS':^22} {'NOT PICKS':^22}")
    print(f"  {'':<22} {'W-L':>9} {'rate':>5} {'ROI':>6} "
          f"{'W-L':>9} {'rate':>5} {'ROI':>6}")
    for lo, hi in EDGES:
        m = sub[(sub.move >= lo) & (sub.move < hi)]
        print(f"  {label(lo, hi):<22} {rec(m[m.pick])} {rec(m[~m.pick])}")
    print(f"  {'-' * 68}")
    print(f"  {'ALL':<22} {rec(sub[sub.pick])} {rec(sub[~sub.pick])}")
    print()
    print(f"  cumulative ({bt}s)")
    for t in (0.5, 1.5, 2.0, 3.0):
        m = sub[sub.move >= t]
        print(f"  {'moved >= ' + format(t, '+.1f'):<22} "
              f"{rec(m[m.pick])} {rec(m[~m.pick])}")
    for t in (-0.5, -1.5):
        m = sub[sub.move <= t]
        print(f"  {'moved <= ' + format(t, '+.1f'):<22} "
              f"{rec(m[m.pick])} {rec(m[~m.pick])}")


def main():
    d = load()
    print("=" * 74)
    print("NFL 2026 -- RECORD BY LINE MOVEMENT TOWARD OUR SIDE")
    print("=" * 74)
    print(f"  {len(d)} graded pre-kickoff picks, weeks "
          f"{int(d.week.min())}-{int(d.week.max())}  |  "
          f"{int(d.pick.sum())} official, {int((~d.pick).sum())} not")
    print(f"  graded at the OPENER; movement is open -> close, toward us")
    print(f"  break-even at -110 is {BREAK_EVEN:.2%}")
    for bt in ("spread", "total"):
        block(d, bt)
    print()
    print("  BOTH MARKETS COMBINED")
    print(f"  {'line moved toward us':<22} "
          f"{'OFFICIAL PICKS':^22} {'NOT PICKS':^22}")
    print(f"  {'':<22} {'W-L':>9} {'rate':>5} {'ROI':>6} "
          f"{'W-L':>9} {'rate':>5} {'ROI':>6}")
    for lo, hi in EDGES:
        m = d[(d.move >= lo) & (d.move < hi)]
        print(f"  {label(lo, hi):<22} {rec(m[m.pick])} {rec(m[~m.pick])}")
    print(f"  {'-' * 68}")
    print(f"  {'ALL':<22} {rec(d[d.pick])} {rec(d[~d.pick])}")


if __name__ == "__main__":
    main()
