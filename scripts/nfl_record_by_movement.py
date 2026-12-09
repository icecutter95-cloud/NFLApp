"""
NFL 2026: the record by how far the line moved toward our side.

The plain matrix -- market x (official pick / not) x degree of movement. No
pricing, no execution, no shopping: every bet is graded at the OPENER, the
number the model was frozen against, and the question is only "what is the
record when the line moved N points toward the side we were on".

TWO MEASURES OF "THE LINE MOVED TOWARD US", REPORTED SIDE BY SIDE

  ENDPOINT      clv_tracking.clv_points: close - open, sign-adjusted (for a
                home or under pick it is open - close, for away or over it is
                close - open). TWO ENDPOINTS ONLY -- the path is ignored, so a
                line that ran 5 points our way and came all the way back
                counts as zero. Not knowable until the game starts.
  EVER TOUCHED  the PEAK of the same quantity over every pre-kickoff
                line_history snapshot. Observable live, so a filter could
                actually have fired on it.

The two populations differ a lot, which is the reason both columns exist. At
+1.5: 148 picks ever touched it, 114 held it to the close, and the 34 that
gave it back went 11-23 (32.4%) against 76-38 (66.7%) for the ones that held.
Mean peak is +2.91 against mean closing CLV of +0.93, and the peak exceeds
the close on 74% of picks. The gap between the two columns is the lookahead
premium: roughly 8 points of win rate at +1.5 is knowing how it ended.

Neither column is adjusted for the price you would have paid to act on it --
see nfl_confirmation_backtest.py for that. This file is descriptive.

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


def cell(g):
    """Compact W-L + rate, for the four-column dual table."""
    w = int((g.result == "win").sum())
    l = int((g.result == "loss").sum())
    if w + l == 0:
        return f"{'--':>14}"
    return f"{(str(w) + '-' + str(l)):>8} {w / (w + l):>5.1%}"


def attach_peak(d):
    """Peak pre-kickoff movement toward us, from the opener.

    Joined on the team pair with kickoff within a day, the way clv_tracking
    joins it, because line_history.game_id and line_predictions.game_id do
    not always agree.
    """
    lh = pd.DataFrame(fetch_all(
        "line_history",
        columns="home_team,away_team,commence_time,recorded_at,spread_home,"
                "total"))
    lh["rec"] = ts(lh.recorded_at)
    lh["ck"] = ts(lh.commence_time)
    lh = lh.dropna(subset=["rec", "ck"])

    cols = ["game_id", "bet_type", "home_team", "away_team", "kick",
            "open_line", "toward"]
    m = d[cols].merge(lh, on=["home_team", "away_team"], suffixes=("", "_lh"))
    m = m[(m.ck - m.kick).abs() <= pd.Timedelta(days=1)]
    m = m[m.rec <= m.kick]
    m["lvl"] = np.where(m.bet_type == "spread", m.spread_home, m.total)
    m = m.dropna(subset=["lvl"])
    m["mv"] = (m.lvl - m.open_line) * m.toward
    peak = m.groupby(["game_id", "bet_type"]).mv.max().rename("peak")
    return d.merge(peak, on=["game_id", "bet_type"], how="left")


def load():
    d = pd.DataFrame(fetch_all("clv_tracking"))
    d = d[d.bet_type.isin(["spread", "total"])].copy()
    d["kick"] = ts(d.commence_time)
    d["pred"] = ts(d.predicted_at)
    d = d[d.result.isin(["win", "loss", "push"]) & d.predicted_side.notna()]
    d = d[d.pred <= d.kick].copy()
    d["pick"] = d.qualifies == True          # noqa: E712
    d["move"] = d.clv_points
    d["toward"] = np.where(d.predicted_side.isin(["home", "under"]),
                           -1.0, 1.0)
    return attach_peak(d)


def dual(sub, tag):
    """Cumulative thresholds, endpoint and ever-touched side by side."""
    print()
    print(f"  CUMULATIVE, BOTH MEASURES{tag}")
    print(f"  {'':<24} {'ENDPOINT (open->close)':^29} "
          f"{'EVER TOUCHED (pre-kickoff)':^29}")
    print(f"  {'threshold':<24} {'picks':^14} {'not picks':^14} "
          f"{'picks':^14} {'not picks':^14}")
    for t in (0.5, 1.5, 2.0, 3.0):
        e = sub[sub.move >= t]
        v = sub[sub.peak >= t]
        lab = f">= {t:+.1f} toward us"
        print(f"  {lab:<24} {cell(e[e.pick])} {cell(e[~e.pick])} "
              f"{cell(v[v.pick])} {cell(v[~v.pick])}")
    print(f"  {'':<24} {'-' * 29} {'-' * 29}")
    # only meaningful on the touched side: reached it, then lost it by close
    for t in (1.5, 3.0):
        gb = sub[(sub.peak >= t) & (sub.move < t)]
        lab = f"touched {t:+.1f}, gave back"
        print(f"  {lab:<24} {'':^29} "
              f"{cell(gb[gb.pick])} {cell(gb[~gb.pick])}")
    # only meaningful on the endpoint side: closed against us
    for t in (-0.5, -1.5):
        a = sub[sub.move <= t]
        lab = f"<= {t:+.1f} (against us)"
        print(f"  {lab:<24} {cell(a[a.pick])} {cell(a[~a.pick])}")
    never = sub[sub.peak <= 0]
    print(f"  {'never moved our way':<24} {'':^29} "
          f"{cell(never[never.pick])} {cell(never[~never.pick])}")


def block(d, bt):
    sub = d[d.bet_type == bt]
    print()
    print(f"  {bt.upper()}S")
    print(f"  {'line moved toward us':<22} "
          f"{'OFFICIAL PICKS':^22} {'NOT PICKS':^22}")
    print(f"  {'(endpoint, open->close)':<22} {'W-L':>9} {'rate':>5} "
          f"{'ROI':>6} {'W-L':>9} {'rate':>5} {'ROI':>6}")
    for lo, hi in EDGES:
        m = sub[(sub.move >= lo) & (sub.move < hi)]
        print(f"  {label(lo, hi):<22} {rec(m[m.pick])} {rec(m[~m.pick])}")
    print(f"  {'-' * 68}")
    print(f"  {'ALL':<22} {rec(sub[sub.pick])} {rec(sub[~sub.pick])}")
    dual(sub, f" -- {bt.upper()}S")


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
    dual(d, " -- BOTH MARKETS")
    print()
    print("  Columns differ because ENDPOINT needs the close and EVER TOUCHED")
    print("  does not. The gap between them is the lookahead premium.")
    print(f"  peak coverage: {d.peak.notna().mean():.0%} of picks have "
          f"line history; mean peak {d.peak.mean():+.2f} vs mean "
          f"endpoint {d.move.mean():+.2f}")


if __name__ == "__main__":
    main()
