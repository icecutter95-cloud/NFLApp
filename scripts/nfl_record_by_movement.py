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

WHERE open_line COMES FROM, AND WHY IT IS USUALLY NOT A WEEKLY OPENER
Measured 2026-12-09, and it governs how any number here should be read. The
odds feed's coverage of a game has a HOLE between 14 and 30 days before
kickoff: across the 86 games kicking 2026-10-20 to 2026-12-01 there are 5,555
snapshots at >60d, 1,796 at 30-60d (only 42 of 86 games), ZERO at 14-30d,
then 8,330 at 7-14d covering all 86 again. The weekly line first appears a
median 11.9 days before kickoff (range 8.2 to 13.2).

The logger freezes a pick 13.4-13.7 days before kickoff from week 8 on --
about 1.7 days BEFORE the weekly line exists. So it cannot price against the
real opener and falls back to the newest thing on record, which is an
offseason lookahead number:

    week   pick made    snapshot used     its age
             (days out)  (days pre-kick)  at pick
     5        2.7          2.8             0.0     <- real, current price
     6        9.7          9.8             0.0     <- real, current price
     7       12.5         43.0            30.5
     8-12    13.4-13.7    49.8 - 77.0     36.3-63.3
    13       13.6         85.1            71.4

Weeks 5-6 are priced against a current line. Weeks 7-13 are priced against a
number 43 to 85 days old. That is not books posting a line 85 days early for
that week -- DraftKings posts FULL-SEASON lookahead lines in the offseason,
the feed captured those continuously, and the pick lands in the dead window
afterward.

WHY THAT UNDERCUTS THE RESULT BELOW
Split the headline cell by whether the opener was a real price:

    fresh opener (wk 5-6),  peak >= +1.5    3-3   50.0%   (n=6)
    stale lookahead (7-13), peak >= +1.5   32-13  71.1%   p=0.008

and mean peak movement is +1.44 fresh against +3.10 stale. A large "move" off
a 60-day-old number is mostly the market ARRIVING at a price, not the market
agreeing with us. 32 of the 35 wins in the headline cell come from stale
weeks, and the fresh arm has six bets -- so there is NO meaningful test here
of whether the signal survives against a real weekly opener. It may; the data
cannot say.

The fix is upstream and cheap: freeze the pick at ~8 days out instead of
~13.6, which the range above says would catch a genuine weekly line on every
game. Until then, read every number below as "priced against a lookahead
number", which is what bet_time_gate.py concluded by a different route.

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
from scipy.stats import binomtest, fisher_exact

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


def wilson(w, n):
    """95% Wilson interval -- honest at these sample sizes, unlike normal."""
    if n == 0:
        return (0.0, 0.0)
    r, z = w / n, 1.96
    den = 1 + z * z / n
    c = (r + z * z / (2 * n)) / den
    h = z * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def stat(g, lab, indent=2):
    """One row with a Wilson interval and one-sided p against break-even."""
    w = int((g.result == "win").sum())
    l = int((g.result == "loss").sum())
    n = w + l
    pad = " " * indent
    if n == 0:
        print(f"{pad}{lab:<32} --")
        return
    lo, hi = wilson(w, n)
    p = binomtest(w, n, BREAK_EVEN, alternative="greater").pvalue
    print(f"{pad}{lab:<32} {w:3d}-{l:<3d} {w/n:6.1%}  "
          f"95% CI [{lo:5.1%},{hi:5.1%}]  p(>{BREAK_EVEN:.1%})={p:.3f}")


def confidence(d):
    """How much of the movement result is real, stated as plainly as it can be.

    Everything here is graded at the OPENER, so it measures the SIGNAL, not a
    bet anyone could place -- nfl_confirmation_backtest.py charges a real
    price and most of the edge does not survive it. Read that before quoting
    any of this as profit.
    """
    pk = d[d.pick]
    print()
    print("=" * 74)
    print("HOW MUCH CONFIDENCE? (signal only -- graded at the opener)")
    print("=" * 74)
    print("  THE HEADLINE CELL -- official picks, observable movement")
    stat(pk[pk.peak >= 1.5], "ever touched +1.5 (observable)", 4)
    stat(pk[pk.move >= 1.5], "closed >= +1.5 (hindsight)", 4)
    stat(pk, "all official picks", 4)
    stat(d[~d.pick], "all non-picks", 4)

    print()
    print("  PLATEAU OR SPIKE? a real effect is flat across the bar")
    print("  (MOVE_BAR = 1.5 pre-dates this analysis; it was not tuned here)")
    for t in (1.0, 1.5, 2.0, 2.5, 3.0):
        stat(pk[pk.peak >= t], f"official, peak >= +{t:.1f}", 4)

    print()
    print("  BY MARKET")
    for bt in ("spread", "total"):
        stat(pk[(pk.bet_type == bt) & (pk.peak >= 1.5)],
             f"official {bt}s, peak >= +1.5", 4)

    print()
    print("  SPLIT-HALF -- the only out-of-sample-ish test available, and it")
    print("  is still the same season and the same model version")
    half = int(d.week.min() + (d.week.max() - d.week.min()) // 2)
    for lab, lo, hi in (("early", d.week.min(), half),
                        ("late", half + 1, d.week.max())):
        s2 = pk[(pk.peak >= 1.5) & pk.week.between(lo, hi)]
        stat(s2, f"peak >= +1.5, weeks {int(lo)}-{int(hi)} ({lab})", 4)

    print()
    print("  WAS THE OPENER A REAL PRICE? (the biggest caveat on all of this)")
    print("  weeks 5-6 were priced against a CURRENT line; from week 7 the")
    print("  logger fires ~1.7d before the weekly line exists, so it prices")
    print("  against a 43-85 day old offseason lookahead number.")
    fr = pk[pk.week <= 6]
    st = pk[pk.week > 6]
    stat(fr[fr.peak >= 1.5], "fresh opener (wk 5-6), peak>=1.5", 4)
    stat(st[st.peak >= 1.5], "stale lookahead (7-13), same", 4)
    print(f"    mean peak movement: fresh {fr.peak.mean():+.2f}, "
          f"stale {st.peak.mean():+.2f}  <- the stale 'move' is largely")
    print("      the market arriving at a price, not agreeing with us")

    print()
    print("  IS IT THE MOVEMENT OR THE GATE?")
    def cnt(mask):
        return [int((mask & (d.result == "win")).sum()),
                int((mask & (d.result == "loss")).sum())]
    a = cnt(d.pick & (d.peak >= 1.5))
    b = cnt(~d.pick & (d.peak >= 1.5))
    c = cnt(d.pick & (d.peak < 1.5))
    print(f"    within official picks: moved {a[0]}-{a[1]} vs "
          f"did not {c[0]}-{c[1]}"
          f"   Fisher p={fisher_exact([a, c])[1]:.3f}")
    print(f"    at the same movement:  gated {a[0]}-{a[1]} vs "
          f"ungated {b[0]}-{b[1]}"
          f"   Fisher p={fisher_exact([a, b])[1]:.3f}")

    print()
    print(f"  SAMPLE: {int(d.pick.sum())} official of {len(d)} graded, weeks "
          f"{int(d.week.min())}-{int(d.week.max())}, model "
          f"{'/'.join(sorted(d.model_version.dropna().unique()))}")
    print("  Many cells were examined to find these; strict Bonferroni over")
    print("  ~16 cumulative tests would want p<0.003. The plateau and the")
    print("  split-half agreement carry more weight than any single p-value.")
    print()
    print("  *** AND READ nfl_gate_from_weekly_open.py BEFORE TRUSTING ANY")
    print("  *** OF THE ABOVE. Measured from the REAL weekly opener instead")
    print("  *** of the lookahead placeholder, this cell falls from 73.7% to")
    print("  *** 64.3% (18-10, p=0.142), the within-gated Fisher test from")
    print("  *** p=0.002 to p=0.170, and the plateau disappears. The gate")
    print("  *** survives in direction, not in significance.")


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
    confidence(d)


if __name__ == "__main__":
    main()
