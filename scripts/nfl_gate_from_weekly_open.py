"""
The >=1.5 movement gate, re-measured from the REAL weekly opener.

WHY THIS EXISTS
nfl_record_by_movement.py measures movement from open_line. For weeks 7-13 of
2026 that is an offseason placeholder 43-85 days old (see the drift table in
log_clv_predictions.py), so 42% of picks showed >= 1.5 points of "movement"
before the weekly market existed. Its headline cell -- official picks that
ever touched +1.5, 35-16, 68.6% -- is therefore measuring a stale sheet being
replaced by a real price as much as it measures the market agreeing with us.

This file removes that contamination the only way the historical data allows:
by changing the BASELINE rather than the picks. Movement is measured from the
weekly opener -- the first line_history snapshot inside WEEKLY_OPEN_WINDOW_DAYS
of kickoff, exactly how fetch_historical_lines.py builds week_open_spread_home
for training -- and every pick is REGRADED at that line, which is a real price
available a mean 9.8 days before kickoff.

WHAT THIS CAN AND CANNOT SAY
The SIDE is left exactly as logged. It was chosen by a model fed the
placeholder, so these are not the picks a correctly-fed model would have made.
Re-predicting is not possible for these weeks: injury_flags is
delete-and-insert with no history, so a reconstruction would stamp a pick with
injuries that did not exist at the opener (the wall rebuild_predictions_v2.py
documented). So this answers:

    for the sides we actually took, does real market movement from a real
    opener predict wins?

and NOT "what would the fixed logger have produced?". That question needs
week 16 of 2026 onward, where line_recorded_at is non-null.

THE RESULT, MEASURED 2026-12-09 (n=258 graded pre-kickoff, weeks 5-13)
                                          W-L     rate        p(>BE)
    from the PLACEHOLDER, touched +1.5   28-10   73.7%        0.006
    from the WEEKLY OPENER, touched +1.5 18-10   64.3%        0.142
    from the WEEKLY OPENER, did not      28-32   46.7%        0.845
    within official picks, Fisher                             0.170

The gate survives in DIRECTION -- 64.3% against 46.7% is a 17.6-point spread
-- but not in SIGNIFICANCE. p goes 0.006 -> 0.142, and the within-gated
Fisher test that read 0.002 off the placeholder reads 0.170 here. The
threshold plateau also disappears: it tops out around +1.5 to +2.0 and falls
back to 53.8% by +3.0, which is the shape of noise rather than of an effect.

So the confidence stated in nfl_record_by_movement.py's own confidence()
section is largely an artifact of the placeholder baseline. Nothing here says
the signal is absent; it says this sample cannot distinguish it from chance
once the contaminated baseline is removed.

Usage:
    python scripts/nfl_gate_from_weekly_open.py
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from season_record import BREAK_EVEN, VIG_RETURN
from nfl_confirmation_backtest import grade

WINDOW = 10        # must match WEEKLY_OPEN_WINDOW_DAYS in the training builder


def load():
    d = pd.DataFrame(fetch_all("clv_tracking"))
    d = d[d.bet_type.isin(["spread", "total"]) & d.predicted_side.notna()].copy()
    d["kick"] = ts(d.commence_time)
    d["pred"] = ts(d.predicted_at)
    d = d[d.result.isin(["win", "loss", "push"]) & (d.pred <= d.kick)].copy()
    d["toward"] = np.where(d.predicted_side.isin(["home", "under"]), -1.0, 1.0)
    d["pick"] = d.qualifies == True          # noqa: E712

    lh = pd.DataFrame(fetch_all(
        "line_history",
        columns="home_team,away_team,commence_time,recorded_at,spread_home,"
                "total"))
    lh["rec"] = ts(lh.recorded_at)
    lh["ck"] = ts(lh.commence_time)
    lh = lh.dropna(subset=["rec", "ck"])

    m = d[["game_id", "bet_type", "home_team", "away_team", "kick",
           "toward"]].merge(lh, on=["home_team", "away_team"],
                            suffixes=("", "_l"))
    m = m[(m.ck - m.kick).abs() <= pd.Timedelta(days=1)]
    m["lvl"] = np.where(m.bet_type == "spread", m.spread_home, m.total)
    m = m.dropna(subset=["lvl"])
    m["db"] = (m.kick - m.rec).dt.total_seconds() / 86400
    m = m[(m.db >= 0) & (m.db <= WINDOW)].sort_values("rec")

    wo = (m.groupby(["game_id", "bet_type"]).head(1)
          [["game_id", "bet_type", "lvl", "db"]]
          .rename(columns={"lvl": "wk_open", "db": "wk_open_db"}))
    mv = m.merge(wo, on=["game_id", "bet_type"])
    mv["rel"] = (mv.lvl - mv.wk_open) * mv.toward
    peak = mv.groupby(["game_id", "bet_type"]).rel.max().rename("peak_wk")
    close = (mv.groupby(["game_id", "bet_type"])
             .apply(lambda g: (g.lvl.iloc[-1] - g.wk_open.iloc[0])
                    * g.toward.iloc[0])
             .rename("close_wk"))

    d = (d.merge(wo, on=["game_id", "bet_type"], how="inner")
          .merge(peak, on=["game_id", "bet_type"], how="left")
          .merge(close, on=["game_id", "bet_type"], how="left"))
    d["result_wk"] = grade(d.bet_type.values,
                           d.wk_open.values.astype(float),
                           d.home_score.values, d.away_score.values,
                           d.predicted_side.values).values
    return attach_splits(d)


def attach_splits(d):
    """Last PRE-kickoff ticket/money split per market, on our side.

    Same convention as season_record.splits_joined: for totals the OVER sits
    in the home_* columns. Coverage is partial and is printed rather than
    assumed -- a split cell with no reading is reported as "(no split)", never
    silently folded into a bucket.
    """
    sp = pd.DataFrame(fetch_all("nfl_public_splits"))
    if sp.empty:
        return d.assign(our_tix=np.nan, our_money=np.nan, mt_gap=np.nan)
    sp["c"] = ts(sp.captured_at)
    m = sp.merge(d[["game_id", "bet_type", "kick"]],
                 on=["game_id", "bet_type"], how="inner")
    m = m[m.c < m.kick]
    cols = ["game_id", "bet_type", "home_bets_pct", "away_bets_pct",
            "home_money_pct", "away_money_pct"]
    cols = [c for c in cols if c in m.columns]
    last = m.sort_values("c").groupby(["game_id", "bet_type"]).tail(1)[cols]
    d = d.merge(last, on=["game_id", "bet_type"], how="left")
    ours = d.predicted_side.isin(["home", "over"])
    d["our_tix"] = np.where(ours, d.home_bets_pct, d.away_bets_pct)
    d["our_money"] = (np.where(ours, d.home_money_pct, d.away_money_pct)
                      if "home_money_pct" in d.columns else np.nan)
    d["mt_gap"] = d.our_money - d.our_tix
    return d


def row(g, label, col="result_wk", indent=4):
    w = int((g[col] == "win").sum())
    l = int((g[col] == "loss").sum())
    pad = " " * indent
    if w + l == 0:
        print(f"{pad}{label:<32} --")
        return
    n, r, z = w + l, w / (w + l), 1.96
    den = 1 + z * z / n
    c = (r + z * z / (2 * n)) / den
    h = z * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n)) / den
    p = binomtest(w, n, BREAK_EVEN, alternative="greater").pvalue
    pu = int((g[col] == "push").sum())
    wl = f"{w}-{l}" + (f"-{pu}" if pu else "")
    roi = (w * VIG_RETURN - l) / n
    print(f"{pad}{label:<32} {wl:>10} {r:>6.1%} {roi:>+7.1%} "
          f"{w * VIG_RETURN - l:>+6.1f}u  "
          f"[{c-h:>5.1%},{c+h:>5.1%}] p={p:.3f}")


def pooled(d):
    """The gate ignoring the model's own filter."""
    print()
    print("=" * 78)
    print("POOLED -- official picks and non-picks together")
    print("=" * 78)
    print("  The gate did not add discrimination inside the moved arm, it")
    print("  mostly shrank the sample, so this is the better-powered view.")
    row(d[d.peak_wk >= 1.5], "touched +1.5 (POOLED)")
    row(d[d.peak_wk < 1.5], "did NOT reach +1.5 (POOLED)")
    row(d, "everything (POOLED)")
    print()
    print("    the two halves of that moved arm:")
    row(d[(d.peak_wk >= 1.5) & d.pick], "of which official picks", indent=6)
    row(d[(d.peak_wk >= 1.5) & ~d.pick], "of which NON-picks", indent=6)

    a = [int(((d.peak_wk >= 1.5) & (d.result_wk == "win")).sum()),
         int(((d.peak_wk >= 1.5) & (d.result_wk == "loss")).sum())]
    b = [int(((d.peak_wk < 1.5) & (d.result_wk == "win")).sum()),
         int(((d.peak_wk < 1.5) & (d.result_wk == "loss")).sum())]
    print()
    print(f"    POOLED moved {a[0]}-{a[1]} vs did not {b[0]}-{b[1]}"
          f"   Fisher p={fisher_exact([a, b])[1]:.4f}")
    print("    (the official-picks-only version reads p=0.170 on n=28)")

    print()
    print("  POOLED LADDER -- monotone here, unlike the gated version")
    for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        row(d[d.peak_wk >= t], f"peak >= +{t:.1f}", indent=6)

    print()
    print("  POOLED BY MARKET")
    for bt in ("spread", "total"):
        row(d[(d.peak_wk >= 1.5) & (d.bet_type == bt)],
            f"{bt}s, touched +1.5", indent=6)
        row(d[(d.peak_wk < 1.5) & (d.bet_type == bt)],
            f"{bt}s, did NOT reach", indent=6)


def splits(d, bar=1.5):
    """Movement crossed with public betting splits.

    The cell worth caring about is REVERSE LINE MOVEMENT: the line moved
    toward our side while the MINORITY of tickets sat on it. That is the
    classic sharp-money tell and the one combination where the market and
    the public disagree.
    """
    print()
    print("=" * 78)
    print(f"MOVEMENT x BETTING SPLITS   (movement bar = +{bar:.1f})")
    print("=" * 78)
    cov = d.our_tix.notna().mean()
    print(f"  ticket splits on {cov:.0%} of {len(d)} picks "
          f"({int(d.our_tix.notna().sum())} rows); money% on "
          f"{d.our_money.notna().mean():.0%}")
    print("  cells with no reading are reported, never folded into a bucket")

    g = d[d.our_tix.notna()].copy()
    moved = g.peak_wk >= bar
    minority = g.our_tix < 50

    print()
    print("  THE 2x2 -- movement against public tickets (POOLED)")
    row(g[moved & minority], f"RLM: moved +{bar:.1f}, tix < 50%")
    row(g[moved & ~minority], f"moved +{bar:.1f}, tix >= 50%")
    row(g[~moved & minority], "no move, tix < 50%")
    row(g[~moved & ~minority], "no move, tix >= 50%")
    row(d[d.our_tix.isna()], "(no split reading)")

    print()
    print("  RLM SPLIT BY THE MODEL GATE")
    row(g[moved & minority & g.pick], "RLM + official pick", indent=6)
    row(g[moved & minority & ~g.pick], "RLM + non-pick", indent=6)

    print()
    print("  RLM BY MARKET")
    for bt in ("spread", "total"):
        row(g[moved & minority & (g.bet_type == bt)],
            f"RLM, {bt}s", indent=6)

    print()
    print("  TICKETS ON OUR SIDE -- within the moved arm only")
    for lo, hi in [(0, 35), (35, 45), (45, 55), (55, 65), (65, 101)]:
        row(g[moved & (g.our_tix >= lo) & (g.our_tix < hi)],
            f"moved +{bar:.1f}, tix {lo}-{hi}%", indent=6)

    mg = g[g.mt_gap.notna()]
    print()
    print("  MONEY% MINUS TICKET% on our side (sharp-money proxy)")
    if not len(mg):
        print("    no money% readings available")
        return
    for lo, hi, lab in [(-100, -5, "money < tickets"),
                        (-5, 5, "money ~= tickets"),
                        (5, 100, "money > tickets")]:
        row(mg[(mg.mt_gap >= lo) & (mg.mt_gap < hi)],
            f"{lab} ({lo:+d} to {hi:+d})", indent=6)
    print()
    print("    crossed with movement:")
    row(mg[(mg.peak_wk >= bar) & (mg.mt_gap > 5)],
        f"moved +{bar:.1f} AND money > tix", indent=6)
    row(mg[(mg.peak_wk >= bar) & (mg.mt_gap <= 5)],
        f"moved +{bar:.1f}, money not > tix", indent=6)


def main():
    d = load()
    pk, nq = d[d.pick], d[~d.pick]
    print("=" * 78)
    print("NFL 2026 -- THE >=1.5 GATE, MEASURED FROM THE REAL WEEKLY OPENER")
    print("=" * 78)
    print(f"  {len(d)} graded pre-kickoff picks, weeks "
          f"{int(d.week.min())}-{int(d.week.max())}; weekly opener lands a "
          f"mean {d.wk_open_db.mean():.1f}d before kickoff")
    print(f"  ALL ROWS REGRADED AT THE WEEKLY OPENER, a real price. "
          f"break-even {BREAK_EVEN:.2%}")

    print("\n  OFFICIAL PICKS -- the same gate on two baselines")
    print("    from the PLACEHOLDER (what was published):")
    row(pk[pk.clv_points >= 1.5], "closed >= +1.5", "result", 6)
    print("    from the REAL WEEKLY OPENER:")
    row(pk[pk.peak_wk >= 1.5], "ever touched +1.5", indent=6)
    row(pk[pk.close_wk >= 1.5], "closed >= +1.5", indent=6)
    row(pk[pk.peak_wk < 1.5], "did NOT reach +1.5", indent=6)
    row(pk, "all official picks", indent=6)

    print("\n  NON-PICKS, from the real weekly opener")
    row(nq[nq.peak_wk >= 1.5], "ever touched +1.5", indent=6)
    row(nq[nq.peak_wk < 1.5], "did NOT reach +1.5", indent=6)
    row(nq, "all non-picks", indent=6)

    print("\n  PLATEAU OR NOISE? official picks, from the weekly opener")
    print("  (off the placeholder this was flat 64-70% from +1.0 to +3.0)")
    for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        row(pk[pk.peak_wk >= t], f"peak >= +{t:.1f}", indent=6)

    def cnt(mask):
        return [int((mask & (d.result_wk == "win")).sum()),
                int((mask & (d.result_wk == "loss")).sum())]
    a = cnt(d.pick & (d.peak_wk >= 1.5))
    c = cnt(d.pick & (d.peak_wk < 1.5))
    b = cnt(~d.pick & (d.peak_wk >= 1.5))
    print("\n  IS IT THE MOVEMENT OR THE GATE?")
    print(f"    within official picks: moved {a[0]}-{a[1]} vs did not "
          f"{c[0]}-{c[1]}   Fisher p={fisher_exact([a, c])[1]:.3f}")
    print(f"      (off the placeholder this read p=0.002)")
    print(f"    at the same movement:  gated {a[0]}-{a[1]} vs ungated "
          f"{b[0]}-{b[1]}   Fisher p={fisher_exact([a, b])[1]:.3f}")

    print("\n  POPULATION SHIFT")
    print(f"    reached +1.5 off the placeholder (endpoint): "
          f"{int((d.clv_points >= 1.5).sum())}")
    print(f"    reached +1.5 off the weekly opener (peak):   "
          f"{int((d.peak_wk >= 1.5).sum())}")
    print(f"    mean peak movement from the weekly opener:   "
          f"{d.peak_wk.mean():+.2f}")

    pooled(d)
    for bar in (1.0, 1.5):
        splits(d, bar)


if __name__ == "__main__":
    main()
