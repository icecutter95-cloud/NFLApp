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
from season_record import BREAK_EVEN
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
    print(f"{pad}{label:<32} {(str(w)+'-'+str(l)):>8} {r:>6.1%}  "
          f"95% CI [{c-h:>5.1%},{c+h:>5.1%}]  p(>{BREAK_EVEN:.1%})={p:.3f}")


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


if __name__ == "__main__":
    main()
