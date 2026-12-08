"""
NFL 2026: where the record comes from, split by market factor.

season_record.py answers "what is the record". This answers "which market
conditions was it made in", for spreads and totals, bets and non-bets.

WHAT COUNTS
Graded picks whose predicted_at is at or before kickoff. The 128 backfilled
rows (weeks 1-4, all stamped 2026-10-08, predicted after the games finished)
are excluded for the reason in season_record.nfl() -- they win at 57.0% against
48.4% for real picks, and no split over them means anything.

KNOWABLE vs LOOKAHEAD -- the distinction this file exists to enforce
A factor is only tradeable if its value is known when the bet goes down. Two of
the factors below are not, and mixing them with the rest is how a filter comes
to look profitable and cannot be bet:

  knowable   model edge, |margin disagreement|, ticket %, money %,
             money-minus-tickets, and movement from the opener to PICK TIME
  lookahead  movement from the opener to the CLOSE (this is clv_points, and it
             is what season_record's "rule 1" selects on), and the late move
             from pick time to the close

Rule 1 reads >= 1.5 points of movement toward us measured open-to-CLOSE. You
cannot know the close when you bet, so its 73.7% is not a number anyone could
have achieved. The honest version is the open-to-pick-time column here, and
nfl_gate_readings.move_toward_us, which is recorded pre-kickoff but covers only
42 of 258 picks. See bet_time_gate.py, which makes the same correction for the
price rather than the filter.

ODDS / PRICE MOVEMENT IS NOT AVAILABLE
There is no price history for spreads or totals anywhere in the database.
line_history, the only history table, holds spread_home and total and no price
columns. book_lines holds prices but is one row per (game_id, book) -- 2056
rows, 2056 distinct pairs, upserted in place, so it is current state with no
past. The only price history that exists is nfl_td_props.price, which is
change-only and covers touchdown props, not sides or totals. Any odds-movement
split here would be invented, so none is printed. Measured 2026-12-08.

THE OPENER IS STILL A LOOKAHEAD PRICE
Everything is graded at open_line, which averages 50.9 days old on these picks.
Read bet_time_gate.py before quoting any of it as achievable.

Usage:
    python scripts/nfl_record_by_factor.py
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from season_record import BREAK_EVEN, line, splits_joined

INF = float("inf")


def base():
    """Graded, pre-kickoff NFL picks with factors attached."""
    d = splits_joined("clv_tracking", "nfl_public_splits")
    graded = d.result.isin(["win", "loss", "push"]) & d.predicted_side.notna()
    d = d[graded & (d.pred <= d.kick)].copy()

    # The gate variable, which is what "our edge" means per market: spreads
    # qualify on the residual model, totals on predicted movement.
    d["edge"] = np.where(d.bet_type == "spread",
                         d.residual_pred.abs(), d.predicted_movement.abs())
    d["md"] = d.margin_disagreement.abs()
    d["mt_gap"] = d.our_money - d.our_tix
    d["move_close"] = d.clv_points                      # LOOKAHEAD
    return d


def attach_pick_line(d):
    """Line on offer when the pick was frozen, and the move to it.

    Joined the way clv_tracking joins it -- on the team pair with kickoff
    within a day -- because line_history.game_id and line_predictions.game_id
    do not always agree.
    """
    lh = pd.DataFrame(fetch_all(
        "line_history",
        columns="home_team,away_team,commence_time,recorded_at,spread_home,total"))
    lh["rec"] = ts(lh.recorded_at)
    lh["ck"] = ts(lh.commence_time)
    lh = lh.dropna(subset=["rec", "ck"])

    picks = d[["game_id", "bet_type", "home_team", "away_team", "kick",
               "pred", "open_line", "predicted_side"]].copy()
    m = picks.merge(lh, on=["home_team", "away_team"], suffixes=("", "_lh"))
    m = m[(m.ck - m.kick).abs() <= pd.Timedelta(days=1)]
    m = m[m.rec <= m.pred]
    m["lvl"] = np.where(m.bet_type == "spread", m.spread_home, m.total)
    best = (m.sort_values("rec").groupby(["game_id", "bet_type"]).tail(1)
            [["game_id", "bet_type", "lvl"]]
            .rename(columns={"lvl": "line_at_pick"}))

    d = d.merge(best, on=["game_id", "bet_type"], how="left")
    toward = np.where(d.predicted_side.isin(["home", "under"]), -1.0, 1.0)
    d["move_pick"] = (d.line_at_pick - d.open_line) * toward     # knowable
    d["move_late"] = (d.closing_line - d.line_at_pick) * toward  # LOOKAHEAD
    return d


def buckets(g, col, edges, title, fmt="{:+.2f}"):
    cov = g[col].notna().mean() if len(g) else 0.0
    print()
    print(f"  {title}    [{col} present on {cov:.0%} of {len(g)}]")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (g[col] >= lo) & (g[col] < hi)
        name = (f"{fmt.format(lo)} to {fmt.format(hi)}" if hi != INF
                else f"{fmt.format(lo)} and up")
        line(g[m], name, indent=4, show_p=False)
    miss = g[g[col].isna()]
    if len(miss):
        line(miss, "(no reading)", indent=4, show_p=False)


def by_market(g, col, edges, title, fmt="{:+.2f}"):
    for bt in ("spread", "total"):
        sub = g[g.bet_type == bt]
        if len(sub):
            buckets(sub, col, edges, f"{title} -- {bt}s", fmt)


def head(t):
    print()
    print("=" * 74)
    print(t)
    print("=" * 74)


def main():
    d = attach_pick_line(base())
    q = d[d.qualifies == True]      # noqa: E712
    nq = d[d.qualifies != True]     # noqa: E712

    head("NFL 2026 -- PRE-KICKOFF GRADED PICKS, BY MARKET FACTOR")
    print(f"  break-even at -110 is {BREAK_EVEN:.2%};  graded at the OPENER")
    print(f"  {len(d)} picks: {(d.bet_type == 'spread').sum()} spread, "
          f"{(d.bet_type == 'total').sum()} total")
    print(f"  {'':<30} {'W-L':>7} {'rate':>7} {'ROI':>11} {'units':>8}")
    line(d, "ALL")
    for bt in ("spread", "total"):
        line(d[d.bet_type == bt], f"  {bt}s")
    line(q, "BETS (qualifies)")
    for bt in ("spread", "total"):
        line(q[q.bet_type == bt], f"  {bt}s")
    line(nq, "NON-BETS")
    for bt in ("spread", "total"):
        line(nq[nq.bet_type == bt], f"  {bt}s")

    head("KNOWABLE AT BET TIME")
    print("  Every split below uses a value available before kickoff.")
    by_market(d, "edge", [0, .5, 1, 1.25, 1.5, 2, 3, INF],
              "MODEL EDGE vs the line (gate variable)", "{:.2f}")
    buckets(d[d.bet_type == "spread"], "md", [0, 1, 2, 3, 5, INF],
            "MARGIN DISAGREEMENT, |model - line| -- spreads", "{:.1f}")
    by_market(d, "our_tix", [0, 35, 45, 55, 65, 101],
              "TICKETS ON OUR SIDE %", "{:.0f}")
    by_market(d, "mt_gap", [-100, -10, -3, 3, 10, 101],
              "MONEY% MINUS TICKET% on our side", "{:+.0f}")
    by_market(d, "move_pick", [-INF, -1.5, -0.5, 0.5, 1.5, INF],
              "MOVE TOWARD US, opener -> PICK TIME")

    head("LOOKAHEAD -- NOT KNOWABLE WHEN THE BET IS PLACED")
    print("  Printed because season_record's rule 1 selects on the first of")
    print("  these. Do not read either as a filter anyone could have used.")
    by_market(d, "move_close", [-INF, -1.5, -0.5, 0.5, 1.5, INF],
              "MOVE TOWARD US, opener -> CLOSE (= rule 1)")
    by_market(d, "move_late", [-INF, -1.5, -0.5, 0.5, 1.5, INF],
              "LATE MOVE TOWARD US, pick time -> CLOSE")

    head("ODDS / PRICE MOVEMENT")
    print("  Not available. No price history exists for spreads or totals:")
    print("  line_history carries spread_home and total and no price column,")
    print("  and book_lines is upserted current state (2056 rows, 2056")
    print("  distinct game/book pairs). Only nfl_td_props.price has history.")


if __name__ == "__main__":
    main()
