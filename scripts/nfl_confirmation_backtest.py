"""
NFL 2026: hold the pick, wait for the market to confirm, THEN bet.

WHY THIS FILE EXISTS
The picks are not bet the way they are graded. season_record.py and
nfl_record_by_factor.py grade at open_line; bet_time_gate.py regrades at fixed
horizons (T-168h, T-72h, ...). Neither matches the actual process, which is:
the model's output is a RECOMMENDATION, and money goes down only once the
market confirms it by moving toward that side. Selection and price are the same
event there, and that event had never been measured here.

The mismatch is specific. bet_time_gate.py prices rule 1 at a real horizon but
still SELECTS it with clv_points, which is open-to-CLOSE -- so its 49-52% rows
are a lookahead-chosen subset charged a real price. season_record.py's 73.7%
is the same subset charged the opener. Below, the subset and the price come
from the same pre-kickoff instant, so every number is achievable.

THE BASELINE IS THE FIRST LIVE PRICE, NOT THE OPENER
Measured 2026-12-08, and this is the whole reason the file is built this way.
From week 7 on, the last line_history snapshot at or before predicted_at IS
open_line exactly (gap 0.00 on 206 of 258 picks) -- but it is 30 to 71 days
old, because the model freezes a pick ~13 days out while the feed carries no
line for that game until ~10 days out. So "the line available at pick time" is
not a price that was on offer; it is just the last thing on record.

Everything is therefore measured from the FIRST SNAPSHOT AFTER THE PICK -- the
first number that could actually have been acted on. It arrives a median 38.9h
after the pick with a median 285h still to kickoff, so waiting for it costs
nothing. The opener -> first-live-price jump (mean +0.64, median +1.00 toward
us, >= 1.5 on 37% of picks) is the staleness correction and is reported on its
own, because counting it as confirmation is exactly the error this file fixes.
An earlier draft measured movement from the opener and fired on 64% of picks
at a median 285h lead -- i.e. at the first live snapshot, with no waiting at
all. Those were not confirmations.

THE RULE BACKTESTED
  1. Pick frozen as the logger freezes it.
  2. Take the first live price after it. That is the entry number.
  3. Bet the first moment cumulative movement from the ENTRY number reaches
     T points toward our side, with at least MIN_LEAD_H to kickoff. First
     crossing, so non-monotone paths are handled.
  4. Never reaches T -> no bet. That arm is reported, graded at entry, because
     a filter is only real if the arm it rejects does worse.

WHAT THE THREE ARMS SEPARATE
  NO WAIT      every pick at the entry price. The achievable do-nothing record.
  CONFIRMED    the triggering subset, graded at entry -> the SELECTION effect
               (does confirmation pick winners?). Not a price: by the time you
               know it fired, entry is gone.
  LADDER       the same subset at what you actually get -> the PRICE effect.
               G=0 is entry, then points conceded, then the full trigger line.
               Each row prints the worst odds at which it still breaks even,
               which is how "a minute level of juice" gets costed.

BOOK DISPERSION -- can you actually beat the consensus number?
This is the assumption the whole ladder rests on, so it is measured rather
than assumed. book_lines holds 9 books but is current-state only (upserted in
place, no history), AND IT IS DIRTY: 64% of its 2056 rows have a
commence_time earlier than their own updated_at, 190 of 272 game_ids carry
more than one distinct commence_time, and 150 rows price at worse than
+/-1000 (PIT/DEN at -21.5 for -15000). Those are in-play prices captured
after kickoff, not pre-game markets. Restricted to the 34 games that had not
kicked off and had >= 5 books quoting, the real dispersion is small:

                  mean    median   >= 0.5    >= 1.0
    spread home   +0.26    0.00      44%       6%
    spread away   +0.20    0.00      35%       3%
    total over    +0.35    0.00      47%      21%
    total under   +0.26    0.00      44%       9%

The dirt above is in the book_lines TABLE and is still there; the figures in
this file read it directly and apply their own kickoff filter, so they stand.
The best_book_lines VIEW over it was fixed on 2026-12-09 -- it had no kickoff
filter at all and grouped by team pair rather than game_id -- see
supabase/fix_best_book_lines.sql. Nothing in this analysis used that view.

So best-of-9 buys about a quarter of a point, and a FULL point is available
on 3-6% of spreads. The "+ best of 9 books" row below applies that edge and
changes ZERO results out of 96 -- a quarter point almost never crosses the
margin. Line shopping cannot rescue this strategy, and neither can juice: the
confirmed arm's entry-price win rate leaves only about 19-23 cents of room
(break-even -129 at T=1.5, -133 at T=2.5), while buying back the 2.3-3.4
points conceded would cost well over a dollar.

VALIDATION
grade() reproduces clv_tracking.result at open_line on 386 of 386 graded rows,
so any disagreement below is the reference line moving, never the grader.

Usage:
    python scripts/nfl_confirmation_backtest.py
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from season_record import BREAK_EVEN, VIG_RETURN, line

THRESHOLDS = [1.0, 1.5, 2.0, 2.5, 3.0]
GIVEBACKS = [0.0, 0.5, 1.0]
MIN_LEAD_H = 1.0          # a trigger inside this is not bettable in practice

# Points you gain by taking the best of 9 books instead of the consensus.
# Measured 2026-12-08 off book_lines, restricted to the 34 games that had not
# kicked off yet and had >= 5 books quoting (see BOOK DISPERSION in the
# docstring). Spreads: +0.26 home / +0.20 away. Totals: +0.35 over / +0.26
# under. A FULL point is there on only 3-6% of spreads, 9-21% of totals.
SHOP_EDGE = {"spread": 0.23, "total": 0.30}


def grade(bet_type, ref, home_score, away_score, side):
    """Regrade one pick at an arbitrary HOME-REFERENCED line."""
    out = []
    for b, l, h, a, s in zip(bet_type, ref, home_score, away_score, side):
        if pd.isna(l) or pd.isna(h) or pd.isna(a) or not isinstance(s, str):
            out.append(None)
            continue
        v = ((h - a) + l) if b == "spread" else ((h + a) - l)
        if v == 0:
            out.append("push")
        else:
            good = (v > 0) == (s == ("home" if b == "spread" else "over"))
            out.append("win" if good else "loss")
    return pd.Series(out)


def be_price(rate):
    """American odds at which this win rate stops making money."""
    if rate <= 0 or rate >= 1:
        return "--"
    b = (1 - rate) / rate
    return f"{-100 / b:+.0f}" if b < 1 else f"{100 * b:+.0f}"


def load():
    """Graded pre-kickoff picks, their entry price, and their later path."""
    d = pd.DataFrame(fetch_all("clv_tracking"))
    d = d[d.bet_type.isin(["spread", "total"])].copy()
    d["kick"] = ts(d.commence_time)
    d["pred"] = ts(d.predicted_at)
    d = d[d.result.isin(["win", "loss", "push"]) & d.predicted_side.notna()]
    d = d[d.pred <= d.kick].copy()
    d["toward"] = np.where(d.predicted_side.isin(["home", "under"]), -1.0, 1.0)

    lh = pd.DataFrame(fetch_all(
        "line_history",
        columns="home_team,away_team,commence_time,recorded_at,spread_home,"
                "total"))
    lh["rec"] = ts(lh.recorded_at)
    lh["ck"] = ts(lh.commence_time)
    lh = lh.dropna(subset=["rec", "ck"])

    keep = ["game_id", "bet_type", "home_team", "away_team", "kick", "pred",
            "open_line", "toward"]
    m = d[keep].merge(lh, on=["home_team", "away_team"], suffixes=("", "_lh"))
    m = m[(m.ck - m.kick).abs() <= pd.Timedelta(days=1)]
    m = m[(m.rec > m.pred) & (m.rec <= m.kick)]
    m["lvl"] = np.where(m.bet_type == "spread", m.spread_home, m.total)
    m = m.dropna(subset=["lvl"]).sort_values("rec")

    ent = m.groupby(["game_id", "bet_type"]).head(1)[
        ["game_id", "bet_type", "lvl", "rec"]].rename(
        columns={"lvl": "entry_line", "rec": "entry_at"})
    d = d.merge(ent, on=["game_id", "bet_type"], how="inner")
    d["stale_jump"] = (d.entry_line - d.open_line) * d.toward
    d["wait_h"] = (d.entry_at - d.pred).dt.total_seconds() / 3600

    p = m.merge(ent, on=["game_id", "bet_type"])
    p = p[p.rec > p.entry_at].copy()
    p["moved"] = (p.lvl - p.entry_line) * p.toward
    p["lead_h"] = (p.kick - p.rec).dt.total_seconds() / 3600
    return d, p


def triggers(paths, t):
    """First crossing of t points toward us after the entry price."""
    f = paths[(paths.moved >= t) & (paths.lead_h >= MIN_LEAD_H)]
    first = f.groupby(["game_id", "bet_type"]).head(1)
    return first[["game_id", "bet_type", "lvl", "moved", "lead_h"]].rename(
        columns={"lvl": "trig_line", "moved": "trig_move",
                 "lead_h": "trig_lead"})


def at_ref(g, giveback=None, base="entry_line"):
    """Copy of g regraded at the chosen reference line."""
    o = g.copy()
    if giveback is None:
        ref = np.asarray(o.trig_line, dtype=float)
    elif giveback == "shop":
        # the trigger line, improved by the best-of-9-books edge
        edge = o.bet_type.map(SHOP_EDGE).astype(float)
        ref = o.trig_line + edge * o.toward
    else:
        ref = o[base] + giveback * o.toward
        if "trig_move" in o.columns:
            # never concede more than the market actually moved
            cap = o[base] + o.trig_move * o.toward
            ref = np.where(o.toward > 0, np.minimum(ref, cap),
                           np.maximum(ref, cap))
    o["result"] = grade(o.bet_type.values, np.asarray(ref, dtype=float),
                        o.home_score.values, o.away_score.values,
                        o.predicted_side.values).values
    return o


def row(r, label, indent=4, show_p=False, note=None):
    w = int((r.result == "win").sum())
    l = int((r.result == "loss").sum())
    line(r, label, indent=indent, show_p=show_p)
    if w + l:
        extra = f"  {note}" if note else ""
        print(f"{' ' * (indent + 32)}breaks even at {be_price(w/(w+l))}{extra}")


def ladder(g, indent=4):
    for gb in GIVEBACKS:
        tag = "entry price (no wait)" if gb == 0 else f"conceded {gb:.1f} pts"
        row(at_ref(g, gb), f"{tag:<26}", indent, show_p=(gb == 0))
    row(at_ref(g, None), f"{'the TRIGGER line (full)':<26}", indent,
        show_p=True,
        note=f"mean conceded {g.trig_move.mean():.2f} pts, "
             f"median lead {g.trig_lead.median():.0f}h")
    ed = g.bet_type.map(SHOP_EDGE).astype(float).mean()
    row(at_ref(g, "shop"), f"{'  + best of 9 books':<26}", indent,
        note=f"REALISTIC: conceded "
             f"{g.trig_move.mean() - ed:.2f} pts net of shopping")


def head(t):
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def main():
    d, paths = load()
    head("NFL 2026 -- CONFIRMATION BACKTEST")
    print(f"  {len(d)} graded pre-kickoff picks, weeks "
          f"{int(d.week.min())}-{int(d.week.max())}: "
          f"{(d.bet_type == 'spread').sum()} spread, "
          f"{(d.bet_type == 'total').sum()} total")
    print(f"  break-even at -110 is {BREAK_EVEN:.2%} "
          f"(win {VIG_RETURN:.3f}u per 1u risked)")
    print(f"  entry price lands a median {d.wait_h.median():.1f}h after the "
          f"pick, {(d.kick - d.entry_at).dt.total_seconds().div(3600).median():.0f}h "
          f"before kickoff")

    print("\n  THE STALENESS JUMP -- opener to first live price, toward us")
    print("     NOT confirmation. This is the market pricing the game at all.")
    print(f"     mean {d.stale_jump.mean():+.2f}, median "
          f"{d.stale_jump.median():+.2f}, "
          f">= +1.5 on {(d.stale_jump >= 1.5).mean():.0%} of picks")

    head("ARM 0 -- NO WAITING: bet every pick at the entry price")
    print(f"  {'':<30} {'W-L':>7} {'rate':>7} {'ROI':>11} {'units':>8}")
    base = at_ref(d, 0.0)
    row(base, "ALL PICKS", indent=2, show_p=True)
    for bt in ("spread", "total"):
        row(base[base.bet_type == bt], f"  {bt}s", indent=2)
    print("\n  for contrast, the same picks graded at the stale OPENER:")
    op = at_ref(d, 0.0, base="open_line")
    row(op, "ALL PICKS at the opener", indent=2)

    print("\n  TRIGGER COVERAGE after the entry price")
    print(f"  {'T':>5} {'fires':>7} {'of':>5} {'rate':>7} {'med lead':>10} "
          f"{'med conceded':>14}")
    for t in THRESHOLDS:
        tr = triggers(paths, t)
        if len(tr):
            print(f"  {t:>5.1f} {len(tr):>7} {len(d):>5} "
                  f"{len(tr)/len(d):>7.0%} {tr.trig_lead.median():>9.0f}h "
                  f"{tr.trig_move.median():>13.2f}")

    for t in THRESHOLDS:
        tr = triggers(paths, t)
        g = d.merge(tr, on=["game_id", "bet_type"], how="inner")
        sk = d.merge(tr[["game_id", "bet_type"]], on=["game_id", "bet_type"],
                     how="left", indicator=True)
        sk = sk[sk._merge == "left_only"]
        if len(g) < 12:
            continue
        head(f"T = {t:.1f}  --  n={len(g)} confirmed ({len(g)/len(d):.0%}), "
             f"{len(sk)} skipped")
        print(f"  {'':<30} {'W-L':>7} {'rate':>7} {'ROI':>11} {'units':>8}")
        print("\n  ALL CONFIRMED")
        ladder(g)
        for bt in ("spread", "total"):
            sub = g[g.bet_type == bt]
            if len(sub) >= 10:
                print(f"\n  {bt.upper()}S  (n={len(sub)})")
                ladder(sub)
        print("\n  THE ARM YOU SKIPPED  (graded at its entry price)")
        s0 = at_ref(sk.assign(trig_move=0.0), 0.0)
        row(s0, "never confirmed", indent=4, show_p=True)
        for bt in ("spread", "total"):
            sub = s0[s0.bet_type == bt]
            if len(sub) >= 10:
                row(sub, f"  {bt}s", indent=4)


if __name__ == "__main__":
    main()
