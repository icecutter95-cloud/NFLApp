"""
The live board for one upcoming week: every side and total, pick or not, with
the weekly opener beside the current number -- plus the one bucket that is
still positive at a price you can actually bet.

WHY THIS EXISTS
nfl_gate_from_weekly_open.py answers "did real movement from a real opener
predict wins?" for finished weeks. It grades at the OPENER, which is the price
before the move, so its headline rates are not obtainable. This file closes
that loop two ways:

  1. it grades the history at the price available 1 DAY BEFORE KICKOFF -- what
     you could really have taken once the move was visible, and
  2. it prints the current week in exactly those terms, so a row on the board
     maps onto a measured bucket instead of onto a vibe.

THE BUCKETS, GRADED AT THE 1-DAY PRICE (weeks 5-13 of 2026, n=258)
                              moved TOWARD >=1.5          did not
    spreads  pooled        15-8-1  65.2%  ROI +24.5%   50-53-2  48.5%  -7.3%
             official pick    6-4  60.0%        +14.5%  28-29-1  49.1%  -6.2%
             NOT a pick     9-4-1  69.2%        +32.2%  22-24-1  47.8%  -8.7%
    totals   pooled        22-19  53.7%  ROI  +2.4%     32-56  36.4%  -30.6%

Read that table as three statements:

  SPREADS THAT HAVE MOVED ARE THE ONLY PLAYABLE CELL. 65.2% survives paying up
  for the move, where the earlier trigger-price measure showed 50.0%. The
  difference is that the trigger measure pooled both markets, used "ever
  touched", and bought at the first completed move a mean 4.9 days out; buying
  a day out, on the endpoint measure, splits spreads away from totals and the
  spreads keep the edge. n=24 and p=0.17 -- directionally real, not proven.

  THE QUALIFIES GATE ADDS NOTHING HERE. Non-picks that moved (69.2%) beat
  picks that moved (60.0%). Movement is doing the work; the model's own gate
  is not. Do not require both.

  TOTALS ARE A VETO AND NOTHING ELSE. A total that has not moved toward you is
  36.4% -- a 30-point ROI hole. Moved toward you it is 53.7%, which is vig.
  There is no cell of the totals table worth a bet.

THE ADVERSE-MOVEMENT VETO IS REAL ON TOTALS, AND IT IS LIVE-OBSERVABLE
Measured from the last snapshot T days out rather than from the close, so it
is a filter you can actually apply mid-week:

    totals, moved AWAY >=1.5 by then, graded at the opener
        T=4  6-15 28.6% (p=0.23)   T=3  5-19 20.8% (p=0.023)
        T=2  4-17 19.0% (p=0.028)  T=1  4-18 18.2% (p=0.017)
    spreads, same cut            T=1  9-11 45.0%  -- no veto, ignore it

A total whose line has run away from your side by 3 days out is 5-19. Graded
at the better number you would now get it is still 36.4%, so the veto is not
a pricing artifact. Spreads show nothing of the kind: adverse movement there
is 50.0% at the improved price, a coin flip rather than a warning.

CORRECTED 2026-12-10 BY THE COLLEGE SAMPLE -- 18% IS TOO STRONG
cfb_horizon_gate.py runs the same horizon-read veto on 732 verified college
picks, three and a half times the sample behind the cell above:
    CFB totals ran >=1.5 away by T=1d   34-43  44.2%  (p=0.203 vs the rest)
    CFB spreads ran >=1.5 away by T=1d  25-29  46.3%  (p=0.463)
Mildly bad, not catastrophic, and not separable. The 4-18 above rests on 22
games and is most likely small-sample extremity pointing the same way. Read
adverse movement as a soft negative in both sports. The DIRECTION replicates;
the magnitude does not, and the p=0.017 should not be quoted as if it will
hold up.

THE STALE OPENER DID NOT POISON THE SIDES, WHICH IS WORTH KNOWING
Weeks 7-13 froze picks against a placeholder (see log_clv_predictions.py). The
obvious fear is that a pick chosen against a line 5 points off reality is
worthless. Tested, it is not:

    fed line within 1.0 of the real opener   8-8-1  50.0%
    fed gap 1.0 - 2.0                        12-13  48.0%
    fed gap 2.0 - 4.0                       16-10-2 61.5%
    fed gap >= 4.0                           10-11  47.6%
    near (<2) vs far (>=2), Fisher               p = 0.669

No gradient and no significance. The contamination made the recorded PRICE
fictional -- which is why the season record had to be re-graded -- but it did
not systematically degrade which side got named. So a contaminated week's
board is still usable; read the movement column, not the fed-line column.

WHEN YOU READ IT MATTERS AS MUCH AS WHAT IT SAYS (measured 2026-12-15)
The 65.2% above is read AND priced 1 day out. Re-reading the same rule at
other horizons, each graded at that horizon's own price:

    read at   n      W-L-T    rate      ROI
       5d    21   10-10-1    50.0%    -4.3%
       4d    24    14-9-1    60.9%   +15.5%
       3d    27   16-11-0    59.3%   +13.1%
       2d    27   16-11-0    59.3%   +13.1%
       1d    24    15-8-1    65.2%   +23.5%

A spread that already qualifies five days out is a coin flip. Decomposing the
1-day arm by WHEN the move arrived says why:

    move already in place at 5d   7-6-1  53.8%  ROI  +2.6%
    move arrived after 5d          8-2    80.0%  ROI +52.7%
    Fisher                                      p = 0.3788

n=10 and n=14 and p=0.38, so this is NOT established. But it is consistent
with the sweep and it has a mechanism: a move that appears late is more
likely to be live information, where one sitting there a week out is partly
the market correcting its own opener. Of 21 spreads qualifying at 5 days,
only 14 still qualified at 1 day -- a third evaporate.

So the board marks a qualifying spread more than EARLY_T days from kickoff as
"early" rather than PLAY. That is a deliberately conservative reading of a
non-significant result: the cost of waiting is measured (mean -0.19 points of
retrace, and 10-10-1 either way), and the cost of firing early is the 50.0%
cell. Re-read each row about a day before its own kickoff.

WHAT THIS STILL CANNOT SAY
Every rate above comes from sides chosen by a model fed the placeholder, so
none of it describes the fixed logger's output. Week 15 of 2026 onward is the first clean
sample -- verified 2026-12-15, 32/32 week-15 rows carry line_recorded_at with
a line age at freeze of 0.00-0.02 days, against 0/30 in week 14. n=24 in the one positive cell is nine weeks of one bucket;
it is a reason to size small, not a reason to size up. The horizon split
above divides that same 24 into arms of 14 and 10; treat it as a reason to
wait, not as a second signal to bet on.

Usage:
    python scripts/nfl_week_board.py            # next week with ungraded games
    python scripts/nfl_week_board.py --week 14
    python scripts/nfl_week_board.py --week 14 --history
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from season_record import VIG_RETURN
from nfl_confirmation_backtest import grade
from nfl_gate_from_weekly_open import load, WINDOW

BAR = 1.5          # the movement bar every bucket above is measured at
LIVE_T = 1.0       # days before kickoff the history is priced at
EARLY_T = 4.0      # beyond this many days out, a qualifying spread reads
                   # "early", not PLAY: the 5d sweep cell is 50.0% / -4.3%


def board(week):
    """Every market in one week, opener beside current, movement toward us."""
    d = pd.DataFrame(fetch_all("clv_tracking"))
    d = d[(d.week == week) & d.bet_type.isin(["spread", "total"])
          & d.predicted_side.notna()].copy()
    if d.empty:
        return d, None
    d["kick"] = ts(d.commence_time)
    d["toward"] = np.where(d.predicted_side.isin(["home", "under"]), -1.0, 1.0)
    d["pick"] = d.qualifies == True                              # noqa: E712

    lh = pd.DataFrame(fetch_all(
        "line_history",
        columns="home_team,away_team,commence_time,recorded_at,spread_home,total"))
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
    # same window the training builder uses for week_open_spread_home
    m = m[(m.db >= 0) & (m.db <= WINDOW)].sort_values("rec")

    g = m.groupby(["game_id", "bet_type"])
    wo = g.head(1)[["game_id", "bet_type", "lvl", "db"]].rename(
        columns={"lvl": "wk_open", "db": "open_db"})
    cur = g.tail(1)[["game_id", "bet_type", "lvl", "db"]].rename(
        columns={"lvl": "cur", "db": "cur_db"})
    mv = m.merge(wo, on=["game_id", "bet_type"])
    mv["rel"] = (mv.lvl - mv.wk_open) * mv.toward
    peak = mv.groupby(["game_id", "bet_type"]).rel.max().rename("peak")

    d = (d.merge(wo, on=["game_id", "bet_type"], how="left")
          .merge(cur, on=["game_id", "bet_type"], how="left")
          .merge(peak, on=["game_id", "bet_type"], how="left"))
    # + = the market came TOWARD our side, so betting now concedes that much
    d["move"] = (d.cur - d.wk_open) * d.toward
    d["fed_gap"] = (d.open_line - d.wk_open).abs()
    # how far from kickoff we are RIGHT NOW -- the horizon the sweep indexes
    d["d2k"] = (d.kick - pd.Timestamp.utcnow()).dt.total_seconds() / 86400
    return attach_splits(d), mv


def attach_splits(d):
    sp = pd.DataFrame(fetch_all("nfl_public_splits"))
    if sp.empty:
        return d.assign(tix=np.nan, mny=np.nan)
    sp["c"] = ts(sp.captured_at)
    s = sp.merge(d[["game_id", "bet_type", "kick"]],
                 on=["game_id", "bet_type"], how="inner")
    s = s[s.c < s.kick]
    cols = [c for c in ["game_id", "bet_type", "home_bets_pct",
                        "away_bets_pct", "home_money_pct", "away_money_pct"]
            if c in s.columns]
    last = s.sort_values("c").groupby(["game_id", "bet_type"]).tail(1)[cols]
    d = d.merge(last, on=["game_id", "bet_type"], how="left")
    ours = d.predicted_side.isin(["home", "over"])
    d["tix"] = np.where(ours, d.home_bets_pct, d.away_bets_pct)
    d["mny"] = np.where(ours, d.home_money_pct, d.away_money_pct)
    return d


def label(r, col):
    """Render a home-referenced level in OUR-SIDE terms."""
    v = r[col]
    if pd.isna(v):
        return "--"
    if r.bet_type == "total":
        return f"{'U' if r.predicted_side == 'under' else 'O'} {v:.1f}"
    team = r.home_team if r.predicted_side == "home" else r.away_team
    return f"{team} {v if r.predicted_side == 'home' else -v:+.1f}"


def verdict(r):
    """Which measured bucket this row falls in. Spreads only ever play."""
    if pd.isna(r.move):
        return "no line", ""
    if r.bet_type == "total":
        if r.move <= -BAR:
            return "VETO", "totals that ran away: 5-19 by 3d out"
        if r.move >= BAR:
            return "pass", "totals moved: 53.7% = vig"
        return "pass", "flat totals: 36.4%, -31% ROI"
    if r.move >= BAR:
        if pd.notna(r.get("d2k")) and r["d2k"] > EARLY_T:
            return "early", (f"qualifies, but {r['d2k']:.1f}d out: the 5d cell "
                             f"is 50.0%, -4% ROI -- re-read at {LIVE_T:.0f}d")
        return "PLAY", f"spreads moved: 65.2%, +24% ROI (concede {r.move:.1f})"
    if r.move <= -BAR:
        return "pass", "spreads moved away: 50.0% even at the better number"
    return "pass", "flat spreads: 48.5%, -7% ROI"


def show_board(d):
    d = d.sort_values(["kick", "away_team", "bet_type"])
    rows = []
    for _, r in d.iterrows():
        v, why = verdict(r)
        rows.append(dict(
            kick=r.kick.strftime("%a %H:%MZ"),
            game=f"{r.away_team} @ {r.home_team}",
            mkt=r.bet_type[:3].upper(),
            gate="PICK" if r.pick else "",
            d2k="--" if pd.isna(r.d2k) else f"{r.d2k:+.1f}",
            opener=label(r, "wk_open"),
            now=label(r, "cur"),
            moved="--" if pd.isna(r.move) else f"{r.move:+.1f}",
            peak="--" if pd.isna(r.peak) else f"{r.peak:+.1f}",
            fed=label(r, "open_line"),
            gap="--" if pd.isna(r.fed_gap) else f"{r.fed_gap:.1f}",
            tix="" if pd.isna(r.tix) else f"{r.tix:.0f}",
            verdict=v))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(out.to_string(index=False))

    print(f"\n  moved = current minus the weekly opener, signed toward OUR side.")
    print(f"  A positive 'moved' is the market agreeing with us -- and is also")
    print(f"  exactly what betting now costs us against the opener.")
    print(f"  fed/gap = the line the model was actually given, and how far that")
    print(f"  sat from the real opener. Large gaps are the placeholder bug; the")
    print(f"  gap does NOT predict losses (p=0.669), so it is context only.")
    print(f"  d2k = days to kickoff. A qualifying spread more than {EARLY_T:.0f}d")
    print(f"  out reads 'early', not PLAY: read at 5d that bucket is 50.0% and")
    print(f"  -4.3% ROI, against 65.2% / +23.5% read at 1d. Re-read it later.\n")

    plays = d[[verdict(r)[0] == "PLAY" for _, r in d.iterrows()]]
    early = d[[verdict(r)[0] == "early" for _, r in d.iterrows()]]
    vetoes = d[[verdict(r)[0] == "VETO" for _, r in d.iterrows()]]
    print(f"  PLAY ({len(plays)}):")
    for _, r in plays.sort_values("move", ascending=False).iterrows():
        print(f"    {label(r, 'cur'):14s} ({r.away_team} @ {r.home_team})"
              f"  opener {label(r, 'wk_open'):14s} moved {r.move:+.1f}"
              f"  {r.d2k:+.1f}d  {'PICK' if r.pick else 'not a pick'}")
    if len(early):
        print(f"  EARLY -- qualifies, too far out to price ({len(early)}):")
        for _, r in early.sort_values("d2k").iterrows():
            print(f"    {label(r, 'cur'):14s} ({r.away_team} @ {r.home_team})"
                  f"  opener {label(r, 'wk_open'):14s} moved {r.move:+.1f}"
                  f"  {r.d2k:+.1f}d  {'PICK' if r.pick else 'not a pick'}")
    if len(vetoes):
        print(f"  VETO ({len(vetoes)}):")
        for _, r in vetoes.iterrows():
            print(f"    {label(r, 'cur'):14s} ({r.away_team} @ {r.home_team})"
                  f"  moved {r.move:+.1f} AGAINST us")


def history():
    """Re-derive the docstring's tables so they can never drift unnoticed."""
    d, path = load()
    p = path[path.db >= LIVE_T].sort_values("db")
    s = (p.groupby(["game_id", "bet_type"]).head(1)
         [["game_id", "bet_type", "lvl", "rel"]]
         .rename(columns={"lvl": "lv1", "rel": "rel1"}))
    d = d.merge(s, on=["game_id", "bet_type"], how="inner")
    d["result_1"] = grade(d.bet_type.values, d.lv1.values.astype(float),
                          d.home_score.values, d.away_score.values,
                          d.predicted_side.values).values

    def cell(res):
        w = (res == "win").sum(); l = (res == "loss").sum()
        pu = (res == "push").sum()
        if w + l == 0:
            return "(none)".rjust(32), (0, 0)
        roi = (w * VIG_RETURN - l) / (w + l)
        tag = f"{w}-{l}" + (f"-{pu}" if pu else "")
        return (f"{tag:>9s} {w/(w+l)*100:5.1f}% ROI {roi*100:+6.1f}%",
                (w, l))

    print(f"\n{'='*76}\nHISTORY, graded at the price {LIVE_T:.0f} day before "
          f"kickoff (weeks {d.week.min()}-{d.week.max()}, n={len(d)})\n{'='*76}")
    for mkt in ["spread", "total"]:
        sub = d[d.bet_type == mkt]
        print(f"\n  {mkt.upper()}S (n={len(sub)})"
              f"{'moved TOWARD >=1.5':>34s}{'did not':>34s}")
        for tag, s2 in [("pooled", sub), ("official pick", sub[sub.pick]),
                        ("NOT a pick", sub[~sub.pick])]:
            a, ca = cell(s2[s2.rel1 >= BAR].result_1)
            b, cb = cell(s2[s2.rel1 < BAR].result_1)
            print(f"    {tag:16s}{a:>32s}{b:>32s}")
            if sum(ca) and sum(cb):
                pv = fisher_exact([list(ca), list(cb)])[1]
                print(f"    {'':16s}{'Fisher p = %.4f' % pv:>32s}")

    print(f"\n  THE ADVERSE VETO, from a live snapshot T days out "
          f"(graded at the opener)")
    for T in [4, 3, 2, 1]:
        q = path[path.db >= T].sort_values("db")
        rel = (q.groupby(["game_id", "bet_type"]).head(1)
               [["game_id", "bet_type", "rel"]].rename(columns={"rel": "relT"}))
        dd = d.merge(rel, on=["game_id", "bet_type"], how="inner")
        line = f"    T={T}d  "
        for mkt in ["total", "spread"]:
            s2 = dd[dd.bet_type == mkt]
            aw = s2[s2.relT <= -BAR].result_wk
            rest = s2[s2.relT > -BAR].result_wk
            w = (aw == "win").sum(); l = (aw == "loss").sum()
            rw = (rest == "win").sum(); rl = (rest == "loss").sum()
            if w + l and rw + rl:
                # Fisher against everything else -- a veto is only meaningful
                # as a CONTRAST. A one-sided binomtest against break-even
                # reads 1.000 here for the trivial reason that the bucket is
                # awful, which says nothing about whether it is separable.
                pv = fisher_exact([[w, l], [rw, rl]])[1]
                line += (f"{mkt}s away {w}-{l} {w/(w+l)*100:5.1f}% "
                         f"vs rest {rw}-{rl} p={pv:.3f}   ")
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, default=None)
    ap.add_argument("--history", action="store_true",
                    help="re-derive the measured buckets as well")
    a = ap.parse_args()

    week = a.week
    if week is None:
        t = pd.DataFrame(fetch_all("clv_tracking", columns="week,result"))
        ung = t[~t.result.isin(["win", "loss", "push"])]
        if ung.empty:
            print("no ungraded weeks; pass --week")
            return
        week = int(ung.week.min())

    d, _ = board(week)
    if d.empty:
        print(f"no logged markets for week {week}")
        return
    print(f"\n{'='*76}\nWEEK {week} BOARD -- {len(d)} markets, "
          f"{int(d.pick.sum())} official picks\n{'='*76}")
    show_board(d)
    if a.history:
        history()


if __name__ == "__main__":
    main()
