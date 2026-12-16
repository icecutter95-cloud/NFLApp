"""
The college two-rule gate, read at a HORIZON instead of at the close.

WHY THIS EXISTS
two_rule_filter_check.py defines rule 1 as `clv_points >= 1.5`, and
clv_points is measured open-to-CLOSE. So its headline cells answer "did the
line finish 1.5 points better than our opener?", which is only knowable after
the market has closed. That file says so itself, about the mirror-image veto:

    clv is measured at the CLOSE. So this says which picks turned out badly,
    not what to skip at the moment of betting. Making it usable means reading
    it at a horizon instead -- "the line has already run 2+ points away by
    T-24h, skip" -- which bet_time_gate.py has every piece of machinery for
    and which nobody has run.

This runs it, for both directions, on the college board. Everything is read
as of T days before kickoff: the movement from the weekly opener, the ticket
split, AND the price the bet is graded at. Nothing in a row postdates the
moment the row claims to be a decision.

It is the college twin of nfl_week_board.py's history section, built the same
way so the two are comparable rather than merely adjacent.

WHAT CHANGES WHEN YOU READ THE GATE HONESTLY (verified, DK spine, n=732)
                          close-referenced        read at T=1d
    spreads  rule 1       143-78  64.7% (both     59-37-1  61.5%  p=0.046
    spreads  rule 1+2      43-13  76.8%  markets) 34-14-1  70.8%  p=0.007
    totals   rule 1               (see below)     44-35    55.7%  p=0.317
    totals   rule 1+2      34-22  60.7%           20-17    54.1%  p=0.485
The close-referenced column is two_rule_filter_check.py's own verified cells,
reprinted by --compare so a drift in either file is visible immediately.

THE COLLEGE RESULT LARGELY SURVIVES THE FIX THAT KILLED THE NFL ONE
Spreads at 76.8% close-referenced come back 70.8% read a day out, and rule 1
alone holds 61.5% with a Wilson 95% interval of [51.5%, 70.6%]. Break-even is
52.4%, so the interval's floor sits a hair under it -- "well clear of
break-even" is still too strong, but the point estimate survives a
methodological change that took the NFL's equivalent cell from 76.2% to
nothing. two_rule_filter_check.py's title claim holds up.

Separation also STRENGTHENS as the horizon shortens, which is an operational
finding, not a statistical one:
    T=4d  56.2%  p=0.111      T=2d  57.4%  p=0.044
    T=3d  55.9%  p=0.143      T=1d  58.9%  p=0.019    T=0.5d  59.5%  p=0.011
The signal lives in LATE movement. Reading the board on Tuesday and betting
Tuesday captures little of it; the bet has to be placed close to kickoff.

RULE 2 ADDS NOTHING, ON EITHER MARKET, ON THE LARGEST SAMPLE WE HAVE
    spreads, rule 1 holds (n=77)   tix<50  34-14  70.8%
                                   tix>=50 17-11  60.7%   Fisher p = 0.4499
    totals,  rule 1 holds (n=75)   tix<50  20-17  54.1%
                                   tix>=50 21-17  55.3%   Fisher p = 1.0000
Ten points on spreads and none on totals, neither separable. This REPLICATES
the NFL result (p=0.532 there, nfl_gate_from_weekly_open.py). Three
independent tests across two sports now say the ticket filter is not adding
information -- it is splitting a working signal into smaller pieces. The
close-referenced 76.8% cell is rule 1 plus a lucky subset, not rule 1 plus
rule 2.

That is a direct contradiction of two_rule_filter_check.py's sweep, which is
monotone in BOTH gates. The difference is the horizon: that sweep reads
tickets at the last pre-kickoff capture, so its rule 2 sees the final split
after sharp money has landed. Read at T, rule 2 is inert.

TOTALS DO NOT WORK IN EITHER SPORT
55.7% on 79 college picks, p=0.317, interval straddling break-even. The NFL
number is 53.7%. Two sports, independent samples, same answer: there is no
totals edge to bet, only an absence of one.

AND A CORRECTION TO TODAY'S NFL VETO CLAIM
nfl_week_board.py reports NFL totals that ran >=1.5 AWAY by T=1d at 4-18
(18.2%, p=0.017) and calls it live-observable. College, on three and a half
times the sample, says that is too strong:
    CFB totals ran away, T=1d   34-43  44.2%  (p=0.203 vs the rest)
    CFB spreads ran away, T=1d  25-29  46.3%  (p=0.463)
44% is mildly bad, not catastrophic. The NFL's 18.2% rests on 22 games and
is most likely small-sample extremity in the same direction. Treat adverse
movement as a soft negative in both sports, not as the veto the NFL cell
advertises.

THE PRICE SPINE IS DRAFTKINGS, AND THAT IS A CHOICE
cfb_line_history carries four books: DK 32,676 rows over 763 games, FanDuel
5,660 over 145, betonlineag 5,017, lowvig 4,817. Only DK covers the board, so
it is the spine -- the same book the NFL gate measures on, which is what makes
the two sports comparable. Mixing books would manufacture movement: that file
measured a 0.15-0.25 point mean basis between sources, enough to push a market
across a 1.5-point bar on source disagreement alone.

988 of 48,170 snapshots sit AFTER kickoff and are dropped. The window is the
10 days before kickoff, matching WEEKLY_OPEN_WINDOW_DAYS in
log_cfb_predictions.py, so "the weekly opener" means the same thing in both
sports.

VERIFIED ONLY, FOR A REASON THAT IS NOT OPTIONAL HERE
cfb_predictions upserts on (game_id, bet_type) and re-stamps predicted_at, so
a finished game's row may carry inputs chosen after the result was known. A
pick counts only if cfb_prediction_log -- append-only -- holds an entry logged
before kickoff. That is two_rule_filter_check.py's standard and this file
reuses it rather than inventing a second one.

GRADING IS VALIDATED, NOT ASSERTED
grade() reproduces cfb_tracking.result at open_line on 1197 of 1197 graded
rows with a side. The same helper reproduced clv_tracking.result on 386 of
386 for the NFL. So a regrade at some other price is the only thing that
differs between references, not the grading rule.

MISSING SPLITS ARE REPORTED, NEVER FOLDED
At T=1d many markets have no split capture yet. A market with no reading is
counted in a 'no split' column and excluded from the rule-2 cells. Folding it
into "tickets >= 50" would quietly convert absent data into a failing gate.

Usage:
    python scripts/cfb_horizon_gate.py
    python scripts/cfb_horizon_gate.py --compare
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts
from nfl_confirmation_backtest import grade

# Postseason starts here, BY KICKOFF DATE, because `week` cannot be trusted
# for it. Measured 2026-12-10: of the 10 spread markets kicking after 12-07,
# eight carry week=1 (KENNESAW_ST @ TULSA, CINCINNATI @ ALABAMA, BOISE_ST @
# TEXAS, TEXAS_TECH @ MIAMI_FL and four more) and one carries week=NULL. Only
# ARMY @ NAVY on 12-12 is correctly labelled, and it is regular season. So any
# grouping by week silently files bowls under week 1.
#
# Bowls are also APPLES TO ORANGES on the modelling side, not just the
# labelling side: build_cfb_dataset.py fetches seasonType="regular" in three
# places, so the models have never seen a postseason game, and
# log_cfb_predictions.py logs them anyway as a deliberate extrapolation. They
# are therefore reported SEPARATELY and never pooled into a regular-season
# cell. They are a second sample, not more of the first one.
POSTSEASON_FROM = pd.Timestamp("2026-12-15", tz="UTC")

MOVE_BAR = 1.5          # rule 1, same bar as two_rule_filter_check.py
TICKET_BAR = 50.0       # rule 2, same bar
WINDOW = 10             # = WEEKLY_OPEN_WINDOW_DAYS in log_cfb_predictions.py
BOOK = "draftkings"     # the only book that covers the college board
BREAK_EVEN = 110 / 210
VIG_RETURN = 100 / 110
HORIZONS = [4.0, 3.0, 2.0, 1.0, 0.5]


def load():
    t = pd.DataFrame(fetch_all("cfb_tracking"))
    t = t[t.bet_type.isin(["spread", "total"]) & t.predicted_side.notna()
          & t.result.isin(["win", "loss", "push"])
          & t.home_score.notna()].copy()
    t["kick"] = ts(t.commence_time)
    t["toward"] = np.where(t.predicted_side.isin(["home", "under"]),
                           -1.0, 1.0)
    t["phase"] = np.where(t.kick >= POSTSEASON_FROM, "postseason", "regular")

    # verified = an append-only log entry exists from before kickoff
    lg = pd.DataFrame(fetch_all("cfb_prediction_log",
                                columns="game_id,bet_type,logged_at,"
                                        "commence_time"))
    lg["la"], lg["k"] = ts(lg.logged_at), ts(lg.commence_time)
    ok = set(map(tuple, lg[lg.la < lg.k][["game_id", "bet_type"]]
                 .drop_duplicates().values))
    t["verified"] = [(r.game_id, r.bet_type) in ok for r in t.itertuples()]

    # home_team is selected and RESPECTED, not assumed. A neutral-site game
    # has no true home team and the upstream odds feed can swap which side it
    # calls home mid-week, re-signing spread_home with it. Measured
    # 2026-12-16, FRESNO_ST -4.0 became SOUTH_ALABAMA +4.0 between two
    # snapshots four hours apart: the same line, written twice from opposite
    # ends. Each row is correct GIVEN ITS OWN home_team, so the rows are not
    # corrupt -- but joining on game_id alone and reading spread_home as one
    # series turns that into a phantom move of twice the line.
    lh = pd.DataFrame(fetch_all("cfb_line_history",
                                columns="game_id,book,home_team,away_team,"
                                        "commence_time,recorded_at,"
                                        "spread_home,total"))
    lh = lh[lh.book == BOOK].copy()
    lh["rec"] = ts(lh.recorded_at)
    lh["ck"] = ts(lh.commence_time)
    lh = lh.dropna(subset=["rec", "ck"])
    lh = lh.rename(columns={"home_team": "feed_home",
                            "away_team": "feed_away"})

    m = t[["game_id", "bet_type", "kick", "toward", "home_team",
           "away_team"]].merge(lh, on="game_id", how="inner")
    m = m[(m.ck - m.kick).abs() <= pd.Timedelta(days=1)]

    # Re-express every snapshot in cfb_tracking's orientation, which is the
    # one predicted_side and `toward` are defined against. Totals are
    # orientation-free and must not be touched.
    same = m.feed_home == m.home_team
    flip = m.feed_home == m.away_team
    stray = ~(same | flip)
    if stray.any():
        bad = m[stray].game_id.nunique()
        print(f"  WARNING: {int(stray.sum())} snapshot(s) across {bad} game(s)"
              f" name a home team on neither side of the board -- dropped")
        m = m[~stray].copy()
        same, flip = m.feed_home == m.home_team, m.feed_home == m.away_team
    n_flip = int((flip & (m.bet_type == "spread")).sum())
    if n_flip:
        print(f"  {n_flip} spread snapshot(s) across "
              f"{m[flip].game_id.nunique()} neutral-site game(s) re-oriented "
              f"to the board's home team")
    m["spread_home"] = np.where(flip, -m.spread_home, m.spread_home)

    m["lvl"] = np.where(m.bet_type == "spread", m.spread_home, m.total)
    m = m.dropna(subset=["lvl"])
    m["db"] = (m.kick - m.rec).dt.total_seconds() / 86400
    m = m[(m.db >= 0) & (m.db <= WINDOW)].sort_values("rec")

    wo = (m.groupby(["game_id", "bet_type"]).head(1)
          [["game_id", "bet_type", "lvl"]].rename(columns={"lvl": "wk_open"}))
    path = m.merge(wo, on=["game_id", "bet_type"])
    # + = the market came TOWARD our side since the weekly opener
    path["rel"] = (path.lvl - path.wk_open) * path.toward

    sp = pd.DataFrame(fetch_all("cfb_public_splits",
                                columns="game_id,bet_type,captured_at,"
                                        "home_bets_pct,away_bets_pct"))
    sp["c"] = ts(sp.captured_at)
    sp = sp.merge(t[["game_id", "bet_type", "kick"]],
                  on=["game_id", "bet_type"], how="inner")
    sp["db"] = (sp.kick - sp.c).dt.total_seconds() / 86400
    sp = sp[sp.db >= 0].sort_values("c")

    t = t.merge(wo, on=["game_id", "bet_type"], how="inner")
    return t, path[["game_id", "bet_type", "lvl", "rel", "db"]], sp


def as_of(t, path, sp, T):
    """Every column read strictly at least T days before kickoff."""
    p = path[path.db >= T].sort_values("db")
    snap = (p.groupby(["game_id", "bet_type"]).head(1)
            [["game_id", "bet_type", "lvl", "rel"]]
            .rename(columns={"lvl": "lv_T", "rel": "move_T"}))
    s = sp[sp.db >= T].sort_values("db")
    tix = (s.groupby(["game_id", "bet_type"]).head(1)
           [["game_id", "bet_type", "home_bets_pct", "away_bets_pct"]])

    d = t.merge(snap, on=["game_id", "bet_type"], how="inner") \
         .merge(tix, on=["game_id", "bet_type"], how="left")
    ours = d.predicted_side.isin(["home", "over"])
    d["our_tix"] = np.where(ours, d.home_bets_pct, d.away_bets_pct)
    d["result_T"] = grade(d.bet_type.values, d.lv_T.values.astype(float),
                          d.home_score.values, d.away_score.values,
                          d.predicted_side.values).values
    return d


def wilson(w, l, z=1.96):
    """95% interval on the win rate. Printed because a point estimate on 50
    games is the single most misread number in this project."""
    n = w + l
    ph = w / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return f"[{c - hw:.1%}, {c + hw:.1%}]  (break-even {BREAK_EVEN:.1%})"


def cell(res, label, width=32, indent=4):
    w = int((res == "win").sum())
    l = int((res == "loss").sum())
    pu = int((res == "push").sum())
    pad = " " * indent
    if w + l == 0:
        print(f"{pad}{label:<{width}}  n=0")
        return (0, 0)
    roi = (w * VIG_RETURN - l) / (w + l)
    pv = binomtest(w, w + l, BREAK_EVEN, alternative="greater").pvalue
    tag = f"{w}-{l}" + (f"-{pu}" if pu else "")
    print(f"{pad}{label:<{width}} {tag:>9s} {w/(w+l):6.1%}  "
          f"ROI {roi*100:+6.1f}%  p={pv:.3f}  n={w+l}")
    return (w, l)


def run(d, T):
    r1 = d.move_T >= MOVE_BAR
    has = d.our_tix.notna()
    r2 = has & (d.our_tix < TICKET_BAR)
    print(f"\n  {'='*68}\n  READ AT T = {T} DAYS OUT   "
          f"({len(d)} markets with a price that early, "
          f"{int(has.sum())} with a split)\n  {'='*68}")
    cell(d.result_T, "no filter")
    a = cell(d[r1].result_T, "rule 1: moved >=1.5 toward us")
    b = cell(d[~r1].result_T, "rule 1 fails")
    if sum(a) and sum(b):
        print(f"      rule 1 vs not, Fisher p = "
              f"{fisher_exact([list(a), list(b)])[1]:.4f}")
    c = cell(d[r1 & r2].result_T, "BOTH rules")
    e = cell(d[r1 & has & ~r2].result_T, "rule 1 yes, tickets >=50")
    if sum(c) and sum(e):
        print(f"      does rule 2 add anything? Fisher p = "
              f"{fisher_exact([list(c), list(e)])[1]:.4f}")
    n_nosplit = int((r1 & ~has).sum())
    if n_nosplit:
        print(f"      ({n_nosplit} rule-1 markets had NO split by T and are "
              f"excluded from the rule-2 cells)")

    for bt in ("spread", "total"):
        s = d[d.bet_type == bt]
        print(f"\n    -- {bt}s (n={len(s)}) --")
        s1 = s.move_T >= MOVE_BAR
        sh = s.our_tix.notna()
        s2 = sh & (s.our_tix < TICKET_BAR)
        g1 = cell(s[s1].result_T, "rule 1 only", indent=6)
        if sum(g1):
            print(f"        Wilson 95% {wilson(*g1)}")
        cell(s[s1 & s2].result_T, "BOTH rules", indent=6)
        # Does rule 2 add anything WITHIN this market? Only comparable on
        # rows where the split is actually known, so the no-split rows are
        # dropped from BOTH arms rather than from one.
        kn = s[s1 & sh]
        lo = cell(kn[kn.our_tix < TICKET_BAR].result_T,
                  "  rule1 + tix <50", indent=6)
        hi = cell(kn[kn.our_tix >= TICKET_BAR].result_T,
                  "  rule1 + tix >=50", indent=6)
        if sum(lo) and sum(hi):
            print(f"        rule 2's contribution, Fisher p = "
                  f"{fisher_exact([list(lo), list(hi)])[1]:.4f}")
        aw = cell(s[s.move_T <= -MOVE_BAR].result_T,
                  "VETO side: ran >=1.5 AWAY", indent=6)
        rest = cell(s[s.move_T > -MOVE_BAR].result_T,
                    "everything else", indent=6)
        if sum(aw) and sum(rest):
            print(f"        veto vs rest, Fisher p = "
                  f"{fisher_exact([list(aw), list(rest)])[1]:.4f}")


def compare():
    print(f"\n{'='*72}\nFOR CONTRAST -- two_rule_filter_check.py's "
          f"CLOSE-referenced verified cells\n{'='*72}")
    print("""    no filter                     371-357  51.0%  n=728
    rule 1 only (open->close)     143-78   64.7%  n=221
    BOTH rules                     77-35   68.8%  n=112
      both, spread                 43-13   76.8%  n=56
      both, total                  34-22   60.7%  n=56
    both rules, regraded at close   70-41   63.1%  n=111

    Those use clv_points, which is open-to-CLOSE, so rule 1 there is only
    knowable once the market has closed. The cells above are the same rules
    read at a moment you could have acted on.""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="include picks with no pre-kickoff log entry")
    a = ap.parse_args()

    t, path, sp = load()
    print(f"{'='*72}\nCOLLEGE TWO-RULE GATE, READ AT A HORIZON\n{'='*72}")
    print(f"{len(t)} graded picks with a side and a {BOOK} opener inside "
          f"{WINDOW}d | {int(t.verified.sum())} verified pre-kickoff")
    use = t if a.all else t[t.verified]
    reg = use[use.phase == "regular"]
    post = use[use.phase == "postseason"]
    print(f"using {'ALL' if a.all else 'VERIFIED'} -> {len(use)} picks "
          f"({len(reg)} regular, {len(post)} postseason)")

    for T in HORIZONS:
        d = as_of(reg, path, sp, T)
        if len(d):
            run(d, T)

    print(f"\n{'='*72}\nPOSTSEASON, REPORTED SEPARATELY -- never pooled above"
          f"\n{'='*72}")
    if post.empty:
        print("  no graded postseason picks yet.")
    else:
        d = as_of(post, path, sp, 1.0)
        if d.empty:
            print("  postseason picks exist but none has a price 1 day out.")
        else:
            run(d, 1.0)
    print("""
  The models have never seen a postseason game -- build_cfb_dataset.py takes
  seasonType="regular" only -- so a bowl cell is an out-of-sample test of a
  DIFFERENT population, not a continuation of the regular-season sample. It
  cannot confirm or refute the cells above on its own. Read it as its own
  question: does the movement signal survive in a game type the model was
  never fit on, with three weeks of layoff and opt-outs the features do not
  encode?""")
    if a.compare:
        compare()


if __name__ == "__main__":
    main()
