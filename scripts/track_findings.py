"""
The live-claims register: every betting finding still being relied on, each
re-measured from the database and compared with what was recorded when it was
first believed.

WHY THIS EXISTS
The findings in this project live in script docstrings -- nfl_week_board.py,
nfl_gate_from_weekly_open.py, two_rule_filter_check.py, cfb_horizon_gate.py,
nfl_record_by_movement.py. That convention is good: a claim sits next to the
code that produced it, with its date and its caveats. It has one failure mode,
and this project has already hit it twice.

  1. The numbers are hand-dated snapshots. Nothing re-measures them, so a
     claim can quietly stop being true as games are added. two_rule_filter_
     check.py's headline cell went 76.0% -> 62.9% on its first out-of-sample
     split, and that was only caught because somebody re-ran it by hand.
  2. Claims in different files drift apart. On 2026-12-10 nfl_week_board.py
     called the adverse-totals veto 18.2% while cfb_horizon_gate.py measured
     44.2% for the same rule, and the two files had to be reconciled after
     the fact.

check_nfl_invariants.py does this for DATA -- row counts, track-record
figures, provenance guards. Nothing did it for CONCLUSIONS. This does.

HOW TO READ THE OUTPUT
Each row is a claim, its recorded value and date, and the same measurement
re-run now. DRIFT flags a rate that has moved 5+ points. GREW flags a sample
that has grown 20%+, which is the signal to go re-read the claim's caveats
rather than its headline. A claim crossing break-even in either direction is
marked with <-- CROSSED.

The recorded anchors are deliberately hardcoded with dates rather than loaded
from a snapshot file. A snapshot would track run-to-run change; what matters
here is change since the claim was BELIEVED, which is a human event with a
date attached.

NOTHING HERE DECIDES ANYTHING. It is a reading instrument. A drifting claim
is a prompt to re-read the file that owns it -- the caveats are there, not
here, and most of these claims are provisional by their own admission.

POSTSEASON IS TRACKED SEPARATELY, AND THAT IS NOT A TECHNICALITY
The CFB anchors are regular-season only. build_cfb_dataset.py fetches
seasonType="regular" in three places, so the models have never seen a bowl or
a playoff game; log_cfb_predictions.py logs them anyway as a declared
extrapolation. Pooling them would move an anchor for a reason unrelated to
whether the claim is wrong. They get their own rows, anchored at 0-0.

The split is by KICKOFF DATE, not by `week`, because week cannot do it: of the
ten December spread markets, eight carry week=1 and one carries NULL. Only
ARMY @ NAVY on 12-12 is labelled correctly, and it is regular season.

WHAT IS NOT TRACKED, AND WHY
Nothing from weeks 7-13 of the NFL 2026 season is anchored on open_line: that
column is an offseason placeholder for those weeks (see log_clv_predictions.py)
and a claim measured against it cannot be revisited meaningfully. The NFL
rows below are all graded at the weekly opener or at a horizon price.

Usage:
    python scripts/track_findings.py
    python scripts/track_findings.py --nfl
    python scripts/track_findings.py --cfb
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

warnings.filterwarnings("ignore")

from nfl_confirmation_backtest import grade

BREAK_EVEN = 110 / 210
BAR = 1.5
TICKET_BAR = 50.0
DRIFT_PTS = 5.0        # rate points of movement worth flagging
GROWTH = 0.20          # fractional sample growth worth flagging


def wl(res):
    return (int((res == "win").sum()), int((res == "loss").sum()))


def rate(w, l):
    return w / (w + l) if w + l else float("nan")


def wilson(w, l, z=1.96):
    n = w + l
    if not n:
        return (float("nan"), float("nan"))
    ph = w / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (c - hw, c + hw)


# ---------------------------------------------------------------- NFL
def at_horizon(path, T, tag):
    """Level and movement as of the last snapshot at least T days pre-kickoff."""
    p = path[path.db >= T].sort_values("db")
    return (p.groupby(["game_id", "bet_type"]).head(1)
            [["game_id", "bet_type", "lvl", "rel"]]
            .rename(columns={"lvl": f"lv{tag}", "rel": f"rel{tag}"}))


def horizon_rows(d, path):
    """The 2026-12-15 sweep: the same >=1.5 spread rule read at five horizons,
    each graded at that horizon's own price. The point of tracking this is
    that the board's EARLY_T cutoff is set off the 5d cell, which is the
    smallest and least significant number in the table."""
    anchors = {"5": (10, 10), "4": (14, 9), "3": (16, 11),
               "2": (16, 11), "1": (15, 8)}
    e = d
    for T, tag in [(5.0, "5"), (4.0, "4"), (3.0, "3"), (2.0, "2"), (1.0, "1")]:
        e = e.merge(at_horizon(path, T, tag), on=["game_id", "bet_type"],
                    how="inner")
    sp = e[e.bet_type == "spread"].copy()
    out = []
    for tag in ["5", "4", "3", "2", "1"]:
        x = sp[sp[f"rel{tag}"] >= BAR].copy()
        res = grade(x.bet_type.values, x[f"lv{tag}"].values.astype(float),
                    x.home_score.values, x.away_score.values,
                    x.predicted_side.values).values
        out.append((f"NFL spreads >=1.5, read AND priced {tag}d out",
                    "nfl_week_board", anchors[tag], "2026-12-15", wl(res)))

    # why the sweep slopes: when did the move arrive?
    one = sp[sp.rel1 >= BAR]
    for lab, x, anc in [("  of the 1d arm, move already there at 5d",
                         one[one.rel5 >= BAR], (7, 6)),
                        ("  of the 1d arm, move arrived after 5d",
                         one[one.rel5 < BAR], (8, 2))]:
        res = grade(x.bet_type.values, x.lv1.values.astype(float),
                    x.home_score.values, x.away_score.values,
                    x.predicted_side.values).values
        out.append((lab, "nfl_week_board", anc, "2026-12-15", wl(res)))
    return out


def nfl_rows():
    from nfl_gate_from_weekly_open import load
    d, path = load()
    s = at_horizon(path, 1.0, "1")
    h = d.merge(s, on=["game_id", "bet_type"], how="inner")
    h["result_1"] = grade(h.bet_type.values, h.lv1.values.astype(float),
                          h.home_score.values, h.away_score.values,
                          h.predicted_side.values).values
    sp = h[h.bet_type == "spread"]
    to = h[h.bet_type == "total"]

    out = []
    out.append(("NFL spreads moved >=1.5, at the 1d price", "nfl_week_board",
                (15, 8), "2026-12-10", wl(sp[sp.rel1 >= BAR].result_1)))
    out += horizon_rows(d, path)
    out.append(("NFL spreads did not move, 1d price", "nfl_week_board",
                (50, 53), "2026-12-10", wl(sp[sp.rel1 < BAR].result_1)))
    out.append(("NFL totals moved >=1.5, at the 1d price", "nfl_week_board",
                (22, 19), "2026-12-10", wl(to[to.rel1 >= BAR].result_1)))
    out.append(("NFL totals ran >=1.5 AWAY by 1d  [magnitude disputed]",
                "nfl_week_board", (4, 18), "2026-12-10",
                wl(to[to.rel1 <= -BAR].result_wk)))

    # the season record on picks, at the reference that actually existed:
    # open_line for weeks 5-6 (age 0.0d), the weekly opener from week 7 on
    d["result_best"] = np.where(d.week <= 6, d.result, d.result_wk)
    pk = d[d.pick]
    out.append(("NFL 2026 model picks, blended best estimate",
                "this session", (45, 44), "2026-12-10",
                wl(pk.result_best)))
    out.append(("  of those, spreads", "this session", (34, 32),
                "2026-12-10", wl(pk[pk.bet_type == "spread"].result_best)))
    out.append(("  of those, totals", "this session", (11, 12),
                "2026-12-10", wl(pk[pk.bet_type == "total"].result_best)))

    # RLM: does the ticket filter add anything inside the moved arm?
    mv = d[(d.peak_wk >= BAR) & d.our_tix.notna()]
    lo = wl(mv[mv.our_tix < TICKET_BAR].result_wk)
    hi = wl(mv[mv.our_tix >= TICKET_BAR].result_wk)
    pv = fisher_exact([list(lo), list(hi)])[1] if sum(lo) and sum(hi) else None
    return out, [("NFL rule 2 (RLM) contribution inside the moved arm",
                  "nfl_gate_from_weekly_open", 0.532, "2026-12-09", pv,
                  f"tix<50 {lo[0]}-{lo[1]} vs tix>=50 {hi[0]}-{hi[1]}")]


# ---------------------------------------------------------------- CFB
def cfb_rows():
    """CFB claims, REGULAR SEASON ONLY.

    The anchors below were recorded on a 732-pick regular-season sample. Bowls
    and the playoff are a different population -- the models were fit on
    seasonType="regular" only and have never seen a postseason game -- so
    letting them flow into these rows would move an anchor for a reason that
    has nothing to do with the claim being wrong. They get their own rows via
    cfb_postseason_rows(), and the two are never pooled.

    Note that `week` cannot do this split: eight of the ten December spread
    markets carry week=1 and one carries NULL. The cut is by kickoff date.
    """
    from cfb_horizon_gate import load, as_of
    t, path, sp = load()
    d = as_of(t[t.verified & (t.phase == "regular")], path, sp, 1.0)
    s = d[d.bet_type == "spread"]
    to = d[d.bet_type == "total"]
    r1s = s.move_T >= BAR
    kn = s[r1s & s.our_tix.notna()]

    out = []
    out.append(("CFB no filter, at the 1d price", "cfb_horizon_gate",
                (369, 356), "2026-12-10", wl(d.result_T)))
    out.append(("CFB spreads rule 1, at the 1d price", "cfb_horizon_gate",
                (59, 37), "2026-12-10", wl(s[r1s].result_T)))
    out.append(("CFB spreads rule 1+2, at the 1d price", "cfb_horizon_gate",
                (34, 14), "2026-12-10",
                wl(s[r1s & (s.our_tix < TICKET_BAR)].result_T)))
    out.append(("CFB totals rule 1, at the 1d price", "cfb_horizon_gate",
                (44, 35), "2026-12-10", wl(to[to.move_T >= BAR].result_T)))
    out.append(("CFB totals ran >=1.5 AWAY by 1d", "cfb_horizon_gate",
                (34, 43), "2026-12-10",
                wl(to[to.move_T <= -BAR].result_T)))

    lo = wl(kn[kn.our_tix < TICKET_BAR].result_T)
    hi = wl(kn[kn.our_tix >= TICKET_BAR].result_T)
    pv = fisher_exact([list(lo), list(hi)])[1] if sum(lo) and sum(hi) else None
    return out, [("CFB rule 2 contribution, spreads, at 1d",
                  "cfb_horizon_gate", 0.4499, "2026-12-10", pv,
                  f"tix<50 {lo[0]}-{lo[1]} vs tix>=50 {hi[0]}-{hi[1]}")]


def cfb_postseason_rows():
    """Bowls and the playoff, tracked on their own. Anchored at 0-0 on
    purpose: there was nothing graded when the register was written, so any
    record here is new information rather than drift in an existing claim.

    This is the out-of-sample split the regular-season cells badly need, and
    it is NOT a clean one. Read a result here as "does the signal survive in a
    game type the model was never fit on", not as "the 61.5% was right/wrong".
    """
    from cfb_horizon_gate import load, as_of
    t, path, sp = load()
    post = t[t.verified & (t.phase == "postseason")]
    if post.empty:
        return []
    d = as_of(post, path, sp, 1.0)
    if d.empty:
        return []
    s = d[d.bet_type == "spread"]
    to = d[d.bet_type == "total"]
    return [
        ("CFB POSTSEASON no filter, 1d price", "cfb_horizon_gate",
         (0, 0), "2026-12-10", wl(d.result_T)),
        ("CFB POSTSEASON spreads rule 1, 1d price", "cfb_horizon_gate",
         (0, 0), "2026-12-10", wl(s[s.move_T >= BAR].result_T)),
        ("CFB POSTSEASON totals rule 1, 1d price", "cfb_horizon_gate",
         (0, 0), "2026-12-10", wl(to[to.move_T >= BAR].result_T)),
    ]


def td_rows():
    """Touchdown-prop claims. These are actual/expected RATIOS, not records.

    The null is "the de-vigged closing price is already right", so 1.00 is the
    neutral value here, not a win rate, and break-even does not apply. Tracked
    because the flat-player result is the one live TD-props finding and its
    sample grows every week.
    """
    from td_props_analysis import (board_with_devigs, attach_results,
                                   consensus_drift, poisson_binomial_z,
                                   status_at_kick)
    from score_week import fetch_all
    props = pd.DataFrame(fetch_all("nfl_td_props"))
    if props.empty:
        return []
    props = props[props.book != "circasports"]
    results = pd.DataFrame(fetch_all("nfl_td_results"))
    lh = pd.DataFrame(fetch_all("line_history",
                                columns="game_id,total,recorded_at"))
    lh = lh.dropna(subset=["total"]).sort_values("recorded_at")
    board = attach_results(board_with_devigs(props, dict(zip(lh.game_id,
                                                             lh.total))),
                           results)
    dr = consensus_drift(props)
    if board.empty or dr.empty or "hit" not in board:
        return []
    d = board[board.hit.notna()].merge(dr, on=["event_id", "market", "player"],
                                       how="inner")
    d = d[d.p_power.notna()]
    if d.empty:
        return []

    def ratio(g):
        if len(g) < 25:
            return None
        act, exp, z, pv = poisson_binomial_z(g.hit.to_numpy(),
                                             g.p_power.to_numpy())
        return (act / exp, z, pv, len(g))

    # the injury-excluded arms are the HONEST versions of the three above:
    # a player whose last pre-kickoff designation was out or doubtful could
    # not score, so leaving him in measures dead prices rather than market
    # attention. Both are tracked -- the raw rows are what was published, the
    # excluded rows are what should be believed.
    inj = pd.DataFrame(fetch_all("nfl_injury_log"))
    dd = status_at_kick(d, inj) if not inj.empty else d.assign(status_pre=None)
    sick = dd.status_pre.isin(["out", "doubtful"])
    cl = dd[~sick]

    return [r for r in [
        ("TD props: flat players vs their closing price", "td_props_analysis",
         0.81, "2026-12-10", ratio(d[d.drift.abs() < 0.01])),
        ("  same, excluding out/doubtful at kickoff", "td_props_analysis",
         0.88, "2026-12-10", ratio(cl[cl.drift.abs() < 0.01])),
        ("TD props: price shortened >=1pt", "td_props_analysis",
         1.02, "2026-12-10", ratio(d[d.drift >= 0.01])),
        ("  same, excluding out/doubtful", "td_props_analysis",
         1.08, "2026-12-10", ratio(cl[cl.drift >= 0.01])),
        ("TD props: price drifted out >=1pt", "td_props_analysis",
         1.11, "2026-12-10", ratio(d[d.drift <= -0.01])),
        ("  same, excluding out/doubtful  [unexpected, not claimed]",
         "td_props_analysis", 1.16, "2026-12-10",
         ratio(cl[cl.drift <= -0.01])),
        ("TD props: DEAD prices (flat + ruled out) -- avoid, not a bet",
         "td_props_analysis", 0.07, "2026-12-10",
         ratio(dd[sick & (dd.drift.abs() < 0.01)])),
    ] if r[4] is not None]


def report_ratio(rows):
    """Actual/expected rows. 1.00 is neutral; there is no break-even."""
    print(f"\n  {'claim':<56} {'recorded':>9} {'now':>9} {'z':>7} "
          f"{'p':>7} {'n':>6}  flags")
    print(f"  {'-'*56} {'-'*9} {'-'*9} {'-'*7} {'-'*7} {'-'*6}  {'-'*12}")
    for label, owner, rec, when, now in rows:
        r, z, pv, n = now
        flags = []
        if abs(r - rec) >= 0.05:
            flags.append("DRIFT")
        if (rec < 1.0) != (r < 1.0):
            flags.append("<-- CROSSED 1.00")
        print(f"  {label:<56} {rec:9.2f} {r:9.2f} {z:+7.2f} {pv:7.3f} "
              f"{n:6d}  {' '.join(flags)}")


def report(rows):
    print(f"\n  {'claim':<52} {'recorded':>14} {'now':>14}  flags")
    print(f"  {'-'*52} {'-'*14} {'-'*14}  {'-'*20}")
    for label, owner, rec, when, now in rows:
        rw, rl = rec
        nw, nl = now
        rr, nr = rate(rw, rl), rate(nw, nl)
        flags = []
        if rw + rl and nw + nl:
            if abs(nr - rr) * 100 >= DRIFT_PTS:
                flags.append("DRIFT")
            if (nw + nl) >= (rw + rl) * (1 + GROWTH):
                flags.append("GREW")
            if (rr >= BREAK_EVEN) != (nr >= BREAK_EVEN):
                flags.append("<-- CROSSED break-even")
        rtag = f"{rw}-{rl} {rr:.1%}"
        ntag = f"{nw}-{nl} {nr:.1%}" if nw + nl else "n=0"
        print(f"  {label:<52} {rtag:>14} {ntag:>14}  {' '.join(flags)}")
        if nw + nl:
            lo, hi = wilson(nw, nl)
            pv = binomtest(nw, nw + nl, BREAK_EVEN,
                           alternative="greater").pvalue
            print(f"      95% [{lo:.1%}, {hi:.1%}]  p={pv:.3f}   "
                  f"({owner}, {when})")


def report_p(rows):
    for label, owner, rec, when, now, detail in rows:
        if now is None:
            print(f"\n  {label}\n    recorded p={rec:.4f} -> not measurable now")
            continue
        moved = "DRIFT" if abs(now - rec) > 0.15 else ""
        cross = ("<-- CROSSED 0.05" if (rec < 0.05) != (now < 0.05) else "")
        print(f"\n  {label}")
        print(f"    recorded p={rec:.4f} ({owner}, {when})  ->  "
              f"now p={now:.4f}   {moved} {cross}")
        print(f"    {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfl", action="store_true")
    ap.add_argument("--cfb", action="store_true")
    a = ap.parse_args()
    both = not (a.nfl or a.cfb)

    print("=" * 94)
    print("LIVE CLAIMS REGISTER -- recorded value vs the same measurement "
          "re-run now")
    print("=" * 94)
    print(f"  break-even {BREAK_EVEN:.1%} | DRIFT = rate moved "
          f"{DRIFT_PTS:.0f}+ pts | GREW = sample up {GROWTH:.0%}+")

    if both or a.nfl:
        print("\n" + "=" * 94 + "\nNFL\n" + "=" * 94)
        rows, prow = nfl_rows()
        report(rows)
        report_p(prow)
    if both or a.cfb:
        print("\n" + "=" * 94 + "\nCOLLEGE -- REGULAR SEASON\n" + "=" * 94)
        rows, prow = cfb_rows()
        report(rows)
        report_p(prow)

        print("\n" + "=" * 94 +
              "\nCOLLEGE -- POSTSEASON (separate sample, never pooled above)"
              "\n" + "=" * 94)
        prows = cfb_postseason_rows()
        if not prows:
            print("  nothing graded yet. Bowls and the playoff run "
                  "2026-12-15 onward.")
        else:
            report(prows)
        print("  Apples to oranges by construction: the models were fit on "
              "regular-season\n  games only, so these test a population they "
              "have never seen. A record here\n  is its own question, not a "
              "verdict on the regular-season cells.")

    if both:
        print("\n" + "=" * 94 +
              "\nTOUCHDOWN PROPS -- actual/expected, where 1.00 is neutral"
              "\n" + "=" * 94)
        tr = td_rows()
        if not tr:
            print("  nothing gradeable yet.")
        else:
            report_ratio(tr)
            print("  Still phase 0: captured and graded, never modelled or "
                  "bet.")
            print("  The injury confound was CHECKED 2026-12-10 and is real "
                  "but partial -- the")
            print("  flat row moves 0.81 -> 0.88 and stays significant, so "
                  "about a third of it")
            print("  was dead prices. The excluded rows are the ones to "
                  "believe. The 1.16")
            print("  drifted-out row is unexpected and deliberately not "
                  "claimed; it points the")
            print("  opposite way to the hypothesis. See td_props_analysis.py.")

    print("\n" + "=" * 94)
    print("A flagged row is a prompt to re-read the file that owns the claim.")
    print("The caveats live there. Most of these are provisional by their own")
    print("admission -- in particular every CFB cell is in-sample on one")
    print("season, and that file's first out-of-sample split cost its")
    print("headline thirteen points.")
    print("=" * 94)


if __name__ == "__main__":
    main()
