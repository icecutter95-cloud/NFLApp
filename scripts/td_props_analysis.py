"""
The four touchdown-prop questions, in one place, runnable weekly.

Every section prints its sample size first and refuses to conclude below a
stated minimum. Most of them will say "not enough yet" for several weeks --
that is the honest output of a harness built before the data, and it is built
first so the collection it depends on starts now rather than after someone
thinks of it.

  1  DE-VIG          multiplicative vs power vs Shin. How much do they even
                     disagree, and which one calibrates once results exist?
  2  CALIBRATION     de-vigged probability against realised hit rate. The acid
                     test: if 10% players hit 7% of the time, every EV on the
                     board is overstated by three points and nothing else here
                     matters.
  3  MOVEMENT        does a shortening price predict scoring, beyond what its
                     own closing price already says? Same question the CLV work
                     asks about spreads, on a market with ~25x the sample.
  4  REPRICING       when a player's injury status changes, how long until each
                     book moves his team-mates' prices? The one plausible edge
                     here that rests on speed rather than forecasting.

ANSWERED 2026-12-10 (9,172 graded player-markets, 130 games)

Section 3 was a STUB until today. It printed "rerun once games that were
captured have been played", which read like a data gate but was not one --
section_movement() was only ever passed the price rows, never the graded
board, so the outcome test had simply never been written. It had been
answerable for weeks.

  1  DE-VIG     power wins. Like-for-like on the 4,642 markets where all three
                are defined: power 0.549% weighted absolute error, Shin
                0.616%, multiplicative 0.817%.
  2  CALIBRATION p_power holds up. Worst band is 0.10-0.15 (predicted 12.3%,
                actual 10.2%). Multiplicative understates heavy favourites by
                8 points in the top band, which is the favourite-longshot bias
                appearing exactly where theory puts it.

  3  MOVEMENT   NO. A shortening price does not beat its own closing price:
                                     n      actual/expected    z        p
                 shortened >=1pt     789        1.02         +0.29    0.773
                 drifted out >=1pt  1637        1.11         +1.91    0.056
                 flat within 1pt    6746        0.81         -3.90    0.000
                If movement carried information the first row would sit above
                1.00 and the third below it. Instead the drifted-OUT row is
                the mildly positive one -- the wrong direction for the
                hypothesis -- and nothing on the shortened side is
                distinguishable from the close.

                THE REAL FINDING IS THE FLAT ROW. A player no book repriced
                hits 19% less often than his own de-vigged closing price says,
                z=-3.90, and it is monotone across closing-probability bands
                (x0.69, 0.81, 0.80, 0.93). Within a band all three groups
                share the same de-vig target, so this is not a target
                artefact: at the same quoted probability, the unrepriced
                player is materially worse than the repriced one. A quoted 3%
                on a player with no market is closer to fiction than to a
                price.

                CONFOUND CHECKED 2026-12-10, AND IT IS REAL BUT PARTIAL.
                The suspicion was that a player ruled OUT after his price was
                posted, and never repriced, is flat by construction and cannot
                score -- making the flat row a measure of dead prices rather
                than of market attention. Excluding every player-market whose
                last pre-kickoff designation in nfl_injury_log was out or
                doubtful (471 of 9,172):

                                        all      excl. out/doubtful
                  shortened >=1pt    1.02 p=0.773   1.08  z=+1.00  p=0.319
                  flat within 1pt    0.81 p=0.000   0.88  z=-2.41  p=0.016
                  drifted out >=1pt  1.11 p=0.056   1.16  z=+2.77  p=0.006

                The flat row moves 0.81 -> 0.88 and STAYS significant. So
                roughly a third of the shortfall was dead prices and the rest
                is not: at the same quoted probability, a player nobody
                repriced is still ~12% worse than his price says. The finding
                survives its own best counter-explanation, weakened.

                THE DEAD PRICES THEMSELVES ARE THE STRONGEST EFFECT HERE.
                The 375 excluded flat player-markets scored 2 times against
                29.1 expected -- a ratio of 0.07. Books leave a number up on a
                man who cannot play, and that number is worth almost nothing.
                It is also not a bet: the designation is public before
                kickoff, so this is a thing to avoid, not an edge to take.

                ONE UNEXPECTED RESULT, FLAGGED NOT CLAIMED. After the
                exclusion the DRIFTED-OUT arm is the significant one: ratio
                1.16, z=+2.77, p=0.006 on 1,576 markets -- players whose price
                lengthened but who played anyway beat their closing price.
                That is the opposite direction to the hypothesis this section
                was built to test. Treat it as a hypothesis for next season,
                not a finding: it is one of three arms at one of several
                thresholds, the exclusion that produced it removed 61 dead
                markets from this very arm, and it is in-sample on a partial
                season. Nothing has been bet on it.

                COVERAGE LIMIT. Only 38.1% of graded player-markets carry any
                pre-kickoff designation, the log began 2026-10-09, and 122
                markets kicked off before it existed. Absence from the log is
                treated as "never designated", NOT as healthy, and the
                exclusion removes only EXPLICIT out/doubtful -- so players who
                were questionable and sat are still in the clean arm. The
                check therefore understates the confound rather than
                overstating it.

  4  REPRICING  A RANKING ONLY, and a coarse one. Capture passes arrive 3.4 a
                day, median 6.5h apart, against the 12 the cron asks for. A
                change is first SEEN at the next pass, so a book repricing in
                ten minutes is recorded ~3.2h late and no median can fall
                below that. The printed medians (fanatics 5.9h to betmgm
                18.2h) are NOT reaction times. Only the fanatics-vs-betmgm
                contrast clears one full pass; every adjacent pair is within
                sampling noise. Measuring real speed needs a second workflow
                in the other wave-pair, not a tighter cron.

STILL PHASE 0 -- nothing here has been modelled or bet. Section 3 closing
negative is the useful outcome: it removes the prop-movement idea from the
board rather than leaving it as a maybe.

Needs nfl_td_props (append-only prices), nfl_td_results (play-by-play truth)
and nfl_injury_log (append-only status changes, which only began on
2026-10-08 -- section 4 cannot see further back than that).

Usage:
    python scripts/td_props_analysis.py
    python scripts/td_props_analysis.py --market first
"""

import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest

warnings.filterwarnings("ignore")

from score_week import fetch_all, ts

# Below these, a section reports its sample and stops.
MIN_GRADED = 200          # calibration
MIN_MOVES = 150           # movement, descriptive
MIN_MOVE_GRADED = 200     # movement, the outcome test
MIN_EVENTS = 15           # repricing
PASS_GAP_H = 0.33         # a new capture pass if >20 min since the last row

# Measured on 2,214 games: scorers = -0.101 + 0.0998 x total.
SCORERS_A, SCORERS_B, SCORERS_MEAN = -0.101, 0.0998, 4.43


def implied(american):
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, 100.0 / (a + 100.0), -a / (-a + 100.0))


def payout(american):
    a = np.asarray(american, dtype=float)
    return np.where(a > 0, a / 100.0, 100.0 / -a)


# ---------------------------------------------------------------------------
# 1. De-vig methods
# ---------------------------------------------------------------------------

def devig_multiplicative(q, target):
    """Scale every probability by the same factor. Overstates longshots."""
    s = q.sum()
    return q * target / s if s > 0 else q


def devig_power(q, target):
    """Find k with sum(q^k) = target.

    Raising to a power > 1 shrinks small probabilities proportionally more than
    large ones, which is the direction the favourite-longshot bias needs: books
    hold more on a +3000 player than on a -200 one, so his raw price overstates
    him by more.
    """
    q = np.clip(q, 1e-9, 1 - 1e-9)
    if q.sum() <= target:
        return devig_multiplicative(q, target)
    try:
        k = brentq(lambda k: (q ** k).sum() - target, 1.0, 25.0, xtol=1e-8)
    except ValueError:
        return devig_multiplicative(q, target)
    return q ** k


def devig_shin(q, target=1.0):
    """Shin's model: price includes a share z of better-informed money.

    Defined for a complete market whose true probabilities sum to 1, so it is
    applied to FIRST TD only. Anytime is not a complete market -- each player
    is his own binary -- and pretending otherwise would be a worse error than
    the longshot bias it is meant to fix.
    """
    s = q.sum()
    if s <= 0 or abs(target - 1.0) > 1e-6:
        return None

    # RAW probabilities and their raw sum, not normalised ones. The overround
    # IS the quantity Shin attributes to informed money, so dividing it out
    # first destroys the thing being solved for: z collapses to zero and the
    # method silently degenerates into the multiplicative de-vig it was meant
    # to improve on. (It did exactly that until this comment existed -- the two
    # columns printed identical numbers to four decimals.)
    def shin_p(z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))

    try:
        z = brentq(lambda z: shin_p(z).sum() - 1.0, 1e-9, 0.6, xtol=1e-10)
    except ValueError:
        return devig_multiplicative(q, target)
    return shin_p(z)


def board_with_devigs(props: pd.DataFrame, totals: dict) -> pd.DataFrame:
    """Latest pre-kickoff price per book -> per-player consensus + 3 de-vigs."""
    p = props.copy()
    p["captured_at"] = ts(p.captured_at)
    p["kick"] = ts(p.commence_time)
    p = p[p.captured_at < p.kick]
    if p.empty:
        return pd.DataFrame()
    p["q"] = implied(p.price)
    latest = (p.sort_values("captured_at")
              .groupby(["event_id", "market", "book", "player"]).tail(1))
    per = (latest.groupby(["event_id", "market", "player", "player_id",
                           "home_team", "away_team", "kick"], as_index=False)
           .agg(n_books=("book", "size"), best_price=("price", "max"),
                q_med=("q", "median")))

    out = []
    for (ev, mkt), d in per.groupby(["event_id", "market"]):
        tot = totals.get(ev)
        target = (1.0 if mkt == "first"
                  else (SCORERS_A + SCORERS_B * tot if tot else SCORERS_MEAN))
        q = d.q_med.to_numpy()
        d = d.copy()
        d["target"] = target
        d["p_mult"] = devig_multiplicative(q, target)
        d["p_power"] = devig_power(q, target)
        sh = devig_shin(q, target)
        d["p_shin"] = sh if sh is not None else np.nan
        out.append(d)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------

def attach_results(board: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Join on team pair, never the Odds API event id (it gets re-issued)."""
    if board.empty or results.empty:
        return board.assign(hit=np.nan)
    res = results.copy()
    res["key"] = res.home_team + "_" + res.away_team
    sched = res.groupby(["key", "game_id"], as_index=False).week.first()
    b = board.copy()
    b["key"] = b.home_team + "_" + b.away_team
    b = b.merge(sched, on="key", how="left")
    scored = set(zip(res.game_id, res.player_id))
    firsts = set(zip(res[res.scored_first].game_id, res[res.scored_first].player_id))
    def mark(r):
        if pd.isna(r.game_id) or not r.player_id:
            return np.nan
        tgt = firsts if r.market == "first" else scored
        return float((r.game_id, r.player_id) in tgt)
    b["hit"] = b.apply(mark, axis=1)
    return b


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def section_devig(board):
    print("\n" + "=" * 70)
    print("1. DE-VIG — how much do the three methods disagree?")
    print("=" * 70)
    if board.empty:
        print("  no pre-kickoff prices"); return
    for mkt, d in board.groupby("market"):
        print(f"\n  {mkt} ({len(d)} player-markets, {d.event_id.nunique()} games)")
        print(f"    raw implied sums to {d.q_med.sum() / d.event_id.nunique():.2f} "
              f"per game against a target of {d.target.mean():.2f}")
        short = d[d.best_price <= 300]
        long_ = d[d.best_price >= 1500]
        for lab, sub in (("short (<= +300)", short), ("long (>= +1500)", long_)):
            if sub.empty:
                continue
            m, p = sub.p_mult.mean(), sub.p_power.mean()
            extra = (f", shin {sub.p_shin.mean():.4f}"
                     if sub.p_shin.notna().any() else "")
            print(f"    {lab:16} mult {m:.4f}  power {p:.4f}{extra}"
                  f"   power is {100 * (p / m - 1):+.1f}% vs mult")
        print("    power pulls longshots down and favourites up, which is the")
        print("    direction the favourite-longshot bias requires.")
    print("\n  Which is RIGHT is decided by section 2, not by theory.")


# One definition, shared by the per-method tables and the like-for-like
# comparison under them, so the two can never drift apart.
CAL_BUCKETS = [0, .05, .10, .15, .25, .40, 1.0]


def weighted_abs_error(d, col):
    """Sample-weighted mean |predicted - actual| across the buckets.

    Scored only on rows where `col` is defined, which is exactly why the
    caller has to say WHICH rows -- see the like-for-like block below.
    """
    d = d[d[col].notna()]
    if d.empty:
        return float("nan")
    d = d.assign(b=pd.cut(d[col], CAL_BUCKETS))
    tot = sum(abs(s[col].mean() - s.hit.mean()) * len(s)
              for _, s in d.groupby("b", observed=True))
    return tot / len(d)


def section_calibration(board):
    print("\n" + "=" * 70)
    print("2. CALIBRATION — does a de-vigged probability mean what it says?")
    print("=" * 70)
    g = board[board.hit.notna()]
    print(f"  graded player-markets: {len(g)} (need {MIN_GRADED})")
    if len(g) < MIN_GRADED:
        print("  Not enough yet. Every captured game is still ahead of kickoff,")
        print("  or too few have been graded. This is the section that decides")
        print("  whether any EV on the TDs tab can be trusted, so it is the one")
        print("  to re-run first each week.")
        return
    for col in ("p_mult", "p_power", "p_shin"):
        d = g[g[col].notna()]
        if d.empty:
            continue
        d = d.assign(b=pd.cut(d[col], CAL_BUCKETS))
        print(f"\n  {col}")
        for bucket, sub in d.groupby("b", observed=True):
            exp, act, n = sub[col].mean(), sub.hit.mean(), len(sub)
            print(f"    {str(bucket):14} n={n:4d}  predicted {exp:5.1%}  "
                  f"actual {act:5.1%}  ({act - exp:+.1%})")
        print(f"    weighted absolute error "
              f"{weighted_abs_error(d, col):.3%}   (n={len(d)})")

    # THOSE NUMBERS ARE NOT COMPARABLE TO EACH OTHER.
    # Each is scored on the rows where that method is defined, and Shin is
    # only defined for `first`: on 2026-12-02 it covered 4,148 of 8,190
    # graded markets and none of the 4,042 anytime ones. Every method scores
    # better on `first`, so scoring Shin on that half alone flattered it into
    # looking like the winner -- 0.820% against power's 0.829% -- when on the
    # markets they BOTH cover, power beat it 0.716% to 0.820%.
    #
    # Choosing a de-vig is what section 1 defers to this section for, so the
    # comparison that decides it has to run on one sample.
    cols = [c for c in ("p_mult", "p_power", "p_shin") if g[c].notna().any()]
    common = g.dropna(subset=cols)
    if len(cols) > 1 and 0 < len(common) < len(g):
        print()
        print(f"  like-for-like -- all {len(cols)} methods on the "
              f"{len(common)} markets where every one of them is defined:")
        errs = {c: weighted_abs_error(common, c) for c in cols}
        for col in cols:
            print(f"    {col:<9} weighted absolute error {errs[col]:.3%}")
        best = min(errs, key=errs.get)
        print(f"    -> {best} calibrates best on equal footing")


def capture_cadence(props):
    """Median hours between capture passes, and the floor it puts on any
    measured reaction time.

    A price change is first SEEN at the next pass, so a book that repriced
    instantly is recorded a mean half-gap late. Any "hours to react" number
    this file prints is therefore bounded below by roughly half the median
    gap, and two books whose medians differ by less than one full gap are
    not distinguishable at all.
    """
    t = ts(props.captured_at).sort_values().drop_duplicates()
    if len(t) < 3:
        return None
    starts = t.groupby((t.diff().dt.total_seconds() / 3600 > PASS_GAP_H)
                       .cumsum()).min()
    gaps = starts.diff().dt.total_seconds().div(3600).dropna()
    if gaps.empty:
        return None
    days = (t.max() - t.min()).total_seconds() / 86400
    return {"passes": len(starts), "per_day": len(starts) / days if days else
            float("nan"), "median_gap": gaps.median(),
            "p75_gap": gaps.quantile(0.75)}


def consensus_drift(props):
    """Per PLAYER-MARKET: median open->close drift in implied probability.

    Collapsed across books on purpose. The same player at 8 books is 8 rows
    sharing ONE outcome, so testing at player-book level inflates n roughly
    eightfold and every p-value with it. 56,386 player-books is 9,172
    independent player-markets.

    Restricted to pre-kickoff captures, matching board_with_devigs, so a
    post-kickoff row can never become somebody's "closing" price.
    """
    p = props.copy()
    p["captured_at"] = ts(p.captured_at)
    p["kick"] = ts(p.commence_time)
    p = p[p.captured_at < p.kick]
    if p.empty:
        return pd.DataFrame()
    key = ["event_id", "market", "book", "player"]
    srt = p.sort_values("captured_at")
    first = srt.groupby(key).head(1)[key + ["price"]].rename(
        columns={"price": "open_price"})
    last = srt.groupby(key).tail(1)[key + ["price"]].rename(
        columns={"price": "last_price"})
    bb = first.merge(last, on=key)
    # + = probability rose = the price SHORTENED
    bb["drift"] = implied(bb.last_price) - implied(bb.open_price)
    return (bb.groupby(["event_id", "market", "player"], as_index=False)
            .agg(drift=("drift", "median"), n_books_path=("book", "size")))


def poisson_binomial_z(hit, p):
    """Actual hits against the sum of per-player probabilities.

    The null is "the closing price is already right": each player scores with
    his own p, independently. Mean and variance of that sum are exact for a
    Poisson-binomial, so a normal z on it is the right test -- NOT a binomtest
    against a pooled average, which would assume every player in the bucket
    shared one probability and understate the variance.
    """
    exp = float(np.sum(p))
    var = float(np.sum(p * (1 - p)))
    act = float(np.sum(hit))
    if var <= 0:
        return act, exp, float("nan"), float("nan")
    z = (act - exp) / np.sqrt(var)
    from scipy.stats import norm
    return act, exp, z, 2 * norm.sf(abs(z))


def norm_name(x):
    """Loose player-name key: case, punctuation and generational suffix.

    The props feed and the injury log are different sources (Odds API vs the
    designation scrape), so "A.J. Brown" must match "AJ Brown" and "Marvin
    Harrison Jr." must match "Marvin Harrison". Nothing fuzzier than this --
    an edit-distance match would silently pair brothers and team-mates with
    the same surname, and a wrong pairing here manufactures the very exclusion
    the check is trying to measure.
    """
    x = str(x).lower()
    x = re.sub(r"[.'`\-]", "", x)
    x = re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", x)
    return re.sub(r"\s+", " ", x).strip()


def status_at_kick(d, injuries):
    """Each player-market's last designation observed BEFORE kickoff.

    Returns the frame with `status_pre` added: 'out', 'doubtful',
    'questionable', 'cleared', or NaN for a player the log never mentions.

    NaN is NOT the same as healthy and must not be recoded as such. The log
    records only players who ever carried a designation, and it began
    2026-10-09, so a missing player is usually one who was never on a report
    -- but for games before the log existed it is simply unknown. The caller
    reports the three populations separately rather than folding unknown into
    clean.
    """
    if injuries.empty:
        return d.assign(status_pre=np.nan)
    inj = injuries.copy()
    inj["observed_at"] = ts(inj.observed_at)
    inj["key"] = inj.player_name.map(norm_name)
    d = d.copy()
    d["key"] = d.player.map(norm_name)

    # merge every designation onto every player-market, keep the latest that
    # predates kickoff. Team is deliberately NOT in the join key: the props
    # feed carries the two teams of the GAME, not the player's own team, so
    # joining on it would drop every correct match.
    m = d[["event_id", "market", "player", "key", "kick"]].merge(
        inj[["key", "observed_at", "status"]], on="key", how="left")
    m = m[m.observed_at < m.kick]
    last = (m.sort_values("observed_at")
            .groupby(["event_id", "market", "player"]).tail(1)
            [["event_id", "market", "player", "status"]]
            .rename(columns={"status": "status_pre"}))
    return d.merge(last, on=["event_id", "market", "player"], how="left")


def section_movement(board, props):
    print("\n" + "=" * 70)
    print("3. MOVEMENT \u2014 does a shortening price predict scoring,")
    print("   BEYOND what its own closing price already says?")
    print("=" * 70)
    p = props.copy()
    p["captured_at"] = ts(p.captured_at)
    moves = p[p.note == "move"]
    print(f"  price changes logged: {len(moves)} across "
          f"{moves.player.nunique()} players, {moves.book.nunique()} books")
    if len(moves) < MIN_MOVES:
        print(f"  Need {MIN_MOVES} before asking anything of them. The capture")
        print("  writes one row per CHANGE, so this grows every few hours.")
        return

    dr = consensus_drift(props)
    if dr.empty or board.empty or "hit" not in board:
        print("  no pre-kickoff price path to measure.")
        return
    d = board[board.hit.notna()].merge(
        dr, on=["event_id", "market", "player"], how="inner")
    d = d[d.p_power.notna()]
    print(f"  graded player-markets with a price path: {len(d)} "
          f"(need {MIN_MOVE_GRADED})")
    print(f"  that is {int(d.n_books_path.sum())} player-books collapsed to "
          f"{len(d)} independent observations")
    if len(d) < MIN_MOVE_GRADED:
        print("  Not enough yet.")
        return

    BAR = 0.01          # 1 point of implied probability
    groups = [("price SHORTENED >=1pt", d[d.drift >= BAR]),
              ("flat within 1pt", d[d.drift.abs() < BAR]),
              ("price DRIFTED OUT >=1pt", d[d.drift <= -BAR])]

    print("\n  Raw hit rates are NOT the answer -- they are confounded. A flat")
    print("  player is usually a longshot nobody repriced, so his low hit rate")
    print("  is his low baseline, not evidence that movement works. Shown only")
    print("  to make the confound visible:")
    for name, g in groups:
        if len(g):
            print(f"    {name:26s} n={len(g):5d}  raw hit {g.hit.mean():6.2%}"
                  f"   mean closing p {g.p_power.mean():6.2%}")

    print("\n  THE ACTUAL TEST -- actual hits vs what the closing price")
    print("  predicted for those same players:")
    for name, g in groups:
        if not len(g):
            continue
        act, exp, z, pv = poisson_binomial_z(g.hit.to_numpy(),
                                             g.p_power.to_numpy())
        lift = act / exp if exp > 0 else float("nan")
        print(f"    {name:26s} n={len(g):5d}  actual {act:6.0f}  "
              f"expected {exp:7.1f}  ratio {lift:5.2f}  z={z:+5.2f}  p={pv:.3f}")

    print("\n  Same test inside closing-probability bands, so a band cannot")
    print("  carry the result on its baseline alone:")
    bands = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.01)]
    print(f"    {'closing p':<14}{'shortened':>22}{'flat':>22}"
          f"{'drifted out':>22}")
    for lo, hi in bands:
        b = d[(d.p_power >= lo) & (d.p_power < hi)]
        cells = []
        for _, g in groups:
            gg = g[(g.p_power >= lo) & (g.p_power < hi)]
            if len(gg) < 25:
                cells.append(f"n={len(gg)} --".rjust(22))
                continue
            act, exp, z, pv = poisson_binomial_z(gg.hit.to_numpy(),
                                                 gg.p_power.to_numpy())
            cells.append(f"n={len(gg):4d} x{act/exp:4.2f} z{z:+4.1f}".rjust(22))
        print(f"    {f'{lo:.2f}-{hi:.2f}':<14}" + "".join(cells))
    print("    cells under n=25 print as -- ; x = actual/expected, so x>1.00")
    print("    means the group beat its own closing price")

    flat_injury_check(d, props)

    sh, out = groups[0][1], groups[2][1]
    if len(sh) >= 25 and len(out) >= 25:
        a1, e1, _, _ = poisson_binomial_z(sh.hit.to_numpy(),
                                          sh.p_power.to_numpy())
        a2, e2, _, _ = poisson_binomial_z(out.hit.to_numpy(),
                                          out.p_power.to_numpy())
        print(f"\n  shortened ratio {a1/e1:.3f} vs drifted-out ratio "
              f"{a2/e2:.3f}")
        print("  If movement carried information beyond the close, the first")
        print("  would sit above 1.00 and the second below it. Read the z")
        print("  columns, not the gap: both are ratios of small counts.")


def section_repricing(props, injuries):
    print("\n" + "=" * 70)
    print("4. REPRICING — how fast does each book react to injury news?")
    print("=" * 70)
    if injuries.empty:
        print("  nfl_injury_log is empty."); return
    inj = injuries.copy()
    inj["observed_at"] = ts(inj.observed_at)
    material = inj[(inj.status.isin(["out", "doubtful"]))
                   & (inj.prev_status.isna() | ~inj.prev_status.isin(["out", "doubtful"]))
                   & inj.position.isin(["QB", "RB", "WR", "TE"])]
    print(f"  log spans {inj.observed_at.min():%Y-%m-%d} to "
          f"{inj.observed_at.max():%Y-%m-%d}, {len(inj)} changes")
    print(f"  material ones (a skill starter newly out/doubtful): {len(material)} "
          f"(need {MIN_EVENTS})")
    if len(material) < MIN_EVENTS:
        print("  Not enough yet. The log began 2026-10-08 and records only")
        print("  CHANGES, so this fills at the pace real news happens -- a few")
        print("  a week. It cannot be backfilled: injury_flags was a snapshot")
        print("  with no history, which is why the log exists at all.")
        return
    p = props.copy()
    p["captured_at"] = ts(p.captured_at)
    rows = []
    for ev in material.itertuples():
        team = ev.team
        after = p[(p.captured_at > ev.observed_at)
                  & (p.captured_at < ev.observed_at + pd.Timedelta(days=3))
                  & ((p.home_team == team) | (p.away_team == team))
                  & (p.note == "move")]
        for bk, d in after.groupby("book"):
            rows.append({"book": bk, "player_out": ev.player_name,
                         "hours": (d.captured_at.min() - ev.observed_at)
                                  .total_seconds() / 3600})
    if not rows:
        print("  no price moves found after any of those events")
        return
    r = pd.DataFrame(rows)
    print("\n  hours from designation change to that book's first move:")
    tab = r.groupby("book").hours.agg(["count", "median", "min"]).round(1)
    print(tab.to_string())

    cad = capture_cadence(props)
    if cad is None:
        print("\n  A book that is consistently slow is where a stale number "
              "sits.")
        return
    floor = cad["median_gap"] / 2
    print(f"\n  READ THESE AS A RANKING, NOT AS REACTION TIMES.")
    print(f"  The capture runs {cad['per_day']:.1f} passes a day "
          f"({cad['passes']} total), median {cad['median_gap']:.1f}h apart "
          f"and {cad['p75_gap']:.1f}h at p75 --")
    print(f"  the cron asks for 12 a day and the scheduler delivers a "
          f"fraction of that")
    print(f"  (see .github/workflows/README.md). A price change is first SEEN "
          f"at the next")
    print(f"  pass, so a book that repriced in ten minutes is recorded about "
          f"{floor:.1f}h late")
    print(f"  on average. No median here can fall much below that, and the "
          f"numbers above")
    print(f"  are therefore NOT how fast these books move.")
    print()
    print(f"  The ranking does survive -- every book is sampled at the same "
          f"instants, so a")
    print(f"  book recorded later really did move later on a shared grid. But "
          f"only gaps")
    print(f"  wider than one full pass ({cad['median_gap']:.1f}h) mean "
          f"anything. Pairs closer")
    print(f"  than that are indistinguishable:")
    med = tab["median"].sort_values()
    for i in range(len(med) - 1):
        a, b = med.index[i], med.index[i + 1]
        if med.iloc[i + 1] - med.iloc[i] < cad["median_gap"]:
            print(f"    {a} ({med.iloc[i]:.1f}h) vs {b} "
                  f"({med.iloc[i + 1]:.1f}h) -- same, within one pass")
    spread = med.iloc[-1] - med.iloc[0]
    print(f"    {med.index[0]} ({med.iloc[0]:.1f}h) vs {med.index[-1]} "
          f"({med.iloc[-1]:.1f}h) -- {spread / cad['median_gap']:.1f} passes "
          f"apart, so that")
    print(f"    contrast is real: the slowest book is where a stale number "
          f"sits.")
    print()
    print(f"  To measure actual reaction times the capture would have to fire "
          f"far more")
    print(f"  often than the scheduler allows. The lever is a second workflow "
          f"in the")
    print(f"  OTHER wave-pair, not a tighter cron -- same finding as "
          f"fetch_cfb_splits.")



def flat_injury_check(d, props):
    """Is the flat row just dead prices on players who could not play?

    The flat group beats nothing and loses to its own closing price by ~19%.
    The mechanical explanation is that a player ruled OUT after his price was
    posted, and never repriced, is flat BY CONSTRUCTION and cannot score. If
    that is all it is, the result says nothing about market attention.

    Test: drop every player-market whose last pre-kickoff designation was out
    or doubtful, and re-run. If the flat ratio climbs to ~1.00 the finding was
    dead prices. If it stays near 0.81 it is not.
    """
    print("\n  CONFOUND CHECK -- were the flat players simply unable to play?")
    injuries = pd.DataFrame(fetch_all("nfl_injury_log"))
    if injuries.empty:
        print("    nfl_injury_log is empty; cannot run.")
        return
    dd = status_at_kick(d, injuries)
    span = ts(injuries.observed_at)
    print(f"    injury log spans {span.min():%Y-%m-%d} to {span.max():%Y-%m-%d}"
          f" ({len(injuries)} designations)")
    cov = dd.status_pre.notna().mean()
    print(f"    player-markets with any pre-kickoff designation: "
          f"{int(dd.status_pre.notna().sum())} of {len(dd)} ({cov:.1%})")
    pre_log = (dd.kick < span.min()).sum()
    if pre_log:
        print(f"    of the rest, {pre_log} kicked off BEFORE the log existed "
              f"-- unknown, not healthy")
    sick = dd.status_pre.isin(["out", "doubtful"])
    print(f"    out/doubtful at kickoff: {int(sick.sum())}")

    BAR = 0.01
    arms = [("price SHORTENED >=1pt", lambda f: f.drift >= BAR),
            ("flat within 1pt", lambda f: f.drift.abs() < BAR),
            ("price DRIFTED OUT >=1pt", lambda f: f.drift <= -BAR)]
    for tag, frame in [("ALL graded player-markets", dd),
                       ("EXCLUDING out/doubtful at kickoff", dd[~sick])]:
        print(f"\n    {tag}  (n={len(frame)})")
        for name, sel in arms:
            g = frame[sel(frame)]
            if len(g) < 25:
                print(f"      {name:26s} n={len(g)} --")
                continue
            act, exp, z, pv = poisson_binomial_z(g.hit.to_numpy(),
                                                 g.p_power.to_numpy())
            print(f"      {name:26s} n={len(g):5d}  ratio {act/exp:5.2f}  "
                  f"z={z:+5.2f}  p={pv:.3f}")

    g = dd[sick & (dd.drift.abs() < BAR)]
    if len(g) >= 10:
        act, exp, z, pv = poisson_binomial_z(g.hit.to_numpy(),
                                             g.p_power.to_numpy())
        print(f"\n    the excluded flat players on their own: n={len(g)}, "
              f"actual {act:.0f} vs expected {exp:.1f} (ratio {act/exp:.2f})")
        print("    -- a price still quoting a man who cannot play is exactly")
        print("    the dead number the flat row was suspected of measuring.")


def main():
    mkt = None
    if "--market" in sys.argv:
        mkt = sys.argv[sys.argv.index("--market") + 1]

    props = pd.DataFrame(fetch_all("nfl_td_props"))
    # circasports EXCLUDED. Until 2026-11-26 fetch_td_props.py stored both
    # sides of Circa's two-way market as that player's price to score, and
    # `name` (Yes/No) was never a column, so within those old rows there is no
    # way to tell a kept Yes from a kept No. Rows captured after the fix ARE
    # clean and could be re-included by captured_at, but the book is the
    # smallest contributor in the table (1,263 groups against 14k-72k for the
    # others), so a date-split is not worth the footgun until there is enough
    # of it to matter.
    if not props.empty and "book" in props:
        n0 = len(props)
        props = props[props.book != "circasports"]
        if len(props) != n0:
            print(f"  (dropped {n0 - len(props)} circasports rows -- "
                  f"two-way market, Yes/No not recoverable)")
    results = pd.DataFrame(fetch_all("nfl_td_results"))
    injuries = pd.DataFrame(fetch_all("nfl_injury_log"))
    if props.empty:
        print("nfl_td_props is empty — run fetch_td_props.py")
        return
    if mkt:
        props = props[props.market == mkt]

    lh = pd.DataFrame(fetch_all("line_history", columns="game_id,total,recorded_at"))
    totals = {}
    if not lh.empty:
        lh = lh.dropna(subset=["total"]).sort_values("recorded_at")
        totals = dict(zip(lh.game_id, lh.total))

    print(f"{len(props)} price rows | {props.event_id.nunique()} games | "
          f"{len(results)} graded player-games | {len(injuries)} injury changes")

    board = board_with_devigs(props, totals)
    board = attach_results(board, results)

    section_devig(board)
    section_calibration(board)
    section_movement(board, props)
    section_repricing(props, injuries)
    print()


if __name__ == "__main__":
    main()
