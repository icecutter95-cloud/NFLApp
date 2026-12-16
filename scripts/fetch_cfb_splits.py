"""
Public betting splits for college games -- fully automated.

This supersedes the hand-capture path in record_cfb_splits.py, which was written
on the belief that these numbers could not be fetched. That was wrong twice
over: DraftKings publishes Bets%/Handle% on its own site, and Action Network's
public-betting page ships the whole thing as JSON inside __NEXT_DATA__ -- per
BOOK and per MARKET, to an unauthenticated request. No login, no browser, no
Cloudflare challenge. record_cfb_splits.py stays for manual corrections and for
sources this cannot reach.

What comes back
---------------
Roughly 99 games, each with a markets dict keyed by book id, each holding
"spread" (home/away) and "total" (over/under) outcomes carrying:

    bet_info.tickets.percent    share of wagers
    bet_info.money.percent      share of dollars

Book ids, resolved from the page's own allBooks map:

    15  Consensus       68  DraftKings      69  FanDuel     71  BetRivers
    75  BetMGM          79  bet365        2988  Fanatics    123  Caesars

The per-book breakout is NOT real on this payload
-------------------------------------------------
Measured across the live board: 194 game-markets where every book id carries
IDENTICAL percentages, against 4 where they differ at all -- and most of those
four are duplicate-row artifacts rather than genuine divergence. Action Network
appears to serve one consensus figure under all eight labels here; the real
book-specific numbers are presumably what Pro gates in its UI.

So treat what this collects as ONE source: Action Network consensus. Only book
15 is stored by default for that reason. Do not present these as DraftKings'
numbers -- DK's own page showed 34% on a side where Action showed 97%, and this
feed does not resolve that, it just reports Action's side of it.

Extreme splits also live in the moneyline (94/6 on a game whose spread was
47/53), so comparing a moneyline figure against a spread table manufactures a
contradiction that was never there. Only spread and total are stored.

Timestamps: the page is CDN-cached, so the age header is subtracted from the
response time to recover roughly when the numbers were generated. captured_at is
the OBSERVATION time, which is what pairs a capture with the line snapshot that
was live beside it.

Where this runs
---------------
In CI, since 2026-10-07. This used to read the public-betting PAGE, which
returns no __NEXT_DATA__ to a GitHub runner, so collection ran from a Windows
scheduled task on a home machine. Re-measured from a runner that day: the page
still fails, and the scoreboard API returns 116 college markets with real
percentages, identical to a home connection. The page was the blocked thing,
not the data.

It now reads the API for the current week and the next one -- fetch_current()
reports which week it answered with, so no CFBD call is spent discovering it
and the Saturday-to-Sunday rollover cannot leave next week's games uncovered.
The scheduled task still works and is kept as a fallback.

Usage:
    python fetch_cfb_splits.py
    python fetch_cfb_splits.py --dry-run
    python fetch_cfb_splits.py --books 68,15     # default: consensus only
"""

import json
import re
import sys
import warnings
from datetime import datetime, timedelta, timezone

import requests

warnings.filterwarnings("ignore")

from action_splits import (fetch_current, fetch_week, outcomes, kickoff,
                           posted_markets, CONSENSUS_BOOK)
from cfb_teams import to_key, cfbd_to_key
from config import CURRENT_SEASON as SEASON
from score_week import supabase, fetch_all

URL = "https://www.actionnetwork.com/ncaaf/public-betting"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36")


def reorient(market, vals):
    """Re-express Action's percentages in OUR home/away orientation.

    Only the SPREAD flips. outcomes() keys its home_* columns to Action's home
    team, so when the two sources disagree about which side is home, storing
    its numbers unchanged would file every percentage against the wrong team
    -- worse than the missing row it replaces -- and line_at_capture is
    home-referenced, so its sign inverts too.

    TOTALS MUST NOT FLIP. outcomes() puts the OVER in the home_* column by
    convention, and over/under has nothing to do with which team is nominally
    at home. Swapping a total here would silently invert every over and under
    on neutral-site games, which is exactly the class of bug this file keeps
    being rewritten to prevent.
    """
    if market != "spread":
        return vals
    out = dict(vals)
    out["home_bets_pct"], out["away_bets_pct"] = (vals["away_bets_pct"],
                                                 vals["home_bets_pct"])
    out["home_money_pct"], out["away_money_pct"] = (vals["away_money_pct"],
                                                   vals["home_money_pct"])
    if vals.get("line_at_capture") is not None:
        out["line_at_capture"] = -vals["line_at_capture"]
    return out


def team_key(team):
    """Our crosswalk key, or None for the FCS opponents we never predict on."""
    for cand in (team.get("location"), team.get("full_name"),
                 team.get("display_name"), team.get("abbr")):
        if not cand:
            continue
        for fn in (to_key, cfbd_to_key):
            try:
                k = fn(cand)
            except Exception:
                k = None
            if k:
                return k
    return None


# Consensus only by default. Every other book id on this payload repeats the
# same numbers, so storing all eight would be one source wearing eight hats --
# and would make any later "the books disagree" analysis a measurement of
# nothing. Pass --books to override if that ever changes.
DEFAULT_BOOKS = {"15"}


def wanted_books(argv):
    if "--books" not in argv:
        return DEFAULT_BOOKS
    i = argv.index("--books")
    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
        return set(argv[i + 1].split(","))
    return None


def main():
    dry = "--dry-run" in sys.argv
    want = wanted_books(sys.argv)

    # Current week, then the next one. A college week rolls over on Sunday
    # while next Saturday's markets are already up, so asking only for
    # "current" leaves the games being bet soonest uncovered for a day.
    games, books, observed, age, week = fetch_current('ncaaf', SEASON)
    print(f"Action Network ncaaf week {week}: {len(games)} games, "
          f"{age}s old (generated ~{observed.isoformat()[:19]}Z)")
    if week is not None and "--this-week" not in sys.argv:
        # Only network failures are tolerated here. A bare `except Exception`
        # reported "week 7 unavailable" for a plain unpacking mistake on this
        # very line -- fetch_week returns four values, fetch_current five --
        # which is the shape of every silent-degradation bug in this project.
        try:
            nxt, _, _, nage = fetch_week('ncaaf', week + 1, SEASON)
        except requests.RequestException as e:
            print(f"  week {week + 1} unavailable ({type(e).__name__})")
        else:
            # The two weeks OVERLAP in bowl season and must be deduped.
            # Action's regular-season weeks are disjoint slates, so for three
            # months `games + nxt` was safe. From week 16 of 2026 they became
            # overlapping windows onto the same bowl board: measured
            # 2026-12-16, all 39 of week 16's games also appeared in week 17.
            # Every game was then processed twice, emitting two byte-identical
            # rows per market -- same game_id, bet_type, source and
            # captured_at -- inside one upsert, which Postgres rejects whole
            # with 21000 "ON CONFLICT DO UPDATE command cannot affect row a
            # second time". That took the entire college splits step down; the
            # run of 2026-12-16T15:39Z is the first failure.
            before = len(games) + len(nxt)
            byid = {}
            for g in games + nxt:
                byid.setdefault(g["id"], g)
            games = list(byid.values())
            print(f"  + week {week + 1}: {len(nxt)} games ({nage}s old)")
            if before != len(games):
                print(f"  {before - len(games)} game(s) in both weeks, "
                      f"deduped to {len(games)}")

    # One entry per GAME, not per market row.
    #
    # cfb_predictions holds a row per (game_id, bet_type). Until 2026-10-16 the
    # only market was 'spread', so a game appeared once and the uniqueness
    # assert below held. Logging totals gave every game two or three rows, the
    # assert started firing on the first game it reached, and CFB splits
    # collection died silently from 2026-10-17 -- silently because each league
    # is a continue-on-error step, so the workflow kept reporting success while
    # writing nothing for college. NFL splits were unaffected and kept landing,
    # which is why "the scraper stopped" was the wrong diagnosis.
    #
    # Deduped on game_id rather than filtered to bet_type='spread': a game with
    # a total but no spread would otherwise vanish from the match instead of
    # raising, and silence is the failure mode this whole file is trying to
    # avoid.
    # fetch_all, NOT a bare .select(): cfb_predictions is a row per
    # (game_id, bet_type), so it passed PostgREST's 1000-row cap once totals
    # were logged. Measured 2026-11-10 -- 1,000 of 1,708 rows came back and 58
    # games were invisible to the matcher, among them all three of that night's
    # MAC games, whose percentages were live on the feed at the time. The games
    # that DID match were later kickoffs, so nothing about the gap looked
    # chronological and it read like a team-name problem instead.
    board = fetch_all("cfb_predictions",
                      "game_id, bet_type, home_team, away_team, commence_time")
    by_pair, seen = {}, set()
    # Markets we actually hold a pick on, per game. Coverage is judged against
    # THIS, not against the game list: a game with a total but no spread used
    # to report as covered, which is how a missing spread stayed invisible
    # while the board said 7/7.  total_shadow is excluded -- Action carries no
    # such market, so it can never be matched and would alarm forever.
    want_markets = {}
    for g in board:
        if g["bet_type"] in ("spread", "total"):
            want_markets.setdefault(g["game_id"], set()).add(g["bet_type"])
        if g["game_id"] in seen:
            continue
        seen.add(g["game_id"])
        by_pair.setdefault((g["home_team"], g["away_team"]), []).append(g)
    print(f"board: {len(seen)} games")

    rows, matched, skipped_fcs, ambiguous = [], set(), 0, []
    flipped = []
    matched_markets, posted = set(), {}
    for g in games:
        tm = {t["id"]: t for t in g["teams"]}
        home = team_key(tm.get(g.get("home_team_id")) or {})
        away = team_key(tm.get(g.get("away_team_id")) or {})
        if not home or not away:
            skipped_fcs += 1
            continue
        # Neutral-site games have no true home team, and CFBD and Action
        # pick opposite designations for them. Measured 2026-12-16 on the bowl
        # board: 19 of 41 Action games matched as-is and 2 matched ONLY
        # reversed -- FRESNO_ST @ SOUTH_ALABAMA and BUFFALO @ NORTH_TEXAS --
        # so a forward-only lookup silently dropped both. They are not feed
        # gaps: posted_markets said {spread: True, total: True} and the
        # percentages were live on the site at the time.
        #
        # The reversed arm is tried ONLY when the forward pair is absent, so
        # it can never shadow a real orientation, and the +/-1 day kickoff
        # filter below still applies.
        flip = False
        cands = by_pair.get((home, away))
        if not cands:
            cands = by_pair.get((away, home))
            flip = bool(cands)
        if not cands:
            continue
        kick = kickoff(g)
        hit = [c for c in cands
               if abs((datetime.fromisoformat(c["commence_time"]).date() - kick).days) <= 1]
        if not hit:
            continue
        if len(hit) != 1:
            # Two DISTINCT games for one pair inside a day means a genuine
            # ambiguity -- a doubleheader that cannot happen, or duplicate board
            # entries. Skip the game and say so; an assert here takes the whole
            # slate down over one row, which is how five days of college splits
            # were lost.
            ambiguous.append(f"{away} @ {home} ({len(hit)} board games)")
            continue
        gid = hit[0]["game_id"]

        posted[gid] = posted_markets(g, CONSENSUS_BOOK)
        if flip:
            flipped.append(f"{away} @ {home}")
        for bid in (want or {CONSENSUS_BOOK}):
            for market, vals in outcomes(g, bid).items():
                if flip:
                    vals = reorient(market, vals)
                rows.append({
                    "game_id": gid, "captured_at": observed.isoformat(),
                    "source": f"action_network:{bid}", "bet_type": market,
                    "note": books.get(bid), **vals,
                })
                matched.add(gid)
                matched_markets.add((gid, market))

    print(f"  {len(matched)} board games matched, {len(rows)} split rows "
          f"({skipped_fcs} non-FBS games skipped)")
    if ambiguous:
        print(f"  {len(ambiguous)} ambiguous, skipped: {', '.join(ambiguous[:4])}")
    if flipped:
        print(f"  {len(flipped)} neutral-site game(s) matched reversed and "
              f"re-oriented: {', '.join(flipped[:4])}")

    # Coverage on the games being bet SOONEST. A total row count says nothing
    # about whether the next slate is covered: on 2026-11-10 this printed 29
    # matched games and looked healthy while every game kicking that night was
    # missing, because the truncated board happened to retain later kickoffs.
    # Imminent games with no splits are the only number worth alarming on.
    # Window is overridable so the coverage branches can be exercised on
    # demand rather than only when a game happens to kick inside 36 hours.
    hours = 36
    if "--hours" in sys.argv:
        hours = float(sys.argv[sys.argv.index("--hours") + 1])
    now = datetime.now(timezone.utc)
    soon = now + timedelta(hours=hours)
    upcoming = {g["game_id"] for g in board
                if now < datetime.fromisoformat(g["commence_time"]) < soon}

    # Per MARKET, not per game. Each shortfall is then sorted into the two
    # cases that look identical from the row count alone: Action carrying a
    # zero placeholder, which is normal and happens on roughly 3% of college
    # markets, versus a market the feed should have and we did not get.
    want_pairs = {(gid, m) for gid in upcoming
                  for m in want_markets.get(gid, ())}
    gap = want_pairs - matched_markets
    not_posted = {(gid, m) for gid, m in gap if posted.get(gid, {}).get(m) is False}
    real = gap - not_posted
    if want_pairs:
        print(f"  next {hours:g}h: {len(want_pairs) - len(gap)}/{len(want_pairs)} "
              f"picked markets have splits")
    if not_posted:
        print(f"  {len(not_posted)} market(s) not posted by Action (zero "
              f"placeholder, normal): "
              f"{', '.join(f'{g[:8]}/{m}' for g, m in sorted(not_posted)[:4])}")
    if real:
        print(f"  WARNING: {len(real)} picked market(s) kicking within "
              f"{hours:g}h "
              f"got no splits and were NOT a zero placeholder: "
              f"{', '.join(f'{g[:8]}/{m}' for g, m in sorted(real)[:6])}")
    if not rows:
        print("  nothing to write")
        return

    per_book = {}
    for r in rows:
        per_book[r["source"]] = per_book.get(r["source"], 0) + 1
    for src, n in sorted(per_book.items(), key=lambda x: -x[1]):
        print(f"    {src:22} {str(books.get(src.split(':')[1])):12} {n:>4} rows")

    if dry:
        for r in rows[:8]:
            print(f"    {r['game_id'][:8]} {r['bet_type']:6} {str(r['note']):11} "
                  f"tix {r['away_bets_pct']}/{r['home_bets_pct']}  "
                  f"money {r['away_money_pct']}/{r['home_money_pct']}")
        print("  --dry-run: nothing written")
        return

    # Collapse on the conflict key before writing. The dedupe above fixes the
    # known cause, but ANY future duplicate takes the whole slate down rather
    # than one row, so the write is made total. Identical duplicates collapse
    # silently; duplicates that DISAGREE are reported loudly, because a split
    # row differing under one key is a real feed problem and this file exists
    # to stop that kind of thing going quiet.
    key = lambda r: (r["game_id"], r["bet_type"], r["source"], r["captured_at"])
    uniq, conflicting = {}, []
    for r in rows:
        k = key(r)
        if k in uniq and uniq[k] != r:
            conflicting.append(k)
        uniq.setdefault(k, r)
    if len(uniq) != len(rows):
        print(f"  collapsed {len(rows) - len(uniq)} duplicate row(s) "
              f"on (game_id, bet_type, source, captured_at)")
    if conflicting:
        print(f"  WARNING: {len(conflicting)} duplicate key(s) carried "
              f"DIFFERENT values, first kept: "
              f"{', '.join(f'{g[:8]}/{m}' for g, m, _, _ in conflicting[:4])}")
    rows = list(uniq.values())

    for i in range(0, len(rows), 500):
        supabase.table("cfb_public_splits").upsert(
            rows[i:i + 500],
            on_conflict="game_id,bet_type,source,captured_at").execute()
    print(f"  wrote {len(rows)} split rows")


if __name__ == "__main__":
    main()
