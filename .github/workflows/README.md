# What the schedules in this directory actually do

Read this before trusting a `cron:` line here, and before raising one.

**GitHub delivers roughly a third of the scheduled runs these workflows ask
for, and raising the cron frequency does not increase delivery.** Measured
2026-11-19 over the 14 days from 2026-11-05. Every dropped run is invisible:
GitHub does not fail them, it declines to start them, so there is nothing in
the Actions tab to see and no notification. The repo is public, so this is not
a billing limit -- Actions minutes are free and unlimited here -- and there are
no `concurrency` blocks. It is GitHub's documented best-effort scheduling for
`schedule` triggers.

| workflow | cron | expected / 14d | actual | delivered |
|---|---|---|---|---|
| `collect-splits` | every 2h | 168 | 48 | 29% |
| `log-cfb` | every 3h | 112 | 43 | 38% |
| `log-clv` | every 3h | 112 | 44 | 39% |
| `capture-td-props` | every 2h | ~170 | 51 | 30% |

## Asking more often delivers less, not more

In October the two **2-hourly** workflows (`collect-splits` 3.45/day,
`capture-td-props` 3.68/day) got *fewer* absolute runs than the two **3-hourly**
ones (`log-cfb` 4.0/day, `log-clv` 3.87/day). The cron interval barely matters.

## Why: the repo is woken in waves, not per workflow

`log-clv` (cron `:30`) and `log-cfb` (cron `:45`) fire **6-17 minutes apart,
every single time** -- about their configured 15-minute offset. GitHub wakes
this repo's scheduler roughly three times a day and then releases one run of
each due workflow in a batch.

```
11-18T01:05  log-clv          11-19T02:41  log-clv
11-18T01:17  log-cfb          11-19T02:47  log-cfb
11-18T03:54  collect-splits   11-19T03:51  collect-splits
11-18T11:59  log-clv          11-19T11:56  log-clv
11-18T12:12  log-cfb          11-19T12:06  log-cfb
```

**This is why consolidating these workflows into one would not raise their
frequency.** Three waves a day times one workflow is the same ~3 runs/day as
three waves times four workflows. Per-workflow delivery was somewhat better
when the repo had fewer workflows (Sept, 2 workflows: 4.6/day each; Oct, 4
workflows: 3.8/day; Nov: 3.2/day), so merging might reach ~5/day -- a modest
gain, not the 12/day a 2-hourly cron implies. Consolidation is worth doing for
ordering and compute, not for cadence.

## Remeasured 2026-12-08: confirmed, and a `cron:` line here is now fiction

Over the 14 days to 2026-12-08 every workflow received the same number of runs,
whatever it asked for:

| workflow | cron | asked / 14d | delivered | rate |
|---|---|---|---|---|
| `collect-splits` | every 2h | 168 | 33 | 20% |
| `capture-td-props` | every 2h | 168 | 35 | 21% |
| `log-cfb` | every 3h | 112 | 33 | 29% |
| `log-clv` | every 3h | 112 | 32 | 29% |

33, 35, 33, 32. The two 2-hourly workflows ask for 50% more than the two
3-hourly ones and receive the same ~2.35 runs a day. Three weeks earlier the
same four gave 48/51/43/44. Frequency has now been measured twice, three weeks
apart, and has never been a lever.

The waves are tighter than the November reading showed. Releases come in
**pairs -- always the same pairs -- and the pairs alternate.** In the four days
to 2026-12-08 the two groups did not once fire in the same wave:

```
12-07T03:24 capture-td-props   12-07T08:45 log-clv
12-07T03:48 collect-splits     12-07T08:55 log-cfb
12-07T15:06 capture-td-props   12-07T23:06 log-clv
12-07T16:23 collect-splits     12-07T23:15 log-cfb
12-08T04:58 capture-td-props   12-08T11:04 log-clv
12-08T05:27 collect-splits     12-08T11:15 log-cfb
```

So the repo is woken ~4.7 times a day, each wake releases one pair, giving ~9.4
scheduled runs a day across four workflows -- 2.35 each. Within one pair's own
cycle the gaps run 5.6-13.9h.

Note what this rules out. `capture-td-props` asks every 2h and the wake-ups
arrive every ~5h, so it is due at *every* wake-up and is still served at only
half of them. A wave is therefore not "start everything that is due" -- the
pairs alternate, and asking more often does not buy a turn. **Nor does asking
less often lose one**, so long as the interval stays well under the ~5h wake
gap: dropping `15 */2 * * *` to `*/4` would not change a single measured
number. It would also not improve one. Tested as an idea on 2026-12-08 and not
done, because there was nothing to gain on either side.

What a `cron:` line in this directory actually means: `15 */2 * * *` is "about
2.3 times a day, paired with collect-splits, 5-14h apart." Read it as an
intention, not a cadence, and never compute an expected row count from it.

The lever is the next section but one -- the same script in a second workflow,
and specifically in the *other* pair, since the pairs alternate. A script in
both pairs is served at every wake-up instead of every other one. That is what
`fetch_cfb_splits.py` has and what `fetch_cfb_odds.py` lacked when it was
landing 2.75 times a day beside splits' 8.5.

## A WEEKLY cron is served, and that bounds the section above (2026-12-10)

The table above measures only 2-3 hourly workflows, and the conclusion "read a
`cron:` line as an intention, not a cadence" was drawn from them. It does not
generalise downward. `fetch-results` asks for one run a week, Tuesday 13:00
UTC, and over 19 consecutive weeks it was served every single time:

| | |
|---|---|
| scheduled runs, 2026-08-04 to 12-08 | 19 |
| gaps between runs | only 6 or 7 days -- no week ever skipped |
| fired on the asked-for Tuesday | 18 of 19 |
| lateness | 0.6h in August drifting to 10.8h in December, once 22.4h |
| failures | 1 (2026-10-27) |

So the DAY is reliable and the HOUR is not, which is exactly what the wave
model predicts: a weekly interval sits far below the ~5h wake gap, so the run
is always due at the next wake and never has to compete for a turn. The
README's own words already anticipated this -- "nor does asking less often
lose one, so long as the interval stays well under the ~5h wake gap" -- and
this is the measurement behind that clause rather than an exception to it.

Note the lateness TREND, which is the part worth watching: it has grown
monotonically from ~35 minutes to ~11 hours across the season, and on 12-02 it
crossed midnight and landed on Wednesday. Anything scheduled weekly here must
therefore tolerate running most of a day late, and must not assume same-day
ordering against another workflow. `track-findings` is attached to this
workflow via `needs:` rather than its own `cron:` for that reason -- a
`needs:` edge is the only ordering guarantee available, and the wave scheduler
will not honour two separate cron lines in sequence.

What this does NOT license is adding weekly crons freely. Four workflows at
2-3 hourly already soak up the wake-ups; a fifth frequent one would take a
turn from them. A weekly job is nearly free because it is due so rarely.

## pg_cron is the only scheduler here that keeps its promises

`refresh-odds` (pg_cron, hourly, the only writer of `line_history`) delivered
304 of 336 possible snapshot-hours over the same 14 days: **90%**. pg_cron lives
in the database and nothing throttles it. See `supabase/cron_jobs.sql`.

The catch is that pg_cron runs SQL, and Supabase Edge Functions are
Deno/TypeScript. There is no Python. So moving a job here to Supabase means
rewriting it in SQL or TS, and for anything that imports `cfb_teams.py` that
means a **second copy of the team crosswalk** -- which is the exact shape of the
UL Monroe hyphen bug (Action sends `UL-Monroe Warhawks`, the crosswalk had
`UL Monroe Warhawks`, `to_key()` returned `None`, and the game was silently
counted non-FBS). `log_cfb_predictions.py` imports `cfb_teams` and cannot leave
Python, so that copy can never be deleted. Two crosswalks would have to be
maintained forever, and the one that falls behind fails silently by design.

The exception is `scripts/log_gate_readings.py`: it reads only Postgres
(`clv_tracking`, `book_lines`, `nfl_public_splits`, `nfl_pick_opener_age`) and
writes only Postgres (`nfl_gate_readings`). No external API, no model, no
Python-only library. It could be a pg_cron SQL job with no edge function at
all, and its primary input (`book_lines`) is already written hourly by pg_cron
-- an hourly-fresh table currently being read 2-3 times a day. Not done, and
not to be done without asking, because it would loosen the deliberate ordering
in `collect-splits.yml` (gate readings run *after* NFL splits so rule 2 reads
the splits just captured).

## What the throttling actually costs

Measured, so that nobody pays to fix a problem that is not there:

* **NFL odds: nothing.** The DraftKings spread changes in **2.7%** of
  consecutive hourly snapshots (134 of 4,969). Hourly already oversamples the
  thing it watches by ~37x.
* **The closing number: almost nothing.** Across 86 graded games the spread
  moves **0.093 points on average over the final ~3 hours**, with 7 of 86
  moving half a point or more. The NFL close is captured 0.75h before kickoff
  (median 1.0, worst 3.3).
* **CFB lines: the one real degradation, and it is small.** Snapshot gaps
  average **8.3h, max 12h, and not one gap in 14 days honoured the configured
  3h**. The CFB close lands 3.28h pre-kickoff (median 3.03, worst 7.5) against
  the NFL's 0.75h -- worth ~0.09 points by the number above.
* **TD props: the one place frequency genuinely matters, and the reason
  `fetch_td_props.py` was duplicated on 2026-12-08.** Do not read the NFL odds
  bullet above as covering props. In the four hours between the 18:00 and 22:00
  captures on 2026-12-08, **960 of 2,941 quoted prices had moved -- 33%** --
  against a DraftKings spread that changes in 2.7% of consecutive *hourly*
  snapshots. Props reprice on injury news and they reprice hard, so a 6-14h
  gap genuinely loses the opener.
* **Gate readings: 2-3 per day, not the 12 the 2-hourly cron implies.** This
  degrades an audit trail that nothing reads yet; it resolves "when did the gate
  first fire" to ~8h instead of ~2h, on a question answered once per bet at a
  6-7 day horizon.

## Deliberate duplication is the only lever that works

Because delivery is per-wave and not per-cron, **the way to capture something
more often is to run it in a second workflow, not to ask for it more often.**

`scripts/fetch_cfb_splits.py` runs in `collect-splits.yml` (as "College
splits") and `log-cfb.yml` (as "Fetch public betting splits"), and also lands
at a fixed 04:00 and 16:00 UTC from a path outside GitHub:
`scripts/collect_splits.bat`, run by a Windows scheduled task named "Betting
splits" at 09:00 and 21:00 local. Confirmed 2026-11-20: state Ready, last
result 0. Three paths in all.

The two kinds of path are equally thorough. Over the 7 days to 2026-11-20 the
GitHub waves averaged **103.3 rows per capture** across 45 captures and the
scheduled task **99.7** across 14 -- about 6.4 captures a day from CI and 2
from the task. An earlier version of this file claimed the task's captures
were far larger (345-365 against ~107); that was an artifact of grouping by
clock time, since 04:00 and 16:00 recur daily and accumulate while each
throttled GitHub timestamp appears once.

The redundancy started as an accident and is now load-bearing; merging the
workflows would quietly drop it.

`scripts/fetch_cfb_odds.py` had exactly one path until 2026-11-20 and now runs
in both workflows too, for a measured reason. Over the 4 days to 2026-11-20:

| | distinct captures / 4d | per day |
|---|---|---|
| CFB splits | 34 | ~8.5 |
| CFB lines | 11 | ~2.75 |

The lines refreshed a third as often as the tickets beside them. On 2026-11-20
the `WYOMING`/`NEW_MEXICO` spread in `cfb_line_history` still read 7.5 from a
pull four days earlier, while the 16:00 splits capture carried 9.0 -- the
difference between reading rule 1 as +3.0 (passes easily) and +1.5 (exactly at
the bar). Adding the pull to `collect-splits.yml` roughly doubles line captures
and, more usefully, puts the line and the tickets in the same run seconds
apart. Cost: 2 Odds API credits per extra call, ~180/month.

`cfb_line_history` is append-only -- surrogate primary key, `recorded_at`
defaults to `now()` -- so the second pull can never overwrite an opener or
conflict with the first. Note it is `continue-on-error` in `collect-splits.yml`
and deliberately not in `log-cfb.yml`: there a failed odds pull should stop the
run, because the predictions after it would be meaningless, whereas here the
NFL gate readings come afterwards and must not be skipped for it.

`scripts/fetch_td_props.py` got its second path on 2026-12-08, in
`log-clv.yml`, chosen deliberately for the *other* pair: `capture-td-props` is
released with `collect-splits` and `log-clv` with `log-cfb`, and the two pairs
alternate, so a script in both is served at every wake instead of every other
one. Expected ~2.35 passes a day to ~4.7.

The property that makes this safe is worth stating because it is not the same
one as `cfb_line_history`'s. `nfl_td_props` is written with a plain `insert`,
but the script is **change-only**: it reads the latest price per
`(event_id, market, book, player)`, skips every row whose price is unchanged,
and tags the rest `open` on first sighting or `move` after. So the second path
cannot duplicate a row, cannot overwrite an opener, and in the common case
writes nothing at all.

Which means the extra pass does not buy more rows -- it buys a **tighter
timestamp on `open`**. A price first seen 10h after it posted is recorded as
the opener at the moment it was seen, and `screen_bet_timing.py` values the
first 6 hours at ~+1.55 CLV. Halving the worst-case sighting delay is the whole
return; the row count barely moves. Cost is 32 Odds API credits a pass, ~525 a
week -- against a balance of 4,971,628, read from `x-requests-remaining` on
2026-12-08. An earlier version of this line, the `fetch_td_props` docstring and
the `capture-td-props` cron comment all said "~51,000 remaining", wrong by
~97x.

First run, 2026-12-08T22:08, dispatched by hand: 15 games, 30 credits, 2,941
prices from 8 books, **1,099 rows written (139 open, 960 moves)**. Capture
hours before it: 12-06T03, 13, 21, 12-07T03, 15, 12-08T05, 18 -- gaps of
6-14h. The new path landed at 22:00, four hours after the 18:00 one, which is
the whole point.

It runs *before* the model download and the CLV log in `log-clv.yml` and
tolerates its own failure, so neither tenant can cost the other anything: it
needs no model, and `nfl_td_props` is read by nothing in the spread/total
pipeline. `log-clv.yml` had no `continue-on-error` step before this and so had
no `Report tolerated failures` guard; it has one now, for the reason in the
section below it.

### Do not compare a line from one source against a line from another

The splits carry `line_at_capture`, which is Action Network's consensus, not
DraftKings. Measured 2026-11-12 over 42 upcoming markets: mean 0.15 pts on
spreads, 0.25 on totals, max 1.00, with 5 markets a full point apart -- enough
to cross a 1.5-point bar on source disagreement alone. `log_gate_readings.py`
therefore computes movement from DraftKings and stores `line_at_splits` for
audit only. A stale DraftKings line is not a licence to substitute Action's;
the fix is a fresher DraftKings pull, which is what the step above is for.

## A green run does not mean the step ran (2026-11-28)

`nfl-data-py==0.3.3` reads the NFL schedule from one hardcoded URL,
`http://www.habitatring.com/games.csv`, and that host began returning 404
between 04:00 and 08:13 UTC on 2026-11-28. Eleven call sites across eight
scripts went through it, so most of the NFL pipeline stopped at once.

How the two workflows that hit it reported themselves:

| workflow | status | truth |
|---|---|---|
| Log CLV Predictions | **failure** | failed, visibly, 08:13 and 12:30 |
| Collect Betting Splits | **success** | NFL splits step crashed; no row written |

The splits step is `continue-on-error: true` for a good reason -- a failed
splits pull must not cost the NFL half its gate reading, which is the step
that follows it. The cost of that choice is that the step can die in silence.
`nfl_public_splits` took its last row at 04:00 UTC, from the local .bat, and
nothing after it, through a run GitHub marked successful. Six hours.

This is the fourth time this project has been bitten by a job that reports
success and writes nothing: refresh-public-betting, refresh-injuries, the
metrics job that never saw the current season, and the TD props fetcher that
ran for three days against a key it could not read. The pattern is always the
same and the detector is always the same -- check the table, not the status.

Fixed by `scripts/nfl_schedule.py`, which reads the canonical nflverse copy of
the identical file and raises on an empty or malformed result rather than
returning a short frame. The upstream library was deliberately not upgraded:
repointing one URL is the whole fix, and a version bump would change behaviour
across every NFL script to cure a dead hostname.

Fixed the same day: every `continue-on-error` step now carries an `id`, and
the three workflows that have any end with a `Report tolerated failures` step
that reads those outcomes and fails the run if one of them failed.

| workflow | tolerated steps now reported |
|---|---|
| collect-splits.yml | NFL splits, College lines, College splits |
| capture-td-props.yml | Grade finished games, Measurement harness |
| log-cfb.yml | Fetch public betting splits |
| log-clv.yml | Capture touchdown prices (added 2026-12-08) |

The other four workflows have no `continue-on-error` and need nothing. Adding a
tolerated step to a workflow means adding this guard to it in the same change
-- `log-clv.yml` acquired both together.

This keeps the tolerance and drops only the silence. The guard is the LAST
step, so every tolerated step has already run and written whatever it was
going to write; the guard changes nothing about what executes, only what the
run is called afterwards. It is `if: always()`, so it still reports when a
later non-tolerant step has failed, and it treats only `failure` as a failure
-- a `skipped` step (both of capture-td-props' tolerated steps are
conditional) passes. Verified by substituting outcomes into the generated
shell: all-success exits 0, any failure exits 1 with a `::error::`
annotation naming the step, and skipped does not trip it.

## Open question, not yet measured

`log-cfb.yml` cites the +1.55-CLV-in-six-hours finding
(`scripts/screen_bet_timing.py`) as its reason for running often. With real
gaps up to 12h, a CFB board can sit unlogged long enough for the frozen
"opener" to have already absorbed that move. An attempt to measure this on
2026-11-19 was confounded: `cfb_line_history` sees the whole board weeks before
a game enters the prediction window, so first-snapshot-to-freeze came out at a
meaningless 262h median. Unresolved, and the same shape as the stale-opener
problem that overturned the NFL gated record (see `scripts/bet_time_gate.py`).

## Verify

```bash
gh run list --workflow=log-clv.yml --limit 200 --json createdAt,event \
  --jq '[.[] | select(.event=="schedule")] | length'
```
