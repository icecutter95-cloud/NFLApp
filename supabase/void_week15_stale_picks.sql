-- Void and re-freeze week 15 of 2026. Applied to production 2026-12-09.
--
-- WHY WEEK 15 AND NOT WEEK 14
-- Both weeks were frozen against offseason lookahead lines (week 14 at a mean
-- age of 78.1 days, week 15 at 85.2) and NEITHER had been played. The
-- difference is whether the weekly-opener window is still open:
--
--   week 14  kicks Dec 11-15, i.e. 1-5 days out when this was applied. Its
--            own opener (~10 days out, around Dec 1-5) has PASSED. Re-logging
--            it now would freeze against a late-week line, which is a
--            different train/serve mismatch -- week_open_spread_home is built
--            as the first snapshot inside WEEKLY_OPEN_WINDOW_DAYS = 10. And
--            reconstructing the true opener would stamp it with today's
--            injuries, which cannot be rebuilt: injury_flags is
--            delete-and-insert with no history, so that injects 4-8 days of
--            hindsight. rebuild_predictions_v2.py hit the same wall and chose
--            to print the seam rather than hide it. LEFT ALONE.
--   week 15  kicks Dec 18-22, and its games are crossing into the 10-day
--            window right now. The guarded logger can freeze them against
--            genuine weekly openers with no reconstruction and no hindsight.
--            RE-FROZEN.
--
-- WHY THE ROWS ARE REMOVED RATHER THAN SUPERSEDED
-- line_predictions is unique on (game_id, bet_type, model_version) with ON
-- CONFLICT DO NOTHING, so a corrected row needs either that slot free or a new
-- version string. A new version is the wrong tool here: clv_tracking
-- hardcodes 'movement_v2', so the corrected picks would be invisible to the
-- view, to the app's ClvPanel and ModelPerformancePanel, and to every analysis
-- script. Reusing the version keeps the blast radius inside this one table.
-- Nothing is destroyed -- the rows move to line_predictions_voided with a
-- reason, and the DO block aborts the whole transaction unless the archived
-- count matches the deleted count exactly.
--
-- WHAT THE CORRECTION ACTUALLY CHANGED (the 3 games eligible on 2026-12-09)
--   game          market   lookahead -> weekly opener   shift   side
--   SF  @ LAC     spread       -2.5  ->  +13.5          +16.0   home (both)
--   SF  @ LAC     total        47.5  ->   46.5           -1.0   under -> OVER
--   SEA @ PHI     spread       -1.5  ->   +7.5           +9.0   away (both)
--   SEA @ PHI     total        43.5  ->   40.5           -3.0   under (both)
--   CHI @ BUF     spread       -3.5  ->   -1.5           +2.0   home (both)
--   CHI @ BUF     total        51.5  ->   52.5           +1.0   under (both)
--
-- SF @ LAC is the 16.0-point maximum from the drift table in
-- log_clv_predictions.py -- an offseason sheet had LAC favoured by 2.5 and the
-- real market has them a 13.5-point underdog. Note that "side unchanged" badly
-- understates the correction: the side STRING is the same but taken_line moved
-- 16 points, so the old row was a bet on LAC -2.5 and the new one is a bet on
-- LAC +13.5. Those are not the same wager.
--
-- The other 13 week-15 games were beyond 10 days and were deliberately NOT
-- frozen; the scheduled logger picks each up as it enters the window.

create table if not exists line_predictions_voided (
  like line_predictions including defaults
);

alter table line_predictions_voided
  add column if not exists voided_at timestamptz not null default now(),
  add column if not exists void_reason text;

do $$
declare
  n_before int; n_arch int; n_after int;
begin
  select count(*) into n_before from line_predictions
  where season = 2026 and week = 15 and model_version = 'movement_v2';
  if n_before <> 32 then
    raise exception 'expected 32 week-15 movement_v2 rows, found %. Aborting.',
      n_before;
  end if;

  insert into line_predictions_voided
  select lp.*, now(),
         'frozen against an offseason lookahead line (mean age 85.2d); games '
         'unplayed, re-frozen by the guarded logger at the real weekly opener'
  from line_predictions lp
  where lp.season = 2026 and lp.week = 15
    and lp.model_version = 'movement_v2';

  select count(*) into n_arch from line_predictions_voided
  where season = 2026 and week = 15;
  if n_arch <> n_before then
    raise exception 'archived % of % rows. Aborting.', n_arch, n_before;
  end if;

  delete from line_predictions
  where season = 2026 and week = 15 and model_version = 'movement_v2';

  select count(*) into n_after from line_predictions
  where season = 2026 and week = 15 and model_version = 'movement_v2';
  if n_after <> 0 then
    raise exception 'still % rows after delete. Aborting.', n_after;
  end if;

  raise notice 'archived and voided % week-15 rows', n_arch;
end $$;
