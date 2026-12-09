-- Guard 3 of 3: record WHICH line snapshot a pick was frozen against.
-- Applied to production 2026-12-09, alongside guards 1 and 2 in
-- scripts/log_clv_predictions.py.
--
-- WHY
-- line_predictions stored no provenance for the number in open_line. That is
-- why it took nine weeks to notice the logger was freezing picks against
-- offseason lookahead lines 43-85 days old. clv_tracking.line_frozen_at is
-- NOT this -- it is derived, min(predicted_at) across model versions (see
-- supabase/cron_jobs.sql:118), so it says when the pick was made and nothing
-- about the age of the line behind it.
--
-- THE BUG THIS MAKES VISIBLE
-- weeks_in_window() returns week NUMBERS with any game inside 10 days, and
-- run_week() then froze every game in those weeks -- so week N+1's Sunday and
-- Monday games were frozen 13-16 days out because its Thursday game was 9
-- days out. The has_line check should have caught the consequence, but
-- fetch_latest_lines() returns the newest row at ANY age, so a 50-day-old
-- lookahead number passed as a valid line. The feed has no coverage at all
-- between 14 and 30 days before kickoff, and the weekly line first appears a
-- median 11.9 days out (range 8.2-13.2), so a pick frozen at 13.6 days could
-- not have had a weekly opener to use.
--
-- NULL IS THE REGIME MARKER
--   NULL     written before this guard. open_line may be a lookahead number
--            up to 85 days old. Weeks 5-15 of 2026 are all in this state.
--   NOT NULL the line was verified within MAX_LINE_AGE_DAYS when frozen.
-- Pooling the two without splitting on this compares different things:
-- nfl_record_by_movement.py shows the movement result runs 3-3 on the weeks
-- that had a fresh opener against 32-13 on the stale ones.
--
-- model_version is deliberately NOT bumped. The model binary is unchanged;
-- only the input it is served changed. Folding a serving change into the
-- version string would break every by-version comparison in the project.
--
-- NOT BACKFILLABLE. The input line determines the prediction, so re-running
-- weeks 5-15 would produce different picks, and line_predictions is never
-- overwritten by design (ON CONFLICT DO NOTHING on
-- game_id,bet_type,model_version). Those rows stand as logged.

alter table line_predictions
  add column if not exists line_recorded_at timestamptz;

comment on column line_predictions.line_recorded_at is
  'recorded_at of the line_history snapshot this pick was frozen against. '
  'NULL = written before the 2026-12-09 staleness guard, so open_line may be '
  'an offseason lookahead number up to 85 days old rather than a weekly '
  'opener. NOT NULL = line was within MAX_LINE_AGE_DAYS when frozen.';
