-- Fix best_book_lines: it was serving in-play prices and could blend repeat
-- matchups.  Applied to production 2026-12-09.
--
-- Neither book_lines nor best_book_lines has ever been in schema.sql -- the
-- whole multi-book panel was created ad hoc in the SQL editor.  This file is
-- the repo's record of the view as it now stands.  The book_lines TABLE is
-- still undocumented here; it is written by supabase/functions/refresh-odds
-- (upsert on game_id,book) and that function is unchanged by this.
--
-- TWO BUGS, measured 2026-12-09
--
-- 1. No time filter.  book_lines is upserted on (game_id, book) and never
--    pruned, so a finished game keeps whatever row was written LAST.  The
--    hourly odds cron keeps running after kickoff, so that last row is an
--    in-play price.  1737 of 2056 table rows (85%) belonged to kicked-off
--    games, which left 138 of 272 view rows (51%) carrying an implausible
--    total and 12 carrying |home_line| > 20 -- PIT/DEN showed -24.5, and
--    CAR/TB showed 29.5 at +490.  Anything reading this view for line
--    shopping was reading live blowout numbers.
--
-- 2. Grouped by the TEAM PAIR, not game_id.  Division rivals meet twice, so
--    two different games could collapse into one row and a September line
--    could be mixed with a December one.  Latent when found (0 pairs held
--    two game_ids) but it is a landmine, and the pair key is what made bug 1
--    able to reach across the season.
--
-- WHAT WAS AND WAS NOT AFFECTED
--   line_history   clean.  Only 0.75% of its 71,164 rows are post-kickoff
--                  (535 rows, 1 deep in-play) and ZERO openers are, because
--                  it is append-only rather than upserted.  line_open_close
--                  already derives the close with
--                  "(commence_time IS NOT NULL AND recorded_at <
--                  commence_time) DESC" first, so it deliberately prefers a
--                  pre-kickoff row.  CLV and the track record are unaffected.
--   log_gate_readings.py  safe.  It reads the book_lines TABLE, not this
--                  view, filtered to DraftKings, and only for picks whose
--                  kickoff is still in the future, matched on the team pair
--                  within +/-1 day -- so a finished game's stale row cannot
--                  reach a future pick.
--   the frontend   does not read either object.
--
-- NOTHING IS DELETED.  The 1737 stale rows stay in book_lines and are simply
-- no longer read.  Pruning them would be unrecoverable (the API will not
-- re-serve a finished game's pre-kickoff prices) and buys nothing once the
-- view filters by time.
--
-- Existing columns keep their names, order and types so CREATE OR REPLACE is
-- accepted and no consumer breaks; game_id and commence_time are appended.
-- No security_invoker option is set, matching line_open_close and
-- clv_tracking as they actually exist in production (all three have
-- reloptions = NULL, despite what schema.sql declares for line_open_close).

CREATE OR REPLACE VIEW best_book_lines AS
WITH src AS (
    -- the whole fix for bug 1
    SELECT * FROM book_lines WHERE commence_time > NOW()
), h AS (
    SELECT DISTINCT ON (game_id) game_id, book, spread_home, spread_home_price
    FROM src WHERE spread_home IS NOT NULL
    ORDER BY game_id, spread_home DESC, spread_home_price DESC
), a AS (
    SELECT DISTINCT ON (game_id) game_id, book, spread_home, spread_away_price
    FROM src WHERE spread_home IS NOT NULL
    ORDER BY game_id, spread_home, spread_away_price DESC
), o AS (
    SELECT DISTINCT ON (game_id) game_id, book, total, over_price
    FROM src WHERE total IS NOT NULL
    ORDER BY game_id, total, over_price DESC
), u AS (
    SELECT DISTINCT ON (game_id) game_id, book, total, under_price
    FROM src WHERE total IS NOT NULL
    ORDER BY game_id, total DESC, under_price DESC
), n AS (
    SELECT
        game_id,                              -- the whole fix for bug 2
        MIN(home_team)       AS home_team,
        MIN(away_team)       AS away_team,
        MIN(commence_time)   AS commence_time,
        COUNT(DISTINCT book) AS n_books,
        MAX(updated_at)      AS updated_at
    FROM src
    GROUP BY game_id
)
SELECT
    n.home_team,
    n.away_team,
    n.n_books,
    n.updated_at,
    h.book              AS home_book,
    h.spread_home       AS home_line,
    h.spread_home_price AS home_price,
    a.book              AS away_book,
    (- a.spread_home)   AS away_line,
    a.spread_away_price AS away_price,
    o.book              AS over_book,
    o.total             AS over_line,
    o.over_price,
    u.book              AS under_book,
    u.total             AS under_line,
    u.under_price,
    n.game_id,
    n.commence_time
FROM n
    LEFT JOIN h USING (game_id)
    LEFT JOIN a USING (game_id)
    LEFT JOIN o USING (game_id)
    LEFT JOIN u USING (game_id);

-- Verified immediately after applying: 79 rows (upcoming games only), one row
-- per game_id, 0 rows whose game had kicked off, spreads -14.5 to +16.5,
-- totals 35.5 to 54, mean 4.0 books per game.  Before: 272 rows, 51% with an
-- implausible total.
