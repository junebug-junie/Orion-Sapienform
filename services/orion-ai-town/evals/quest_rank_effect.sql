-- What does an open quest's reordering of legalResults do to the results that get picked? (PR #6024)
--
-- Read only. Not a scheduled job: run it by hand, 14 days after window_start (below).
-- Until the view of issue #5660 is live, orion_readonly may not read this table. On the view,
-- change only the table name. Orion can run it (the reader takes no comment lines first and no semicolon):
--   python3 scripts/orion_sql_read.py "$(grep -v '^--' services/orion-ai-town/evals/quest_rank_effect.sql)"
--
-- Rows with place 'usual place' / 'moved to the top': one result, how often it was offered
-- there (scenes) and picked (picked). Rows with place 'check' are not measurements:
--   window_start    first = the first scene with a reordered list. NULL: nothing was reordered yet.
--   unknown result  lists left out because they hold an id this file does not know. If it is
--                   not 0, legalResults changed and this file did not.
--
-- build_order is the order legalResults adds results in. tests/test_quest_rank_effect_sql.py
-- fails when it differs from core.ts. tell_<fact> ids are made per fact: they are first in
-- their own purposes, and keep their order among themselves (no goal reads a belief).
WITH build_order AS (
  SELECT ARRAY['lend_parts', 'buy_part', 'lend_cash', 'repair_generator', 'agree', 'agree_back'] AS ids
), listed AS (
  SELECT s.id, s.created_at, s.purpose, s.chosen_results,
         CASE WHEN s.participants ?| ARRAY['orion', 'juniper_feld'] THEN 'live chat' ELSE 'scene writer' END AS picker,
         array_agg(r.e->>'id' ORDER BY r.n) AS ids,
         array_agg(r.e->>'id' ORDER BY COALESCE(array_position(b.ids, r.e->>'id'), 0), r.n) AS built,
         bool_or(array_position(b.ids, r.e->>'id') IS NULL AND r.e->>'id' NOT LIKE 'tell\_%') AS unknown
    FROM town_sim_scene_resolved s
   CROSS JOIN build_order b
   CROSS JOIN LATERAL jsonb_array_elements(s.legal_results) WITH ORDINALITY r(e, n)
   WHERE s.status = 'resolved' AND jsonb_array_length(s.legal_results) > 1
   GROUP BY s.id, s.created_at, s.purpose, s.chosen_results, s.participants
), known AS (
  SELECT * FROM listed WHERE NOT unknown
), moved AS (
  SELECT DISTINCT picker, purpose, ids[1] AS result FROM known WHERE ids[1] <> built[1]
)
SELECT m.picker, m.purpose, m.result,
       CASE WHEN k.ids = k.built THEN 'usual place' ELSE 'moved to the top' END AS place,
       count(*) AS scenes, count(*) FILTER (WHERE k.chosen_results ? m.result) AS picked,
       min(k.created_at) AS first, max(k.created_at) AS last
  FROM moved m JOIN known k ON k.picker = m.picker AND k.purpose = m.purpose AND m.result = ANY(k.ids)
 WHERE k.ids = k.built OR (k.ids[1] = m.result AND k.built[1] <> m.result)
 GROUP BY 1, 2, 3, 4
UNION ALL
SELECT '', '', 'window_start', 'check', count(*), NULL, min(created_at), max(created_at)
  FROM known WHERE ids <> built
UNION ALL
SELECT '', '', 'unknown result', 'check', count(*), NULL, min(created_at), max(created_at)
  FROM listed WHERE unknown
 ORDER BY 4, 1, 2, 3
