-- Offered and used, by who made it and who was offered it. Read-only.
-- Only uses the part named itself. Left out: rows code adds when a decision cites a stretch of the day (run ref
-- 'thought_decision:', one decision can add 12 uses) and uses code adds from a reverie's seed (cite ref 'seed:').
WITH s AS (
  SELECT s.shown_id, u.event_id, CASE WHEN s.reader_organ IN ('prime','prime_catchup') THEN 'prime' WHEN s.reader_organ IN ('curiosity','reading') THEN 'inquiry'
    WHEN s.reader_organ IN ('reverie','painting','dream') THEN 'imagining' ELSE s.reader_organ END AS reader
  FROM experience_shown s, unnest(s.event_ids) u(event_id)
  WHERE s.shown_at >= '2026-11-27' AND s.shown_at < '2026-12-24 23:25+00' AND coalesce(s.reader_run_ref, '') NOT LIKE 'thought_decision:%')
SELECT CASE WHEN e.source_kind = 'prime_thought' THEN 'prime' WHEN e.source_kind IN ('curiosity_run','reading_turn') THEN 'inquiry'
    WHEN e.source_kind IN ('reverie_question','visual_run','dream_cycle','dream_day','dream_hypothesis') THEN 'imagining'
    WHEN e.source_kind IN ('vision_percept','presence_transition','street_event','office_session') THEN 'seeing' ELSE 'other' END AS made_by,
  s.reader, count(*) AS offered,
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM experience_use x WHERE x.shown_id = s.shown_id AND x.event_id = s.event_id AND x.citing_ref NOT LIKE '%|seed:%')) AS used
FROM s JOIN temporal_self_event e USING (event_id) GROUP BY 1, 2 ORDER BY 1, 2;

-- The camera items offered to Prime, by what they said.
SELECT e.payload_json->>'entities' AS said, count(DISTINCT e.event_id) AS items
FROM experience_shown s, unnest(s.event_ids) u(event_id) JOIN temporal_self_event e USING (event_id)
WHERE s.reader_organ = 'prime' AND s.shown_at >= '2026-11-27' AND s.shown_at < '2026-12-24 23:25+00' AND e.source_kind = 'vision_percept' GROUP BY 1 ORDER BY 2 DESC;
