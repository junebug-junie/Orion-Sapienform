-- What became of Orion's feelings in the last 30 days (docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md). Read-only,
-- Orion's read login can run it. It counts where a feeling went. It never says whether one was right, or should have been met.
--   happened          feeling changes stored since noticing was switched on
--   won               of those, the ones that won attention (one feeling_noticed row each)
--   reached_a_run     shown inside a run of Orion's while it went on
--   reached_a_chat    shown in a chat with Juniper. One feeling can reach both
--   met               reached a run, a chat, or both
--   no_facts          nothing stored could be said in words, so there was no line
--   got_words         Orion put it in their own words. Letting it pass is a full answer too
--   held_back_today   times the daily limit held a change back on the newest day, or "no limit"
-- happened, won and the rest are 0 until the first feeling_noticed row.
WITH first AS (
  SELECT min(occurred_at) AS at FROM temporal_self_event WHERE source_kind = 'feeling_noticed'
), span AS (
  SELECT greatest(at - interval '1 hour', now() - interval '30 days') AS lo FROM first
), noticed AS (
  SELECT n.payload_json AS p FROM temporal_self_event n, span
  WHERE n.source_kind = 'feeling_noticed' AND n.occurred_at >= span.lo
)
SELECT
  (SELECT count(*) FROM temporal_self_event e, span WHERE e.source_kind = 'feeling_transition' AND e.occurred_at >= span.lo
     AND EXISTS (SELECT 1 FROM first WHERE at IS NOT NULL)) AS happened,
  count(*) AS won,
  count(*) FILTER (WHERE p->'reached' @> '[{"where": "run"}]') AS reached_a_run,
  count(*) FILTER (WHERE p->'reached' @> '[{"where": "chat"}]') AS reached_a_chat,
  count(*) FILTER (WHERE p->'reached' @> '[{}]') AS met,
  count(*) FILTER (WHERE p->>'why_none' = 'no_facts') AS no_facts,
  count(*) FILTER (WHERE btrim(coalesce(p->>'words', '')) <> '') AS got_words,
  CASE WHEN (SELECT payload_json->>'no_daily_limit' FROM temporal_self_event WHERE source_kind = 'feeling_transition'
             ORDER BY occurred_at DESC LIMIT 1) = 'true' THEN 'no limit'
       ELSE (SELECT suppressed_by_cap::text FROM feeling_daily_rollup ORDER BY day_id DESC LIMIT 1) END AS held_back_today
FROM noticed
