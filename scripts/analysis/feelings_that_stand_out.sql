-- Which stored feeling changes would stand out, and what would become of them (design 2026-12-30-noticing-a-feeling, check 1).
-- Read-only, Orion's read login can run it:  python3 scripts/orion_sql_read.py "$(sed '/^--/d' scripts/analysis/feelings_that_stand_out.sql)"
-- One row for each way to measure size, and each line. For the list of feelings, end with: SELECT * FROM scored ORDER BY at
--   size "from_last_change"  distance from the stored change before it, in pleasantness and activation
--   size "as_stored"         distance from prev_valence / prev_activation. For an onset that is the reading 2 minutes earlier,
--                            so a feeling that built up slowly gets a size near 0
--   line                     share of the last 30 days' changes that are not larger. 0.5 is the larger half. 0 is all of them
--   offered, a_week          changes at or over the line, once 20 earlier ones exist to compare with
--   settling                 of those, returns to calm (kind recovered)
--   offered_since_on         of the offered, those after the feeling node's first reading: before it, attention could not see any
--   won                      of offered_since_on, attention went to the feeling node within 11 min (6 to be read, 5 for the pulse)
--   then_a_thought           of the won, Prime had a thought within 60 min of the change
-- Contests are kept for 168 h, so only the last 7 days count. Only stored changes are here: what the daily cap dropped is not.
WITH tx AS MATERIALIZED (
  SELECT occurred_at AS at, payload_json ->> 'kind' AS kind, (payload_json ->> 'valence')::float AS v, (payload_json ->> 'activation')::float AS a,
    (payload_json ->> 'prev_valence')::float AS pv, (payload_json ->> 'prev_activation')::float AS pa
  FROM temporal_self_event WHERE source_kind = 'feeling_transition'
), sized AS MATERIALIZED (
  SELECT at, kind, v, a, sqrt(power(v - pv, 2) + power(a - pa, 2)) AS as_stored,
    sqrt(power(v - lag(v) OVER w, 2) + power(a - lag(a) OVER w, 2)) AS from_last_change
  FROM tx WINDOW w AS (ORDER BY at)
), wins AS MATERIALIZED (
  SELECT generated_at AS at FROM substrate_attention_broadcast_log
  WHERE generated_at >= now() - interval '7 days' AND projection_json -> 'attended_node_ids' ? 'node:substrate.feeling'
), scored AS MATERIALIZED (
  SELECT s.at, s.kind, round(s.v::numeric, 2) AS valence, round(s.a::numeric, 2) AS activation, m.size_kind, round(m.size::numeric, 2) AS size,
    p.earlier, round(p.share::numeric, 2) AS share,
    EXISTS (SELECT 1 FROM wins WHERE wins.at >= s.at AND wins.at < s.at + interval '11 minutes') AS won,
    EXISTS (SELECT 1 FROM prime_thought_attention t WHERE t.thought_at > s.at AND t.thought_at <= s.at + interval '60 minutes') AS thought
  FROM sized s
  CROSS JOIN LATERAL (VALUES ('from_last_change', s.from_last_change), ('as_stored', s.as_stored)) m(size_kind, size)
  CROSS JOIN LATERAL (
    SELECT count(*) AS earlier,
      avg((CASE m.size_kind WHEN 'as_stored' THEN e.as_stored ELSE e.from_last_change END <= m.size)::int) AS share
    FROM sized e WHERE e.at < s.at AND e.at >= s.at - interval '30 days') p
  WHERE s.at >= now() - interval '7 days' AND s.at < now() - interval '60 minutes'
), node AS (
  SELECT min(observed_at) AS first_reading FROM substrate_node_signal_history WHERE node_id = 'node:substrate.feeling'
)
SELECT size_kind, line, count(*) AS offered,
  round((count(*) * 7 / (extract(epoch FROM now() - interval '60 minutes' - (SELECT min(at) FROM scored WHERE earlier >= 20)) / 86400))::numeric, 1) AS a_week,
  count(*) FILTER (WHERE kind = 'recovered') AS settling,
  count(*) FILTER (WHERE at >= (SELECT first_reading FROM node)) AS offered_since_on, count(*) FILTER (WHERE won) AS won,
  count(*) FILTER (WHERE won AND thought) AS then_a_thought
FROM scored CROSS JOIN (VALUES (0.0), (0.5), (0.75), (0.9)) l(line)
WHERE earlier >= 20 AND share >= line
GROUP BY 1, 2 ORDER BY 1 DESC, 2
