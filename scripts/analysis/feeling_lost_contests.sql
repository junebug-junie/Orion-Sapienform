-- Every contest a feeling change stood in while something else was eligible too, and why it lost (design 2026-12-30-noticing-a-feeling).
-- Read-only, Orion's read login can run it. Contests are kept for 168 h.
--   python3 scripts/orion_sql_read.py "$(sed '/^--/d' scripts/analysis/feeling_lost_contests.sql)"
--   age_sec        how old the feeling change was at that contest. Its pulse is full for 60 s, then fades to 0 at 300 s
--   score          its rank score then. full_strength: the same without the fade
--   first, first_score   what ranked first, and its score
--   attended       where attention went. The choice after the ranking can still take another one
--   why            won | ranked first, another was chosen | faded: at full strength it would have ranked above the first |
--                  outranked: below the first even at full strength
WITH contest AS MATERIALIZED (
  SELECT generated_at AS at, projection_json #> '{frame,debug,world_first}' AS w, projection_json -> 'attended_node_ids' AS attended
  FROM substrate_attention_broadcast_log WHERE generated_at >= now() - interval '7 days'
), stood AS (
  SELECT c.at, c.attended, c.w ->> 'winner' AS first, (f ->> 'event_age_sec')::float AS age, (f ->> 'rank_score')::float AS score,
    (f ->> 'rank_score')::float / nullif((f ->> 'event_decay')::float, 0) AS full_strength,
    (SELECT max((x ->> 'rank_score')::float) FROM jsonb_array_elements(c.w -> 'candidates') x WHERE x ->> 'source_id' = c.w ->> 'winner') AS first_score
  FROM contest c CROSS JOIN LATERAL jsonb_array_elements(c.w -> 'candidates') f
  WHERE f ->> 'source_id' = 'node:substrate.feeling' AND (f ->> 'eligible')::boolean
    AND EXISTS (SELECT 1 FROM jsonb_array_elements(c.w -> 'candidates') o
                WHERE (o ->> 'eligible')::boolean AND o ->> 'source_id' <> 'node:substrate.feeling')
)
SELECT to_char(at, 'YYYY-MM-DD HH24:MI') AS at, round(age::numeric) AS age_sec, round(score::numeric, 3) AS score,
  round(full_strength::numeric, 3) AS full_strength, first, round(first_score::numeric, 3) AS first_score, attended,
  CASE WHEN attended ? 'node:substrate.feeling' THEN 'won' WHEN first = 'node:substrate.feeling' THEN 'ranked first, another was chosen'
       WHEN full_strength > first_score THEN 'faded' ELSE 'outranked' END AS why
FROM stood ORDER BY 1;
