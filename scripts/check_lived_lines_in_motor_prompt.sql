-- PR #4138 (#4119) post-deploy proof: lived lines inside WHO YOU ARE, not quoted chat text.
-- Read-only. Run: psql ... -v since="'2026-12-02 18:00+00'" -f scripts/check_lived_lines_in_motor_prompt.sql
-- Only the 8,000 characters that start at WHO YOU ARE are searched (WHO YOU ARE sits near char
-- 1.6k; quoted conversation starts 23k+ in), and a lived line must start a bullet line.
-- Pass: every row after the restart shows lived_lines = 7 (one per pinned lived question)
-- and alive_present = true. Before the fix every row shows 0.
WITH r AS (
  SELECT correlation_id, created_at, raw->>'prompt' AS p
  FROM cockpit_turn_sighting
  WHERE stage = 'motor_boot' AND created_at > :since::timestamptz
), w AS (
  SELECT correlation_id, created_at, substr(p, strpos(p, 'WHO YOU ARE'), 8000) AS who
  FROM r
  WHERE strpos(p, 'WHO YOU ARE') > 0
)
SELECT correlation_id,
       created_at,
       (length(who) - length(replace(who, E'\n- In my own words (lived /', '')))
         / length(E'\n- In my own words (lived /') AS lived_lines,
       strpos(who, E'\n- In my own words (lived / alive') > 0 AS alive_present
FROM w
ORDER BY created_at DESC
LIMIT 50;
