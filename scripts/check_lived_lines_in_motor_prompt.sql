-- Lived gists in the motor prompt: post-deploy proof (spec
-- docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 7 and
-- acceptance check 16). Replaces PR #4138's text count of "In my own words (lived /" lines.
-- Read-only. Run: psql ... -v since="'2026-12-03 18:00+00'" -f scripts/check_lived_lines_in_motor_prompt.sql
-- The trace (summary.lived, written by Hub from the capsule's provenance) is the proof; the prompt
-- check only confirms the block header sits in the 8,000 characters from WHO YOU ARE, so quoted
-- chat text further in cannot match. header_in_who proves Hub's rendering only; the governor
-- renders its own copy, so deploy orion-thought, orion-harness-governor and orion-hub before
-- cortex-exec (an old image of any of them drops lived_gists silently).
-- Pass: every row after the restart has carrier = capsule, gists = the number of questions with a
-- current gist, and header_in_who = (gists > 0). reason says why nothing showed when gists = 0.
WITH r AS (
  SELECT correlation_id, created_at, summary->'lived' AS lived, raw->>'prompt' AS p
  FROM cockpit_turn_sighting
  WHERE stage = 'motor_boot' AND created_at > :since::timestamptz
)
SELECT correlation_id,
       created_at,
       lived->>'carrier' AS carrier,
       lived->>'reason' AS reason,
       (lived->>'hydrated')::int AS hydrated,
       COALESCE(jsonb_array_length(lived->'gists'), 0) AS gists,
       lived->'gist_missing' AS gist_missing,
       lived->'gist_stale' AS gist_stale,
       lived->>'full' AS full_answer,
       strpos(p, 'WHO YOU ARE') > 0
         AND strpos(substr(p, strpos(p, 'WHO YOU ARE'), 8000),
                    E'\nWhat I found when I asked myself (pinned lived questions') > 0 AS header_in_who
FROM r
ORDER BY created_at DESC
LIMIT 50;
