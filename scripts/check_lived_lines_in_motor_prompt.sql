-- Lived gists in the motor prompt: post-deploy proof (spec
-- docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 7 and
-- acceptance check 16). Replaces PR #4138's text count of "In my own words (lived /" lines.
-- Read-only. Run: psql ... -v since="'2026-12-03 18:00+00'" -f scripts/check_lived_lines_in_motor_prompt.sql
--
-- Two records per turn, never confused (Orion's review of PR #4326, Q1):
--   sent      Hub's motor_boot row (producer = 'orion-hub'): summary.lived is what cortex-exec put on
--             the capsule. Hub's prompt copy is a HUD mirror, so it is NOT used as proof here.
--   received  the governor's own run record (harness_turn_trace.run_artifact.lived_block): what the
--             prompt the model actually received holds (orion/harness/runner.py, lived_block_report).
-- Pass: every row after the deploy has governor_reported = true, skew = false, and
-- block_in_prompt = (sent_gists > 0). governor_reported = false means the governor image predates
-- the report (or the run record is missing): treat it as skew until proven otherwise.
-- scripts/check_lived_block_health.py runs the same comparison as counts with a pass/fail exit.
WITH sent AS (
  SELECT correlation_id, created_at, summary->'lived' AS lived
  FROM cockpit_turn_sighting
  WHERE stage = 'motor_boot' AND producer = 'orion-hub' AND created_at > :since::timestamptz
)
SELECT s.correlation_id,
       s.created_at,
       s.lived->>'carrier' AS carrier,
       s.lived->>'reason' AS reason,
       s.lived->>'read_error' AS read_error,
       (s.lived->>'hydrated')::int AS hydrated,
       COALESCE(jsonb_array_length(s.lived->'gists'), 0) AS sent_gists,
       s.lived->'gist_missing' AS gist_missing,
       s.lived->'gist_stale' AS gist_stale,
       s.lived->>'full' AS full_answer,
       coalesce(g.lb ? 'skew', false) AS governor_reported,
       (g.lb->>'block_in_prompt')::boolean AS block_in_prompt,
       (g.lb->>'full_in_prompt')::boolean AS full_in_prompt,
       (g.lb->>'skew')::boolean AS skew
FROM sent s
LEFT JOIN LATERAL (
  SELECT h.run_artifact->'lived_block' AS lb
  FROM harness_turn_trace h
  WHERE h.correlation_id = s.correlation_id AND h.run_artifact ? 'lived_block'
  LIMIT 1
) g ON true
ORDER BY s.created_at DESC
LIMIT 50;
