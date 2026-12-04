-- Lived relevance pick: post-deploy proof (spec
-- docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, acceptance check 16;
-- Orion's review of PR #4348, Q12). Read-only. Counts and question ids only, never text.
--
-- Who runs it: the agent that deploys cortex-exec (patch 3), then again at deploy + 24 h.
-- Run (repo root, host athena):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     -v since="'<deploy time, UTC>'" < scripts/check_lived_relevance_turns.sql
--
-- Who typed the turn is decided WITHOUT the gate under test: a turn is Juniper's when Hub wrote
-- her message to chat_history_log (source hub_orion, her typed text); every other motor_boot turn
-- is a workflow turn (curiosity, reading, round-ups, outreach, evals).
-- The pick's own answer is Hub's motor_boot row: summary.lived.reason (the capsule's trace).
--
-- Pass, once at least one Juniper turn and one workflow turn exist after the deploy:
--   juniper  rows: reason is one of chosen / below_threshold / center_warming / candidates_warming /
--                  embed_unavailable; never not_human_turn (the gate missed her).
--   workflow rows: reason is not_human_turn (or a lane reason: no_answers / read_failed /
--                  lane_absent); never chosen or below_threshold (the gate let a workflow through).
--   At least one juniper row with reason = chosen within 7 days (the replay predicts about 1 in
--   50 of her turns; 0 in 7 days is a finding, not a pass).
--   No row with center_out_of_band or center_stale.
WITH turns AS (
  SELECT s.correlation_id,
         s.created_at,
         CASE WHEN EXISTS (
                SELECT 1 FROM chat_history_log c
                WHERE c.correlation_id = s.correlation_id AND c.source = 'hub_orion')
              THEN 'juniper' ELSE 'workflow' END AS who,
         s.summary->'lived'->>'reason' AS reason,
         s.summary->'lived'->>'full' AS full_answer,
         s.summary->'lived'->>'score' AS score,
         s.summary->'lived'->>'margin' AS margin,
         s.summary->'lived'->>'band_ok' AS band_ok,
         s.summary->'lived'->>'warm_failed' AS warm_failed
  FROM cockpit_turn_sighting s
  WHERE s.stage = 'motor_boot' AND s.producer = 'orion-hub' AND s.created_at > :since::timestamptz
)
SELECT who,
       coalesce(reason, '-') AS reason,
       count(*) AS turns,
       count(*) FILTER (WHERE full_answer IS NOT NULL) AS full_inserted,
       count(*) FILTER (WHERE warm_failed IS NOT NULL) AS warm_failed,
       max(created_at) AS newest,
       CASE
         WHEN who = 'juniper' AND reason IS NULL THEN 'FAIL: lived reason missing (old image or drop)'
         WHEN who = 'juniper' AND reason = 'not_human_turn' THEN 'FAIL: gate missed her turn'
         WHEN who = 'workflow' AND reason IN ('chosen', 'below_threshold') THEN 'FAIL: gate let a workflow through'
         WHEN reason IN ('center_out_of_band', 'center_stale') THEN 'FAIL: pick switched itself off'
         ELSE 'ok'
       END AS verdict
FROM turns
GROUP BY who, reason
ORDER BY who, turns DESC;
