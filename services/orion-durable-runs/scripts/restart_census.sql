WITH traced AS (
-- Restart rows per boot of durable-runs, last 24 hours (issue #5335). Read only, as orion_readonly:
--   python3 scripts/orion_sql_read.py "$(cat services/orion-durable-runs/scripts/restart_census.sql)"
-- (starts with WITH and holds no semicolon, because that script asks for it)
-- No output line for a boot that caught no run mid-step, or only runs still at a checkpoint an earlier boot
--   already resumed (one row per checkpoint, the first boot keeps it).
-- PASS, every line: false_rows = 0, missing_state = 0, n_rows <= carried_over, n_rows = runs,
--   reasons only worker_recovery / checkpoint_restart / step_uncommitted, and boot_at is a restart that happened.
-- carried_over: runs accepted before the boot and still open at it. Only those can be resumed by it.
-- false_rows: this process had already written an event for the run before it "noticed" the restart, so it
--   was a retry. A true restart whose row was written late keeps its first noticed_at and is not counted.
--   An operator's resume (run.resumed without a node) may come before the first drive and is left out.
  SELECT entry_id, run_id, generated_at, payload->'detail' AS d,
         (payload->'detail'->>'boot_at')::timestamptz AS boot_at,
         (payload->'detail'->>'noticed_at')::timestamptz AS noticed_at
  FROM durable_resource_events
  WHERE event = 'run.resumed' AND jsonb_exists(payload->'detail', 'resumed_from_node')
    AND generated_at > now() - interval '24 hours'
)
SELECT t.d->>'boot_id' AS boot, t.boot_at, count(*) AS n_rows,
       (SELECT count(*) FROM durable_admission_runs r
         WHERE r.created_at < t.boot_at AND (r.terminal IS NULL OR r.updated_at >= t.boot_at)) AS carried_over,
       count(*) FILTER (WHERE EXISTS (
         SELECT 1 FROM durable_resource_events e
         WHERE e.run_id = t.run_id AND e.generated_at > t.boot_at AND e.generated_at < t.noticed_at
           AND NOT (e.event = 'run.resumed' AND NOT jsonb_exists(e.payload->'detail', 'node')))) AS false_rows,
       count(*) FILTER (WHERE NOT EXISTS (
         SELECT 1 FROM substrate_durable_run_state s WHERE s.entry_id = t.entry_id || ':state')) AS missing_state,
       count(DISTINCT t.run_id) AS runs,
       count(*) FILTER (WHERE t.d->>'work_node' = 'true') AS in_work_node,
       array_agg(DISTINCT t.d->>'reason') AS reasons,
       array_agg(DISTINCT t.d->>'resumed_from_node') AS nodes,
       max(t.noticed_at - t.boot_at) AS last_noticed_after,
       max(t.generated_at - t.noticed_at) AS longest_write_delay
FROM traced t
GROUP BY 1, 2
ORDER BY 2
