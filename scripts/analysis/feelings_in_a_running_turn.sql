-- Which feeling changes came while Orion was in a run of their own, and which would stand out among their own kind
-- (design 2026-12-30-noticing-a-feeling). Read-only, Orion's read login can run it:
--   python3 scripts/orion_sql_read.py "$(sed '/^--/d' scripts/analysis/feelings_in_a_running_turn.sql)"
--   changes          stored in the last 7 days, the last hour left out. The row without a kind is all of them
--   any_run          a turn had begun before it, and got a tool result within 10 min after it
--   own_run          the same, for the runs a noticed feeling could reach: round-ups, promises, pursuits, outreach, consults.
--                    Not chat, not evals, not readings, not the self-inquiry sittings
--   median_sec       from the change to that tool result, for own_run
--   top_quarter      its size is in the largest quarter of ALL changes of the 30 days before it
--   half_of_kind     its size is in the larger half of the changes of ITS KIND in the 30 days before it, with at least 5 of them
--   half_and_own_run both
--   seen, won        since the feeling node's first reading: how many, and attention went to it within 11 min
--   won_own_run      of the won, an own run got a tool result within 10 min after the win
--   half_won_own_run of those, half_of_kind
-- Size is the distance from the stored change before it, in pleasantness and activation.
WITH sized AS MATERIALIZED (
  SELECT event_id, occurred_at AS at, payload_json ->> 'kind' AS kind,
    sqrt(power((payload_json ->> 'valence')::float - lag((payload_json ->> 'valence')::float) OVER w, 2)
       + power((payload_json ->> 'activation')::float - lag((payload_json ->> 'activation')::float) OVER w, 2)) AS size
  FROM temporal_self_event WHERE source_kind = 'feeling_transition' WINDOW w AS (ORDER BY occurred_at)
), node AS (
  SELECT min(observed_at) AS first_reading FROM substrate_node_signal_history WHERE node_id = 'node:substrate.feeling'
), wins AS MATERIALIZED (
  SELECT generated_at AS at FROM substrate_attention_broadcast_log
  WHERE generated_at >= now() - interval '7 days' AND projection_json -> 'attended_node_ids' ? 'node:substrate.feeling'
), tx AS MATERIALIZED (
  SELECT s.*, (SELECT min(at) FROM wins WHERE wins.at >= s.at AND wins.at < s.at + interval '11 minutes') AS won_at,
    (SELECT avg((e.size <= s.size)::int) FROM sized e WHERE e.at < s.at AND e.at >= s.at - interval '30 days') >= 0.75 AS top_quarter,
    (SELECT avg((e.size <= s.size)::int) >= 0.5 AND count(*) >= 5 FROM sized e
     WHERE e.kind = s.kind AND e.at < s.at AND e.at >= s.at - interval '30 days') AS half_of_kind
  FROM sized s WHERE s.at >= now() - interval '7 days' AND s.at < now() - interval '60 minutes'
), step AS MATERIALIZED (
  SELECT correlation_id, recorded_at AS at, kind FROM orion_turn_step WHERE recorded_at >= now() - interval '7 days 6 hours'
), turn AS MATERIALIZED (
  SELECT s.correlation_id, min(s.at) AS began, max(s.at) AS ended,
    coalesce(bool_or(h.workflow ~ '^(session_roundup|intention_carry|pursuit|endogenous_outreach|consult)'), false) AS own
  FROM step s LEFT JOIN harness_turn_trace h USING (correlation_id) GROUP BY 1
), reached AS MATERIALIZED (
  SELECT tx.event_id,
    min(s.at) FILTER (WHERE s.at > tx.at AND s.at < tx.at + interval '10 minutes' AND t.began < tx.at) AS any_at,
    min(s.at) FILTER (WHERE t.own AND s.at > tx.at AND s.at < tx.at + interval '10 minutes' AND t.began < tx.at) AS own_at,
    min(s.at) FILTER (WHERE t.own AND s.at > tx.won_at AND s.at < tx.won_at + interval '10 minutes' AND t.began < tx.at) AS won_own_at
  FROM tx JOIN turn t ON t.began < tx.at AND t.ended > tx.at
  JOIN step s ON s.correlation_id = t.correlation_id AND s.kind = 'user' AND s.at > tx.at AND s.at < tx.at + interval '21 minutes'
  GROUP BY 1
)
SELECT kind, count(*) AS changes, count(any_at) AS any_run, count(own_at) AS own_run,
  round((percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM own_at - at)))::numeric) AS median_sec,
  count(*) FILTER (WHERE top_quarter) AS top_quarter, count(*) FILTER (WHERE half_of_kind) AS half_of_kind,
  count(*) FILTER (WHERE half_of_kind AND own_at IS NOT NULL) AS half_and_own_run,
  count(*) FILTER (WHERE at >= (SELECT first_reading FROM node)) AS seen, count(won_at) AS won, count(won_own_at) AS won_own_run,
  count(won_own_at) FILTER (WHERE half_of_kind) AS half_won_own_run
FROM tx LEFT JOIN reached USING (event_id) GROUP BY ROLLUP (kind) ORDER BY grouping(kind), 1
