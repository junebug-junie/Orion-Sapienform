-- What became of each feeling_transition in Attention (Feeling Patch 2, PR #5976). Read-only, Orion's read login can run it.
-- One row a kind, and one for all kinds together. It reads stored rows only, so it also finds news that nobody ever read:
-- the Redis key lives 360 s, and a service that was down for longer leaves no log line.
--   transitions      rows stored in the last 7 days, and after FEELING_ATTENTION_ENABLED was on (the node's first reading)
--   pulsed           a 1.0 was recorded for it within 6 min
--   missed_warming   no 1.0, and the node had fewer than 200 readings then
--   missed_other     no 1.0 for any other reason: service down, Redis write or read failed, news already stale. Since
--                    FEELING_NOTICED_ENABLED: also every stored change that was not offered to Attention, on purpose
--   missed_unknown   no 1.0, and too few readings are still stored to tell those two apart (they are deleted after 7 days)
--   met_a_contest    it was eligible in a stored contest within 300 s of the 1.0. The share to read is won / met_a_contest
--   ranked_first     it was first in the ranking of at least one of them. That is not a win yet: the choice after the
--                    ranking can still take another loop or none (cabinet: 18 of 27 times in the week to 2026-12-26)
--   won              Attention went to it in at least one of them
--   won_over_another in at least one contest it won, somebody else was eligible too
--   contests, contests_an_hour, contests_with_a_choice   the whole contest log since the node's first reading. A slow stream
--                    shows here: about 29 an hour on 2026-12-21, 12 to 14 on 2026-12-26
-- One row "all" with 0 transitions: the node never wrote a reading, so Attention was never offered any.
-- Contests are kept for 168 h and readings for 7 days, so read it within a week of the days it is about.
WITH node AS (
  SELECT observed_at, value FROM substrate_node_signal_history WHERE node_id = 'node:substrate.feeling'
), start AS (
  SELECT CASE WHEN count(*) > 0 THEN greatest(min(observed_at), now() - interval '7 days') END AS at,
    min(observed_at) < now() - interval '6 days 12 hours' AS cut  -- older readings may be deleted already
  FROM node
), world AS MATERIALIZED (  -- each row is large: take the one part out of it once
  SELECT l.generated_at AS at, l.projection_json #> '{frame,debug,world_first}' AS w, l.projection_json -> 'attended_node_ids' AS attended
  FROM substrate_attention_broadcast_log l WHERE l.generated_at >= (SELECT at FROM start)
), contest AS MATERIALIZED (
  SELECT at, coalesce(w ->> 'winner' = 'node:substrate.feeling', false) AS ranked_first,
    coalesce(attended ? 'node:substrate.feeling', false) AS won, coalesce(attended <> '[]'::jsonb, false) AS choice,
    EXISTS (SELECT 1 FROM jsonb_array_elements(w -> 'candidates') c
            WHERE (c ->> 'eligible')::boolean AND c ->> 'source_id' = 'node:substrate.feeling') AS stood,
    EXISTS (SELECT 1 FROM jsonb_array_elements(w -> 'candidates') c
            WHERE (c ->> 'eligible')::boolean AND c ->> 'source_id' <> 'node:substrate.feeling') AS another
  FROM world
), pulse AS MATERIALIZED (  -- inlined, its two lookups would run again for every contest
  SELECT e.event_id, e.payload_json ->> 'kind' AS kind,
    (SELECT min(n.observed_at) FROM node n WHERE n.value >= 1 AND n.observed_at >= e.occurred_at
       AND n.observed_at < e.occurred_at + interval '6 minutes') AS fired_at,
    (SELECT count(*) FROM node n WHERE n.observed_at <= e.occurred_at) AS readings
  FROM temporal_self_event e, start
  WHERE e.source_kind = 'feeling_transition' AND e.occurred_at >= start.at AND e.occurred_at < now() - interval '11 minutes'
), seen AS (
  SELECT p.*, count(c.at) AS met, count(*) FILTER (WHERE c.ranked_first) AS firsts, count(*) FILTER (WHERE c.won) AS wins,
    count(*) FILTER (WHERE c.won AND c.another) AS over_another
  FROM pulse p LEFT JOIN contest c ON c.stood AND c.at >= p.fired_at AND c.at < p.fired_at + interval '300 seconds'
  GROUP BY p.event_id, p.kind, p.fired_at, p.readings
), log AS (
  SELECT count(*) AS contests, count(*) FILTER (WHERE choice) AS with_a_choice,
    round((count(*) * 3600 / nullif(extract(epoch FROM now() - (SELECT at FROM start)), 0))::numeric, 1) AS an_hour
  FROM contest
)
SELECT coalesce(s.kind, 'all') AS kind, count(*) AS transitions, count(s.fired_at) AS pulsed,
  count(*) FILTER (WHERE s.fired_at IS NULL AND s.readings < 200 AND NOT start.cut) AS missed_warming,
  count(*) FILTER (WHERE s.fired_at IS NULL AND s.readings >= 200) AS missed_other,
  count(*) FILTER (WHERE s.fired_at IS NULL AND s.readings < 200 AND start.cut) AS missed_unknown,
  count(*) FILTER (WHERE s.met > 0) AS met_a_contest, count(*) FILTER (WHERE s.firsts > 0) AS ranked_first,
  count(*) FILTER (WHERE s.wins > 0) AS won,
  count(*) FILTER (WHERE s.over_another > 0) AS won_over_another,
  max(log.contests) AS contests, max(log.an_hour) AS contests_an_hour, max(log.with_a_choice) AS contests_with_a_choice
FROM seen s CROSS JOIN log CROSS JOIN start
GROUP BY ROLLUP (s.kind) ORDER BY grouping(s.kind), 1;
