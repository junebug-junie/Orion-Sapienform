-- Does telling Prime about a stored surprise shorten the wait until Prime reads it? (issue #5156, task B5)
-- Run two weeks after the deploy, as orion_readonly. Each surprise is its own comparison: how long it waited, and how long it
-- would have waited for the read already planned. Rows from before the first read of this table are left out (old surprises).
-- Rule, fixed before any row existed: remove the message (PRIME_PRESENCE_ENABLED stays; take out SurpriseNudge and
-- _listen_surprises) unless the median wait is at least a minute shorter than planned, and at least half the rows
-- were read early. The plan is every 5 minutes and a message never moves it, so with no message the two waits are equal.
WITH w AS (
  SELECT extract(epoch FROM read_at - saved_at) AS waited, extract(epoch FROM due_at - saved_at) AS planned
  FROM prime_surprise_read WHERE saved_at > (SELECT min(read_at) FROM prime_surprise_read)
)
SELECT count(*) AS surprises, count(*) FILTER (WHERE waited < planned) AS read_early,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY waited)::numeric, 1) AS median_wait_s,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY planned)::numeric, 1) AS median_planned_wait_s,
       round(max(waited)::numeric, 1) AS longest_wait_s
FROM w;
