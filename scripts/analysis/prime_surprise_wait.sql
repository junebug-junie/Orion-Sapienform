-- Does telling Prime about a stored surprise shorten the wait until Prime reads it? (issue #5156, task B5)
-- Run two weeks after the deploy, and not before it says enough = true: 20 rows. Fewer than 20 after eight weeks: too rare to
-- judge, so the message is removed. orion_readonly or orion_durable_runs can run it.
-- Each surprise is its own comparison: saved_s = the planned read minus the read that happened. The plan is every 5 minutes and
-- a message never moves it. Below zero: Prime read later than planned. Up to one tick (15 s) late is normal.
-- Left out: rows from before the first read of this table (old surprises), and surprises stored while Prime was switched off.
-- Rule, fixed before any row existed: remove the message (PRIME_PRESENCE_ENABLED stays; take out SurpriseNudge and
-- _listen_surprises) unless the median of saved_s is at least 60 and at least half the rows were read early. late_over_a_minute
-- is the harm to look at before that: it should stay 0.
WITH w AS (
  SELECT extract(epoch FROM read_at - saved_at) AS waited, extract(epoch FROM due_at - read_at) AS saved_s
  FROM prime_surprise_read r WHERE saved_at > (SELECT min(read_at) FROM prime_surprise_read)
    AND coalesce((SELECT p.presence FROM prime_presence_event p WHERE p.at <= r.saved_at ORDER BY p.at DESC, p.seq DESC LIMIT 1),
                 'present') = 'present'
)
SELECT count(*) AS surprises, count(*) >= 20 AS enough, count(*) FILTER (WHERE saved_s > 0) AS read_early,
       count(*) FILTER (WHERE saved_s < -60) AS late_over_a_minute,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY saved_s)::numeric, 1) AS median_saved_s,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY waited)::numeric, 1) AS median_wait_s,
       round(max(waited)::numeric, 1) AS longest_wait_s
FROM w;
