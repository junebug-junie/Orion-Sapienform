-- Does showing Understanding the feeling transitions change how good its new claims are? (Feeling Patch 2, PR #5976.)
-- Read-only, Orion's read login can run it. One row a half. No rows: no run with FEELING_UNDERSTANDING_ENABLED ended yet.
-- The rule, set before any run was compared (services/orion-durable-runs/README.md, "Feeling node"):
--   * A transition counts only in the first run that had it in its window. After a miss the window stays open.
--   * Only runs that were first for at least one transition count, and of each half only the first 30.
--   * A shown run in which the transition got no seat stays in the shown half. The held-back half cannot say which of its
--     runs would have been like that, so taking them out of one half alone would bend the comparison.
--   * The measure is supported_share: of the new claims (not carried from an earlier picture) that were graded, the share
--     the second model called supported. It is compared between the halves, so it needs both.
-- citing and citing_supported (new claims that cite a transition) say if the picture uses it at all. They are not the
-- comparison: a held-back run has none by construction.
WITH run AS (
  SELECT DISTINCT ON (id) id, detail -> 'feeling_transitions' AS f
  FROM (SELECT coalesce(detail ->> 'version_id', detail ->> 'miss_id') AS id, detail::jsonb AS detail, generated_at
        FROM substrate_durable_run_state WHERE workflow = 'mind.understanding') r
  WHERE id IS NOT NULL AND detail ? 'feeling_transitions' ORDER BY id, generated_at DESC
), ended AS (
  SELECT r.id, r.f ->> 'arm' AS arm, r.f, x.at
  FROM run r JOIN (SELECT version_id AS id, created_at AS at FROM understanding_version
                   UNION ALL SELECT miss_id, created_at FROM understanding_miss) x USING (id)
), first_run AS (
  SELECT DISTINCT ON (e.event_id) ended.id FROM ended CROSS JOIN LATERAL jsonb_array_elements_text(ended.f -> 'event_ids') e(event_id)
  ORDER BY e.event_id, ended.at, ended.id
), counted AS (
  SELECT *, row_number() OVER (PARTITION BY arm ORDER BY at, id) AS nth FROM ended WHERE id IN (SELECT id FROM first_run)
), grade AS (
  SELECT version_id, bool_or(thrown_out) AS thrown_out,
    (array_agg(grade_summary -> 'claims' ORDER BY recorded_at DESC) FILTER (WHERE grade_status = 'graded'))[1] AS claims
  FROM understanding_version_grade GROUP BY 1
), claim AS (
  SELECT c.version_id AS id,
    CASE WHEN g.thrown_out THEN NULL ELSE g.claims -> c.claim_id ->> 'verdict' END AS verdict,
    EXISTS (SELECT 1 FROM jsonb_array_elements(c.citations_json) x WHERE x ->> 'source_kind' = 'feeling_transition') AS citing
  FROM understanding_claim c LEFT JOIN grade g USING (version_id) WHERE c.carried_from_claim_id IS NULL
), per_run AS (
  SELECT r.arm, r.id, (r.f ->> 'seated')::int AS seated, count(c.id) AS new_claims, count(c.verdict) AS graded,
    count(*) FILTER (WHERE c.verdict = 'supported') AS supported, count(*) FILTER (WHERE c.verdict = 'not_supported') AS not_supported,
    count(*) FILTER (WHERE c.verdict = 'restatement') AS restatement, count(*) FILTER (WHERE c.citing) AS citing,
    count(*) FILTER (WHERE c.citing AND c.verdict = 'supported') AS citing_supported
  FROM counted r LEFT JOIN claim c USING (id) WHERE r.nth <= 30 GROUP BY 1, 2, 3
)
SELECT arm, count(*) AS runs, count(*) >= 30 AS enough, count(*) FILTER (WHERE seated = 0) AS runs_with_no_seat,
  sum(new_claims) AS new_claims, sum(graded) AS graded, sum(supported) AS supported, sum(not_supported) AS not_supported,
  sum(restatement) AS restatement, round(sum(supported) / nullif(sum(graded), 0), 3) AS supported_share,
  sum(citing) AS citing, sum(citing_supported) AS citing_supported
FROM per_run GROUP BY 1 ORDER BY 1 DESC;
