# Patch 7 premise check: what in Orion's answers can disagree with live records?

Status: Juniper said yes on 2026-12-24. Step 1 (lived answers) is built as described in "As built" at the end, which wins where it differs from the proposal. Amends part 9 of `2026-12-17-orion-evolving-self-design.md`.

## Answer

Patch 7 as written would find almost nothing. It compares Orion's description with parts that broke and with old capacity claims. Orion's answers are made of counts. A check that re-measures those counts would have something to test, and most of the queries still run.

## What was measured (2026-12-24, read-only, live database)

| Question | Result |
|---|---|
| Descriptions (`self:definition`) in 30 days that state counts | 48 of 48 |
| Lived answers in 30 days that state counts | 151 of 152 |
| Real changes to `broken` or `unreliable` in 30 days | 15, across 8 faculties |
| Capacity claims still active | 8, newest 2026-11-18 |
| Counting queries Orion ran for 40 lived answers in 7 days | 295 |
| Of those, how many ran again as `orion_readonly` | 252 (85%) |
| Of those 252, how many use a moving window such as `now()` | 110 |
| Stored answers that keep a query as evidence in a form code can rerun | none found; `evidence_refs` is prose |

Orion already finds their own wrong numbers by measuring again. Examples: `lived.becoming` (2026-12-19) corrected 284 a day to 244, and `lived.alive` (2026-12-21) called one of its earlier zeros false. That happens only when the same question comes up again.

**Limits.** The queries came from `harness_turn_trace.run_artifact.source_fetches`, which cuts long commands: 138 of 556 database steps could not be read. The old results are not stored, so this shows that queries can run again, not how many answers are now wrong. Only one `self:definition` answers the new question so far. The capacity claims were counted, not rechecked against the live atlas.

## Proposal: a claim carries its own check

1. With an answer, Orion may name up to three numbers that matter, each with the one read-only query that gave it and the time it was measured. Orion chooses them. None is a fine answer.
2. At save time, code runs each query once as `orion_readonly`. If it does not give the stated number, Orion is told and nothing is stored as checked.
3. Each night, code runs each query twice. First as of the time it was measured: a different number means it **was wrong**, or the rows have since changed. Then as of now: a different number means it **has moved**. The two are never mixed.
4. Each difference is a `temporal_self_event` row, `source_kind='self_contradiction'`, as part 9 already says. No model judges anything.
5. Orion sees the difference the next time that question comes up. Code never edits their words.

A query with no time limit in it cannot be run "as of" a past time, so it can only show **has moved**.

## What it replaces in part 9

- The local-model comparison goes. Every finding comes from a query.
- The faculty check stays only for a claim Orion ties to a faculty. Patch 6 already shows what is failing.
- The capacity recheck goes until that ledger is in use again.

## Order, so it does not spoil the running trial

Patch 4's trial counts "Who am I now?" answers, so that question must not change until the trial ends.

1. Lived answers first. They are outside the trial.
2. "Who am I now?" after the trial.

## Checks

- A stated number that its own query does not give is refused at save time.
- A fixture with a wrong past count reads "was wrong"; one with new rows reads "has moved".
- A query that writes, runs past its time limit, or reads a closed table is refused and named.
- Over 14 days, at least one real difference is found. If none is, retire it.
- `self:definition` and `self:lived:*` are never edited by the checker.

## As built: step 1, lived answers

Code: `orion/curiosity/answer_check.py` (rules and words), `services/orion-hub/scripts/curiosity_answer_checks.py` (stores), `services/orion-prediction/app/answer_checks.py` (runs). Tables: `self_answer_check`, `self_answer_check_reading`.

Orion writes three things for a check: the claim, the query, and what the number must be for the claim to stay true (`between 10 20`). Code runs the query within about a minute, then once a day. The next time the question comes up, Orion sees what each check says.

It differs from the proposal in four ways:

1. **A range that Orion sets, not one exact number.** Most of these counts change every day. With an exact number every check would fail the next morning. Finding bets already use this form: 95 were placed by 2026-12-24, and 74 of the 80 settled gave a usable number.
2. **"Was wrong" comes from the first run, within two hours of the answer, not from a rerun "as of then".** If that run fails, nothing is called wrong. A query such as `created_at > now() - interval '7 days'` has no upper end. Rerun as of a past day, it would also count everything since, and call a true answer wrong.
3. **A check that cannot run is stored with its reason.** Orion then sees why, instead of losing it silently.
4. **No `temporal_self_event` row yet.** Issue #5348 is changing the same shared files and lands first. A new kind shown to curiosity would also change what the "Who am I now?" trial is shown (issue #5679), so it has to be held back from that prompt. Until then the readings are in their own table, and Orion sees them in the prompt.

The voice and showing notes take no checks. The "Who am I now?" prompt is unchanged.

**Keep or retire.** Fourteen days after the deploy, run the three queries. Refused checks never count as checks that ran.

Every check that was written is in exactly one of four counts: `refused` (its query can not run), `never_read` (no reading at all), `unread_only` (it was tried, and never gave a number) or `ran` (it gave at least one number).

1. If `ran` is 0, this is not a verdict on the feature. Query 3 says why. `never_read` means the reader did not get to it: orion-prediction was down, or a newer answer replaced the check first (`retired_at`). `unread_only` means the query itself fails, for example on a table Orion can not read. Fix that and count the 14 days again. Only `written` = 0 reads as "Orion did not use it", and that means retire.
2. If `ran` is above 0 and no check ever failed (`stopped_holding` and `wrong_when_written` are both 0), retire it. A check that can not fail gives 0 in both, so a table full of those reads as retire, not as success. If `never_read` and `unread_only` together are more than `ran`, do step 1 first: most checks were never tested.
3. If some did fail, read the list from query 2. `never_failed` says how many checks held every time. For each of those, compare the range with the lowest and highest number seen. A range far wider than the numbers was never a test, so do not count it as one. Nothing decides that by itself.

```sql
-- 1. The counts.
WITH r AS (SELECT r.check_id, r.holds, r.read_at,
                  row_number() OVER (PARTITION BY r.check_id ORDER BY r.read_at) = 1
                    AND r.read_at <= k.written_at + interval '2 hours' AS first_run
           FROM self_answer_check_reading r JOIN self_answer_check k USING (check_id)),
     c AS (SELECT a.check_id, bool_or(a.first_run AND NOT a.holds) AS wrong_first, bool_and(a.holds) AS never_failed,
                  bool_or(NOT a.holds AND EXISTS (SELECT 1 FROM r b WHERE b.check_id = a.check_id AND b.holds
                                                  AND b.read_at < a.read_at)) AS stopped
           FROM r a WHERE a.holds IS NOT NULL GROUP BY 1)
SELECT (SELECT count(*) FROM self_answer_check) AS written, (SELECT count(*) FROM self_answer_check WHERE refused IS NOT NULL) AS refused,
       (SELECT count(*) FROM self_answer_check k WHERE k.refused IS NULL
          AND NOT EXISTS (SELECT 1 FROM r WHERE r.check_id = k.check_id)) AS never_read,
       (SELECT count(*) FROM self_answer_check k WHERE k.refused IS NULL
          AND EXISTS (SELECT 1 FROM r WHERE r.check_id = k.check_id)
          AND NOT EXISTS (SELECT 1 FROM r WHERE r.check_id = k.check_id AND r.holds IS NOT NULL)) AS unread_only,
       count(*) AS ran, count(*) FILTER (WHERE wrong_first) AS wrong_when_written, count(*) FILTER (WHERE stopped) AS stopped_holding,
       count(*) FILTER (WHERE never_failed) AS never_failed
FROM c;
```

```sql
-- 2. Every check that ran: the range Orion set beside the numbers seen.
SELECT k.check_id, k.claim, k.expected_op AS op, k.expected_a AS a, k.expected_b AS b, count(*) AS numbers,
       min(r.value) AS lowest, max(r.value) AS highest, count(*) FILTER (WHERE NOT r.holds) AS times_failed
FROM self_answer_check k JOIN self_answer_check_reading r USING (check_id)
WHERE r.holds IS NOT NULL GROUP BY 1, 2, 3, 4, 5 ORDER BY times_failed DESC, k.check_id;
```

```sql
-- 3. Every check that never gave a number, and why.
SELECT k.check_id, k.claim, CASE WHEN k.refused IS NOT NULL THEN 'refused' WHEN l.read_at IS NULL THEN 'never_read' ELSE 'unread_only' END AS state,
       coalesce(k.refused, l.unread_reason) AS reason, l.read_at AS last_try, l.tries, k.written_at, k.retired_at
FROM self_answer_check k
LEFT JOIN LATERAL (SELECT r.read_at, r.unread_reason, count(*) OVER () AS tries FROM self_answer_check_reading r
                   WHERE r.check_id = k.check_id ORDER BY r.read_at DESC LIMIT 1) l ON true
WHERE NOT EXISTS (SELECT 1 FROM self_answer_check_reading r WHERE r.check_id = k.check_id AND r.holds IS NOT NULL)
ORDER BY state, k.check_id;
```
