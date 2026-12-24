# Patch 7 premise check: what in Orion's answers can disagree with live records?

Status: PROPOSAL. Nothing is built. Amends part 9 of `2026-12-17-orion-evolving-self-design.md` if Juniper says yes.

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
