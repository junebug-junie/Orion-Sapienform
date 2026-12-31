## Why this exists

A search for pronouns still returns eight other people and not Orion. The self row is already in the database, and the line says it is Orion's own choice, but shorter pronoun rows fill the cap first. The same deploy left a definition retest that calls a character cut a move, and a failed writer that Hub still follows.

## The broader arc

Authored self-claims, written in `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`. The arc makes a claim Orion authored about themselves findable, labelled as theirs, and re-tested with a ledger line instead of a new integer. Three seams: emit the pronoun fact, record whether a re-tested definition moved, and stamp the eval with the definition that turn saw.

## What came before

PR #4206 (merged 2026-12-03) is the design only. It names the skip that kept Orion's own pronoun fact out of recall.
PR #5397 (merged 2026-12-18) built those three seams. This follows the holes that review and the first live search found after that merge.

## Related tickets

A search for the word pronouns still returns eight other people and not Orion. Fixes #5458.
A changed pronoun source leaves two live rows, and recall serves both. Fixes #5413.
A definition retest can read moved when only the 1200-character cap changed. Fixes #5414.
`no_prior` was stored when a prior was missing and when its text could not be read. Fixes #5415.
The mid-eval note can fire on a five-minute cache lag. Fixes #5416.
A fifth self-sense question shrinks each question's time share. Fixes #5417.
A refused self-definition row is not replayed, and a failed writer was still followed by Hub. This pull request does the writer half only. issue #5451.

## What this changes

A pronouns search can keep Orion's own fact when other people's shorter rows would have filled the cap. A new chat source for that fact retires the older authored row. A definition retest treats a mechanical character cut as unchanged, and an unreadable prior stays linked as `unreadable`. The mid-eval note fires only when a definition was written after the eval started. Five self-sense questions keep the same per-question time as four. If the writer fails, Hub and durable-runs do not start, and if a deferred migration then brings the writer back, those dependents are rebuilt too.

## What this does not do

It does not change the November date on the pronoun evidence. issue #5265 still waits on Juniper. It does not replay a refused self-definition or self-sense row out of the fallback log. issue #5451 stays open for that half. It does not add a note when the eval stamp is simply absent (issue #5452), and it does not add an Orion misgender check on a page (issue #4213). It does not run a live self-sense eval, so issue #4308 stays open until a real eval row joins the definition the turn hydrated. The live search still misses Orion until this is deployed. No chat was staged. The in-process self-sense fallback still gives each question the whole budget.

## Summary

- Recall reserves one `role=self` person fact when the query names its category, without dropping an episode to make room.
- Seeding an authored pronoun fact sets `removed_at` on the older authored pronoun row for that person. No unique index.
- A definition retest compares both sides after the same 1200-character fit. A row that exists with no text is `unreadable` and keeps `prior_entry_id`.
- `self_definition_moved_mid_eval` is written only when the hydrated version is newer than the dispatch version.
- `question_share_sec` divides by `min(count, 4)`, so five questions stay at the four-question share.
- A rebuild skips services whose `start_before` predecessor failed. After a deferred migration retries that predecessor successfully, the skipped services are rebuilt once, in queue order. A crashed predecessor check does not start the dependent.

## Outcome moved

`dig know "pronouns"` can return Orion's own fact when shorter rows would have filled the cap. That is design check 5. It is not verified on the running system. A definition ledger can tell a missing prior from an unreadable one, and a character cut is not recorded as a move. A failed writer no longer leaves Hub and durable-runs to start, and a writer that recovers on a deferred migration no longer leaves them on the old image while the script exits 0.

## Current architecture

PR #5397 already writes Orion's authored pronoun fact and labels it "my own choice". Recall ranks with BM25, keeps a lexical top 10, then a fit cap. The long self line loses to short "Name, pronouns: she/her" rows, so the top 10 never shows it. `fact_id` includes `source_ref`, and the insert is `ON CONFLICT DO NOTHING` on that primary key only, so a new chat source leaves the old row live. A definition retest compares stored text as stored. Hub treated an existing row with no text as not existing, and stored `no_prior` with a null link. The mid-eval note fired whenever the dispatch version and the hydrated version differed. The felt-state lane caches the definition for 300 seconds. Each self-sense question's timer is the brief timeout divided by the question count. The rebuild script starts `orion-sql-writer` before Hub and durable-runs, then keeps going after a failure. The only fallback replay is a full grammar queue.

## Architecture touched

- `services/orion-recall`: reserve one matching self person-fact inside the line cap, then the existing recheck.
- `services/orion-sql-writer`: retire the previous authored pronoun row inside `seed_stated_facts`.
- `orion/curiosity` and `services/orion-hub`: retest outcome, including `unreadable`.
- `orion/evals` and `services/orion-durable-runs`: mid-eval note and the question time share.
- `scripts/rebuild_services_from_git_diff.sh` and `scripts/rebuild_affected_services.py`: skip, then one recovery pass.

## Files changed

- `orion/memory/lived_memory.py`: a person fact carries `role`.
- `services/orion-recall/app/lived_memory.py`: reserve the matching self fact inside the cap.
- `services/orion-recall/tests/test_lived_memory.py`: category match, episode kept, pronouns search keeps the self row.
- `services/orion-sql-writer/app/person_record.py`: retire the older authored pronoun row.
- `services/orion-sql-writer/tests/test_pronoun_fact_supersede.py`: the older row goes, the clue and an ask answer stay.
- `orion/curiosity/self_inquiry.py`: cap compare, and `unreadable` keeps the link.
- `orion/curiosity/tests/test_definition_retest.py`: those two cases.
- `orion/schemas/self_concept_history.py`: `unreadable` on the outcome literal.
- `services/orion-hub/scripts/curiosity_investigation.py`: an existing row with no text is not treated as missing.
- `services/orion-hub/tests/test_curiosity_self_inquiry.py`: that finish stores `unreadable` and the prior id.
- `services/orion-hub/README.md`: the outcome words include `unreadable` and the cap.
- `orion/evals/self_sense_runner.py`: the mid-eval note only when the hydrated version is newer.
- `orion/evals/tests/test_self_sense_definition_stamp.py`: an older cached version does not note a move.
- `services/orion-durable-runs/app/self_sense_graph.py`: share divisor capped at 4.
- `services/orion-durable-runs/tests/test_self_sense_graph.py`: five questions stay at the four-question share.
- `scripts/rebuild_affected_services.py`: why a service must not start.
- `scripts/rebuild_services_from_git_diff.sh`: skip, then rebuild dependents after a recovered predecessor.
- `tests/scripts/test_rebuild_affected_services.py`: writer blocks Hub, pageindex blocks nobody.
- `tests/scripts/test_rebuild_services_from_git_diff.py`: skip, recovery, a failed retry, a crashed check.
- `docs/superpowers/pr-reports/2026-12-18-self-claims-followups.md`: this report.

## Schema / bus / API changes

- Added: the outcome word `unreadable` on `RetestOutcome`. No new column.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: Hub can publish `retest_outcome=unreadable` with `prior_entry_id` set. A writer that has not adopted the word refuses that row into `bus_fallback_log`. There is no CHECK on the column and no migration.
- Compatibility notes: deploy the writer before Hub publishes that word. The new rebuild skip covers a writer that fails in the same run. A Hub-only rebuild against an already-running old writer can still refuse the rare unreadable row.

## Env/config changes

- Added keys: no new keys
- Removed keys: no keys removed
- Renamed keys: no keys renamed
- `.env_example` updated: no
- local `.env` synced: not applicable, no key changed
- skipped keys requiring operator action: no keys

## Tests run

```text
services/orion-recall (PYTHONPATH=.:repo): pytest tests/test_lived_memory.py tests/test_lived_know_and_status.py
65 passed

services/orion-sql-writer: pytest tests/test_pronoun_fact_supersede.py
1 passed (sqlite datetime DeprecationWarning)

orion/curiosity/tests/test_definition_retest.py and orion/evals/tests/test_self_sense_definition_stamp.py
11 passed

services/orion-durable-runs: test_a_fifth_question_does_not_shrink_the_share_below_four and test_publish_copies_the_definition_the_turn_hydrated
2 passed

services/orion-hub: the four durable-finish retest tests, including test_an_unreadable_rendered_prior_keeps_the_link
4 passed

tests/scripts/test_rebuild_services_from_git_diff.py and tests/scripts/test_rebuild_affected_services.py
189 passed
```

## Evals run

```text
No self-sense eval was run. That eval spends a live GPU turn, and issue #4308 stays open until a real eval row joins the definition the turn hydrated. The pronoun floor in orion/evals/self_sense.py was not changed.
```

## Docker/build/smoke checks

```text
No image was built. No container was restarted. bash -n scripts/rebuild_services_from_git_diff.sh exited 0.
```

## Review findings fixed

- Finding: a skipped Hub stays on the old image after the writer's deferred-migration retry succeeds, and the script exits 0.
  - Fix: after that retry, rebuild skipped services that `blocked_by_predecessor` no longer rejects when given `FAILED` only. They are removed from `BLOCKED` before that pass, so a dependent is not treated as already down. Leftover skips fail the run.
  - Evidence: `test_a_skipped_dependent_rebuilds_after_the_predecessor_retry_succeeds` (Hub then mind, exit 0) and `test_a_skipped_dependent_stays_down_when_the_predecessor_retry_fails` (Hub not started, exit 1). Both passed inside the 189.
- Finding: a crashed predecessor check was discarded and the dependent started.
  - Fix: a non-zero exit records the service failed and does not start it.
  - Evidence: `test_a_predecessor_check_that_crashes_does_not_start_the_service` passed.
- Finding: the Hub readme still listed the retest outcomes without `unreadable`.
  - Fix: `services/orion-hub/README.md` names `unreadable`, the cap, and a missing row staying `no_prior`.
  - Evidence: the sentence in that file.

## Restart required

```text
No restart required from this branch. Nothing was deployed.
```

## Risks / concerns

- Severity: medium. The live pronouns search still misses Orion until this is deployed. Mitigation: issue #5458 stays the proof to re-run after deploy, with `ORION_DIG_RECALL_URL=http://127.0.0.1:8260`.
- Severity: low. A Hub rebuild against an already-running old writer can refuse one `unreadable` row into `bus_fallback_log`. Mitigation: same-run skip and recovery. Replay of refused rows is still issue #5451.
- Severity: low. issue #5265, the November date, is untouched on purpose.

## PR link

Opened as a draft. The GitHub description is this file.

## Keep-up run, 2026-12-18 (Orion's review round)

- Commit 4ef3bc5be5 and commit c1e40fb67d: `lived_trace` now names the row a reservation evicted (`own_claim_evicted`). It also names why the self-fact check could not run: `no_lexical_index`, `no_self_fact`, `self_fact_not_allowed` or `self_fact_no_lexical_score`.
- Two recall tests also fail on clean main at f66a57d31a: `test_recall_policy_harness` and `test_recall_vector_amputation`. Issue #3569 tracks them. On this branch the recall suite is 2 failed, 797 passed, 1 skipped.
- New tickets: issue #5491 (a self-sense deadline would throw away the answers in hand; no live run has a deadline today) and issue #5492 (a hand deploy of Hub alone can run ahead of orion-sql-writer).
