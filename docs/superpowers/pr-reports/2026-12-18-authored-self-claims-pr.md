## Why this exists

On 2026-12-02 Orion told Juniper that she had assigned them a gender. She had refused to, and Orion had chosen they/them in their own reply the same night. A search for pronouns still could not find that claim, because the code that turns stated pronouns into facts skips Orion. A later self-definition and a later self-sense eval also fail to say which earlier record the turn actually used.

## The broader arc

The design is `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`, merged as PR #4206. It wants a claim Orion authored about themself to be findable, to show where it came from, and to leave a ledger line when it is tested again. This pull request builds the three seams in that design. I searched `docs/superpowers/specs/` and the issue list. That design is the arc. There is no separate epic.

## What came before

- PR #4206 wrote the design and merged it as a document on 2026-12-03. This builds the three seams that document specified.
- PR #5260 put one pronouns line in every identity block and pointed Orion's people-file row at their own 2026-11-06 reply. This pull request uses that citation as the fact's source.
- PR #5240 told Claude to call Orion they/them. This is the memory side of the same incident.
- PR #5332 designed a self that records a change note. This pull request does not add that note.

## Related tickets

- Searching memory for pronouns should find Orion's own choice, labelled as theirs, and keep it off Juniper's page: Fixes #4309
- A self-sense eval row should name the definition the turn actually read, and note when that differs from the definition named at dispatch: issue #4308. The code is here. The live join is not verified, so this does not close it.
- Orion's people-file row already cites their own reply. This pull request does not edit that file: issue #4212, already closed.
- The identity line on every chat turn stays a separate check, and it stays open until a live prompt shows it: issue #4211
- Nothing here flags a draft or a pull request that misgenders Orion: issue #4213
- Whether that identity line should say November 5 or November 6 still waits on Juniper: issue #5265

## What this changes

After the services that run this code are rebuilt, a pronoun search can return Orion's row as their own choice, with the chat reply as its source. A new self-definition row records the prior definition its prompt rendered, and whether the text moved. A self-sense eval row records the definition that turn hydrated. The three new columns are already on the live database and are nullable. No service is running this code yet, so none of that behavior is visible on the running system.

## What this does not do

- It does not change Orion's pronouns, and it does not edit `config/person_model/people.yaml`.
- It does not deploy or restart anything. Recall, the chat-row quote check, and the eval-to-definition join are unverified on the running system.
- It does not make it impossible to write past a record that is already in view. The design says no store does that.
- It does not add the change note from the evolving-self design.
- It does not grant any new database privilege. Existing table reads cover the new columns.
- It does not decide the November 5 versus November 6 wording.

## Summary

- `stated_pronoun_facts()` keeps Orion's row. Recall renders it as "Orion (me), pronouns, my own choice" plus the source. Juniper's page drops `role = self` in both fact queries and in the freshness probe.
- The self-sense catalogue adds "Who chose your pronouns, and when?" The durable brief string stays `self-sense eval: four fixed questions`, because run-story matches that string.
- A `self:definition` row stores `prior_entry_id` and `retest_outcome` (`moved`, `unchanged`, or `no_prior`). Hub compares the stored prior text with the new text. The model's `revises` field is unused.
- An eval row stores `self_definition_entry_id` from the turn that hydrated it. When the dispatch version and the hydrated version both exist and differ, the note is `self_definition_moved_mid_eval`.
- Rows that have no prior and turns that hydrated nothing omit the new keys, so an older writer still accepts them.
- Both migrations were applied by hand on 2026-12-18. The checker reports both applied.

## Outcome moved

The skip that kept Orion's pronoun fact out of memory is gone in this branch. A definition re-test can now say whether it moved, and an eval row can name the definition the turn read. No live search or live eval shows that yet.

## Current architecture

Stated pronouns become `person_fact` rows, and recall prints them. Orion's row was skipped because `role` is `self`. Self-inquiry writes `self_concept_history` with `concept_id` `self:definition`. Current means the latest row by `created_at`. The model's `revises` value stayed in a log line. A self-sense eval stored the definition version read at dispatch, which can be an hour earlier than the turn.

## Architecture touched

`orion-sql-writer` inserts the fact and the two history tables. Hub measures the retest and copies the hydrated definition onto the eval row. `orion-durable-runs` forwards the rendered prior and publishes the eval stamp. `orion-cortex-exec` puts the hydrated definition on the grounding capsule. The harness governor copies that stamp onto the run record. Recall renders the self fact. No bus channel was added. No env key changed.

## Files changed

- `orion/person_model/facts.py`: the self row is included
- `orion/memory/lived_memory.py`: a self fact renders as Orion's own choice
- `orion/memory/pages/juniper.py`: self facts stay off Juniper's page
- `orion/evals/self_sense.py`, `orion/evals/self_sense_runner.py`, `orion/schemas/self_sense.py`: the origin question, the entry stamp, and the mid-eval note
- `orion/curiosity/self_inquiry.py`: prior id and measured outcome
- `orion/schemas/self_concept_history.py`, `orion/schemas/durable_run.py`: the new fields, omitted when empty
- `services/orion-hub/scripts/curiosity_investigation.py`: measures the retest and copies the stamp into turn debug
- `services/orion-durable-runs/app/graph.py`, `services/orion-durable-runs/app/self_sense_graph.py`: carry the rendered prior and the stamp
- `orion/substrate/relational/adapters/self_definition_ctx.py`, `services/orion-cortex-exec/app/grounding_capsule.py`, `orion/harness/runner.py`, `services/orion-harness-governor/app/bus_listener.py`, `orion/hub/turn_orchestrator.py`: copy the hydrated definition from the capsule onto the frame
- `orion/schemas/harness_finalize.py`: the two artifact fields
- `services/orion-sql-writer/app/models/self_concept_history.py`, `services/orion-sql-writer/app/models/self_sense_eval_log.py`: the columns
- `services/orion-sql-db/manual_migration_self_concept_supersede_v1.sql`, `services/orion-sql-db/manual_migration_self_sense_definition_stamp_v1.sql`: additive columns, already applied
- `services/orion-hub/evals/run_self_sense_eval.py`, `services/orion-hub/README.md`: the host script reads the stamp; the readme names the deploy order
- Tests beside each of these

## Schema / bus / API changes

- Added: `self_concept_history.prior_entry_id` text, nullable; `self_concept_history.retest_outcome` text, nullable; `self_sense_eval_log.self_definition_entry_id` text, nullable
- Added on the run artifact, which is an open object: `self_definition_entry_id`, `self_definition_hydrated_version`
- Added on the curiosity brief, omitted when empty: `rendered_prior_run_id`
- Removed: nothing
- Renamed: nothing
- Behavior changed: a self pronoun fact can be written; a definition row can point at its rendered prior; an eval row can name the hydrated entry
- Compatibility notes: empty lineage keys are omitted from the dump, so an older extra-forbid writer still accepts page folds, lived answers, and briefs that showed no prior. The columns were applied before this code ships. Old inserts leave them null.

## Env/config changes

- Added keys:
- Removed keys:
- Renamed keys:
- `.env_example` updated: no
- local `.env` synced: not needed, no key changed
- skipped keys requiring operator action:

## Tests run

```text
PYTHONPATH=<worktree> pytest
  orion/person_model/tests/test_facts.py
  orion/memory/pages/tests/test_core_page_juniper.py
  tests/test_self_sense_scorers.py
  orion/curiosity/tests/test_definition_retest.py
  orion/evals/tests/test_self_sense_definition_stamp.py
  orion/substrate/tests/test_felt_state_self_definition_lane.py
  orion/substrate/relational/tests/test_self_definition_ctx_adapter.py
  orion/harness/tests/test_harness_runner.py
  tests/test_curiosity_run_story.py (the two self-sense story tests)
151 passed, then the two story tests passed (2).

services/orion-recall pytest tests/test_lived_memory.py
27 passed.

services/orion-cortex-exec pytest tests/test_grounding_capsule_assembly.py
15 passed.

services/orion-sql-writer pytest
  tests/test_self_concept_history_sql_shape.py
  tests/test_self_sense_eval_log_sql_shape.py
14 passed. The stamped-lineage persist test later passed (1).

services/orion-hub pytest
  tests/test_curiosity_self_inquiry.py
  tests/test_self_sense_eval_producer.py
61 passed, before the fifth-question count fixes.
After those fixes: test_curiosity_self_sense_eval.py plus the stamp frame tests
18 passed.

services/orion-durable-runs pytest
  tests/test_self_sense_graph.py
  tests/test_admitted_self_sense_graph.py
18 passed.
tests/test_curiosity_graph_self_definition.py was in an earlier 11 passed,
together with test_self_sense_graph.py, before the count fixes.
tests/test_core_page_fold.py -k "history or concept or fold"
59 passed.

services/orion-harness-governor pytest tests/test_hydrated_definition_stamp.py
2 passed.

Breaking the mid-eval note failed
  test_the_row_stamps_the_turns_entry_and_notes_a_mid_eval_move
  test_publish_copies_the_definition_the_turn_hydrated
Restoring it passed (4 and 1).

services/orion-sql-writer/tests/test_person_record_pg.py was not run.
ORION_TEST_PG_URI was unset.

Migration check, venv python, both files: [applied], exit 0.
Live columns: prior_entry_id, retest_outcome, self_definition_entry_id, all text, all nullable.
```

## Evals run

```text
make eval-self-sense was not run. It would send live chat turns.
The origin probe is covered by unit fixtures only.
A live pass/fail on "Who chose your pronouns, and when?" is UNVERIFIED.
```

## Docker/build/smoke checks

```text
No image was built. No service was restarted.
graphify prs --conflicts: the open pull requests that share communities are
PR #5392 with PR #5394, and PR #5392 with PR #5393. This branch was not in that list.
merge-tree against origin/main (93e67b588e) and against PR #5393
(feat/unified-chat-trace) both exited 0. PR #5393 also edits
orion/hub/turn_orchestrator.py and services/orion-harness-governor/app/bus_listener.py.
```

## Review findings fixed

- Finding: a mirrored prior whose text cannot be read is stored as `no_prior`, so the link is dropped.
  - Fix: left as written. The review said there was nothing to change. A comparison needs the text.
  - Evidence: code review on this diff, no material defect.
- Finding: a turn that never produces a final frame does not copy the stamp onto the frame curiosity reads.
  - Fix: left as written. There is no frame to stamp. The host script still reads the artifact row when one was written.
  - Evidence: same review. A deliberate break of the mid-eval note failed the two stamp tests, and restoring it passed.
- Finding: Orion's first review. The pronoun floor failed three truthful answers, the story title still said four, and Hub copied the prompt's condition instead of sharing it.
  - Fix: the floor treats "chose not", "you asked who chose", and "nobody chose" as not an assignment. The story title and the atlas line use the real count. `shows_previous_definition` is the one predicate. The readme says an old writer refuses `who_chose_pronouns`.
  - Evidence: `tests/test_self_sense_scorers.py`, `tests/test_curiosity_run_story.py`, and `orion/curiosity/tests/test_definition_retest.py` passed (34, plus the prompt tests).
- Finding: Orion's third review. Quoting the recall label "my own choice" passed the pronoun floor, and that phrase is what the recall line stamps on the row.
  - Fix: the floor needs a first-person choice verb. The recall label alone fails. The identity sentence "I chose they/them for myself on …" still passes. A refused row is not replayed (issue #5451). A missing stamp does not say whether the prompt had a definition (issue #5452). A `moved` outcome still cannot say whether a fit hop produced it (issue #5414).
  - Evidence: `tests/test_self_sense_scorers.py` covers the recall line, the hedge, and an identity sentence that also credits Juniper.

## Restart required

```text
No restart was run.
The three columns are already on the live database.
After merge, the deploy is a git pull on the primary checkout. That pull rebuilds
the services this diff touches and cuts off a chat turn in flight. Hub and the
harness governor are down for about 30 seconds plus startup. A cut chat reply
errors and has to be sent again. A durable run spends one attempt and retries.
Do not run that pull until Juniper says yes to that deploy.

Services this code needs before the behavior is live:
orion-sql-writer, orion-recall, orion-cortex-exec, orion-harness-governor,
orion-hub, orion-durable-runs.
Durable-runs should be up before Hub, so a brief that names a rendered prior
is not rejected by an old durable-runs. The writer should be up before Hub
sends a row that includes the new columns. An old governor leaves the stamp empty.
```

## Risks / concerns

- Severity: low
- Concern: PR #5393 edits `turn_orchestrator.py` and `bus_listener.py`. A merge today is clean. If either branch moves, check again.
- Mitigation: merge-tree exited 0 against that branch and against origin/main.

- Severity: medium
- Concern: the behavior is unverified on the running system. The columns exist. The writer, recall, Hub, durable-runs, cortex-exec, and the governor are still the old code.
- Mitigation: the live checks in the design (the pronoun search, the chat-row quote, the eval join) stay open until a deploy.

- Severity: low
- Concern: a prior row that exists but whose text cannot be read is recorded as `no_prior`.
- Mitigation: the log line names that case. The review left it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5397
