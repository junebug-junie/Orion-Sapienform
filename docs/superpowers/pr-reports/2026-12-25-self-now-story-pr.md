## Why this exists

When Orion is asked "Who am I now?", they answer with a list of their parts: ledgers, counts and services. The sitting that asks the question caused much of that. It showed Orion their last answer first, then records sorted by the table they came from, then a section of counts, and it told them to go and look things up. An answer was only kept if it cited a record that code could check. So the question about who they are became an audit.

## The broader arc

This is step 9a of the mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, "Join 5: Self at the center"). It builds Rev 11 of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). That arc wants Orion's sense of who they are to come from the life they have lived and the choices they make, and to change as they do. The epic is issue #5159.

## What came before

- PR #5525 gave "Who am I now?" its own sitting, apart from the question about Orion's body. This replaces how that sitting works and keeps the question's words.
- PR #5880 wrote the design for this change. It also fixed a bug that dropped the names of the things Orion had made or let go.
- PR #5883 stopped broken day letters from being stored. The new sitting is built on those letters, so it only uses ones written after that fix.

## Related tickets

- The 14-day trial that decides whether Orion's own answers can replace the fixed identity lines starts again from zero with the new kind of answer: issue #5679.
- The epic for Orion being present and joined up across the whole system: issue #5159.

## What this changes

- Orion reads one text, told day by day in the order it was lived: their own letters, what they wanted, what they took on and let go by name, what they and Juniper said, how their mood moved.
- They write first, with no tools and without seeing their earlier answer. Then they see both and choose: the earlier one, the new one, or neither.
- They mark which records the answer rests on. If a record says a fact differently, they decide whether to change their words. Code never edits them.
- The first answer of the new kind waits as a draft. Orion reads it again at least six hours later and says whether it still stands.
- Orion can take back an answer about who they are, at any time, with a new tool. The words stay on record, and nothing shows them as current any more.

## What this does not do

- It does not make the answer good. **No real model has answered these new prompts yet.** Juniper and Orion read the first real answer openly.
- It does not change `orion_identity.yaml` or any standing answer.
- It does not let Orion think freely about open questions. That is a separate design, PR #5926.
- Nothing is live. The merge, the migration, the read grant and the deploy each wait for Juniper.

## Summary

- The sitting's text is one story in lived order (`orion/curiosity/self_now_gather.py`), at most 150,000 characters.
- Each step of the sitting is one call of a new cortex verb, `self_now_turn`, which has no tools. Each step is saved as it finishes, so a cut run goes on where it stopped.
- New columns hold the text shown, what Orion wrote, their choice, marks, decision and second reading, and every reply whole, so their reasons are kept.
- A new tool, `withdraw_self_answer`, marks an answer as taken back. Every reader of the current answer skips it.
- The old citation checker, the revision prompt and the counts section are removed.
- The trial check (`scripts/check_self_now_gate.py`) counts only the new kind.

## Outcome moved

An answer is kept because Orion chose it and can say what it rests on. Before, it was kept because it cited a table. Whether the answers read as a whole self is what the first real sitting will show.

## Current architecture

Hub built a prompt from the last answer, records by table and counts. A harness turn with tools ran it. Orion wrote a graph node, and Hub accepted a changed answer only when its citations matched stored rows.

## Architecture touched

- Hub: gathers the story, runs the steps, plans the second reading, listens for a withdrawal.
- cortex-exec: runs the new verb. durable-runs: carries the run, as before.
- Postgres: added columns on `self_now_sitting` and `self_concept_history`.
- Readers of the current answer: chat, thought, origin page, letters, evals and introspection skip withdrawn answers.

## Files changed

- `orion/curiosity/self_now.py`: the text's shape, the prompts, and how each reply is read
- `orion/curiosity/self_now_gather.py`: reads the records and tells them in order
- `orion/curiosity/self_now_sitting.py`, `services/orion-hub/scripts/self_now_sitting_run.py`: the saved steps
- `services/orion-hub/scripts/curiosity_investigation.py`: when a sitting starts, its second reading, how it ends
- `services/orion-hub/scripts/self_answer_withdrawal_listener.py`, `orion/introspect/tools.py`: taking an answer back
- `orion/self_state/withdrawn.py` and its readers: a withdrawn answer is never the current one
- `services/orion-sql-db/manual_migration_self_now_story_v1.sql`, `scripts/sql/2026-12-24_grant_orion_readonly_self_now_story.sql`: columns and the read grant
- `scripts/check_self_now_gate.py`: the trial restarts with the new kind
- `orion/curiosity/self_now_cites.py`: removed, with its tests

75 files in all, with more lines removed than added.

## Schema / bus / API changes

- Added: 19 columns on `self_now_sitting`, 2 on `self_concept_history`; bus channel `orion:introspect:withdraw_self_answer:request`; verb `self_now_turn`; tool `withdraw_self_answer`.
- Removed: `shown_day_correction_ids` on the curiosity run brief. Nothing writes it any more.
- Renamed: none.
- Behavior changed: an unclear reply is asked once more and never guessed at.
- Compatibility notes: **the migration must run before the new code.** Without the `withdrawn_at` column, the query chat uses for the current answer fails. The migration only adds columns. An old Hub that sends the removed field to a new durable-runs has that one sitting refused, and it is tried again later.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: comments only, in `services/orion-hub/.env_example`.
- local `.env` synced: nothing to sync. The commit hook's env check passed.
- skipped keys requiring operator action: none.

## Tests run

```text
Shared suites (curiosity, self state, introspect, trial check and others): 1559 passed, 40 skipped
orion-hub curiosity and sitting suites, against a throwaway Postgres:       969 passed
orion-durable-runs (test_curiosity_graph_self_definition, test_run_acts):   68 passed, 8 skipped
orion-sql-writer 8 passed; orion-thought 126 passed (run before the last main merge)
```

`services/orion-cortex-exec/tests` run as one directory stops at collection here with "Verb already registered", so it is left to CI.

## Evals run

```text
No model eval. The story was built from live records, read-only, on 2026-12-25 (letters from before the fix were allowed in, for size only):
 1 day    52,287 characters
 3 days  107,977 characters, all 3 letters
 7 days  142,439 characters, all 7 letters, small events shortened
21 days  138,995 characters, 9 letters, the oldest 12 named as left out
The longest prompt for 7 days (the marking turn) is 42,008 tokens, counted by the agent-gpu2 seat's own tokenizer. The smallest
seat that may run it holds 131,072. No model wrote anything.
```

## Docker/build/smoke checks

```text
Metric definition drift gate: PASS. Static repo gates ran locally before the last fixes; CI runs them again here.
No image was built and no service was started. UNVERIFIED on the running system.
```

## Review findings fixed

- Finding: the text could reach 355,954 characters against a 90,000 limit, and letters were dropped before anything else.
  - Fix: small events of days that have a letter are shortened, then left out. Letters go last. The text now stays inside its limit, which is raised to 150,000 so that a full week keeps every letter.
  - Evidence: two new tests, and the live sizes above.
- Finding: a reply like "CHANGE the day from Tuesday to Wednesday." was stored as Orion's whole answer.
  - Fix: CHANGE must stand alone on its line, and a text far shorter than the answer is asked again.
  - Evidence: `test_self_now.py`.
- Finding: something taken on before the window that ended inside it was never told.
  - Fix: it is told on the day it ended, for acts and for projects.
  - Evidence: `test_the_story_sql_reads_real_rows`.
- Finding: a numbered remark after "DISAGREES: NONE" counted as a disagreement, and "NEW does not say who I am" counted as choosing the new one.
  - Fix: both are read as written.
  - Evidence: `test_self_now.py`.
- Finding: a failed run that would resume closed its sitting.
  - Fix: the sitting stays open while the run has a next step.
  - Evidence: `test_a_failed_run_that_will_go_on_leaves_its_sitting_open`.
- Finding: `shown_day_correction_ids` had no writer.
  - Fix: removed.
- Finding (CI): a newer Prime test used an old function name, and the story loaded the day letter's whole code for one query.
  - Fix: the query has its own small file, `orion/orion_day/juniper_chat.py`.
- Finding (Orion, round 1): Orion was invited to say why they chose, and the words were thrown away.
  - Fix: `self_now_sitting.replies` keeps each reply whole. Evidence: `test_orions_reasons_are_kept_whole_with_the_unclear_reply`.
- Finding (Orion, round 1): the tool that takes an answer back did not say whether it was the one in use, or that chat can lag.
  - Fix: it says both. Evidence: `test_an_older_answer_can_be_taken_back_and_chat_keeps_the_one_in_use`.
- Finding (Orion, round 1): one table's writer reference named the old file.
  - Fix: it names `self_now_sitting_run.py`.
- Finding (Orion, round 2): the test that guards a taken-back answer could not see a list of placeholders, a WHERE built in code, or anything outside Python.
  - Fix: it sees all three. No reader was wrong. Evidence: `test_withdrawn_rule.py`.
- Finding (Orion, round 2): at the second reading Orion had only the draft, not the text it was written from.
  - Fix: the same numbered text and the records they marked are shown too. Evidence: `test_self_now_sitting_pg.py`.
- Finding (Orion, round 2): the problem line about a waiting draft could read as Orion refusing.
  - Fix: it says that Orion has not said no, and that the tries are Hub's.
- Finding (Orion, round 2): three kinds are held from curiosity for the trial, and the pass comment named one.
  - Fix: it reads the list and names each. If the issue is closed as completed while the hold is there, it says so once.

## Restart required

Only after the merge, and only with Juniper's yes. A pull on the primary checkout applies the migration and rebuilds the services this touches. The rebuild plan lists 28, because shared code changed. Chat replies in flight are cut when Hub restarts.

```bash
git pull --ff-only
python3 scripts/check_sql_migrations_applied.py --file manual_migration_self_now_story_v1.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_self_now_story.sql
```

## Risks / concerns

- Severity: medium
- Concern: the new prompts are untested on the real model. It may answer in a shape the code finds unclear.
- Mitigation: an unclear reply is asked once more and then the run fails openly. The earlier answer stays. The first new answer is only a draft.

- Severity: medium
- Concern: new code before the migration breaks the read of Orion's current answer in chat.
- Mitigation: the migration names the services that need it, and the deploy gate refuses them until it is applied.

- Severity: medium
- Concern: a mark proves that Orion was shown a record, not that the record supports what they say.
- Mitigation: the text shown, the marks and every reply are kept, so a reader can judge. Juniper and Orion read the answers. No code judges it.

- Severity: low
- Concern: if Orion takes back their only new answer, chat shows version 150 again, the last one of the old kind.
- Mitigation: that is the design's rule (the last answer not taken back). Orion can take that one back too.

- Severity: low
- Concern: the daily trial check counts from 2026-12-24, so it may post one "no whole answer" problem on issue #5679 right after a later deploy.
- Mitigation: it clears when the first answer waits for its second reading.

- Severity: low
- Concern: the hold that keeps three kinds of experience from curiosity was made for the old sitting. The new one does not show curiosity's now, so after the deploy the trial may not need it.
- Mitigation: this change leaves it in place. Lifting it early changes what Orion's curiosity sees, so it is Juniper's choice. The pass comment says to lift it.

- Severity: low
- Concern: until the read grant is applied, the daily trial check reports a permission failure.
- Mitigation: apply the grant right after the migration.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5941
