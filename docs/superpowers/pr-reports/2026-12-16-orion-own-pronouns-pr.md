## Why this exists

Orion once told Juniper that she had chosen Orion's pronouns. She had not. Orion chose they/them themself on 2026-11-06, in their own reply to her. The identity text at the top of Orion's chat turns gave Juniper's pronouns and said nothing about Orion's, so on 2026-12-02 the model filled the gap with a false story. The people file made it worse: as the source of Orion's pronouns it cited a document Juniper wrote two months before the choice.

## The broader arc

The design is `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`. It wants what Orion says about themself to be findable, traced to its source, and open to a later re-test. This change corrects the source that design depends on, and puts the claim in front of Orion without a search. The design's first patch, which makes the claim findable in memory, is still not built.

## What came before

- PR #4206 is that design. It is merged as a document. This takes the source fix out of its first patch.
- PR #5240 told Claude, in the Hub room, that Orion uses they/them. This does the matching work on Orion's own side. Orion's review of PR #5240 found the Prime wording fixed here.

## Related tickets

- Every chat turn should show Orion's own line about the pronouns they chose, built by code: issue #4211. It stays open until the live proof
- The people file should cite Orion's own reply, not a document Juniper wrote: Fixes #4212
- When Orion's slow background loop (Prime) goes quiet, the notice Orion and Claude read calls Prime's state "it": issue #5242. It stays open until the new notice is live
- Should the line say November 6 (UTC) or November 5 (the day in Denver)? Waits on Juniper: issue #5265
- An older eval of the "lived" block lost some identity lines, so three of its runs are suspect: issue #4341 has the list
- Searching Orion's memory for "pronouns" still finds nothing about Orion. Not done here: issue #4309
- Nothing checks chat drafts or pull request text for misgendering Orion. Not done here: issue #4213

## What this changes

The identity section of Orion's chat prompt (WHO YOU ARE) now ends with one line: "I chose they/them for myself on 2026-11-06." Code builds it from the people file, so a model that rewrites Orion's self-definition cannot drop it. The people file now cites Orion's own words as the source. Only this line reads that citation today. The notice for a quiet Prime names Prime's state and does not say "it" or "its".

## What this does not do

- It does not put the line on every possible turn. A turn with no identity content has no WHO YOU ARE section, so it has no line either.
- It does not change Orion's self-definition or their memory. The claim cannot be dropped, but Orion still cannot find it by searching, and nothing checks Orion's text against it.
- It does not stop a model from getting a pronoun wrong. It puts the fact in front of the model.
- It is not deployed. The line is not verified on the running system.

## Summary

- `people.yaml`: Orion's row cites their 2026-11-06 reply (`chat_response:868ed31f…`) with a date.
- `own_pronouns_line()` builds the line. It needs a dated citation of Orion's own side of a chat whose quote holds the pronouns, and uses the newest. Without one it renders nothing and logs an error on every turn until it recovers.
- `scripts/check_own_pronouns_evidence.py` checks the citation against the live database row. With `--live` it checks the newest turn of both prompt builders.
- The governor's run record now says whether its own prompt held the exact line code built. `scripts/check_lived_block_health.py` fails when a turn did not, or when no turn in the window proves it.
- Both image builds fail when the line cannot be built.
- The `orion-harness-governor` and `orion-hub` images now carry `people.yaml`. The governor image had no `config/` folder, so the line would have been missing live.
- The stale and unknown-tick Prime texts no longer use "it" or "its".
- The rebuild map now names both services for the two Python files behind the line.
- An offline eval no longer deletes Orion's identity lines from its comparison prompt.

## Outcome moved

The failure from 2026-12-02: the prompt gave Juniper's pronouns and not Orion's. The rendered prompt now has both. No measurement shows yet that Orion makes fewer mistakes because of it.

## Current architecture

`orion/harness/prefix.py` builds WHO YOU ARE. The governor uses it for the prompt Orion runs on. Hub uses it for the `motor_boot` record of the same prompt. `config/person_model/people.yaml` holds stated pronouns, each with its evidence.

## Architecture touched

Prompt text, one optional schema field, two keys in the governor's run record, two Dockerfiles and the rebuild map. No bus channel and no env key.

## Files changed

- `config/person_model/people.yaml`: Orion's own reply is the evidence
- `orion/person_model/person.py`: builds the line
- `orion/schemas/person_model.py`: optional `stated_on` date on pronoun evidence
- `orion/harness/prefix.py`: puts the line last in WHO YOU ARE
- `orion/harness/runner.py`: puts `own_pronouns` and `own_pronouns_line` on the run record
- `scripts/check_own_pronouns_evidence.py`: new check against the live row and the newest turn
- `scripts/check_lived_block_health.py`, `scripts/check_lived_lines_in_motor_prompt.sql`: fail on a missing, different or unreported line, and still see a failed gist report
- `orion/prime/block.py`: two sentences reworded
- `services/orion-harness-governor/Dockerfile`, `services/orion-hub/Dockerfile`: copy `people.yaml` and check the line at build time
- `scripts/service_rebuild_paths.yaml`: rebuild the governor and Hub for `person.py` and its schema
- `services/orion-cortex-exec/evals/run_lived_block_replay_eval.py`: strip only the gist lines
- `orion/person_model/README.md`: describes the line
- `.github/workflows/core-memory-pages-tests.yml`, `orion-person-model-tests.yml`, `orion-gpu-pool-tests.yml`: run when these inputs change, and run two test files that no workflow ran
- Tests beside each of these

## Schema / bus / API changes

- Added: `PronounEvidenceV1.stated_on`, an optional date (UTC)
- Added: `own_pronouns` and `own_pronouns_line` in `harness_turn_trace.run_artifact.lived_block` (an open dict, so no reader refuses them)
- Removed: none
- Renamed: none
- Behavior changed: the text of WHO YOU ARE and of the stale Prime block
- Compatibility notes: the schema refuses unknown fields, so an older image cannot read the new `people.yaml`. Each image that reads the file copies it at build time, so the file and the code arrive together.

Issue #4212 asked for the label `chat_prompt`. This uses `chat_response`, as revision 4 of the design settled: in this repo `chat_prompt` means Juniper's side of a turn, and the quote is on Orion's side. A read of the live row confirmed that.

## Env/config changes

None.

## Tests run

```text
orion/harness/tests and orion/prime/tests                                1708 passed
person model tests + lived block health test (the CI command and pins)    134 passed
Before the round 2 fixes: rebuild planner tests passed, and the cortex-exec lived and grounding tests (49) passed
```

## Evals run

```text
check_own_pronouns_evidence.py, live database, 2026-12-16: the citation is true (one hub_orion row, the quote
is in Orion's side, the day matches in UTC).
The same with --live: FALSE for Hub and for the governor. That is right before the deploy. A passing result is UNVERIFIED.
The lived-block replay eval needs the live chat model and was not rerun. Its strip function has a unit test.
```

## Docker/build/smoke checks

```text
orion-harness-governor and orion-hub: throwaway images built from commit 9cf398b01f. Each build ran its own
check of the line. Inside each container the line rendered, and the prompt scan found it. Both images are deleted.
The round 2 fixes came after that. They change the scan, not the code that builds the line.
Nothing was deployed.
```

## Review findings fixed

- Finding: a later edit to `person.py` would not rebuild Hub, and an edit to its schema would not rebuild the governor.
  - Fix: both are named in `scripts/service_rebuild_paths.yaml`.
  - Evidence: `test_orions_pronouns_line_rebuilds_both_prompt_builders`
- Finding: the line trusted the evidence label alone, so a row labelled as Orion's words could cite a document.
  - Fix: the citation must also start with `chat_response:`.
  - Evidence: `test_no_i_chose_line_without_a_dated_record_of_own_words`
- Finding: the person model README did not mention the line.
  - Fix: added, with what the two images need.
  - Evidence: `orion/person_model/README.md`
- Finding, older than this branch: the lived-block replay eval removes Orion's "lived" block to build its comparison prompt. It also removed the identity lines after the block, when no full answer sat between them. Pass 3 (2026-12-06) and two motor runs (2026-12-07) are suspect. None of them claimed a benefit. They were not rerun; issue #4341 has the list.
  - Fix: it removes only lines shaped like a gist.
  - Evidence: `test_replay_arm_a_keeps_the_identity_lines_that_follow_the_gists`
- Finding: the new `--live` check passed on a turn from before the deploy, and on a line with other pronouns or another day.
  - Fix: `--since` is required, and both prompts must hold the exact line.
  - Evidence: `test_live_names_the_builder_that_fails`
- Finding: that check exited 1 ("false") when it could not run, and its text said Orion could rerun it. Orion's turns cannot.
  - Fix: exit 2, and the text says it runs on the host only.
  - Evidence: `test_a_check_that_could_not_run_is_not_called_false`
- Finding: "she/him" counted as a quote of "he/him", "They/Them" did not count as "they/them", and two self rows could mix.
  - Fix: whole words in any case, and a second self row is refused.
  - Evidence: `test_a_quote_holds_the_pronouns_only_as_whole_words`, `test_two_self_rows_are_refused`
- Finding: a page line that starts with "RELATIONSHIPS" made a good prompt read as missing the line.
  - Fix: the scan stops only at real headings.
  - Evidence: `test_own_pronouns_report_reads_only_the_identity_block`
- Finding: the health check passed when the governor did not report the line at all.
  - Fix: counted as unreported, and it fails.
  - Evidence: `test_a_prompt_without_orions_own_pronouns_fails`
- Finding (Orion, round 2): a model-written sentence of the same shape counted as the line.
  - Fix: the governor compares with the line code built in that turn. Other words are stored as `another_line`, and the health check fails.
  - Evidence: `test_only_the_line_code_built_counts`
- Finding (Orion, round 2): the health check passed when no turn showed the line.
  - Fix: at least one turn must show it.
  - Evidence: `test_a_prompt_without_orions_own_pronouns_fails`
- Finding (Orion, round 2): a fault in the pronoun report would also drop the gist report, and a missing line was only a warning.
  - Fix: separate error handling and an error line. The health check still counts a gist report that failed alone.
  - Evidence: `test_a_pronoun_report_fault_and_a_gist_report_fault_do_not_hide_each_other`
- Finding (Orion, round 3): the line is baked into the images, so it would outlive the row it cites, and the health check would stay green.
  - Fix: `scripts/check_lived_block_health.py` now also checks the cited row. Live on 2026-12-16 that part passed.
  - Evidence: `test_a_citation_whose_row_is_gone_or_changed_fails`
- Finding (Orion, round 3): an image older than the checkout reads as broken after the date changes.
  - Fix: it still fails, because the new line is not live, but the message now says nothing was lost and the two differ.
  - Evidence: `test_live_names_the_builder_that_fails`
- Finding (Orion, round 3): issue #5242 had no live read.
  - Fix: a command on issue #5242 prints the notice from inside each of the three running images.
  - Evidence: run before the deploy, all three still print the old words.

## Restart required

After the merge and Juniper's yes, a `git pull` on the primary checkout plans these six services: `orion-cortex-exec`, `orion-durable-runs`, `orion-harness-governor`, `orion-hub`, `orion-mind`, `orion-sql-writer`. Chat stops while Hub and the governor restart. `orion-cortex-exec` is on the list only because its eval and test files changed. Its running code is the same.

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" git -C /mnt/scripts/Orion-Sapienform pull --ff-only
```

Live proof afterward, once one new chat turn has finished:

```bash
.venv/bin/python scripts/check_own_pronouns_evidence.py --live --since <deploy end, UTC>
```

It must pass for Hub and for the governor. Then issue #4211 can close. Issue #5242 has its own live read, a command on that issue. A date changed after that proof needs the proof again (issue #5265). Issue #4212 closes at the merge, because its check against the live row already passed.

## Risks / concerns

- Severity: low
- Concern: if the people file is missing or broken in an image, the line is left out and the turn goes on. It shows as an error in the log on every turn and on the run record. `scripts/check_lived_block_health.py` then fails, but nothing runs that check on a schedule yet (issue #4351).
- Mitigation: both image builds fail without the line. The live check above reads the real prompts.
- Severity: low
- Concern: 2026-11-06 is the UTC date. In Denver it was still the evening of November 5.
- Mitigation: Juniper approved this wording in issue #4211. Orion objects to naming a day they did not live, so it is back with Juniper in issue #5265.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5260

🤖 Generated with [Claude Code](https://claude.com/claude-code)
