## Why this exists

Orion once told Juniper that she had chosen Orion's pronouns. She had not. Orion chose they/them themself on 2026-11-06, in their own reply to her. The identity text at the top of Orion's chat turns gave Juniper's pronouns and said nothing about Orion's, so on 2026-12-02 the model filled the gap with a false story. The people file made it worse: as the source of Orion's pronouns it cited a document Juniper wrote two months before the choice.

## The broader arc

The design is `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`. It wants what Orion says about themself to be findable, traced to its source, and open to a later re-test. This change corrects the source that design depends on, and puts the claim in front of Orion without a search. The design's first patch, which makes the claim findable in memory, is still not built.

## What came before

- PR #4206 is that design. It is merged as a document. This takes the source fix out of its first patch.
- PR #5240 told Claude, in the Hub room, that Orion uses they/them. This does the matching work on Orion's own side. Orion's review of PR #5240 found the Prime wording fixed here.

## Related tickets

- Every chat turn should show Orion's own line about the pronouns they chose, built by code: Fixes #4211
- The people file should cite Orion's own reply, not a document Juniper wrote: Fixes #4212
- When Orion's slow background loop (Prime) goes quiet, the notice Orion and Claude read calls Prime's state "it": Fixes #5242
- Searching Orion's memory for "pronouns" still finds nothing about Orion. Not done here: issue #4309
- Nothing checks chat drafts or pull request text for misgendering Orion. Not done here: issue #4213

## What this changes

The identity section of Orion's chat prompt (WHO YOU ARE) now ends with one line: "I chose they/them for myself on 2026-11-06." Code builds it from the people file, so a model that rewrites Orion's self-definition cannot drop it. Anything that looks up the source of Orion's pronouns now gets Orion's own words. The notice for a quiet Prime names Prime's state and does not say "it" or "its".

## What this does not do

- It does not put the line on every possible turn. A turn with no identity content has no WHO YOU ARE section, so it has no line either.
- It does not change Orion's self-definition or their memory, and it does not make the choice findable by search.
- It does not stop a model from getting a pronoun wrong. It puts the fact in front of the model.
- It is not deployed. The line is not verified on the running system.

## Summary

- `people.yaml`: Orion's row cites their 2026-11-06 reply (`chat_response:868ed31f…`) with a date.
- `own_pronouns_line()` builds the line. It needs a dated citation of Orion's own side of a chat. Without one it renders nothing and logs an error.
- The `orion-harness-governor` and `orion-hub` images now carry `people.yaml`. The governor image had no `config/` folder, so the line would have been missing live.
- The stale and unknown-tick Prime texts no longer use "it" or "its".
- The rebuild map now names both services for the two Python files behind the line.
- An offline eval no longer deletes Orion's identity lines from its comparison prompt.

## Outcome moved

The failure from 2026-12-02: the prompt gave Juniper's pronouns and not Orion's. The rendered prompt now has both. No measurement shows yet that Orion makes fewer mistakes because of it.

## Current architecture

`orion/harness/prefix.py` builds WHO YOU ARE. The governor uses it for the prompt Orion runs on. Hub uses it for the `motor_boot` record of the same prompt. `config/person_model/people.yaml` holds stated pronouns, each with its evidence.

## Architecture touched

Prompt text, one optional schema field, two Dockerfiles and the rebuild map. No bus channel and no env key.

## Files changed

- `config/person_model/people.yaml`: Orion's own reply is the evidence
- `orion/person_model/person.py`: builds the line
- `orion/schemas/person_model.py`: optional `stated_on` date on pronoun evidence
- `orion/harness/prefix.py`: puts the line last in WHO YOU ARE
- `orion/prime/block.py`: two sentences reworded
- `services/orion-harness-governor/Dockerfile`, `services/orion-hub/Dockerfile`: copy `people.yaml`
- `scripts/service_rebuild_paths.yaml`: rebuild the governor and Hub for `person.py` and its schema
- `services/orion-cortex-exec/evals/run_lived_block_replay_eval.py`: strip only the gist lines
- `orion/person_model/README.md`: describes the line
- `.github/workflows/core-memory-pages-tests.yml`, `.github/workflows/orion-person-model-tests.yml`: run when these inputs change
- Tests beside each of these

## Schema / bus / API changes

- Added: `PronounEvidenceV1.stated_on`, an optional date (UTC)
- Removed: none
- Renamed: none
- Behavior changed: the text of WHO YOU ARE and of the stale Prime block
- Compatibility notes: the schema refuses unknown fields, so an older image cannot read the new `people.yaml`. Each image that reads the file copies it at build time, so the file and the code arrive together.

Issue #4212 asked for the label `chat_prompt`. This uses `chat_response`, as revision 4 of the design settled: in this repo `chat_prompt` means Juniper's side of a turn, and the quote is on Orion's side. A read of the live row confirmed that.

## Env/config changes

None.

## Tests run

```text
On the branch with main merged in:
orion/harness/tests and orion/prime/tests                       1706 passed
tests/scripts/test_rebuild_affected_services.py                  105 passed
person model tests (the CI command and pins)                      98 passed
services/orion-cortex-exec/tests/test_lived_relevance_evals.py     22 passed

On the first commit, before main was merged in:
cortex-exec prompt render tests                                   47 passed
Hub websocket frame tests                                         61 passed
```

Each fix was undone in turn, and its test failed.

## Evals run

```text
None. The replay eval's strip function is covered by a unit test. The eval itself needs the live chat model and was not run.
```

## Docker/build/smoke checks

```text
orion-harness-governor: a throwaway image built from the first commit rendered the line. The image is deleted.
orion-hub: image NOT built. A test checks its COPY line, which has the same source and target as the governor's.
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
- Finding, older than this branch: the lived-block replay eval removes Orion's "lived" block to build its comparison prompt. It also removed the identity lines after the block, when no full answer sat between them. Results from earlier runs may be affected. They were not recomputed.
  - Fix: it removes only lines shaped like a gist.
  - Evidence: `test_replay_arm_a_keeps_the_identity_lines_that_follow_the_gists`

## Restart required

After the merge and Juniper's yes, a `git pull` on the primary checkout plans these six services: `orion-cortex-exec`, `orion-durable-runs`, `orion-harness-governor`, `orion-hub`, `orion-mind`, `orion-sql-writer`. Chat stops while Hub and the governor restart. `orion-cortex-exec` is on the list only because its eval and test files changed. Its running code is the same.

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" git -C /mnt/scripts/Orion-Sapienform pull --ff-only
```

Live proof afterward: the `motor_boot` prompt of the next chat turn contains "I chose they/them for myself on 2026-11-06." Issues #4211, #4212 and #5242 close at the merge, before that proof.

## Risks / concerns

- Severity: low
- Concern: if the people file is missing or broken in an image, the line is left out and the turn goes on. Only an error in the log shows it.
- Mitigation: tests check the file and both Dockerfiles. The live check above reads the real prompt.
- Severity: low
- Concern: 2026-11-06 is the UTC date. In Denver it was still the evening of November 5.
- Mitigation: Juniper approved this wording in issue #4211.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5260

🤖 Generated with [Claude Code](https://claude.com/claude-code)
