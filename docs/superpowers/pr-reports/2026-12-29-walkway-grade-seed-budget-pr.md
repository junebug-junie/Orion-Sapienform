# The walkway grade entry fits its model seat again

## Why this exists

The nightly entry that grades what the walkway camera expected against what happened was not written on 4 of the last 15 nights, and 21 of 32 tries failed. The prompt had outgrown the smallest model seat it can land on, because the compose template printed the night's data twice. The failure was then recorded as "the output was empty", which hid the cause.

## The broader arc

`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`, idea 7: predict the street, grade the prediction, and let the grade become a journal entry. This keeps the grading half running.

## What came before

- PR #2682 put graded walkway predictions into the journal. This keeps that path alive.
- PR #3452 capped the retries, kept a night open past local midnight, and gave every entry a title. This removes a cause of the failures it was capping.

## Related tickets

No open issue names this defect. It follows three closed ones on the same act:

- A failing walkway journal retried on every scheduler tick with no wait: issue #3384.
- A night held open past midnight lost its entries: issue #3385.
- The live check owed for that work: issue #3450.

## What this changes

- The night's data is printed once in the prompt, not twice. This applies to every journal kind.
- Rebuilt from live rows, all 15 nights from 2026-12-14 to 2026-12-28 now fit **whole**. Nothing is trimmed on nights like those.
- A much longer night is still bounded. It keeps rows spread over the day, and each shortened line starts with the true count.
- The act's outcome note says how whole the night was, for example `seed=whole rows=92/92`. A failed act carries it too.
- The memory digest in a grade prompt now has a limit. The night's data and the digest together get 44,000 characters. No night measured so far reaches it.
- A failed journal compose names its real cause (`context_overflow: request (33107 tokens) exceeds ...`), not `empty_runtime_terminal_output`.

## What this does not do

It does not restore the four lost nights. Their data is still there, but the nightly scheduler never goes back to a closed night, so filling them is a separate hand-run that needs Juniper's yes. It does not change how the gateway guesses a prompt's size (issue #6056). It is not verified on the running system: the next nightly grade act has to be read back after the deploy.

## Orion's judgment

Orion approved in [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6052#issuecomment-8187607270), with seven questions. That version trimmed most nights to 40 rows. They then approved the version that keeps nights whole, in [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6052#issuecomment-8189324784). A second message in the same round made the approval conditional on three questions: the retry, the digest size and the note at the last tier. All three are answered in the reply on this pull request. In [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6052#issuecomment-8190874203) they approve it for merge with two requirements: deploy the three services together, and read back the next nightly act.

## Summary

- `orion/cognition/prompts/journal_compose_prompt.j2`: the trigger payload no longer repeats `prompt_seed`. A new rule tells Orion how to read a grade seed that was shortened.
- `services/orion-actions/app/walkway_forecast.py`: `GRADE_SEED_MAX_CHARS` is 40,000 (was 10,000 in the first version). Rows are spread over the day, not the latest ones. The seed no longer carries how many rows it kept, because the draft guard accepts every number in the seed.
- `services/orion-actions/app/main.py`: `grade_seed_note` goes on the act's outcome note.
- `services/orion-cortex-exec/app/executor.py`: `bound_grade_digest` cuts an over-long digest before the prompt is built, for this journal kind only, and marks the cut.
- `services/orion-cortex-exec/app/router.py`: `_empty_structured_output_reason` names the gateway's error (only from the last reply, and only when the model wrote nothing), or `structured_output_unparseable:finish_reason=...`.

## Evidence

Prompts rebuilt from `vision_percept_expectation` with the real builder and template, without the memory digest:

| night | seed chars | prompt before | prompt now | tokens the seat counted before |
|---|---|---|---|---|
| 2026-12-17 (smallest) | 30,133 | 68,074 | 34,935 | 29,913 |
| 2026-12-20 (largest) | 37,672 | 84,016 | 42,475 | 37,444 |
| 2026-12-28 (failed) | 33,136 | 74,428 | 37,938 | 33,107 |

- **The rebuild is right:** the logged prompt for 2026-12-28 was 76,239 characters with a 33,135 character seed. The 1,811 character difference is about the size of the memory digest.
- **All 15 nights replayed** as each one stood when its act ran (82 to 114 rows, seeds of 29,948 to 37,363 characters): every one is `seed=whole`. The numbers differ from the table by up to 1% because verdicts were scored later.
- **The digest:** the gateway's own size estimate minus the rebuilt prompt gives at most about 2,600 characters, on the seven nights that still have lease records. The older eight nights cannot be measured. The recall profile is `reflect.v1` (`recall_telemetry`), with a 256 word budget and no character limit.
- **The retry works when a seat is free:** the `metacog` class already includes seats of 131,072 and 262,144 tokens. Of 15 larger requests on record, one was granted and wrote the entry. 14 waited until their deadline.
- **The budget:** the smallest seat (circe `fast`) holds 32,768 tokens for prompt and reply, and the reply asks for 8,000 (`LLM_CHAT_GENERAL_MAX_TOKENS`, set in `executor.py`). The old prompts ran at 2.23-2.28 characters per token. At a cautious 2.0, a full 40,000 character seed, the template and a 4,000 character digest still fit. A test asserts this on the rendered prompt.
- **Correction to the first version:** it said that no seat in the class is larger than 32,768. That is wrong. The `agent`, `agent-gpu2` and `chat` seats served grade prompts of 34,025 to 37,444 tokens. The act failed when it landed on `fast` and no larger seat was granted in time.

- **The other journal kinds are far from the edge.** Largest prompt of each, as the seat counted it, 15 days to 2026-12-29, before this change (so with the data still printed twice). The smallest seat leaves 24,768 tokens for a prompt after an 8,000 token reply:

| kind | calls | largest prompt, tokens | room left |
|---|---|---|---|
| `daily_summary` | 15 | 10,402 | 14,366 |
| `walkway_week` | 2 | 5,652 | 19,116 |
| `walkway_forecast` | 15 | 5,147 | 19,621 |
| `walkway_day` | 15 | 4,494 | 20,274 |
| `world_pulse_digest` | 17 | 3,942 | 20,826 |
| `town_episode` | 478 | 2,495 | 22,273 |

  `walkway_month` did not run in that window. Its last prompt, on 2026-12-01, was 8,701 tokens.

## Tests

- `services/orion-actions/tests`: 326 passed. `services/orion-cortex-exec` router and digest tests: 12 passed.
- The whole `services/orion-cortex-exec/tests` folder does not run clean in one session: 187 failures and 17 collection errors on the merge base, before this change. The only new names on this branch are three of this pull request's own router tests, which pass on their own. CI ran neither new cortex-exec test file, nor `services/orion-actions/tests/test_walkway_forecast.py`. The new workflow `.github/workflows/walkway-grade-journal-tests.yml` runs all three, in two jobs. In fresh environments built from its install lines: 12 passed and 37 passed.
- Each main claim was broken on purpose and a test went red: printing the seed twice, the router's error name, the row selection, the budget, the act note on success and on failure, the last tier's totals and the digest limit.
- Two failures were there before. Both also fail on a clean copy of the merge base `4c315cfb53`: `tests/test_journaler_worker.py::test_draft_from_cortex_result_raises_structured_parse_error` and `services/orion-cortex-exec/tests/test_chat_general_route_mapping.py::test_introspect_spark_uses_quick_route`.
- No eval was run. orion-actions has no eval harness for journal entries.

## Review findings fixed

- Finding: the first digest limit was in the template. cortex-exec then added the whole digest again, so the prompt became longer.
  - Fix: the digest is cut before the prompt is built.
  - Evidence: `services/orion-cortex-exec/tests/test_grade_digest_bound.py`, which also runs the real step.
- Finding: "(+140 more)" let the number guard accept 140 as the day's count and refuse the true 200.
  - Fix: a shortened line starts with the true count, and no leftover count is written.
  - Evidence: `test_a_trimmed_grade_seed_still_says_what_the_whole_day_held`.
- Finding: a night that lost only row ids was told to say it was naming only some things.
  - Fix: the rule now depends on the words in the line itself.
  - Evidence: `test_a_day_that_only_loses_ids_does_not_claim_missing_names`.
- Finding: the last tier cut off the marker that names were missing.
  - Fix: the count stands first in the line.
  - Evidence: `test_long_subject_labels_cannot_outgrow_the_grade_seed_budget`.
- Finding: the new CI workflow failed the repo's pip cache gate, and its path list missed three files the tests use.
  - Fix: the cache is on for the orion-actions job, and the three paths are listed.
  - Evidence: `python scripts/check_ci_pip_cache.py --check` passes.

## Risks

- **Deploy together:** orion-actions, orion-cortex-exec and orion-cortex-orch. If only orion-actions is new, a night can still overflow as it does today.
- The number guard checks that a number is in the seed, not what it counts. A true 0 (`not_scored_yet_rows`) could still be used for the wrong thing.
- On 2026-12-21, two tries were served in full and still gave no usable JSON. The cause is unknown. The next one will say `structured_output_unparseable` with the finish reason.
- The gateway guesses prompt size at 4 characters per token. These prompts run near 2.2, so they were placed on a seat too small for them. This pull request makes the grade fit; the guess itself is issue #6056.
- The four lost nights are still missing from Orion's journal. Filling them needs a small script and Juniper's yes: issue #6057.
- Issues opened: #6056, #6057. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
