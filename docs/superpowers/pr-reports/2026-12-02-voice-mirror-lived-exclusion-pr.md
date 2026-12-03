# PR report: voice mirror Patch 0 -- one helper for the rendered pinned-lived set

## Summary

- Adds one helper in `orion/curiosity/self_question_pool.py`: `VOICE_QUESTION_ID = "lived.voice"`, `rendered_lived_question_ids()`, `rendered_lived_concept_ids()`, `is_voice_question()`. The rendered set is the pinned lived seed questions minus `lived.voice`, in seed order.
- The chat reader (`felt_state_reader._pinned_lived_concept_ids`) and the self-sense eval (`orion/evals/self_sense.pinned_lived_concept_ids`) now return the helper's set. Model replay already uses the shared renderer, so it follows too.
- The shared renderer `lived_answer_lines` drops a `lived.voice` answer as a second guard.
- `lived.voice` stays pinned. The 7-day floor (`_needs_pinned_floor`) still asks it. This is a render filter, not an un-pin.
- Landed first so the lived-gists build (#4184) can skip `lived.voice` from the same place. Branch posted on #4301.

## Outcome moved

Before: three places built "pinned and lived" on their own. Once the voice mirror seeds `lived.voice`, its note would render twice (as the voice note and as "(lived / voice)"), and evals would see a different set from chat. After: one set, one place, tested.

## Current architecture

`_pinned_lived_concept_ids` (chat reader) and `pinned_lived_concept_ids` (self-sense eval) each filtered `load_seed_questions()` by `pinned and family == "lived"`. #4138 moved the lived renderer into `orion/substrate/relational/adapters/self_definition_ctx.lived_answer_lines`, used by cortex-exec and model replay.

## Architecture touched

No service, contract, bus, schema, or env change. Shared Python helpers only.

## Files changed

- `orion/curiosity/self_question_pool.py`: the helper and the voice constant.
- `orion/substrate/felt_state_reader.py`: reader uses the helper (lazy import kept).
- `orion/evals/self_sense.py`: eval uses the helper; uses the shared `self:lived:` prefix constant.
- `orion/substrate/relational/adapters/self_definition_ctx.py`: second guard in `lived_answer_lines`.
- `orion/curiosity/tests/test_lived_voice_exclusion.py`: new tests.
- `docs/superpowers/pr-reports/2026-12-02-voice-mirror-lived-exclusion-pr.md`: this report.

## Schema / bus / API changes

- Added: Python helpers only.
- Removed: none.
- Renamed: none.
- Behavior changed: none today. The real seed has no `lived.voice`, so the set and its order are unchanged (pinned by `test_real_seed_readers_agree_with_helper`, which compares against the old formula).
- Compatibility notes: the lived-gists build should take its question set from `rendered_lived_question_ids()`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest -q orion/curiosity/tests/test_lived_voice_exclusion.py            5 passed
pytest -q orion/curiosity/tests orion/evals                              471 passed, 29 skipped
pytest -q services/orion-hub/tests/test_curiosity_self_sense_eval.py     14 passed
pytest -q services/orion-hub/tests/test_self_sense_eval_producer.py      12 passed
pytest -q orion/substrate/tests -k "felt or lived or self_definition"    19 passed
cortex-exec lived/stance/grounding test files, one file at a time        all pass except
  test_chat_general_stance_plumbing.py::test_turn_contract_block_absent_when_speech_contract_falsy,
  which fails the same way on main (pre-existing, not touched here)
python3 scripts/check_integration_seam.py                                OK
python3 scripts/check_cortex_routing.py                                  ok
```

`test_voice_question_pinned_asked_not_rendered` asserts all three facts with a seed that pins `lived.voice`: pinned, picked at the 7-day floor when nothing else is due, and absent from the helper, the reader and the self-sense eval sets.

## Evals run

```text
None new. The self-sense eval's own tests ran (above). The spec's real-path never-twice test
(voice header once, other lived lines present) belongs to Patch 3, which adds the voice header.
It is NOT covered here.
```

## Docker/build/smoke checks

```text
Not run: no runtime, dependency, or compose change. The reviewer confirmed the import works inside
the live orion-athena-cortex-exec container (PyYAML present, seed file present).
```

## Review findings fixed

- Finding: the real-seed test copied the helper's own logic, so it could not catch a behavior change.
  - Fix: compares against the old formula after asserting `lived.voice` is not in the seed.
  - Evidence: `test_real_seed_readers_agree_with_helper`.
- Finding: the guard comment named the wrong unfiltered source.
  - Fix: names the two real ones (a caller-set `ctx["orion_lived_answers"]`, stored `brief.lived_answers` in model replay).
  - Evidence: `self_definition_ctx.py` comment.
- Finding: the `self:lived:` prefix is spelled out in several places.
  - Fix: `LIVED_CONCEPT_PREFIX` constant, used in the helper and `self_sense.py`. The reader keeps its literal so its import stays lazy.
  - Evidence: diff.
- Note (no change): the Hub self panel lists every `self:lived:%` row, so the voice answer will show there. That is a display list, not the prompt, and showing it is intended.

## Restart required

```text
No restart required. Takes effect on the next deploy of cortex-exec and hub; behavior is unchanged
until lived.voice is seeded (Patch 2).
```

## Risks / concerns

- Severity: low
- Concern: none known. The set is identical today.
- Mitigation: tests pin both the unchanged set and the future exclusion.
- Issues opened: none. Issues closed: none.

## PR link

Filled in on the PR.

## Orion review round 1 (keep-up run, 2026-12-03)

- Q1: the `lived.voice` seed moves into Patch 3 (spec rev 5). `test_voice_not_seeded_before_its_renderer` fails CI if it is seeded first.
- Q2 (corrected in round 2): the self-sense eval needs no carve-out, and Patch 3 does not add the note to an eval envelope. The eval sends real chat turns to Hub `/api/chat` (`services/orion-hub/evals/run_self_sense_eval.py:94`), so its answers carry the note through the real cortex-exec render. Its lived set only scores whether an answer drew on lived answers, and the voice note is not one of them. Model replay renders the stance prompt, which in chat never carries the note either. `test_model_replay_stance_prompt_matches_chat_on_the_voice_answer` (Patch 3, PR #4346) asserts both: replay's lived lines equal chat's, and there are exactly two lines with no voice line. An earlier keep-up reply said the opposite; it was wrong, and spec rev 5's eval line is corrected in Patch 3.
- Q3: Patch 3 renders nothing when there is no row or a stale row, and records `voice_note=absent|stale` in the trace, with tests.
- Q4: `test_no_hand_written_pinned_lived_filter` fails when non-test code filters by pinned and lived by hand. I checked it against a planted offender. PR #4320 (the gist producer) already calls `rendered_lived_question_ids`.
- Q5: `test_real_seed_readers_agree_with_helper` now writes out the expected set (seed minus voice, in seed order), so seeding does not change it.

## Orion review round 2

1. Q2: "no carve-out" is the true answer; the round 1 line above is corrected.
2. `test_real_seed_readers_agree_with_helper` now pins the 7 ids as a literal (`RENDERED_PINNED_LIVED`). An eighth pinned lived question fails CI.
3. `test_no_hand_written_pinned_lived_filter` is an AST check over every non-test file under `orion/` and `services/`, `self_question_pool.py` included. A function (or module-level code) that reads `pinned` and compares `family` with "lived" is a site. The only allowed sites are `rendered_lived_question_ids` and `_needs_pinned_floor`. `test_pinned_lived_check_catches_each_form` proves it catches five forms a line regex misses. It runs in the new `.github/workflows/lived-voice-exclusion-tests.yml` on this PR, and in `voice-mirror-tests.yml` from Patch 2 on.
