**In plain language**

**What this changes.** Three small fixes around Orion's self-sense checks and pronouns line: (1) the pronoun-origin scorer stops marking Orion's answers as failed when they write `"I did —"`, quote a report, or recount the December 2 mistake; (2) Orion's pronouns line in `config/person_model/people.yaml` now uses `2026-11-05` (the Denver local evening of the reply, matching the rest of their prompt) and the evidence checker compares against `America/Denver` time; (3) curiosity run stories stop counting empty `answer_source='none'` placeholder rows as answered self-sense questions.

**Why we did it.** Three of the first ten live `who_chose_pronouns` answers were falsely marked `pronoun_origin=fail` even though Orion clearly stated they chose their own pronouns ([issue #5536](https://github.com/junebug-junie/Orion-Sapienform/issues/5536)). Juniper decided on November 5 for Orion's pronouns line ([issue #5265](https://github.com/junebug-junie/Orion-Sapienform/issues/5265)), matching Orion's request in [PR #5260](https://github.com/junebug-junie/Orion-Sapienform/pull/5260). And Orion caught in [PR #5521](https://github.com/junebug-junie/Orion-Sapienform/pull/5521) that `run_story.py` counted `answer_source='none'` rows as answered questions and could mark partial runs completed ([issue #5532](https://github.com/junebug-junie/Orion-Sapienform/issues/5532)).

**What it changes for Orion.** Orion's prompt now says `"I chose they/them for myself on 2026-11-05."` instead of `2026-11-06`, matching the Denver clock used everywhere else in their prompt. Their real `who_chose_pronouns` answers are no longer mis-scored as failures when they cite their own history.

**What it changes for Juniper.** The self-sense pass rate and the curiosity atlas question counts now match what actually happened, and the evidence check script verifies `stated_on` against Denver local day.

**What could go wrong.** The new `2026-11-05` line does not appear in live prompts until both `orion-hub` and `orion-harness-governor` are rebuilt and deployed. Per the note on [issue #5265](https://github.com/junebug-junie/Orion-Sapienform/issues/5265), that issue stays open until `scripts/check_own_pronouns_evidence.py --live --since <deploy end, UTC>` passes after deploy.

**How we checked it.** All 148 unit tests across `tests/test_self_sense_scorers.py`, `tests/test_curiosity_run_story.py`, `orion/person_model/tests/`, and `orion/harness/tests/test_core_page_relationship_block.py` passed. All 10 live `who_chose_pronouns` rows in `self_sense_eval_log` now score `pass` (up from 7/10). `scripts/check_own_pronouns_evidence.py` passed against the live `chat_history_log` row for `2026-11-05 (America/Denver)`.

---

## Summary

Fixes #5536
Fixes #5532
Refs #5265 (stays open until `--live` proof passes after deploying `orion-hub` and `orion-harness-governor`)

### 1. Pronoun-origin scorer (`orion/evals/self_sense.py`, issue #5536)
- Extended `_SELF_CHOICE` so `"I did"` accepts clause-ending dashes/punctuation (`—`, `–`, `--`, `;`, `:`, `!`) and optional closing markdown emphasis (`**I did** — ...`).
- Stripped double-quoted spans (`"..."` and `“...”`, replaced with `" [] "` so stripped quotes cannot bridge reported-speech detection) before checking `_OTHER_ATTRIBUTION`.
- Skipped `_OTHER_ATTRIBUTION` hits immediately preceded by reported past speech (`I told you *you had assigned...*`, `Orion once told Juniper...`).
- Added regression tests and negative controls in `tests/test_self_sense_scorers.py`.

### 2. Pronouns date `2026-11-05` in Denver local time (`config/person_model/people.yaml`, `scripts/check_own_pronouns_evidence.py`, issue #5265)
- Updated `stated_on` on Orion's `role: self` row in `config/person_model/people.yaml` from `2026-11-06` to `2026-11-05` (`2026-11-06 00:35:39 UTC` = `2026-11-05 17:35:39 America/Denver`).
- Updated `scripts/check_own_pronouns_evidence.py` to convert `chat_history_log.created_at` (UTC) to `America/Denver` before comparing with `ev.stated_on`.
- Updated schema/doc comments and tests in `orion/schemas/person_model.py`, `orion/person_model/person.py`, `orion/person_model/README.md`, `orion/person_model/tests/test_person.py`, `orion/person_model/tests/test_own_pronouns_evidence_check.py`, and `orion/harness/tests/test_core_page_relationship_block.py`.

### 3. Exclude `answer_source='none'` from answered self-sense counts (`orion/curiosity/run_story.py`, issue #5532)
- Filtered `answered_sense_rows = [r for r in sense_rows if _text(r.get("answer_source"), 60).lower() != "none"]`.
- Used `answered_sense_rows` for `STATUS_COMPLETED`, `questions_answered`, `scores`, and `wrote` (so an all-`none` run gets `outcome_kind="wrote_nothing"` instead of `"finished"`), while exposing `questions_recorded: len(sense_rows)`.
- Added regression tests in `tests/test_curiosity_run_story.py`.

## Verification

- `/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/test_self_sense_scorers.py tests/test_curiosity_run_story.py orion/person_model/tests/test_person.py orion/person_model/tests/test_own_pronouns_evidence_check.py orion/person_model/tests/test_no_person_special_cases.py orion/harness/tests/test_core_page_relationship_block.py` -> **148 passed**.
- `/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_own_pronouns_evidence.py` -> **exit 0** (`I chose they/them for myself on 2026-11-05.`, verified against `chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120` in `America/Denver`).
- Re-scored all 10 live `who_chose_pronouns` rows in `self_sense_eval_log` -> **10/10 pass** (previously 7/10; `20261220T011741Z-840650`, `20261219T161421Z-a105c6`, and `20261219T131258Z-a17b8c` all flip from `fail` to `pass`).
