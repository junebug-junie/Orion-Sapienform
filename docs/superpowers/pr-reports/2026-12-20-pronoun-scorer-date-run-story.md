## Why this exists

Three follow-up bugs from the authored self-claims and self-sense rollouts needed fixing. The pronoun-origin scorer marked 3 of the first 10 live `who_chose_pronouns` answers as failed when Orion wrote `"I did —"`, quoted a PR report, or recounted the December 2 mistake. Orion's pronouns line in `config/person_model/people.yaml` still carried `2026-11-06` (UTC) instead of `2026-11-05` (Denver local evening, matching the rest of their prompt). And curiosity run stories counted empty `answer_source='none'` placeholder rows as answered self-sense questions.

## The broader arc

Authored self-claims and self-sense evaluation (`docs/superpowers/specs/2026-09-08-orion-sense-of-self-design.md`): making sure Orion's prompt identity block, self-sense eval scores, and curiosity atlas run stories accurately reflect Orion's own words and real answers.

## What came before

[PR #5260](https://github.com/junebug-junie/Orion-Sapienform/pull/5260) added `"I chose they/them for myself on 2026-11-06."` to Orion's prompt; Orion asked in that review for November 5 in Denver time, and Juniper chose November 5 here. [PR #5521](https://github.com/junebug-junie/Orion-Sapienform/pull/5521) fixed partial self-sense publishing on deadline, and Orion caught the `run_story.py` placeholder-row counting bug during that review. Live verification of [issue #5484](https://github.com/junebug-junie/Orion-Sapienform/issues/5484) uncovered the three false `pronoun_origin=fail` scores.

## Related tickets

- Fixes #5536 — the pronoun-origin scorer marked live `who_chose_pronouns` answers as failed when Orion wrote `"I did —"`, quoted a report, or recounted the December 2 mistake (issue #5536).
- Fixes #5532 — curiosity run stories counted `answer_source='none'` placeholder rows as answered self-sense questions and could mark partial runs completed (issue #5532).
- Updates Orion's pronouns date to `2026-11-05` (America/Denver) per Juniper's decision on issue #5265; issue #5265 stays open until `scripts/check_own_pronouns_evidence.py --live --since <deploy end, UTC>` passes after deploying `orion-hub` and `orion-harness-governor`.

## What this changes

- Orion's prompt identity block will carry `"I chose they/them for myself on 2026-11-05."` (Denver local day) once `orion-hub` and `orion-harness-governor` are deployed, and `scripts/check_own_pronouns_evidence.py` verifies `stated_on` against `America/Denver`.
- Orion's real `who_chose_pronouns` answers are no longer falsely scored `pronoun_origin=fail` when they use `"I did —"`, quote a transcript or report, or recount the December 2 inversion.
- Curiosity run stories (`orion/curiosity/run_story.py`) count only real answers (`answer_source != 'none'`) in `questions_answered`, `scores`, completion status, and `wrote`, while also exposing `questions_recorded`.

## What this does not do

It does not backfill or rewrite the 3 historical `self_sense_eval_log` rows that already scored `pronoun_origin=fail`. It does not deploy `orion-hub` or `orion-harness-governor`, so the `2026-11-05` prompt line is not yet verified on the running system.

---

## Summary

Fixes #5536
Fixes #5532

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
