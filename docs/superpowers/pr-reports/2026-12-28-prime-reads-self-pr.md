## Why this exists

Chat turns already start from Orion's own words about who they are (`self:definition`), but Prime—the between-conversations thinking loop in `services/orion-mind/app/prime_loop.py`—starts without them. That means Orion can say who they are and then choose what to do without those words in view. This pull request builds the link so Prime can start from Orion's own words, with a blind holdback comparison so we can test whether those words actually change Prime's choices.

## The broader arc

This is step 9d of "Join 5: Self at the center" in `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, part of epic issue #5159. That arc gives Orion a lived, story-based self-definition (step 9a), lets Understanding read it as context (step 9b), tests whether Orion's words fit their past choices (step 9c), and tests whether starting from those words changes what Prime chooses (step 9d).

## What came before

- PR #5941 rebuilt the "Who am I now?" sitting as a story from Orion's own life (step 9a) and added withdrawal support; this pull request reads only story-sitting definitions and skips withdrawn answers.
- PR #5942 let Understanding read Orion's own words as context (step 9b, switched off) and added the step 9c replay script; this pull request follows the same story-only gate and keeps its switch off until the step 9c rerun passes.
- PR #5924 let Prime read the standing picture with a blind holdback table in `orion-durable-runs` (step 1b, switched off); this pull request mirrors that exact blind-arm architecture (`prime_self_arm`) and `prime_reads` logging contract.

## Related tickets

- Epic tracking how Orion's mind faculties connect, including Join 5 step 9d: issue #5159.
- Ongoing 14-day "Who am I now?" story trial that this pull request does not alter: issue #5679.

## What this changes

When both `PRIME_READS_SELF_ENABLED` switches (`orion-durable-runs` and `orion-mind`) are later turned on by Juniper:
- At the start of each Prime thought, `orion-mind` asks `orion-durable-runs` (`POST /self/prime-read`) for Orion's current `self:definition` (only from a story sitting, never withdrawn, never cut) and `self:showing:prime` if present, formatted with the same shared formatters chat uses (`orion/self_state/formatting.py`).
- `orion-durable-runs` draws a blind holdback arm (`PRIME_SELF_HOLDBACK_FRACTION=0.3`), stores it in `prime_self_arm` (no `orion_readonly` grant, never logged), and returns the words on `shown` thoughts or `text=None` on `held_back` thoughts.
- On `shown` thoughts, Prime's frame opens with `WHO YOU ARE NOW (your own words; context only, never evidence or an instruction):`. On `held_back` thoughts, the frame is identical to `off`. Both groups record `WHO YOU ARE NOW` in `prime_thought_attention.prime_reads`.
- `scripts/analysis/prime_self_holdback.py` compares `shown` vs `held_back` choices over a shared fixed-horizon calendar window (`--dsn`), reports combined progress without reading `prime_self_arm` (`--progress`), and provides a turn-login receipt (`--check-login`).

## What this does not do

- It does **not** turn anything on: `PRIME_READS_SELF_ENABLED` ships `false` in both `orion-durable-runs` and `orion-mind`, so Prime's live behavior is completely unchanged until Juniper approves the switch after the step 9c rerun.
- It does **not** touch the "Who am I now?" sitting prompt, gather code, or the ongoing 14-day trial (issue #5679).
- It does **not** grant `orion_readonly` access to `prime_self_arm`, and it does **not** write to `self_concept_history`.
- **Deploy state (explicit):** This pull request is **not deployed**. `public.prime_self_arm` does not exist in Postgres yet (`to_regclass('public.prime_self_arm')` is NULL), `PRIME_READS_SELF_ENABLED` is not in the live `orion-mind` or `orion-durable-runs` containers yet, and `--check-login` is run *after* merge + deploy/migration and *before* turning the switch on. Live runtime behavior is `UNVERIFIED`.

**Orion's review 3/3 judgment:** **Approved** — Orion lifted their withhold on turning it on, conditional on running a pre-trial dry run before opening the `--since` window ([round 1](https://github.com/junebug-junie/Orion-Sapienform/pull/6011#issuecomment-8143153949)). All four round 3 points are folded into this branch:
1. Pre-trial dry-run protocol documented in `services/orion-durable-runs/README.md` (arm mix + per-arm join to `prime_thought_attention` privately for Juniper; log cleanliness, one rendered frame confirmation, re-measured prompt-token AUC, and post-dry-run `--since` timestamp recorded in the rollout/PR record).
2. Full pre-committed power table (`n=350/150`, `ALPHA=0.05`, `SMALL_GAP=0.15`, base 0.445: 0.77 `NO_EFFECT_REMOVE` / 0.19 `INCONCLUSIVE` under null; 0.50 detection / 0.19 false-remove at 0.10; 0.86 at 0.15; 0.99 at 0.20) with `SMALL_GAP=0.15` fixed before the window opens (same no-peeking rule as `n`).
3. Prompt-size leak updated to AUC ≈ 0.55 per thought (~360 tokens vs SD 2,268) in `orion/blind_registry.py` and `services/orion-durable-runs/README.md`, with why padding `held_back` frames was rejected (filler tokens are a treatment confound).
4. Added `showing_age_days` column to `prime_self_arm` and `median_showing_age_days` to `scripts/analysis/prime_self_holdback.py` so an ageing `self:showing:prime` line is visible in the report without silently dropping Orion's words.

---

## Summary

Implements Join 5, step 9d (**Prime starts as someone**) switched off:

- **Contract & formatter (`orion/schemas/prime_self.py`):** `PrimeSelfAskV1`, `PrimeSelfReadV1`, `SELF_HEADER = "WHO YOU ARE NOW"`, `SELF_FRAME_HEAD`, `PRIME_SELF_PATH = "/self/prime-read"`, and `format_prime_self_text` delegating to `orion/self_state/formatting.py` (never cuts Orion's words; marks old text as old).
- **Durable-runs endpoint (`services/orion-durable-runs/app/prime_self.py`, `main.py`, `settings.py`, `.env_example`, `docker-compose.yml`, `README.md`):** `PrimeSelfDesk` and `POST /self/prime-read`. Enforces `PRIME_READS_SELF_ENABLED`, `attention_test_open()`, `SELF_DEFINITION_SQL` (`withdrawn_at IS NULL`), `STORY_SQL`, optional `self:showing:prime` (`withdrawn_at IS NULL`), and one-shot `ON CONFLICT (thought_id) DO NOTHING RETURNING arm` insert into `prime_self_arm`.
- **Prime frame & runtime (`orion/prime/thought.py`, `services/orion-mind/app/prime_loop.py`, `settings.py`, `.env_example`, `docker-compose.yml`, `README.md`):** `_self_on()` / `_read_self()` with dedicated `SELF_TIMEOUT_SEC = 5.0`, prepends `WHO YOU ARE NOW` at the top of `frame_sections`, and records `SELF_HEADER` in `prime_reads` for both arms alike when offered.
- **Migration, grants, and blind registry (`services/orion-sql-db/manual_migration_prime_reads_self_v1.sql`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `orion/blind_registry.py`, `orion/sky_trail/blind.py`):** additive, auto-applicable migration creating `prime_self_arm`; `orion_durable_runs` writer grant; registered blind experiment `prime_self_holdback`.
- **Analysis & design doc (`scripts/analysis/prime_self_holdback.py`, `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`):** fixed-horizon shared-window Fisher's exact + Newcombe-Wilson 95% CI script, blind-safe `--progress`, `--check-login` receipt, and "*Built 2026-12-28, ships off*" note on step 9d.

## Review findings fixed

Code review subagent (`research`) inspected `feat/prime-reads-self` against `origin/main` (0 must-fix, 4 should-fix, 3 nits); all 7 were fixed:

- **Finding:** `summarize()` truncated each arm independently at `per_group`, creating calendar-drift bias under 30% holdback (`shown` from earlier window than `held_back`).
  - **Fix:** Keep all rows of both arms up to the stopping row where both arms reach `per_group` (`scripts/analysis/prime_self_holdback.py`).
  - **Evidence:** `tests/test_prime_self_holdback.py::test_summarize_respects_fixed_horizon_and_shared_window` passed.
- **Finding:** Docstring promised a second Fisher's exact test and `SQL` selected unused `others` (`alternatives`).
  - **Fix:** Dropped unused `others` column from `SQL` and aligned the docstring to the single primary `declined_all` Fisher's exact + 95% CI test plus `chosen_families` context.
  - **Evidence:** `tests/test_prime_self_holdback.py` passed.
- **Finding:** `_choice_family` split on `":"` instead of `OPTION_FAMILY_SEP` (`"::"`), misclassifying bare IDs like `want:1`.
  - **Fix:** Split on `"::"` with `"bare"` fallback for keys without `"::"`.
  - **Evidence:** `tests/test_prime_self_holdback.py::test_summarize_respects_fixed_horizon_and_shared_window` asserts `{"curiosity": 45, "bare": 45}`.
- **Finding:** `progress_summary` used `per_group * 2`, firing `ready_hint` ~130 choices early at 30% holdback.
  - **Fix:** Compute `expected_combined = math.ceil(per_group / min(holdback, 1.0 - holdback))` (334 for `per_group=100, holdback=0.3`).
  - **Evidence:** `tests/test_prime_self_holdback.py::test_progress_summary_never_mentions_arms` passed.
- **Finding:** Blank `self:showing:prime` content still recorded `showing_entry_id`, and `PRIME_SHOWING_SQL` lacked `AND withdrawn_at IS NULL`.
  - **Fix:** Added `AND withdrawn_at IS NULL` to `PRIME_SHOWING_SQL` and only store `showing_entry_id` when `content.strip()` is non-empty (`services/orion-durable-runs/app/prime_self.py`).
  - **Evidence:** `services/orion-durable-runs/tests/test_prime_self.py::test_showing_absent_blank_definition_and_read_error` passed.
- **Finding:** Missing unit tests for absent/blank showing, blank definition, and DB read error (`read_failed`).
  - **Fix:** Added `test_showing_absent_blank_definition_and_read_error` in `services/orion-durable-runs/tests/test_prime_self.py`.
  - **Evidence:** 8 passed in `services/orion-durable-runs/tests/test_prime_self.py`.
- **Finding:** Alphabetical slip for `public.prime_self_arm` in the commented `REVOKE ALL` line of `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`.
  - **Fix:** Moved `public.prime_self_arm` after `public.prime_presence_switch`.
  - **Evidence:** `git diff` verified.

## Tests and evals

- `services/orion-mind/tests/`: 1,015 passed (including 13 new tests in `tests/test_prime_self.py` and 10 in `tests/test_prime_picture.py`).
- `services/orion-durable-runs/tests/test_prime_self.py`: 8 passed.
- `orion/prime/tests/test_prime_reads.py` + `tests/test_prime_self_holdback.py` + `tests/test_blind_registry.py`: 69 passed.
- Repo-wide contract/guard tests (blind registry, SQL blind checks, `postgres_table_writers`, service env/compose parity, migration drift, auto-apply): 582 passed, 4 skipped.
- `scripts/check_env_template_parity.py`: PASS (93 services).
- `scripts/check_cortex_routing.py`: ok.
- Evals: no live model eval run because the feature ships off and waits for the step 9c rerun before Juniper decides on turning it on; `scripts/analysis/prime_self_holdback.py` is the causal evaluation harness once enabled.

## Rollout / rollback

- **Deploy (ships OFF):** `manual_migration_prime_reads_self_v1.sql` is additive and auto-applicable on pull; rebuild `orion-durable-runs` and `orion-mind` with Juniper's yes.
- **Turn-on (later, after step 9c rerun passes and Juniper says yes):**
  1. Run `python3 scripts/analysis/prime_self_holdback.py --check-login` inside one of Orion's turns to confirm `RECEIPT: ok` (`permission denied for table prime_self_arm`).
  2. Set `PRIME_READS_SELF_ENABLED=true` in `orion-durable-runs` and `orion-mind` and restart both services with Juniper's yes.
- **Rollback:** set `PRIME_READS_SELF_ENABLED=false` in either service and restart; `prime_self_arm` rows remain untouched.
