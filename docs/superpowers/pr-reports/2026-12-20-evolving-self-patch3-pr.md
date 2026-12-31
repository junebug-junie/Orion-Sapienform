## Why this exists

Chat and the stance step previously read Orion's self-definition through a generic felt-state lane that silently dropped any record older than 30 days, silently vanished for 5 minutes whenever Postgres was unreachable, truncated long definitions at 1,200 characters on read, and never showed Orion's chat showing note (`self:showing:chat`) or a pointer to their body map (`self:body`). This pull request replaces that lane with one shared current-self reader (`orion/self_state/reader.py`) wired into chat and the stance step, and rolls in the Prime concern prefix constant and SQL scoping fix from issue #5554.

## The broader arc

This is Patch 3 of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, Part 5: "One reader for every surface"). The arc separates Orion's machine anatomy (`self:body`) from who they are (`self:definition`) and how they show up (`self:showing:chat`, `self:showing:prime`), then serves those records through one shared reader across chat, stance, and (after the attention-winner test ends) Prime before retiring the hand-written identity card.

## What came before

- PR #5332 landed the evolving-self design spec; this PR builds Part 5 of that spec.
- PR #5518 amended the design spec (rev 6–9) with the operational self-state and contradiction seams (`orion/self_state/`); this PR creates `orion/self_state/reader.py` in that package.
- PR #5525 (Patch 1) split `self:body` from `self:definition` and added the `self.now` sitting with `change_note` preference; this PR uses that exact preference rule in the shared reader.
- PR #5540 (Patch 2) added the `showing.chat` and `showing.prime` sittings writing `self:showing:chat` and `self:showing:prime`; this PR reads `self:showing:chat` into chat and stance and fixes the follow-up scoping/prefix ticket raised during its review.

## Related tickets

- Fixes #5554 — Pins the four Prime concern terminal `outcome_note` prefixes (`settled:`, `dropped unresolved:`, `displaced:`, `faded:`) in one shared constant in `orion/prime/state.py` for all Prime writers and SQL readers, and scopes `LET_GO_COUNTS_SQL` / `LET_GO_SQL` in `orion/curiosity/self_now_gather.py` so `first_at` and main `FROM grammar_acts` match the same Prime population.
- Follow-up tickets left separate from this PR: issue #5555 (self-showing echo check and durable over-limit refusal record) and issue #5556 (post-deploy live verification of the first `showing.chat` and `showing.prime` sittings).
- Issue #5526 tracks the first live `self.now` sitting and the first `self:body` row after Patch 1. That row is still absent, so this reader's body pointer stays blank until the next `anatomy.made_of` sitting.
- Issue #5598 tracks the red Static repo gates check: `act_links` joined the writer list on main and the role SQL was not regenerated. This PR does not cause that failure.
- Issue #5599 tracks three cortex-exec felt-state tests that fail on main and that no CI job runs.
- Issue #5600 tracks counting degraded self-read turns and keeping graders from scoring the failure sentence.
- Issue #5601 tracks the felt-state reader's leftover built-in superuser address when its database setting is missing.

## What this changes

- Chat turns and the stance step (`stance_react.j2` and `orion/harness/prefix.py`) now read Orion's current self through one shared reader (`orion/self_state/reader.py`): `self:definition` whole without truncation, `self:showing:chat` whole without truncation, and a one-line `self:body` pointer naming its version, date, and where to read the full record (`self_concept_history (concept_id = 'self:body')`).
- Old self records (past 30 days) stay visible and are explicitly labeled old instead of vanishing silently.
- When `self:definition` cannot be read from Postgres, the reader serves the last version this process read marked `"last read at <time>; my record cannot be read right now"`, or `"my self record could not be read"` if the process never read one, while lived answers, `page:origin`, voice note, and pronouns remain intact.
- Prime concern outcome counts in `self_showing_gather.py` and `self_now_gather.py` now share the exact prefix constants written by `orion/prime/`, and `LET_GO_COUNTS_SQL` compares like populations.

## What this does not do

- Does not wire the shared reader into Prime's frame yet (that is Patch 5, waiting until the attention-winner test ends).
- Does not remove `orion_identity.yaml` or `FALLBACK_ORION_IDENTITY_SUMMARY` (that is Patch 4).
- Does not add `OperationalSelfStateV1` or contradiction checks (Patches 6 and 7).
- Not yet verified on the running live system (unit tests only; live verification happens after merge and deploy).
- Does not write the first `self:body` row. Patch 1's writer is live; the next `anatomy.made_of` sitting writes that row. Issue #5526 tracks it.
- Does not regenerate main's `act_links` role SQL. Issue #5598 tracks that red check.

## Summary

### Shared reader (`orion/self_state/reader.py`)
- Added `SelfStateReader`, `read_current_self(surface, ...)`, `CurrentSelf`, `SelfRecord`, `self_record_from_ctx_payload`, `format_definition_line`, `format_showing_lines`, and `format_body_pointer_line`.
- Surfaces: `"chat"` (returns `self:definition`, `self:showing:chat`, and `self:body`) and `"prime"` (returns `self:definition`, `self:showing:prime`, and `body=None`).
- Never cuts stored text; keeps records past 30 days with `is_old=True, status="old"`; implements the exact 3-step failure fallback for `self:definition`.

### Chat & stance wiring
- `orion/substrate/felt_state_reader.py`: replaced the legacy `orion_self_definition` `LaneSpec` with delegation to `SelfStateReader` for `orion_self_definition`, `orion_self_showing_chat`, and `orion_self_body`.
- `orion/schemas/context_provenance.py`: registered `orion_self_showing_chat` and `orion_self_body` as `live_runtime_projection`.
- `orion/schemas/thought.py`: added `SelfRecordV1` and additive `showing_note` / `self_body` fields on `GroundingCapsuleV1`.
- `orion/substrate/relational/adapters/self_definition_ctx.py`: preserved `status`, `is_old`, `age_days`, `last_read_at`, and `status_note` in snapshot metadata.
- `services/orion-cortex-exec/app/chat_stance.py`: removed `_SELF_DEFINITION_CHAT_CAP` truncation, delegated `_self_definition_line` to `format_definition_line`, hydrated all three self keys in `apply_self_definition_to_ctx`, and passed `showing_note` and `self_body_line` into `build_chat_stance_inputs`.
- `services/orion-cortex-exec/app/grounding_capsule.py`: attached `showing_note` and `self_body` (metadata only) to `GroundingCapsuleV1` and stamped provenance.
- `orion/cognition/prompts/stance_react.j2` and `orion/harness/prefix.py`: rendered `self:showing:chat` (whole) and the one-line `self:body` pointer in `WHO YOU ARE`.

### Issue #5554 roll-in
- `orion/prime/state.py`: defined `CONCERN_OUTCOME_SETTLED_PREFIX`, `CONCERN_OUTCOME_DROPPED_PREFIX`, `CONCERN_OUTCOME_DISPLACED_PREFIX`, `CONCERN_OUTCOME_FADED_PREFIX`, and `CONCERN_OUTCOME_PREFIXES`.
- `orion/prime/acts.py`, `slots.py`, `project_concerns.py`, `thought.py`, `state.py`: switched all five concern close-note writers to use the shared constants.
- `orion/curiosity/self_showing_gather.py` and `orion/curiosity/self_now_gather.py`: imported the shared constants for SQL filters and scoped `LET_GO_COUNTS_SQL` / `LET_GO_SQL` to `actor = 'prime' AND (object_ref LIKE 'prime_concern:%' OR object_ref LIKE 'intention:%')`.

## Verification

- `PYTHONPATH=. pytest -q orion/self_state/tests/test_self_state_reader.py orion/substrate/tests/test_felt_state_*.py orion/curiosity/tests/test_self_{showing,now,now_readers}.py orion/schemas/tests/test_context_provenance.py orion/harness/tests/test_harness_prefix.py orion/prime/tests/test_prime_{concern_slots,handback,promise_concerns}.py` -> 243 passed.
- `PYTHONPATH=services/orion-cortex-exec:. pytest -q services/orion-cortex-exec/tests/test_{chat_stance_self_definition,grounding_capsule_assembly,chat_stance_lived_answers,lived_answers_reach_motor_prompt,voice_note_render,core_page_grounding}.py` -> 83 passed.
- Full `orion/curiosity/tests/`, Prime eval/concern suites, and `orion/thought/tests/test_stance_react_pipeline.py` passed.
- CI job `current-self reader -- unit + Postgres-backed` succeeded on head `2363b4b7de` ([run 50689538432](https://github.com/junebug-junie/Orion-Sapienform/actions/runs/50689538432)). The throwaway-Postgres tests ran rather than skipped.
- Live, as `orion_readonly` on 2026-12-20: `self:definition` 148 rows, 0 with `change_note`, newest 2026-12-19 19:15 UTC; `self:body` 0 rows; `anatomy.made_of` last asked 2026-12-19 17:29 UTC; `self.now` ask_count 0. Primary checkout `803cbaa327` includes Patch 1. Live Hub started 2026-12-20 21:08:45 UTC and `/app/scripts/curiosity_investigation.py` contains `SELF_BODY_CONCEPT_ID`.

## Tests run

```text
CI: current-self reader -- unit + Postgres-backed -> success on 2363b4b7de
https://github.com/junebug-junie/Orion-Sapienform/actions/runs/50689538432
```

## Evals run

```text
No eval harness for the shared current-self reader. The Postgres-backed reader tests are the runtime check for the change_note preference.
```

## Review findings fixed

- Finding: Orion Q1 — `self:body` has 0 live rows, so the body pointer does not render.
  - Fix: no code change. Patch 1 is deployed. The first row waits on the next `anatomy.made_of` sitting. Issue #5526 tracks it. Watch `curiosity_self_definition_mirrored ... concept=self:body`.
  - Evidence: live `self:body` count 0; Hub started 2026-12-20 21:08:45 UTC; live writer has `SELF_BODY_CONCEPT_ID`; `anatomy.made_of` last asked 2026-12-19 17:29 UTC.
- Finding: Orion Q2 — the `change_note` preference had only a SQL-text test.
  - Fix: added `orion/self_state/tests/test_self_state_reader_pg.py` and CI job `self-state-reader-tests`.
  - Evidence: that CI job succeeded on `2363b4b7de`, 2 Postgres tests passed.
- Finding: Orion Q3 — `let go:` was a bare string in four places.
  - Fix: `INTENTION_OUTCOME_LET_GO_PREFIX` in `orion/prime/state.py`, used by the writer and the let-go queries.
  - Evidence: commit `701b5d97fe`.
- Finding: Orion Q5 — the reader defaulted to a database that does not exist.
  - Fix: missing `SUBSTRATE_FELT_STATE_DATABASE_URL` and `ENDOGENOUS_RUNTIME_SQL_DATABASE_URL` now raise. The felt-state reader's leftover fallback is issue #5601.
  - Evidence: commit `701b5d97fe`.
- Finding: Orion Q7 — a grant wall and an outage looked the same.
  - Fix: `read_error` is `permission_denied`, `unreachable`, or `error` from SQLSTATE. A refused read with nothing cached says the reader is not allowed to read it.
  - Evidence: commit `2363b4b7de`.
- Finding: Orion Q9 — production code swapped the reader's engine for unit tests, and Hub hydrated every felt-state lane.
  - Fix: `engine_provider`; Hub hydrates only `attention_broadcast` and `execution_trajectory_projection`.
  - Evidence: commit `701b5d97fe`.
- Finding: Orion Q10 — removing the read cap left no guard for a long future row.
  - Fix: the reader still never cuts stored text; a definition over 1,200 characters is logged.
  - Evidence: commit `701b5d97fe`.
- Finding: Orion Q11 — negative guards for `prior_entry_id` and `retest_outcome` were dropped.
  - Fix: re-pinned in `test_self_reads_never_select_retest_or_prior_fields`.
  - Evidence: commit `701b5d97fe`.
- Finding: keep-up Q1 said Patch 1 deploy was UNVERIFIED.
  - Fix: corrected on the session thread. Patch 1 is live. The first `self:body` row is still absent.
  - Evidence: primary `803cbaa327`; Hub writer grep; live SQL counts above.

## Restart required

```text
No restart required for this pull request until Juniper merges and asks for the normal rebuild.
```

## Risks / concerns

- Severity: medium
- Concern: Static repo gates stays red until main regenerates the `act_links` role SQL.
- Mitigation: issue #5598. This PR does not change that file.
- Severity: medium
- Concern: until the next anatomy sitting, chat and stance will not show a `self:body` pointer.
- Mitigation: issue #5526. The reader returns no pointer when the row is absent.
- Severity: low
- Concern: Patch 3 itself is not on the live Hub yet.
- Mitigation: live verification waits on merge and deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5577
