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
