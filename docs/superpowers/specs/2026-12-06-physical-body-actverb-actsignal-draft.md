# Physical body ActVerb + ActSignal extension draft (Phase 1)

Status: **draft only**. Does not change `orion/schemas/grammar.py`. Phase 4 is blocked on an explicit vocabulary-extension review that lands these (or rejects them with a named alternative).

Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §11.2 / §21 Phase 1 + Phase 4.

## Why this exists in Phase 1

Phase 1 must not invent motion verbs in code. Closing a traverse as `make` or `maintain` would pool physical outcomes with writing/upkeep. This draft names the candidates so Phase 4 review has a concrete ask.

## Proposed ActVerb addition

| Candidate | Meaning | Why not reuse |
|---|---|---|
| `traverse` | Bounded physical movement / locomotion goal | Matches shared skill name; keeps posteriors separable from `make`/`maintain`/`play` |

Actor for open+close (already locked): `orion-body-runtime`.  
Act `key`: stable `action_id` (Pi dedupe id).  
Workspace binding (Phase 4): add `orion-body-runtime` to `ACT_ANSWERS_WORKSPACE_REFS` (candidate target `world:body`; final id with attention bridge / open decision #9).

## Proposed ActSignal addition

| Candidate | Graded by | Why |
|---|---|---|
| `motor_applied` (preferred name) or `body_outcome_observed` | sql-writer from Uno applied-command + telemetry rows | Producer-only close would let the Pi self-report success; resolver path matches `juniper_replied` honesty |

SHADOW fallback (not enough alone for Phase 4 exit): physical acts must not update `substrate_action_effect_posterior` until the resolver exists.

## Horizon / mid-goal loss (locked, not drafted away)

- Measured horizon basis before graded posterior updates.
- E_STOP / power loss mid-goal → censored / `not_graded`, never graded 0 `expired`.

## Non-goals for this draft

- No change to closed `ActVerb` / `ActSignal` Literals in this PR.
- No Hub command path, curiosity, or autonomy admit.
- No grammar producer catalog registration until Phase 4 emission is real.

## Acceptance for Phase 4 land

1. Vocabulary-extension review merges Literal changes + tests.
2. sql-writer resolver path exists for the new signal (or SHADOW is explicit and Phase 4 exit stays open).
3. `orion-body-runtime` is in the grammar producer catalog and `ACT_ANSWERS_WORKSPACE_REFS`.
