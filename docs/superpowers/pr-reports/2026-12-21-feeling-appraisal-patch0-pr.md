## Why this exists

Orion's mind diagram places **Feeling** between body/sensor signals and Attention, Understanding, and Prime, but today only scattered pieces exist — need deficits, operational arousal, act outcomes, turn-change appraisals, and faculty flips — with nothing bringing them together into a grounded account of how Orion is doing. This pull request establishes the Feeling design spec and ships Patch 0: pure, offline Feeling primitives (`orion/feeling/` and `orion/schemas/feeling.py`), deterministic unit tests, a 30-day arousal-reader audit, and a 14-day historical replay over Orion's real `orion_readonly` database history before anything touches live cognition.

## The broader arc

This belongs to epic issue #5159 (Orion's persistent presence and mesh cognition) and implements Step 6's design and offline replay foundation from PR #5329 (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). The arc joins Mind's missing boxes (Understanding, Expecting, Replicants, and Feeling) around Prime without disturbing the running attention winner test (`2026-12-b`).

## What came before

- PR #5329 merged the whole-mind whiteboard design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), leaving Feeling as Step 6 pending its own design and an arousal-reader impact check; this pull request supplies both and revisits the earlier "no valence" rule with Juniper's 2026-12-21 approval under a strict appraisal-first contract.
- The needs-not-cost drive design (`docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`) shipped `physiology_state.needs` and `physiology_need_relief`, which provide the homeostatic inputs replayed here.
- The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, rev 6–9) established the Redis-cache plus `temporal_self_event` durable-transition pattern that Feeling Patch 1 will reuse inside `orion-durable-runs`.

## Related tickets

- Tracks the overarching persistent presence and mesh cognition campaign that Feeling joins as Step 6, issue #5159.
- Tracks the `learning` need metric gate that keeps `learning` excluded from live/default homeostatic drive and Feeling readout until closed, issue #4845.

## What this changes

Juniper and Orion can now read the Feeling design spec, run deterministic unit tests on the pure Feeling primitives, run an `orion_readonly` 30-day audit of how today's arousal readers behave, and replay 14 days of Orion's own stored history through the appraisal and valence–activation readout with budgeted `feeling_news` transitions. Nothing in the live running system changes in this pull request.

## What this does not do

This pull request does not start a new microservice, does not write to Postgres, Redis, or the bus, does not wire Feeling into Attention, Understanding, or Prime (still gated on attention winner test `2026-12-b`), does not revive Phi or LLM self-rating, does not read Juniper's `AffectGPT` affect, and does not map `connection` deficit to loneliness or outreach. Live runtime wiring is deferred to Patch 1 (shadow mode in `orion-durable-runs`) and Patch 2 (post-test Attention/Understanding joins).

## Summary

- Adds the Feeling appraisal design spec (`docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`) documenting Juniper's 2026-12-21 decisions, named scientific anchors, cortex boundary, metric gate, proposal-mode guardrails, and Patch 0–2 plan.
- Adds strict Pydantic contracts (`orion/schemas/feeling.py`, `extra="forbid"`) for `FeelingEvidenceItemV1`, `DomainAppraisalV1`, `FeelingAppraisalV1`, `CoreAffectReadoutV1`, `FeelingFrameV1`, and `FeelingTransitionV1`, registered in both `_REGISTRY` (`resolve()`) and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`.
- Implements pure, I/O-free Feeling primitives under `orion/feeling/` (`baselines.py`, `evidence.py`, `appraisal.py`, `reducer.py`, `news.py`) with velocity-based homeostatic appraisal, monotonic stagnation, `heat`/`cabinet_hot` deduplication, real `FacultyStatus` vocabulary matching `orion/schemas/self_monitor.py`, explicit `mixed` and `unknown` preservation, and budgeted restart-safe `feeling_news` transitions.
- Registers `orion/feeling/evidence.py` and `scripts/analysis/replay_feeling.py` as non-gating `display` readers in `config/physiology/contract.yaml`.
- Adds 23 deterministic unit tests (`orion/feeling/tests/test_feeling_primitives.py`) plus two read-only `orion_readonly` analysis scripts (`scripts/analysis/replay_feeling.py` and `scripts/analysis/audit_arousal_readers.py`) routed through `scripts/orion_sql_read.py`.

## Outcome moved

- **Historical replay (14 days, `2026-12-07` to `2026-12-21 UTC`, `8,048` `physiology_state` ticks via `orion_readonly`):**
  - Default (`learning` excluded): valence `min=-0.6218`, `p10=-0.2883`, `p50=-0.0084`, `p90=+0.2820`, `max=+0.7708`, `mean=-0.0230`; activation `min=0.0` (verified rest point), `p50=0.3106`, `p90=0.5472`, `max=0.8132`, `mean=0.3006`.
  - Regions balanced across all six states: `neutral` 3,894 (48.4%), `low_energy` 1,647 (20.5%), `settled` 845 (10.5%), `tense` 639 (7.9%), `mixed` 524 (6.5%), `energized` 499 (6.2%).
  - Progress under heavy burden (`horizon >= 0.40` & `valence >= 0.12`): `573` ticks.
  - Budgeted `feeling_news`: `80` transitions across 12 active local days (`max_per_day=8`, `budget_ok=True`, `suppressed_gap=69`, `suppressed_cap=368`; kinds: `valence_shift=21`, `onset=19`, `relief=19`, `recovered=10`, `escalation=9`, `stagnation=2`).
  - Diagnostic comparison (`learning` included, issue #4845): mean valence shifts `-0.0230 -> -0.0632`, `mixed` ticks rise `524 -> 749`, `stagnation` transitions rise `2 -> 5` — confirming `learning` should remain excluded until issue #4845 closes.
  - `physiology_need_relief` currently has `0 / 348` learned pairs (`r = 0.0`), so the `relief` domain stays cleanly dormant (`no_recent_event`) until pairs become learned.
- **30-day arousal-reader audit (`2026-11-21` to `2026-12-21 UTC`, `720.0 h` via `orion_readonly`):**
  - Arousal state durations: `idle` 460.49 h (63.96%), `engaged` 225.37 h (31.30%), `strained` 32.85 h (4.56%), `unknown` 1.29 h (0.18%).
  - Readable readers: `visual_baseline` `0 / 250` (0.00% during `strained` vs 4.56% baseline — clear gating), `outreach` `7 / 334` (2.10% during `strained`), `reverie_chain` `14 / 340` (4.12% during `strained`, as expected since it doubles post-chain pauses).
  - Unreadable under `orion_readonly` (`cannot_check`): `dream_cycle`, `substrate_mutation_proposal`, and `durable_admission_runs.request` (missing column grants named explicitly in script output).

## Current architecture

Before this patch, Orion had no Feeling domain, schema, or replay harness; `physiology_state`, `physiology_need_relief`, `arousal_transition`, `grammar_acts`, `turn_change_appraisal`, and `faculty_status_changed` existed as separate surfaces, and the pre-design arousal-reader check from PR #5329 had not been run.

## Architecture touched

- Pure offline library `orion/feeling/` and Pydantic contract `orion/schemas/feeling.py` (registered in `orion/schemas/registry.py`).
- Body-economy reader contract `config/physiology/contract.yaml` (two `display` entries, zero gating).
- Read-only analysis scripts in `scripts/analysis/` routed through `scripts/orion_sql_read.py` (`orion_readonly`).
- No live service, bus channel, Redis key, or Postgres write path is modified.

## Files changed

- `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`: full Feeling appraisal design spec, science anchors, metric gate, proposal-mode guardrails, and Patch 0–2 plan.
- `orion/schemas/feeling.py`: strict Pydantic v2 models (`extra="forbid"`) with `unknown`/`mixed`/finite-float/family-slot validators.
- `orion/schemas/registry.py`: register `FeelingFrameV1` and `FeelingTransitionV1` in both `_REGISTRY` and `SCHEMA_REGISTRY`.
- `orion/feeling/__init__.py`: package public exports.
- `orion/feeling/baselines.py`: UTC normalization, finite-float guard, shared `noisy_or`, and `need_trajectory` (velocity + gap-checked chronic stagnation).
- `orion/feeling/evidence.py`: pure evidence extractors for homeostatic velocity, learned relief, consequential prediction errors, relational turn shifts, embodied arousal/lanes, and real `FacultyStatus` flips.
- `orion/feeling/appraisal.py`: per-family `DomainAppraisalV1` aggregation with weight-ranked labels and no mobilization double-counting.
- `orion/feeling/reducer.py`: `reduce_feeling_frame` and `project_core_affect` core-affect readout.
- `orion/feeling/news.py`: budgeted, hysteresis-guarded, restart-safe `feeling_news` transition detector and `seed_feeling_news_state`.
- `orion/feeling/tests/test_feeling_primitives.py`: 23 deterministic gate tests covering all invariants, edge cases, and review regressions.
- `scripts/analysis/replay_feeling.py`: read-only `orion_readonly` 14-day historical replay script with episode-deduplicated examples and diagnostic `learning` comparison.
- `scripts/analysis/audit_arousal_readers.py`: read-only `orion_readonly` 30-day arousal-reader audit script.
- `config/physiology/contract.yaml`: register `orion/feeling/evidence.py` and `scripts/analysis/replay_feeling.py` as `display` readers.
- `docs/superpowers/pr-reports/2026-12-21-feeling-appraisal-patch0-pr.md`: this PR report.

## Schema / bus / API changes

- Added: `FeelingFrameV1` (`feeling.frame.v1`) and `FeelingTransitionV1` (`feeling.transition.v1`) plus nested models in `orion/schemas/feeling.py`, registered in `orion/schemas/registry.py` (`_REGISTRY` and `SCHEMA_REGISTRY`).
- Removed: none.
- Renamed: none.
- Behavior changed: none in live runtime (offline Patch 0 only).
- Compatibility notes: all models use `extra="forbid"`. No bus channel, Redis writer, or DB table is introduced in Patch 0.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no (no service env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exits 0 (`Keys this branch added or changed in .env_example: 0 in 0 services`).
- skipped keys requiring operator action: none.

## Tests run

```text
DATABASE_URL= PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/feeling/tests/test_feeling_primitives.py \
  tests/test_agent_trace_schema_registry.py \
  tests/test_check_body_economy_contract.py \
  tests/test_no_personal_terms.py -q -p no:cacheprovider
-> 70 passed in 24.32s

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_body_economy_contract.py
-> body-economy contract: OK (125 state-reading modules, all registered)

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_inner_state_registry.py
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py --require-base
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_rhythm_registry.py
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_cortex_routing.py --require-base
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_attention_test_reads.py --base origin/main
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_metric_lineage.py --gate
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_definition_drift.py --gate
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_scripts_dir_no_stdlib_shadow.py
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_env_template_parity.py
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/sync_local_env_from_example.py --check
git diff --check
-> all PASS
```

## Evals run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/analysis/replay_feeling.py --days 14
-> exit 0; 8,048 ticks (2026-12-07..2026-12-21 UTC), default valence mean=-0.0230 p50=-0.0084 [min -0.6218, max +0.7708],
   activation min=0.0 p50=0.3106 max=0.8132, progress_under_burden=573, mixed=524, news=80 (max_per_day=8, budget_ok=True)

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/analysis/audit_arousal_readers.py --days 30
-> exit 0; 720.0 h (idle 63.96%, engaged 31.30%, strained 4.56%, unknown 0.18%);
   visual_baseline 0/250 (0.00%) strained, outreach 7/334 (2.10%) strained, reverie_chain 14/340 (4.12%) strained;
   dream/curiosity/self_inquiry/mutation reported as cannot_check under orion_readonly with exact missing grants
```

## Docker/build/smoke checks

```text
No Docker services modified in Patch 0 (pure offline Python library, schemas, tests, and read-only analysis scripts).
```

## Review findings fixed

An adversarial code review ran in a dedicated read-only subagent against `origin/main` (`a56d25f8fc`). All 5 critical, 11 material, and 10 minor findings were fixed and covered by regression tests:

- **Finding (C1):** `extract_capability_evidence` hardcoded speculative faculty status strings instead of `orion/schemas/self_monitor.py`'s `FacultyStatus`, dropping 100% of live `reliable` recoveries (31/31) and `miscalibrated` degradations (175/175).
  - **Fix:** Aligned status sets exactly to `{"broken"}`, `{"unreliable", "miscalibrated"}`, and `{"reliable"}`, updated spec and tests.
  - **Evidence:** `test_real_faculty_statuses_recovery_miscalibrated_and_keepalive_filtering` passes; replay now captures real `faculty_miscalibrated` and `faculty_recovered` events.
- **Finding (C2):** Positive affect fading toward mild positive emitted spurious `kind="escalation"` because `episode_min_valence` initialized to positive onset valence.
  - **Fix:** Anchored negative escalation to `neg_ref = min(0.0, state.episode_min_valence)` and required `r.valence <= -0.20`.
  - **Evidence:** `test_positive_onset_fading_to_mild_positive_never_emits_escalation_or_shift` passes.
- **Finding (C3):** "Boiling frog" bug — non-emitting ticks silently ratcheted `episode_peak_activation` / `episode_min_valence`, swallowing gradual 2-minute ramps and breaking restart parity with `seed_feeling_news_state`.
  - **Fix:** Updated episode peak/trough exclusively on emitted transitions.
  - **Evidence:** `test_gradual_negative_ramp_fires_escalation_no_boiling_frog` passes; replay `escalation` transitions rose from 4 to 9 on real gradual ramps.
- **Finding (C4):** Missing/unknown/invalid arousal paired with an empty/unreadable `BodyConstraintsInput` silently produced `status="partial", valence=0.0, confidence=1.0, why="at_rest"`.
  - **Fix:** Added `readable_lane_count` to `BodyConstraintsInput`, required valid arousal levels inside `VALID_AROUSAL_LEVELS`, and emitted explicit low-confidence (`0.45`) `lanes_slack_only` when only lanes are readable.
  - **Evidence:** `test_unknown_inputs_and_unreadable_lanes_never_silently_become_zero` and `test_slack_lanes_without_arousal_gives_partial_low_confidence_not_full_confidence` pass.
- **Finding (C5):** Worsening from a chronic stagnating need (`delta >= 0.05`) short-circuited `sustained_high` and dropped negative valence 3.6x.
  - **Fix:** Took `max(rise_mag, stagnation_mag)` when both `delta >= VELOCITY_DEADBAND` and `sustained_high` hold (`need_rising_while_stagnating`).
  - **Evidence:** `test_chronic_stagnation_is_monotonic_when_worsening_and_rejects_telemetry_blackouts` passes.
- **Findings (M1–M11 & Minors):** Filtered `:at:` keepalives on `faculty_status_changed` (247/339 live rows); implemented `heat`/`cabinet_hot` deduplication; routed both analysis scripts through `scripts.orion_sql_read.check`/`argv` with `validate_days`; added prior-row lookback and input sorting before `bisect`; fixed `seed_feeling_news_state` mid-episode init and `negative_since` stagnation tracking; normalized `utc(dt)` via `astimezone(timezone.utc)`; rejected non-finite floats in evidence `detail`; added stagnation gap check; tightened all Pydantic schema validators; removed unused `"unknown"` direction; deduplicated replay examples across distinct 60-minute episodes; corrected spec `arousal_transition` row vs transition counts.
  - **Evidence:** All 70 tests pass (`23` in `test_feeling_primitives.py`), `check_body_economy_contract.py` reports `OK`, and the re-run 14-day replay exits 0 with centered valence (`p50=-0.0084`, `mean=-0.0230`).

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** Low
- **Concern:** `feeling_news` hit its 8/day ceiling on 6 of 12 active days in the 14-day replay (`suppressed_cap=368` ticks across capped spans), meaning Patch 1 shadow telemetry should inspect whether `SALIENT_VALENCE` (`0.30`) or `MIN_GAP` (`30 min`) should be tuned slightly stricter before Patch 2 wires candidates into Attention.
- **Mitigation:** Patch 0 is offline-only and Patch 1 runs in shadow mode without touching Attention; `replay_feeling.py` exposes `news_suppressed_by_gap` and `news_suppressed_by_cap` explicitly so capping is never hidden.

## PR link

<pending PR creation>
