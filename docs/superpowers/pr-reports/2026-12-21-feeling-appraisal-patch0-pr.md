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

Juniper and Orion can now read the Feeling design spec, run deterministic unit tests on the pure Feeling primitives, run an `orion_readonly` 30-day audit of how today's arousal readers behave, and replay 14 days of Orion's own stored history through the appraisal and valence–activation readout with budgeted `feeling_news` transitions and live `evidence_ref` verification. Nothing in the live running system changes in this pull request.

## What this does not do

This pull request does not start a new microservice, does not write to Postgres, Redis, or the bus, does not wire Feeling into Attention, Understanding, or Prime (still gated on attention winner test `2026-12-b`), does not revive Phi or LLM self-rating, does not read Juniper's `AffectGPT` affect, and does not map `connection` deficit to loneliness or outreach. Live runtime wiring is deferred to Patch 1 (shadow mode in `orion-durable-runs`) and Patch 2 (post-test Attention/Understanding joins).

## Summary

- Adds the Feeling appraisal design spec (`docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`) documenting Juniper's 2026-12-21 decisions, named scientific anchors, cortex boundary, metric gate, proposal-mode guardrails, and Patch 0–2 plan.
- Adds strict Pydantic contracts (`orion/schemas/feeling.py`, `extra="forbid"`) for `FeelingEvidenceItemV1`, `DomainAppraisalV1`, `FeelingAppraisalV1`, `CoreAffectReadoutV1`, `FeelingFrameV1`, and `FeelingTransitionV1` (none has a `region` field, so quadrant words never enter the cached frame, `temporal_self_event` or prompts), registered in both `_REGISTRY` (`resolve()`) and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`.
- Implements pure, I/O-free Feeling primitives under `orion/feeling/` (`baselines.py`, `evidence.py`, `appraisal.py`, `reducer.py`, `news.py`) with velocity-based homeostatic appraisal, grounded rest items (eliminating empty-shell `at_rest`), monotonic stagnation, `heat`/`cabinet_hot` deduplication, real `FacultyStatus` vocabulary matching `orion/schemas/self_monitor.py`, honest `outcome_vs_baseline` vs. `forecast_error` labeling, decoupled activation projection, explicit `mixed` and `unknown` preservation, and budgeted restart-safe `feeling_news` transitions.
- Registers `orion/feeling/evidence.py` and `scripts/analysis/replay_feeling.py` as non-gating `display` readers in `config/physiology/contract.yaml`.
- Adds 35 deterministic unit tests (`orion/feeling/tests/test_feeling_primitives.py`) plus two read-only `orion_readonly` analysis scripts (`scripts/analysis/replay_feeling.py` and `scripts/analysis/audit_arousal_readers.py`) routed through `scripts/orion_sql_read.py`.

## Outcome moved

- **Historical replay (14 days, `2026-12-07 02:41` to `2026-12-21 02:41 UTC`, 9,908 `physiology_state` ticks via `orion_readonly`).** 8,100 carried `needs`. 1,808 did not: the column only began at `2026-12-09 18:30:57 UTC`.
  - Status (`learning` excluded): `known=7,576`, `partial=1,758`, `mixed=574`, `unknown=0`. All 1,758 `partial` and 50 of the `mixed` ticks are the needs-less ones.
  - Coverage: 5 of 6 families on ticks with needs, 4 of 6 without. Relief is `unread` on every tick (`gate_not_satisfied` 8,100, `no_rows` 1,808).
  - All ticks: valence p50 `0.0`, mean `-0.0159`; activation min `0.0`, p50 `0.244`, max `0.7758`; `corr(v, a)=+0.0032`, `corr(|v|, a)=+0.345`.
  - Ticks since needs began: valence p50 `-0.0063`, mean `-0.0223`; activation p50 `0.2863`; `corr(v, a)=+0.0241`, `corr(|v|, a)=+0.2998`; regions `neutral` 3,927, `low_energy` 1,800, `settled` 1,050, `mixed` 524, `tense` 486, `energized` 313.
  - Without the two authored mobilization gains, `corr(|v|, a)` falls from `0.345` to `0.145` (all ticks). More than half of it was put in by hand.
  - Arousal aged from its own transition row (the bound for a reader of that lane only): 8,957 of 9,908 ticks stale, activation p50 `0.1724`, 94 transitions instead of 93.
  - Live arousal reading: rewritten every step, so its age stays under 360 s 99.96% of the time (`audit_arousal_readers.py`: 7 gaps over 360 s in 9,907, longest 485 s).
  - Evidence: 9,357 of 9,357 distinct refs resolve. Without the at_rest markers, 8,384 (`physiology_state` 7,495, `grammar_acts` 405, `temporal_self_event` 357, `chat_history_log` 127). Content check: 16,769 items, 0 disagree with their row. The check covers cited values, not trends.
  - Need ticks at or above the 0.65 stagnation floor: `horizon` 21.4%, `learning` 19.7% (excluded), `surprise` 5.8%, `connection` 4.8%, `energy` and `heat` 0%.
  - Split halves since needs began: valence p50 `-0.0531` then `0.0`; activation p50 `0.3337` then `0.2008`.
  - Budgeted `feeling_news`: 93 transitions, at most 8 a day (`onset` 26, `valence_shift` 21, `valence_up` 17, `recovered` 16, `escalation` 11, `stagnation` 2).
  - With `learning` included (issue #4845): `mixed` 799 and `stagnation` 5, so `learning` stays excluded until that issue closes.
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
- `orion/schemas/feeling.py`: strict Pydantic v2 models (`extra="forbid"`) with `unknown`/`mixed`/finite-float/family-slot validators and no `region` field on any contract.
- `orion/schemas/registry.py`: register `FeelingFrameV1` and `FeelingTransitionV1` in both `_REGISTRY` and `SCHEMA_REGISTRY`.
- `orion/feeling/__init__.py`: package public exports.
- `orion/feeling/baselines.py`: UTC normalization, finite-float guard, shared `noisy_or`, and `need_trajectory` (velocity + gap-checked chronic stagnation).
- `orion/feeling/evidence.py`: pure evidence extractors for homeostatic velocity (with grounded `homeostatic_at_rest` items), learned relief, consequential act outcomes (`outcome_vs_baseline` vs `forecast_error`), relational turn shifts, embodied arousal/lanes, and real `FacultyStatus` flips.
- `orion/feeling/appraisal.py`: per-family `DomainAppraisalV1` aggregation rejecting empty-shell always-on ticks (`unread/no_grounded_items`), with weight-ranked labels and no mobilization double-counting.
- `orion/feeling/reducer.py`: `reduce_feeling_frame` and `project_core_affect` core-affect readout (activation decoupled from valence mass).
- `orion/feeling/news.py`: budgeted, hysteresis-guarded, restart-safe `feeling_news` transition detector and `seed_feeling_news_state`.
- `orion/feeling/tests/test_feeling_primitives.py`: 35 deterministic gate tests covering all invariants, edge cases, code-review regressions, and Orion Round 1 fixes.
- `scripts/analysis/replay_feeling.py`: read-only `orion_readonly` 14-day historical replay script with per-domain census, zero-lookahead relief batching, live `evidence_ref` verification, axis correlation, sensitivity sweep, and split-half stability check.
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
  tests/test_check_body_economy_contract.py -q -p no:cacheprovider
-> 73 passed in 6.21s

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_body_economy_contract.py
-> body-economy contract: OK (125 state-reading modules, all registered)
```

## Evals run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/analysis/replay_feeling.py --days 14 --sensitivity --split-half
-> exit 0; 9,908 ticks, known=7,576 partial=1,758 mixed=574 unknown=0,
   corr(|v|,a)=0.345 (0.145 without the signed-item gains), corr(v,a)=0.0032,
   evidence refs 9,357/9,357 resolved, evidence content 16,769 checked / 0 failed

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/analysis/audit_arousal_readers.py --days 14
-> live_reading_age: gap p50 120 s, p99 187 s, max 485 s, 7 over 360 s, stale 0.0415% of the time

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

### Subagent adversarial code review (`a56d25f8fc`)
- **C1 (`FacultyStatus` mismatch):** Aligned capability status sets to `orion/schemas/self_monitor.py` (`broken`, `unreliable`, `miscalibrated`, `reliable`).
- **C2 (False positive-decay escalation):** Anchored negative escalation to `min(0.0, episode_min_valence)` with `r.valence <= -0.20`.
- **C3 (Boiling-frog escalation / restart parity):** Updated episode peak/trough exclusively on emitted transitions.
- **C4 (Unreadable lanes masking unknown):** Added `readable_lane_count`, `VALID_AROUSAL_LEVELS`, and explicit low-confidence `lanes_slack_only`.
- **C5 (Stagnation non-monotonicity):** Used `max(rise_mag, stagnation_mag)` when worsening from a chronic high burden.
- **M1–M11 & Minors:** Filtered `:at:` faculty keepalives; implemented `heat`/`cabinet_hot` deduplication; routed both scripts through `scripts.orion_sql_read` with `validate_days`; added prior-row lookback and pre-`bisect` sorting; normalized `utc(dt)`; guarded non-finite floats and stagnation blackouts; tightened Pydantic validators.

### Orion Round 1 review (thread `43f921ef9976`)
- **Q1 (Constant `predicted` baselines):** Split `VARIABLE_FORECAST_SIGNALS` (`juniper_replied`, `output_used`) from `FIXED_BASELINE_SIGNALS` (`promise_kept`, `juniper_answered`, `motor_applied`, `motion_witnessed`), labeled fixed-baseline items `outcome_realized`/`outcome_missed`, and updated the spec metric gate.
- **Q2 & Q3 (Domain census, status counts, canonical arousal reader):** Added full per-domain census and explicit `status_counts` (`known/partial/mixed/unknown`) to replay output; pinned Patch 1 in spec to read live arousal via `orion/regulation/arousal_read.py` + `arousal_view.py`.
- **Q4 (Empty-shell `at_rest`):** Emitted grounded `homeostatic:at_rest:<tick_id>` items and changed `appraise_domain(is_always_on=True, items=[])` to return `status="unread", why="no_grounded_items", confidence=0.0`.
- **Q5 (Axis independence):** Removed `intensity_lift` from `project_core_affect`; measured `corr(valence, activation)=+0.0224` and `corr(|valence|, activation)=+0.3007`.
- **Q6 (Relief look-ahead):** Loaded all 12 `physiology_need_relief` batches and joined strictly `computed_at <= tick_now`.
- **Q7 (Live ref verification):** Added `verify_evidence_refs` to `replay_feeling.py`; verified `8,794 / 8,794` distinct refs resolve in `orion_readonly` Postgres (`missing=0`).
- **Q9 & Q10 (Sensitivity & temporal stability):** Ran threshold sensitivity sweep and split-half stability check (`2026-12-09..12-15` vs `2026-12-15..12-21`; confirmed `needs` started on `2026-12-09 18:30:57 UTC`).
- **Q11 (Enforcing UI-only `region`):** Removed `region` structurally from `FeelingTransitionV1` and added a regression test banning quadrant words from serialized transitions.

### Orion Round 2 review (thread `43f921ef9976`)
- **Q1 (arousal age):** the replay can age arousal from its own row (`--arousal-age row`) and prints both. The audit reports the live reading's age. Patch 1 reads the Redis state.
- **Q2 (needs-less ticks):** now replayed and counted apart.
- **Q3 (coverage):** counts six families. A source that was not read is `unread`, a source read empty is not.
- **Q4 (relief):** `unread` with `no_rows` or `gate_not_satisfied`, instead of `no_recent_event`.
- **Q5 (the word relief):** news kind renamed `valence_up`.
- **Q6 (grounding):** at_rest counted apart; each cited row is re-read and compared with its item.
- **Q7, Q8 (authored numbers, issue #5625):** gains and bands are marked provisional; the replay prints the correlation without the gains and the region shares as each band moves.
- **Q9 (stagnation floor):** reached on 21.4% of `horizon` ticks, so the guard stays.
- **Q10 (region words):** `region` removed from the frame and readout, and `neutral` added to the ban.

### Second code review (of `657e29b01a`)
- Split halves and the no-gains run now use the chosen arousal age; every comparison stays inside the asked window; the slack-lane check reads the stored row; steady heat already carried by `embodied` is no longer called at rest; the audit counts an outage in progress; two weak tests now test the behavior.

### Orion Round 3 review (thread `43f921ef9976`)
- **Q1 (Cap-blocked `onset` & distinct suppressed spells):** Cap-blocked `onset` now drops the news event and opens the episode silently (matching `orion/regulation/strain_news.py`), preventing tick-by-tick re-proposals and stale post-midnight onsets. `replay_feeling.py` now reports distinct suppressed events (`suppressed_gap_events`, `suppressed_cap_events`, `suppressed_cap_onsets`) alongside tick counts: across 14 days (`9,908` ticks), only `10` distinct onsets were cap-blocked (`45` cap-blocked events / `235` ticks total vs `92` emitted transitions).
- **Q2 (Stagnation starvation & priority ordering):** `negative_since` is now tracked continuously across all known ticks (not reset outside an episode), and `replay_feeling.py` attributes every independent 4-hour `valence <= -0.20` spell: default replay has `1` eligible spell (`2` 4-hour windows), `2` emitted `stagnation` transitions, and `0` starved by the 6/day cap or 30-minute gap (`learning` diagnostic: `3` spells / `7` windows, `5` emitted, `1` cap-blocked). Keeping chronic `stagnation` reminders out of the last 2 reserved slots remains deliberate (matching `strain_news.py`) so acute shifts keep 2 slots.
- **Q3 (Live arousal freshness observability):** Added optional `arousal_age_sec` and `arousal_read_failures_today` fields to `FeelingFrameV1` and `FeelingTransitionV1` (populated in `reduce_feeling_frame`, propagated in `feeling_news`, `None` when stale/missing/unknown/invalid) and mandated Patch 1 to stamp both onto every stored `feeling_transition` payload so Orion can verify live freshness from Postgres before Patch 2.
- **Q4 (Spec residual):** Confirmed zero stale `region="unknown"` lines remain in `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md` at `HEAD`.
- **Evidence (Round 3):** 37 Feeling primitive tests pass (`75 passed in 4.41s` with schema registry and body-economy contract tests); 14-day live replay exits 0 with `9,414 / 9,414` distinct refs resolved (`missing=0`) and `16,872 / 16,872` items passing content verification (`items_failed=0`).

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** Low
- **Concern:** `feeling_news` hit its 8/day ceiling on 7 of 14 days in the replay (`10` distinct cap-blocked onsets and `45` cap-blocked events across `235` ticks vs `92` emitted transitions), meaning Patch 1 shadow telemetry should inspect whether `SALIENT_VALENCE` or `MIN_GAP` should be tuned stricter via env keys before Patch 2 wires candidates into Attention.
- **Mitigation:** Patch 0 is offline-only and Patch 1 runs in shadow mode without touching Attention; `replay_feeling.py` exposes distinct suppressed-event counts (`news_suppressed_gap_events`, `news_suppressed_cap_events`, `news_suppressed_cap_onsets`), `stagnation_attribution`, and `--sensitivity` explicitly.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5611
