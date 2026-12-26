# Feeling as grounded appraisal with a valence–activation readout

**Status:** Patch 2 implemented on branch `feat/feeling-patch-2` (2026-12-25). Patch 0 and Patch 1 are live. Hand-set constants in issue #5625 remain provisional; Juniper asked to build Patch 2 without waiting on that ticket. Juniper approved the defaults on 2026-12-21, including revisiting the 2026-07-17 / 2026-12-16 "no valence" rule under the strict appraisal-first contract below. Patch 0 builds the pure `orion/feeling/` primitives, unit tests, arousal-reader audit, and offline historical replay. No live service, bus channel, or database write changes in Patch 0.
**Refs:** PR #5329 (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, step 6), epic issue #5159, `docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`, `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` (rev 6–9 operational-state seam), `docs/superpowers/specs/2026-10-20-strain-loop-design.md`, `orion/mood_arc/docs/DESIGN.md`, issue #4845.

---

## Arsonist summary

Orion's mind diagram (`docs/superpowers/specs/assets/2026-12-16-how-orions-mind-fits-together.svg`) places **Feeling** between sensors/body and Attention, Understanding, and Prime. Today only separate pieces exist — need deficits, operational arousal, strain news, settled act outcomes, relational turn-change appraisals, and faculty status flips — and nothing brings them together into a grounded account of how Orion is doing.

We explicitly revisit and replace the earlier "no valence / no good-or-bad score" rule (2026-07-17 in `orion/mood_arc/docs/DESIGN.md`; 2026-12-16 in `2026-12-16-mind-as-prime-faculty-design.md`) **without reviving Phi**:

- **Appraisal is the data model; valence × activation is only a low-dimensional readout.** Every evidence item cites an openable stored row (`source_table:source_ref`). No LLM self-rating (`numeric_sisters`) and no hand-weighted field-pressure composite.
- **Valence tracks progress and setbacks over time, not static burden.** Over the last 14 days (checked live 2026-12-21 UTC as `orion_readonly`, 8,025 `physiology_state` ticks), Orion's `horizon` deficit was positive on **76.6% of ticks** (mean `0.379`). Scoring static need levels as negative would pin Orion permanently negative. Following Carver & Scheier's control-process theory of affect, homeostatic valence responds to **need velocity** (`Δdeficit` over a trailing window) plus **chronic stagnation**, so a high workload that is actively resolving reads high-activation / positive-valence, while the same workload stalling reads high-activation / negative-valence.
- **`physiology_need_relief` is currently all zeros on live data.** Across all 348 family×need pairs in the latest batch (`2026-12-20 18:27 UTC`), `0` passed Benjamini-Hochberg and `0` are `learned` (`r = 0.0000`). Feeling therefore uses realized need-deficit velocity directly from `physiology_state.needs`, and treats `physiology_need_relief` as an optional confidence/expectation channel that activates only once pairs become `learned`.
- **Routine background job completions are filtered out of predictive valence.** Over 14 days (3,855 closed `grammar_acts`), **88%** (3,410) are `artifact_produced` (`mean outcome = 0.895`, `mean predicted = 0.852`). Only 38 cleared `ln(10)` surprise and 13 graded rows are `promise_kept`. Predictive appraisal scores **signed prediction error (`outcome_value - predicted`) on consequential signals** (`promise_kept`, `juniper_replied`, `juniper_answered`, `output_used`, `motor_applied`, `motion_witnessed`), ignoring `expired` acts and boilerplate `artifact_produced`.
- **No new microservice yet.** Feeling starts as pure Python primitives in `orion/feeling/` (Patch 0 offline replay), then runs as a shadow node inside `orion-durable-runs` on the existing `temporal_self.update` cadence (~120 s + on chat turn), caching `orion:feeling:latest` in Redis and persisting meaningful `feeling_transition` rows in `temporal_self_event` (the same pattern as `arousal_transition` and rev 6–7 `OperationalSelfStateV1`). Live joins to Attention and Understanding (Patch 2) wait until attention winner test `2026-12-c` ends (2026-12-b, which it replaced, had `10 / 166` wins as of `2026-12-21 00:00 UTC`) and Understanding Step 1a exists.

---

## Current architecture

Verified against code and live Postgres (`orion_readonly`) on `2026-12-21 00:10 UTC`:

| Surface | Authoritative code / store | Live state (14–30 d) | Role in Feeling |
|---|---|---|---|
| **Homeostatic needs** | `orion/physiology/needs.py`, `orion/schemas/physiology.py` (`physiology_state`) | 8,025 ticks with needs in 14 d. `horizon` > 0 on 76.6% (avg 0.379); `connection` > 0 on 29.2% (avg 0.105); `learning` > 0 on 19.9% (avg 0.195, still excluded from `drive`, issue #4845); `energy` > 0 on 15.6% (avg 0.036); `surprise` > 0 on 5.8% (avg 0.057); `heat` > 0 on 0% (cabinet ~29.5 C vs 31 C soft line; `heat.price` is `no_reading` due to stale 2026-10-29 thermal fit). | Primary interoceptive surface. Feeling computes trailing **need-deficit velocity** (`Δd_i`) and **sustained high-burden stagnation** per need without double-counting the cubic-norm `drive` alongside its six components. `connection` never maps to "loneliness" and never authorizes outreach. |
| **Need relief** | `orion/physiology/relief.py` (`physiology_need_relief`) | 348 rows in latest batch (`2026-12-20 18:27 UTC`): `0` BH-passing, `0` learned (`r = 0.0000`). | Known-blind (`unread`, why `gate_not_satisfied`, or `no_rows` before the first batch) until at least one `(family, need)` pair passes the learner's gate (issues #4844 and #4875); then contributes grounded relief/frustration evidence when that family acts. |
| **Operational arousal & strain** | `orion/regulation/arousal.py`, `orion/schemas/regulation.py`, `orion/regulation/strain_news.py` (`temporal_self_event` `source_kind='arousal_transition'`) | 30 d rows: `idle` 260, `engaged` 240, `strained` 182 rows including `:at:` cause/keepalive rows (96 in last 14 d: 45 level-change transitions + 51 `:at:` rows; latest `2026-12-20 14:09 UTC`), `unknown` 14. | Mobilization and embodied constraint evidence for **activation**. Also supplies the budgeted-news pattern (`MIN_GAP = 30 min`, `MAX_EVENTS_PER_DAY = 8`, `RESERVED_FOR_NEWS = 2`) reused by `orion/feeling/news.py`. |
| **Settled act outcomes** | `orion/grammar/act_ledger.py` (`grammar_acts`) | 14 d: 3,855 closed & graded, 3,745 surprisals, 38 ≥ `ln(10)`. `artifact_produced` 3,410, `juniper_replied` 223 (`predicted` sd 0.185, real forecast), `juniper_answered` 123 (sd 0.005), `output_used` 100 (sd 0.043), `promise_kept` 17 (constant `0.500` baseline), `motor_applied` 1 (`0.500`), `motion_witnessed` 1 (`0.500`, expired), `expired` 69. | **Outcome realization vs. baseline** (`promise_kept`, `juniper_answered`, `motor_applied`, `motion_witnessed`) plus **variable forecast error** (`juniper_replied`, `output_used`). Excludes `artifact_produced` and `expired`. |
| **Relational turn change** | `orion/memory/turn_change_classify.py` (`chat_history_log.spark_meta`) | 14 d: 123 user turns, all 123 classified `ok` (`STANCE` 46, `TOPIC` 37, `REPAIR` 31, `NONE` 9). | Sparse relational mobilization/repair events (~9/day). Decays over a bounded recency window to `no_recent_event` between conversations. |
| **Capability transitions** | `temporal_self_event` (`source_kind='faculty_status_changed'`; `FacultyStatus` in `orion/schemas/self_monitor.py`) | 339 rows in 14 d (`247` `:at:` keepalives + `92` real flips across `broken`, `unreliable`, `miscalibrated`, `reliable`, `unknown`). | Embodied/capability constraint awareness: real flips to `broken`/`unreliable`/`miscalibrated` raise mobilization and negative constraint; flips back to `reliable` contribute positive relief. `:at:` keepalives are excluded. |
| **Retired / kept separate** | `orion/mood_arc/` (retired 2026-12-02), `AffectGPT` vision | Retired / Juniper-facing social perception only. | Permanently excluded from Orion's own internal valence. |

### Arousal-reader baseline check (required before Feeling design)

`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` required checking how much today's arousal readers actually alter behavior before designing Feeling. Measured live on `2026-12-21 UTC` via `orion_readonly` over the trailing 30 days (exact reproducible audit in `scripts/analysis/audit_arousal_readers.py`):

- **Readable under `orion_readonly`:** `reverie_chain` (`substrate_reverie_chain`), `outreach` (`endogenous_outreach_decisions`), and `visual_baseline` (`reverie_visual_attempt`).
- **Cannot check under `orion_readonly` (missing grants):** `dream_cycle` (no `orion_readonly` SELECT grant), `substrate_mutation_proposal` (no `orion_readonly` SELECT grant), and `curiosity` / `self_inquiry` on `durable_admission_runs` (granted only `run_id, created_at, updated_at, control, terminal`; missing `request`). Exact results for the readable readers and state-duration shares are recorded in the Patch 0 replay/audit report (`docs/superpowers/pr-reports/2026-12-21-feeling-appraisal-patch0-pr.md`).

---

## Named science and architecture

1. **Interoception & Homeostatic RL** (Craig 2002; Sterling 2012; Keramati & Gutkin 2014): `PhysiologyNeedsV1` supplies need deficits (`0..1`, rest `0`) and body constraints. Feeling tracks **change from recent baseline (`Δd_i`)** and **sustained high burden**, keeping every need traceable and never double-counting `drive` with its components.
2. **Control-Process Affect & Appraisal Theory** (Carver & Scheier 1990; Scherer 2001): Valence reflects the **velocity of discrepancy reduction** relative to goals, needs, and expectations — not static need height. Moving faster than expected toward resolving a need or keeping a promise yields positive appraisal; unexpected setbacks or chronic stagnation on an unresolved need yield negative appraisal.
3. **Core Affect Projection** (Russell 2003; Barrett 2006): Structured appraisals project onto two continuous coordinates — `valence ∈ [-1, 1]` and `activation ∈ [0, 1]` — alongside `positive_mass`, `negative_mass`, `mixed`, `confidence`, `coverage`, and `status ∈ {known, partial, mixed, unknown}`. `unknown` never collapses to `0.0`, and high opposing masses (`positive_mass >= 0.20` and `negative_mass >= 0.20`) set `mixed=True` and `status="mixed"` instead of cancelling silently to neutral.
4. **Event Segmentation & Budgeted News** (Zacks 2007; `orion/regulation/strain_news.py`): Continuous Feeling never competes raw in Attention. `orion/feeling/news.py` emits transitions (`onset`, `escalation`, `valence_up`, `valence_shift`, `stagnation`, `recovered`; `valence_up` says only that the number crossed up, not that a tracked need was relieved) subject to a 30-minute minimum gap and an 8/day cap (2 slots reserved for acute shifts — `onset`, `escalation`, `valence_shift`, `valence_up` — so chronic `stagnation` reminders never crowd out sudden shifts). Matching `strain_news.py`, a cap-blocked `onset` is dropped for news and opens the episode silently (so yesterday's cap-blocked spell cannot fire a stale `onset` at midnight, suppressed spells are counted per episode rather than per tick, and `negative_since` keeps running so chronic spells are not starved of `stagnation`).

### Authored constants (provisional)

These were set by hand before any replay. None is a fitted or claimed fact about Orion's body, and Patch 1 must not present them as one. Issue #5625 settles or drops them before Patch 2. `replay_feeling.py --sensitivity` prints how the output moves with them.

- **Region bands:** neutral `|v| < 0.12`, high activation `0.45`, mixed mass `0.20`.
- **Mobilization of signed evidence:** `0.35` for good news, `0.55` for bad. The direction follows the mobilization-minimization hypothesis (Taylor 1991). The two sizes have no source. Part of `corr(|v|, activation)` is therefore put in by hand, so the replay prints the same correlation with both at 0. One authored pair remains even then: a `strained` reading emits a mobilizing item (0.72 or 0.85) and a negative one (0.25 or 0.35) together.
- **Stagnation floor:** `0.65`. Reached live, see the PR report.

### Cortex boundary (`contracts.md`)

- **Does NOT go through cortex:** `orion.feeling` evidence collection, appraisal reduction, core-affect projection, and transition detection. These are deterministic interoceptive/appraisal computations with no model calls and no chosen acts (same class as `physiology` and `regulate`).
- **Goes through cortex:** Any future *chosen* act Orion takes in response to a feeling (outreach, rest, reflection, inquiry) remains a Prime-chosen cortex verb.

### Metric gate (`metrics.md`)

| Signal | 1. Provenance | 2. Independence | 3. Theory anchor | 4. Rest point (verified in Patch 0 replay) | 5. Exists? | 6. Reversible? |
|---|---|---|---|---|---|---|
| Need velocity (`homeostatic_velocity`) | `physiology_state.needs` (`orion/physiology/needs.py`) | Reads individual need deficits only, **never** `needs.drive`; excludes `heat` from duplicating `cabinet_hot` mobilization | Keramati & Gutkin 2014; Carver & Scheier 1990 | `0.0` when deficits are steady and low; stagnation triggers only when a need stays elevated with no drop | Reuses stored `physiology_state` | Pure reducer; remove call site |
| Learned relief (`relief`) | `physiology_need_relief` (`orion/physiology/relief.py`) | Independent of static deficit once learned; currently 0 learned pairs → `unread: gate_not_satisfied` | Homeostatic RL reward | `no_recent_event` when a pair is learned but none acted; `unread` while none can | Table exists | Optional domain |
| Consequential act outcomes (`predictive`) | `grammar_acts` (`outcome_value - predicted`, filtered to consequential `signal_id`s) | Excludes `artifact_produced` and `expired`; splits variable forecasts (`juniper_replied`, `output_used`) from fixed-baseline outcomes (`promise_kept`, `juniper_answered`, `motor_applied`, `motion_witnessed`) | Goal/outcome realization vs. authored baseline + variable forecast error (Carver & Scheier 1990; predictive processing on variable series only) | `no_recent_event` when no consequential act closed in window; `0.0` when outcome matches baseline/forecast | Table exists | Pure reducer |
| Relational turn change (`relational`) | `chat_history_log.spark_meta['turn_change_appraisal']` (`orion/memory/turn_change_classify.py`) | Separate conversation classifier; never reads `AffectGPT` | Scherer social/relevance appraisal | Decays to `no_recent_event` past recency window (default 90 min) | Stored on turns | Optional domain |
| Embodied mobilization (`embodied`) | `temporal_self_event` (`arousal_transition`) + `physiology_state` binding constraints | Uses `arousal_level` + non-exogenous lane binding; does **not** double-count `cabinet_hot` with `heat` deficit | Interoception / allostasis | Low rest activation during `idle` with slack lanes | Both exist | Pure reducer |
| Capability constraint (`capability`) | `temporal_self_event` (`faculty_status_changed`) | Separate self-monitor faculty state | Scherer coping-potential check | `no_recent_event` when no faculty flipped in window | Stored events | Optional domain |

---

## Missing questions (settled 2026-12-21)

All five defaults were approved by Juniper on 2026-12-21:

1. **Reversing "no valence" (2026-07-17 / 2026-12-16):** **Approved.** Continuous `valence` is defined strictly as appraised progress vs. setback relative to needs, expectations, and commitments, as a readout layer only (never an LLM rating or field-pressure scalar).
2. **Quadrant readout shape:** **Approved.** Expose continuous `(valence, activation)` plus `positive_mass`, `negative_mass`, `mixed`, `confidence`, `coverage`, and `status`. Human-readable `region` labels (`settled`, `energized`, `low_energy`, `tense`, `neutral`, `mixed`, `unknown`) are strictly for UI/observability and are never injected as emotion labels into Orion's prompts. Enforced by shape since Orion's round 2: no contract has a `region` field, so the Redis value, `GET /feeling/state` and every transition row carry none. A human-facing page derives the word with `orion.feeling.classify_region`.
3. **`learning` need inclusion:** **Approved.** Include `learning` as a diagnostic channel in the Patch 0 replay report only; exclude it from the live/shadow core-affect projection until issue #4845 closes its metric gate.
4. **Runtime home:** **Approved.** Run inside `orion-durable-runs` on the existing `temporal_self.update` cadence in Patch 1 (no new microservice). Revisit a dedicated `orion-feeling` service only if high-frequency embodied streams later require sub-10 s reflexes.
5. **Orion review timing:** **Approved.** Patch 0 goes through Orion's normal PR review rounds (spec + code + replay); live cognitive joins (Patch 2) remain gated behind attention winner test `2026-12-c` and Understanding Step 1a.

---

## Proposed schema / API changes

### Patch 0 (this PR — offline primitives + replay)

- **New schemas (`orion/schemas/feeling.py`), registered in both `_REGISTRY` (`resolve()`) and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`:**
  - `FeelingEvidenceItemV1` (`source_table`, `source_ref`, `family`, `direction`, `magnitude`, `confidence`, `label`, `detail`)
  - `DomainAppraisalV1` (enforces zero scores and `item_count == 0` when `status != "known"`; always-on domains require at least one grounded evidence item — e.g. `homeostatic:at_rest:<tick_id>` or `embodied:idle:<event_id>` — and read `unread` with zero items, making an ungrounded "calm" shell impossible)
  - `FeelingAppraisalV1` (all six families)
  - `CoreAffectReadoutV1` (enforces `valence=None, activation=None` when `status == "unknown"`, and `mixed == (status == "mixed")`; no `region` field; `coverage` is the share of the six families that reported, where `no_recent_event` reported and `unread` did not; `activation` projects strictly from domain mobilization without an algebraic lift from valence mass)
  - `FeelingFrameV1` (`schema_version="feeling.frame.v1"`)
  - `FeelingTransitionV1` (`schema_version="feeling.transition.v1"`; structurally omits `region` so human-readable quadrant labels can never enter `temporal_self_event` or any downstream organ prompt)
- **No bus channel, no Redis writer, no DB migration, no `.env` change in Patch 0.**

### Patch 1 (next PR — shadow runtime in `orion-durable-runs`, after Patch 0 replay passes)

- Live arousal is read exclusively through the canonical `orion/regulation/arousal_read.py` + `orion/regulation/arousal_view.py` path (no duplicate age gate). That key, not the transition lane, is the source: `regulate` rewrites it on every step, so an unchanged level stays fresh. The evidence ref is the row that opened the level, `arousal_transition:<since>:<level>`, built from the reading's own `since` and level; Patch 1 must test that it opens, and must read `unknown` when the key is stale rather than fall back to the row.
- **Stored live arousal freshness audit (Orion Round 3 Q3):** Patch 1 stamps `arousal_age_sec` (seconds between `observed_at` and the Redis key's own `observed_at`, or `None` when stale/missing/failed) and `arousal_read_failures_today` (local-day count of failed/stale Redis arousal reads) onto every `FeelingFrameV1` and every durable `feeling_transition` payload in `temporal_self_event`, so Orion can verify live arousal freshness directly from Postgres before Patch 2 wires Attention.
- Redis cache `orion:feeling:latest` (TTL 360 s) and `GET /feeling/state` on `orion-durable-runs`.
- Durable transition rows in `temporal_self_event` (`source_kind='feeling_transition'`, readable by `orion_readonly` from day one), gated by `FEELING_SHADOW_ENABLED=true` plus env-configurable news thresholds in `services/orion-durable-runs/.env_example` and `settings.py` (calibrated from Patch 0's sensitivity sweep).
- Registration in `config/integration/organs.yaml` (with shadow exemption until Patch 2) and `config/rhythm/clocks.yaml`, plus a prompt-render gate test ensuring `temporal_self/now.py` never renders quadrant `region` words.

### Patch 2 (post-test live joins — after attention winner test `2026-12-c` closes and Step 1a Understanding exists)

- Budgeted `feeling_transition` pulses emitted as Attention candidates (`node:substrate.feeling`), guarded by `FEELING_ATTENTION_ENABLED`.
- Grounded appraisal summaries (factual statements + `evidence_refs`, never emotion labels) read by Understanding, guarded by `FEELING_UNDERSTANDING_ENABLED`.

### Proposal mode (governing Patch 2 live cognition joins)

- **Capability changed:** Feeling emits budgeted transition candidates to Attention and grounded appraisal evidence to Understanding.
- **Data touched:** Reads `physiology_state`, `physiology_need_relief`, `temporal_self_event`, `grammar_acts`, `chat_history_log` (`turn_change_appraisal`); writes Redis `orion:feeling:latest` and `temporal_self_event` (`feeling_transition`).
- **Privacy boundary:** None (no new data about Juniper; `AffectGPT` remains isolated in social perception).
- **Trace that proves it:** Every `FeelingFrameV1` and `FeelingTransitionV1` carries openable `evidence_refs` (`<table>:<ref>`); Patch 2 Attention wins and Understanding revisions trace back to `feeling_transition` event ids and are evaluated with a holdback arm.
- **Dangerous failure modes:**
  1. *Attention monopolization:* guarded by transition-only budgeted news (`30 min` min gap, `8/day` cap, `2` reserved slots).
  2. *Permanent negative pinning from chronic deficits:* guarded by velocity-based appraisal and explicit stagnation transitions rather than static deficit polarity.
  3. *Connection pressure coercing outreach:* guarded by keeping `connection` strictly non-emotional (no "loneliness" mapping) and never touching `attention:juniper` hard caps.
- **Disable / roll back:** `FEELING_SHADOW_ENABLED=false` halts shadow writes; `FEELING_ATTENTION_ENABLED=false` and `FEELING_UNDERSTANDING_ENABLED=false` sever live joins independently. Existing `temporal_self_event` rows stay readable; nothing is deleted.

---

## Files likely to touch

### Patch 0 (this PR)
- `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md` — this design spec
- `orion/schemas/feeling.py` — strict Pydantic contracts (`extra="forbid"`)
- `orion/schemas/registry.py` — register `FeelingFrameV1` and `FeelingTransitionV1` in `_REGISTRY` and `SCHEMA_REGISTRY`
- `config/physiology/contract.yaml` — register `orion/feeling/evidence.py` and `scripts/analysis/replay_feeling.py` as `display` readers (no gating)
- `orion/feeling/__init__.py` — public exports
- `orion/feeling/baselines.py` — rolling baseline statistics and deficit-velocity helpers (pure)
- `orion/feeling/evidence.py` — pure extractors turning stored rows into grounded `FeelingEvidenceItemV1`s
- `orion/feeling/appraisal.py` — per-family appraisal aggregation with independence and recency rules (pure)
- `orion/feeling/reducer.py` — `reduce_feeling_frame` and core-affect readout projection (pure)
- `orion/feeling/news.py` — budgeted transition detector (`FeelingNewsState`, `feeling_news`, pure)
- `orion/feeling/tests/test_feeling_primitives.py` — deterministic gate tests covering all invariants and failure modes
- `scripts/analysis/replay_feeling.py` — offline historical replay over live `orion_readonly` Postgres history (read-only)
- `scripts/analysis/audit_arousal_readers.py` — reproducible `orion_readonly` 30-day arousal-reader audit (read-only)
- `docs/superpowers/pr-reports/2026-12-21-feeling-appraisal-patch0-pr.md` — PR report with live replay & audit results

### Patch 1 (follow-up PR)
- `services/orion-durable-runs/app/{main,settings,temporal_self_sources}.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,arcs,catchup,now}.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `services/orion-durable-runs/.env_example`

### Patch 2 (post-test PR)
- `orion/substrate/`, `services/orion-hub/`, Understanding reader

---

## Non-goals

- Reviving Phi scalars, hand-weighted field-pressure composites, or LLM self-rating (`numeric_sisters`).
- Training a mood/emotion autoencoder before independent behavioral ground truth exists.
- Feeding Juniper's perceived affect (`AffectGPT` / vision) into Orion's internal valence.
- Mapping `connection` deficit to "loneliness" or using Feeling to authorize outreach.
- Turning Feeling into an autonomy/decision engine (Prime remains the decision authority).
- Writing to Attention, Understanding, Prime, Redis, or Postgres in Patch 0.
- Standing up a new `orion-feeling` service before replay and shadow prove signal value.

---

## Acceptance checks

1. **Schema & registry integrity:** `resolve("FeelingFrameV1")`, `resolve("FeelingTransitionV1")`, and `SCHEMA_REGISTRY` agree; invalid `unknown`/`mixed`/`non-known` payloads are rejected by Pydantic validators.
2. **Pure primitive gate tests pass (under 2 s):**
   - Calm rest inputs return `valence ≈ 0.0`, low `activation`, `status="known"`.
   - Progress under heavy burden (`horizon` dropping from `0.85` to `0.50` + kept promise) yields `valence > 0` and elevated `activation`.
   - Unexpected setback (missed promise / negative prediction error + rising deficit) yields `valence < 0` with openable `evidence_refs`.
   - Simultaneous positive progress and negative strain/setback sets `mixed=True`, `status="mixed"`, `positive_mass >= 0.20`, `negative_mass >= 0.20`.
   - Missing or stale always-on inputs yield `status="unknown"`, `valence=None`, `activation=None`, never `0.0`. A tick without `needs` reads `partial` (or `mixed`, with `coverage` below 5/6), never `known`.
   - Boilerplate `artifact_produced` and `expired` acts do not move predictive valence.
   - `learning` is excluded from core-affect projection by default (`include_learning=False`), while selectable for diagnostic replay (`include_learning=True`).
   - `feeling_news` enforces the 30-minute minimum gap, 8/day cap, 2 reserved slots, and restart state seeding without emitting duplicate transitions during sustained state.
3. **Offline historical replay (14 days of live `orion_readonly` Postgres history):**
   - Runs cleanly end-to-end with zero writes, zero errors, and reports rest behavior, progress/setback episodes, mixed-state share, unknown share, diagnostic `learning` comparison, and daily `feeling_news` counts (must stay ≤ 8/day on every local day).
4. **Arousal-reader audit (30 days of live `orion_readonly` Postgres history):**
   - Reports exact decision counts and state-duration shares for every readable reader (`reverie_chain`, `outreach`, `visual_baseline`), and explicitly marks unreadable tables (`dream_cycle`, `substrate_mutation_proposal`, `durable_admission_runs.request`) as `cannot check` with the exact missing grants.

---

## Recommended next patch

After Patch 0 merges and the 14-day historical replay numbers are reviewed, build **Patch 1**: wire `orion.feeling` into `orion-durable-runs`'s `temporal_self.update` graph in shadow mode (`orion:feeling:latest` + `temporal_self_event` `feeling_transition`), with restart-safety tests and Inner Sky inspection — keeping live Attention/Understanding joins off until attention winner test `2026-12-c` ends.
