# Understanding Step 1a (Shadow Standing Picture) — Implementation Design

Status: PROPOSAL for Orion's review and Juniper's build yes (implements Step 1a of [2026-12-16-mind-as-prime-faculty-design.md](2026-12-16-mind-as-prime-faculty-design.md), merged in PR #5329; epic issue #5159).

## Arsonist summary

Between chat turns, Orion has no persistent structured picture of what recent events mean for their current concerns — `PrimeStateV1.last_reading` is 600 characters of ungrounded prose replaced on every thought, and Mind's semantic claims run only on demand. Step 1a adds **Understanding** as a shadow durable workflow (`mind.understanding`) inside `orion-durable-runs` on the `metacog_background` route (falling back to `agent` only if needed), writing strictly append-only versioned claims (`mind.understanding.v1`) into dedicated Postgres tables readable by `orion_readonly` from day one, graded asynchronously on a separate background judge route with synthetic negative-pair checks and enforced model independence. Prime, Intent, `temporal_self_event`, and `experience_use` do **not** read or write Understanding in Step 1a, so attention winner test `2026-12-b` (issue #5350) stays completely undisturbed.

## Current architecture

- **Mind Step 0 (PR #5277, live since 2026-12-16 20:01 UTC):** Keeps wrapped semantic claims instead of dropping them. Live check on `orion_scope.mind_run_phase` (issue #5281, 7-day window closes 2026-12-23 20:01 UTC; denominators are total `semantic_synthesis` runs in the window):
  - `metacog` (background 9B): **78 / 84** runs emitted wrapped format (6 unwrapped); **78 / 78** wrapped runs kept >= 1 claim (`zero_claims = 0`, avg `12.7 s`), **0 / 84** `semantic_synthesis_empty` (down from 68 / 82 before PR #5277).
  - `metacog_turn` (Juniper's turns): **15 / 47** runs emitted wrapped format (32 unwrapped JSON, parsed normally rather than `no_valid_claims`); **15 / 15** wrapped runs kept >= 1 claim (`zero_claims = 0`, avg `11.4 s`), **0 / 47** `semantic_synthesis_empty`.
  - `agent`: **0 / 1,310** runs wrapped (unwrapped format throughout), **0 / 1,310** `semantic_synthesis_empty`.
  - Regression test signal (`services/orion-mind/app/engine.py:958`): `count(*) FILTER (WHERE error_code = 'semantic_synthesis_empty')` over total `semantic_synthesis` phase rows (currently **0 / 1,441** across all routes; the 34 non-null errors in the window were all `mind_http_timeout`), paired with `raw_claim_count > 0` / `filtered_claim_count` telemetry.
  - Note: Step 1a does **not** consume Mind's `metacog_turn` outputs; it runs its own dedicated `synthesize` call on `metacog_background` (reusing the wrapped-claim parser hardened by PR #5277).
- **Durable run durability (issue #5335):** `AdmissionRuntime` drives all live admitted workflows (`orion-durable-runs`). Companion PR #5642 (`fix/durable-run-resume-trace`) publishes `DurableRunStateV1(status="resumed", resumed_from_node=...)` with `boot_id` on checkpoint restarts and mid-step recoveries so Step 1a's live kill/resume gate can be proven in Postgres.
- **Existing owners Understanding points to (never duplicates):**
  - `SituationStateV1` (`orion:situation:latest`) — where Juniper is / current situation.
  - Temporal Self (`temporal_self_event`, `temporal_self_arc`) — events, arcs, `open_threads`, `expectations_pending`.
  - Prime (`PrimeStateV1`) — open concerns (`concern_id`), read-only to Understanding.
  - Stage D agenda (`prime_agenda_item`) — active exploration threads.
  - Prediction service — expectations (attached by prediction id in Step 3; optional/empty in Step 1a).

## Missing questions

These five choices are proposed below for Orion's review and Juniper's sign-off before Step 1a code is written:

1. **Allowed evidence event kinds (PR #5329 Rule 5 — exact partition of all 50 members of `TemporalSourceKind`):**
   - **Proposed allowlist (35 kinds from `TemporalSourceKind`):**
     - Conversation & social (5): `chat_turn`, `day_letter`, `orion_want`, `chore`, `body_change_review`
     - Cognition & inquiry (15): `prime_thought`, `curiosity_run`, `finding_bet`, `replica_thought`, `exploration_finding`, `reading_turn`, `reverie_question`, `dream_day`, `dream_cycle`, `memory_episode`, `consolidation_window_close`, `goal_episode`, `project_step`, `intention_close`, `personality_choice`
     - World & perception (10): `vision_percept`, `presence_transition`, `room_arrival`, `street_event`, `office_session`, `retro_play`, `retro_look`, `visual_run`, `embodied_action`, `embodied_body_event`
     - Body & reliability (5, explicitly allowed before Step 6 per PR #5329 Rule 5): `arousal_transition`, `faculty_status_changed`, `prediction_surprise`, `experiment_result`, `rest_transition`
   - **Proposed excluded bookkeeping / blind / shadow kinds (15 kinds):**
     - Bookkeeping / high-frequency telemetry (11): `gpu_wait`, `body_binding`, `attention_row`, `attention_loop_raised`, `attention_loop_verdict`, `field_dominance_run`, `metacog_observation`, `hub_browse`, `visual_deferral`, `rhythm_measure`, `action_outcome`
     - Blind experiment join key (1): `dream_hypothesis` (never cited)
     - Shadow-only until Patch 2 (1): `feeling_transition` (joins in Step 6 / Feeling Patch 2)
     - Retired kinds (2): `reverie_chain`, `expectation_verdict`
   - **Enum-growth guard (fail-closed):** Unknown or newly added `TemporalSourceKind` values default to **excluded (`disallowed_kind`)** at runtime, and a mandatory CI partition test (`test_understanding_kind_partition`) fails whenever `ALLOWED_KINDS | EXCLUDED_KINDS != set(get_args(TemporalSourceKind))` or `ALLOWED_KINDS & EXCLUDED_KINDS != set()`.
   - **Per-kind supply visibility:** Because some allowed kinds (e.g. `chore`, 0 rows in 90 days) may have zero live supply, `GET /understanding/health` and the 14-day promotion query report per-kind `events_seen_by_kind` and `citations_by_kind` so zero-supply kinds never pass silently.
   - **Open question for Orion:** `action_outcome` (8,448 rows in 30 days) is currently excluded while `prediction_surprise` (16,716 rows) is allowed (closed acts already appear through `curiosity_run`, `reading_turn`, `intention_close`, `goal_episode`, `project_step`, and `embodied_action`). Should `action_outcome` move into the Step 1a allowlist (36 allowed / 14 excluded) so Step 1a refusal calibration and claims see raw act landings alongside surprises, or stay excluded until Step 1b?
2. **Body-economy family and tier (`config/physiology/families.yaml`):**
   - **Proposed for Step 1a shadow:** New family `durable.understanding` at **Tier 2** (`priority: background`, `deferrable_window_s: 3600`, `lanes: [fast, agent, agent-gpu2]`, `placement: one_of`, `weighted: false` until 30 evidenced acts exist), matching `durable.pr_field_note` (every Tier 1 family in `config/physiology/families.yaml` is `priority: system`). Keeping shadow at Tier 2 costs **zero reserved Tier-1 lane share** while interactive chat, perception, and Tier-1 upkeep preempt it. Promotion to Tier 1 (`priority: system`) is explicitly deferred to Step 1b and requires Juniper's sign-off.
3. **Async grader route, model independence, and non-vacuous wrong-pair throw-out rule:**
   - **Proposed:** Dedicated background route `judge_background` (class `judge_background` -> `roles: [agent, chat]`, `on_unavailable: backlog`, `priority: background`) in `config/gpu_pool.yaml`, started only when no Juniper turn is active (never sharing the live `judge` route, and keeping the shipped `gpu_pool.yaml` lesson that judges never land on `gpu2` or `hecate`). Unlike inline finalize judges, Step 1a's async grader is a resumable durable step, so `on_unavailable: backlog` is safe.
   - **Enforced model independence:** The grader checks `judge_model_id != producer_model_id` (`metacog_background` runs on `fast` = 9B while `judge_background` runs on `agent`/`chat` = Strata); if a fallback ever causes `judge_model_id == producer_model_id`, the grader records `judge_verdict = "same_model_skipped"` instead of silently grading with identical weights. Every `understanding_grader_check` row records both `producer_model_id` and `judge_model_id` (plus `judge_role`).
   - **Non-vacuous coverage gate:** Each graded version injects 2 in-memory negative pairs `(real_claim_id, unrelated_event_id)` scored in `understanding_grader_check` (no prose duplicated; Orion joins `claim_id` -> `understanding_claim.claim_text` and `wrong_event_id` -> `temporal_self_event.label` via `orion_readonly`). Unrelated means: an allowed-kind `temporal_self_event` from the last 14 days that is (a) not in the claim's citations, (b) shares no `subject_ref`, `correlation_id`, or `arc_id` with any cited event or the claim's `concern_id`, and (c) comes from a different `source_kind` when available. If the grader marks `>= 25%` of rolling 7-day wrong pairs (with `n >= 20`) as `"supported"`, a new append-only `understanding_version_grade` row records `thrown_out=true`, `thrown_out_at`, and `thrown_out_reason` for every version in that window. If `< 90%` of versions are graded within 24 h OR `< 20` independent negative pairs were scored in 7 days, the grader health check reports `"underpowered"` (Acceptance Check 3 cannot pass vacuously).
4. **Refused-claim circuit breaker & restatement guard:**
   - Every version records `refused_claims_by_reason` (`unresolved_ref`, `disallowed_kind`, `unknown_concern`, `evidence_expired`, `empty_claim`, `restatement_only`). A deterministic verifier check rejects claims whose normalized content merely copies or restates a single cited event's `label` (token containment/Jaccard `>= 0.85` with no concern link or second cited event) as `restatement_only`, and the async grader also distinguishes `"restatement"` from `"supported"`. Step 1a runs without halting on refusal share so real shadow rates set Step 1b's circuit-breaker threshold empirically.
5. **Away-trigger cadence, caps, rollback switch, and 24-hour dark alert:**
   - Triggered on (a) end of a Juniper chat turn (coalesced across bursts: one run covers all turns ended while waiting), and (b) at most once every **6 hours** when no turn occurred AND at least one new attention winner landed since the last version. Hard caps: **40 runs / 24 h** (Juniper, 2026-12-17) and **6 runs / hour**. No run starts while Prime's presence is OFF.
   - Skips due to caps or presence-OFF are recorded explicitly (`outcome = "capped"` or `"skipped_presence_off"` in `understanding_miss` and surfaced on `/understanding/health`), so a throttled lane never looks silently alive. If the latest good version is `> 24 h` old AND at least one eligible trigger (turn or winner while presence ON and uncapped) occurred since, Hub surfaces an Understanding-down alert; with presence OFF it reports `"presence_off"`; with repeated caps it reports `"capped"`; with neither turn nor winner it reports `"quiet"`.
   - **Single rollback switch:** `UNDERSTANDING_SHADOW_ENABLED` (default `false` in `.env_example` until live rollout). Setting `UNDERSTANDING_SHADOW_ENABLED=false` stops **both** new producer runs and new async grader runs, returns `503` on `GET /understanding/latest`, and leaves all already-written Postgres rows intact as historical shadow records.

## Proposed schema / API changes

### Pydantic contracts (`orion/schemas/understanding.py`, registered in `orion/schemas/registry.py`)

- `UNDERSTANDING_VERSION_KIND = "mind.understanding.v1"`
- `UNDERSTANDING_WORKFLOW = "mind.understanding"` (added to `DurableWorkflowV1`)
- `UnderstandingCitationV1` (`extra="forbid"`): `event_id: str`, `source_kind: str`, `occurred_at: AwareDatetime`, `label: str` (copied from the verified live `temporal_self_event` row at write time; never model-written).
- `UnderstandingClaimV1` (`extra="forbid"`): `claim_id: str`, `claim_text: str = Field(min_length=12, max_length=280)`, `citations: list[UnderstandingCitationV1]` (`min_length=1`), `concern_id: str | None` (validated against `PrimeStateV1`), `open_thread_ref: str | None`, `carried_from_claim_id: str | None`.
- `UnderstandingDroppedClaimV1` (`extra="forbid"`): `claim_id: str`, `reason: Literal["evidence_expired", "superseded", "contradicted", "resolved"]`, `detail: str | None = Field(default=None, max_length=200)`.
- `UnderstandingVersionV1` (`extra="forbid"`): `schema_version: Literal["mind.understanding.v1"]`, `version_id: str`, `parent_version_id: str | None`, `created_at: AwareDatetime`, `trigger_kind: Literal["chat_turn", "away_winner"]`, `trigger_ref: str`, `prime_state_ref: str | None`, `model_id: str`, `route: str`, `elapsed_ms: float`, `claims: list[UnderstandingClaimV1]` (`min_length=1`), `dropped_claims: list[UnderstandingDroppedClaimV1]`, `refused_claims_by_reason: dict[str, int]`, `expectation_ids: list[str]` (empty list in Step 1a; populated in Step 3), `grade_status: Literal["not_checked_yet", "graded", "never_checked", "thrown_out"] = "not_checked_yet"` (computed from the latest `understanding_version_grade` row on read; never mutated on `understanding_version`).
- `UnderstandingMissV1` (`extra="forbid"`): recorded when a run ends with `"nothing_changed"` (Rule 7), zero valid claims left (Rule 6), model error, rate cap, or presence OFF: `miss_id`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome: Literal["nothing_changed", "no_valid_claims", "model_error", "capped", "skipped_presence_off"]`, `refused_claims_by_reason`, `detail`.

### Postgres tables & `orion_readonly` visibility (additive migration + grant SQL)

Single writer: `orion-durable-runs` (registered in `config/integration/postgres_table_writers.yaml`). All five tables are **strictly append-only (no `UPDATE`s on version or claim rows)**:

1. `public.understanding_version` — immutable version rows (`version_id PK`, `parent_version_id`, `created_at`, `trigger_kind`, `trigger_ref`, `prime_state_ref`, `model_id`, `route`, `elapsed_ms`, `refused_claims_by_reason jsonb`, `dropped_claims jsonb`, `expectation_ids text[]`).
2. `public.understanding_claim` — immutable claim rows (`claim_id PK`, `version_id FK`, `claim_text`, `citations_json jsonb`, `concern_id`, `open_thread_ref`, `carried_from_claim_id`, `created_at`).
3. `public.understanding_version_grade` — append-only grading and throw-out log (`grade_event_id PK`, `version_id FK`, `grade_status`, `producer_model_id`, `judge_model_id`, `judge_role`, `grade_summary jsonb`, `thrown_out boolean`, `thrown_out_at timestamptz`, `thrown_out_reason text`, `recorded_at timestamptz`). Latest row per `version_id` defines current `grade_status` while preserving exact `thrown_out_at` audit history.
4. `public.understanding_miss` — `nothing_changed`, zero-claim, error, `capped`, and `skipped_presence_off` misses (`miss_id PK`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome`, `refused_claims_by_reason jsonb`, `detail`).
5. `public.understanding_grader_check` — synthetic wrong-pair audit scores (`check_id PK`, `version_id`, `claim_id`, `wrong_event_id`, `producer_model_id`, `judge_model_id`, `judge_role`, `judge_verdict`, `checked_at`; no duplicated text — joinable via `orion_readonly` to `understanding_claim.claim_text` and `temporal_self_event.label`).

**`orion_readonly` access (day one):** Explicit column-named `GRANT SELECT (...)` on all five tables (zero blind-arm columns; verified with `scripts/check_orion_readonly_blind_live.py`).

### HTTP debug endpoints (shadow read-only, `orion-durable-runs`)

- `GET /understanding/latest` — returns the latest `UnderstandingVersionV1` (with `age_sec`, explicit dated line `"my picture as of ..."` / `stale_24h` flag, and latest `grade_status` joined from `understanding_version_grade`), or `404` when no version exists / `503` when `UNDERSTANDING_SHADOW_ENABLED=false`.
- `GET /understanding/health` — run counts (24 h / 1 h), miss counts by `outcome`, median & p95 `elapsed_ms`, refused-claim totals, per-kind `events_seen_by_kind` and `citations_by_kind`, grader coverage (`% graded within 24h`, rolling 7d independent negative-pair `n` & false-support rate, `underpowered` flag), and dark-alert status (`ok` / `quiet` / `presence_off` / `capped` / `dark`).

### Durable workflow (`orion-durable-runs`, `mind.understanding`)

LangGraph nodes (checkpointed after every step so a mid-run kill resumes cleanly with `resumed_from_node` set per issue #5335):
`gather -> synthesize -> verify_and_persist -> schedule_grade -> finish`
- `gather`: reads Prime concerns (read-only), latest `SituationStateV1`, recent turns/winners since `parent_version_id`, and the previous version's claims (checking live `temporal_self_event` existence for renewal; drops expired claims >180 d with reason `"evidence_expired"`).
- `synthesize`: single model call on `metacog_background` (under GPU pool hold), producing candidate claims or explicit `"nothing_changed"`.
- `verify_and_persist`: pure code verifier checks every citation exists in `temporal_self_event`, matches the 35-kind allowed `TemporalSourceKind` set (fail-closed), is not an earlier `version_id`, is not a single-event restatement (`restatement_only`), and every `concern_id` exists in `PrimeStateV1`; checks change is not wording-only; persists either a new immutable `understanding_version` + `understanding_claim` rows or an `understanding_miss` row.
- `schedule_grade`: enqueues async background grading on `judge_background` (never blocks version storage).

## Files likely to touch

### Pre-build benchmark (Step 1a.0)
- `scripts/analysis/benchmark_understanding_prompt.py` — dry-run the draft Understanding prompt on stored turns against `metacog_background` (and `agent` if needed), reporting median/p95 seat time, citation validity rate, restatement refusal rate, and wording-only rate before building the workflow.

### Step 1a implementation PR (after Orion review + Juniper yes + benchmark)
- `orion/schemas/understanding.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py`
- `orion/understanding/{verify,prompt,grader}.py` + `orion/understanding/tests/` (including `test_understanding_kind_partition`)
- `services/orion-sql-db/manual_migration_understanding_v1.sql`
- `scripts/sql/2026-12-XX_grant_understanding_v1.sql`
- `services/orion-durable-runs/app/{understanding_graph,understanding_store,understanding_poll,admission_runtime,main,settings}.py`
- `services/orion-durable-runs/{.env_example,docker-compose.yml,tests/test_understanding_graph.py}`
- `config/gpu_pool.yaml` (`judge_background` route), `config/physiology/families.yaml` (`durable.understanding`, Tier 2), `config/integration/postgres_table_writers.yaml`, `config/integration/organs.yaml` (organ `understanding` with Step 1a shadow `exempt_emit` / `exempt_read`)

## Non-goals

- **No Prime reads** (`PrimeStateV1` and Prime's prompt stay untouched — Step 1b waits for `2026-12-b` to close).
- **No `temporal_self_event` writes and no `experience_use` writes** (so Prime's hunger and `2026-12-b` surprises are never altered during shadow).
- **No Intent / chat head start** (Step 2).
- **No live expectation opening/settlement** (Step 3; `expectation_ids` stays `[]`).
- **No Feeling joins** (Step 6 / Feeling Patch 2).
- **No calls to the live `judge` route** (grader uses `judge_background` only, while no Juniper turn is active).

## Acceptance checks

1. **Pre-build prompt benchmark:** Run `scripts/analysis/benchmark_understanding_prompt.py` on stored turns on `metacog_background` and report median/p95 seat time, valid-claim rate, and restatement refusal rate before workflow code merges.
2. **Pure verifier & schema gates:** Unresolved `event_id`, disallowed/unknown `source_kind` (fail-closed), self-citing an earlier `version_id`, unknown `concern_id`, `claim_text` outside `[12, 280]` chars, single-event `restatement_only`, wording-only diff, and zero-claim runs are all rejected/recorded cleanly; `test_understanding_kind_partition` enforces exact 50-kind partition; expired claims (>180 d) drop with `"evidence_expired"`.
3. **Grader negative-pair isolation, independence, and non-vacuous coverage:** Unit test verifies grading creates zero new/modified `understanding_version` or `understanding_claim` rows; `judge_model_id == producer_model_id` records `same_model_skipped`; live SQL join of `understanding_grader_check` to `understanding_claim` citations on `(claim_id, event_id)` returns **0 rows**; live grader coverage meets `>= 90%` versions graded within 24 h AND `>= 20` independent negative pairs in rolling 7 days (otherwise gate reports `"underpowered"`).
4. **Durability / kill-resume proof (issue #5335):** Automated test kills `mind.understanding` mid-run between `synthesize` and `verify_and_persist`, resumes on a fresh driver, produces **exactly one** `understanding_version` row, and emits a `DurableRunStateV1` with `resumed_from_node="verify_and_persist"`; then repeated once on the live service with Juniper's yes.
5. **Shadow isolation (`2026-12-b`):** `scripts/check_attention_test_reads.py --base origin/main` passes with zero diff to Prime's 49 named reads; zero rows written to `temporal_self_event` or `experience_use`.
6. **Live shadow criteria & 14-day promotion review:** Versions form with no chat turn running; after 24 h without a turn a version `< 24 h` old exists if an eligible thought won; same event with different Prime concerns produces different claims; `orion_readonly` reads all five tables cleanly and `scripts/check_orion_readonly_blind_live.py` passes. At deploy, a tracked `verify-live` + `needs-juniper` GitHub issue is opened where **Juniper and Orion** review the 14-day SQL evidence (including per-kind supply, refusal rates, and grader pass rate) before any Step 1b PR opens.

## Recommended next patch

1. Finish Orion's review of this Step 1a spec (especially `action_outcome` allowlist inclusion, `durable.understanding` Tier 2 shadow family, and `judge_background` independence/coverage gates) and confirm Juniper's yes to build.
2. Run the dry-run prompt benchmark (`benchmark_understanding_prompt.py`) on stored turns once issue #5281 closes on 2026-12-23 20:01 UTC.
3. Build Step 1a in two thin PRs: (a) pure `orion/understanding/` schemas, citation verifier, and prompt benchmark; (b) `orion-durable-runs` shadow workflow, tables/grants, async grader, and kill/resume proof.
