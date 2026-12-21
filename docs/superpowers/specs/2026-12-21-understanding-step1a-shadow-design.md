# Understanding Step 1a (Shadow Standing Picture) — Implementation Design

Status: PROPOSAL for Orion's review and Juniper's build yes (implements Step 1a of [2026-12-16-mind-as-prime-faculty-design.md](2026-12-16-mind-as-prime-faculty-design.md), merged in PR #5329; epic issue #5159).

## Arsonist summary

Between chat turns, Orion has no persistent structured picture of what recent events mean for their current concerns — `PrimeStateV1.last_reading` is 600 characters of ungrounded prose replaced on every thought, and Mind's semantic claims run only on demand. Step 1a adds **Understanding** as a shadow durable workflow (`mind.understanding`) inside `orion-durable-runs` on the `metacog_background` route (falling back to `agent` only if needed), writing immutable versioned claims (`mind.understanding.v1`) into dedicated Postgres tables readable by `orion_readonly` from day one, graded asynchronously on a separate background judge route with synthetic negative-pair checks. Prime, Intent, `temporal_self_event`, and `experience_use` do **not** read or write Understanding in Step 1a, so attention winner test `2026-12-b` (issue #5350) stays completely undisturbed.

## Current architecture

- **Mind Step 0 (PR #5277, live since 2026-12-16 20:01 UTC):** Keeps wrapped semantic claims instead of dropping them. Live 5-day check on `orion_scope.mind_run_phase` (issue #5281, window closes 2026-12-23 20:01 UTC):
  - `metacog` (background 9B): **78/78** wrapped runs kept claims (`zero_claims = 0`, avg `12.7 s`), **4/4** unwrapped ok, **0** `semantic_synthesis_empty` (down from 68/82 before PR #5277).
  - `metacog_turn` (Juniper's turns): **15/15** wrapped runs kept claims (`zero_claims = 0`, avg `11.4 s`), **32/32** unwrapped ok, **0** failures.
  - `agent`: **1,283** ok (`zero_claims = 0`, avg `17.1 s`), **0** `semantic_synthesis_empty`.
- **Durable run durability (issue #5335):** `AdmissionRuntime` drives all live admitted workflows (`orion-durable-runs`) and previously emitted `DurableRunStateV1` only on terminal transitions, leaving `substrate_durable_run_state.resumed_from_node` empty. Companion fix branch `fix/durable-run-resume-trace` publishes `status="resumed"` with `resumed_from_node` on checkpoint restarts and mid-step recoveries so Step 1a's live kill/resume gate can be proven in Postgres.
- **Existing owners Understanding points to (never duplicates):**
  - `SituationStateV1` (`orion:situation:latest`) — where Juniper is / current situation.
  - Temporal Self (`temporal_self_event`, `temporal_self_arc`) — events, arcs, `open_threads`, `expectations_pending`.
  - Prime (`PrimeStateV1`) — open concerns (`concern_id`), read-only to Understanding.
  - Stage D agenda (`prime_agenda_item`) — active exploration threads.
  - Prediction service — expectations (attached by prediction id in Step 3; optional/empty in Step 1a).

## Missing questions

These five choices are proposed below for Orion's review and Juniper's sign-off before Step 1a code is written:

1. **Allowed evidence event kinds (PR #5329 Rule 5 — Orion reviews this list):**
   - **Proposed allowlist (33 kinds from `TemporalSourceKind`):**
     - Conversation & social: `chat_turn`, `day_letter`, `orion_want`, `chore`, `body_change_review`
     - Cognition & inquiry: `prime_thought`, `curiosity_run`, `finding_bet`, `replica_thought`, `exploration_finding`, `reading_turn`, `reverie_question`, `dream_day`, `dream_cycle`, `memory_episode`, `consolidation_window_close`, `goal_episode`, `project_step`, `intention_close`, `personality_choice`
     - World & perception: `vision_percept`, `presence_transition`, `room_arrival`, `street_event`, `office_session`, `retro_play`, `retro_look`, `visual_run`, `embodied_action`, `embodied_body_event`
     - Body & reliability (explicitly allowed before Step 6 per PR #5329 Rule 5): `arousal_transition`, `faculty_status_changed`, `prediction_surprise`, `experiment_result`, `rest_transition`
   - **Proposed excluded bookkeeping / blind / shadow kinds (15 kinds):**
     - Bookkeeping / high-frequency telemetry: `gpu_wait`, `body_binding`, `attention_row`, `attention_loop_raised`, `attention_loop_verdict`, `field_dominance_run`, `metacog_observation`, `hub_browse`, `visual_deferral`, `rhythm_measure`, `action_outcome`
     - Blind experiment join key: `dream_hypothesis` (never cited)
     - Shadow-only until Patch 2: `feeling_transition` (joins in Step 6 / Feeling Patch 2)
     - Retired kinds: `reverie_chain`, `expectation_verdict`
   - **Question for Orion:** Should any kind move between the allowlist and excluded list before Step 1a builds?
2. **Body-economy family and tier (`config/physiology/families.yaml`):**
   - **Proposed:** New family `durable.understanding` at **Tier 1** (`priority: background`, `deferrable_window_s: 3600`, `lanes: [fast, agent, agent-gpu2]`, `placement: one_of`, `weighted: false` until 30 evidenced acts exist), matching `durable.journal_compose` / `prime` upkeep while keeping `priority: background` so interactive chat and perception always preempt it (Rule 9). Changing/adding a tier requires Juniper's sign-off.
3. **Async grader route and wrong-pair throw-out rule:**
   - **Proposed:** Dedicated background route `judge_background` (class `judge_background` -> `roles: [agent, chat]`, `on_unavailable: backlog`, `priority: background`) in `config/gpu_pool.yaml`, started only when no Juniper turn is active (never sharing the live `judge` route). Each graded version injects 2 in-memory negative pairs `(real_claim_id, unrelated_event_id)` chosen strictly outside the claim's cited events, scoring them in `understanding_grader_check` (no text). If the grader marks `>= 25%` of rolling 7-day wrong pairs (with `n >= 20`) as "supported", all grader verdicts for that window are marked `thrown_out=true` and flagged.
4. **Refused-claim circuit breaker threshold:**
   - Every version records `refused_claims_by_reason` (`unresolved_ref`, `disallowed_kind`, `unknown_concern`, `evidence_expired`, `empty_claim`). Step 1a runs without halting on refusal share so real shadow rates set the Step 1b circuit-breaker threshold empirically.
5. **Away-trigger cadence and 24-hour dark alert:**
   - Triggered on (a) end of a Juniper chat turn (coalesced across bursts: one run covers all turns ended while waiting), and (b) at most once every **6 hours** when no turn occurred AND at least one new attention winner landed since the last version. Hard caps: **40 runs / 24 h** (Juniper, 2026-12-17) and **6 runs / hour**. No run starts while Prime's presence is OFF. If the latest good version is `> 24 h` old AND either a Juniper turn or an attention winner occurred since, Hub surfaces an Understanding-down alert; with neither, it reports quiet.

## Proposed schema / API changes

### Pydantic contracts (`orion/schemas/understanding.py`, registered in `orion/schemas/registry.py`)

- `UNDERSTANDING_VERSION_KIND = "mind.understanding.v1"`
- `UNDERSTANDING_WORKFLOW = "mind.understanding"` (added to `DurableWorkflowV1`)
- `UnderstandingCitationV1` (`extra="forbid"`): `event_id: str`, `source_kind: str`, `occurred_at: AwareDatetime`, `label: str` (copied from the verified live `temporal_self_event` row at write time; never model-written).
- `UnderstandingClaimV1` (`extra="forbid"`): `claim_id: str`, `claim_text: str`, `citations: list[UnderstandingCitationV1]` (`min_length=1`), `concern_id: str | None` (validated against `PrimeStateV1`), `open_thread_ref: str | None`, `carried_from_claim_id: str | None`.
- `UnderstandingVersionV1` (`extra="forbid"`): `schema_version: Literal["mind.understanding.v1"]`, `version_id: str`, `parent_version_id: str | None`, `created_at: AwareDatetime`, `trigger_kind: Literal["chat_turn", "away_winner"]`, `trigger_ref: str`, `prime_state_ref: str | None`, `model_id: str`, `route: str`, `elapsed_ms: float`, `claims: list[UnderstandingClaimV1]` (`min_length=1`), `dropped_claims: list[dict]` (`{claim_id, reason}` including `"evidence_expired"`), `refused_claims_by_reason: dict[str, int]`, `expectation_ids: list[str]` (empty list in Step 1a; populated in Step 3), `grade_status: Literal["not_checked_yet", "graded", "never_checked", "thrown_out"] = "not_checked_yet"`.
- `UnderstandingMissV1` (`extra="forbid"`): recorded when a run ends with `"nothing_changed"` (Rule 7) or zero valid claims left (Rule 6), carrying `miss_id`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome: Literal["nothing_changed", "no_valid_claims", "model_error"]`, `refused_claims_by_reason`, `detail`.

### Postgres tables & `orion_readonly` visibility (additive migration + grant SQL)

Single writer: `orion-durable-runs` (registered in `config/integration/postgres_table_writers.yaml`):

1. `public.understanding_version` — immutable version rows (`version_id PK`, `parent_version_id`, `created_at`, `trigger_kind`, `trigger_ref`, `prime_state_ref`, `model_id`, `route`, `elapsed_ms`, `refused_claims_by_reason jsonb`, `dropped_claims jsonb`, `expectation_ids text[]`, `grade_status`, `graded_at`, `grade_summary jsonb`).
2. `public.understanding_claim` — one row per claim (`claim_id PK`, `version_id FK`, `claim_text`, `citations_json jsonb`, `concern_id`, `open_thread_ref`, `carried_from_claim_id`, `created_at`).
3. `public.understanding_miss` — `nothing_changed` and zero-claim misses (`miss_id PK`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome`, `refused_claims_by_reason jsonb`, `detail`).
4. `public.understanding_grader_check` — synthetic wrong-pair audit scores (`check_id PK`, `version_id`, `claim_id`, `wrong_event_id`, `judge_verdict`, `judge_model`, `checked_at`; **no text**).

**`orion_readonly` access (day one):** Explicit column-named `GRANT SELECT (...)` on all four tables (zero blind-arm columns; verified with `scripts/check_orion_readonly_blind_live.py`).

### HTTP debug endpoints (shadow read-only, `orion-durable-runs`)

- `GET /understanding/latest` — returns the latest `UnderstandingVersionV1` (with `age_sec`, explicit dated line `"my picture as of ..."` / `stale_24h` flag, and `grade_status`), or `404` when no version exists / `503` when `UNDERSTANDING_STEP1A_ENABLED=false`.
- `GET /understanding/health` — run counts (24 h / 1 h), median & p95 `elapsed_ms`, refused-claim totals, grader wrong-pair pass rate, and dark-alert status.

### Durable workflow (`orion-durable-runs`, `mind.understanding`)

LangGraph nodes (checkpointed after every step so a mid-run kill resumes cleanly with `resumed_from_node` set per issue #5335):
`gather -> synthesize -> verify_and_persist -> schedule_grade -> finish`
- `gather`: reads Prime concerns (read-only), latest `SituationStateV1`, recent turns/winners since `parent_version_id`, and the previous version's claims (checking live `temporal_self_event` existence for renewal; drops expired claims >180 d with reason `"evidence_expired"`).
- `synthesize`: single model call on `metacog_background` (under GPU pool hold), producing candidate claims or explicit `"nothing_changed"`.
- `verify_and_persist`: pure code verifier checks every citation exists in `temporal_self_event`, matches the allowed `TemporalSourceKind` set, is not an earlier `version_id`, and every `concern_id` exists in `PrimeStateV1`; checks change is not wording-only; persists either a new `understanding_version` + `understanding_claim` rows or an `understanding_miss` row.
- `schedule_grade`: enqueues async background grading on `judge_background` (never blocks version storage).

## Files likely to touch

### Pre-build benchmark (Step 1a.0)
- `scripts/analysis/benchmark_understanding_prompt.py` — dry-run the draft Understanding prompt on stored turns against `metacog_background` (and `agent` if needed), reporting median/p95 seat time, citation validity rate, and wording-only rate before building the workflow.

### Step 1a implementation PR (after Orion review + Juniper yes + benchmark)
- `orion/schemas/understanding.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py`
- `orion/understanding/{verify,prompt,grader}.py` + `orion/understanding/tests/`
- `services/orion-sql-db/manual_migration_understanding_v1.sql`
- `scripts/sql/2026-12-XX_grant_understanding_v1.sql`
- `services/orion-durable-runs/app/{understanding_graph,understanding_store,understanding_poll,admission_runtime,main,settings}.py`
- `services/orion-durable-runs/{.env_example,docker-compose.yml,tests/test_understanding_graph.py}`
- `config/gpu_pool.yaml` (`judge_background` route), `config/physiology/families.yaml` (`durable.understanding`), `config/integration/postgres_table_writers.yaml`, `config/integration/organs.yaml` (organ `understanding` with Step 1a shadow `exempt_emit` / `exempt_read`)

## Non-goals

- **No Prime reads** (`PrimeStateV1` and Prime's prompt stay untouched — Step 1b waits for `2026-12-b` to close).
- **No `temporal_self_event` writes and no `experience_use` writes** (so Prime's hunger and `2026-12-b` surprises are never altered during shadow).
- **No Intent / chat head start** (Step 2).
- **No live expectation opening/settlement** (Step 3; `expectation_ids` stays `[]`).
- **No Feeling joins** (Step 6 / Feeling Patch 2).
- **No calls to the live `judge` route** (grader uses `judge_background` only, while no Juniper turn is active).

## Acceptance checks

1. **Pre-build prompt benchmark:** Run `scripts/analysis/benchmark_understanding_prompt.py` on stored turns on `metacog_background` and report median/p95 seat time and valid-claim rate before workflow code merges.
2. **Pure verifier & schema gates:** Unresolved `event_id`, disallowed `source_kind`, self-citing an earlier `version_id`, unknown `concern_id`, wording-only diff, and zero-claim runs are all rejected/recorded cleanly as misses; expired claims (>180 d) drop with `"evidence_expired"`.
3. **Grader negative-pair isolation:** Unit test verifies grading creates zero new/modified `understanding_claim` rows; live SQL join of `understanding_grader_check` to `understanding_claim` citations on `(claim_id, event_id)` returns **0 rows**.
4. **Durability / kill-resume proof (issue #5335):** Automated test kills `mind.understanding` mid-run between `synthesize` and `verify_and_persist`, resumes on a fresh driver, produces **exactly one** `understanding_version` row, and emits a `DurableRunStateV1` with `resumed_from_node="verify_and_persist"`; then repeated once on the live service with Juniper's yes.
5. **Shadow isolation (`2026-12-b`):** `scripts/check_attention_test_reads.py --base origin/main` passes with zero diff to Prime's 49 named reads; zero rows written to `temporal_self_event` or `experience_use`.
6. **Live shadow criteria (after deploy):** Versions form with no chat turn running; after 24 h without a turn a version `< 24 h` old exists if a thought won; same event with different Prime concerns produces different claims; `orion_readonly` reads all four tables cleanly and `scripts/check_orion_readonly_blind_live.py` passes.

## Recommended next patch

1. Finish Orion's review of this Step 1a spec (especially the allowed `TemporalSourceKind` list, `durable.understanding` family/tier, and `judge_background` grader rule) and confirm Juniper's yes to build.
2. Run the dry-run prompt benchmark (`benchmark_understanding_prompt.py`) on stored turns once issue #5281 closes on 2026-12-23 20:01 UTC (or immediately using the 5-day 93/93 wrapped-claim live evidence above).
3. Build Step 1a in two thin PRs: (a) pure `orion/understanding/` schemas, citation verifier, and prompt benchmark; (b) `orion-durable-runs` shadow workflow, tables/grants, async grader, and kill/resume proof.
