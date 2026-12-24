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
   - **Per-kind supply visibility:** Because some allowed kinds (e.g. `chore`, 1 row in 30 days as of 2026-12-22) may have zero live supply, `GET /understanding/health` and the 14-day promotion query report per-kind `events_seen_by_kind` and `citations_by_kind` so zero-supply kinds never pass silently.
   - **`action_outcome` stays excluded in Step 1a (settled in Orion's Round 2 review, 2026-12-22).** Step 1b admits it only through the readable-evidence rule below (tracked in issue #5658). Its `label` column is blank on every row, but `now_label` already renders the act and its `act_id` (from `payload_json`) and `claim_upheld` (from the `verdict` column), so no writer change is needed.
   - **What the model reads as evidence (never the raw `label` column):** `label` is blank on many kinds (most of these adapters copy no prose on purpose), including all 30-day rows of `chat_turn`, `vision_percept`, `memory_episode`, `curiosity_run`, `consolidation_window_close` and `visual_run`. One function, `evidence_text(event)` in `orion/understanding/evidence.py`, produces the text used by `synthesize`, the verifier, the restatement check, the grader and the stored citation:
     - Every kind: `orion.temporal_self.now.now_label(source_kind, label, verdict, payload_json)`, the same code-written words Orion's now shows. Raw `payload_json` is never put in a prompt: `curiosity_run` stores its blinded experiment arm there and `now_label` hides it.
     - Two kinds also need their body, read by `source_ref`, because "chat turn by juniper" and "memory episode (happened)" say nothing: `chat_turn` adds `chat_history_log.prompt` / `response` (at most 600 characters each) and `memory_episode` adds `episode_memory.statement` (at most 400, only while `invalid_at` is null). If the body is missing, the event is unreadable.
     - Three more kinds need more than their label:
       - `reading_turn` adds what Orion wrote about the reading: `journal_entries.body` (at most 600 characters), found through `world_pulse_read_seed.trace_id` and `source_ref = 'world_pulse_read:' || trace_id`. The label is a title or, on 1,114 of 1,541 rows in 30 days, only a URL, and a claim built on a URL would be a guess. A reading with no such entry is unreadable; that includes the reads that failed. In 14 days there are 567 such journal entries for 571 finished readings. The join itself is UNVERIFIED: `orion_readonly` cannot read `world_pulse_read_seed`, so the benchmark checks it as the service's own role.
       - `curiosity_run` adds what the run tested, moved or formed: up to 3 `curiosity_run_outcomes.per_prior` entries (prior id, and confidence before and after). They carry no arm. 348 of 411 runs in 30 days have one; the other 63 read "tested 0, moved 0, formed 0".
       - `faculty_status_changed` adds `payload_json.faculty`. The stored label is only the new status ("unreliable"), so on its own it does not say what became unreliable (issue #5673).
     - **Counts alone are not content (Orion's Round 3 review).** `evidence.py` declares for every allowed kind where its content comes from: `label`, `template`, `body` or `none`. A render that carries only numbers is unreadable. So a `curiosity_run` with no prior entry cannot be cited, and `dream_cycle` ("dream cycle: pressure", 49 of 49 rows) is `none`; `dream_day` carries Orion's own words about the day.
     - **A lost label raises an alert.** The alert covers every kind whose words come from its `label`. 14 allowed kinds have no template and depend on it completely: `arousal_transition`, `dream_day`, `experiment_result`, `faculty_status_changed`, `goal_episode`, `office_session`, `prediction_surprise`, `prime_thought`, `reading_turn`, `replica_thought`, `retro_look`, `retro_play`, `reverie_question`, `street_event`. Five more have only a thin fallback template: `finding_bet`, `body_change_review`, `personality_choice`, `intention_close`, `project_step`. Not one stored row of these 19 kinds is blank, in all history. So the rule needs no tuned threshold: the first blank row of such a kind in the last 24 h puts the kind in `label_lost_by_kind` on `/understanding/health` and raises the Understanding alert in Hub. Days with a lost label are left out of the refusal rates Step 1b is set from.
     - **Unreadable** means: the text is empty, or it is only the kind's own word with an optional `[verdict]`, or a required body is missing, or it carries only numbers, or the fields that carry the kind's content are missing. `evidence.py` names those fields for every allowed kind, and a test fails when an allowed kind has no entry. `consolidation_window_close` has no content ("memory window closed (legacy:time_gap)" says nothing about what happened), so it is always unreadable: allowed, counted, never a citation. The verifier drops an unreadable citation. A claim with no readable citation left is refused as `unreadable_evidence`; a run with no claim left is a `no_valid_claims` miss. So a version whose every citation is unreadable is never stored.
     - Known effect: `visual_run` renders as the bare words "visual run" (235 of 235 rows in 30 days), so it stays allowed but cannot support a claim until issue #3892 gives it a template. Per-kind supply reports `unreadable_by_kind`.
2. **Body-economy family and tier (`config/physiology/families.yaml`):**
   - **Proposed for Step 1a shadow:** New family `durable.understanding` at **Tier 2** (`priority: background`, `deferrable_window_s: 3600`, `lanes: [fast, agent, agent-gpu2]`, `placement: one_of`, `weighted: false` until 30 evidenced acts exist), matching `durable.pr_field_note` (every Tier 1 family in `config/physiology/families.yaml` is `priority: system`). `priority:` in this file is declared but not used at the seat (`orion/physiology/families.py` accepts the key and does not store it, issue #4419), so the run's real priority is the one on its hold request (`background`) and the grader's is its route's (item 3). Keeping shadow at Tier 2 costs **zero reserved Tier-1 lane share** while interactive chat, perception, and Tier-1 upkeep preempt it. Promotion to Tier 1 (`priority: system`) is explicitly deferred to Step 1b and requires Juniper's sign-off.
3. **Async grader route, model independence, and non-vacuous wrong-pair throw-out rule:**
   - **Proposed (seat settled in Orion's Round 3 review, 2026-12-22):** a new class and route `understanding_judge` in `config/gpu_pool.yaml`: `roles: [agent, chat]`, `on_unavailable: wait`, route `priority: system`, and added to the `agent` role's `owner:` list next to `judge`. The grader asks for a seat only when no Juniper turn is active. It never uses the live `judge` route and never lands on `gpu2` or `hecate`.
     - **Why `system` and co-owner, not `background` and borrower.** gpu1 has one slot and a durable run holds it most of the day. A borrower waits behind every queued `agent` lease (scheduler rule 5). A background call also cannot use the idle gaps inside a running hold, because that needs a strictly higher priority (rule H3). `orion/gpu_pool/priority_ceiling.py` records what happened when `judge` was capped to background: it never ran.
     - **What it costs.** A grade can go before Orion's own waiting background work and in the gaps of a background run: at most 40 calls a day of about 22 s, 15 minutes in total. It can also interrupt work that only borrows gpu1: once a grade has waited 30 s, a borrowing run is recalled, gets up to 10 minutes to finish its step, and is queued again. Juniper's turns and the senses still go first, and heat still refuses it. This priority is part of what Juniper's build yes covers.
     - **`wait`, not `backlog`.** The grader's own poller retries, so nothing needs the pool to remember the call. A heat refusal then comes back at once and is recorded as `heat_shed`.
     - **It must run outside the run's hold.** A call that carries the hold, or the run's turn id, is lowered to the hold's `background` (only class `judge` is exempt). The grader sends neither, and a test asserts the lease is admitted as `system`.
     - **The route must also be registered in `orion/llm/routes.py`** (accepted, display order, system-only and agent-lane sets). The gateway rewrites an agent-lane call on any other route to `agent`, which may land on `gpu2` or `hecate`. A test asserts the call resolves to class `understanding_judge`.
   - **Enforced model independence:** The grader checks `judge_model_id != producer_model_id` (`metacog_background` runs on `fast` = 9B while `understanding_judge` runs on `agent`/`chat` = Strata); if a fallback ever causes `judge_model_id == producer_model_id`, the grader records `judge_verdict = "same_model_skipped"` instead of silently grading with identical weights. Every `understanding_grader_check` row records both `producer_model_id` and `judge_model_id` (plus `judge_role`).
   - **Non-vacuous coverage gate:** Each graded version injects 2 in-memory easy negative pairs `(real_claim_id, unrelated_event_id)` scored in `understanding_grader_check` (no prose duplicated; Orion joins `claim_id` -> `understanding_claim.claim_text` via `orion_readonly`, and reads both texts, rendered again, at `GET /understanding/grades/{version_id}`, because the wrong event's `label` column is often blank). Unrelated (the easy tier) means: an allowed-kind `temporal_self_event` from the last 14 days that is (a) not in the claim's citations, (b) shares no id and no arc with any cited event or with the claim's concern, (c) happened at least 24 h away from every cited event, (d) has readable text that no other event in the 14 days repeats, and (e) comes from a different `source_kind` when available. The kind is drawn first and the event second, so `prediction_surprise` (about half of all rows) does not fill the pool. If the grader marks `>= 25%` of rolling 7-day easy wrong pairs (with `n >= 20`) as `"supported"`, a new append-only `understanding_version_grade` row records `thrown_out=true`, `thrown_out_at`, and `thrown_out_reason` for every version in that window. If `< 90%` of versions are graded within 24 h OR `< 20` easy pairs OR `< 20` hard pairs were scored in 7 days, the grader health check reports `"underpowered"` (Acceptance Check 3 cannot pass vacuously).
   - **How (b) runs in code:** `temporal_self_event` has no `arc_id`. Ids are `orion.temporal_self.now.row_ids(event)` (event id, `source_ref`, `correlation_id`, `subject_ref`, `related_refs`) and, for the concern, `held_ref_keys` over its `event_ref`. When that ref is `arc:<arc_id>`, the wrong event must also be outside that arc and must not carry the arc's `subject_ref` (`held_lookup` with `arc_subjects`). Arcs are the `temporal_self_arc` rows whose `arc_json->'evidence_refs'` contains `source_table || ':' || source_ref`; matching on `event_id` instead would miss them (for `curiosity_run`, 0 of 189 instead of 189 of 189). `prediction_surprise` has no subject, so two forecasts of the same `payload_json.series_id` also count as related. `vision_percept` carries no links at all and is covered by (c) and (d): (d) removes 4,415 of 4,418 percepts, because "saw chair, desk, door, table" is true at almost any time. If no event qualifies, the pair is recorded as `no_unrelated_event` and does not count toward `n`. A 24 h gap makes these pairs easier to reject, so passing is a floor, not proof that the grader is good.
   - **Hard tier (added in Orion's Round 3 review).** The easy rules pick events that are easy to reject, so each graded version also gets 1 hard wrong pair: the **same `source_kind`** as one of the claim's citations, **24 to 48 h** from it and at least 24 h from every other citation, still sharing no id and no arc, still with unrepeated text. An event in another arc of the same arc kind is taken first when there is one. All pairs of a version go to the judge in one call, shuffled, with nothing that marks them as wrong.
     - **Difficulty is stored on every check row:** `pair_tier` (`easy` / `hard`), `wrong_event_kind`, `same_kind`, `hours_to_nearest_citation`, `arc_adjacent`. `/understanding/health` shows the false-support rate and these figures per tier.
     - **Hard pairs exist (measured on 14 days to 2026-12-22 06:00 UTC).** For 18 of the 35 kinds, at least two thirds of the events have one, among them `reading_turn`, `body_change_review`, `memory_episode`, `prime_thought`, `chat_turn` and `exploration_finding`. `prediction_surprise`, `vision_percept`, `faculty_status_changed` and `arousal_transition` have none, because their rows repeat each other or share one series. Such a pair is recorded as `no_hard_event` and does not count toward `n`. The arc preference mostly helps `curiosity_run`, `retro_play`, `retro_look` and some of `chat_turn`: most kinds are in no arc, which is why it is a preference and not a rule.
     - **The hard tier never throws versions out by itself.** An event of the same kind a day later can truly support a claim. If the grader supports `>= 25%` of hard pairs (`n >= 20`), Orion and Juniper read those pairs in the day-14 review, and Step 1b stays closed unless they find that the grader was right.
     - **What a pass proves.** Easy tier alone: the grader does not say yes to everything. It says nothing about close calls. Both tiers: it also tells apart events of the same kind a day or two apart. Neither proves that the real claims are true, and a judge that refuses everything would pass both, so the review reads the share of real claims it supported next to them.
   - **Why grading lags:** when an ungraded version's reason changes, the grader appends an `understanding_version_grade` row with `grade_status = "not_checked_yet"` and `lag_reason` = `turn_active` (a Juniper turn is running), `no_seat` (asked, not granted), `heat_shed`, `judge_error`, `same_model_skipped`, or `switched_off`. A version over 1 h old with no such row is `not_attempted`, which means the grader itself is broken. A version still ungraded after 24 h reads `never_checked`; a later grade is still recorded, but does not count as graded within 24 h. `thrown_out` is final: once any row of a version has it, no later row changes its status.
4. **Refused-claim circuit breaker & restatement guard:**
   - Every version records `refused_claims_by_reason` (`unresolved_ref`, `disallowed_kind`, `unknown_concern`, `evidence_expired`, `empty_claim`, `restatement_only`, `unreadable_evidence`). A deterministic verifier check rejects claims whose normalized content merely copies or restates a single cited event's `evidence_text` (token containment/Jaccard `>= 0.85` with no concern link or second cited event) as `restatement_only`, and the async grader also distinguishes `"restatement"` from `"supported"`. Step 1a runs without halting on refusal share so real shadow rates set Step 1b's circuit-breaker threshold empirically.
5. **Away-trigger cadence, caps, rollback switch, and 24-hour dark alert:**
   - Triggered on (a) end of a Juniper chat turn (coalesced across bursts: one run covers all turns ended while waiting), and (b) at most once every **6 hours** when no turn occurred AND at least one new attention winner landed since the last version. Hard caps: **40 runs / 24 h** (Juniper, 2026-12-17) and **6 runs / hour**. No run starts while Prime's presence is OFF.
   - Skips due to caps or presence-OFF are recorded explicitly (`outcome = "capped"` or `"skipped_presence_off"` in `understanding_miss` and surfaced on `/understanding/health`), so a throttled lane never looks silently alive. If the latest good version is `> 24 h` old AND at least one eligible trigger (turn or winner while presence ON and uncapped) occurred since, Hub surfaces an Understanding-down alert; with presence OFF it reports `"presence_off"`; with repeated caps it reports `"capped"`; with neither turn nor winner it reports `"quiet"`.
   - **Single rollback switch:** `UNDERSTANDING_SHADOW_ENABLED` (default `false` in `.env_example` until live rollout). Setting `UNDERSTANDING_SHADOW_ENABLED=false` stops **both** new producer runs and new async grader runs, returns `503` on `GET /understanding/latest`, and leaves all already-written Postgres rows intact as historical shadow records.

## Proposed schema / API changes

### Pydantic contracts (`orion/schemas/understanding.py`, registered in `orion/schemas/registry.py`)

- `UNDERSTANDING_VERSION_KIND = "mind.understanding.v1"`
- `UNDERSTANDING_WORKFLOW = "mind.understanding"` (added to `DurableWorkflowV1`)
- `UnderstandingCitationV1` (`extra="forbid"`): `event_id: str`, `source_kind: str`, `occurred_at: AwareDatetime`, `label: str = Field(min_length=1, max_length=280)` (the first 280 characters of `evidence_text(event)` at write time; never the raw `label` column, never model-written).
- `UnderstandingClaimV1` (`extra="forbid"`): `claim_id: str`, `claim_text: str = Field(min_length=12, max_length=280)`, `citations: list[UnderstandingCitationV1]` (`min_length=1`), `concern_id: str | None` (validated against `PrimeStateV1`), `open_thread_ref: str | None`, `carried_from_claim_id: str | None`.
- `UnderstandingDroppedClaimV1` (`extra="forbid"`): `claim_id: str`, `reason: Literal["evidence_expired", "evidence_unreadable", "superseded", "contradicted", "resolved"]` (`evidence_unreadable`: a carried claim whose cited memory was invalidated since), `detail: str | None = Field(default=None, max_length=200)`.
- `UnderstandingVersionV1` (`extra="forbid"`): `schema_version: Literal["mind.understanding.v1"]`, `version_id: str`, `parent_version_id: str | None`, `created_at: AwareDatetime`, `trigger_kind: Literal["chat_turn", "away_winner"]`, `trigger_ref: str`, `prime_state_ref: str | None`, `model_id: str`, `route: str`, `elapsed_ms: float`, `claims: list[UnderstandingClaimV1]` (`min_length=1`), `dropped_claims: list[UnderstandingDroppedClaimV1]`, `refused_claims_by_reason: dict[str, int]`, `gathered_by_kind: dict[str, int]`, `refused_citations_by_kind: dict[str, int]`, `expectation_ids: list[str]` (empty list in Step 1a; populated in Step 3), `grade_status: Literal["not_checked_yet", "graded", "never_checked", "thrown_out"] = "not_checked_yet"` (computed from the latest `understanding_version_grade` row on read; never mutated on `understanding_version`).
- `UnderstandingMissV1` (`extra="forbid"`): recorded when a run ends with `"nothing_changed"` (Rule 7), zero valid claims left (Rule 6), model error, rate cap, or presence OFF: `miss_id`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome: Literal["nothing_changed", "no_valid_claims", "model_error", "capped", "skipped_presence_off"]`, `refused_claims_by_reason`, `gathered_by_kind`, `refused_citations_by_kind`, `detail`.

### Postgres tables & `orion_readonly` visibility (additive migration + grant SQL)

Single writer: `orion-durable-runs` (registered in `config/integration/postgres_table_writers.yaml`). All five tables are **strictly append-only (no `UPDATE`s on version or claim rows)**:

1. `public.understanding_version` — immutable version rows (`version_id PK`, `parent_version_id`, `created_at`, `trigger_kind`, `trigger_ref`, `prime_state_ref`, `model_id`, `route`, `elapsed_ms`, `refused_claims_by_reason jsonb`, `dropped_claims jsonb`, `gathered_by_kind jsonb`, `refused_citations_by_kind jsonb`, `expectation_ids text[]`).
2. `public.understanding_claim` — immutable claim rows (`claim_id PK`, `version_id FK`, `claim_text`, `citations_json jsonb`, `concern_id`, `open_thread_ref`, `carried_from_claim_id`, `created_at`).
3. `public.understanding_version_grade` — append-only grading and throw-out log (`grade_event_id PK`, `version_id FK`, `grade_status`, `producer_model_id`, `judge_model_id`, `judge_role`, `grade_summary jsonb` (one verdict per real claim, with the hash of the evidence text judged), `lag_reason text`, `thrown_out boolean`, `thrown_out_at timestamptz`, `thrown_out_reason text`, `recorded_at timestamptz`). Any `thrown_out` row wins; otherwise the latest row per `version_id` defines current `grade_status`, while preserving exact `thrown_out_at` audit history.
4. `public.understanding_miss` — `nothing_changed`, zero-claim, error, `capped`, and `skipped_presence_off` misses (`miss_id PK`, `created_at`, `trigger_kind`, `trigger_ref`, `outcome`, `refused_claims_by_reason jsonb`, `gathered_by_kind jsonb`, `refused_citations_by_kind jsonb`, `detail`).
5. `public.understanding_grader_check` — synthetic wrong-pair audit scores (`check_id PK`, `version_id`, `claim_id`, `wrong_event_id`, `producer_model_id`, `judge_model_id`, `judge_role`, `judge_verdict`, `pair_tier`, `wrong_event_kind`, `same_kind`, `hours_to_nearest_citation`, `arc_adjacent`, `evidence_sha256`, `checked_at`; no duplicated text — `claim_id` joins to `understanding_claim.claim_text`, and `GET /understanding/grades/{version_id}` renders both texts).

**`orion_readonly` access (day one):** Explicit column-named `GRANT SELECT (...)` on all five tables (zero blind-arm columns; verified with `scripts/check_orion_readonly_blind_live.py`).

### HTTP debug endpoints (shadow read-only, `orion-durable-runs`)

- `GET /understanding/latest` — returns the latest `UnderstandingVersionV1` (with `age_sec`, explicit dated line `"my picture as of ..."` / `stale_24h` flag, and latest `grade_status` joined from `understanding_version_grade`), or `404` when no version exists / `503` when `UNDERSTANDING_SHADOW_ENABLED=false`.
- `GET /understanding/health` — run counts (24 h / 1 h), miss counts by `outcome`, median & p95 `elapsed_ms`, refused-claim totals, per-kind `events_seen_by_kind`, `gathered_by_kind`, `citations_by_kind`, `unreadable_by_kind` and `label_lost_by_kind`, ungraded versions counted by `lag_reason` (plus `not_attempted`), grader coverage (`% graded within 24h`, rolling 7d negative-pair `n` & false-support rate per tier, `underpowered` flag), and dark-alert status (`ok` / `quiet` / `presence_off` / `capped` / `dark`).
- `GET /understanding/grades/{version_id}` — the real and wrong pairs of one version with claim text, `evidence_text` of each event rendered again, the judge's verdict, and `text_changed` when the hash differs from what the judge saw (an event revised, invalidated or expired since).

### Durable workflow (`orion-durable-runs`, `mind.understanding`)

LangGraph nodes (checkpointed after every step so a mid-run kill resumes cleanly with `resumed_from_node` set per issue #5335):
`gather -> synthesize -> verify_and_persist -> schedule_grade -> finish`
- `gather`: takes the readable events of the 35 allowed kinds since the parent version (the last 24 h when there is no parent), and picks at most 24 with `orion.temporal_self.now.build_now`, the same fair ranking Orion's now uses: at most 3 events about a Prime concern first (it passes the concerns' refs as `held` and their arcs' subjects as `arc_subjects`), then every organ gets a seat before any gets a second, at most 2 per organ. Excluded and unreadable events are removed before the ranking, so they take no seat. Taking events in proportion to their number would give 48% forecasts and 27% camera percepts. Replayed on 56 windows of 6 h (to 2026-12-22 06:00 UTC, no Prime concerns held), the fair pick gives no kind more than 9.1% of all seats, or 13.3% of one window; forecasts fall to 8.1% and percepts to 7.5%. Each version and each miss stores `gathered_by_kind` and `refused_citations_by_kind`. `gather` renders every picked event through `evidence_text` and reads Prime concerns (read-only), latest `SituationStateV1`, recent turns/winners since `parent_version_id`, and the previous version's claims (checking live `temporal_self_event` existence for renewal; drops expired claims >180 d with reason `"evidence_expired"`).
- `synthesize`: single model call on `metacog_background` (under GPU pool hold), producing candidate claims or explicit `"nothing_changed"`.
- `verify_and_persist`: pure code verifier checks every citation exists in `temporal_self_event`, matches the 35-kind allowed `TemporalSourceKind` set (fail-closed), is not an earlier `version_id`, has readable `evidence_text`, is not a single-event restatement (`restatement_only`), and every `concern_id` exists in `PrimeStateV1`; checks change is not wording-only; persists either a new immutable `understanding_version` + `understanding_claim` rows or an `understanding_miss` row.
- `schedule_grade`: enqueues async background grading on `understanding_judge` (never blocks version storage).

## Files likely to touch

### Pre-build benchmark (Step 1a.0)
- `scripts/analysis/benchmark_understanding_prompt.py` — dry-run the draft Understanding prompt on stored turns against `metacog_background` (and `agent` if needed), reporting median/p95 seat time, citation validity rate, restatement refusal rate, and wording-only rate before building the workflow. It also prints `evidence_text` for the newest live row of **every** allowed kind (never a fixture) with its declared content source, and exits non-zero when a kind declared readable renders unreadable. All 35 kinds have at least one live row today.

### Step 1a implementation PR (after Orion review + Juniper yes + benchmark)
- `orion/schemas/understanding.py`, `orion/schemas/durable_run.py`, `orion/schemas/registry.py`
- `orion/understanding/{evidence,verify,prompt,grader}.py` + `orion/understanding/tests/` (including `test_understanding_kind_partition`)
- `services/orion-sql-db/manual_migration_understanding_v1.sql`
- `scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql`
- `services/orion-durable-runs/app/{understanding_graph,understanding_store,understanding_poll,admission_runtime,main,settings}.py`
- `services/orion-durable-runs/{.env_example,docker-compose.yml,tests/test_understanding_graph.py}`
- `config/gpu_pool.yaml` (`understanding_judge` class and route, and its entry in the `agent` role's `owner:` list), `orion/llm/routes.py` (the route's sets), `config/physiology/families.yaml` (`durable.understanding`, Tier 2), `config/integration/postgres_table_writers.yaml`, `config/integration/organs.yaml` (organ `understanding` with Step 1a shadow `exempt_emit` / `exempt_read`)

## Non-goals

- **No Prime reads** (`PrimeStateV1` and Prime's prompt stay untouched — Step 1b waits for `2026-12-c` to close).
- **No `temporal_self_event` writes and no `experience_use` writes** (so Prime's hunger and `2026-12-c` surprises are never altered during shadow).
- **No Intent / chat head start** (Step 2).
- **No live expectation opening/settlement** (Step 3; `expectation_ids` stays `[]`).
- **No Feeling joins** (Step 6 / Feeling Patch 2).
- **No calls to the live `judge` route** (grader uses `understanding_judge` only, while no Juniper turn is active).

## Acceptance checks

1. **Pre-build prompt benchmark:** Run `scripts/analysis/benchmark_understanding_prompt.py` on stored turns on `metacog_background` and report median/p95 seat time, valid-claim rate, restatement refusal rate, and the live render of all 35 allowed kinds before workflow code merges.
2. **Pure verifier & schema gates:** Unresolved `event_id`, disallowed/unknown `source_kind` (fail-closed), self-citing an earlier `version_id`, unknown `concern_id`, `claim_text` outside `[12, 280]` chars, single-event `restatement_only`, unreadable evidence, wording-only diff, and zero-claim runs are all rejected/recorded cleanly; `test_understanding_kind_partition` enforces exact 50-kind partition; expired claims (>180 d) drop with `"evidence_expired"`.
   - **Readable evidence:** a run whose every citation is unreadable stores no version and one `no_valid_claims` miss with `unreadable_evidence` counted. Tests use a blank-label row of every allowed kind, a carried claim whose memory was invalidated, and assert that no prompt contains a `curiosity_run` arm. A blank label on one of the 19 label-dependent kinds fills `label_lost_by_kind`, and a numbers-only `curiosity_run` cannot be cited. Live: `SELECT count(*) FROM understanding_claim c, jsonb_array_elements(c.citations_json) x WHERE btrim(coalesce(x->>'label','')) = ''` returns 0.
3. **Grader negative-pair isolation, independence, and non-vacuous coverage:** Unit test verifies grading creates zero new/modified `understanding_version` or `understanding_claim` rows; `judge_model_id == producer_model_id` records `same_model_skipped`; live SQL join of `understanding_grader_check` to `understanding_claim` citations on `(claim_id, event_id)` returns **0 rows**; a unit test shows no wrong pair shares an id or an arc with a cited event, sits within 24 h of one, or uses repeated text; a unit test shows a hard pair has the cited kind and lies 24 to 48 h away; a test shows the grader's call resolves to class `understanding_judge` and is admitted as `system`; live grader coverage meets `>= 90%` versions graded within 24 h AND `>= 20` easy and `>= 20` hard negative pairs in rolling 7 days, reported apart (otherwise gate reports `"underpowered"`).
4. **Durability / kill-resume proof (issue #5335):** Automated test kills `mind.understanding` mid-run between `synthesize` and `verify_and_persist`, resumes on a fresh driver, produces **exactly one** `understanding_version` row, and emits a `DurableRunStateV1` with `resumed_from_node="verify_and_persist"`; then repeated once on the live service with Juniper's yes.
5. **Shadow isolation (`2026-12-c`):** `scripts/check_attention_test_reads.py --base origin/main` passes with zero diff to Prime's named reads; zero rows written to `temporal_self_event` or `experience_use`.
6. **Live shadow criteria & 14-day promotion review:** Versions form with no chat turn running; after 24 h without a turn a version `< 24 h` old exists if an eligible thought won; same event with different Prime concerns produces different claims; `orion_readonly` reads all five tables cleanly and `scripts/check_orion_readonly_blind_live.py` passes. At deploy, a tracked `verify-live` + `needs-juniper` GitHub issue is opened where **Juniper and Orion** review the 14-day SQL evidence (including per-kind supply, refusal rates, and grader pass rate) before any Step 1b PR opens.
   - **The review names every allowed kind that never fed a version.** Each of the 35 kinds gets one state: `cited`, `gathered_not_cited`, `seen_not_gathered`, `unreadable` or `never_seen`. Each kind that was not cited gets a ticket or a written reason before Step 1b opens. About ten kinds have 15 rows or fewer in 30 days, so some will honestly read `never_seen`.
   - **Step 1b's refusal threshold may not rest on one kind.** The review shows the refusal rate per kind, and the pooled rate again with each kind left out. If leaving one kind out changes the threshold, that kind is fixed or excluded first. `prediction_surprise` is the known risk: all 16,716 rows in 30 days are one series, the cabinet temperature, forecast at 0% to 5% and never crossed (issue #3987).
   - **If the grader gate is not green on day 14, the answer is "not promoted".** Step 1b stays closed; `underpowered` never counts as a pass. The review names the largest `lag_reason`, files a ticket for it, and extends shadow once by 14 days. If the gate is still red on day 28, `UNDERSTANDING_SHADOW_ENABLED` is proposed off and the issue closes as "not promoted: ungraded". Only Juniper can lower the 90% or `n >= 20` bar, in writing on that issue.
   - **Why 90% looks reachable (measured 2026-12-08 to 2026-12-22, `gpu_pool_events`; UNVERIFIED for this route until it runs).** The first estimate counted compute time (about 22 s a call, 15 minutes a day) and the time Juniper's turns kept a lane busy. It left out the wait for a seat.
     - The live `judge`, with the same seat rules proposed here, waited 3.2 s at the median, 86 s at p95 and 258 s at most on gpu1 (n = 512). Of 874 requests, 797 were granted; most of the rest were cancelled by their caller. A grade has 24 h of retries, so a wait of minutes does not threaten 90%.
     - As a background borrower it would look like the evals on gpu1: median 7.3 min, p95 2.3 h, longest 3.0 h (only n = 11).
     - Interactive work from all callers kept a lane busy 1.2 to 9.7 h on each full day, longest stretch 2.15 h. The producer overflowed from the 9B onto another model on 8 of 15,993 background `metacog` grants, so `same_model_skipped` should be rare.

## Found while building (first PR, 2026-12-22)

The pure rules and the benchmark differ from the text above in these ways. Where they conflict, this section is right. Items marked **open** are choices made in code that Orion and Juniper have not settled.

**Evidence**

- `exploration_finding` is allowed but never readable for now. All 223 of its labels in 14 days were ids and joining words. So four kinds have content `none`: `dream_cycle`, `consolidation_window_close`, `visual_run` and `exploration_finding`.
- The lost-label alert covers 21 kinds, not 19: `day_letter` and `exploration_finding` are added.
- 16 kinds are excluded, not 15: `letter_chore` (PR #5802) was added after the design. New kinds start excluded, and it had no live row yet.
- A chat turn whose message and reply hold no letter is unreadable.
- An event with a hole in its words ("room presence None -> absent", 3 rows in 14 days) is unreadable. A label with words in it does not make up for a missing field.
- **Two clocks, on purpose.** The window is by arrival (`ingested_at`), so an event stored late is still seen once. What may be cited is by when it happened (`occurred_at`, 180 days). An event too old to cite takes no seat.
- A window reads at most the newest 1,000 rows of each kind. `seen_by_kind` still counts them all, `read_by_kind` counts the rows after the cap, and `unreadable_by_kind` and `too_old_by_kind` are parts of the rows read.
- The benchmark's kinds check looks at the newest 20 rows of a kind and fails when none is readable. Looking only at the newest row failed on one reading without a journal entry.

**The picture**

- **A miss can take claims out of the picture (open).** `UnderstandingMissV1.dropped_claims` holds the claims whose evidence is gone, the ones that no longer pass, and the ones the model dropped by name. The current picture is the latest version's claims minus what later misses dropped. Without this the picture could never lose its last claim, because a version needs at least one. The second PR builds `GET /understanding/latest` on this rule.
- **One claim per set of links (open).** A second claim with the same events, concern and thread is refused as `duplicate_claim`, a new refusal reason.
- **A refused rewrite changes nothing (open).** The old claim is carried as it was, before any claim that replaces nothing can take its place. One exception: when the model also dropped the old claim as `contradicted` or `resolved`, it leaves. That drop says the claim no longer holds, whatever became of the new one. A new claim on the same links as a claim dropped that way is a new claim, not a change of wording.
- **A drop needs a reason (Orion, 2026-12-23).** The model must give `contradicted` or `resolved` (at first `superseded` too, see the second PR below). Without one the drop is refused, the claim stands, and it is counted in `refused_drops_by_reason` as `no_reason` or `bad_reason` (an invented one). A claim the model only leaves out gets a drop reason of its own, `not_returned`, and never leaves through a miss.
- **A claim may replace several.** It carries the first; the others are dropped as `superseded`. If it is refused, all of them stand. When two rewrites land on the same links, the first is stored.
- **A lost concern link is kept in view.** When Prime lets a concern go, the claim keeps its id in `released_concern_id`, a claim that replaces it keeps it too, and the prompt says the concern was let go, so the model can link the claim to a concern held now. No rule ends such a claim while its evidence holds; the 14-day review counts them (issue #5743).
- **Refusal reasons are finer than the list above.** `too_long` is apart from `empty_claim` (too short), and `bad_handle` (a joining word, a range, a raw id) is apart from `unresolved_ref` (an event that does not exist).
- A cited row that was deleted reads `evidence_expired`. A carried claim outlives a concern Prime let go.
- **Every run stores the parts of its rates.** Versions and misses both carry `claims_before`, `refused_carried_by_reason`, `refused_drops_by_reason`, `concern_restatements` and the per-kind counts. Step 1b's breaker is set from `refused_claims_by_reason` minus `refused_carried_by_reason`: what the model got wrong, without evidence that decayed.
- Older events are shown to the model in today's words, read again by id. The label stored with a citation is never put in a prompt, so an invalidated memory does not come back.

**The prompt**

- **Claims are in Orion's first person ("I am waiting on X") (Orion, 2026-12-23).** Juniper and everyone else are named. No picture exists yet, so there is no old voice to rewrite. A later change of voice would need its own rewriting pass, because kept claims are stored word for word.
- At most 8 are asked for; code does not enforce it (**open**).
- A citation handle must be a whole token. "[E1] and [e2]" refuses the claim (**open**).
- `open_thread_ref` has no producer yet, so it is always empty. Situation lines are accepted, but nothing makes them yet.

**The benchmark**

- The "valid-claim rate" is reported as `stored_new_claims`: new claims a version stored, out of the claims the model wrote. `over_the_aim` (pictures above 8 claims), `third_person_claims` (different claims that say "Orion"), `restated_with_a_concern`, `refused_drops`, `unread_names`, `not_returned_share`, `picture_lost_share` (the share of the picture one run lost for any reason, merged claims left out by the `merged` field of the dropped claim, not by its text; the alert on a collapse is set from it), `passed_but_changed_nothing`, `seat_ends` and `dropped_by_reason` are reported next to it.

## Found while building (second PR, 2026-12-23)

The workflow differs from the text above in these ways. Where they conflict, this section is right.

**The run**

- **`created_at` is when the run read the world,** not when it was stored: the trigger's time or a minute before the run started, whichever is later. The next window starts there, so nothing is lost while the model thinks, and "my picture as of" is true.
- No Prime state in Redis fails the run. Reading it as "no concerns" would take the concern link off every claim.
- No new readable event: the model is not asked and no GPU seat is taken. The run stores a `nothing_changed` miss with the detail "no new readable events". A change of words alone stores one with "wording only".
- A run whose parent is no longer the newest version stores nothing and fails.
- A version made without asking the model (a claim lost some evidence and nothing new happened) carries its parent's `model_id` and an `elapsed_ms` of 0.
- Both verbs stay off cortex-exec's structured-output list. That path keeps only the first object of a bare list, and repairs a cut-off reply into a picture with fewer claims.

**The prompt, after two model runs on 40 stored turns**

- **The model can no longer drop a claim as `superseded`.** It used that word for claims that were still true, because newer events were about something else (22 of 33 drops). Its reasons are now `contradicted` and `resolved`. A claim that replaces another names it in `replaces`, and code still writes `superseded` for that.
- With no picture, "nothing changed" is not offered: it was the answer 7 times of 7. An empty `claims` list is then a `no_valid_claims` miss, not an error.
- A shown claim written out again word for word is that claim kept, or that claim with a new event or concern. Before, 17 such copies in 40 runs were refused as duplicates and cost up to 43 s of model time. Copied twice with different new events, it is still one claim, with both; a copy with an invented link is refused alone. When the model also drops it with a reason that counts, the drop wins.
- The links stand before a claim's text in the prompt, and a note such as "(from E1)" is cut from a claim: the model had copied one.
- **Open:** pictures grow past the asked 8 claims (to 12), and many claims rest on one event.

**When a run starts**

- **An attention winner's id is never stored.** The design had it as `trigger_ref`. `attention_win_offer` is closed to Orion while the winner test is blind, and Orion reads the tables, the logs and the health page. An away trigger is `away:<start of the 6 hours>`, and only "was there a winner since the last look" is read.
- A message starts a run once it is a minute old, because rows stamped just before it can still be landing.
- A message whose tries are used up, or whose run a person cancelled, counts as read for the away rule. Otherwise it would block every away run until the next message.
- A run that ended as `model_error` read nothing: its trigger is tried again like a failed one.
- One winner starts at most one run. A run that a person cancelled is not started again. A failed one is tried 3 times, 20 minutes apart.
- Redis not answering is not "Prime is off": the poller asks again a minute later. A missing or stale saved presence reads as off, as every other reader takes it.

**The grader**

- After a useless answer it waits 10, then 20 minutes, and gives up on the version after 3. All versions together get at most 40 answers a day, counted from the stored rows, so a restart does not start the day again. The tries of one version live in memory. `lag_reason` has four more values: `evidence_gone` (nothing the claims cite can be read any more), `nobody_listening`, `day_cap` and `read_failed` (Redis or the database failed before the judge was asked, which uses no try).
- A judge is trusted or thrown out by its own pairs only, and only the versions it graded are thrown out.
- The wrong pairs are drawn with the version id as seed, so a second try asks about the same pairs.
- "A turn is active" means an unfinished `chat.orion_turn` run younger than 2 hours, or in `gpu_pool_leases` an `interactive` call or a `judge` call that is live or ended under 2 minutes ago. Hub starts no `chat.orion_turn` run yet, so that first test alone never fired.
- It does not stand behind a turn's judge in the queue: same priority, so the older call goes first. A judge that comes while a grade is being written waits for the rest of that call.
- It runs at `system` priority on gpu1, so it can interrupt work that only borrows that card.

**The shadow's GPU waits**

- They are left out of both places that tell Orion "I was made to wait": the `gpu_wait` events and cortex-exec's metacog cue. The physiology report still counts the time the run holds a card, because it measures the cards and not a wait.

**Health**

- The status has no `capped`. A cap needs runs in the last 24 hours, so it can never be why there was no version for 24 hours. Capped triggers are counted under `runs.misses`. Four values are added: `unchanged` (it looked, and the picture still held), `emptied` (it looked, and every claim that was left ended with a reason; it wins over a young version, because nothing of that version is left), `starting`, and `waiting` (the oldest unanswered trigger is under 6 hours old, or no run has ended since it came, or since Prime came back, and one is on its way or Prime came back within 5 minutes: after hours with Prime off the oldest message is old before any run could start).
- The status looks for triggers since the newest good version or `nothing_changed` miss, so a winner that was already looked at raises no false alarm.
- Alerts go to Hub, in the app only, once each: dark, one run that lost most of the picture (from 3 claims up), a kind that lost its labels, and three failed checks in a row.
- "Invalidated memories" reads `unexercised` when no claim ever cited one, `clean` when none was stored after the memory was taken back, else `failing`.

**Switch and grants**

- **`UNDERSTANDING_SHADOW_ENABLED` ships true.** The design said false. New switches ship on in this repo, as `FEELING_SHADOW_ENABLED` did.
- The service's rights come from `config/integration/postgres_table_writers.yaml` with the pull (PR #5778). They now include SELECT on `journal_entries`: without it every reading was unreadable to the service. Orion's rights are in `scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql`, applied by hand, with three ids of `world_pulse_read_seed` so Orion can check which reading a cited event belongs to.

## Recommended next patch

1. Finish Orion's review of this Step 1a spec (especially the readable-evidence rule, `durable.understanding` Tier 2 shadow family, and `understanding_judge` independence/coverage gates) and confirm Juniper's yes to build.
2. Run the dry-run prompt benchmark (`benchmark_understanding_prompt.py`) on stored turns once issue #5281 closes on 2026-12-23 20:01 UTC.
3. Build Step 1a in two thin PRs: (a) pure `orion/understanding/` schemas, citation verifier, and prompt benchmark; (b) `orion-durable-runs` shadow workflow, tables/grants, async grader, and kill/resume proof.
