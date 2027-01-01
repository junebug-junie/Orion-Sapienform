# Orion Cortex Exec

**Cortex Exec** is the execution engine for the Cognitive Runtime. It receives a `PlanExecutionRequest` from the Orchestrator, decomposes it into steps (using Planner/Agents), and coordinates workers (LLM, Recall, Tools) to fulfill the request.

## Contracts

### Consumed Channels
| Channel | Env Var | Kind | Description |
| :--- | :--- | :--- | :--- |
| `orion-cortex-exec:request` | `CHANNEL_EXEC_REQUEST` | `cortex.exec.request` | Direct-RPC request from Orchestrator (bare channel, one per `EXEC_LANE` container -- see below). Handled by `handle()`/`svc` (`Rabbit` chassis, single-consumer). |
| `orion:verb:request` | (fixed) | `verb.request` | Shared verb-dispatch broadcast (`Hunter` chassis -- Redis pub/sub, every subscriber runs every message). Only the `chat`-lane container (and unset/empty `EXEC_LANE`, which falls back to `chat`) subscribes to this -- see "Exec lane containers" below. |
| `orion:cortex:pre_turn_appraisal:request` | `CHANNEL_PRE_TURN_APPRAISAL_REQUEST` | `pre_turn_appraisal.request.v1` | Pre-turn appraisal RPC from Hub (logprob repair pressure). |

### Exec lane containers

Four containers run in production, distinguished by `EXEC_LANE`: `legacy` (base, unset defaults here), `chat`, `spark`, `background` -- each with its own `CHANNEL_EXEC_REQUEST[_LANE]` bare RPC channel. Only `chat` (and empty-string `EXEC_LANE`, which `app/main.py` maps to `chat`) additionally subscribes to the shared `orion:verb:request` broadcast (`app/main.py`, `_lane in {"chat", ""}`) -- this is where chat-lane verbs (`chat_general`/`chat_quick`) actually land, since orion-cortex-orch's lane routing structurally excludes chat from ever using the direct per-lane RPC path.

`legacy` previously also matched that set, meaning both `legacy` and `chat` independently ran every chat-lane verb request in full -- confirmed live, real duplicate LLM gateway calls, fixed 2026-07-13. `legacy` still serves its own real, distinct direct-RPC traffic (e.g. `orion-thought`'s `stance_react`) on its bare `CHANNEL_EXEC_REQUEST` channel -- that's unrelated and unaffected by this fix. See `docs/superpowers/pr-reports/2026-07-13-chat-lane-duplicate-exec-fix-pr.md`.

### LLM gateway usage verbs (`llm_call_usage.verb`)

`orion-llm-gateway` records every bus RPC in `llm_call_usage` (`services/orion-llm-gateway/app/call_usage_emit.py`). For cortex-exec rows, `holder=cortex-exec` and `verb` comes from `ChatRequestPayload.options.verb`. The gateway clips that string to 128 characters. The column itself is `text` with no length check.

These strings are ledger labels for one hop. They are not keys in the verb registry. `VerbRuntime.handle_request` rejects an unregistered name on the verb-request channel (`verb_not_registered`). The gateway does not ask that registry. Nothing joins `llm_call_usage.verb` to an act or a grammar record. The physiology report reads `verb` from `want_ledger`, not from this table. The reader of this column is the check below. No service groups by it yet.

- Verb-step hops (`LLMGatewayService`, `MetacogDraftService`): `gateway_call_verb()` in `app/executor.py`. It sends the plan verb, or nothing. There is no step-name fallback: step names repeat across verbs (`recall_context`, `collect_metacog_context`), and the gateway also reads this field as a control key (`introspect_spark` turns spark publishing off). A hop with no verb stays null, so a new anonymous hop stays visible. Live plans copy the plan verb onto every step, so the metacog draft is `log_orion_metacognition`.
- Repair-pressure probes: `repair_pressure_probe` (`app/pre_turn_appraisal.py`). Not a verb yaml. An open turn uses route `quick_turn`. A held turn uses route `agent`.
- Current-turn signal read: `current_turn_signal_probe` (`app/current_turn_llm_signals.py`). Not a verb yaml. Route `chat`.
- Journal page-index LLM select: `journal_pageindex` (`_journal_pageindex_select_with_llm`). Not a verb yaml. That call sets no route, so the gateway's default route applies. In the week to 2026-12-08 it wrote no row (zero cortex-exec rows with a null route).

Naming a hop writes the ledger column. It does not decide whether a spark candidate is published. The publish gate only skips `introspect_spark`, a skip flag, or a few purpose markers (`services/orion-llm-gateway/app/llm_backend.py`, `_should_publish_spark_candidate`). `test_fixed_side_hop_names_are_not_gateway_control_verbs` reads the gateway's own constants (`_INTROSPECT_SPARK_VERB`, `_SKIP_SPARK_CANDIDATE_PURPOSES`) from its source and checks every constant `"verb"` and `"purpose"` literal in this service against them. Both probes already send `skip_spark_candidate_publish`. The draft and the journal pick do not. By the code, both build a non-empty `spark_meta`: the gateway's `_spark_ingest_for_body` falls back to the last message's content, and both hops send a user message and `raw_user_text`. So they pass the publish gate today, with `trace_verb` `unknown`; after this change the same publish carries the hop's name. No live publish is counted: the channel is pub/sub with no store (UNVERIFIED live). That candidate channel (`orion:spark:introspect:candidate`) has had no consumer since spark-introspector was retired on 2026-07-28 (`orion/bus/channels.yaml`, `consumer_services: []`), and no table stores it, so the label change reaches no corpus. The thought-capture special case matches `chat_general` only, so these hops do not enter it.

`holder` is the caller service name. All four cortex-exec containers write `cortex-exec`. `node` on these rows is null (the gateway's own node name is empty). The route is what tells the hops apart.

Post-deploy check (issue #4163). A rolling week cannot prove the fix: old unnamed rows stay in that window.

Pin the window with all four containers. Before the deploy, record each container's image digest. After the deploy, read them again:

```bash
docker inspect -f '{{.Name}} {{.State.StartedAt}} {{.Image}}' \
  orion-athena-cortex-exec \
  orion-athena-cortex-exec-chat \
  orion-athena-cortex-exec-spark \
  orion-athena-cortex-exec-background
```

The window is valid only when every one of the four digests changed. The window starts at the latest of the four `StartedAt` times. After that time every container runs the new image, so an unnamed row cannot come from a container that was not rebuilt. A container that restarts later for another reason moves its `StartedAt` but keeps its digest, so the window stays valid. Live on 2026-12-08 the four containers carried four different digests (Orion, PR #4620 round 3), so compare each one with its own earlier value.

```sql
select route,
       count(*) as n,
       count(*) filter (where coalesce(verb, '') = '') as unnamed
from llm_call_usage
where recorded_at > timestamptz '<latest StartedAt>'
  and holder = 'cortex-exec'
group by 1
order by unnamed desc, n desc;
```

A zero counts only when the route has at least 20 rows in the window (`n >= 20`). An idle route also reads zero. Expected time to 20 rows, from the week to 2026-12-08 (`python3 scripts/orion_sql_read.py "select route, count(*) from llm_call_usage where recorded_at > now() - interval '7 days' and holder = 'cortex-exec' group by 1"`):

- `metacog_background` (the draft): about 250 rows a day, so 20 rows in about 2 hours. This is the fast signal. Its unnamed count must be 0.
- `agent`: about 830 rows a day, so 20 rows in under an hour. Its unnamed count must be 0. All five gateway call sites in this service now send a name (the four hops above and the verb step), and the held-turn repair probe is 1,996 of the 2,044 unnamed `agent` rows in that week (completion 45, or 128 at its `max_tokens` cap). Any unnamed `agent` row in the window is an alarm: a verb step with a blank verb name, or a model call outside these five sites (issue #4666).
- `chat` (the current-turn probe): about 30 rows a day, so 20 rows in about 16 hours. Unnamed must be 0.
- `quick_turn` (every row is the open-turn probe): 16 rows in the last 24 hours on 2026-12-08, so 20 rows can take 1 to 2 days. Unnamed must be 0.
- `metacog` was the draft route until 2026-12-03 and should stay quiet.
- These routes are already clean and must stay at zero unnamed: `quick`, `quick_embodied`, `judge`, `quick_background`.

### Pre-turn appraisal RPC (repair pressure v2)

Second Rabbit listener (`app/pre_turn_appraisal.py`) serves Hub pre-turn appraisal requests. Paradigms are resolved from `orion/substrate/appraisal/paradigms/registry.py` (`PARADIGM_REGISTRY`); today `repair_pressure` runs logprob YES/NO probes via LLM Gateway and returns a `TurnAppraisalBundleV1`.

**Flow**

1. Hub publishes `PreTurnAppraisalRequestV1` on `orion:cortex:pre_turn_appraisal:request`.
2. Handler loops `paradigms_requested`, builds each paradigm from `PARADIGM_REGISTRY`, runs with timeout from `req.options.timeout_ms`.
3. `repair_pressure` paradigm calls LLM Gateway with `return_logprobs=true` (`REPAIR_PRESSURE_PROBE_ROUTE`, default `quick_turn`). A held turn (the request carries `gpu_lease`: world-pulse reads, curiosity, other durable runs) ignores that route and probes on its own seat: route `agent` plus the hold as `options.gpu_lease` (`orion.llm.resource_lease.held_call_route`; Juniper 2026-11-12, world-pulse work never goes to the fast or metacog lane). A refused attach is a failed check, never a retry on `quick_turn`. The probe scores per-token logprobs from either reply shape (`raw.choices[0].logprobs.content` from Strata/OpenAI-compatible seats, flat `raw.completion_probabilities` from llama.cpp); until 2026-11-12 it read neither and every probe fell to the fixed text fallback (`text_classifier_v2_fallback`, confidence 0.65). A refused, empty, or unparseable probe marks the paradigm failed with a reason in `failure_reasons` (e.g. `shed:cabinet_hot`); its level is unknown, never 0.0.
4. Kind scores + weights (`REPAIR_PRESSURE_WEIGHTS_V2_PATH`) feed `assemble_repair_contract_delta()`; contract metadata attached when mode changes.
5. Reply on `orion:cortex:pre_turn_appraisal:result:{correlation_id}` as `TurnAppraisalBundleV1`.

**Operator enable** — Hub: `ENABLE_PRE_TURN_APPRAISAL=true`. Cortex-exec: **only one replica** may register the pre-turn listener (`ENABLE_PRE_TURN_APPRAISAL_HANDLER=true` on main `cortex-exec`; lane containers `chat` / `spark` / `background` must set `false` in compose to avoid RPC reply races).

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_PRE_TURN_APPRAISAL_HANDLER` | `true` (main only) | Register Rabbit listener on `orion:cortex:pre_turn_appraisal:request`. Lane replicas: `false`. |
| `REPAIR_PRESSURE_WEIGHTS_V2_PATH` | `config/substrate/repair_pressure_weights.v2.yaml` | Kind weights for level reduction. |
| `REPAIR_PRESSURE_PROBE_ROUTE` | `quick_turn` | LLM Gateway route for logprob probes. `quick_turn` is the fast class at interactive pool priority, so the heat reflex never sheds it (on `quick` it was shed on 19/19 turns 2026-10-20..21). The probe's envelope carries the turn's correlation id, so its pool lease joins to the turn. |
| `CHANNEL_PRE_TURN_APPRAISAL_REQUEST` | `orion:cortex:pre_turn_appraisal:request` | Request channel. |
| `CHANNEL_PRE_TURN_APPRAISAL_RESULT_PREFIX` | `orion:cortex:pre_turn_appraisal:result` | Reply channel prefix. |

Every repair-pressure probe also sets `options.verb=repair_pressure_probe` so `llm_call_usage` can attribute the hop (issue #4163).

**Fail-closed notes**

- Missing weights file → slice notes include `weights_file_missing`, level stays 0.
- Unknown paradigm name → listed in `failed_paradigms`.
- Probe timeout / LLM failure → paradigm in `failed_paradigms`, Hub wiring returns no bundle (fail-closed when bus missing: log + skip).

**Tests**

```bash
cd services/orion-cortex-exec
pytest tests/test_pre_turn_appraisal_rpc.py -q

# Substrate paradigm + registry (repo root)
pytest tests/test_paradigm_registry.py tests/test_repair_pressure_v2_paradigm.py -q
```

**Related:** Hub `ENABLE_REPAIR_PRESSURE_SPEECH_WIRING` + executor `compile_speech_contract()` merge `repair_pressure_contract` into TURN CONTRACT text on the same turn.

### Chat-scoped attention/curiosity frame — current-turn LLM signal probe

`app/chat_stance.py::build_chat_stance_inputs` runs `orion.substrate.attention_frame.build_attention_frame` on every real chat turn when `ORION_CURIOSITY_FRAME_ENABLED=true`. One of its detectors, `CurrentTurnSignalDetector` (`orion/substrate/attention/detectors/current_turn.py`), is a pure, synchronous reader of `ctx["current_turn_llm_signals"]` — a list of `{"phrase", "type"}` candidates populated BEFORE the frame build by a same-turn LLM RPC call (`app/current_turn_llm_signals.py::populate_current_turn_llm_signals`).

This replaces a deleted regex-based detector (`LegacyRegexSignalDetector`) whose "any capitalized word" pattern matched sentence-initial interjections ("Heck" in "Heck yeah!") as fake candidates, with no real filter beyond a 9-word allowlist. The LLM call is a quick-lane classification call (short JSON-array output, tight timeout, small `max_tokens`), fail-open by contract: an unbound bus, RPC failure/timeout, or malformed output all degrade to zero candidates and a distinguishable WARNING log — never a raised exception, never a delayed chat turn beyond the configured timeout.

**Structural floor (2026-08-21, tightened 2026-08-22):** confirmed live, hours
after the regex detector was already deleted and replaced: the LLM still
returned bare single words as "concept"/"other" candidates ("bus", "Glad",
"Compact", "Interesting") — the same class of unactionable garbage as the
deleted regex's failure mode, one step removed rather than eliminated.
`parse_current_turn_llm_signals()` dropped any single-token phrase not typed
`person`/`place` — a floor under the prompt's own filtering instruction, not a
replacement for it. **Confirmed live again 2026-08-22**, hours after that floor
shipped: "bus" got through a second time because the model classified it
`place` instead of `concept` — the word never changed, only the model's own
(unreliable) classification did. A bare single token now ALSO has to be
capitalized to survive the person/place carve-out (a real name/place is
capitalized by ordinary convention; a lowercase word claiming to be one is
almost always a mistyped common noun) — two independent signals instead of
trusting the model's type field alone (uses `not phrase[:1].islower()`, not
`.isupper()` — the latter is False for every uncased script like CJK/Arabic,
which would wrongly drop a real bare name in one of those). See
`evals/run_current_turn_signal_eval.py` for the labeled precision fixture this
threshold is measured against (includes the exact live-garbage strings from
both incidents as regression cases).

**Disclosed, not fixed:** a sentence-initial interjection is capitalized by
ordinary English convention too — if the model ever mistypes one of those as
`person`/`place` instead of `other`/`activity`/`belief` (not yet observed
live, but this arc's own two incidents already prove the type field is
unreliable call-to-call for the identical word), it reproduces the deleted
regex detector's exact known failure mode one layer up. No static interjection
denylist was built to close this pre-emptively — nothing has been observed
hitting it yet, and CLAUDE.md's metric-quality-gate calls for a live-data
sanity check before wiring a new mechanism in, not building one on spec.
Every bare-word person/place acceptance logs at INFO (`current_turn_llm_signal_bare_word_name_accepted`)
specifically so this highest-risk path is auditable if it ever does start
happening.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CURRENT_TURN_SIGNAL_PROBE_ROUTE` | `chat` | LLM Gateway route for the current-turn read. `quick` (8B) failed `evals/run_current_turn_disclosure_live_eval.py` (work commands read as shared news). |
| `CURRENT_TURN_SIGNAL_PROBE_TIMEOUT_SEC` | `3.0` | Bus RPC wait bound; a slow/dead gateway yields zero candidates and an unavailable read, which suppresses background curiosity for the turn. |
| `CURRENT_TURN_SIGNAL_PROBE_MAX_TOKENS` | `256` | Completion budget — `wants_direct_answer` plus up to 3 items, each with a follow-up question. |
| `CURRENT_TURN_SIGNAL_PROBE_TEMPERATURE` | `0.0` | Pinned so the same message gets the same read. |

The read replaces the curiosity policy's old verb-prefix / trailing-`?` regexes: `wants_direct_answer` decides whether Orion's background threads may become a question this turn, and each item's `question` becomes the attention frame's ask (`selected_action.question_text`), which `stance_react.j2` treats as Orion's own curiosity. Live eval: `ORION_BUS_URL=redis://<bus-host>:6379/0 python services/orion-cortex-exec/evals/run_current_turn_disclosure_live_eval.py --lane chat` (it takes a GPU pool operator hold and calls through the gateway, `orion/evals/leased_llm.py`; `--lane agent` runs the same model on gpu1 without waiting for gpu0 to be lent).

**Tests**

```bash
cd services/orion-cortex-exec
pytest tests/test_current_turn_llm_signals.py tests/test_attention_frame.py tests/test_attention_frame_integration.py -q

# Detector unit tests (repo root)
pytest orion/substrate/tests/test_current_turn_signal_detector.py -q
```

**Evals**

```bash
python services/orion-cortex-exec/evals/run_current_turn_signal_eval.py
```

### Reverie glimpse voice label (memory Stage 2, PR D)

`_project_reverie_glimpse` renders the latest reverie through `orion/memory/voice_render.py`, so it reads as
Orion's own thought, "not something Juniper and I discussed". Only `chat_stance_brief.j2` (the legacy
`chat_general` stance) renders `chat_reverie_glimpse`; the live `stance_react.j2` does not. Adding it there is
pending Juniper's decision. Concept table: `orion/memory/README.md`.

### Grammar substrate (shadow observability)

| Channel | Env Var | Kind | Description |
| :--- | :--- | :--- | :--- |
| `orion:grammar:event` | `GRAMMAR_EVENT_CHANNEL` | `grammar.event.v1` | Execution trajectory trace (one per plan run). |

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PUBLISH_CORTEX_EXEC_GRAMMAR` | `false` | Enable grammar publish after plan execution. |
| `GRAMMAR_EVENT_CHANNEL` | `orion:grammar:event` | Grammar bus channel. |

Trace id format: `cortex.exec:{NODE_NAME}:{correlation_id}`. Execution semantics use `GrammarAtomV1.semantic_role` (e.g. `exec_step_started`), not custom `GrammarEventKind` values.

### Published Channels (Worker RPC)
Exec sends requests to these channels and listens for replies on ephemeral `reply_to` channels.

| Target Worker | Channel (Env Var) | Default Value | Kind |
| :--- | :--- | :--- | :--- |
| **LLM Gateway** | `CHANNEL_LLM_INTAKE` | `orion-exec:request:LLMGatewayService` | `llm.chat.request` |
| **Recall** | `CHANNEL_RECALL_INTAKE` | `orion-exec:request:RecallService` | `recall.query.request` |
| **Council** | `CHANNEL_COUNCIL_INTAKE` | `orion:agent-council:intake` | `council.request` |

### LLM hop message shape

`_build_hop_messages()` keeps the rendered verb task in the system message. When a verb has no user turn, Cortex Exec appends the service-authored user instruction `Carry out the task in the system message.` Existing user turns are left alone. A missing task and missing user turn fails locally. This is required by the shared Qwen3.5 fast/metacog worker's chat template: after the 2026-11-13 cutover, system-only `journal.compose`, `reverie_narrate`, and `visual_context_interpret` requests returned HTTP 500 (`No user query found in messages`) before inference. The outgoing `llm_request_message_shapes` log provides the role trace. Run `evals/smoke_system_only_metacog.py` under an operator lease to check the live worker without bypassing the GPU pool.

A hop that asks for one JSON object (`ctx["response_format"]` is a dict, `ctx["return_json"]` is true, or `structured_output_schema` / `structured_output_method` is set in `ctx["options"]` or ctx) gets `Respond now with the JSON object the system message asks for.` instead (`JSON_TASK_TURN`). Reason, measured 2026-11-17: with the generic sentence, `stance_react` on the Strata agent lane (qwen3.8-flash-next) replied with the single character `{` and ended its turn (Strata's request monitor: `output_tokens: 2`, `finish: stop`; gateway `strata_json_rejected ... raw='{'`). On two real failing stance prompts, the model's probability of ending the turn right after `{` was 0.15 and 0.07-0.12 with the generic sentence, 0.012-0.029 and 0.011-0.014 with the JSON sentence. Check a stored request with `evals/eval_json_task_turn_end_after_brace.py` (operator lease, a handful of calls). Those failures began when the generic turn shipped (11-13, #3306): 0-1 a day before, 6-15 a day after, nearly all on autonomous turns (curiosity, pr-field-notes, world pulse) that have no user message.

### Environment Variables
Provenance: `.env_example` → `docker-compose.yml` → `settings.py`

| Variable | Default (Settings) | Description |
| :--- | :--- | :--- |
| `CHANNEL_EXEC_REQUEST` | `orion-cortex-exec:request` | Main input. |
| `CHANNEL_LLM_INTAKE` | ... | LLM worker channel. |
| `CHANNEL_RECALL_INTAKE` | ... | Recall worker channel. |
| `CHANNEL_COUNCIL_INTAKE` | ... | Council worker channel. |
| `ORION_REPO_ROOT` | auto-detected | Optional override for repo-root resolution (`app/orch_paths.py`) when the container layout differs from local dev. |
| `ORION_ACTION_OUTCOME_DB_URL` | compose sets this from `CORTEX_EXEC_PG_DSN` (`orion_cortex_exec`, empty password in the example) | Shared SQL store for autonomous action outcomes. When set, chat-stance `load_action_outcomes` reads the `action_outcomes` table (written by sql-writer from `action.outcome.emit.v1`); when blank it falls back to the per-container JSON file `ORION_ACTION_OUTCOME_STORE_PATH`. |
| `CORTEX_REQUEST_CHANNEL` | `orion:cortex:request` | cortex-orch's public request intake channel. `verb_adapters.py` round-trips its own orch calls through it (read via `app/orch_paths.py`'s `CORTEX_ORCH_REQUEST_CHANNEL`). |
| `CORTEX_EXEC_RENDER_SCENE_DURABLE_ENABLED` | `true` | `skills.imagination.render_scene.v1` with a `dispatch_id` submits a `reverie.visual` durable run (`run_id = reverie_visual_run_id(dispatch_id)`, admission `service.route.diffusion`) through cortex-orch's durable ingress (`app/durable_kickoff.py`, shared with self-study reflect) and returns once the runner's receipt names that run: `outcome="unknown"`, `settlement={state: "pending", durable_run_id, submitted_at, deadline_at}`. execution-dispatch settles the real outcome from the run's terminal state. An unconfirmed submit returns `settlement.state="not_submitted"` (ok=false) with no fallback to the direct call, because the deterministic run may already exist. Manual runs (no `dispatch_id`) and `false` use the direct `/visual-chain/run-once` call. Design: `docs/superpowers/specs/2026-09-28-visual-reverie-durable-graph-design.md`. |
| `CORTEX_EXEC_RENDER_SCENE_RETRY_WINDOW_SEC` | `0` | The durable render's retry window (`admission.deadline_at = submit + this`). `0` = the visual baseline interval (`orion/reverie/baseline.py`, 5400 s): a run that cannot make its image before the next scheduled need ends `failed`/`retry_window_expired` and gives way to it. Capped at `REVERIE_VISUAL_MAX_RETRY_WINDOW_SEC` (6600 s, `orion/schemas/reverie_visual_run.py`): orion-thought releases attempts older than its `ORION_VISUAL_CHAIN_ATTEMPT_MAX_AGE_SEC`, so no run may outlive that. |

### Self-study folded into curiosity (2026-10-30), Layer 1 and Self Atlas retired (2026-11)

Self-study used to have three layers here: Layer 1 (inspect, repo/hardware/behavior
facts), Layer 2 (concept induction), and Layer 3 (a daily LLM reflection written to
`self_concept_history` as `produced_by='layer3_reflect'`). Layers 2 and 3, the
`self_retrieve` path, the dead RDF writeback code, the `orion-self-study-enrichment`
service and the four self-study verbs were retired on 2026-10-30 (proposal
`docs/superpowers/specs/2026-10-29-self-study-into-curiosity-proposal.md`).

Layer 1 (`app/self_study.py`, `app/self_study_refresh.py`, `SELF_STUDY_INSPECT_INTERVAL_SEC`,
the `orion:self_study:items:write` channel) was retired with Self Atlas in 2026-11
(`docs/superpowers/specs/2026-10-30-self-atlas-replacement-proposal.md`, Patch B). It only
fed Self Atlas. The dig kit (`python -P -m orion.dig body|inventory|compare`) and the body
atlas answer "what am I made of" on demand. The `self_knowledge_items` table and its rows
stay as history; nothing writes to it now. The repo-root and orch round-trip helpers that
`verb_adapters.py` still needs moved to `app/orch_paths.py`.

Kept: `skills.self_study.analyze.v1` (telemetry window analysis, tier 0 `autonomic`) and
`app/self_study_analysis.py`. Since 2026-11-07 (ladder retirement PR 6) nothing triggers it
automatically: its only trigger was the dispatch rung's `analyze_self_study_source` template,
and the reverie painter now reads curiosity's self-inquiry answers instead of its journals.
It stays in the verb catalog as a callable skill.

### AutonomyStateV2 on chat stance (default off)

`app/chat_stance.py` can run the AutonomyStateV2 reducer after social/reasoning locals are built and **before** writing `ctx["chat_social_bridge_summary"]`.

| Variable | Default (`.env_example`) | Description |
| :--- | :--- | :--- |
| `AUTONOMY_STATE_V2_REDUCER_ENABLED` | empty / not `true` | When `true`, compile typed evidence from stance locals → `reduce_autonomy_state` → `ctx["chat_autonomy_state_v2"]` + delta + debug keys. |

**Flow (flag on)**

1. `_project_social_from_beliefs` / `_compile_reasoning_summary` produce locals.
2. `compile_autonomy_evidence(...)` (omit-when-empty) stamps optional `signal_kind` / `dimension` / `value`.
3. `reduce_autonomy_state` mints tensions via `chat_evidence_to_tension` + `signal_drive_map` (no keyword pressure).
4. Debug: `chat_autonomy_evidence_debug`, `chat_autonomy_tension_debug` (from reducer `tensions_minted`), `chat_autonomy_movement_debug`.

**Do not enable** until the movement eval is green:

```bash
PYTHONPATH=. python orion/autonomy/evals/run_autonomy_v2_movement_eval.py
```

Operator notes: [docs/autonomy_state_v2_reducer.md](../../docs/autonomy_state_v2_reducer.md). Package README: [orion/autonomy/README.md](../../orion/autonomy/README.md).

### Recent dispatch actions in chat evidence (P2, always on)

`_project_recent_dispatch_actions` (`app/chat_stance.py`) queries
`load_action_outcomes(subject="orion")` directly — **not** gated by
`AUTONOMY_STATE_V2_REDUCER_ENABLED` and not read from `ctx`, on purpose:
reading `ctx["chat_autonomy_state_v2"]["last_action_outcomes"]` instead would
silently go blank whenever the reducer resolved a different subject for that
turn (e.g. `"relationship"` during autonomy contextual fallback), even though
real Layer 9 (`orion-execution-dispatch-runtime`) dispatch outcomes exist
under `subject="orion"`. Result lands in `ctx["chat_recent_dispatch_actions"]`
(at most 3, newest-first, projected to exactly `{kind, summary, success,
observed_at}` — never `action_id`/`query`/`articles`/`salience`) and renders
in `orion/cognition/prompts/chat_general.j2`'s EVIDENCE-GATED CLAIMS section.
Fail-open: `[]` on any DB/parse failure, never raises.

```bash
pytest services/orion-cortex-exec/tests/test_chat_stance_autonomy_v2.py -q
```

### Golden concepts in chat evidence (always on)

`chat_stance.py`'s `CognitiveUnificationLayer` runs an always-on (`pull_on_cold=True`)
`concept_induction` producer lane, backed by
`orion/substrate/relational/adapters/concept_induction_ctx.py`. It reads golden concepts
(Orion, Juniper, Claude, the Orion↔Juniper relationship) and organically-grown topic-foundry
concepts from the shared FalkorDB substrate graph (`SUBSTRATE_STORE_BACKEND=falkor`,
`FALKORDB_URI`, `FALKORDB_SUBSTRATE_GRAPH=orion_substrate` in `.env` — same instance
`orion-hub` seeds/decays and `orion-recall` reads from) via `query_concept_region()`,
filtered to `anchor_scope in ("orion", "relationship", "juniper", "claude")` and bucketed
into `concept_type` (`self` for orion/juniper, `relationship` for the relationship anchor
and for claude — Claude is a Hub collaborator, not part of Orion's own self-identity, and
`relationship` is the closest fit among `_project_concept_from_beliefs`'s fixed 4 buckets;
any node's own explicit `metadata["concept_type"]` still wins when present).

Before PR #1128 this adapter read a dead spaCy pipeline
(`orion.spark.concept_induction.profile_repository`) that always returned `None` — the
producer lane existed and was correctly wired end-to-end, but had nothing real behind it.
Uses a lazily-initialized module-level store singleton (avoids a circular import with
`chat_stance.py`, which lazily imports this adapter) and never raises — a construction or
query failure degrades to `None`, same as an empty result.

```bash
pytest orion/substrate/relational/tests/test_concept_induction_ctx_adapter.py -q
```

See `services/orion-hub/README.md` § 5.5 for the full concept-atlas pipeline this reads
from (seeding, decay, typed relation classification, autonomous ingestion).

### drive_state.v1 visibility on chat stance -- removed 2026-07-30

The `chat_drive_state` / `CHAT_STANCE_DRIVE_STATE_VISIBLE` / `app/drive_state_postgres.py`
Postgres `drive_audits` read described here was removed in `chore/delete-orion-drives`
Wave 2a: its source table lost its last producer (`orion/spark/concept_induction/audit.py`)
in Wave 1, so this section was reading a frozen table, not a live signal. `AutonomySliceV1.
dominant_drive`/`active_tensions` are now always empty/`None` (see `app/autonomy_slice.py`).

### Turn effect and drive tensions (bus)

When the executor computes `turn_effect` / `turn_effect_evidence`, they are included in `PlanExecutionResult.metadata`. Hub merges that metadata into each chat turn `spark_meta`, so `orion-spark-concept-induction` can derive `extract_tensions` from `spark_meta.turn_effect`. For graph-backed tension kinds on `DriveAudit`, `orion-rdf-writer` must still consume `memory.drives.audit.v1` after concept-induction publishes it.

**Stack verification (after deploy):** subscribe to the Hub chat turn channel (see Hub `chat_history_turn_channel`) and confirm envelope payloads include `spark_meta.turn_effect` on turns where phi telemetry ran. Confirm `orion-spark-concept-induction` logs `handle_envelope` for that channel and `orion-rdf-writer` logs RDF for `memory.drives.audit.v1`. In GraphDB, query the latest `DriveAudit` for your subject and check `orion:derivedFromTension` / `orion:tensionKind` bindings.

### RPC-health snapshot publish (on in `.env_example`, live since 2026-07-24)

Step 3 of `docs/superpowers/specs/2026-07-23-rpc-health-signal-gateway-wiring-design.md`.
`OrionBusAsync.rpc_request()` already keeps a bounded in-memory tally of this process's
own RPC success/timeout outcomes (`orion/core/bus/rpc_health.py`). When
`RPC_HEALTH_PUBLISH_ENABLED=true`, a periodic task (`orion/core/bus/rpc_health_publish.py`)
drains that tally every `RPC_HEALTH_PUBLISH_INTERVAL_SEC` seconds and publishes an
`RpcHealthSnapshotV1` envelope on `orion:rpc_health:snapshot`, consumed by
`orion-signal-gateway`'s `rpc_health` organ.

**Not `svc.bus`.** This service's real RPC traffic flows through `_rpc_bus` (a
`fork_rpc_client(svc.bus)` child, see `verb_runtime.bus = _rpc_bus`), not the chassis's own
`svc.bus` that runs `_heartbeat_loop()`. The publish task reads via the existing
`_bus_for_rpc()` helper so it always drains the instance actually carrying real traffic —
snapshotting `svc.bus` directly would silently report an always-empty aggregator. See that
spec's "Resolved (2026-07-24)" section for the full trace.

Off by default until live-verified per the spec's acceptance checks (real nonzero
`success_count`/`timeout_count` after real traffic, observable on
`orion-signal-gateway`'s `orion:rpc_health:*` subscription). Live-verified and enabled.

**Per-lane identity and per-hop breakdown (2026-09-24).** Each lane container publishes
`instance=<EXEC_LANE>` (`legacy`/`chat`/`spark`/`background`), so the signal gateway keeps four
organs (`rpc_health_cortex_exec__<lane>`) instead of one slot the four overwrote. With
`RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true` (default true since 2026-09-24, after
`orion-signal-gateway` and `orion-equilibrium-service` shipped the field first) each snapshot also carries `channel_latency`: per-hop success/timeout counts
and sufficient statistics of `ln(ms)`, keyed by request channel (or `<channel>#<health_label>`).
Hop key conventions and the `record_hop_success`/`record_hop_timeout` API for non-`rpc_request`
paths: `orion/core/bus/rpc_health.py` module docstring.

### Collapse mirror verbs and φ-gated causal density

Cortex Exec registers collapse verbs in `app/collapse_verbs.py` (`orion.collapse.log`, `orion.collapse.enrich`, `orion.collapse.score`). Scoring logic lives in `orion/collapse/service.py` and is invoked by `orion.collapse.score`.

**Lanes** (`mirror_kind()` in `orion/schemas/collapse_mirror.py`):

| Lane | Typical observer / origin | Scoring |
| :--- | :--- | :--- |
| `strict` | Juniper-observed, or `source_service` → `collapse_mirror_service` | Self-reported numeric signals only (unchanged). |
| `metacog` | Orion-observed, or `source_service` → `metacog` | Blends self-report with computed `SelfStateV1` φ evidence when available. |
| `unknown` | Everything else | Self-reported numeric signals only (unchanged). |

For **metacog-lane** entries, `ScoreCausalDensityVerb` hydrates the latest fresh `self_state` via `hydrate_felt_state_ctx()` (`app/substrate_felt_state_reader.py`, same reader used by `chat_stance.py`) and passes it to `score_causal_density_with_self_state()`. The blend is `0.35 × self_report_score + 0.65 × phi_evidence_score` (clamped `[0,1]`). φ evidence combines max `prediction_error_scores`, `overall_condition` severity rank, and a bump when `trajectory_condition == "degrading"`. Narrative fields (`summary`, `mantra`, `trigger`, etc.) are untouched — only `causal_density.score` and the derived `is_causally_dense` boolean change.

If `self_state` is absent, stale, or fails to parse, metacog-lane scoring falls back to pure self-report (fail-open, same as strict/unknown). `score_causal_density(event_id)` remains a no-`self_state` entry point for callers that do not need the blend.

**Relevant env (no new keys for this feature):**

| Variable | Default (`.env_example`) | Role |
| :--- | :--- | :--- |
| `ENABLE_SUBSTRATE_FELT_STATE_CTX` | `true` | Gates Postgres reads in `SubstrateFeltStateReader`. When `false`, metacog scoring uses self-report only. |
| `SUBSTRATE_FELT_STATE_DATABASE_URL` | `postgresql://…/conjourney` | Postgres URL for `substrate_self_state` (written by `orion-self-state-runtime`). |
| `SUBSTRATE_FELT_STATE_MAX_AGE_SEC` | `120` | Freshness window; stale rows are not injected. |

**Tests:** `tests/test_collapse_service_causal_density.py` (repo root) covers strict-lane parity, metacog pull-down/pull-up, dict-shaped `self_state` coercion, and malformed-input fallback.

### Situation brief

`app/situation.py`'s `build_situation_for_ctx()` assembles a `SituationBriefV1` (`orion/schemas/situation.py`) once per session (cached, TTL-gated) covering time, presence, weather, lab, camera perception, and runtime identity, then compresses it into one `SituationPromptFragmentV1.compact_text` block injected into `chat_general.j2` via `ctx["situation_prompt_fragment"]`. Every sub-context follows the same fail-open shape: a `_build_X_context()` wrapping a `_fetch_X()` in try/except, degrading to `available=False` ("do not infer") on any failure rather than guessing, with `diagnostics.provider_status`/`provider_errors` recording the outcome.

**Conversation phase (`ConversationPhaseContextV1`, Redis-backed since 2026-08-21):** `_build_conversation_phase()` (async) buckets "how long since we last talked" into `same_breath`/`short_pause`/`resumed_thread`/`long_gap`/`next_day`/`stale_thread`, driving reconnection/reassurance framing in replies. The last-user-turn/last-Orion-turn timestamps live in Redis (`orion/situational/session_turn_phase.py`, key `orion:cortex-exec:session_turn_phase:{session_id}`, single JSON payload, 7-day TTL), not in an in-process dict — there are four separate `orion-cortex-exec` containers (`-chat`/`-background`/`-spark`/main), each an independent process, and a single chat turn's pipeline can touch more than one of them. `mark_orion_turn()` (`app/router.py`, called at the end of `run_plan`, keyed by the plan context's top-level `session_id`) is the other writer, doing a read-modify-write so it never clobbers the user-turn side of the pair. Both `read_session_turn_state`/`write_session_turn_state` are fail-open (a Redis hiccup degrades to `phase="unknown"`, never raises) and require the store's bus to be bound at startup via `orion/situational/state_buses.py::bind_situation_state_buses()` (`main.py`); the phase-bucketing thresholds themselves are unaffected by this — only where the timestamps are stored changed. Unified (Orion-mode) turns build their situation brief in orion-hub's process instead, so Hub's startup calls the same helper; the stance step (`stance_react`, dispatched by orion-thought) is what runs `mark_orion_turn` for those turns.

**Runtime identity (`RuntimeContextV1`, 2026-08-14):** which LLM model is actually serving Orion's chat replies, added because Orion previously had no way to know. `_fetch_runtime_context()` reads GPU pool state (one `orion:gpu_pool:state` RPC with the pool's config via `orion/situational/runtime_route_view.py`, bound at startup by `bind_situation_state_buses`; built into a per-route view by `orion/gpu_pool/route_view.py`) for the model a call on `ORION_SITUATION_RUNTIME_ROUTE` (default `chat`) would land on right now -- GPU pool stage 6.3; it no longer reads the gateway's retiring `GET /routes`. An unreachable pool reads as unavailable, never a guessed model. Cached `ORION_SITUATION_RUNTIME_TTL_SECONDS` (default `120`). Renders as `"Default model for route <route>: <id>. The GPU pool places each call itself, so this is the route's default, not a confirmation of this turn."` or `"Current model: unavailable; do not infer or guess a name."` — never a guessed name. When the caller passes `ctx["gpu_placement"]` (orion-hub does, for a turn holding a GPU pool lease) the line instead states the granted role's discovered model: `"You are running on model: <id> (GPU pool role <role>, profile <profile>, held for this turn)."` (`RuntimeContextV1.placement="lease"`).

| Variable | Default (`.env_example`) | Role |
| :--- | :--- | :--- |
| `ORION_SITUATION_RUNTIME_ENABLED` | `true` | Master switch. Unlike perception this carries no private-home content, so it defaults on. |
| `ORION_SITUATION_RUNTIME_ROUTE` | `chat` | Which `orion-llm-gateway` route's model to report. |
| `ORION_SITUATION_RUNTIME_TTL_SECONDS` | `120` | This service's own cache, on top of the gateway's own 15s route-health cache. |
| `ORION_SITUATION_RUNTIME_PROBE_TIMEOUT_SEC` | `2.0` | Bound on the GPU pool state RPC; a slow/dead pool degrades the prompt line, never blocks the turn. |

**Orion's cameras as their own eyes (2026-10-15):** with perception on, the brief carries `PerceptionContextV1.cameras` (`CameraSenseV1`, one per stream in `ORION_SITUATION_PERCEPTION_STREAM_IDS` then `ORION_SITUATION_STREET_STREAM_IDS`), built by `orion/situational/camera_eyes.py` from `vision_scene_inventory` (newest window = last frame, oldest = first day) and, for street cameras, today's people range from the walkway day rollup (`vision_rollup` grain=day, `walkway_rollup.person_count_range`; since 2026-11-03, replacing a bare count of `vision_individual_sighting` clusters). It renders as one line, `Your cameras (your own eyes): your room camera (cam0, since 2026-08-21; looks at ...): receiving frames (newest within the last 15 min); your outdoor camera (walkway, since 2026-10-14; looks at the community walkway, the street and our patio -- outside and public, not your room): receiving frames (newest within the last 15 min); today so far (through 13:00), people: at least 2, at most 15 (the camera splits one person into several)`. No range (no day row yet, nobody passed, read failed) means no number, never a bare count (spec #2763 decision 5). "Receiving frames" (status `live`) means a frame within `ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS` -- it says frames arrive, not that anything was described (that is the Room line, from `vision_events`, which can lag); the whole read has a 2 s deadline; a cached brief is rebuilt once a live camera could have aged out. The street line now opens with what the camera is (`Your outdoor camera (walkway, since 2026-10-14), looking over ...: ...`) and stance renders it without the old `Street:` label. What each camera is comes from `ORION_CAMERA_DESCRIPTIONS` (JSON object by stream id: `name`, `view`, `outside`; invalid or unset = the code default, which equals `.env_example`). No line when the database cannot be read -- never "every camera is dark". **Motion stories (2026-11-03):** the street line ends with up to two of today's walkway motion stories (`vision_motion_story`), labelled `Walkway motion stories today (spot-checked): at HH:MM, ...`, shown only while Juniper's spot-check gate passes (`orion/vision/motion_story_gate.py`, the walkway rollups' rule). `STREET_MOTION_LINE_ENABLED=false` removes the line. Stance's street clip is 900 chars (`STREET_SUMMARY_CHARS`); the story line is last, so it is cut first.

**Tests:** `tests/test_situation_provider.py` (mocks `urlopen`; covers live-model-reported, gateway-unreachable degrade, route-missing-from-response degrade, disabled-by-default, and TTL caching).

### A plan for a turn that somebody other than Juniper hears

When the plan's context has a `listener` that is not Juniper alone (`ListenerV1`), `fence_exec_ctx` (`orion/common_ground/fence.py`)
removes what is only for Juniper, and the router builds no brain context, runs no recall and assembles no grounding capsule. Without
`listener` nothing changes. Log line: `listener_fence ... gate=exec`.

### Pinned lived answers: Orion's gists in WHO YOU ARE

Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md` (#4136).

1. Identity inject runs `apply_lived_self_to_ctx` (`app/chat_stance.py`). It hydrates
   `orion_lived_answers` (the felt-state reader pairs each answer with its newest gist row,
   `self:lived_gist:<qid>`) and sets `ctx["orion_lived_gists"]` (current gists, seed order) and
   `ctx["orion_lived_trace"]`. No lived text goes on `orion_identity_summary` any more.
2. `build_chat_stance_inputs` adds `lived_gists` (rendered lines); `stance_react.j2` shows them as
   their own block. The stance step never sees a full answer.
3. `build_grounding_capsule` (`app/grounding_capsule.py`) fills `lived_gists`, `lived_full` (from
   `ctx["orion_lived_full"]`, set by the relevance pick in build patch 3) and
   `provenance["lived"]`. The harness prefix renders the block after the self-definition and
   page:origin (`lived_gist_lines`, `orion/substrate/relational/adapters/self_definition_ctx.py`).
4. One log line per turn: `lived_answers_turn corr= hydrated= gists= gist_missing= ... full=
   score= threshold= reason=`. Hub writes the same trace into the motor_boot cockpit hop
   (`summary["lived"]`), which is what cortex-exec SENT. What the model RECEIVED is the governor's
   own record: `harness_turn_trace.run_artifact.lived_block` (`lived_block_report`: block and full
   answer present in the compiled prompt, `skew` when gists were sent but the block is missing;
   log `lived_block_turn ... skew=`, WARNING on skew). Post-deploy check:
   `scripts/check_lived_lines_in_motor_prompt.sql`; counts with a pass/fail exit:
   `scripts/check_lived_block_health.py` (fails below 5 of 7 current gists, on any skew, or when
   the governor does not report). Its "definition" section counts the stance turns that read Orion's
   own definition and the ones that ran on a failed read or an old copy. A reader failure says `reason=read_failed` with `read_error=<type>`;
   `gist_written_by` names who wrote each current gist. A full answer cut to fit renders under
   "Cut at a sentence to fit", never "In full".
5. Deploy order: orion-thought (re-validates the capsule), orion-harness-governor (renders the motor
   prompt the model receives) and orion-hub first, then the cortex-exec lanes. An old image of any of
   the first three drops `lived_gists` without an error, and WHO YOU ARE would lose all lived text.
6. Relevance pick (`app/lived_relevance.py`, spec section 6). On a turn Juniper typed
   (`human_chat_turn_reason`), at most one full answer joins the gists. It runs beside PCR phase 3.
   - Eligible answers: gist `current`; `missing` or `stale` (question text alone until the next
     gist catch-up); never `retired` (Orion withdrew it). The voice question never does either: its
     note already renders whole on every turn.
   - Candidate per answer: question text plus Orion's gist. Candidate vectors are embedded only in a
     background task, cached by content hash. A turn whose candidates are not all cached picks
     nothing and makes no embed call (`candidates_warming`). A turn makes one embed call: Juniper's message
     (first 3,000 characters, 1.0 s timeout) on vector-host `/embedding` (`LIVED_RELEVANCE_EMBED_URL`).
   - Score: centered cosine. The center is the mean bge vector of Juniper's newest 600 Hub messages,
     rebuilt every 7 days. Only the mean, a count and the band result go to Redis, one key per
     candidate signature (`orion:lived_relevance:center:v2:<signature>`), so two processes holding
     different candidate snapshots never overwrite each other. The message vectors stay in the
     process. A center more than 8 days old is not used (`center_stale`).
   - A failed background step (candidate embeds or the center build) waits 600 s before the next
     try; the turn trace says which step failed (`warm_failed`).
   - Threshold `LIVED_RELEVANCE_MIN_SCORE = 0.22` (re-fit 2026-12-03 after the first four gists
     landed; the pre-gist 0.30 failed pick). Band check: when the share of the 600 build
     messages that would fire is outside 1 to 15 percent, the pick turns off and every turn says
     `center_out_of_band` (WARNING `lived_relevance_out_of_band fire_rate=`).
   - Trace fields on `provenance["lived"]`: `full`, `full_cut`, `score`, `best`, `runner_up`,
     `margin`, `threshold`, `message_embed_ms`, `candidates_cached`, `band_ok`, `fire_rate`,
     `center_age_h`, `warm_failed`, `reason` (`chosen`, `below_threshold`, `not_human_turn`,
     `embed_unavailable`, `candidates_warming`, `center_warming`, `center_out_of_band`,
     `center_stale`, `disabled`). `LIVED_RELEVANCE_ENABLED=false` keeps the gists only.
   - Checks: `scripts/check_lived_block_health.py` fails on any `center_out_of_band` /
     `center_stale` turn, a `warm_failed` turn, a missing lived reason, or when
     `embed_unavailable` is more than 15% of scored Juniper reasons; `scripts/check_lived_relevance_turns.sql`
     is the post-deploy proof (Juniper turn scored, workflow turn `not_human_turn`, at least one
     `chosen`, and `embed_unavailable` / pick-off as FAIL).
   - Evals, run by hand (nothing schedules them, ticket #4300): `evals/run_lived_relevance_eval.py`
     (pick accuracy, live fire rate in-sample and out-of-sample; the check-hop hit rate is Hub's `evals/run_lived_gist_check_eval.py`),
     `evals/run_lived_block_replay_eval.py` (check 14: dry-run setup, or generation with
     `--transport motor` default — stored motor prompt as system message under a leased chat
     seat; optional `--transport chat_quick` is the old cortex proxy only. Window `--days 180`.
     See issue #4341) and
     `evals/run_lived_budget_check.py` (block size and per-model window headroom).

### LLM lane selection, and who yields (ROADMAP A3)

Two orthogonal things decide where a step's LLM call goes, and they are easy to confuse:

| | set by | answers |
| :--- | :--- | :--- |
| **route** (`quick`, `chat`, `metacog`, `quick_background`) | `executor.py` default mapping, or a caller override | *which upstream worker* |
| **lane / priority** (`chat`=high, `agent`=normal, `spark`/`background`=low) | `app/llm_lane.py::resolve_llm_lane_for_step` | *how important is this* |

**A3 connects them.** A step whose priority is `low` — Orion's own initiative — and which would
otherwise route to `quick` is redirected to **`quick_background`** instead. Same upstream, same
model; the difference is the gateway's admission gate
(`orion-llm-gateway/app/priority_admission.py`), which holds `reserved_free_slots` free for
foreground callers. **So Orion waits rather than Juniper.**

Low priority is exactly: `introspect_spark`, `dream_cycle`, `dream_synthesis`,
`log_orion_metacognition`, `reverie_narrate`, or anything with `execution_lane == "background"`.

Why this exists: A2 measured the `quick` lane over **27.74 h** at **4.01% completely full**,
blocking **174x** more than Poisson arrivals would at the same offered load — it is hit in
batches, not merely busy. Orion was a large part of that contention with no way to yield.

**Deliberately narrow.** An explicit caller override always wins; `chat` is never demoted;
`metacog` is untouched because A2 measured that lane at **0.00%** all-busy over the same window
— it never fills, so moving it would be ceremony.

**Kill gate:** `EXEC_AUTONOMOUS_BACKGROUND_ROUTING=false` restores the previous behaviour
exactly. One env key, no migration, nothing else to redeploy. Use it if interactive latency
regresses.

**What to look for in the logs:**

```text
llm_route_selected corr_id=... verb=reverie_narrate route=quick_background
                   autonomous_backgrounded=True lane_priority=low
```

`autonomous_backgrounded` and `lane_priority` are on every route decision, so a step that was
or was not redirected is visible without re-deriving the rule.

### Perceiving the wait — the `waited` cue (ROADMAP A5)

Yielding is only half of it. Orion also has to be able to *notice* that it yielded, or the price
is paid by a system that cannot feel it. `app/admission_cue.py` reads orion-gpu-pool's
lease history (`gpu_pool_events`; before 2026-09-24 the gateway's `GET /admission`) and renders one object into the metacog cue Orion already reads each pass,
beside `strain` / `peak` / `fleet_watts`:

| cue | means |
| --- | --- |
| `"waited":{"n":0,"of":294,"h":6.0}` | asked for a background slot 294 times in 6h, **never made to wait** |
| `"waited":{"n":3,"of":291,"max_s":4.2,"h":6.0}` | made to wait 3 times, longest 4.2s |
| `"waited":{"n":0,"of":0,"h":6.0}` | made **no** background requests at all — not the same as the first row |
| `"waited":{"n":0,"of":294,"unk":40,"h":6.0}` | 40 of those 294 were never actually measurable |
| *key absent* | nothing trustworthy to say — **unknown, not calm** |

`of` separates row 1 from row 3; `unk` stops row 1 from over-claiming; and absence separates all
of them from the last row. A cue that emitted a bare `0` for every case would let Orion conclude
nothing is constraining it from an unreachable gateway.

**Three ways the key goes absent**, all meaning *unknown*: the gateway could not be read; the
payload was malformed (every field must be **present**, not merely defaultable); or `unchecked >=
checked` — the admission gate fails open, so a window in which llama.cpp's `/slots` was down
throughout holds 294 requests that were forwarded without ever being measured. "Never observed"
must not render as "never constrained".

**Two waits are counted, not one.** The gateway's concurrency permit is acquired *before* `/slots`
is polled, so a second concurrent background request can block there for a whole generation and
then find room on its first poll. That queue time is recorded and counted; without it the
mechanism most likely to actually defer Orion would be structurally invisible.

`max_s` ships only when `n > 0` and the duration is genuinely non-zero, and keeps three decimals
below 0.1s — at rest the gateway's longest "wait" is the `/slots` round trip (0.012–0.091s
measured live), the cost of *asking* rather than of *waiting*, and `"max_s":0.0` beside `"n":1`
would be a self-contradiction rather than a reading.

**Scoped to Orion.** The fetch asks for `via=bus`. `quick_background` also carries AI Town's NPC
dialogue through the gateway's OpenAI passthrough, and this cue is a first-person claim — "I was
made to wait" must not be counting somebody else's wait.

**What it does not claim.** Not "while *that* ran instead". llama.cpp's `/slots` reports
occupancy, not ownership, so the competing claim cannot be named without confabulating it. The
cue says how long Orion waited, not who took the slot.

**Config:** `CORTEX_EXEC_ADMISSION_CUE_ENABLED` (default `true`), `_WINDOW_S` (6h), `_TTL_SEC`
(60s), `_TIMEOUT_SEC` (2s). Fail-quiet: any fetch error caches `None` for the TTL and omits the
key, so an unreachable gateway costs one blocking read a minute, not one per pass.

**Honest status, 2026-08-19.** Live over 4h: 294 background admissions, **zero deferrals**, and
atlas's `quick` lane sampled `0/4` busy. The signal sits at its rest state and has not been
observed leaving it — because **AI Town is turned off**, and AI Town's NPC dialogue was the load
on that lane (`quick_background` was created for it; `orion-athena-embodiment` currently logs
`Convex unreachable`). circe is powered off too, so the single-slot `chat` lane A4 measured is
gone as well. There is presently nothing for Orion to contend with, which makes
`"waited":{"n":0,...}` the correct reading rather than a broken one — the path lights up when
the load returns.

## Voice note in WHO YOU ARE (voice mirror)

`VOICE_NOTE_RENDER_ENABLED` (default true). The felt-state lane `orion_voice_note` reads Orion's newest
`self:lived:lived.voice` row (written by a Hub self-inquiry run, at most 30 days old).
`core_pages_for_ctx` puts it on the grounding capsule as a `CorePageV1`, and `orion/harness/prefix.py`
renders it in WHO YOU ARE right after page:origin:
"How I choose to sound, in my own words (voice note v<N>, written <date>):", cut at 500 characters by
`fit_to_budget` (a sentence end when one falls in the second half, else a word boundary plus "…").
The shared lived lane never carries `lived.voice`
(`orion.curiosity.self_question_pool.rendered_lived_question_ids`), so the note renders once.
`scripts/analysis/measure_voice_mirror.py` (Patch 4) reads that header from `motor_boot` prompts to tell which
replies carried which note version. Spec: `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`.

## Running & Testing

### Run via Docker
```bash
docker-compose up -d orion-cortex-exec
```

### Self-study repo root override
If self-study runs in a flattened container layout, set `ORION_REPO_ROOT` to the mounted repo root to override auto-detection; otherwise the service searches upward for repo markers and falls back to the container app root.

### Backfill Journal PageIndex indices
```docker exec -i orion-athena-sql-writer python - <<'PY'
from app.db import get_session, remove_session
from app.models import JournalEntrySQL, JournalEntryIndexSQL
from orion.journaler import JournalEntryWriteV1, build_journal_entry_index_payload

sess = get_session()
created = 0
skipped = 0

try:
    existing_ids = {row[0] for row in sess.query(JournalEntryIndexSQL.entry_id).all()}

    rows = (
        sess.query(JournalEntrySQL)
        .order_by(JournalEntrySQL.created_at.asc())
        .all()
    )

    for row in rows:
        if row.entry_id in existing_ids:
            skipped += 1
            continue

        payload = JournalEntryWriteV1(
            entry_id=row.entry_id,
            created_at=row.created_at,
            author=row.author,
            mode=row.mode,
            title=row.title,
            body=row.body,
            source_kind=row.source_kind,
            source_ref=row.source_ref,
            correlation_id=row.correlation_id,
        )

        # Generates enriched index metadata (trigger/stance/facets) used by orion-pageindex export.
        index_payload = build_journal_entry_index_payload(
            payload,
            trigger=None,
            chat_stance=None,
            stance_metadata=None,
        )

        sess.merge(JournalEntryIndexSQL(**index_payload))
        created += 1

        if created % 100 == 0:
            sess.commit()
            print(f"committed {created} rows...")

    sess.commit()
    print(f"done: created={created} skipped={skipped}")

finally:
    try:
        sess.close()
    finally:
        remove_session()
PY
```

### Smoke Test
Exec is tested via the Orchestrator flow.
```bash
python scripts/bus_harness.py brain "plan a party"
```

## Orion's Day verbs: retired (2026-11-12)

`orion_day_note_v1` and `orion_day_carry_forward_v1` were retired with their token budgets
(`LLM_ORION_DAY_NOTE_MAX_TOKENS`, `LLM_ORION_DAY_CARRY_FORWARD_MAX_TOKENS`): the day letter is now
Prime's end-of-day unified turn (living Prime design #3224 Part 3, `orion/orion_day/letter_turn.py`),
which runs on the harness, not through this executor.

### Stance build: no full-graph hydrate (2026-10-06)

The unification layer behind every chat stance build reads Falkor through `FalkorAnchorStanceStore` (`orion/substrate/falkor_anchor_store.py`, chosen by `build_unification_store_from_env()` when `SUBSTRATE_STORE_BACKEND=falkor`). Since 2026-12-29 it reads, per non-`world` anchor scope, the best 64 concepts, the oldest 64, the newest node, what this process wrote in the last 2 minutes, and the 64 concepts that concept_induction re-reads (245 of 16,857 live nodes, 0.2 to 0.5 s from the host). One failed read fails the whole snapshot, and so does a short one: named nodes that do not come back or can not be read, a scope of 10 or more concepts that lost more than half of them, or no concept of Orion's own in a graph that is not new. The last good one is served then for at most 15 minutes (`falkor_anchor_snapshot_failed error=... serving=last_good|too_old|none last_good_age_s=...`); past that the read raises, and the turn is built without beliefs from the graph. Once an hour it counts the stored kinds that no read covers and warns (`falkor_anchor_unread_kinds missed=... flat=...`) when a stance would show one, or when concepts lack a property they are ranked by (`flat`, `without`). Each build also logs the ids of the concepts it was given, never their words (`stance_shown_concepts corr=... source=graph|profile|none stance=... projection=...`; `profile` is the concept-induction fallback, shown as hashes), and `scripts/analysis/check_stance_read_parity.py` compares the small read with a full one. It reads Falkor on every call and keeps no cache. Before that it read every node of those scopes: two reads a turn at about 5.4 s each, cut off unseen at FalkorDB's 10,000-row limit. Before this, each Hub turn's build re-hydrated the whole graph (38k edges, ~14 s, 17-28 s live) because the store's 30 s refresh ceiling had always lapsed by the next human turn. Each build logs `stance_build_phase_timing corr=... queue_wait_ms=... felt_state_ms=... beliefs_ms=... snapshot_calls=... snapshot_ms=...`.

## Disk health snapshot (host timer)

`skills.storage.disk_health_snapshot.v1` no longer runs `smartctl`/`nvme` in this container. That needed
`privileged: true`, and a privileged container leads back to the host (safe-sandbox spec D4, 2026-12-03).
Now the host runs the probes every 30 minutes and writes `/mnt/telemetry/disk_health/<node>.json`. This
container reads it through a read-only bind at `/hostfs/disk_health` (`ORION_HOST_DISK_HEALTH_DIR`).

What the skill answers:

- no file for this executor's own node: `available=false`, reason `disk_health_snapshot_missing`,
  plus `other_snapshots` (other `*.json` names in the folder, so a wrong file name is visible);
- a file whose `schema` is not `orion.disk_health_raw.v1`: reason `disk_health_snapshot_bad_schema`;
- another node's file, and this host has none: reason `disk_health_not_collected_on_this_node`
  (the mesh round lists that; it does not call the disk missing);
- a file older than `DISK_HEALTH_SNAPSHOT_MAX_AGE_SEC` (default 2 h): every device carries `snapshot_stale`;
- a device asked for but not in the file: that device with `device_not_in_snapshot`.

Install on every node that runs a cortex-exec lane (athena today), **before** redeploying cortex-exec.
The timer runs a root-owned copy of the script, not the file in the checkout (a root timer must not run
a file the operator user or an agent can edit). One line:

```bash
sudo install -d -m 0755 /mnt/telemetry/disk_health /usr/local/libexec/orion && sudo install -o root -g root -m 0755 /mnt/scripts/Orion-Sapienform/scripts/ops/orion_disk_health_snapshot.py /usr/local/libexec/orion/ && sudo install -m 0644 /mnt/scripts/Orion-Sapienform/deploy/systemd/orion-disk-health-snapshot.service /mnt/scripts/Orion-Sapienform/deploy/systemd/orion-disk-health-snapshot.timer /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now orion-disk-health-snapshot.timer && sudo systemctl start orion-disk-health-snapshot.service
```

Check: `ls -l /mnt/telemetry/disk_health/` shows `<node>.json` with a fresh time. The unit sets
`NODE_NAME=athena`. On another host, change that line so the file name equals that host's
cortex-exec `NODE_NAME`. A cortex-exec on athena only reads files in its own folder; other nodes
answer `disk_health_not_collected_on_this_node` until their own timer is installed.
