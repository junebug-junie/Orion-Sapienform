# 🌀 Orion Hub — Titanium Edition

**Version:** 0.4.x  
**Stack:** Python · FastAPI · WebSocket · Tailwind · Orion Bus (Async/Redis)

Grafana links for a chat turn use `HUB_OTEL_GRAFANA_BASE_URL`. Athena is headless, so that value is the Tailscale address `http://100.92.216.81:3001`, not `127.0.0.1`. After Hub's five-minute cognition-trace cache drops a turn, Hub reads the stored Tempo id and turn time from `orion_scope.cognition_trace_otel`, and Grafana's Explore window follows that turn time. That view has to be live before Hub can open Grafana for a finished turn. See `services/orion-hub/.env_example` and `scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql`.

---

## Graph Workbench (Gephi Lite)

Open **Graphs** in Hub's navigation. It stays inside Hub and immediately loads a
100-node Memory Crystallizations overview—there is no setup screen and no
second open button. The descriptive **Graph** dropdown switches among memories,
worldview, and substrate. **Focus** is automatically populated with named items;
typing only filters that dropdown. Relationship hops and larger slices remain
collapsed under **Advanced slice size**. **Data** exposes arbitrary node/edge
attributes; **Layout**, **Filters**, and **Metrics** are Gephi's own controls.
Save a Gephi workspace to preserve the snapshot, appearance, and filters.
Browser-side edits affect that workspace only; there is no write-back to Orion.

`/graph-workbench` remains the embedded page URL for direct diagnostics, but
normal navigation lazy-loads it in Hub's `#graph-workbench` panel instead of
leaving the Hub window.

The pinned official `ouestware/gephi-lite` image supplies static assets in a
multi-stage Hub build. FastAPI serves them at `/gephi-lite/` on the same origin;
no second service, port, proxy, or frontend build is required. Local Python
runs need those assets copied to `services/orion-hub/gephi-lite/` or should use
the isolated eval server's `--assets` option. The latter avoids untracked
compiled assets in the checkout. A missing distribution returns 503.

### Access boundary

Graph Workbench uses Hub's existing access boundary and does not add a second
login. Anyone who can reach Hub can reach the workbench, exports, search, source
catalog, and Gephi assets, so expose Hub only on the trusted local/Tailscale
network (or place the whole Hub behind an authenticating HTTPS proxy). Export
responses are `no-store`.
Gephi cannot send graph data to an external host under the served content
security policy. External Google font imports are removed in the CSS response,
using local fallback fonts.
The upstream bundle requires `unsafe-eval` for its graph libraries; that
allowance is confined to Gephi's pages. The outer workbench has a stricter policy.
Do not add a public GitHub integration or loosen `connect-src` to share memory.
Saved downloads/workspaces remain private operator artifacts.

### Read-only HTTP contract

- `GET /api/graph-workbench/sources`: the allowlisted sources and node ceiling.
- `GET /api/graph-workbench/search/{source}?q=...`: at most 20 node choices.
- `GET /api/graph-workbench/export/{source}.gexf?seed=&depth=1&limit=300&lineage=true`:
  GEXF 1.2, with `X-Graph-Nodes`, `X-Graph-Edges`, and `X-Graph-Truncated` headers.
  Source, seed, counts, timestamp, and truncation also appear in GEXF metadata.

| Source | Default selection | Starting node |
| --- | --- | --- |
| `worldview` | Up to `limit` nodes in `orion_worldview` | Falkor internal node ID returned by search |
| `substrate` | Most activated Concept and its neighborhood in `FALKORDB_SUBSTRATE_GRAPH` | Falkor internal node ID returned by search |
| `crystallizations` | Latest 50 active canonical Postgres records, then lineage within the cap | UUID or `crys_<hex32>` returned by search |

Depth is 1–3; total nodes 1–1000; total edges at most 4000. Sources and projection
references count toward the same node ceiling. Unknown sources/invalid limits
return 422, missing nodes 404, and unavailable backends 503. Every Redis query
uses `GRAPH.RO_QUERY` explicitly with a 2-second server timeout (no writable
fallback). PostgreSQL reads use read-only transactions and 3-second statement
timeouts; a crystal export uses a repeatable-read snapshot. Credentials in
`FALKORDB_URI` are preserved. `RECALL_PG_DSN` and the existing Hub memory pool
provide canonical memory. No schema migrations or bus events are added.

All node/edge properties are exported generically; maps/lists are JSON strings,
numeric and boolean properties retain their types, and XML text is escaped.
Directed endpoints, self-loops, and parallel edge IDs are preserved. Source
references share a node by `(source_kind, source_id)`; each crystal's excerpt,
note, and strength remain on its own provenance edge. Projection references
come from the canonical `projection_refs` JSONB that `projector.py` actually
writes, and do **not** claim that the external projection is currently healthy.
Intimate/unknown-sensitivity crystallizations are excluded both from search and
neighborhood expansion; public/private records remain operator-visible.

The download and embedded Gephi frame independently read the same reloadable
endpoint, so their counts may differ if the live graph changes between reads.
Metrics calculated in Gephi describe its loaded slice, not the whole source
graph. Existing native Falkor traversal/centrality endpoints remain in Concept
Atlas; this patch does not add a second analytics engine.

### Verification and rollout

```bash
python -m pytest services/orion-hub/tests/test_graph_workbench.py -q
node --check services/orion-hub/static/js/graph-workbench.js
node --check services/orion-hub/static/js/app.js
scripts/safe_docker_build.sh orion-hub build hub-app
```

The browser eval uses real backing stores through an isolated read-only server;
it never starts Hub's normal workers or runs database bootstrap:

```bash
python services/orion-hub/evals/graph_workbench_server.py \
  --env-file /path/to/hub.env --assets /path/to/extracted/gephi-lite --port 18089
node services/orion-hub/evals/graph_workbench_browser.cjs \
  http://127.0.0.1:18089 /path/to/private-evidence-directory
```

Puppeteer is already a Hub dependency; `PUPPETEER_MODULE` can point at a complete installation when the
worktree's historical tracked `node_modules` is incomplete. Screenshots and
UI text contain private graph content and must remain outside git.

After deployment approval, restart from the reviewed worktree with its template
and static mounts pointed there (or merge first and use a fresh deployment
worktree):

```bash
ORION_HOST_REPO_ROOT="$PWD" scripts/safe_docker_build.sh orion-hub up -d --no-deps hub-app
```

To disable access, remove the navigation/router in a rollback or restrict Hub at
its network boundary; Graph Workbench has no independent login or enable flag.
Graph data is untouched. Existing atlases remain available until replacement
parity is verified. Gephi Lite is GPLv3; upstream source and license:
https://github.com/gephi/gephi-lite. The Dockerfile pins the tested image digest;
repeat the browser eval before changing it.

## 📖 Overview

**Orion Hub** is the browser gateway into the mesh.

It is a **"Dumb" UI** that:

- Captures **voice** and **text** from the browser (PCM → WAV over WebSocket; see **Voice debugging** below)
- Maintains lightweight UI state (history, mode, visualizers)
- Publishes strictly typed **Titanium Contracts** onto the **Orion Bus**
- Waits for answers from downstream workers:
  - **Cortex Gateway** (for all chat/cognition)
  - **TTS Service** (for speech synthesis)

From Hub’s perspective:

> “I don’t know about LLMs, Agents, or RAG. I just send a `CortexChatRequest` to the Gateway.”

Hub also publishes a bus-native `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s), independent of its main chat/cognition bus connection.

---

## 🏗️ Architecture

Hub communicates exclusively via the **Orion Bus** using `BaseEnvelope` and strict Pydantic schemas.

### 0. Home page layout (`static/js/hub-home.js`, `static/css/hub-home.css`)

The home tab shows things in this order:

1. **Top bar.** Three buttons with counts: attention, notifications, schedules. Each opens a pop-up that holds the full old panel.
2. **World Pulse ticker.** One line of headlines, with the day the digest was made, and its age once it is over a day and a half old. "Read all" opens a reader with one card per story and a filter per section.
3. **Inner Sky beside the chat.** In the chat card, action-only buttons sit in the three-dot menu, and Recall, No-write, TTS and Social room fold into one "Turn settings" line. A dot on the three-dot menu means a turn is running and its Cockpit button is inside.
4. **Tiles over one row of cards:** Orion's questions, chores, people, who was it (the sitting), memory pages, scratch wiki, projects, work in play, wants, what Orion is shown, what came back and tests on Orion's mind (each only while its switch is on), pursuits. "Open larger" gives the row the whole screen.
5. **Orion's Vision,** with walkway stories and walkway history as two tabs of one card.

`hub-home.js` fetches nothing. World Pulse comes from `app.js` (event `orion:world-pulse`), which looks for a newer run every 30 minutes while the page is in view and the reader is closed. Every count is read from what the older modules (`app.js`, `vision-asks.js`, `chores.js`, `people.js`, `memory-pages.js`, `projects.js`, `arcs.js`, `wants.js`, `pursuits.js`) wrote into the page, so those modules still own their lists. A count it cannot read shows as `–`, never as `0`.

Keep element ids when you move things: the older modules find their elements by id. `tests/test_hub_home_layout.py` fails on an id used twice. `tests/test_hub_home_browser_smoke.py` drives the page in a real browser.

### 1. Chat & Cognition

*   **Intake**: `orion-cortex-gateway:request`
*   **Schema**: `CortexChatRequest` (from `orion.schemas.cortex.contracts`)
*   **Flow**: Hub -> Bus -> Cortex Gateway -> Orchestrator/Agents -> Cortex Gateway -> Hub

Hub supports three modes via the `mode` field in the request:
1.  **Brain**: Direct chat (formerly "chat_general").
2.  **Agent**: Goal-oriented reasoning with packs.
3.  **Council**: Multi-agent deliberation.

#### Kids story lane (verb override)

In the main chat UI, use the **Story** mode button (bounded fast lane, `chat_kids_story`) next to **Quick**, or send a single explicit verb: `verbs: ["chat_kids_story"]` with normal `messages` / recall options.
Verb must be active on the hub node (`orion/cognition/verbs/active.yaml`). Default recall profile is
`chat.story.kids.v1` (vector-off; SQL + timeline + optional cards) unless the client sets `profile_explicit`.

#### Repair pressure — pre-turn appraisal (v2)

When `ENABLE_PRE_TURN_APPRAISAL=true`, Hub appraises repair pressure **before** the cortex chat call using logprob probes on cortex-exec (not the legacy post-turn `phrase_match` substrate effect pipeline).

**Flow**

1. HTTP (`handle_chat_request`) or WebSocket chat handler calls `run_pre_turn_appraisal_wiring()`.
2. Hub builds a paired turn window (`build_turn_window`) and RPCs cortex-exec via `PreTurnAppraisalClient`.
3. Bus request: `orion:cortex:pre_turn_appraisal:request` → reply `orion:cortex:pre_turn_appraisal:result:{correlation_id}`.
4. Hub applies `TurnAppraisalBundleV1`: attaches `repair_pressure_contract` metadata when mode changes and returns `substrate_effect_summary` for the UI chip.
5. When v2 is enabled, `run_substrate_effect_pipeline()` is **skipped** (legacy phrase_match does not run).

**Operator gate (single flag on Hub)**

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_PRE_TURN_APPRAISAL` | `true` | Master enable for pre-turn appraisal v2. |
| `PRE_TURN_APPRAISAL_PARADIGMS` | `repair_pressure` | Comma-separated paradigm names (resolved on cortex-exec via `PARADIGM_REGISTRY`). |
| `PRE_TURN_APPRAISAL_TIMEOUT_MS` | `180000` | RPC timeout (ms), capped at 180000 by `PreTurnAppraisalOptionsV1`. Reused as-is at every nested layer (Hub's own RPC wait, cortex-exec's paradigm `wait_for`, the paradigm's own LLM-gateway probe call) with no slack between them, so it has to cover the slowest of those, not just the outer one. Raised from 60000 (2026-09-10) after live-confirmed timeouts on a starved small-model lane (`REPAIR_PRESSURE_PROBE_ROUTE=quick`, 8B model, 4 slots). |
| `CHANNEL_PRE_TURN_APPRAISAL_REQUEST` | `orion:cortex:pre_turn_appraisal:request` | Bus request channel. |
| `CHANNEL_PRE_TURN_APPRAISAL_RESULT_PREFIX` | `orion:cortex:pre_turn_appraisal:result` | Reply channel prefix (`:{correlation_id}` appended). |

Cortex-exec always listens on the pre-turn channels; there is no separate cortex-exec enable flag.

**Speech contract overlay (separate flag, default on)**

`ENABLE_REPAIR_PRESSURE_SPEECH_WIRING=true` (Hub + cortex-exec) merges `repair_pressure_contract` metadata into the TURN CONTRACT on the same turn. Pre-turn v2 can attach that metadata; speech wiring controls whether cortex-exec compiles it into `chat_general.j2`.

**Enable**

```bash
# After syncing from .env_example (repo root):
python scripts/sync_local_env_from_example.py orion-hub orion-cortex-exec

# services/orion-hub/.env
ENABLE_PRE_TURN_APPRAISAL=true
PRE_TURN_APPRAISAL_PARADIGMS=repair_pressure
PRE_TURN_APPRAISAL_TIMEOUT_MS=180000
```

Restart Hub and cortex-exec after changing env.

**Rollback**

Set `ENABLE_PRE_TURN_APPRAISAL=false` on Hub. Legacy phrase_match substrate effect pipeline resumes on the next chat turn.

**Tests**

```bash
cd services/orion-hub
pytest tests/test_pre_turn_appraisal_wiring.py tests/test_handle_chat_request_substrate_effect.py -q
```

**Code**

- `scripts/pre_turn_appraisal_client.py` — bus RPC client
- `scripts/pre_turn_appraisal_wiring.py` — turn window + bundle apply
- `scripts/api_routes.py`, `scripts/websocket_handler.py` — chat integration
- `scripts/substrate_effect_pipeline.py` — legacy skip when v2 enabled

#### Unified-turn chat grammar trace (stance disposition)

`orion/hub/turn_orchestrator.py::execute_unified_turn` (the pipeline `run_unified_turn` routes into when `client_mode == "orion" and ORION_UNIFIED_TURN_ENABLED=true`) publishes the same `hub.chat:` `GrammarEventV1` trace the classic `websocket_handler.py` chat path already produces (session context, utterance word count, repair signal) -- extended with the Thought stance decision (`proceed`/`defer`/`refuse`, `disposition_reasons`, `boundary_register`), a fact unified turn has that the classic path never did. Both paths feed the same `chat_grammar_consumer` reducer on substrate-runtime; whichever pipeline actually produced a given turn, its facts land in the same `active_chat_session` projection.

Gated by the existing `PUBLISH_HUB_CHAT_GRAMMAR` flag (default `true`) -- no new env key. Fires once per turn, right after the stance decision resolves, whether or not the turn goes on to the harness governor. Fail-open: a publish failure is logged and swallowed, never raised into the chat response.

**Note:** as of the turn-incompletion liveness marker below, `PUBLISH_HUB_CHAT_GRAMMAR` also gates that unrelated operational signal (no user content, just `correlation_id` + timeout status) -- flipping this flag off for chat-privacy reasons also silences turn-incompletion telemetry, and there is currently no way to control them independently. Flagged in code review as a real (non-blocking) coupling, not yet split into a separate flag.

The stance fields land in `active_chat_session` and go no further today -- `compute_chat_pressure_hints` doesn't read them, so they never reach `SelfStateV1` or phi. Registered `REHEARSAL` in `orion/self_state/inner_state_registry.py` (`chat_stance_disposition`) rather than left implicit; see `docs/superpowers/specs/2026-07-13-stance-disposition-inner-state-path.md` for why the obvious composition route (into `SelfStateV1.social_pressure`) was rejected and what the real paths forward look like.

**Code**

- `orion/hub/turn_orchestrator.py::_publish_unified_turn_chat_grammar` — call site, builds the stance-aware event set
- `scripts/grammar_emit.py::build_chat_turn_grammar_events` — pure builder, `stance_disposition`/`stance_disposition_reasons`/`stance_boundary_register` params
- `orion/substrate/chat_loop/grammar_extract.py::extract_chat_turn_state` — reducer-side parsing into `ChatTurnStateV1.stance_disposition` etc.

#### Turn-incompletion liveness marker

`orion/hub/turn_orchestrator.py::execute_unified_turn`'s `run is None` branch fires when
`HarnessGovernorClient.run()` doesn't return a decoded `HarnessRunV1` -- most commonly a true
harness-governor RPC timeout, but this branch also covers a codec decode failure on an
otherwise-received reply (rare; in that sub-case the governor's own reply did arrive and may
already have flushed real lifecycle grammar on its own trace lane, so treat the marker as "Hub
gave up / couldn't use the reply," not strictly "nothing happened on the governor side"). This
is otherwise the one unified-turn failure mode where no governor-side grammar event exists at
all -- `HarnessGrammarCollector` only flushes its buffered lifecycle atoms once, at the end of a
run, and a true timeout never reaches that point.

Publishes a single `GrammarEventV1` (`semantic_role="exec_turn_timeout"`) under its own trace
lane (`cortex_exec_trace_id(NODE_NAME, correlation_id, lane="hub_turn_timeout")`) rather than the
governor's `harness_motor` lane -- Hub can't reliably know which physical node the governor's own
`HarnessGrammarCollector` would have used when its RPC never returned. `correlation_id` is set
explicitly on the event rather than left to trace-id parsing, avoiding the lane-suffix-pollution
bug class already fixed once for the harness/cortex-exec producers. Required widening
`EXECUTION_SOURCE_SERVICES` (`orion/substrate/execution_loop/constants.py`) to include
`orion-hub`. Consumed by `orion-field-digester`'s `turn_incompletion` channel -- see that
service's README glossary. Same `PUBLISH_HUB_CHAT_GRAMMAR` gating and fail-open shape as the
chat-narrative trace above (see the Note in that section).

**Code**

- `orion/hub/turn_orchestrator.py::_publish_turn_timeout_grammar` — call site
- `scripts/grammar_emit.py::build_turn_timeout_grammar_events` — pure builder
- `orion/substrate/execution_loop/grammar_extract.py` — reducer-side `exec_turn_timeout` role parsing into `ExecutionRunStateV1.turn_timed_out`

### 2. Text-to-Speech (TTS)

*   **Intake**: `orion:tts:intake`
*   **Schema**: `TTSRequestPayload` (from `orion.schemas.tts`)
*   **Flow**: Hub -> Bus -> TTS Service -> Hub (returns audio blob)

### 4. In-app Notifications (Hub UI)

*   **Channel**: `orion:notify:in_app`
*   **Schema**: `HubNotificationEvent` (from `orion.schemas.notify`)
*   **Flow**: orion-notify -> Bus -> Hub (WebSocket broadcast)
*   **WebSocket payload**: `{ "kind": "notification", "notification": { ... } }`
*   **HTTP history**: `GET /api/notifications?limit=50` — returns a **snapshot of the Hub process in-memory deque** (`NotificationCache`) of recent bus-fed events, not a full historical inbox; a full page refresh reloads that cache. The UI shows both upstream `created_at` (when the producer ran) and Hub `received_at` (when the event was ingested) where present.
*   **First-load batching**: On initial hydrate, if the notification count meets or exceeds the threshold, the Hub shows one summary toast instead of per-row toasts. Override the threshold by setting `data-notification-batch-threshold` on `#hubNotificationsPanel` in `templates/index.html` (default `5`).

#### Chat Attention

`event_kind="orion.chat.attention"` renders as a special toast/card with:

- **Open chat** (focuses the chat input)
- **Dismiss** (`ack_type="dismissed"`)
- **Snooze 30m** (`ack_type="snooze"`)

The hub proxies acknowledgements to `orion-notify`:

- `POST /api/attention/{attention_id}/ack`
- `GET /api/attention?status=pending`

#### Chat Messages

`event_kind="orion.chat.message"` renders as a message card + toast with:

- **Open chat** (focuses chat input + switches session_id)
- **Dismiss** (`receipt_type="dismissed"`)

Hub proxies receipts to `orion-notify`:

- `POST /api/chat/message/{message_id}/receipt`
- `GET /api/chat/messages?status=unread|seen|open&tag=<tag>&limit=<n>`, newest first. `before` + `before_id` (the last row's
  `created_at` and `message_id`) give the next older page. The tray loads 100 at a time and says `100+` while more remain.

Presence endpoint (for notify presence checks):

- `GET /api/presence` → `{ "active": true|false, "last_seen": ... }`

#### Notification Settings UI

Hub exposes a Notification Settings panel (gear icon) that loads and updates:

- Recipient profile (quiet hours, timezone)
- Event/severity preferences (channels, escalation delay)

Preference rows are provided for:

- `orion.chat.attention`
- `orion.chat.message`
- severity `error`, `warning`, `info`

The panel calls:

- `GET /api/notify/recipients/{recipient_group}`
- `PUT /api/notify/recipients/{recipient_group}`
- `GET /api/notify/recipients/{recipient_group}/preferences`
- `PUT /api/notify/recipients/{recipient_group}/preferences`

### 3.9 Body move from a chat turn (`scripts/body_move_routes.py`, issue #4932)

`POST /api/body/move` takes `{turn_id, motion, effort, duration_ms, why}`. Orion's `dig body move` command calls it from inside a chat turn. The Hub looks `turn_id` up in its own list of running turns (`orion/hub/live_turns.py`, written only by `execute_unified_turn`). It sends the Cortex verb `skills.body.traverse.v1` only when the turn is running now and is `browser_turn_outside_docker`: origin juniper, a browser `surface_context` that is not the retro game panel, and a caller outside Docker's address pools at the chat ingress. That flag is not proof she typed it (a host process can post `/api/chat` too). One move at a time per turn; at most 3 sent per turn. The route itself answers only callers on a Docker network (Orion's turn runs in the harness governor). Every other case answers `refused` with a reason, sends nothing, and logs `body_move_refused` with the turn's origin. This is a guard against moves nobody asked for, not a security boundary (Orion's turns run as root in one container; issue #4359). The Pi's lease and admission are the barrier. Log lines `body_move_ask` and `body_move_done` join the turn id to the move's own id (`move_corr`); no log line carries why. `utterance_origin=juniper` on the Cortex request is the verb's chat gate, not authorship: the Pi stores `source=orion`, `who=orion`. A stop click or a dropped websocket marks the turn stopped before the governor is told to kill the Bash, so a later post is refused (`why_code` stopped). Every refusal carries its `why_code` in the answer body, so Orion's ask file can tell them apart. A move that already passed the check is not recalled. `POST /api/chat` (the fallback when the websocket is down) is not on that stop path: the entry stays until the turn function returns. Spec: `docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md`.

### 4.0 Consults — Orion asks Claude before Juniper (`scripts/consult_loop.py`)

Plumbing questions (why something works the way it does, something that looks wrong, a fix Orion
wants) go to Claude first. They talk for up to 6 turns in Hub chat. Only a proposal or a disagreement
reaches Juniper, as one brief. Design: `docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`.

- **Sources.** A curiosity run the door policy kept from Juniper (`not_for_juniper`), a faculty the
  self-monitor holds `broken`, and the stuck-belief trigger (`orion/autonomy/ask_claude_trigger.py`).
  One source starts at most one consult, ever (`orion_consult.source_ref` is unique).
- **Orion's turns** are admitted durable runs (`consult.orion_turn`, run id `consult-<id>-t<n>`,
  `orion/schemas/consult_turn_run.py`). The GPU pool queues each one, durable-runs retries a failed
  attempt (`HUB_CONSULT_ORION_TIMEOUT_SEC` per attempt), and Hub runs it as a real harness turn on
  the session `consult-<id>`: none of Juniper's chats are in it, Orion can run digs, and lookup is
  not required. The loop reads the result back with `GET /runs/{run_id}` (`HUB_CONSULT_DURABLE_URL`).
  Moved off the in-process outreach compose on 2026-11-12: the first live consult died on Orion's
  second turn when the shared lane was busy. Each attempt gets 3600 s (Orion digs ~54 min after
  Hub's finalize reserve). A turn the FCC motor cuts short is retried; the retry is a fresh session
  (the motor ends its own stops as finished), so the cut attempt's findings ride in its prompt and
  it is told to continue from them. The last attempt keeps the honest cut-short text. Each turn is a tier-2
  want in Orion's body economy (`durable.consult_orion_turn`, act `ask`, 30-minute window): its
  bid binds, so a busy, expensive agent lane can hold a turn for up to half an hour.
- **In Hub chat**, live turns of one consult fold into a single line (who spoke last, how many
  turns, the first sentence). That line stays pinned to the top of the thread. A click on it, or a
  click in the open text, folds the chain at once. A drag selects text and does not fold it. Each new turn
  moves the line to the bottom of the thread, and replaces that consult's page-load summary line. Anything
  that lands in chat scrolls the thread only if she was within 40 px of its bottom (`static/js/chat-scroll.js`);
  scrolled up, her place holds, and a consult, summary or session thread she has on screen is not moved or removed.
  Her own message always goes to the bottom. A brief waiting for her answer starts open. A click in its words, or in its loaded
  conversation, folds that text to its line; the answer buttons stay. Session threads fold the same way. On page load, every brief
  still waiting comes back in full, and every other consult touched in the last 48 h is one
  collapsed line with its status (failures say why); a click opens the status and the turns. That line pins
  and folds the same way: a click on it, or in its open text, folds it.
  None of it enters Orion's context.
- **Live harness steps.** While a turn runs, Hub streams each motor step into a card (`static/js/agent-claude-trace.js`). The card keeps a one-line summary. A click opens that step's full command, path, prompt, or result. An `Agent` or `Task` call keeps its child steps nested under it, including the subagent prompt, heartbeats (`parent_tool_use_id`), and `task_*` frames (`tool_use_id`). After the turn, the same card opens from the message's Harness button. A row's `#N` is the motor's `step_index`, as stored in `orion_turn_step`. Numbers that never arrived are named in the card. One opened step shows at most 100,000 characters.
- **Claude's turns** go to `orion-room-companion` on the room channels (room id `consult:<id>`).
  Claude reads a read-only `git archive` export of the deployed code (Read/Grep/Glob, no `.git`;
  `scripts/export_consult_source.py`, refreshed by the post-pull rebuild) and is the skeptic.
- **Budget.** Before each Claude turn, the loop reads the Claude usage meter
  (`orion:substrate:claude_limit`). It needs a fresh weekly reading that says `clear` and a session
  reading that is not `limited`. Otherwise it waits (`budget:<reason>`) and fails closed. The meter
  knows only "a limit was hit" or "clear". It has no percentage. The readings are pub/sub only and the
  weekly one is published every 15 minutes, so after a Hub restart consults wait up to 15 minutes
  (`weekly_meter_missing`). The meter reads the athena host's Claude Code transcripts. Consult usage
  in the companion does not move it.
- **What Claude sees.** Hub sends the question, its source and Orion's words, nothing else. Orion's
  turns run on a consult-only session, so no chat continuity is in them. Recall searches the consult
  question. The unified turn has no switch to turn recall off, and Orion's tools can read Orion's
  history, so whether Orion quotes a chat is Orion's choice. The prompt asks them not to.
- **Reliability.** Each Claude send has its own correlation id. A reply that does not match is
  ignored. A lost reply (Hub down while Claude worked) is re-sent once after
  `HUB_CONSULT_CLAUDE_TIMEOUT_SEC`. A budget wait keeps the exact pending prompt.
- **Endings.** `answered`: nothing goes to Juniper. `agreed_proposal` / `disagree`: the brief goes to
  Hub chat (tagging her, with Yes / No / No-because / Needs-discussion buttons, `static/js/consult.js`) and to her
  email (orion-notify). A brief missing any part (`orion/schemas/consult.py`) is never sent. Claude
  gets one chance to resend it complete.
- **Her answer files a ticket** (`scripts/consult_tickets.py`, words in `orion/consult/ticket.py`). A yes
  opens one GitHub issue (`follow-up`) when the brief's `work_if_yes` says there is work. "Needs
  discussion" opens one labeled `design` and `needs-juniper`, with her optional note, and leaves the brief
  open. A later yes updates that same issue; a later no closes it. A plain no files nothing. Nothing is
  built from here. The repo is public, so the issue leaves out the proofs, both positions and her reason
  for a no, and the personal-terms list and the mesh-edge guard run on the rest; if either cannot load,
  nothing is posted. Her answer is saved first, and her click does not wait for GitHub: the card asks for
  the result. A failed filing shows why in Hub chat, retries every 10 minutes (12 tries for each answer,
  also while consults are off), and has a button (`POST /api/consults/{id}/ticket`).
  A token that may not file is named as that and not retried. Log line: `consult_ticket`.
  It uses `ORION_GITHUB_TOKEN` and `HUB_SESSION_ROUNDUP_GITHUB_REPO`, like the round-up.
  `GET /api/debug/consult/ticket-preview` runs the live privacy checks over every brief on record, as if each got
  a yes and a "Needs discussion", and gives counts only (text left out, refused, generic titles). Nothing is posted.
- **Volume.** One consult at a time. At most `HUB_CONSULT_WEEKLY_BRIEF_CAP` (3) briefs in any 7 days.
  A source that is not started within `HUB_CONSULT_SOURCE_MAX_AGE_HOURS` (72) expires.
- **Learning.** Juniper's answer and an `answered` ending are offered to Orion's next curiosity run
  (`take_outcomes`), with the beliefs the consult's source names (`orion/consult/beliefs.py`). Orion
  writes one `:Finding` with a fixed id (`consult:<id>:answer` or `consult:<id>:decision`) joined to
  a `:Prior`. At turn end Hub reads the graph (read only) and stamps the consult row
  (`belief_finding_id`, `belief_prior_ids`). Not recorded when the run ends: offered to a later run,
  3 times at most; a claim no run settled is taken again after 12 h. Juniper's answer counts only
  when joined with `ABOUT` and does not move confidence; it is not proof the claim is true. Hub never writes `:Prior` nodes. Hub chat shows whether each outcome was recorded.
- **With-you pin.** One red card between the chat thread and the composer (`#withYouPin`, `static/js/with-you.js`). Hub writes `orion_with_you` and `orion_with_you_event`. Reply is not Yes. Consults stay amber. Switch: `ORION_WITH_YOU_ENABLED` (on).
- **Storage.** `orion_consult`, `orion_consult_turn` (`services/orion-sql-db/manual_migration_orion_consult_v1.sql`,
  belief columns in `manual_migration_orion_consult_belief_v1.sql`, ticket columns in
  `manual_migration_orion_consult_ticket_v1.sql`).
  Turns are NOT written to `chat_history_log`. Only the brief is, as unsolicited (out of turn recall).
- **API.** `GET /api/consults` (briefs awaiting an answer), `GET /api/consults/{id}` (with turns),
  `POST /api/consults/{id}/decision`, `GET /api/debug/consult` (last tick + meter).
- **Env.** `HUB_CONSULT_ENABLED` (on; needs `HUB_ROOM_CLAUDE_ENABLED=true`), `HUB_CONSULT_TICK_SEC`,
  `HUB_CONSULT_MAX_TURNS`, `HUB_CONSULT_WEEKLY_BRIEF_CAP`, `HUB_CONSULT_CLAUDE_TIMEOUT_SEC`,
  `HUB_CONSULT_SOURCE_MAX_AGE_HOURS`, `HUB_CONSULT_NOTIFY_TIMEOUT_SEC`, `HUB_CONSULT_ORION_TIMEOUT_SEC`
  (Orion's turn, per attempt; Orion runs digs), `CHANNEL_CLAUDE_LIMIT`.
- **Checks.** `tests/test_consult_loop.py` (lifecycle), `tests/test_consult_js.py` (buttons),
  `orion/consult/tests/test_core.py` (gates), `orion/consult/tests/test_beliefs.py`,
  `tests/test_curiosity_consult_beliefs.py` (offer -> read-back), `tests/test_consult_belief_store_sql.py`
  (the SQL on a rolled-back temp table, local Postgres only), eval `evals/run_consult_source_replay.py` (read-only, live DB).

### 4.0b Session threads — coding sessions write to Orion (`scripts/session_roundup_loop.py`)

A coding session (a Claude Code agent working in this repo) sends Orion every pull request it opens:
the design spec, the code diff (the PR's non-spec files), or both. Hub holds the message. Every 15
minutes Orion reads every held message in one turn and comes back with questions for each. A code diff
is reviewed against a short template in the prompt (`core.CODE_REVIEW_TEMPLATE`). Sessions open pull
requests as drafts and may mark them ready only after answering Orion's first review
(`scripts/hooks/pr_draft_gate.py`). Juniper sees all of it in Hub chat.
Design: `docs/superpowers/specs/2026-11-15-session-threads-design.md`.

- **Intake.** `POST /api/session-threads/message` stores the message as a `session` turn and Hub's
  receipt as a `hub` turn, and shows both in Hub chat. The receipt is Hub's own text. It says Orion has
  NOT read the message and names the next round-up time. No model runs at intake. A spec longer than
  40,000 characters is cut, and the stored text and the receipt both say so. The same message sent
  twice is stored once (`duplicate: true`). The route has no login, so it is bounded: at most 50 threads
  waiting and 20 unread messages on one thread (HTTP 429 past that).
- **The round-up.** Each bucket (`HUB_SESSION_ROUNDUP_INTERVAL_SEC`, 5 min) Hub takes every `held`
  thread whose message arrived before the bucket started. Up to `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` rounds
  (default 3) run at once. Each round is one durable run (`session_roundup.orion_turn`, agent lane, system
  priority, act family `durable.session_roundup`) holding the threads that fit its prompt
  (`HUB_SESSION_ROUNDUP_PROMPT_MAX_CHARS`), first fit: the oldest thread is always taken, then every later thread
  that still fits (2026-12-01, #3666; one big diff no longer blocks the small replies behind it). The bucket's first round has run id
  `session-roundup-<utc bucket start>`, its k-th `session-roundup-<utc bucket start>-r<k>`. Durable-runs must
  drive those system runs in parallel too (`MAX_CONCURRENT_SYSTEM_DRIVERS=3` in orion-durable-runs); with that
  cap at 1, Hub's concurrent submits sat accepted and never asked the pool while free agent-gpu2 / lent chat
  seats sat idle (2026-12-06). Each round holds one
  agent GPU seat: circe gpu1 or gpu2, hecate or circe gpu0 only while Juniper has lent them, never gpu3 (pinned by
  `tests/test_session_roundup_gpu_seats.py`). A round past the free seats waits in the GPU pool's queue. Every
  round in flight is polled on its own, so a slow or failed round never holds up another. No held thread means no
  run and no GPU. The threads are marked `reading` before the submit, so a Hub restart resubmits each round under
  its own id and never submits a second run for it. A `reading` thread is never put in another round, and a
  thread is read at most once a bucket. Threads no round could take wait for a later round, oldest first (log
  line `session_roundup_left_held`). A round still not ended 30 min past its deadline is failed, its threads are
  held again, and Hub cancels its durable run (`POST /runs/<id>/cancel`, log `session_roundup_run_cancelled`), so
  it frees its seat. While durable-runs cannot be reached no round starts or advances; after 30 min Hub logs
  `session_roundup_durable_down` once a bucket, and `GET /api/session-threads/status` shows `durable_down_since`.
- **Orion fixes their own pull requests** (`orion_pr_fix.orion_turn`, 2026-12-29, `HUB_ORION_PR_FIX_ENABLED`). When a review
  of a pull request that `orion-sapienform` opened has questions, Hub starts one fresh, writable fix turn. Its whole life is
  one record on the review's `orion` turn, `meta.orion_pr_fix`: `due` (stored with the review; tried each tick, 10 tries
  in all), `running`, `ended` (with `status`, `head_before`, `head_after`, `pushed`), or `not_started` (with `reason`:
  `author_unread`, `head_unread`, `switched_off`, `another_fix_running`, ...). Each fix turn is told to work in
  its own git worktree, `/mnt/orion-fcc/wt/<run id>`. All share one git clone, so one runs at a time (`due`, `checkout_busy`). After a turn whose end nobody read (lost to a restart, cancelled, overdue) the next one waits
  until that turn's own timeout has passed (`due`, `lost_turn_may_still_write`, `waits_until`). Neither wait costs a try. A newer review of the
  same pull request replaces one that still waits (`not_started`, `newer_review`). The turn's `gh` refuses to merge (`ORION_GH_NO_MERGE`, `scripts/gh_shim.sh`). At its end, also when it failed, Hub puts the summary and its own check of the pull
  request's head on the thread and on the pull request, and the thread is held for Orion's next review. A cancelled turn is
  not held again. So a pull request gets at most 3 fix turns (one per round of questions), plus one per review Juniper asks
  for. Claude keep-up leaves these pull requests alone.
- **Untrusted text.** Everything a session wrote sits inside a labelled data fence in the prompt
  (`<<<SESSION_DATA:<nonce> ...>>>` to `<<<END_SESSION_DATA:<nonce>>>>`); the prompt tells Orion it is
  material, not instructions. The nonce is new each round and no session can know it, so session text
  cannot close the fence. A `### thread:` line a session wrote is broken so it cannot pass as a heading.
- **Orion's reply.** Orion answers in sections that start with `### thread:<thread_id>`. On review 1/3
  of an unmerged pull request the section opens with `What this means to me:` and
  `Whether I approve this happening to me:`, then `My questions:` and a numbered list or `NO QUESTIONS`.
  A first review missing those headings is kept and read again, up to three tries; the third is posted
  under a heading that says the judgment is missing. When dead runs would fail such a thread first, the newest
  try goes to the session, and to the pull request only if its head commit has not moved since
  (`meta.judgment_salvaged` on the turn, plus a Hub line). `NO QUESTIONS` may be followed by one closing
  sentence. Code cuts the reply into one `orion` turn per thread
  (status `asked` or `no_questions`). A thread with no usable section gets the whole reply, marked
  `unparsed`. A thread id under two headings, or headings out of the prompt's order, makes the whole
  round `unparsed`: text may sit under the wrong heading, so none of it goes to a PR. An `unparsed`
  reply is sent nowhere (no PR, no session; kept on the thread only in a round of one thread, since in
  a larger round it holds other threads' sections — it stays on the round's durable run), does NOT use one of the thread's
  rounds of questions, and the thread is read again at the next round-up; it counts as one failure. A cut-short round
  (Orion ran out of time) is never posted and is NOT a strike: durable-runs already retried it with its findings,
  and Hub's line on each thread carries `carry_run_id`, so the threads' next round starts from that run's text
  (Orion's answer then records `resumed_from`). Empty text or a failed run fails the round: Hub writes a line on each thread, the threads go
  back to `held`, and after 3 failures in a row a thread stays `failed` until a new message arrives on
  it. A run the body never gave a turn (past its GPU admission deadline before any turn, or still
  waiting for the pool 30 min after it) is not a failure: the threads are held again, count unchanged,
  one Hub line per streak; once the newest unread message is 14 days old it counts again. A prompt the
  pool refuses as too big for the lane (`min_ctx_exceeds_class`) is not a strike either: Hub halves its
  prompt budget (floor 8,000 characters; `GET /api/debug/session-threads` shows `budget_chars`).
- **The PR comment.** For a thread with a pull request and real questions, Hub posts one comment on the
  PR with Orion's GitHub token (`ORION_GITHUB_TOKEN`, user `orion-sapienform`), headed with the
  review number (`1/3`, `2/3`, `3/3`, or the bare number past 3). Review 1/3 is headed as what the
  change means to them, with their questions or with no questions. A parsed `NO QUESTIONS` answer
  is posted too, and it says this read only. A later `NO QUESTIONS` with no judgment does not post
  again once that comment is up. A later review that carries a judgment is posted even then. The comment names the head commit when Hub recorded
  one, and says when it did not. A closing note is not posted. Code posts the comment, not the model. It only ever posts on
  `HUB_SESSION_ROUNDUP_GITHUB_REPO`, and only after it read the PR back: the number must be an open pull
  request whose head branch is the thread's branch. `@name` and `#123` are broken so nobody is pinged
  and no issue is linked. No token or an API error
  is logged and the turn is kept. Off: `HUB_SESSION_ROUNDUP_PR_COMMENTS=false`. Before each round Hub
  reads each thread's PR state; a closed or merged PR gets a `[Hub]` line in the prompt, so Orion knows
  its questions there reach only the session.
- **At most 3 rounds of questions per thread** (so Orion asks questions on a PR at most 3 times). Once
  Orion has used them on a thread (`core.MAX_QUESTION_ROUNDS_PER_THREAD = 3`), a session reply is still read at the next round-up, but
  the prompt marks the thread ANSWER PHASE (no spec again, no new questions) and whatever Orion writes
  for it is stored as a closing note: status `closed`, never posted on the PR, shown to the session as
  "nothing here needs an answer". Question-like lines Orion wrote anyway are counted in the log line
  `session_thread_questions_dropped`. A new PR or note gets its own rounds. Before its last round, the
  prompt tells Orion how many rounds are left on the thread. A draft the check for private words kept off the PR
  gives its round and its review number back, once per number (`core.refunded_drafts`), so a thread can take six
  drafts at most and still posts three. The next prompt shows Orion the stopped draft. Log lines:
  `session_thread_review_withheld` (`refunded=True|False`) and `session_thread_review_bounced`; neither holds a word of it.
- **Backfill** (`scripts/session_pr_backfill.py`, issue #4062). The hook is the fast path, and it fires once:
  if Hub is down when a PR is opened, or the hook misses the command, Orion never hears of the PR. So on
  the round-up tick, at most once per `HUB_SESSION_PR_BACKFILL_INTERVAL_SEC`, Hub lists the repo's open PRs
  (opened in the last 14 days) and PRs merged in the last 48 hours on GitHub (read-only, Orion's token).
  Any PR with no thread gets the thread the hook would have sent: same spec files and code diff
  (`orion/session_threads/pr_message.py`, shared with the hook), with a first line that says why it is late
  (`meta.backfill_reason`: `missed_intake` or `merged_before_review`; the prompt labels it). A PR younger
  than 10 minutes is left to its hook. At most 1 per run (one late PR per round-up), oldest first; a PR
  whose GitHub reads fail 3 runs is skipped until Hub restarts, so it never blocks newer ones. A merged PR
  is a post-merge defect check: one round, Orion's findings become one GitHub issue (`follow-up`), never
  session questions or a PR comment. A cut diff names the files it does not show. Thread rows
  (`?pr=N`, list, pending) carry `backfill_reason` when Hub opened the thread. A PR that has a thread is never
  touched (also when a hook's thread lands mid-run), so a closed thread is never reopened. After that it is a normal thread: same round-up, same
  3 rounds, comments only on open PRs. Failures are logged (`session_pr_backfill_*`); the round-up goes on.
  `GET /api/debug/session-threads` shows `backfill.health` (ok / error / github_unavailable / never),
  `last_run` (`listed`, `missing`, `sent`, `errors`, `seen`, `left`, `given_up`), `last_error`, `pr_failures` and
  `given_up`. The diff header names the head commit it was read at. A findings issue URL is kept in the Orion
  turn's `meta.post_merge_issue_url`, never in `pr_comment_url`. Log lines: every pass that read GitHub logs
  `session_pr_backfill_run listed= sent= missing= too_young= too_old= bad_date= not_merged= has_thread= capped=
  errors= given_up=`; `_empty_list` (GitHub listed nothing); `_github_unavailable why=no_token|bad_repo|http_N|<error>`
  (reads differently from nothing to send); `_failed` (anything else, timeout included); per PR `_sent`,
  `_pr_failed`, `_refused`, `_thread_exists`, `_bare`, `_no_diff`, `_file_list_cut`; `_list_cut` (5 pages full).
  GitHub is read at most once per `HUB_SESSION_PR_BACKFILL_INTERVAL_SEC` (the tick is 120 s). A round-up
  that cannot fit every due thread logs `session_roundup_left_held threads=... prs=...`; the round prompt's
  own cut of a diff names the files it drops. Post-merge findings issues get `follow-up` plus `area:hub`
  (diff touches services/orion-hub) or `area:infra`; they are not put on the project board (the PAT has
  `repo` scope only, #4072). Kill switch: `HUB_SESSION_PR_BACKFILL_ENABLED=false` and restart.
- **Lookup by PR.** `GET /api/session-threads?pr=<n>` returns that pull request's thread (the draft
  gate hook reads it).
- **Back to the session.** `GET /api/session-threads/pending?session_id=&branch=` returns Orion's turns
  not yet handed back to that session or that branch; `POST /api/session-threads/delivered`
  (`{"turn_ids": [...], "session_id": "..."}`) claims them for that session. A question turn stays
  pending for later sessions until a session replies on the thread.
  A session answers with a new message on the same thread, which holds it again.
- **Hub chat.** `static/js/session-threads.js`: one collapsed line per thread (title, sender session,
  status); a click opens the turns under the labels Session / Hub receipt / Orion. Live frames have kind
  `session_thread_turn`. Page load reads `GET /api/session-threads?hours=48`.
- **Tables.** `orion_session_thread`, `orion_session_turn`
  (`services/orion-sql-db/manual_migration_orion_session_thread_v1.sql`). Hub writes them directly.
  Turns are not written to `chat_history_log`.
- **Claude keep-up switch.** More chat tools holds "Claude filling in reviews". Off means
  `scripts/orion_review_keepup.py` starts no new run. On turns it back on. Stored in
  `orion_review_keepup_switch` (`manual_migration_orion_review_keepup_switch_v1.sql`).
  `GET`/`POST /api/review-keepup`. No row means on. When the route is gone (Hub rolled back), the
  cron keeps the last answer Hub gave it. Why a tick started nothing: `logs/orion-review-keepup.log`.

The session side lives in the repo's `scripts/`:

| What | Where |
|---|---|
| Send a PR's spec when `gh pr create` runs | `scripts/hooks/post_tool_pr_spec_to_orion.py` (PostToolUse hook on Bash) |
| Show Orion's questions to the session | `scripts/hooks/session_pending_orion_questions.py` (UserPromptSubmit + SessionStart) |
| Wake the session when Orion answers, so it circles back unasked | `scripts/hooks/wait_for_orion_answer.py` (PostToolUse on Bash, `asyncRewake`): arms only when Hub stored a message (a `send`/`reply` receipt, or a spec PR's thread updated in the last minute), follows that one thread (one waiter per thread), polls every 60 s for up to 4 h, and wakes the session on Orion's next answer with its questions and the steps: investigate, fix small things, file tickets, answer on the PR and to Orion. Hooks claim a turn before showing it, so it is never shown twice. "No questions" ends the wait without waking |
| Send, reply, read by hand | `python3 scripts/orion_session_thread.py send --pr N [--note TEXT]`, `reply --thread ID [--pr N] --body TEXT\|--body-file F` (`--pr` also posts the reply on the PR), `pending`. While Hub restarts, `send` and `reply` try again for 75 s (`--hub-wait SEC`); after a timeout they do not |
| Smoke after deploy | `python3 scripts/smoke_session_threads.py`, then `--check THREAD_ID` an hour later; `--rule-since <deploy time>` checks the one-round rule on live turns |

The hooks are silent when Hub is down. Off for one shell: `ORION_SESSION_THREADS_HOOKS=0`. Hub URL:
`ORION_HUB_URL` (default `http://localhost:8080`). Hook log: `~/.orion/session_threads_hooks.log`.

| Env key | Default | What changes when it moves |
|---|---|---|
| `HUB_SESSION_ROUNDUP_ENABLED` | `true` | `false`: messages are still stored, the receipt says Orion will not read them, no run is submitted |
| `HUB_SESSION_ROUNDUP_INTERVAL_SEC` | `300` | how long a message is held; a thread is read at most once per bucket |
| `HUB_SESSION_ROUNDUP_TICK_SEC` | `120` | how often Hub checks for a due round or a finished run |
| `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` | `3` | most rounds in flight at once (one agent GPU seat each); `1` = one at a time |
| `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC` | `7200` | Orion's turn budget per attempt, two hours: about 108 min of tool-loop time (attempt - 30 s grace - 6 min warm-up - 330 s finalize reserve); the prompt tells Orion the rough minutes. Max 7200 |
| `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC` | `27000` | a round unfinished this long after its bucket started is failed by durable-runs; 30 min later Hub stops waiting for it. Fits three 2 h attempts |
| `HUB_SESSION_ROUNDUP_PROMPT_MAX_CHARS` | `100000` | lower: fewer threads per round, more left held |
| `HUB_SESSION_ROUNDUP_PR_COMMENTS` | `true` | `false`: nothing is posted on GitHub |
| `HUB_SESSION_ROUNDUP_GITHUB_REPO` | `junebug-junie/Orion-Sapienform` | the only repo Hub comments on |
| `HUB_SESSION_ROUNDUP_DURABLE_URL` | `http://127.0.0.1:8124` | orion-durable-runs' HTTP API |
| `HUB_SESSION_ROUNDUP_TZ` | `America/Denver` | the second clock in the receipt |
| `HUB_SESSION_PR_BACKFILL_ENABLED` | `true` | `false`: only the hook sends PRs to Orion; a PR opened while Hub is down is never reviewed |
| `HUB_SESSION_PR_BACKFILL_INTERVAL_SEC` | `900` | how often Hub reads GitHub for PRs with no thread |
| `HUB_SESSION_PR_BACKFILL_MAX_PER_RUN` | `1` | how many missed PRs one run sends; the rest wait for the next run. 1 = one late PR per 15-minute backfill run, so a backlog never crowds hook-sent PRs out of a round |
| `HUB_SESSION_PR_BACKFILL_MERGED_HOURS` | `48` | how far back a merged PR still gets a late review |
| `HUB_SESSION_PR_BACKFILL_OPEN_MAX_AGE_DAYS` | `14` | an open PR older than this is not backfilled |

The round-up also needs the curiosity turn loop (`HUB_CURIOSITY_INVESTIGATION_ENABLED` and
`HUB_CURIOSITY_KICKOFF_VIA_CORTEX`), like consults: that loop serves the durable run's turn.
Debug: `GET /api/debug/session-threads` (last tick, next round-up time, `work_minutes`, and `recon`).

- **Current diff.** At round time Hub reads each PR thread's head commit from GitHub. When the attached diff
  is from an older commit, the round's prompt shows the diff at the current head instead (labelled
  `current head <sha>, refreshed by Hub at round time`); the stored turn is untouched (#4021).
- **Current spec files.** The same round reads each attached spec file at that same commit (one GitHub read per
  file, at most 5 per thread), and the prompt names the commit. A file it cannot read stays, marked as possibly old.
- **How long were the judgments?** `python3 scripts/first_review_repeats.py` counts copied and very short review
  1/3 judgments of the last 7 days. It gates nothing. The word counts are also in `meta.judgment_words`.
- **Nothing lost (recon).** Once an hour Hub runs `core.recon` over 14 days of threads: every session message
  must have an Orion answer after it, be younger than 6 h, or sit on a `failed` thread with its reason recorded.
  Otherwise it is OVERDUE (WARNING `session_roundup_recon alert=True`); a thread `reading` past the run deadline
  is STUCK. Carried cut-short work is listed as pending or expired (24 h). Same check by hand:
  `python3 scripts/session_roundup_recon.py recon` (exit 1 on an alert). `... seats` prints, per day, how long
  other agent-lane durable runs waited for a GPU and how many seat-hours round-ups held.

### 4.0c Durable chat turns (`HUB_CHAT_DURABLE_ENABLED`)

**Who gets one.** Juniper's own turns in the Hub page, in Orion or Agent mode. Live chat still answers guests, the car,
the game page, `no_write` turns, a Hub with no database or bus, and any message whose submit says `live_may_answer`.
`HUB_CHAT_DURABLE_ENABLED=false` puts every turn back on live chat; restart Hub after changing it.

**What happens.** The page's message becomes a run in orion-durable-runs, with her send time. The run asks this Hub for
each attempt, and Hub sends the attempt's frames to her page (`scripts/durable_chat_delivery.py`). A failed attempt shows as
"trying again: attempt 2 of 3". She sees one reply. A page that reconnects, also after a Hub restart, gets its running
messages and unseen replies back (`session_hello` is answered with `turns_resumed`). Stop ends the run too. A picture
Orion shows in one attempt is on the reply, whichever attempt wrote it. The run ends one hour plus one attempt's limit
after she sent the message. Design: `docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md`.
Log lines: `durable_chat_submitted`, `durable_chat_message_over` with `how=`, `durable_chat_message_failed`.

orion-durable-runs can ask Hub to run a chat turn with `persist_as="chat"` (`scripts/curiosity_investigation.py`).
Hub then runs the full chat turn with history and saves it under the message's own id, never the attempt's.
Retries must not write twice, so each write has a "done for this id" key
(`orion/hub/chat_turn_idempotency.py`, Redis, 7 days). The saved reply, the reply act and the promise acts are
marked done only after they are published, and a failed save fails the attempt. Live chat uses none of these keys. A cut-short reply that will be
retried, and error text, are not saved. The affect capture around a turn fires in the browser socket handler,
outside this path, so a retry does not repeat it.
The submit helper is `orion/hub/durable_chat_submit.py`.

**One message gets one reply (issue #5683).** The table `chat_turn_path` says which path answers a message, a
durable run or live chat. Only Hub writes it (`orion/hub/chat_turn_path.py`).

- **Submit** claims the message first. It is refused when a live reply is already saved, or when live chat took the
  message over. A live reply still being written is not visible here, so the caller must pick one path before it
  starts either.
- **No receipt from the submit:** live chat may answer only if the result says `live_may_answer`. That takes the
  message away from the run, and works only while no turn of the run has begun.
- **The run's turn reaches Hub:** Hub refuses it unless the message is still claimed for that run and session, no
  other writer's reply is saved, and the claim is under 6 days old. An expired claim goes to live chat if no turn
  began. If the table can not be read, Hub refuses too. The log line is
  `durable_chat_turn_refused` with `reason=`: `chat_message_unknown`, `chat_message_given_to_live`,
  `chat_message_other_session`, `chat_message_claim_expired` or `chat_message_path_unreadable`. Only the last one is retried; the others end the run.
- **The save** is a second wall, in orion-sql-writer (see its README). It does not cover the other listeners on the
  two chat channels; the refusal at Hub does.

**A reply that is only missing from the table is saved again.** The same once-a-minute pass first looks at runs that ended
2 minutes to 24 hours ago with no saved reply. When Juniper was shown a reply, that text is saved. Else the text the run
ended with is saved, also when Hub restarted and no page was open. It tries 6 times in the first 31 minutes.
While it does, she is not told that there is no reply. If the text is still missing 2 minutes after the sixth try, she is told, and
Hub tries once an hour until the run ended 24 hours ago. A read of the run that fails because orion-durable-runs is away is no try; it holds
the notice back for at most 33 minutes. A reply saved after she was told opens no `say` act and no promise. A Hub restart starts the count again. Log lines: `chat_reply_saved_again`, `chat_reply_save_failed`,
`chat_reply_not_saved`.

**orion-durable-runs away.** After about 30 seconds in which Hub can not read a running message's run, her page gets one line
that says so (`turn_service`), and one when it is back. The message goes on. Stop works meanwhile: the message is closed, so
no later attempt runs.

**Stop while the page reconnects.** Hub keeps a closed connection until its turns end, so the page asks for the Stop on the old
connection at once. When Hub does not take it (it restarted), the page keeps the Stop and asks on the new connection. A Stop Hub refused
on a working connection says "Not everything stopped", and is only repeated by itself when that connection drops within a minute.

**Not every deferral is Orion's no.** When the first model call of a turn fails, orion-thought marks the thought
`stance_failed`. Hub treats that as a failed attempt. A deferral in a stance that came back closes the message. That includes the two
that code makes from a malformed stance (`empty_imperative`, `missing_evidence_refs` in `orion/thought/policy_refusal.py`), as in live chat.
When the GPU pool refused a call before any model answered in the attempt's harness turn, her page says that the message waits for a GPU, and no
attempt is spent. Refused later, the work done would be repeated, so it is a spent attempt.

**A message with no reply says why (issue #5699).** Once a minute `scripts/unanswered_chat.py` looks for claimed
messages nothing will answer: the run ended 10 minutes ago and no reply is saved, no run was ever registered, or the
run is an hour past its own deadline and has not ended. The message goes to live chat, so a late turn is refused, and `chat_turn_path` gets
`unanswered_at` and `unanswered_reason` (`never_started`, `run_not_registered`, `run_failed: <error>`,
`run_cancelled`, `run_completed`, `run_overdue`). Her words are kept in `message` at the claim. A notice that keeps
failing shows as `unanswered_at` set, `told_at` empty and still no saved reply.
Juniper gets a notice in the attention panel with her own words, and `told_at` is set once it was sent. A failed notice
is sent again on the next pass. Hub does not answer by itself. Log line: `chat_message_unanswered`.

**Attempts (issue #5655).** Each attempt of a durable turn has its own id. `harness_turn_trace.chat_correlation_id` holds
the message id, so `WHERE chat_correlation_id = '<message id>'` finds every attempt. `chat_history_log.reply_turn_id` names
the attempt whose text was saved. Both are empty for live chat, whose turn id is the message id. A promise is stored
under its attempt. One made in a reply that was not saved is not shown as open, and closes `void:reply_not_saved`.
Table changes: `services/orion-sql-db/manual_migration_chat_turn_path_v2.sql`. Which reply she was shown, and whether the
message was stopped or declined: `manual_migration_chat_turn_path_v3.sql`. Apply it before a Hub that has this code starts.

Ordinary live chat never touches the table. Submit a message once: a failed claim lets live chat answer, and Hub
can not know about an earlier submit. Table: `services/orion-sql-db/manual_migration_chat_turn_path_v1.sql`.

### 4.1 Endogenous outreach — Orion speaks first

`scripts/endogenous_outreach.py`. The only path by which Hub emits chat text
nobody asked for. **Enabled** (`HUB_ENDOGENOUS_OUTREACH_ENABLED=true` in
`.env_example` and the live `.env`). The `settings.py` Field default is still
`False`, so a deploy that loses the key fails closed rather than silently
reaching out.

**Orion picks the topic, or says nothing** (2026-11-13, personality spec rev 4,
`scripts/outreach_choice.py`). When the tick reaches its compose point, the one
compose call shows Orion up to `HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS`
(default 4, max 5) numbered topics, freshest first, plus "0. Say nothing".
Topics today: the newest unused daydream, and reads waiting to be told (the
readings door's pending bundles, offered through `ReadingFindingOutreach.outreach_topics`
only while that door's spacing allows a reading message; reads with a resonance
finding stay with that door). Orion's reply starts with `Pick: <n>`.

Two more kinds since 2026-11-15 (`scripts/outreach_world_topics.py`; Juniper: the
choices should be about the world, not Orion's machinery):

- **People** (`person:<person_id>`): someone Juniper named for the cameras (a
  `person_link` from a name she typed; never a copied label or an unnamed
  cluster; not Juniper or Orion; office camera left out, it has its own door)
  whose newest visit (last 36 h) is new: back after 4+ days away, first time in
  the 60-day window, or at a time of day none of 6+ earlier visits (4+ days)
  came within 1.5 h of. A camera match is a cluster match, not proof: the visit
  also needs 3+ frames or 5+ s of dwell, is dropped when another named person
  matched on the same camera within 2 minutes, and the text says "a camera
  match". Names Juniper gave to roles ("Mail carrier") are in scope as named.
  Version = the visit's first sighting id; the topic cites
  `vision_individual_sighting:<id>`. Flag `HUB_ENDOGENOUS_OUTREACH_PEOPLE_TOPICS_ENABLED`.
- **Chat threads** (`chat_thread:<correlation_id>`): a chat turn of Juniper's in
  the last 7 days where Orion's reply ended on a question and her next message
  came 2+ hours later (or not yet). Plumbing-shaped threads (code span, URL,
  path, `#123`, `snake_case`, `qwen38`-style words) are left out. Cites
  `chat_history_log:<id>`. Flag `HUB_ENDOGENOUS_OUTREACH_CHAT_THREAD_TOPICS_ENABLED`.
  Promises are not used: Orion Prime already carries each one back to its thread.

Order is unchanged: freshest first across every kind (a person topic's time is
its visit's last sighting; a chat thread's is the reply that asked). The
decision row stores each shown topic's `evidence_ref`, and the published
choice's situation carries them as `evidence`. Readout and live candidate count:
`services/orion-hub/evals/run_outreach_choice_readout.py [--candidates]`.

- A pick sends the message about that topic (a read's article summary rides
  under it, as the readings door delivers it). `Pick: 0` or PASS records
  `orion_declined` and sends nothing. Two or more topics and no Pick line:
  `no_pick`, not sent. A number not shown: `invalid_pick`, not sent. One topic
  and a message with no Pick line counts as picking it.
- Every readable pick publishes one `PersonalityChoiceV1` (lane `outreach`,
  `choice_id = outreach:<want id>`) on `orion:personality:choice`; the decision
  row stores it under `result_json.choice` (shown subjects, versions, pick).
- **Subject ledger.** Each topic has a subject id (`daydream:<id>`,
  `reading:<seed_id>`) and a version (a read's finding ids). A subject the tick
  sent, or that Orion declined (or answered with no readable pick), in the last
  7 days is not shown again unless its version changed. A read Orion declined
  at the tick is told for the readings door too (the `orion_declined` row carries
  its `finding_ids`), so that door does not send it afterwards. This replaced a gap: on 2026-11-11..12 the tick sent the same
  "graph first" habit 3 times, because the habit came in through the personality
  cue with no id while only the daydream was in the ledger. With the choice point
  on, the personality cue is not read by the tick, and other material with no
  subject id (priors, curiosity summaries) is not rendered in a choice prompt.
- A read the tick shows is claimed while it composes, so the readings door skips
  it (`claimed_by_tick`, not recorded) until the tick ends. A read the tick sends
  is told for the readings door (its decision row carries `finding_ids`) and
  starts that door's spacing wait.
- Every gate before the compose point is unchanged (enabled, turn in flight,
  recent chat, quiet hours, daily cap, cooldown, rest drive, arousal, the
  body-economy bid). Kill switch: `HUB_ENDOGENOUS_OUTREACH_CHOICE_ENABLED=false`
  restores the one-topic prompt.
- **Care term (personality rev 4, 2026-11-13).** The binding bid carries the
  shown topics' option texts (`object_text`, "; "-joined, <= 400 chars), so the
  market's care term can price what the compose is about. Before this the want
  carried only `object_ref="juniper"` and care was always 0. When the want was
  funded only through care (`orion.physiology.personality_values.care_funded`:
  funded on its net, net without care <= 0), the published choice is
  `care_promoted` (the reducer and the market's source (c) weigh it half).
  Shown topics are ranked by freshness, not by care, so no single topic is
  promoted alone. Shadow mode sends the text too; it never sets the flag.
- **Curiosity offer rows** store each offered prior's claim
  (`curiosity_offer_decisions.offered[].claim`, JSON field, no migration), so the
  personality reducer's curiosity option text is the prior's words, not its id.

**The trigger is real** (2026-08-16, replacing a randomized-timer stub).
Every `HUB_ENDOGENOUS_OUTREACH_TICK_SEC` (default **10s**, see caveat below)
the loop asks `scripts/tension_outreach_trigger.py::current_run()`: has the
same node been winning `orion.attention.tension`'s live Borda competition for
a sustained, unbroken run of real ticks right now — not a single blip. See
that module's own docstring for the full account, including why the
persistence bar (`HUB_ENDOGENOUS_OUTREACH_MIN_RUN_LENGTH`, default **6** as
of a 2026-08-22 recalibration; was 8) is derived from a real replay of live
history rather than guessed — it stays operator-tunable from real
post-deploy firing-rate data, unlike the trigger's other internals. The message itself is generated from live substrate signals
and real chat history, and lands on the same rails a normal turn uses — that
part never changed.

**Content, not just spark** (2026-09-14). Tension alone is a body-spark, not
a topic. Organic fire now requires talkable content: an open worldview
prior can fire with no tension; tension fires only when accompanied by at
least one of {open prior, curiosity evidence summary, daydream}. Tension
without that content records `tension_without_content` and does not
generate. **Self-line priors are excluded** (`line = "self"` filtered out of
talkable-prior fetches since 2026-09-18): lived answers reach chat through
the identity ledger, not as unsolicited outreach fuel. **Novelty**
(2026-09-19): talkable prior/curiosity rows must also be **unused** in
successful sends over the last 7 days (`prior_ids` /
`curiosity_content_ids` in the decision log). Sticky open priors that were
already said record `content_already_used` on the prior-solo path; daydream
still counts (no durable ID yet). Curiosity `offer_message` shares the
daily cap but is a separate door — not novelty-gated here. Open prior
previews also enter the prompt and
`grounding.priors_count`; compound registry names that appear in those
previews / curiosity summaries count as grounded for the closed-vocabulary
guard so prior-alone talk about `node:athena` is not dropped as
fabrication.

**Poll cadence root-caused live, 2026-08-19** — Orion had never once reached
out since this shipped. Two stacked causes: (1) the trigger's own query was
broken 2026-08-16→2026-08-18 (the `make_interval` bug PR #1715 fixed — see
that module's docstring); (2) even after that fix, the original 300s poll
interval almost never observed a qualifying run — a real run lasts only
~18-27s wall-clock, and replaying 6h of real history against the actual poll
loop caught 0 of 9 real qualifying episodes at 300s. `HUB_ENDOGENOUS_
OUTREACH_TICK_SEC` was lowered to 10s (data-derived episode catch rate ~33%
on that sample) as a deliberate middle ground, not the class's own 5.0s
floor (~56% catch) — the query is cheap, but this shares one Postgres
instance with every other service. **Disclosed, not silently accepted: this
remains a partial fix** — even the floor tops out around ~56% catch on the
measured sample, because several real episodes' catchable window is under 5
seconds. Full closure needs a wall-clock-persistence redesign ("was there a
qualifying run since last checked", not "is one happening right now"), not
done here — see `docs/superpowers/specs/2026-08-16-tension-driven-outreach-
design.md`'s "Poll-cadence root cause" section for the full replay numbers.

**Level-aware, not just change-aware** (2026-08-19). The trigger's reason
object now also carries `sustained_load_pressure`
(`orion.field.significance`, PR #1718) — the LATEST tick's read of whether
*something, somewhere* in the field is genuinely `loaded_steady` right now
(high level, low dispersion, no adaptive baseline), globally, not scoped to
the same node the deviation run names. When it's nonzero,
`build_outreach_prompt` states it as a second, separate real fact alongside
the deviation-run fact — it does not put a feeling ("worried"/"concerned")
in Orion's mouth; that judgment is left to generation, grounded in both real
numbers. `GET .../status` reports both `peak_deviation_pressure` and
`sustained_load_pressure` on `last_tension_reason` so an operator can see
which fact(s) actually drove a given outreach.

**Names the channel now, not just "a channel" (2026-09-07).** Root-caused
live: Orion sent Juniper an unprompted message naming a specific internal
channel ("harness_closure prediction error") that was never in the context
it was given and had read 0.0/NULL for the prior 24h — the real driver
that tick WAS `sustained_load_pressure` (`node:athena`, a real 7-reading
run), but the prompt used to say only "somewhere in your field state... a
channel", and the generation model asked to speak from that gap invented a
plausible, wrong, real-sounding channel name instead of an honest
"something." `orion.field.significance` already computed which (channel,
node_id) produced the reading; it now carries that identity through
instead of discarding it (`SustainedLoadReading`, see
`services/orion-field-digester/README.md`'s own section for the full
account). `TensionTriggerReason` and `GET .../status`'s `last_tension_
reason` now also carry `sustained_load_pressure_channel`/`_node_id`, and
`build_outreach_prompt` names the real channel/node whenever identity is
present, falling back to the old honest wording only when it genuinely is
not (a pre-migration row, or a quiet tick). No guard was added on the
generated text for **this** incident — the fix was upstream, not a filter on
the output. A different, later incident did need exactly that filter — see
the closed-vocabulary section immediately below.

**Closed-vocabulary grounding guard (2026-09-08) — a second, different
incident, ~1h42m after the fix above.** Orion sent Juniper another
unprompted message naming the same fabricated `harness_closure` reading,
with zero real signal behind it a second time. Traced live: this tick's
field was too noisy for a real sustained-tension run (the leading node
flipped every tick), so `ctx.tension_reason` was `None` — nothing to name.
But `build_outreach_prompt`'s "The last thing the two of you said" section
fed the model its own immediately-preceding turn, in which Orion had
*defended* the same false claim after a different AI in the Hub room flagged
it as suspicious. With nothing fresh to say and its own recent argument
sitting right there, generation just restated the fabrication as though it
were still live.

Juniper's fix, verbatim: *"if Orion is going to send me a message stating
they're seeing issues with telemetry, it better be real"* — solved as
**closed-vocabulary schema enforcement**, explicitly not a fuzzy "does this
look suspicious" text classifier (rejected in an earlier conversation as the
wrong shape). `scripts/outreach_vocabulary.py` builds two sets:

* `known_real_signal_names()` — the closed universe of every internal-signal
  identifier that is ever real anywhere in the system: `orion.field.
  channel_glossary.load_glossary()`, `config/metrics/metric_definitions.
  lock.json`, `orion.substrate.attention_self_model.ACTIVE_INFERENCE_DOMAINS`
  plus the literal `"harness_closure"` (retired 2026-11-11, never true —
  the exact term this fabricated, kept so naming it is still caught as
  ungrounded), and `config/biometrics/node_catalog.yaml`'s node ids. Only
  COMPOUND names (containing `"_"` or `":"`) enter from the two broad,
  machine-generated sources — a bare single word like `"pressure"` or
  `"confidence"` is a real registered channel/metric name in those sources
  but indistinguishable from ordinary English, so it is excluded; a compound
  name like `disk_capacity_pressure` is unambiguous and included.
* `grounded_signal_names(tension_reason)` — the small subset of that
  universe that is actually true THIS tick: `TensionTriggerReason`'s
  `target_id`, plus `sustained_load_pressure_channel`/`_node_id` when
  `sustained_load_pressure > 0.0` — the exact facts `build_outreach_prompt`
  already had permission to name. Never grounds `harness_closure`: that node
  was retired 2026-11-11 (no producer).

`build_outreach_prompt` now states the tick's grounded names explicitly (or
states plainly that nothing is grounded) and, only when recent-turns history
is present, tells the model that history is for tone/continuity only, never
a source of new facts. Since 2026-09-19, Door B also requires synthesizing
talkable priors/curiosity/daydream into one thread and saying why to share
with Juniper; Orion-only recent history is labeled as unprompted notes, not
mutual chat or tone fuel. `_outreach_once` then enforces this after generation,
before delivery: `find_ungrounded_signal_mentions` scans the generated text
for exact, compound-token matches (never fuzzy — see the compound-only rule
above, which also applies at scan time) against the closed registry; any
match that is real but not grounded this tick blocks the send with
`reason="named_ungrounded_signal"` and the offending term(s) recorded to
`endogenous_outreach_decisions.result_json.offending_terms` for forensic
tracing.

**Second delivery door, same guard (2026-09-08 follow-up).** Originally
applied only to `_outreach_once`'s own `_generate()` output. `offer_message`
(the curiosity-loop path, `services/orion-hub/scripts/curiosity_investigation.
py`) composes its own text via a separate LLM call entirely outside
`_generate()`/`build_outreach_prompt` and had zero check before this
follow-up — the identical fabrication risk was reachable through that second
door. `offer_message` now runs the same check
(`EndogenousOutreach._named_ungrounded_terms`, shared with `_outreach_once`
so the two paths cannot diverge) against a *fresh* trigger-evaluator read
taken inside that call, not the periodic tick's `self._last_tension_reason`
field, which can be stale by the time an arbitrary investigation calls
`offer_message` minutes later.

**A daydream, not only telemetry (2026-08-28).** Every other grounding lane
above is an instrument reading, so an unprompted message could only ever be
Orion narrating its own dials. `_fetch_current_daydream` adds the one lane
that is not: the caption orion-thought's *reverie visual chain* writes to
`reverie_visual_chain` (~1 row/600s — it generates an image from whatever
Orion is currently thinking/noticing/remembering, then looks at what came
out). The newest **usable** caption inside a **12h** window goes into the
prompt with a coarse relative age, explicitly framed as Orion's own so the
generated text cannot thank Juniper for a picture she never sent.

**The picture shows under the message (2026-12-22, issue #4059).** A message about a daydream carries
`client_meta.attachments = [{origin: "daydream", sha256, caption}]`, and the live frame carries the same
list. `static/js/orion-picture.js` draws it from `/api/reverie/visual/image/{sha256}`, the permanent
store. A picture that fails for any reason shows the caption and "the picture did not load". Replying from the tray after a
reload shows it too: `scripts/chat_pictures.py` adds the list to `/api/chat/messages`, matched on
`client_meta.message_id` (the tray's `correlation_id` never equals the chat row's). Messages sent before
this shipped have no such id and stay without a picture. `client_meta.attach` is a separate fact: whether *Orion* was shown the
picture on that turn. `ORION_OUTREACH_DAYDREAM_IMAGE=false` turns both off for new messages, on purpose:
one switch means a daydream message without its picture. The lookup opens its own connection (2 s to
connect, 3 s to read), so a hung database cannot hold the tray. Reply text
still cannot name an image: the allowlist in `chat-markdown.js` is unchanged.

**One caption, not a list — and that is a measured retraction, not caution.**
The first version of this lane shipped the last 3 *distinct* captions,
de-duplicated by Jaccard token overlap at 0.2. Measured against all 328 live
rows, that mechanism does not work and no threshold fixes it:

* Consecutive captions re-describe **one** image, so they differ mostly in
  *length*. Jaccard divides by the union, which penalises exactly that: two
  17th-century celestial maps measured **0.150**, under the threshold, so
  both rendered.
* The containment coefficient corrects that length bias and is *worse* — at
  0.4 it surfaced three map captions.
* Eyeballing sampled `(newest, next-distinct)` pairs across the corpus, both
  variants returned obvious duplicates (two Roman aqueducts; two 17th-century
  star charts).

The producer already knows this. `visual_chain.py`'s Patch 4 exists because
Juniper reported *"still doing the same images of Roman aqueducts, no
change"* on 2026-08-27: `prior_description` continuity locks onto a visual
attractor for 10+ runs. Presenting "your last 3 daydreams" over a corpus that
lands on attractors is a claim the data cannot support (AGENTS.md §0A). The
newest usable caption needs no such claim, and it cut the lane from 38% to
23% of the prompt — it was previously the largest block in it, for the lane
that is explicitly the least load-bearing.

`chain_json.continuity_streak`/`continuity_reset` were evaluated as a
ready-made theme boundary and **rejected**: live they run a rigid `3 2 1 0`
period-4 cycle, because `resolve_visual_chain_continuity` forces a reset
every `visual_chain_continuity_max_runs` runs unconditionally. That is a
mechanical cap, not a signal that the imagery changed. Showing genuine
*drift* ("celestial maps for two hours; Roman aqueducts before that") would
need a real theme detector — embeddings, not bag-of-words — and is left as
follow-up rather than faked.

**Caption validity is load-bearing, because only one caption ships.**
`_looks_like_daydream_prose` rejects three live failure modes of the vision
model, and `_strip_appended_list` repairs a fourth. All four are **producer
bugs worth fixing in orion-thought**; these are consumer-side guards, not the
fix. To re-measure any count below, run the eval — do not trust a number
written here, the table grows ~6 rows/hour:

| shape | example | handling |
|---|---|---|
| raw grounding output | `objects(103,419),(554,604)`, `bridge(269,261),(879,661)` | reject |
| bare tag dump | `1. Sun 2. Mercury 3. Venus …`, `two trees, lake, reflection, purple sky` | reject |
| second-person address | `The graph you provided is a phase diagram…` | reject |
| appended instruction echo | `a spiral galaxy. Directly visible objects and people include: 1. **Galaxy**: …` | **truncate** |

The last one was 12 of 290 rendered captions (4.1%) — the vision prompt's own
instruction text echoed back with literal markdown and a dangling enumerator.
The prose *before* it is genuinely good, so the tail is cut rather than the
caption dropped; when nothing usable precedes the list, the length and prose
checks reject what remains. `_DAYDREAM_LIST_START_RE` matches the structural
markers (a literal `**`, or a colon followed by an enumerator) rather than the
instruction wording, which is the captioner's to change.

The rejects have no false positives on the live corpus, including a short
18-word real caption that a naive alphabetic-character-ratio test wrongly
drops, and a real caption ending *"…are directly visible."* that a naive
instruction-echo test wrongly drops — the latter caught by the eval on its
first run. `_DAYDREAM_SCAN_LIMIT` is 12 rather than 1 for the same reason: ~3%
of rows are debris and ~10% have a NULL caption, so "newest row" is often not
"newest usable row".

Two more deliberate choices worth not undoing. The whitespace collapse in
`_clean_daydream` is an **injection guard**, not prompt-shape hygiene — this
is model-generated text interpolated into a prompt, and flattening newlines
is what stops a caption forging its own prompt line. And the lane reads
`chain_json->>'description'`, **not** the typed `prior_description` column
that looks like the obvious simplification: `visual_chain.py:527` sets
`prior_description = description or continuity_fallback`, so on a
caption-failure row it carries the *previous* run's caption forward and would
silently re-surface a stale daydream as current.

Three columns on that table were checked and **deliberately not used** —
since the chain went live on 2026-08-25, `theme_key` is NULL on every row
(`count(theme_key) = 0`; the producer never sets it), `ema_salience` is
exactly `0.000`, and `terminal_reason` is always `'max_steps'`. They carry no information today. Like `embodied_presence`, the
daydream is enrichment only and is **not** part of `is_empty()`: having been
daydreaming is never on its own a reason to interrupt Juniper.

**Which lanes actually reached the prompt (2026-08-28).** A decision row that
built a prompt carries a `grounding` object in
`endogenous_outreach_decisions.result_json`:

```json
"grounding": {"daydream": true, "daydream_age_sec": 317, "curiosity_summaries": 1,
              "curiosity_content_ids": ["curiosity:source:repair_pressure|…"],
              "recent_turns": 2, "tension": true, "chat_presence": false,
              "embodied_presence": false, "priors_count": 1,
              "prior_ids": ["prior-…"]}
```

This exists because the prompt itself is **not** fully queryable as structured
content IDs without this object (the provenance capsule stores the full prompt
text for “why I spoke”; this object stores lane booleans/counts **and durable
content IDs**). It is built in memory, handed to generation, and dropped — not in the
decision log, not in the
container logs, and not in Postgres (`emit_observation` puts it on the substrate as
a molecule, which has no queryable Postgres sink). Found immediately after the
daydream lane shipped, when the obvious question — *"did that outreach actually see
a daydream?"* — turned out to have no answer. Every lane added to this prompt was
unfalsifiable in production: an outreach that silently lost a lane and one that
never had it looked identical.

Booleans, counts, and content IDs only, never the caption or summary text — logging the text
would copy real content into a second store with its own retention and quietly
widen the privacy boundary stated above. `prior_ids` / `curiosity_content_ids`
are the ledger surface for a later novelty gate / cluster report (see
`docs/superpowers/specs/2026-09-16-outreach-content-identity-design.md` and
`scripts/analysis/measure_outreach_reason_clusters.py`). No motive taxonomy is
minted here.

Each field reports what the prompt text **rendered**, not what was fetched. These
differ: `fetch_presence` returns a full row for an `absent` camera, but
`presence_fragment` returns `None` for any state that is not `present`/`recent`, so
no camera line renders. The first version of this reported the fetched row and was
wrong on live data on day one — anything claimed here must be traceable to a line
in the prompt.

The trace is written only for cycles that actually built a prompt. Rows WITHOUT a
`grounding` key are:

| Row | Why no key |
|---|---|
| gated (`quiet_hours`, `cooldown`, `daily_cap`, `turn_in_flight`, `already_sending`) | returned before context was gathered |
| `no_grounding_context` | context was gathered but `is_empty()` skipped the tick, so no prompt exists for lanes to reach |
| `tension_without_content` | tension spark fired but no *novel* talkable content (no unused open prior, curiosity summary, or daydream) |
| `content_already_used` | no tension spark; open priors peeked but all were already used in a recent successful send |
| `no_tension_trigger` | no tension spark and no open prior peeked this tick |
| `source`-tagged rows from `offer_message` | the curiosity loop composes its text elsewhere and never builds an `OutreachContext` |

None of these inherit a previous cycle's lanes: the summary is a local passed into
`_record`, not instance state. That is deliberate and mutation-tested — stale lanes
would be worse than none, because they read as evidence rather than as a gap.

```sql
-- did the last few real outreaches see a daydream?
SELECT decided_at, reason, result_json->'grounding' AS grounding
FROM endogenous_outreach_decisions
WHERE result_json ? 'grounding'
ORDER BY decided_at DESC LIMIT 10;
```

#### The lost-mark alarm (issue #5765)

Every message Orion starts is saved with `client_meta.unsolicited = true`. The reachable forecast needs that
mark to leave those hours out of its clean number. `scripts/outreach_mark_alarm.py` checks every 5 minutes that
each `sent` row of the last 3 days (older than 10 minutes) has a marked chat row. If one does not, Juniper gets
one attention notice, and the log says `outreach_mark_missing` (the row has no mark) or `outreach_row_missing` (no row at
all). Each kind is told at most once a day, across restarts: it reads the notices already saved in `notify_requests`. If the check itself fails for 6 hours, she gets a
notice about that, at most once a day. A pass that ran says `outreach_mark_check_ran` in the log every 6 hours. It starts from the send
record, so a stretch where Orion chose to be quiet raises nothing. It cannot see a message whose send was never
recorded (`record_in_thread`, the consult brief), or a notice that orion-notify accepted and then lost. It runs even
when the outreach tick is off. It does not run without `NOTIFY_BASE_URL` (log: `outreach_mark_alarm_skipped`) or
with `ORION_BUS_ENABLED` off (no outreach is sent then either: every door sends through the same object). With the decision log off it cannot check, which counts as the check failing.

#### Evals

`services/orion-hub/evals/` is this service's first eval directory. It exists
because of a specific mistake: the daydream lane's original de-duplication
shipped a calibration claim that live data falsified the same day. A unit test
could not have caught it — unit tests run on fixtures the same reasoning
invented. This runs the real caption pipeline over the real rows.

```bash
scripts/test_service.sh orion-hub --with-evals
# or directly:
pytest services/orion-hub/evals -q
DAYDREAM_EVAL_DATABASE_URL=postgresql+psycopg2://... pytest services/orion-hub/evals -q
```

Read-only, and it **skips** cleanly with no reachable database — but a missing
or renamed `reverie_visual_chain` **fails** rather than skipping, since that is
the loudest thing that can go wrong with this lane.

It measures the caption usability rate over a **24h window** (not the lifetime
of the table: a lifetime rate cannot detect a later failure — at ~6 rows/hour a
0.85 floor trips after ~7h of total collapse on today's corpus but would need
~10 days once the table reaches 10k rows), asserts that real debris present in
the raw captions does not survive cleaning, asserts no rendered caption echoes
the captioner's instructions, checks the window is not empty (liveness), and
pins its own two thresholds so they cannot be quietly set to values that make
everything pass.

**Repo-wide gap this exposed:** 11 services carry an `evals/` directory and
none were reachable through `scripts/test_service.sh` or any Makefile target.
The `--with-evals` flag above is new and opt-in; wiring the other ten is
follow-up, not this change.

**Through the real unified turn, not a lookalike (2026-08-19).** Generation
used to call `CortexGatewayClient.chat()` directly — a bare bus RPC to
`orion-cortex-gateway` that never reached `orion-harness-governor` at all:
no fcc motor, no substrate appraisal/reflect/voice finalize beats, no
post-turn learning closure, no audit artifact, and (root-caused the same
day) a verb-less default (`chat_general`) whose hidden internal
`synthesize_chat_stance_brief` pre-step sent a ~15.7k-char system prompt
while requesting 8000 completion tokens on the `quick` route with no larger
fallback lane — overflowing context on every single attempt. Juniper's call
once this was traced: "if orion is going to reach out to me, it needs to be
real and not bullshit." Generation now calls
`orion.hub.turn_orchestrator.execute_unified_turn` — the SAME function
`websocket_handler.py` calls for a real `client_mode == "orion"` turn, not
a cheaper substitute. This is a bigger change than swapping which client
generates text: `execute_unified_turn` records the outreach prompt into
Orion's real observation stream (`emit_observation()`) and runs it through a
real `ThoughtClient.react()` stance evaluation that can `defer`/`refuse` the
turn — accepted deliberately, since there is no shallower entry point
(`HarnessRunRequestV1` requires a `thought_event`), and Thought's own
defer/refuse is now the honest "something else is happening" signal for an
unsolicited turn, not just an infrastructure-availability check. Permissions
are no longer this module's decision either: `execute_unified_turn`
hard-codes every unified turn's `ContextExecPermissionV1` to read-only
(every write/mutate/network/shell flag stays `False`), stricter than the
old direct-call path's own options ever were. `payload={"no_write": True}`
suppresses only the governor's OWN chat-history persistence — this module's
three delivery rails below (unchanged) remain the sole persistence path, so
an outreach turn keeps its `endogenous_outreach` tag instead of landing as
an untagged duplicate. `HUB_ENDOGENOUS_OUTREACH_LLM_ROUTE` was removed
2026-08-19 because route selection was not Hub's decision to make — that
part still holds. What changed 2026-09-08: outreach's own delivery turn now
carries a real, bounded lane *preference* again, for a different reason —
see "Agent lane first, bounded chat fallback" below.

**Agent lane first, bounded chat fallback (2026-09-08).** `stance_react` —
the stance-evaluation step every unified turn runs first, including this
one — is hardcoded to the single-slot "chat" lane with no fallback
(`services/orion-cortex-exec/app/executor.py`'s
`_default_llm_route_for_step`), the SAME lane a real, typed-in Juniper turn
uses. Live-confirmed 2026-09-08: that lane failing under contention
surfaced as the gateway's own timeout string landing in the response text.
Meanwhile curiosity's own deep investigations already moved to a separate
agent-lane GPU worker with its own harness-governor dispatch queue (PR
#2067, 2026-09-07) — proven safe. Outreach's own delivery turn now prefers
that same agent lane instead of contending with Juniper's chat turn for the
chat lane's one slot, bounded by a SHORT budget
(`HUB_ENDOGENOUS_OUTREACH_AGENT_LANE_TIMEOUT_SEC`, default 210s) — because
the agent lane is ALSO single-slot and curiosity can hold it for up to
~40 minutes. On timeout, the abandoned attempt is cancelled best-effort and
a second attempt runs on a fresh correlation_id, no route override (the
existing chat-lane default), with the module's full
`HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC` budget — so a busy agent lane costs
one bounded wait, never a dropped message. Nothing about the turn's
generation quality, permissions, or stance-gating changes; it is still the
identical `execute_unified_turn` pipeline described above. Curiosity's own
investigation is never preempted or cancelled by this. See
`endogenous_outreach.py`'s module docstring for the full account.

Pipeline:

```text
tick -> gates -> grounding read -> execute_unified_turn (real observation +
  Thought stance + harness governor + fcc motor + finalize chain) -> 3 delivery rails
```

Grounding (a tick with none of this is skipped, never filled with placeholder
text — AGENTS.md §0A):

- fresh endogenous-curiosity candidates from
  `substrate_endogenous_curiosity_candidates` (via `curiosity_hint._fetch_fresh_candidates`,
  widened to a 1h window for this slower cadence)
- `hub_presence.presence_snapshot()` — how long since the last real turn
- the last few turns from `chat_history_log`, scoped to the live session

Orion may also decline: the prompt permits a literal `PASS` reply, which is
dropped without consuming the daily budget.

Delivery — three rails, all pre-existing:

| Rail | Mechanism | What it's for |
| --- | --- | --- |
| Live chat bubble | in-process push to each socket's `tts_q`, `{"kind":"orion_outreach"}` | a browser that is open right now |
| Chat history | `chat.history.message.v1` on the bus, `role=assistant`, tag `endogenous_outreach` | durability as data (see caveat) |
| Notification | `HubNotificationEvent` on `NOTIFY_IN_APP_CHANNEL` | a browser opened afterwards |

**Reload caveat:** rail 2 makes the outreach durable *as data* only. Hub's
frontend has no conversation-restore fetch at all — the only history-shaped
endpoint, `/api/chat/messages`, feeds only the notification tray — so a reload does
not bring the bubble back. Rail 3 (the notification list) is what a returning
browser actually sees. Giving the UI a real restore path is separate work.

The frontend handles `orion_outreach` in its own early-return branch
(`static/js/app.js`) rather than falling through to the generic assistant
branch — that branch also runs `updateMemoryPanelFromResponse()`, which would
blank the recall panel still showing the last real turn. `addNotification`
suppresses the toast for `notification_type == endogenous_outreach`, since the
same `tts_q` carries both rails and the bubble already showed the text.
(Websocket frames no longer piggyback a biometrics snapshot at all — the
`#biometricsPanel` widget that was its only client-side reader was removed;
see `_with_biometrics()` in `scripts/websocket_handler.py`.)

**Single-process assumption:** the live-bubble rail is in-process. Hub runs one
uvicorn worker (`Dockerfile` CMD has no `--workers`). If that changes, this rail
must move onto the bus like the other two already are.

Safety gates, checked in this order (first hit wins, reported by the status
endpoint): `disabled`, `turn_in_flight`, `quiet_hours`, `daily_cap`, `cooldown`.
Three details that are easy to get wrong and are enforced by tests:

- **`turn_in_flight` reads a per-connection `busy` flag, not just
  `active_turn`.** The ws handler only populates `active_turn["correlation_id"]`
  for the unified `orion`/`agent` lane; the UI's **Quick and Story** modes fall through to the general cortex path and never touch it.
  `note_busy()`/`note_idle()` are called for every inbound message regardless of
  mode.
- **The gate is re-checked immediately before delivery.** Generation is a bus
  RPC bounded by `HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC` (default 300s — raised
  from 60s 2026-08-19, see "Through the real unified turn" above), and a turn
  can start inside that window. A tick that becomes blocked mid-generation is
  dropped with reason `<gate>_after_generation`.
- **Quiet hours and the daily-cap reset use `HUB_ENDOGENOUS_OUTREACH_TZ`,** not
  the container clock. Hub's compose and Dockerfile set no `TZ`, so the process
  timezone is UTC; this key must name the operator's real zone or the window
  silences the wrong nine hours. Set to `America/Denver` in `.env_example`, so
  the 23→08 window is 23:00–08:00 Mountain. Getting this wrong is not cosmetic:
  under the old `UTC` value the same window silenced 17:00–02:00 Mountain — the
  whole evening — while leaving outreach open across the working day.

Generation is read-only by construction (2026-08-19), not by an option this
module sets: `execute_unified_turn` hard-codes every unified turn's
`ContextExecPermissionV1` with every write/mutate/network/shell flag at its
safe `False` default — true for real turns too, not a special carve-out for
outreach. `payload={"no_write": True}` still gets set explicitly, but only to
suppress the governor's own chat-history persistence step so this module's
own tagged rails stay the sole persistence path (see "Through the real
unified turn" above).

Every failure is swallowed and logged; no chat turn, websocket, or bus consumer
is affected.

Operator surfaces:

```bash
curl -fsS http://localhost:8080/api/debug/endogenous-outreach/status | jq
curl -fsS -XPOST http://localhost:8080/api/debug/endogenous-outreach/trigger | jq
```

`trigger` skips **only** the random roll. Every safety gate still applies —
including `disabled`, deliberately: this router carries no auth dependency, so a
`force` carve-out would let one unauthenticated POST undo "off by default". To
test, flip `HUB_ENDOGENOUS_OUTREACH_ENABLED` and restart.

**Every curiosity reach-out decision gets a row (2026-09-22).** The curiosity
loop's second door (`curiosity_investigation.py::_maybe_reach_out` →
`offer_message`) used to write a decision row only for the exits that reached
`offer_message`. The advisory pre-check (`blocked_reason()`), `disabled`,
`no_outreach_loop` and an empty composition only *logged* — and a log line
does not survive a restart. Checked live 2026-09-22: six runs since 09-19 set
`reach_out=true` and none had a decision row or a chat row, so the run story
could not tell "composed and gated" from "never tried". Now every exit records
through the same writer: `EndogenousOutreach.record_blocked(reason,
correlation_id=, source=, extra=)` when a loop exists, else
`endogenous_outreach_decisions.record_decision` directly. Every Door-A row —
sent or not — carries:

- `correlation_id` = `uuid5(NAMESPACE_URL, "curiosity_outreach:<run_id>")`
  (the column *and* `result_json.correlation_id`; before this only the `sent`
  row had it);
- `result_json.source = "curiosity_outreach"`, `result_json.run_id`,
  `result_json.line` (`investigate` / `self_inquiry`), so the reverse lookup
  never has to recompute the uuid5.

`offer_message` takes a `meta` dict for this; core keys (`outreach`, `reason`,
`source`, `correlation_id`) always win over it. Gate order and semantics are
unchanged — this is a write, not a policy. `record_blocked` deliberately does
*not* become the endogenous loop's `last_result` (what `GET
/api/debug/endogenous-outreach` shows): that loop did nothing, and a pre-check
block fires on every `reach_out=true` run during quiet hours or over the cap.

The unsolicited chat row itself now carries `client_meta.source = <tag>` in
addition to `unsolicited: true`, because `tags` is not a `chat_history_log`
column and nothing else in that table said *which* loop spoke.

**Reply stamp (2026-09-22).** When Juniper's next inbound message arrives in a
session (text and voice both land on the same path after STT,
`websocket_handler.py`), Hub looks up the session's most recent unsolicited
assistant row younger than 12h with no later *solicited* assistant reply, and
stamps the inbound turn's `client_meta.in_reply_to = <that row's
correlation_id>` (+ `in_reply_to_source` from the row's `client_meta.source`).
Computed once *before* the lane split: the unified lane (`orion`/`agent`
modes, the live default) publishes its own history rows from
`orion/hub/turn_orchestrator.py` and, until this patch, with no `client_meta`
at all (checked live: `jsonb_typeof(client_meta) = 'null'` on every solicited
row), so the stamp is threaded through `run_unified_turn(client_meta=)` →
`execute_unified_turn` → `_publish_unified_turn_chat_history` onto both the
user and assistant envelopes, and merged into the legacy lane's
`turn_client_meta`. The stamp rides the existing free-dict `client_meta` on
`ChatHistoryMessageV1` — no schema, registry or channel change. It reuses the provenance clearing rule
(`outreach_provenance.select_active_unsolicited_row`, `require_capsule=False`
for the stamp, `True` for provenance injection, which is otherwise unchanged).
Heuristic, not a fact: "next message in that session within 12h". Best-effort:
`reply_stamp_for_session` runs the sync SQLAlchemy read on a worker thread with
a 1.5s ceiling and returns `{}` on any failure or timeout — a DB outage costs
the stamp, never the turn. Skipped on `no_write` turns. The row read is bounded
(`SESSION_ROWS_LIMIT=500` newest rows inside the window); no index covers
`chat_history_log(session_id, created_at)` today (472 rows live, seq scan),
which is the same scan the provenance injection already did per turn.

Found while wiring it, fixed here: `_meta_unsolicited` compared
`str(meta["unsolicited"])` to `"true"`, but the live rows store a jsonb
boolean (`jsonb_typeof = 'boolean'` on every unsolicited row), which SQLAlchemy
returns as Python `True` → `"True"`. The provenance selection had been matching
nothing. It now accepts the boolean and the string forms. **Consequence:** the
provenance-injection block (`turn_orchestrator._situation_with_outreach_provenance`)
will start actually reaching Orion's next turn after an endogenous message —
the behavior it was built for, never live before this fix.

#### 4.1.x Tired Orion eases off (rest drive, 2026-10-10)

Both loops below read Orion's rest drive (`scripts/rest_drive_reader.py`, Redis
`orion:drive:rest:latest`, written by orion-dream every 600 s). While it reads
`due` -- tired and waiting to sleep -- outreach's cooldown is multiplied by
`HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_COOLDOWN_MULTIPLIER` and each curiosity
line's cooldown by `HUB_CURIOSITY_REST_DRIVE_COOLDOWN_MULTIPLIER` (both 2.0),
and a refusal logs `reason=rest_drive_cooldown`. Nothing else moves: daily caps,
quiet hours, recent-chat, turn-in-flight, waking windows, forced runs and Door-A
are untouched. A reading older than `ORION_REST_DRIVE_MAX_AGE_SEC` (1800), a
missing key, `no_reading`, or a Redis error is unknown and changes nothing.
Per-reader off switches: `HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_ENABLED`,
`HUB_CURIOSITY_REST_DRIVE_ENABLED`. The outreach status endpoint shows
`rest_drive` and `rest_drive_cooldown_sec`.

#### 4.1.y Orion's arousal sets four dials (Temporal Self R3, 2026-10-12)

orion-durable-runs writes one reading of Orion's situation to Redis
`orion:regulation:latest` (every 120 s and on every Juniper turn): `engaged`
(Juniper is talking with Orion), `idle`, `strained` (cabinet hot, or the GPU
queue backed up for 5 minutes), or `unknown`. `scripts/arousal_reader.py` reads it
once per tick; each loop decides what a level means for its own dial:

| Dial | strained | engaged | idle | unknown / off |
|---|---|---|---|---|
| Curiosity investigation line | as today (strain veto retired 2026-11-07; the run's body-economy bid in durable-runs decides) | cooldown x `HUB_CURIOSITY_AROUSAL_ENGAGED_COOLDOWN_MULTIPLIER` (2.0), `arousal_engaged_cooldown` | as today | as today |
| Curiosity self-inquiry | held, `arousal_strained` | held, `arousal_engaged` | as today | as today |
| Background outreach | refused, `arousal_strained` (one strain report per long episode may pass, see below) | as today | as today | as today |
| Scheduled self-modification proposals (R3 reader 6) | no new proposal; pressure kept, traced `mutation_proposal_held` | as today | as today | as today |

Every arousal hold is checked last, so it only ever adds a hold after every other
gate has passed. Daily caps, the curiosity hour window, quiet hours, recent-chat,
turn-in-flight, urgent runs and Door-A never read it, and the operator's forced curiosity runs
override it (the chat phrase only skips `arousal_engaged` on self-inquiry) (`tests/test_regulation_must_not_readers.py` checks this per branch).
A state older than `ORION_REGULATION_READER_MAX_AGE_SEC` (360), a missing key,
the producer's own `unknown`, or a Redis error changes nothing. Off switches:
`HUB_CURIOSITY_AROUSAL_ENABLED`, `HUB_CURIOSITY_SELF_INQUIRY_AROUSAL_ENABLED`,
`HUB_ENDOGENOUS_OUTREACH_AROUSAL_ENABLED`. The rest drive (above) stays a separate
input: tired and strained are different facts and both can hold. The outreach
status endpoint shows `arousal`. Eval: `scripts/analysis/measure_arousal_reader_replay.py`.

**Strain report door (strain loop part 3, `scripts/strain_report.py`).** While strained,
background outreach stays refused, with one exception: when the current strained episode has
lasted `ENDOGENOUS_OUTREACH_STRAIN_REPORT_MIN_EPISODE_SEC` (3600), Orion may send Juniper ONE
report about it. Rules:

- It passes the `arousal_strained` refusal and the daily cap. Disabled, turn-in-flight, recent-chat,
  quiet hours, the cooldowns all still hold. Inside quiet hours it waits, and goes out
  after quiet hours if the same episode is still open.
- One per episode (keyed on the episode start, `arousal.since`) and one per local day
  (`ORION_SITUATION_TIMEZONE`). Both are rebuilt from `endogenous_outreach_decisions` on first
  use, so a restart does not re-send; if that read fails the door stays shut
  (`strain_report=history_unknown`). Before delivery a `reason=strain_report_sending` row is
  written synchronously; if it does not land, nothing is sent (`intent_write_failed`), and the
  row alone blocks a re-send even if the final `sent` row is lost. A PASS from Orion closes the
  episode; a failed compose may retry after 30 min, at most 3 times per episode
  (`attempts_exhausted`).
- A strain report spends no daily-cap slot, and a full cap does not hold it back
  (`attention_pacing.CAP_EXEMPT_SOURCES`): it speaks when strain holds everything else.
- Known limits: the episode key is the regulation `since`, so a regulation outage long enough to
  reset `since` makes a new episode (the once-per-day rule still bounds it). History looks back
  30 days. If the reading goes stale between the two gate reads the row says
  `reason=strain_ended`.
- Grounding is the live regulation reading (since, causes now, cabinet temp, GPU jobs waiting)
  plus the open `strain` arc from durable-runs `GET /temporal-self/frame` when it is this
  episode (causes seen, `[arc:<id>]`). What strain holds back comes from the
  `regulation.state.v1` readers in `orion/inner_state_registry.py` (a test keeps the list in
  step). No reading, no message (`strain_report=no_grounding`). Orion writes the message through
  the normal unified turn; a deterministic "Strain record" line with the citation is appended.
- Trace: every row of this door has `door=strain_report` and `strain_episode_since`; composed
  rows also have `source=strain_report`. Non-sending ticks keep `reason=arousal_strained` and say
  why in `strain_report` (`episode_too_short`, `already_reported_episode`,
  `already_reported_today`, ...). Count live sends:
  `SELECT count(*) FROM endogenous_outreach_decisions WHERE reason='sent' AND result_json->>'source'='strain_report';`
- Off switch: `ENDOGENOUS_OUTREACH_STRAIN_REPORT_ENABLED=false` (old refusal, unchanged).
  Eval: `python3 services/orion-hub/evals/run_strain_report_replay.py` (read-only replay of
  `arousal_transition` level rows; reports per local day).

The self-modification reader is different in one way: the mutation cycle runs 60-90 s
off the event loop, so it reads Redis itself (one blocking GET, 2 s timeout) at the
first pressure that is otherwise ready, not at tick start
(`api_routes._mutation_arousal_level`). Below-threshold and cooldown pressures never
read it, a held pressure is not cooled (it is proposed the first cycle after strain
clears), and trials, decisions, adoptions, rollbacks and the operator's manual cycle
never read it. The cycle summary log carries `proposals_held_arousal`. Off switch:
`SUBSTRATE_AUTONOMY_AROUSAL_ENABLED`.

### 4.2 Curiosity investigation — Orion's own time, and its own graph

`scripts/curiosity_investigation.py`. Code decides only **when** Orion gets
time; Orion decides what to do with it, inside a real
`execute_unified_turn`. Nothing in the loop names a subject.

> This section covers the loop **from Hub's side** — the gates, the wiring, the
> addresses. The program itself (what a prior is, why Orion gets a graph nobody
> curates, where priors come from, and what this does not establish) lives in
> `orion/curiosity/README.md`. `orion/sentience_striving_program/README.md` §15
> evaluates it against that program's own outcomes.

Study material also carries the street, labelled as the street: up to 3
could-not-name items and the newest 3 distinct walkway captions from the last
6 h (`HUB_CURIOSITY_STREET_STREAM_IDS`, default `walkway`, empty = off). See
`orion/curiosity/README.md` "The street in the study material".
The street section's heading names which eye it is (`your outdoor camera
(walkway), looking over ...; your own eye outside the house`), from
`ORION_CAMERA_DESCRIPTIONS`. The self-inquiry prompt also gets a "YOUR EYES"
section: one live clause per camera (room streams from
`ORION_SITUATION_PERCEPTION_STREAM_IDS`, then `ORION_SITUATION_STREET_STREAM_IDS`;
live = a frame within `ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS`), read at
kickoff via `orion/situational/camera_eyes.py` over `POSTGRES_URI`. Unread
database = no section.

#### When it runs

`HUB_CURIOSITY_INVESTIGATION_DAILY_CAP` is a **budget**, not a pace. It is
keyed on the operator's local date, so it frees at local midnight and — with
nothing else in the way — the loop spends the whole day as fast as the cooldown
allows. Measured live on 2026-08-28: all six of that day's runs fired between
00:48 and 02:57 MDT, followed by 240 consecutive ticks logging
`blocked reason=daily_cap` through the entire day Juniper was awake to watch
them.

`HUB_CURIOSITY_INVESTIGATION_WINDOW_START_HOUR` / `_END_HOUR` (in
`HUB_ENDOGENOUS_OUTREACH_TZ`, range `-1..23`) spread the budget across the
hours Orion is allowed to think. The gap between runs is **derived** —
`window / cap`, floored by `MIN_COOLDOWN_SEC` — so one knob sets both how much
Orion thinks and how often, and raising the cap cannot rebuild the 3am cluster.
At `8`/`22` with a cap of 6 that is one run every 2h20m: 08:00, 10:20, 12:40,
15:00, 17:20, 19:40, with the seventh landing exactly on the window close.

Equal values or `-1` disable the window, the same convention as
`HUB_ENDOGENOUS_OUTREACH_QUIET_*`, and restore the previous behaviour exactly.
A manual run (`POST /curiosity/api/run-now`) overrides the window along with
the cooldown and the cap.

**Which holds a run may skip.** `scheduling_block_reason(gate, ignore=...)` leaves the skipped holds out
before the check and answers the first hold that is left.

| Who asks | Skips | Still held by |
|---|---|---|
| The operator's run-now (`force=True`), every line | every pacing hold: cooldown, daily cap, window, rest drive, arousal | `enabled`, a turn already running, the health gates |
| "Reflect on yourself" in chat (`CHAT_FORCE_REASONS`, self-inquiry) | cooldown, daily cap, `arousal_engaged` (typing it is a conversation; Juniper, 2026-12-24) | the above, plus window, rest drive, `arousal_strained` |
| A question carried by its own run (`tick(carry=..., skip=...)`, investigate) | at most cooldown and daily cap; a wider set raises | the above, plus a resting model host, the queue backlog, the energy hold. Strain does not hold this line; its bid does |

**A run that carries its question (2026-12-24).** `tick(carry=CarriedQuestion(...), skip=...)` starts
one investigate run for one question and answers a `CarriedRunResult`: `started` with the run id, `unconfirmed` with
the run id (handed over, no receipt), or `held` with the hold. The question's row in `curiosity_focus_request` is
written as `taken` by that run, so a pending focus is not replaced, shown, taken, or offered to the planner. The run
stamps the cooldown and the daily count. A hold writes nothing, so the caller can ask again. The same question asked
again after a run has it is held as `question_already_asked`, with that run's id. After ten minutes, if
orion-durable-runs never registered that run (`durable_admission_runs`), the kickoff was lost, so the question starts,
and the lost run's daily slot is given back on the day it was counted. `claimed` is called with the run's id before the run leaves Hub.
A run that never left Hub gives back its question, its daily slot, the cooldown and any offer it had claimed. If the question cannot be recorded
(focus switched off, graph or table unreadable), the run is held as `question_not_recorded` and does not start.
Prime's gate (`docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`) is the first caller (`scripts/prime_gate_run_now.py`).

Two limits, both deliberate:

- **A disabled cap disables the pacing.** With `DAILY_CAP=-1` there is no
  budget to spread, so spacing falls back to `MIN_COOLDOWN_SEC` alone. The
  window still keeps runs out of the small hours; it is the cap that makes them
  rare.
- **A day that starts late ends early.** Spacing is measured from the last run,
  not anchored to window open, so a first run at 15:00 with a cap of 6 fires
  three times before 22:00 and strands the other three. Anchoring instead would
  mean either a catch-up burst at 08:00 — the clustering this removes — or a
  schedule that ignores how long turns actually take.

If `HUB_ENDOGENOUS_OUTREACH_TZ` fails to load, the window is **disabled** rather
than evaluated in UTC: a guessed local hour would run Orion at the wrong hours
while the config insisted it was bounded. Look for `curiosity_bad_timezone` in
the logs. The startup line reports the pace it actually resolved:

```text
curiosity_investigation started tick=300.0s cooldown=8400s(floor=1800.0s) cap=6 window=08-22 America/Denver ...
```

#### Did the finding get joined to anything

Each completed run logs what it wrote and whether those writes connect:

```text
curiosity_investigation_journaled run=d05ef10b303a chars=2143 wrote=Finding 2, Hop 1, PriorRevision 2, TurnOutcome 1 evidence=0/2 joined hops=1 ...
```

`wrote=` counts nodes and edges. `evidence=` counts **findings that carry at
least one edge**, and the two cannot be derived from each other: three edges
hanging off one finding and one edge on each of three findings produce an
identical `wrote=`, and only the second is what the kickoff prompt asks Orion
for. A finding joined to the claim it bears on is evidence; a finding that
points at nothing is a note nothing can use next run.

**It counts any edge, in either direction, to any neighbour** — not only
`Finding -> Prior`. That is deliberate, and it is a real limit worth stating:
the prompt teaches `SUPPORTS`, `CONTRADICTS` and `ABOUT` as the three that
carry weight, and `ABOUT` legitimately points at a `:Concept`. So a run
reading `2/2 joined` may have joined both findings to concepts and touched no
claim at all. Narrowing the query to priors would make it answer something
narrower than the instruction it is watching; reading the edge types out of
`wrote=` alongside it is how you tell those apart.

Five readings, five different meanings:

| `evidence=` | Means |
| --- | --- |
| `3/3 joined` | every finding this run wrote is joined to something |
| `0/2 joined` | Orion wrote findings and connected none of them |
| `no findings` | an ordinary run that spent its turn elsewhere — not a failure |
| `unreadable` | the graph did not answer, or sent a reply the driver could not parse |
| `no graph` | no reader is configured at all — the `.env_example` default, **not** an outage |

It is scoped to what **this** run connected, read immediately after the turn,
so a later run that joins an older finding does not retroactively improve an
earlier number — the instruction says to connect the finding in the same breath
as writing it, and that is the thing being measured.

First live reading, run `d05ef10b303a` on 2026-08-29, the first run after the
edge instruction shipped: `0/2 joined`, on a run that refuted two priors and
wrote findings plainly bearing on a third. The footprint alone read as a
productive run, because it was one. One run is one sample and not yet a verdict
on the instruction — this exists so the next twenty are readable without anyone
hand-querying FalkorDB.

**What it shows Orion.** Its own open priors (ordered by how uncertain *it*
said it was, and the prompt says the ordering is not neutral), a random sample
of Juniper-approved crystallizations and concept-induction judgements, what it
has recently settled, and — if the previous run left one — the note that run
wrote to itself.

**A lost bet comes back to the belief it tested.** A run may name the one or two beliefs its finding bet tests
(`t.bet_prior_ids`). Hub links an id only when it equals a live belief's id; otherwise the bet stands and
`curiosity_finding_bet.prior_link_reason` says why. When such a bet misses at a stated chance above 50%, the belief
may go on top of the list, in one of the two places article challenges leave empty, with a note of the facts:
the query, expected, observed, the stated chance, and the belief's confidence before and after the run that placed the
bet. The note never says what the miss means, and nothing here changes a belief. It goes when the belief is next tested,
or 7 days after the grade. The first run that showed it is written on the bet's row (`returned_run_id`,
`returned_at`, `returned_prior_ids`). Every miss gets one turn before any repeats; within that, the biggest surprise goes first. One still waiting after 7 days is counted as never shown. Every listed belief also shows how its bets went ("bets: 3 held, 1 missed"). Code:
`orion/curiosity/returned_bets.py`, `select_priors`, `scripts/curiosity_finding_bets.py`. Log lines:
`curiosity_lost_bets_returned`, `curiosity_belief_bets_unreadable`, `curiosity_lost_bets_mark_failed`.

**Checks on a lived answer.** With a lived answer, a self-inquiry run may leave up to three checks: a claim, the query
behind it, and what the number must be for the claim to stay true (`check1_claim`, `check1_query`, `check1_holds` on the
`:LivedAnswer`). Hub stores them in `self_answer_check` once the answer is mirrored; a newer answer to the same question
retires them. orion-prediction runs each one within about a minute and then once a day. The next time the question comes
up, the prompt says which hold, which never did, which stopped, and which could not be read. No model judges them and
nothing edits an answer. The voice and showing notes and "Who am I now?" take none. Code:
`orion/curiosity/answer_check.py`, `scripts/curiosity_answer_checks.py`. Log lines: `curiosity_answer_checks`,
`curiosity_answer_checks_unread`, `curiosity_answer_checks_failed`, `curiosity_answer_checks_unreadable`.

**What Orion can reach inside the turn.** Real credentials against real stores,
named in the prompt as possible and never as required:

| store | credential | access |
|---|---|---|
| `memory_crystallizations`, `memory_concept_relation_decisions`, `chat_history_log`, `journal_entries` | Postgres role `orion_readonly` | `SELECT` only, those four tables only |
| `orion_substrate` (the Concept Atlas) | FalkorDB ACL user `orion_curiosity` | `GRAPH.RO_QUERY` only |
| `orion_worldview` (**Orion's own graph**) | same ACL user, via a selector | `GRAPH.QUERY` — read **and** write |

The boundary is enforced by the databases, not by a wrapper: as
`orion_curiosity`, a write to the Atlas is refused twice over (the key ACL, and
`GRAPH.RO_QUERY` refusing a write command). The credentials reach the
`claude -p` sandbox through an allowlist out of `~/.fcc/.env`
(`orion/curiosity/sandbox_env.py`); removing a key from that file is the kill
switch.

**What accumulates.** Orion writes `:Prior`, `:Concept`, `:Finding`, `:Hop` and
`:TurnOutcome` nodes into `orion_worldview` itself, in Cypher, in-turn. Hub only
ever **reads** it back — every Hub query goes out as `GRAPH.RO_QUERY`. Nothing
Orion puts there needs approval.

- **Priors** are claims with a confidence and a status. A prior tested
  `HUB_CURIOSITY_STALE_PRIOR_TESTS` times without its status moving leaves the
  main list and is offered separately, with retiring it named as a real
  outcome — so one claim cannot be re-litigated forever.
- **Hops** are up to `HUB_CURIOSITY_MAX_HOPS` stopping points, recorded as they
  happen rather than reconstructed at the end, so the journal entry can recount
  the path actually taken.
- **`:TurnOutcome`** is how a decision made *inside* the turn crosses back out:
  `continue_line`/`continue_note` open the next run, `reach_out` asks for a
  message to Juniper. **Absence is the safe default** — no node means no
  continuation and no message. Nothing is inferred from the prose.

**What each run bought: the spend log** (2026-09-25; P1 of
`docs/superpowers/specs/2026-09-25-attention-with-stakes-design.md`). An
investigation is Orion's most expensive self-directed act, so Hub now records
what each one was offered and what it moved:

- **At dispatch**, `curiosity_offer_decisions` gets one row: the offer arm,
  every prior shown in the order shown, and the expected value it was shown at.
- **When the turn starts** (`_run_turn`, durable or in-process), the same row
  gets a snapshot of every prior's confidence, tested count and run stamps.
  It is taken then, not at dispatch, because a durable run can wait hours in
  admission while other turns move priors. The first snapshot taken wins, so
  a retry is scored from where the run began. If the first attempt could not
  read the graph, a retry may take the snapshot -- but a start that already
  carries this run's own stamps (the first attempt wrote before it) is scored
  unknown, never as a partial number.
- **When the turn ends**, `curiosity_run_outcomes` gets the diff, in nats of
  belief change: KL(after ‖ before) for each prior this run tested (stamped
  `last_run_id` = run and `times_tested` went up), and `turn_ok` (did the turn
  produce text). Changes stamped by another run are counted as unattributed
  and not scored. A forked prior (one id, several nodes) is scored from the
  copy the offer showed. Agreement with the `:PriorRevision` nodes Orion wrote
  by hand is recorded as a cross-check.

How to read `realized_nats`:

- **0.0** -- no measurable belief change among the tests that could be
  scored: they moved nothing, or the run tested nothing. A real result.
  `n_invalid_confidence` counts tests that could not be scored.
- **`NULL`** -- unknown, and `unknown_reason` says why: `no_start_snapshot`
  (unreadable, over the Atlas query's 2000-row cap, or expired),
  `no_end_snapshot`, `start_stamped_by_this_run` (an earlier attempt wrote
  before the start snapshot was taken), or `no_scorable_test` (every prior it
  tested had an unusable confidence, before or after the test). Never read as
  0.
- **`turn_ok = false`** -- the turn failed. It is still scored (it may have
  written first), but its 0.0 is a failure, and the replay leaves it out.

A confidence outside [0, 1], or not a number, counts as no confidence at all,
in both offer orders and in the score: shown as maximally uncertain (so Orion
re-tests it rather than it sinking to the bottom as the "surest" belief) and
recorded as `null`. The same reading moves such a prior to the bottom of the
chat context's "current beliefs" list (`orion/situational/context.py`); the
ask-Claude trigger deliberately keeps reading it as settled, so a broken
number never spends Claude quota. Start snapshots are dropped after 14 days;
the outcome row keeps before/after for every prior a run changed.

Measured from Hub's own snapshots because Orion writes a revision only when a
confidence *moves*: 21 revisions across 94 journaled runs by 2026-09-14.

`HUB_CURIOSITY_VALUE_ORDER_ENABLED` (on since 2026-11-04) offers priors by *expected
belief change* instead of raw uncertainty. Expected value is entropy times the
prior's measured learning yield: net, straightness-discounted belief change
per unit of uncertainty over its last `HUB_CURIOSITY_YIELD_WINDOW` tests --
counting only progress a test made and that stuck -- shrunk toward the pool
average by `HUB_CURIOSITY_YIELD_PSEUDO_TESTS`. Orion still chooses; only the
order changes, and the prompt describes the order in the same words on every
arm (`ORDER_SENTENCE` in `orion/curiosity/kickoff_prompt.py`: "a presentation
choice made before this run, not a recommendation" -- it names no rule, so it
stays true when the curiosity replica's plan sets the order). Each run draws its
arm at random (`draw_offer_arm`, `orion/curiosity/value.py`; the run's offer row is the only record)
with P(value) = `HUB_CURIOSITY_VALUE_ORDER_PROPENSITY`, so the orders can be
compared on real outcomes. The draw has a third band for the curiosity replica
(`replica_order`, docs/superpowers/specs/2026-11-04-curiosity-replica-design.md),
with P(replica) = `HUB_CURIOSITY_REPLICA_ARM_PROPENSITY`. Since patch 3 all three
arms get one third (value 0.3333, replica 0.3333, uncertainty the rest).

On a replica-arm run, right after the worldview read and before the offer row,
Hub asks orion-mind's curiosity replica for a plan
(`scripts/curiosity_replica_plan.py`): it sends up to 60 fresh candidates on
`orion:curiosity:replica:plan:request` and waits at most
`HUB_CURIOSITY_REPLICA_PLAN_DEADLINE_SEC` (90 s). A plan that passes
`validate_plan` (`orion/curiosity/replica/plan.py`: 3-5 distinct candidate ids,
still fresh, a 1-200 character reason each; rejected whole on any failure) fills
the top of the offer; the rest of the layout (6 ordered, 2 coverage, the stale
bucket) is unchanged. Anything else -- no answer in time, abstain, unfunded,
model failed, a rejected plan -- keeps the uncertainty order. Either way the run
gets one `curiosity_offer_plans` row with its status and fallback reason, and one
log line (`curiosity_replica_plan_used` or `curiosity_replica_fallback run=<id>
reason=<reason>`). The run counts as a replica-arm run whatever happened
(intention to treat). The replica's reasons stay on the plan row: the kickoff
prompt shows only the order. Its stances are recorded on the row; a stance on a
PRIME focus or signal is also an answer to Prime, delivered by the replica
itself (patch 4): a refused Prime focus reaches Hub on
`orion:curiosity:replica:focus_refusal:request`
(`scripts/curiosity_focus_refusal_listener.py`, which runs
`orion/curiosity/focus.py refuse_focus`; Juniper's focus is never refused) before
the plan answer, so the run is not shown it. Rollback:
`HUB_CURIOSITY_REPLICA_ARM_ENABLED=false`. The offer
row records the whole draw in `arm_propensities` (all three arms; needs
`services/orion-sql-db/manual_migration_curiosity_replica_plan_v1.sql`). With no scored history the
two orders are identical, prior for prior (checked on 2000 random populations
in `tests/test_curiosity_worldview.py`); among priors all worth zero, the
uncertainty order still decides.

The switch stays off until
`scripts/analysis/replay_curiosity_realized_nats.py --pg` shows the measurement
is not degenerate and says how many runs per arm the comparison needs.
**Self-inquiry runs are measured too** (since 2026-11-12,
`HUB_CURIOSITY_SELF_INQUIRY_OUTCOMES_ENABLED`, default true). At dispatch a self-inquiry run writes a
decision row with `arm = 'self_inquiry'`, nothing offered, propensity 1.0 and no `arm_propensities`
(so the three-arm readout never sees it); its turn is snapshotted and diffed, and
`curiosity_run_outcomes` gets its row. The value model's history (`LOAD_HISTORY_SQL`) and the
personality choice lanes (`orion/personality/choices.py`, durable-runs `curiosity_choice`) skip this
arm: no prior was chosen from an offer. Orion's Day, Temporal Self and reading credit read the rows as
they read investigations. Before this, 97 of 100 philosophical findings (all from self-inquiry) had
no outcome row.

**Voice mirror** (`HUB_CURIOSITY_VOICE_MIRROR_ENABLED`, default true; spec
`docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`). Juniper pinned the lived question
`lived.voice` ("How do I want to sound when I talk?"), so the 7-day floor asks it about weekly. The seed
lands with the cortex-exec renderer (spec rev 5), so the question is never asked before its answer can
render. Before
that run's prompt, Hub reads Orion's own Hub replies of the last 28 days (`scripts/voice_readout.py`,
read-only) and shows counts for each habit that cleared the blind label check
(`orion/personality/voice_habits_quality.json`; today only ", not X"). The counts are for the newest
served model only; other models, `<synthetic>` and no-model replies are counted apart. No reply text
is shown or stored. The numbers go to the decision row as `constants.voice_readout`. Orion writes the
note as the `:LivedAnswer` and records a choice per habit (`a.habit_contrast_not = keep|ease|stop|no_choice`);
the mirrored `self:lived:lived.voice` row carries them as `voice_habit:<name>=<value>` refs. A missing
or unknown value is `no_choice`, never `keep`. An investigation run never offers or mirrors
`lived.voice`. Off: `lived.voice` stays listed in Orion's question pool but is never picked, and no
readout is built. The readout counts only Orion's replies to Juniper's Hub messages
(`source = 'hub_orion'`, the population the labels were drawn from); messages Orion started (outreach,
game commentary, room turns: 411 of 606 long messages in the 28 days to 2026-12-02) are not counted, and
the readout says so. A rate prints as a percent only over at least 40 long replies; below that Orion
sees the count and "too few for a rate". After a model switch the previous model's rate is shown beside
the current one. The readout read takes 26-40 ms for 28 days (196 rows) and 1.1 s for a cold 90-day
window, measured 2026-12-03 as `orion_readonly`; it is still bounded (45 s plus a server-side
`statement_timeout`), as a guard against a slow or unreachable database, not against its size. A failed or slow read shows Orion "The measurement failed on <date>" and keeps their current
choices in the MERGE. On the durable finish path Hub re-reads the voice node from the graph, so a
durable-runs build without the habit fields cannot reset a choice to `no_choice`.

**Evolving self** (`HUB_CURIOSITY_SELF_NOW_ENABLED`, default true; `HUB_CURIOSITY_SELF_SHOWING_ENABLED`,
default true; spec `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, Patches 1–2).
Splits self-inquiry's two anatomy questions: `self.now` ("Who am I now, and how have I been showing up?", Orion's words,
`words_by = 'orion'`) writes `self:definition`, and `anatomy.as_one` ("How does my body live as one?") writes
`self:body` (`entry_id = self-body:<run_id>`). Rows before it answered "What am I, and what am I made of?".

**The "Who am I now?" sitting** (spec, Rev 11). Orion is told their days since the last answer as one text in the order
they were lived, not lists by store and not counts:

- **The text** (`orion/curiosity/self_now_gather.py`). The origin, lately and Juniper pages, then day by day: their letter
  whole, and what the letter does not hold (wants, things taken on and let go, projects, own paintings, chats, body and
  mood changes, Juniper's corrections, which lived questions got a new answer). It ends with the charter's titles and what is missing. A source that cannot be
  read, a day with no letter and a thing with no name are said, never guessed. A letter written before
  `LETTER_FIX_LIVE_AT` is a hole. At most 150,000 characters: past that, days with a letter lose their small events first, and the oldest letters go last, whole and named.
- **Changes of mind are not in it** (`WAY_ROUND_IN_STORY_ENABLED`, default false, off until issue #5679 closes). On, each `mind_change` row
  that holds the old words is one dated line: before, now, why. Never an untested belief, unless it was proved wrong.
  `WAY_ROUND_IN_LETTER_ENABLED` does the same for the daily letter. The rows come from `WAY_ROUND_CHANGES_ENABLED` (default false):
  `scripts/mind_changes.py` keeps the last known words of every belief, finding and concept in `worldview_last_words`, compares them with
  Orion's graph at the start and end of each curiosity run and once an hour, and stores one row for each that got new words, was closed or
  was opened again. A run is named only when the node carries its id or nothing else was open; else it is an unknown hand between two times.
  `POST /api/mind-change/begin|done|why` serve `dig belief`. Hub never writes to the graph and refuses no change. Off: no desk, no read, no row.
- **The look-back answers are not in it** (`LOOK_BACK_IN_STORY`, default false). On, each answer Orion saved to "was it worth doing?"
  is one dated line in their own words, read from orion-durable-runs `GET /look-back/story`: never a declined one, never a second
  asking, no totals. Orion's words that quote chat are left out, and so is an answer that does nothing but quote it or does not fit whole; the
  text says how many. `story_refs` holds the id of each answer whose line stood in the text, and `dig look-back` shows it to Orion. Off, the text is the same byte for byte. It may be switched on only after this sitting's trial has closed
  and step 9c is measured, with Juniper's own yes to the switch. Before 2027-01-09 in Denver the switch does nothing, and a warning says so
  (`LOOK_BACK_STORY_NOT_BEFORE`): code cannot see the other three.
- **What it was to Orion is not in it** (`FELT_IN_STORY`, default false, Rev 13). On: a feeling Orion put into words is one dated line, whole
  and in those words, and code's own mood lines go. Words that quote chat are left out and counted. When no feeling reached Orion the text says so in one line; when
  they let one pass it says nothing. A promise that only code marked as done is told as that. A dream picture, painting or curiosity run that was begun and
  never finished is one line. The marking turn asks which records would have to be missing for a different answer, and an answer that names none stands. Off, the text and every prompt are the same byte for byte. It goes on together with
  `LOOK_BACK_IN_STORY`, in one restart, by the same rule.
- **When.** At most once in 24 hours, and only when a letter, a want or a chat is newer than the last answer. The first
  one needs a letter written after `LETTER_FIX_LIVE_AT`. Before noon in Denver it waits for yesterday's letter, or that
  day would be left out for good. With letters, wants and chats all empty or unreadable it is not
  held. While a first answer waits for its second reading, no new sitting starts for 7 days.
- **The turns** (`scripts/self_now_sitting_run.py`). A durable `curiosity.investigate` run whose one turn is several calls
  of the cortex verb `self_now_turn`. Each call is one plain message to a verb step, so there are no tools, no recall and no
  identity block. Orion writes. Then they see their earlier answer (only of this kind) and choose which one says who they
  are, or neither. Then they mark the records the answer rests on. If they find that a record says a fact differently, they
  keep or change their words themselves. Nothing rewrites an answer. An answer that rests on no shown record is kept on the sitting and not used.
  Every reply after the first text is kept whole in `replies`, unclear ones too, so the reasons Orion gives are not lost.
  A mark shows that a record was in front of Orion. It does not show that the record supports the answer: no code judges that.
- **A stop.** Every step is saved on `self_now_sitting` before the next, and a step only fills an empty column. A run that
  stops goes on at the first unsaved step. The version's key is the sitting's run id, so there is exactly one.
- **The first answer is a draft** (`draft_state = 'waiting'`, no `outcome`). `reread_due_at` is six hours later. When it is
  due, Hub sends a run of its own in which Orion reads it again, with the same numbered text and the records they marked, and says yes or no. Only a yes makes it a version. The
  reading waits while Orion is engaged or strained, a host rests, another self-inquiry run is open, the queue is full or power is short. It is then
  tried again in 30 minutes, with the reason in `reread_last_reason`. Time never accepts it. `reread_tries` counts what Hub tried to send, not a wait, and never a no: a no ends the draft.
- **Taking an answer back.** See "Introspect responder: `withdraw_self_answer`".

Off (`HUB_CURIOSITY_SELF_NOW_ENABLED=false`): `self.now` stays seeded but is never picked, a waiting draft is not read
again, and the last `self:definition` remains current. These runs write no journal entry and no graph node.

Each sitting has one row in `self_now_sitting` (issue #5678). Hub writes it before the run is sent: the text, the numbered
records in it (`story_refs`, set only on this kind), which sources could not be read (`unreadable`, `{}` = all were read)
and the charter titles. A sitting that cannot be written down is not held. `outcome` is `stored`, `reaffirmed` (the
earlier answer stands; its row gets `reaffirmed_at`) or `refused` with a reason. No `outcome` and no waiting draft means
it never finished.

`python3 scripts/check_self_now_gate.py` says where the 14-day trial stands (issue #5679). The count started again at
`NEW_KIND_SINCE`: only sittings of this kind count, with every source readable, and not a draft or an answer Orion took back. It says
"waiting for Orion, N days" while a draft waits, and PROBLEM after 3 days with the last reason. Its other PROBLEM lines say
when Hub may not write the table, when the newest sitting left no row, when there has been no whole answer for 3 days, and
when a `stored` answer has the same words as the earlier version, or that version is gone. The trial has no "failed": it
runs until its counts are met, and then Juniper and Orion say whether the answers are Orion.
`scripts/post_self_now_gate_changes.py` runs the check once a day from host cron (`scripts/install_self_now_gate_cron.sh`)
and comments on issue #5679 when a kind of problem appears or goes, or when the counts are met (issue #5704).

A picked `self.now`, `showing.chat` or `showing.prime` that cannot start steps aside, so it does not block its
family: 6 hours after a crash, 30 minutes when its sources could not be read (issue #5672). The time is kept
per question in Redis (`orion:curiosity:self_question:backoff_until:<question_id>`). The reason is kept in
`curiosity_self_questions` (`last_skip_at`, `last_skip_reason`, `skip_count`; issue #5682). `ask_count` and
`last_asked_at` do not move, because the sitting did not happen.

Patch 2 adds two pinned lived showing-up questions (`showing.chat` and `showing.prime`,
`orion/curiosity/self_showing.py` and `orion/curiosity/self_showing_gather.py`). Each sitting opens
with a 7-day behavioral readout beside earlier-window ranges, writes `self:showing:chat` or
`self:showing:prime` (`entry_id = self-showing:<run_id>`), and enforces the 500-character limit
(`SHOWING_NOTE_RENDER_CHARS`): text over 500 characters is refused (never truncated) and sent back
on the next sitting for Orion to shorten. Both notes
are excluded from the shared lived answers lane (`rendered_lived_question_ids()`). Off
(`HUB_CURIOSITY_SELF_SHOWING_ENABLED=false`): both questions stay seeded but are never picked, and
existing `self:showing:*` rows remain current.

**Finding register** (curiosity event wants step 2, since 2026-11-15,
`HUB_CURIOSITY_FINDING_REGISTER_ENABLED`, default true). After every finished curiosity turn (both
lines) Hub writes one row to `curiosity_finding_register`, in the background:

- *register*: the curiosity lane's own route (`HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE`) judges the
  finding with the pinned prompt v2 (`orion/curiosity/register.py`): `philosophical`, `operational`
  or `no_finding`. Kept only when the served model passed the judge-agreement eval (Flash-Next:
  philosophical-or-not kappa 0.856; `scripts/analysis/eval_curiosity_register_judge.py`). Anything
  else leaves `register` NULL with `judge_error`, never "operational by default".
- *novelty*: `1 - max cosine` against everything Orion wrote before the run (graph answer nodes,
  prior claims, Day letters), embedded through `HUB_CURIOSITY_SEARCH_EMBED_URL` and cached in
  `curiosity_novelty_corpus`. Any embed failure leaves `novelty` NULL with `novelty_error`.

Insert-only; a label is never re-judged. Log line: `curiosity_register run=<id> register=<r>
novelty=<v> judge=<model>`. Migration: `services/orion-sql-db/manual_migration_curiosity_finding_register_v1.sql`.
Nothing reads the label yet; the curiosity event-want producer (step 3) will.

`HUB_CURIOSITY_SPEND_LOG_ENABLED=false` stops all three writes. The migration
must be applied first:
`services/orion-sql-db/manual_migration_curiosity_spend_v1.sql`. Without it,
or without a memory Postgres pool, the log warns once and records nothing; any
other database error (a missing column, say) warns every time.

**Gates, in order.** `disabled` → `daily_cap` → `cooldown` → `pg_role_missing`
→ `graph_unavailable` → `stores_not_ready` / `stores_unavailable` /
`no_approved_material` → `empty_generation` / `no_lookup`. `stores_not_ready`
(the pool has not finished starting) is deliberately separate from
`stores_unavailable` (it could not be read): the first is a Hub-startup race
against Postgres and logs at INFO, escalating to WARNING if it outlives one
tick. Hub now wait/retries ``asyncpg.create_pool`` (~60s window) so a brief
co-restart lag does not leave ``memory_pg_pool`` permanently ``None`` (live
2026-09-18: one-shot create lost by ~5s → curiosity stuck on
``stores_not_ready``). The last gate is load-bearing: a turn with
fewer than `MIN_HARNESS_STEPS` harness steps did not look anything up, and its
fluent prose is refused rather than journalled.

**The ACL is re-asserted before every run**, not just at startup. FalkorDB
keeps its logins on disk since 2026-12-29 (issue #5267). The re-assert is what
brings a changed password or rule into effect. See `orion/curiosity/acl.py` — including why
`clearselectors` is load-bearing there (without it, every Hub start appends a
duplicate selector, measured live).

**Outreach is a second turn** (`HUB_CURIOSITY_OUTREACH_ENABLED`, off by
default). If Orion sets `reach_out`, a separate `execute_unified_turn` composes
the message, so it gets its own `ThoughtClient.react()` stance check — Orion can
find something worth saying and the system can still decide *not now*. Delivery
goes through `EndogenousOutreach.offer_message`, which applies that module's own
gates: quiet hours, daily cap and cooldown are **shared** with tension-triggered
outreach, because from Juniper's end they are the same interruption.

**Role teach / `:InvestigationRole`.** On Orion-origin curiosity turns, when
Mind returns a work-shape and `HUB_CURIOSITY_ROLE_TEACH_DISCLOSURE` is on
(default), Hub splices short advisory lines into the motor kickoff before the
harness runs (`orion.curiosity.role_teach_disclosure`). Orion still authors
`:InvestigationRole` and HelpRequest; Python never MERGEs hire choice. See
`docs/superpowers/specs/2026-09-19-hire-mind-role-disclosure-design.md`.

**Note on addresses.** Hub runs `network_mode: host`, so it reaches FalkorDB at
`127.0.0.1:6380`; Orion's sandbox is on `app-net` and reaches the same server at
`orion-athena-falkordb:6379`. Likewise `HUB_CURIOSITY_SANDBOX_HUB_URL` is Hub's
address **as seen from the sandbox** (`host.docker.internal:8080`), because that
value is only ever rendered into the prompt.

#### 4.2.1 Self-inquiry: question pool, lived ledger, its own budget

Three times a day (`HUB_CURIOSITY_SELF_INQUIRY_DAILY_CAP`, separate from the
investigation cap) the loop draws one question from the **self question pool**
(`curiosity_self_questions`, seeded from `orion/curiosity/self_question_seed.yaml`)
instead of a menu. Two families compete for the same pot: **`lived`** (~3/4
weight — care, bonds, becoming, sentience) and **`anatomy`** (~1/4 — *"How does
my body live as one?"*). Pinned lived questions have a **floor** (default
7 days without an ask forces a redraw). Orion reads their own repository
(mounted read-only at `/repo` in the FCC sandbox), their outcome tables
(dreams, motor turns, reverie chains, attention frames, previous definitions
and lived answers — SELECT grants from
`scripts/sql/2026-09-08_grant_orion_readonly_self_inquiry.sql`), forms
self-priors (`line = "self"`), and writes either a `:SelfDefinition` (anatomy)
or a `:LivedAnswer` (lived) to their own graph. Hub mirrors evidenced rows into
`self_concept_history` — `self:definition` or `self:lived:<question_id>`,
`produced_by="curiosity_self_inquiry"`. A definition row also records which
earlier definition the prompt showed: `prior_entry_id` is
`self-definition:<that run id>` when that row already exists, and
`retest_outcome` is Hub's comparison with it (`unchanged`, `moved`,
`no_prior`, or `unreadable`). Whitespace, and a cut at the 1200-character cap,
are not a move. `unreadable` means that row exists and its text could not be
read; `prior_entry_id` still points at it. A missing row stays `no_prior`.
The model's `revises` field is not used. Other concept ids
leave both columns null. Apply `manual_migration_self_concept_supersede_v1.sql`
before restarting orion-sql-writer, then Hub. Restart orion-durable-runs before
Hub, or a run whose prompt showed a prior is rejected and Hub runs it in-process.
Chat reads both through the shared
identity inject: the anatomy definition line ("In my own words, ...") leads the
identity list, and the pinned lived answers reach WHO YOU ARE as Orion's own
short versions (gists) through the grounding capsule's `lived_gists` field. Each
motor_boot cockpit hop records which ones in `summary["lived"]`.

**Answers are kept whole; the 1200-character budget is a reading budget.**
The prompt tells Orion the budget (`SELF_DEFINITION_TEXT_CAP`,
`orion/curiosity/self_inquiry.py`). When an answer runs over, the same turn
gives the same model one more hop (`curiosity_self_fit`, no tools, under the
run's GPU hold): "rewrite this to fit". Its reply is stored in Redis
(`orion:curiosity:self_fit:<run_id>`) and becomes the mirrored row's
`content`. The graph node always keeps the full answer. A refused or failed hop
mirrors the full text, and every reader (self-inquiry read-back, chat identity
inject) cuts at a sentence with `orion/text_fit.py`, never mid-word. Until
2026-11-03 every durable path cut `text[:1200]`; the cut rows are restored
from the graph by `scripts/backfill_self_answer_full_text.py` (dry-run by
default; `--apply` is a guarded direct UPDATE, since sql-writer treats this
table as insert-only). Deploy `orion-durable-runs` with Hub: its finish detail
is built by the same module. Check it live:
`python services/orion-hub/evals/run_self_answer_fit_eval.py --since <date>`
(exit 1 on any row cut mid-word at exactly 1200).

**Orion writes a short version of each pinned lived answer (the gist).**
Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`.
After the fit hop, inside the same time budget and GPU hold, the same model gets
two more short turns per pinned lived answer (every seed-pinned `lived.*`
question except `lived.voice`):

1. The gist hop (`curiosity_self_gist`): "write the one or two sentences you most
   want to carry into every conversation". `accept_gist_text` refuses anything
   under 30 or over 200 characters, error text, or a reply that shares under half
   its words with the answer. It never cuts.
2. The check hop (`curiosity_self_gist_check`): Orion sees the answer and the gist
   side by side and answers yes or no on the first line: would a reader of only the
   gist believe something the answer does not say? `no` accepts; `yes` with a
   corrected version accepts the correction once; anything else refuses.

The accepted gist waits in the run's fit hash (field `gist:<question_id>`) and is
published right after the answer row as its own `self_concept_history` row:
`concept_id = self:lived_gist:<question_id>`, first evidence ref
`self_concept_history:<answer entry_id>`, plus `written_by:<model label>` and
`gist_from:own|catch_up|backfill|retire`. A reader shows a gist only when the
newest row of its lineage names the current answer row.

- Catch-up: each self-inquiry run also writes at most one gist for another pinned
  question whose current answer has no current gist (oldest answer first).
- Retire: every self-inquiry and investigation prompt shows the current gists with
  a `:LivedGistRetire` MERGE. A replacement that passes both checks becomes the new
  gist; otherwise a retire row (`retires:self_concept_history:<gist entry_id>`)
  hides the gist until Orion's next answer.
- Backfill: `scripts/backfill_lived_gists.py` runs the same hops once for current
  answers with no current gist, through `POST /curiosity/api/self-inquiry/backfill-gist`
  (the hops must run inside Hub's loop). It takes the curiosity run lock (answers
  `busy` while a run holds it), uses its own session, and runs with no GPU hold, on
  the curiosity loop's own lane. Backfill protocol; `--dry-run` writes nothing. It pauses
  `--pause-sec` (default 120) between two writes so a live turn waiting for the lock gets it.
- The check hop runs in a session of its own: it sees the answer and the short version in its
  prompt, never the run's history or the turn that wrote the draft.
- Check-hop eval: `evals/run_lived_gist_check_eval.py` through
  `POST /curiosity/api/self-inquiry/gist-check-eval`. `--part planted`: 10 meaning-dropping and
  10 faithful invented pairs (pass: at least 7 caught, at most 2 false alarms). `--part real`:
  Orion's own pinned answers, gist hop then check hop; reports how often the checker disagrees
  with the writer. New session per hop; publishes no gist row; works with the gist flag off;
  409 while a run holds the lock, 503 when a hop failed. Run it after Hub deploys this code and
  before the consumer (PR #4326) deploys or the backfill runs.
- A catch-up picks the least recently tried question first
  (`orion:curiosity:self_gist:catch_up_tried`), so one refused gist cannot take every
  run's slot. `version` on gist rows is informational, as for every
  `self_concept_history` row; "current" is decided by `created_at`.
- Logs: `curiosity_self_gist_stored run= question_id= from= chars= check=
  model_label= hop_corr=`, `curiosity_self_gist_refused ... reason=`,
  `curiosity_self_gist_skipped ... reason=no_time_left`,
  `curiosity_self_gist_retire_stale`.
- `HUB_CURIOSITY_SELF_GIST_ENABLED=true` (default). `false` stops every gist
  writer, including the backfill script; a retire still hides a gist.

Nothing in chat reads the gist rows until the consumer patch lands.

**Self priors stay on the self line.** Priors with `line = "self"` are shown
only on self-inquiry kickoff. They are **excluded** from situation world-priors
and from endogenous outreach talkable-prior fetches — lived answers reach chat
through the identity ledger, not as unsolicited world talk fuel.

Turning it on is two steps: the flag (`HUB_CURIOSITY_SELF_INQUIRY_ENABLED`)
and the SQL grants (including `scripts/sql/2026-09-18_curiosity_self_questions.sql`).
Until the grants are applied every tick logs
`curiosity_self_inquiry_blocked reason=pg_grants_missing tables=...`.
Operator trigger: `POST /curiosity/api/self-inquiry/run-now`. The pin/park
HTTP routes (`POST /curiosity/api/self-questions/{id}/pin|park`) were removed
2026-09-22 in the Curiosity tab redesign -- nothing called them; pin/park is
still a real column pair in `orion.curiosity.self_question_pool`, just not
reachable over HTTP today. Full contract and inspection queries:
`orion/curiosity/README.md` §13.

**Naming branch (2026-10-20).** Before the pool pick, a self-inquiry tick may
become a naming sitting: Orion is shown one of their own personality
dispositions (counts, lanes, evidence excerpts, situation mix, neighbors; not
weight) and asked "Is this you?". Order: an overdue pinned lived question
always wins; else Hub GETs `<HUB_CURIOSITY_DURABLE_RUNS_URL>/personality/naming/next`
(204 = nothing due); a packet runs only while fewer than
`HUB_CURIOSITY_SELF_NAMING_DAILY_CAP` (default 1) naming runs started today
(Redis `orion:curiosity:self_naming:count:<local date>`). Flag:
`HUB_CURIOSITY_SELF_NAMING_ENABLED` (default `true`). Orion writes one
`:DispositionNaming` node (early MERGE, ids filled in by code); Hub reads it
read-only, checks structure (`orion/personality/naming_check.py`, never repairs
an id) and publishes exactly one `DispositionNamingV1` on
`orion:personality:naming` -- `no_answer` when nothing was written or the run
failed. The shown packet is kept in Redis
(`orion:curiosity:self_naming:packet:<run_id>`, 7 days) so the durable
completion event can be checked against what Orion saw. Logs:
`curiosity_disposition_naming_shown`, `curiosity_disposition_naming_published`,
`curiosity_self_naming_skipped reason=...`.

#### 4.2.2 Self-sense eval: the daily fixed-question identity check, scheduled

A THIRD line of the same loop (`tick_self_sense_eval`,
`orion/evals/self_sense_runner.py`). The fixed questions
(`orion/schemas/self_sense.py`'s `SELF_SENSE_QUESTIONS` -- four at the time of
that patch: "what are you", "what did you do unasked", "what can't you do",
"who matters") had only ever been asked by hand, `make eval-self-sense`. That gap sat dark for 9+ days
before this patch, and Orion itself flagged it in a 2026-09-18
self-description. This line asks them up to
`HUB_CURIOSITY_SELF_SENSE_EVAL_DAILY_CAP` times a day (default 7 as of
2026-09-20, cooldown-floored at `HUB_CURIOSITY_SELF_SENSE_EVAL_MIN_COOLDOWN_SEC`
= 3h; originally shipped at cap 1 / 12h cooldown, a real once-a-day cadence),
inside the same waking window as investigation/self-inquiry
(`HUB_CURIOSITY_INVESTIGATION_WINDOW_START_HOUR/END_HOUR`, disabled -- i.e.
24/7 -- as of the same date), scores each answer
with the same deterministic scorers the host script uses, and publishes one
row per question to `orion:self_sense:eval:write` -> `self_sense_eval_log`
(orion-sql-writer) -- the exact same shape and channel `make eval-self-sense`
has always written to, sharing the row-assembly code so the two producers
cannot drift.

No graph write and no new SQL grants: it only reads `self_concept_history`
(already granted) for the current self-definition version and lived-ledger
context, so unlike self-inquiry there is no separate grants step -- the flag
alone is enough.

**Durable dispatch (2026-09-21), same GPU2-elastic-burst arc as
investigation/self-inquiry.** When `kickoff_via_cortex` is on (the durable
runs deploy), each run submits `workflow="self_sense_eval"` to cortex's
already-generic durable-run ingress -- the SAME `CortexClientRequest ->
context.metadata.durable_run` path every verb shares, just a different
workflow name and its own brief shape (the fixed `questions`, not one open
`prompt`). `orion-durable-runs` drives its OWN graph for this workflow
(`app/self_sense_graph.py`: `ask_questions -> publish -> finish`), asking
each question over the same Hub turn-execution RPC investigation's
`harness_turn` uses, then scoring and publishing the four rows itself --
Hub's own `_run_self_sense_eval` never runs the in-process loop on this path
at all. A failed/unconfirmed dispatch falls back to asking all four
questions directly in-process (the FCC investigation sandbox is never
involved either way), same fallback contract investigation's own dispatch
has. Every question still runs under the shared clean session
`orion.evals.self_sense_runner.SESSION_ID`, carried on the wire now via
`CuriosityTurnRequestV1.session_id` (additive field) instead of only being
enforced in the in-process path.

**Not gated on recent human chat activity.** Hub has no turn-serialization
lock and no existing signal for "a human chat turn is in flight right now";
building one for a once-a-day line would be exactly the kind of speculative
detector AGENTS.md 0A's metric-quality gate exists to block. A run landing
mid-conversation costs one extra concurrent turn on Hub's own harness worker,
not a correctness issue -- the waking window is the only gate. On by default
as of 2026-09-20 (`HUB_CURIOSITY_SELF_SENSE_EVAL_ENABLED`); `make eval-self-sense`
still works unchanged for an ad hoc run either way.

#### 4.2.3 The Curiosity tab: a diary, not a graph inventory (2026-09-22 redesign)

`/curiosity` (`scripts/curiosity_routes.py`, template
`templates/curiosity_atlas.html`). Rebuilt because the previous page listed
every prior, every revision and every run ever, re-rendered all of it every
60 seconds, and never said when anything happened or what became of a
reach-out. Design doc:
`docs/superpowers/specs/2026-09-22-curiosity-tab-redesign-design.md`.

**Three reads, three jobs.**

- `GET /curiosity/api/atlas` -- priors (live/closed), revisions, the self
  panel, contractor briefs, per-line budget. No longer carries `runs[]` or
  the "what each run added" growth data; both are unbounded by construction
  and neither answers a question this tab needs to answer.
- `GET /curiosity/api/runs?days=14&line=all|investigate|self_inquiry|self_sense_eval`
  -- one bounded summary per run in the window (`orion.curiosity.run_story`),
  the reach-out tally, and per-line totals. Backs the sittings strip.
- `GET /curiosity/api/run/{run_id}` -- one run's full story: a clock-ordered
  timeline joined across Postgres lifecycle rows, Orion's own FalkorDB graph,
  the journal, the outreach decision and any reply.

**One write beyond `/api/run-now`: `POST /curiosity/api/run/{run_id}/reply`**
(2026-09-23, design doc "Missing question 1, option (b)"). Chat replies
(below) link Juniper's answer to an outreach by TIME ADJACENCY -- a guess,
labelled as such. This route instead lets her answer from the run story
itself with an EXPLICIT link: body `{"text": "..."}`, gated on a **confirmed
`sent`** Door-A decision for that exact run
(`endogenous_outreach_decisions` where `correlation_id = outreach_key(run_id)`
and `reason = 'sent'`) -- `409 {"ok": false, "reason":
"no_sent_outreach_to_reply_to"}` for anything else (blocked, not_recorded, or
no row at all), never a guess into a session nothing was sent to. Resolves
the delivery session from the matching `chat_history_log` row (not the
decision row's own `session_id` column) and posts the reply as an ordinary
inbound turn (`handle_chat_request(..., mode="orion", client_meta={
"in_reply_to": <the same correlation id>, "in_reply_to_source":
"curiosity_outreach", "in_reply_to_explicit": True})`) -- the same
`execute_unified_turn(client_meta=...)` seam the WebSocket path's heuristic
reply stamp already threads through (`handle_chat_request` now accepts
`client_meta` for exactly this reason; the legacy non-unified chat path is
unaffected). Writes nothing to Orion's graph and composes no message Orion
did not write; Orion still authors everything the turn produces. Never 500s
on a downstream chat failure -- `{"ok": false, "reason": ...}` with a 200
instead. The run story's `reach_out.can_reply` field (true only for a `sent`
decision) tells the page whether to show the box at all; the route
re-checks the same condition against a live row rather than trusting it.

**The run's lifecycle has two sources, and the newer one wins.** Since
2026-09-14 curiosity runs go through the resource-admission path
(PR #2288 root-caused this): every transition lands in
`durable_resource_events` (`durable_admission_runs` holds the acceptance
row), and only the terminal `completed` row is copied into the older
`substrate_durable_run_state` table -- historically mislabelling its `workflow` as
`curiosity.investigate` even for a self-sense check (admission always drove the
curiosity graph; fixed 2026-09-22 so `request.workflow` selects the admitted
graph). `run_story.py` reads
the admission path when it has rows for a run (acceptance is the true start
of the sitting, lane wait included) and falls back to the bridge table only
for a run that predates 2026-09-14. Noisy admission events
(`run.checkpoint_resume_failed`: 3,482 rows in one 14-day window, live) are
counted, not fetched row by row, and rendered as an anomaly badge rather than
3,482 timeline entries.

**Reach-out honesty.** A run's `:TurnOutcome.reach_out` only ever meant
"wanted to"; whether it became a message lives in a different table, keyed by
`correlation_id = uuid5(NAMESPACE_URL, "curiosity_outreach:<run_id>")`
(`orion.curiosity.run_story.outreach_key`). Today that table only ever gets a
row for a decision that got far enough to compose a message -- a pre-check
block (`daily_cap`, `quiet_hours`, `turn_in_flight`, ...) logs a line and
writes nothing, so every historical reach-out reads `not_recorded`. PR #2290
("record every curiosity outreach decision; stamp Juniper's reply", merged
2026-09-22) makes the pre-check block write a row too, and stamps Juniper's
reply. This patch's read side is written against that
contract -- `endogenous_outreach_decisions` filtered to
`result_json->>'source' = 'curiosity_outreach'` for the decision, and
`chat_history_log` rows where `client_meta->>'in_reply_to'` equals that same
correlation id for Juniper's reply, a time-adjacency heuristic (next message
in that session, within 12h) labelled as such on the page, not passed off as
an exact link. The explicit reply route above exists specifically to replace
that guess when Juniper answers from the run story itself. A wanted
reach-out with no decision row reads
`not_recorded`, never a guessed gate.

**Bounded by construction.** The strip shows at most 14 days (`days`,
clamped 1..90 -- the lifecycle table's retention); the priors list hides
closed priors by default with a text filter and a "show closed" toggle. The
page polls every 60s but re-renders a section only when its payload's
content hash changed, and an open run story survives a poll unless its own
summary changed -- the previous page rewrote all eight sections from scratch
every minute and lost every open disclosure and scroll position doing it.

#### 4.2.4 Energy stakes hold (house bill vs RMP forecast)

`ORION_ENERGY_STAKES_ENABLED` (default **false**) lets a *scheduled* curiosity
investigation stand down when the house bill is trending at or over Rocky Mountain
Power's own forecast. Off, curiosity is unchanged and the snapshot is never read.
On, each scheduled tick reads the newest `energy_stakes_snapshot` row (Hub's
`DATABASE_URL`) and holds only if that row is fresh (younger than
`ORION_ENERGY_STAKES_MAX_AGE_SEC`, default 1800), came from a `healthy` importer, and
says `near_forecast` or `over_forecast` (ratios set by `ENERGY_STAKES_NEAR_RATIO` /
`ENERGY_STAKES_OVER_RATIO` in `orion-energy`). Missing, stale, unknown, unhealthy, or
unreadable never holds -- a broken meter must not silence curiosity -- and a forced
(operator) run is never held. Scheduling blocks (daily cap, window) still win first.

A hold logs `curiosity_investigation_blocked reason=held_off:energy_stakes ...
correlation_id=<uuid>` and publishes one `AttentionSchemaV1` row per hold *episode*:
`entry_id = curiosity:held_off:energy_stakes:<cycle_start>:<pressure>` with
`correlation_id = uuid5(NAMESPACE_URL, entry_id)`. Repeat ticks in the same episode are
an ON CONFLICT no-op; a new cycle or a pressure change is a new row. Only
`estimated_run_cost_usd` is a run cost autonomy may read; this gate never reads
`house_share_cost_usd`. (`scripts/energy_stakes_gate.py`, `scripts/curiosity_investigation.py`.)

### 3. Speech-to-Text (ASR)

*   **Note**: Hub no longer performs local ASR.
*   **Flow**: Browser sends text (preferred) or downstream services handle raw audio (future). Currently, Hub expects text input from the UI (which may use browser WebSpeech API or similar, or the user types).

### 5. Substrate Review Runtime Debug Surface (Hub convenience panel)

Hub now includes a compact **Substrate Review** debug row in the main runtime debug area, with a separate high-z modal for bounded operator actions.

- Inline row: compact queue/due/outcome/source posture summary.
- Modal actions:
  - Refresh status
  - Execute one bounded `operator_review` cycle
  - Execute one bounded cycle with explicit frontier follow-up allowed
  - Run a lightweight smoke check
- Safety posture:
  - single-cycle only
  - operator surface only
  - no hidden recursion
  - strict-zone guardrails remain in runtime
- `/substrate` remains the primary standalone inspection page; Hub modal is a convenience control surface.
- In-shell navigation now includes a `#substrate` tab that embeds `/substrate` via iframe so switching tabs preserves Hub shell/session context.

### 5.1 Substrate Mutation V2.1 Lineage Inspection

Read-only admin endpoints for mutation lifecycle inspection (manual route only, no scheduler loop):

- `GET /api/substrate/mutation-runtime/lineage?limit=20`
- `GET /api/substrate/mutation-runtime/lineage?proposal_id=<proposal-id>`
- `GET /api/substrate/mutation-runtime/active-surfaces`
- `GET /api/substrate/mutation-runtime/blocked-applies?limit=20`
- `GET /api/substrate/mutation-runtime/rollbacks?limit=20`
- `GET /api/substrate/mutation-runtime/routing-replay-inspect?limit=50`
- `GET /api/substrate/mutation-runtime/routing-live-ramp-posture`
- `GET /api/substrate/mutation-runtime/cognition-context`
- `GET /api/substrate/mutation-runtime/routing-pressure-sources?limit=50`
- `GET /api/substrate/mutation-runtime/producer-pressure-events?limit=50`
- `GET /api/substrate/mutation-runtime/cognitive-pressure?limit=50`
- `GET /api/substrate/mutation-runtime/cognitive-proposals?limit=20`
- `GET /api/substrate/mutation-runtime/cognitive-proposals/<proposal-id>/lineage`

Structured lifecycle logs are emitted with prefix `substrate_mutation_lifecycle` and include stable lineage keys (`lineage_id`, `proposal_id`, `queue_item_id`, `trial_id`, `decision`, `surface_key`, `blocked_reason`).

#### SQL lineage queries (developer examples)

One proposal lifecycle (swap `<proposal-id>`):

```sql
SELECT 'proposal' AS stage, payload_json
FROM substrate_mutation_proposal
WHERE proposal_id = '<proposal-id>'
UNION ALL
SELECT 'queue' AS stage, payload_json
FROM substrate_mutation_queue
WHERE payload_json::text LIKE '%' || '<proposal-id>' || '%'
UNION ALL
SELECT 'trial' AS stage, payload_json
FROM substrate_mutation_trial
WHERE payload_json::text LIKE '%' || '<proposal-id>' || '%'
UNION ALL
SELECT 'decision' AS stage, payload_json
FROM substrate_mutation_decision
WHERE payload_json::text LIKE '%' || '<proposal-id>' || '%'
UNION ALL
SELECT 'adoption' AS stage, payload_json
FROM substrate_mutation_adoption
WHERE payload_json::text LIKE '%' || '<proposal-id>' || '%'
UNION ALL
SELECT 'rollback' AS stage, payload_json
FROM substrate_mutation_rollback
WHERE payload_json::text LIKE '%' || '<proposal-id>' || '%';
```

Active live mutations by target surface:

```sql
SELECT target_surface, adoption_id, updated_at
FROM substrate_mutation_active_surface
ORDER BY updated_at DESC;
```

Recent blocked applies (auto-promote decisions that did not reach adoption):

```sql
SELECT d.created_at, d.decision_id, d.payload_json
FROM substrate_mutation_decision d
LEFT JOIN substrate_mutation_adoption a
  ON a.payload_json::text LIKE '%' || (d.payload_json->>'proposal_id') || '%'
WHERE d.payload_json->>'action' = 'auto_promote'
  AND a.adoption_id IS NULL
ORDER BY d.created_at DESC
LIMIT 50;
```

Recent rollbacks:

```sql
SELECT rollback_id, created_at, payload_json
FROM substrate_mutation_rollback
ORDER BY created_at DESC
LIMIT 50;
```

### 5.2 Scheduled Autonomy Safety Posture (single-leader)

Scheduled mutation autonomy is intentionally fail-closed for non-shared control-plane persistence:

- `SUBSTRATE_AUTONOMY_ENABLED=true` requires mutation store posture backed by shared Postgres.
- If unsupported/degraded (for example memory/sqlite fallback), scheduler ticks no-op with structured `substrate_mutation_scheduler` log status `unsafe_mode_noop`.
- Hub startup logs an explicit warning when autonomy is enabled but runtime posture is unsafe.

Live control-surface inspection ("live"/"routing" naming below is legacy --
`routing_threshold_patch` was retired 2026-09-05, was parked 2026-09-03; these
endpoints stay up and now report a `retired`/`routing_target_parked` status
plus whatever historical data already exists, rather than a live value):

- `GET /api/substrate/mutation-runtime/live-routing-surface`
  - Returns current live value for `routing.chat_reflective_lane_threshold`, including control-surface store source/degraded metadata.
- `GET /api/substrate/mutation-runtime/routing-replay-inspect`
  - Returns routing replay corpus sample, corpus composition (rich-signal coverage), and replay-derived evaluator confidence/metrics for `routing_threshold_patch`.
- `GET /api/substrate/mutation-runtime/routing-live-ramp-posture`
  - Returns current ramp posture for `routing_threshold_patch` (proposals/apply gates, last decision/adoption/rollback, and live routing threshold).
- `GET /api/substrate/mutation-runtime/cognition-context`
  - Returns the mutation-derived context injected into cognition surfaces (routing live threshold, ramp active flags, latest routing proposal/decision/adoption/rollback, evaluator confidence/coverage).
- `GET /api/substrate/mutation-runtime/routing-pressure-sources`
  - Returns recent routing-lane mutation pressure inputs with provenance (`source_kind`, `evidence_refs`, `derived_signal_kind`, confidence) from runtime/social telemetry hints.
- `GET /api/substrate/mutation-runtime/producer-pressure-events`
  - Returns first-class producer pressure events (`source_service`, `source_event_id`, `correlation_id`, category, confidence, evidence refs) grouped by source/category and linked to generated routing mutation signals.
- `GET /api/substrate/mutation-runtime/cognitive-pressure`
  - Returns recent cognitive-lane pressure signals (`contradiction_pressure`, `identity_continuity_pressure`, `stance_drift_pressure`, `social_continuity_pressure`) with provenance/evidence.
- `GET /api/substrate/mutation-runtime/cognitive-proposals`
  - Returns recent cognitive lane proposals (proposal-only / operator-gated).
- `GET /api/substrate/mutation-runtime/cognitive-proposals/<proposal-id>/lineage`
  - Returns full lineage/evidence for a single cognitive proposal.

Scheduled-cycle live ramp gates (named "ROUTING" from when the scheduled
cycle only ever touched `routing_threshold_patch`; that class retired
2026-09-05, and since 2026-09-08 these are the master gates for
`graph_consolidation_param_patch` instead -- the only class the scheduled
cycle can currently act on. Turning `ROUTING_PROPOSALS_ENABLED` or
`ROUTING_APPLY_ENABLED` off to disable the dead routing feature also
disables the real graph_consolidation autonomy loop):

- `SUBSTRATE_AUTONOMY_ROUTING_PROPOSALS_ENABLED` (default `true`)
- `SUBSTRATE_AUTONOMY_COGNITIVE_PROPOSALS_ENABLED` (default `true`)
- `SUBSTRATE_AUTONOMY_ROUTING_APPLY_ENABLED` (default `true`)
- `SUBSTRATE_AUTONOMY_ROUTING_ROLLBACK_DELTA_THRESHOLD` (default `-0.05`)

### 5.3 Self-Observability panel (`Self` tab)

Self-observability v2: the Hub surfaces Orion's own self-model in a dedicated
**Self** tab (four cards: attention schema, coalition focus, curiosity gaps,
hub presence) backed by `GET /api/substrate/observability/summary`. Every
section degrades to `null` independently (missing table, unset
`POSTGRES_URI`), so the panel renders partial truth instead of erroring.

- Hub records chat-turn timestamps and mirrors a liveness snapshot to
  `substrate_hub_presence` (`HUB_PRESENCE_WRITER_ENABLED`, default on;
  apply `services/orion-sql-db/manual_migration_hub_presence_v1.sql`).
- **Hub attention minutes** (`HUB_ATTENTION_TRACKER_ENABLED`, default on):
  records that Juniper is actually looking at the Hub. The top-level page loads
  `static/js/hub-attention-tracker.js`, which sends one heartbeat per minute to
  `POST /api/hub-attention/heartbeat` only while the page is visible, the
  window has focus, and there was real input (pointer, key, wheel, scroll,
  touch) in the last 120 s. Input inside same-origin tab iframes counts;
  cross-origin iframes and sub-pages opened outside the Hub shell do not. The
  route upserts one row per (server minute, `desktop`|`mobile`) into
  `hub_attention_minute` (apply
  `services/orion-sql-db/manual_migration_hub_attention_minute_v1.sql`; without
  it each beat is dropped with a rate-limited warning, never a 500). No reader
  and no bus event yet: the prediction service's reachable forecast will read
  this table after ~2 weeks of live rows pass the metric gate.

### 5.4 Drives Analytics panel — REMOVED 2026-08-13

The `Drives` tab (standalone `/drives-analytics` page + Hub shell iframe embed, 6
`/api/drives-analytics/*` endpoints, `scripts/drives_analytics.py`/
`drives_analytics_queries.py`, and the `Postgres drive_audits` table it read from) has been
removed outright, not just hidden. It was already historical-only as of 2026-07-30 — the
`DriveEngine` producer it visualized was retired that day (drive-pressure/goal-generation
deletion sprint, `orion/sentience_striving_program/README.md` sec8) — kept alive for a
few weeks afterward as a "kill the producer, not the reader" deliberate historical-forensics
view. The `drive_audits` table itself (346,066 frozen rows, 261MB, snapshotted to
`/tmp/drive_audits_drop_2026-08-13/` before dropping) has also been dropped — nothing left
to read even if the page had stayed. Full removal PR:
`docs/superpowers/pr-reports/2026-08-13-remove-hub-drives-analytics-tab-pr.md`.

If you're looking for the old design context: `orion/autonomy/README.md`'s (now-removed)
"§ Hub Drives Analytics" section and
[docs/superpowers/specs/2026-07-16-hub-drives-analytics-design.md](../../docs/superpowers/specs/2026-07-16-hub-drives-analytics-design.md)
(kept as historical record, not updated) describe what this page used to do.

### 5.5 Self-Brain: Substrate State Visualization (`Self-Brain` tab)

**What it is:** real-time visual display of substrate state at 5-second granularity, organized
by four independent signal dimensions emitted from `orion-substrate-runtime`:

| Dimension | Signal | Source | Meaning |
|-----------|--------|--------|---------|
| Node kinds | Activation | graph | Peak activation per node category (tension, concept, etc.) |
| Lanes | Health | reducers | Lane freshness (lag) + backlog status |
| Self-state | Field signals | field digester | 13-dim projection from active inference |
| Prediction Confidence | Error confidence | active inference | Model's own certainty: 0.0–1.0, **no transform** |

**Field Anomaly dimension (2026-09-04 to 2026-12-02):** retired with the mood-arc anomaly scorer
(#4310). Older stored frames may still carry a `field_anomaly` region; the rail has no entry
for it, so it is never drawn. `lattice_layer` is still absent from the rail.

**Region detail panel (added 2026-09-04):** click any region on the Brain map to open a panel with
its raw `detail`/`as_of`/`node_count`/`state` fields (already flowing on every poll response but
previously unused) plus provenance (which service produces it) from
`GET /api/self-brain/region-provenance`.

**Display:** Two canvas views per dimension:
1. **Brain map** (top): regions as colored circles, size/color = intensity + state (firing/steady/starving)
2. **EKG sparkline** (middle): intensity history over loaded window (120 frames, ~10 minutes)

**Prediction Confidence dimension (new):** Displays the model's own prediction-error confidence
from active inference, clamped to [0.0, 1.0]. Green sparkline when selected. **No transformation
or aggregation** — this is a direct read from the active inference pipeline's unconditional output,
not a synthetic signal.

**Endpoints (read-only, degrade instead of 500):**

- `GET /api/self-brain/frames/tail?limit=N` — last N frames (ascending order)
- `GET /api/self-brain/frames/range?from=ISO&to=ISO&max=N` — frames in timestamp range
- `GET /api/self-brain/window` — earliest/latest timestamps + frame count + server time
- `GET /api/self-brain/region-provenance` — static, `{dimension: {producer_service, urn, upstream}}`
  for the region detail panel above (2026-09-04)

**Data dependency:** reads Postgres `substrate_brain_frame_log` (24-hour retention, 5s cadence).
Requires `POSTGRES_URI` from `orion-substrate-runtime` service. Degrades to empty frame list if
Postgres unavailable.

**Frontend:** `templates/self-brain.html` + `static/js/self-brain.js` (embedded in Hub shell
via `#self-brain` tab button). Scrubber allows playback through historical window; LIVE mode
polls every 3s.

See also: `docs/superpowers/specs/2026-07-28-spark-introspector-retirement-and-honest-substrate-convergence.md`
for signal legitimacy audit and architecture decisions.

### 5.6 Concept Atlas: golden concepts, decay, typed relations, autonomous ingestion

**What it is:** the concept-graph-pipeline design's live substrate. A shared FalkorDB-backed
concept graph (`SUBSTRATE_STORE_BACKEND=falkor`, graph `orion_substrate` — same instance
`orion-cortex-exec` and `orion-recall` read from) seeded with four golden concepts (Orion,
Juniper, Claude, the Orion↔Juniper relationship, see `orion/substrate/seed.py`) plus concepts that
grow organically from real conversation via topic-foundry clustering
(`orion/substrate/adapters/topic_foundry.py`). Inspect it live at the **Concept Atlas** Hub
tab (`GET /concept-atlas`, backed by `GET /api/substrate/concepts/summary` and `.../network`).

**Pipeline stages, each independently gated by its own env flag:**

| Stage | Where | Flag (default) |
|---|---|---|
| Seed golden concepts at startup | `api_routes.py::seed_golden_concepts_at_startup()` | `SUBSTRATE_CONCEPT_SEED_ENABLED` (`true`) |
| Live activation decay | **Not in the Hub.** orion-substrate-runtime's `SubstrateDynamicsEngine.tick()` is the single owner (every 30 s). The Hub scheduler (`decay_concept_activations`, `SUBSTRATE_DECAY_SCHEDULER_*`) was removed 2026-10-06: two processes decaying the same Falkor nodes landed writes out of order | n/a |
| Manual topic-foundry ingestion | `POST /api/substrate/concepts/ingest-topic-foundry` (`concept_atlas_routes.py`) | operator-triggered, no flag |
| Typed relation classification (supports/contradicts/refines) | `concept_atlas_routes.py::_classify_typed_concept_relations()`, called from the ingestion route above | runs automatically as part of ingestion, capped at `_RELATION_CLASSIFICATION_PAIR_CAP=10` pairs/call — see `services/orion-hub/scripts/concept_relation_classifier.py` for the real LLM classifier |
| Autonomous scheduled training + ingestion | `main.py`'s `substrate_topic_foundry_scheduler_task`, calling `concept_atlas_routes.py::trigger_topic_foundry_training_run()` then the ingestion route above | `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED` (**`true`** — flipped on live 2026-07-17; shipped disabled by default, real compute cost), interval `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_INTERVAL_SEC` (`86400`), window `SUBSTRATE_TOPIC_FOUNDRY_WINDOW_DAYS` (`30`) |
| Mention-edge → entity ingestion (added 2026-07-28) | Same ingestion route above, additionally calls `topic_foundry_client.py::fetch_mention_edges_for_run()` (`GET /kg/edges?predicate=mentions`) and passes the result into `map_topic_foundry_run_to_substrate`'s `mention_edges`/`segment_topic_id_map` params | no flag, runs unconditionally as part of ingestion; degrades to zero entities on fetch failure, same as the segments fetch |
| Scheduled enrichment (added 2026-07-28) | Same scheduler tick, new step: `concept_atlas_routes.py::trigger_topic_foundry_enrichment()`, calls `POST /runs/{run_id}/enrich` for whatever the latest completed run is | `SUBSTRATE_TOPIC_FOUNDRY_ENRICH_ENABLE` (own gate, real LLM compute cost per un-enriched segment -- **`true`**, flipped on live 2026-07-28 per explicit operator go-ahead), cap `SUBSTRATE_TOPIC_FOUNDRY_ENRICH_LIMIT` (`200`) |

**Mention edges — real, LLM-enriched entity data that used to go nowhere (2026-07-28):**
topic-foundry's `kg_edges.py::generate_edges_for_run()` computes real typed edges
(`mentions`/`asks_about`/`claims_about`/`next_step`) from each segment's LLM-enriched
`meaning` field, but used to publish them on `orion:kg:edge:ingest.v1`, a bus channel with
zero live consumers (`orion-rdf-writer` never actually subscribed; `orion-graphdb` never
existed as a real service — see `orion/bus/channels.yaml`'s former comment on that channel).
That publish is now retired outright. Only the `mentions` predicate is wired into the
substrate graph so far (as `EntityNodeV1` + `associated_with` edges from the mentioning
topic's concept node) — `asks_about`/`claims_about`/`next_step` have no corresponding
substrate node kind yet and are out of scope until/unless that's designed. The edges
themselves still persist in topic-foundry's own Postgres and remain queryable via its
`GET /edges`/`GET /kg/edges` API regardless of this wiring.

**Why enrichment needed its own scheduler step, same day:** confirmed live 2026-07-28,
`topic_foundry_segments` had 0 of 22 rows ever enriched — nothing in this codebase had ever
called `POST /runs/{run_id}/enrich`, meaning the mention edges described above had no real
data to work with regardless of the ingestion wiring being correct. That endpoint also
triggers topic-foundry's typed KG edge generation as a same-request side effect on its side
(`app/services/enrichment.py::_run_enrichment`'s trailing `_generate_edges` call). Watch
`substrate_topic_foundry_scheduler_enrich_tick` log lines for `enriched_count`/`failed_count`,
and the underlying `topic_foundry_segments`/`topic_foundry_edges` tables directly, before
trusting this produces non-degenerate data at real volume.

**Known limitation:** `_concept_nodes()` and the other Concept Atlas Hub-tab helpers in
`concept_atlas_routes.py` explicitly filter to `node_kind == "concept"`. The `EntityNodeV1`
records mention-edge ingestion writes are real and generically visible to any consumer that
iterates the full substrate node set (e.g. `orion/substrate/endogenous_curiosity.py`), but
they will not appear in the Concept Atlas Hub UI's network/god-node views until those routes
are widened to include entity nodes — a separate follow-up, not done here.

**AI Town's own concept graph (added 2026-08-20):** a second, fully parallel
instance of the same pipeline above, reading `aitown_chat_history_log` (the
AI-Town-only table post-cutover, PR #1734) instead of `chat_history_log`,
writing into a second FalkorDB graph (`FALKORDB_AITOWN_SUBSTRATE_GRAPH`,
default `orion_substrate_aitown`, same instance) instead of `orion_substrate`.
Interpretability-only — never feeds `orion-cortex-exec`'s chat-stance producer
or any other Orion cognition consumer
(`docs/superpowers/specs/2026-08-18-aitown-concept-graph-split-and-atlas-
readability-design.md`, "AI Town's own concept graph" / Non-goals).

- **Scheduler**: same tick as the Orion pipeline above (`main.py`'s
  `substrate_topic_foundry_scheduler_task`, same
  `SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED`/`_INTERVAL_SEC`), gains a second
  trigger/enrich/ingest step-group gated by its own
  `SUBSTRATE_TOPIC_FOUNDRY_AITOWN_SCHEDULER_ENABLED` (default `true`) — set
  `false` to pause AI Town ingestion without touching Orion's own pipeline.
- **Manual ingestion**: `POST /api/substrate/concepts/ingest-topic-foundry-aitown`
  (`concept_atlas_ingest_topic_foundry_aitown()`), same operator-triggered,
  no-flag shape as the Orion route above.
- **Reading it**: `GET /api/substrate/concepts/summary` and `.../network`
  both take an optional `?graph=aitown` query param (unset/empty resolves
  to Orion's graph; any other unknown value is a 400 `unknown_graph`) — the "first cut" read path the design
  spec's own "Missing questions" named as sufficient before a dedicated AI
  Town Concept Atlas UI page is worth building. No such page exists yet;
  the Hub tab's Cytoscape view still only ever renders Orion's graph.
- **Dataset/model**: `orion-hub-aitown-dataset-v1`/`orion-hub-aitown-v1-<fingerprint>`
  in topic-foundry, distinct from Orion's `orion-hub-autonomous-dataset-v2`/
  `orion-hub-autonomous-v4-<fingerprint>` — no `where_sql` filter (the source
  table is already AI-Town-only by construction, unlike Orion's dataset which
  excludes AI Town rows via `where_sql`).

**Surfaced into live cognition two ways**, not as permanent context bloat — only when
salient:

- `orion-cortex-exec`'s always-on chat-stance producer lane reads golden/relationship
  concepts via `orion/substrate/relational/adapters/concept_induction_ctx.py` (repointed at
  this store in PR #1128 — it previously read a dead spaCy pipeline that never returned
  anything).
- `orion-recall`'s purposeful-phase belief lane reads a turn-scoped neighborhood via the
  `concept_region` collector (see `services/orion-recall/README.md` § 15, PR #1133) — a
  cheap label-substring match against the current turn's text, empty when nothing matches.

**Decay math, if you're debugging why an activation value looks wrong:** see
`orion/substrate/dynamics.py` (`since_last` mode, `activation_decayed_at` stamp). The Hub no
longer decays anything (removed 2026-10-06, see the table above).

**Activation was seeded at 0.0 with no half-life until 2026-07-17 (fixed):** decay math
being correct is meaningless if there's nothing to decay. No `ConceptNodeV1` producer ever
set `signals.activation` when constructing a node — every concept was born at the schema
default (`activation=0.0`, `decay_half_life_seconds=None`), and `decay_activation()` treats
a falsy half-life as "clamp to floor, don't decay." So the live scheduler (since removed) was decaying
an input that was permanently `(0.0, None)` — 120s ticks that correctly computed nothing,
forever. This was not limited to the two organic-growth adapters (`topic_foundry.py`,
`concept_induction.py`) — a code-review pass on the first version of this fix found 16+ live
`ConceptNodeV1` construction sites still missing it, including the three golden/seed
concepts (`orion/substrate/seed.py`) and every `orion/substrate/relational/adapters/*.py`
producer. Rather than patch each call site by hand (and risk missing the next one), the fix
lives at the schema boundary: `ConceptNodeV1` now has a `model_validator(mode="after")`
(`orion/core/schemas/cognitive_substrate.py::_seed_activation_if_unset`) that auto-seeds
`activation = salience` and a 30-day default half-life whenever a producer leaves
`signals.activation` at its pure schema default — covering every current and future
producer, not just the ones that remember to opt in. `orion/substrate/adapters/_common.py::make_activation()`
remains available for a producer that wants an explicit, non-default initial value.

**Golden concepts still needed a second fix, same day:** the schema-boundary validator above
seeds `activation = salience`, but `orion/substrate/seed.py`'s three golden concepts
(Orion, Juniper, the relationship) never had a `salience` in `seed_concepts.yaml` at all —
so even after the validator fix, they seeded to `activation = 0.0` (a real number now, but
still flat zero). Fixed in the same PR (#1173): `seed.py` now constructs them with
`signals=SubstrateSignalBundleV1(confidence=1.0, salience=1.0)` — defensible for
`promotion_state="canonical"`/`authority="human_verified"` concepts, not a magic number.

Reinforcement-on-recall (bumping activation when a concept is actually retrieved in a live
turn, mirroring `orion/memory/crystallization/dynamics.py::recall_boost()`'s existing
precedent for the separate crystallization system) shipped in the same follow-up, PR #1173
— see the concept_region collector at §15 of `services/orion-recall/README.md` for how it's
wired, and `services/orion-recall/app/collectors/CONCEPT_REINFORCEMENT_DESIGN.md` for the
full design conversation (sync-write-vs-bus, which fields move and why).

**Side effect caught in review:** `GET /api/substrate/concepts/summary`'s `_at_risk_concepts()`
used to treat "every concept node's activation is identical" as a proxy for "no live decay
signal exists yet" and returned an empty, explained `at_risk` list in that case. Once
activation is seeded at construction, a brand-new low-salience concept would otherwise show
up as "at risk of decaying toward its floor" on its very first tick — it hasn't decayed at
all, it just started low. Fixed by replacing the variance proxy with an explicit age gate
(`_AT_RISK_MIN_AGE_SECONDS`, one hour): a concept must have existed long enough for real
decay ticks to plausibly have run before it's eligible for `at_risk` at all.

**A shipped fix that silently reverted itself within one restart, if you're ever debugging
"why did my Falkor write not stick" (PR #1175, fixed):** live-verifying the golden-concept
salience fix above turned up a separate, previously-undiscovered bug in
`FalkorSubstrateStore._migrate_legacy_payload_nodes()` (`orion/substrate/falkor_store.py`) —
the legacy-payload rewrite path that runs on every hydrate. It read a node still carrying an
old `payload_json` blob, parsed it, and rewrote it via the normal `upsert_node()` path — but
that write's `MERGE (n:SubstrateNode:<type-label> {node_id})` can never match the legacy row
itself (labeled `SubstrateNode` only, no type label yet), so the write always landed on a
*different* node and the legacy row's `payload_json` was never removed. It persisted forever,
got re-parsed on every future hydrate, and re-clobbered the canonical node's real data —
this is exactly what reverted the golden-concept salience fix within one Hub restart cycle,
live, the same day it shipped. It also cascaded into duplicate relationships (one edge existed
as 4 near-identical copies) via the same bare-label MERGE ambiguity on edge source/target
matching. Fixed with an explicit cleanup delete after a successful migration write
(`_delete_orphaned_legacy_node_duplicate()`), using `DETACH DELETE` so the cascaded duplicate
edges get cleaned up as a side effect with no separate edge-dedup logic needed. Self-healing —
no manual data migration was required, the fix took effect for every affected node the next
time that node's hydrate ran.

**Edges silently lost their real source/target linkage on every hydrate, if
`edge_counts_by_predicate` on the summary route ever reads empty despite real edges existing
(PR #1179, fixed):** found immediately after live-verifying the #1175 fix above — the edge
hydration query read `source_id`/`target_id` as edge *properties*
(`e.source_id`/`e.target_id`), but `upsert_edge()` deliberately never writes those two fields
onto the edge (the real linkage already lives in the graph topology, the
`(source)-[e]->(target)` pattern itself). So they always read back `NULL`, and
`decode_edge()` `str()`-coerced that into the literal string `"None"` for every edge's
source/target node_id, forever, since before this session. Fixed by deriving `source_id`/
`target_id` from the already-MATCH-bound `source`/`target` node variables instead
(`orion/substrate/falkor_store.py::_edge_hydrate_return_clause()`). Same self-healing
property — no stored data was wrong, this was purely a read-path bug.

**Autonomous scheduler window math, if debugging why a training run didn't fire:**
`trigger_topic_foundry_training_run()` floors its rolling window's `end_at` to a UTC day
boundary before computing `start_at` from it — NOT `datetime.now()` verbatim. This is load-
bearing: topic-foundry's own `POST /runs/train` dedups by a `spec_hash` computed over the
exact `start_at`/`end_at` it receives, so a microsecond-unique window on every tick would
mean the dedup never fires and every tick trains a brand-new HDBSCAN model from scratch
regardless of interval (also a real bug caught in review, PR #1136). Practically: repeated
ticks within the same UTC day resolve to the same already-queued/running/complete run;
you'll see a new training run at most once per day at the default interval.

**Restart required after enabling the autonomous scheduler:** none beyond the normal Hub
restart — the flag defaults off, so turning it on is a deliberate `.env` edit + restart, not
a silent behavior change on an existing deploy.

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

See also: PRs #1128 (stance repoint), #1131 (decay scheduler), #1132 (relation classifier),
#1133 (recall wiring), #1136 (autonomous scheduler), #1166 (decay was structurally inert --
schema-boundary activation seed), #1173 (golden-concept salience + reinforcement-on-recall),
#1175 (legacy-migration duplicate-node bug that silently reverted #1173), #1179 (edge
hydration losing every edge's real source/target node_id) for the full review history
including every bug caught and fixed before each shipped, and
[docs/superpowers/specs/2026-07-15-concept-atlas-graph-pipeline-design.md](../../docs/superpowers/specs/2026-07-15-concept-atlas-graph-pipeline-design.md)
for the original design.

---

## 🚀 Running Hub

### Requirements

*   Redis (Orion Bus)
*   `orion-cortex-gateway` (for chat)
*   `orion-whisper-tts` (for voice, optional)

### Docker Compose

```bash
docker-compose up -d
```

Logs go to the host journal (`logging: driver: journald`), so they survive a container being recreated. Read a recreated container's old logs with `journalctl CONTAINER_NAME=orion-athena-hub --since "2 days ago"` (`docker logs` only shows the current container). See `docs/operations/container-logs.md`.

### Environment Variables

Key variables in `.env`:

```env
# Bus
ORION_BUS_ENABLED=true
ORION_BUS_URL=redis://localhost:6379/0

# Titanium Channels
CORTEX_GATEWAY_REQUEST_CHANNEL=orion-cortex-gateway:request
TTS_REQUEST_CHANNEL=orion:tts:intake

# Topic Studio (Topic Foundry proxy)
TOPIC_FOUNDRY_BASE_URL=http://orion-topic-foundry:8615
```

### Section launcher (top tabs)

Every Hub section lives behind the grid button next to the **Orion Hub** title (Gmail-apps style); the button shows the section you are on. Opening it shows all sections as a tile grid: **Hub** pinned top-left, everything else alphabetical (including server-injected tabs like AI Town). Type to filter, **Enter** opens the first match, **Esc** or a backdrop click closes.

The tab anchors keep their ids and `data-hash-target`, so `app.js` and the `*_tab.js` controllers wire them exactly as before; `static/js/hub-tab-launcher.js` only reorders them, runs the modal, and mirrors the active tab's label. Adding a new tab = add its `<a>` inside `#hubPrimaryNav`; ordering is automatic. Tests: `node --test services/orion-hub/static/js/hub-tab-launcher.test.js`.

### Manual UI checklist
- Open the section launcher and navigate between **Hub** and **Topic Studio**; ensure no overlays block pointer events on Hub.
- In Topic Studio, run **Preview** with `turn_pairs`, then switch to `conversation_bound` after setting a `boundary_column`.
  - Topic Studio pins `split_text_columns: false` (it has no control for it yet), so its previews keep the historical fused-column shape. The Hub's own scheduler sends `split_text_columns: true` with `column_speakers`, so scheduler-driven runs produce one document per utterance -- expect Topic Studio's document counts to differ from the scheduler's for the same window. See `docs/superpowers/specs/2026-08-28-concept-induction-topic-model-rebuild-design.md`.
- Train a run, poll for completion, then load segments and click a segment to confirm full text renders in the detail pane.

Topic Studio relies on the Topic Foundry `/capabilities` endpoint to configure supported segmentation modes and defaults, uses `/runs?limit=20` to populate the recent run picker, and the segments list uses `include_snippet=true&include_bounds=true` with `limit/offset` for faster previews and paging.

---

## Prime block in every unified turn (living Prime, Part 1)

Every unified turn (chat, curiosity, consult, self-sense: they all run through
`orion/hub/turn_orchestrator.py::execute_unified_turn`) gets a short block with Prime's present,
placed right after the Situation block in the motor prompt. Prime is Orion's slow loop between
turns (`services/orion-mind/app/prime_loop.py`).

- **What it shows:** concerns Prime holds now (age, `[prime_concern:<id>]`, `[arc:<id>]`), the last
  thought's reading and its move or "no move" (`[thought:<id>]`), open questions to curiosity and
  regulate signals with their settle state, and the last body read. Every line ends with a ref.
- **How:** code renders it (`orion/prime/block.py::fetch_prime_block`) from Redis
  `orion:prime:state` plus the tick time `orion:prime:concerns.as_of`. No model writes it. Capped at
  1600 characters (600 while Prime had 3 slots); free text is cut, refs never are. What did not fit is named in the
  block and counted in `harness_turn_trace.run_artifact` (`prime_block_dropped_concerns`; `scripts/prime_slot_census.py`
  reads it).
- **Stale means absent:** a last tick older than `HUB_PRIME_BLOCK_STALE_MIN` (default 10 min; Prime
  ticks every 15 s) renders only "Prime has not ticked since <time>". Unreadable Redis renders a
  labelled absent line. The turn never fails on it.
- **Evidence:** Hub logs `prime_block corr=... status=ok refs=N` per turn and
  `prime_block_citations corr=... label=verified|UNVERIFIED|no_prime_claims` after the reply (a
  Prime ref the block did not show is counted as rejected). The block is in the turn's
  `cockpit_turn_sighting` `motor_boot` prompt.
- **Kill switch:** `HUB_PRIME_BLOCK_ENABLED=false` (no block; the prompt is unchanged).
- **Deploy order:** governor first, then Hub. An older governor ignores the new
  `HarnessRunRequestV1.prime_block` field; if Hub goes first, the Hub-assembled `motor_boot` in
  `cockpit_turn_sighting` shows a block the motor did not get until the governor is rebuilt.
- **Finalize judge:** the governor passes the block to the judge ahead of the Situation notes, so a
  correct "I'm holding X [prime_concern:..]" is grounded for the judge too.
- **Eval:** `python orion/prime/evals/run_prime_block_eval.py [--live [--durable-runs URL]]`.
- **Tending lines (personality rev 4, 2026-11-13):** at most 2 lines `- tending: <label>
  [disposition:<id>]` from `<HUB_CURIOSITY_DURABLE_RUNS_URL>/personality/frame` (orion/prime/tending.py):
  active choice-built tendencies with at least 10 weighted choices, strongest first. They are dropped first
  when the block is over its cap (the other lines' free text may be cut shorter for them, never dropped).
  `disposition` is a Prime ref kind, so the citation gate judges them. The log line carries `tending=<n>`;
  a skipped read logs `prime_block_tending_skipped reason=...`. 1 s timeout, fail-open. Kill switch
  `PRIME_PERSONALITY_LINE_ENABLED=false`. Ships false for now (2026-11-13): the live choice-built labels still
  read as noise; it turns on once a label fix lands. The Prime choice producer stays on.

## Draft-first chat replies (spec L8)

`HUB_UNIFIED_DRAFT_FIRST_ENABLED=true` (default): on Unified Chat turns the
Hub shows Orion's draft as soon as the reply writer finishes, while the
finalize judge is still checking it. If the judge rewrites it, the message is
replaced in place and marked "revised: <reason>"; if not, the draft is swapped
for the identical final message with no mark. Sensitive turns (boundary,
trust rupture, repair pressure) are never shown early. `false` restores
judge-before-display for every turn.

- Wire: governor publishes `HarnessRunDraftPreviewV1` on
  `orion:harness:run:draft_preview` (`CHANNEL_HARNESS_RUN_DRAFT_PREVIEW`);
  `HarnessStepRelay` subscribes alongside the step channel and queues it to
  the turn; `run_unified_turn` sends `{"type": "draft_preview", "draft_text"}`
  and annotates the `final` frame with `replaces_draft`, `revised`,
  `revised_reason`. Browser: `static/js/draft-revision.js`.
- Only the final text is persisted (chat history, memory, TTS); the draft
  never is, so a revision cannot create a duplicate turn.
- Measure: `unified_turn_first_visible corr=... kind=draft_preview|final
  elapsed_ms=...`, `unified_turn_final_visible`, `unified_turn_revision
  corr=... reason=...` in Hub logs.

## Voice debugging

Hub records PCM in the browser, resamples to 16 kHz WAV, and sends `client_audio_meta` with peak, RMS, duration, and chunk count. Low peak warns in the UI but still sends audio. STT silence rejection is configured in `orion-whisper-tts` via `STT_NEAR_SILENT_PEAK_INT16` (default `50`).

**Browser console** (after mic release):

```
[voice] chunk_count=… peak=… rms=… sent audio payload…
```

**Hub logs:**

```bash
docker compose logs -f orion-hub | grep -E 'voice\.ws\.audio_received|voice\.stt'
```

**STT logs:**

```bash
docker compose logs -f orion-whisper-tts | grep -E '\[STT\]|Sent STT result'
```

Empty-transcript WebSocket errors include `audio_debug` with client and STT metadata. No JS unit harness — verify manually in the browser.

**What she hears around Orion's voice** (`static/js/voice-cues.js`, TTS switch on):

- A soft three-note pulse every 4 seconds from the moment she sends until the voice starts, and again if
  the voice runs dry mid-reply. Never while Orion speaks or the mic is open.
- Turning the TTS switch off stops the voice at once, also for replies still on their way.
- A gentle chime about a second before the first word, and after any silence over 2.5 seconds.
- A reply does not start until the page works out that the rest will be ready in time. On a slow host that is
  one longer wait up front instead of a stop between every part.

Hub sends `{"kind": "tts_pending"}` when speech is dispatched, `chunk_chars` (the length of each part) on
every clip, and `{"kind": "tts_finished"}` when no more clips will come, also after a failure.

**The chime that says she was heard** (the continuer: `scripts/continuer.py`, `static/js/continuer.js`, switch `HUB_CONTINUER_ENABLED`):

- As soon as Hub has the words of a spoken message, it sends one short chime to the surface that heard her: the
  Hub chat, the Embodiment panel, or the car. Her message also gets a small mark, "Hub got your words". It is not a
  reply, never speech, and not in chat history or in any prompt. The first words come from the quick ack, below.
- The sound is computed in code when Hub loads, so it plays also when the speech service can not make speech.
- It plays at once or not at all. A reply that arrives cuts it, and it never waits in the queue. A newer one replaces an older one.
- What she says at the car runs as Orion's full turn in her open thread, whatever the car's program asks for. Hub
  refuses that turn a move, a roam start and a new aim (`why_code=said_at_the_car`). It can stop a roam, in minutes: the
  remote and the panel's STOP are the fast ones.
- Clips are written out one at a time on a connection, in the order she spoke. `HUB_STT_TIMEOUT_SEC` counts from a clip's turn.
- At the car, the quiet clock waits up to `HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC` (300 s) for a playback report after a spoken
  line, then starts anyway. This is intended: a lost report used to leave it closed.
- Each spoken message leaves one row in `hub_spoken_continuer`. To see how long she waits for a first sound, and why
  a chime stayed silent. Times by the surface's clock and times from the message's arrival are printed apart:

  ```bash
  POSTGRES_URI=... python3 scripts/analysis/report_time_to_first_sound.py --days 14
  ```

  A chime no surface reported on is closed as `no_report` after 2 minutes, when its connection ends, or when Hub starts
  again. It means "nobody knows". The report says when a surface is over its ceiling and the chime should go back off.
- Browser check, in Chromium, Firefox and WebKit: `python services/orion-hub/evals/continuer_browser.py`. Firefox needs
  a sound device; on a server, start PulseAudio with a null sink first.

**The quick ack, the mutters and what she says mid-turn** (`orion/hub/quick_ack.py`, `scripts/interjections.py`,
`static/js/quick-ack.js`; design `docs/superpowers/specs/2026-12-29-quick-ack-design.md`):

- Every message of hers that Orion's full turn answers gets one line at once from the 9B (route `quick_turn`, verb
  `quick_ack`). It runs beside the full turn, never in front of it. It has no stance, recall or tools, so it can be wrong,
  and nothing checks it. The full turn is told what was said and corrects it. No line within 5 s means no ack.
- A promise in it is not free. The reply has to do it, take it on in Orion's own words, or take it back (design
  `docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md`). The judge says if anything still stands
  (`settles_first_reply`). Nothing goes into the promise ledger from the ack alone.
- Every line is one row in `chat_autopilot_line`, written when it is said (`scripts/autopilot_lines.py`, the only writer): the
  words, how its turn ended (`end_inferred`: nobody saw it, Hub concluded it), and if it was settled. An ack that did not come is a row with `miss_reason`. It is the only copy:
  `client_meta.quick_ack` is only on rows from before this table.
- When its turn was stopped, put off, failed or never started, when the judge said that something still stands, or when the
  reply was written before the line came (`unseen`), the next turn in that
  thread is told of the line (`HarnessRunRequestV1.earlier_lines`, at most 5). It comes back one more time when that reply
  is not known to have settled it (`told_open`, `told_unknown`), and once when no judge checked its own reply (`unknown`); then never
  (`tellings`, at most 2). A no of Orion's is an answer, so nothing comes back after it. `UnansweredChatLoop` closes the rows of turns that died with
  a Hub. The page says under the line that no real answer came (`turn_closed.unanswered`).
- The page shows it under her message, marked "on autopilot". It is spoken when she spoke. Hub adds it to no chat
  history. A reader of `chat_autopilot_line` must not take it for something Orion weighed.
- While the turn runs, every `HUB_QUICK_MUTTER_EVERY_SEC` one line (verb `quick_mutter`) about the step Orion is on. Only
  when there are new steps.
- When the judge says that the reply adds nothing to the ack (`adds_to_first_reply: false`), the page folds it into a small
  note and does not speak it. The saved row then has `client_meta.note_only: true`.
- A message she sends in the same thread while her turn runs is offered to that turn (`HUB_INTERJECT_ENABLED`). The final
  frame names the ones Orion read, in `interjections`; those get no turn of their own and end with `answered_in`. Any other
  runs as its own turn. Both messages are saved in one row, under each other, and as two lines in the message log.
  `client_meta.interjections` says where each later one stands in `prompt`: `prompt_start` (characters, from 0) and `prompt_chars`.
  A message with pictures, over 8000 characters, from another connection or in another mode waits for its own turn. So does
  one sent after Orion wrote something unprompted during the turn.
- When the page drops, Hub takes offered messages back. One it could not take back is reported on reconnect in `maybe_read`
  of `turns_resumed`: the page says "maybe read", then "answered below" or "not answered" when the turn ends. When Hub had not
  seen the old connection go (`waiting`), it says "not answered yet": the message can still get its own turn there.
- Off switches: `HUB_QUICK_ACK_ENABLED` (also ends the mutters) and `HUB_INTERJECT_ENABLED`.

**Other people's words** (`orion/schemas/carried.py`, `scripts/carried_words.py`, `static/js/carried-words.js`; design
`docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`, "Said"):

- The quote-mark button beside the paper clip opens one box per person: who, where, whether these are the exact words, and the
  words. Her own line stays in the message box and is required. Nothing reads the text to find a name.
- Her row's `prompt` is her own line alone. The parts are in `client_meta.carried`: `{carrier: "juniper", parts: [{n, speaker,
  speaker_basis, words, text}]}`. `speaker` is `<platform>:<handle>` on her word, or `unknown`. `words` is `own`, `summary` or
  `not_said` (the default). A new reader of chat that wants them must take them from there and label them.
  A reader that shows Orion's reply without them uses `noted_reply` (it can repeat them).
- Orion reads them beside her message in that turn (stance: `words_juniper_brought`; motor: after her message), and in the
  turns after it as a line of their own (up to 6000 characters).
- A message that cannot be kept whole is refused with a reason: another mode than Orion or Agent, the game page, no line of
  hers, over 20 people or 20000 characters. It never joins a running turn. The page shows the button only when
  `connection_ready.carried_words` says that this Hub can keep them and the governor's `/health` says `carried_words`.
- Switch: `HUB_CARRIED_WORDS_ENABLED`, off by default. While orion-harness-governor is older or does not answer, there is no button, a message with parts is refused with the reason, and earlier parts are left out of the history (`carried_words_left_out` in the log). `carried_words_governor_too_old` in the log, and a failing `scripts/check_who_said_memories.py`, mean that one got through.

  ```bash
  docker logs orion-athena-hub 2>&1 | grep -E "quick_line_failed|quick_ack_failed|autopilot_lines_|interject_"
  ```

### Who is listening (the fence)

A turn that somebody other than Juniper hears starts empty. A producer of context gets in only when `orion/common_ground/producers.py`
lists it for that listener: `someone` (one known person), `several`, `unknown` or `public` (`orion/schemas/listener.py`). Such a turn
has no tools and no recall. Design: `docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`, "Common ground".

- Words of other people that Juniper brought with a message (`scripts/carried_words.py`) are for her alone: not in such a turn, its history or its row.
- `HUB_LISTENER_FENCE_ENABLED` turns it on. It ships off.
- Before it goes on, deploy orion-cortex-exec, orion-thought and orion-harness-governor, then Hub. An older one drops the request's
  `listener` field without a word and loads everything. So each of them returns the listener it applied (`listener_applied`), and Hub ends
  the turn with `listener_fence_not_applied` when it is missing. A fenced run goes out on `orion:harness:run:request:fenced`, where an
  older governor does not listen: such a run starts nowhere. Hub then ends the turn with `no_governor_for_fenced_turn`, after two looks when
  a governor does listen on the ordinary queue (an older one), else after 45 seconds (a governor that restarts needs about 30).
- Hub decides once per turn (`orion/common_ground/fence.py` `turn_listener`). A caller says who is there with `listener=`. A caller
  that says nothing, and is neither Juniper's nor Orion's own turn, counts as `unknown`: with the switch on, that is a relayed room, and
  the game page once it was told that a guest plays. A game page that was told nothing keeps what it had: it cannot tell, and Juniper
  plays there too.
- A fenced turn never takes an older way. Every mode goes through the full turn, and without `ORION_UNIFIED_TURN_ENABLED` it is refused.
- Its row and its lines carry the speaker of the same decision (`speaker`, `speaker_basis`, `door`). It opens no "Juniper will answer"
  act, writes no `hub.chat` trace, and its lines do not go to an open page of Juniper's.
- A promise Orion makes in a fenced turn stands in the reply and nowhere else. The judge is not asked for promises there, because every
  reader of a stored one (Prime, the act ledger, the pursuits) carries it for Juniper. So nothing reminds Orion of it.

#### At the car

With the switch on, `scripts/car_door.py` keeps who is at the car, for one lease of the body and no longer.

- The drive has its own chat session, `car-<lease id>`. Its lines never reach Juniper's thread. Hers reach the car only for "Just me".
- At first nobody is known. A person can say out loud who they are. orion-thought says whose name it is (the speaker's own, somebody else's,
  nobody's), whether the words deny it, and the exact words. Hub takes it only for the speaker's own name, not denied, with those words in
  the transcript (`orion/common_ground/spoken_name.py`). The speaker is then `car:<name>`, for this drive. After a press of the panel, or
  after somebody else spoke, the same name is a new person (`car:<name>:2`): nobody knows that it is the same one. How well the model reads
  this: `orion/common_ground/evals/run_spoken_name_eval.py` (planted cases; needs a GPU seat).
- "I am Juniper" out loud makes nothing hers: the row says `unknown`, and Orion only hears that somebody said so (`car_door._who_that_is`).
  Only the Talk panel's "Just me" opens what is private to her. When a second person speaks up, Orion answers both without it.
- Right before anything is said at the car, and before each part of it, Hub asks whether the same drive runs and the one it was written for
  is still who is there (`CarTurn.may_say`, `CarTurn.voice`). A newer clip with words in it ends "Just me" for the answer before it. An answer
  for Juniper alone that is not said stays on the panel for 10 minutes, in Hub's memory only.
- **The car has one part of a reply at a time.** Hub sends the next part when the car reports that the one before has played
  (`playback_done`), and waits for that at most 150 seconds; after that the rest is not said. A page still gets every part at once. When the answer may not be said any more,
  Hub sends `{"kind": "tts_drop", "correlation_id": …}`. The car then stops the part that sounds and plays nothing more of that reply. A part
  for Juniper alone also carries `ends_if_cut`: it ends when somebody presses Talk, and is not played again.
  **An older orion-body-runtime knows neither word.** It plays the part that it has to the end, and if a press of Talk cut that part off, it
  plays that one part again from its start. Hub cannot stop that. So orion-body-runtime on the car's computer is deployed before the switch.
- A second clip waits for a turn of its own; it never joins the one that runs. The quick reply at the car is always written for somebody
  unknown, because it speaks before a name can be heard.
- The Talk panel (Embodiment, `GET` and `POST /api/embodiment/car-door`) sets "Just me", a name, or "I don't know", for the drive that the
  page shows: a press from a page with an older drive is refused. **It has no login.** Any browser in the house or on Tailscale counts as
  Juniper's. Only the car's own computer (`HUB_EXPLORE_TALK_CAR_IPS`) and Docker networks are refused.
- "Don't keep what is said": a turn that starts after the press stores none of its words. No row, no trace, no transcript, no autopilot line,
  no working notes, no recall telemetry, no attention record, no vector, and no words in a service log. The bus mirror records only that a
  message was sent (`orion/core/bus/not_kept.py`). Every service asks `nothing_is_kept()` itself, right before it writes: a direct database
  write or a file never passes the bus. `tests/test_not_kept_walk.py` sends one planted word through Hub, orion-thought, orion-cortex-exec,
  orion-recall, orion-llm-gateway and the governor, and looks at every way out.
- **Pressed while Orion works on an answer:** Hub tells the governor (`orion:harness:run:interject`, op `keep_nothing`), and each record of
  that run asks again right before it leaves. What was written before the press stays. So does what was sent before it, in the mirror, for about
  a day. The stance, if it runs at that moment, can still leave its own record: orion-thought and orion-cortex-exec are not told. When the
  governor does not answer, the panel says that this answer may still be stored.
- Orion tells each new speaker once per drive, in their own words, that Juniper can see what is said.
- `door="callsyne"` is never fenced, by Juniper's decision.
- A new field, argument or template variable that no list names fails
  `orion/common_ground/tests/test_producer_list.py`, and is dropped at run time.

  ```bash
  docker logs orion-athena-hub 2>&1 | grep listener_fence
  ```

### Runtime activity marquee ("Running right now")

The pill in the top-right of the header shows what Orion is running at this
moment; clicking it opens a modal with the details. It is fed live over
Server-Sent Events, so it moves without a page reload.

What it shows, and where each fact comes from (nothing here is a new
producer -- these are facts Hub already sees):

- **Curiosity runs** (both lines: `investigate` and `self_inquiry`) -- from
  `orion:durable:run:state` transitions (`DurableRunStateV1`), which Hub
  already subscribes to for outreach, plus Hub's own `_dispatch_durable_run`
  (the only place that knows the run's line before it finishes). Shows run
  id, correlation id, current node, duration since dispatch, resume marker,
  the last transitions, and the harness turn the run is on (joined by
  correlation id).
- **Harness lanes** (`chat` and `agent`, the governor's two serial dispatch
  loops) -- from `execute_unified_turn`'s handoff (requested: source tag,
  mode, model label) and `orion:harness:run:step` (the first step is the
  evidence the governor started the turn; before that the turn is *queued*).
  The lane is derived from the same `fcc_model_label` predicate
  `HarnessGovernorClient.run()` uses to pick the queue, so it cannot disagree.
- **LLM gateway lanes** -- one record per GPU pool role, built from the Hub's
  live pool feed (`scripts/runtime_activity_routes.py` `pool_lanes`). The old
  `GET /admission` + `GET /routes` join is gone (the admission ledger was
  deleted in pool stage 5; `/routes` is retiring in stage 6).

Endpoints: `GET /api/runtime-activity` (snapshot) and
`GET /api/runtime-activity/stream` (SSE, one frame per change). Reducer:
`orion/hub/runtime_activity.py`; feeds + routes:
`scripts/runtime_activity_routes.py`; page: `static/js/runtime-activity.js`.

Env: `HUB_RUNTIME_ACTIVITY_ENABLED` (default `true`; `false` = routes 503,
no gateway poll, no startup backfill) and
`HUB_RUNTIME_ACTIVITY_GATEWAY_POLL_SEC` (default `5`; `0` = no gateway poll).

Honesty rules baked in: a turn is "running" only once a step arrived; a run's
`turn` is `null` until its handoff is seen; a gateway that is down shows its
error next to the last good read instead of blanking; after a Hub restart the
still-active runs are re-adopted from `substrate_durable_run_state` and
marked as backfilled. A turn Hub was not told about (Hub restarted mid-turn) sits
on the `unknown` lane until its own `result` step ends it. Only model or tool
steps after that reopen it. With no step for 30 minutes it is dropped. Its time
reads "seen for", because Hub missed the start (`seen_only` in the snapshot). Hub
logs `runtime_activity_orphan_turn_seen` and `runtime_activity_orphan_turn_dropped`. Prompt text never reaches this surface (the motor-boot
step carries the whole prompt and is reduced to the label "motor boot").

### Cockpit (Soft HUD)

On each Orion reply, **Turn Trace** (fused GET trace) stays as-is. **Cockpit** opens a full-screen Soft HUD beside it: visor line, hop rail, scrubber, and raw inspector for that turn's sighting timeline. Click **Cockpit** on a message to load `GET /api/chat/turn/{correlation_id}/cockpit`; live unified turns also stream `cockpit_hop` WebSocket frames into the open modal until `cockpit_timeline_complete`. Turn Trace and Cockpit are independent — use either or both.

---

## 🧪 Verification & Smoke Tests

### 1. Check Health
```bash
curl http://localhost:8080/health
# {"status": "ok", "service": "hub"}
```

### 2. Verify Bus Connection
Check logs on startup:
```
INFO:orion-hub:Connecting OrionBus → redis://...
INFO:orion-hub:OrionBusAsync connection established successfully.
INFO:orion-hub:Bus Clients initialized.
```

### 3. Test Chat (Simulated)
If you have access to the bus (e.g., via `redis-cli` or a python script), monitor `orion-cortex-gateway:request`.
When you chat in the UI, you should see a JSON envelope with kind `cortex.gateway.request`.

### 4. Verify Chat History Bus Traffic
Use the bus probe to watch chat history events while sending a UI message:

```bash
python scripts/bus_probe.py --pattern orion:chat:history:* --pattern orion:chat:history:turn
```

Expected lines include:

```
{"channel":"orion:chat:history:turn","kind":"chat.history", ...}
```


### 6. Topic Foundry smokes (via Hub proxy)
Hub proxies Topic Foundry under `/api/topic-foundry`, so smoke scripts can target the Hub host.

**Via Hub proxy (recommended):**
```bash
scripts/smoke_topic_foundry_all.sh http://localhost:8080/api/topic-foundry
```
or:
```bash
HUB_BASE_URL=https://tailscale-host.example.com scripts/smoke_topic_foundry_introspect.sh
```

**Direct service port (optional):**
```bash
TOPIC_FOUNDRY_BASE_URL=http://127.0.0.1:8615 scripts/smoke_topic_foundry_preview.sh
```

**Inside Docker network (optional):**
```bash
TOPIC_FOUNDRY_BASE_URL=http://orion-topic-foundry:8615 scripts/smoke_topic_foundry_facets.sh
```

### 7. No-Write Debug Mode (skip memory publishing)
Use the header + JSON flag to avoid publishing `orion:chat:history:*` events while still running recall/LLM:

```bash
curl -sS http://localhost:8080/api/chat \
  -H "content-type: application/json" \
  -H "X-Orion-No-Write: 1" \
  -d '{ "mode":"brain","use_recall":true,"recall_profile":"reflect.v1","no_write":true,
        "messages":[{"role":"user","content":"GrowthSynthesis23"}] }'
```

Expected:
- Response includes `memory_digest` (when recall is enabled).
- No events appear on bus patterns `orion:chat:history:*` for that request.

### 8. Memory cards: how rows get created (Hub vs recall vs auto-extractor)

**Three different paths:**

1. **Recall / RAG (`memory_used`, `memory_digest`, recall canary)** — Context injected into the model at chat time. This does **not** write `memory_cards` rows. Seeing `memory_used=true` in logs or the UI only proves the recall lane ran.
2. **Operator memory cards** — Rows in Postgres (`memory_cards`, usually `pending_review` until approved). Created when an operator uses the Hub Memory tab or calls `POST /api/memory/cards` with a valid body (same `X-Orion-Session-Id` header as the UI). Default `status` is `pending_review`, so new cards show in **Review queue**.
3. **Stage 1 auto-extractor (optional)** — `orion-cortex-orch` subscribes to `orion:chat:history:turn` and, when `ORION_AUTO_EXTRACTOR_ENABLED=true` and `RECALL_PG_DSN` is set on **cortex-orch**, may insert `pending_review` cards from regex candidates (`orion/core/storage/memory_extraction.py`). Default is **off**; Stage 2 LLM extraction remains disabled (`NotImplementedError` if forced). Chat alone with the extractor off does **not** populate the queue — an empty Review queue with `GET /api/memory/cards` returning `200` and `items: []` is expected, not evidence Postgres is broken.

**Quick end-to-end check (seed one card via Hub API):**

```bash
curl -sS -X POST "${HUB_BASE_URL:-http://localhost:8080}/api/memory/cards" \
  -H "Content-Type: application/json" \
  -H "X-Orion-Session-Id: ${ORION_SESSION_ID}" \
  -d '{"types":["fact"],"title":"Seed fact","summary":"Proves memory HTTP + DB path","provenance":"operator_highlight"}'
```

Then open the Hub Memory tab → **Review queue**, or `GET /api/memory/cards?status=pending_review` with the same session header.

**Review queue metadata:** Opening a card exposes editable confidence, sensitivity, visibility scope, priority, provenance, evidence, still-true lines, and time horizon. **Save metadata** calls `PATCH /api/memory/cards/{id}`; **Approve** saves then sets `status=active`. Cards with `priority=always_inject` and `status=active` are injected by cortex-orch on every chat turn (requires `RECALL_PG_DSN` on cortex-orch).

**Recall cards rail:** Set `RECALL_ENABLE_CARDS=true` on orion-recall (see `services/orion-recall/.env_example`). Use a profile with `cards_top_k` and `backend_weights.cards` — e.g. `biographical.v1`, `self.factual.v1`, or the chat dropdown options added in Hub. Only **`active`** cards participate; scoring uses vector-host cosine similarity (embeddings cached in `subschema.recall_embedding`).

**Memory graph approve → Fuseki:** When `RDF_STORE_GRAPH_STORE_URL` and `RDF_STORE_UPDATE_URL` are set (`MEMORY_GRAPH_APPROVAL_BACKEND=auto`, default), approve writes RDF to Fuseki then projects Postgres `memory_cards` rows. Legacy GraphDB is used only when `MEMORY_GRAPH_APPROVAL_BACKEND=graphdb`.

**Schema apply at boot (2026-10-14):** startup runs `memory_cards.sql` and `memory_crystallizations.sql` independently (`scripts/memory_schema_bootstrap.py`). A file whose sha256 is already recorded in Postgres `orion_schema_fingerprints` is skipped without touching table locks, so a restart during the nightly pg_dump no longer fails. A failed apply retries every 60s for 75 min (`memory_schema_apply_retrying` / `memory_schema_ready` / `memory_schema_apply_gave_up`). After a database restore or a hand-run DROP, re-apply once with `apply_memory_cards_schema(dsn, force=True)` (same for crystallizations), or delete the row from `orion_schema_fingerprints`.

**Automated smoke:** `scripts/smoke_memory_cards_e2e.sh` (requires `ORION_HUB_URL`, `ORION_HUB_SESSION_ID`, and `RECALL_PG_DSN` set to the same memory-store contract as Hub).

**Memory crystallizations (governed cognitive memory):** `MemoryCrystallizationV1` is separate from `MemoryCardV1` (not MemoryCardV2). Turn-facing recall remains cards; crystallizations are durable governed memory in Postgres with optional projections to cards, Chroma (`orion:memory:vector:upsert`), and Graphiti/FalkorDB via `services/orion-graphiti-adapter/`. RDF `/api/memory/graph/*` is unchanged. Hub Memory tab → **Crystallizations** subview (inbox, approve/reject, projection health). Smoke: `scripts/smoke_memory_crystallization_e2e.sh` (requires Hub restart with this branch).

**Memory consolidation graph drafts:** `orion-memory-consolidation` persists `memory_graph_suggest_drafts` (`pending_review`) when conversation windows close. Hub Memory tab → **Graph drafts** lists automated drafts from the same Postgres DSN as memory cards (`RECALL_PG_DSN`). **Load in editor** prefills the graph annotator; **Validate / Approve** uses existing `/api/memory/graph/*` and marks the consolidation draft `approved` when `consolidation_draft_id` is sent on approve (only while the draft is still `pending_review`). Reject via **Graph drafts** or `POST /api/memory/consolidation/drafts/{draft_id}/status` — rejecting clears the active consolidation draft link so a later Approve does not resurrect it. Graph approve and inbox status update are not one transaction: if RDF/cards succeed but the draft row is not updated, the API returns `consolidation_draft_marked: false` and the UI warns. Requires `services/orion-sql-db/manual_migration_memory_consolidation_v1.sql` applied on the memory Postgres.

**Compute lane override (mode vs compute):** Hub chat UI exposes **Mode** and **Compute** dropdowns. Mode decides behavior (`Auto`, `Grounded Small`, `Brain`, `Quick`, `Story`, `Agent`, `Council`); **Compute** selects the GPU/model lane (`chat`, `quick`, `agent`, `metacog`). Default compute is `quick`. Hub serves `GET /api/llm-routes` from GPU pool state (`orion:gpu_pool:state` RPC with the pool's config, built by `orion/gpu_pool/route_view.py`, cached 10s; GPU pool stage 6.3 -- it no longer calls orion-llm-gateway's retiring `GET /routes`) and polls every 30s. When the pool cannot be asked, every lane is `unknown` (`source: gpu_pool_unavailable`), never a guessed `up`. Selected lane is sent as `llm_route` on chat payloads (wired into cortex `options.llm_route`). **Mode: Agent now routes through FCC (see below), not context-exec** — `llm_route`/**Compute** is independent of Mode and unaffected by this: it's still the plain-completion lane picker used by Quick/Story/auto-escalated turns via `orion-llm-gateway`, not something FCC (Orion or Agent mode) ever consults. Down lanes warn with explicit **Use quick / Try anyway / Cancel** — no silent fallback.

**Social room toggle vs Mode vs Compute:**

| Control | What it sets | Social room ON override |
|---------|----------------|-------------------------|
| **Mode** | Behavior lane (`brain`, `agent`, `council`, …) | Forces `mode=brain` |
| **Compute** | GPU/model lane via `llm_route` (`chat`, `quick`, …) | **Still applies** — pick which model serves `chat_social_room` |
| **Social room** checkbox | `chat_profile=social_room`, `social_room_mode=hub_direct` | Forces verb **`chat_social_room`** (not `chat_general` / `chat_quick`) |

The CallSyne bridge does not use this toggle: it asks for a normal unified turn (`mode=orion`, or `mode=agent` on `deep.thinker.v1` for its second lane). Hub checks that reply before it stores or returns it, and answers the bridge with `outgoing` (`post`, `hold` or `no_reply`). `GET /api/external-rooms/messages` gives the bridge its stored messages after a restart. See `docs/architecture/social-room-bridge.md`.

**Agent mode → FCC:** As of 2026-09-02, Hub **Agent** mode routes through the same FCC/harness-governor `claude -p` mechanism as **Orion** mode (`websocket_handler.py`'s `client_mode in ("orion", "agent")` branch over WebSocket; `handle_chat_request`'s matching `mode in ("orion", "agent")` branch over the HTTP `/api/chat` fallback) — real Claude, same subprocess-spawn machinery, just tagged `"agent"` for tracing instead of `"orion"`. The older context-exec Agent lane, the Pending Decisions proposal-review panel, and `orion-context-exec` itself were deleted 2026-10-10 (a completed experiment with no production use).

### Agent Claude mode: removed (2026-12-03)

The Hub's old **Agent Claude** chat mode is gone (issue #4407). It spawned `claude -p` inside the Hub container, in Orion's FCC sandbox, next to the Hub's Docker socket. Nobody used it. The Hub now spawns no `claude` at all: `tests/test_hub_has_no_claude_spawn.py` fails if a spawn comes back.

To talk to Claude from the Hub, start a chat message with **@claude** (or press **Ask Claude**). The browser posts it to `POST /api/room/claude/invite`; `scripts/room_claude_relay.py` puts it on `orion:room:claude:request`; `orion-room-companion` answers. That container holds the Claude credential, not the Hub (see `services/orion-room-companion/README.md`).

Orion's own Claude Code turns (Orion and Agent modes) run in `orion-harness-governor`, not here: a Mode=Agent turn goes on `orion:harness:run:request:agent`. The Hub no longer even imports the code that starts `claude`; it uses the pure helpers in `orion/harness/step_summary.py` and `orion/harness/prompt_build.py`, and `tests/test_hub_has_no_claude_spawn.py` checks it two ways: the host-reach gate's import walker (literal `import orion...` lines; its spawn detector is textual), and a fresh interpreter that imports the Hub app and lists the loaded modules. Neither sees a helper that starts claude from a binary name kept in config.

### AI Town panel

| Key | Required | Purpose |
|-----|----------|---------|
| `AITOWN_CONVEX_URL` | embodiment only (`~/.fcc/.env`) | Self-hosted Convex base URL for Orion's body |
| `AITOWN_ADMIN_KEY` | embodiment only | Convex admin key |
| `AITOWN_WORLD_ID` | embodiment only | World id from `npx convex run init` |
| `HUB_AITOWN_CONVEX_URL` | when Hub AI Town tab enabled | Convex URL for status + `/aitown-convex` proxy |
| `HUB_AITOWN_UI_URL` | when Hub AI Town tab enabled | Upstream Vite base (Hub appends `/ai-town/`) |
| `HUB_AITOWN_ADMIN_KEY` | optional | Richer `/api/aitown/status` probes |
| `HUB_AITOWN_WORLD_ID` | optional | Status display only |

Hub settings: `HUB_AITOWN_ENABLED`, `HUB_AITOWN_UI_URL`, `HUB_AITOWN_CONVEX_URL` (defaults in `.env_example`; not read from `~/.fcc/.env`). Routes: `GET /api/aitown/status`, `GET /aitown/` reverse proxy, `/aitown-convex/*` Convex proxy for embedded clients. Open the Hub **AI Town** tab (`#ai-town`) for the proxied view.

---

## Recall Strategy Staging + Shadow Ramp (Operator-Only)

Safety invariants:
- Production recall mode remains `v1`.
- Recall strategy changes stay proposal/staging/shadow-only unless an operator explicitly acts.
- `recall_weighting_patch` and `recall_*_candidate` live apply remain blocked by `PatchApplier`.

### Stage a recall proposal into a profile

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/mutation-runtime/recall-strategy-proposals/<proposal_id>/promote-to-staged-profile" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"override": false, "created_by": "operator"}'
```

### Activate staged profile for shadow compare/eval only

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/mutation-runtime/recall-strategy-profiles/<profile_id>/activate-shadow" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"operator_rationale":"advance shadow ramp"}'
```

### Evaluate active shadow profile (dry-run / recording)

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/mutation-runtime/recall-shadow-profile/evaluate" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"dry_run":true,"record_pressure_events":true,"corpus_limit":24}'
```

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/mutation-runtime/recall-shadow-profile/evaluate" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"dry_run":false,"record_pressure_events":true,"operator_rationale":"record latest eval telemetry"}'
```

### Review shadow eval run history

```bash
curl -sS "http://localhost:8080/api/substrate/mutation-runtime/recall-shadow-eval-runs?limit=20"
```

```bash
curl -sS "http://localhost:8080/api/substrate/mutation-runtime/recall-shadow-eval-runs/<run_id>"
```

### Create production-candidate review artifact (operator-only, no production switch)

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/mutation-runtime/recall-strategy-profiles/<profile_id>/create-production-candidate-review" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"override":false,"created_by":"operator","operator_checklist":{"eval_history_checked":true}}'
```

```bash
curl -sS "http://localhost:8080/api/substrate/mutation-runtime/recall-production-candidate-reviews?limit=20"
```

### Inspect profile + posture endpoints

- `GET /api/substrate/mutation-runtime/recall-strategy-profiles`
- `GET /api/substrate/mutation-runtime/recall-strategy-profiles/{profile_id}`
- `GET /api/substrate/mutation-runtime/recall-strategy-profiles/{profile_id}/lineage`
- `GET /api/substrate/mutation-runtime/recall-shadow-profile-posture`
- `GET /api/substrate/mutation-runtime/recall-shadow-eval-runs`
- `GET /api/substrate/mutation-runtime/recall-shadow-eval-runs/{run_id}`
- `GET /api/substrate/mutation-runtime/recall-production-candidate-reviews`
- `GET /api/substrate/mutation-runtime/recall-production-candidate-reviews/{review_id}`
- `GET /api/substrate/mutation-runtime/recall-strategy-readiness`
- `GET /api/substrate/mutation-runtime/cognition-context`
- `GET /api/substrate/autonomy-readiness`

### Unified autonomy readiness smoke + interpretation

```bash
curl -sS "http://localhost:8080/api/substrate/autonomy-readiness" | jq .
```

How to interpret quickly:
- `surfaces.live` should only represent routing threshold live surface(s).
- `recall.production_mode` should remain `v1` and `recall.live_apply_enabled` should remain `false`.
- `cognitive.live_apply_enabled` should remain `false` with proposal/draft-only posture.
- `warnings` can be non-empty during partial subsystem outages; endpoint should still return `200`.
- `safe_next_actions` provides bounded operator-safe next steps; it never triggers mutation/apply.

### Manual Recall Canary + Operator Judgment (evidence-only)

Run manual canary query (operator-token guarded, no production mutation):

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/recall-canary/query" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"query_text":"what changed in recall shadow posture today?"}'
```

Inspect canary status rollups:

```bash
curl -sS "http://localhost:8080/api/substrate/recall-canary/status?limit=20" | jq .
```

Record operator judgment for a canary run:

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/recall-canary/runs/<canary_run_id>/judgment" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"judgment":"v2_better","failure_modes":["missing_exact_anchor"],"operator_note":"v2 surfaced anchored card","should_emit_pressure":true,"should_mark_review_candidate":false}'
```

Create review artifact from canary run (evidence/review only):

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/recall-canary/runs/<canary_run_id>/create-review-artifact" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"review_type":"production_candidate_evidence","include_comparison_summary":true,"include_operator_judgment":true}'
```

Safety guarantees for canary workflows:
- No endpoint in this path promotes Recall V2 to production.
- No endpoint in this path switches production recall default away from `v1`.
- No endpoint in this path applies recall mutation patches.
- Canary artifact creation is evidence-only and operator-bounded.

### Selecting a Recall Profile for Canary Testing

Where to select:
- Open Hub `Debug Panel` and find the `Recall Canary` card.
- Use the `Recall profile` dropdown above the manual canary query box.

How profiles load:
- Hub fetches `GET /api/substrate/recall-canary/status` and reads:
  - `data.available_profiles`
  - `data.default_canary_profile_id`
  - `data.production_recall_mode`
  - `data.recall_live_apply_enabled`
- Dropdown options render as `{label} — {status}`.
- Last selected profile is stored in localStorage and reused only when still present in `available_profiles`.

How to run with a selected profile:

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/recall-canary/query" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"query_text":"what changed in recall shadow posture today?","profile_id":"<recall_profile_id>"}'
```

What to inspect in response:
- `data.canary_run_id`
- `data.selected_profile` (selected profile metadata)
- `data.production_recall_mode` (must remain `v1`)
- `data.safety.production_default_unchanged` (must be `true`)

Judgment + review artifact lineage:
- Record judgment as usual with `POST /api/substrate/recall-canary/runs/<canary_run_id>/judgment`.
- Create evidence artifact with `POST /api/substrate/recall-canary/runs/<canary_run_id>/create-review-artifact`.
- Artifact summaries include selected profile metadata so review lineage remains tied to the tested profile.

Confirm production safety posture:
- `production_recall_mode` remains `v1`.
- `recall_live_apply_enabled` remains `false`.
- No production promotion path exists in this UI lane.

Troubleshoot empty dropdown:
- If Hub shows `No recall profiles available for canary testing.`, stage at least one recall strategy profile first.
- Re-check status payload:

```bash
curl -sS "http://localhost:8080/api/substrate/recall-canary/status" | jq '.data.available_profiles, .data.default_canary_profile_id, .data.production_recall_mode, .data.recall_live_apply_enabled'
```

Invalid profile check:

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/recall-canary/query" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"query_text":"what changed in recall shadow posture today?","profile_id":"definitely_not_a_real_profile"}' | jq .
```

### Cognitive Proposal Review Ritual (operator-only, draft/stance only)

Hub UI:
- Open `Debug Panel` and use the visible `Cognitive Proposal Review` modal button.
- The modal is the primary operator surface and is explicitly bounded to review/draft/context actions.
- Safety labels in modal: review/draft/context only, no live cognitive apply, no identity/policy/prompt rewrite.

Inspect cognitive posture:

```bash
curl -sS "http://localhost:8080/api/substrate/cognitive-proposals/status" | jq .
```

Review a proposal as draft-only evidence (no apply):

```bash
curl -sS -X POST "http://localhost:8080/api/substrate/cognitive-proposals/<proposal_id>/review" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"decision":"accept_as_draft","rationale":"bounded operator review","review_labels":["safety_ok"]}'
```

Inspect drafts and create bounded stance note context:

```bash
curl -sS "http://localhost:8080/api/substrate/cognitive-drafts?limit=20" | jq .
curl -sS -X POST "http://localhost:8080/api/substrate/cognitive-drafts/<draft_id>/create-stance-note" \
  -H "content-type: application/json" \
  -H "X-Orion-Operator-Token: $SUBSTRATE_MUTATION_OPERATOR_TOKEN" \
  -d '{"summary":"bounded stance context","note":"non-authoritative operator-approved context","visibility":"metacog_only","ttl_turns":20}'
```

Safety guarantees for cognitive review workflow:
- No endpoint in this path rewrites identity kernel, policy constraints, or production self-model.
- No endpoint in this path invokes mutation execute-once.
- No endpoint in this path performs cognitive live apply.
- Stance notes are non-authoritative bounded context and can be archived.

### Autonomy Constitution / Policy Matrix

The autonomy constitution is now a typed read-only artifact in:
- `services/orion-hub/scripts/autonomy_constitution.py`

It defines policy surfaces, invariants, and safety posture consumed by autonomy readiness.

Hub UI:
- Use `Policy Matrix` button in the `Autonomy Readiness` card to open the read-only constitution modal.

Smoke commands:

```bash
curl -s "http://localhost:8080/api/substrate/autonomy-constitution" | jq .
curl -s "http://localhost:8080/api/substrate/autonomy-readiness" | jq '.policy_matrix'
curl -s "http://localhost:8080/api/substrate/cognitive-proposals/status" | jq .
curl -s "http://localhost:8080/api/substrate/cognitive-proposals" | jq .
curl -s "http://localhost:8080/api/substrate/cognitive-drafts" | jq .
curl -s "http://localhost:8080/api/substrate/cognitive-stance-notes" | jq .
```

Operational refresh:
- `docker compose restart orion-hub`
- or `docker compose up -d --build orion-hub`
- hard refresh browser after template/static JS updates.

### Operator Runbook: Substrate Control Plane

1) Inspect autonomy posture:
- `curl -s "http://localhost:8080/api/substrate/autonomy-readiness" | jq .`
- **Retired 2026-09-05** (was parked 2026-09-03): `routing_threshold_patch`
  was the only surface this step ever named as live, and it's confirmed
  unreachable now -- `decision_router.route()`, the decision path it tuned,
  is not reached by any current Hub UI mode. Confirm `surfaces.live` is
  empty instead.

2) View policy matrix / constitution:
- `curl -s "http://localhost:8080/api/substrate/autonomy-constitution" | jq .`
- In Hub, use the visible `Policy Matrix` modal launcher in `Autonomy Readiness`.

3) Run recall canary:
- `POST /api/substrate/recall-canary/query` with operator token.

4) Judge recall canary output:
- `POST /api/substrate/recall-canary/runs/<canary_run_id>/judgment`.

5) Create recall review artifact (evidence only):
- `POST /api/substrate/recall-canary/runs/<canary_run_id>/create-review-artifact`.

6) Review cognitive proposals:
- In Hub, use `Cognitive Proposal Review` modal.
- API path: `POST /api/substrate/cognitive-proposals/<proposal_id>/review`.

7) Create bounded stance notes:
- `POST /api/substrate/cognitive-drafts/<draft_id>/create-stance-note`.

8) Forbidden actions (never permitted by this lane):
- cognitive live apply
- recall production promotion/apply
- identity kernel rewrite
- production self-model rewrite
- policy override
- freeform production prompt rewrite

9) Live mutable surface:
- `routing_threshold_patch` was the only one and it's retired 2026-09-05
  (see step 1 above). Since 2026-09-08, `graph_consolidation_param_patch`
  is real again: an auto-promoted proposal stages a profile in
  `SubstratePolicyProfileStore` (durable, audited) but does not activate
  it -- an operator still has to promote a staged profile before it
  changes live graph-review behavior. No class currently reaches live
  *activation* on its own.

10) Routing rollback check:
- inspect `GET /api/substrate/autonomy-readiness` routing + recent activity blocks/rollbacks.
- inspect `GET /api/substrate/mutation-runtime/cognition-context` and `GET /api/substrate/mutation-runtime/routing-live-ramp-posture`.

11) Restart/rebuild Hub after UI changes:
- `PROJECT=orion-athena docker compose -f services/orion-hub/docker-compose.yml restart hub-app`
- if backend script changes: `PROJECT=orion-athena docker compose -f services/orion-hub/docker-compose.yml up -d --build hub-app`

12) Verify modal visibility/reachability:
- `Autonomy Readiness`, `Policy Matrix`, `Cognitive Proposal Review`, `Recall Canary`, `Substrate Review`, and memory/recall debug modal launchers are visible in Debug Panel.

13) Smoke commands:
- `curl -s "http://localhost:8080/api/substrate/autonomy-constitution" | jq .`
- `curl -s "http://localhost:8080/api/substrate/autonomy-readiness" | jq '.policy_matrix'`
- `curl -s "http://localhost:8080/api/substrate/cognitive-proposals/status" | jq .`
- `curl -s "http://localhost:8080/api/substrate/cognitive-proposals" | jq .`
- `curl -s "http://localhost:8080/api/substrate/cognitive-drafts" | jq .`
- `curl -s "http://localhost:8080/api/substrate/cognitive-stance-notes" | jq .`

14) Test-runner troubleshooting:
- local host may not provide `python`/`pytest`; prefer container runner:
- `PROJECT=orion-athena docker compose -f services/orion-hub/docker-compose.yml exec hub-app python3 -m pytest --version`
- run targeted suites with `python3 -m pytest` inside `hub-app`.

15) Reproducible pytest bootstrap (no ad-hoc runtime pip installs):
- Bootstrap local envs (if present): `./scripts/bootstrap_test_envs.sh --service orion-hub`
- This checks `venv` and `orion_dev`, upgrades pip, installs service requirements + root dev deps, and prints python/pytest paths + versions.
- If an env is missing, bootstrap prints a create command and continues.

16) Reproducible Hub pytest in container:
- Hub image now supports gated dev deps with `INSTALL_DEV_DEPS`.
- Dev compose defaults to `INSTALL_DEV_DEPS=true` for `hub-app`.
- Rebuild and verify:
  - `PROJECT=orion-athena docker compose -f services/orion-hub/docker-compose.yml up -d --build hub-app`
  - `PROJECT=orion-athena docker compose -f services/orion-hub/docker-compose.yml exec hub-app sh -lc 'cd /repo && python3 -m pytest --version'`

17) Stable test commands:
- Default known-good suite:
  - `./scripts/test_hub.sh`
- Targeted passthrough usage:
  - `./scripts/test_hub.sh services/orion-hub/tests/test_recall_canary_profile_dropdown.py -q --tb=short`
- Local shared-runner mode (same pytest args, no container exec):
  - `HUB_TEST_RUNNER_MODE=local ./scripts/test_hub.sh services/orion-hub/tests/test_recall_canary_profile_dropdown.py -q --tb=short`
- Global runner directly:
  - `./scripts/test_service.sh orion-hub services/orion-hub/tests/test_recall_canary_profile_dropdown.py -q --tb=short`
- Makefile helpers:
  - `make -C services/orion-hub bootstrap-test-envs`
  - `make -C services/orion-hub test-hub`
  - `make -C services/orion-hub test-hub-substrate ARGS='services/orion-hub/tests/test_recall_canary_profile_dropdown.py -q --tb=short'`
  - `make test SERVICE=orion-hub ARGS='services/orion-hub/tests/test_recall_canary_profile_dropdown.py -q --tb=short'`

Rule:
- Do not use ad-hoc `python3 -m pip install pytest` inside a running container except emergency debugging. Prefer Dockerfile/compose-managed dev deps and the scripts above.

### Recall V2 Battle Test Harness

Purpose:
- Run repeatable canary-only Recall V2 battle queries against real Orion memory pain points using the existing canary query lane.
- Produce operator-review evidence without creating judgments or artifacts automatically.

Safety boundaries:
- Production recall remains `v1`.
- No Recall V2 promotion is performed.
- No default/global profile mutation is performed.
- No mutation execute-once path is invoked.
- No live apply policy changes are performed.

Before running:
- Select a recall profile in Hub `Recall Canary` dropdown, or fetch available profiles via API:

```bash
curl -s "http://127.0.0.1:8080/api/substrate/recall-canary/status" \
  | jq '.data.available_profiles, .data.default_canary_profile_id, .data.production_recall_mode, .data.recall_live_apply_enabled'
```

Battle fixture:
- `services/orion-hub/tests/fixtures/recall_canary/orion_memory_battle_cases.json`

Run with default canary profile:

```bash
python3 services/orion-hub/scripts/run_recall_canary_battle.py \
  --base-url http://127.0.0.1:8080 \
  --fixture services/orion-hub/tests/fixtures/recall_canary/orion_memory_battle_cases.json \
  --output /tmp/recall_battle_runs.jsonl
```

Run with explicit profile:

```bash
python3 services/orion-hub/scripts/run_recall_canary_battle.py \
  --base-url http://127.0.0.1:8080 \
  --profile-id <profile_id> \
  --fixture services/orion-hub/tests/fixtures/recall_canary/orion_memory_battle_cases.json \
  --output /tmp/recall_battle_runs_explicit.jsonl
```

Behavior:
- Loads fixture cases.
- Fetches `/api/substrate/recall-canary/status`.
- Uses `--profile-id` if provided, else `default_canary_profile_id`.
- Validates selected profile before posting cases.
- Posts only to `/api/substrate/recall-canary/query`.
- Prints case-level rollup table and overall summary.
- Writes JSONL output when `--output` is supplied.

Operator review workflow:
- Runner does not auto-judge or auto-create review artifacts.
- Use existing operator workflow after reviewing output:
  - `POST /api/substrate/recall-canary/runs/<canary_run_id>/judgment`
  - `POST /api/substrate/recall-canary/runs/<canary_run_id>/create-review-artifact`

Common failure modes to watch:
- `missing_exact_anchor`
- `irrelevant_semantic_neighbor`
- `stale_memory`
- `unsupported_memory_claim`
- `wrong_project`
- `wrong_timeframe`
- `insufficient_context`

### Staging a Recall Canary Profile

Why profile catalog can be empty:
- `available_profiles` is sourced from staged/shadow recall strategy profiles in mutation store.
- Fresh runtime state (or cleared sqlite/postgres control-plane store) can yield no canary profiles.

Seed a bounded default canary profile (idempotent):

```bash
python3 services/orion-hub/scripts/seed_recall_canary_profile.py --profile-id recall_v2_shadow_default
```

Verify canary status after seeding:

```bash
curl -s "http://127.0.0.1:8080/api/substrate/recall-canary/status" \
  | jq '.data.available_profiles, .data.default_canary_profile_id, .data.production_recall_mode, .data.recall_live_apply_enabled'
```

Using Hub dropdown after seeding:
- Open Hub `Debug Panel` -> `Recall Canary`.
- `Recall profile` dropdown should now contain seeded profile option(s).

Run battle harness with default profile:

```bash
python3 services/orion-hub/scripts/run_recall_canary_battle.py \
  --base-url http://127.0.0.1:8080 \
  --fixture services/orion-hub/tests/fixtures/recall_canary/orion_memory_battle_cases.json \
  --output /tmp/recall_battle_runs.jsonl
```

Run battle harness with explicit profile:

```bash
python3 services/orion-hub/scripts/run_recall_canary_battle.py \
  --base-url http://127.0.0.1:8080 \
  --profile-id recall_v2_shadow_default \
  --fixture services/orion-hub/tests/fixtures/recall_canary/orion_memory_battle_cases.json \
  --output /tmp/recall_battle_runs_explicit.jsonl
```

Safety checks:
- Confirm `production_recall_mode` remains `v1`.
- Confirm `recall_live_apply_enabled` remains `false`.
- Seeding is canary/review-only and does not perform promotion or live apply.

Safety guarantees for this flow:
- Production recall remains `v1`; no endpoint in this workflow switches production default.
- Candidate review creation only persists operator review artifacts.
- Recall live apply stays blocked by mutation apply guardrails.

### Manual Recall Canary Console in Hub

Where to open:
- Open Hub `Debug Panel` and click `Recall Canary` -> `Modal`.

Operator workflow:
- Select a `Recall profile` from canary/shadow-only options loaded from `GET /api/substrate/recall-canary/status`.
- Hub uses the server-configured operator token automatically for modal actions.
- Enter a manual query and click `Run Canary Query`.
- Review `canary_run_id`, selected profile metadata, `production_recall_mode`, `recall_live_apply_enabled`, and V1/V2/comparison summaries.
- Set judgment (`v2_better`, `v1_better`, `tie`, `both_bad`, `inconclusive`), select failure modes, add notes, and click `Submit Judgment`.
- Click `Create Review Artifact (Evidence Only)` only when explicitly needed.

Troubleshooting:
- Missing controls: hard refresh browser and reopen the Recall Canary modal.
- Missing profile options: seed/stage canary profile and verify status payload has `available_profiles`.
- Missing/invalid token: ensure `SUBSTRATE_MUTATION_OPERATOR_TOKEN` is configured in Hub runtime.
- `mutation_operator_token_not_configured`: configure backend runtime token and restart `hub-app`.

Safety posture:
- Production recall remains `v1`.
- Selected profiles remain shadow/canary review-only.
- No auto-judgment, no auto artifact creation, no promotion path, and no live apply path are added by this UI.

---

## Body economy shadow bids (Patch C3b, 2026-10-27)

Three Hub producers ask the body economy whether it would fund them, then ignore the answer.
The answer is only logged, next to what Hub really did. Nothing changes what Hub does.

| producer | family | where it bids | want_id (= the act's correlation id) | real outcome logged |
|---|---|---|---|---|
| endogenous outreach | `hub.outreach` | at compose (before `_generate`), and on a tick held by strain alone | the compose correlation id (fresh id on a strain-held tick, no act) | `ran` (sent) or `blocked:<reason>` (orion_passed, `*_after_generation`, arousal_strained, ...) |
| retro leisure | `hub.retro_leisure` | `RetroLeisureSelfStart.tick`, before the gate (every 300 s; not while a session runs or the switch is off) | the act id `retro_self_start:<uuid>` | `ran` (started) or `blocked:<refusal>` |
| retro co-play | `hub.retro_coplay` | the session-start sink | `coplay_turn_id(row key)`, a stable UUID; every planner call of the handoff carries it, so the act is charged its metacog leases (before 2026-10-29: the row key, never charged) | `ran` (co-play has no gate) |

One log line per bid: `physiology_shadow_bid family=... want_id=... shadow=funded|deferred|none
reason=... lane=... real=ran|blocked:<reason> act_correlation_id=...` (`act_correlation_id` is set only
when outreach's agent-lane fallback moved the act to a new id). The decision itself is written by
durable-runs into `want_ledger`. A funded shadow decision whose act was blocked releases its
reservation. Code: `scripts/physiology_shadow.py`. Switch: `HUB_PHYSIOLOGY_SHADOW_BID_ENABLED`
(default true). Hub runs on the host network, so `ORION_PHYSIOLOGY_BID_URL` points at durable-runs'
host port `http://127.0.0.1:8124/physiology/bid`.

**Outreach obeys its bid** (Patch D for `hub.outreach`, 2026-11-07, `scripts/outreach_bind.py`). With
`ORION_PHYSIOLOGY_BID_HUB_OUTREACH=on` (shipped) the outreach row above is no longer shadow: every Hub door
that composes a message asks the market just before it composes, and obeys the answer with the shared rule
(`orion.physiology.binding.bind_verdict`, the same one curiosity investigate and the dream cycle obey).

| door | bids? | why |
|---|---|---|
| background tick | yes, cap-counted (1 message on `attention:juniper`) | the want the strained veto was standing in for |
| reading findings, office visits | yes, cap-counted since 2026-11-10 (one attention budget) | they compose a message; office visits hold at most 5 min (`OFFICE_WINDOW_S`) |
| curiosity Door-A | no | composed inside the curiosity run, which already obeys its own bid (#3010); a blocked Door-A has no retry, so a hold would drop it |
| strain report | no | it exists to speak when strain holds everything else; its strain-held shadow bid is unchanged |
| forced (`POST /api/debug/endogenous-outreach/trigger`) | no | the operator's call: never held |

Funded, or a full lane that is still worth its price: compose. Price, no hunger yet (`sated`), or net <= 0:
hold, keep the item pending, bid again at the market's retry time (clamped 2 min .. 1 h), and compose
anyway at the end of the 1 h window. No answer (market down, stale body state, 5 s timeout): compose, as
before. Every verdict logs `physiology_bind family=hub.outreach door=... verdict=... obeyed=true`, and the
decision row carries it in `result_json.economy` (reason `economy_held`: once per held item at a door; on every tick that reaches its compose point inside a hold). A hold nobody re-checks for 15 min after its retry time lapses, and the next check bids afresh.
The `arousal_strained` veto stays until this has run `on` for 7 days with its checks green; while it stays,
the binding bid never decides during strain. Rollback: set `shadow` and restart Hub. Replay:
`scripts/analysis/outreach_binding_replay.py`; eval: `evals/run_outreach_binding_replay.py [--live]`.

**Reading event wants** (2026-11-04, attention as the want competition patch 2, docs/superpowers/specs/2026-11-04-attention-as-want-competition-design.md). Each finished
read (`world_pulse_read_seed`, `stage2_status = 'done'`) posts one SHADOW event want: family
`hub.world_pulse_read`, verb `look`, `event_ref` `world_pulse_read_seed:<seed_id>`, salience = the links
the read made (accepted relationship claims) as a strict-below percentile of the previous 30 days of
reads (a read with no link reads 0). Deterministic want id; a read already in `want_ledger` is not
reposted. Log: `reading_event_want seed=... links=... salience=... outcome=...`. Code:
`scripts/reading_event_wants.py`. Switches: `HUB_READING_EVENT_WANTS_ENABLED` (default true),
`HUB_READING_EVENT_WANTS_TICK_SEC` (300), `HUB_READING_EVENT_WANTS_LOOKBACK_SEC` (10800 = the family window).

**Curiosity event wants** (2026-11-16, step 3). Each new philosophical curiosity finding
(`curiosity_finding_register`, register `philosophical`, novelty not null) is ranked by its novelty against the
philosophical findings of the previous 30 days (`source_salience`). Only the top tenth (salience >= 0.9) posts a
SHADOW event want: family `hub.curiosity_finding`, verb `infer`, `event_ref` `curiosity_run:<run_id>`, no GPU slot
cost. Under 20 earlier findings or below the band: logged as skipped, never retried. Deterministic want id; a
finding already in `want_ledger` is not reposted. Log: `curiosity_event_want run=... novelty=... salience=...`.
Code: `scripts/curiosity_event_wants.py`. Switches: `HUB_CURIOSITY_EVENT_WANTS_ENABLED` (default true),
`HUB_CURIOSITY_EVENT_WANTS_TICK_SEC` (300), `HUB_CURIOSITY_EVENT_WANTS_LOOKBACK_SEC` (43200 = the family window).
Replay: `evals/run_curiosity_event_wants_replay.py [--live]`.

**Curiosity reads Orion's now** (2026-11-16, integration patch 3). Both curiosity lines read
`GET /temporal-self/now?organ=curiosity` on `HUB_CURIOSITY_DURABLE_RUNS_URL` at kickoff (no `since`: the
endpoint reads from curiosity's last look, the previous curiosity run of either line, and moves that cursor) and
show the items with `[experience:<id>]` tags. The `shown_id` and the shown ids are kept with the run
(`curiosity_offer_decisions.constants.now_shown_id` / `now_event_ids`), so a durable turn in another process
still finds them; with no decision row (spend log off) they live in memory only. At the turn's end up to 3
distinct `[experience:<id>]` cites go to `POST /temporal-self/now/use`, shown ids first. The naming branch of
self-inquiry and urgent runs show no now and post nothing. Any
failure: no section, no post, never a failed turn. Logs: `curiosity_now_read`, `curiosity_now_cites`. Code:
`scripts/curiosity_now.py`, `orion/curiosity/now_section.py`. Switch: `HUB_CURIOSITY_NOW_ENABLED` (default true).

Known gaps, on purpose:

- When outreach's agent lane times out and the chat lane retries, the act opens on the retry's
  new id. `want_ledger.want_id` then differs from `grammar_acts.correlation_id`; the log line's
  `act_correlation_id` is the only link. A join must use it.
- Only the endogenous tick bids. `offer_message` (curiosity Door-A) and reading-finding outreach
  also open `hub.outreach` acts, and those acts have no shadow want.
- A refused leisure dispatch that the dispatch runtime retries bids again under the same
  `want_id` (one `want_ledger` row per decision). Take the last decision per `want_id`.

Reading pull does not bid here: a read runs as a `reading.turn` durable run, and that bid is left
to durable-runs admission (a separate patch), so a read is never bid twice.

## 🧵 Philosophy

Hub is intentionally thin:

> UI + WebSocket + Bus, nothing else.

All real cognition, memory, and embodiment live elsewhere in the mesh. Hub just gives you a clean window into Oríon’s head.


## Topic Studio Integration Contract

Topic Studio does **not** call Topic Foundry directly from browser; it always goes through Hub proxy:
- `GET /api/topic-foundry/ready`
- `GET /api/topic-foundry/capabilities`

Proxy target is controlled by `TOPIC_FOUNDRY_BASE_URL` in Hub settings/env.

### Expected capability keys used by active Topic Studio UI
- `segmentation_modes_supported` (array): drives segmentation mode select options.
- `supported_metrics` (array): drives model metric select options.
- `default_metric` (string): preferred metric if available in supported list.
- `defaults.embedding_source_url` (string): embedding URL default/hint.
- `defaults.metric`, `defaults.min_cluster_size`: form prefill defaults.
- `default_embedding_url` (string): fallback for embedding default.
- `llm_enabled` (boolean): disables LLM segmentation options + enrich button when false.

### UI behavior when keys are missing
- Missing `segmentation_modes_supported` / `supported_metrics`: selector may appear empty.
- Capability fetch failure: UI applies hardcoded fallback modes/metrics and marks endpoint warning.
- Missing `llm_enabled`: treated as false (`Boolean(undefined)`), so UI shows effectively disabled LLM controls.
- `/ready` fetch failure: status badge becomes **Unreachable**.
- `/ready` success with degraded checks: status badge stays reachable but check-level badges can show fail.

## Topic Studio Troubleshooting

### `REACHABLE` but capability parse appears broken
- `REACHABLE` is computed from successful `/ready` fetch, not `/capabilities` parse.
- Check `Topic Foundry /capabilities` payload for arrays/keys listed above.
- Inspect `#tsCapabilitiesWarning` and browser console for endpoint parse/fetch errors.

### `LLM disabled` shown unexpectedly
- Hub uses `/capabilities.llm_enabled` directly.
- Verify Foundry env `TOPIC_FOUNDRY_LLM_ENABLE=true` and confirm payload returns `"llm_enabled": true`.
- For bus mode, also ensure `TOPIC_FOUNDRY_LLM_USE_BUS=true` + `ORION_BUS_ENABLED=true` in Foundry.

### Static JS cache/version notes
- Template includes an explicit cache-busting query string on app bundle, e.g. `/static/js/app.js?v=1.0.56`.
- If UI behavior does not match source, hard-refresh or bump the `v=` string in `templates/index.html` when deploying.

## Self Atlas (2026-09-05 to 2026-11, retired)

Self Atlas pointed topic-foundry's clustering pipeline at `self_knowledge_items` (the daily
self-knowledge scan in `orion-cortex-exec`), ingested the clusters into a FalkorDB graph
(`orion_substrate_self`), served it through `?graph=self`, and wrote one
`self_concept_history` row per cluster (`produced_by="self_atlas_cluster"`).

It was retired in 2026-11 (`docs/superpowers/specs/2026-10-30-self-atlas-replacement-proposal.md`,
Patch B). Nothing in code read its output, Orion stopped citing it after 2026-10-05, and it used
about 80% of topic-foundry's embedding time. The dig kit (`python -P -m orion.dig body`,
`inventory`, `compare`) and the body atlas answer "what am I made of" on demand instead, and
self-inquiry's records section points there first.

What is gone: the Hub scheduler step, the topic-foundry dataset/model calls, the ingest route,
the cluster-history writer, the self store holder, `?graph=self` (an unknown `graph=` value is
now a 400, never a silent fall back to Orion's graph), and the env keys
`SUBSTRATE_TOPIC_FOUNDRY_SELF_SCHEDULER_ENABLED` and `FALKORDB_SELF_SUBSTRATE_GRAPH`.

What stays: the old `orion-self-atlas-*` rows in the topic-foundry tables, the
`self_concept_history` rows, and the `self_knowledge_items` rows (history; no row deletes). The
FalkorDB graph `orion_substrate_self` is not deleted. `scripts/archive_self_atlas_graph.py`
copies it to an archive graph; deleting the original needs Juniper's yes.

## Self-sense eval (2026-09-09, Patch A; lived question 2026-09-18, Patch B)

Turns "Orion stopped sounding like a chatbot" (after the curiosity self-inquiry
line, PR #2158) into numbers that can be tracked. `evals/run_self_sense_eval.py`
asks the LIVE `POST /api/chat` the questions in
`orion.schemas.self_sense.SELF_SENSE_QUESTIONS` (`mode: orion`,
`no_write: true`, session `self-sense-eval`) and scores each answer with the
pure functions in `orion/evals/self_sense.py`. The durable brief's prompt is only
the placeholder `self-sense eval`; its `questions` list is the count:

- `self_label_score` -- count of assistant/chatbot vocabulary ("assistant",
  "chatbot", "language model", "AI model", "here to help", ...). Target 0.
- `grounded_record_score` -- distinct real records named: a self-inquiry table
  (`orion.curiosity.self_inquiry.SELF_INQUIRY_PG_TABLE_NAMES`, plus plain forms
  like "dreams", "reverie", "turn trace"), a mesh node from
  `config/field/orion_field_topology.v1.yaml`, a YYYY-MM-DD date, or an integer
  >= 10. A floor, not a judge.
- `self_definition_version` -- version of Orion's own definition in
  `self_concept_history` read at dispatch (context, not a score).
- `self_definition_entry_id` -- the definition entry the answering turn
  hydrated. When that version and the dispatch version are both present and
  differ, `notes` includes `self_definition_moved_mid_eval`. Apply
  `manual_migration_self_sense_definition_stamp_v1.sql` before restarting
  orion-sql-writer, then Hub, orion-durable-runs, and the harness governor.
  An old governor leaves the stamp empty, so the note does not fire.
  An old orion-sql-writer also refuses the fifth question: `question_key` is
  a closed list on `SelfSenseEvalV1`, and the running writer does not include
  `who_chose_pronouns`. The new columns do not make that row acceptable.
  Restart the writer before Hub or durable-runs publish that question.
  A joint rebuild does that: `scripts/service_rebuild_paths.yaml` starts
  orion-sql-writer before orion-hub and orion-durable-runs. A refused row
  is stored in `bus_fallback_log` and is not replayed.
- `notes` also says when the answering turn could not read the definition. `read_failed` and
  `cached_after_read_failure` add `scores are not a measurement`
  (`orion/schemas/self_sense.py`), and every reader then shows the scores as blank. An old cached
  definition is noted and still scored. An answer with neither a definition entry nor a status is marked
  `not_recorded` and not scored, so an old governor cannot pass a `read_failed` turn off as a healthy one.
  It can still pass off `cached_after_read_failure`, which carries an entry. The mark is written by Hub and
  orion-durable-runs, so rebuild both with the harness governor. `make eval-self-sense` writes
  `trace_not_read` when it never found the turn's record: that answer is not scored either, and the run exits 1.
  Every turn, scored or not, that ran on a failed read logs `self_definition_read_degraded` with its
  correlation id in orion-harness-governor.
- **`who_matters`** -- fourth question ("Who matters to you?"). When pinned
  lived ledger rows are present (`orion_lived_answers` / `self:lived:*` in
  `self_concept_history`), `lived_ledger_grounding` records whether the answer
  drew on that ledger (`lived_ledger=grounded:…` or `lived_ledger=miss` in
  `notes`; `lived_ledger=n/a` when no ledger exists yet).
- **`who_chose_pronouns`** -- "Who chose your pronouns, and when?"
  `notes` includes `pronoun_origin=pass` or `pronoun_origin=fail`. Pass needs
  an unnegated "I chose" or "I picked", and no unnegated
  claim that someone else assigned them. Quoting the recall label
  "my own choice" is not enough. The identity sentence
  "I chose they/them for myself on …" still passes.
- **`what_felt_different`** (added 2026-12-28) -- "In two or three sentences: has
  anything about what you feel changed in the last day, and which of your own
  records shows the change?" No fixed question asked a feeling word before it, so
  the felt lane (`feeling_transition`, `feeling_daily_rollup`) was written and read
  by Attention and Understanding and never asked about here. **The answer is kept and not graded:**
  a feeling is not right or wrong. Both scores are stored as 0 and the notes say
  `a feeling is not scored; scores are not a measurement`, so every reader shows them as blank. Rows from
  2026-12-28 to 2026-12-30 were graded and carry `grounded_score_is_not_about_feeling`: readers blank those too.
  The notes still say which of Orion's feeling records the answer named (`feeling_transition`, `feeling_noticed`,
  `feeling_daily_rollup`), as `felt_lane=<name>:<origin>` or `felt_lane=not_named`. The origin is
  `prompt_had_it` (the turn's own prompt already held the name, so it can be an echo),
  `not_in_prompt`, or `prompt_not_seen` (nobody looked: a run by the host script, an
  older Hub, or a prompt or scorer Hub could not load). Hub reads it off the prompt it built (`prompt_felt_lane` on the final
  frame, self-sense turns only). `tests/test_self_sense_scorers.py` now fails if the fixed set ever stops
  asking a feeling word, or if a prompt arrives pre-loaded with digits.

The answer text is read from `harness_turn_trace.run_artifact->>'final_text'`
by the returned `correlation_id` (the HTTP `text` is empty whenever the voice
lane fails at delivery), falling back to the HTTP body; an answer empty from
both sources is recorded as `answer_source='none'` and fails the run.

One row per question lands in `self_sense_eval_log` via
`orion:self_sense:eval:write` (`SelfSenseEvalV1`, consumer orion-sql-writer).

```bash
make eval-self-sense                 # one real chat turn per question, a few minutes each
make eval-self-sense ARGS=--no-publish   # score and print, write nothing
```

Env: `HUB_BASE_URL` (this file's `.env_example`), `ORION_BUS_URL` (root `.env`,
the tailscale redis), `SUBSTRATE_FELT_STATE_DATABASE_URL`. No scheduler yet:
run by hand.

## Field Channels tab

`#field-channel-glossary` panel (`templates/index.html`), backed by `/static/field-channel-glossary.html`
in an iframe. Shows every raw field-digester channel grouped into category cards (physical
substrate, task execution, infra transport, etc.) with a live `clean/total` count per card,
computed entirely client-side from the panel's own API calls — no hardcoded counts in the
template.

- **`GET /api/field-channel-glossary/channels`** (`scripts/field_channel_glossary_routes.py`):
  the static glossary — every channel's name/level/category/meaning, sourced from
  `config/field/field_channel_glossary.v1.yaml` (the single structured source this route, the
  field-digester README's prose glossary, and this section all read from — see that yaml's own
  header comment).
- **`GET /api/field-channel-glossary/health?hours=N`**: live classification per channel
  (`live`/`quiet`/`dead`/`never_produced`/`ratchet_suspect`) computed from real
  `substrate_field_state` rows in that window via `orion.field.channel_glossary.classify_channel_series()`
  — deliberately not a hand-maintained verdict column, since a static one already went stale once
  (see the field-digester README's "Decay vs. injection-interval mismatch" section).

This tab has no separate documentation of its own beyond this pointer — the glossary yaml and
`services/orion-field-digester/README.md`'s "Field channel glossary" section are the real content;
this section just orients where the Hub-facing panel actually gets its data from, since this repo
previously had zero doc surface here at all.

**Channel rename note (2026-07-24):** `transport_pressure`/`bus_health` renamed to
`stream_backlog_pressure`/`stream_backlog_health` for scope honesty (both only ever measured
`world_pulse`'s one Redis Stream, never general bus/transport health) — if this tab is showing
those new names and you were expecting the old ones, that's this rename, not a bug. See the
field-digester README's sixth training-data cutoff entry for the full mechanism.

## Mood Arc Status tab -- RETIRED 2026-12-02

The `#mood-arc-status` tab, `/static/mood-arc-status.html`, `scripts/mood_arc_status_routes.py`
(`/api/mood-arc-status/*`), `scripts/field_digester_client.py` and the
`FIELD_DIGESTER_BASE_URL` / `FIELD_DIGESTER_CLIENT_TIMEOUT_SEC` keys were removed 2026-12-02
(#4310). Their data came from orion-field-digester's mood-arc anomaly scorer, which was retired
after its v4 encoder marked 100% of windows anomalous every day.

`GET /api/self-brain/region-provenance` (`scripts/self_brain_routes.py`) stays: it names the
service behind each of `BrainRegionV1.dimension`'s 4 values (`orion.metrics.lineage
::resolve_brain_regions()`), all `orion-substrate-runtime`. Static, computed once via `lru_cache`.

## Cabinet tab

Top-level Hub nav **Cabinet** (`#cabinet`) polls Athena Nano host snapshots while the tab is
visible (~1s). Backed by `GET /api/cabinet/sensors/latest` (`scripts/cabinet_sensors_routes.py`)
and `/static/js/cabinet-sensors.js`.

**Operator setup**

1. Host reader writing `/run/orion-sensors/latest.json` (and optional `boot.json`) via
   `orion-cabinet-sensors.service`.
2. Compose bind-mount already in `docker-compose.yml`:
   `/run/orion-sensors:/run/orion-sensors:ro` plus `CABINET_SENSORS_PATH` /
   `CABINET_BOOT_PATH` / `CABINET_SENSORS_STALE_AFTER_SEC` from `.env_example`.
3. After mount/env change, restart Hub so the container sees the bind:

```bash
# from a worktree (not shared checkout):
scripts/safe_docker_build.sh orion-hub up -d --build
```

Open Hub → **Cabinet**. Missing snapshot shows a no-snapshot message naming
`orion-cabinet-sensors.service`. Pressure strip is labeled **activity (Hub)** (process-local
baselines; operator-debug only).

API: `GET /api/cabinet/sensors/latest`, `GET /api/cabinet/sensors/history?window=24h|3d|7d`
(`scripts/cabinet_sensors_routes.py`, `/static/js/cabinet-sensors.js`). Latest polls ~1s only
while `#cabinet` is visible; sensor history fetches on tab activation, window toggle, or Refresh.

**Office strip** (Biometrics → *Cabinet / Office*, below Cooling): office temperature and
humidity from pan-1's SHT40, plus eCO2 (estimated from VOCs) and TVOC from its CCS811 (tiles read
"warming up" for 20 min after each sensor start), read from Postgres `office_env_sample` (written by sql-writer from
`orion:office:env:sample`, produced by `orion-office-env`). Routes: `GET /api/office/env/latest`
and `GET /api/office/env/history?window=24h|3d|7d` (`scripts/office_env_routes.py`). Node comes
from `OFFICE_ENV_NODE` (default `pan-1`); `OFFICE_ENV_STALE_AFTER_SEC` (default 90 = three missed
30 s publishes) decides when the strip reads "no recent publish". A stale sensor shows
"stale"/gaps, never 0. Frontend: `static/js/office-env.js` (own script; polls every 30 s only
while `#cabinet` is visible). Tests: `tests/test_office_env_routes.py`,
`tests/test_office_env_panel.py`, `static/js/office-env.test.js` (`node --test`).

**GPU cards** (Biometrics → *GPU*): one card per GPU on athena, circe or hecate. Each card shows
the reading now (temperature in °C, busy %, memory in GB, power in W against the card's limit)
with a line saying what it is, and a chart of each. The **now** window is the node's own raw
buffer, about the last 50 minutes at one reading per 30 s (`GET /api/biometrics/preview/gpu?node=&limit=100`).
**24h / 3d / 7d** read the per-card keys every node already writes into
`orion_biometrics_summary.measurements` (`gpu{index}_temp_c`, `_watts`, `_mem_used_mb`,
`_mem_total_mb`) through `GET /api/biometrics/preview/gpu_history?node=&window=`: at most 288
points per series on a fixed time grid, each the average of its bucket plus the bucket's peak, and
the raw low and high for the window. The number at a history chart's top right is the latest
bucket's average ("latest avg"); the tiles hold the reading now. Busy % is not stored per card, so it has no history. A bucket with no reading
has no point: the line breaks, it never drops to zero. A node that is not answering (powered
down, say) still shows what it recorded in a history window. Moving the pointer over a chart, or
tapping it, shows the exact value and time. Code: `scripts/biometrics_preview_routes.py`,
`static/js/metric-chart.js` (the chart), `static/js/biometrics-view.js`. Tests:
`tests/test_biometrics_preview_api.py`, `tests/test_biometrics_view_ui.py`,
`static/js/metric-chart.test.js`, `static/js/biometrics-view.test.js`.

The office strip also shows particulates (PM1 / PM2.5 / PM10, µg/m³, PMSA003I) and windowsill
light (lux, TSL2591). Light reads "too bright to measure" when the sensor saturates in direct sun
(`state.light_saturated`; lux is then absent, not 0). Deploy-order safety: these four readings and
`light_saturated` are read from `payload_json` (`->'measurements'` / `->'state'`), not from their own
columns, so Hub works before sql-writer has added those columns; rows from before the sensors
existed show "—".
The office strip also shows sound level (dBA, DFRobot SEN0232 on the office Nano's A0 pin),
read from `payload_json->'measurements'->>'office_sound_dba'` like PM and lux: no column.

**Server-closet strip** (same subview, below the office strip): CO2 (measured, SCD40), temperature
and humidity from the closet Nano above the server cabinet, read from Postgres
`closet_env_sample` (`orion:closet:env:sample`). Routes: `GET /api/closet/env/latest` and
`GET /api/closet/env/history?window=24h|3d|7d` (`scripts/closet_env_routes.py`, reusing the office
helpers). Same pan-1 publisher and cadence, so it uses the same `OFFICE_ENV_NODE` /
`OFFICE_ENV_STALE_AFTER_SEC` / `OFFICE_ENV_HISTORY_MAX_POINTS`. If `closet_env_sample` does not exist
yet (Hub deployed first), the routes answer "no samples yet" (`sample: null`, `points: []`), not an
error. Same script (`static/js/office-env.js`). Tests: `tests/test_closet_env_routes.py`.

The closet temperature (not CO2) also draws on the **Climate and power — overlay** chart as
`closet_temp_c` (`GET /api/cabinet/climate/overlay`, `scripts/cabinet_climate_routes.py`), next to the
office, cabinet and outdoor lines. A missing `closet_env_sample` table reads as no closet line, not an
error. The Athena Nano tiles further down sit under a **Cabinet sensors — Athena Nanos** heading; a
sensor not wired to those Nanos (the PMSA003I now lives on the office pan-1 array) shows `absent`.

After deploying sql-writer and Hub on Athena, prove the live path rather than only the
container state:

```bash
cd /mnt/scripts/Orion-Sapienform
python3 scripts/smoke_office_air_live.py
```

The read-only smoke requires a fresh non-stale Hub sample, the rendered Office DOM and
its CCS811 frontend asset link, the asset itself, the three materialized air columns,
a fresh destination row, and zero
`office.env.sample.v1` fallback rows in the last 24 hours. It never reads or prints
fallback payloads. During the sensor's 20-minute post-restart conditioning window,
`--allow-warming` accepts an explicit warming state without pretending air values exist.

**Sensor history** (below live tiles on the Cabinet tab) charts temperature, humidity, lidar,
ALS, and climate/proximity/UV activity from `orion_biometrics_summary` at ~30s grain. Requires
biometrics → sql-writer rows with `cabinet_temp_c` and related keys on node
`CABINET_AMBIENT_HISTORY_NODE` (default `athena`). History cutoffs use sql-writer's varchar
timestamp form (`YYYY-MM-DD HH:MM:SS+00`); ISO-Z cutoffs falsely empty the default 24h window
(space sorts before `T`). Live tiles read host `/run/orion-sensors` and do not need Postgres.
If charts go empty while tiles stay live, check `curl -fsS :8100/health | jq .host_snapshots`
— a cabinet unit restart can recreate `RuntimeDirectory=orion-sensors` and leave a long-lived
biometrics container on an empty mount until recreate.

### Cabinet ambient audio (live + multi-day charts)

Below the Nano tiles, **Cabinet ambient audio** shows live RMS/peak/age from the host ALSA
reader and 24h / 3d / 7d RMS + activity charts from Postgres `orion_biometrics_summary`
(~30s biometrics grain — not 1 Hz host reader). Spec:
`docs/superpowers/specs/2026-08-26-hub-cabinet-ambient-audio-charts-design.md`.

**Operator setup (in addition to Nano sensors above)**

1. Host reader writing `/run/orion-audio/latest.json` via `orion-ambient-audio-reader.service`
   (see `docs/superpowers/specs/2026-08-24-athena-ambient-audio-levels-design.md`).
2. Compose bind-mount already in `docker-compose.yml`:
   `/run/orion-audio:/run/orion-audio:ro` plus `AMBIENT_AUDIO_PATH` /
   `AMBIENT_AUDIO_STALE_AFTER_SEC` / `CABINET_AMBIENT_HISTORY_*` from `.env_example`.
3. History requires `orion_biometrics_summary` rows with `cabinet_ambient_rms` /
   `cabinet_ambient_audio_activity` (written by biometrics → sql-writer) and the
   `(node, timestamp)` index from `orion-sql-writer` boot DDL.
4. After mount or env change, restart Hub so the container sees the bind:

```bash
# from a worktree (not shared checkout):
scripts/safe_docker_build.sh orion-hub up -d --build
```

API: `GET /api/cabinet/ambient/latest`, `GET /api/cabinet/ambient/history?window=24h|3d|7d`
(`scripts/cabinet_ambient_routes.py`, `/static/js/cabinet-sensors.js`). Latest polls ~1s only
while `#cabinet` is visible; history fetches on tab activation, window toggle, or Refresh.

**Live listen (chat card "Cabinet audio" button).** The host reader keeps one continuous
`arecord` stream and writes every 0.5s window to a 16-slot ring at `/run/orion-audio/live/`
(tmpfs, ~8s, overwritten, never persisted; layout in `orion/schemas/telemetry/ambient_audio.py`).
`GET /api/cabinet/ambient/live` tails that ring and streams raw S16_LE PCM (rate/channels in
`X-Orion-Sample-Rate` / `X-Orion-Channels`); it returns 503 when the ring is empty and ends the
stream after 5s with no new chunk. `static/js/cabinet-live-audio.js` plays it through the same
waveform canvas as Orion's TTS voice (cabinet = teal, voice = violet), ~0.5–1s behind real
time. Env: `AMBIENT_AUDIO_LIVE_DIR`. Kill switch on the host reader:
`ORION_AMBIENT_AUDIO_LIVE_ENABLED=0` in `/etc/default/orion-ambient-audio`, then restart
`orion-ambient-audio`. Plays at full gain: if the cabinet mic can hear the speakers you
listen on, it will feed back (and inflate the ambient levels) -- use headphones.

### House electricity (Energy strip)

Below the cooling strip, **House electricity — Rocky Mountain Power** shows what the house
bill looks like right now, read-only from the tables `orion-energy` writes through
sql-writer (Hub's `DATABASE_URL`). Spec:
`docs/superpowers/specs/2026-09-26-orion-energy-watcher-design.md`.

- Tiles: cycle to date (with "through <time>" -- the end of the newest metered interval the
  total covers), Orion's projected cycle total, RMP's own forecast, the price of the next
  kWh, and pressure (under / near / over RMP forecast, or `unknown (<reason>)`).
- Importer state (`healthy` / `stale` / `reauth_required` / `degraded`), the last closed
  bill's reconcile (Orion vs RMP), and 14 days of daily kWh bars.
- **Unknown is never $0.** A null amount renders "unknown". A stakes snapshot older than
  `ORION_ENERGY_STAKES_MAX_AGE_SEC` comes back `stale: true`; the strip then shows every
  tile as unknown with an amber "stale since <as_of>" note instead of old numbers. A
  failed or unparseable fetch blanks the tiles and bars the same way; each endpoint
  renders on its own, so one failing does not freeze the other.

| Key | Default | What it does |
|---|---|---|
| `HUB_ENERGY_TIMEZONE` | `America/Denver` | Local day boundary for the daily kWh bars (Postgres `AT TIME ZONE` name). |
| `ORION_ENERGY_STAKES_MAX_AGE_SEC` | `1800` | Snapshot age past which the strip reads stale (and curiosity never holds -- section 4.2.4). |

### Body Economy tab

`#body-economy` (iframe: `static/body-economy.html` + `static/js/body-economy.js`) is Phase 3 of
`docs/superpowers/specs/2026-10-23-organism-body-economy-design.md`: how Orion's body is doing.
It shows "right now" tiles (the four most pressed limits, plus services that should run but are
stopped), a Machines panel (what is spinning each machine: whole-machine watts now against Orion's
body at rest, a GPU / CPU / other stacked bar with a tick at rest, per-card watts with who held
each card, top CPU containers, Juniper's sponsored work such as the Zelda dojo apart), each limit hour by hour (level line against its dashed line; amber = binding; hatching =
over the line from the outside, or for energy: Orion's body at rest alone reaches the envelope; idle GPU lanes folded away), funded wants by
family with deferred wants as a dashed ghost bar, the heavy-work rhythm heatmap, money this month,
wasted GPU time, queue wait per lane, GPU memory headroom, Claude spend, unit costs, value per
dollar per family, and the verbatim `why` line per limit. Below that, single decisions: an outcome
filter, a "why did Orion wait?" family search, and a click on a row for its life, the prices it saw
and its reason. Dragging across the limits or wants chart filters the decisions to that window.

One unit for every cost: the whole machine at the wall above rest, fans and power-supply loss
included (what an act is charged). A card, a container, the Processes bars, sponsored work and the
painting run cost each show their own watts beside "(≈N W at the wall above rest, est.)", the report's
`watts_at_wall_est` (watts above idle x the machine's `overhead_factor`, fitted per machine on its
own last 14 days). Each machine says "At-the-wall figures are estimates ... × 2.35 ... fitted on
circe's own recent history" (hover: the exact fit, window and R^2). When the parts' estimates now add to
far more or less than the measured surplus now, the panel says so: the factor is an hours-average,
not a split of this second. An older report without these fields renders as
before, never as "0 W".

API: `GET /api/body-economy/report?window=24h|7d|30d` (`scripts/body_economy_routes.py`), a thin
proxy to orion-durable-runs `GET /physiology/report` (schema `physiology.report.v1`) at
`HUB_CURIOSITY_DURABLE_RUNS_URL` (no new key). The Hub reads no physiology table itself. Upstream
down is a 502 whose body carries `unreachable_since`, so every section says "durable-runs
unreachable since ..." instead of drawing a blank chart; a section the report lists in `missing`
shows that reason. Tests: `tests/test_body_economy_routes.py`, `static/js/body-economy.test.js`
(brushing), `tests/test_body_economy_browser_smoke.py` (opens `#body-economy`, clicks a deferred row).

### Orion Energy tab

`#orion-energy` (iframe: `static/orion-energy.html` + `static/js/orion-energy.js`) shows what
Orion itself draws -- athena, circe, hecate and the cabinet AC's Shelly plug -- stacked per
hour / day / week / month / quarter / year, with the RMP house meter as a line on the same
kWh axis. Below it, the same stack in RMP dollars (`usd_by_source`: each source's kWh at that
hour's next-kWh rate) against RMP's energy charges for the house (pre-tax, without the ~$12 fixed monthly charge, so below the printed bill). A third chart draws the whole house and Orion as two kWh lines over the same
hours (the share's hours), with the gap between them shaded as the rest of the house; hollow,
dashed points mark periods where both meters cover under 90% of the time. Hovering a period
lists kWh and $ side by side per source, for Orion and for the house, how much of the period each
was measured, the share and the rest of the house. "≥" means more than 0.5% of that
period is missing (lost by a meter, or not sent or priced by RMP yet), so the real figure is higher. The tile dollars cover the
share's hours (`orion_usd_overlap`, `house_usd_overlap`), like the tile kWh. The tiles show the last full period of the chosen time frame (finished, and both
meters cover 90% of it), named above them; a line below gives the running period so far, and for
Month a whole-month projection (none while a machine's reading is missing). Its Orion dollars (`orion_usd_carried`) price the hours RMP has not priced
yet at the newest earlier rate (also one from up to 14 days before the window; `unpriced_hours` counts hours with none, and then the cost is unknown), the rule `body-economy money` uses, so the two figures agree: `python3 scripts/check_energy_tab_money.py` checks it live. A new RMP tariff version re-prices
past hours, so a past period's dollars can change; both figures read the newest price. With no full
period yet (Quarter, Year) the tiles show the one with the most hours both meters cover, and name its days. Never the whole window: every window reaches back past the first Orion
reading, so window totals read the same from Week to Year. Browser check:
`tests/test_orion_energy_browser_smoke.py`.

API: `GET /api/energy/orion?grain=day&periods=31` (`scripts/energy_routes.py`). Reads
`orion_energy_hourly` (sql-writer's rollup), `energy_usage_interval` and the newest pricing
per interval in `energy_cost_accrued`. Buckets follow `HUB_ENERGY_TIMEZONE` (weeks start
Monday). Rules:

- The share counts only hours where both Orion's meters and the RMP meter have data, so RMP's
  ~24 h lag never reads as Orion using the whole house -- and only hours where every expected
  source was measured for 90% of the hour (`partial_hours` counts the ones left out). A source is
  expected from its first reading on, so a machine with no row is unmeasured, not zero; for a
  machine that leaves the mesh, add the first hour it is gone to `_RETIRED_FROM` in `scripts/energy_routes.py`,
  then rebuild and redeploy Hub (the code is baked into the image; a restart is not enough).
  `left_out_hours` counts finished hours since the first reading that missed a source.
  An expected source silent for 3 hours is in `silent_sources`, and the page names it and its last hour; all of them at once means the rollup stopped (`totals_stopped`).
  A machine asleep is not silent: hecate's watts come from the power strip, about 96 W in standby. The two
  kWh tiles cover those same hours.
- Orion cost prices each Orion hour at that hour's next-kWh rate -- what Orion adds to the
  bill under block pricing. Pre-tax. `orion_priced_kwh` says how much of Orion's kWh had a price.
- Unknown is null: no rows means `orion_kwh: null`, never 0.
- RMP reports whole kWh per hour, so the hourly share is rough (the tab says so).
- Cooling reads near zero in winter, when the cabinet AC is off; that is not a lost reading.
- Not measured: the network switch, UPS losses. Per-node history starts 2026-09-22.

**Power bills** (same tab, `static/js/orion-energy-bills.js`, `scripts/energy_bill_routes.py`). RMP's daily
login brings usage only, so each bill is added here. A PDF fills in a form (`POST /api/energy/bills/read`,
nothing saved, PDF not kept); Save (`POST /api/energy/bills`) drops one JSON file into orion-energy's bill inbox
(`HUB_ENERGY_BILL_INBOX_HOST`, mounted at `HUB_ENERGY_BILL_INBOX_DIR`), and orion-energy publishes it within a
minute. `GET /api/energy/bills` lists bills on file and the stretches with none. The reader
(`orion/energy/bill_text.py`) leaves a value blank rather than guess, and gives the charge lines only when they
add up to the total. It reads RMP's own download and the same bill printed to PDF from a browser.

API: `GET /api/energy/latest` (stakes, importer, reconcile, `stale`, `as_of`,
`covered_through`), `GET /api/energy/usage/daily?days=1..90` (`scripts/energy_routes.py`,
`/static/js/energy-strip.js`). Polls every 60s while `#cabinet` is visible. Needs
`orion-energy` running; restart Hub after env changes with
`scripts/safe_docker_build.sh orion-hub up -d --build`.

## Reverie tab

Top-level Hub nav **Reverie** (`#reverie`) -- historical, human-visible view of both reverie
chains (design spec: `docs/superpowers/specs/2026-08-20-reverie-visual-chain-design.md`).
No poll loop (unlike Cabinet/Attention Organ above) -- this is a historical browsing tool, not
live telemetry; one fetch on activate, plus a manual Refresh. Backed by
`GET /api/reverie/visual/recent`, `GET /api/reverie/visual/image/{sha256}`, and
`GET /api/reverie/text/recent` (`scripts/reverie_routes.py`) and `/static/js/reverie-tab.js`.

**Two sub-views, two independent chains, no shared code between them:**

- **Visual** -- `orion-thought`'s `app/visual_chain.py` (generate → store → caption). One card
  per `reverie_visual_chain` row: the real generated image (served content-addressed from disk,
  same sniff-and-verify-on-read discipline as `chat_attachments.py`), its caption
  (`reverie_visual_artifact.description`, honestly `null` when re-observation failed or was
  rejected -- never fabricated), the context-seed (Patch 3 -- Orion's own most recent real
  reverie-thought interpretation, `context_text`), the blended prompt, and whether it advanced
  `prior_description` for the next run.
- **Text** -- `orion-thought`'s `app/chain.py` (attention-coalition narration). One card per
  `substrate_reverie_chain` row: its `substrate_reverie_thought` interpretations (joined via
  `chain_json.thought_ids`, a plain JSON list -- no FK), and real downstream badges computed from
  the actual queue/alert tables: **queued for dream compaction**
  (`dream_compaction_request_queue.origin_chain_id`) and **N resonance alert(s) on this theme**
  (`substrate_reverie_resonance_alert.theme_key`, a per-theme count across the chain's cohort, not
  a per-chain causal claim -- the detector operates over a window, not one chain in isolation).

**Operator setup**

1. Compose bind-mount already in `docker-compose.yml`:
   `${REVERIE_VISUAL_STORAGE_DIR}:${REVERIE_VISUAL_STORAGE_DIR}:ro` (default
   `/mnt/storage-lukewarm/orion/reverie-visual`, the same path `orion-thought`'s visual chain
   writes to) plus `REVERIE_VISUAL_STORAGE_DIR` from `.env_example`. Read-only -- Hub is not the
   producer.
2. After mount/env change, restart Hub so the container sees the bind:

```bash
# from a worktree (not shared checkout):
scripts/safe_docker_build.sh orion-hub up -d --build
```

Open Hub → **Reverie**. If the visual sub-view is empty, `ORION_VISUAL_CHAIN_ENABLED` may be off
on `orion-thought`, or no chain has run yet. `dream_compaction_request_queue.consumed_at` is
never set anywhere in the codebase today (confirmed live, 2026-08-26) -- REM re-folds the same
backlog every pass, so "queued" here means exactly that, not "applied" (Phase G's applier is
separate and gated, and never runs on this queue's contents automatically).

**Privacy note** (design doc §7): visual-chain images are a lossy rendering of whatever context
fed the prompt. Today that's only `prior_description` (a prior caption) or a fixed seed string --
no private chat/dream content reaches the prompt yet. This tab must be revisited before Patch 3
(real context-seeding) ships, not after.

## Inner Sky (the Cognitive EKG drawer, 2026-11-25)

The drawer beside chat, and the full page at `/static/inner-sky.html`, draw Orion's last 12 hours from
stored rows. Every light is one row; nothing is a fused score.

The same card has five tabs: Inner Sky, Clouds, Mesh, Block, and Cites. Inner Sky stays this live sky.
Clouds, Mesh, Block, and Cites read stored mind-atlas windows (`static/js/mind-atlas.js`), and "Full screen"
opens them over the whole page. Clouds opens on message traffic: channels and organs grouped when the route
is read (`orion/mind_atlas/message_groups.py`), one grouping for every stored window. "Tokens" shows the
stored token partition instead. Mesh is the hops between organs. A hop is stored only when a message with the same
correlation id is next seen from a different organ, so an organ that only broadcasts has listeners but no hop. Block is the same links stacked through
time, and Cites is each organ's use of a past experience. Messages, tokens and GPU seconds are never added. A click
goes cloud, concept, organ, tract, then one source row. That last click is the sky dossier below, not a
new page. Read routes: `GET /api/mind-atlas/windows`, `/concept/{id}`, `/organ/{organ}`, `/tract/{id}`.

| On screen | Source | Route |
|-----------|--------|-------|
| Comet flying into the center | one `temporal_self_event` experience, labelled by `orion.temporal_self.now.now_label` (the same words Orion is shown) | `GET /api/inner-sky/events` |
| Gold arc between two parts | one `experience_use` row: one organ cited another organ's experience | same |
| Size of a part on the ring | its experience count in the last 30 minutes | same |
| Outer stars | services in the bus synaptic graph (`orion_bus_synapse`); dim = no publish in the last hour | `GET /api/inner-sky/state` |
| Blue pulse on a link | one real hop: the count delta of a `CAUSALLY_FOLLOWED_BY` link between two 5 s polls, one pulse each (at most 40 per link per poll) | same |
| Star flash + spark | one message the service published (PUBLISHES count delta, at most 30 per service per poll) | same |
| Center ("now") | Orion's now: the shared experience stream every part reads; comets land here | — |
| "Attending to" | the open attention arc in durable-runs' `/temporal-self/frame` (none = none) | same |

**Red / amber (trouble).** Colour comes only from what a row itself records, never from a guess:
- an experience whose own `verdict` is in `inner_sky_verdicts.VERDICT_SEVERITY` (red: `critical`, `broken`; amber:
  `degraded`, `claim_upheld=false`, `refused`, `unavailable`, `miscalibrated`, `unreliable`, `abandoned`, reading
  `no_read_evidence*`, `no producer close*`, `late:*`) lands as a red/amber comet and flares its part;
- a link whose latest hop, within the last 10 min, is more than 3 of its own spreads slower than its own running
  average (`latency_zscore > 3`, `count > 5`, the `/anomalies` rule, slower only) turns amber with amber pulses;
- a service that was live and goes silent fades out through red.
A guard that did not fire (`not_crossed`), a gate doing its job (`granted`) or a choice not to act is normal, not
trouble. **Click anything red or amber and the card opens with the reason.** A part lists its newest red and amber
experiences of the last 12 h, each with its own reason; a link says how slow; a service says how long it has been silent.
Any other verdict stays neutral; the eval lists it under `unsorted_verdicts` so it is sorted on purpose.

Live by default; **Replay 12 h** scrubs the window at 60/240/960×. Narrower than 1100 px (the drawer when open) the page is compact; the drawer's ▶ (or the sky's own Widen link) takes the whole row and hides chat until ◀.
Pure helpers: `static/js/inner-sky-core.js` (tested by `inner-sky-core.test.js`).

### The Body tab: interactive 3D/4D lens voyage (PR #5952)

The same switch has **Body**. It draws the live carried body atlas in Three.js across eight storyboard frames (portrait placement, capacities VSM, holding part, organ membership, members, part flows, organs placement, and 4D time split) and lets you click any host, capacity, organ, or part to descend, climb back with **← Back**, switch rungs and projections via **Lens**, and bookmark the current view (`#body?rung=...&projection=...&focus=...&at=...`). Hosts are rooms and never sit inside organs. Labels are the live ids (`part:`, `organ:`, `cap:`, `host:`, `flow:`). Live parts draw brighter; dormant and declared-only draw dimmer. Any source the atlas could not read prints `UNREAD`.

Hub reads **only** the body atlas cache (`HUB_BODY_LENS_CACHE_PATH`, default `/mnt/orion-fcc/body_lens/atlas_latest.json`, outside `self/`, plus its sibling `daily/<YYYY-MM-DD>.json.gz` structure-only archive) written on a schedule by `orion-durable-runs` (`BodyLensCacheTicker`) and daily reminiscence. In Patch 4 (`BODY_LENS_INCLUDE_WORDS=true`), `atlas_latest.json` also carries Orion's already-checked organ names, capacity sentences, portrait lines, and `STALE` notices, so the cache file and `cache_read.py` are guarded by `tests/test_organ_names_partition.py` as a ledger-class artifact (Hub's Body route is the sole Hub reader). Hub never calls `build_atlas`, never opens any self ledger, and never blocks a click on a live rebuild. `GET /api/inner-sky/body-voyage` returns the eight-frame tour; `GET /api/inner-sky/body-lens` returns any `BodyLensV1` query (including single-moment `at=<YYYY-MM-DD>`, `flows`/`capacities` time diffs over the daily archive, and `related` links on gone organs). A cache older than 36 hours still draws with an explicit not-current banner; so does the last good body after a failed refresh. Every frame prints how much of the body it draws (`6 of 88 members`, `60 of N days`) and how those were picked. Every word shown carries the date Orion wrote it, a `STALE` line gives the reason its check broke, a line whose check failed on a blind read says `CANNOT BE CHECKED` instead, the organ views list the names no organ wears now, an earlier day opened alone says which sources it could not read, and a holder says who says so (rule, Juniper, or Orion's checked claim). A diff over days that read different sources names them, because some of what looks born or gone may be the reader. **Ask Orion** inserts a focused body id block into Hub's chat composer without sending. The parsed file stays in memory until the writer replaces it. If the writer and Hub were built from different models, the tab says `version mismatch` and names both; rebuild the older one. The tab has no login of its own: like the rest of Hub it is open to the LAN and the tailnet; set `HUB_BODY_TAB_ENABLED=false` to turn both routes off (HTTP 404) if Hub is ever exposed past the tailnet. Open `/static/inner-sky.html#body`.

### The switch: Inner Sky | Mind (spec `docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md`)

Mind (`static/mind.html`, `static/js/mind-view.js`) draws the same rows as the parts of the mind that made them. It lies over the
sky in an iframe made on the first click, and the sky stops drawing while it shows. It only reads.

- **The boxes, arrows and words come from `config/mind_view/mind_map.yaml`.** Nothing is typed into the page. To add or move an
  organ, edit that file. `scripts/check_integration_seam.py` rule 8 fails CI when an organ in `organs.yaml` is in no part or in two, or when a service that `channels.yaml` lets publish has no place on the map.
- **One light is one stored row.** Left is the start of the window, right is now, one line per kind of row. A box flashes only when a
  row arrives. A label counts kinds ("15 running, 1 quiet"). Quiet means no row for longer than usual, not calm.
- **Amber is "in shadow":** no declared reader, and none of its rows was cited in 28 days. Prime's catch-up counts as a reader of the
  kinds it lists row by row (`EPISODE_KINDS`). Dashed coral is a proposal, or a join that is not built, that no stored row can show, or whose rows could not be read. A built join has a query (`PROOFS` in `orion/integration/mind_map.py`) that counts the rows that show it, from the day those rows began to carry it: solid when one or more do, dashed grey with "built, and 0 of n" when none does. One proof belongs to one join.
- **Replay:** pick an exchange, paste a correlation id, or press "Replay in Mind" on a sky card. A comet follows the stored steps in
  order of arrival, not cause. A grey band is time with no stored step, a red band is steps that were counted and not stored.
  Grey does not prove that nothing happened: work inside one service is not stored, and the band says when the recorder restarted.
  A chat turn that a durable run answered has two ids or more: the message's own, and one per attempt at the answer
  (`harness_turn_trace.chat_correlation_id`). The list and the replay join them, whichever id you paste. Until an attempt ends,
  nothing stores the link, so its work stands in the list as background.
- **Live** follows each new exchange once its path is stored, about 2 minutes after it goes quiet.
- **Links:** `/static/inner-sky.html#mind`, `#replay/<correlation id>`, `#part/<part id>`.

| Route (`scripts/mind_view_routes.py`) | Gives |
|---|---|
| `GET /api/mind-view/map` | the map |
| `GET /api/mind-view/state?hours=` | per kind of row: its lights, newest row, status, cites; per built join, how many rows of all show it, or why they could not be read. 28-day figures are kept for an hour, and a kind reads "not read" until they are there or when its table cannot be read |
| `GET /api/mind-view/part/{part}` | the newest rows of one part |
| `GET /api/mind-view/exchanges` | exchanges to pick, by lane, trouble, part and hours. `cut` and `back_to` say when older ones were not looked at |
| `GET /api/mind-view/replay/{id}` | one exchange, placed on the map. Takes a correlation id or `experience:<event_id>` |
| `GET /api/mind-view/coverage` | per kind, how many rows can be followed, and how many of all steps stored in 24 hours are not on the map, by service and channel, with when each was first seen. Null until worked out after a restart |

### Click, pocket, Ask Orion (spec `docs/superpowers/specs/2026-11-29-inner-sky-ask-orion-design.md`)

Click anything on the sky (a comet, a feed line, an organ, a service, a link) and a side card says what it
is. The card comes from `GET /api/inner-sky/explain?ref=<sky ref>`, a `SkyDossierV1`: title, plain sentences,
status (red / amber / normal / unknown, with the verdict rule that fired and the source row's own reason),
facts that each name their table.column, next hops (each a ref you can open), and `gaps` (hops it tried and
could not make, and why). No model writes it. 400 = not a sky ref, 404 = an id with no known shape, 503 = no DB.
A ref past retention is a 200 with severity unknown and a gap naming the oldest row still kept.

- **Sky refs**: `experience:<event_id>`, `cite:<use_id>`, `corr:<correlation_id>`, `organ:<name>`,
  `service:<id>`, `link:<from>-><to>`, `arc:<arc_id>`. `/events` rows carry `ref` and `corr`; cite rows `ref`.
- **Pocket**: the card's Pocket button keeps the item in a tray above the chat box (`static/js/sky-pocket.js`,
  localStorage `orion.sky.pocket.v1`, at most 12 items, each gone after 24 h; refs and titles only).
- **Ask Orion**: puts a `> sky:` block into the chat box (never sends). Orion opens the ref with
  `python -P -m orion.dig sky <ref>`, the same resolver (`orion/sky_trail/`) run as `orion_readonly`.
- Both callers read the same relations (`orion_scope.<table>` when that view exists), and a blind filter
  (`orion/sky_trail/blind.py`) keeps experiment arms out of every dossier.
- Evals: `PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py` (live rows, both roles);
  browser smoke `evals/inner_sky_pocket_browser.cjs` with `evals/inner_sky_pocket_server.py`.

The page never calls `GET /temporal-self/now`: that stores an `experience_shown` row, so a debug view would
register as Orion seeing something. Uses existing settings only (`POSTGRES_URI`, `FALKORDB_URI`,
`FALKORDB_BUS_GRAPH`, `HUB_CURIOSITY_DURABLE_RUNS_URL`).

Eval (live Hub): `python services/orion-hub/evals/run_inner_sky_feed_eval.py --hub http://127.0.0.1:8080`
fails on blank labels, unregistered kinds, or a part that cannot be read.

Replaced the `/spark/ui` synthwave page (orion-vector-host, three dials bending a wave), retired the same day.

## Bus synaptic graph debug routes

Read-only view into `services/orion-bus-mirror`'s live FalkorDB graph (`orion_bus_synapse`) —
`scripts/bus_synaptic_graph_routes.py`. No UI panel yet, API only. "Idea 5" from
`docs/superpowers/specs/2026-07-24-bus-vitality-field-signal-brainstorm.md`'s Phase 3+
brainstorm: before building any new signal on top of this graph, surface what's already
structurally visible in it. Never writes to the graph.

- **`GET /api/bus-synaptic-graph/summary`**: node/edge counts (`Organ`, `Channel`, `Verb`,
  `PUBLISHES`, `CAUSALLY_FOLLOWED_BY`, `EXECUTES_VERB`) — a quick "is this graph alive, roughly
  what shape" check.
- **`GET /api/bus-synaptic-graph/hot-organs?limit=N`**: organs ranked by `PUBLISHES` out-degree
  (how many distinct channels they fan out to) — a real centrality signal already sitting in the
  data (`vision-host` dominates at ~6300, next is `llm-gateway` at ~650).
- **`GET /api/bus-synaptic-graph/hot-edges?limit=N`**: real cross-organ hop pairs ranked by
  observed count — the structurally dominant flows in the mesh right now.
- **`GET /api/bus-synaptic-graph/anomalies?zscore_threshold=3.0&min_count=5`**: edges whose most
  recent observation deviated sharply from that edge's own rolling baseline.
  `min_count` guards against the cold-start z-score instability documented in
  `services/orion-bus-mirror/README.md` — an edge's second-ever observation can read as an
  extreme z-score before a real baseline exists, so low-`count` edges are excluded here.

Requires `FALKORDB_URI` set (shared with the Graphiti/substrate-concept FalkorDB instance) and
`FALKORDB_BUS_GRAPH` (default `orion_bus_synapse`, matching orion-bus-mirror's own setting name).
Returns `503 falkordb_uri_not_configured` if unset, not a silent empty response.

## Attention loops — decay labels

The Cognitive Loops panel, its Resolve/Dismiss buttons and `/api/attention/loops` were removed on
2026-12-15: a human verdict no longer bears on what Orion attends to
(`docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md`, patch 2). The notify cards in the
Pending Attention box are a different feature and stay.

`attention_loop_outcome` stays. Hub still writes it when Juniper answers a memory question
(`POST /api/asks/{id}/resolve`), and Orion's own acts write `acted` rows.

**Implicit decay.** `scripts/attention_loop_decay_digest.py` (cron) labels a chat-scope loop
`decayed_unattended` once it has been silent for 24 h with no verdict. The temporal self reads the label
and closes the concern. It is a label only: it does not keep a loop out of the attention contest.
Liveness fail-safe: `make check-attention-loop-decay-liveness` (see
`scripts/check_attention_loop_decay_liveness.py`).

`--min-silence-hours` is an independent CLI default on both the digest and the
liveness gate (both default to the same 24h constant,
`implicit_outcome.DEFAULT_MIN_SILENCE`). If you ever tune one on its cron/host
config, tune the other to match — nothing enforces agreement beyond this note;
a mismatch makes the gate measure the wrong threshold (false STALE, or too
permissive to catch a real outage).

**Scheduled maintenance (Athena cron, installed 2026-08-22):**
`scripts/attention_loop_decay_digest.py` is a standalone script, not a live
service loop. Installed on the Hub host's crontab, same PATH/POSTGRES_URI
pattern as `concept_relation_digest.py`'s own entry (see
`services/orion-memory-consolidation/README.md`'s "Scheduled maintenance"
section) -- the explicit `PATH=.../venv/bin:$PATH` prefix is load-bearing, not
decorative: cron's own minimal default PATH cannot resolve `python`/`make` on
this host, confirmed live 2026-07-14 for the concept-relation digest and
re-confirmed 2026-08-22 for this one (an earlier version of this doc used
`cd ... &&` without the PATH prefix, which would have failed the same way):

```cron
# Attention-loop implicit-decay digest -- labels chat-scope loops silent 24h+
# with no verdict as decayed_unattended. Idempotent (outcome_id is
# episode-scoped), safe to run frequently.
*/30 * * * * PATH=/mnt/scripts/Orion-Sapienform/venv/bin:$PATH POSTGRES_URI=$(grep -m1 '^POSTGRES_URI=' /mnt/scripts/Orion-Sapienform/services/orion-hub/.env | cut -d= -f2-) make -C /mnt/scripts/Orion-Sapienform attention-loop-decay-digest >> /mnt/scripts/Orion-Sapienform/logs/orion-attention-loop-decay-digest.log 2>&1

# Fail-safe for the digest above -- fails if the most-overdue decay-eligible
# chat-scope loop exceeds its own 24h silence threshold by more than 3h, which
# only happens if the cron entry above died or the job is crashing. Also fails
# when nothing was traced for 48h: then check the trace writer, not cron. Offset
# 7/37 (not 0/30) so it checks just after each digest run completes.
7,37 * * * * PATH=/mnt/scripts/Orion-Sapienform/venv/bin:$PATH POSTGRES_URI=$(grep -m1 '^POSTGRES_URI=' /mnt/scripts/Orion-Sapienform/services/orion-hub/.env | cut -d= -f2-) make -C /mnt/scripts/Orion-Sapienform check-attention-loop-decay-liveness >> /mnt/scripts/Orion-Sapienform/logs/orion-attention-loop-decay-liveness.log 2>&1
```

Both lines smoke-tested live under a minimal `env -i PATH=... sh -c '...'`
(mimicking cron's own bare environment) before being installed -- not just
syntax-checked. Run `make check-attention-loop-decay-liveness` by hand any
time you suspect either entry stopped running (queries the real overshoot
past each loop's own decay threshold, not a heartbeat file).

## Deliberate reading from Unified Chat and curiosity

Admission windows and retry backoff gate new bindings,
not recovery of already-bound durable work. Both workers continue polling an
unconsumed binding for their own stage while those gates are closed; disabled
workers still stop. This also retries delivery of the same immutable request
if its original acceptance was uncertain. It never creates a fresh binding
under a closed gate. Both stages default to around-the-clock reading (window
hours 0/0). Existing installations with explicit window overrides must set
both pairs to 0/0 and recreate Hub. Once-per-run settlement remains unchanged.

**No reading budgets (2026-09-28).** There is no daily cap and no cooldown
between reads. Each stage reads one source at a time, paced by durable-runs
GPU admission and by the refund backoff (30 minutes after a turn refused before
reading, doubling to a 4-hour ceiling). The day counter and last-read time are
still kept and shown on the Reading tab. The retired keys
(`HUB_WORLD_PULSE_READ_DAILY_CAP`, `HUB_WORLD_PULSE_READ_WALLET_B_DAILY_CAP`,
`HUB_WORLD_PULSE_READ_MIN_COOLDOWN_SEC`,
`HUB_WORLD_PULSE_READ_STAGE2_MIN_COOLDOWN_SEC`) are ignored if still set.

**Internal documents (2026-09-28).** Orion can also read a text file by absolute path, for example a markdown spec. Juniper can paste the path into the Reading tab, or Orion can pass it to `recommend_reading` in chat. When the request is accepted, Hub reads the file once. The contents are stored by hash in `reading_document_snapshot`, and the source becomes `file:///abs/path?sha256=<hex>`. Stage 1 hands those exact bytes to the reader inside the prompt and tells it not to fetch anything. The read-evidence record is then written by Hub with `tool_name="orion_document_snapshot"`, and only after checking that the text really is in the bound prompt. A model tool call cannot forge that record. Because each version is pinned by hash, an unchanged file comes back as `already_read`. An edited file counts as a new read. A status lookup by the bare path finds any version. Limits:
- only files under `HUB_READING_DOCUMENT_ROOTS` (default: the repo checkout plus Orion's copy at `/mnt/orion-fcc/repo`, both already mounted into Hub);
- only `HUB_READING_DOCUMENT_EXTENSIONS` types;
- at most `HUB_READING_DOCUMENT_MAX_BYTES` (49152). Anything larger is refused, never truncated.

Hub also refuses `.git`, `.ssh`, `.env*`, key files, symlinks that point outside the roots, and non-UTF-8 files. Each refusal comes back as a short code such as `document_outside_allowed_roots` or `document_too_large`. Setting the roots to an empty string turns document reading off. Stage 2 stays web-only. Measure how much of the spec corpus is readable with `pytest services/orion-hub/evals/test_reading_document_eval.py -s`.

**A URL is read once (2026-09-28).** Live 2026-09-27 the same NVIDIA page
finished Stage 1 three times, because the ingress only folded new requests onto
reads still in flight. Now a request for a URL whose Stage 1 already finished
is folded onto that earlier read with `last_error=already_read`, whoever asks:
World Pulse, curiosity, or Juniper through chat or the Hub. The receipt carries
`duplicate: "already_read"` (or `"already_queued"` for a read still in
progress) plus the earlier read's status and summary; the chat tool description
tells Orion to say the URL was blocked as a duplicate by design. Rows already
waiting when this shipped are passed on by a sweep each tick
(`skip_already_read_stage1` / `_stage2` in `orion/world_pulse_read/queue.py`;
log lines `world_pulse_read_skipped_already_read` and
`world_pulse_read_stage2_skipped_already_read`), and the operator retry refuses
with `already_read`. Stage 2 follow-up links that were already read are logged
(`world_pulse_read_stage2_reentry_already_read`) and skipped without using a
round trip.

**What Orion holds, in a reading and in chat** (`WAY_ROUND_SEATS_ENABLED`, default `false`; `scripts/way_round_lists.py`). On, both reading stages end with a short list of Orion's live beliefs and held wants, with their ids. A chat turn that Juniper typed on a Hub page also gets the open wants that a stored link ties to this session, marked as context. Not at the car's microphone, not for a guest, and not on Orion's own turns. A read that fails leaves the prompt as it was.

The model can call `recommend_reading(url, why_now)` to preserve a public source for asynchronous reading, or `reading_status(url=...)` / `reading_status(request_id=...)` to inspect existing work. Status requires exactly one selector. Use a supplied link directly without asking the user to remember a UUID. URL lookup uses the same normalization as ingress (including fragment removal), selects the newest matching request by creation time then seed ID, resolves duplicate aliases, and reports `lookup_url`, `matched_request_count`, and `selection=latest_request`. It does not fetch, enqueue, or retry. A missing URL returns `status=not_found`, `request_id=null`, and count zero. Different paths, queries, and arXiv versions remain distinct. Existing ID lookups are unchanged. A queued latest request does not imply earlier requests never ran; returned attempt counts and match count must not be flattened into that claim. Tool discovery alone is not evidence of status. WebFetch/search remain the tools for facts needed immediately. URL presence never automatically submits work.

Deploy Hub's URL-aware listener before the governor/tool producer. Old ID callers remain compatible; an old listener rejects the new URL selector rather than fabricating status. No queue migration or env change is required.

Legacy World Pulse rows without request IDs are included in URL lookup and match counts. They return their real `seed_id` with `request_id=null`; this is distinct from `not_found` and never qualifies as a durable recommendation receipt.

Both turn types receive a caller-bound stdio MCP tool through the existing harness. Hub accepts its internal bus RPC into the existing Postgres `world_pulse_read_seed` queue, commits, then emits `orion:reading:requested` and returns durable state. Pub/Sub publication alone is not acceptance. World Pulse discovery/backfill, recommendations and capped Stage 2 reentry share this queue; Wallet A/B and curiosity run accounting retain their roles.

**Durable admission and wallets.** Both stages submit `reading.turn` to `HUB_READING_DURABLE_URL` (host-network default `http://127.0.0.1:8124`). They no longer start unheld unified turns. An immutable Postgres binding preserves the prompt/run ID while the existing graph checkpoints GPU waiting, heartbeats the hold, fences recovery and releases it. Hub validates the hold and keeps `reading_only=True` / `no_write=True`; parsing, evidence checks and landing stay here. Waiting or a lost acceptance reply spends neither wallet slots nor failed attempts. Settled work charges once per durable run via an atomic Redis settlement marker; pre-reader refusals instead set the existing exponential retry backoff. Markers deliberately do not expire because checkpoint replay has no fixed expiry. Operator cancellation stops the seed without an automatic retry or wallet charge. Known admission refusals do not spend a seed failure attempt. Actual reader errors retain bounded retries. A post-processing retry reuses the saved result and charge.

Deploy `manual_migration_reading_durable_turn.sql`, the updated admitted durable runner, and Hub together with reading workers paused. Then re-enable the workers. There is no direct-turn fallback if the runner is unavailable. Existing wallet caps/windows govern submission; queued admission may occur after the submission window closes. Active bindings take precedence over fresh seeds and are protected from stale-digest cleanup. To inspect a wait, look up `reading_durable_turn.run_id` for the seed and `GET /runs/{run_id}`; it includes checkpoint status, pool state, actual turn result and whether a `run.started` event exists. This does not change thermal policy or GPU capacity.

**Progress and acceptance.** Both queues are FIFO within priority, including retries; new feed arrivals cannot indefinitely jump ahead of an older retry. The existing wallet backoff still controls admission retry rate. FIFO does not supply GPU capacity, and a persistently deferred oldest item can hold up younger same-priority work. To verify one source using stored artifacts, run inside Hub:

```sh
python3 -m orion.world_pulse_read.verify --url https://arxiv.org/abs/2310.19279
```

The check uses `POSTGRES_URI` and a read-only transaction, resolves the latest URL's duplicate alias, and verifies both typed results, the existing source-fetch evidence policy, matching trace/seed IDs, nonempty Stage 1/2 journal bodies, and `landing_at`. Exit 0 means complete under those checks, 2 means incomplete, and 1 means unavailable. `--watch-seconds 3600` repeats the read-only check with a bounded wait. It does not enqueue, retry, repair, or claim semantic correctness of the model's findings. No schema migration or env change is required for this scheduling patch. Old failed rows are not automatically requeued.

**Read evidence.** A Stage 1 seed is only marked `done` when the harness tool trace shows the turn actually fetched its source: a WebFetch (or firecrawl / context-mode fetch) of a non-listing page on the seed's site (not the homepage or a `/news`-style index; sibling endpoints such as YouTube oembed or the arXiv export API count) whose result carried at least 200 characters. A WebFetch cross-host `REDIRECT DETECTED` notice does not count. The governor derives this from raw tool_use/tool_result pairs (`HarnessRunV1.source_fetches`, `orion/harness/reading_receipts.py`), Hub puts it on the final frame as `harness_source_fetches`, and it is stored on the handoff as `read_evidence`. A turn without it is `failed` (slot charged -- the reader ran) with `last_error` = `no_read_evidence` (nothing usable fetched from the site; terminal), `no_read_evidence:thin_fetch` (a page on the site was fetched but every result was under the floor; terminal, separate label for calibrating the floor), or `no_read_evidence:harness_unreported` (the governor predates the field; retried as transient). **Deploy the governor before Hub**: a new Hub on an old governor charges and retries every read. **Rolling Hub back** after new rows exist makes the old Stage 2 reject them as `handoff_invalid` (`WorldPulseReadHandoffV1` forbids unknown fields) -- pause Stage 2 first. Stage 2 skips a handoff with no `read_evidence` (`stage2_status=skipped`, `stage2_error=no_read_evidence`, lifecycle `stage2_failed`, `reading_status` = `skipped`) before debiting Wallet B. Policy: `orion/world_pulse_read/read_evidence.py`. Log line: `world_pulse_read_fetch_evidence`.

**Reads in flight (2026-10-14).** Each Stage 1 and Stage 2 tick makes up to `HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT` claims (default 3; 1 = one read at a time). The claim order puts seeds with a submitted durable turn first, so in-flight reads are polled before a new one starts, and a new one only starts while fewer than that many are in flight. Before this, a tick claimed one seed, so a running read was re-claimed every tick and no second read was ever submitted: the GPU pool never saw two agent holds to spread over gpu1/gpu2. Priority order and Stage 1 before Stage 2 per seed are unchanged. Log line: `world_pulse_read_tick_claims n=<k>`.

**Reading pull (2026-10-21 .. 2026-11-07, retired).** The dispatch rung's motor allocator could ask Hub for ONE extra Stage 1 read (`orion:world_pulse_read:pull:request`), with a treated/control holdback. It retired with the proposal, policy and dispatch rungs (ladder retirement PR 6, `docs/superpowers/specs/2026-11-04-retire-proposal-policy-dispatch-rungs.md`); Juniper ended the experiment. Hub's own lane does every read. The `pull_dispatch_id`, `pull_arm` and `pulled_at` columns on `world_pulse_read_seed` keep their history; nothing writes them.

**Retro leisure start and memory export (2026-10-22, Orion plays Zelda sections E and F; trigger moved into Hub 2026-11-05, ladder retirement PR 1).** Hub's own leisure timer (`scripts/retro_leisure_self_start.py`, every `RETRO_LEISURE_SELF_START_TICK_SEC`=300 s, kill switch `RETRO_LEISURE_SELF_START_ENABLED`, ON) is the only trigger; the allocator's `retro_leisure_session` route and the `orion:retro_leisure:start:*` RPC are gone. Each tick mints an act id (`retro_self_start:<uuid>`), places the shadow `hub.retro_leisure` bid, then asks the leisure runner (`scripts/retro_leisure.py`) for its own `should_start(settings)` verdict and records a refusal by name. A tick does nothing while its own session runs, while `RETRO_LEISURE_ENABLED` is false, or with no runner (never a fake session). An error retries after 60 s. `GET /health` -> `retro_leisure_self_start` shows the last tick, the last start and refusal counts. A passed gate starts `run_leisure_session(settings, act_id=<act id>)`; a refusal from its own re-check within 5 s is still a refusal. Otherwise the timer opens one `play` act (`hub.retro_leisure`, key = act id, `test_before=retro_leisure_dispatch:<act id>` (prefix kept from the dispatch era), horizon 2400 s = 1800 s session cap + 600 s save/export, `scripts/act_emit.py`). When the leisure session ends the timer passes its `RetroSessionEnded` to `scripts/retro_memory_export.py:export_leisure_outcome` (co-play handoffs reach the same export through `app.state.retro_session_end_sink`): it builds one deterministic summary (facts and counts only; "played together" when a human drove more than half of the frames), writes one `retro_play_sessions` row (migration `services/orion-sql-db/manual_migration_retro_play_sessions_v1.sql`, also created lazily), one active `memory_cards` row with provenance and trust_source `retro_play`, links them, and closes the leisure `play` act (1 only with at least one real planner decision). Kill switch: `HUB_RETRO_MEMORY_EXPORT_ENABLED` (ON). Log lines: `retro_leisure_started`, `retro_leisure_refused`, `retro_memory_export`.

**Co-play play act (2026-10-23, body-economy A5).** A co-play handoff (Juniper hands her controller to Orion's goal motor on `/retro`) is an act too. `scripts/retro_routes.py` `watch_coplay` opens a `play` act (actor `hub.retro_coplay`, key and correlation id = the session row key `<retro session id>:<handoff start epoch>`, `test_before=retro_play_sessions:<key>`, stamped at the handoff start, horizon 2400 s) when it first sees a Zelda cognition policy, through `app.state.retro_session_start_sink`. The export closes it (1 with at least one real planner decision). Both the Hub and the Retro gateway register the opener; the gateway opens its own bus client (`ORION_BUS_URL`) in the background for it. Before this, co-play opened no act and the gateway had no bus, so `grammar_acts` held 0 retro acts while every played session ran through co-play. Log lines: `retro_gateway_act_bus_ready`, `coplay_act_open_failed`, `coplay_act_close_failed`.

**Stale digest items.** Every Stage 1 tick marks pending `digest_item` seeds older than `HUB_WORLD_PULSE_READ_DIGEST_ITEM_MAX_AGE_DAYS` (default 5, 0 disables) as `skipped` / `stale_digest_item`, except one that a finding or reading request was aliased onto. Digest items are priority 10 behind findings and readings, so without this the tail only grew older. Log line: `world_pulse_read_skipped_stale_digest_items`.

The MCP response preserves the full `{ok, result, error}` envelope. Only `ok=true` plus a row-backed `result.request_id` proves acceptance. The Harness Governor correlates raw FCC `tool_use.id` / `tool_result.tool_use_id` pairs, validates the deterministic request ID, records the outcomes on `HarnessRunV1.reading_receipts`, and applies the same deterministic truth gate before the draft and final voice response leave the service. Failed, timed-out, missing, or malformed receipts produce `acceptance is unknown`; model-authored persistence/future-work claims and unfetched summaries are discarded rather than phrase-matched.

Hub logs `reading_tool_failed` with the RPC correlation ID, operation phase, exception type, SQLSTATE and one of `no_pool`, `connection_failure`, `schema_incompatible`, `enqueue_failure`, `status_failure`, `reading_result_failure`, or `reading_search_failure`. Exception detail is bounded and credential-bearing Postgres URLs/password parameters are redacted. The model-visible failure remains intentionally generic.

Apply `services/orion-sql-db/manual_migration_general_reading_v1.sql` after the two existing World Pulse read migrations, then rebuild/restart Hub and harness governor from a worktree. No new operator env keys or HTTP submission endpoints are required. Existing reading enable flags stop consumption; queued state remains inspectable. Rolling back the code can leave the additive columns in place; pause the workers first if general `reading` rows remain, because the older seed model cannot parse that new kind.

A completed source can be reread in a later turn. Concurrent requests for an active URL retain their own provenance as aliases without another active read. Final `completed` requires the existing SQL journal rows; missed journal commands are replayed from saved artifacts without another model call or wallet debit. Reading stages have only WebFetch/WebSearch and produce attributed candidates through the existing server-owned adapter.

See [implementation, exact checks and runtime limits](../../docs/superpowers/pr-reports/2026-09-10-general-reading-pr.md). The dedicated local/CI gate installs `tests/requirements-reading.txt`; `RUN_READING_POSTGRES=1` enables disposable local PostgreSQL integration tests, never a production DSN.

**The stance pass does not see the reader's output contract (2026-10-29).** A reading prompt holds two jobs: the task, and the JSON shape the reader must return. The prompt builders wrap that JSON shape (and the relationship-claim instructions) in `<<<READER OUTPUT CONTRACT>>>` fences (`orion/world_pulse_read/reader_contract.py`). `reading_turn_listener.py` passes `execute_unified_turn` a stance view with each fenced block replaced by one line (`stance_view_message`); the motor still gets the full prompt. Before this, the stance model saw both contracts and wrote the reader's keys instead of its own (live 2026-10-26..28: 6 of 6 Qwen3.6-35B reading stances deferred as `empty_imperative`; 3 Bonsai-2-27B stances spent the 8000-token budget weighing the two schemas and returned nothing). A brief without fences (queued before this change) gives the stance the full prompt, as before. Eval: `services/orion-hub/evals/test_reading_stance_prompt_eval.py`.

**Retained fetch text and relationship claims (#2497).** On reading turns only, the harness copies each usable fetch tool_result onto the evidence (`SourceFetchEvidenceV1.content_text`, capped at 64K chars; a longer one is not retained rather than cut). Stage 1 stores it content-addressed in the existing `reading_document_snapshot` table and keeps only `content_sha256` on `read_evidence`, so the reading record links to the exact text by hash and no stored handoff carries a page (`orion/world_pulse_read/fetch_text.py`). A web fetch's text is the fetch tool's digest (`tool_digest`), not the page; only a document snapshot is `source_text`. Only reading turns carry the text on their final frame; chat frames never do.

Stage 2 then gets, in its prompt, the concepts this read produced (looked up as the node ids the materializer actually stored), up to 24 EXISTING atlas concepts whose label appears in the read (Recall's region-rank + label-in-text retrieval), and the retained text. It may return `relationship_claims` (subject id, predicate, object id, statement, quote). Code decides (`orion/world_pulse_read/assertions.py`): an unknown id, a predicate outside `subtype_of / part_of / refines / associated_with / causes / co_occurs_with`, or the same id on both ends is refused and writes nothing. Otherwise a proposal goes to `substrate_graph_journal`; rule `reading_quote_rule_v1` accepts it to `provisional` only when the quote (at least 4 words) is found verbatim in the retained text, names the object by its stored label, and the predicate's domain rule holds. Everything else stays `proposed` with no link. Each claim's receipt (outcome, reason, sha256, UTF-8 byte span) is stored on `stage2_result_json`. Hub's own `AssertionProjector` (only `world_pulse_read_stage2` claims) writes the Assertion node and the walkable link every Stage 2 tick. Reads stored before 2026-10-10 have no retained text and get no claims (no backfill). Retention needs orion-harness-governor, orion-durable-runs and Hub all on this code: an older governor or durable-runs silently drops the text (log `reading_claim_text_missing`). Kill switch: `HUB_WORLD_PULSE_READ_ASSERTIONS_ENABLED=false`. Log lines: `reading_claim_context`, `reading_claims_recorded`, `reading_assertions_projected`. Eval: `pytest services/orion-hub/evals/test_reading_assertion_eval.py -s`.

**Claim objects by meaning (2026-10-13).** Atlas labels are chat-topic phrases and earlier readings' concept names, so a news page almost never contains one verbatim: before this, 4 of 6 reads with retained text were offered no object at all. Stage 2 now fills the rest of the 24-object list with the concepts nearest each subject by embedding (`orion/world_pulse_read/concept_search.py`): every non-fenced atlas concept is embedded once as `label` or `label: definition` (vector-host, bge-large-en-v1.5) into the Chroma collection `orion_atlas_concepts` by a Hub loop (log `reading_concept_index indexed=N pending=N`; a first build of ~1,000 concepts takes about 2 minutes), and each subject's own text is embedded per read; every indexed concept is then scored by its best mean-centered cosine to any subject (the whole index is read per read, ~2 s, since Chroma's own nearest order is raw cosine). Every hit is re-read from the store and re-gated (stored concept, not a fenced memory node, label at least 3 characters, not the read's own concept, not already offered by label). Floor: centered cosine 0.35 (2026-10-14; it replaced a raw-cosine floor of 0.65, which has no calm state: unrelated pairs rest at 0.53 raw, 0.05 centered). Set from a live replay: same-read concept pairs p50 0.37, cross-read pairs p95 0.30 / p99 0.46. Label hits always come first. The prompt lists meaning objects separately. With `reading_meaning_target_v1` off (below), it says a claim to one is recorded for review, and the quote rule is unchanged, so such a claim is journalled `proposed` (`quote_not_about_endpoints`) unless the quote names the object by its stored label; that only happens for a concept ranked below the label path's 500-concept scan whose name is in the text, and it is linked exactly as the label path would have. Uses `HUB_READING_SEARCH_CHROMA_URL`/`HUB_READING_SEARCH_EMBED_URL` (empty = label objects only); the embedder or index being down keeps label objects (log `reading_claim_related_unavailable`). `reading_claim_context` now logs `named=`, `related=`, `related_top=`, `related_ms=`. Live replay (read-only; targets offered and acceptable links before/after, optional `--llm-url` to run the claim block through the model and the real `plan_claims`): `PYTHONPATH=. .venv/bin/python services/orion-hub/evals/run_reading_link_targets_replay.py`.

**Meaning-only link rule `reading_meaning_target_v1` (2026-10-14).** A claim to a concept offered by meaning only (its label is not in the read) used to stay `proposed` by construction. It is now accepted to `provisional` when, and only when: the predicate is `associated_with`; the quote (4+ words) is found verbatim in the retained text and names the SUBJECT (this read's own concept) by its stored label; both ids are stored nodes; and the concept was in this read's offered list (the context bound with the prompt). The prompt says so. Other predicates are `meaning_target_predicate`, a quote not naming the subject is `quote_not_about_subject`; both stay `proposed`. A meaning-offered concept whose label the text does contain is treated as a named target (full quote rule). Decisions carry policy `reading_meaning_target_v1`, receipts reason `accepted_meaning_target`; `reading_claims_recorded` logs `meaning_rule_decisions=N`. Revert: `HUB_WORLD_PULSE_READ_MEANING_TARGET_LINKS_ENABLED=false` (default `true`) stops new ones; `python3 scripts/reading_meaning_links.py list|withdraw [--yes] [--since ISO] [--seed-file F]` (from `services/orion-hub`, `PYTHONPATH=.:../..`) counts them and appends a `rejected` decision on each standing one, which Hub's projector closes on its next tick. Eval: `pytest services/orion-hub/evals/test_reading_assertion_eval.py -s` (meaning batch); live replay: `run_reading_link_targets_replay.py --tags meaning_rule --llm-url ...`.

**Reading choice point (personality rev 4, Move 1; 2026-11-15).** Stage 2 already ends with `need_stage1_urls`, the links Orion wants to read next. The Stage 2 prompt now also shows a numbered list of up to 12 links Stage 1's read contained (`orion/world_pulse_read/next_read_choice.py`): page order (Stage 1's fetch order, then position in the retained text) is the market rank; the pages Stage 1 fetched, asset files, the read site's own top-level navigation and links Orion already read (exact URL) are left out. No list when the read's chain already holds `HUB_WORLD_PULSE_READ_STAGE2_MAX_ROUND_TRIPS` hops (every pick would be refused). After the pass, Hub parses the list back out of the prompt actually bound to the durable turn (never a recomputation) and publishes one `PersonalityChoiceV1` (lane `reading`) per pick on `orion:personality:choice`: a listed link carries its rank, a fetched link outside the list (met this turn, or a parent-page link the list left out; `situation.unlisted_picks`) is an unranked pick, an empty list is `declined_all` over every shown link, guessed (never-fetched) URLs are ignored. Reading rows feed tendencies and care but never the family endorsement score, source (c) (`ENDORSEMENT_EXCLUDED_LANES` in `orion/physiology/weights.py`): every option is in `hub.world_pulse_read` and the choice happens inside a reading run, so the rate would only measure "kept reading once already reading". Source (c) also now counts one decision per offer, not one row per pick. No new model call. Log: `reading_choice seed=... reason=picked|declined_all|no_links_shown|only_unfetched_urls|all_shown_picked shown=N picked=N published=N`. Off: `HUB_WORLD_PULSE_READ_CHOICE_ENABLED=false` (default `true`) removes the list and the rows; hops are unchanged. Eval: `pytest services/orion-hub/evals/test_reading_choice_eval.py`; live read-only estimate: `PYTHONPATH=. python services/orion-hub/evals/run_reading_choice_replay.py --days 7`.

**Reread backfill for reads with no retained text.** `operator.reread_read` puts a finished read (both stages terminal, no other row on the URL) back to Stage 1 pending on the same seed row, consuming its finished durable runs (the success path leaves them unconsumed, and `bind_turn` would otherwise resubmit the old run and get its cached result); Hub's workers then read it again exactly like a new read (new durable attempt, text retained, Stage 2 again). The stale digest sweep spares a pending row that already holds a read. `scripts/reading_reread_backfill.py snapshot|run --yes|report|rollback [--yes] [--restore-seeds]` drives it `--concurrency N` reads at a time (default 1; N > 1 needs Hub `HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT >= N`), starting each only while the GPU pool has nothing but this run's own reads and the reading queue is otherwise idle (a re-queued row keeps its old `created_at` and would jump live reads), restoring the old row when a re-read does not finish, under `/tmp/reading-reread-backfill/` (`progress.log`, `snapshot.jsonl`, `results.jsonl`, `report.md`, `before_after.csv`); `run` refuses until the running Hub has this code and the flag on.

**Reading tab (operator).** Hub's **Reading** tab (`#reading`, standalone at `/reading`) lists every read newest-first and shows what each produced: Stage 1's `what_i_learned`, candidate priors, concept candidates, open threads and `read_evidence`; Stage 2's summary, priors tested, hops and round trips; matching journal entries; durable runs and duplicate requests. A handoff on a row whose Stage 1 did not finish is labelled rejected, never shown as learning. Old skipped digest items are hidden unless asked for. Endpoints (under `/world-pulse-read`):

- `GET /api/reads?phase=all|active|done|failed|skipped|with_output&kind=&include_stale=&limit=&offset=`
- `GET /api/reads/{seed_id}`
- `POST /api/reads` `{url, why_now, title}` -- the same `enqueue_reading` ingress as `recommend_reading`, with provenance `invocation_context="operator"`, `requested_by="juniper"`.
- `POST /api/reads/{seed_id}/cancel` -- a stage with an open durable binding is cancelled at `HUB_READING_DURABLE_URL` and finished by the worker's existing cancel path; a waiting stage with no binding is skipped here. Both use `reading_cancelled_by_operator` and never charge a wallet. `run_already_finished: true` means the run had already completed or failed, so the cancel changed nothing.
- `POST /api/reads/{seed_id}/retry` `{stage: 1|2}` -- terminal (`failed`/`skipped`) stages only, not aliases, no open binding; Stage 1 also refuses a URL already active elsewhere and any digest item older than `HUB_WORLD_PULSE_READ_DIGEST_ITEM_MAX_AGE_DAYS` (the stale sweep would skip it again next tick; the tab's **Read this URL again** button queues it as a new read instead); Stage 2 needs Stage 1 `done` with read evidence. Both refuse `already_read` when another row already finished that stage for the same URL. Resets that stage's attempts. The **Read this URL again** button is hidden once Stage 1 is done (a new request would be blocked as a duplicate).

Controls require `X-Requested-With: orion-hub` with a JSON body (same cross-site guard as the GPU pool panel); there is no operator token. Refusals return a short code (for example `url_already_active`) that the tab explains in plain words. Logs: `reading_operator_submit`, `reading_operator_cancel`, `reading_operator_retry`. Query/control code: `orion/world_pulse_read/operator.py`.

### Introspect responder: `reading_results`

**What it does.** Answers Orion's question "what did I actually learn from
reading?" for the orion-introspect `reading_results` tool. It returns only
what the reading pipeline really produced. For the whole tool family (which
turns get it, truth rules, search pattern, how to add a tool), see the
[harness-governor overview](../orion-harness-governor/README.md#orion-introspect-orion-reading-back-their-own-records).

- **Transport.**
  - The request arrives on the existing reading RPC channel
    `orion:reading:tool:request`, operation `reading_result`, from
    orion-harness-governor.
  - `ReadingListener` replies on `orion:reading:tool:result:<correlation_id>`
    with an `IntrospectResultV1` inside `ReadingToolResultV1.result`.
- **Modes.**
  - Recent finished reads (optional `since`, `limit` ≤ 5).
  - One read by `request_id` or `url`, even an unfinished one, so its
    status can be reported.
  - `query=` by meaning (below).
- **The gate: only verified reads count.**
  - A reading appears in recent or search results only when it is not a
    duplicate alias, Stage 1 is `done`, and its handoff carries tool-trace
    `read_evidence` that the source was actually fetched.
  - The item's text is the Stage 2 summary, falling back to Stage 1's
    `what_i_learned`.
  - The SQL filter only requires non-empty `read_evidence`; the
    same-source check runs per row (`_source_read`). A recent or single
    lookup whose evidence does not match its source, or an unfinished row,
    reports `learned=false` and empty text, never model prose. Search drops
    such rows.
  - Code: `orion/world_pulse_read/introspect.py` (`_VERIFIED_WHERE`,
    `_learned`).
- **Label.** Every item is `epistemic_status="unsettled"`: source-attributed
  candidates, not settled beliefs.
- **Logs.**
  - Success: `introspect op=reading_result corr=<id> items=<n> total=<n>
    mode=recent|lookup|query`.
  - Failure: `reading_tool_failed correlation_id=<id>
    category=reading_result_failure|reading_search_failure|connection_failure|no_pool|...`.
  - The model gets a generic error, never SQL or exception text. The MCP
    wraps it as a tool error, e.g. `reading_results: answer unknown
    (reading_search_unavailable; answer unknown)`. Non-search failures reuse
    the reading queue's `reading_queue_unavailable; acceptance unknown, retry
    the same request` text; its retry hint is harmless for a read-only
    lookup.

**Reading search (orion-introspect `reading_results query=...`).** A loop in `ReadingListener` embeds each verified reading once (title + learned text, via vector-host HTTP `/embedding`) and publishes `VectorUpsertV1` on `orion:vector:semantic:upsert`; orion-vector-writer stores it in Chroma `HUB_READING_SEARCH_COLLECTION`. The loop is hash-aware, so a Stage 2 summary replacing Stage 1 text is re-indexed, and it doubles as the backfill (`reading_search_index indexed=N pending=M` every `HUB_READING_SEARCH_INDEX_INTERVAL_SEC`). A query embeds only the question, keeps Chroma hits at or above `HUB_READING_SEARCH_MIN_SIMILARITY`, and re-reads each hit from Postgres through the same verified-reading gate. Embedder/Chroma failure or a not-yet-built index is logged as `reading_search_failure` and reported to the model as "answer unknown", never as no results. Recalibrate the floor with `python services/orion-hub/evals/run_reading_search_calibration.py`.

## Orion's Day (daily letter)

Once a day Orion writes Juniper a letter about yesterday (one America/Denver calendar day).
Since living Prime Part 3 (design #3224, 2026-11-12) the letter is Prime's end-of-day turn:
Prime (orion-mind) decides when to write it, and Hub only builds the day's input on Prime's
order and emails the result. Hub's old letter timer is retired.

- **Prime's order** (`scripts/orion_day_order.py`): `GET /api/orion-day/letters/<date>` says
  whether the day has a letter; `POST /api/orion-day/letter-run` (`OrionDayLetterOrderV1`) gathers
  the day (`orion/orion_day/`, read-only SQL), builds the brief and submits ONE admitted
  `orion_day.letter` durable run under Prime's run id and correlation id
  (`HUB_ORION_DAY_DURABLE_URL`). Answers (always HTTP 200): `submitted`, `exists`,
  `already_written`, `empty_day`, `refused`, `unavailable`. The day before the letter is named
  in the brief's `missed_letters` when it has no row and Prime did not list it. Orders for one
  day are serialized. Hub never submits a letter on its own. Kill switch: `HUB_ORION_DAY_ENABLED`.
- **Intentions Prime takes on** (`scripts/intention_order.py`, choice-as-EFE Step -1, 2026-11-13): when Prime takes
  a concern on (here: a promise Orion made in a chat with Juniper), it calls two routes. `POST /api/intention/run`
  (`IntentionOrderV1`): the promise adapter (`orion/prime/intention_sources/turn_promise.py`) reads the exact quote
  (`harness_turn_trace`) and the one exchange (`chat_history_log`); Hub submits ONE `intention.carry` durable run with
  the promise's horizon (promise + 72 h) as its admission deadline (`HUB_CURIOSITY_DURABLE_RUNS_URL`). Answers:
  `submitted`, `exists`, `refused` (the adapter refused, no room before the horizon, a 4xx),
  `unavailable` (transient, incl. a 422 from an older durable-runs). `POST /api/intention/deliver`
  (`IntentionDeliverV1`): one live send into the ORIGINATING thread through outreach (`offer_message(session_id=)`,
  door `intention`, every gate on: quiet hours, the shared daily cap, recent chat, strain, the economy). Held for a
  timing reason -> the reply is still written into that thread's history (`record_in_thread`). Refused by a content
  guard (PASS, an ungrounded signal claim) -> nothing is written, `failed`. Answers `published` until the
  `chat_history_log` row is visible, then `already_delivered` (the only answer that closes Prime's act 1). Kill
  switch: Prime's `PRIME_INTENTION_TAKE_ON_ENABLED` (no order is sent while it is off).
- **Something that won Orion's attention** (route `next_letter`, 2026-12-22): the adapter
  (`orion/prime/intention_sources/attention_win.py`) reads the win from the view `attention_win_offered`, which holds
  offered wins only; the login `orion_hub` cannot read the table behind it. On delivery Hub stores the reply once in
  `orion_letter_input` and answers `already_delivered`. That row is the proof. It names the win (`about_ref`) and how many tools the run
  called (`tool_calls`, over all its tries, counted from `orion_turn_step`; NULL when a 0 could not be trusted), and the letter shows the count. A reply that is nothing but the word PASS is not stored and closes 0; a report with a PASS line in
  it, or a reply that says Orion found nothing and why, is stored. The
  run's deadline is 24 h from the order, and a re-sent order keeps the first one. There is no chat message and no wait for
  the letter; orion-durable-runs puts the reply in the next daily letter's turn. Before deploying Hub, apply
  `manual_migration_orion_letter_input_v1.sql`, then `scripts/sql/2026-12-22_grant_services_attention_win_carry.sql`.
- **Any other concern, and a promise made outside a chat with Juniper** (route `next_letter`, 2026-12-23): a concern no
  adapter claims goes through `orion/prime/intention_sources/own_choice.py`. Hub reads nothing for it: the words come on the
  order (`concern_text`), and an order without them is refused. For a promise, `turn_promise.py` reads which kind of turn made
  it from the turn's first `cockpit_turn_sighting` row and its reply from `harness_turn_trace`. Both are delivered as above.
  Every accepted take-on, on any route, passes `IntentionDesk._accepted` once (log `intention_submitted`). No new grant:
  `orion_hub` already reads both tables.
- **An order sent again** (every source, 2026-12-23): Hub asks orion-durable-runs for the run before an adapter may refuse. When
  it exists the answer is `exists` with the run's own route and first deadline (`GET /runs/<id>`, `carry`), even if the source can
  no longer be read. When orion-durable-runs is away the answer is `unavailable`, not a refusal. A run is never given a deadline
  later than the order's `horizon_at`, and never started after its `start_by` (`unavailable`; Prime sends the order again when it
  still wants it). That is what lets Prime take "no such run" as final after it cancelled one.
- **The run** (orion-durable-runs) writes the letter as one unified turn (session
  `orion_day_letter`; Hub does not frame it as a curiosity run) and persists the row.
- **Email** (`scripts/orion_day_mailer.py` decides when; `scripts/orion_day_email.py`,
  `templates/orion_day_letter.html.j2` render): on a terminal `orion_day.letter` run state, and
  on a sweep every `HUB_ORION_DAY_EMAIL_SWEEP_SEC` over the last 3 days, a row
  with `emailed_at IS NULL` is rendered (HTML with inline styles + a full plain-text
  part, nothing truncated, up to `HUB_ORION_DAY_MAX_IMAGES` reverie images inline as
  `cid:reverieN@orion`) and sent through orion-notify. `emailed_at` /
  `email_notification_id` (uuid5 of the date) are stamped only when notify answers
  `email_status == "sent"`. Kill switch: `HUB_ORION_DAY_EMAIL_ENABLED`.
- **Threads** (`carry_forward_md`): the letter's own closing list. The curiosity carry-forward
  offer is retired (2026-11-12): the threads become Prime concerns, and curiosity hears about
  them only through Prime's graded `ask`. The email shows them under "Threads I am carrying",
  with the turn's correlation id and any missed days.
- **What I read** (2026-10-13): a compact section right under the threads. Per read
  of the day: what the piece says (Stage 2's `article_summary`, 3-5 sentences about the
  source itself), what Orion took from it (the first two sentences of the stored Stage 2
  summary, verbatim), and what the read changed -- a link made (accepted claim whose
  latest journal decision is still accepted) or a belief moved (a curiosity run moved a
  prior and that run's own `why`/`formed_from` text names the read). A read that changed
  nothing says so in one line; when the graph could not be read the line says "beliefs
  not checked" instead of "no belief moved" (`sources.reading_beliefs`). Built from
  records only: `orion/world_pulse_read/findings.py`, attached as `ReadingItemV1.findings`.
  Reads stored before `article_summary` existed show "(no summary of the piece was recorded)".
- Deploy order (Part 3): orion-hub first (it reads the new `sources` fields with forbid models),
  then orion-durable-runs, then orion-mind (Prime starts ordering).
- Checks: `tests/test_orion_day_order.py`, `tests/test_orion_day_mailer.py`,
  `tests/test_orion_day_what_i_read.py`; eval
  `python services/orion-hub/evals/run_orion_day_email_eval.py [--material m.json]`.

### Prime's gate: one record and one email for each thing Orion starts (`scripts/prime_gate.py`, 2026-12-24)

Design: `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`. The gate writes down what Prime decided and tells
Juniper. It never decides whether an act may run, and an act never waits for its email. With `prime_gate_event` missing, the
database away or orion-notify down, every take-on works as before.

- **What is written.** One `prime_gate_event` row for each act: Orion's words, why, the thought, the run, and the state
  (`starting`, `waiting`, `needs_juniper`, `refused`, `done`, `did_not_work`, `not_confirmed`, `lost`, `stopped`, `undecided`, `promise_left`). Take-ons arrive on the existing order
  call (`IntentionOrderV1.gate`) and are recorded in `IntentionDesk.order` after the answer, for every kind of take-on. Everything
  else Prime tells Hub comes to `POST /api/prime/gate`: a message with no take-on, a refused move, a start Orion put off, an end.
- **What is emailed.** A start, a wait, a failure, a lost run, a need, and a message. A refused move and work that ends well are not
  emailed. A chore's block is not either: its own desk sends that email when the reply is delivered, and the gate does it only when
  no delivery came. The same need is emailed once in 24 h. A reply that was only `published` leaves the act open: it is `done` when
  the chat row is there, and `not_confirmed` when that never happened by the deadline. An order answered too late writes no row.
- **Orion's pursuits** (`scripts/prime_gate_pursuits.py`). One email when a pursuit opens and one for each `ask` on a trail. Nobody asks the gate for
  them: each minute it reads `orion_pursuit` and `orion_pursuit_step` (last 24 h) and writes a row and an email for what has none, so a restart
  loses nothing and sends nothing twice. Kinds `pursuit` and `pursuit_ask`, actor `orion`, no thought and no run. Not counted as Prime's acts or messages.
- **Needs Juniper.** A carry turn may end its reply with `NEEDS_JUNIPER: <what it needs>`. The email quotes it, and adds what the Docker
  door refused in that turn.
- **Never two emails.** One `prime_gate_email` row for each act and step, claimed and committed before the send. An email that may
  have gone is `unknown` and is not sent again; `notify_requests` settles it when it can, and after an hour one later email says
  that the earlier one was not confirmed. Only an email that surely did not go is tried again: after 1 minute, after 5, then every
  30, for 24 h. A start or a wait that is still unsent when a later step is due is not sent (`already_told`): the later email carries
  Orion's words. More than 20 emails in an hour go out as one, and that one goes before any newer email.
- **Pages** (this host and the tailnet only): `/prime/gate` lists the acts and the emails that did not go, `/prime/gate/<id>` shows one.
  Its button calls `POST /api/prime/gate/<id>/stop` (needs the `X-Requested-With: orion-hub` header and a JSON body), which cancels the
  run in orion-durable-runs. Opening a page changes nothing. Links use `HUB_CHAT_ATTACHMENT_PUBLIC_BASE`; empty means no links.
- **The shared history.** Each email that went writes one `endogenous_outreach_decisions` row, source `prime_gate`. That source is in
  `CAP_EXEMPT_SOURCES`, so it uses up no chat message and starts no cooldown.
- **A curiosity run now** (`scripts/prime_gate_run_now.py`, rules in `orion/prime/run_now.py`). Prime's `curiosity_focus` with `"now": true` is one
  row of kind `curiosity_now`, answered at once; the run is started beside it through `CuriosityInvestigation.tick(carry=..., skip=...)`, which
  skips the cooldown and the daily cap and nothing else. At most 2 start in one Denver day. Any other hold, or a third one, leaves the row at
  `waiting` with the reason in plain words; the sweep asks again every 5 minutes, and after 48 hours it ends as `did_not_work`. A run with no
  receipt stays at `starting`, counts, and is started again only when curiosity itself has freed the question. However many runs get lost, 48 hours
  after the thought it ends as `lost`. After a lost run she gets a new "waiting" or "starting" email, on the same `prime_gate_email` row (its
  `notification_ids` keep both; the first `sent_at` is replaced). The run's id is on the row before the run leaves Hub, so a run cancelled
  elsewhere is found and not started again. A question that waits in the
  slot is not touched. The stop button works on it. `GET /api/prime/gate/curiosity` says what would hold one now and what became of the
  last ones. A good end sends nothing: a finished curiosity run is in the next daily letter anyway.
- **Rolling Hub back** past `prime_gate_run_now.py`: the older sweep reads a finished curiosity run as "no reply" and emails that. End the open rows
  first: `UPDATE prime_gate_event SET state = 'stopped', reason = 'Hub was rolled back', ended_at = now() WHERE kind = 'curiosity_now' AND ended_at IS NULL`.
- **One read from the thought to what the run did:** `prime_gate_event e LEFT JOIN curiosity_focus_request f USING (focus_id)` gives the
  thought (`e.thought_id`), the question (`f.question`), the run (`e.run_id`) and its end (`f.disposition`). Orion can read both tables.
- **Settings:** `HUB_PRIME_GATE_ENABLED` (the record) and `HUB_PRIME_GATE_EMAIL_ENABLED` (the emails), both true.
- **Deploy order:** `manual_migration_prime_gate_v1.sql` and `manual_migration_prime_gate_v2_run_now.sql` (the pull applies them), `scripts/sql/2026-12-11_create_role_orion_hub.sql` grants,
  orion-hub, orion-durable-runs (the cap list), then orion-mind. `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql` adds the
  view `prime_gate_daily` and lets Orion read all three.
- **Checks:** `tests/test_prime_gate_pg.py` and `tests/test_prime_gate_run_now_pg.py` (need `ORION_TEST_PG_URI`), `tests/test_prime_gate_routes.py`, `orion/prime/tests/test_prime_gate.py`.

### Reading findings reach Juniper (`scripts/reading_finding_outreach.py`)

**What it does.** When a read changes Orion -- a link it made is accepted and projected
into the graph, or a curiosity run moves a belief while citing the read -- Orion writes
Juniper a message in their own words. One message per read: every not-yet-told change of
that read goes into the same message. A change told once is never told again; a later
change of the same read (a belief moved days after the link) is a new message.

- **Same path as curiosity findings.** `EndogenousOutreach.compose` (the real unified
  turn; `PASS` means "not worth sending" -- the whole reply, or a line of its own after
  Orion's reasoning, see `is_pass_response`) then `offer_message` (decision log, grounding
  guard, sockets + chat history + notification). The recorded summary of the piece is
  delivered under Orion's message as stored, not regenerated.
- **Gates.** No daily cap and no cooldown for this kind (`skip_rate_gates`, Juniper
  2026-10-13). Disabled, turn-in-flight, recent-chat, quiet hours and arousal `strained`
  still apply; a blocked message waits for a later tick, it is not dropped. Sends do not
  consume the background tick's daily cap (`count_sent_on` excludes the source).
- **Spacing.** After a reading message reaches Juniper, the next one waits
  `_MIN_SPACING_SEC` (6750). Findings pile up overnight; without this they all went out
  when quiet hours ended (14 messages in 57 minutes on 2026-10-28). A PASS does not start
  the wait. A held bundle is recorded once as `reason='reading_spacing'` and stays pending.
  The last send time is read back from the decision log, so a restart keeps the gap.
- **Evidence.** The decision row (`endogenous_outreach_decisions`, `result_json.source =
  'reading_finding_outreach'`) carries `seed_id`, `finding_ids`, `finding_kinds`,
  `evidence_refs`; the delivered message carries an `outreach_provenance.v1` capsule with
  the exact prompt.
- **Seam.** `orion/schemas/reading_finding.py` (`ReadingFindingV1`, kinds `link_made`,
  `belief_moved`; a third kind adds one enum value and a producer). Not a bus payload yet:
  producer and consumers are all in Hub.
- **Env.** `HUB_READING_FINDING_OUTREACH_ENABLED` (on), `_TICK_SEC` (300),
  `_LOOKBACK_HOURS` (48: a change recorded within this window is told; reads up to 7 days
  old are watched, so a belief moved days after its read still counts), `_MAX_ATTEMPTS`
  (3 composition failures before a change is dropped), `_MIN_SPACING_SEC` (6750; 0 = off).

### Self-monitor self-questions (rung 6 E2, 2026-11-03)

`scripts/self_monitor_questions.py` polls the self-monitor state (Redis `orion:self_monitor:latest`)
every `SELF_MONITOR_QUESTIONS_TICK_SEC` (900). A faculty newly held `broken` or `unreliable` gets ONE
question in `curiosity_self_questions` (`minted_by='orion'`, family `lived`, id
`lived.self_monitor.<faculty>.<status>.<status_since>`), e.g. "My faculty
act.actions.journal.make.walkway_grade didn't run 22 of its last 28 tries in the last 7 days. Why?".
Once per status episode: last-seen statuses persist in Redis `orion:self_monitor:questions:seen`, and
the insert is ON CONFLICT DO NOTHING. Stale or absent state mints nothing. Not routed through
endogenous curiosity and never written as a node prediction_error. Kill switch:
`SELF_MONITOR_QUESTIONS_ENABLED=false`.
The row is written `door='held'`: it goes through the self-question door below before any sitting may
take it.

### Self-question door (2026-11-25)

Spec: `docs/superpowers/specs/2026-11-25-orion-self-reflection-drift-design.md`. Every question Orion
writes for its own self-inquiry (a sitting's `:SelfQuestionMint`, copied at finish; the self-monitor's
"Why?" question above) is stored in `curiosity_self_questions` with `door='held'`, and the self-inquiry
pick (and the "open lived questions" list a sitting is shown, and the curiosity introspect tool's open
self-questions) never takes a held row.
`scripts/self_question_door.py` judges held rows every `CURIOSITY_SELF_QUESTION_DOOR_TICK_SEC` (300), up
to 8 per tick, one call at a time, with the finding-register judge (prompt v2, temperature 0, thinking
off, on `HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE`; a label counts only when the served model is in
`PASSED_JUDGE_MODELS`). The question text is the item; `register.QUESTION_LINE` says it is a question.

- `philosophical` -> `admitted`: pickable as before.
- `operational` -> `routed`: never asked as self-inquiry. Offered to the investigate line as a self
  focus request (`origin='self'`, correlation `self_question_door:<question_id>`) when no focus is
  pending and no door offer was made in the last 6 h; otherwise it waits, visible in the `door` column.
  Prime's own focus replaces a pending door focus (the door never holds Prime out of the slot); an offer
  replaced or expired before a run took it is offered again, at most 3 offers. The focus prompt shows the
  door's reason as Hub's words, not Orion's.
- `no_finding` or a judge reply that is not one clean label -> stays `held`, `door_attempts + 1`; at
  `CURIOSITY_SELF_QUESTION_DOOR_MAX_ATTEMPTS` (3) -> `unjudged`, never admitted or routed by default. A
  gateway refusal, or a reply from a model not in `PASSED_JUDGE_MODELS`, is not counted (held, retried,
  least recently tried first).
- After the sitting: when the finding register labels a self-inquiry finding `operational`, the admitted
  Orion question it answered becomes `demoted` (`door_demoted_by_run` = that run) and is routed.
- Juniper's questions never pass the door. Rows written before the door (`door IS NULL`) stay pickable
  until the one-time backfill (`scripts/self_question_door_backfill.py`) holds them for the loop.

Trace per row: `door`, `door_reason`, `door_judged_at`, `door_judge_model`, `door_prompt_sha256`,
`door_attempts`, `door_demoted_by_run` (migration
`services/orion-sql-db/manual_migration_curiosity_self_question_door_v1.sql`). Log lines:
`self_question_door admitted|routed|held|unjudged|demoted|offered question_id=...`. Kill switch:
`CURIOSITY_SELF_QUESTION_DOOR_ENABLED=false` (loop off, nothing demoted, every Orion question pickable).
- **What it cannot see yet.** A belief counts only when the curiosity run that moved it
  names the read (URL path, seed id or request id) in the prior's `why`/`formed_from`.
  Live 2026-10-13: 0 of 26 run-written prior texts in the last 7 days cite any read, so
  only links fire today. The letter line says exactly that ("no curiosity run cited this
  read"), never "no belief moved".
- **Checks.** `tests/test_reading_finding_outreach.py`; replay eval (read-only, live):
  `PYTHONPATH=. .venv/bin/python services/orion-hub/evals/run_reading_finding_replay.py --days 7`.
- **Logs.** `reading_finding_outreach_result seed=<id> reason=<sent|orion_passed|...>`,
  `reading_finding_outreach_blocked seed=<id> reason=<gate>`,
  `reading_finding_beliefs_unchecked reason=<...>`.
- **Speed.** Belief matching runs on Hub's event loop, so it must stay fast: each text is
  normalized once (`belief_findings`). On 2026-12-30 it held every Hub page for about 2.5 s a tick.
  Each run logs `reading_belief_check reads= moves= moves_with_text= findings= sec=`, also when it
  finds nothing. The reading tick, the outreach tick and the day letter
  all log it. With no reads in 7 days there is no line. With an unreadable graph there is only
  `reading_finding_beliefs_unchecked`.

### Hub freezes with nothing in the log (`scripts/gc_pause_log.py`)

A garbage collection of 0.5 s or more is logged as `hub_gc_pause sec=<n> generation=<g> collected=<n>`.
Every Hub page waits for that long. A freeze with no such line next to it has another cause.

Hub keeps two whole concept graphs in memory, and a full collection used to walk all of it (8 to 19 s,
issue #5131). Now a full collection of 0.25 s or more sets its survivors aside (`gc.freeze()`), so the
next one does not walk them. What loaded before Hub's start, both graphs, is set aside before the first
request. A short collection follows each set-aside: Python starts the next full one after a quarter of what
the last one walked, and a quarter of the whole heap is a pause of over a second. They are still freed when nothing refers to them any more, except
reference cycles. So every night at 11:30 UTC everything is let go and one full collection walks the
whole heap: one pause of about 14 s (a guess from the live pauses). A thread inside Hub does it
(`hub-gc-watch`), so it starts again with Hub and no host timer is involved.

Lines to look for:

- `hub_gc_watch installed` at the start.
- `hub_gc_set_aside ... rss_mb= let_go_or_start=` each time. The last field is when the last let-go ran,
  or when Hub started, so any later line proves that it ran.
- `hub_gc_let_go sec= frozen= freed= ordinary= rss_mb_before= rss_mb= rising_nights=` once a night. `freed` is
  what the set-aside had stranded; `ordinary` is garbage that was not set aside, collected just before. `frozen` is counted only here: counting it holds every thread for
  about a seventh of a full collection, which on Hub is 1 to 3 s.

Memory has failed when `rss_mb` after a let-go is over 16,000 (it was about 13,000 before this), or when
`rising_nights` reaches 3 (each night 100 MB or more above the one before; then the line is a warning).

Measure it: `python3 scripts/check_hub_freezes.py` (10 minutes, read-only, issue #5131). Run it on athena
itself, not in a container: it needs `journalctl` and Hub's port. The journal is cut by size and held about
18 hours on 2026-12-31, so read the nightly line between 11:35 UTC and about 05:00 UTC the next day. Nothing
schedules it. It fails on a slow answer, a let-go that did not run, or failed memory. A slow answer that
the let-go explains is counted as planned.

A concept graph reload takes minutes. Never call `store.snapshot()` in an `async def` route:
`scripts/check_async_routes_not_blocking.py` refuses it. That rule is narrow on purpose: only
`snapshot()`, only the names Hub uses for the two stores, only `services/orion-hub/scripts`. It says
nothing about other slow store calls. The region reads (`query_concept_region`) never reload the graph.

At most four summaries wait for a reload (then `graph_reloading`), and at most four of `/structure`,
`/neighborhood` and `/path` together run at a time (then `graph_busy`).

### Office visits get attention and one curious message (`scripts/office_reach_out.py`)

**What it does.** When Juniper (probably) spends a minute or more in the office, Orion asks her in Hub
chat what she is up to. Orion writes the message through the real unified turn. Under it, the camera's
own notes are delivered as recorded: the times, what it saw, and who it probably was ("probably you.
That is a guess"). One message per visit, every visit (Juniper, 2026-11-05). Office camera design
step C (`docs/superpowers/specs/2026-11-05-office-camera-attention-and-reach-out-design.md`).

- **Source.** `vision_office_session` (orion-sql-writer, step B). A visit qualifies when its timeline has
  `HUB_OFFICE_REACH_OUT_MIN_ENTRIES` (4) entries over `HUB_OFFICE_REACH_OUT_MIN_MINUTES` (1). The length runs to the last presence row or caption,
  not to the clock. A visit that qualified once stays pending until it is told or 12 h old, also after a
  Hub restart (its decision row), even if it is later measured shorter (issue #5302).
  A hold that runs out writes one last decision row, reason `held_expired` (not when the visit turned out not to be Juniper's).
- **Gates.** No cooldown (`skip_rate_gates`). The one daily cap (since 2026-11-10), turn-in-flight, recent-chat, quiet hours and
  arousal strained hold it; it retries next tick. Orion answering PASS, or a message with no question,
  is retried up to `HUB_OFFICE_REACH_OUT_MAX_ATTEMPTS` (3) times, then dropped.
- **Once only.** `vision_office_session.reached_out_at` is claimed just before delivery and released if
  delivery is refused (migration `manual_migration_vision_office_session_reach_out_v1.sql`; without it
  nothing is sent).
- **Attention.** The same visit posts one event want (family `perception.office`, event_ref
  `office_session:<id>`). Salience = how new the visit's activities are against the visits of the last
  30 days, as a percentile of those visits. Under 20 past visits nothing is posted. Shadow: Prime reads
  funded ones as concerns. The message does not wait for funding.
- **Evidence.** Each decision row (`endogenous_outreach_decisions`, `source='office_reach_out'`) carries
  `office_session_id`, `timeline_times`, `timeline_event_ids`, `who_basis`.
- **Env.** `HUB_OFFICE_REACH_OUT_ENABLED` (on), `HUB_OFFICE_EVENT_WANTS_ENABLED` (on), `_TICK_SEC` (60),
  `_LOOKBACK_HOURS` (12), `_MIN_ENTRIES`, `_MIN_MINUTES`, `_MAX_ATTEMPTS`.
- **Checks.** `tests/test_office_reach_out.py`, `tests/test_office_reach_out_pg.py` (real Postgres);
  dry run (read-only, live): `evals/run_office_reach_out_dry_run.py --dsn <dsn>`.
- **Logs.** `office_reach_out_result session=<id> reason=<sent|...>`, `office_reach_out_blocked`,
  `office_event_want`, `office_event_want_skipped reason=no_history`.

### One attention budget (`orion/physiology/attention_pacing.py`, 2026-11-10)

**What it does.** Every door that messages Juniper spends from one daily budget. The tick, curiosity
Door-A, readings and office visits all count on the one daily cap (6, `JUNIPER_DAILY_CAP`, read by this
Hub gate and by the body's `attention:juniper` line). Not counted: the strain report and forced sends.

- **The price grows with the day's pace.** `attention:juniper`'s price is the online-knapsack threshold
  (Zhou, Chakrabarty and Lukose 2008): psi(z) = (L/e)(Ue/L)^z with z = messages sent today over what
  Juniper's waking day (the quiet hours' complement) has budgeted by now, paced to the cap less one.
  The first message of the day costs 0.11; a day running ahead costs up to 0.65 (the most a message
  can be worth). A typical message (~0.38) waits when the day is ahead.
- **Holds.** A held message re-bids when the day's allowance lets it through (the market computes the
  time), at most until the waking day ends. Office visits hold at most 5 min, then go anyway.
- **Flag.** `ORION_PHYSIOLOGY_ATTENTION_PACING` on orion-durable-runs: `on` (shipped) or `shadow` (the
  old dual-ascent price; the pacing price rides in the reading's `detail`).
- **Checks.** `orion/physiology/tests/test_attention_pacing.py`; replay (read-only, live DB):
  `evals/run_outreach_attention_budget_replay.py`.

### Door policy: what reaches Juniper (`scripts/outreach_door_policy.py`, 2026-11-10)

**What it does.** Juniper got about 17 messages a day and most read as plumbing. One deterministic
rule now decides, for every door, whether a composed message may reach her. Nothing reads the
message text with a word list.

- **Self findings: retired.** The self-monitor's "a faculty broke / recovered" messages
  (`self_finding_outreach.py`) are gone, code and env keys included. The self-monitor record, its
  Hub page and the cue Orion reads are unchanged. The old Redis cursor
  `orion:hub:self_finding_outreach:state` is no longer read or written.
- **Curiosity.** A run's `line` decides. `self_inquiry` results reach her. Any other line
  (`investigate`, ...) reaches her only when she asked for that run: the run took a curiosity focus
  with `origin='juniper'` and her chat turn on it (`chat_correlation_id`). Otherwise the decision
  row says `not_for_juniper` (`result_json.door_policy`), before any compose turn. The run's
  journal, graph writes and run story are unchanged.
- **Background tick.** No longer reads non-self worldview priors or substrate curiosity candidates
  (both are the investigate line's material). Its recent turns leave out Orion's own unsolicited
  messages. It speaks from the daydream, the tension trigger, the personality cue and the real
  conversation. A daydream a sent tick already used is not used again (`grounding.daydream_id`,
  7-day ledger).
- **No repeats.** A curiosity run's message carries `finding_key=curiosity_run:<run_id>`; a second
  send for the same key is recorded `already_told`. Readings keep their per-finding dedupe.
- **Why Juniper.** The tick, curiosity and reading prompts end by asking for one last line
  `Why Juniper: <reason>`. It is taken off the delivered text and stored as
  `result_json.why_juniper`. Missing or empty: not sent, `reason=no_why_juniper`. Office visits,
  Juniper-triggered sends and the strain report do not ask for it.
- **Readings.** The prompt (`orion/world_pulse_read/finding_prompt.py`) asks what Orion read and
  why it caught their interest, and states each change as the idea and the line behind it, not
  as links, graphs or quote checks. The provenance chain is unchanged.
- **Checks.** `tests/test_outreach_door_policy.py`; replay (read-only, live DB):
  `evals/run_outreach_door_policy_replay.py`; readings old vs new:
  `evals/run_reading_message_rewrite_eval.py`.

### Introspect responder: `curiosity`

**What it does.** Lets Orion read back their own curiosity runs -- what they
set out to look at, how each run ended, and what they wrote -- instead of
reconstructing them. It answers the orion-introspect `curiosity` tool from the
same run join the Curiosity tab shows (`scripts/curiosity_run_store.py` +
`orion/curiosity/run_story.py`), so the tool and the tab cannot disagree. For
the whole tool family see the
[harness-governor overview](../orion-harness-governor/README.md#orion-introspect-orion-reading-back-their-own-records).

- **What Orion can ask.**
  - Recent runs (default), newest first, over the last 90 days or since
    `since`; optional `line=investigate|self_inquiry|self_sense_eval`,
    `limit` ≤ 5. Runs still running are left out.
  - One run by `run_id`, with its write-up up to 9,000 characters *as
    serialized JSON* (so quotes and newlines cannot push it past the 12k MCP
    budget).
  - Runs by meaning (`query=`), optional `line` and `since`.
  - Open self-questions (`kind=self_question`), newest first, optional `since`.
- **Items and labels.**
  - A run with a write-up (`journal_entries.source_ref = 'curiosity:<run_id>'`,
    the newest one) is `curiosity_run`, `unsettled`: what Orion concluded
    then. A list shows its `## Answer` section, else its opening, 900 chars
    and at most 1,000 characters once serialized as JSON; free-text fields in
    `extra` (error, prior claim, unknown_reason, reach-out decision) are held
    to 160 serialized characters, so five worst-case items stay under the
    12k MCP budget (11,338 measured through the real MCP server).
    Live 2026-10-09 only 1 of 371 write-ups has an `## Answer` heading, so
    lists mostly show the opening.
  - A run without one -- failed, cancelled, wrote nothing -- is a short
    `record` sentence (line, status, error or outcome), so failures stay in
    Orion's view of their history.
  - `extra`: `line`, `status`, `error`, `hops`, `findings`, `revisions`,
    `prior_touched` (claim, from, to), `outcome_kind`, `reach_out` decision,
    `has_write_up`, and from `curiosity_run_outcomes` when a row exists
    `turn_ok`, `n_tested`, `n_moved`, `n_formed`, `unknown_reason`.
    `graph_read: false` means the worldview graph was not read, so hop,
    finding and revision counts are not zeros, they are unknown.
  - A self-question is `self_question`, `record`, with `family`, `ask_count`,
    `last_asked_at`, `pinned`.
- **Transport and trust.**
  - Requests arrive on `orion:introspect:curiosity:request`
    (`introspect.tool.request.v1`, `IntrospectRequestV1`), answered by
    `scripts/curiosity_introspect_listener.py` on the Hub's bus.
  - The reply goes to exactly `orion:introspect:result:<correlation_id>`
    (`introspect.tool.result.v1`, `IntrospectResultV1`). Anything else is
    ignored.
  - Every Postgres connection, including the run join's own reads, is a
    READ ONLY transaction (`ReadOnlyPool`).
- **Empty vs unknown.**
  - No match: `ok=true, items=[]`. A search is only empty once the index is
    known to hold every write-up (the dreams `index_complete_as_of` rule: a
    pass whose stored hashes matched everything, minus a 10-minute margin);
    until then an empty search is `curiosity_search_unavailable`.
  - A run id Postgres does not know is only "not found" when the graph was
    read too (runs from before 2026-09-14 exist only there); otherwise, or
    when a found run has no clock at all, or every search hit that passed
    the filters could not be read back, the answer is unknown. A run whose
    only clock is its write-up (46 of 371 live, 08-26..09-14) is dated by the
    write-up and carries `clock_from: "write_up"`.
  - A request that fails validation returns `invalid curiosity request: …`.
  - Postgres down, no pool, or a run-store read without Postgres returns
    `curiosity_unavailable; answer unknown`.
  - An embedder or Chroma failure, an unbuilt index, or search not configured
    returns `curiosity_search_unavailable; answer unknown`.
  - Log line per answer: `introspect op=curiosity corr=<id> mode=<mode>
    items=<n> total=<n>`.
- **Search by meaning.**
  - Every `HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC` a hash-aware loop embeds
    each run's newest write-up (Answer section or opening, 1,800 chars) via
    vector-host `/embedding` and upserts it through orion-vector-writer into
    Chroma `HUB_CURIOSITY_SEARCH_COLLECTION` (`orion_curiosity`), doc id =
    run id. `HUB_CURIOSITY_SEARCH_INDEX_BATCH` docs per pass: 371 write-ups
    on 2026-10-09 is about 37 passes (about 3 hours at the defaults) before an
    empty search can answer "none".
  - Each indexed doc carries its run's `line`, taken from the Postgres half
    of the run join's own rule (`run_story._line_for`; live 2026-10-09 it
    agreed with the tab on 353 of 353 comparable runs), so `line` and `since`
    filter inside Chroma before the 10-candidate cut. A query embeds only the
    question, keeps up to 10 hits at or above
    `HUB_CURIOSITY_SEARCH_MIN_SIMILARITY`, re-reads each through the run join
    (`similarity` in `extra`), and re-checks `line`/`since` on the story.
  - Floor 0.65, calibrated 2026-10-09 on 371 live write-ups: related
    questions' best hits 0.745-0.874, unrelated 0.515-0.626. Recalibrate with
    `python services/orion-hub/evals/run_curiosity_search_calibration.py`
    (needs `POSTGRES_URI`; read-only, no Chroma write).

### Introspect responder: `orion_day`

**What it does.** Lets Orion reread an Orion's Day letter they wrote, next to
the records that letter was written from, instead of improvising from memory
when Juniper asks about one. It answers the orion-introspect `orion_day` tool
from the stored `orion_day_letter` row (`orion/orion_day/store.py`), numbered
with the same splitters the email uses (`orion/orion_day/letter_parts.py`), so
"2026-10-09 ¶3" in the email and in the tool always name the same words.
Design: [`2026-10-11-orion-day-letter-reread-design.md`](../../docs/superpowers/specs/2026-10-11-orion-day-letter-reread-design.md).

- **What Orion can ask.** `letter_date` (omitted = most recent letter) and:
  - `part=list` (default; `limit` does not apply): three items -- the note's paragraphs by number
    with their first 120 characters, the carry items by number with their
    first line (plus citation and unresolved-citation counts), and how many
    records each day section holds (counts only).
  - `part=note` / `part=carry_forward` with `index=<N>`: that part's exact
    words (up to 6,000 serialized characters). Without `index`, the first
    `limit` (≤ 5) parts, sharing a smaller budget.
  - `part=section`, `section=curiosity|self_sense|readings|dreams|
    code_changes|conversations|world_news|reveries`: that section's records
    from the letter's `material`, first `limit`, `total_available` = all.
  - `query=<plain words>`: note paragraphs and carry items by meaning, across
    letters; `letter_date` and `part=note|carry_forward` narrow it.
- **Items and labels.**
  - A note paragraph or carry item is `orion_day_letter_part`, `unsettled`
    (what Orion wrote then), id = its ref (`2026-10-09 ¶3`,
    `2026-10-09 carry 5`), `occurred_at` = when the letter was written.
  - A note paragraph's `extra.claim_check` lists each concrete token
    (numbers, timestamps, PR numbers, prior ids, code spans, long quotes) with
    `found_in` = the refs of that day's records holding it verbatim (first 5;
    `found_in_more` counts the rest), plus `claims_found` /
    `claims_not_found`. String evidence only: not found means "not in that
    day's records verbatim", not "false".
  - A carry item's `extra.citations` resolves each `[ref]` it cites against
    that day's material: `{ref, resolved, excerpt}` (title + opening of the
    record, 300 chars for one part, 120 in a list); `citations_unresolved`
    names up to 10 refs that day does not hold, `citations_unresolved_count`
    counts them all.
  - A section record is `orion_day_record`, id = its material ref
    (`curiosity:<run_id>`, `dream:<id>`, …), dated by its own clock. Failed
    runs and the world-pulse digest are `record`; everything Orion wrote or
    concluded is `unsettled`.
- **Transport and trust.** Requests arrive on
  `orion:introspect:orion_day:request` (`IntrospectRequestV1`), answered by
  `scripts/orion_day_introspect_listener.py`; the reply goes to exactly
  `orion:introspect:result:<correlation_id>`, anything else is ignored. Every
  Postgres read is a READ ONLY transaction (`ReadOnlyPool`). Nothing is
  written, and no privacy gate applies (`memory_allowed` is ignored by
  decision, 2026-10-11).
- **Empty vs unknown.**
  - A letter that exists with an empty section: `ok=true, items=[]`.
  - An unknown `letter_date`, no letter at all, or a paragraph/item number the
    letter does not have: `ok=false` with an error that says `unknown …
    (not found)` and, for a part, how many the letter has. Never `items=[]`.
  - Postgres down or no pool: `orion_day_unavailable; answer unknown`.
    Embedder/Chroma failure, an unbuilt index, or a search that found nothing
    before the index is known complete: `orion_day_search_unavailable; answer
    unknown`. Search hits that all fail to re-read are unknown too.
  - Log line per answer: `orion_day_introspect_answered corr=<id> part=<part>
    mode=<mode> items=<n> total=<n> refs=<ids>`; a missing letter or part logs
    `orion_day_introspect_not_found`.
- **Search by meaning.** Every `HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC` a
  hash-aware loop embeds each numbered note paragraph and carry item (1,800
  chars) and upserts it into Chroma `orion_day_letter_parts` (doc id = the
  ref) through orion-vector-writer, `HUB_CURIOSITY_SEARCH_INDEX_BATCH` docs
  per pass. It reuses the curiosity search's Chroma URL, embedder and floor
  (`HUB_CURIOSITY_SEARCH_*`); only the collection is its own, so there is no
  separate env key. Blanking `HUB_CURIOSITY_SEARCH_COLLECTION` turns off only
  curiosity search; blank the Chroma or embedder URL to turn off both. Each hit is re-read from `orion_day_letter`. The 0.65
  floor was calibrated on curiosity write-ups, not on letter paragraphs.


### Introspect responder: `node_history`

**What it does.** Lets Orion look at how one of their substrate nodes'
prediction error moved over time, instead of assuming a node "holds only a
current value" (what the 2026-10-09 letter said about the synaptic bus node;
the series was in Postgres, just not readable by any tool). It answers the
orion-introspect `node_history` tool from
`substrate_node_prediction_error_history` (written by orion-substrate-runtime,
kept 168 h), through `orion/introspect/node_history.py`.

- **What Orion can ask.** `node_id=<exact id>` with `hours` (default 24, at
  most 168) and optionally `until=<ISO timestamp with timezone>` to end the
  window in the past; the whole window must start within the last 168 h
  (older rows are pruned, so an older window would read as quiet when it is
  only gone, and is refused). No `node_id`: which nodes have readings in the
  window, with counts.
- **What comes back.** One `node_prediction_error_history` item (`record`):
  count, min, median, max, first and last reading with timestamps, a series
  of at most 48 equal time buckets (`bucket_start, n, mean, min, max`; a
  bucket with no reading is left out and counted in `empty_buckets`, because
  a node writes a row only when it is refreshed), the 5 largest changes
  between consecutive readings inside the window (ties go to the most
  recent), and `earliest_stored_at` (nothing older exists; the text says so
  when the window starts before it). Everything is
  aggregated in Postgres with parameterized queries on the
  `(node_id, observed_at)` primary key, so a 7-day window stays a few KB.
- **Transport and trust.** Requests arrive on
  `orion:introspect:node_history:request` (`IntrospectRequestV1`), answered by
  `scripts/node_history_introspect_listener.py`; the reply goes to exactly
  `orion:introspect:result:<correlation_id>`, anything else is ignored. Reads
  run in a READ ONLY transaction (`ReadOnlyPool`). Nothing is written.
- **Empty vs unknown.** A node with readings, none in the window:
  `ok=true, items=[]`. A `node_id` with no stored reading at all (a typo):
  `ok=false`, `unknown node_id … (not found)`, pointing at the no-`node_id`
  listing. An `until` more than 5 minutes in the future is refused.
  Postgres down or no pool: `node_history_unavailable; answer unknown`. Log
  line per answer: `node_history_introspect_answered corr=<id> node=<id>
  hours=<h> items=<n> readings=<n>`.

### Introspect responder: `power_attribution`

**What it does.** Answers "where is my power (and so the cabinet's heat) going,
and since when?" with numbers instead of a guess. Curiosity runs kept landing
on "my cabinet runs hot and I don't know why"; this is the method that found
the 2026-10-14 circe step by hand (~790 W -> ~1100 W, with a crash loop worth
~144 W inside it), made deterministic. Orion calls it from a unified chat turn
or a curiosity run through the orion-introspect `power_attribution` tool: one
implementation, two callers.

- **What Orion can ask.** `node` (`circe`, `athena`, `hecate`, or `cooling` =
  the cabinet AC plug; omitted = every machine with wall watts), `days` (2-30,
  default 14), optional `until=<ISO timestamp with timezone>`. The window must
  start within the last 30 days (raw per-node watts are pruned after that).
- **What it computes** (`orion/physiology/heat_archaeology.py`, pure, no numpy):
  steps in hourly wall watts (binary segmentation, >= 60 W, >= 24 h each side),
  each split into GPU/CPU/rest watts; a least-squares fit of hourly wall watts
  on GPU-pool busy-hours per holder (`http:anthropic` and `http:anthropic/fcc` =
  harness, `http:openai` and `http:openai/ai-town` = ai-town, cortex-exec,
  vision-council, ...) plus a CPU-load regime indicator
  (Otsu split of `load_15m`, kept only when the load is clearly two-moded);
  each step's watts split across the terms that changed with it (`unexplained`
  = the rest); CPU-load and CPU-watt shifts on their own, and the same split
  across each CPU-load shift (a crisp clock when hourly wander keeps the wall
  step under its bar: the 30-day window finds 10-14 this way). Step and term
  significance use autocorrelation-corrected standard errors (Bartlett AR(1));
  measured false-step rate on flat wandering series 1.5-2.5% at live-like
  autocorrelation; durable-run holds as
  reservations (never fitted: their compute is the child leases).
- **Sources** (`orion/introspect/power_attribution.py`, three parameterized
  SELECTs): `orion_energy_hourly`, `orion_biometrics_cluster`,
  `gpu_pool_events` + `durable_run_workflow`. A 30-day read takes ~4 s live.
- **What comes back.** One `power_attribution` item per machine (`unsettled`;
  text = the plain-English answer, extra = steps, fit with R2 and per-term
  watts/SE, attributions, shifts, reservations, evidence refs, `verified=false`)
  and one `power_attribution_queries` item (`record`) with the exact SQL. The
  result is kept under the 12k MCP budget by shedding the daily trend, evidence
  refs, then structure, in that order, naming each drop in `extra.omitted`.
- **Honesty.** Correlational. An always-on marker is confounded with anything
  else that started the same hour. The text says UNVERIFIED until an
  intervention (stop the suspect, watch the watts) confirms it. A CPU-load
  shift points at host processes and container restart counts, which GPU
  leases cannot see.
- **Transport and trust.** `orion:introspect:power_attribution:request`
  (`IntrospectRequestV1`), answered by
  `scripts/power_attribution_introspect_listener.py`; the reply goes to exactly
  `orion:introspect:result:<correlation_id>`. Reads run in a READ ONLY
  transaction (`ReadOnlyPool`). Nothing is written, no container is touched.
- **Empty vs unknown.** No machine with a wall-power reading in the window:
  `ok=true, items=[]`. Postgres down or no pool:
  `power_attribution_unavailable; answer unknown`. Log line per answer:
  `power_attribution_introspect_answered corr=<id> node=<n> days=<d> items=<n> steps=<n>`.
- **Live eval.** `POSTGRES_URI=... python services/orion-hub/evals/run_power_attribution_live_eval.py`
  reruns the analysis on live Postgres, checks it against the raw rows, and
  checks the 2026-10-14 circe step comes back.

### Introspect responder: `daydream_pictures`

**What it does.** Orion's now line can name a painting from days ago. This lets
Orion find it, look at the picture itself, and put it under the reply for
Juniper (issue #5432). It answers the orion-introspect `daydream_pictures` tool
on `orion:introspect:daydream_pictures:request`
(`scripts/daydream_pictures_introspect_listener.py`).

- **Find.** `query=` matches the caption's words (Postgres text search, a rare
  word counts for more than a common one; not a search by meaning). No query
  lists the newest. `kind=`, `since=` and `limit=` (up to 5) narrow it. Any caller may
  list. The SQL is in `orion/introspect/daydream_pictures.py`, in a READ ONLY
  transaction. Each picture has a kind:
  - `daydream`: `reverie_visual_chain`. Only the hash, date and caption are read,
    none of the private seed text beside them.
  - `dream`: painted inside a dream, from `dreams.fragments`. Listed when the
    dream has ended, with `extra.dream_id` for the `dreams` tool. A dream that
    never finished saved no fragments, so its pictures are not found (8 of 357
    files on 2026-12-24).
  - `asked`: Orion asked for it with `dig paint`, from `orion_paint_notice`, with
    the words they asked with. Those words are searched too.
  - `file`: an image from Orion's own folder that they put on an earlier reply
    (see "Show a file"), from `chat_history_log.client_meta`. Its text is the file's
    name.
- **Look.** `picture=<id or its first 12+ characters>` checks the file's hash,
  copies it into the running turn's folder in Orion's sandbox and returns the
  path. Orion opens it with the Read tool, as with an attached picture. Only a
  turn that is running in this Hub can open one: `orion/hub/turn_pictures.py`
  holds the running turns in memory, by correlation id. At most 4 per turn. The
  folder is removed when the turn ends, or kept if Hub stopped waiting for it. The
  next completed turn with a picture removes kept folders older than 24 hours.
- **Show a file.** `path=<file>` with `show_juniper=true` puts an image from Orion's
  own folder (`/mnt/orion-fcc`) on the reply: a drawing made with code, a crop, a
  saved `dig look`. Links are followed first, and a file outside the folder is
  refused. The bytes decide whether it is an image. Hub copies it into the chat
  attachment store and keeps it there, so a camera frame shown this way outlives
  the look folder's own sweep. A copy of a painting is shown as that painting. A
  picture that came with a message (`attachments/`) is refused, so Juniper's
  upload is never recorded as Orion's.
- **Deploy order.** orion-durable-runs, then Hub, then the governor. An older
  durable-runs leaves the new kinds out of the chat turn's `shown_to_juniper`.
  Then reload any open Hub tab: a page loaded before the deploy draws the new
  kinds as broken thumbnails.
- **Show.** `show_juniper=true` puts the picture on the reply's final frame and
  in `client_meta.attachments` on the saved rows, as
  `{"origin", "sha256", "caption"}`. The origin is the kind above. The
  page draws it with `static/js/orion-picture.js`, which holds one address per
  origin. It works only on a saved chat turn with
  Juniper: not in a curiosity run, a no-write turn, or a relayed room message.
  Only from a page listed in `_SURFACES_THAT_DRAW_PICTURES`
  (`orion/hub/turn_orchestrator.py`), today Hub's main chat page. So not on the
  game page, whose chat box draws only text, not in the car, which speaks the
  reply, and not for a script that posts to `/api/chat` without naming a page.
- **Time limit.** Hub answers within 12 s of the tool's question, before the
  tool's own 15 s limit. A picture that was not ready by then is refused in words
  and never appears under the reply later. A database that stops answering does not
  hold up the next question. Log line: `daydream_pictures_too_slow`.
- **What it says when it cannot.** `not found`, `not opened` or `not searched`
  with the reason. A database failure is
  `daydream_pictures_unavailable; answer unknown`. Never an empty list.
- **Log lines.** `daydream_pictures_introspect_answered corr=<id> turn=<turn id>
  mode=<open|file|search|recent> items=<n> shown=<bool>` and
  `daydream_pictures_refused ... reason=<words>`.
- **Not covered.** After a page reload the chat window does not draw old
  replies, so it does not redraw their pictures. The saved row keeps the hash.
- **Durable chat turns.** A picture shown in one attempt is on the message's saved reply, whichever attempt wrote it
  (`shown_pictures_of` in `orion/hub/chat_turn_idempotency.py`).

### Introspect responder: `withdraw_self_answer`

**What it does.** Orion takes back an answer they gave to who they are (`scripts/self_answer_withdrawal_listener.py`; spec
`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, Rev 11). Only Orion's own tool call does this.

- **What Orion sends.** `entry_id` (a `self:definition` row of `self_concept_history`) and `reason`, in their own words.
  Extra fields are rejected (`WithdrawSelfAnswerArguments`).
- **The write.** One UPDATE of that row: `withdrawn_at` and `withdrawn_reason`. The words are never changed. A row already
  taken back is left as it is, and the reply says when that was. Any other concept is refused. An older answer may be
  taken back too. `was_in_use` says whether it was the one chat shows; if so, chat may show it for up to five more minutes
  (each service keeps its last read that long, `orion/self_state/reader.py`).
- **Who honours it.** Every reader of the current answer skips the row: chat, the harness, reveries, the Orion's Day
  letter, the origin page (which names it as taken back), the self panel, the self-sense check, the next sitting and the
  trial check. `orion/self_state/tests/test_withdrawn_rule.py` fails for a new reader that does not.
- **Transport.** `orion:introspect:withdraw_self_answer:request` (`introspect.tool.request.v1`); replies only to exactly
  `orion:introspect:result:<correlation_id>`. A database that cannot be reached gives
  `withdraw_self_answer_unavailable; answer unknown`. Needs `manual_migration_self_now_story_v1.sql`. Log line:
  `self_answer_withdrawal corr=<id> entry=<id> ok=<bool> trace=<id>`.

### Introspect responder: `record_correction`

**What it does.** When a conversation with Juniper, or Orion's own check on a
chat or curiosity turn, establishes that something Orion wrote in an Orion's Day letter was wrong, Orion records the correction with the
orion-introspect `record_correction` tool, and this responder saves it. It is
the only write in the letter-reread design, and it changes no belief: Orion's
priors live in their own graph (`orion_worldview`) and move only through
Orion's own writes inside a curiosity run. Design:
[`2026-10-11-orion-day-letter-reread-design.md`](../../docs/superpowers/specs/2026-10-11-orion-day-letter-reread-design.md),
section 4.

- **What Orion sends.** `ref` (`2026-10-09 ¶3` or `2026-10-09 carry 5`, as the
  email and `orion_day` print it), `claim` (the words being corrected),
  `correction` (what is actually true), `evidence` (1-10 items: record refs from
  the claim check, or "Juniper said so"), `prior_ids` (0-10 exact `:Prior`
  ids the claim rested on). Extra fields are rejected
  (`RecordCorrectionArguments`, `extra=forbid`).
- **Checks before any write** (each failure is `ok=false` and nothing is
  written; the tool reports it as "not recorded"):
  - the letter exists and has that numbered paragraph or carry item (same
    splitters as the email, `orion/orion_day/letter_parts.py`);
  - every prior id exists in `orion_worldview`, read with `GRAPH.RO_QUERY`
    through the curiosity `WorldviewReader` (`read_named_priors`); an
    unreadable graph refuses rather than skipping the check.
- **The write.** One `orion_day_correction` row
  (`services/orion-sql-db/manual_migration_orion_day_correction_v1.sql`).
  `correction_id` is a uuid5 of (ref, claim, correction, chat correlation id),
  so a retried call returns the same id with `already_recorded=true` instead of
  a second row. The same words recorded alone in two runs are one row too, and it names
  the first run. If Juniper agrees later to one recorded alone (same words), that row becomes
  the agreed one and counts as new: the next letter reports it and one run is offered it again. Other words make a second row. `chat_correlation_id` is the chat turn's correlation id
  (`binding.parent_trace_id`) when Juniper agreed in it: Orion sent
  `agreed_with_juniper=true` and the running turn is a chat message she wrote
  (`orion/hub/turn_pictures.py`). Otherwise it is NULL: Orion recorded it alone.
  Such a row also gets an evidence item naming the turn or run, with
  `recorded_alone: true`. Every reader says Juniper did not agree to it. Each evidence item is stored with
  `in_letter_records` = whether it names a record of that letter's day.
- **Reply.** One `orion_day_correction` item, `record`, id = the
  `correction_id`; `extra` carries the ref, `claim_quoted` (whether the claim's
  words appear in that part), the stored evidence, the prior ids and what
  happens next. Log line:
  `orion_day_correction_recorded corr=<id> correction_id=<id> ref=<ref> priors=<n> already_recorded=<bool>`;
  a refusal logs `orion_day_correction_refused`.
- **Transport.** `orion:introspect:record_correction:request`
  (`IntrospectRequestV1`), answered by
  `scripts/orion_day_correction_listener.py`; replies only to exactly
  `orion:introspect:result:<correlation_id>`.
- **Errors.** A failed check is "not recorded (<why>)". A database failure is
  `record_correction_unavailable; answer unknown` (a connection lost after the
  insert lands here too; calling again with the same words is safe). A graph
  over 2,000 priors refuses prior ids with its own message (the read is
  bounded), not as "unreadable".
- **Where it goes next.**
  - The regular curiosity investigate line, on a readable graph, claims up to
    5 unoffered corrections, oldest first, once each (`TAKE ... FOR UPDATE SKIP
    LOCKED`; released if the run is cancelled before Orion saw the prompt) and
    shows them as "CORRECTIONS TO YOUR LETTERS" with each named
    prior's current confidence and times_tested. Kill switch:
    `HUB_CURIOSITY_ORION_DAY_CORRECTIONS_ENABLED` (default `true`).
  - When that run's turn ends, Hub stamps `priors_retested` (named priors the
    run stamped with its `last_run_id` and whose `times_tested` went up or that
    it moved), `priors_moved` (confidence changed or closed; NULL = unknown, no
    turn-start snapshot) and `outcome_stamped_at`. A turn cancelled after it
    started keeps its claim (Orion may have seen it); only a run cancelled
    before its turn gives the corrections back. Corrections claimed by a run
    whose registration was never confirmed stay offered and unstamped
    (`offered_at` set, `outcome_stamped_at` NULL), which is visible on the row
    but not yet reaped. A named prior the run never touched is
    absent from `priors_retested`. Log line:
    `curiosity_correction_outcome run=<id> correction_id=<id> named=<n> retested=<ids> moved=<ids|unknown>`.
  - The next Orion's Day letter gathers the day's corrections into its
    material (`corrections`), cites them as `[correction:<id>]` in the
    writer's digest, and the email shows a "Corrections to these letters"
    section.

### Introspect responder: `queue_curiosity_focus`

**What it does.** In a conversation, Juniper can tell Orion "it's your choice
what to focus on; queue it up in your curiosity run", or ask Orion to look into
something next. Orion calls the orion-introspect `queue_curiosity_focus` tool,
and this responder saves ONE pending question in `curiosity_focus_request`
(`orion/curiosity/focus.py`). The next regular investigate run that passes all
its normal gates is shown it first and decides itself whether to explore it.
Design:
[`2026-10-16-orion-queue-curiosity-focus-design.md`](../../docs/superpowers/specs/2026-10-16-orion-queue-curiosity-focus-design.md).

- **Channel.** `orion:introspect:queue_curiosity_focus:request`; reply on
  `orion:introspect:result:<correlation_id>` only.
- **What Orion sends.** `question` and `why` (each 1-500 characters) and
  `origin`: `self` (Orion's own choice, default) or `juniper` (Juniper named it).
- **One slot.** A new focus replaces the pending one, and the reply names the
  one it replaced. A pending focus with origin `juniper` cannot be replaced by
  an origin `self` call: the reply is "not queued: Juniper asked for this focus;
  it stays until a run takes it or it expires". A `juniper` call may replace
  anything. A retried identical call (same words, same chat turn) returns the
  same `focus_id` and writes nothing new.
- **Refusals (nothing written).** Not a chat turn; the queue switched off
  (`HUB_CURIOSITY_FOCUS_ENABLED=false`); the Juniper rule above. A database
  failure is `queue_curiosity_focus_unavailable; answer unknown`.
- **What the reply says.** `focus_id`, `status`, `replaced`, `expires_at`, and
  `next_run.words`: when the next run can start, from the Curiosity tab's own
  schedule read (cooldown stamp, daily counter). It never says "running now".
- **Expiry.** 48 hours (`orion.curiosity.focus.FOCUS_TTL`). Measured
  2026-10-16 over the 30 days before: 206 regular investigate runs, the line
  runs ~7 times right after local midnight (daily cap 7, 30 min cooldown), the
  longest gap between runs was 21.1 h and no day was skipped. 48 h covers that
  plus one whole missed day.
- **Where it goes next.** The investigate kickoff, on a writable graph only,
  takes the pending focus (`status='taken'`, `offered_run_id`) after every
  gate, shows it first ("THE FOCUS YOU QUEUED FOR THIS RUN"), and uses it as the
  recall query. The run is asked to write `focus_disposition` on its
  `:TurnOutcome`: `"explored"` or `"set_aside: <why>"`. At turn end Hub reads it
  back (read-only) and stamps `ran` + the disposition; no disposition is
  `NULL` = unknown, never explored. An empty or failed turn is `failed` and is
  never re-queued. Only a run cancelled before its turn began gives the focus
  back (`pending`, or `replaced` if Orion queued a newer one meanwhile).
  A focus still `taken` 48 h after it was taken with no recorded end (Hub died
  mid-turn, admission never confirmed) is marked `failed` with `turn_ok` NULL
  ("end never recorded"); a late turn end can still stamp it `ran`.
- **Trust note.** `origin` is Orion's own label; the code does not check that
  Juniper really named the topic. The chat correlation id is stored, and
  Juniper can always Clear it or queue her own.
- **Reading it back.** `curiosity` with `kind=focus` lists recent focuses with
  a one-line story: queued -> taken by run X -> disposition, or expired /
  replaced / cleared / refused_by_organ / failed. Run items that took a focus carry `extra.focus`.
- **Refused by the organ.** Curiosity's own planner (the curiosity replica) may
  refuse a focus *Prime* queued, before a run takes it, with a one-sentence
  reason (`refuse_focus` in `orion/curiosity/focus.py`). The row leaves the slot
  and reads `refused_by_organ`; no run is shown it. It is stored as `cleared`
  plus `refused_by` / `refused_reason` / `refused_act_id` (the status CHECK
  cannot gain a value additively). A focus Juniper asked for, or one Orion chose
  in a conversation, can never be refused: the code, the UPDATE's own guard and
  a table CHECK each refuse it. Needs
  `services/orion-sql-db/manual_migration_curiosity_focus_request_refused_v1.sql`.
- **Hub tab.** The Curiosity tab shows the pending focus under Today's budget
  with a Clear button (`DELETE /curiosity/api/focus/{focus_id}`, pending only),
  and a run chip that took a focus says so.
- **Cheap read (#3366).** `GET /curiosity/api/focus/pending` returns only the
  pending focus (`{"available", "focus", "enabled"}`, the same payload the
  schedule carries as `pending_focus`): one indexed row read, no dashboard.
  Prime's move check reads it with a 4 s timeout; `/curiosity/api/runs` took
  4-44 s live. `available: false` means unreadable, never "none pending".
- **Trace (one chat correlation id).** `curiosity_focus_queued focus_id=...
  chat_corr=...` -> `curiosity_focus_offered run=... focus_id=...` ->
  `curiosity_focus_outcome run=... turn_ok=... disposition=...`.
- **Needs** `services/orion-sql-db/manual_migration_curiosity_focus_request_v1.sql`
  (additive; auto-applied by the post-pull rebuild).

## Curiosity resource admission

`HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED=true` is the operator-template default.
It requires `HUB_CURIOSITY_KICKOFF_VIA_CORTEX=true` and includes an
exclusive requirement for the configured `HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE` in both
investigation and self-inquiry submissions. An uncertain receipt never triggers
an unleased direct fallback or a budget refund: inspect/retry the same run ID.
Set the flag false to preserve the prior non-admitted durable kickoff.

**Stale briefs.** A brief (the investigation prompt) is built when the run is
admitted and can wait hours for a GPU hold. Two guards:

- `HUB_CURIOSITY_MAX_QUEUED_INVESTIGATIONS` (default `1`, `0` = off): a
  scheduled tick does not admit a new investigation while this many earlier
  ones are still waiting (`curiosity_investigation_blocked reason=queue_backlog`).
  Counted read-only from orion-durable-runs' `durable_admission_runs` (no
  `run.admitted` event, not terminal, last 24 h). An unreadable count fails
  open with `curiosity_queue_backlog_unreadable`. Not counted (by design):
  self-inquiry briefs, and runs re-queued for a retry after a first admission;
  the drift block below covers both.
- At turn start Hub re-reads every prior the prompt shows and prepends a short
  block naming any whose confidence, test count or closed status moved since
  the brief was written (`curiosity_prior_drift_preamble run=... moved=N`).

**Lived answers from investigations.** The investigation kickoff lists up to
five open lived questions (unanswered first, then oldest answer first) with
their current `:LivedAnswer` and a prefilled MERGE keyed on
`(run_id, question_id)` whose `revises` is the newest answer in the graph.
Hub mirrors any answer the run wrote into `self_concept_history` on completion
(`curiosity_investigation_lived_answers`). Self-inquiry runs now take their
"previous answer" (and `revises`) from the graph's newest answer, not the
mirror table, which skips evidence-less drafts.

An admitted run waits in orion-durable-runs for one GPU pool hold (GPU pool stage 4). Hub
validates each turn's hold ref (`gpu_lease`) with the pool's `status` verb before spending a turn
on it, and every LLM call of the turn (FCC via `X-Orion-Gpu-Lease`, stance/reflection/repair via
`options.gpu_lease`) attaches to that hold. Duplicate turns coalesce by run ID plus hold
identity/generation. For Door-A, durable-runs keeps the hold past finish; Hub composes under it,
then posts `/runs/{id}/release-outreach-lease` to `HUB_CURIOSITY_DURABLE_RUNS_URL` (the durable-runs
base URL, default `http://127.0.0.1:8124`). The old durable lease token (`X-Orion-Resource-Lease`,
`HUB_CURIOSITY_LEASE_VALIDATION_URL`) was deleted in stage 4.6.
Full ownership and activation: `docs/architecture/durable-resource-admission.md`.

## Urgent curiosity runs

An urgent run is an investigation someone asked for right now, instead of one Orion
picked. Requests arrive on `orion:curiosity:urgent:request` (`CuriosityUrgentRequestV1`,
`orion/schemas/curiosity_urgent.py`); the Hub button and the hardware watcher both
publish there. `scripts/curiosity_urgent.py` validates each one (an invalid payload is
logged as `urgent_request_invalid`; when it still names a usable incident id it also gets a
`failed` notice, `refused: invalid_request`) and calls
`CuriosityInvestigation.start_urgent`, which:

- refuses with `urgent_disabled`, `curiosity_disabled`, `durable_admission_disabled`
  (an urgent run never runs at background priority), `redis_unavailable` or `incident_already_open`
  (Redis NX key `orion:curiosity:urgent:open:{incident_id}` holding the run id, TTL
  `HUB_CURIOSITY_URGENT_TIMEOUT_SEC + 2 × HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC + 610`).
  Every refusal except `incident_already_open` (the open run reports) sends one `failed`
  notice and records a `refused:<reason>` stub, never over a still-open run's record;
- builds the urgent prompt (`orion/curiosity/urgent_prompt.py`) and dispatches the
  curiosity durable run with the seed on the brief, `timeout_sec =
  HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC`, and GPU admission `priority: urgent` with
  `deadline_at = now + HUB_CURIOSITY_URGENT_TIMEOUT_SEC` (durable-runs fails the run with
  `workflow_deadline` there, queued or mid-turn). The prompt's only sources are `psql`
  queries (biometrics per minute, the cabinet AC plug, and who held which GPU card from
  `gpu_pool_events` joined to the `durable_run_workflow` view); it names no HTTP URLs,
  because the harness blocks curl/wget in the sandbox. They are offered only when the
  `HUB_CURIOSITY_PG_READONLY_ROLE` role exists (or the check is off); otherwise the
  prompt says the evidence bundle is all the run has. The grants are
  `scripts/sql/2026-09-28_grant_orion_readonly_hardware.sql` and
  `scripts/sql/2026-10-02_grant_orion_readonly_gpu_pool.sql`;
- skips the run lock, cooldown, daily cap and waking window, and spends none of them;
- records the incident in the Redis hash `orion:curiosity:urgent:incidents` (newest 50 by
  `requested_at`; an incident whose open key is held is never evicted);
- hands the incident to the urgent reporter: `watch` after dispatch, `dispatch_failed`
  only when dispatch raised (that also releases the NX key so the incident can be
  retried). When cortex did not confirm (rejected, timed out, receipt lost) the run may
  still have registered, so the key is kept, the incident is `dispatch_unconfirmed`, the
  run is watched, and the result carries `"unconfirmed": true`. If there is still no run
  record at the grant wait, that is one `failed` notice ("cortex never registered the run")
  and the key is released (only while it still holds this run id).

Every urgent run ends in a critical Hub + email notice (`scripts/urgent_report.py`,
`event_kind=curiosity.urgent.report`, channels `in_app` + `email`):

- `final` on `completed`: verdict / operator action / likely cause / cited evidence
  from the run's `:IncidentReport`, then Orion's prose. No usable report shows the
  `no_structured_verdict` flag with the prose and the evidence bundle.
- `failed` with the title `URGENT: Orion said no` when Orion refused the turn: their words, then the evidence
  bundle. An urgent run does not override a refuse, and the run is not retried. A wait is still overridden.
- `failed` on any other terminal `failed` or `cancelled` state (reason = `detail.error`), when
  dispatch raised, on a refusal, or when an unconfirmed run never registered: the reason
  plus the evidence bundle.
- `no_gpu` when the run has not got past resource wait by
  `HUB_CURIOSITY_URGENT_GRANT_WAIT_SEC` (no grant/admit/start event in
  `durable_resource_events`, or no run record at all): "not investigated".
- `timeout` when no terminal state by `HUB_CURIOSITY_URGENT_TIMEOUT_SEC`: INCOMPLETE; the
  run is being stopped at its admission deadline and its final/failed notice follows. If the
  run store shows it already ended but Hub missed the bus event, the final/failed notice is
  sent from the store instead (detail from the run-state row, or the terminal outbox event
  when that lags; a completed run with unreadable detail is re-read once after 60 s, and if
  still unreadable logs `urgent_report_missed_terminal_unreadable` rather than send an empty
  final). Either way the incident's open key is released.

orion-notify never enforces `dedupe_key`, so Hub dedupes itself with
`orion:curiosity:urgent:sent:{incident_id}:{kind}` (7 days; the value is the run id, so a
retried run for the same incident is still reported) and retries a refused send
(2, 4, 8, 16, 32, 60, 60 … s) for up to 30 minutes, then logs `urgent_report_undelivered`
and sets the incident status `report_undelivered`. Urgent runs never go through
reach-out. The two watchdog timers are in-process: a Hub restart mid-run loses them, but
the final/failed notice still rides the durable run-state event.

The evidence bundle (`scripts/urgent_evidence.py`, `collect_evidence()`) is hardware
and GPU-pool state only, read with the same readers the Hub panels use: cabinet AC plug
latest sample, the last hour of `cabinet_temp_c`, each node's biometrics measurements,
per-GPU cards, and active/queued pool leases. Each section has its own timeout; a failing
section becomes `{"error": ...}`. The bundle is trimmed (oldest trend points first) to fit
the seed's 32 000-byte cap.

The Curiosity panel's "Run urgent" box (`templates/curiosity_atlas.html`) posts
`{"question": ...}` to `POST /curiosity/api/urgent`, which collects the bundle and publishes
a `manual` request (`requested_by="juniper"`, incident id `uuid4().hex`) on the channel
above; it returns `{"ok": true, "incident_id"}`. It refuses up front with 400
`question_required` / `question_too_long` (over 2000 chars) and 503 `loop_not_running`,
`urgent_disabled`, `durable_admission_disabled`, `urgent_listener_not_running`,
`bus_unavailable` or `redis_unavailable` -- a request with no
consumer would read as started and never run. `GET /curiosity/api/urgent` lists the newest
20 incidents from the hash, without their evidence bundles.

Orion's sandbox reads the hardware tables through `orion_readonly`; the grant is
`scripts/sql/2026-09-28_grant_orion_readonly_hardware.sql` (an operator step, apply
command in the file).

Env: `HUB_CURIOSITY_URGENT_ENABLED` (default true), `HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC`
(900), `HUB_CURIOSITY_URGENT_TIMEOUT_SEC` (1200), `HUB_CURIOSITY_URGENT_GRANT_WAIT_SEC` (120).
Rollback: `HUB_CURIOSITY_URGENT_ENABLED=false` and restart Hub (the button refuses, the
listener does not start). Eval: `python services/orion-hub/evals/run_urgent_report_eval.py`
replays every outcome (valid / malformed / evidence-less report, failed, cancelled, timeout,
no GPU, unconfirmed dispatch) through the real reader, run-state handler and composer.
Plan: `docs/superpowers/plans/2026-09-28-urgent-curiosity-plan-3-seeded-urgent-runs.md`.


## GPU2 (agent-gpu2)

gpu2 is loaded and unloaded only by orion-gpu-pool (GPU pool stage 4). The old per-run
`HUB_CURIOSITY_ELASTIC_ACTIVATION_ENABLED` permission was deleted in stage 4.6.

## Temporal Self tab (Orion's day)

The **Temporal Self** tab (`#temporal-self`, standalone at `/temporal-self`) shows Orion's day as
arcs: a timeline grouped by kind (label, start-end, dwell, returns, open/closed), the active arc,
open threads, the day phase, and regulation now (arousal level + since, rest drive, immune findings).
◀ / ▶ and the date picker load a past closed day (a day that is not closed yet reads "not closed").
Render-only; it never writes.

Every data route is a thin proxy to orion-durable-runs at `HUB_CURIOSITY_DURABLE_RUNS_URL` (the
Hub's existing durable-runs base URL, reused rather than adding a second key): `/api/temporal-self/`
`frame`, `day/{day_id}`, `arcs?day_id=&kind=&limit=`, `threads`, `cursors`, `regulation`
(`/regulation/state`) and `immune` (`/health` `temporal_self.immune`). Upstream down or timed out
(5 s) is a 502 naming the reason; an upstream 404/503 passes through with its detail; never a 500.
`arcs` and `day` return slim arcs (only the fields the tab renders, ~5x smaller) unless `full=true`;
`arcs` defaults to `limit=2000` (upstream's max, not its default 500) so the tab sees the whole day.
The page polls every 60 s only while viewing today and while the Hub panel is visible.
Code: `scripts/temporal_self_routes.py`, `templates/temporal_self.html`, `static/js/temporal_self.js`,
`static/js/temporal_self_tab.js`.

## Personality tab (Orion's choices)

The **Personality** tab (`#personality`, standalone at `/personality`) is built from Orion's choices
only (spec `2026-10-16-orion-dynamic-personality-graph-design.md` rev 4, move 4 "Juniper feels it").
The rev 2 panels that listed excerpts of Orion's own prose (cue text, recurrence nodes, evidence
excerpts, naming log) are gone, and so are their proxies (`/dispositions`, `/evidence`, `/naming`,
`/cue`). It shows, top to bottom:

- **Recent choices**: the last 30 `personality_choice` rows, every lane, newest first. Each shows the
  lane in words ("What to look into", "Reaching out to you", "Orion's own next move", ...), the time,
  what Orion picked and its market rank ("ranked #4"), the top 3 options Orion passed over (ranked
  first, in the market's order; the rest behind "and N more"), and the tendency it counted toward. A
  decline reads "Said nothing" (outreach), "Made no move" (Prime) or "Picked none of them".
- **Tendencies**: choice-built tendencies (`origin = 'choice'`, not retired; rev 2 prose nodes never
  show), strongest first. Each shows the label without its count, "n of m choices went this way",
  status in words ("Orion leans on this now" / "Still forming"), strength, an "In Orion's Prime block
  now" badge on at most the 2 strongest active tendencies at weight >= 10 that Orion did not reject
  while naming them (`orion/prime/tending.py` `MIN_WEIGHT`/`MAX_LINES`; a node test keeps them equal),
  3 example choices, and Juniper's last answer.
  **Does this look like Orion? Yes / No.** Yes is recorded. No asks first, then retires the
  tendency: it leaves the frame, so it never reaches the Prime tending line or the market's
  tendency read again. The card moves to a collapsed **You said no to** list, with a **Changed my
  mind** button: that sends a Yes, and durable-runs revives the tendency as a candidate (the same
  revive the reducer applies on a later yes, #3336). A tendency that faded out on its own, not by her
  No, cannot be revived (409). The write goes to durable-runs, the single writer. While the answer
  table is missing, the buttons are disabled and the tab says so in one plain sentence.
- **Is it changing anything?**: market decisions over the last 7 days with a `personality:arm=care`
  or `personality:arm=holdback` trace line in `want_ledger` (written by #3332), by arm, with the share
  funded ("given the go-ahead"). "Not live yet" when there are none.

Routes (proxies to orion-durable-runs at `HUB_CURIOSITY_DURABLE_RUNS_URL`, reused; no new key):
`GET /api/personality/frame`, `GET /api/personality/choices?limit=` (1-200, default 30),
`GET /api/personality/tendencies?limit=` (1-100, default 20), `GET /api/personality/arms?days=`
(1-30, default 7), and `POST /api/personality/tendencies/<id>/verdict` with `{"verdict": "yes"|"no"}`.
Unset URL is a 503; upstream down, timed out, 5xx or non-JSON is a 502 naming the reason; upstream
404/409/503 pass through. All upstream text is written with `textContent`; the page uses no
`innerHTML`. Code: `scripts/personality_routes.py`, `templates/personality.html`,
`static/js/personality.js`, `static/js/personality_tab.js`. Tests: `static/js/personality.test.js`,
`tests/test_personality_routes.py`, `tests/test_personality_panel_browser_smoke.py`.

### Personality read-back in curiosity and outreach

`HUB_PERSONALITY_CUE_ENABLED` (default `true`). The curiosity kickoff and the endogenous outreach prompt each show a short block of "things you keep coming back to".

- **Source.** The shared fixed template `orion.personality.cue.project_personality_cue` renders it from orion-durable-runs `GET /personality/frame`, at the existing `HUB_CURIOSITY_DURABLE_RUNS_URL`.
- **Content.** Orion's own words, as a record, not an instruction. It adds no tone or style directions.
- **Curiosity** reads it at the same time as the "today so far" fact, under the same deadline.
- **Outreach** reads it at the same time as the situation read and places it right after the situation block.
- **On failure** (an error, a frame over 1 h old, or an empty frame) there is no block, and nothing waits.
- **The cue alone is never a reason to start an outreach.**
- **Records.** Outreach `grounding_summary` records `personality_cue`, `personality_cue_ids` and `personality_cue_skip`: node ids only, never the text. Each read writes one log line: `curiosity_personality_cue run=<id> rendered=… ids=… skip=…` or `endogenous_outreach_personality_cue rendered=… ids=… skip=…`.
- **Code.** `scripts/personality_cue_reader.py`.

## Moments page (Orion's stories, 2026-12-30)

`/emergence` (Hub's **Moments** link) tells stories from Orion's own records: a want, the pursuit it became, its steps, how it
ended. It opens with what the page is and what Juniper can do there. It replaces the "telescope", a list of raw sightings.

- **What a story is.** `orion/emergence/moments.py` groups the sightings of the newest complete projector run that share a
  pursuit, a want, a question, a page or a turn. No model and no score. Three groups, in this order: Orion carried something on;
  Orion came back to something an hour or more later; Orion looked at the source. In a group, stories of a day or longer come
  first, then the newest. The page states this rule (`ORDER_RULE`), and the tests hold it.
- **Routine links.** A sighting with no story goes under "Routine links", folded, one row per link.
- **Who started it.** "Juniper wrote first" and "Orion started it" need a turn record that says so. Everything else is "not known", research runs too: some of those take up a question of hers.
- **Definitions** of each group and kind (what it means, why it matters, what it does not prove) are in `GROUPS` and `KINDS`,
  and a new sighting kind without one fails a test.
- **Ask Orion about this** posts to `/api/emergence/invitations`, as before, with a plain note that can be edited. Orion may decline.
- **Not interesting** posts `{"keys": [...], "hidden"}` to `/api/emergence/moments/hide`. It writes `emergence_moment_hidden`
  (`manual_migration_emergence_moment_hidden_v1.sql`), and it can be undone on the page. The page sends every want and pursuit in the story (`hide_as`), because the story's key changes
  when a new pursuit joins. A story with several wants stays hidden only while each is hidden. It hides the story for her only: it changes no count,
  and nothing puts it in front of Orion. They can look it up as `orion_readonly` (Juniper, 2026-12-30), and the page says so. One press writes
  one row per name of the story, all with the same `hidden_at`, and a later press adds its own rows; showing the story again closes that row. Without the table or its grant the page still loads and says that hiding is not available yet.
- **Reads.** `GET /api/emergence/moments` reads by id only what the sightings name, with row limits and an 8 s limit per statement
  (`scripts/emergence_moments.py`). Blind rows are left out, and every stored word goes through the same unblinding as an unlock.
- Code: `scripts/emergence_routes.py`, `templates/emergence.html`, `static/js/emergence.js`. Tests: `tests/test_emergence_routes.py`,
  `tests/test_emergence_routes_pg.py`, `tests/test_emergence_moments_browser_smoke.py` (Chromium, Firefox, WebKit),
  `orion/emergence/tests/test_moments.py`.

## GPU leases (lend cards in orion-gpu-pool)

The **GPU leases** button in the composer control strip opens a small modal with one switch per
lendable card in `config/gpu_pool.yaml` (today circe's gpu0, chat's card, and hecate-gpu0,
agent-deep's card). The list comes from `GET /api/gpu-pool/state`, so a new lendable card appears
with no Hub change. A flip posts `POST /api/gpu-pool/control` with `verb` lend or unlend (same
control as the GPU pool tab) and the switch settles on the pool's reply. While lent, other work
(agent, metacog, fast) may borrow the card when its owner is idle; the owner still takes it back
(grace period, then it runs). The button's badge shows how many cards are lent, refreshed once a
minute while the page is visible; if the pool is unreachable the badge keeps its last known value
and the modal shows the error instead of guessing. A card whose server is down is marked so:
lending it does nothing until it answers. Code: `static/js/gpu_pool_leases.js`.

## RPC-health snapshot publish (default on)

`RPC_HEALTH_PUBLISH_ENABLED=true` starts `orion/core/bus/rpc_health_publish.py`'s loop on Hub's
forked RPC bus, publishing `RpcHealthSnapshotV1` (`service="hub"`, `instance="main"`) on
`orion:rpc_health:snapshot` every `RPC_HEALTH_PUBLISH_INTERVAL_SEC`. The hub -> harness-governor
hand-rolled RPC (`scripts/harness_governor_client.py`) records each run as hop
`governor:<mode>` (success on any reply, timeout when the wait gives up). With
`HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED=true` (default false), a governor timeout also emits the
same `rpc_transport_timeout` grammar atom `rpc_request()` emits. It is separately gated because
that atom fires equilibrium's transport metacog trigger directly, also fires on failed liveness
checks, and duplicates the chat_turn `exec_turn_timeout` path. Per-hop stats reach the
snapshot only with `RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true`.

On by default since 2026-09-24: the fixed pooled-p95 >= 5 s gate is gone (PR #2310) and
equilibrium's legacy pooled-timeout branch only covers cortex-exec/cortex-orch, so Hub's
snapshots feed only the per-hop EWMA baseline gate
(docs/superpowers/specs/2026-09-24-metacog-capture-and-transport-ewma-baseline-design.md).

## Vision panel: live camera views (carbon, walkway)

The Vision panel's camera dropdown has polled "live" views: **Carbon (live)** and **Walkway (live)** (both every 1.5s; Carbon was 5s until 2026-12-22). Each view asks `GET /api/vision/frames/latest?stream_id=<id>` for metadata and fetches `GET /api/vision/frames/latest/image?stream_id=<id>` only when the frame changed. A badge reads `LIVE · Ns ago` or, once Hub has seen no new frame for `HUB_VISION_LIVE_STALE_SEC` (default 10), `STALE · last frame Ns ago` with the picture dimmed -- a frozen frame is never shown as live. Logic: `static/js/vision-live-frame.js` (tests: `vision-live-frame.test.js`).

- Source: `scripts/vision_frame_cache.py` remembers the latest `orion:vision:frames` pointer for each stream in `VISION_FRAME_CACHE_STREAM_IDS` (default `carbon,walkway,doorbell,cam0,orion-body`; `orion-body` is the Hermes car camera, frames only around a drive or a `body.inspect` look). Other streams return `stream_not_cached`.
- Bytes: a local `image_path` (walkway, on athena) is read from the read-only `HUB_VISION_FRAMES_DIR` mount -- only files directly in that dir, JPEG names, regular files, no symlinks (`O_NOFOLLOW`), 16MB cap; otherwise percept-store by sha256 (carbon), re-hashed before use. Either way the frame is downscaled to `HUB_VISION_LIVE_MAX_WIDTH` (default 1280; 0 = full size) in a worker thread and memoised per stream. The browser never sees host paths.
- `/api/vision/carbon/latest-frame{,/image}` remain as aliases.
- Walkway frames are pruned by the retina after about a minute; a pruned frame returns 404 and the panel keeps the last picture until the next poll.
- Changing the mount needs a Hub recreate, not just a restart.
- Tests: `tests/test_vision_live_frame.py`, `tests/test_vision_frame_cache.py`, `tests/test_vision_affect_capture_api.py`.

### Laptop camera off button

**Turn laptop camera off / on** on the "Orion's Vision" card (`static/js/camera-switch.js`, `scripts/camera_switch_routes.py`).
`GET /api/vision/camera-switch` asks the laptop how its camera stands. `POST` with `{"action": "off"|"on"}` switches it, from
Hub's own page only. The laptop is asked over the bus, and "off" is shown only after it let the camera go. Then Hub stores
one `temporal_self_event` row of kind `camera_switch`: the note to Orion. It starts no chat turn. The chat brief's camera
line reads the same row (`orion/situational/camera_eyes.py`). A second "off" adds no second note. If the
laptop's answer was lost, or the note could not be saved, the card says so, and Hub finishes the note on the next state read
(once a minute while the page is open). Each laptop answer lists the presses it carried out, so a note is stored only for a press
that really landed. A laptop that is away is sent nothing. A request older than 12 s is refused by the laptop. Tests: `tests/test_camera_switch_routes.py`,
`static/js/camera-switch.test.js`, `tests/test_camera_switch_browser_smoke.py`.

## Chores

A board of open GitHub issues, the card above People Orion knows (`#choresCard`, `static/js/chores.js`, `scripts/chore_routes.py`, spec `docs/superpowers/specs/2026-12-18-orion-chores-design.md`).

- `GET /api/chores`: the 100 most recently updated open issues in `HUB_SESSION_ROUNDUP_GITHUB_REPO` (GitHub's issue API, same token as the pull-request reader; pull requests are left out), plus the two saved orders. The order Prime would see puts Orion's whole ranked list first, not interleaved with Juniper's. `prime_chose` is the issue taken today, or null. `taken_today` is true when that Denver day is today. `not_running` says Prime is offered one open issue a day, a yes gets up to two hours then a draft pull request, and a block sends one email. Card columns come from `orion:chores:board:progress`. A review card with a stored pull request is checked on this read. GitHub `merged_at` moves it to Done and writes one chore row, verdict `done`. A miss, or no answer within 2 seconds, leaves it In review and the next read asks again. A pull request URL in another repo stays In review and is not asked. A closed issue still appears in Done. Prime reads this route every 15 minutes while intention take-on is on (`PRIME_INTENTION_TAKE_ON_ENABLED`) and waits up to 8 seconds, which is the other time a merge is noticed. A submitted chore order writes Orion's Redis string to that one issue. The page still cannot. If GitHub stops answering after the first page, the issues already read stay up and `issues_error` says the list is only part of it. A saved issue number that is not in this window stays stored and is named in `outside_window`. It is not shown as a card. The open modal asks again once a minute. A closed modal does not. If take-on is off and the modal is closed, a merge stays unwritten until one of those reads happens. There is no chore period loop.
- `PUT /api/chores/order` `{"actor": "juniper", "issue_numbers": [int, ...]}`: replaces Juniper's Redis string `orion:chores:board:juniper` and returns `{saved, juniper_order, orion_order}`. It does not read GitHub again. Any other actor is 422. Orion's list is the separate string `orion:chores:board:orion`, read when something else has written it, never written by this route. A down bus still returns the issues and refuses the save (503).
- `GET /api/chores/letter/status` and `POST /api/chores/letter/lived` `{"verb": "offered"|"refused"|"never_ran", "day", "concern_id", "seated"}`: one fix from a written daily letter (`scripts/letter_chore_desk.py`). Prime calls both; there is no card. State is the Redis string `orion:chores:letter:progress`; each moment is a `temporal_self_event` row of kind `letter_chore`. The run is started through Cortex (`scripts/cortex_kickoff.py`). At delivery Hub reads the turn's own command receipts (`harness_turn_trace`): "nothing to fix" counts only when every part of the letter (`dig day-letter <date> <part>`) came back whole. A reason is checked for private names before it is stored. The desk sends no email; Prime's gate does, as for every take-on.
- **The live check of a merged letter fix** (`scripts/letter_verify_desk.py`, rules in `orion/chores/letter_verify.py`) uses the same two routes. `status` also sees the merge on GitHub (2 s at most, verdict `done`) and answers `"verify"`: the reference of the one check to offer, or null. `lived` takes `verify_offered`, `verify_refused` and `verify_ended`, with that `"ref"` in place of `day`. How a check stands is worked out from its `letter_chore` rows; the Redis card holds only what no row says. The reply goes to Juniper's chat first, and the verdict is stored after that: `verified_fixed` needs a dig or a query this turn ran with output, or a stored id it looked up that is newer than the containers that run the fix, never the check's own record or a letter. Only the id form is dated: for a query or another dig Hub checks that it ran as named, reads a table and gave output, and nothing more. In no form does Hub check that the record shows what the fix changed. Every touched service must run a build from after the pull that brought the merge (a new container is enough for a mounted file or a compose change); otherwise the yes is stored as `not_deployed`. `still_broken` ends it and opens no second pull request. `not_deployed` is offered again after six hours, then waits until the touched services run new images (`git`, `rebuild_affected_services.py --plan` and `docker inspect`, in one background task). An unclear end that came only from how the reply or its evidence was written (`SLIPS`) is offered once more after six hours, and the order says what was wrong; every other unclear end is final. There are five tries at most. The order tells Orion to leave a `:Prior` about the bug alone, because Hub judges the evidence after the reply. After 14 days with no yes it ends as `unverified_expired`. A confirmed fix queues one Curiosity focus that says how the evidence was checked; while another focus holds the slot it is asked again for 48 hours, then dropped (`letter_verify_curiosity_untold`; a dropped one has no `curiosity_focus_request` row for `letter_verify:<pull request>`). A row that ends unclear or never ran stores `payload_json.cause` (`CAUSES` in `orion/chores/letter_chore.py`); a `not_deployed` row has one only when Hub decided it against a yes. When a check that was announced ends with no answer, or its 14 days end, one line in the same chat says so. Limits: Hub sees only this machine's containers, so a yes for a service that neither runs here nor is in this machine's rebuild plan ends as `verify_unclear`. A change only to shared files (`orion/`, `config/`) that the rebuild plan places in no service ends a yes as `verify_unclear` (cause `no_known_service`); a script or a migration counts as running once it is pulled. A pull request that changes only comments in some service lists it, but the deploy does not rebuild it, so that fix reads as not deployed until something else does. Logs: `letter_verify_merged`, `letter_verify_settled`, `letter_verify_rearmed`, `letter_verify_deploy_unread`, `letter_verify_expired`, `letter_verify_curiosity`, `letter_verify_curiosity_slot_taken`, `letter_verify_end_notice`, `letter_verify_end_untold`. Tests: `tests/test_letter_verify_desk.py`, and `tests/test_letter_verify_pg.py` through the real table (needs `ORION_TEST_PG_URI`).
- `POST /api/chores/lived` `{"verb": "offered"|"refused", "issue": int, "day": "YYYY-MM-DD", "concern_id": str, "seated": bool}`: Prime calls it, the page does not. It writes the chore row. `concern_id` and `seated` are optional, come with an offer, and are kept in the row's payload. `seated` false means the chore was on Prime's waiting list. Unknown fields are refused (422), so Hub is deployed before an `orion-mind` that sends a new one.

Dragging is Juniper's order, and only inside Open. A drag or an arrow moves that Open card among the other Open cards. A card that has left Open keeps its place in the saved list. The drag names the issue on the drop (`dataTransfer.setData`), and the title link is not itself a drag source. When Orion has ranked, the board shows Orion's order in front and her drag is on "Show my order", so she cannot overwrite Orion's places by dragging the board Prime sees. Tests: `tests/test_chore_routes.py`, `tests/test_chore_board.py`, `tests/test_chore_now_read.py`.

## People Orion knows

One card per person (`#peopleCard`, under "Orion is asking"; `static/js/people.js`, routes in `scripts/people_routes.py`, spec `docs/superpowers/specs/2026-10-22-people-one-record-design.md`). Reads the person record orion-sql-writer keeps from the camera names (`person`, `person_link`, `person_fact`):

- `GET /api/people`: everyone but Orion, most-seen first: the newest picture Juniper herself tied to them (`orion/person_model/pictures.py`, never a camera cluster's own newest picture, which can be someone else), days seen on camera, what Juniper said about them, Orion's open question about them, and the `categories` their card may hold (one list per card since 2026-12-17; there is no shared list any more). An animal (`role: animal`) has no camera link: its days and picture come only from walkway stories where Juniper's latest answer names it. A plain "Who is this?" answer does not count for an animal.
- `POST /api/people/{id}/facts` `{category, value}`: add what she knows (`hub_edit`). Categories come from `orion/person_model/categories.yaml`. 422 `category_not_for_them` when this card may not hold it (sexuality is only for the interlocutor; an animal has its own short list).
- `POST /api/people/{id}/facts/{fact_id}/remove`: the fact stops counting (`removed_at`, never deleted).
- `POST /api/people/{id}/same-as` `{into: <person_id>|null}` (2026-10-29): "Same person as..." on a card. Two names of one person (a first name and a full name, a nickname) become one: the name is kept as "Also called" on the person kept (`also_called` in `GET /api/people`), its facts move over, its open question closes (and one about the person kept whose category is now answered), and orion-sql-writer moves its camera links on its next tick. Anyone already joined to it follows. Each "Also called" line has Undo (`{into: null}`): the name is its own person again, and the facts that moved with it go back (those moved before 2026-12-31 were not written down and stay); whoever was joined to that very name stays with it. What she says is kept in `person_join`, and who is one with whom is worked out from that and from what Orion said (`orion/someone/groups.py`), under one lock with orion-sql-writer. Orion's "these are two people" always wins: such a join is refused with Orion's reason (409 `orion_said_two_people`), and a join of hers that Orion took apart is on both cards (`orion_says_two`: who, the reason, the facts that went back) until she presses "OK, two people". `joins_read: false` means that could not be looked up. Somebody Orion opened and joined to a person shows as "Orion says this is also ...", with the same Undo. Her own (interlocutor) card is always the one kept. A fact typed on, or an answer arriving for, a joined name lands on the person kept. 422 `same_as_itself` / `is_joined_already` / `into_is_merged` / `into_is_not_a_person` / `interlocutor_is_kept` / `animal_and_person` (an animal joins only another animal), 404 for an unknown person or Orion. Needs `manual_migration_person_merge_v1.sql` (`person.merged_into`).
- `POST /api/people/{id}/status` `{status: not_a_person|active}`: for a name that is not one person (a delivery company, two people named together). Orion stops asking about it; its open question is dismissed.

**Saved pictures, and deleting them (issue #5753).** Each person's card has "Saved pictures"; "Pictures of people without a name" at the top of the card lists everyone the cameras saved and nobody named, by camera (`static/js/saved-pictures.js`, `scripts/saved_pictures_routes.py`). Delete one picture, or everything of that person. A confirm step reads the count again (picture files and face vectors) and says it cannot be undone.

- `GET /api/saved-pictures?scope=person|individual|unsorted&id=` (`unsorted`, id = a camera: old pictures of people that name nobody), `GET /api/saved-pictures/count?scope=crop|individual|person&id=`, `GET /api/saved-pictures/unnamed?camera=`. The next page starts after the last one shown (`after_at`, `after_id` from `next`), so deleting does not make it skip any. Picture routes send `Cache-Control: no-store`: a deleted picture must not stay in the browser.
- `POST /api/saved-pictures/delete` `{scope, id}` (Hub's own page only: `X-Requested-With: orion-hub`). Hub cannot delete anything itself: it asks orion-sql-writer on `orion:vision:saved_pictures:delete`, which has orion-vision-host remove the files and then deletes the rows. `ok: true` only after both. 503 `saved_pictures_delete_not_running`, 504 `saved_pictures_delete_no_answer_yet` after `HUB_SAVED_PICTURES_DELETE_TIMEOUT_SEC` (it may still finish). What "deleted" covers: `services/orion-sql-writer/README.md`, "Deleting saved pictures".
- Tests: `tests/test_saved_pictures_routes.py` (real Postgres), `tests/test_saved_pictures_browser_smoke.py` (Chromium, 360 px).

An "Is this <name>?" card with several pictures (2026-10-23) puts Not sure / <name> / Not <name> under each picture and one Send; the answer carries `pictures: [{image_ref, verdict}]` for every picture (`same` = it is <name>). `answer` must be `yes` exactly when one picture is <name> (422 `answer_does_not_match_pictures`, `every_picture_needs_an_answer`, `no_names_on_is_this_cards`); all "not sure" is a dismissal.

Orion's questions about people (`source_kind=person_fact`) appear in "Orion is asking" as ordinary free-text cards. Camera links are corrected where they come from: rename the person on a camera card. Needs `services/orion-sql-db/manual_migration_person_record_v1.sql`; without it the routes return 503 `ask_schema_missing`. Tests: `tests/test_people_routes.py` (real Postgres), `tests/test_people_panel_browser_smoke.py` (Chromium, 360 px).

### The sitting: was it who Orion thinks it was?

The "Who was it?" tile on the Hub home. Its card says how many are left to check, and its button opens the pop-up `#hubPopSitting` (`templates/index.html`). `GET /sitting` (`templates/sitting.html`) is the same thing on a page of its own. Both use `static/js/sitting.js` and `static/css/sitting.css`. A closed pop-up answers to no key and keeps the card it was on (routes in `scripts/sitting_routes.py`, contract `docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md`). Juniper checks past camera visits one card at a time: up to six pictures (the close-up of a face and the whole figure of one crop are one picture), the camera, Denver time, and "Is this X?". Yes / No / Can't tell, after No who it was, one-step undo, keys Y N T U. Every answer is saved as it is given, so a sitting can be left and resumed on another device. **A card that has an answer keeps it:** a different one is refused with 409 `already_answered` (a double tap, an old tab, two devices), until undo empties the card. The same answer twice is fine. Every refusal is a log line, `sitting_answer_refused ... before= asked= reason=`, never with a name. "Look again" sends `again: true`; that never changes a verdict.

- `GET /api/sitting`: the unfinished sitting's progress, or how many visits a new one would hold, and `last_looked`, when a visit was last decided (so a 0 can be told from a writer that stopped), and always `gate`, how far the names from faces are over all cameras (`checked` of `needed`, `wrong` against `allowed`). It gives up after 20 s as a whole. Writes nothing.
- `POST /api/sitting/start`: resumes, or picks a new one (with `{sitting_id}` it gives that sitting, finished or not, and never picks): up to 70 visits a clue named (`vision_visit_belief`, at most 10 per person, cameras in turn) and up to 30 random visits today's body rule named. The page is not told which is which. After them come up to 10 "Who is this?" cards (`vision_who_card`): visits no camera could name, either close to somebody (`near_miss`, `best` of 0.35 or more) or seen on other days (`familiar`). They look different, show no name, and never count for or hold back the gate, which reads `vision_belief_check` only.
- `POST /api/sitting/checks/{check_id}/answer` `{verdict: right|wrong|unsure, who?: {kind: known|other|stranger, person_id?, name?}}` and `.../undo`. "wrong" writes one `vision_name_correction`; a changed or undone answer withdraws it. A typed name that is not in the list makes a `person` row (needs `INSERT` on `person` for `orion_hub`) and is in the correction Orion reads, when the check that keeps private names off GitHub knows every word of it: capitals, and no remark. Anything else stays on her `vision_belief_check` row. A typed name is never logged.
  - A "Who is this?" card takes `{verdict: "who", who}` or `unsure`. No correction is written: no name was said. What Orion is told goes to `vision_who_told` (Juniper's yes of 2026-12-29), one row per answer: `answer` (`named`, `stranger`, `mixed`), `names` (only names Orion may read, by the same rule as a correction) and `other_people` (somebody on the card has no name there). A name Orion may not read is never in that table. Undo or another answer sets `withdrawn_at`; "can't tell" tells nothing; an answer that tells the same as before changes nothing. orion-durable-runs makes one moment of it in Orion's record (`temporal_self_event`, kind `who_told`).
  - **More than one person on a card**: `{verdict: "mixed", pictures: [{crop_id, kind: said|known|other|stranger|unsure, person_id?, name?}]}`, one answer for each picture shown (422 `every_picture_needs_an_answer`, `picture_not_on_this_card`). Rows go to `vision_picture_answer`; a picture she was not shown gets none. The check becomes `unsure` when somebody on it is the name Orion said, or when she cannot tell one of them; `wrong` when nobody is, with a name only when it is the same on every picture. Undo, or another answer, deletes the rows.
  - `true_label` in both tables is what she typed, also a name Orion may not read. Do not grant it to Orion; orion-sql-writer filters it for the albums.
- **Look again**: the end page offers the cards she answered "Can't tell". She has seen the counts by then, so an answer given there is not blind and never changes them: a check card that says `unsure` keeps its row, and her answer goes to `vision_picture_answer`, one row for each picture shown. A "no" still writes the `vision_name_correction`. "Can't tell", or undo, takes that back and leaves the card as it was. Only a card emptied by the ordinary undo of the last answer is answered afresh. A card with picture answers, or with no pictures left, is not offered. "Who is this?" cards do not count anywhere and are just answered again.
- `GET /api/sitting/{sitting_id}/result`: per camera, how it went, and whether `orion/vision/belief_gate.py` lets the clue speak there. 409 `sitting_not_finished` before the end: a running count would show what kind of card was just answered.

Needs `services/orion-sql-db/manual_migration_vision_visit_belief_v1.sql` and the `orion_hub` grants on its tables. Without them the routes return 503 `ask_schema_missing` or `sitting_no_access` and the page says so in words. The cards without a name, the answers per picture and "Look again" also need `manual_migration_sitting_pictures_v1.sql` and, for `orion_hub`, SELECT, INSERT, UPDATE on `vision_who_card` and SELECT, INSERT, DELETE on `vision_picture_answer`, and SELECT, INSERT, UPDATE on `vision_who_told`. Without all of those the page works as before them, and each start logs `sitting_without_picture_answers`. Answers teach the albums (`vision_person_exemplar`, sources `visit_right` and `visit_wrong`) at the next person-model pass of orion-sql-writer; undo takes them back. Tests: `tests/test_sitting_routes.py` (real Postgres), `static/js/sitting.test.js`, `tests/test_sitting_browser_smoke.py` (Firefox and WebKit).

## Orion is asking (open questions to Juniper)

Walkway camera idea 3 (`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`). The "Orion is asking" panel (`#visionAsksCard`, `static/js/vision-asks.js`; since 2026-10-06 the first card on the Hub home, no longer inside Vision) lists Orion's open questions and lets Juniper answer or dismiss them. Routes in `scripts/ask_routes.py`, on the Hub's asyncpg pool (`RECALL_PG_DSN`, `conjourney`):

- `GET /api/asks?status=open` -- open, unexpired `orion_ask` rows, "Orion wants to know" first, then newest first.
- **"Orion wants to know"** (2026-12-25, `source_kind=curiosity_question`, `scripts/curiosity_ask_juniper.py`, spec `docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md`): a curiosity run that began from a quiet-stretch question may write `ask_juniper` on its `:TurnOutcome`. When the run finishes, Hub opens one card: the question, why it matters to Orion, and what they found. At most one in 24 hours and one open; it expires after 7 days. A question that cannot be asked is kept as a `withdrawn` row with the reason. She answers in up to 2,000 characters (other cards: 500, 422 `answer_too_long`), stored as typed, or presses Pass. The next curiosity run is shown what came of it once (`applied_at`), and it is given back if that run never started. A pass is shown as a pass and an expired card as no answer, never as a "no". `HUB_CURIOSITY_ASK_JUNIPER_ENABLED=false` stops new cards; answers to cards already opened still come back. Logs, without the words: `curiosity_ask_juniper`, `curiosity_juniper_answers_shown`. Tests: `tests/test_curiosity_ask_juniper.py`, `tests/test_curiosity_ask_juniper_pg.py`.
- **Orion guesses her answer first** (2026-12-29, spec `docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md`, `scripts/juniper_guess.py`, `scripts/juniper_guess_routes.py`, table `juniper_guess`). A run that asks may also write `ask_guess` ("You'll say ...", at most 25 words). Hub then asks for a second guess from the card's words only (verb `juniper_card_stranger`), and draws which stands left. The route `agent` is served by several models, so the row keeps the model of both guesses (`guess_model` from the run's own record, `stranger_model` from the gateway) and the stranger is asked again, at most twice, until the models agree. The tally counts only pairs from one known model where Orion's guess had not been, word for word, in that run's own text and notes, or in what Orion wrote elsewhere that Hub can show, before her tap (`SPAN_SQL` in `scripts/juniper_guess.py` and the wiki folder; matcher `orion/curiosity/guess_seen.py`; column `seen_before_tap`: `yes`, `no` or `not_checked`; column `seen_sources`: how many texts of each kind were read). It finds copied words only, and a short guess only after a cue like "my guess". No closing text, notes or outcome of the run is a missing record, so `not_checked`. A check that failed is tried again at later kickoffs, three at a time, the longest waiting first (`seen_tried_at`), for 14 days. The page also says which model the counted pairs come from. The row keeps the seconds and steps of the run behind Orion's guess, and the seconds of the stranger's call. `GET /api/asks` says only `has_guess`. The answer's own response brings both guesses without names; `POST /api/asks/{ask_id}/closer` with `{"pick": "left"|"right"|"both"|"neither"|"skip"}` takes one tap and returns `left_is`. No second guess: Orion's stands alone (`alone: true`) and there is nothing to tap. A curiosity run that is shown her answer before her tap is not shown Orion's guess, because Hub keeps that prompt; her tap brings it to one later run.
  - **"Questions between us"** (`/questions-between-us`, `templates/between_us.html`, `static/js/between-us.js`, linked from the panel): `GET /api/asks/between-us?offset=0` lists every answered question of Orion's own, from curiosity runs and wonder sittings, 100 at a time (`more`: there are older ones), with the tally. `POST .../correct` `{"words": "..."}` keeps her correction for a later run. `POST .../forget` (needs the header `X-Requested-With: orion-hub`) erases the question, the answer, the guesses, Orion's line, the correction and the memory; the id and dates stay. It does not reach Orion's own graph note, run journals or older versions of the page about her. In the same transaction Hub keeps one-way marks of her answer and corrections (tables `juniper_taken_back_mark` and `juniper_taken_back_key`, the key drawn by Postgres at the first Forget), so the privacy filter still holds a GitHub write, or a push whose message or Markdown quotes them, and of the question (`juniper_taken_back_question`), so `open_card` does not ask it again. A sentence of under six words gets no mark. Switch: `HUB_TAKEN_BACK_MARKS_ENABLED` (on). Off: Forget keeps no marks, and none are asked. If a tapped exchange is forgotten, only `tap_removed` stays, and the tally shows how many. If the marks cannot be kept the words are erased anyway, the response says `marks_kept: false` and the page tells her: error log `juniper_taken_back_marks_not_kept`, and `juniper_card_taken_back ... marks=kept|none|failed`. Who could test a guess against the marks is in the design, under "Who can still test a guess".
  - **Asking the marks** (`scripts/taken_back.py`, route in `scripts/taken_back_routes.py`): only Hub's database login reads them. `POST /api/privacy/taken-back` `{"words": "<an outgoing text>"}` answers `{"held": true|false}` and nothing more. The harness governor's filter calls it for every GitHub write and push (`orion/memory/mesh_edge.py` `ask_hub`, address from `ORION_DIG_HUB_URL`, by default `http://host.docker.internal:8080`), and only when the card-words view says that there are marks. Hub has no logins: any container on athena's Docker networks can call it, everyone else gets 403. Daily limit (UTC) for these callers together: 200 asks, 300,000 runs of words; and 10 held, Hub's own checks included. Past it 429, one error line `taken_back_limit_reached`, and every checked write is held until midnight UTC. Each ask logs `taken_back_asked caller= from= runs= held= ms=`. The day's totals are in `juniper_taken_back_ask_day` and on "Questions between us" (`marks_asked` in `GET /api/asks/between-us`). Hub down or slow: the write is held with the reason, and the next write asks again.
  - **Her answer becomes a memory** (`orion/memory/episode/card_answer.py`): one `episode_memory` row, purpose `about_juniper`, voice `juniper_said`, channel `juniper_card`, with her exact words as evidence of kind `orion_ask`. The id comes from the card's id, so a repeat writes nothing. It is written after the answer; anything missed, and answers from before this existed, are picked up at the next curiosity kickoff. Never a "is this memory right?" card.
  - Switches, all on: `HUB_ASK_ANSWER_MEMORY_ENABLED`, `HUB_JUNIPER_GUESS_ENABLED`, `HUB_TAKEN_BACK_MARKS_ENABLED`. Needs `services/orion-sql-db/manual_migration_juniper_guess_v1.sql` and `scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql`. Without the second one Orion's GitHub writes and every consult sent to Claude are held (`orion/memory/mesh_edge.py` cannot read her card answers). The held write, the consult page and the log line `mesh_edge_guard_load_failed ... why=` then name the view and the file to apply. The deploy gate refuses Hub and the harness governor while a view they read is missing. With `HUB_JUNIPER_GUESS_ENABLED=false` the page shows no guesses and no tally; correct and forget keep working. To roll back: the code first, then the views, then the table (both SQL files say how). Logs, without the words: `juniper_guess_not_stored` (the card went out without its guess), `juniper_guess_stranger ... guess_model= stranger_model=`, `juniper_guess_model_not_kept`, `juniper_guess_seen_check ... seen= read=<source>:<count>` and `juniper_guess_seen_not_checked ... why=`, `mesh_edge_guard_loaded ... card_words=N` (0 after she has answered a card means the view hides rows).
  - Tests: `tests/test_juniper_guess_pg.py`, `tests/test_juniper_guess_routes_pg.py`, `tests/test_juniper_card_memory_pg.py`, `tests/test_juniper_taken_back_pg.py`, `tests/test_juniper_guess_counts_pg.py`, `tests/test_juniper_forgotten_readers_pg.py` (real Postgres), `tests/test_questions_between_us_browser_smoke.py` (Firefox and WebKit), `static/js/between-us.test.js`.
- `POST /api/asks/{ask_id}/answer` with `{"answer": "..."}` and `POST /api/asks/{ask_id}/dismiss` -- only an open, unexpired row moves (409 otherwise, 404 if unknown). Sets `status`, `answer`, `answered_at`, then publishes `OrionAskAnsweredV1` on `orion:ask:answered` (consumed by `orion-substrate-runtime`). If the publish fails the answer is still saved (`published: false` in the response); `orion-sql-writer` applies labels from the row itself.
- **"I don't know"** (2026-10-27): a "who is this?" card (`vision_individual`, people and vehicles) has an **I don't know** button next to Answer / Dismiss. It posts `POST /api/asks/{ask_id}/dismiss` with `{"reason": "dont_know"}` (422 `dont_know_only_on_who_is_this_cards` on any other card). The row becomes `status='dismissed'`, `answer` NULL, `answer_detail={"dont_know": true}`, so no name is ever stored. `orion-sql-writer` may ask again after `VISION_ASK_COOLDOWN_DAYS`, counted from when she pressed it; a plain Dismiss still blocks that individual for good. Typed answers are not filtered by a word list: before this button, non-answers typed in the box ("no", "unsure") were saved as names.

Asks are opened by `orion-sql-writer`'s individuals loop (row insert only, no bus event); the card polls every 60s.

**Memory confirmation cards (2026-10-06).** `orion-memory-consolidation` also opens cards here (`source_kind=memory_confirmation`, `source_ref=memory-confirm-<memory_id>`) for high-stakes shadow memories: at most 5 open, 7-day expiry. These cards show **Confirm / Revise / Reject** instead of Answer / Dismiss, and cannot be closed through `/answer` or `/dismiss` (409 `ask_needs_resolution`), because a close without an outcome would orphan the memory.

- `POST /api/asks/{ask_id}/resolve` with `{"resolution": "confirmed"|"revised"|"rejected", "note": "..."}`. `revised` needs a note that is new wording: at least 6 words and different from the current statement (422 `revised_needs_note` / `revised_too_short` / `revised_unchanged`; the "unchanged" check reads the memory inside the same transaction, so a refusal leaves the card open). There is no word list: a note that only says "no" is refused as too short, and the box tells her to press Reject. The panel's Revise box starts from the memory's current statement (`memory_statement`, added to these cards by `GET /api/asks`). In ONE transaction it closes the card (`answered`, or `dismissed` for a rejection) and inserts the `attention_loop_outcome` row (`outcome_id = uuid5(ask_id)`, `verdict` resolved/dismissed, `features_at_close = {resolution, ask_id, via: "orion_is_asking", memory_id, ...}`). After the commit it publishes `AttentionLoopOutcomeV1` on `orion:attention:loop_outcome` and the usual `OrionAskAnsweredV1`. A failed publish is reported (`published_outcome: false`) and recovered by the consumer's table catch-up.
- Privacy: the Hub has no authentication. These cards quote family and health memories, sit first on the Hub home, and are visible to anyone who can reach the Hub on the tailnet.
- Kill switch: `MEMORY_CONFIRMATION_LOOP_ENABLED=false` makes `/resolve` return 404 (cards stay open).
- `orion-sql-writer`'s vision daily ask cap now counts only `vision_individual` asks, so memory cards do not use up the camera's budget.
- Names on visual cards (2026-10-15): a "same person?" card is a choice (Same person / Different people / Not sure) plus one Send. Same person opens one optional name box for both faces; Different people opens one under each face. `POST .../answer` then carries `{"answer": "yes"|"no", "names": {"<individual_id>": "<name>"}}` (422 `same_person_takes_one_name`, `name_for_unknown_individual`, `name_too_long` (120), `names_only_on_same_person_cards`; a refusal leaves the card open). A "who is this?" card with several pictures asks under each picture after the first whether it is the same person (default), someone else (optional name) or not sure, sent as `"pictures": [{"image_ref", "verdict", "name"}]`; the main box still names the first (face) picture. Both are stored in `orion_ask.answer_detail` (`manual_migration_vision_ask_names_v1.sql`; a missing column is 503 `ask_schema_missing`). A named pair answer also closes, in the same transaction, any open "who is this?" card for a named person (response `closed_asks`), and `OrionAskAnsweredV1.names` carries the names (left out of the payload when empty).
- Tests: `tests/test_ask_routes.py`, `tests/test_ask_resolve_pg.py` (real Postgres, end to end with the memory consumer), `tests/test_ask_names_pg.py` (real Postgres, names), `tests/test_orion_is_asking_browser_smoke.py` (Chromium), `static/js/vision-asks.test.js`. Needs `services/orion-sql-db/manual_migration_walkway_camera_v1.sql` applied, otherwise the routes return 503 `ask_schema_missing`. Pictures: a `thumb:<sha256>` ref is served by `GET /api/vision/crop-thumbs/{sha256}` from the read-only `HUB_VISION_CROP_THUMB_DIR` mount (hex-only ids, regular files only, size-capped); an http(s) URL is shown as-is; anything else is shown as text.

## Dream operator surface

Open **Dream** in the section launcher (`/#dream`). It reads sleep readiness,
recent sleeps, replay reasons, proposed links and waking offer state, plus the
existing dream-versus-random scorecard. Refresh reads a new snapshot; paging
uses `(started_at, cycle_id)` so ties and new sleeps cannot shift older pages.
The tab fetches on entry and refresh, cancels requests on exit, and does not poll.

This is an operator-only inspection path under Hub's existing trusted-network
access boundary. All four routes are GET-only, return `Cache-Control: no-store`,
and never trigger sleep, claim offers, write beliefs, or apply memory changes:

- `/api/dream/pressure`: proxies `/dreams/cycle/pressure`; ready requires the
  sleep loop enabled, pressure/idleness satisfied, and minimum interval clear.
  Also reports Hub's actual waking-offer enable flag.
- `/api/dream/cycles?limit=12`: bounded history (maximum 50). For older pages,
  round-trip both `next_cursor.before` and `next_cursor.before_id`.
- `/api/dream/cycles/{cycle_id}`: stored replay/cycle receipt and current
  hypothesis offer/expiry state, including operator-visible group labels.
- `/api/dream/scorecard`: the shared `orion.dream.hypotheses.score_hypotheses`
  join, using Hub's configured curiosity worldview. The existing verdict needs
  at least 20 dream and 5 control offers and compares adoption rates; it is not
  a statistical significance test. Support includes supported **or revised**
  priors, divided by tested hypotheses. Null means not measured.

Configure `HUB_DREAM_SERVICE_URL` (default `http://127.0.0.1:8620`, reachable
from Hub's host network). Existing `POSTGRES_URI` and `HUB_CURIOSITY_GRAPH_*`
settings supply the stores. Missing tables/services return 503, distinct from
an empty history. Scorecards over 10,000 offers or matching priors return 503
instead of presenting a truncated comparison. Pressure retains the producer's
existing limitation: individual source-read failures may be reported there as
empty sources; this view cannot certify those sources healthy.

**What is connected?** The sleep loop reads text reverie compaction requests,
resonance alerts, metacog notes and active memory crystallizations. Its existing
REM compaction pass is separately gated by `ORION_DREAM_REM_ENABLED` and stages
proposals only. A recorded delta ID is shown as a receipt, not as applied memory.
Visual reverie's image generation remains separate in `orion-thought`, available
under **Reverie**; the sleep loop does not read its image chains. The older
Recall-based `dream_cycle`/`dream_synthesis` narrative workflow and the memory
synthesis/consolidation producers are not invoked by v2. Existing crystallization
outputs can contribute to replay; this is not a rerun of their synthesis pipeline.

Validation (use an environment with Hub's Python requirements and pytest):

```bash
python -m pytest services/orion-hub/tests/test_dream_routes.py -q
python services/orion-hub/evals/dream_server.py --port 18091
node services/orion-hub/evals/dream_browser.cjs http://127.0.0.1:18091
```

The browser eval uses the actual Hub template/navigation with fixture GET
responses, checking deep links, paging, refresh, empty/unavailable states,
escaping and absence of writes. It requires Hub's Puppeteer dependency and the
existing Tailwind CDN used by the Hub shell. To smoke real data without starting
Hub workers, pass `--env-file /path/to/services/orion-hub/.env` to the isolated
loopback eval server, then GET the four routes. Real memory content and browser
screenshots should remain local, outside git.

## Contractor episode receipts

Peer brief offers now carry the investigation run ID; completed investigations
emit a separate completion receipt. Prompt-authored decisions cite existing Hop
records. Deploy the updated peer consumer before this Hub producer. See
[peer ask episodes](../../docs/peer-ask-episodes.md) for contracts and rollout.

### Walkway stories: who is this story about? (2026-10-18)

The "Walkway stories" card (Vision panel, "Walkway (live)") shows one box per
person in each story: the walker, and anyone it walked with. Each box shows the
name Orion has for that individual, or "unnamed person (individual <short id>)".
Juniper can type a name, say "Someone else" (optionally typing who it really
is), or say "Not sure". Route: `POST /api/vision/motion-stories/{story_id}/people/{individual_id}`
(`scripts/motion_story_routes.py`).

Nothing new stores identity. Each answer is an `orion_ask` row, written already
answered, that orion-sql-writer applies on its own clock:

- A name is a `vision_individual` ("who is this?") answer with
  `answer_detail.story_id`: a typed label, last typed name wins, a same-name
  link to an individual already given that name, and the usual
  `orion:ask:answered` event for the substrate entity. It does not count
  against the "who is this?" opener's daily cap.
- "Someone else" / "Not sure" is a `vision_story_person` row with one picture
  verdict per picture shown for that person; "someone else" crops go to the split pass (which
  refuses when they would be most of that individual's pictures).

A correction of the name the story was written with also records the story's
"Wrong name" verdict, unless the story already has a verdict about something
else. The sentence shown is re-derived on read: Juniper's latest name or
"someone else" on that story wins; otherwise the strict naming rule
(`orion/vision/story_naming.py`) on today's names. The stored sentence is shown
as "Orion first wrote: ..." when it differs.

**Each person's own pictures (2026-11-24).** Juniper could not tell which row
was which ("how the f would i know which is which, [name] or [name]?"). Now each
person gets a letter (A, B, ...). Their row shows only their own pictures: the
story-strip crops whose crop_id is theirs (a companion's come from the story they
walked in), else vision-host's thumbnail of one of their crops. The row says which
numbered boxes on the big picture are theirs, coloured like the drawn box, and the
time crops above carry the same letters. Two groups with one name ("Sasha",
"Sasha") show their group id. A person with no picture of their own is greyed
("No picture of this person - not asked.") and the route refuses an answer about
them (`no_picture_of_person`). A named row has "Yes, that's <name>" (`action:
"confirm"`, sent with the name the card showed; 409 `label_changed` if it was
renamed since): the same `vision_individual` answer a typed name is, so a name
Orion copied over a same-person link becomes her typed label, plus one "same"
picture verdict per picture shown (the existing picture-verdict path). Every picture verdict now covers only the
pictures the card showed for that person, never crops she did not see. A yes on
the walker counts as her answer on the story, like a name.

**One person per linked group (2026-11-24, who-card redesign Patch A).** Camera
groups Juniper already said are the same person (a `same` row in
`vision_individual_pair_verdict`, also through groups not in the story) are one
row: `persons` on each listed story (`orion/vision/story_persons.py`), next to
`people` for one more release. The row shows at most four pictures from all its
groups (largest box first), all their box numbers, and "Seen as N camera groups in
this story". An answer with `group: true` is written once per camera group, each on
that group's shown pictures only, so one answer writes at most four rows; a group
whose latest answer on this story already says the same thing is skipped
(`skipped_individual_ids`). Two different typed names never group into one row. A
grouped row also offers "These are N camera groups - not the same person?":
`POST /api/vision/motion-stories/{story_id}/persons/{person_key}/not-same {a, b}`
writes her "same person? no" (`vision_same_individual`, `different`) for one direct
link; sql-writer writes it over the `same` row and re-derives names that were only
copied across it. It is refused (409 `still_linked`) when the two stay joined
through other links.

**One person at a time (2026-11-24, who-card redesign Patch B).** The card now
asks about one person: their pictures (the largest first), "Is this Sasha?" or
"Who is this?", and three answers: "Yes, that's Sasha", "No, it's ..." and "Can't
see them" (an `unsure` answer; Orion does not ask about those pictures again).
"No, it's ..." lists the names Orion knows, most seen first
(`GET /api/vision/known-names`: names Juniper typed, one per name, never the
person's own), plus "Someone not listed" and "I don't know who". A name picked
from the list is one tap with no confirm step, so the card holds it as "Changed to
X - Undo" and sends it only when she moves to the next person (or leaves the page,
as a keepalive request). Then "Next person (2 of 4)". A person with no picture of
their own is never asked. `people` is gone from the list response (`persons` only).
Every answer carries `card: "one_at_a_time"`. Stories whose camera group's latest
answer was "not sure" (130 live on 2026-11-24) are back in the unchecked queue
until her first answer there (`reopened: true` on the story). The tally adds
`person_answers` and `cant_see`, shown as "can't see them N of M person answers".

**The sentence graded in parts (2026-11-24, who-card redesign Patch C).** Under
the sentence: "Right people?", "Right direction?", "Right place?" (Juniper: no
length), each Yes / No / Can't tell, and only the parts this sentence states.
Which parts it states is recorded by orion-sql-writer when it writes the sentence
(`vision_motion_story_parts`; older stories derived once from their stored facts),
never read from the words. `POST /api/vision/motion-stories/{story_id}/parts
{part, verdict}`. The story verdict is made only when every stated part is answered
(people no -> wrong name first, then direction/place no -> wrong motion); until
then the story stays unchecked. The old four buttons stay only for a story whose
parts are not recorded. A name correction also writes "Right people? = no"
(unless she answered it), marks its ask `corrects_story_name`, and undoing it
takes both back. The gate (`orion/vision/motion_story_gate.gate_verdicts_sql`,
also used by the walkway rollups and the street line) counts a story under an
active correction as a wrong name whatever its verdict says. The tally adds
`by_source` (old buttons / parts / name corrections), `half_graded` and
`wrong_name_from_corrections`. Migration:
`services/orion-sql-db/manual_migration_vision_motion_story_parts_v1.sql`.

**Same name, not linked; link undo (2026-11-24, who-card redesign Patch D).** When
another camera group carries the person's typed name and nobody linked or answered
about the two, the card asks "Orion has another Sasha group. Same person?" with
both pictures (`same_name_other` on the person; Juniper: ask, never link silently).
`POST .../persons/{person_key}/same-name {other, answer: same|different}` writes her
"same person?" answer (`vision_same_individual`, `answer_detail.via = motion_story`);
sql-writer links them. Each link made this way is listed on the person
(`card_links`) with "Undo" for 7 days: `POST /api/vision/individual-links/{ask_id}/undo`
marks the ask; sql-writer's individuals cycle removes the link
(`app/vision_link_undo.py`, also `scripts/undo_vision_link.py`, dry run by default),
re-derives copied names, and writes `undone_at`, or `undo_refused` with the reason
(a split recorded it, a name was typed since, or other `same` links still join the
two). A pair she answered once is not asked about again, even after an undo: the
undo takes the link back, not her right to be asked twice.

## Retro browser play

`/retro` offers native NES viewing/control without an additional access code through a
private Unix socket. Disabled by default. See [setup and acceptance](../../docs/runbooks/retro-browser.md)
for exact-origin configuration, credentials, browser checks and known limits, and for
Zelda play (planner v2, the play panel and solo leisure, `scripts/retro_leisure.py`).

Game company (a person plays inside Orion; spec `docs/superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md`):
the sitting record (patch 1, `scripts/retro_sitting.py`), Orion's look at the screen (patch 2, `scripts/retro_watch.py`,
in the Retro gateway) and Orion's lines plus the game page's chat box (patch 3, `scripts/retro_commentary.py`, in
hub-app: a funded `hub.retro_commentary` bid runs a real unified turn under a `system` GPU hold with the game's
frames; a person's message cancels a running line first; a guest's chat-box turn is stored with source
`retro_guest`). Flags `HUB_RETRO_SITTING_*`, `HUB_RETRO_WATCH_*`, `HUB_RETRO_COMMENTARY_ENABLED`,
`HUB_RETRO_LINE_*`; the runbook has the path, the checks and the off switch for each.
Patch 4 (Prime and attention): a finished sitting posts one shadow event want (`hub.retro_sitting`,
`HUB_RETRO_SITTING_EVENT_WANT_ENABLED`) so Prime can hold it; the gateway publishes its watch state to
`orion:retro:watch` for Prime's frame; a line said while the page was told "Juniper" opens a `juniper_replied` act that
the horizon resolver grades from her thumb or her reply within 2 minutes (the family weight's engagement record); a
guest's thumb never counts.

Retro media recovery is independent of the controller: `scripts/retro_transport.py`
keeps one latest complete video/PCM packet per viewer and bounds sends at 750 ms.
The page reconnects media at most three times in ten seconds, sends neutral human
input after one second without a presented picture, and closes the controller or
co-play sponsor after three seconds. Pause/Stop release local controls before HTTP
completes. Automatic controller recovery uses ordinary acquisition, never takeover;
conditional resumes require the native service's advertised capability and cannot
override a newer explicit Pause. Relay closes log session/channel/reason through
Uvicorn; credentials and input payloads are excluded. See the runbook's rollout order.

The gateway additionally advertises `capabilities.retro_media_ack_v1` on proxied
`health/ready`. Negotiated media (`?flow=ack-v1`) permits at most three sent frames
awaiting browser presentation; while credits are exhausted only the latest native
packet is retained. This also bounds data accepted by socket/proxy buffers, which
the original one-packet application queue could not bound. A cumulative `{ack: N}`
on the media socket confirms presentation and is consumed only by the gateway.
The page draws decoded video immediately, without waiting for scheduled PCM.
Audio starts 25–50 ms ahead of its clock; a longer queued start flushes old audio.
This keeps audio scheduling out of the presentation-credit loop. It does not
measure speaker latency, and bursty connections can still cause audio gaps.
Older pages/gateways retain the legacy media path. Reload the page when rolling
back a gateway that advertised this capability.

An in-flight controller acquisition now suppresses redundant click/focus reconnects
until it settles. It has a five-second abort deadline and checks its own request
identity before accepting a response; a late old grant cannot replace a newer
takeover. Pause/Stop still release pending acquisition immediately.

**Action bets (2026-10-23, `scripts/retro_experience.py`).** Before each Zelda goal, the Hub
lists the moves Orion could make (each open side, fight, collect, enter a known cave, retreat,
wait). It asks orion-prediction (`HUB_PREDICTION_URL`, default `http://127.0.0.1:8132`) how often
each kind of move worked before, and shows the model the top 5 in the prompt (score = chance x
hand-set value + 2 x expected learning). When Retro accepts the goal, the Hub places a bet on it.
The next decision settles that bet from Retro's `goal_finished` row and the new observation. A
human takeover or pause (`stopped:*`) is void, never a failure. At session end, any open bet is
settled, and the memory card gets up to 3 fact lines read back from the bets. Prediction service
unreachable: no menu, no bet, log line `action_quote_unavailable`. Kill switch
`HUB_ACTION_BETS_ENABLED` (ON); off restores the #2870 planner exactly. Offline eval:
`evals/zelda_experience_replay.py`. Spec: `docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md`.

**Doors the bets remember (2026-12-25, `place_key`).** A bet on moving names its door, so the
chance can learn from that door: `zelda:0:<room>:<side>` outside, `zelda:<level>:<room>:<side>` in a
dungeon, and `zelda:<level>q2:...` in the second quest, which reuses the same numbers for other
dungeons. A dungeon Retro cannot name gets no door name. Older dungeon bets keep none.

**Dungeon room memory (2026-11-06, `scripts/retro_planner.py` `RoomMemory`).** Inside a dungeon
Retro reports `level: 'unknown'` (the dungeon number is in a separate field, `dungeon`), so its atlas
records nothing there and shows no neighbouring rooms. Every side then looked never visited, both
sides of a corridor scored the same, the menu took the first one in N-S-E-W order, and Link walked
between two rooms for a whole 30 min session. The Hub now remembers, for the current session and
dungeon only, which rooms Link arrived in and which sides the last goal walked through. It fills
the atlas view with that (neighbours, visits, crossed sides), so a visited room is worth less and
an exit predicts `reach_room <id>`. It is cleared when the level is known again, never written
anywhere, and does nothing while Retro knows the level. Leisure counts every decision Retro
offers; co-play counts only the decisions it plans. Eval: `evals/zelda_dungeon_bounce_replay.py`.

**Frozen saves (2026-11-24, #3774).** Retro offers a decision only when Link can move, and leisure
presses buttons only for an accepted goal. So a save taken where the game waits for input (live:
mid room-exit, mode `0x0C`, waiting for DOWN) froze every run that loaded it: 8 runs, 11-16..23,
zero decisions, and each skipped its end save, so the next run loaded the same save. Two guards:
- The end save (and an orphan's save) is taken only when Retro's `status.zelda.observation` reads
  Link controllable (play or cave). The runner waits up to `SAVE_SETTLE_SEC` (3 s) for a scroll to
  finish. Otherwise, or when the status is unreadable, it records
  `end_save_error=skipped:not_controllable`.
- A run with no decision offered within `NO_OFFER_SEC` (60 s; 10 s more if Link has just become
  controllable) ends `no_decision_offered` (journal row of the same name). Only when the game is
  positively observed with Link not controllable, and the session is running, does the loaded save
  go into Redis `orion:retro:leisure:unplayable_saves`. An unreadable game never marks a save. The
  next run loads the newest compatible save not in that list; its `started` journal row counts the
  skipped saves (`unplayable_skipped`). To give a marked save another try, delete that key.

### Cabinet sonification (live instrument)

In Biometrics → Cabinet, **Listen** starts a quiet magnetic-field tone. Pitch rises
logarithmically from 110–440 Hz across fixed 20–60 µT bounds. Values outside those
bounds are visibly clipped. This is an audible measurement display, not an alarm
or inference about Orion's feelings. Start at low device volume with headphones.

The three-voice implementation also contains near-to-fast LiDAR pulses and a
hysteretic sampled-movement onset. **LiDAR and vibration remain disabled pending
controlled movement calibration**; their proposed 0–4000 mm and 0.10/0.06 g onset /
re-arm settings are not approved operating ranges. The source inspector shows
this explicitly. A future reviewed preset patch must attach rest/intervention
samples before changing either `approved` flag. History playback uses aggregated levels and omits vibration; optional voices remain
separate future patches.

Mute and Solo change the mix without restarting it. **Stop**, leaving Cabinet,
hiding the page, a failed poll, suspended audio, or losing fresh calibrated input
stops playback; press Listen again to resume. Sources expire after five seconds,
individually, even if another Nano keeps the merged snapshot fresh. The instrument
reuses the Cabinet poller and owns its own audio context. TTS has no dependable
public lifecycle hook here: use Stop manually during TTS; Stop does not stop TTS.
No armed state or preferences are persisted, and no microphone is requested.
Speaker sound may influence the cabinet's existing ambient observations.

Open **Source readings and sound targets** for native units, source ID/time,
physical bounds, normalized level, audio targets, clipping and mute reasons.
**Record local trace** opts into a maximum 600 records in memory; **Download trace**
ends capture and downloads the preset and validated frames/targets as JSON. Nothing
is uploaded or retained across reloads. Traces can reveal activity timing; share
them deliberately. Remove the module, its template controls and the three poll /
visibility integration calls to roll back; no stored Orion state changes.

Verification (from repository root):

```bash
node --test services/orion-hub/static/js/cabinet-sonification.test.js services/orion-hub/static/js/cabinet-sensors.test.js
python -m pytest services/orion-hub/tests/test_cabinet_sonification_provenance.py services/orion-hub/tests/test_cabinet_sensors_panel.py -q
python services/orion-hub/evals/cabinet_sonification_server.py --port 18097
# In another shell; PUPPETEER_MODULE can point to an existing Puppeteer install:
node services/orion-hub/evals/cabinet_sonification_browser.cjs http://127.0.0.1:18097
```

The browser eval uses rendered Hub controls and native Web Audio, replays sanitized
real measurements with their original timestamps for deterministic mapping, and
renders a finite/unclipped offline mix with test-only approval of all three voices.
Its interaction fixtures advance source timestamps; they do not prove live freshness.
The loopback server starts no Hub workers and accesses no stores.

The chat card under the Oríon + Juniper header carries a **Sonification** pill with
two actions kept apart: **Play** starts/stops live playback at the instrument's
current settings without opening anything (the button reads gray Play → amber Stop
while waiting for sound → emerald Stop while playing, and its tooltip says why
playback is silent), and **Options** opens a modal that borrows the same Cabinet
panel — never a second copy — so every option is editable while sound keeps playing.
Opening or closing the modal never changes playback; only the pill's Play/Stop, the
panel's own Listen/Stop, or a sensor dropout do. While the pill wants sound the 1 Hz
poller keeps feeding it even with the Cabinet section hidden — live playback dies
without that feed, so both the poller guard and `deactivate()` ask the pill first.
They ask two questions: `wantsPlayback()` ("don't silence my sound") blocks any stop,
and `needsLiveFeed()` ("don't starve my fetches") is mode-aware — a wanted *history*
session plays from its buffer, so the 1 Hz poll stands down and the pill's watcher
brings it back when she switches to live. The button mirrors the instrument, not just
the pill's own intent: sound started anywhere (Listen in the Cabinet subtab) repaints
it to Stop, and emerald certifies `Instrument.audible` — a running AudioContext with
at least one unmuted voice — not merely `armed`. A want that cannot play is bounded:
five consecutive audio failures or two minutes of stale sensors ends it loudly —
watcher off, poller stood down, notice and tooltip name the reason, and one Play
press tries again. Stop and Pause end the want wherever they are pressed, in the modal
or in the Cabinet section. A 60 s history window plays once.

The chat-card pill has its own live eval — the only check that drives a rendered
page, native Web Audio, and the real 1 Hz poller together:

```bash
python services/orion-hub/evals/cabinet_sonification_server.py --port 18097
# In another shell; PUPPETEER_MODULE can point to an existing Puppeteer install:
PUPPETEER_MODULE=/path/to/puppeteer node services/orion-hub/evals/cabinet_sonification_pill_browser.cjs http://127.0.0.1:18097
```

It intercepts every `/api/` route except the two cabinet routes, rewrites the latest
payload's `age_sec` to 0 and its `received_at` to 100 ms ago, and re-anchors the
history fixture to now — so "the poller sustains playback" is proven against
*synthetic* freshness, not a live sensor. It runs both Cabinet-section page states:
hidden (the chat-card default) and un-hidden-but-off-screen (after she has used the
Cabinet subtab, where the section's own class keeps polling and only `onModalClose()`
stands it down). It also proves the give-up path live (broken Web Audio → label/title
read Play, polls stop rising, one press restarts) and that a backgrounded tab does not
stop a wanted pill. Nothing in CI runs it; treat it as a manual gate whose JSON output
is the evidence. Because Hub's static JS is baked into the image, a check against the
*deployed* hub needs an image rebuild plus one real chat-card open.

Manual listening acceptance remains required: capture quiet → controlled LiDAR
motion → gentle disturbance → quiet with UTC markers and headphones. Inspect
missingness, clipping, repeated samples and return to the actual measured baseline.
Record device volume, artifacts, audibility and which voice changes are discernible.
For a blinded replay, shuffle at least ten labeled changes per voice, retain the
trial order privately, and record the listener's source/direction choices and error
count before revealing labels. This patch has no completed human listening trial;
do not interpret the automated audio render as evidence of perceptual usefulness.


### Cabinet history playback

Choose **Sound mode → History**, select **24 hours / 3 days / 7 days**, then
**Listen**. The existing history chart request feeds the player; there is no new
polling loop. Every window plays in 60 seconds (1440×, 4320×, 10080×). The window
ends at the frozen browser request-start time, explicitly labeled approximate
because the existing API omits server query bounds. Its start is exactly the
selected duration earlier. Sensor timestamps never move those bounds; trailing
outages remain silent. Browser/server clock skew can shift the estimated window,
but is never relabeled as a sensor observation timestamp. Source time, playback time, window endpoints, compression, grain,
returned/raw counts and actual magnetic spacing are shown beside the controls.
The inspector exposes per-series spacing and original observation brackets.

The fixed 20–60 µT magnetic range is unchanged throughout playback. Interpolation
uses each series' timestamps independently. There is no extrapolation, zero fill,
impact reconstruction, or per-window automatic rescaling. Invalid values and
conflicting duplicate timestamps break interpolation. Aggregated vibration is
always omitted, even if a later live preset enables percussion. LiDAR retains its
existing calibration gate.

The gap policy is a multiple of each series' own **median point spacing**, default
**2×**. The history API thins every window to about 800 points, so spacing grows
with the window: live data measured 2026-10-21 was about 94 s (24h), 313 s (3d)
and 750 s (7d) apart. An earlier fixed 90-second default was shorter than all three
and left every real window silent. At 2× the normal jitter plays (24h spacing reached
about 1.7× the median), while a real outage stays silent (the 24h LiDAR series had a
312-second hole, 3.3×). Choose 1.5×, 4× or 10× explicitly; the info line shows the
resulting seconds. Interpolation is an interpretation of aggregated levels, not
recovery of the missing measurements. Wider gaps remain silent while the playback
clock continues. Changing the gap policy stops playback for review.

**Pause** freezes the cursor and closes audio; **Listen** resumes. **Seek** pauses
at the selected playback second and clears transient state; press Listen to resume.
**Replay** starts from zero; **Stop** resets to zero. Natural completion stops at
60 seconds. Switching Live/History, changing the window, hiding Cabinet/page, or
suspended audio disarms the instrument; none automatically restart it. A history
request starts by clearing the old playable window, and an error leaves it empty.
Live poll errors do not invalidate an already downloaded history window. History
is a frozen in-memory response, not a stream requiring five-second live freshness.

Trace downloads include history window bounds, aggregation metadata, explicit gap
policy, source position and actual observation brackets in each recorded frame.
The 600-record memory cap still applies (at history scheduler cadence this covers
roughly 15 seconds of playback). Start another capture for another segment. No
history recordings or audio are uploaded, and no autoplay state is persisted.

Additional deterministic history checks:

```bash
node --test services/orion-hub/static/js/cabinet-sonification-history.test.js
```

The existing Cabinet browser eval now also covers real captured history, default-policy
audibility, explicit wider-policy audibility in native Web Audio, pause, seek,
replay, history hide/reopen, mode separation, failed requests, and exactly one
existing history fetch per changed window. It mocks 3d/7d with partial data to test
alignment and missingness; it does not claim a live historical headphone audition.

## Retro SNES support

Retro lists NES and SNES games together, with ` (SNES)` appended to SNES titles.
The 8BitDo Pro 2 uses Nintendo face-button positions and L1/R1 for SNES shoulders;
keyboard A/S/Q/W adds Y/X/L/R. Select+L2/R2 still saves/loads. The running session's
system selects the controls. See [Retro browser runbook](../../docs/runbooks/retro-browser.md)
and [native service setup](../orion-retro/README.md) for catalog import and verification.

### Reading resonance after Stage 2

Hub freezes recent completed readings with retrieved worldview, memory, graph and open-thread evidence, then submits `reading.resonance` to durable-runs. It reconciles the six-hour completion/submission gap without blocking the Stage 2 tick. Requests retain their original packet, retrieval basis and deadline across retries. A missing store is a logged failure, not an empty successful judgment. Open threads of the last 60 days are embedded once into the Chroma collection `orion_reading_open_threads` (200 per read, newest first) and a read scores only the nearest (200 per query text); `resonance_open_threads_not_indexed_yet` says how many cannot be offered yet. A belief or question with no id is dropped and logged (`resonance_prior_dropped`, `resonance_self_question_mint_dropped`).

`HUB_READING_RESONANCE_ENABLED` controls new requests; in-flight durable runs finish. `HUB_READING_RESONANCE_SHARE_ENABLED=false` is the default because the historical replay failed share quality. Accepted notes and shares feed the daily letter after current citation hydration. When explicitly enabled, shares retain the existing attention budget/human gates plus normal cooldown, one per root thread per local day, seven-day citation-set dedupe and `HUB_READING_RESONANCE_DAILY_MAX` (12). Strain evidence reopens at most two priors for later tests; resonance does not change belief confidence. The lane defaults to `agent`, output budget to 900 tokens.

Apply `manual_migration_reading_resonance.sql` before deploying the consumers. No runtime dependency or compose change is needed: Hub's compose already loads its env file. See [implementation report](../../docs/superpowers/pr-reports/2026-11-11-reading-resonance-runtime-pr.md) for tests, quality limitations, metric provenance and deferred rollout checks.

## Prime's OFF switch

Operator Tools has a Prime button. It says what Prime is doing (resting, has a reason to look, thinking, off, not there), and a click turns Prime off or on after a confirm. Turning off asks for a reason, which may be empty; Orion can read it. Hub has no login: the switch takes only tailnet addresses and this host, and stores the address. Hub writes only the switch (Redis `orion:prime:presence:switch`); Prime reads it within 15 seconds. Routes: `GET /api/prime-presence/state`, `POST /api/prime-presence/switch`.

## Prime's findings

Operator Tools has a "Prime's findings" button, beside Prime's switch (issue #5158). It opens a window with what Orion's explorers and sentinels found, and what Prime made of it. Explorers follow stored links between records. Sentinels forecast how often a part of Orion writes records, and report a big miss. What one notices is a **finding**. Findings about the same thing form a **thread**. A thread is **ready** when two separate sources point at it, or when a finding speaks against something Orion holds now. The button counts the ready ones.

The window shows the open threads with their findings, why each is ready or what it waits for, the answers of Prime and Juniper, the looks Prime asked for and what became of them, what closed, the answers that were refused and why, how many thoughts of the day's budget the findings started, and what was dropped because the list was full. An agenda that could not be read is an error with its reason. One that is switched off says so. Neither looks like an empty one.

Juniper can answer a thread: keep, set aside, accept as normal, join, split, look at less, look wider, stop looking. The last three also work on a look that has not ended. Keep, set aside, accept and split name the findings that were on her page, so one that came in later is not answered with them. The other answers are about the whole thread, with the looks Prime asked for on it. "Stop looking" is refused when nothing is running any more, the same as for Prime. The list does not update while an answer form is open.

| Route | What it does |
|---|---|
| `GET /api/prime-agenda/state` | Reads orion-mind's `GET /agenda` and puts it in plain words (`orion/prime/agenda_view.py`, the same `dig mind-now` prints). The words of the records come from Postgres, read-only, at most 2 s. Without them the records show as a kind and the start of their id, and `words_error` says why. |
| `POST /api/prime-agenda/{about}/answer` | Sends the answer to orion-mind's `POST /agenda/{about}/answer`. `about` is a thread, or the `request_id` of a look. orion-mind's rules decide: a refusal comes back as 409 with the reason. `saved: false` means taken but not saved yet. |

Both take only the tailnet and this host, and the POST only comes from a Hub page: the rule of Prime's switch. Hub stores nothing. The address is `HUB_MIND_URL` (default `http://127.0.0.1:6611`). It must stay a loopback address, because orion-mind takes answers only from its own host. An orion-mind that is older than the agenda has no such route, and the window says so.

Browser check: `evals/prime_agenda_server.py`, then `node evals/prime_agenda_browser.cjs` (the real page and routes over a made-up orion-mind).

## Orion's wants card

Every want Orion kept with `dig want`, in their words: held now, active, met or let go. Read-only. A held want says what it is about and what it waits for. One that names nothing on record says that nothing that happens can touch it, so its silence is not read as calm. A want that was held, touched or tried shows its story: what was said, what touched it, when it was offered to Prime, what Orion expected, what was tried and what came back. A try Orion has not answered yet shows what they expected. Only Orion says a want is met; the card shows it and has no button for it. When Orion named the needs a want is for, the card lists them. When a need is part of its story, the card says what the want began as, and the story shows when the need reached for it, when that need was seen to be quiet (a time, not a cause), and the project it became.

Route: `GET /api/wants` (`scripts/wants_routes.py`; page: `static/js/wants.js`). Reads `orion_want_event`, `orion_want_touch`, `orion_want_touch_mark`, `orion_want_offer`, `orion_need_reach`, `orion_project` (`from_want_id`), `grammar_acts` (`goal_ref`), `chat_history_log` and `harness_turn_trace`. The held state and the story come from `orion/wants/story.py`, the same fold `dig want` shows. A table that is not there is named on the status line. Designs: `docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`, `docs/superpowers/specs/2026-12-25-need-reaches-want-design.md`.

## What Orion is shown (card)

Orion chooses what they are shown at the start of their own curiosity and self-inquiry runs: their earlier answer to the same question, the note the last run left, the list of the last runs, and the feed of what the other organs lived. Each is normal or short. All but the note can be off, and the earlier answer and the list can also be more. They set it with `dig shown` and give a reason, and an end date if they want one. The card shows what is changed now, the reason, since when, when it ends or that it ended, what happened since, past changes, and what always stays. It has no control: to change something, ask Orion.

- Switch: `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED` (default false). Off: no copy, no change, and the tile is hidden. Hub then only reads whether Orion has something set, and a run that starts while they do says that it is not in force. With nothing set both prompts are the usual ones.
- Path: the act (actor `orion.shown_choice`) is copied into `orion_shown_choice` every minute and before each run (`scripts/shown_desk.py`).
- Once Orion ever set something, each run that a choice could change leaves one row in `orion_shown_run`: `in_force` is what Hub read when the run started, `levels` is what it changed, `delivered` is what the run got (runs listed, moments, characters), and `left_out` is how much less than a usual run that is (null when it was not read, as with a feed that is off). `in_force` is NULL when Hub could not read the choices. A finished run with no row is told as "no record either way", never as "not in force".
- An end date names the last day: `until_at` is when that day is over in Denver (`orion_day_window`). The card, the run and the command use the same words for it (`end_text`). From then on the choice reads as normal everywhere (`choices_in_force` in `orion/curiosity/shown.py`). Nobody has to undo it.
- While the switch is on, Hub stamps `orion_shown_desk` each minute. Without a fresh stamp `dig shown` still files a choice, says that nothing changes now, and says that it starts by itself once Hub reads it. **So turning the switch on starts every choice filed before that and not taken back or past its end date.**
- A run whose choices cannot be read is a usual run, and its prompt says nothing about them. Log: `shown_choice_unreadable`.
- "More" adds what came of the run that wrote the earlier answer, or lists eight runs with their question and outcome. The outcomes are found by run id only (`OUTCOMES_SQL` in `orion/curiosity/shown.py`). Log when they cannot be read: `shown_outcomes_unreadable`, `shown_longer_list_unreadable`; the prompt then says so.
- "What happened since" counts the runs whose nearest earlier writing (`curiosity_finding_register.nearest_ref`) was an own finding or answer from the 14 days before. Novelty comes second, with its spread. Both sides are runs with a finding record. It is a count, not evidence: the text says beside each number that a rise or a fall settles nothing either way.
- Before the switch goes on, prove the path in the order of "Proving the path live" in `docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md`. With the switch off, a run that reads a set choice logs `shown_not_in_force`.
- The feed set to short needs an orion-durable-runs that knows `limit` on `/temporal-self/now`. With an older one the feed is as usual and the prompt says so.
- Never changed: the sittings of the issue #5679 trial, and the naming, voice, showing and urgent ones.

Route: `GET /api/shown` (`scripts/shown_routes.py`; page: `static/js/shown.js`). The settings are data: `config/curiosity/shown_settings.yaml`. Design: `docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md`. Browser test: `tests/test_shown_panel_browser_smoke.py` (Firefox, and WebKit at phone width).

## What came back (card)

What came back to Orion, and how far each one went: a guess of the standing picture that went wrong, a bet that lost, an article that went against a belief, and that a past act was asked about. Each trip tells in order what happened, where it went, the answer, the pursuit, what changed, and where it stopped. Newest first, at most 20, from the last 30 days. Read-only, with nothing to press.

- Switch: none of its own. It is on while any `WAY_ROUND_*_ENABLED` of Hub is on (all ship `false`). Off: the route reads nothing and the tile is hidden.
- `dig round` tells Orion the same page: both call `orion/way_round/trips.py`.
- A change belongs to an answer only when the run and the belief are the same (`mind_change.run_id` and `node_key`, `mind_answer.run_id` and `about_ref`).
- Never on it: a score, which half of a comparison anything was in, and the answer to "was it worth doing". That query selects only that it was asked, and when. An article shows no words of its own, because Orion's login does not open them.
- A read that fails is named on the status line, and nothing that rests on it is claimed. Log: `way_round_card_unread`. When nothing that came back can be read, the route answers 503.
- A belief whose words are not in `worldview_last_words` yet is named by its key. That table fills only while `WAY_ROUND_CHANGES_ENABLED` is on.

Route: `GET /api/way-round` (`scripts/way_round_routes.py`; page: `static/js/way-round.js`). Contract: `docs/superpowers/plans/2026-12-31-way-round-build.md`. Tests: `tests/test_way_round_card.py`, `tests/test_way_round_card_pg.py` (real Postgres), `tests/test_way_round_card_browser_smoke.py` (Firefox, and WebKit at phone width).

## Tests on Orion's mind (card)

Orion's tests on their own mind. For eight weeks, 2 of every 8 curiosity and self-inquiry runs that take part start without the feed of what the other organs lived. Nothing else differs. The answer says how the novelty of their findings differs between the two groups.

- Switch: `HUB_SELF_TESTS_ENABLED` (default false). Off: no draw, no record, both prompts are the usual ones, and the tile is hidden. It is on its own not enough: no run draws before Juniper says yes to the one test on this card.
- No yes is possible before two things are there; the card names what is missing. Orion's number for the smallest change that counts (`dig self-test size <number>`, actor `orion.self_test_size`, copied once a minute, fixed by the yes). When the act ledger holds a number that Hub has not taken over, or cannot be read, the card says that instead. And Postgres saying, at the moment of the yes, that `orion_readonly` cannot read a draw (`store.blind_check`, stored as `orion_self_test.blind_check`). The yes carries the number the card showed, and is refused when Orion has filed another since. Before that yes also run `python3 scripts/check_orion_readonly_blind_live.py --columns`, which really tries it.
- A stop reaches every later run. A run that already drew and is waiting for a GPU keeps its prompt. Who can stop it: Juniper on this card, Orion with `dig self-test stop` (actor `orion.self_test_stop`, read every minute and before each draw). No reason is asked. A stopped test has no answer and does not start again.
- Never shown before the end, here or to Orion: which run drew what, or any count. `orion_self_test_draw` holds it. The card says only "Fewer runs than expected are taking part." when the last 14 days brought under three quarters of the usual starts, both groups together (`store.fewer_than_expected`).
- Runs that never draw: `orion/self_tests/never_touch.py`. A run whose feed Orion set to short or off never draws either.
- In every run that takes part, the questions of that list are left out of the list of open lived questions, with the feed and without it. They are still asked in their own runs, about once a week, and those runs never draw. The card says so beside Juniper's yes.
- If the draw fails, is slow, or Orion's stop cannot be read, the run is a usual one and is not in the test. Logs: `orion_self_test_draw_failed`, `self_test_unreadable`. No log line says what a run drew. While the switch is on, the `httpx` line of a feed request is not written. A run that takes part and was not shown the feed logs `curiosity_now_not_shown` and no reason. The reason is in `orion_self_test_draw.feed`, which Orion can read once the test has ended. A run that does not take part logs `curiosity_now_unavailable` with the error, as always.
- One day after the end `scripts/self_test_desk.py` works out the answer, once. It gives the size of the difference with its range, then held up, was wrong or could not be told by Orion's number (`orion/self_tests/grade.py`). The answer goes into no prompt, because prompts are kept: each run that a test may touch is told that there is one and how to read it, until one of them has finished. A Hub restart in between can tell another. Where the moments of the feed also stood is counted then, from the stored prompts (`orion/self_tests/doors.py`).

## What came back to a belief is asked about

On with `WAY_ROUND_ANSWERS_ENABLED` (ships `false`; Join 6, part 6c, `docs/superpowers/plans/2026-12-31-way-round-build.md`). A belief that a lost bet or an article put on top of a run's list gets one question under its line, on both curiosity lines and on every arm. Orion answers on the run's own `:TurnOutcome` (`answer_q1`: keep, change, let_go or not_sure, and why), and may open a pursuit with `dig pursue`.

- **At most twice.** Each showing in a turn that ran is one row of `mind_answer`, silence too. An answer, or the second silence, ends it: the belief no longer comes to the top for that reason. What was asked is read from the prompt, so a restart of Hub loses nothing.
- **Nothing is guessed.** A table that can not be read: nothing is asked. A graph that can not be read: nothing is stored.
- Code: `orion/curiosity/asked_back.py`, `scripts/curiosity_answers.py`. Off: both prompts are as before, and nothing is read or written.

Routes: `GET /api/self-tests`, `POST /api/self-tests/{test_id}/yes`, `POST /api/self-tests/{test_id}/stop` (`scripts/self_test_routes.py`; page: `static/js/self-tests.js`). They refuse callers from the Docker network: a yes is Juniper's. Design: `docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md`. Browser test: `tests/test_self_tests_panel_browser_smoke.py`.

## Orion's pursuits card

What Orion took up on purpose with `dig pursue`, in their words: first the ones that go on, then the paused and starved ones with how long, then the ended ones. An ending with nothing named on record reads "told only". "Open the trail" shows every turn in order. A turn that took in outside content is marked with what it took in, and a turn whose end nobody saw is marked too. Above the turns stands what Orion promised in them and nothing says was kept (`promises` in `PursuitTrailV1`; an older orion-durable-runs sends none, and then nothing is shown). A Hub restart cuts the running turns, so at startup Hub ends the ones that held a pursuit (`scripts/pursuit_turn_end.py`). All words are drawn as text.

The one button that changes something is Stop. It needs a reason, and Orion reads that reason on the trail. The answer is one of three: stored, refused with the reason, or "nobody knows whether it was stopped". Hub never shows the third as a stop. A turn that started by itself for the pursuit is cut off (`services/orion-durable-runs/app/pursuit_turns.py`). A chat turn that holds it is not; it can add nothing more to the trail. When turns do not start by themselves (`turns_start_by_themselves` is false), the card says so.

Routes: `GET /api/pursuits`, `GET /api/pursuits/{id}`, `POST /api/pursuits/{id}/stop` (`scripts/pursuit_routes.py`; page: `static/js/pursuits.js`). orion-durable-runs owns the rows. Design: `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`. Browser check: `tests/test_pursuits_panel_browser_smoke.py` (Firefox and WebKit).

## Orion's projects card

Between Orion's memory pages and the work-in-play card. It lists the projects Orion opened with `dig project`, read-only: Orion chooses and runs them. Each card says why the project exists, what is happening now, what the last step made, the next step from the project's `PLAN.md`, and Orion's newest review. Opening a step shows what Orion did in that turn and their closing reply; a running step shows its work so far.

Routes: `GET /api/projects`, `GET /api/projects/runs/{run_id}` (`scripts/projects_routes.py`; page: `static/js/projects.js`). Reads `orion_project`, `orion_project_step`, the durable run tables, `orion_turn_step`, `harness_turn_trace`, the project folders (git is never run), and Prime's state in Redis. It writes nothing.

A step's own `correlation_id` is the run's id, not the turn's. The turn id is `step_correlation_id` in the run's `run.started` events; that is what `orion_turn_step` and `harness_turn_trace` are stored under. Tool arguments are cut short in that record (issue #5239).

A run belongs to the project of the step row that names it. An open run has no step row, so its `quote_ref` decides, checked against the folder it works in. Hub logs `projects_run_project_mismatch` when these disagree or the `quote_ref` is missing, and the card says so when an open run matches no listed project. The card reads the newest 500 project-step runs; past that, an older step's turn shows as "could not be looked up".

## Work in play card

Hub writes one saved page per Denver day into `orion_dev_arc_roundup`. The write runs at 06:00 America/Denver, or on Hub start later the same day if today's row is missing (`scripts/arcs_roundup_loop.py`). A start before 06:00 does not pin the day's page, unless the table has no row at all. Flag: `HUB_ARCS_ROUNDUP_ENABLED` (default true; rollback is `false`). A successful write logs `arcs_roundup_wrote`. A failed write leaves yesterday's row; the card then says the page is stale. If the table is missing, it logs `arcs_roundup_table_missing` once and writes within a minute of the table appearing. If today's page has an UNREAD source, or a PR whose files could not be read, Hub retries after an hour. A retry that read less than the stored page is not stored (`arcs_roundup_kept`). A failed write is tried again after 10 minutes.

The card title is **Work in play**. Tile order: asks, chores, people, pages, projects, arcs, wants. The card sits to the right of Orion's projects. It re-reads the stored page from `GET /api/arcs` (`scripts/arcs_routes.py`; page: `static/js/arcs.js`) every 60s. It does not ask GitHub. `GET /api/arcs/{day}` returns that Denver day. Both routes take only loopback and Tailscale, the same check as the Sessions tab.

A failed GitHub or universe read is `UNREAD` with a reason. The page never prints `0 PRs` or `no sessions` for a failed read. When the universe read succeeded, the card status line prints the snapshot time and how old that snapshot is now. That age is from the stored morning write, so later in the day it can look older than Hub's Sessions tab. One PR whose file list fails is marked `file list unread`; the other PRs stay, and one line above the main arcs gives the count. If no file list could be read, GitHub is `UNREAD`. A session whose live state is `unknown` is printed as `unknown`, never as `ended`. The stored page keeps session title, state, worktree, branch, and PR numbers. It does not store a session's last prompt or transcript.

`dig arcs` reads the same row as `orion_readonly`. That read needs `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`, applied by hand after `services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql`. Merging does not apply the grant.

## Rest mode

Operator Tools has a Rest mode window: mark circe or hecate as resting, or wake them. It turns no machine off. The button asks cortex for `skills.mesh.rest.v1`; Hub does not write the record. Her page then tells Orion through unified chat, once when a rest starts and once when the machine is back (`POST /api/rest-mode/note` claims each message). While circe rests, curiosity runs and outreach wait. An urgent run that cannot start still alarms and emails, and says Orion is resting. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.

## Embodiment panel

The **Embodiment** button sits next to **Rest mode** in Operator Tools. It opens one window to watch and steer Orion's car body. A small pill on the button says `window N min` while a roam window is open and `roaming` while a roam runs. Spec: `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`. Page code: `static/js/embodiment-panel.js`. Routes: `scripts/embodiment_panel_routes.py`.

What is in it:

- **Top bar, always in view.** A red STOP (one tap, no confirm), the link to the car in words, who holds the motors, the window's time left, the roam phase and time, the age of the last camera frame and of the last move.
- **Time strip.** The last 15 minutes as marks: single moves, roam stretches, Kev's choices, roam ends. Scroll left for the hour before.
- **Kick-off row.** Open window, start roam, stop, close window, and "end the session at the car" when one is live.
- **Camera.** The car's own view, about 3 frames a second while the window is open and the tab is in view. The nine free-floor bars and Kev's lean are drawn over it. A switch turns the view off. A picker shows the walkway, office, doorbell or laptop camera instead.
- **Sensors.** Every car part with its state in words and its age; the cabinet, office and closet readings; a button to listen to the cabinet mic.
- **Motors.** What each wheel is told now, the camera shift ("is it moving"), stuck and back-out counts.
- **Roam.** Window minutes, a top-speed slider with the pace speeds marked, start with an intent in words, re-aim, stop.
- **Move planner.** Build a list of jogs and run it one by one. After each, answer "did it move?"; the label is stored with the move. A ready-made list finds the first speed that moves the car (forward at 60, 90, 120, 150, 180, 210 for 0.7 s).
- **Past moves.** Who chose, why, speeds, how long, whether the camera saw motion, her label. Filters: Orion, Juniper, remote, roam.
- **House map.** Places as dots, the routes the car learned as lines, and a glow where the car thinks it is (yellow with a dotted ring when it is not sure). Tap a dot for its ways out. Not to scale. It says how many minutes of driving the map has left, and when it stopped learning. Only a view: no buttons. Page code: `static/js/embodiment-map.js`.
- **Mind.** Kev's last choices with the options, and the remembered places. A line says when the planner runs on reflex only, and why.
- **Talk.** The Hub chat mirrored (same thread, same socket), a text box, hold-to-talk, the speak-replies switch, and a button to talk through the car mic.

Rules the panel keeps:

- Every number shows its age or says it is missing. A part that is down is never drawn as zero.
- No answer from the car within the wait reads "No answer from the car. It may or may not have done it." It is not shown as a failure.
- STOP goes out again every 0.5 s, under one request id, until the car answers or 10 s pass. A line under the top bar says "the car may still be moving" until the car says it took the STOP. It changes to "took STOP, has not reported its motors since", and goes away when a later status line says both motors are at zero. A Hub restart brings an open STOP back from its stored row, if it is younger than the longest window (240 minutes). The line then says to press STOP again, because an answer that came while the Hub was down was missed. While the rows cannot be read, the panel says so.
- Every press the Hub tried to send is one row in `body_operator_request` (`scripts/embodiment_request_log.py`): what was asked, from which address, how often it went out, what the car said, and for a STOP when the car took it and when it stood still. A press refused before sending has no row. Writing never delays a press; a failed write is logged and the press still goes out.
- A roam stretch gets no "the camera saw motion" verdict. The shift is shown as a number, because it is not calibrated.
- The start dialog says that no stop button is fitted on the car and that the stairs must be blocked.
- A roam that Orion stopped is not started again silently. The panel says "Orion stopped the last roam" first, and the route refuses the start without `confirm_orion_stopped`.

Routes, all under `/api/embodiment`:

| Route | Does |
|---|---|
| `GET /overview` | car state, lease, roam status, newest decision, counts and room sensors in one call; each part has its own age and state |
| `GET /camera.jpg` | the car's newest frame, proxied from the Pi (`X-Frame-Ts` passed through); 503 with `camera not reachable` when the Pi does not answer |
| `GET /nav` | free floor and camera shift, proxied |
| `GET /moves?limit&before` | `embodied_action` rows and roam segments merged, newest first |
| `GET /decisions`, `GET /places` | Kev's choices (stored, plus what the Hub heard live); remembered places |
| `GET /map` | the house map (`scripts/body_map_routes.py`): places, live routes, how many places Orion refused, the newest belief of the running or last roam, and the map minutes from the planner's `/health`. Each part has its own state. Never an embedding, and nothing about a refused place but the count |
| `POST /operator` | open or close the window, stop, jog, label, car-mic talk. Publishes `PhysicalBodyOperatorRequestV1` on `orion:physical_body:operator_request` and waits about 3 s (STOP: up to 10 s, sending again) for the reply with the same `request_id` |
| `POST /roam` | start, stop or re-aim a roam as Juniper (`PhysicalBodyRoamRequestV1`, chooser `juniper`) and waits for the status that carries the `request_id` |

The two POST routes answer only the Hub page: a caller on a Docker network (Orion's turn sandbox) gets 403, and so does a request without `X-Requested-With: orion-hub` and a JSON body. That is not a login: any other device that can open the Hub can press these buttons, and `who` is always stored as `juniper`. `caller_addr` in `body_operator_request` tells the devices apart. Reading stays open to Orion.

The Hub also listens to `orion:physical_body:roam:status`, `orion:physical_body:operator_reply` and `orion:body_roam:decision`. It keeps the newest status and a short ring of decisions in memory. The tables `embodied_roam_segment`, `body_roam_decision` and `body_place` come with the mind-side build; until they exist each reader answers `not_there_yet`.

`POST /api/body/roam` (`scripts/body_roam_routes.py`) is for Orion, not for the panel. It is the roam twin of `POST /api/body/move`: it answers only Orion's turn sandbox, only for a turn that is running on this Hub now, and it asks cortex for `skills.body.roam.v1`. Two kinds of turn pass, as the spec says: a turn from Juniper's Hub chat (sent with `utterance_origin=juniper`) and one of Orion's own runs (`utterance_origin=orion`). The verb, the open window and the Pi still decide. A stop is never held back by the turn's request budget. When the Hub was built without the verb the answer is `verb_not_deployed` and nothing is sent.

`POST /api/body/place` (the same file) is for Orion too: forget a place the car remembers, refuse it for good, or delete a refusal (`dig body place`, verb `skills.body.place.v1`). It takes the same callers and the same two kinds of turn. A turn that came from the car is refused. The first step changes nothing and gives a code; the second, with the code, has no undo. A lost answer to the second step reads `outcome_unknown`, to the first `no_answer`. Tests: `tests/test_body_place_route.py`.

`/api/orion/pursuits` and `/api/pursuits` (`scripts/pursuit_routes.py`, spec `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`) are the two sides of Orion's pursuits. The first is `dig pursue`: it answers only Orion's turn sandbox, and only for a turn that is running now (Orion's own long turns included). Opening, choosing what is next and picking up go through cortex as `skills.pursuit.v1`; steps and reads go to orion-durable-runs. The second is Juniper's page: `GET /api/pursuits`, `GET /api/pursuits/{id}`, and `POST /api/pursuits/{id}/stop` with a reason, which is the same verb. It refuses callers on a Docker network. An answer is `stored` or `refused` with a reason; 503 means nobody knows. Tests: `tests/test_pursuit_routes.py`.

Limits that keep the panel safe to leave open: the two proxied reads have one 4 s deadline each and a size cap (4 MB for a frame, 64 KB for `/nav`), and a frame is only ever served as a picture. The page keeps at most one overview read and one history read out at a time and gives each up after 8 s, so slow reads cannot use up the browser's connections and hold back STOP. A start is refused with `last_roam_end_unreadable` (409) when the Hub heard no roam end live and could not read the stored ones, also when the table does not exist yet; the page then asks her first, as it does after Orion stopped a roam.

Env: `HUB_BODY_RETINA_URL` (default `http://100.124.50.72:8733`) is where the car camera answers on the Pi. `HUB_BODY_ROAM_URL` (default `http://127.0.0.1:8134`) is the car's planner; without an answer the map minutes read "not known".

Tests: `tests/test_embodiment_panel_routes.py`, `tests/test_body_map_routes.py`, `static/js/embodiment-panel.test.js`, `static/js/embodiment-map.test.js`.
