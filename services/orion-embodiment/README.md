# orion-embodiment

Mind-to-sprite bridge: gives Orion a persistent AI Town body driven by its own state. This service is the **sole Convex actuator/perceiver**. Producers only publish semantic `EmbodimentIntentV1` events; this worker arbitrates (deliberate preempts involuntary for a hold window), resolves semantic intents to `{x,y}`, actuates via Convex `sendInput(moveTo)`, and emits outcomes + perception.

**All flags default off.** With `ORION_EMBODIMENT_ENABLED=false` the worker connects nothing and actuates nothing.

Independent of `ORION_EMBODIMENT_ENABLED`, this service always publishes a bus-native
`SystemHealthV1` heartbeat to `orion:system:health` every `HEARTBEAT_INTERVAL_SEC` (default
10s), on its own connection separate from the worker's intent/outcome/perception bus traffic
above -- process liveness, not town actuation.

## Inputs

- `orion:embodiment:intent` — `EmbodimentIntentV1` (from substrate-runtime, harness-governor, cortex-exec)

## Outputs

- `orion:embodiment:outcome` — `EmbodimentOutcomeV1`
- `orion:embodiment:perception` — `WorldPerceptionV1`

## Port

`8130` (`EMBODIMENT_PORT`)

## Bus / Redis

| Env | Default | Purpose |
|-----|---------|---------|
| `ORION_BUS_URL` | `${ORION_BUS_URL}` (pass-through from root `.env`; Tailscale node) | Redis URL for Orion bus |
| `ORION_BUS_ENABLED` | `true` | Disable bus connect/publish when `false` |
| `ORION_EMBODIMENT_ENABLED` | `false` | Master switch — worker does nothing unless `true` |
| `EMBODIMENT_CHANNEL_INTENT` | `orion:embodiment:intent` | Intent subscribe channel |
| `EMBODIMENT_CHANNEL_OUTCOME` | `orion:embodiment:outcome` | Outcome publish channel |
| `EMBODIMENT_CHANNEL_PERCEPTION` | `orion:embodiment:perception` | Perception publish channel |

Never hardcode `bus-core` / `redis://redis`. `ORION_BUS_URL` passes through from the root `.env`.

## RPC-health publish (on by default)

Every `RPC_HEALTH_PUBLISH_INTERVAL_SEC` (30s) the worker drains its own long-lived bus's
RPC-health window and publishes `RpcHealthSnapshotV1` to `orion:rpc_health:snapshot`
(`instance="main"`). Only runs when the worker itself runs (`ORION_EMBODIMENT_ENABLED=true`,
since that is when the bus connects). With `RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true` the
snapshot carries per-hop stats keyed by request channel -- both town-speech paths (unified
cortex and quick) call `rpc_request` on `EMBODIMENT_CORTEX_REQUEST_CHANNEL`, so they share
that one hop key. Consumer-first rollout: rebuild
`orion-signal-gateway` and `orion-equilibrium-service` on PR #2312's build first. Hop key
conventions: `orion/core/bus/rpc_health.py` module docstring.

## Town speech (unified vs quick)

When `EMBODIMENT_SPEECH_ENABLED=true`, Orion generates town utterances via `_request_utterance`, a dispatcher with two lanes:

- **Quick (default):** `chat_quick` on the **chat exec lane** (`EMBODIMENT_CORTEX_REQUEST_CHANNEL=orion:cortex:exec:request:chat`). Never use the legacy `orion:cortex:exec:request` intake — it shares the queue with heavy `chat_general` / harness work and starves town turns.
- **Grounded (optional):** when `EMBODIMENT_SPEECH_UNIFIED_ENABLED=true`, try `chat_general` with `surface=aitown` / `grounded_small` first, then fall back to quick on timeout/error/empty.

The dispatcher tries grounded first only when unified is enabled. With `EMBODIMENT_SPEECH_UNIFIED_ENABLED=false` (default) it calls the quick lane directly.

**Env contract:** `services/orion-embodiment/.env_example` is the Athena operator source of truth. After any `.env_example` edit run `python scripts/sync_local_env_from_example.py orion-embodiment` from repo root — do not maintain a separate override block in `.env`.

| Env | Default | Purpose |
|-----|---------|---------|
| `EMBODIMENT_SPEECH_UNIFIED_ENABLED` | `false` | Optional grounded_small `chat_general` pass before quick fallback |
| `EMBODIMENT_CORTEX_REQUEST_CHANNEL` | `orion:cortex:exec:request:chat` | Chat exec lane intake (not legacy) |
| `EMBODIMENT_SPEECH_HUB_LLM_ROUTE` | `chat` | LLM route when unified grounded pass is enabled |
| `EMBODIMENT_SPEECH_QUICK_LLM_ROUTE` | `quick_embodied` | LLM route for the live quick-lane path (`_request_utterance_quick`, active when unified is off, the default). Separate from `EMBODIMENT_SPEECH_LANE`, which is cognition "mode" metadata only, not a gateway route -- see below. |

**2026-07-30 fix:** `_request_utterance_quick` previously only set `extra={"lane": EMBODIMENT_SPEECH_LANE}` when calling orion-cortex-exec, but that service's `llm_route` override resolution reads `ctx["llm_route"]`, not `ctx["lane"]` -- so `EMBODIMENT_SPEECH_LANE` never actually changed which gateway route town speech used; the observed "quick" behavior came entirely from cortex-exec's own per-verb default mapping, coincidentally matching. `EMBODIMENT_SPEECH_QUICK_LLM_ROUTE` is now threaded through as the actual override, defaulting to `quick_background` so Orion's own ai-town dialogue shares `atlas-worker-fast-1` without competing evenly with `orion-mind`/`orion-hub`'s own `quick` traffic -- see `services/orion-llm-gateway/README.md`'s "Background-priority routes".

**2026-10-23:** the default is now `quick_embodied`: the same fast lane at GPU pool priority `interactive`. On `quick_background`, every reply waited in the fast queue behind `system` work (`orion-topic-foundry`), past this worker's 45 s speech RPC, so Orion never answered anyone in town. The lane itself answered an Orion-sized prompt in 2.2 s. `quick_embodied` is system-only (hidden from the Hub picker, refused from Hub and orion-actions), and cortex-exec accepts it as an override through `orion.llm.routes.CORTEX_OVERRIDE_SYSTEM_ROUTES`.

## Spatial grounding: named map landmarks

`EMBODIMENT_LOCATIONS_JSON` (name -> tile `{x,y}`) is a dual-use registry:

- **Movement** (pre-existing): `go_to_location` intents resolve a named destination through it (`orion/embodiment/resolver.py`).
- **Perception/speech grounding** (new): `build_perception` (`orion/embodiment/perception.py`) computes `nearby_landmarks` (nearest 3, sorted by distance -- a hardcoded default, matching how `nearby_players`' cap is also hardcoded, not env-configurable) from the same registry against Orion's live position every tick, and `build_speech_prompt` (`orion/embodiment/speech.py`) includes a short `Nearby: <names>.` clause when non-empty. This exists because live dialogue inspection (2026-07-30) showed Orion using conversation partners' names correctly but with content entirely disconnected from the actual scene -- the prompt had no way to reference anything physically nearby since nothing in perception knew what was actually on the map. The model still chooses what to say; this only ensures the grounding material is present to draw from.
- **Speech length contract:** `build_speech_prompt` asks for a real in-scene answer that matches substance to the partner's latest line (greetings can stay brief; questions/plans get a few short spoken sentences). It deliberately does **not** say "exactly one short spoken line" — that wording was producing dismissive one-liners on substantive Juniper turns. `chat_quick.j2` mirrors the same length guidance when `metadata.surface == "aitown"`.
- **House context stays out of town speech.** When `metadata.surface == "aitown"`, cortex-exec does not build the house situation brief and does not append the general memory digest. The grounded stance pass (`chat_stance_brief.j2`) also omits that digest and the Juniper summary. The brief is the cabinet, the walkway camera, local weather, and Juniper. Live 2026-12-10, 26 of 37 openers narrated the walkway camera because that brief was in the prompt. The partner continuity field and the town `Nearby:` landmarks stay. An opening line is a short greeting. A nearby place is optional, not the subject. A reply that copies the partner's latest line (word overlap at least 0.7, same cut as the NPC gate) is retried once, then dropped. A reply that only adds or swaps a negation, such as inserting "not", is posted, and that post logs `embodiment_speech_partner_denial_posted` with the overlap only after the line is in, and only when the reply added the negation. Taking "not" out of the partner's line is not logged. A bare "t" with no contraction stem is still a copy. An exact copy is still dropped. The drop logs `embodiment_speech_partner_echo_skipped` and the overlap score. A drop of Orion's own recent line logs `embodiment_speech_self_repeat_skipped`. Each attempt logs whether the partner note came back (`embodiment_participant_continuity_present` and a character count) or why it did not (`embodiment_participant_continuity_absent` and a reason). The note text is not in the log.

`.env_example` ships this pre-populated with the real landmarks in this world's actual map file (`services/orion-ai-town/upstream/data/gentle.js`'s `animatedsprites`, pixel coords / `tiledim=32`): a campfire, 3 windmills, and a stream/waterfall feature. If the map changes, regenerate this list from the new map file the same way -- see `docs/superpowers/specs/2026-07-30-aitown-spatial-grounding-design.md`.

**Line-of-sight (approximate).** Both `nearby_players` and `nearby_landmarks` entries carry `is_visible`, computed via a grid raycast (`orion/embodiment/perception.py`'s `_has_line_of_sight`) against `orion/embodiment/worldmap.py`'s `walkable_tiles` -- the same movement-collision layer AI Town itself uses for pathfinding, reused here as a stand-in for sight-blocking. This is an honest approximation, not a real visibility layer: the map has no distinct "blocks sight" data, so a walk-blocking-but-see-through tile (a short fence) would be wrongly treated as blocking sight, and the reverse (sight-blocking-but-walkable) can't be represented at all. Fails open (`is_visible=True`) when map data is unavailable, so a missing/failed load never hides something real. Only visible landmarks are surfaced in the speech prompt's `Nearby:` clause. See `docs/superpowers/specs/2026-07-30-aitown-los-and-social-recall-design.md`.

## Social-memory read-back into town speech

`EMBODIMENT_CONVERSATION_MEMORY_ENABLED` also gates the read-back half of conversation memory: `_fetch_participant_continuity` (`app/worker.py`) calls `orion-social-memory`'s `GET /summary` (`EMBODIMENT_SOCIAL_MEMORY_URL`, same tailscale-IP-reachability constraint as `EMBODIMENT_HUB_CHAT_URL`) for the current conversation partner and threads the result into the speech request as `metadata.aitown_participant_continuity`. `orion/cognition/prompts/chat_quick.j2` (the actual live template -- `EMBODIMENT_SPEECH_UNIFIED_ENABLED=false` by default, so `chat_general.j2`'s block is the optional grounded-lane counterpart) renders it as a distinct field from `juniper_relationship_summary`, since a town NPC/human partner isn't Juniper. This closes the gap the earlier conversation-memory patch left: writing durable memory with nothing reading it back before Orion spoke again. Fail-open: any fetch error/timeout/missing row means no continuity, not a crash.

**Participant keying.** Social-memory-facing `participant_id` is the `orion.town_cast` slug (`slug_for_name`), never a Convex `p:*` id. `_publish_conversation_memory` and `_fetch_participant_continuity` skip the social write/fetch (fail-open) when the partner name is unknown. Social `external_room.thread_id` is `thread_id_for("Orion", participant_name)` when both slugs exist (e.g. `orion--sofia-bell`). `chat_history_log` may still store the Convex player_id. A Convex wipe orphans old `p:*` social-memory rows; after wipe, continuity only accumulates under the slug keys. See the operator wipe runbook in `docs/superpowers/specs/2026-08-29-aitown-cast-cull-and-town-continuity-design.md`.

**Room scoping.** `orion-social-memory` keys relationship continuity on `platform:room_id:participant_id` -- both `_publish_conversation_memory`'s social-turn write and `_fetch_participant_continuity`'s read use the fixed constant `SOCIAL_MEMORY_ROOM_ID = "aitown-town"`, NOT the per-conversation `conversation_id`. ai-town mints a brand-new `conversation_id` every time two characters start talking, so keying on it fragmented each NPC's relationship into a new, disconnected row every conversation instead of one accumulating over time -- caught live within hours of first deploying this feature (Sofia Bell already had two orphaned rows). Mirrors `services/orion-hub/scripts/social_room.py`'s `HUB_DIRECT_ROOM_ID = "hub-direct"`, itself a fixed constant across all of hub's direct-chat history -- proof `room_id` was always meant to mean "stable venue," not "this specific exchange." Deliberately NOT `world_id` either: this repo has already used a full world wipe+reseed (`testing:wipeAllTables` + `init`) as a real recovery path, which would reset every relationship if room_id were world-scoped. `chat_history_log`'s `session_id`/`client_meta` stay conversation-scoped -- verbatim recall genuinely should distinguish separate conversation instances; only the social-memory-facing room_id needed to change. See `docs/superpowers/specs/2026-07-30-aitown-social-memory-room-scope-design.md` and `docs/superpowers/specs/2026-07-30-aitown-los-and-social-recall-design.md`.

## Facing the conversation partner

The AI Town engine (`convex/aiTown/conversation.ts` `Conversation.tick`) orients **both** participants toward each other on every tick — but **only for a participant that is NOT pathfinding** (`if (!player.pathfinding) player.facing = v`). Orion is an externally-driven "join" player with no town-AI agent, so if it reaches `participating` still carrying a lingering movement path, the engine never turns it to face the partner.

This service guarantees the `!pathfinding` precondition for Orion:

- **Perception surfaces own state.** `WorldPerceptionV1` now carries Orion's own `facing` ({dx,dy}) and `pathfinding` (bool), read from the raw serialized player (`convex/aiTown/player.ts` `serialize()`: `facing`, optional `pathfinding`). When Orion is `participating`, `active_conversation.facing_partner` reports whether Orion's `facing` vector aligns (dot product ≥ 0.7) with the direction to the partner — `True`/`False`, or `None` when facing/positions are unknown.
- **Worker clears the lingering path.** In `_engage_conversation`, when the active conversation is `participating` **and** `perception.pathfinding` is truthy, the worker issues **one** stop per conversation id — a `moveTo` to Orion's own **exact current position** (a zero-length path the engine resolves to an immediate stop, with no micro-move that would keep `pathfinding` truthy) — so the engine's next `Conversation.tick` orients Orion. It is guarded by `_faced_conversations` (fires at most once per conversation) and does **not** fire when `pathfinding` is falsy, to avoid fighting the engine's own post-transition move / spamming inputs at the shared engine. Fail-open (logged, never crashes the loop).
- **Observability.** The `~30s` `embodiment_heartbeat` INFO line includes `facing_partner=<True|False|None>`, and a one-shot `embodiment_face_partner_stop convo=<id> pos=(x,y)` line records each stop.

**Group chat is N/A** — this engine's conversations are strictly 2-party, so there is no multi-party orientation case to handle.

> **UNVERIFIED at runtime.** The live town is not runnable in CI, so the visual confirmation that Orion actually turns to face its partner is deferred to the operator. The logic (perception fields, `facing_partner`, the one-shot stop, and the heartbeat/log surfaces) is covered by unit tests, but "Orion visibly faces the partner in the live world" has not been observed by this change.

## AI Town sessions (2026-10-30)

Juniper asked for AI Town to be a want Orion chooses, capped at 2 hours a day. Before this, the town ran all day: its NPC dialogue made about 1,100 LLM calls and held about 3.2 GPU lease-hours a day on circe, whether or not anyone was there.

Now the town is paused by default. It runs only in a session. `app/town_sessions.py` is the session controller.

- **Orion's session.** Since 2026-11-05 (ladder retirement PR 3) this service starts Orion's sessions on its own timer, `app/town_self_start.py`. Until then the proposal arena offered `aitown_session`, the motor allocator admitted it, and dispatch sent one `orion:aitown_session:start:request` RPC here; that path is gone. Every `EMBODIMENT_TOWN_SELF_START_TICK_SEC` (300 s, dispatch's own ask cadence; the first tick 60 s after startup) the timer: skips while an Orion session is open (`session_running`) or the switch is off (`disabled`); skips while the controller's last refusal still holds for its own `retry_after_sec` (`held`, e.g. until local midnight after `daily_cap`; this is dispatch's refusal hold, carried over); holds the self-monitor act gate (E1) dispatch held (`SELF_MONITOR_ACT_GATE_ENABLED`, one re-test probe per 6 h); then places a SHADOW bid for the `aitown.session` want (logged, not obeyed until body-economy Patch D) BEFORE the controller's gate, and calls `start_session`. The controller runs its own gate: `EMBODIMENT_TOWN_SESSIONS_ENABLED`, the daily cap, the gap since the last session, and no session already open. If it passes, it unpauses the town (`testing:resume`) and opens the `play` act (key `aitown_session_dispatch:aitown_self_start:<uuid>`). The act closes `produced` when Orion spoke at least one line in town. A dependency mid-restart (`ledger_unknown`, `town_unreachable`, `resume_failed`, an exception) is retried 60 s later, never held. `GET /health` -> `town_self_start` shows the last tick, the last start, the hold and the count of each refusal.
- **The hard cap.** The caps are checked before any Convex read, so a failing read cannot let a session run past them. If the pause itself fails, the session stays open and keeps counting until it lands. Every `EMBODIMENT_TOWN_TICK_SEC` (10 s) the controller pauses the town (`testing:stop`) when the session reaches `EMBODIMENT_TOWN_SESSION_MAX_SEC` (1800 s) or Orion's time today reaches `EMBODIMENT_TOWN_DAILY_CAP_SEC` (7200 s). "Today" is the local `EMBODIMENT_TOWN_TZ` day (America/Denver). A session that crosses midnight counts its minutes on each side to that side's day. The cap does not depend on the bids.
- **Juniper's session.** If the town is running and Orion did not open it, Juniper opened it (Hub's Unfreeze button, or her open page waking an idle town). The controller logs it as a `manual` session, does not pause it, and does not count it toward Orion's cap. Outside Orion's own session the controller never heartbeats the town, so an idle town stops by itself within about 10 minutes after the last page closes (AI Town's own idle stop). Once the controller has paused the town (`testing:stop`, at the end of every Orion session), an open page no longer wakes it: only Unfreeze does. A start that finds the town already running refuses `manual_session_open`, so Orion never absorbs Juniper's time. Orion's FCC agent cannot open the town directly either: the AI Town MCP tool `aitown_resume_world` now refuses.
- **Trace.** Redis hash `orion:aitown:sessions` (one row per session: kind, start, end, start reason `want_funded`/`juniper_override`, stop reason `session_cap`/`daily_cap`/`disabled`/`town_paused`/`embodiment_restart`, lines spoken). orion-durable-runs shows it in `GET /physiology/report` under `wants.town`, and Orion reads it with `python -P -m orion.dig body-economy wants`. Log lines: `town_self_start_started`, `aitown_session_opened`, `aitown_session_closed`, `aitown_session_refused`, `physiology_shadow_bid family=aitown.session`. Replay: `python -P services/orion-embodiment/evals/town_self_start_replay.py [--live --days 14]`.
- **NPC token attribution.** While a session is open the controller sets the Convex env var `ORION_TOWN_CORRELATION_ID` to the session id. The patched NPC LLM client (`services/orion-ai-town/patches/orion-town-correlation-id.patch`) sends it as `X-Orion-Correlation-Id`, so `llm_call_usage` rows carry the session id. `EMBODIMENT_TOWN_CORRELATION_ENV_ENABLED=false` turns this off.
- **Family C hold (2026-11-16).** orion-prediction's town-hold experiment can hold NEW session starts for one 40-min block: Redis key `orion:physiology:run_cap:aitown.session` (`RunCapOverrideV1`, always with a TTL). The controller reads it under its start lock, after every other gate passes and before the town is resumed, and refuses `run_cap_override` with `retry_after_sec` = the key's TTL (90 s or less). It ignores (and counts) a key with no TTL, a value not in `config/physiology/run_cap_overrides.yaml`, or a `set_at` older than `max_hold_s` (2700 s); a family not in that file is never held. It never stops a running session. A Redis error reading the key counts as no hold (play is not held on a guess; counted `unreadable`); if that lets a session start inside an OFF block, the experiment marks the night contaminated and stops it. The timer checks the same key before its shadow bid, so a held tick places no bid. `GET /health` -> `town_self_start` adds `start_eligible_at` (the gate's own answer: the gap's end, the next local midnight after the daily cap, null while a session is open or the self-monitor gate holds), `start_in_flight` (a start is inside the gate) and `run_cap_override` (configured, counts, the last hold). Roll back: `redis-cli DEL orion:physiology:run_cap:aitown.session` (the town resumes within one 300 s tick), or remove `aitown.session` from the YAML.
- **Restart.** A session left open by a restart is closed at its last tick (`embodiment_restart`) and the town is paused. A town found running at boot with no session on the ledger (the first deploy, or opened while the controller was down) is paused once; Juniper's open manual session is on the ledger and is left alone.
- **Off / rollback.** `EMBODIMENT_TOWN_SELF_START_ENABLED=false`: Orion never starts a session (Unfreeze still works). `EMBODIMENT_TOWN_SESSIONS_ENABLED=false`: Orion's sessions are refused and an open one closes `disabled`; the town stays paused. To go back to the old all-day town, also set `EMBODIMENT_WORLD_HEARTBEAT_ENABLED=true` and press Unfreeze in Hub.

## Dead-chat abandon

`EMBODIMENT_CONVERSATION_ABANDON_SEC` (default `180`) walks Orion out of a `participating` conversation that has gone dead: either the latest transcript line is older than the window, or Orion has never successfully spoken and has been participating that long. Sends the town's `leaveConversation` input (mechanical; no LLM). `0` disables. Companion to AI Town's `orion-mechanical-leave.patch` (NPC duration leave without an LLM goodbye). It sends one leave per conversation per window. The chat stays visible until the engine processes the leave, and on 2026-10-28 a leave on every 3 s tick queued about 84,000 inputs. Every NPC action then timed out behind them, and the town froze for a day.

## Memory: journal facts vs conversation content

Two independent flags, both off by default:

- **`EMBODIMENT_MEMORY_ENABLED`** — journals the *fact* that a salient episode happened (partner name, utterance count, or a first-sighting encounter) as a `JournalTriggerV1` (`trigger_kind="town_episode"`) to `orion-actions`'s journal pipeline. No conversation content involved.
- **`EMBODIMENT_CONVERSATION_MEMORY_ENABLED`** — richer capture, on top of the above. Per Orion-reply exchange, publishes to two existing hub-owned bus rails (not new infrastructure):
  - `orion:chat:history:turn` (`chat.history`) → `chat_history_log` — the table `orion-recall` reads verbatim text from. This is genuine, retrievable recall of what was actually said.
  - `orion:chat:social:turn` (`social.turn.v1`) → a *separate* table (`social_room_turns`), whose re-emission feeds `orion-social-memory`'s rolling per-participant relationship synthesis (tone, shared topics, trust) — tagged `platform="aitown"`, keyed so it cannot collide with hub/callsyne relationships for the same participant id.

  Both publishes share one correlation_id per exchange; `EMBODIMENT_MEMORY_ENABLED`'s journal entry for the conversation cross-references it via `spawned_correlation_id`, and is seeded with the real transcript (`JournalTriggerV1.prompt_seed`) instead of only the templated fact — **requires both flags on**, not `EMBODIMENT_CONVERSATION_MEMORY_ENABLED` alone.

  Participants are tagged `participant_kind`: `"human"` or `"npc"` (from ai-town's own `human` player field, forwarded by `perception.py`). **Privacy caveat, stated plainly:** there is no enforced privacy mechanism anywhere in this codebase for this class of content today — `chat_history_log` has no visibility/redaction gate, and the nearest analog (`SocialRedactionScoreV1.recall_safe`/`redaction_level`) is computed elsewhere but never consumed by any reader. A human-participant town conversation gets exactly the same (lack of dedicated) protection as any other Orion-Juniper conversation already flowing through these tables — this flag does not add new protection, and does not reduce what already exists. One concrete consequence worth naming: `orion-social-memory`'s `GET /summary`/`GET /inspection` endpoints take `platform`/`room_id`/`participant_id` as unauthenticated query params — with this flag on, that already-pre-existing exposure now also covers `platform=aitown` relationship summaries derived from human-participant town conversations, same as it already does for `platform=hub`.

  See `docs/superpowers/specs/2026-07-30-aitown-conversation-memory-design.md` for the full design rationale.

## Secrets (`~/.fcc/.env`)

`AITOWN_CONVEX_URL`, `AITOWN_ADMIN_KEY`, `AITOWN_WORLD_ID`, `AITOWN_ORION_PLAYER_ID`, `AITOWN_ORION_AGENT_ID` are loaded from `~/.fcc/.env` (mounted read-only at `/root/.fcc/.env`), **not** from this service `.env`.

## Bootstrap (create/update Orion's body)

```bash
python services/orion-embodiment/scripts/bootstrap_orion_agent.py           # dry-run
python services/orion-embodiment/scripts/bootstrap_orion_agent.py --write    # persist ids to ~/.fcc/.env
```

The persona is a privacy-filtered projection of Orion's live self-model.

## Run

```bash
cd services/orion-embodiment
cp -n .env_example .env
docker compose --env-file ../../.env --env-file .env up -d --build
curl -fsS http://localhost:8130/health
```

## Rest mode

AI Town runs on circe. While circe rests, a town start is refused with `host_resting` (a hold, not an error) and an intent is `denied`. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.
