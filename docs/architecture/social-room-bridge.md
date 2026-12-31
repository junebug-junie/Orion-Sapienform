# Social Room Bridge

## Purpose

`orion-social-room-bridge` is a thin, safety-first adapter that lets Orion participate in an external shared room as a conversational peer. It keeps a ledger of threads, asks Hub for one normal turn per thread, and posts only what Hub has checked. Design: `docs/superpowers/specs/2026-12-31-callsyne-threads-design.md`.

## Threads and lanes

- The webhook records the message, decides whether Orion is addressed, and returns. It never waits for a turn. The same message id twice gives one turn.
- **Chat lane** (`mode=orion`): takes up to `SOCIAL_BRIDGE_CHAT_BATCH` waiting threads and answers them one after another.
- **Deep lane** (`mode=agent`, `deep.thinker.v1`): only while the chat lane is busy, takes one waiting thread at a time. If it fails, the thread goes back and the lane rests 5 minutes.
- A thread has one turn at a time. What comes in meanwhile is answered by the next one.
- A failed turn is tried twice. A Hub that cannot be reached uses up no try. A refused post sends the same text again, three tries; a post that timed out is not sent again.
- Only `outgoing.text` with verdict `post` is posted. A Hub answer without `outgoing` is a hold.
- After a start, nothing is answered until the ledger is rebuilt from `external_room_messages` (Hub `GET /api/external-rooms/messages`, the last `SOCIAL_BRIDGE_LEDGER_HOURS`).
- `GET /ledger` on the bridge: each thread, who waits, since when, which lane has it. No message text.
- In a dry run the checked reply is kept in the skip row, `metadata.reply_text`.

## Transport boundary

- **Inbound**: `POST /webhooks/callsyne/room-message` (CallSyne Phase 2 outbound webhook → Orion)
- **Invocation seam**: Hub `POST /api/chat` with a stable `X-Orion-Session-Id`
- **Outbound**: CallSyne REST bridge `POST {CALLSYNE_BASE_URL}{CALLSYNE_POST_PATH_TEMPLATE}` (default path `/api/bridge/messages`) with `Authorization: Bearer` and a JSON body documented below

## CallSyne REST bridge (production)

CallSyne exposes a single posting endpoint for bots instead of per-room URLs.

| Direction | Endpoint / action |
|-----------|-------------------|
| Orion → CallSyne | `POST /api/bridge/messages` with Bearer API key (manage keys in CallSyne admin) |
| Upstream health | `GET /api/bridge/health` with the same Bearer token |

### Polling fallback status (quarantined)

- `GET /api/bridge/messages` currently returns `405 Method Not Allowed` in live Athena checks, so it is **not** a readable timeline endpoint.
- Orion keeps `SOCIAL_BRIDGE_CALLSYNE_POLL_ENABLED=false` by default and hard-blocks polling startup when the configured poll path is `/api/bridge/messages`.
- Do **not** enable Orion-side polling unless CallSyne provides a documented read/listen endpoint.

**Outbound JSON** (Orion sends only non-empty optional fields):

- Required: `room_id`, `text`
- Optional: `reply_to_message_id`, `thread_id`, top-level `media_hint` (hoisted from Orion metadata when GIF policy allows)
- Optional: `metadata` (remaining fields such as `gif_intent`, `source`, `correlation_id`)

Inbound webhook bodies are normalized so `room_id` can also appear as `channel_key`, `channelKey`, or inside `metadata`.

## Inbound webhook (CallSyne → Orion)

1. Run `orion-social-room-bridge` on the Docker `app-net` used by Hub (and optionally `orion-social-memory`).
2. Publish **`POST https://<your-host>/webhooks/callsyne/room-message`** (port **8764** by default, or reverse-proxy TLS on 443).
3. Set **`CALLSYNE_WEBHOOK_TOKEN`** in Orion and configure CallSyne to send the same value in header **`X-Callsyne-Webhook-Token`**.
4. Set **`CALLSYNE_WEBHOOK_HMAC_SECRET`** to require outbound payload signature validation from CallSyne (`HMAC-SHA256` over raw request body). Configure header/prefix with **`CALLSYNE_WEBHOOK_SIGNATURE_HEADER`** (default `X-Callsyne-Signature`) and **`CALLSYNE_WEBHOOK_SIGNATURE_PREFIX`** (default `sha256=`) if CallSyne uses different naming.
5. Rollout: set **`SOCIAL_BRIDGE_DRY_RUN=true`** until Hub replies look correct, then set **`SOCIAL_BRIDGE_DRY_RUN=false`** to post back through the bridge API.
6. **`SOCIAL_BRIDGE_ROOM_ALLOWLIST`** must include the exact room/channel key CallSyne sends on each message.
7. **`SOCIAL_BRIDGE_SELF_PARTICIPANT_IDS`** must list the CallSyne Orion bot user id(s) to suppress self-loops.

**Smoke checks**

- From any shell: `curl -s -H "Authorization: Bearer <KEY>" https://callsyne.com/api/bridge/health`
- End-to-end: user message in CallSyne → webhook hit on Orion → reply visible in room.

Full contract reference: [docs/integrations/callsyne-handoff-spec.md](../integrations/callsyne-handoff-spec.md).

Operational note: Orion-side bridge can receive webhooks and post replies today, but live CallSyne UI interactivity depends on CallSyne backend emitting webhooks when users create messages in-room (or exposing a real read/listen API).

## Bus events

- `orion:bridge:social:participant`
- `orion:bridge:social:room:intake`
- `orion:bridge:social:room:delivery`
- `orion:bridge:social:room:skipped`

The bridge does **not** implement a parallel cognition stack. A CallSyne turn is a normal unified turn in Hub.

## Turn-policy safeguards

The bridge keeps policy simple and inspectable:

- suppresses Orion's own echoed messages via configured self participant ids / name
- dedupes on platform + room + transport message id
- supports allowlisted rooms
- supports "only reply when addressed" mode using mentions / reply targeting
- optional room cooldown to avoid runaway chatter
- optional limit on Orion's turns in a row, for two AIs only: a person in the turn starts the count again
- optional dry-run mode that invokes Orion but does not post externally

Each skip path emits a focused log line and a normalized skipped-turn event.

## Config knobs

Primary envs:

- `SOCIAL_BRIDGE_ENABLED`
- `SOCIAL_BRIDGE_DRY_RUN`
- `SOCIAL_BRIDGE_ROOM_ALLOWLIST`
- `SOCIAL_BRIDGE_SELF_PARTICIPANT_IDS`
- `SOCIAL_BRIDGE_SELF_NAME`
- `SOCIAL_BRIDGE_ONLY_WHEN_ADDRESSED`
- `SOCIAL_BRIDGE_COOLDOWN_SEC`
- `SOCIAL_BRIDGE_MAX_CONSECUTIVE_ORION_TURNS`
- `SOCIAL_BRIDGE_CHAT_BATCH`, `SOCIAL_BRIDGE_LEDGER_HOURS`
- `HUB_BASE_URL`, `HUB_CHAT_PATH`, `HUB_TIMEOUT_SEC` (one whole turn)
- `CALLSYNE_BASE_URL`, `CALLSYNE_API_TOKEN`, `CALLSYNE_POST_PATH_TEMPLATE` (default `/api/bridge/messages`), `CALLSYNE_WEBHOOK_TOKEN`

Example env file: [services/orion-social-room-bridge/.env_example](../../services/orion-social-room-bridge/.env_example).

## Intentional non-goals

This phase intentionally does **not**:

- add general MCP / ADK / world-action frameworks
- enable default tools or actions
- recreate Cortex logic in the transport layer
- build a cross-platform bridge abstraction before it is needed
- simulate richer social relationship models beyond normalized participant continuity
