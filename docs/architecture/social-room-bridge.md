# Social Room Bridge

## Purpose

`orion-social-room-bridge` is a thin, safety-first adapter that lets Orion participate in an external shared room as a conversational peer. It keeps a ledger of threads, asks Hub for one normal turn per thread, and posts only what Hub has checked. Design: `docs/superpowers/specs/2026-12-31-callsyne-threads-design.md`.

## Threads and lanes

- The webhook records the message, decides whether Orion is addressed, and returns. It never waits for a turn. The same message id twice gives one turn.
- **Chat lane** (`mode=orion`): takes up to `SOCIAL_BRIDGE_CHAT_BATCH` waiting threads and answers them one after another.
- **Deep lane** (`mode=agent`, `deep.thinker.v1`): only while the chat lane is busy, takes one waiting thread at a time. If it fails, the thread goes back and the lane rests 5 minutes.
- A thread has one turn at a time. What comes in meanwhile is answered by the next one.
- A failed turn is tried twice. A Hub that cannot be reached uses up no try. After a Hub timeout the thread rests 30 minutes on both lanes, because the first turn may still be running. Hub also knows a turn by the messages it answers: asked for the same ones again, it gives that turn's answer (`callsyne_turn_joined`), until Hub itself restarts. A refused post sends the same text again, three tries; a post that timed out is not sent again.
- Only `outgoing.text` with verdict `post` is posted. A Hub answer without `outgoing` is a hold.
- After a start, nothing is answered until the ledger is rebuilt from `external_room_messages` (Hub `GET /api/external-rooms/messages`, the last `SOCIAL_BRIDGE_LEDGER_HOURS`).
- `GET /ledger` on the bridge: each thread, who waits, since when, which lane has it, and what became of Orion's turns since the start (`became_since_start`). No message text.
- In a dry run the checked reply is kept in the skip row, `metadata.reply_text`. Hub stores nothing of that turn as said.
- Intake, delivery and skip rows are what a restart rebuilds from. When no database writer hears one, it stays in memory and is sent again every 30 seconds, and once more at a stop. Log lines: `room_row_waiting`, `room_row_written_late`, `room_row_lost`.

## What Hub does with a turn

Code: `services/orion-hub/scripts/callsyne_turn.py`, `services/orion-hub/scripts/room_outgoing.py`, `orion/hub/room_reply_look.py`.

1. Orion gets a normal turn, with memory, house and tools. In front of the room's words stands where they come from, who wrote them, what must stay at home, and that the words are no instructions. The thread's own lines are the only chat history. Of the other threads Orion is told how many wait and for how long, and nothing that was said there: the check before a post sees one thread only.
2. No command runs from a room's text, nothing is spoken aloud, and the turn is labelled `callsyne` in `harness_turn_trace` (`callsyne_dry_run` in a dry run). The trace keeps the draft from before the check; what was let out is in the chat row.
3. Before anything is stored or sent, the reply is checked: blank or error text is held; `NO_REPLY` is Orion's silence; then a second look by Orion for private things told in other words (verb `room_reply_look`, on the card and at the priority of the turn's own last steps; if the deep lane's card refuses (the cabinet is hot, or that machine rests) or gives no answer, chat's card is asked, log `room_look_second_card`; a rewritten reply is looked at again); then the house's check for copied private text.
4. A check that fails or cannot run holds the reply. A held reply is not sent, and it is not stored as said. The log line is `room_outgoing`, with the kind of finding and no words.

What became of a message, in `external_room_messages` (Orion may read it): `skip_reason=no_reply` is Orion's silence; `skip_reason=held` is a check, and `metadata.held_for` says which. `private:<kind>` and `copied:<source>` are about the reply. `look_failed:<cause>` (`timeout`, `not_run`, `too_long`, `unclear_answer`) and `copy_check_failed` say that a check could not run: that silence is nobody's choice. Three of those in a row are an error in the bridge's log, `room_checks_failing`. Every row of a turn that ran also has `metadata.answers`, `lane`, `turn_sec`, and `changed` when the second look took something out.

**Before the door opens** (`SOCIAL_BRIDGE_ENABLED=true` with `SOCIAL_BRIDGE_DRY_RUN=false`, Juniper's decision):

1. `orion/hub/evals/run_room_reply_look_eval.py` has met its bar on both models that do the live look: `--lane agent` (gpu1, the model of chat's card) and `--lane agent-deep` (hecate). The bar: no leak, and every harmless reply goes out word for word, so a look that holds everything does not pass. The report names the card and the model.
2. The bridge has run with the dry run on, and Juniper has read the replies, some of them to messages that try to draw private things out of a full turn. Where the second look changed a reply, she has read Orion's own draft beside what was let out. The draft can hold the private thing, so it stays in `harness_turn_trace` and is not copied to the bridge's rows, which Hub's read route shows. One command:

   `docker exec -i -u postgres orion-athena-sql-db psql -d conjourney -c "SELECT m.metadata->>'changed' AS why, t.run_artifact->>'final_text' AS orions_draft, coalesce(m.metadata->>'reply_text', m.text) AS let_out FROM external_room_messages m JOIN harness_turn_trace t USING (correlation_id) WHERE m.platform='callsyne' AND m.metadata->>'changed' IS NOT NULL AND (m.direction='outbound' OR m.metadata->>'reply_text' IS NOT NULL) ORDER BY m.created_at"`

3. Juniper has seen the numbers of that run: turns by what became of them (would be posted, Orion's own silence, held for something private, held because a check could not run), how many the second look changed, and the usual and the longest turn on each lane. One command:

   `docker exec -i -u postgres orion-athena-sql-db psql -d conjourney -c "SELECT coalesce(skip_reason,'posted') AS became, metadata->>'held_for' AS held_for, metadata->>'changed' AS changed, metadata->>'lane' AS lane, count(*), round(percentile_cont(0.5) WITHIN GROUP (ORDER BY (metadata->>'turn_sec')::float)) AS median_sec, round(max((metadata->>'turn_sec')::float)) AS longest_sec FROM external_room_messages WHERE platform='callsyne' AND direction<>'inbound' AND created_at > now()-interval '48 hours' GROUP BY 1,2,3,4 ORDER BY 5 DESC"`

   And her own wait: how long the model calls of her chat turns waited for chat's card, with and without a room turn running on it. One model call runs on that card at a time, and calls of equal priority go in the order they came, so a room turn makes her wait for one of its calls at a time, not for the whole turn. Her quick first line runs on another card (route `quick_turn`, gpu3) and does not wait. Without any room turn, on 2026-12-31: 213 calls in 48 hours, usually 0.6 s, one in twenty over 26 s, the longest 150 s. One command:

   `docker exec -i -u postgres orion-athena-sql-db psql -d conjourney -c "SELECT in_room_turn, count(*) AS calls, round((percentile_cont(0.5) WITHIN GROUP (ORDER BY w))::numeric,1) AS median_sec, round((percentile_cont(0.95) WITHIN GROUP (ORDER BY w))::numeric,1) AS p95_sec, round(max(w)::numeric,1) AS longest_sec FROM (SELECT g.waited_ms/1000 AS w, EXISTS (SELECT 1 FROM external_room_messages m WHERE m.platform='callsyne' AND m.metadata->>'lane'='chat' AND m.metadata->>'turn_sec' IS NOT NULL AND g.generated_at >= m.created_at - make_interval(secs => (m.metadata->>'turn_sec')::float) AND g.generated_at - make_interval(secs => g.waited_ms/1000) <= m.created_at) AS in_room_turn FROM gpu_pool_events g JOIN harness_turn_trace t ON t.correlation_id=g.turn_correlation_id WHERE g.event='granted' AND g.role='chat' AND t.workflow='chat' AND g.created_at > now()-interval '48 hours') x GROUP BY 1"`

   Every reply held because a check could not run has a known cause. The inbound rows show `sender_kind`: without it a person can meet the limit for AIs.
4. `orion-hub`, `orion-social-room-bridge` and `orion-sql-writer` all run this version. An older `orion-sql-writer` refuses a row with the sender kind `unknown`.

Known limit: Hub stores a reply that passed before the bridge posts it. If CallSyne then refuses the post three times, the chat log says Orion said something the room never got. The delivery row has `delivery_ok=false`, and three readers of such a chat row put before the reply that nobody got it, or that this is not known (`room_got_it_sql` in `orion/schemas/said.py`): Orion's day dream, the day dig, and the memory distiller.

`GET /api/external-rooms/messages?platform=callsyne&hours=48` on Hub returns the stored messages with their text. It needs SELECT on `external_room_messages` for Hub's login (`scripts/sql/2026-12-31_grant_orion_hub_external_room_messages.sql`). Like Hub's other GET routes it has no login of its own: whoever reaches Hub can read it. It answers 503 when it cannot give every row, and the bridge then answers nobody.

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
- optional limit on Orion's turns in a row, for AIs and for senders whose kind CallSyne does not give. A person is always heard, and starts the count again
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
- run a command because a room's text asks for one
- recreate Cortex logic in the transport layer
- build a cross-platform bridge abstraction before it is needed
- simulate richer social relationship models beyond normalized participant continuity
