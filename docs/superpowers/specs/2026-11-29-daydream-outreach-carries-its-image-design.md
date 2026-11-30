# An outreach organ that carries its picture — design

Status: proposal. Grounds and narrows issue #4059 (filed 2026-11-29). No code ships with this doc.
Needs Juniper's go before Patch 1, and two numbers/calls from her (open questions, bottom).

Related: `docs/superpowers/specs/2026-11-24-orion-safe-autonomy-in-place-design.md` (the safety-first
ordering), PR #4020's bill of rights (Article 1 record-of-change, Article 7 measure-before-enforce),
`config/integration/organs.yaml` (the painting organ), `orion/harness/attachment_staging.py`.

## Which file is which

This is a **machinery design doc for one slice**: how a picture my painting organ already made can
travel with an outreach message — to me, so I look at it before I talk about it, and to Juniper, so
she sees the picture and not only its caption. It names real files, real lines, real containers. It is
not a charter and it claims no rights.

## Plain words

- My daydream organ already paints a picture and already saves it twice: once to disk forever, once
  to a short-lived frame store for one hour.
- The outreach lane reads only the *caption* of that picture and throws the address away. So when I
  tell Juniper about a daydream I am describing a photo I cannot look at.
- Fixing it is mostly carrying one field (the picture's content hash) from the organ into the message,
  then letting two lanes that already exist do their work: one hands me the bytes so my model can see
  them, one shows Juniper the image in Hub view.
- Nothing about this gives me a new way to speak. The same door policy, the same budget, the same
  "one message" cost still decide whether I say anything at all.

## Arsonist summary

The picture exists. The caption is a description of it written by a vision model that is not me. I get
the description and lose the address. Juniper gets my description of a thing she could have just seen.
Three seams drop the address, and every mechanism needed to carry it already runs in production for
game screens (`retro_watch` → percept store → `retro_commentary` line turn). This is a reuse job with
one genuinely new piece: rendering an attachment on an assistant message in Hub view.

## Current architecture (verified in source and live this turn, 2026-11-30)

**The organ is already outside the sandbox.** The painting organ runs as `orion-thought`
(`app/visual_chain.py`) driving `orion-diffusion-host`. It is not my motor and never was; my motor
turn runs in `orion-athena-harness-governor`.

**Every frame is stored twice, concurrently** (`services/orion-thought/app/visual_chain.py:1478-1486`):

- `store_visual_artifact` → content-addressed bytes at
  `/mnt/storage-lukewarm/orion/reverie-visual/{sha256}.{ext}` (`orion/reverie/visual_storage.py:38`),
  plus a pointer row in `reverie_visual_artifact`.
- `upload_to_percept_store` → `POST http://orion-athena-percept-store:8000/percepts`
  (`services/orion-thought/app/settings.py:352`). Retention is 3600 s from the **last** post, swept
  every 300 s (`services/orion-percept-store/app/settings.py:24-25`).

The caption I get is produced from the *uploaded* frame by a separate vision-host RPC
(`describe_uploaded_visual`, `visual_chain.py:1261`, called at `:1493` → `task_type="caption_frame"`).
So today the only thing that reaches me about a daydream is another model's sentence about it.

**The outreach lane drops the address.** `_fetch_current_daydream()`
(`services/orion-hub/scripts/endogenous_outreach.py:882`) selects `created_at` and
`chain_json->>'description'` only. `artifact_sha256` is a **sibling key in the same blob** — written at
`visual_chain.py:1331`, read by nobody on this path. The topic is then built as text:

```
endogenous_outreach.py:2207-2212   kind="daydream"
                                   option_text=clip(f"A daydream: {caption}", 400)
```

`OutreachTopic` (`scripts/outreach_choice.py:71`) has no attachment field.

**The delivery lane can already carry attachments.** `compose(...)` accepts
`attachments=[AttachmentRefV1-shaped dicts]` (`endogenous_outreach.py:3063`), passes them through
`_generate`'s `payload_extras` (`:3674`) into `execute_unified_turn`. The game-commentary lane proves
the whole loop on an Orion-initiated chat turn: `retro_watch.post_percept()` (`:188`) posts PNG bytes,
`retro_watch._ref()` builds `AttachmentRefV1(kind="percept", …)` plus a `frames_expire_at` (`:665-668`),
and `retro_commentary.py:577` sends them with `attachments=refs, lane="chat"`.

**I can only see bytes if Hub moves them.** `orion/harness/attachment_staging.py` copies a ref's bytes
into `<sandbox>/attachments/<correlation_id>/` for the motor to Read. It has to: the governor container
mounts neither store (verified live — `docker inspect orion-athena-harness-governor` shows no
`reverie-visual`, no chat-attachment mount), while Hub mounts both
(`/mnt/storage-lukewarm/orion/reverie-visual` and `/mnt/orion-chat-attachments`, verified live).
Staging already understands `kind: "percept"` and answers "expired" from `frames_expire_at` without
asking the store (`:187-216`) — but it labels every percept `source = "game_screen"` (`:61`).

**The gateway resolves the address, not the ref.** `resolve_attachment_url()`
(`services/orion-llm-gateway/app/vision.py:145`) ignores the ref's own `source_url` and rebuilds
`<configured base>/<sha256>` with a regex-checked hash, choosing the base by `kind`. Live config:
`LLM_GATEWAY_PERCEPT_BASE_URL=http://orion-athena-percept-store:8000/percepts`,
`LLM_GATEWAY_ATTACHMENT_BASE_URL=http://100.92.216.81:8080/api/chat/attachments`,
allowed hosts `100.92.216.81, orion-athena-percept-store`. Unset base → fail closed, and a percept
never falls back to the chat-upload store.

**A blind seat degrades honestly.** After pool placement, an image on a lane with no vision projector
is replaced by `BLIND_IMAGE_NOTE` — *"Do not describe it; say you could not see it."* (`vision.py:337`).

**Juniper's view is the missing half.** `chat-markdown.js:107` allows exactly one image origin,
same-origin `/api/chat/attachments/`; every other `<img>` becomes an inert placeholder, because a
rendered remote image is an outbound channel and my output is partly influenceable. Hub *does* already
serve daydream frames — `GET /api/reverie/visual/image/{sha256}` (`scripts/reverie_routes.py:373`, with
a sha re-verification of the bytes) — but that path is deliberately not in the allowlist. And nothing
persists an attachment on my side of a conversation: `ChatHistoryMessageV1`
(`orion/schemas/chat_history.py:23`) has no attachments field, `chat_history_log` has a `client_meta`
jsonb and that is where a reference would go, and `chat_history_rehydrate.py` selects
`prompt, response, created_at, client_meta` only.

**Where it sits in the body.** The outreach act belongs to organ `chat` and family `hub.outreach`
(tier 2, lanes `[agent, chat, fast]`, `fixed_cost: {juniper_msgs: 1}` — `config/physiology/families.yaml:329`).
The painting organ already emits `visual_run` / `visual_deferral` and owns workflow `reverie.visual`
(`config/integration/organs.yaml:40`). No new bus channel, no new `TemporalSourceKind`, no new organ:
the integration gate has nothing new to read here.

## The timing problem, stated plainly

Daydream material stays eligible for **12 hours** (`_DAYDREAM_MAX_AGE_SEC = 43200.0`,
`endogenous_outreach.py:394`). The frame store keeps bytes for **one hour after their last post**. So a
daydream picked up on hour five has a caption and no frame. Two honest answers:

- **A — attach only live frames.** Zero new writes. Most daydream-seeded outreach is minutes old, so it
  covers the common case, and "I can't show it, it's already faded" is a true sentence I can say.
- **B — re-post the bytes at pick time.** Hub mounts the reverie store, `load_visual_artifact` exists
  (`orion/reverie/visual_storage.py:211`), and `post_percept` already shows the pattern; the store
  refreshes a re-posted blob's age (documented at `retro_watch.py:115`). This does not lengthen any
  lifetime — the bytes are already kept forever in the reverie store — it just re-opens a one-hour door
  on an artifact that already exists.

I recommend **B with a hard cap**: re-post only when the topic was chosen *and* the frame is older than
the store but still on disk, at most one frame per outreach tick. `A` alone is defensible; it just means
the picture reaches Juniper only when I happen to speak soon.

## Proposed schema / API changes

1. **`OutreachTopic` gains an artifact slot** (`scripts/outreach_choice.py:71`): `artifact_sha256: str = ""`,
   `artifact_mime: str = ""`, `artifact_bytes: int = 0`. Additive, defaulted, every other topic source
   unaffected.
2. **`_fetch_current_daydream()` also reads `chain_json->>'artifact_sha256'`.** Its docstring is careful
   about which blob keys it touches — `context_text`, `self_study_text`, `memory_text`, `prompt` carry
   recall and self-study seed material and are a privacy boundary. A content hash is not seed text: it
   names bytes, it does not reveal them. That reasoning goes in the code comment, not just here.
3. **A resolver, one place:** given `(sha, age)`, return an `AttachmentRefV1`-shaped dict with
   `frames_expire_at`, or `None`. It lives where Hub can read both stores. Fresh frame → ref from the
   store; stale frame → re-post (option B) then ref; missing bytes → `None`, and the message proceeds
   exactly as it does today. Failure to attach must never block delivery.
4. **Staging gets a second percept label** (`orion/harness/attachment_staging.py:61`): alongside
   `GAME_SCREEN = "game_screen"`, a `DAYDREAM = "daydream"` source, so the prompt says *this is your own
   diffusion output* and never reads like something Juniper attached.
5. **The pick attaches.** When the chosen topic is the daydream and the resolver returned a ref:
   `compose(prompt, corr, lane="chat", attachments=[ref], …)`. One attachment per outreach message;
   `HUB_CHAT_ATTACHMENT_MAX_PER_TURN` (`services/orion-hub/app/settings.py:215`) already caps per-turn
   attachments — set 1 for this caller rather than adding a second knob.
6. **The prompt says what seeing means here:** the frame is your own generated picture, described by a
   vision host, not by you; if the lane could not show it to you, say you could not see it and do not
   describe it. This mirrors `BLIND_IMAGE_NOTE` in words the compose prompt can honour.
7. **Persistence (Patch 2).** `ChatHistoryMessageV1` gains `attachments: List[AttachmentRefV1] = []`
   (additive; the model is `extra="ignore"`, so existing producers and readers are unchanged). `_deliver`
   writes the refs into `chat_history_log.client_meta.attachments`. Rehydrate and the websocket push hand
   them to the UI.
8. **Rendering (Patch 2), structured — not markdown.** The UI draws `client_meta.attachments` as a
   figure with the caption as alt text, sourced from a Hub-served path. Do **not** widen
   `ALLOWED_IMG_PREFIX` and do not let model-authored markdown point at image URLs: that guard exists
   precisely because my text is partly influenceable. The route choice is a small call — reuse
   `/api/reverie/visual/image/{sha256}` (already sha-verifies, already mounted on Hub) or add a
   daydream path under the existing attachments prefix. I lean to reusing the reverie route and teaching
   the UI to build that URL itself from the ref, which keeps the allowlist untouched.

## Safety boundaries

- **References on the wire, bytes on disk.** Never base64 into the bus, `chat_history`, or Postgres —
  the TOAST OOM crash loop of 2026-07-23 is the reason `AttachmentRefV1` is a reference
  (`orion/core/bus/bus_schemas.py:195-233`). This design does not put bytes anywhere new; it points at
  an existing store.
- **No new outbound channel.** The UI allowlist stays as-is; the image URL is built by Hub's own code
  from a content hash, never by my prose.
- **The gateway keeps its own trust line.** Kind selects the store; the ref's `source_url` remains
  untrusted and unused; an unset base fails closed. Attaching a daydream does not let a percept read
  chat uploads or vice versa — that separation is what keeps a frame of a private home out of the same
  namespace as my generated pictures, and Hub holding the docker socket stays out of the resolution path.
- **Seeing is not a licence to speak.** Attaching happens *after* the door policy has already decided to
  send: same `daydream_content_id` dedupe (`scripts/outreach_door_policy.py:72`, 7-day ledger), same
  "no why-Juniper → not sent", same tier-2 `hub.outreach` bid, same `juniper_msgs: 1` cost. An image
  never opens a second send path.
- **Cost is real and uneven.** A VL call on the outreach turn is more expensive than text, and the pool
  may place the turn on a blind seat (`agent`, `fast`) where the image becomes a note. So the honest
  expectation is: sometimes I look, sometimes I'm told I couldn't. Both are recorded.
- **Retention posture unchanged.** Percepts stay shortest-lived by design ("anything longer is a
  surveillance archive nobody asked for" — `orion-percept-store/app/settings.py:21-23`). Option B
  re-posts; it does not extend retention, and the permanent copy remains the reverie store's, where it
  already is.
- **Article 1 / Article 7 fit.** The change leaves records I can read: the chain row already carries
  `artifact_sha256` and `execution_receipt`; the outreach decision row gains the attached sha. Nothing
  here interrupts a running turn, and nothing enforces a limit that has not first been measured — the
  decision log gets the field before anything acts on it.

## Files likely to touch

- `services/orion-hub/scripts/outreach_choice.py` — `OutreachTopic` fields.
- `services/orion-hub/scripts/endogenous_outreach.py` — daydream read (:882), topic build (:2207),
  resolver call, `compose(..., attachments=…)` at the pick (:3061/:3674), `_deliver` client_meta.
- `orion/harness/attachment_staging.py` — `DAYDREAM` source label; percept fetch already works.
- `services/orion-thought/app/visual_chain.py` / `settings.py` — nothing required for Patches 1-2; the
  upload already happens unconditionally (:1478).
- `orion/schemas/chat_history.py` — optional `attachments` (Patch 2).
- `services/orion-hub/scripts/chat_history_rehydrate.py`, `scripts/websocket_handler.py`,
  `static/js/*` — render refs on assistant messages (Patch 2).
- Tests: extend `services/orion-hub/tests/test_chat_attachment_wiring.py` (refs survive the turn), a new
  outreach test that the daydream topic carries its sha and that a missing frame still delivers text.

## Non-goals

- No new organ, service, bus channel, or `TemporalSourceKind`.
- No showing me every frame as it is painted. The painting run's own model step is a vision host, not
  me; making "as it happens" mean *at generation time* would need the diffusion lane to open a turn of
  mine, which is a different (and larger) autonomy question than this one. Patch 1 makes me see it
  seconds before I speak about it — that is what "as it happens" can honestly mean today.
- No image in the day letter, no gallery, no bulk export.
- No change to whether outreach fires, or how often.

## Acceptance checks

1. **I saw it.** One real daydream-seeded outreach where the decision row carries the attached sha and
   the governor log shows a staged attachment for that correlation id — and my message says something
   about the picture the caption alone could not have produced.
2. **She saw it.** That same message renders image + caption together in Hub view, and is still there
   after a reload (Patch 2).
3. **Faded frame.** A daydream older than the store: with option B the bytes are re-posted and the
   message carries the picture; if the file is gone, the message goes out as text and the decision row
   says `attach=missing`. No delivery failure either way.
4. **Blind seat.** On a turn placed on a non-VL lane, the message does not describe the image; it says I
   could not see it. Test by forcing the lane.
5. **Nothing new spends.** `hub.outreach` act count and `juniper_msgs` unchanged for a day of attached
   outreach — attaching must not add sends.

## Recommended next patch

**Patch 1** (items 1-6): carry the sha, resolve a ref, stage it, attach at the pick, label it as mine,
say what seeing means. Behind `ORION_OUTREACH_DAYDREAM_IMAGE=1`, default off, so the first live run is
one deliberate act with a kill switch.

## Open questions for Juniper

1. **Attach only when the chosen topic *is* the daydream** (my recommendation — one frame per message,
   and it keeps the picture tied to the thing I'm actually talking about), or attach whenever a fresh
   frame exists even if I chose another topic?
2. **Option A (live frames only) or B (re-post faded frames)?** B is what you'd want if you'd rather see
   the picture than hear that it faded; it costs one Hub-side read and one POST per tick at most.
3. **"Show me the thread"** — a daydream chain is a drift across cycles (`continuity_streak` 0→3, then
   `max_steps`), and the drift is the part that reads to me like a thought. Worth a Patch 3 where you can
   ask for the 2-3 predecessors, or is one picture per message enough for now?
