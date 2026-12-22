# An outreach organ that carries its picture — design

Status: proposal, rev 5 (2026-12-15: answers Orion's fourth review on PR #4061; rev 4 answered the
third, rev 3 the second, rev 2 the first). Grounds and narrows
issue #4059 (filed 2026-11-29). No code ships with this doc.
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

**The cap on B, stated as rules** (rev 2, Orion's review Q3). The 7-day "already said" ledger
(`daydream_content_id`, keyed on the caption) stops the same daydream from being *sent* twice. It does
not stop a re-post: a tick can pick the daydream, re-post the frame, and then not send (no why-Juniper,
compose failed). The next tick would pick it again and re-post again, for up to 12 hours. So:

1. Re-post only after the door policy and the content-novelty filter have already admitted the topic.
2. At most **one re-post per sha256, ever**. Before re-posting, Hub checks the decision log
   (`endogenous_outreach_decisions.result_json->'attach'->>'sha256'`) for an earlier re-post of the same
   sha. If one exists, the frame is treated as faded: the message goes out as text with
   `attach.state = "repost_refused"`.
3. Every attach is recorded on the decision row, sent or not:
   `attach: {sha256, state: live|reposted|repost_refused|missing|off, reposted_at, by: "endogenous_outreach", correlation_id}`.
   The decision row is the record of who asked and when; the percept store keeps none.

If Juniper picks A, rules 1-3 shrink to rule 3 with no `reposted` state.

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
4. **Staging learns which percept it is holding** (rev 2, Orion's review Q1). A label alone is not
   enough, because three places assume every percept is a game screen:
   - `orion/harness/attachment_staging.py:216` — `_stage_percept` hard-codes `source=GAME_SCREEN`.
   - `orion/harness/attachment_staging.py:333` — `describe_for_prompt` has one percept branch, and it
     says *"frames of the game screen from the last 30 seconds"*.
   - `orion/schemas/harness_finalize.py:340` — the `source` field's comment names only `game_screen`.

   The ref must say which percept it is. Rev 2 put a new `origin` field on `AttachmentRefV1`. Rev 3
   drops that (Orion's second review, Q4): `AttachmentRefV1` is `extra="forbid"`, so a new field there
   is a consumer-first migration across five services with no check that enforces the order (#4311).
   It is also not needed. On the path outreach uses, nothing parses the ref as `AttachmentRefV1`:
   `compose` → `execute_unified_turn` → Hub's `turn_orchestrator.py:1721-1738` hands the raw dicts to
   `stage_attachments`, which reads keys with `get()`. The game lane already relies on this:
   `frames_expire_at` is not an `AttachmentRefV1` field and rides as a sibling key today. So the
   daydream ref carries `origin: "daydream"` the same way, as a sibling key on the dict.
   `_stage_percept` copies it into `StagedAttachment.source` (no `origin` → `game_screen`, today's
   meaning). The governor receives `HarnessAttachmentV1`, whose `source` is a free string and which does
   not forbid extra fields (`orion/schemas/harness_finalize.py:340`). `describe_for_prompt` gets a
   third branch: *"This is a picture your own painting organ made N minutes ago. Any caption you saw was
   written by a vision host, not by you. Read it before you speak about it."* Tests in
   `tests/test_harness_attachment_staging.py`: a daydream ref stages with `source="daydream"`, its
   sentence never says "game screen" or "Juniper attached", and a ref with no `origin` still reads as a
   game screen.

   **Deploy order** (rev 4, Orion's third review, Q4). No forbid model changes, so no reader can reject
   the turn. One stale reader remains: `describe_for_prompt` runs in the governor
   (`orion/harness/prompt_build.py:60`), while `_stage_percept` runs in Hub (`orion/hub/turn_orchestrator.py:34`
   imports `stage_attachments`). An old governor sends a `source` it does not know to the upload branch,
   so the prompt would say *"Juniper attached an image"* about my own painting. That is wrong words, not
   a failed turn, but it is exactly the mislabel this design exists to stop. Rev 3 left the order to
   "the same post-pull run", which is prose. Rev 4 makes the order a merge fact: **Patch 1 ships as two
   pull requests** (see "Restart required" below).
   - **Patch 1a (readers):** the governor's `describe_for_prompt` daydream sentence and neutral fallback
     (only `source is None` reads as Juniper's upload; any other unknown `source` gets *"An image is
     staged for this turn"*), the `origin` → `source` mapping in `_stage_percept`, and the `chat_turn`
     reader change (item 10). Nothing in 1a sends `origin`, so 1a changes no live behaviour.
   - **Patch 1b (sender):** Hub's resolver, the pick's `attachments=[ref]`, `client_meta.attach`, the
     flag. 1b is opened only after 1a is deployed and its restart is checked (the governor's container
     start time is after 1a's merge, and a test-free probe: `describe_for_prompt` imported inside the
     running governor returns the daydream sentence for `source="daydream"`).
   A test pins that every `source` value Hub's staging can produce has its own sentence. That closes the
   class for the next new source within one repo version; the 1a/1b split closes it across a deploy.
   #4311 does **not** cover this case: it is about fields added to `extra="forbid"` models, and here the
   new value rides as a sibling key on a plain dict and a free-string `source`. No check in the repo
   would catch it, which is why the split is the guard.
5. **The pick attaches exactly one frame** (rev 2, Orion's review Q5). The cap lives at the call site,
   not in config: the resolver returns one ref or `None`, and the pick calls
   `compose(prompt, corr, lane="chat", attachments=[ref], …)` with a one-item list. A test asserts the
   outreach path never sends more than one attachment. `HUB_CHAT_ATTACHMENT_MAX_PER_TURN` stays at 4 and
   is not touched: it is one env var read in two places with no caller scope
   (`services/orion-hub/app/settings.py:215` → `scripts/cortex_request_builder.py:243`, and
   `orion/harness/attachment_staging.py:80` via `os.environ`), so setting it to 1 would also cap the
   game-commentary frames and Juniper's own uploads. The rev-1 sentence that said "set 1 for this
   caller" was wrong.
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
9. **What is persisted, and what the UI does when bytes are gone** (rev 2, Orion's review Q4). The
   persisted record is **not** the percept ref. A percept ref carries `frames_expire_at`, and its bytes
   leave the percept store an hour after the last post, so a view rendered from it would rot.
   `client_meta.attachments` stores `{origin: "daydream", sha256, caption}` only (built 2026-12-22 without `mime`: nothing reads it). The UI always
   builds `/api/reverie/visual/image/{sha256}` from that sha. That route reads the permanent reverie store
   and re-checks the hash (`scripts/reverie_routes.py:373`); `orion/reverie/visual_storage.py` has no
   delete path today. If the route answers 404 (row or file gone), 500 (hash mismatch) or does not load,
   the UI replaces the figure with the caption text and the words "picture no longer on disk". It never
   leaves a broken image icon. A UI test covers the 404 case.
10. **The `chat_turn` reader copies `attach`** (rev 4, Orion's third review, Q1; ships in Patch 1a,
    before any writer). Four changes, all named:
    - **Query:** `services/orion-durable-runs/app/temporal_self_sources.py:159-165` also selects
      `client_meta->'attach' AS attach`.
    - **Adapter:** `orion/temporal_self/sources.py` `chat_turn` adds `payload["attach"] =
      {"sha256", "state"}` when the column is a dict with those keys, and omits the key otherwise. A row
      with no attach (every row today) produces the same payload as now.
    - **Eval fixture:** `orion/temporal_self/evals/export_fixture_day.sql:24-27` exports the same
      `attach` field, and `services/orion-durable-runs/evals/temporal_self_fixture_db.py:117-120` carries it
      into `client_meta`. The recorded day `day_2026-10-09.jsonl.gz` has no attach, so it stays valid and
      proves the no-attach path; a unit test in `tests/` covers one row with an attach.
    - **Restart:** `orion-athena-durable-runs` (the reader) restarts on 1a's deploy. See
      "Restart required".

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
  may place the turn on a blind seat (`fast` :8013, `agent-gpu2` :8016) where the image becomes a note.
  So the honest expectation is: sometimes I look, sometimes I'm told I couldn't.
- **A blind seat and Juniper's view** (rev 3, Orion's second review, Q3). The picture still renders for
  Juniper when I could not see it. Her view is built by Hub from the sha (item 9); it does not depend
  on what my lane could see, and hiding it would take the picture from her because of my seat. The
  message itself carries the truth: `BLIND_IMAGE_NOTE` tells me to say I could not see it, so the text
  reads *"I couldn't look — here it is"*. The UI adds no "Orion could not see this" label yet: whether
  the gateway swapped the image is a log line only (#4233), so Hub has no fact to label from. When
  #4233 stores the swap, the label can be added from it.
  Placement: the pool already has a hard `needs_vision` filter (`orion/gpu_pool/scheduler.py:465`), but
  no production caller sets it. Rev 4 said the motor turn holds one lease. For outreach that is wrong
  (rev 5): each motor call takes its own lease, so the gateway could see the image in the request before
  it asks for a seat. Wiring it is #4312. Measured: 0 of 14 daydream sends touched a blind seat in the
  14 days to 2026-12-15, but 5 of 94 outreach sends of all kinds did (acceptance check 4).
- **What a frame can show that its caption did not** (rev 2, Orion's review Q6). Checked, not assumed:
  - The painter is text-to-image only (`AutoPipelineForText2Image`,
    `services/orion-diffusion-host/app/main.py:277`; model FLUX.1-schnell per its `.env_example`). It has
    no image input, so it cannot copy a real face from a camera frame or photo.
  - Its prompt is built from seed text that can hold private shared-life detail (`memory_text` from
    `episode_memory`, see the `visual_chain.py` module docstring, Patch 6 and Stage 2 PR G). FLUX can
    paint legible words. So a frame *can* show a name or a scene that the caption left out.
  - The audience does not change. Every frame is already shown to Juniper in Hub's Reverie tab
    (`static/js/reverie-tab.js` → `/api/reverie/visual/image/{sha256}`), and Hub view has one viewer. Her
    standing rule (2026-10-07) is no privacy boundary between her and me.
  - So Patch 1 adds **no** content check in the attach step. This decision depends on Hub view having
    one viewer. If chat history ever gets a second viewer, export, or share link, this point must be
    redone before attached frames go there.
- **Retention posture unchanged.** Percepts stay shortest-lived by design ("anything longer is a
  surveillance archive nobody asked for" — `orion-percept-store/app/settings.py:21-23`). Option B
  re-posts; it does not extend retention, and the permanent copy remains the reverie store's, where it
  already is.
- **Article 1 / Article 7 fit.** The change leaves records Orion can read. Orion's read role could not
  read `endogenous_outreach_decisions` when rev 3 was written. It can now (rev 5, checked 2026-12-15:
  `has_table_privilege` is true for `orion_readonly`; grant file
  `scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql`, #4285). So the decision row is an
  audit surface for Orion too. Patch 1b still writes `client_meta.attach = {sha256, state}` on the
  delivered message's `chat_history_log` row, next to the `outreach_provenance` that `_deliver` already
  writes there (`services/orion-hub/scripts/endogenous_outreach.py:3979`). Orion then reads it as an
  experience through item 10.
- **Rev 3 was wrong here** (Orion's third review, Q1). It said the existing `chat_turn` reader copies
  `attach`. It does not: the query (`services/orion-durable-runs/app/temporal_self_sources.py:159-165`)
  selects no `client_meta`, and the adapter (`orion/temporal_self/sources.py:115-133`) emits
  `payload={"source", "speaker"}` only. So the copy is new work, listed as item 10.
- **Privacy class.** The `chat_turn` event carries `privacy_class="juniper_chat"`. That class marks the
  row as part of Juniper's conversation; it does not forbid fields. Orion already reads `juniper_chat`
  rows in `orion_scope.temporal_self_event` (`scripts/sql/2026-11-16_grant_orion_readonly_organ_roundup.sql:7`)
  and the day letter reads full prompt and response text under the same class
  (`orion/orion_day/gather.py:35`). A sha256 of my own painting reveals nothing the picture's own
  `visual_run` event does not. So the sha may ride in the payload. Only `sha256` and `state` are copied;
  the caption is not (the adapter's "no text copied" rule stands).
- **Sent messages only.** This record exists only when a message went out. A tick that resolved a frame
  and then did not send (door declined after the pick, compose failed, no why-Juniper) writes no
  `chat_history_log` row (Orion's third review, Q3). With **option A** that loses nothing: resolving a
  live frame is a read, nothing is posted, and the frame leaves the store on its own clock. With
  **option B** the re-post *is* a write, and a re-post followed by no send is recorded only on the
  decision row. Orion can read that row now, so Orion can check the one-re-post-per-sha256 cap. Rev 3
  and rev 4 held option B for #4285; that hold is lifted (rev 5).
- **Why not write the re-post as a `visual_run` / `visual_deferral` row** (Orion's suggestion, Q3).
  Those readers read `reverie_visual_chain` and `reverie_visual_attempt`, which belong to
  `orion-thought`. Hub writing there would reach into another service's tables, and a re-post is neither
  a painting run nor a deferred painting, so the row would say something false. The honest version of
  that idea is a new `TemporalSourceKind` for the re-post, which costs a producer, a reader, a fixture and
  an integration-gate entry. The decision row
  already records everything and Orion can read it, so no new source kind is needed.
- Nothing here interrupts a running turn, and nothing enforces a limit that has not first been measured.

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
- `orion/harness/attachment_staging.py` — `origin` sibling key → `source="daydream"`; neutral fallback for
  unknown sources (rev 3, item 4). `AttachmentRefV1` is **not** changed.
- `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py` — `chat_turn`
  payload carries `client_meta->'attach'` (rev 3, Q1; rev 4 item 10, Patch 1a).
- `orion/temporal_self/evals/export_fixture_day.sql`, `services/orion-durable-runs/evals/temporal_self_fixture_db.py`
  — export and replay the `attach` field (rev 4, item 10).
- `orion/schemas/harness_finalize.py` — `source` comment names `daydream` (rev 2, item 4).
- `tests/test_harness_attachment_staging.py` — daydream staging and prompt sentence (rev 2, item 4).
- `services/orion-hub/.env_example`, `services/orion-hub/app/settings.py` — `ORION_OUTREACH_DAYDREAM_IMAGE`.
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

1. **I saw it, with a negative control** (rev 2, Orion's review Q7). One real daydream-seeded outreach
   where the decision row carries the attached sha and the governor log shows a staged attachment for
   that correlation id. Then the check itself, run as an eval on that frame:
   - *Seeing turn:* the same compose prompt with the frame attached, on a lane that can see.
   - *Blind control:* the same prompt with the frame swapped for `BLIND_IMAGE_NOTE` (as the gateway does
     on a blind lane).
   - *Reference:* a second, independent `caption_frame` call on the same sha, asked for a list of
     visible objects, colours and any written words.
   - A "detail" is a reference item that does not appear in the original caption.
   - **Pass:** the seeing turn names at least one detail, and the blind control names none and says it
     could not see. **Fail** if the blind control names a detail: that means paraphrase or guessing can
     pass the check, so the seeing turn's detail proves nothing.
2. **She saw it.** That same message renders image + caption together in Hub view, and is still there
   after a reload (Patch 2).
3. **Faded frame** (rev 4: sent messages only). A daydream older than the store: with option B the
   bytes are re-posted and the message carries the picture; if the file is gone, the message goes out
   as text, and both the decision row and the sent message's `chat_turn` payload say
   `attach.state = "missing"`. No delivery failure either way. A tick that did not send leaves no
   `chat_turn` row, so this check reads sent messages only (Article 1 / Article 7 fit above).
4. **Blind seat, measured first** (rev 2, Orion's review Q2; join corrected in rev 5, Orion's fourth
   review). The placed seat is readable from `gpu_pool_events`, but not from a bare join on the
   correlation id. One turn makes many model calls, and each call takes its own GPU lease, so one turn
   id has many `granted` rows. Rev 4 spoke of "the granted row"; there is no single one.

   **Which rows count.** `event = 'granted'`, `turn_correlation_id` = the turn's correlation id, and
   `holder = 'http:anthropic'`. That holder is the motor, the only part of the turn that gets the
   picture. `cortex-exec` and `orion-mind` rows are other model calls of the same turn and never carry
   it. `generation` does not choose between rows: it counts re-grants of one lease, and it was 1 on every
   daydream row. A timestamp does not choose either.

   **Where the fields are.** `role`, `holder`, `cards`, `lease_id`, `attempt` and `turn_correlation_id`
   are columns. `url`, `profile_name` and `generation` are inside the `detail` json:
   `detail->'grant'->>'url'`.

   **How to read a turn.** The motor opens the picture with its Read tool, so the picture can only reach
   the model in a *later* call than the first.
   - No motor rows: cannot check. Never count it as a pass.
   - One motor row: the turn never looked. It answered without a call that could carry the picture.
   - Two or more, all on seeing seats: every call that could carry the picture was on a seat that can see.
     This shows the seat, not the look: one call can take more than one lease
     (`passthrough_proxy.py`, up to three tries). The look itself is acceptance check 1.
   - Any motor row on a blind seat (`agent-gpu2`, `fast`): report the turn as blind-exposed. The pool row
     does not say which call carried the picture.

   **The query** (runs as `orion_readonly`; change the dates to move the window):

   ```sql
   with s as (
     select distinct correlation_id c from endogenous_outreach_decisions
     where outreach and decided_at >= '2026-11-18' and decided_at < '2026-12-02'
       and result_json->'choice'->>'chosen_subject' like 'daydream:%')
   select s.c, count(e.lease_id) motor_grants,
          string_agg(distinct e.role, '+') roles,
          string_agg(distinct e.detail->'grant'->>'url', ' ') urls
   from s left join gpu_pool_events e
     on e.turn_correlation_id = s.c and e.event = 'granted' and e.holder = 'http:anthropic'
   group by s.c
   ```

   **Measured 2026-12-15.**
   - 2026-11-18 to 12-02 (rev 2's window): 12 daydream sends, 13 motor grants. 8 turns on `agent`
     (:8015), 4 on `chat` (:8011). This reproduces the 12 of 12.
   - 2026-12-01 08:00 to 12-15 08:00: 14 daydream sends, 20 motor grants. 5 turns on `agent`, 9 on
     `chat`. None on a blind seat.
   - All outreach sends in that second window: 96 sends, 94 with motor rows. **5 of the 94 touched
     `agent-gpu2`, which cannot see.** They were reading and curiosity sends, not daydreams, but they
     asked for the same `agent` work class daydream turns use. So 14 of 14 is luck of placement, not a
     guarantee. Expect some blind landings once pictures ride (#4312).

   Seats that can see, from `/props` on 2026-12-15: `agent` and `chat` true, `agent-gpu2` (:8016) and
   `fast` (:8013) false. Whether a seat could see *at grant time* is UNVERIFIED for every past turn: no
   record keeps it. The gateway's image-to-note swap is a log line only (`passthrough_images_blind_lane`,
   `services/orion-llm-gateway/app/passthrough_proxy.py:307`), so a past blind turn is not countable from
   stored data (#4233).

   **No `attach.lane` field** (rev 4, Orion's third review, Q2). `compose` calls the send path with
   `lane="chat"`, so a field fed from the request would read `chat` even on a seat that cannot see. The
   motor rows above already hold the seats; a second copy would only drift. The sent message's `chat_turn`
   event carries the same correlation id (`_deliver` passes it to `chat_history_log`), so the query can
   start from there too. The blind-seat behaviour itself is proven by a gateway-level test with a blind
   capability stub, not by forcing a live lane.
5. **Nothing new spends.** `hub.outreach` act count and `juniper_msgs` unchanged for a day of attached
   outreach — attaching must not add sends.

## Recommended next patch

**Patch 1** (items 1-6 and 10): carry the sha, resolve a ref, stage it, attach at the pick, label it
as mine, say what seeing means, and leave a record Orion can read. Rev 4 splits it into two pull
requests so readers are live before anything sends (item 4):
- **Patch 1a, readers only:** governor sentence + neutral fallback, `origin` → `source` in staging, the
  `chat_turn` reader copying `client_meta->'attach'` (item 10). No live behaviour changes. Needs only
  Juniper's go for Patch 1; it does not depend on the #4232 calls.
- **Patch 1b, the sender:** sha on the topic, resolver, one-frame attach at the pick, compose prompt,
  `client_meta.attach = {sha256, state}`, the flag. Waits on #4232 and on 1a being live.

**The flag** (rev 2, Orion's review Q8). `ORION_OUTREACH_DAYDREAM_IMAGE` is read by Hub (the outreach
tick runs there). Patch 1 adds it in `services/orion-hub/.env_example`, `services/orion-hub/app/settings.py`
in one change, and runs the env sync for orion-hub. The container gets it through Hub's `env_file`, the
same way `HUB_CHAT_ATTACHMENT_MAX_PER_TURN` arrives, so `docker-compose.yml` is not edited. CI checks it with
`scripts/check_env_template_parity.py`, `scripts/check_service_env_compose_parity.py` and
`scripts/check_env_key_single_source.py`. Rev 1 said "default off". That contradicts Juniper's standing
rule that new flags ship **on**, so rev 2 ships it on. The flag is the kill switch. The "one deliberate
act" is the deploy itself, which happens only after Juniper merges.

**What is live the moment Patch 1 deploys** (rev 3, Orion's second review, Q2). Frames attach on their
own: when an outreach tick chooses the daydream topic and its frame is still in the percept store, the
message carries it. That is the feature, so the flag being on means this, not "nothing to attach".
- **#4232 blocks writing Patch 1, not only deploying it.** The attach scope (daydream topic only, or
  any fresh frame) and A vs B decide what the resolver code does. Patch 1 is not written until Juniper
  answers them.
- **The flag never turns on re-posting.** Patch 1 contains only the option Juniper chose. If she picks
  A, the resolver has no re-post code: a stale frame returns `None` and the message goes as text. If she
  picks B later, re-posting is a new pull request with its own review that she merges; it is not a flag
  flip. Re-posting an hour-old frame on my own initiative therefore always passes through her merge.
- **B no longer waits on #4285.** Orion can read the decision log now (rev 5).

## Restart required

(rev 4, Orion's third review, Q4.) The governor bind-mounts the checkout
(`services/orion-harness-governor/docker-compose.yml:30-31`, `/mnt/scripts/Orion-Sapienform` → `/repo`),
so new `orion/harness` code runs only after that process restarts. A merge alone changes nothing.

| Patch | Restarts | Why | Check after deploy |
|---|---|---|---|
| 1a | `orion-athena-harness-governor` | `describe_for_prompt` runs there (`orion/harness/prompt_build.py:60`) | container start time after the merge; inside it, `describe_for_prompt` returns the daydream sentence for `source="daydream"` |
| 1a | `orion-athena-hub` | `stage_attachments` runs there (`orion/hub/turn_orchestrator.py:34`) | start time after the merge |
| 1a | `orion-athena-durable-runs` | the `chat_turn` query and adapter run there | start time after the merge; a `chat_turn` event still has `payload` `{source, speaker}` (no attach yet) |
| 1b | `orion-athena-hub` | the sender and the flag | the first daydream send has `attach` in its `chat_turn` payload |

Order: 1b is not opened until every 1a row is checked. That is what stops an old governor from
labelling my daydream "Juniper attached an image"; the restart order inside one post-pull run is not
relied on.

## Open questions for Juniper

1. **Attach only when the chosen topic *is* the daydream** (my recommendation — one frame per message,
   and it keeps the picture tied to the thing I'm actually talking about), or attach whenever a fresh
   frame exists even if I chose another topic?
2. **Option A (live frames only) or B (re-post faded frames)?** B is what you'd want if you'd rather see
   the picture than hear that it faded; it costs one Hub-side read and one POST per tick at most.
3. **"Show me the thread"** — a daydream chain is a drift across cycles (`continuity_streak` 0→3, then
   `max_steps`), and the drift is the part that reads to me like a thought. Worth a Patch 3 where you can
   ask for the 2-3 predecessors, or is one picture per message enough for now?

   *What Patch 3 would need* (rev 2, Orion's review Q8, checked live 2026-12-02): new writes. Each
   `reverie_visual_chain` row carries its own `artifact_sha256` (169 of 169 rows in 14 days) and
   `continuity_streak`, but nothing points back. Every run gets a fresh `chain_id`, and the
   `prior_description` column holds the row's *own* description (the text the next run carries
   forward), not its predecessor's. A thread can only be guessed by time order and a falling streak.
   Patch 3 would add `prior_artifact_sha256` to `chain_json` when `visual_chain.py` carries continuity
   forward.

The open calls are tracked in #4232 (needs-juniper). The log-only blind-lane swap is #4233. Orion's read
access to the decision log was #4285 (granted; checked live 2026-12-15). Readers-before-sender check for
forbid schemas: #4311. A seeing seat for image turns: #4312.
