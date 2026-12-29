# Orion Vision Council

Consumes visual window summaries from the bus, asks cortex (verb `vision_council_interpret`) for scene interpretation, enforces evidence grounding, and publishes structured vision events. The foveal probe still calls the LLM gateway directly: it sends a camera-frame `percept` attachment.

Also publishes a bus-native `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s), independent of `CouncilService`'s own bus connection.

## V2 pipeline

```
VisionWindowPayload → evidence_transition (host label delta) → VisionSceneInterpretationV1 → enforce_evidence_grounding → VisionEventPayload
```

1. **Intake** — `VisionWindowPayload` arrives on the council intake channel (or via RPC request).
   **Captions per camera:** only streams in `COUNCIL_CAPTION_STREAMS` (comma list, default `cam0`) keep their captions. For every other stream (the walkway today) the council works on a copy of the window with `summary.captions` emptied and the caption-derived `summary.evidence.soft_labels` / `caption_count` removed. That copy feeds the prompt, the scene-summary fallback, grounding and projection. No soft-hint fallback. Reason: the walkway caption model guesses motion from one still frame, and the council copied its wording into unlabelled rows (spec `docs/superpowers/specs/2026-10-20-walkway-followups-context-spec.md`, item 3). The caption still reaches Orion as its own labelled `camera_caption` row from orion-vision-window. The unresolved percept keeps the full window, because it quotes the caption as "caption model said: ...". The stripped copy carries a non-text marker `summary.captions_withheld=true`. A window that held only a caption (no detector pass, `item_count` 0) is not sent to the LLM at all; it logs `[COUNCIL] caption_only_window skip` and still goes to the unresolved check (intake only; RPC always interprets). Stream ids match case-insensitively. Code: `app/caption_policy.py`; startup log line `[COUNCIL] caption_streams=...`.
2. **Evidence transition gate** — `evidence_transition.py` compares **believed** host labels (`summary.evidence.believed_hard_labels` when present) and person presence per stream. Council runs metacog only on `first_window`, `person_entered`, `person_exited`, `salient_labels_changed`, or `refresh_ttl` (fires every `COUNCIL_TRANSITION_REFRESH_SEC`, default `600`/10min — `0` disables it and means "never force"). Stable scenes otherwise skip LLM and publish nothing.

   **Structured reply failures:** `COUNCIL_LLM_MAX_TOKENS` defaults to 2048. A gateway reply with `raw.choices[0].finish_reason=length` is incomplete and is not parsed; the transition gate aborts that attempt so the next eligible window can try again. The existing deterministic person-presence fallback may still publish when host evidence supports it. Strict and salvage validation failures log only error paths and types, never rejected model text. If the model emits an entity object without a `label`, salvage uses its `type` only when that label appears in the window's current host hard-label evidence. An event candidate with an unsupported entity object is dropped with its narrative; if every supplied candidate is rejected, parsing fails and the next window retries. Dictionary objects are never stringified into event entity names or tags.

   **Incident, 2026-08-23/25:** this defaulted to `0` and a home-office scene's coarse `hard_labels` (chair/clothing/desk/door/person/table) legitimately never changed turn to turn, so the gate correctly and deterministically read `stable_scene` on every single window for 44+ continuous hours — `orion:vision:events` went completely silent with no error anywhere in the pipeline (vision-host kept running inference the whole time; council kept ticking the whole time). The gate was working exactly as coded; it just had no ceiling. `600` bounds the worst case to comfortably inside the 900s staleness cutoff `orion/situational/context.py` uses to decide "stale" vs "live", well below the ~5.5min average cadence of genuine scene changes.

   **Known, accepted gap:** `orion-thought` (reverie)'s own percept-freshness gate is tighter (`reverie_perception_max_age_sec=180s`) than this 600s ceiling, so on a genuinely static scene reverie still sees "no fresh percept" ~70% of the time (420 of every 600s) — a real improvement over ~100%-blind, but not "always fresh." Not lowered to 180s on purpose: that would force an LLM reconfirmation every 3 minutes even when nothing is happening, more often than genuine changes occur naturally. See `app/settings.py`'s comment on `COUNCIL_TRANSITION_REFRESH_SEC` for the full reasoning.
   **Stationary fixtures (2026-11-15, #3387):** a label change made only of labels in `summary.evidence.fixture_only_labels` (from orion-vision-window: every box of that label was a stationary fixture, such as a parked car) does not trigger. The gate logs `reason=fixture_only_change`, keeps the label set it last interpreted, and still refreshes on the TTL. At night the detector loses and re-finds far parked cars; each flip used to be one LLM call and one "a vehicle is observed" row. Known limits: the window keeps a label's fixture verdict from the last time it saw the label, so a fixture that leaves unseen (a parked car that drives off during a dropout, a person who sat still for 30 minutes and then left) is reported at the next TTL refresh, up to `COUNCIL_TRANSITION_REFRESH_SEC` later, as `refresh_ttl`. With that setting at `0` a fixture-only change is never interpreted: keep it above 0. A vehicle that arrives while a parked car is the remembered label set changes no label, so it does not trigger (the same was already true by day). Replay of real data: `evals/replay_walkway_gate.py`.
3. **Interpretation** — `build_interpretation_prompt` shapes the LLM prompt (includes `summary.evidence` rules); the response is parsed into `VisionSceneInterpretationV1` via strict validation, salvage/coercion, then legacy fallback.
4. **Grounding** — `CouncilService._finalize_interpretation()` calls `enforce_evidence_grounding()` on **both** intake and RPC paths:
   - Drop person/activity claims when `person` ∉ `summary.evidence.hard_labels`
   - Cap activity confidence when only captions support the claim
   - On parse failure + `host_person_hits > 0`: deterministic `person_presence` fallback (no YouTube hallucination)
5. **Projection** — `project_interpretation_to_events` maps grounded `event_candidates` to `VisionEventBundleItem` entries.

   **Confidence is measured, not asked for (2026-11-15, #3387).** The prompt example no longer holds a confidence number, and the model is told not to output one (it echoed the example: 0.8 on 96% of rows). `_finalize_interpretation()` first calls `apply_detector_confidence()`: a row's confidence is the detector's score (`summary.evidence.label_scores`, the best box score per label in the window) for the labels the row names, the lowest one when it names several; a row that names no label takes the lowest score in the window. It is `null` when the detector saw none of the named labels or saw nothing: no number is made up. The value is the detector's match score (about 0.25 to 0.65 on the walkway), not a probability, and never below the 0.25 detection threshold. The person fallback rows use the person score the same way (they were a fixed 0.85).

   **Serving model.** Each row a model wrote carries `model:<name>` as the last `evidence_refs` entry. The name is what the gateway reports served the call (`ChatResultPayload.model_used`, carried through cortex on the step result). The council names a route, never a model. Rows built from detector hits alone (tag `host_detect`) carry no model.
6. **Publish** — the event bundle is published on `orion:vision:events` (and returned on RPC reply when applicable).

**GPU heat shed:** when the gateway reply says the pool is shedding (`raw.details.reason` = `shed:<name>`), the council skips the LLM call for later windows (intake and RPC) for 30 s doubling to 180 s, or the gateway's `retry_after_sec` if longer; one window per backoff probes, and the first real answer ends it. A skipped window is handled exactly like a refused one (parse_failed / host fallback). Logs: one `gpu_shed_backoff_start` and one `gpu_shed_backoff_end ... skipped=N` line per episode. Code: `orion/gpu_pool/shed_backoff.py`, `CouncilService._call_llm_raw`.

**When the cortex hop fails** (orch refuses the verb, exec times out, or nobody answers), the council logs `cortex hop failed correlation_id=… detail=…` and that window gets no model reading. It is not retried. The gate keeps the last scene it did read, so the next window on that camera asks again. That memory is in the process: after a restart each camera's first window always asks. A failed or late ask is in `bus_tract`, by the window's `correlation_id`, except when orch is down and a busy camera's ask had to wait its turn: that path has one organ, and `bus_tract` does not keep those. This counts them per day (`late_or_no_reply`: the council had stopped waiting at 100 s). A reply that came in time but was cut short or did not parse is not in this count; the second query has it, from `cognition_traces` (`whole_but_no_row` also holds scenes with nothing to report). The ladder watch (`scripts/check_substrate_ladder_liveness.py`, key `sight_unread`) raises a Hub card when windows come in for two hours and no scene read is served, or when at least half of 10 or more known asks were not served. The hop's own added time has no baseline yet: the first full day after the rebuild sets it (query in the PR #5966 report):

```bash
python3 scripts/orion_sql_read.py "with t as (select segment_started_at::date d, correlation_id, steps, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'channel'='orion:cortex:request') a, (select min((s->>'offset_ms')::int) from jsonb_array_elements(steps) s where s->>'organ'='cortex-orch' and s->>'channel' like 'orion:cortex:result%') e from bus_tract where segment_started_at>now()-interval '3 days' and steps @> '[{\"organ\":\"vision-council\",\"channel\":\"orion:cortex:request\"}]') select d, count(*) asked, count(*) filter (where not steps @> '[{\"organ\":\"cortex-exec\",\"channel\":\"orion:exec:request:LLMGatewayService\"}]') never_reached_gateway, count(*) filter (where not exists (select 1 from llm_call_usage u where u.correlation_id=t.correlation_id and u.outcome='served')) not_served, count(*) filter (where coalesce(e-a,999999)>100000) late_or_no_reply from t group by 1 order by 1"
python3 scripts/orion_sql_read.py "with x as (select t.timestamp::date d, t.metadata->>'status' st, exists(select 1 from json_array_elements(t.steps) s where s#>>'{result,LLMGatewayService,raw,choices,0,finish_reason}'='length') cut, exists(select 1 from vision_events v where v.correlation_id=t.correlation_id::text and v.event_type<>'camera_caption' and v.evidence_refs::text like '%model:%') filed from cognition_traces t where verb='vision_council_interpret' and timestamp>now()-interval '3 days') select d, count(*) answers, count(*) filter (where st='success' and cut) cut_short, count(*) filter (where st='success' and not cut and not filed) whole_but_no_row from x group by 1 order by 1"
```

Bus intake honors the transition gate; **RPC requests always run interpretation** (on-demand callers must not hang or get silent no-ops). Concurrent windows on the same stream coalesce via `interpret_in_flight` so atlas metacog is not double-called on the same transition. Host pipe only — edge is out of scope.

## Unresolved percepts (things Orion could not name)

Deploy steps and rebuild set (including: editing `config/vision_zones.yaml`
means rebuilding vision-host, vision-council AND sql-writer; orion-vision-scribe
must be rebuilt with this service): `services/orion-sql-writer/README.md`
"Deploy checklist (walkway camera)".

Walkway camera idea 4 (`docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`). After each intake window the council checks whether something went unnamed and, if so, publishes `VisionUnresolvedV1` on `orion:vision:unresolved:sql-write` (`CHANNEL_VISION_UNRESOLVED`); `orion-sql-writer` stores it in `vision_unresolved` as study material for curiosity. Not an alert.

- `reason=no_label`: `summary.object_counts` has a box with an empty label (GroundingDINO's answer when no prompt word clears `text_threshold`) or the host runner's `"object"` fallback -- the detector drew a box but could not name it. Deliberately *not* "no box cleared the score threshold": the host already drops boxes under 0.25 before the window service's own 0.25 cut, so that condition is unreachable. Checked even on `stable_scene` windows, because an unchanging scene never changes its label set and the gate would otherwise hide it forever. How often it fires live is UNVERIFIED (walkway stream not up yet).
- `reason=council_uncertainty`: the council's own interpretation returned non-empty `uncertainties` (wins over `no_label` when both apply).

`description` is plain words, `what_was_tried` names the detector/caption/council model that looked, `evidence_refs` are the window's artifact ids. `unresolved_id` is derived from `window_id` + reason, so a redelivered window cannot create a second row. At most one per stream per `COUNCIL_UNRESOLVED_MIN_INTERVAL_SEC` (default 600); `COUNCIL_UNRESOLVED_ENABLED=false` turns it off. Code: `app/unresolved.py`, wired in `CouncilService._maybe_publish_unresolved`. Intake windows only; RPC requests do not produce unresolved rows.

**Cameras with a no-embed zone (generic; none configured since 2026-10-15).** Uncertainties, captions and `artifact_uris` describe the whole frame. For any stream with an `embed: false` zone in `config/vision_zones.yaml` (copied into the image; read via `orion.vision.zones`) the council records only `no_label`, counted from the unnamed boxes whose zone is a real embeddable zone, with no council free text, no captions, no other labels, and no `image_ref`. If the zones file cannot be read every stream is treated this way (fail closed). The walkway's patio was such a zone until Juniper lifted the limit on 2026-10-15; walkway unresolved items now carry the full council text, caption and frame like every other camera. Every reader names the camera from the row's `stream_id`.

Live note (2026-09-24): the last 20 cam0 interpretations all had empty `uncertainties`, so on the office camera `council_uncertainty` is expected to be rare; `no_label` is the deterministic trigger.

## Evidence grounding rules

| Condition | Action |
|-----------|--------|
| Narrative mentions person/activity; `person` not in `hard_labels` | Drop event candidate |
| Activity verb without hard `person` | Drop event candidate |
| Activity claim with hard `person` and captions in the window | Cap confidence at 0.4, tag `caption_inferred` (only on streams in `COUNCIL_CAPTION_STREAMS`; other streams have no captions here) |
| Activity claim with hard `person` on a stream whose captions were withheld | Cap confidence at 0.4, no caption tag (a still frame cannot show activity) |
| LLM parse fails; `host_person_hits > 0` | Emit `person_presence` fallback (`parse_mode=host_fallback`, tag `host_detect`) |

Choke point: `services/orion-vision-council/app/evidence_grounding.py`, wired via `_finalize_interpretation()` in `main.py`.

Evidence transition choke point: `services/orion-vision-council/app/evidence_transition.py`, wired in `_generate_interpretation()` / `_process_window()` in `main.py`.

## Debug endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Liveness check (`{"ok": true}`) |
| `GET /debug/last-interpretation` | Most recent `VisionSceneInterpretationV1` (in-memory ring buffer) |
| `GET /debug/recent-interpretations?limit=10` | Last N interpretations (max 20); each record includes Council-local `parse_mode` and optional `salvage_warnings` |
| `POST /debug/foveal-probe?question=...` | Manual trigger for the Foveal tier — see below |

Interpretations are retained in an in-memory ring buffer (max 20 items) for local debugging only; they are not persisted. Debug endpoints are unauthenticated — restrict network exposure in production.

## Prime's look (`POST /looks/prime`)

Prime (orion-mind) can ask a camera one question (`docs/superpowers/specs/2026-12-25-prime-looks-design.md`, ships off: `PRIME_LOOK_ENABLED=false`, and
then this route answers 404. orion-durable-runs and orion-mind have the same key; orion-mind is turned on last). The
cortex verb `skills.perception.prime_look.v1` brings the question here, because this service has the pictures (`FOVEAL_FRAMES_DIR`), the
percept store and the way to the gateway. `app/prime_look.py` takes the newest whole picture of that camera, at most 30 seconds old (one dated in the future is
skipped), and asks the chat model on `PRIME_LOOK_LLM_ROUTE` (default `prime`: pool priority `system`, behind Juniper, refused while the pool sheds).

- While it is on, the answer is always 200 with a `status`: `answered`, `cannot_tell`, `no_picture`, `failed`, `refused`, `unknown`.
- The model must start its reply with `ANSWER:` or `CANNOT TELL:`. A reply with neither, an empty one, a cut-off one and a placeholder are
  `failed`. "Cannot tell" is a real answer. The marker's own words straight after `ANSWER:` count as "cannot tell"; any other way to say so there
  counts as an answer (a known limit of the count, not of what Prime reads).
- The model is told not to say who a person is. That is an instruction to the model and not a check: a name in its reply would be stored.
- One look at a time. It does not take the council's own turn at the gateway, so it cannot hold up scene interpretation.
- Nothing is written here and the words are not logged. The picture goes to the percept store, which deletes it after an hour.
- Cameras: office (`cam0`) and walkway. The doorbell and the laptop save no pictures in this folder.

Tests: `tests/test_prime_look.py`. Eval: `orion/prime/evals/run_look_eval.py`.

## Foveal probe

`docs/superpowers/specs/2026-08-12-perception-frontier-design.md`'s Foveal
tier: a manually-triggered, event-driven call for a real caption (or, with
`?question=`, a real VQA answer) on the current frame — distinct from the
always-on peripheral pipeline. Not on any automatic cadence yet
(surprise-driven foveation is P2, blocked on `want_embeddings`); this exists
to prove the lane works end to end.

```
POST /debug/foveal-probe
POST /debug/foveal-probe?question=is+the+door+open%3F
```

Three real hops (`app/foveal_probe.py`): read the newest local frame
(`FOVEAL_FRAMES_DIR`, read-only mount) → upload it to `orion-percept-store`
(`FOVEAL_PERCEPT_STORE_URL`) → ask `orion-llm-gateway`'s vision-capable
`FOVEAL_LLM_ROUTE` (default `chat`) route and return its real reply.

**2026-08-25 architecture change — no longer a dedicated vision-host RPC.**
This originally targeted a second, isolated `orion-vision-host` instance
(`CHANNEL_FOVEAL_HOST_REQUEST` → e.g. `orion:exec:request:VisionHostService:
circe-vl`, deliberately never the shared channel the frame-router's
continuous pipeline uses — a second host instance racing the shared channel
had already killed 2m13s of live `host_trigger` updates, PR #1859). Live-
tested end to end after real config landed for that path: it worked
mechanically, but every call returned an **empty** caption/answer, rejected
by `sanitize_caption`/`sanitize_answer` as too-short. Root cause:
`config/vision_profiles.yaml`'s `vlm_caption`/`vlm_vqa` profiles still carry
the unfilled placeholder `model_id: "REPLACE_ME/qwen2-vl_or_llava_next"`,
which falls back to `orion-vision-host`'s own `VISION_VLM_MODEL_ID`
default — itself another BLIP-family model (`blip2-opt-2.7b`), not a real
VLM. The "richer-than-BLIP" tier had nothing richer behind it.

Replaced with a call through `orion-llm-gateway` instead of standing up a
second vision-host: the gateway's `chat` route already serves a real
vision-capable model (`modalities.vision=true`, confirmed live via
`/props`), and `orion-llm-gateway/app/vision.py` already implements a
`kind="percept"` attachment path built specifically for camera frames.
`orion-vision-council` was already a registered producer on
`orion:exec:request:LLMGatewayService` (`CHANNEL_LLM_REQUEST`), and the gateway's
`LLM_GATEWAY_PERCEPT_BASE_URL`/`LLM_GATEWAY_ATTACHMENT_ALLOWED_HOSTS` already
pointed at `orion-athena-percept-store`. So this needed zero new bus
contract, zero new channel, and zero new gateway-side config — only a
different envelope shape at the RPC hop. `CHANNEL_FOVEAL_HOST_REQUEST` and
`CHANNEL_FOVEAL_HOST_REPLY_PREFIX` are retired. The probe still uses
`CHANNEL_LLM_REQUEST`/`CHANNEL_LLM_REPLY_PREFIX`. Main interpretation now
goes through cortex (`CHANNEL_CORTEX_REQUEST`).

No quality eval exists for this endpoint yet (unit tests cover the plumbing
— upload/RPC/error-path correctness — not caption/answer quality).

**Resolved, 2026-08-25:** the two live calls made while building this
endpoint returned real inference but an empty caption/answer, rejected by
`sanitize_caption`/`sanitize_answer` as too-short — BLIP-base's documented
quality ceiling (see the design doc's P1 rationale). circe's foveal host
now runs `Qwen/Qwen2-VL-2B-Instruct` instead (`services/orion-vision-host`'s
`app/vlm_family.py`/`app/model_manager.py`) — live-verified same day with
real, detailed, non-rejected output on both modes:

```
POST /debug/foveal-probe
"The image shows a room with a desk, chairs, a computer monitor, and a
door leading to another room. There is a blue towel hanging on the door..."

POST /debug/foveal-probe?question=What+is+in+this+image%3F
"This image appears to be a surveillance camera view of a room. The room
contains a desk with a laptop, a monitor, and some other office
equipment..."
```

## Tests

From repo root:

```bash
PYTHONPATH=services/orion-vision-council:. pytest services/orion-vision-council/tests -q
PYTHONPATH=services/orion-vision-council:. python services/orion-vision-council/evals/replay_structured_output_cases.py
# Replay real walkway data through the gate (export commands are in the file's docstring):
python services/orion-vision-council/evals/replay_walkway_gate.py crops.csv windows.csv
```

Key suites: `test_fixture_gate_and_detector_confidence.py` (fixture-only gate, measured confidence, serving model), `test_evidence_grounding.py`, `test_main_grounding_wiring.py` (intake/RPC parity via `_finalize_interpretation`), `test_caption_policy.py` (captions withheld outside `COUNCIL_CAPTION_STREAMS`).

CI: `.github/workflows/orion-vision-council-window-tests.yml`.

Design spec: `docs/plans/vision/2026-07-02-vision-grounded-pipeline-design.md`
