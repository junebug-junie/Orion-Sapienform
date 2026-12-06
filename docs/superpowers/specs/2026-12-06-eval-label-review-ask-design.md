# Eval label review ask (design)

Status: design only. Juniper approved the shape ("hit it", 2026-12-05): reusable `eval_label_review` on **Orion is asking**, with a modal; voice-mirror spot-check is the first producer. Nothing here is built.
Date: 2026-12-06. Rev 2 (same day) locks answers to Orion's first review on PR #4472. Session context: Claude `937af5c5-a4dd-4731-b443-37297c7b6585`; ticket #4338 still open (`needs-juniper`).

## Arsonist summary

Juniper must spot-check blind habit labels before Orion sees voice rates. Today that is a private markdown file on disk and a chat line to an agent. That is the wrong surface: Hub already has **Orion is asking** for her answers.

This design adds one reusable ask kind, `eval_label_review`. One short card per review batch; a button opens a modal with the items (definition, reply, labeler's call, Agree / Disagree). Submit closes the ask with a structured verdict in `answer_detail`. The live clear of Orion's gate is **derived from that closed row** — one source of truth, no parallel overlay file, no new `~/.orion` mount on Hub. Voice-mirror spot-check is producer zero. Later labeling rounds open the same kind — not a weekly timer.

## Current architecture

### Orion is asking

- Table `orion_ask` (walkway migration). Unique open row per `(source_kind, source_ref)`.
- Hub lists open cards (`GET /api/asks`, `services/orion-hub/scripts/ask_routes.py`), panel `#visionAsksCard` / `static/js/vision-asks.js` at the top of Hub home.
- Answer / dismiss / resolve close the row and publish `OrionAskAnsweredV1` on `orion:ask:answered`. Extra payload lives in `answer_detail` (JSONB).
- Existing kinds: vision faces, same-person, person confirm, person_fact, memory_confirmation. Memory cards already enrich the list payload (`memory_statement`) without stuffing the statement into `question`.
- `ask_routes.py` has no route-level auth/401/403. Hub runs `network_mode: host` on athena (`orion-athena-hub`). Auth for some other Hub surfaces (Retro) lives in `hub-retro-gateway` + `/run/orion-retro-auth`; the ask rail does not use that today.

### Voice-mirror spot-check (blocks Orion)

- Blind agent labels 60 replies; Juniper spot-checks 10 (5 least certain + 5 random by sample hash). Spec: `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`; CLI: `scripts/analysis/check_voice_habit_labels.py`.
- Private artifacts under `~/.orion/evals/voice_mirror/` (spot-check markdown, labels JSONL, spotlist meta). Repo holds aggregates only (`orion/personality/voice_habits_quality.json`).
- Live Hub mounts (2026-12-06): repo, static/templates, vision thumbs, fcc, docker.sock, gh, retro auth — **nothing under `~/.orion/evals/`**. Orion confirmed the committed quality record for `contrast_not` already has counts, fingerprints, and blind attestation; only `spot_check_status=pending` and `spot_list_sha256=null` block `cleared_habit_names()` (called from `curiosity_investigation.py` in Hub).
- Two hashes: **sample hash** (`sample_sha256` / draw id, e.g. `f40ba1512e…`) and **spot-list file hash** (`list_sha256` / `spot_list_sha256`, content hash of the markdown list). CLI records both; `habit_clears` requires the list hash on the quality record.
- Sampler population: `chat_history_log` with `source = 'hub_orion'` (and length / window rules). `MAX_LABEL_TEXT = 64` on label free text. CLI `spot-check --reason` is capped at 200 chars today; quality can carry `spot_check_reason` text (gap: aggregates-only rule not applied to that field).

### Cadence (decided)

Not periodic for the same habit. A card opens when a **new labeling round** finishes and the producer's gate is still pending (new habit, population widen #4344, or definition rejected + re-label). Between rounds, no card.

## Missing questions (defaults locked after Orion round 1)

1. **Live clear store.** **Decided: derive from closed `orion_ask.answer_detail`.** No Redis, no overlay file, no Hub write under `~/.orion`. `habit_clears` / a Hub-side helper merges an answered `eval_label_review` row for that habit+sample into the spot-check fields when the committed quality still says `pending`. Closed ask row wins for live clear; committed quality wins for permanence after `check --write-quality` + deploy. Hub Submit does **not** write private spot JSON (no mount). CLI `spot-check` remains a fallback on the host.

2. **Reply text source.** **Decided: same filter as the sampler.** Items GET loads `chat_history_log.response` with `source = 'hub_orion'` and the batch's `correlation_id`s. If any sampled id has no matching row (retention / wrong lane), the **whole batch refuses** (no blank row for agree-all). Item metadata (order, habit, labeler bool, certainty, list_sha256) is copied into Postgres at open time so Hub needs no `~/.orion` mount for the modal.

3. **Dismiss / generic answer.** **Decided: kind guards.** `POST /answer` and `POST /dismiss` on `eval_label_review` → 409 (same idea as `RESOLVABLE_KINDS` forcing `/resolve`). Only `POST .../eval-label-review` closes the card. "Definition is wrong" is that route with `verdict=definition_rejected`, not dismiss.

4. **Server-side proof of review.** **Decided: required `reviewed_indexes` covering every item index.** Body for a normal pass: `{ "verdict": "reviewed", "reviewed_indexes": [1..n], "disagreed_indexes": [...] }`. Missing or partial `reviewed_indexes` → 422. Client-only Agree/Disagree is not enough. Empty `disagreed_indexes` with a full reviewed set is valid agree-all **after** every index was acknowledged.

5. **Auth / `by`.** **Decided for Patch 1: inherit the ask rail.** `by` and `source` are **server-set** (`juniper`, `hub eval_label_review <ask_id>`); never taken from the request body. No new route-level auth on this kind alone — same exposure as camera/memory asks on host-network Hub. Stronger "human-only" ask auth is out of scope here (ticket below). UNVERIFIED whether any in-cluster caller can POST Hub `:8080` today; Orion's turn container could not.

6. **Hashes and regeneration.** **Decided:** `source_ref = voice_mirror:<sample_sha256>` (sample/draw id). `list_sha256` is stored on the open ask (via item meta / `evidence_refs`) and again in `answer_detail` on Submit. Items GET and Submit compare against the **list** hash frozen at open; mismatch → refuse. If the spot list is regenerated for the same sample before a verdict: opener **supersedes** — expire the open row, insert a new open row with the same `source_ref` and the new list hash / items. `expires_at` set (default 14 days). A dead open card must not sit forever next to a newer list.

7. **`served_model` in the modal.** **Decided for Patch 1: show, do not stratify the verdict.** Items GET joins `cockpit_turn_sighting` the same way `measure_voice_mirror.py` does and shows `served_model` per item for Juniper. The verdict remains one batch-level `agreed`/`corrected`/`definition_rejected` (today's CLI). Stratified rates / per-weight gates wait on population work (#4344) — filed as follow-up. A blended batch is a known limit, not fixed in Patch 1.

8. **`reason` leak.** **Decided:** cap `reason` at `MAX_LABEL_TEXT` (64), definition critique only. Acceptance 8 includes `reason`. Committed quality may store `spot_check_reason_sha256` only — **not** the reason string (Patch 1 tightens write-quality if it still copies reason text today). `answer_detail.reason` may hold the capped string in Postgres for audit; it must never be copied into the repo.

## Proposed schema / API changes

### Ask contract

- `source_kind = "eval_label_review"` (document on `OrionAskV1`).
- `source_ref = "voice_mirror:<sample_sha256>"` (producer-prefixed sample/draw hash).
- `question`: short human line only. No reply text.
- `expires_at`: set (14 days default).
- `evidence_refs` (or a small companion item table): includes `spot_list_sha256:<hex>` and per-item meta without reply text.
- One open ask per `source_ref` (existing unique index).

### List enrichment

- `GET /api/asks` adds `eval_label_review: { producer, habit, item_count, batch_id, list_sha256 }` (no reply bodies).

### Items (modal)

- `GET /api/asks/{ask_id}/eval-label-items` (open ask only).
- Returns: habit definition; items `{ index, correlation_id, labeler_says, certainty, served_model, reply_text }`.
- Replies: `chat_history_log` where `source = 'hub_orion'` AND `correlation_id = ANY(...)`. Any missing id → 409/422 whole batch.
- Refuse if stored open `list_sha256` does not match opener's frozen value (defense in depth if meta was tampered).

### Submit

- `POST /api/asks/{ask_id}/eval-label-review` only.
- Body (one of):
  - `{ "verdict": "reviewed", "reviewed_indexes": [1,2,...,10], "disagreed_indexes": [3,7] }`
  - `{ "verdict": "definition_rejected", "reason": "<≤64 chars>" }`
- Server sets `by` / `source`; maps indexes → correlation_ids via frozen item meta; writes `answer_detail` (no reply text); closes ask; publishes `OrionAskAnsweredV1`.
- `answer_detail` (illustrative):

```json
{
  "producer": "voice_mirror",
  "batch_id": "<sample_sha256>",
  "habit": "contrast_not",
  "list_sha256": "<64 hex>",
  "verdict": "corrected",
  "reviewed_indexes": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "disagreed": [{"correlation_id": "...", "index": 3}],
  "reason": "",
  "by": "juniper",
  "source": "hub eval_label_review <ask_id>"
}
```

- Live clear: Hub path that calls `cleared_habit_names()` also consults answered `eval_label_review` rows (same process, same Postgres). No private-file write on Submit.

### Opener

- Host-side (or any process that can read `~/.orion/evals/voice_mirror` and write Postgres): copy item meta + list_sha into PG, insert open ask when quality gate is pending.
- Patch 1 ships a one-shot opener for the current pending sample.
- On spot-list regeneration before verdict: expire open row for that `source_ref`, insert fresh open row with new list hash and items.

### Bus / consumers

- Existing `orion:ask:answered` is enough. Live clear reads the closed row (or `answer_detail` via PG), not a new bus consumer required for Patch 1.

## Files likely to touch

- `orion/schemas/ask.py` — document `eval_label_review`.
- `services/orion-hub/scripts/ask_routes.py` — enrichment, items GET, submit POST, 409 on `/answer`+`/dismiss` for this kind.
- `services/orion-hub/static/js/vision-asks.js` (+ tests) — card + modal; per-item ack; show `served_model`.
- `orion/personality/voice_habits.py` — merge answered ask into spot-check clear (live).
- `scripts/analysis/check_voice_habit_labels.py` — write-quality: reason sha only in committed file; opener helper.
- Possible small migration: item meta table **or** encode meta in `evidence_refs` (prefer table if evidence_refs gets awkward).
- Tests + Hub README "Orion is asking" section.

## Non-goals

- No weekly auto-asks.
- No `~/.orion` bind mount on Hub for Patch 1.
- No parallel overlay file that can disagree with `orion_ask`.
- No route-level auth unique to this kind (ask-rail trust unchanged).
- No replacing the blind labeler.
- No second inbox.
- No Hub git-writes to `voice_habits_quality.json`.
- No population widen (#4344) and no per-`served_model` stratified clear in Patch 1.
- No dismiss-as-success.

## Acceptance checks

1. Pending quality → one open card `eval_label_review` / `voice_mirror:<sample_sha256>`.
2. Modal shows definition, 10 replies (`hub_orion` only), labeler call, `served_model`; every index must be marked before Submit enables.
3. Submit with full `reviewed_indexes` and empty disagreed → ask `agreed`; `cleared_habit_names()` includes `contrast_not` via derived ask merge without git commit (unit + route test).
4. Disagreed indexes → `corrected`; disagreed correlation_ids match; re-check flips only those ids.
5. Definition rejected → not cleared; `reason` ≤ 64 chars in `answer_detail`; committed quality never gains reason **text**.
6. Double Submit → 409. `/answer` and `/dismiss` → 409 for this kind.
7. Submit without full `reviewed_indexes` → 422.
8. Any missing `hub_orion` row for a sampled id → items GET refuses the batch.
9. Open `list_sha256` mismatch → items GET and Submit refuse. Supersede path: regenerate list → old open expired, new open with new hash.
10. No reply text in `question`, `answer_detail` (except capped definition `reason`), bus payload, or committed quality JSON; `reason` covered by the same gate.
11. CLI `spot-check` still works on the host for the same batch.
12. Ticket #4338: live Hub Submit proof; permanence still needs committed quality update.

## Recommended next patch

**Patch 1 — voice-mirror spot-check in Hub (human path for #4338).**

1. Item-meta persistence + host opener for current sample.
2. Hub routes + kind guards + derived clear in `habit_clears` path.
3. Modal with per-item ack + `served_model` display.
4. write-quality: sha-only reason in repo.
5. Tests listed in acceptance checks.
6. Live Submit; update #4338; commit quality when ready for permanence.

## Orion review (PR #4472 round 1) — answer map

| # | Lock |
|---|---|
| 1 | Overlay = derived from closed `orion_ask.answer_detail`; Hub does not write `~/.orion`; closed ask wins live, committed quality wins permanence. |
| 2 | `by`/`source` server-set; Patch 1 inherits ask-rail (no new auth); follow-up ticket for human-only ask auth. |
| 3 | Required full `reviewed_indexes`; `/answer`+`/dismiss` → 409. |
| 4 | Sampler filter `source='hub_orion'`; missing row → whole batch refuse. |
| 5 | `source_ref` = sample hash; refuse/compare on `list_sha256`; supersede + `expires_at` on regenerate. |
| 6 | Show `served_model` in modal; no stratified verdict in Patch 1; follow-up with #4344. |
| 7 | `reason` ≤ 64; not copied as text into committed quality. |

## Risks / tickets from this review

- Follow-up issue #4486: Hub ask-rail has no route-level auth on host network; clearing this gate is high-impact if anything on the host can POST `:8080`.
- Follow-up issue #4487: voice-mirror spot-check / rates not stratified by `served_model`; batch can mix weights (#4344 adjacent).
