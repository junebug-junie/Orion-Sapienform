# Eval label review ask (design)

Status: design only. Juniper approved the shape ("hit it", 2026-12-05): reusable `eval_label_review` on **Orion is asking**, with a modal; voice-mirror spot-check is the first producer. Nothing here is built.
Date: 2026-12-06. Session context: Claude `937af5c5-a4dd-4731-b443-37297c7b6585` (spot-check file path); ticket #4338 still open (`needs-juniper`).

## Arsonist summary

Juniper must spot-check blind habit labels before Orion sees voice rates. Today that is a private markdown file on disk and a chat line to an agent. That is the wrong surface: Hub already has **Orion is asking** for her answers.

This design adds one reusable ask kind, `eval_label_review`. One short card per review batch; a button opens a modal with the items (definition, reply, labeler's call, Agree / Disagree). Submit writes the same verdict shape the CLI writes today. Voice-mirror spot-check is producer zero. Later labeling rounds (new habits, widened population, rejected definition) open the same kind — not a weekly timer.

## Current architecture

### Orion is asking

- Table `orion_ask` (walkway migration). Unique open row per `(source_kind, source_ref)`.
- Hub lists open cards (`GET /api/asks`, `services/orion-hub/scripts/ask_routes.py`), panel `#visionAsksCard` / `static/js/vision-asks.js` at the top of Hub home.
- Answer / dismiss / resolve close the row and publish `OrionAskAnsweredV1` on `orion:ask:answered`. Extra payload lives in `answer_detail` (JSONB).
- Existing kinds: vision faces, same-person, person confirm, person_fact, memory_confirmation. Memory cards already enrich the list payload (`memory_statement`) without stuffing the statement into `question`.

### Voice-mirror spot-check (blocks Orion)

- Blind agent labels 60 replies; Juniper spot-checks 10 (5 least certain + 5 random by sample hash). Spec: `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`; CLI: `scripts/analysis/check_voice_habit_labels.py`.
- Private artifacts under `~/.orion/evals/voice_mirror/` (spot-check markdown, labels JSONL, spot verdict JSON). Repo holds aggregates only (`orion/personality/voice_habits_quality.json`).
- `cleared_habit_names()` / `habit_clears()` require `labels.spot_check_status` in `{agreed, corrected}` plus `spot_list_sha256` and a blind attestation. Committed quality today still says `pending` → Orion sees no rate (ticket #4338).
- CLI `spot-check` records one habit's verdict with `--agree-all` / `--disagree 3,7` / `--reject-definition`, plus `--by` and `--source`. Then `check --write-quality` refreshes the committed record.

### Cadence (decided)

Not periodic for the same habit. A card opens when a **new labeling round** finishes and the producer's gate is still pending (new habit, population widen #4344, or definition rejected + re-label). Between rounds, no card.

## Missing questions

1. **After Submit, when does Orion see the rate?** Committed `voice_habits_quality.json` only updates after `check --write-quality` and a deploy/reload of whatever process reads it. **Default: live overlay.** Submit writes the private spot verdict and a small overlay (or merges into a Hub-readable store) so `habit_clears` treats that habit as spot-checked immediately. Committing the quality file remains a follow-up so the gate survives rebuild (same evidence ticket #4338 wants). If you prefer "Submit only records; an agent still runs write-quality before Orion sees anything", say so — that keeps today's friction for the last mile.

2. **Where do reply texts for the modal come from?** **Default: Hub reads `chat_history_log` by `correlation_id`** (same replies the sample already picked). Item metadata (habit, labeler yes/no, certainty, list order) comes from the private spot-list / labels files or from a Hub-held copy of that metadata without reply text in Postgres. Never put reply text in `orion_ask.question` or in the repo.

3. **Dismiss?** **Default: no dismiss on this kind** (or dismiss = "not now", leave gate pending). Spot-check is a hard gate, not optional naming. "Definition is wrong" is an explicit answer path, not dismiss.

## Proposed schema / API changes

### Ask contract

- `source_kind = "eval_label_review"` (document on `OrionAskV1`; no schema field change — `source_kind` is already a string).
- `source_ref = "<producer>:<batch_id>"` — voice mirror: `voice_mirror:<sample_sha256>`.
- `question`: short human line only, e.g. `Please check 10 voice labels for ", not X"`. No reply text.
- One open ask per batch (existing unique index).

### List enrichment

- `GET /api/asks` for this kind adds a small card payload, e.g. `eval_label_review: { producer, habit, item_count, batch_id }` (no reply bodies).

### Items (modal)

- `GET /api/asks/{ask_id}/eval-label-items` (open ask only; 404/409 otherwise).
- Returns: habit definition (plain words), ordered items `{ index, correlation_id, labeler_says, certainty, reply_text }`.
- Reply text from Hub's Postgres read of `chat_history_log`; refuse if the batch's spot-list sha no longer matches.

### Submit

- `POST /api/asks/{ask_id}/eval-label-review` (not the free-text `/answer` path).
- Body (one of):
  - `{ "verdict": "reviewed", "disagreed_indexes": [3, 7] }` (empty list = agree all)
  - `{ "verdict": "definition_rejected", "reason": "<one line>" }`
- Server maps indexes → `correlation_id`s via the frozen spot list, writes `answer_detail` (no reply text), closes the ask as `answered`, sets `answer` to a short token (`agreed` / `corrected` / `definition_rejected`), publishes `OrionAskAnsweredV1`.
- `answer_detail` (illustrative):

```json
{
  "producer": "voice_mirror",
  "batch_id": "<sample_sha256>",
  "habit": "contrast_not",
  "list_sha256": "<64 hex>",
  "verdict": "corrected",
  "disagreed": [{"correlation_id": "...", "index": 3}],
  "reason": "",
  "by": "juniper",
  "source": "hub eval_label_review <ask_id>"
}
```

- Voice-mirror apply (same process, same request): write private spot JSON in the CLI's shape (`verdicts.<habit>`), then apply the live overlay default from missing question 1. CLI `spot-check` remains a fallback and must stay able to record the same verdict.

### Opener

- Shared helper `open_eval_label_review_ask(...)` inserts the row when the producer gate is pending and no open ask exists for that `source_ref`.
- Voice mirror: call from the label pipeline after `spot-list` is written; Patch 1 also ships a one-shot path to open the **current** pending round (closes the human path for #4338).

### Bus / consumers

- Existing `orion:ask:answered` is enough. Voice-mirror consumers that need the structured verdict read `answer_detail` from the closed row (or the private spot file). No new bus channel required for Patch 1. Substrate listener may ignore unknown kinds (today's pattern).

## Files likely to touch

- `orion/schemas/ask.py` — document `eval_label_review` on `source_kind`.
- `services/orion-hub/scripts/ask_routes.py` — list enrichment, items GET, submit POST, kind guards.
- `services/orion-hub/static/js/vision-asks.js` (+ tests) — card + modal UI.
- `services/orion-hub/templates/index.html` — only if a modal mount point is missing.
- `orion/personality/` or `scripts/analysis/` — shared spot-list load, verdict apply, optional quality overlay read in `habit_clears` / `load_quality`.
- `services/orion-hub/tests/test_ask_routes.py` (+ focused JS / browser smoke if the panel already has one).
- Opener hook next to `check_voice_habit_labels.py` spot-list write (or a small Hub admin/one-shot route for the live pending sample).
- This spec; Hub README "Orion is asking" section.

## Non-goals

- No weekly auto-asks or cron that invents reviews without a pending gate.
- No committing reply text or Juniper's words; repo stays aggregates / ids / bools.
- No replacing the blind labeler; this is only Juniper's spot-check of their work.
- No second inbox or standalone Label Review panel.
- No Hub edits of git-tracked `voice_habits_quality.json` in place as the sole live path (overlay or explicit write-quality + commit).
- No widening the voice population (#4344) in this patch — only the review UI + apply for whatever batch is pending.
- No dismiss-as-success; definition reject is an answer, not a silent close.

## Acceptance checks

1. With quality still `pending`, Hub shows one **Orion is asking** card for `eval_label_review` / `voice_mirror:<current sample hash>`.
2. Modal shows 10 items with real reply text, definition, and labeler call; Agree/Disagree required before Submit.
3. Submit with all agree → private spot verdict `agreed`; ask closed; under the default live overlay, `cleared_habit_names()` includes `contrast_not` without waiting for a git commit (UNVERIFIED until built — prove with a unit test on overlay merge + a Hub route test).
4. Submit disagree on items 3 and 7 → `corrected`, disagreed correlation_ids match those indexes; labels flip only for those ids on re-check.
5. Definition rejected → `definition_rejected`, reason stored (no reply text), habit still not cleared, ask closed.
6. Double Submit → 409 (open-row guard).
7. Spot-list file changed underfoot → items GET and Submit refuse.
8. Reply text never appears in `orion_ask.question`, `answer_detail`, bus payload, or committed quality JSON (test or grep gate).
9. CLI `spot-check` still works as fallback on the same batch.
10. Ticket #4338: after a real Hub Submit on the live pending round, either close with live proof or leave open only for the "commit quality.json" permanence step if overlay was used.

## Recommended next patch

**Patch 1 — voice-mirror spot-check in Hub (closes the human path for #4338).**

1. Shared load/apply helpers for spot list + verdict (pure where possible; reuse CLI shapes).
2. Hub routes: list enrichment, items GET, submit POST; live overlay default.
3. Card + modal in `vision-asks.js`.
4. One-shot opener for the current pending sample.
5. Tests: route + pure apply + "no reply text in stored answer_detail".
6. Live: you Submit once in Hub; record evidence on #4338; commit updated `voice_habits_quality.json` when ready for permanence.

Later patches (not this one): opener wired into every new labeling round; second producer; optional commit-quality automation that still never commits reply text.
