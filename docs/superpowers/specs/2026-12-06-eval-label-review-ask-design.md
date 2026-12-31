# Eval label review ask (design)

Status: design only. Juniper approved the shape ("hit it", 2026-12-05). Rev 2–3 locked Orion's first two reviews on PR #4472. Rev 4 (2026-12-06) locks the third. Nothing here is built.
Date: 2026-12-06. Ticket #4338 still open (`needs-juniper`). **Issue #4486 gates Patch 1.**

## Arsonist summary

Juniper must spot-check blind habit labels before Orion sees voice rates. Today that is a private markdown file and a chat line to an agent. Hub's **Orion is asking** is the right surface.

This design adds reusable ask kind `eval_label_review`: short card → modal → structured Submit. Live clear of the voice-mirror gate is derived from the closed ask row (plus the committed quality record's other checks). Voice-mirror is producer zero. Cards open when a labeling round's gate is pending — not on a weekly timer.

**Hard gate before build:** Orion proved from an FCC turn container that `GET http://172.17.0.1:8080/api/asks` returns 200 with no auth. Nothing network-side stops a POST to a future submit route. Patch 1 does not ship submit until issue #4486 decides **(a)** authenticated human `by`, **(b)** secret off Orion-readable paths, or an explicit written accept-risk.

## Current architecture

### Orion is asking

- Table `orion_ask`. Unique open row per `(source_kind, source_ref)`.
- Hub: `GET /api/asks`, `ask_routes.py`, panel `vision-asks.js`.
- No route-level auth on ask routes. Hub is `network_mode: host` on athena.
- Live (2026-12-06): bridge IP `172.17.0.1:8080` serves `/api/asks` HTTP 200 to callers on the container network (Orion measured; host reproduced).
- Hub bind-mounts the repo root `:ro` (`/repo` and `/mnt/scripts/Orion-Sapienform`). Live `services/*/.env` files sit on that tree (gitignored, present on disk). Orion reported reading three of them from a turn container; treat a shared secret in those files as readable by the measured party.

### Voice-mirror spot-check

- CLI: `scripts/analysis/check_voice_habit_labels.py`. Private files under `~/.orion/evals/voice_mirror/`. Committed aggregates: `orion/personality/voice_habits_quality.json`.
- Hub mounts do **not** include `~/.orion/evals/`.
- `habit_clears` (`voice_habits.py:306`) requires: MIN_LABELED counts, precision/recall bar, matching `detector_fingerprint` and `definition_sha256`, `spot_check_status` in `{agreed,corrected}` plus sha256-shaped `spot_list_sha256`, and `blind_attestation.blind is true`. Module contract: pure / I/O-free except `load_quality` (one committed JSON file).
- Sampler SQL (`SQL_CANDIDATES` / `SQL_TEXT`): `source = 'hub_orion'`, `length(response) > N`, window bounds, `DISTINCT ON (correlation_id) … ORDER BY correlation_id, created_at DESC`.
- `chat_history_log` has `response_identity` (migration `chat_history_response_identity_v1`).
- `orion_readonly` cannot SELECT `orion_ask` (permission denied — Orion measured).

### Cadence (decided)

Not periodic for the same habit. Open when a new labeling round leaves the gate pending.

## Missing questions (locked through Orion round 3)

1. **Live clear.** Derived from closed `orion_ask.answer_detail` for spot-check fields only. All other `habit_clears` checks stay on committed quality (including **blind attestation**). Hub loads the ask (or a narrow clear view), merges into an in-memory quality dict, calls pure `habit_clears` / `cleared_habit_names(quality=…)`. `voice_habits.py` stays I/O-free except `load_quality`; the PG read lives in Hub. Closed ask supplies `spot_check_status` + `spot_list_sha256` (+ by/source audit). It does **not** bypass blindness.

1b. **Which list clears which round (rev 4).** Derived clear accepts an answered row only when its `list_sha256` equals the **current round's** frozen list sha (the open ask's freeze while pending, or — after supersede — only a new answered row for the new freeze). A verdict on expired list L1 **cannot** clear a round whose live freeze is L2 (same `source_ref` / sample hash is not enough). When the derived path refuses, Orion sees a row on the clear view with `clear_ok=false` and `clear_block_reason` in `{stale_list, expired_unanswered, items_never_fetched, pending_open, definition_rejected, auth_or_missing}` — not a silent "no rate" with no diagnosis.

2. **Orion can inspect the clear (rev 4 expanded).** `orion_readonly` view covers **all** `eval_label_review` asks for the producer (open / answered / expired / dismissed), not answered-only. Columns: `ask_id`, `status`, `source_ref`, `habit`, `verdict`/`answer`, `list_sha256`, `disagreed_correlation_ids` (array; empty if agreed), `disagreed_n`, `reason` (≤64, definition_rejected only; never reply text), `items_fetched_at`, `submitted_at`, `fetch_to_submit_sec`, `answered_at`, `expires_at`, `superseded_by_ask_id` (nullable), `clear_ok`, `clear_block_reason`. No reply bodies, no item reply text.

3. **Reply / item binding.** Items GET uses the same row rule as `SQL_TEXT` (hub_orion, length, sample window, newest per correlation_id). Each item carries `correlation_id`, `response_identity` (when present), and `response_sha256` of the text shown. Verdict binds to that identity. Missing row → whole batch refuses.

4. **Frozen list storage (no Hub `~/.orion` mount).** Migration adds `eval_label_review_item` (or equivalent): `ask_id`, `index`, `correlation_id`, `habit`, `labeler_says`, `certainty`, optional `response_identity` / `response_sha256` filled on first successful items GET. Open ask stores `list_sha256` in `evidence_refs` (or a column). **Acceptance "disk changed" is host-opener only:** Hub refuses Submit if payload indexes/`list_sha256` disagree with the **frozen PG copy**. Disk file re-hash happens when the host opener supersedes.

5. **Review token.** Items GET mints a short-lived `review_token` stored server-side on the open ask. Submit requires that token. `answer_detail` records `items_fetched_at`, `submitted_at`, and the gap. Scripted GET-then-POST agree-all is a **valid** outcome and leaves that trace; the server proves items were fetched, **not** that a human read them. Acceptance 3 states that plainly.

6. **Dismiss / generic paths.** `/answer` and `/dismiss` → 409. Only `POST .../eval-label-review` closes.

7. **Auth (rev 4).** **Issue #4486 gates Patch 1.** Nothing stands today between Orion's turn container and a POST to Hub `:8080` ask routes. Repo `.env` files are readable via the repo mount, so a shared secret stored there is not a human proof. #4486's decision **must** include either **(a)** `by` derived from an authenticated human identity the measured party cannot mint, or **(b)** the guard secret kept off every path Orion's container and `orion_readonly` can open. Explicit accept-risk with neither is only valid if Juniper writes that on #4486; it is not the default. Until then, do not treat server-set constant `by: "juniper"` as proof. Acceptance 3 states the fetch proof **and** that `by` is not identity proof until #4486 lands (a) or (b).

8. **Hashes / supersede.** `source_ref = voice_mirror:<sample_sha256>`. Compare on frozen `list_sha256`. Regenerate before verdict → host opener expires open row and inserts new open row (same `source_ref`, new list hash + items). `expires_at` = 14 days.

9. **Age-out during the open window.** If a sampled row disappears so items GET permanently refuses: Hub expires the ask (or leaves it open-but-unsubmittable until `expires_at`). Host may supersede if private sample + labels still exist. Ticket #4338 may still close via **CLI fallback** on the host when private files are intact — Hub card failure is not the only close path.

10. **`served_model`.** Show in modal (issue #4487 for stratified clears). **`reason`:** ≤ 64 chars; sha only in committed quality.

## Proposed schema / API changes

### Tables

- Reuse `orion_ask` (`source_kind=eval_label_review`, `source_ref=voice_mirror:<sample_sha256>`).
- New: `eval_label_review_item` (
  `ask_id`, `index`, `correlation_id`, `habit`, `labeler_says` bool, `certainty` float,
  `response_identity` text null, `response_sha256` text null
  ) — filled at open (labeler fields + ids); identity/hash filled on items GET.
- Open ask: `evidence_refs` includes `spot_list_sha256:<hex>`; optional `review_token` + `items_fetched_at` in a small open-detail jsonb or side columns.
- Grant: `orion_readonly` SELECT on view `eval_label_review_clear` over **all statuses** for this kind (columns in missing-question 2, including `clear_ok` / `clear_block_reason`, disagreed ids, reason, fetch timestamps, `superseded_by_ask_id`).

### Routes

- `GET /api/asks` — card enrichment (no reply bodies).
- `GET /api/asks/{id}/eval-label-items` — definition + items with reply text from `SQL_TEXT`-equivalent query; mints/returns `review_token`; refuses if any id missing.
- `POST /api/asks/{id}/eval-label-review` — requires `review_token` + full `reviewed_indexes` (or definition_rejected + reason); kind-guard other verbs to 409.
- **Ship submit only after #4486.**

### Submit body

```json
{
  "verdict": "reviewed",
  "review_token": "<server-minted>",
  "reviewed_indexes": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "disagreed_indexes": [3, 7]
}
```

or `{ "verdict": "definition_rejected", "review_token": "...", "reason": "≤64 chars" }`.

### `answer_detail` (illustrative)

```json
{
  "producer": "voice_mirror",
  "batch_id": "<sample_sha256>",
  "habit": "contrast_not",
  "list_sha256": "<64 hex>",
  "verdict": "corrected",
  "reviewed_indexes": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "disagreed": [{"correlation_id": "...", "index": 3, "response_sha256": "..."}],
  "items_fetched_at": "<iso>",
  "submitted_at": "<iso>",
  "fetch_to_submit_sec": 12.3,
  "reason": "",
  "by": "juniper",
  "source": "hub eval_label_review <ask_id>"
}
```

No reply text in `answer_detail`.

### Clear merge (Hub)

```text
quality = load_quality()
current_list_sha = frozen_list_sha_for_current_round(habit, sample)  # open freeze or active labels meta
ask_overlay = load_answered_eval_label_review(habit, sample, list_sha256=current_list_sha)  # PG; miss → no overlay
merged = apply_spot_overlay(quality, ask_overlay)  # only spot_check_* fields when list matches
cleared_habit_names(quality=merged)
# view row: clear_ok / clear_block_reason for Orion (stale_list, pending_open, …)
```

Blind attestation and detector/definition gates still read from committed quality. Stale answered L1 never overlays a round whose freeze is L2.

### Opener

Host-side script reads `~/.orion/evals/voice_mirror`, writes ask + item rows. One-shot for current pending sample in Patch 1 (after #4486).

## Files likely to touch

- `orion/schemas/ask.py`, `ask_routes.py`, `vision-asks.js`
- `orion/personality/voice_habits.py` — pure overlay merge helper (no PG inside the module)
- Hub caller of `cleared_habit_names` — PG load + merge
- Migration: `eval_label_review_item` + readonly view grant
- `check_voice_habit_labels.py` — opener; write-quality reason sha-only
- Tests + README

## Non-goals

- No Patch 1 submit while #4486 is unresolved.
- No `~/.orion` mount on Hub.
- No weakening `blind_attestation` via the ask overlay.
- No claiming server-side human attention beyond "items were fetched".
- No population widen (#4344) / stratified `served_model` clear (#4487) in Patch 1.
- No reply text in repo or in the readonly clear view.

## Acceptance checks

1. Pending quality → open card `voice_mirror:<sample_sha256>` (opener may ship before submit if #4486 still open; submit does not).
2. Modal: definition, 10 items, labeler call, `served_model`, `response_identity` when present; client requires per-item mark.
3. Submit with token + full `reviewed_indexes` + empty disagreed → `agreed`; merge clears `contrast_not` without git commit **only if answered `list_sha256` matches the current round freeze**. **Plainly: a GET-then-POST script satisfies the server; the trace shows fetch gap, not human reading. Constant `by: juniper` is not identity proof until #4486 lands (a) or (b).**
4. Disagreed indexes → `corrected` with correlation_ids + response_sha256.
5. Definition rejected → not cleared; reason ≤ 64; quality file gets sha only.
6. Double Submit / `/answer` / `/dismiss` → 409. Submit without token or partial indexes → 422.
7. Payload/`list_sha256` ≠ frozen PG meta → refuse. Host supersede replaces open row when disk list regenerates.
8. Missing `hub_orion` row under sampler filter → items GET refuses whole batch.
9. No reply text in question, answer_detail, bus, committed quality, or readonly clear view.
10. Orion `orion_readonly` can SELECT the clear view (all statuses) and see verdict, disagreed ids, reason, fetch gap, and `clear_block_reason` when not cleared.
11. CLI fallback still records a spot-check on the host; #4338 closable that way if Hub card is expired/refusing and private files remain.
12. Live: after #4486, one real Hub Submit; update #4338; commit quality for permanence.

## Recommended next patch

0. **Juniper decides #4486** (guard vs accept risk).  
1. Migration + item table + readonly view.  
2. Pure overlay merge; Hub clear path.  
3. Routes + modal + review_token (submit behind #4486).  
4. Host opener for current sample.  
5. Tests for acceptance rows above.

## Orion review answer map

### Round 1 → rev 2

Derived clear from ask; server-set by; reviewed_indexes; hub_orion filter; sample vs list hash; show served_model; reason cap. Tickets #4486 #4487.

### Round 2 → rev 3

| # | Lock |
|---|---|
| 1 | Nothing stands between turn container and POST today (GET 200 on `172.17.0.1:8080/api/asks`). **#4486 gates Patch 1.** |
| 2 | Narrow `orion_readonly` view of answered eval_label_review clears. |
| 3 | Overlay fills only spot_check status + list sha; blindness and all other `habit_clears` checks stay; PG I/O in Hub, module stays pure except `load_quality`. |
| 4 | Frozen list in `eval_label_review_item` (+ list sha on ask); Hub compares to PG, not disk; correlation_id required on each item row. |
| 5 | `review_token` from items GET required; fetch gap in answer_detail; scripted agree-all valid and stated in acceptance 3. |
| 6 | Full `SQL_TEXT` filter; `response_identity` + `response_sha256`; age-out expires/refuses; #4338 CLI fallback still valid. |

### Round 3 → rev 4

| # | Lock |
|---|---|
| 1 | #4486 must pick **(a)** authenticated human `by` or **(b)** secret off Orion-readable paths; `.env` under repo mount is not (b). Constant `by` is not proof until then. |
| 2 | Derived clear requires answered `list_sha256` == current round freeze; L1 cannot clear L2; view exposes `clear_block_reason`. |
| 3 | View expanded: all statuses; disagreed ids; reason; fetch timestamps; supersede link; clear_ok / block reason. |

## Risks / tickets

- Issue #4486 — **gates Patch 1** (`needs-juniper`): ask rail reachable without auth; secret-in-`.env` ruled insufficient unless Juniper explicitly accepts risk with neither (a) nor (b).
- Issue #4487 — served_model stratification (with #4344).
- Issue #4338 — human spot-check still pending until Patch 1 (or CLI) lands.
