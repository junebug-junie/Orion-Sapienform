# Eval label review ask (Patch 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let Juniper spot-check voice-mirror blind labels in Hub **Orion is asking** (modal), clear Orion’s rate live from the closed ask, and leave a readonly clear view Orion can read.

**Architecture:** Host opener copies spot-list meta into Postgres (`orion_ask` + `eval_label_review_item`). Hub serves items from `chat_history_log` (sampler SQL), mints `review_token`, accepts Submit into `answer_detail`. Pure `apply_spot_overlay` merges matching answered ask into quality for `cleared_habit_names`. No `~/.orion` mount on Hub.

**Tech Stack:** Postgres, FastAPI Hub (`ask_routes.py`), `vision-asks.js`, `orion/personality/voice_habits.py`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-eval-label-review-ask-design.md` rev 4. **#4486 closed:** Juniper accepted ask-rail trust (only human user).

## Global Constraints

- No reply text in `orion_ask.question`, `answer_detail`, bus, committed quality, or readonly view.
- Overlay fills only `spot_check_status` + `spot_list_sha256`; never bypasses `blind_attestation`.
- Derived clear requires answered `list_sha256` == current round freeze.
- `reason` ≤ 64; committed quality stores reason sha only.
- `by`/`source` server-set; constant `by` is audit label only (#4486 accept-risk).
- Worktree only; draft PR; `Fixes #4338` only after live Submit proof (or leave verify-live).

## File map

| File | Role |
|------|------|
| `services/orion-sql-db/manual_migration_eval_label_review_v1.sql` | item table + open token columns |
| `scripts/sql/2026-12-06_grant_orion_readonly_eval_label_review_clear.sql` | view + GRANT |
| `orion/personality/voice_habits.py` | `apply_spot_overlay` pure helper |
| `orion/schemas/ask.py` | document `eval_label_review` |
| `services/orion-hub/scripts/ask_routes.py` | enrichment, items, submit, 409 guards |
| `services/orion-hub/scripts/eval_label_review.py` | SQL helpers, text load, clear merge for Hub |
| `services/orion-hub/static/js/vision-asks.js` | card + modal |
| `scripts/analysis/open_voice_mirror_spot_ask.py` | host opener for current sample |
| tests under hub + personality | acceptance |

---

### Task 1: Migration + readonly view

**Files:** migration SQL, grant SQL, optional schema note in ask.py

- [ ] Add `eval_label_review_item` (`ask_id`, `index`, `correlation_id`, `habit`, `labeler_says`, `certainty`, `response_identity`, `response_sha256`)
- [ ] Add on `orion_ask` (or side table): `review_token`, `items_fetched_at` for open reviews — prefer columns via ALTER if clean, else jsonb in evidence_refs documented
- [ ] View `eval_label_review_clear` with status, disagreed ids, reason, fetch gap, `clear_ok`/`clear_block_reason` as SQL-computable stubs or app-filled later
- [ ] GRANT SELECT on view to `orion_readonly`
- [ ] Commit

### Task 2: Pure overlay merge (TDD)

**Files:** `orion/personality/voice_habits.py`, `orion/personality/tests/test_voice_habits.py`

- [ ] Failing tests: overlay sets spot fields; wrong list sha ignored; does not clear without blind attestation in base quality
- [ ] Implement `apply_spot_overlay(quality, overlay) -> dict`
- [ ] Commit

### Task 3: Hub eval_label_review module + routes (TDD)

**Files:** `eval_label_review.py`, `ask_routes.py`, tests

- [ ] Kind constant `eval_label_review`; block `/answer`+`/dismiss` with 409
- [ ] GET items: SQL_TEXT-equivalent; mint token; refuse missing rows
- [ ] POST submit: token + reviewed_indexes; write answer_detail; close ask
- [ ] List enrichment
- [ ] Commit

### Task 4: Wire clear into curiosity voice path

**Files:** `curiosity_investigation.py` (or wherever `cleared_habit_names()` is called)

- [ ] Load answered overlay for current sample/list; merge; call cleared with merged quality
- [ ] Commit

### Task 5: Hub UI modal

**Files:** `vision-asks.js`, tests

- [ ] Card for kind; Review labels → modal; per-item agree/disagree; submit with token
- [ ] Show served_model when present
- [ ] Commit

### Task 6: Host opener

**Files:** `scripts/analysis/open_voice_mirror_spot_ask.py` (+ reuse check_voice_habit_labels loaders)

- [ ] Insert ask + items for pending `contrast_not` sample; expires_at +14d
- [ ] Supersede: expire open same source_ref if list sha changed
- [ ] Commit

### Task 7: write-quality reason sha-only + live opener run

- [ ] Tighten write-quality if reason text still lands in committed JSON
- [ ] Run opener against live pending sample (needs PG)
- [ ] Draft PR

---

**Done when:** unit/route tests pass; opener creates a Hub card; Juniper can Submit; `cleared_habit_names` includes `contrast_not` via overlay; Orion view readable (grant applied).
