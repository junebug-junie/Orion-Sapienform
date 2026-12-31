# Code-review body-change awareness — Patch 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship Patch 1 of `docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md`: dig ledger + fence parse + durable-runs writer/preview + Hub SQL pending + dig CLI + truth eval. No temporal, letter, sky, or attention.

**Architecture:** Hub peels a fenced `body_change` block from Orion's round-up answer, upserts a pending SQL row (`body_change_review_event`), and submits a durable run. Durable-runs builds a real `body_map` (same mapper as field notes + `now_root()`), validates organs against the **prompt-time** map snapshot, and idempotently appends `$ORION_DIG_HOME/self/pr_review_briefs.jsonl`. Sync `body_map_preview(pr_number)` feeds the round-up prompt.

**Tech Stack:** Python 3, Pydantic, asyncpg/Postgres (`conjourney`), httpx, pytest, dig CLI, durable-runs HTTP.

## Global Constraints

- Spec decisions 1–31 are locked. Defaults in Missing questions are locked.
- Patch 1 only. No `TemporalSourceKind`, no letter gather, no sky, no attention, no `supersedes`.
- Hub never imports `orion.body_atlas`. Hub never writes dig ledgers. Open-briefs line (later) reads SQL only.
- Fence organs judged against **prompt-time** map stored on the pending SQL row (`mapped_head_sha` + map). Organ mismatch → hard code-only (`impact=null`, `fence_organs_rejected`).
- `atlas_gap` is narrow: only validates organ claims for that map entry's group.
- Unparsed turn → no brief. Missing fence on parsed turn → code-only brief.
- Peel `body_change` fence before `is_no_questions`, question counting, and `pr_comment_body`.
- Partition: dig + body_atlas readers; one new durable-runs writer exception (sibling of `FIELD_NOTE_WRITER`).
- `brief_id` = `rb:<pr>:<hash10>` of `turn_id`. Double write same `turn_id` → one live brief (no-op success).
- New `DurableWorkflowV1` value `pr.review_brief` needs memory `workflows` entry + Patch-1 `exempt_workflows` / organs exemption naming temporal deferred to Patch 3 (integration seam).
- Worktree: `/mnt/scripts/Orion-Sapienform-code-review-body-change-patch1` on `feat/code-review-body-change-patch1`.
- Before reading source: `graphify query` when exploring. Commit as you go. Do not commit `.env`.
- After any `.env_example` change: `python3 scripts/sync_local_env_from_example.py --all-keys <service>` then `--check`.
- File epic tracking issue + attention follow-up issue when starting (spec Recommended next patch).

---

### Task 1: SQL migration + `atlas_gap` on body map

**Files:**
- Create: `services/orion-sql-db/manual_migration_body_change_review_event_v1.sql`
- Create: `services/orion-sql-writer/tests/test_body_change_review_event_sql_shape.py` (or hub test that asserts DDL strings)
- Modify: `orion/body_atlas/field_notes.py` — add `atlas_gap: bool = False` on `BodyMapEntryV1`; set it in `body_map()` for service groups with `not part_live or not organ_id`
- Modify: `orion/body_atlas/tests/test_field_notes.py` — fixture for new-service path → `atlas_gap=True`

**Interfaces:**
- Produces: table `body_change_review_event` columns at minimum:
  - `brief_id TEXT` (nullable until write), `turn_id TEXT PRIMARY KEY` (or unique), `pr_number INT`, `thread_id TEXT`, `roundup_id TEXT`, `round_index INT`, `status TEXT` (`pending`|`written`|`failed`), `correlation_id TEXT`, `mapped_head_sha TEXT`, `prompt_body_map JSONB`, `prompt_organ_ids JSONB`, `fence_json JSONB`, `payload_json JSONB` (completed brief mirror), `written_at TIMESTAMPTZ`, `occurred_at TIMESTAMPTZ`, `created_at`, `updated_at`
  - Header: `-- ORION-MIGRATION-REQUIRED-BY: orion-hub,orion-durable-runs`
- Produces: `BodyMapEntryV1.atlas_gap`

- [ ] **Step 1: Write failing atlas_gap test**

```python
def test_new_service_dir_sets_atlas_gap():
    from orion.body_atlas.field_notes import body_map
    # atlas with no part for something-new
    entries = body_map(["services/something-new/app/main.py"], atlas=None, importers={})
    assert len(entries) == 1
    assert entries[0].prefix == "services/something-new/"
    assert entries[0].atlas_gap is True
    assert entries[0].part_live is False
```

- [ ] **Step 2: Run test — expect AttributeError / fail on missing field**

Run: `pytest orion/body_atlas/tests/test_field_notes.py::test_new_service_dir_sets_atlas_gap -q`

- [ ] **Step 3: Add `atlas_gap` field + set in `body_map` for service rows**

```python
# BodyMapEntryV1
atlas_gap: bool = False

# in body_map service branch, after oid/oname:
gap = (pid not in live) or (not oid)
out.append(BodyMapEntryV1(..., atlas_gap=gap))
```

- [ ] **Step 4: Write migration SQL + shape test asserting CREATE TABLE and REQUIRED-BY header**

- [ ] **Step 5: Run tests pass; commit**

```bash
git add services/orion-sql-db/manual_migration_body_change_review_event_v1.sql \
  orion/body_atlas/field_notes.py orion/body_atlas/tests/test_field_notes.py \
  services/orion-sql-writer/tests/test_body_change_review_event_sql_shape.py
git commit -m "$(cat <<'EOF'
feat: body_change_review_event migration and atlas_gap on body map

Patch 1 foundation for code-review body-change briefs (spec 2026-12-05).

EOF
)"
```

---

### Task 2: `review_briefs.py` ledger + fence parse/validate

**Files:**
- Create: `orion/body_atlas/review_briefs.py`
- Create: `orion/body_atlas/tests/test_review_briefs.py`
- Modify: `tests/test_organ_names_partition.py` — allowlist new writer path later in Task 4; for now only body_atlas module

**Interfaces:**
- Produces:
  - `REVIEWS_BEGAN_AT = "2026-12-06T00:00:00+00:00"` (or ship day; keep constant synced with env default)
  - `BodyChangeReviewBriefV1` pydantic model (no `supersedes`)
  - `BriefFlagsV1` with: `tooling_only`, `no_body_impact`, `docs_only`, `design_only`, `atlas_gap`, `unverifiable`, `empty_shell_risk`, `no_questions`, `fence_organs_rejected`
  - `ClaimV1` labels: `pr_diff`, `review_answer`, `reflection`
  - `brief_id_for(pr_number, turn_id) -> str`  # `rb:{pr}:{sha1(turn_id)[:10]}`
  - `ledger_path(self_dir) -> Path` → `.../pr_review_briefs.jsonl`
  - `ledger_lock(path)` contextmanager (file `.pr_review_briefs.lock`, own file)
  - `load`, `live` (by turn_id), `append`
  - `peel_body_change_fence(text) -> (remainder, fence_dict|None)` — exactly one closed fence whose info string is exactly `body_change`
  - `parse_fence_body(inner) -> dict` with keys impact/organs/unverifiable/empty_shell_risk/live_checks
  - `validate_and_build_brief(...)` — personal-terms denylist; organ mismatch → impact null + flag; narrow atlas_gap; factual labels must resolve when impact non-null
  - `flags_for_paths(paths) -> BriefFlagsV1` (docs_only / design_only from paths)

- [ ] **Step 1: Failing tests for peel, organ mismatch, atlas_gap narrow, idempotent live-by-turn_id**

```python
def test_peel_body_change_before_no_questions():
    from orion.body_atlas import review_briefs as rb
    from orion.session_threads import core
    text = "NO QUESTIONS\n\n```body_change\nimpact: NONE\norgans: NONE\nunverifiable: no\nempty_shell_risk: no\nlive_checks: NONE\n```"
    rest, fence = rb.peel_body_change_fence(text)
    assert core.is_no_questions(rest)
    assert fence["impact"] is None or fence["impact"] == "NONE"

def test_organ_mismatch_forces_null_impact():
    # prompt map has hub only; fence claims organ:deadbeef → fence_organs_rejected, impact None
    ...

def test_narrow_atlas_gap_rejects_foreign_organ():
    # map: something-new (atlas_gap) + orion-hub (live organ X); fence organ Y belonging to neither → reject
    ...

def test_double_append_same_turn_id_one_live():
    ...
```

- [ ] **Step 2: Implement module minimally; tests pass**

- [ ] **Step 3: Commit**

```bash
git add orion/body_atlas/review_briefs.py orion/body_atlas/tests/test_review_briefs.py
git commit -m "$(cat <<'EOF'
feat: review_briefs ledger helpers and body_change fence parse

Pure dig/body_atlas side of Patch 1 code-review briefs.

EOF
)"
```

---

### Task 3: dig CLI `review-brief` / `review-briefs`

**Files:**
- Modify: `orion/dig/__main__.py` — commands + help
- Create: `orion/dig/tests/test_review_brief_cmd.py`

**Interfaces:**
- `review-briefs [pr]` lists live briefs (all, or for one PR), oldest first
- `review-brief <brief_id|pr>` shows one brief / all for PR
- Reads via `orion.body_atlas.review_briefs` only

- [ ] **Step 1: Failing CLI test with temp ledger**
- [ ] **Step 2: Implement commands**
- [ ] **Step 3: Commit**

---

### Task 4: durable-runs preview + writer + workflow

**Files:**
- Create: `orion/schemas/pr_review_brief_run.py` (workflow `pr.review_brief`, brief model)
- Modify: `orion/schemas/durable_run.py` — add workflow literal + brief union arm
- Create: `services/orion-durable-runs/app/pr_review_brief_ledger.py` (partition writer exception)
- Create: `services/orion-durable-runs/app/pr_review_brief_graph.py` (code-only graph: load pending, build map, validate, append, SQL complete)
- Create: `services/orion-durable-runs/app/pr_review_brief_preview.py` (GitHub file list + head SHA + shared mapper)
- Modify: `services/orion-durable-runs/app/main.py` — register workflow + `GET`/`POST` sync preview route
- Modify: `services/orion-durable-runs/app/admitted_graph.py` / `run_acts.py` / `run_bids.py` as field_note does
- Modify: `config/integration/organs.yaml` — memory `workflows` += `pr.review_brief`; exemption: temporal emit deferred to Patch 3
- Modify: `tests/test_organ_names_partition.py` — `REVIEW_BRIEF_WRITER = services/orion-durable-runs/app/pr_review_brief_ledger.py`
- Modify: durable-runs `.env_example`, `settings.py`, `docker-compose.yml` — `BODY_CHANGE_REVIEW_BRIEF_ENABLED`, ledger dir (same self mount), `BODY_CHANGE_REVIEW_NOT_BEFORE`
- Tests: `services/orion-durable-runs/tests/test_pr_review_brief_*.py`

**Interfaces:**
- Consumes: `review_briefs.validate_and_build_brief`, `field_notes.body_map`, dig `now_root`/atlas load pattern from `_field_note_packet`
- Produces: `body_map_preview(pr_number) -> {files, mapped_head_sha, body_map, organ_ids}`
- Produces: durable run that writes dig + updates SQL `status=written` + `payload_json`
- Preview failure → empty organ_ids (Hub instructs `organs: NONE`)

- [ ] **Step 1: Failing tests for preview shape + double-write one live + partition allows new writer**
- [ ] **Step 2: Implement ledger writer (identifiers only in cross-boundary returns where possible)**
- [ ] **Step 3: Implement preview endpoint + graph + workflow registration + organs exemption**
- [ ] **Step 4: sync env; run tests; commit**

---

### Task 5: Hub peel + prompt + SQL upsert + submit

**Files:**
- Modify: `orion/session_threads/core.py` — fence instructions text helper; optionally re-export peel from review_briefs for tests that stay hub-side without importing body_atlas from hub service code — **Hub scripts must call pure peel living in `orion/session_threads` or a tiny shared parse module that does NOT import body_atlas**. Preferred: put **peel/parse fence string helpers in `orion/session_threads/core.py`** (text only); put **validate/build in review_briefs**. Avoid Hub → body_atlas import.
- Modify: `services/orion-hub/scripts/orion_day_order.py` `DurableRunsClient` — add `body_map_preview(pr_number)`
- Modify: `services/orion-hub/scripts/session_roundup_loop.py`:
  - When building prompt for diff threads: call preview; store snapshot on pending SQL row; print organ ids + fence instructions
  - After `parse_roundup_reply`: for each parsed (non-unparsed) answer, peel fence from stored body **before** no_questions / PR comment; upsert pending with fence; `_durable.submit()` review_brief run when `BODY_CHANGE_REVIEW_BRIEF_ENABLED`
- Modify: hub `.env_example` / settings — enable flag
- Tests: `services/orion-hub/tests/test_session_threads_core.py`, `test_session_roundup_loop.py`

**Critical peel order (decision 18):**

```python
# After parse_roundup_reply returns an answer for a diff thread:
remainder, fence = peel_body_change_fence(answer.text)
# Re-evaluate no_questions on remainder; PR comment uses remainder only
# Store full answer text in turn as today OR store remainder — prefer: turn body = remainder (public words), fence in meta/SQL
```

- [ ] **Step 1: Failing tests — NO QUESTIONS+fence → no_questions; PR comment has no fence; unparsed writes nothing**
- [ ] **Step 2: Implement peel in session_threads + loop wiring**
- [ ] **Step 3: env sync; tests; commit**

---

### Task 6: Truth eval + tracking issues + PR report

**Files:**
- Create: `orion/body_atlas/evals/run_review_brief_truth_eval.py`
- Create/update fixtures covering: atlas_gap new-service; narrow atlas_gap + hub + foreign organ fail; organ mismatch → null impact; unparsed → no write; double write → one live
- Create: `docs/superpowers/pr-reports/2026-12-05-code-review-body-change-patch1-pr.md`
- `gh issue create` epic + attention follow-up if not already filed

- [ ] **Step 1: Eval CI mode with planted cases**
- [ ] **Step 2: Run full focused suite**
- [ ] **Step 3: PR report + draft PR**

---

## Self-review

1. Spec coverage: Patch 1 file list + acceptance 1–3, 8–9 (brief side) covered; 4–7 deferred.
2. No placeholders left in task interfaces.
3. Types: `brief_id`/`turn_id`/`mapped_head_sha` consistent across SQL, ledger, preview.

## Execution

Juniper asked to implement. Use **subagent-driven-development** in worktree `feat/code-review-body-change-patch1`.
