# Work in play (dev arcs roundup) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Once a Denver day, Hub saves one page of specs, their PRs, and the coding sessions on those branches; Hub shows it on a card to the right of Orion's projects; Claude and Orion read the same page with `dig arcs`.

**Architecture:** Pure grouping lives in `orion/dev_arcs/`. Hub's `ArcsRoundupLoop` gathers GitHub PRs and the universe map, writes one Postgres row per Denver day, and serves that row at `GET /api/arcs`. The dig command reads the same row as `orion_readonly`. No model writes the summary.

**Tech Stack:** Python 3, FastAPI Hub, asyncpg, Postgres, GitHub REST via the existing `GitHubPrReader`, universe map `snapshot.json` + `sessions.json`, Hub vanilla JS card, `orion.dig`.

**Spec:** `docs/superpowers/specs/2026-12-25-dev-arcs-roundup-design.md`

## Global Constraints

- One spec path matching `docs/superpowers/specs/*.md` is one arc. Reuse `orion.session_threads.pr_message.SPEC_GLOB_RE`. Do **not** apply `MAX_SPEC_FILES` (that cap is only for Orion's review messages).
- Finished PRs stay on the page for 7 Denver days after merge. Daily write at 06:00 America/Denver; if Hub starts later and today's row is missing, write then.
- Status words only: `spec only`, `draft`, `open`, `partly landed`, `landed`. If a session is running, add the mark `session running`. No percent complete.
- A failed GitHub or universe read is `UNREAD` with a reason. Never print `0 PRs` or `no sessions` for a failed read.
- The payload never stores a session prompt, last prompt, or transcript.
- Card title: `Work in play`. Dig command: `arcs` (plural). Never name it `arc`: `dig arc <id>` already opens a Temporal Self arc.
- `GET /api/arcs` uses the same loopback/Tailscale check as `scripts/dev_universe_routes.py` `client_allowed`.
- Flag `HUB_ARCS_ROUNDUP_ENABLED=true` in settings and `.env_example`. Rollback flag, not a rollout flag.
- No bus channel, no schema-registry event, no new organ, no cortex call, no model call.
- Hub writes Postgres itself (`app.state.memory_pg_pool`), as session threads do. Dig reads with `ReadOnlyPsql`. Grant file is written, never applied by the agent.
- `/sessions.json` rows do **not** include `specs`. Gather must read `/snapshot.json` for `specs` and `prs`, and `/sessions.json?limit=1000&headless=show` for `live.state`, `headless`, `branch`, `worktree_path`, `title`. Join on session id. Filter snapshot specs with `SPEC_GLOB_RE` (snapshot currently keeps every path under `docs/superpowers/specs/`, including non-`.md` files).
- Do not add a Hub proxy route for `/snapshot.json`. `tests/test_dev_sessions_hub_tab.py` requires Hub's only dev-universe route to stay `/api/dev-universe/sessions`.
- Dig brief: measure `len(DIG_BRIEF_LINE)` after the new sentence and raise `MAX_BRIEF_CHARS` to that length, with a dated reason. Update `orion/dig/tests/test_paint.py`, which currently pins length 1491 and max 1540.
- Work in the worktree `/mnt/scripts/Orion-Sapienform-arcs-roundup` on branch `docs/arcs-roundup` until a feat branch is made for the build. Do not commit on the primary checkout.
- Agents do not apply the grant, do not deploy, and do not restart Hub.

## File map

| File | Responsibility |
|---|---|
| `services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql` | Additive table |
| `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql` | `SELECT` for `orion_readonly` |
| `orion/dev_arcs/__init__.py` | Package marker |
| `orion/dev_arcs/group.py` | Window, join PR/session to spec, status, main arcs |
| `orion/dev_arcs/gather.py` | GitHub + universe fetch; UNREAD on failure |
| `orion/dev_arcs/render.py` | Dig/card text lines from a payload |
| `orion/dev_arcs/store.py` | SQL for upsert, newest row, row by day, prune |
| `orion/dev_arcs/tests/test_group.py` | Grouping and status |
| `orion/dev_arcs/tests/test_gather.py` | UNREAD and join |
| `orion/dev_arcs/tests/test_render.py` | Print lines |
| `orion/dev_arcs/tests/test_migration_shape.py` | Table and grant files exist and match |
| `services/orion-hub/scripts/arcs_roundup_loop.py` | Daily write |
| `services/orion-hub/scripts/arcs_routes.py` | `GET /api/arcs`, `GET /api/arcs/{day}` |
| `services/orion-hub/static/js/arcs.js` | Card renderer, textContent only |
| `orion/dig/arcs.py` | Dig read + print |
| Modify Hub home, settings, compose, `.env_example`, README, dig kit, wiki | Wiring |

---

### Task 1: Table and grant files

**Files:**
- Create: `services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql`
- Create: `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`
- Create: `orion/dev_arcs/tests/test_migration_shape.py`

**Interfaces:**
- Consumes: nothing
- Produces: table `orion_dev_arc_roundup(day_id date PK, written_at timestamptz, payload jsonb, sources jsonb)`

- [ ] **Step 1: Write the failing shape test**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MIG = ROOT / "services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql"
GRANT = ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql"


def test_migration_declares_hub_and_creates_the_table():
    text = MIG.read_text(encoding="utf-8")
    assert "-- ORION-MIGRATION-REQUIRED-BY: orion-hub" in text
    assert "CREATE TABLE IF NOT EXISTS orion_dev_arc_roundup" in text
    for col in ("day_id", "written_at", "payload", "sources"):
        assert col in text
    assert "GRANT" not in text


def test_grant_is_select_only():
    text = GRANT.read_text(encoding="utf-8")
    assert "GRANT SELECT ON public.orion_dev_arc_roundup TO orion_readonly;" in text
    assert "INSERT" not in text and "UPDATE" not in text and "DELETE" not in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /mnt/scripts/Orion-Sapienform-arcs-roundup && .venv/bin/pytest orion/dev_arcs/tests/test_migration_shape.py -v`

Expected: FAIL with file not found.

- [ ] **Step 3: Write the migration and grant**

`manual_migration_orion_dev_arc_roundup_v1.sql`:

```sql
-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Daily work-in-play page (docs/superpowers/specs/2026-12-25-dev-arcs-roundup-design.md).
-- Writer: Hub scripts/arcs_roundup_loop.py. Readers: GET /api/arcs, dig arcs (orion_readonly).
-- Additive DDL only. Grant is a separate hand-applied file:
--   scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql

CREATE TABLE IF NOT EXISTS orion_dev_arc_roundup (
    day_id      date PRIMARY KEY,
    written_at  timestamptz NOT NULL,
    payload     jsonb NOT NULL,
    sources     jsonb NOT NULL
);
```

`scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`:

```sql
-- orion_readonly SELECT on the daily work-in-play page. dig arcs reads it from a turn.
-- Apply after services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney < scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql
GRANT SELECT ON public.orion_dev_arc_roundup TO orion_readonly;
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_migration_shape.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql \
  scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql \
  orion/dev_arcs/tests/test_migration_shape.py
git commit -m "$(cat <<'EOF'
Add the daily work-in-play table and Orion's read grant.

EOF
)"
```

---

### Task 2: Group PRs and sessions under specs

**Files:**
- Create: `orion/dev_arcs/__init__.py` (empty)
- Create: `orion/dev_arcs/group.py`
- Create: `orion/dev_arcs/tests/test_group.py`

**Interfaces:**
- Consumes: `SPEC_GLOB_RE` from `orion.session_threads.pr_message`
- Produces:
  - `WINDOW_DAYS = 7`
  - `MAIN_ARCS_CAP = 12`
  - `spec_paths_of(paths: list[str]) -> list[str]`
  - `arc_status(prs: list[dict]) -> str`  # each pr has `state` in draft|open|merged
  - `build_payload(*, day: str, prs: list[dict], sessions: list[dict], sources: dict) -> dict`
  - PR dict: `number, title, state, draft, merged_at, updated_at, files` (`files` is a list of path strings)
  - Session dict: `id, title, source, headless, running, worktree, branch, specs, prs, last_at`
  - Payload keys: `day, main_arcs, arcs, no_spec, unmatched_sessions, cuts`

- [ ] **Step 1: Write the failing tests**

```python
from orion.dev_arcs.group import arc_status, build_payload, spec_paths_of

SPEC_A = "docs/superpowers/specs/2026-12-24-living-memory-design.md"
SPEC_B = "docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md"


def test_spec_paths_keep_only_top_level_spec_markdown():
    assert spec_paths_of([
        SPEC_A,
        "docs/superpowers/specs/assets/x.png",
        "services/orion-hub/app/x.py",
        "docs/superpowers/specs/nested/no.md",
    ]) == [SPEC_A]


def test_status_words():
    assert arc_status([]) == "spec only"
    assert arc_status([{"state": "draft"}]) == "draft"
    assert arc_status([{"state": "open"}]) == "open"
    assert arc_status([{"state": "merged"}, {"state": "open"}]) == "partly landed"
    assert arc_status([{"state": "merged"}]) == "landed"


def test_two_specs_three_prs_two_sessions_and_a_shared_pr():
    prs = [
        {"number": 1, "title": "draft mem", "state": "draft", "draft": True,
         "merged_at": None, "updated_at": "2026-12-25T12:00:00Z", "files": [SPEC_A]},
        {"number": 2, "title": "open sky", "state": "open", "draft": False,
         "merged_at": None, "updated_at": "2026-12-25T13:00:00Z", "files": [SPEC_B]},
        {"number": 3, "title": "merged both", "state": "merged", "draft": False,
         "merged_at": "2026-12-24T10:00:00Z", "updated_at": "2026-12-24T10:00:00Z",
         "files": [SPEC_A, SPEC_B, "orion/x.py"]},
        {"number": 4, "title": "no spec", "state": "open", "draft": False,
         "merged_at": None, "updated_at": "2026-12-25T11:00:00Z", "files": ["README.md"]},
    ]
    sessions = [
        {"id": "s1", "title": "mem work", "source": "claude", "headless": False,
         "running": True, "worktree": "/wt/mem", "branch": "feat/mem",
         "specs": [SPEC_A], "prs": [1], "last_at": "2026-12-25T14:00:00Z"},
        {"id": "s2", "title": "sky work", "source": "cursor", "headless": False,
         "running": False, "worktree": "/wt/sky", "branch": "feat/sky",
         "specs": [SPEC_B], "prs": [2], "last_at": "2026-12-24T09:00:00Z"},
        {"id": "s3", "title": "loose", "source": "claude", "headless": True,
         "running": True, "worktree": "/wt/x", "branch": "feat/x",
         "specs": [], "prs": [], "last_at": "2026-12-25T08:00:00Z"},
    ]
    page = build_payload(day="2026-12-25", prs=prs, sessions=sessions,
                         sources={"github": {"status": "ok"}, "universe": {"status": "ok"}})
    by_spec = {a["spec"]: a for a in page["arcs"]}
    assert set(by_spec) == {SPEC_A, SPEC_B}
    assert by_spec[SPEC_A]["status"] == "partly landed"
    assert by_spec[SPEC_A]["session_running"] is True
    assert SPEC_B in by_spec[SPEC_A]["shared_with"]
    assert SPEC_A in by_spec[SPEC_B]["shared_with"]
    assert [p["number"] for p in page["no_spec"]["prs"]] == [4]
    assert [s["id"] for s in page["unmatched_sessions"]] == ["s3"]
    assert page["main_arcs"][0]["spec"] in (SPEC_A, SPEC_B)
    assert "prompt" not in str(page)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_group.py -v`

Expected: FAIL with import error.

- [ ] **Step 3: Write `orion/dev_arcs/group.py`**

```python
"""Group GitHub PRs and universe sessions under design specs."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any
from zoneinfo import ZoneInfo

from orion.session_threads.pr_message import SPEC_GLOB_RE

WINDOW_DAYS = 7
MAIN_ARCS_CAP = 12
DENVER = ZoneInfo("America/Denver")


def spec_paths_of(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if SPEC_GLOB_RE.match(p) and p not in out:
            out.append(p)
    return out


def arc_status(prs: list[dict[str, Any]]) -> str:
    if not prs:
        return "spec only"
    states = {str(p.get("state") or "") for p in prs}
    merged = "merged" in states
    openish = bool(states & {"draft", "open"})
    if merged and openish:
        return "partly landed"
    if merged:
        return "landed"
    if states == {"draft"}:
        return "draft"
    return "open"


def _left(prs: list[dict[str, Any]], sessions: list[dict[str, Any]]) -> list[str]:
    left: list[str] = []
    for p in prs:
        if p.get("state") == "draft":
            left.append(f"draft PR #{p['number']}")
        elif p.get("state") == "open":
            left.append(f"open PR #{p['number']}")
    for s in sessions:
        if s.get("running"):
            left.append(f"session running: {s.get('title') or s.get('id')}")
    if not prs:
        left.append("no PR yet")
    return left


def _activity(arc: dict[str, Any]) -> str:
    times = [p.get("updated_at") or p.get("merged_at") or "" for p in arc["prs"]]
    times += [s.get("last_at") or "" for s in arc["sessions"]]
    return max(times) if times else ""


def build_payload(*, day: str, prs: list[dict[str, Any]], sessions: list[dict[str, Any]],
                  sources: dict[str, Any]) -> dict[str, Any]:
    arcs: dict[str, dict[str, Any]] = {}

    def arc(spec: str) -> dict[str, Any]:
        return arcs.setdefault(spec, {"spec": spec, "prs": [], "sessions": [], "shared_with": []})

    no_spec_prs: list[dict[str, Any]] = []
    pr_specs: dict[int, list[str]] = {}
    for pr in prs:
        specs = spec_paths_of(list(pr.get("files") or []))
        pr_specs[int(pr["number"])] = specs
        slim = {k: pr[k] for k in ("number", "title", "state", "merged_at", "updated_at") if k in pr}
        if not specs:
            no_spec_prs.append(slim)
            continue
        for spec in specs:
            arc(spec)["prs"].append(slim)
            others = [s for s in specs if s != spec]
            for other in others:
                if other not in arc(spec)["shared_with"]:
                    arc(spec)["shared_with"].append(other)

    unmatched: list[dict[str, Any]] = []
    no_spec_sessions: list[dict[str, Any]] = []
    for sess in sessions:
        slim = {k: sess.get(k) for k in
                ("id", "title", "source", "headless", "running", "worktree", "branch", "prs", "last_at")}
        specs = spec_paths_of(list(sess.get("specs") or []))
        linked = [n for n in (sess.get("prs") or []) if isinstance(n, int)]
        joined: list[str] = []
        for spec in specs:
            joined.append(spec)
        for n in linked:
            for spec in pr_specs.get(n) or []:
                if spec not in joined:
                    joined.append(spec)
        if joined:
            for spec in joined:
                arc(spec)["sessions"].append(slim)
            continue
        if any(n in {p["number"] for p in no_spec_prs} for n in linked):
            no_spec_sessions.append(slim)
            continue
        unmatched.append(slim)

    built = []
    for spec, raw in arcs.items():
        status = arc_status(raw["prs"])
        running = any(s.get("running") for s in raw["sessions"])
        built.append({
            "spec": spec,
            "status": status,
            "session_running": running,
            "prs": raw["prs"],
            "sessions": raw["sessions"],
            "done": [p["number"] for p in raw["prs"] if p.get("state") == "merged"],
            "left": _left(raw["prs"], raw["sessions"]),
            "shared_with": raw["shared_with"],
        })
    inflight = [a for a in built if a["status"] != "landed" or a["session_running"]]
    inflight.sort(key=_activity, reverse=True)
    main = [{"spec": a["spec"], "status": a["status"], "left": a["left"],
             "session_running": a["session_running"]} for a in inflight[:MAIN_ARCS_CAP]]
    cuts = []
    if len(inflight) > MAIN_ARCS_CAP:
        cuts.append({"list": "main_arcs", "left_out": len(inflight) - MAIN_ARCS_CAP})
    built.sort(key=lambda a: a["spec"])
    return {
        "day": day,
        "main_arcs": main,
        "arcs": built,
        "no_spec": {"prs": no_spec_prs, "sessions": no_spec_sessions},
        "unmatched_sessions": unmatched,
        "cuts": cuts,
        "sources": sources,
    }


def denver_today(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return now.astimezone(DENVER).date().isoformat()


def merged_cutoff(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    start = datetime.combine(now.astimezone(DENVER).date() - timedelta(days=WINDOW_DAYS - 1),
                             datetime.min.time(), tzinfo=DENVER)
    return start.astimezone(timezone.utc)
```

Keep `PurePosixPath` unused out of the file if the linter complains; `SPEC_GLOB_RE` already rejects nested paths.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_group.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add orion/dev_arcs/__init__.py orion/dev_arcs/group.py orion/dev_arcs/tests/test_group.py
git commit -m "$(cat <<'EOF'
Group pull requests and sessions under each design spec.

EOF
)"
```

---

### Task 3: Gather GitHub and universe, UNREAD on failure

**Files:**
- Create: `orion/dev_arcs/gather.py`
- Create: `orion/dev_arcs/tests/test_gather.py`
- Modify: `services/orion-hub/scripts/session_pr_backfill.py` (`candidate_prs` return dict: add `"draft": bool(pull.get("draft"))`)

**Interfaces:**
- Consumes: `GitHubPrReader` from `scripts.session_pr_backfill` is Hub-local; gather must not import Hub scripts. Put GitHub list/files in `orion/dev_arcs/gather.py` using `httpx` and `ORION_GITHUB_TOKEN` / `GH_TOKEN`, same endpoints as `GitHubPrReader`.
- Produces: `async def gather(*, repo: str, universe_url: str, token: str, now: datetime | None = None) -> tuple[list[dict], list[dict], dict]`
  - returns `(prs, sessions, sources)`
  - `sources["github"]` / `sources["universe"]` are `{"status": "ok"}` or `{"status": "UNREAD", "reason": "..."}`
  - On GitHub failure, `prs` is `[]` and sources say UNREAD. Callers must not treat that as zero PRs.
  - Session `running` is true when `live.state` is `live` or `tmux`. `unknown` is not running; the slim session may carry `running_unknown: true`.
  - Drop `first_prompt`, `last_prompt`, transcript fields before returning.

- [ ] **Step 1: Write the failing tests**

```python
import asyncio
from datetime import datetime, timezone

from orion.dev_arcs.gather import gather, join_sessions, pr_state


def test_pr_state_draft_open_merged():
    assert pr_state({"draft": True, "merged_at": None, "state": "open"}) == "draft"
    assert pr_state({"draft": False, "merged_at": None, "state": "open"}) == "open"
    assert pr_state({"draft": False, "merged_at": "2026-12-24T00:00:00Z", "state": "closed"}) == "merged"


def test_join_sessions_takes_specs_from_snapshot_and_live_from_table():
    snapshot = {"sessions": [{
        "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "specs": ["docs/superpowers/specs/2026-12-24-living-memory-design.md",
                  "docs/superpowers/specs/assets/x.png"],
        "prs": [1],
        "last_at": "2026-12-25T12:00:00Z",
        "workstream": "mem",
    }]}
    table = {"sessions": [{
        "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "title": "mem work",
        "source": "claude",
        "headless": False,
        "branch": "feat/mem",
        "worktree_path": "/wt/mem",
        "last_at": "2026-12-25T12:00:00Z",
        "live": {"state": "tmux"},
        "last_prompt": "SECRET PROMPT",
        "prs": [{"number": 1}],
    }]}
    rows = join_sessions(snapshot, table)
    assert rows[0]["specs"] == ["docs/superpowers/specs/2026-12-24-living-memory-design.md"]
    assert rows[0]["running"] is True
    assert rows[0]["prs"] == [1]
    assert "SECRET" not in str(rows)
    assert "last_prompt" not in rows[0]


def test_github_failure_is_unread_not_zero(monkeypatch):
    async def boom(*_a, **_k):
        raise RuntimeError("github down")

    monkeypatch.setattr("orion.dev_arcs.gather.list_prs", boom)

    async def ok_universe(*_a, **_k):
        return [], {"status": "ok"}

    monkeypatch.setattr("orion.dev_arcs.gather.list_sessions", ok_universe)
    prs, sessions, sources = asyncio.run(gather(
        repo="junebug-junie/Orion-Sapienform",
        universe_url="http://map.test:8790",
        token="t",
        now=datetime(2026, 12, 25, 15, tzinfo=timezone.utc),
    ))
    assert prs == []
    assert sources["github"]["status"] == "UNREAD"
    assert "github down" in sources["github"]["reason"]
    assert sources["universe"]["status"] == "ok"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_gather.py -v`

Expected: FAIL with import error.

- [ ] **Step 3: Implement gather**

`pr_state`: merged if `merged_at`; else draft if `draft`; else open if state open; closed-unmerged PRs are dropped.

`list_prs`: GET `/repos/{repo}/pulls?state=open` all pages, and `state=closed&sort=updated` until `updated_at` is older than `merged_cutoff`. Keep a closed PR only when `merged_at` is on or after the cutoff. For each kept PR, GET `/pulls/{n}/files` and set `files` to path strings. Token header `Authorization: Bearer {token}`. Any HTTP or network error raises; `gather` catches and sets UNREAD.

`list_sessions`: GET `{universe_url}/snapshot.json` and `{universe_url}/sessions.json?limit=1000&headless=show`. Join with `join_sessions`. Keep a session when it is running, or `last_at` is within 7 Denver days. Failure → UNREAD, sessions `[]`.

`join_sessions`: snapshot `specs` filtered by `spec_paths_of`; snapshot `prs` as ints; table supplies title, source, headless, branch, worktree_path, live.state. Never copy prompt fields.

Also add `"draft": bool(pull.get("draft"))` to `GitHubPrReader.candidate_prs` so the Hub reader stays aligned; existing callers ignore the extra key. Add a one-line assertion in an existing backfill test if one already inspects that dict; otherwise leave backfill tests unchanged.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_gather.py services/orion-hub/tests/test_session_pr_backfill.py -q`

Expected: PASS. If `test_session_pr_backfill.py` does not exist, run the hub session backfill tests that do: `ls services/orion-hub/tests | rg backfill`.

- [ ] **Step 5: Commit**

```bash
git add orion/dev_arcs/gather.py orion/dev_arcs/tests/test_gather.py \
  services/orion-hub/scripts/session_pr_backfill.py
git commit -m "$(cat <<'EOF'
Gather GitHub PRs and universe sessions for the daily arcs page.

EOF
)"
```

---

### Task 4: Render the page as plain lines

**Files:**
- Create: `orion/dev_arcs/render.py`
- Create: `orion/dev_arcs/tests/test_render.py`

**Interfaces:**
- Consumes: payload from `build_payload`
- Produces: `render_lines(payload: dict, *, written_at: str | None, stale: bool, write_enabled: bool) -> list[str]`

- [ ] **Step 1: Write the failing test**

```python
from orion.dev_arcs.render import render_lines

PAYLOAD = {
    "day": "2026-12-25",
    "main_arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open",
                   "left": ["open PR #2"], "session_running": True}],
    "arcs": [{"spec": "docs/superpowers/specs/a.md", "status": "open",
              "session_running": True, "prs": [{"number": 2, "title": "open sky", "state": "open"}],
              "sessions": [{"title": "sky work", "running": True, "branch": "feat/sky",
                            "worktree": "/wt/sky", "source": "cursor", "headless": False}],
              "done": [], "left": ["open PR #2"], "shared_with": []}],
    "no_spec": {"prs": [], "sessions": []},
    "unmatched_sessions": [],
    "cuts": [],
    "sources": {"github": {"status": "ok"}, "universe": {"status": "UNREAD", "reason": "map down"}},
}


def test_render_names_status_and_unread_never_zero():
    lines = render_lines(PAYLOAD, written_at="2026-12-25T13:00:00Z", stale=False, write_enabled=True)
    text = "\n".join(lines)
    assert "Work in play 2026-12-25" in text
    assert "open" in text and "session running" in text
    assert "UNREAD" in text and "map down" in text
    assert "0 sessions" not in text
    assert "PR #2" in text


def test_no_page_and_write_off():
    assert render_lines({}, written_at=None, stale=False, write_enabled=True) == [
        "no work-in-play page yet"
    ]
    assert "daily write is off" in render_lines({}, written_at=None, stale=False, write_enabled=False)[0]
```

- [ ] **Step 2: Run to verify fail**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_render.py -v`

Expected: FAIL

- [ ] **Step 3: Implement `render_lines`**

First line: `Work in play {day}` plus `written {written_at}` and `STALE` when stale. Then one line per source that is UNREAD. Then `Main arcs:` and one line per main arc: `{filename}  {status}  {left joined}`. Then each arc with its PRs and sessions. Then `no spec` and `sessions with no arc`. Cuts print as `cut: {list} left out {n}`. Filename is the last path segment of `spec`.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest orion/dev_arcs/tests/test_render.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add orion/dev_arcs/render.py orion/dev_arcs/tests/test_render.py
git commit -m "$(cat <<'EOF'
Render the daily work-in-play page as plain lines.

EOF
)"
```

---

### Task 5: Store SQL and Hub daily loop

**Files:**
- Create: `orion/dev_arcs/store.py`
- Create: `services/orion-hub/scripts/arcs_roundup_loop.py`
- Create: `services/orion-hub/tests/test_arcs_roundup_loop.py`
- Modify: `services/orion-hub/app/settings.py` (after `HUB_DEV_UNIVERSE_URL`)
- Modify: `services/orion-hub/.env_example`
- Modify: `services/orion-hub/docker-compose.yml`
- Modify: `services/orion-hub/scripts/main.py` (start/stop next to session roundup)

**Interfaces:**
- Consumes: `gather`, `build_payload`, `denver_today`, pool `app.state.memory_pg_pool`
- Produces:
  - `UPSERT_SQL`, `NEWEST_SQL`, `DAY_SQL`, `PRUNE_SQL`
  - `class ArcsRoundupLoop` with `start()`, `stop()`, `async def write_today() -> None`
  - Settings: `HUB_ARCS_ROUNDUP_ENABLED: bool = True`, `HUB_ARCS_ROUNDUP_TZ: str = "America/Denver"`, `HUB_ARCS_ROUNDUP_HOUR: int = 6`

- [ ] **Step 1: Write the failing loop test**

```python
import asyncio
from datetime import datetime, timezone

from scripts.arcs_roundup_loop import ArcsRoundupLoop, should_write


def test_should_write_at_six_denver_or_when_today_is_missing():
    # 13:00 UTC = 06:00 Denver in December (MST, UTC-7)
    six = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    later = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)
    assert should_write(now=six, newest_day=None, hour=6, tz_name="America/Denver") is True
    assert should_write(now=later, newest_day="2026-12-25", hour=6, tz_name="America/Denver") is False
    assert should_write(now=later, newest_day="2026-12-24", hour=6, tz_name="America/Denver") is True
    assert should_write(now=datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc),
                        newest_day="2026-12-25", hour=6, tz_name="America/Denver") is False


class FakePool:
    def __init__(self):
        self.rows = {}
        self.fail = False

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def fetchrow(self, sql, *args):
        if "ORDER BY day_id DESC" in sql:
            if not self.rows:
                return None
            day = max(self.rows)
            return self.rows[day]
        return self.rows.get(args[0])

    async def execute(self, sql, *args):
        if self.fail:
            raise RuntimeError("db down")
        if sql.strip().upper().startswith("DELETE"):
            return
        day, written_at, payload, sources = args
        self.rows[str(day)] = {"day_id": day, "written_at": written_at,
                               "payload": payload, "sources": sources}


def test_write_today_upserts_and_failed_write_keeps_yesterday(monkeypatch):
    pool = FakePool()
    pool.rows["2026-12-24"] = {"day_id": "2026-12-24", "payload": {"day": "2026-12-24"},
                               "written_at": "x", "sources": {}}

    async def fake_gather(**_k):
        return (
            [{"number": 2, "title": "open sky", "state": "open", "draft": False,
              "merged_at": None, "updated_at": "2026-12-25T13:00:00Z",
              "files": ["docs/superpowers/specs/a.md"]}],
            [],
            {"github": {"status": "ok"}, "universe": {"status": "ok"}},
        )

    monkeypatch.setattr("scripts.arcs_roundup_loop.gather", fake_gather)
    loop = ArcsRoundupLoop(enabled=True, pool_provider=lambda: pool,
                           repo="junebug-junie/Orion-Sapienform",
                           universe_url="http://map.test", token="t",
                           tz_name="America/Denver", hour=6)
    asyncio.run(loop.write_today(now=datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))
    assert "2026-12-25" in pool.rows
    pool.fail = True
    try:
        asyncio.run(loop.write_today(now=datetime(2026, 12, 26, 18, tzinfo=timezone.utc)))
    except RuntimeError:
        pass
    assert "2026-12-24" in pool.rows
```

- [ ] **Step 2: Run to verify fail**

Run: `cd services/orion-hub && ../../.venv/bin/pytest tests/test_arcs_roundup_loop.py -v`

Expected: FAIL

- [ ] **Step 3: Implement store + loop + wiring**

`store.py` SQL (no backslash; dig ReadOnlyPsql refuses `\`). Use `$1` for Hub asyncpg. Dig will use a separate literal query in Task 7.

```python
UPSERT_SQL = """
INSERT INTO orion_dev_arc_roundup (day_id, written_at, payload, sources)
VALUES ($1, $2, $3::jsonb, $4::jsonb)
ON CONFLICT (day_id) DO UPDATE
SET written_at = EXCLUDED.written_at, payload = EXCLUDED.payload, sources = EXCLUDED.sources
"""
NEWEST_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup ORDER BY day_id DESC LIMIT 1"
DAY_SQL = "SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup WHERE day_id = $1"
PRUNE_SQL = "DELETE FROM orion_dev_arc_roundup WHERE day_id < $1"
```

`should_write`: true when newest_day is not Denver today, and (Denver hour >= `hour` OR newest_day is None). After 06:00, a missing today row writes. Before 06:00, only write if there is no row at all? Spec: "If Hub starts later and today's row is missing, Hub writes it then." So missing today after start writes even before 06:00 if Hub just came up and yesterday exists? Spec says 06:00, or on Hub start if today's row is missing. Implement: on `start()`, call `write_today` once if today's row is missing; thereafter tick every 60s and write when Denver hour >= 6 and today's row is missing.

On gather+build success: upsert, prune rows older than 90 days, log `arcs_roundup_wrote day=... arcs=... unread=...`.

On failure: log `arcs_roundup_failed`, do not delete yesterday.

`main.py`: construct `ArcsRoundupLoop` with `enabled=settings.HUB_ARCS_ROUNDUP_ENABLED`, `pool_provider=lambda: getattr(app.state, "memory_pg_pool", None)`, repo `settings.HUB_SESSION_ROUNDUP_GITHUB_REPO`, universe `settings.HUB_DEV_UNIVERSE_URL`, token from `ORION_GITHUB_TOKEN` or `GH_TOKEN`. Start after session roundup. Stop on shutdown next to `session_roundup_loop.stop()`.

Settings + `.env_example` + compose, defaults true / America/Denver / 6.

After `.env_example` change: `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub` then `--check`.

- [ ] **Step 4: Run tests and env check**

Run:

```bash
cd /mnt/scripts/Orion-Sapienform-arcs-roundup/services/orion-hub && ../../.venv/bin/pytest tests/test_arcs_roundup_loop.py -v
python3 scripts/sync_local_env_from_example.py --check
```

Expected: PASS and env check exit 0.

- [ ] **Step 5: Commit**

```bash
git add orion/dev_arcs/store.py services/orion-hub/scripts/arcs_roundup_loop.py \
  services/orion-hub/tests/test_arcs_roundup_loop.py services/orion-hub/app/settings.py \
  services/orion-hub/.env_example services/orion-hub/docker-compose.yml \
  services/orion-hub/scripts/main.py
git commit -m "$(cat <<'EOF'
Write the daily work-in-play page from Hub.

EOF
)"
```

---

### Task 6: Hub GET routes

**Files:**
- Create: `services/orion-hub/scripts/arcs_routes.py`
- Create: `services/orion-hub/tests/test_arcs_routes.py`
- Modify: `services/orion-hub/scripts/main.py` (`include_router`)

**Interfaces:**
- Consumes: `client_allowed` from `scripts.dev_universe_routes`, pool, `NEWEST_SQL` / `DAY_SQL`
- Produces: `GET /api/arcs` and `GET /api/arcs/{day}` returning `{ok, day, written_at, stale, payload, sources, notes}`

- [ ] **Step 1: Write the failing route tests**

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts import arcs_routes


def _app(pool):
    app = FastAPI()
    app.state.memory_pg_pool = pool
    app.include_router(arcs_routes.router)
    return app


def test_lan_is_403():
    client = TestClient(_app(pool=None))
    # TestClient uses "testclient" as host; force a LAN client via the route helper.
    assert arcs_routes.client_allowed("192.168.1.9") is False
    assert arcs_routes.client_allowed("127.0.0.1") is True
    assert arcs_routes.client_allowed("100.92.216.81") is True


def test_missing_table_is_a_note_not_empty_ok(monkeypatch):
    class Boom:
        def acquire(self):
            return self
        async def __aenter__(self):
            raise Exception("undefined table")
        async def __aexit__(self, *a):
            return False

    # Prefer the same UndefinedTable handling as wants_routes: notes=["orion_dev_arc_roundup_unavailable"]
```

Use the real TestClient host. Starlette TestClient sets `request.client.host` to `testclient`, which is not an IP, so `client_allowed` returns False. Follow `tests/test_dev_sessions_hub_tab.py`: call the route function with a fake request whose `client.host` is `127.0.0.1`.

```python
import asyncio
from types import SimpleNamespace

from scripts import arcs_routes


def test_loopback_reads_newest_row():
    class Conn:
        async def fetchrow(self, sql, *args):
            return {"day_id": "2026-12-25", "written_at": None,
                    "payload": {"day": "2026-12-25", "main_arcs": []},
                    "sources": {"github": {"status": "ok"}}}

    class Pool:
        def acquire(self):
            return self
        async def __aenter__(self):
            return Conn()
        async def __aexit__(self, *a):
            return False

    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"),
                          app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=Pool())))
    body = asyncio.run(arcs_routes.get_arcs(req))
    assert body["ok"] is True
    assert body["day"] == "2026-12-25"
```

- [ ] **Step 2: Run to verify fail**

Run: `cd services/orion-hub && ../../.venv/bin/pytest tests/test_arcs_routes.py -v`

Expected: FAIL

- [ ] **Step 3: Implement routes**

Copy `client_allowed` import from `dev_universe_routes`. 403 body: `{"error": "work in play is shown to loopback and tailnet clients only"}`. Missing table: `ok: true`, `payload: null`, `notes: ["orion_dev_arc_roundup_unavailable"]`. No row: `payload: null`, `notes: ["no_page_yet"]`. `stale` true when `day_id` is not Denver today. `{day}` must match `YYYY-MM-DD` or 400.

`main.py`: `from scripts.arcs_routes import router as arcs_router` and `app.include_router(arcs_router)`.

- [ ] **Step 4: Run to verify pass**

Run: `cd services/orion-hub && ../../.venv/bin/pytest tests/test_arcs_routes.py tests/test_dev_sessions_hub_tab.py -q`

Expected: PASS, and Hub still has only `/api/dev-universe/sessions`.

- [ ] **Step 5: Commit**

```bash
git add services/orion-hub/scripts/arcs_routes.py services/orion-hub/tests/test_arcs_routes.py \
  services/orion-hub/scripts/main.py
git commit -m "$(cat <<'EOF'
Serve the daily work-in-play page from Hub.

EOF
)"
```

---

### Task 7: Hub card to the right of Orion's projects

**Files:**
- Modify: `services/orion-hub/templates/index.html`
- Modify: `services/orion-hub/static/js/hub-home.js`
- Create: `services/orion-hub/static/js/arcs.js`
- Create: `services/orion-hub/static/js/arcs.test.js`
- Modify: `services/orion-hub/tests/test_hub_home_layout.py`
- Modify: `services/orion-hub/static/js/hub-home.test.js` if tileCount needs a case
- Modify: `services/orion-hub/tests/test_hub_home_browser_smoke.py` only if it lists every tile

**Interfaces:**
- Consumes: `GET /api/arcs`
- Produces: tile `arcs`, card `arcsCard`, list `arcsList`, status `arcsStatus`

- [ ] **Step 1: Write the failing layout and JS tests**

In `test_hub_home_layout.py` change the expected tile order to:

```python
assert re.findall(r'data-hub-tile="(\w+)"', decks) == [
    "asks", "chores", "people", "pages", "projects", "arcs", "wants"]
for card in (..., "projectsCard", "arcsCard", "wantsCard"):
```

`arcs.test.js`:

```javascript
const test = require("node:test");
const assert = require("node:assert/strict");
const arcs = require("./arcs.js");

test("status line counts in-flight main arcs, never a fake zero on a failed load", () => {
  assert.equal(arcs.statusLine(null, "Could not load work in play."), "Could not load work in play.");
  assert.equal(arcs.statusLine({ notes: ["no_page_yet"] }), "No work-in-play page yet.");
  assert.equal(arcs.statusLine({ stale: true, day: "2026-12-24", payload: { main_arcs: [{}, {}] } }),
    "2 arcs in play. Page is stale: 2026-12-24.");
});
```

Export `statusLine` from `arcs.js` the same way `hub-home.js` exports helpers (`module.exports` at the bottom if `typeof module !== "undefined"`).

- [ ] **Step 2: Run to verify fail**

Run:

```bash
cd /mnt/scripts/Orion-Sapienform-arcs-roundup/services/orion-hub
../../.venv/bin/pytest tests/test_hub_home_layout.py -v
node --test static/js/arcs.test.js
```

Expected: FAIL

- [ ] **Step 3: Implement the card**

Tile HTML, immediately after the projects tile:

```html
<button type="button" class="hub-tile" data-hub-tile="arcs" aria-pressed="false"><span class="hub-tile__top"><span>Work in play</span><span class="hub-tile__num"><span class="hub-tile__count" data-hub-tile-count>–</span> <span class="hub-tile__unit">arcs</span></span></span><span class="hub-tile__teaser" data-hub-tile-teaser></span></button>
```

Card HTML after `projectsCard`, before `wantsCard`:

```html
<div id="arcsCard" class="w-full bg-gray-900 rounded-2xl shadow-lg p-5 space-y-2">
  <div class="hub-deck-head">
    <h2 class="text-xl font-bold text-white inline">Work in play</h2>
    <span id="arcsStatus" class="text-[11px] text-gray-400">Loading…</span>
  </div>
  <div id="arcsList" class="mt-2 space-y-2 max-h-[40rem] overflow-y-auto pr-1"></div>
</div>
```

`hub-home.js` KINDS:

```javascript
projects: ["projectsStatus", "projectsList", "[data-project-id]"],
arcs: ["arcsStatus", "arcsList", "[data-arc-id]"],
wants: ["wantsStatus", "wantsList", "[data-want-id]"],
```

`arcs.js`: poll `GET /api/arcs` every 60s, render with `textContent` only, set `data-arc-id` to the spec path. Show main arcs first, then each arc's PRs and sessions. Script tag after `projects.js`. Status line starts with the in-flight count so `tileCount` can read it.

- [ ] **Step 4: Run tests**

Run:

```bash
../../.venv/bin/pytest tests/test_hub_home_layout.py tests/test_hub_home_browser_smoke.py -q
node --test static/js/arcs.test.js static/js/hub-home.test.js
```

Expected: PASS. Browser smoke needs the Hub test extras already used by that file.

- [ ] **Step 5: Commit**

```bash
git add services/orion-hub/templates/index.html services/orion-hub/static/js/hub-home.js \
  services/orion-hub/static/js/arcs.js services/orion-hub/static/js/arcs.test.js \
  services/orion-hub/tests/test_hub_home_layout.py services/orion-hub/static/js/hub-home.test.js
git commit -m "$(cat <<'EOF'
Show the daily work-in-play card beside Orion's projects.

EOF
)"
```

---

### Task 8: dig arcs, wiki, brief

**Files:**
- Create: `orion/dig/arcs.py`
- Create: `orion/dig/tests/test_arcs_cmd.py`
- Modify: `orion/dig/__main__.py` (HELP, dispatch, `cmd_arcs`)
- Modify: `orion/dig/README.md`
- Modify: `orion/dig/brief.py`
- Modify: `.agents/wiki/digs.md`
- Modify: `tests/test_agents_wiki.py` (`DIG_READS` add `"arcs"`)
- Modify: `orion/dig/tests/test_paint.py` and `orion/dig/tests/test_dig.py` length pins

**Interfaces:**
- Consumes: `ReadOnlyPsql`, `render_lines`, newest/day SQL with literals not `$1` (dig uses `row_to_json`)
- Produces: `cmd_arcs(args, runner) -> tuple[list[str], dict]`

- [ ] **Step 1: Write the failing dig tests**

```python
from orion.dig.arcs import cmd_arcs, ArcsError

class Fake:
    def __init__(self, row):
        self.row = row
    def run(self, sql, _opts):
        assert "\\" not in sql
        if self.row is None:
            return "", 0
        import json
        return json.dumps(self.row), 0


def test_prints_main_arcs_and_no_page():
    lines, full = cmd_arcs([], Fake({
        "day_id": "2026-12-25",
        "written_at": "2026-12-25T13:00:00Z",
        "payload": {"day": "2026-12-25", "main_arcs": [
            {"spec": "docs/superpowers/specs/a.md", "status": "open",
             "left": ["open PR #2"], "session_running": False}],
            "arcs": [], "no_spec": {"prs": [], "sessions": []},
            "unmatched_sessions": [], "cuts": [],
            "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}}},
        "sources": {"github": {"status": "ok"}, "universe": {"status": "ok"}},
    }))
    assert any("a.md" in ln and "open" in ln for ln in lines)
    lines, full = cmd_arcs([], Fake(None))
    assert lines == ["no work-in-play page yet"]


def test_read_failure_is_could_not_look():
    class Boom:
        def run(self, sql, _opts):
            return "permission denied for table orion_dev_arc_roundup", 1
    try:
        cmd_arcs([], Boom())
        assert False, "should raise"
    except ArcsError as exc:
        assert "could not look" in str(exc).lower() or "permission denied" in str(exc)
```

Also:

```python
def test_help_lists_arcs():
    from orion.dig.__main__ import HELP
    assert "arcs" in HELP
```

- [ ] **Step 2: Run to verify fail**

Run: `.venv/bin/pytest orion/dig/tests/test_arcs_cmd.py tests/test_agents_wiki.py -q`

Expected: FAIL

- [ ] **Step 3: Implement dig + docs**

SQL:

```python
NEWEST = "SELECT row_to_json(t) FROM (SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup ORDER BY day_id DESC LIMIT 1) t"
DAY = "SELECT row_to_json(t) FROM (SELECT day_id, written_at, payload, sources FROM orion_dev_arc_roundup WHERE day_id = DATE '{day}') t"
```

Reject a day that is not `YYYY-MM-DD` before SQL. Missing grant: name `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`.

`__main__.py`: `elif ns.command == "arcs" and len(a) <= 1: text = cmd_arcs(...)`. HELP line: `arcs [<day>]  daily work in play: specs, PRs, sessions.`

Wiki table: add a row `| Work in play | \`arcs\` |` under Code as it was, or a new "Repo work in play" row. `test_digs_page_names_every_dig_command` requires the command name in that table.

Brief sentence, then measure:

`Work in play, specs with their PRs and sessions: \`orion.dig arcs\`.`

Raise `MAX_BRIEF_CHARS` to the new measured length. Update paint test pins.

- [ ] **Step 4: Run tests**

Run:

```bash
.venv/bin/pytest orion/dig/tests/test_arcs_cmd.py orion/dig/tests/test_dig.py \
  orion/dig/tests/test_paint.py tests/test_agents_wiki.py -q
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add orion/dig/arcs.py orion/dig/tests/test_arcs_cmd.py orion/dig/__main__.py \
  orion/dig/README.md orion/dig/brief.py orion/dig/tests/test_paint.py \
  orion/dig/tests/test_dig.py .agents/wiki/digs.md tests/test_agents_wiki.py
git commit -m "$(cat <<'EOF'
Let Claude and Orion read the daily work-in-play page.

EOF
)"
```

---

### Task 9: Hub README and focused suite

**Files:**
- Modify: `services/orion-hub/README.md` (short section after Orion's projects card)

- [ ] **Step 1: Add the README section**

State: daily write, `GET /api/arcs`, card title Work in play, tile order, grant file name, flag `HUB_ARCS_ROUNDUP_ENABLED`, UNREAD rule, no prompts stored.

- [ ] **Step 2: Run the focused suite**

```bash
cd /mnt/scripts/Orion-Sapienform-arcs-roundup
.venv/bin/pytest orion/dev_arcs/tests orion/dig/tests/test_arcs_cmd.py \
  services/orion-hub/tests/test_arcs_roundup_loop.py \
  services/orion-hub/tests/test_arcs_routes.py \
  services/orion-hub/tests/test_hub_home_layout.py \
  tests/test_agents_wiki.py -q
node --test services/orion-hub/static/js/arcs.test.js
python3 scripts/check_migration_required_by.py
python3 scripts/sync_local_env_from_example.py --check
```

Expected: all PASS, both scripts exit 0.

- [ ] **Step 3: Commit**

```bash
git add services/orion-hub/README.md
git commit -m "$(cat <<'EOF'
Document the Hub work-in-play card.

EOF
)"
```

Live proof after merge and deploy is out of this plan: Hub log `arcs_roundup_wrote`, one row for that Denver day, the card, and `dig arcs`. Until then the live path is UNVERIFIED. Applying the grant needs Juniper's yes.

---

## Self-review

**Spec coverage**

| Spec requirement | Task |
|---|---|
| Daily saved page, one row per Denver day | 1, 5 |
| One spec = one arc; PRs and sessions under it | 2, 3 |
| Main arcs summary and status words | 2, 4 |
| 7-day finished window, 06:00 Denver, write on start if missing | 2, 5 |
| UNREAD on failed source | 3, 4 |
| No prompts stored | 3 |
| Hub card right of projects | 7 |
| `dig arcs` read-only | 8 |
| Tailnet/loopback on GET | 6 |
| Flag default true | 5 |
| Grant written, not applied | 1 |
| Non-goals: no model, no Sessions tab replacement | Global Constraints |

**Placeholder scan:** none.

**Types:** `build_payload`, `gather`, `render_lines`, `ArcsRoundupLoop.write_today`, `cmd_arcs` names match across tasks.

**Gap closed in this plan:** `/sessions.json` has no `specs`; Task 3 joins `/snapshot.json`.
