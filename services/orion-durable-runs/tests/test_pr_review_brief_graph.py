"""pr.review_brief is a code-only graph: load the pending row, write the dig line, mirror SQL.

No harness turn. Fence organs are judged against the prompt-time map on the row. The write-time
map is stored beside it. A second run of the same turn does not append a second brief.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver

from app.pr_review_brief_graph import (
    ReviewBriefDeps, build_pr_review_brief_graph, finish_detail, review_cutoff, runtime_deps,
)
from app.pr_review_brief_ledger import ReviewBriefLedger
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.pr_review_brief_run import PR_REVIEW_BRIEF_WORKFLOW, run_id_for

PROMPT = [{"prefix": "services/hub/", "files": 1, "organ_id": "organ:0123456789", "atlas_gap": False}]
WRITE = [{"prefix": "services/hub/", "files": 2, "organ_id": "organ:abcdef0123", "atlas_gap": True}]
CUTOFF = datetime(2026, 12, 6, tzinfo=timezone.utc)


class Admission:
    def __init__(self):
        self.reasons: list[str] = []

    async def release(self, state, reason):
        self.reasons.append(reason)
        return {}


class LedgerBoom:
    def write(self, **_kw):
        raise AssertionError("the ledger was written")


def _row(**over):
    row = {
        "turn_id": "turn-1",
        "pr_number": 12,
        "thread_id": "thread-1",
        "roundup_id": "round-1",
        "round_index": 0,
        "status": "pending",
        "correlation_id": "corr-1",
        "mapped_head_sha": "promptsha",
        "prompt_body_map": PROMPT,
        "fence_json": {"organs": ["organ:0123456789"], "impact": "[review_answer] The hub route changed."},
        "occurred_at": "2026-12-06T01:00:00+00:00",
    }
    row.update(over)
    return row


def _deps(tmp_path, *, enabled=True, row=None, mark=None, mark_failed=None, ledger=None, files=None):
    fetched = {"n": 0}
    payload = ["services/hub/app/main.py", "services/hub/app/extra.py"] if files is None else list(files)

    async def load(turn_id):
        if row is None:
            return None
        return row if turn_id == row["turn_id"] else None

    def fetch(_pr):
        fetched["n"] += 1
        return (list(payload), "writesha")

    return ReviewBriefDeps(
        ledger=ledger if ledger is not None else ReviewBriefLedger(tmp_path),
        enabled=lambda: enabled,
        not_before=lambda: CUTOFF,
        load_pending=load,
        mark_written=mark,
        mark_failed=mark_failed,
        fetch_files=fetch,
        map_paths=lambda files: WRITE,
        denylist=lambda: set(),
    ), fetched


def _brief():
    return {
        "review_brief": "pr.review_brief",
        "turn_id": "turn-1",
        "pr_number": 12,
        "thread_id": "thread-1",
        "roundup_id": "round-1",
        "round_index": 0,
        "timeout_sec": 120.0,
        "no_questions": False,
    }


def _run(tmp_path, deps, *, thread="run-1"):
    admission = Admission()
    graph = build_pr_review_brief_graph(admission, InMemorySaver(), deps=deps)
    state = {
        "run_id": thread,
        "correlation_id": "corr-1",
        "workflow": PR_REVIEW_BRIEF_WORKFLOW,
        "brief": _brief(),
    }
    result = asyncio.run(graph.ainvoke(state, {"configurable": {"thread_id": thread}}))
    return result, admission


def test_the_request_round_trips_and_a_later_attempt_gets_a_new_run_id():
    run_id = run_id_for("turn 1")
    req = DurableRunRequestV1.model_validate({
        "run_id": run_id,
        "workflow": "pr.review_brief",
        "correlation_id": "corr-1",
        "brief": {
            "review_brief": "pr.review_brief",
            "turn_id": "turn 1",
            "pr_number": 12,
            "thread_id": "thread-1",
        },
        "admission": {"resource": "llm.route.agent", "preferred_lane": "agent"},
    })
    again = DurableRunRequestV1.model_validate(req.model_dump(mode="json"))
    assert again.workflow == "pr.review_brief" and again.run_id == "pr-review-brief-turn-1"
    assert run_id_for("turn 1", 1) == "pr-review-brief-turn-1-a1"
    assert again.brief.review_brief == "pr.review_brief"


def test_a_run_writes_one_brief_and_a_second_run_does_not(tmp_path):
    mirrored = []

    async def mark(turn_id, brief_id, payload, written_at):
        mirrored.append((turn_id, brief_id, payload, written_at))

    deps, fetched = _deps(tmp_path, row=_row(), mark=mark)
    first, admission = _run(tmp_path, deps, thread="run-a")
    second, admission2 = _run(tmp_path, deps, thread="run-b")
    assert first["status"] == "completed" and first["outcome"] == "written" and first["created"] is True
    assert second["outcome"] == "already_live" and second["created"] is False
    assert first["brief_id"] == second["brief_id"] and first["brief_id"].startswith("rb:12:")
    assert deps.ledger.live_count("turn-1") == 1
    assert fetched["n"] == 2
    assert admission.reasons == ["completed"] and admission2.reasons == ["completed"]
    detail = finish_detail(first)
    assert detail["line"] == "pr_review_brief" and detail["brief_id"] == first["brief_id"]
    assert "impact" not in detail and "impact" not in first
    payload = mirrored[0][2]
    assert payload["mapped_head_sha"] == "promptsha"
    assert payload["body_map"][0]["organ_id"] == "organ:0123456789"
    assert payload["write_body_map"][0]["organ_id"] == "organ:abcdef0123"
    assert mirrored[1][1] == first["brief_id"]


def test_the_kill_switch_and_the_cutoff_write_nothing(tmp_path):
    off, fetched = _deps(tmp_path, enabled=False, row=_row(), ledger=LedgerBoom())
    result, admission = _run(tmp_path, off)
    assert result["status"] == "completed" and result["outcome"] == "disabled"
    assert fetched["n"] == 0 and admission.reasons == ["completed"]

    early, fetched2 = _deps(
        tmp_path, row=_row(occurred_at="2026-12-05T23:00:00+00:00"), ledger=LedgerBoom())
    result2, admission2 = _run(tmp_path, early, thread="run-early")
    assert result2["outcome"] == "before_cutoff" and result2["status"] == "completed"
    assert fetched2["n"] == 0 and admission2.reasons == ["completed"]


def test_a_mirror_failure_keeps_the_one_brief_and_the_next_run_fills_sql(tmp_path):
    calls: list[str] = []
    failed: list[tuple[str, str]] = []

    class Mark:
        fail = True

        async def __call__(self, turn_id, brief_id, payload, written_at):
            calls.append(brief_id)
            if self.fail:
                raise RuntimeError("sql down")

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    mark = Mark()
    deps, _fetched = _deps(tmp_path, row=_row(), mark=mark, mark_failed=mark_failed)
    first, admission = _run(tmp_path, deps, thread="run-a")
    assert first["status"] == "failed" and first["last_error"].startswith("review_brief_mirror_failed")
    assert failed == [("turn-1", first["last_error"])]
    assert deps.ledger.live_count("turn-1") == 1 and admission.reasons == ["failed"]
    mark.fail = False
    second, admission2 = _run(tmp_path, deps, thread="run-b")
    assert second["status"] == "completed" and second["outcome"] == "already_live"
    assert second["created"] is False and calls == [second["brief_id"], second["brief_id"]]
    assert admission2.reasons == ["completed"]


def test_a_missing_pending_row_fails_without_a_brief(tmp_path):
    failed: list[tuple[str, str]] = []

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    deps, _fetched = _deps(tmp_path, row=None, ledger=LedgerBoom(), mark_failed=mark_failed)
    result, admission = _run(tmp_path, deps)
    assert result["status"] == "failed" and result["last_error"] == "pending_row_missing"
    assert failed == [] and admission.reasons == ["failed"]


def test_a_denylist_miss_marks_the_pending_row_failed(tmp_path):
    failed: list[tuple[str, str]] = []

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    deps, _fetched = _deps(tmp_path, row=_row(), mark_failed=mark_failed)
    deps.denylist = lambda: None
    result, admission = _run(tmp_path, deps)
    assert result["status"] == "failed" and result["last_error"].startswith("denylist_unreadable")
    assert "personal-terms" in result["last_error"]
    assert not result["last_error"].startswith("review_brief_refused")
    assert failed == [("turn-1", result["last_error"])]
    assert deps.ledger.live_count("turn-1") == 0 and admission.reasons == ["failed"]


def test_a_personal_term_is_refused_and_a_missing_list_names_its_path(tmp_path):
    import hashlib

    from app.pr_review_brief_graph import review_denylist

    word = "zzprivatenametest"
    failed: list[tuple[str, str]] = []

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    deps, _fetched = _deps(
        tmp_path,
        row=_row(fence_json={"organs": [], "impact": None, "live_checks": [word]}),
        mark_failed=mark_failed,
    )
    deps.denylist = lambda: {hashlib.sha256(word.encode()).hexdigest()}
    result, admission = _run(tmp_path, deps, thread="run-term")
    assert result["status"] == "failed" and result["last_error"].startswith("review_brief_refused")
    assert "personal term" in result["last_error"] and "denylist_unreadable" not in result["last_error"]
    assert failed == [("turn-1", result["last_error"])] and admission.reasons == ["failed"]
    assert deps.ledger.live_count("turn-1") == 0

    root = tmp_path / "missing-root"
    with pytest.raises(FileNotFoundError) as exc:
        review_denylist(str(root))
    assert str(exc.value) == str(root / "config" / "privacy" / "personal_terms.sha256")


def test_a_skip_does_not_mark_the_row_failed(tmp_path):
    failed: list[tuple[str, str]] = []

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    off, fetched = _deps(
        tmp_path, enabled=False, row=_row(), ledger=LedgerBoom(), mark_failed=mark_failed)
    result, admission = _run(tmp_path, off)
    assert result["outcome"] == "disabled" and fetched["n"] == 0 and failed == []
    assert admission.reasons == ["completed"]

    early, fetched2 = _deps(
        tmp_path, row=_row(occurred_at="2026-12-05T23:00:00+00:00"), ledger=LedgerBoom(),
        mark_failed=mark_failed)
    result2, admission2 = _run(tmp_path, early, thread="run-early")
    assert result2["outcome"] == "before_cutoff" and fetched2["n"] == 0 and failed == []
    assert admission2.reasons == ["completed"]


def _stored_lines(path):
    """One dict per ledger line. This test does not import the ledger module."""
    rows = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            skipped += 1
    return rows, skipped


def test_stored_prompt_files_skip_github_and_a_bad_ref_is_still_written(tmp_path):
    row = _row(
        prompt_files=["services/hub/app/main.py"],
        fence_json={
            "organs": ["organ:0123456789"],
            "impact": "[pr_diff services/not-here.py] The hub route changed.",
        },
    )
    deps, fetched = _deps(tmp_path, row=row)
    result, admission = _run(tmp_path, deps)
    assert fetched["n"] == 0
    assert result["outcome"] == "written" and result["created"] is True
    records, skipped = _stored_lines(deps.ledger.path)
    assert skipped == 0 and len(records) == 1
    assert records[0]["impact"] is None and records[0]["flags"]["claims_refused"]
    assert records[0]["files"] == ["services/hub/app/main.py"]
    assert admission.reasons == ["completed"]


def test_an_empty_stored_file_list_fetches_and_keeps_a_real_cite(tmp_path):
    row = _row(
        prompt_files=[],
        atlas_unavailable=True,
        fence_json={
            "organs": ["organ:0123456789"],
            "impact": "[pr_diff services/hub/app/main.py] The hub route changed.",
        },
    )
    deps, fetched = _deps(tmp_path, row=row)
    result, admission = _run(tmp_path, deps)
    assert fetched["n"] == 1
    assert result["outcome"] == "written" and result["created"] is True
    records, skipped = _stored_lines(deps.ledger.path)
    assert skipped == 0 and len(records) == 1
    assert records[0]["flags"]["claims_refused"] is False and records[0]["impact"] is not None
    assert "services/hub/app/main.py" in records[0]["files"]
    assert records[0]["flags"]["atlas_unavailable"] is False
    assert admission.reasons == ["completed"]


def test_an_empty_fetch_fails_as_prompt_files_empty_and_writes_nothing(tmp_path):
    failed: list[tuple[str, str]] = []

    async def mark_failed(turn_id, reason):
        failed.append((turn_id, reason))

    row = _row(
        prompt_files=[],
        fence_json={
            "organs": [],
            "impact": "[pr_diff services/hub/app/main.py] The hub route changed.",
        },
    )
    deps, fetched = _deps(tmp_path, row=row, mark_failed=mark_failed, files=[], ledger=LedgerBoom())
    result, admission = _run(tmp_path, deps)
    assert fetched["n"] == 1
    assert result["status"] == "failed" and result["last_error"] == "prompt_files_empty"
    assert failed == [("turn-1", "prompt_files_empty")]
    assert admission.reasons == ["failed"]


def test_an_earlier_env_cutoff_does_not_pass_the_constant():
    floor = datetime(2026, 12, 6, tzinfo=timezone.utc)
    assert review_cutoff(datetime(2026, 12, 5, tzinfo=timezone.utc)) == floor
    later = datetime(2026, 12, 7, tzinfo=timezone.utc)
    assert review_cutoff(later) == later
    assert review_cutoff(floor) == floor
    assert review_cutoff(None) == floor


def test_mark_failed_sql_updates_only_a_pending_row():
    from app.pr_review_brief_store import _FAIL

    compact = " ".join(_FAIL.split())
    assert "SET status = 'failed'" in compact
    assert "reason = %s" in compact
    assert "status = 'pending'" in compact


def test_runtime_deps_uses_the_self_dir_and_the_switch(tmp_path):
    class Settings:
        review_brief_now_root = str(tmp_path)
        review_brief_ledger_dir = str(tmp_path)
        review_brief_enabled = False
        review_brief_not_before = CUTOFF
        field_note_github_repo = "junebug-junie/Orion-Sapienform"

    deps = runtime_deps(Settings(), pool=object())
    assert deps.enabled() is False
    assert deps.not_before() == CUTOFF
    assert deps.ledger.readable() is True
    assert deps.mark_failed is not None
