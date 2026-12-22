"""session_brief: resume labels and exit briefs from rename, snapshot, and Hub."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orion.dev_universe import session_brief as brief
from orion.dev_universe.control.log import EventLog
from orion.session_threads.core import MAX_QUESTION_ROUNDS_PER_THREAD

REPO = Path(__file__).resolve().parents[3]


def _title(dirpath: Path, session_id: str, title: str) -> None:
    dest = dirpath / session_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "custom-title.json").write_text(
        json.dumps({"customTitle": title, "by": "user", "at": "2026-12-03T00:00:00Z"}),
        encoding="utf-8",
    )


def _snapshot(sessions: list[dict], bodies: list[dict]) -> dict:
    return {"schema": "test", "sessions": sessions, "bodies": bodies}


def _session(**kw) -> dict:
    base = {
        "id": "sid-1",
        "title": "build the sky",
        "last_prompt": "ship the tests",
        "workstream": "sky",
        "human_turns": 4,
        "model": "claude-opus",
        "cwd": "/work/sky",
        "prs": [7, 8],
        "issues_filed": [42],
        "specs": ["docs/superpowers/specs/x-design.md"],
        "derived_from": [{"id": "parent-1", "via": "compact"}],
        "files": ["a.py", "b.py"],
        "files_total": 2,
    }
    base.update(kw)
    return base


def _bodies() -> list[dict]:
    return [
        {"id": "pr:7", "kind": "pr", "number": 7, "title": "Sky labels", "state": "OPEN"},
        {"id": "pr:8", "kind": "pr", "number": 8, "title": "Done work", "state": "MERGED"},
        {"id": "issue:42", "kind": "issue", "number": 42, "title": "A finding", "state": "OPEN"},
        {"id": "pr:9", "kind": "pr", "number": 9, "title": "Draft notes", "state": "DRAFT"},
    ]


def test_project_dir_name_matches_claude_encoding():
    assert brief.project_dir_name("/mnt/scripts/Orion-Sapienform") == "-mnt-scripts-Orion-Sapienform"
    assert brief.project_dir_name("/mnt/scripts/Orion-Sapienform/") == "-mnt-scripts-Orion-Sapienform"


def test_load_rename_prefers_cwd_project_then_searches(tmp_path):
    _title(tmp_path / "-work-sky", "sid-1", "Sky map")
    _title(tmp_path / "-work-other", "sid-1", "Other name")
    assert brief.load_rename("sid-1", claude_projects_root=tmp_path, cwd="/work/sky") == "Sky map"
    assert brief.load_rename("sid-1", claude_projects_root=tmp_path, cwd=None) in {"Sky map", "Other name"}
    assert brief.load_rename("missing", claude_projects_root=tmp_path, cwd="/work/sky") is None
    assert brief.load_rename("sid-1", claude_projects_root=tmp_path / "nope") is None


def test_load_rename_bad_file_is_none(tmp_path):
    dest = tmp_path / "-work-sky" / "sid-1"
    dest.mkdir(parents=True)
    (dest / "custom-title.json").write_text("{", encoding="utf-8")
    assert brief.load_rename("sid-1", claude_projects_root=tmp_path, cwd="/work/sky") is None
    (dest / "custom-title.json").write_text(json.dumps({"customTitle": "  "}), encoding="utf-8")
    assert brief.load_rename("sid-1", claude_projects_root=tmp_path, cwd="/work/sky") is None
    assert brief.load_rename("../sid-1", claude_projects_root=tmp_path, cwd="/work/sky") is None


def test_load_snapshot_session_and_missing_file(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(_snapshot([_session()], _bodies())), encoding="utf-8")
    found = brief.load_snapshot_session("sid-1", snapshot_path=path)
    assert found is not None and found["title"] == "build the sky"
    assert brief.load_snapshot_session("nope", snapshot_path=path) is None
    assert brief.load_snapshot_session("sid-1", snapshot_path=tmp_path / "missing.json") is None
    path.write_text("{", encoding="utf-8")
    assert brief.load_snapshot_session("sid-1", snapshot_path=path) is None


def test_primary_label_rename_then_title_then_tmux():
    common = dict(state="ended", tmux="cc-main-6882", folder="/work/sky",
                  last_prompt="ship the tests", open_pr_count=0)
    rename_line, _ = brief.format_list_entry(rename="Sky map", title="build the sky", **common)
    assert rename_line == "ended  Sky map  (cc-main-6882 · sky)"

    title_line, _ = brief.format_list_entry(rename=None, title="build the sky", **common)
    assert title_line == "ended  build the sky  (cc-main-6882 · sky)"

    tmux_line, _ = brief.format_list_entry(rename=None, title=None, **common)
    assert tmux_line == "ended  cc-main-6882  (cc-main-6882 · sky)"


def test_list_clips_primary_and_second_line_prompt_plus_open_prs():
    long = "a" * 90
    line, second = brief.format_list_entry(
        state="ended", tmux="cc-main-6882", folder="/work/sky",
        rename=None, title=long, last_prompt=long, open_pr_count=2,
    )
    assert line == f"ended  {'a' * 79}…  (cc-main-6882 · sky)"
    assert second == "open PRs: 2"
    assert len(line.split("  ")[1]) == brief.LIST_CLIP

    _, different = brief.format_list_entry(
        state="ended", tmux="cc-main-6882", folder="/work/sky",
        rename="Sky map", title="build the sky", last_prompt="ship the tests", open_pr_count=1,
    )
    assert different == "ship the tests  open PRs: 1"

    _, same = brief.format_list_entry(
        state="waiting", tmux="cc-main-6882", folder="/work/sky",
        rename=None, title="build the sky", last_prompt="  build   the sky  ", open_pr_count=0,
    )
    assert same is None

    # Line-1 label is the rename: still show the shared first/last prompt on line 2.
    _, renamed_same_prompts = brief.format_list_entry(
        state="ended", tmux="cc-main-6882", folder="/work/sky",
        rename="Sky map", title="build the sky", last_prompt="build the sky", open_pr_count=0,
    )
    assert renamed_same_prompts == "build the sky"

    # Last prompt equals the rename: do not repeat it on line 2.
    _, renamed_equals_last = brief.format_list_entry(
        state="ended", tmux="cc-main-6882", folder="/work/sky",
        rename="ship the tests", title="build the sky", last_prompt="ship the tests", open_pr_count=0,
    )
    assert renamed_equals_last is None


def test_open_pr_numbers_are_open_state_only():
    session = _session(prs=[7, 8, 9, 11])
    nums = brief.open_pr_numbers(session, _bodies())
    assert nums == [7, 9]
    lowered = [{**body, "state": body["state"].lower()} for body in _bodies()]
    assert brief.open_pr_numbers(session, lowered) == [7, 9]
    assert brief.open_pr_numbers(None, _bodies()) == []


def test_brief_sections_handoffs_specs_prs_issues_files():
    text = brief.format_brief(
        session=_session(),
        bodies=_bodies(),
        rename="Sky map",
        ended={"ended_at": "2026-12-03T01:00:00Z", "status": "0", "cwd": "/work/sky"},
        hub_get=_hub_quiet,
    )
    assert "rename: Sky map" in text
    assert "first prompt: build the sky" in text
    assert "last prompt: ship the tests" in text
    assert "workstream: sky" in text
    assert "human turns: 4" in text
    assert "model: claude-opus" in text
    assert "cwd: /work/sky" in text
    assert "ended_at: 2026-12-03T01:00:00Z" in text
    assert "status: 0" in text
    assert "Handoffs\n- parent-1 via compact" in text
    assert "Specs\n- docs/superpowers/specs/x-design.md" in text
    assert "Pull requests\n- PR #7  Sky labels  OPEN\n  Orion reviews: no thread" in text
    assert "- PR #8  Done work  MERGED" in text
    assert "Orion reviews" not in text.split("- PR #8")[1]
    assert "Issues\n- issue #42  A finding" in text
    assert "Files\n- a.py\n- b.py" in text


def test_brief_clips_prompt_and_caps_files():
    files = [f"f{i}.py" for i in range(15)]
    session = _session(title="b" * 250, last_prompt="c" * 10, files=files, files_total=40, prs=[], issues_filed=[],
                       specs=[], derived_from=[])
    text = brief.format_brief(session=session, bodies=[], rename=None, ended=None, hub_get=_hub_quiet)
    assert ("b" * 199) + "…" in text
    assert "b" * 200 not in text
    for i in range(12):
        assert f"- f{i}.py" in text
    assert "- f12.py" not in text
    assert "(28 more)" in text
    assert "Handoffs" not in text
    assert "Pull requests" not in text


def _hub_quiet(path: str, timeout: float) -> dict:
    if path.startswith("/api/session-threads?"):
        return {"threads": []}
    return {"turns": []}


def test_orion_rounds_uses_core_rule_not_a_raw_orion_count():
    calls: list[str] = []

    def hub_get(path: str, timeout: float) -> dict:
        calls.append(path)
        if path.startswith("/api/session-threads?"):
            return {"threads": [{"thread_id": "t9"}, {"thread_id": "other"}]}
        return {"turns": [
            {"speaker": "orion", "meta": {}},
            {"speaker": "orion", "meta": {"no_questions": True}},
            {"speaker": "session", "meta": {}},
        ]}

    assert brief.orion_rounds_for_pr(7, hub_get=hub_get, timeout=1.0) == f"1/{MAX_QUESTION_ROUNDS_PER_THREAD}"
    assert calls == ["/api/session-threads?pr=7", "/api/session-threads/t9"]


def test_rounds_append_hub_thread_status_when_present():
    def hub_get(path: str, timeout: float) -> dict:
        if path.startswith("/api/session-threads?"):
            return {"threads": [{"thread_id": "t9", "status": "reading"}]}
        return {"turns": [{"speaker": "orion", "meta": {"no_questions": True}}], "status": "asked"}

    assert brief.orion_rounds_for_pr(7, hub_get=hub_get, timeout=1.0) == "0/3 asked"

    def listed_only(path: str, timeout: float) -> dict:
        if path.startswith("/api/session-threads?"):
            return {"threads": [{"thread_id": "t2", "status": "reading"}]}
        return {"turns": [{"speaker": "orion", "meta": {}}]}

    assert brief.orion_rounds_for_pr(2, hub_get=listed_only, timeout=1.0) == "1/3 reading"


def test_post_merge_findings_are_labeled_post_merge():
    """An empty thread id is skipped. post_merge_findings is its own label, not N/3."""

    def hub_get(path: str, timeout: float) -> dict:
        if path.startswith("/api/session-threads?"):
            return {"threads": [{"thread_id": ""}, {"thread_id": "backfill", "status": "closed"}]}
        return {"turns": [{"speaker": "session", "meta": {"post_merge_findings": True}}], "status": "closed"}

    assert brief.orion_rounds_for_pr(4, hub_get=hub_get, timeout=1.0) == "post-merge"


def test_hub_down_is_unavailable_and_empty_thread_is_no_thread():
    def down(path: str, timeout: float) -> dict:
        raise TimeoutError("hub down")

    assert brief.orion_rounds_for_pr(7, hub_get=down, timeout=0.2) == "unavailable"
    assert brief.orion_rounds_for_pr(7, hub_get=_hub_quiet, timeout=0.2) == "no thread"

    def bad(path: str, timeout: float) -> dict:
        return {"nope": True}

    assert brief.orion_rounds_for_pr(7, hub_get=bad, timeout=0.2) == "unavailable"


def test_second_hub_call_stops_when_the_budget_is_spent():
    calls: list[tuple[str, float]] = []
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    def hub_get(path: str, timeout: float) -> dict:
        calls.append((path, timeout))
        clock["t"] += timeout
        return {"threads": [{"thread_id": "t1"}]}

    assert brief.orion_rounds_for_pr(3, hub_get=hub_get, timeout=2.0, now=now) == "unavailable"
    assert len(calls) == 1
    assert calls[0][0] == "/api/session-threads?pr=3"


def test_brief_open_prs_only_capped_and_one_failure_does_not_blank_the_rest():
    calls: list[str] = []

    def hub_get(path: str, timeout: float) -> dict:
        calls.append(path)
        if "pr=7" in path:
            raise OSError("down")
        if path.startswith("/api/session-threads?"):
            number = path.rsplit("=", 1)[-1]
            return {"threads": [{"thread_id": f"t{number}"}]}
        return {"turns": [
            {"speaker": "orion", "meta": {}},
            {"speaker": "orion", "meta": {}},
        ]}

    prs = [7, 8, 9, 10, 11, 12, 13]
    bodies = [{"kind": "pr", "number": n, "title": f"T{n}", "state": "OPEN"} for n in prs if n != 8]
    bodies.append({"kind": "pr", "number": 8, "title": "Done", "state": "MERGED"})
    session = _session(prs=prs, issues_filed=[], specs=[], derived_from=[], files=[])
    text = brief.format_brief(session=session, bodies=bodies, rename=None, ended=None, hub_get=hub_get)
    assert "PR #7  T7  OPEN\n  Orion reviews: unavailable" in text
    assert "PR #8  Done  MERGED" in text
    assert "Orion reviews: 2/3" in text
    assert "pr=8" not in "".join(calls)
    assert "pr=13" not in "".join(calls)
    looked = [c for c in calls if c.startswith("/api/session-threads?pr=")]
    assert looked == [f"/api/session-threads?pr={n}" for n in (7, 9, 10, 11, 12)]
    assert "PR #13  T13  OPEN\n  Orion reviews: skipped" in text


def test_brief_stops_hub_lookups_when_the_shared_budget_is_spent():
    calls = {"n": 0}

    def now() -> float:
        return 0.0 if calls["n"] == 0 else 10.0

    def hub_get(path: str, timeout: float) -> dict:
        calls["n"] += 1
        assert timeout <= brief.HUB_BUDGET_S
        return {"threads": []}

    bodies = [
        {"kind": "pr", "number": 1, "title": "A", "state": "open"},
        {"kind": "pr", "number": 2, "title": "B", "state": "OPEN"},
    ]
    session = _session(prs=[1, 2], issues_filed=[], specs=[], derived_from=[], files=[])
    text = brief.format_brief(
        session=session, bodies=bodies, rename=None, ended=None, hub_get=hub_get, now=now,
    )
    assert "Orion reviews: no thread" in text
    assert "Orion reviews: unavailable" in text
    assert calls["n"] == 1


def test_prs_past_the_cap_are_skipped_and_a_spent_budget_is_unavailable():
    calls = {"n": 0}
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    def hub_get(path: str, timeout: float) -> dict:
        calls["n"] += 1
        clock["t"] = 10.0
        raise OSError("down")

    prs = [1, 2, 3, 4, 5, 6]
    bodies = [{"kind": "pr", "number": n, "title": f"T{n}", "state": "OPEN"} for n in prs]
    bodies[-1]["state"] = "DRAFT"
    session = _session(prs=prs, issues_filed=[], specs=[], derived_from=[], files=[])
    text = brief.format_brief(session=session, bodies=bodies, rename=None, ended=None, hub_get=hub_get, now=now)
    for n in range(1, 6):
        assert f"PR #{n}  T{n}  OPEN\n  Orion reviews: unavailable" in text
    assert "PR #6  T6  DRAFT\n  Orion reviews: skipped" in text
    assert calls["n"] == 1


def test_draft_pr_with_no_thread_gets_a_review_line():
    bodies = [{"kind": "pr", "number": 9, "title": "Draft notes", "state": "DRAFT"}]
    session = _session(prs=[9], issues_filed=[], specs=[], derived_from=[], files=[])
    text = brief.format_brief(session=session, bodies=bodies, rename=None, ended=None, hub_get=_hub_quiet)
    assert "PR #9  Draft notes  DRAFT\n  Orion reviews: no thread" in text


def test_format_brief_missing_session_keeps_rename_and_ended():
    text = brief.format_brief(
        session=None,
        bodies=None,
        rename="Sky map",
        ended={"status": "0", "ended_at": "2026-12-03T01:00:00Z"},
        hub_get=_hub_quiet,
        session_missing=True,
        snapshot_note="missing",
    )
    assert text.startswith("session: missing\nsnapshot: missing\n")
    assert "rename: Sky map" in text
    assert "status: 0" in text
    assert "Pull requests" not in text
    assert "first prompt" not in text


def test_format_brief_names_snapshot_built_at_and_a_missing_row():
    text = brief.format_brief(
        session=None,
        bodies=[],
        rename=None,
        ended={"status": "0"},
        hub_get=_hub_quiet,
        snapshot_note="no-row",
        snapshot_built_at="2026-12-03T05:00:00+00:00",
    )
    assert "snapshot: 2026-12-03T05:00:00+00:00" in text
    assert "snapshot: no row for this session" in text
    assert "session: missing" not in text


def test_cli_list_label_missing_snapshot_prints_tmux(capsys, tmp_path):
    rc = brief.main([
        "list-label", "--session", "sid-1", "--tmux", "cc-main-6882", "--cwd", "/work/sky",
        "--state", "ended", "--snapshot", str(tmp_path / "missing.json"),
        "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.strip() == "ended  cc-main-6882  (cc-main-6882 · sky)"


def test_cli_list_label_uses_rename_and_indents_second_line(capsys, tmp_path):
    _title(tmp_path / "-work-sky", "sid-1", "Sky map")
    snap = tmp_path / "snapshot.json"
    snap.write_text(json.dumps(_snapshot([_session()], _bodies())), encoding="utf-8")
    rc = brief.main([
        "list-label", "--session", "sid-1", "--tmux", "cc-main-6882", "--cwd", "/work/sky",
        "--state", "ended", "--snapshot", str(snap), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    assert capsys.readouterr().out == (
        "ended  Sky map  (cc-main-6882 · sky)\n"
        "  ship the tests  open PRs: 1\n"
    )


def test_cli_write_brief_without_session_id_still_writes(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-x.txt").write_text("ended_at=2026-12-03T00:00:00Z\nstatus=0\n", encoding="utf-8")
    rc = brief.main([
        "write-brief", "--tmux", "cc-x", "--ended-dir", str(ended),
        "--snapshot", str(tmp_path / "missing.json"), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    text = (ended / "cc-x.brief.txt").read_text(encoding="utf-8")
    assert "session: missing" in text
    assert "snapshot: missing" in text
    assert "status: 0" in text
    rc = brief.main([
        "write-brief", "--tmux", "cc-absent", "--ended-dir", str(ended),
        "--snapshot", str(tmp_path / "missing.json"), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    assert not (ended / "cc-absent.brief.txt").exists()
    rc = brief.main([
        "write-brief", "--tmux", "../cc-x", "--ended-dir", str(ended),
        "--snapshot", str(tmp_path / "missing.json"), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    assert not (tmp_path / "cc-x.brief.txt").exists()


def test_cli_write_brief_records_snapshot_built_at_or_no_row(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-x.txt").write_text("session=sid-1\nstatus=0\ncwd=/work/sky\n", encoding="utf-8")
    snap = tmp_path / "snapshot.json"
    snap.write_text(json.dumps({
        "schema": "test",
        "built_at": "2026-12-03T05:00:00+00:00",
        "sessions": [],
        "bodies": [],
    }), encoding="utf-8")
    rc = brief.main([
        "write-brief", "--tmux", "cc-x", "--ended-dir", str(ended),
        "--snapshot", str(snap), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    text = (ended / "cc-x.brief.txt").read_text(encoding="utf-8")
    assert "snapshot: 2026-12-03T05:00:00+00:00" in text
    assert "snapshot: no row for this session" in text
    assert "session: missing" not in text
    snap.write_text(json.dumps(_snapshot([_session()], _bodies()) | {
        "built_at": "2026-12-03T05:00:00+00:00",
    }), encoding="utf-8")
    rc = brief.main([
        "write-brief", "--tmux", "cc-x", "--ended-dir", str(ended),
        "--snapshot", str(snap), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    text = (ended / "cc-x.brief.txt").read_text(encoding="utf-8")
    assert "snapshot: 2026-12-03T05:00:00+00:00" in text
    assert "no row for this session" not in text
    assert "first prompt: build the sky" in text


def test_cli_write_brief_does_not_call_hub_for_closed_prs(tmp_path, monkeypatch):
    def boom(path: str, timeout: float) -> dict:
        raise AssertionError(f"hub called {path}")

    monkeypatch.setattr(brief, "default_hub_get", boom)
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-x.txt").write_text(
        "ended_at=2026-12-03T01:00:00Z\nstatus=0\nsession=sid-1\ncwd=/work/sky\n",
        encoding="utf-8",
    )
    _title(tmp_path / "-work-sky", "sid-1", "Sky map")
    session = _session(prs=[8])
    bodies = [b for b in _bodies() if b["number"] != 7]
    (tmp_path / "snapshot.json").write_text(json.dumps(_snapshot([session], bodies)), encoding="utf-8")
    rc = brief.main([
        "write-brief", "--tmux", "cc-x", "--ended-dir", str(ended),
        "--snapshot", str(tmp_path / "snapshot.json"), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    text = (ended / "cc-x.brief.txt").read_text(encoding="utf-8")
    assert "rename: Sky map" in text
    assert "Handoffs" in text
    assert "PR #8  Done work  MERGED" in text
    assert "unavailable" not in text


def test_cli_write_brief_open_pr_uses_injected_hub(tmp_path, monkeypatch):
    def hub_get(path: str, timeout: float) -> dict:
        if path.startswith("/api/session-threads?"):
            return {"threads": [{"thread_id": "t7"}]}
        return {"turns": [{"speaker": "orion", "meta": {}}, {"speaker": "orion", "meta": {"closing_note": True}}]}

    monkeypatch.setattr(brief, "default_hub_get", hub_get)
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-x.txt").write_text("session=sid-1\ncwd=/work/sky\nstatus=0\n", encoding="utf-8")
    (tmp_path / "snapshot.json").write_text(
        json.dumps(_snapshot([_session(prs=[7])], _bodies())),
        encoding="utf-8",
    )
    rc = brief.main([
        "write-brief", "--tmux", "cc-x", "--ended-dir", str(ended),
        "--snapshot", str(tmp_path / "snapshot.json"), "--projects-root", str(tmp_path),
    ])
    assert rc == 0
    text = (ended / "cc-x.brief.txt").read_text(encoding="utf-8")
    assert "Orion reviews: 1/3" in text


def test_module_entrypoint_list_label_does_not_crash(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "orion.dev_universe.session_brief", "list-label",
         "--session", "nope", "--tmux", "cc-main-1", "--state", "waiting",
         "--cwd", "/work/sky", "--snapshot", str(tmp_path / "no.json"),
         "--projects-root", str(tmp_path)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=30, check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "waiting  cc-main-1  (cc-main-1 · sky)"


def test_caps_match_the_plan():
    assert brief.LIST_CLIP == 80
    assert brief.BRIEF_CLIP == 200
    assert brief.MAX_BRIEF_FILES == 12
    assert brief.MAX_HUB_PRS == 5
    assert brief.HUB_BUDGET_S == pytest.approx(2.0)


def _handoff(log, src: str, spawn: str, tmux: str | None, dst: str | None, folder: str = "/work/sky") -> None:
    if tmux:
        log.append("spawned", actor=f"session:{src}", authority_class="coordinate", spawn_id=spawn,
                   tmux=tmux, folder=folder)
    log.append("handoff", actor=f"session:{src}", authority_class="coordinate", spawn_id=spawn, from_session=src)
    if dst:
        log.append("session_bound", actor="hook", authority_class="observe", spawn_id=spawn, session_id=dst)


def _next(tmp_path, sid="a", running=()):
    return brief.next_session_lines(sid, state=tmp_path, ended_dir=tmp_path / "ended", alive=lambda n: n in running)


def test_next_session_names_the_running_successor(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b")
    assert _next(tmp_path, running={"cc-b"}) == ["next session: cc-b (running)", "  tmux -L cc-b attach"]


def test_next_session_follows_later_handoffs_to_the_newest(tmp_path):
    log = EventLog(tmp_path)
    _handoff(log, "a", "sp-1", "cc-b", "b")
    _handoff(log, "b", "sp-2", "cc-c", "c")
    assert _next(tmp_path, running={"cc-b", "cc-c"}) == [
        "next session: cc-c (running, 2 handoffs on)", "  tmux -L cc-c attach"]


def test_next_session_uses_the_last_handoff_of_a_resumed_session_and_survives_a_loop(tmp_path):
    log = EventLog(tmp_path)
    _handoff(log, "a", "sp-1", "cc-old", "old")
    _handoff(log, "a", "sp-2", "cc-b", "b")
    assert _next(tmp_path, running={"cc-old", "cc-b"})[0] == "next session: cc-b (running)"
    _handoff(log, "b", "sp-3", "cc-a", "a")
    assert _next(tmp_path, running={"cc-a"})[0].startswith("next session: cc-a (running")


def test_next_session_that_has_ended_says_how_to_reopen_it(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b", folder="/work/my sky")
    assert _next(tmp_path) == ["next session: cc-b (closed; this resumes it)",
                               "  cd '/work/my sky' && claude --resume b"]
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-b.showing").touch()
    assert _next(tmp_path, running={"cc-b"}) == [
        "next session: cc-b (ended; open it and press r to resume)", "  tmux -L cc-b attach"]


def test_next_session_says_nothing_without_a_handoff_and_says_so_when_it_cannot_know(tmp_path):
    assert _next(tmp_path) == ["next session: unknown (no handoff log)"]
    _handoff(EventLog(tmp_path), "z", "sp-1", None, None)
    assert _next(tmp_path) == []
    assert _next(tmp_path, sid="z") == ["next session: name not logged (closed; its session id was not logged)"]


def test_brief_starts_with_the_next_session(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b")
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-a.txt").write_text("session=a\ncwd=/work/sky\nstatus=0\n", encoding="utf-8")
    dest = brief.write_brief_file(tmux="cc-a", ended_dir=ended, snapshot_path=tmp_path / "no.json",
                                  projects_root=tmp_path, state=tmp_path, alive=lambda n: True)
    assert dest.read_text().startswith("next session: cc-b (running)\n  tmux -L cc-b attach\n\n")


def _held(tmp_path, name: str, sid: str, suffix: str, age: float = 0.0) -> None:
    ended = tmp_path / "ended"
    ended.mkdir(exist_ok=True)
    path = ended / f"{name}{suffix}"
    path.write_text(f"session={sid}\ncwd=/work/sky\n", encoding="utf-8")
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def test_next_session_resumed_under_a_new_name_gives_that_name(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b")
    _held(tmp_path, "cc-b", "b", ".txt", age=50)
    _held(tmp_path, "cc-b2", "b", ".txt", age=20)
    _held(tmp_path, "cc-b3", "b", ".live")
    _held(tmp_path, "cc-other", "x", ".live")
    assert _next(tmp_path, running={"cc-b3", "cc-other"}) == [
        "next session: cc-b3 (running)", "  tmux -L cc-b3 attach"]
    # The first name still shows its brief, and the session already runs elsewhere.
    (tmp_path / "ended" / "cc-b.showing").touch()
    assert _next(tmp_path, running={"cc-b", "cc-b3"})[0] == "next session: cc-b3 (running)"
    assert _next(tmp_path)[1].endswith("claude --resume b")


def test_next_session_stopped_is_not_named_until_a_new_handoff(tmp_path):
    log = EventLog(tmp_path)
    _handoff(log, "a", "sp-1", "cc-b", "b")
    log.append("successor_stopped", actor="juniper", authority_class="execute", session_id="a", from_session="a",
               stopped=[{"tmux": "cc-b"}])
    assert _next(tmp_path) == []
    _handoff(log, "a", "sp-2", "cc-c", "c")
    assert _next(tmp_path, running={"cc-c"})[0] == "next session: cc-c (running)"


def test_next_session_that_does_not_answer_is_not_called_closed(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b")
    got = brief.next_session_lines("a", state=tmp_path, ended_dir=tmp_path / "ended", alive=lambda n: None)
    assert got == ["next session: cc-b (tmux did not answer; it may still be running)", "  tmux -L cc-b attach"]


def test_tmux_alive_tells_a_slow_server_from_a_gone_one(tmp_path, monkeypatch):
    stub = tmp_path / "tmux"
    stub.write_text("#!/bin/sh\nexec sleep 5\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setattr(brief, "TMUX_CHECK_TIMEOUT_S", 0.2)
    assert brief.tmux_alive("cc-b") is None
    stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    assert brief.tmux_alive("cc-b") is False


def test_tmux_checks_stop_inside_the_hooks_time_limit(tmp_path):
    _handoff(EventLog(tmp_path), "a", "sp-1", "cc-b", "b")
    for i in range(6):
        _held(tmp_path, f"cc-b{i}", "b", ".txt", age=i)
    clock, asked = [0.0], []

    def slow(name):
        asked.append(name)
        clock[0] += brief.TMUX_CHECK_TIMEOUT_S

    brief.next_session_lines("a", state=tmp_path, ended_dir=tmp_path / "ended", alive=slow, now=lambda: clock[0])
    assert asked == ["cc-b"]
    assert brief.TMUX_BUDGET_S + brief.TMUX_CHECK_TIMEOUT_S < 3  # "timeout 3" in claude_tmux_hook.sh
