"""Snapshot builder: one fixture transcript per fact the universe draws."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from orion.dev_universe import snapshot as snap

WT = "/mnt/scripts/Orion-Sapienform"


def _line(**kw):
    return json.dumps(kw)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n{not json\n")
    return path


def _session_rows(sid: str, *, prompt: str, worktree: str, edit_file: str, issue: int | None = None,
                  pr: int | None = None, derived: str | None = None) -> list[dict]:
    base = {"sessionId": sid, "cwd": WT, "gitBranch": "main", "entrypoint": "cli"}
    rows = [
        {**base, "type": "user", "timestamp": "2026-12-01T10:00:00Z", "promptSource": "typed",
         "message": {"role": "user", "content": prompt}},
        {**base, "type": "user", "timestamp": "2026-12-01T10:00:01Z", "promptSource": "system",
         "message": {"role": "user", "content": "<task-notification>not typed</task-notification>"}},
        {**base, "type": "assistant", "timestamp": "2026-12-01T10:01:00Z",
         "message": {"model": "claude-opus-5-5", "content": [
             {"type": "text", "text": "ok"},
             {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": f"{WT}-{worktree}/{edit_file}"}},
             {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": f"cd {WT}-{worktree} && gh issue create --title x"}},
         ]}},
        {**base, "type": "user", "timestamp": "2026-12-01T10:01:30Z",
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": "t2", "content":
              f"https://github.com/junebug-junie/Orion-Sapienform/issues/{issue}" if issue else "no url"},
             {"type": "tool_result", "tool_use_id": "t9", "content":
              "https://github.com/junebug-junie/Orion-Sapienform/issues/999"},
         ]}},
        {"type": "file-history-delta", "trackingPath": f"../Orion-Sapienform-{worktree}/docs/superpowers/specs/x-design.md",
         "timestamp": "2026-12-01T10:02:00Z"},
        {"type": "cost-state", "sessionId": sid, "totalCostUSD": "1.23456"},
        {"type": "api-request-blob", "sessionId": sid, "message": "huge"},
        {**base, "type": "user", "timestamp": "2026-12-01T10:03:00Z", "origin": {"kind": "peer"},
         "message": {"role": "user", "content": '<cross-session-message from="uds:/x" from-name="orion-sapienform-7">hi'}},
    ]
    if pr:
        rows.append({"type": "pr-link", "sessionId": sid, "prNumber": str(pr), "timestamp": "2026-12-01T10:04:00Z",
                     "prRepository": "junebug-junie/Orion-Sapienform"})
        # A test fixture PR from another repository must not become a body.
        rows.append({"type": "pr-link", "sessionId": sid, "prNumber": "5", "prRepository": "o/r"})
    if derived:
        rows.append({"type": "derived-from", "sessionId": sid, "sessions": [{"id": derived, "via": "compact"}]})
    return rows


def test_worktree_of_names_sibling_nested_and_primary():
    assert snap.worktree_of(f"{WT}-foo-bar/a/b.py") == ("foo-bar", "a/b.py")
    assert snap.worktree_of(f"{WT}/.claude/worktrees/agent-12/x.py") == ("agent-12", "x.py")
    assert snap.worktree_of(f"{WT}/services/hub.py") == ("main", "services/hub.py")
    assert snap.worktree_of("/etc/passwd") is None


def test_parse_session_reads_every_fact_and_skips_bad_lines(tmp_path):
    f = _write(tmp_path / "s1.jsonl", _session_rows("s1", prompt="build the sky", worktree="sky", edit_file="a.py", issue=42, pr=7))
    rec = snap.parse_session_file(f)
    assert rec.id == "s1"
    assert rec.title == "build the sky" and rec.human_turns == 1  # the system-injected turn is not a prompt
    assert rec.workstream == "sky"  # session ran in main but worked in the sky worktree
    assert set(rec.files) == {"a.py", "docs/superpowers/specs/x-design.md"}
    assert rec.specs == ["docs/superpowers/specs/x-design.md"]
    assert rec.issues_filed == [42]  # 999 came back from a call that did not create an issue
    assert rec.prs == [7]
    assert rec.cost_usd == 1.2346
    assert rec.peers_in == {"orion-sapienform-7": 1}
    assert rec.bad_lines == 1
    assert rec.model == "claude-opus-5-5"


def test_pick_workstream_prefers_real_worktree_and_breaks_ties_by_name():
    assert snap.pick_workstream({"main": 50, "b": 3, "a": 3}, WT) == "a"
    assert snap.pick_workstream({"main": 50}, f"{WT}-solo") == "solo"
    assert snap.pick_workstream({}, None) == "main"


def _records(tmp_path):
    a = snap.parse_session_file(_write(tmp_path / "a.jsonl", _session_rows("a", prompt="sky work", worktree="sky", edit_file="shared.py", issue=1, pr=7)))
    b = snap.parse_session_file(_write(tmp_path / "b.jsonl", _session_rows("b", prompt="ground work", worktree="ground", edit_file="shared.py", pr=7)))
    c = snap.parse_session_file(_write(tmp_path / "c.jsonl", _session_rows("c", prompt="sky again", worktree="sky", edit_file="other.py", derived="a")))
    return [a, b, c]


def test_lineage_joins_compacted_sessions_into_one_galaxy(tmp_path):
    galaxies = snap.lineage_galaxies(_records(tmp_path))
    by = {tuple(sorted(g["sessions"])): g for g in galaxies}
    assert set(by) == {("a", "c"), ("b",)}
    assert by[("a", "c")]["label"] == "sky"


def test_build_snapshot_bodies_overlaps_and_honest_github_gap(tmp_path):
    recs = _records(tmp_path)
    gh = {"status": "unavailable", "error": "gh: not logged in", "prs": {}, "issues": {}}
    out = snap.build_snapshot(recs, gh, stats={"files": 3}, window_days=14, branch_of=lambda n: None,
                              now=datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert out["schema"] == snap.SCHEMA
    bodies = {b["id"]: b for b in out["bodies"]}
    assert sorted(bodies["pr:7"]["sessions"]) == ["a", "b"]  # one PR, two galaxies: drawn as shared
    assert bodies["pr:7"]["title"] is None  # no invented title when GitHub could not be read
    assert bodies["issue:1"]["url"].endswith("/issues/1")
    assert "worktree:sky" in bodies and "worktree:main" not in bodies
    assert out["prime"]["open_issues"] is None and out["sources"]["github"]["error"]
    pairs = {(o["a"], o["b"]) for o in out["overlaps"]}
    assert ("a", "b") in pairs  # same file, different galaxies
    assert all(o["a"] != "c" or o["b"] != "a" for o in out["overlaps"])


def test_run_uses_cache_and_writes_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform"
    root.mkdir(parents=True)
    _write(root / "a.jsonl", _session_rows("a", prompt="sky", worktree="sky", edit_file="x.py"))
    monkeypatch.setattr(snap, "worktree_branch", lambda name: None)
    state = tmp_path / "state"
    first = snap.run(root=tmp_path / "projects", state_dir=state, github=False)
    second = snap.run(root=tmp_path / "projects", state_dir=state, github=False)
    assert first["sources"]["transcripts"]["parsed"] == 1
    assert second["sources"]["transcripts"]["from_cache"] == 1
    assert second["sources"]["github"]["status"] == "skipped"
    assert json.loads((state / "snapshot.json").read_text())["sessions"][0]["id"] == "a"
