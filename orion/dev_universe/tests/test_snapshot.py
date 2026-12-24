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
    assert snap.worktree_of(f"{WT}-foo-bar/a/b.py") == ("foo-bar", "a/b.py", f"{WT}-foo-bar")
    # Nested worktrees keep their real root, never a sibling path that does not exist.
    assert snap.worktree_of(f"{WT}/.claude/worktrees/agent-12/x.py") == ("agent-12", "x.py", f"{WT}/.claude/worktrees/agent-12")
    assert snap.worktree_of(f"{WT}/.worktrees/w1/y.py") == ("w1", "y.py", f"{WT}/.worktrees/w1")
    assert snap.worktree_of(f"{WT}/services/hub.py") == ("main", "services/hub.py", WT)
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
    assert rec.cost_estimate_usd == 1.2346
    assert rec.peers_in == {"orion-sapienform-7": 1}
    assert rec.bad_lines == 1
    assert rec.model == "claude-opus-5-5"


def test_pick_workstream_edits_decide_then_mentions_then_cwd():
    # Edits beat any number of mentions.
    assert snap.pick_workstream({"main": 174, "x": 2}, WT, edits={"x": 1}) == "x"
    # Without edits, a glance at a worktree does not pull a main-checkout session off main.
    assert snap.pick_workstream({"main": 174, "memory": 56}, WT) == "main"
    assert snap.pick_workstream({"main": 8, "b": 3, "a": 3}, WT) == "a"  # tie breaks by name
    assert snap.pick_workstream({"main": 9, "a": 3}, WT) == "main"  # exactly MAIN_DOMINANCE times: main
    assert snap.pick_workstream({}, f"{WT}-solo") == "solo"
    assert snap.pick_workstream({}, None) == "main"


def test_issue_filed_by_a_background_repl_script_is_found(tmp_path):
    """A REPL script run in the background answers "(dispatched #N)"; the issue URL arrives
    later inside a Poll result. Live miss before the fix: 12 creates read as 0 issues."""
    base = {"sessionId": "r", "cwd": WT}
    rows = [
        {**base, "type": "user", "timestamp": "2026-12-01T10:00:00Z", "promptSource": "typed",
         "message": {"role": "user", "content": "file it"}},
        {**base, "type": "assistant", "timestamp": "2026-12-01T10:01:00Z", "message": {"content": [
            {"type": "tool_use", "id": "r1", "name": "REPL", "input": {"code": "await $`gh issue create --title a`"}},
            {"type": "tool_use", "id": "w1", "name": "Write", "input": {"file_path": f"{WT}-x/doc.md", "content": "run gh issue create"}},
        ]}},
        {**base, "type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "r1", "content": [{"type": "text", "text": "(dispatched #56)"}]},
            {"type": "tool_result", "tool_use_id": "w1", "content": "https://github.com/junebug-junie/Orion-Sapienform/issues/1"},
        ]}},
        {**base, "type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "p1", "content":
             '<event nonce="n" kind="repl-eval" at="x" eval="55">https://github.com/junebug-junie/Orion-Sapienform/issues/2</event>'
             '<event nonce="n" kind="repl-eval" at="x" eval="56" ms="9">iss: https://github.com/junebug-junie/Orion-Sapienform/issues/4073</event>'},
        ]}},
    ]
    rec = snap.parse_session_file(_write(tmp_path / "r.jsonl", rows))
    assert rec.issues_filed == [4073]  # not 1 (a Write that mentions the command), not 2 (another script)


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
    assert by[("a", "c")]["id"] == "galaxy:a"


def test_galaxy_id_survives_its_oldest_session_ageing_out(tmp_path):
    """After a refresh drops session a from the window, c still names a as its ancestor,
    so the galaxy keeps its id (and its place on the map, and any docked reference)."""
    recs = [r for r in _records(tmp_path) if r.id != "a"]
    by = {tuple(sorted(g["sessions"])): g for g in snap.lineage_galaxies(recs)}
    assert by[("c",)]["id"] == "galaxy:a"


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
    assert out["repo"]["open_issues"] is None and out["sources"]["github"]["error"]
    # Repo counts are not Prime's: Prime carries only its status while it does not run.
    assert set(out["prime"]) == {"id", "status", "note"} and out["prime"]["status"] == "not_running"
    pairs = {frozenset((o["a"], o["b"])) for o in out["overlaps"]}
    assert frozenset(("a", "b")) in pairs  # same file, different galaxies
    assert frozenset(("a", "c")) not in pairs  # one lineage is one worker, never an overlap
    assert bodies["worktree:sky"]["path"] == f"{WT}-sky"


def test_same_worktree_different_galaxies_is_an_overlap(tmp_path):
    """The main collision the map exists to show: two unrelated sessions in one worktree
    editing the same file."""
    a = snap.parse_session_file(_write(tmp_path / "a.jsonl", _session_rows("a", prompt="one", worktree="sky", edit_file="s.py")))
    b = snap.parse_session_file(_write(tmp_path / "b.jsonl", _session_rows("b", prompt="two", worktree="sky", edit_file="s.py")))
    gh = {"status": "skipped", "error": None, "prs": {}, "issues": {}}
    out = snap.build_snapshot([a, b], gh, stats={}, window_days=14, branch_of=lambda r: None)
    assert [frozenset((o["a"], o["b"])) for o in out["overlaps"]] == [frozenset(("a", "b"))]


def test_session_output_caps_files_but_overlap_sees_them_all(tmp_path):
    recs = _records(tmp_path)
    recs[0].files = [f"f{i}.py" for i in range(100)] + ["late.py"]
    recs[1].files = ["late.py"]
    gh = {"status": "skipped", "error": None, "prs": {}, "issues": {}}
    out = snap.build_snapshot(recs, gh, stats={}, window_days=14, branch_of=lambda r: None)
    s0 = next(s for s in out["sessions"] if s["id"] == recs[0].id)
    assert len(s0["files"]) == snap.MAX_FILES_PER_SESSION and s0["files_total"] == 101
    assert any("late.py" in o["shared_files"] for o in out["overlaps"])


def test_snapshot_carries_its_own_overlap_baseline():
    """The page prints the chance baseline for the snapshot it shows, not a sentence
    remembered from an earlier day (Orion r2 on #4192, question 5). Three pairs of small
    sessions each share two files; thirty more sessions share nothing. Three two-file
    overlaps among 36 two-file sessions is far above chance. Session p0a also has files
    past the output cap, and the baseline still sees all of them."""
    S = snap.SessionRecord
    recs = []
    for i in range(3):
        extra = [f"late{k}.py" for k in range(70)] if i == 0 else []
        recs += [S(id=f"p{i}a", transcript_path="", files=[f"pair{i}_x.py", f"pair{i}_y.py"] + extra),
                 S(id=f"p{i}b", transcript_path="", files=[f"pair{i}_x.py", f"pair{i}_y.py"])]
    recs += [S(id=f"s{i}", transcript_path="", files=[f"own{i}_{k}.py" for k in range(2)]) for i in range(30)]
    recs[-1].files.append("late69.py")  # shared with p0a past the 60-file output cap
    galaxy_of = {r.id: f"galaxy:{r.id}" for r in recs}
    b = snap.overlap_baseline(recs, galaxy_of, trials=100)
    assert b["status"] == "ok" and b["trials"] == 100
    assert b["shared_ge_1"]["seen"] == 4 and b["shared_ge_2"]["seen"] == 3  # 4th: the file past the cap
    assert b["shared_ge_2"]["p_shuffled_ge_seen"] <= 0.05
    assert snap.overlap_baseline(recs, galaxy_of, trials=100) == b  # fixed seed: same input, same numbers
    # Same galaxy means one worker over time: never a red thread, so never counted.
    assert snap.overlap_baseline(recs, {r.id: "galaxy:one" for r in recs}, trials=20)["shared_ge_1"]["seen"] == 0
    gh = {"status": "skipped", "error": None, "prs": {}, "issues": {}}
    out = snap.build_snapshot(recs, gh, stats={}, window_days=14, branch_of=lambda r: None)
    assert out["overlap_baseline"]["status"] == "ok"
    assert out["overlap_baseline"]["shared_ge_2"]["seen"] == 3
    assert b["method"] == "deal" and b["trials_hypergeometric"] == 0


def test_overlap_baseline_survives_one_heavily_edited_file():
    """Issue #4675: one file edited by 35 of 196 sessions (the live shape on 2026-12-08)
    made every full reshuffle deal some session that file twice, so the baseline was
    skipped. Dealing one session at a time, and retrying only that session, gets it."""
    S = snap.SessionRecord
    rnd = __import__("random").Random(7)
    recs = []
    for i in range(196):
        k = rnd.choice([1, 2, 3, 5, 8, 13, 30])
        files = [f"s{i}_{n}.py" for n in range(k)]
        if i < 35:
            files[0] = "services/orion-docker-door/app/door.py"
        recs.append(S(id=f"s{i}", transcript_path="", files=files))
    galaxy_of = {r.id: f"galaxy:{r.id}" for r in recs}
    b = snap.overlap_baseline(recs, galaxy_of, trials=50)
    assert b["status"] == "ok", b
    assert b["method"] == "deal" and b["trials_hypergeometric"] == 0
    assert b["shared_ge_1"]["seen"] == 35 * 34 // 2
    assert snap.overlap_baseline(recs, galaxy_of, trials=50) == b  # fixed seed: same numbers


def test_overlap_baseline_falls_back_per_pair_when_a_deal_is_impossible():
    """Ten two-file sessions all share x.py. Late in a deal the pool left over is mostly
    x.py, so a session cannot get two distinct files. That trial is drawn per pair from
    the hypergeometric chance instead, and the result says so."""
    S = snap.SessionRecord
    recs = [S(id=f"s{i}", transcript_path="", files=["x.py", f"own{i}.py"]) for i in range(10)]
    galaxy_of = {r.id: f"galaxy:{r.id}" for r in recs}
    b = snap.overlap_baseline(recs, galaxy_of, trials=40)
    assert b["status"] == "ok"
    assert b["trials_hypergeometric"] > 0
    assert b["method"] in {"deal+hypergeometric", "hypergeometric"}
    assert b["shared_ge_1"]["seen"] == 45
    assert 0 <= b["shared_ge_2"]["shuffled_mean"] <= b["shared_ge_1"]["shuffled_mean"]
    assert snap.overlap_baseline(recs, galaxy_of, trials=40) == b


def test_hypergeom_tail_matches_hand_count():
    # Two one-file sessions picking from 4 files share one with chance 1/4, never two.
    assert snap._hypergeom_tail(4, 1, 1) == (0.25, 0.0)
    ge1, ge2 = snap._hypergeom_tail(4, 2, 2)  # 6 pairs of pairs: 1 same, 4 share one, 1 none
    assert abs(ge1 - 5 / 6) < 1e-9 and abs(ge2 - 1 / 6) < 1e-9


def test_run_uses_cache_and_writes_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform"
    root.mkdir(parents=True)
    _write(root / "a.jsonl", _session_rows("a", prompt="sky", worktree="sky", edit_file="x.py"))
    monkeypatch.setattr(snap, "worktree_branch", lambda name: None)
    state = tmp_path / "state"
    first = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=state, github=False, live={})
    second = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=state, github=False, live={})
    assert first["sources"]["transcripts"]["parsed"] == 1
    assert second["sources"]["transcripts"]["from_cache"] == 1
    assert second["sources"]["github"]["status"] == "skipped"
    assert json.loads((state / "snapshot.json").read_text())["sessions"][0]["id"] == "a"


def test_a_live_session_with_no_prompt_yet_is_kept(tmp_path):
    root = tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform"
    root.mkdir(parents=True)
    (root / "new.jsonl").write_text(json.dumps({"type": "attachment", "sessionId": "new", "cwd": WT,
                                                "timestamp": "2026-12-02T08:00:00Z"}) + "\n")
    quiet = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=tmp_path / "s1", github=False, live={})
    live = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=tmp_path / "s2", github=False,
                    live={"new": {"session_id": "new", "cwd": WT}})
    assert quiet["sessions"] == []
    assert [s["id"] for s in live["sessions"]] == ["new"]
    assert live["galaxies"][0]["label"] == "new session new"


def test_a_live_session_with_no_transcript_yet_gets_a_placeholder(tmp_path):
    (tmp_path / "projects").mkdir()
    out = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=tmp_path / "s", github=False,
                   live={"fresh": {"session_id": "fresh", "cwd": f"{WT}-sky", "started_at": 1796200000000}})
    s = out["sessions"][0]
    assert s["id"] == "fresh" and s["transcript_missing"] is True and s["workstream"] == "sky"
    assert s["first_at"].startswith("2026-")



# ----- Patch 2 + 3: the coordination log (handoffs, tangents) -------------------------------

from orion.dev_universe.control.log import EventLog  # noqa: E402

GH_SKIP = {"status": "skipped", "error": None, "prs": {}, "issues": {}}


def _handoff(log: EventLog, frm: str, spawn: str, to: str | None) -> None:
    log.append("handoff", actor=f"session:{frm}", authority_class="coordinate", command_id="c-" + spawn,
               session_id=frm, from_session=frm, lineage=frm, spawn_id=spawn)
    if to:
        log.append("session_bound", actor="hook", authority_class="observe", session_id=to, spawn_id=spawn)


def _build(recs, state):
    return snap.build_snapshot(recs, GH_SKIP, stats={}, window_days=14, branch_of=lambda r: None,
                               coordination=snap.read_coordination(state))


def test_a_handoff_successor_joins_its_predecessors_galaxy(tmp_path):
    """b was spawned by a's handoff: one worker over time, so one galaxy and no red thread,
    even though both edited shared.py."""
    log = EventLog(tmp_path / "state")
    _handoff(log, "a", "sp-0000aa", "b")
    out = _build(_records(tmp_path), tmp_path / "state")
    by = {tuple(sorted(g["sessions"])): g for g in out["galaxies"]}
    assert set(by) == {("a", "b", "c")}
    assert by[("a", "b", "c")]["id"] == "galaxy:a"
    sess = {s["id"]: s for s in out["sessions"]}
    assert sess["b"]["handoff_from"] == "a" and sess["a"]["handoff_from"] is None
    assert "handoff_refused" not in sess["a"]
    assert out["overlaps"] == []
    assert out["schema"] == "orion.dev_universe.snapshot.v1"


def test_a_refused_handoff_shows_on_the_predecessor_until_it_is_cleared(tmp_path):
    """The map star reads handoff_refused. A later handoff, or stopping the successor, drops it.
    It is not a SessionRecord field, and it is not copied onto other sessions."""
    state = tmp_path / "state"
    log = EventLog(state)
    log.append("handoff_refused", actor="session:a", authority_class="coordinate", from_session="a",
               reason="first reason", lineage="a")
    log.append("handoff_refused", actor="session:a", authority_class="coordinate", from_session="a",
               reason="already handed off to tmux cc-old, which still runs", lineage="a")
    out = _build(_records(tmp_path), state)
    sess = {s["id"]: s for s in out["sessions"]}
    assert sess["a"]["handoff_refused"] == "already handed off to tmux cc-old, which still runs"
    assert "handoff_refused" not in sess["b"] and "handoff_refused" not in sess["c"]
    log.append("successor_stopped", actor="juniper", authority_class="execute", from_session="a",
               session_id="a", stopped=[{"tmux": "cc-old"}], nudge=True)
    cleared = {s["id"]: s for s in _build(_records(tmp_path), state)["sessions"]}
    assert "handoff_refused" not in cleared["a"]
    log.append("handoff_refused", actor="session:a", authority_class="coordinate", from_session="a",
               reason="again", lineage="a")
    log.append("handoff", actor="session:a", authority_class="coordinate", command_id="c-sp-clear",
               session_id="a", from_session="a", lineage="a", spawn_id="sp-clear")
    after = {s["id"]: s for s in _build(_records(tmp_path), state)["sessions"]}
    assert "handoff_refused" not in after["a"]


def test_a_handoff_without_session_bound_joins_nothing(tmp_path):
    _handoff(EventLog(tmp_path / "state"), "a", "sp-0000ab", None)
    out = _build(_records(tmp_path), tmp_path / "state")
    assert {tuple(sorted(g["sessions"])) for g in out["galaxies"]} == {("a", "c"), ("b",)}


def test_a_successor_keeps_its_predecessors_galaxy_id_when_the_predecessor_is_gone(tmp_path):
    """The live smoke's case: the predecessor has no transcript in the window."""
    _handoff(EventLog(tmp_path / "state"), "gone-pred", "sp-0000ac", "b")
    recs = [r for r in _records(tmp_path) if r.id == "b"]
    out = _build(recs, tmp_path / "state")
    assert [(g["id"], g["sessions"]) for g in out["galaxies"]] == [("galaxy:gone-pred", ["b"])]


def test_a_tangent_parked_by_a_predecessor_outside_the_window_threads_to_its_lineage(tmp_path):
    log = EventLog(tmp_path / "state")
    _handoff(log, "gone-pred", "sp-0000ad", "b")
    _tangent(log, "tangent_parked", "t-aaaaaa", "gone-pred", title="from the page")
    _tangent(log, "tangent_parked", "t-bbbbbb", "nobody-here", title="no lineage on the map")
    out = _build([r for r in _records(tmp_path) if r.id == "b"], tmp_path / "state")
    bodies = {b["id"]: b for b in out["bodies"] if b["kind"] == "tangent"}
    assert bodies["tangent:t-aaaaaa"]["galaxies"] == ["galaxy:gone-pred"]
    assert bodies["tangent:t-bbbbbb"]["galaxies"] == []


def _tangent(log, kind, tid, sid=None, **kw):
    log.append(kind, actor=f"session:{sid}" if sid else "juniper", authority_class="execute" if kind == "tangent_resolved" else "coordinate",
               session_id=sid, tangent_id=tid, **kw)


def test_open_tangents_become_bodies_and_resolved_ones_leave(tmp_path):
    log = EventLog(tmp_path / "state")
    _tangent(log, "tangent_parked", "t-aaaaaa", "a", title="Retry the Hub tab on 502", lineage="a",
             source="a#u1")
    _tangent(log, "tangent_seconded", "t-aaaaaa", "b", lineage="b", source="b#u2")
    _tangent(log, "tangent_parked", "t-bbbbbb", "a", title="Show warming up", parent="t-aaaaaa", lineage="a")
    _tangent(log, "tangent_parked", "t-cccccc", "b", title="Killed idea", lineage="b")
    _tangent(log, "tangent_resolved", "t-cccccc", how="killed", ref="smoke")
    out = _build(_records(tmp_path), tmp_path / "state")
    bodies = {b["id"]: b for b in out["bodies"] if b["kind"] == "tangent"}
    assert set(bodies) == {"tangent:t-aaaaaa", "tangent:t-bbbbbb"}  # the killed one left the map
    top = bodies["tangent:t-aaaaaa"]
    assert top["parked_by"] == ["a", "b"] and top["sessions"] == ["a", "b"]
    assert top["galaxies"] == ["galaxy:a", "galaxy:b"]  # a thread to both galaxies
    assert top["children"] == ["tangent:t-bbbbbb"] and top["parent"] is None
    assert top["sources"] == ["a#u1", "b#u2"]
    assert top["resolve"].startswith("scripts/universe tangent resolve t-aaaaaa --built")
    assert bodies["tangent:t-bbbbbb"]["parent"] == "tangent:t-aaaaaa"


def test_resolving_a_parent_keeps_its_open_sub_idea_on_the_map(tmp_path):
    log = EventLog(tmp_path / "state")
    _tangent(log, "tangent_parked", "t-aaaaaa", "a", title="parent")
    _tangent(log, "tangent_parked", "t-bbbbbb", "a", title="child", parent="t-aaaaaa")
    _tangent(log, "tangent_resolved", "t-aaaaaa", how="built", ref=12)
    out = _build(_records(tmp_path), tmp_path / "state")
    bodies = [b for b in out["bodies"] if b["kind"] == "tangent"]
    assert [(b["id"], b["parent"]) for b in bodies] == [("tangent:t-bbbbbb", None)]


def test_coordination_log_tolerates_garbled_lines_and_a_torn_tail(tmp_path):
    state = tmp_path / "state"
    log = EventLog(state)
    _tangent(log, "tangent_parked", "t-aaaaaa", "a", title="kept")
    with open(state / "log.jsonl", "a") as fh:
        fh.write("{not json at all}\n[1, 2]\nplain words\n")
        fh.write('{"kind": "tangent_parked", "tangent_id": "t-dddddd"')  # a write still in progress
    events, stats = snap.read_coordination(state)
    assert [e["tangent_id"] for e in events] == ["t-aaaaaa"]
    assert stats["bad_lines"] == 3 and stats["partial_tail"] == 1 and stats["status"] == "ok"
    missing_events, missing = snap.read_coordination(tmp_path / "nowhere")
    assert missing_events == [] and missing["status"] == "missing"


def test_run_reads_the_coordination_log_from_its_state_dir(tmp_path, monkeypatch):
    root = tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform"
    root.mkdir(parents=True)
    _write(root / "a.jsonl", _session_rows("a", prompt="sky", worktree="sky", edit_file="x.py"))
    monkeypatch.setattr(snap, "worktree_branch", lambda name: None)
    state = tmp_path / "state"
    _tangent(EventLog(state), "tangent_parked", "t-aaaaaa", "a", title="an idea")
    out = snap.run(cursor_root=None, cursor_chats=None, root=tmp_path / "projects", state_dir=state, github=False, live={})
    assert out["sources"]["coordination_log"]["events"] == 1
    assert [b["id"] for b in out["bodies"] if b["kind"] == "tangent"] == ["tangent:t-aaaaaa"]


def test_a_pr_link_that_claude_code_writes_again_is_not_a_touch(tmp_path):
    def link(at):
        return {"type": "pr-link", "prNumber": 5808, "prRepository": "junebug-junie/Orion-Sapienform", "timestamp": at}
    path = tmp_path / "s1.jsonl"
    rows = [link("2026-12-23T10:49:57.100Z"),
            {"type": "assistant", "timestamp": "2026-12-23T10:50:02.000Z", "message": {"content": []}},
            {"type": "system", "subtype": "compact_boundary", "timestamp": "2026-12-23T11:44:30.500Z"},
            {"type": "assistant", "timestamp": "2026-12-23T11:44:30.600Z", "message": {"model": "<synthetic>", "content": []}},
            {"type": "derived-from", "sessions": []}, link("2026-12-23T11:44:30.700Z"),
            {"type": "mode"}, {"type": "atis-latch"}, link("2026-12-23T11:50:00.000Z")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = snap.parse_session_file(path)
    assert rec.pr_touched == {"5808": "2026-12-23T10:49:57.100Z"}
    assert rec.pr_link_hours == {"2026-12-23T10": [1, 0], "2026-12-23T11": [0, 2]}
    assert rec.last_work_at == "2026-12-23T10:50:02.000Z" and rec.last_at == "2026-12-23T11:50:00.000Z"
