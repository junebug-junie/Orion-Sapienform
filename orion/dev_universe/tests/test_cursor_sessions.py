"""Cursor transcripts parse into SessionRecords, and titles follow the precedence rules.

The fixture copies the shape of a real Cursor transcript on athena
(~/.cursor/projects/mnt-scripts-Orion-Sapienform/agent-transcripts/<id>/<id>.jsonl,
2026-12-07): role/message/content lines, turn_ended lines, a <timestamp> plus
<user_query> wrapper, Cursor's injected follow-up prompt, a timestamp-only line, and
Shell / StrReplace / Write tool calls. The private text is replaced.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from orion.dev_universe import cursor_sessions as cs
from orion.dev_universe import snapshot as snap

CID = "6e90026c-5813-48aa-9b1f-44d89cfb774f"
WT = "/mnt/scripts/Orion-Sapienform-sky-map"


def _user(text):
    return {"role": "user", "message": {"content": [{"type": "text", "text": text}]}}


def _assistant(*items):
    return {"role": "assistant", "message": {"content": list(items)}}


def _tool(name, **inp):
    return {"type": "tool_use", "name": name, "input": inp}


def cursor_fixture(root: Path, slug="mnt-scripts-Orion-Sapienform", cid=CID, mtime=None) -> Path:
    d = root / slug / "agent-transcripts" / cid
    d.mkdir(parents=True)
    (d / "subagents").mkdir()
    (d / "subagents" / "x.jsonl").write_text(json.dumps(_user("<user_query>sub</user_query>")) + "\n")
    lines = [
        _user("<timestamp>Monday, Dec 7, 2026, 6:59 PM (UTC-7)</timestamp>\n<user_query>\nFix the sky map  labels\n</user_query>"),
        _assistant({"type": "text", "text": "Looking."},
                   _tool("Shell", command=f"git -C {WT} status --short", working_directory=WT),
                   _tool("StrReplace", path=f"{WT}/orion/sky.py", old_string="a", new_string="b"),
                   _tool("Write", path=f"{WT}/docs/superpowers/specs/sky.md", contents="/mnt/scripts/Orion-Sapienform-other x")),
        _assistant(_tool("Shell", command="gh pr view 4624 --json title"),
                   _tool("Shell", command="gh issue create --title t --body b")),
        _assistant({"type": "text", "text": "Draft PR: https://github.com/junebug-junie/Orion-Sapienform/pull/4700 and filed https://github.com/junebug-junie/Orion-Sapienform/issues/4701"}),
        {"type": "turn_ended", "status": "success"},
        _user("<timestamp>Monday, Dec 7, 2026, 7:42 PM (UTC-7)</timestamp>\n\n<user_query>Briefly inform the user about the task result and perform any follow-up actions (if needed).</user_query>"),
        _user("<timestamp>Monday, Dec 7, 2026, 7:43 PM (UTC-7)</timestamp>"),
        _user("<timestamp>Monday, Dec 7, 2026, 7:50 PM (UTC-7)</timestamp>\n<user_query>ship it</user_query>"),
    ]
    f = d / f"{cid}.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in lines) + "\n{torn line\n")
    if mtime:
        os.utime(f, (mtime, mtime))
    return f


def test_cursor_transcript_parses_like_a_claude_session(tmp_path):
    f = cursor_fixture(tmp_path, mtime=1796700000)
    rec = cs.parse_cursor_file(f)
    assert rec.source == "cursor" and rec.id == CID
    assert rec.cwd == "/mnt/scripts/Orion-Sapienform"
    assert rec.title == "Fix the sky map labels" and rec.last_prompt == "ship it"
    assert rec.human_turns == 2  # the injected follow-up and the timestamp-only line are not prompts
    assert rec.first_at == "2026-12-08T01:59:00+00:00"  # 6:59 PM at UTC-7
    assert rec.last_at.startswith("2026-12-") and rec.last_at > rec.first_at  # file mtime
    assert rec.workstream == "sky-map"
    assert "orion/sky.py" in rec.files and rec.specs == ["docs/superpowers/specs/sky.md"]
    assert "other" not in rec.workstream_evidence  # text inside an edit's contents is not a mention
    assert rec.prs == [4624, 4700]
    assert rec.issues_filed == [4701]
    assert rec.model is None and rec.bad_lines == 1


def test_only_top_level_chat_transcripts_are_sessions(tmp_path):
    cursor_fixture(tmp_path)
    files = list(cs.iter_cursor_files(tmp_path, "*Orion-Sapienform*", 0))
    assert [f.name for f in files] == [f"{CID}.jsonl"]
    assert cs.is_cursor_transcript(files[0])
    assert not cs.is_cursor_transcript(tmp_path / "proj" / "abc.jsonl")


def test_slug_and_time_parsing():
    assert cs.slug_to_cwd("mnt-scripts-Orion-Sapienform-cursor-dev-hooks") == "/mnt/scripts/Orion-Sapienform-cursor-dev-hooks"
    assert cs.slug_to_cwd("home-athena", isdir={"/home", "/home/athena"}.__contains__) == "/home/athena"
    assert cs.slug_to_cwd("1779064249600") is None
    # A folder name that holds "-" is found by trying the real folders.
    real = {"/home", "/home/juniper", "/home/juniper/Documents", "/home/juniper/Documents/dev",
            "/home/juniper/Documents/dev/Orion-Sapienform-worktrees", "/home/juniper/Documents/dev/Orion-Sapienform-worktrees/memory-cards-v1"}
    assert cs.slug_to_cwd("home-juniper-Documents-dev-Orion-Sapienform-worktrees-memory-cards-v1", isdir=real.__contains__) \
        == "/home/juniper/Documents/dev/Orion-Sapienform-worktrees/memory-cards-v1"
    assert cs.slug_to_cwd("home-nobody-gone", isdir=lambda p: False) is None
    assert cs.slug_to_cwd("mnt-scripts-Orion-Sapienform-gone", isdir=lambda p: False) == "/mnt/scripts/Orion-Sapienform-gone"
    assert cs.parse_cursor_time("Friday, Dec 4, 2026, 12:08 AM (UTC-7)") == "2026-12-04T07:08:00+00:00"
    assert cs.parse_cursor_time("Saturday, Jul 4, 2026, 1:00 PM (UTC+5:30)") == "2026-07-04T07:30:00+00:00"
    assert cs.parse_cursor_time("yesterday") is None


def _store(chats: Path, agent_id: str, name: str):
    d = chats / "d1838cfb5cd7a8fcf3b82e1441dc4000" / agent_id
    d.mkdir(parents=True)
    con = sqlite3.connect(d / "store.db")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE blobs (id TEXT PRIMARY KEY, data BLOB)")
    meta = {"agentId": agent_id, "latestRootBlobId": "x", "name": name, "mode": "search", "createdAt": 1}
    con.execute("INSERT INTO meta VALUES ('0', ?)", (json.dumps(meta).encode().hex(),))
    con.commit()
    con.close()


def test_cursor_chat_names_skip_the_default_and_mark_cli_chats(tmp_path):
    _store(tmp_path, "a" * 8 + "-0000-0000-0000-" + "0" * 12, "New Agent")
    _store(tmp_path, "b" * 8 + "-0000-0000-0000-" + "0" * 12, "Sky map labels")
    chats = cs.load_cursor_chats(tmp_path)
    assert chats == {"aaaaaaaa-0000-0000-0000-000000000000": None, "bbbbbbbb-0000-0000-0000-000000000000": "Sky map labels"}
    assert cs.load_cursor_chats(tmp_path / "missing") == {}


def test_wal_mode_store_without_shm_file_is_still_read(tmp_path):
    agent = "c" * 8 + "-0000-0000-0000-" + "0" * 12
    _store(tmp_path, agent, "WAL chat")
    db = next(tmp_path.glob("*/*/store.db"))
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    for extra in ("-wal", "-shm"):
        Path(str(db) + extra).unlink(missing_ok=True)
    db.parent.chmod(0o555)  # like a folder the reader cannot create the -shm file in
    try:
        assert cs.load_cursor_chats(tmp_path) == {agent: "WAL chat"}
    finally:
        db.parent.chmod(0o755)


def _claude(**kw):
    return snap.SessionRecord(id=kw.pop("id", "c1"), transcript_path="", **kw)


def test_title_precedence_for_claude_and_cursor():
    sessions = [
        _claude(id="r", custom_title="sky rename", ai_title="Sky", title="first"),
        _claude(id="j", ai_title="Sky map labels", title="first"),
        _claude(id="f", title="first prompt"),
        _claude(id="h", scripted_prompt="Nobody is watching this run."),
        _claude(id="0123456789"),
        snap.SessionRecord(id="cn", transcript_path="", source="cursor", title="typed"),
        snap.SessionRecord(id="cd", transcript_path="", source="cursor", title="typed"),
    ]
    snap.apply_titles(sessions, cursor_names={"cn": "Named chat"}, cursor_cli_ids={"cn", "cd"},
                      rename_lookup=lambda sid, cwd: "from json" if sid == "f" else None)
    got = {s.id: (s.display_title, s.title_source) for s in sessions}
    assert got["r"] == ("sky rename", "rename")
    assert got["j"] == ("Sky map labels", "claude_title")
    assert got["f"] == ("from json", "rename")  # custom-title.json (session_brief.load_rename) beats the prompt
    assert got["h"] == ("headless: Nobody is watching this run.", "headless_prompt")
    assert got["0123456789"] == ("session 01234567", "id")
    assert got["cn"] == ("Named chat", "cursor_name")
    assert got["cd"] == ("typed", "first_prompt")
    assert sessions[-1].cli_resumable is True


def test_claude_parser_reads_rename_and_generated_title_records(tmp_path):
    f = tmp_path / "s.jsonl"
    rows = [
        {"type": "user", "sessionId": "s", "timestamp": "2026-12-08T00:00:00Z", "message": {"role": "user", "content": "hello"}},
        {"type": "ai-title", "aiTitle": "Old title", "sessionId": "s"},
        {"type": "ai-title", "aiTitle": "Body-car", "sessionId": "s"},
        {"type": "custom-title", "customTitle": "acts-bet", "sessionId": "s"},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rec = snap.parse_session_file(f)
    assert rec.ai_title == "Body-car" and rec.custom_title == "acts-bet"


def test_rename_json_is_found_through_session_brief(tmp_path):
    proj = tmp_path / "-mnt-scripts-Orion-Sapienform"
    (proj / "s1").mkdir(parents=True)
    (proj / "s1" / "custom-title.json").write_text(json.dumps({"customTitle": "inner-sky", "by": "user"}))
    s = _claude(id="s1", title="first", cwd="/mnt/scripts/Orion-Sapienform")
    snap.apply_titles([s], claude_root=tmp_path)
    assert (s.display_title, s.title_source) == ("inner-sky", "rename")


def test_run_mixes_claude_and_cursor_and_galaxies_know_their_source(tmp_path, monkeypatch):
    monkeypatch.setattr(snap, "worktree_branch", lambda root: None)
    (tmp_path / "projects" / "-mnt-scripts-Orion-Sapienform").mkdir(parents=True)
    cursor_fixture(tmp_path / "cursor", mtime=time.time())
    out = snap.run(root=tmp_path / "projects", cursor_root=tmp_path / "cursor", cursor_chats=tmp_path / "chats",
                   state_dir=tmp_path / "s", github=False, live={})
    assert [(s["source"], s["display_title"]) for s in out["sessions"]] == [("cursor", "Fix the sky map labels")]
    assert out["galaxies"][0]["source"] == "cursor"
    assert out["sources"]["transcripts"]["cursor_files"] == 1
    assert out["sessions"][0]["cli_resumable"] is False


def test_github_titles_are_reused_within_max_age(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return {"status": "ok", "error": None, "prs": {7: {"title": "t"}}, "issues": {}, "open_pr_count": 1}

    a = snap.cached_github(tmp_path, 60, fetch)
    b = snap.cached_github(tmp_path, 60, fetch)
    assert len(calls) == 1 and b["prs"][7]["title"] == "t" and a["prs"] == b["prs"]
    snap.cached_github(tmp_path, 0, fetch)
    assert len(calls) == 2


def test_headless_run_is_titled_by_the_pr_it_worked_on():
    s = snap.SessionRecord(id="h", transcript_path="", scripted_prompt="Nobody is watching this run.", prs=[4624])
    snap.apply_titles([s])
    out = snap.build_snapshot([s], {"status": "ok", "error": None, "prs": {4624: {"title": "Graph summaries", "state": "OPEN"}},
                                    "issues": {}}, stats={}, window_days=14, branch_of=lambda r: None)
    assert (out["sessions"][0]["display_title"], out["sessions"][0]["title_source"]) == (
        "headless: PR #4624 Graph summaries", "headless_pr")


def test_one_headless_predicate_for_title_and_flag_with_or_without_entrypoint():
    # Orion r2 on PR #4685: entrypoint missing, scripted prompt present -> still headless, titled and flagged.
    assert snap.is_headless(None, "Nobody is watching this run.", None)
    assert snap.is_headless("sdk-cli", None, None)
    assert not snap.is_headless(None, "boilerplate", "a typed prompt")
    assert not snap.is_headless("sdk-cli", "x", None, source="cursor")
    a = _claude(scripted_prompt="Nobody is watching this run.")
    a.entrypoint = None
    b = _claude(scripted_prompt="brief", title="fix the sky")
    c = _claude(scripted_prompt=None)
    c.entrypoint = "sdk-cli"
    snap.apply_titles([a, b, c], claude_root=None, cursor_names={}, cursor_cli_ids=set(), rename_lookup=None)
    assert a.headless and a.display_title.startswith("headless:")
    assert not b.headless and b.title_source == "first_prompt"
    assert c.headless
    # Every "headless:" title is flagged.
    assert all(s.headless for s in (a, b, c) if s.display_title.startswith("headless:"))
