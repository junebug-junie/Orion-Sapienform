"""Sessions table rows: live state, branch, resume plan, filters, payload shape."""

from __future__ import annotations

import json
import os

from orion.dev_universe import live as live_mod
from orion.dev_universe import sessions_table as st

SID = "11111111-2222-3333-4444-555555555555"
SID2 = "66666666-7777-8888-9999-000000000000"
CUR = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


def snapshot():
    return {
        "built_at": "2026-12-08T03:00:00+00:00", "window_days": 14,
        "sources": {"github": {"status": "ok"}},
        "sessions": [
            {"id": SID, "source": "claude", "display_title": "Sky map", "title_source": "rename", "title": "fix sky",
             "last_prompt": "ship it", "first_at": "2026-12-07T01:00:00Z", "last_at": "2026-12-08T02:00:00Z",
             "workstream": "sky", "cwd": "/mnt/scripts/Orion-Sapienform", "branch": "main", "model": "claude-opus-5-5",
             "human_turns": 4, "prs": [7], "issues_filed": [9], "cost_estimate_usd": 1.5, "derived_from": [{"id": "x"}],
             "worktree_roots": {"sky": "/mnt/scripts/Orion-Sapienform-sky"}, "entrypoint": "cli"},
            {"id": SID2, "source": "claude", "title": "old work", "last_at": "2026-12-01T00:00:00Z",
             "workstream": "gone", "cwd": "/mnt/scripts/Orion-Sapienform-gone", "prs": [], "issues_filed": []},
            {"id": CUR, "source": "cursor", "display_title": "Cursor chat", "title_source": "first_prompt",
             "last_at": "2026-12-08T01:00:00Z", "workstream": "main", "cwd": "/mnt/scripts/Orion-Sapienform",
             "prs": [], "issues_filed": [], "cli_resumable": False},
        ],
        "bodies": [
            {"id": "worktree:sky", "kind": "worktree", "branch": "feat/sky"},
            {"id": "pr:7", "kind": "pr", "state": "DRAFT", "title": "Sky", "url": "https://github.com/x/y/pull/7"},
            {"id": "issue:9", "kind": "issue", "state": "OPEN", "title": "bug"},
        ],
    }


EXISTS = {"/mnt/scripts/Orion-Sapienform", "/mnt/scripts/Orion-Sapienform-sky"}


def rows(live=None, resumed=None):
    return st.build_rows(snapshot(), live or {"status": "ok", "sessions": []}, resumed or {},
                         folder_exists=lambda p: p in EXISTS)


def test_row_carries_metadata_branch_of_its_worktree_and_github_state():
    r = rows()[0]
    assert r["id"] == SID and r["title"] == "Sky map" and r["title_source"] == "rename"
    assert r["branch"] == "feat/sky"  # the worktree it worked in, not the folder it started in
    assert r["prs"] == [{"number": 7, "state": "DRAFT", "title": "Sky", "url": "https://github.com/x/y/pull/7"}]
    assert r["issues"][0]["number"] == 9 and r["prompts"] == 4 and r["cost_includes_parent"] is True
    assert r["resume"] == {"available": True, "why_not": None, "argv": ["claude", "--resume", SID],
                           "shell": f"cd /mnt/scripts/Orion-Sapienform && claude --resume {SID}"}


def test_sorted_newest_first():
    assert [r["id"] for r in rows()] == [SID, CUR, SID2]


def test_live_and_tmux_states_block_resume_and_offer_open():
    live = {"status": "ok", "sessions": [{"session_id": SID, "kind": "interactive", "status": "busy",
                                          "open": {"tmux": "cc-sky-1a2b", "attached": 1}}]}
    r = rows(live=live)[0]
    assert r["live"]["state"] == "live" and r["live"]["tmux"] == "cc-sky-1a2b"
    assert not r["resume"]["available"] and "Already running" in r["resume"]["why_not"]
    r2 = [x for x in rows(resumed={CUR: {"tmux": "cc-main-9f40", "attached": 0, "dead": False}}) if x["id"] == CUR][0]
    assert r2["live"] == {"state": "tmux", "status": "waiting", "tmux": "cc-main-9f40", "attached": 0, "why_not_open": None}
    dead = [x for x in rows(resumed={CUR: {"tmux": "cc-main-9f40", "attached": 0, "dead": True}}) if x["id"] == CUR][0]
    assert dead["live"]["state"] == "ended"


def test_unreadable_live_list_says_unknown_not_ended_and_refuses_resume():
    r = rows(live={"status": "unavailable", "sessions": []})[0]
    assert r["live"]["state"] == "unknown"
    assert not r["resume"]["available"] and "could not be read" in r["resume"]["why_not"]
    assert "--resume" in r["resume"]["shell"]  # Copy command is still offered


def test_recently_written_cursor_chat_is_unknown_not_ended():
    from datetime import datetime
    cur_last = datetime.fromisoformat("2026-12-08T01:00:00+00:00").timestamp()
    recent = [x for x in st.build_rows(snapshot(), {"status": "ok", "sessions": []}, {},
                                       folder_exists=lambda p: True, now=cur_last + 60) if x["id"] == CUR][0]
    assert recent["live"]["state"] == "unknown" and not recent["resume"]["available"]
    old = [x for x in st.build_rows(snapshot(), {"status": "ok", "sessions": []}, {},
                                    folder_exists=lambda p: True, now=cur_last + 3600) if x["id"] == CUR][0]
    assert old["live"]["state"] == "ended"


def test_missing_folder_and_app_made_cursor_chat_refuse_resume_with_a_reason():
    by = {r["id"]: r for r in rows()}
    assert not by[SID2]["resume"]["available"]
    assert "no longer exists" in by[SID2]["resume"]["why_not"]
    assert by[SID2]["resume"]["shell"].startswith("cd /mnt/scripts/Orion-Sapienform-gone && claude --resume")
    assert "Cursor app" in by[CUR]["resume"]["why_not"]
    assert by[CUR]["resume"]["argv"] == ["cursor-agent", "--resume", CUR]


def test_filters_by_words_source_and_running():
    rs = rows(resumed={CUR: {"tmux": "cc-main-9f40", "attached": 0, "dead": False}})
    assert [r["id"] for r in st.filter_rows(rs, q="sky #7")] == [SID]
    assert [r["id"] for r in st.filter_rows(rs, source="cursor")] == [CUR]
    assert [r["id"] for r in st.filter_rows(rs, live="running")] == [CUR]
    assert len(st.filter_rows(rs, live="ended")) == 2
    assert len(st.filter_rows(rs, limit=1)) == 1
    assert [r["id"] for r in st.filter_rows(rs, live="on-screen", on_screen_names={"cc-main-9f40"})] == [CUR]
    ended = rows()
    assert st.filter_rows(ended, live="on-screen", on_screen_names={"cc-main-9f40"}) == []


def test_payload_shape_counts_and_never_a_cost_total():
    p = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True)
    assert p["schema"] == "orion.dev_universe.sessions.v1"
    assert p["counts"] == {"total": 3, "shown": 3, "claude": 2, "cursor": 1, "running": 0, "headless": 0}
    assert "Not a bill" in p["cost_note"]
    assert "total_cost" not in json.dumps(p) and "cost_total" not in json.dumps(p)
    for key in ("id", "source", "title", "live", "last_at", "last_typed_at", "first_at", "workstream", "branch", "model", "prompts",
                "prs", "issues", "cost_estimate_usd", "last_prompt", "resume", "folder"):
        assert key in p["sessions"][0], key


def test_last_typed_comes_from_the_prompt_ledger_not_transcript_activity(tmp_path):
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({"display": "typed this", "timestamp": 1_700_000_000_000, "sessionId": SID}) + "\n")
    built = st.build_rows(snapshot(), {"status": "ok", "sessions": []}, {},
                          folder_exists=lambda p: p in EXISTS, history=hist)
    by = {r["id"]: r for r in built}
    assert by[SID]["last_typed_at"].startswith("2023-11-14")
    assert by[SID]["last_at"] == "2026-12-08T02:00:00Z"
    assert by[SID2]["last_typed_at"] is None
    # A session with no typed prompt sorts on last activity, so a running headless
    # run is not buried under every typed row (Orion review 1/3, PR #6136).
    assert [r["id"] for r in built][0] == CUR


def test_cursor_last_typed_uses_the_later_typed_prompt(tmp_path):
    path = tmp_path / "chat.jsonl"
    path.write_text(
        json.dumps({"role": "user", "message": {"content": [{"type": "text", "text":
            "<timestamp>Monday, Dec 7, 2026, 6:59 PM (UTC-7)</timestamp>\n<user_query>\nfirst\n</user_query>"}]}}) + "\n"
        + json.dumps({"role": "user", "message": {"content": [{"type": "text", "text":
            "<timestamp>Monday, Dec 7, 2026, 8:15 PM (UTC-7)</timestamp>\n<user_query>\nsecond\n</user_query>"}]}}) + "\n"
    )
    snap = snapshot()
    snap["sessions"][2]["transcript_path"] = str(path)
    built = st.build_rows(snap, {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True)
    by = {r["id"]: r for r in built}
    assert by[CUR]["last_typed_at"] == "2026-12-08T03:15:00+00:00"


def test_an_unreadable_prompt_ledger_is_unread_not_never_typed(tmp_path):
    missing = tmp_path / "no-history.jsonl"
    unread = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                                 folder_exists=lambda p: True, history=missing)
    assert unread["typed_ledger"] == "UNREAD"
    assert all(r["last_typed_at"] is None for r in unread["sessions"] if r["source"] == "claude")
    # Failed read must not silently switch the sort to last-typed-or-blank.
    assert [r["id"] for r in unread["sessions"]][0] == SID

    bad = tmp_path / "bad-history.jsonl"
    bad.write_text("not a prompt line\n")
    broken = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                                 folder_exists=lambda p: True, history=bad)
    assert broken["typed_ledger"] == "UNREAD"

    good = tmp_path / "history.jsonl"
    good.write_text(json.dumps({"display": "typed this", "timestamp": 1_700_000_000_000, "sessionId": SID}) + "\n")
    ok = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                             folder_exists=lambda p: True, history=good)
    assert ok["typed_ledger"] == "ok"
    assert next(r["last_typed_at"] for r in ok["sessions"] if r["id"] == SID).startswith("2023-11-14")


def test_payload_ledger_flag_comes_from_the_same_read_as_the_rows(tmp_path, monkeypatch):
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({"display": "typed this", "timestamp": 1_700_000_000_000, "sessionId": SID}) + "\n")
    calls = {"n": 0}
    real = st.claude_last_typed

    def flaky(history, launched=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {}, "UNREAD"
        return real(history, launched)

    monkeypatch.setattr(st, "claude_last_typed", flaky)
    payload = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                                  folder_exists=lambda p: True, history=hist)
    assert calls["n"] == 1
    assert payload["typed_ledger"] == "UNREAD"
    assert next(r["last_typed_at"] for r in payload["sessions"] if r["id"] == SID) is None


def test_a_cached_ok_does_not_hide_a_later_unreadable_ledger(tmp_path):
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({"display": "typed this", "timestamp": 1_700_000_000_000, "sessionId": SID}) + "\n")
    first = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                                folder_exists=lambda p: True, history=hist)
    assert first["typed_ledger"] == "ok"
    stamp = hist.stat().st_mtime
    hist.write_text("not a prompt line\n")
    os.utime(hist, (stamp, stamp))
    later = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                                folder_exists=lambda p: True, history=hist)
    assert later["typed_ledger"] == "UNREAD"


def test_no_on_screen_save_is_marked_missing(tmp_path):
    p = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {},
                            folder_exists=lambda p: True, state_dir=tmp_path, live_filter="on-screen")
    assert p["on_screen"] == []
    assert p["on_screen_saved"] is False
    assert p["sessions"] == []


def test_last_typed_skips_a_command_line_launch_prompt(tmp_path, monkeypatch):
    hist = tmp_path / "history.jsonl"
    hist.write_text(json.dumps({"display": "the brief", "timestamp": 1_700_000_000_000, "sessionId": SID}) + "\n")
    monkeypatch.setattr(st.touched_mod, "launch_args", lambda pid: ("claude", "the brief"))
    built = st.build_rows(snapshot(), {"status": "ok", "sessions": [{"session_id": SID, "pid": 9}]}, {},
                          folder_exists=lambda p: p in EXISTS, history=hist)
    by = {r["id"]: r for r in built}
    assert by[SID]["last_typed_at"] is None


def test_tmux_resumed_reads_resume_ids_from_pane_start_commands(tmp_path):
    (tmp_path / "cc-sky-1a2b").touch()
    (tmp_path / "cc-main-9f40").touch()
    (tmp_path / "not-cc").touch()

    def run(cmd):
        name = cmd[2]
        if name == "cc-sky-1a2b":
            return f"0\t1\tclaude --resume {SID.upper()}\n"
        return "1\t0\tclaude\n"

    got = live_mod.tmux_resumed(run=run, socket_dir=tmp_path)
    assert got == {SID: {"tmux": "cc-sky-1a2b", "attached": 1, "dead": False}}


def _headless_snapshot():
    snap = snapshot()
    snap["sessions"].append({"id": "77777777-7777-7777-7777-777777777777", "source": "claude", "entrypoint": "sdk-cli",
                             "display_title": "headless: PR #7 Sky", "title_source": "headless_pr", "title": "R" * 190,
                             "last_prompt": "L" * 190, "last_at": "2026-12-08T02:30:00Z", "workstream": "sky",
                             "cwd": "/mnt/scripts/Orion-Sapienform-sky", "prs": [7], "issues_filed": []})
    return snap


def test_headless_runs_are_marked_hidden_by_default_and_never_one_click_resumed():
    snap = _headless_snapshot()
    hid = st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True)
    assert all(not r["headless"] for r in hid["sessions"]) and hid["counts"]["headless"] == 1
    assert hid["headless_filter"] == "hide"
    shown = st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True, headless="show")
    h = [r for r in shown["sessions"] if r["headless"]][0]
    assert h["kind_label"] and "Orion" in h["kind_label"]
    assert not h["resume"]["available"] and "--disallowedTools" in h["resume"]["why_not"]
    assert h["resume"]["shell"].endswith("claude --resume 77777777-7777-7777-7777-777777777777")
    only = st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True, headless="only")
    assert [r["id"] for r in only["sessions"]] == [h["id"]]


def test_a_row_titled_headless_without_sdk_cli_entrypoint_still_gets_no_one_click_resume():
    # Orion r2 on PR #4685: the title and the Resume gate must use the same test.
    sid = "88888888-8888-8888-8888-888888888888"
    snap = {"built_at": "2026-12-08T03:00:00+00:00", "bodies": [], "sessions": [
        {"id": sid, "source": "claude", "display_title": "headless: review brief", "title_source": "headless_prompt",
         "last_at": "2026-12-08T02:00:00Z", "cwd": "/mnt/scripts/Orion-Sapienform", "prs": [], "issues_filed": []}]}
    rows = st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True,
                               headless="show")["sessions"]
    assert rows[0]["headless"] and not rows[0]["resume"]["available"]
    for ts in ("headless_pr", "headless_prompt"):
        assert st._is_headless({"title_source": ts})
    assert not st._is_headless({"entrypoint": "cli", "title_source": "claude_title"})


def test_unpaired_readers_get_headless_prompts_clipped_and_paired_get_them_whole():
    snap = _headless_snapshot()
    un = [r for r in st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, headless="only",
                                         folder_exists=lambda p: True)["sessions"]][0]
    assert len(un["first_prompt"]) <= st.UNPAIRED_HEADLESS_CHARS and len(un["last_prompt"]) <= st.UNPAIRED_HEADLESS_CHARS
    assert un["prompts_clipped"] is True
    pa = st.sessions_payload(snap, {"status": "ok", "sessions": []}, {}, headless="only", paired=True,
                             folder_exists=lambda p: True)["sessions"][0]
    assert len(pa["first_prompt"]) == 190 and "prompts_clipped" not in pa


def test_resume_rows_say_they_stop_at_logout_while_linger_is_off():
    off = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True, linger=False)
    ok = [r for r in off["sessions"] if r["resume"]["available"]]
    assert ok and all(r["resume"]["note"] == st.LINGER_OFF_NOTE for r in ok) and off["linger"] is False
    on = st.sessions_payload(snapshot(), {"status": "ok", "sessions": []}, {}, folder_exists=lambda p: True, linger=True)
    assert all("note" not in r["resume"] for r in on["sessions"])
