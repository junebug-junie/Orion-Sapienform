"""scripts/universe touched: which open terminals Juniper last typed in, and when."""

from __future__ import annotations

import io
import json

import pytest

from orion.dev_universe import touched
from orion.dev_universe.control import cli

NOW = 1_800_000_000.0
DAY = 86400.0


def _history(path, *rows):
    path.write_text("".join(json.dumps({"display": text, "timestamp": (NOW - days * DAY) * 1000, "sessionId": sid,
                                        "project": "/r", "pastedContents": {}}) + "\n" for sid, days, text in rows))
    return path


def _world(tmp_path, agents, panes):
    """A runner that answers `claude agents` and one pane per fake cc-* socket."""
    socks = tmp_path / "socks"
    socks.mkdir()
    for name in panes:
        (socks / name).touch()

    def run(cmd):
        if cmd[0] == "claude":
            if isinstance(agents, Exception):
                raise agents
            return json.dumps(agents)
        return f"{panes[cmd[2]]}\t0\n"

    return run, socks


def _agent(sid, pid, status="idle", days=30.0):
    return {"sessionId": sid, "pid": pid, "kind": "interactive", "status": status, "name": f"title {sid}",
            "cwd": "/r", "startedAt": (NOW - days * DAY) * 1000}


def _report(tmp_path, run, socks, hist, **kw):
    kw.setdefault("args_of", lambda pid: ())
    kw.setdefault("sessions_dir", tmp_path / "sessions")
    return json.loads(touched.report(tmp_path, kw.pop("days", 5), as_json=True, history=hist, run=run,
                                     socket_dir=socks, now=NOW, **kw))


def _names(groups):
    return {k: [r["tmux"] for r in groups[k]] for k in ("recent", "old", "never", "unsure") if k != "unsure" or groups[k]}


def test_open_terminals_are_grouped_by_her_last_prompt(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1), _agent("b", 2), _agent("c", 3), _agent("d", 4)],
                        {"cc-a": 1, "cc-b": 2, "cc-c": 3, "cc-d": 4})
    hist = _history(tmp_path / "h", ("a", 9, "old one"), ("a", 4.9, "yes"), ("b", 5.1, "yes"), ("c", 1, "go"),
                    ("gone", 1, "a session with no terminal"))
    got = _report(tmp_path, run, socks, hist)
    assert _names(got) == {"recent": ["cc-c", "cc-a"], "old": ["cc-b"], "never": ["cc-d"]}
    assert got["recent"][1]["last_text"] == "yes"
    assert _names(_report(tmp_path, run, socks, hist, days=6))["recent"] == ["cc-c", "cc-a", "cc-b"]


def test_text_a_machine_typed_is_not_a_touch(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1), _agent("b", 2)], {"cc-a": 1, "cc-b": 2})
    hist = _history(tmp_path / "h", ("a", 8, "yes"), ("a", 1, "[from prime, command x] merged"),
                    ("b", 1, "You are continuing lineage 1234 after a handoff."))
    assert _names(_report(tmp_path, run, socks, hist)) == {"recent": [], "old": ["cc-a"], "never": ["cc-b"]}


def test_a_prompt_from_the_command_line_is_not_a_touch(tmp_path):
    brief = "Juniper asked for this session.\nRead the brief."
    run, socks = _world(tmp_path, [_agent("a", 1), _agent("b", 2)], {"cc-a": 1, "cc-b": 2})
    hist = _history(tmp_path / "h", ("a", 1, brief), ("b", 2, brief), ("b", 1, "ok go"))
    got = _report(tmp_path, run, socks, hist, args_of=lambda pid: ("claude", "--", brief))
    assert _names(got) == {"recent": ["cc-b"], "old": [], "never": ["cc-a"]}


def test_launch_args_reads_a_real_process_and_survives_a_dead_one():
    import os
    assert any("pytest" in a or "python" in a for a in touched.launch_args(os.getpid()))
    assert touched.launch_args(2**30) == ()


def test_a_terminal_whose_claude_ended_is_still_listed(tmp_path):
    run, socks = _world(tmp_path, [], {"cc-a": 1})
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-a.txt").write_text("ended_at=x\nstatus=0\nsession=a\ncwd=/r\n")
    got = _report(tmp_path, run, socks, _history(tmp_path / "h", ("a", 7, "exit")))
    assert _names(got)["old"] == ["cc-a"] and got["old"][0]["state"] == "ended"


def test_without_claudes_live_list_the_saved_id_is_used_and_the_gap_is_said(tmp_path):
    run, socks = _world(tmp_path, RuntimeError("no claude"), {"cc-a": 1})
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-a.live").write_text("session=a\ncwd=/r\n")
    hist = _history(tmp_path / "h", ("a", 1, "yes"))
    out = touched.report(tmp_path, 5, history=hist, run=run, socket_dir=socks, sessions_dir=tmp_path / "sessions", args_of=lambda pid: (),
                         now=NOW)
    assert "no claude" in out and "unknown  cc cc-a" in out


FULL = "ee4cdd70-2e13-4298-b80f-30988aeceb76"


def test_a_session_parked_in_the_background_keeps_her_touches(tmp_path):
    """cc-past-daydream-pictures-c48f, 2026-12-30: her prompts were under the parked job's id."""
    run, socks = _world(tmp_path, [{**_agent(FULL, 99), "kind": "background"}], {"cc-a": 1, "cc-b": 2})
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "1.json").write_text(json.dumps({"sessionId": "old", "parkedJobId": FULL[:8]}))
    hist = _history(tmp_path / "h", (FULL, 4, "yes"))
    got = _report(tmp_path, run, socks, hist, args_of=lambda pid: ("claude", "attach", FULL[:8]) if pid == 2 else ())
    assert sorted(_names(got)["recent"]) == ["cc-a", "cc-b"] and not got["never"] and not got["unsure"]
    assert got["recent"][0]["state"] == "idle"
    assert got["recent"][0]["same_session"] == [got["recent"][1]["tmux"]]


def test_a_terminal_with_no_known_session_is_unsure_not_never(tmp_path):
    run, socks = _world(tmp_path, [], {"cc-a": 1})
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "1.json").write_text("")  # cc-main-86d6: a running Claude with an empty file
    hist = _history(tmp_path / "h", ("x", 1, "yes"))
    assert _names(_report(tmp_path, run, socks, hist)) == {"recent": [], "old": [], "never": [], "unsure": ["cc-a"]}
    out = touched.report(tmp_path, 5, orphans=True, history=hist, run=run, socket_dir=socks, args_of=lambda pid: (),
                         sessions_dir=tmp_path / "sessions", now=NOW)
    assert "started ?  unknown  cc cc-a" in out.split("look before you close one:")[1]


def test_a_touch_from_before_clear_counts(tmp_path):
    run, socks = _world(tmp_path, [_agent("new", 1)], {"cc-a": 1})
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-a.live").write_text("session=new\ncwd=/r\nwas=first\nwas=old\n")
    got = _report(tmp_path, run, socks, _history(tmp_path / "h", ("first", 9, "hi"), ("old", 1, "/clear")))
    assert _names(got)["recent"] == ["cc-a"]


def test_a_half_written_line_is_skipped_but_a_missing_ledger_is_an_error(tmp_path):
    hist = _history(tmp_path / "h", ("a", 1, "yes"))
    hist.write_text(hist.read_text() + '{"display": "cut of')
    assert touched.read_ledger(hist, NOW) == ([("a", NOW - DAY, "yes")], {"lines": 2, "unreadable": 1, "newest_at": NOW - DAY})
    with pytest.raises(OSError):  # an empty answer would call every terminal an orphan
        touched.read_ledger(tmp_path / "missing", NOW)


def test_a_server_that_does_not_answer_is_named_and_a_dead_socket_is_not(tmp_path):
    import subprocess
    base, socks = _world(tmp_path, [_agent("a", 1)], {"cc-a": 1, "cc-dead": 2, "cc-hung": 3})
    reads = []

    def run(cmd):
        if cmd[0] == "tmux":
            reads.append(cmd[2])
        if "cc-dead" in cmd:
            raise RuntimeError("no server running on /tmp/tmux-1000/cc-dead")
        if "cc-hung" in cmd:
            raise subprocess.TimeoutExpired(cmd, 15)
        return base(cmd)

    hist = _history(tmp_path / "h", ("a", 1, "yes"))
    assert _report(tmp_path, run, socks, hist)["not_answering"] == {"cc-hung": "timed out"}
    assert sorted(reads) == ["cc-a", "cc-dead", "cc-hung"]  # each server is asked once
    for orphans in (False, True):
        out = touched.report(tmp_path, 5, orphans=orphans, history=hist, run=run, socket_dir=socks,
                             sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
        assert "1 terminals did not answer" in out and "cc cc-hung (timed out)" in out and "cc-dead" not in out


def test_a_short_id_that_fits_two_sessions_is_unsure_not_a_guess(tmp_path):
    other = FULL[:8] + "-0000-4298-b80f-30988aeceb76"
    run, socks = _world(tmp_path, [], {"cc-a": 1})
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "1.json").write_text(json.dumps({"parkedJobId": FULL[:8]}))
    hist = _history(tmp_path / "h", (FULL, 4, "yes"), (other, 1, "no"))
    got = _report(tmp_path, run, socks, hist)
    assert _names(got)["unsure"] == ["cc-a"] and not got["recent"]


def test_a_changed_ledger_format_is_an_error_or_is_said(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1)], {"cc-a": 1})
    new = "".join(json.dumps({"prompt": "hi", "time": "2026-12-30", "session": "a"}) + "\n" for _ in range(3))
    hist = tmp_path / "h"
    kw = dict(history=hist, run=run, socket_dir=socks, sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    for text in (new, ""):
        hist.write_text(text)
        with pytest.raises(ValueError, match="changed its format"):
            touched.report(tmp_path, 5, **kw)
    _history(hist, ("a", 9, "before the change"))
    hist.write_text(hist.read_text() + new)
    assert "3 of 4 ledger lines could not be read" in touched.report(tmp_path, 5, **kw)


@pytest.mark.parametrize("scale", [1 / 1000, 1000])
def test_a_changed_time_unit_is_not_read_as_an_old_or_future_touch(tmp_path, scale):
    run, socks = _world(tmp_path, [_agent("a", 1)], {"cc-a": 1})
    hist = tmp_path / "h"
    kw = dict(history=hist, run=run, socket_dir=socks, sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    new = "".join(json.dumps({"display": "hi", "timestamp": NOW * 1000 * scale, "sessionId": "a"}) + "\n" for _ in "ab")
    hist.write_text(new)
    with pytest.raises(ValueError, match="changed its format"):
        touched.report(tmp_path, 5, **kw)
    _history(hist, ("a", 9, "before the change"))
    hist.write_text(hist.read_text() + new)
    assert "2 of 3 ledger lines could not be read" in touched.report(tmp_path, 5, **kw)


def test_a_claude_that_is_not_the_panes_own_process_is_unsure_not_never(tmp_path):
    """The pane is a shell (1) and Claude runs under it (50): nothing ties the two together."""
    run, socks = _world(tmp_path, [_agent("a", 50)], {"cc-a": 1})
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "50.json").write_text(json.dumps({"sessionId": "a"}))
    brief = "Juniper asked for this session."
    hist = _history(tmp_path / "h", ("a", 1, brief))
    got = _report(tmp_path, run, socks, hist, args_of=lambda pid: ("claude", brief) if pid == 50 else ("bash",))
    assert _names(got) == {"recent": [], "old": [], "never": [], "unsure": ["cc-a"]}


def test_the_clear_caveat_counts_only_terminals_with_an_older_tracker(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1), _agent("b", 2)], {"cc-a": 1, "cc-b": 2})
    (tmp_path / "ended").mkdir()
    (tmp_path / "ended" / "cc-a.live").write_text("session=a\ncwd=/r\nkeeps=was\n")
    old = tmp_path / "ended" / "cc-b.live"
    old.write_text("session=b\ncwd=/r\n")
    kw = dict(orphans=True, history=_history(tmp_path / "h", ("x", 1, "yes")), run=run, socket_dir=socks,
              sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    assert "In 1 of them a /clear is not tracked" in touched.report(tmp_path, 5, **kw)
    plain = touched.report(tmp_path, 5, **{**kw, "orphans": False})
    assert "2 you never typed in (1 of them can be ones you used and then cleared with /clear), 0 that" in plain
    old.write_text("session=b\ncwd=/r\nkeeps=was\n")
    assert "/clear" not in touched.report(tmp_path, 5, **kw)
    assert "/clear" not in touched.report(tmp_path, 5, **{**kw, "orphans": False})


def test_the_age_of_the_ledger_is_always_said(tmp_path):
    """A ledger that stopped keeps its format, so nothing else shows that every time is stale."""
    run, socks = _world(tmp_path, [_agent("a", 1)], {"cc-a": 1})
    hist = _history(tmp_path / "h", ("gone", 3, "[from prime] x"), ("a", 9, "yes"))
    for orphans in (False, True):
        out = touched.report(tmp_path, 5, orphans=orphans, history=hist, run=run, socket_dir=socks,
                             sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
        assert "Newest prompt in the ledger, from any session: 3.0d ago" in out
    assert _report(tmp_path, run, socks, hist)["ledger"]["newest_at"] == NOW - 3 * DAY


def test_skipped_prompts_are_counted_out_loud(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1)], {"cc-a": 1})
    hist = _history(tmp_path / "h", ("a", 3, "the brief"), ("a", 2, "[from prime] x"), ("a", 1, "[flag y"))
    kw = dict(history=hist, run=run, socket_dir=socks, sessions_dir=tmp_path / "sessions",
              args_of=lambda pid: ("claude", "the brief"), now=NOW)
    assert json.loads(touched.report(tmp_path, 5, as_json=True, **kw))["ledger"] == {
        "lines": 3, "unreadable": 0, "newest_at": NOW - DAY, "machine": 2, "launch": 1}
    assert "2 prompts that start like the control plane's, 1 on the command line" in touched.report(tmp_path, 5, orphans=True, **kw)


def test_the_text_names_the_command_that_opens_each_one(tmp_path):
    run, socks = _world(tmp_path, [_agent("a", 1), _agent("b", 2, "busy", days=2)], {"cc-a": 1, "cc-b": 2})
    hist = _history(tmp_path / "h", ("a", 1, "line one\nline\x1b[31m two"))
    kw = dict(history=hist, run=run, socket_dir=socks, sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    out = touched.report(tmp_path, 5, **kw)
    assert "1.0d  idle     cc cc-a  title a" in out and "line one line[31m two" in out
    assert "cc cc-b" not in out and "1 you never typed in" in out and "--orphans" in out
    orphans = touched.report(tmp_path, 5, orphans=True, **kw)
    assert "started 2.0d  busy     cc cc-b" in orphans and "cc cc-a" not in orphans


def test_cli_needs_no_session_and_no_control_plane(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    seen = {}
    monkeypatch.setattr(touched, "report", lambda state, days, **kw: seen.update(state=state, days=days, **kw) or "LIST")
    out = io.StringIO()
    assert cli.run(["touched", "--days", "2", "--orphans"], env={}, out=out) == 0
    assert out.getvalue() == "LIST\n" and seen["days"] == 2 and seen["orphans"] and seen["state"] == tmp_path
    assert cli.run(["touched", "--days", "0"], env={}, out=out) == 1
    assert "more than 0" in capsys.readouterr().err
