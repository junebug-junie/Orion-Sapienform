"""Budget kind and trigger, and the budget hook (UserPromptSubmit and PostToolUse)."""

from __future__ import annotations

import contextlib
import fcntl
import http.server
import importlib.util
import io
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from orion.dev_universe.control import budget

REPO = Path(__file__).resolve().parents[3]
HOOK = REPO / "scripts" / "hooks" / "dev_universe_budget.py"
WT = "/mnt/scripts/Orion-Sapienform-foo"


def _user(text, **extra):
    return {"type": "user", "promptSource": "typed", "message": {"role": "user", "content": text}, **extra}


def _assistant(tokens=1000, model="claude-opus-5-5", edits=()):
    content = [{"type": "text", "text": "ok"}]
    content += [{"type": "tool_use", "name": "Edit", "id": f"tu{i}", "input": {"file_path": p}} for i, p in enumerate(edits)]
    return {"type": "assistant", "message": {"model": model, "content": content,
                                             "usage": {"input_tokens": 2, "cache_creation_input_tokens": tokens,
                                                       "cache_read_input_tokens": 0}}}


MANAGED_TMUX = "/tmp/tmux-1000/cc-main-0001,4242,0"


@contextlib.contextmanager
def _health_server(status=200):
    """A fake control plane that answers GET /health."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _dead_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def _installed(state: Path) -> Path:
    """A state folder as the control plane leaves it: it holds control.token."""
    state.mkdir(parents=True, exist_ok=True)
    (state / "control.token").write_text("t" * 40 + "\n")
    return state


def _env(state: Path, url: str, **extra) -> dict:
    """A hook environment that nudges: control plane installed and up, inside a cc-* tmux."""
    _installed(state)
    return {"ORION_DEV_UNIVERSE_STATE": str(state), "DU_CONTROL_URL": url, "TMUX": MANAGED_TMUX, **extra}


def _write(path: Path, records):
    with path.open("a") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_kind_from_edits():
    assert budget.classify_kind([]) == "unknown"
    assert budget.classify_kind([f"{WT}/docs/a.md", f"{WT}/orion/x.py"]) == "design"  # half is enough
    assert budget.classify_kind([f"{WT}/docs/a.md", f"{WT}/orion/x.py", f"{WT}/orion/y.py"]) == "build"
    assert budget.classify_kind([f"{WT}/README.md"]) == "build"  # .md outside docs/ is not design
    assert budget.classify_kind(["/home/x/.orion/dev-universe/handoff/l/1.md"]) == "unknown"  # outside the repo


def test_context_window():
    assert budget.context_window("claude-opus-5-5", {}) == 200_000
    assert budget.context_window("claude-opus-5-5[1m]", {}) == 1_000_000
    assert budget.context_window("claude-opus-5-5", {"DEV_UNIVERSE_CONTEXT_WINDOW": "500000"}) == 500_000
    # live transcripts never carry "[1m]": a session past 200k tokens must have the 1M window
    assert budget.context_window("claude-opus-5-5", {}, max_seen=267_097) == 1_000_000
    assert budget.context_window("claude-opus-5-5", {}, max_seen=150_000) == 200_000


def test_trigger_at_prompt_budget_and_context(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(edits=[f"{WT}/docs/spec.md"]), _user("two"), _assistant(),
               {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}},
               _user("meta", isMeta=True), _user("three"), _assistant()])
    scan = budget.scan_transcript(t)
    assert scan["prompts"] == 3
    ev = budget.evaluate(scan, env={})
    assert ev["kind"] == "design" and ev["budget"] == 4 and ev["prompts"] == 4 and ev["over"]
    ev = budget.evaluate(scan, seat="prime", env={})
    assert ev["kind"] == "prime" and not ev["over"]
    # incremental: only new lines are read
    _write(t, [_assistant(tokens=250_000)])
    scan2 = budget.scan_transcript(t, scan)
    assert scan2["prompts"] == 3 and scan2["offset"] > scan["offset"]
    ev = budget.evaluate(scan2, seat="prime", env={})
    assert ev["over"] and "context" in ev["reason"] and ev["context_share"] == 0.25


def test_build_budget_is_seven(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(5)] + [_assistant(edits=[f"{WT}/orion/a.py"])])
    ev = budget.evaluate(budget.scan_transcript(t), env={})
    assert ev["kind"] == "build" and ev["prompts"] == 6 and not ev["over"]


def test_nudge_repeats_every_second_prompt():
    assert budget.nudge_due(4, None)
    assert not budget.nudge_due(5, 4)
    assert budget.nudge_due(6, 4)
    assert not budget.nudge_due(7, 4)


def _run_hook(payload, env):
    from importlib import util
    spec = util.spec_from_file_location("du_budget_hook", HOOK)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = io.StringIO()
    rc = mod.main(stdin=io.StringIO(payload if isinstance(payload, str) else json.dumps(payload)), env=env, stdout=out)
    return rc, out.getvalue()


def test_hook_nudges_past_budget_then_every_second_prompt(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("a"), _assistant(), _user("b"), _assistant(), _user("c"), _assistant(), _user("d"), _assistant()])
    with _health_server() as url:
        _hook_nudge_sequence(t, _env(tmp_path / "state", url), tmp_path)


def _hook_nudge_sequence(t, env, tmp_path):
    payload = {"session_id": "abc-123", "transcript_path": str(t), "hook_event_name": "UserPromptSubmit"}
    rc, out = _run_hook(payload, env)  # prompt 5 of an unknown budget of 5
    assert rc == 0
    note = json.loads(out)["hookSpecificOutput"]
    assert note["hookEventName"] == "UserPromptSubmit" and "handoff new" in note["additionalContext"]
    assert "handoff submit" in note["additionalContext"]
    _write(t, [_user("e"), _assistant()])
    assert _run_hook(payload, env)[1] == ""  # prompt 6: quiet
    _write(t, [_user("f"), _assistant()])
    assert "additionalContext" in _run_hook(payload, env)[1]  # prompt 7: again
    st = json.loads((tmp_path / "state" / "budget" / "abc-123.json").read_text())
    assert st["first_nudge_at"] == 5 and st["nudges"] == 2


def test_hook_is_quiet_under_budget_and_when_switched_off(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(9)])
    state = tmp_path / "state"
    payload = {"session_id": "abc", "transcript_path": str(t)}
    with _health_server() as url:
        env = _env(state, url)
        assert _run_hook(payload, {**env, "ORION_DEV_UNIVERSE_HANDOFF": "0"})[1] == ""
        assert _run_hook(payload, {**env, "CLAUDE_CODE_ENTRYPOINT": "sdk-cli"})[1] == ""
        (state / "handoff.off").write_text("")
        assert _run_hook(payload, env)[1] == ""
        (state / "handoff.off").unlink()
        assert _run_hook(payload, env)[1] != ""
        t2 = tmp_path / "h.jsonl"
        _write(t2, [{**_user(str(i)), "entrypoint": "sdk-cli"} for i in range(9)])
        assert _run_hook({"session_id": "h", "transcript_path": str(t2)}, env)[1] == ""


def test_hook_does_nothing_without_a_control_token(tmp_path):
    """Before install (and in Orion's container) there is no control.token: no output, no state."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(9)])
    state = tmp_path / "state"
    with _health_server() as url:
        env = {"ORION_DEV_UNIVERSE_STATE": str(state), "DU_CONTROL_URL": url, "TMUX": MANAGED_TMUX}
        assert _run_hook({"session_id": "abc", "transcript_path": str(t)}, env) == (0, "")
    assert not state.exists()


def test_hook_nudges_only_inside_a_managed_cc_tmux(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(9)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        for i, tmux in enumerate((None, "", "/tmp/tmux-1000/default,1,0", "/tmp/tmux-1000/work,1,0",
                                  "/tmp/tmux-1000/cc-bad name,1,0", "/tmp/cc-x/default,1,0")):
            e = {k: v for k, v in env.items() if k != "TMUX"}
            if tmux is not None:
                e["TMUX"] = tmux
            assert _run_hook({"session_id": f"s{i}", "transcript_path": str(t)}, e)[1] == "", tmux
            st = json.loads((tmp_path / "state" / "budget" / f"s{i}.json").read_text())
            assert st["last"]["over"] and "first_nudge_at" not in st  # counted, never nudged
        for tmux in (MANAGED_TMUX, "/tmp/tmux-1000/cc-prime-00af,9,0"):
            assert "additionalContext" in _run_hook({"session_id": "m" + tmux[-5], "transcript_path": str(t)},
                                                    {**env, "TMUX": tmux})[1]


def test_hook_is_silent_when_the_control_plane_does_not_answer(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(9)])
    env = _env(tmp_path / "state", _dead_url())
    start = time.monotonic()
    assert _run_hook({"session_id": "abc", "transcript_path": str(t)}, env)[1] == ""
    assert time.monotonic() - start < 1.0  # connection refused is instant
    st = json.loads((tmp_path / "state" / "budget" / "abc.json").read_text())
    assert st["last"]["over"] and "first_nudge_at" not in st
    with _health_server(status=503) as url:
        assert _run_hook({"session_id": "abc", "transcript_path": str(t)}, {**env, "DU_CONTROL_URL": url})[1] == ""
    with _health_server() as url:  # it comes back: the next prompt nudges
        assert "additionalContext" in _run_hook({"session_id": "abc", "transcript_path": str(t)},
                                                {**env, "DU_CONTROL_URL": url})[1]


def test_context_limit_is_a_token_count_below_compaction(tmp_path):
    """Issue #5229: at 60% of a guessed window the limit jumped from 120,000 to 600,000 once a
    session passed 200,000, and a working session compacts before that (lowest seen: 363,988). Up to
    60,000 tokens went by between the note and the handoff, so the limit leaves that much room."""
    assert budget.CONTEXT_LIMIT_TOKENS + 60_000 < 363_988
    for tokens, over in ((160_000, False), (249_000, False), (250_000, True), (367_562, True)):
        t = tmp_path / f"{tokens}.jsonl"
        _write(t, [_user("one"), _assistant(tokens=tokens)])
        ev = budget.evaluate(budget.scan_transcript(t), env={})
        assert ev["over"] is over and ev["context_latched"] is over, tokens


def test_hook_keeps_the_context_trigger_fired_across_a_compaction(tmp_path):
    t = tmp_path / "s.jsonl"
    payload = {"session_id": "latch", "transcript_path": str(t)}
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        _write(t, [_user("one"), _assistant(tokens=260_000)])
        assert "context at 260,002 tokens" in _run_hook(payload, env)[1]  # prompt 2 of 5: over on context
        _write(t, [_user("two"), _assistant(tokens=50_000)])
        assert _run_hook(payload, env)[1] == ""  # prompt 3: the every-second-prompt rule
        _write(t, [_user("three"), _assistant(tokens=51_000)])
        assert "context passed 250,000 tokens earlier (now 51,002)" in _run_hook(payload, env)[1]


# ----- issue #5229: a session that works for hours between prompts -----

def _tool(t, sid="solo", **extra):
    return {"session_id": sid, "transcript_path": str(t), "hook_event_name": "PostToolUse", "tool_name": "Bash", **extra}


def test_long_run_with_no_typing_is_told_before_its_first_compaction(tmp_path):
    """The shape of session c73b8038: one typed prompt, then tool calls until it compacted at 367,562."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user("build it")])
    told = []
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        for tokens in range(60_000, 367_000, 5_000):
            _write(t, [_assistant(tokens=tokens, edits=[f"{WT}/orion/a.py"])])
            out = _run_hook(_tool(t), env)[1]
            if out:
                note = json.loads(out)["hookSpecificOutput"]
                assert note["hookEventName"] == "PostToolUse" and "handoff submit" in note["additionalContext"]
                told.append(tokens)
        assert told == [250_000, 270_000, 290_000, 310_000, 330_000, 350_000]  # once, then each 20,000 tokens
        _write(t, [_assistant(tokens=40_000)])  # compacted anyway: the note may be gone, so say it again
        assert "earlier" in _run_hook(_tool(t), env)[1]
        (tmp_path / "state" / "budget" / "solo.handed_off").write_text("sp-1")
        _write(t, [_assistant(tokens=280_000)])
        assert _run_hook(_tool(t), env)[1] == ""  # its handoff went through


def test_tool_calls_never_fire_the_prompt_budget(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(9)] + [_assistant()])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        assert _run_hook(_tool(t), env)[1] == ""
        st = json.loads((tmp_path / "state" / "budget" / "solo.json").read_text())
        assert st["last"]["prompts"] == 9  # nothing pending
        assert "prompt 10" in _run_hook({**_tool(t), "hook_event_name": "UserPromptSubmit"}, env)[1]


def test_a_latch_from_the_old_limit_does_not_fire(tmp_path):
    """State files written before issue #5229 hold a latch that fired at 120,000 tokens."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=125_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        _run_hook(_tool(t), env)
        path = tmp_path / "state" / "budget" / "solo.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "context_latched": True}))
        assert _run_hook(_tool(t), env)[1] == ""
        assert json.loads(path.read_text())["context_latched"] is False
        _write(t, [_assistant(tokens=255_000)])
        assert "context at 255,002" in _run_hook(_tool(t), env)[1]


def test_a_large_tool_response_is_still_checked(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        assert _run_hook(_tool(t, tool_response="x" * 2_000_000), env)[1] != ""


def _hook_module():
    spec = importlib.util.spec_from_file_location("dev_universe_budget_hook", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_payload_over_the_read_limit_leaves_one_line(tmp_path, monkeypatch):
    """Orion review of PR #5238: the check is skipped, and that must not be silent."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    hook = _hook_module()
    monkeypatch.setattr(hook, "STDIN_LIMIT", 5_000)
    env = _env(tmp_path / "state", _dead_url())
    out = io.StringIO()
    payload = json.dumps(_tool(t, tool_response="secret" * 2_000))
    assert hook.main(stdin=io.StringIO(payload), env=env, stdout=out) == 0 and out.getvalue() == ""
    lines = (tmp_path / "state" / "budget" / "hook_errors.log").read_text().splitlines()
    assert len(lines) == 1 and "payload=5000 chars (cut at the read limit)" in lines[0]
    assert "secret" not in lines[0]
    # With no control plane installed the hook leaves nothing behind, errors included.
    hook.main(stdin=io.StringIO("not json"), env={"ORION_DEV_UNIVERSE_STATE": str(tmp_path / "none")}, stdout=out)
    assert not (tmp_path / "none").exists()


def test_the_error_log_rotates_and_keeps_recording(tmp_path, monkeypatch):
    hook = _hook_module()
    monkeypatch.setattr(hook, "ERROR_LOG_LIMIT", 10)
    env = _env(tmp_path / "state", _dead_url())
    for _ in range(2):
        hook.main(stdin=io.StringIO("not json"), env=env, stdout=io.StringIO())
    folder = tmp_path / "state" / "budget"
    assert all("JSONDecodeError" in (folder / n).read_text() for n in ("hook_errors.log", "hook_errors.log.1"))


def test_a_busy_rotation_still_records_the_line(tmp_path, monkeypatch):
    hook = _hook_module()
    monkeypatch.setattr(hook, "ERROR_LOG_LIMIT", 10)
    env = _env(tmp_path / "state", _dead_url())
    hook.main(stdin=io.StringIO("not json"), env=env, stdout=io.StringIO())
    folder = tmp_path / "state" / "budget"
    with (folder / "hook_errors.lock").open("w") as held:  # another process is rotating
        fcntl.flock(held, fcntl.LOCK_EX)
        hook.main(stdin=io.StringIO("not json"), env=env, stdout=io.StringIO())
    assert len((folder / "hook_errors.log").read_text().splitlines()) == 2
    assert not (folder / "hook_errors.log.1").exists()


def _reply_without_usage():
    reply = _assistant()
    del reply["message"]["usage"]
    return reply


def test_replies_without_token_counts_are_logged_once(tmp_path):
    """Also when the session had a good count first, and then the counts stopped."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=50_000), _reply_without_usage(), _reply_without_usage()])
    env = _env(tmp_path / "state", _dead_url())
    log = tmp_path / "state" / "budget" / "hook_errors.log"
    _run_hook(_tool(t), env)
    assert not log.exists()  # two odd replies are not a changed format
    for _ in range(2):
        _write(t, [_reply_without_usage()])
        _run_hook(_tool(t), env)
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and "LookupError" in lines[0]


def test_replies_with_all_zero_counts_are_not_a_blind_check(tmp_path):
    """Claude Code writes some replies under a real model name with every count at zero."""
    t = tmp_path / "s.jsonl"
    zero = _assistant(tokens=0)
    zero["message"]["usage"]["input_tokens"] = 0
    _write(t, [_user("one")] + [zero] * 5)
    _run_hook(_tool(t), _env(tmp_path / "state", _dead_url()))
    assert (tmp_path / "state" / "budget" / "solo.json").exists()
    assert not (tmp_path / "state" / "budget" / "hook_errors.log").exists()


def test_no_work_for_orions_turns_or_for_a_tool_call_that_can_never_be_told(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        assert _run_hook(_tool(t), {**env, "ORION_FCC_SUBPROCESS": "1"})[1] == ""
        assert _run_hook(_tool(t), {k: v for k, v in env.items() if k != "TMUX"})[1] == ""
        assert not (tmp_path / "state" / "budget").exists()


def test_a_lost_state_file_does_not_cancel_the_trigger(tmp_path):
    """Orion review of PR #5238: the transcript keeps its lines from before a compaction."""
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000), _assistant(tokens=40_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        assert "context passed 250,000 tokens earlier (now 40,002)" in _run_hook(_tool(t), env)[1]
        (tmp_path / "state" / "budget" / "solo.json").unlink()
        assert "earlier" in _run_hook(_tool(t), env)[1]


def test_a_shrunk_transcript_keeps_the_highest_context_seen(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _user("two"), _assistant(tokens=260_000)])
    scan = budget.scan_transcript(t)
    t.write_text("")
    _write(t, [_user("one"), _assistant(tokens=40_000)])
    again = budget.scan_transcript(t, scan)
    assert (again["prompts"], again["context_tokens"], again["max_context_tokens"]) == (1, 40_002, 260_002)
    assert budget.evaluate(again, env={})["context_latched"] is True


def test_a_subagents_tool_call_is_not_told_to_hand_off(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        assert _run_hook(_tool(t, agent_id="a1", agent_type="Explore"), env)[1] == ""
        assert _run_hook(_tool(t), env)[1] != ""  # the session itself still is


def test_parallel_tool_calls_give_one_note(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    with _health_server() as url:
        env = {**_env(tmp_path / "state", url), "PATH": "/usr/bin:/bin"}
        ps = [subprocess.Popen([sys.executable, str(HOOK)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, env=env) for _ in range(6)]
        for p in ps:
            p.stdin.write(json.dumps(_tool(t)))
            p.stdin.close()
        outs = [p.stdout.read() for p in ps]
        assert all(p.wait(timeout=20) == 0 for p in ps)
    assert sum("additionalContext" in o for o in outs) == 1
    assert json.loads((tmp_path / "state" / "budget" / "solo.json").read_text())["nudges"] == 1


def test_a_tool_call_that_finds_the_lock_held_leaves_at_once(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=260_000)])
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        folder = tmp_path / "state" / "budget"
        folder.mkdir()
        with (folder / "solo.lock").open("w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            start = time.monotonic()
            assert _run_hook(_tool(t), env) == (0, "")
            assert time.monotonic() - start < 1.0
            assert not (folder / "solo.json").exists()  # it read and wrote nothing
        assert "additionalContext" in _run_hook(_tool(t), env)[1]  # free again: the next call says it


def test_settings_run_the_hook_on_prompts_and_after_every_tool():
    hooks = json.loads((REPO / ".claude" / "settings.json").read_text())["hooks"]
    for event in ("UserPromptSubmit", "PostToolUse"):
        assert any("dev_universe_budget.py" in h["command"] for g in hooks[event]
                   if g.get("matcher") in (None, "", "*") for h in g["hooks"]), event


def test_hook_scripts_exit_zero_on_garbage(tmp_path):
    env = {"ORION_DEV_UNIVERSE_STATE": str(tmp_path), "PATH": "/usr/bin:/bin"}
    for name in ("dev_universe_budget.py", "dev_universe_edit_log.py", "dev_universe_poke.py"):
        for data in ("not json", "[1,2]", '{"session_id": 5, "transcript_path": null}', ""):
            p = subprocess.run([sys.executable, str(REPO / "scripts" / "hooks" / name)], input=data, text=True,
                               capture_output=True, timeout=20, env={**env, "ORION_DEV_UNIVERSE_SPAWN": "sp-abcdef123456"})
            assert p.returncode == 0 and p.stdout == "", (name, data, p.stdout, p.stderr)


def test_hook_is_fast_on_a_large_transcript(tmp_path):
    t = tmp_path / "big.jsonl"
    blob = "x" * 20_000
    recs = []
    for i in range(2500):  # about 50 MB of tool results plus prompts
        recs.append(_user(f"p{i}") if i % 50 == 0 else
                    {"type": "user", "message": {"content": [{"type": "tool_result", "content": blob}]}})
    _write(t, recs)
    payload = {"session_id": "big", "transcript_path": str(t)}
    env = {"ORION_DEV_UNIVERSE_STATE": str(_installed(tmp_path / "state"))}
    start = time.monotonic()
    _run_hook(payload, env)
    assert time.monotonic() - start < 1.0
    _write(t, [_user("next")])
    start = time.monotonic()
    _run_hook(payload, env)
    assert time.monotonic() - start < 0.3
    st = json.loads((tmp_path / "state" / "budget" / "big.json").read_text())
    assert st["scan"]["prompts"] == 51


# ----- Orion review round 2 (PR #4807): text the control plane typed is not a prompt ------

def test_every_text_the_control_plane_types_is_machine_typed():
    from orion.dev_universe.control import server as S
    # The builders server.py itself types with, not restated literals (Orion review round 3).
    for text in (S.handoff_prompt("lin-1", "/x/1.md"), S.PRIME_FIRST_PROMPT,
                 S.ping_line("same_file"), S.from_line("prime", "cmd-1", "look at PR 1")):
        assert budget.machine_typed(text), text
    assert not budget.machine_typed("fix the flaky test") and not budget.machine_typed(None)


def test_pings_and_first_prompts_are_not_counted(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("You are continuing lineage lin-1 after a handoff. Read your handoff page first: /x"),
               _assistant(), _user("[flag blocked] run: scripts/universe digest"), _assistant(),
               _user("[from juniper, command c1] hi"), _assistant(), _user("real one"), _assistant()])
    scan = budget.scan_transcript(t)
    assert scan["prompts"] == 1 and scan["machine_prompts"] == 3


def test_hook_does_not_count_a_ping_being_submitted(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user(str(i)) for i in range(3)])  # 3 typed; the 4th pending would be 4 of 5
    payload = {"session_id": "ping", "transcript_path": str(t), "prompt": "[flag same_file] run: scripts/universe digest"}
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        _run_hook(payload, env)
        st = json.loads((tmp_path / "state" / "budget" / "ping.json").read_text())
        assert st["last"]["prompts"] == 3
        _run_hook({**payload, "prompt": "a real question"}, env)
        st = json.loads((tmp_path / "state" / "budget" / "ping.json").read_text())
        assert st["last"]["prompts"] == 4
