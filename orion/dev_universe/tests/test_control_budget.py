"""Budget kind and trigger, and the UserPromptSubmit budget hook."""

from __future__ import annotations

import contextlib
import http.server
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
    _write(t, [_assistant(tokens=130_000)])
    scan2 = budget.scan_transcript(t, scan)
    assert scan2["prompts"] == 3 and scan2["offset"] > scan["offset"]
    ev = budget.evaluate(scan2, seat="prime", env={})
    assert ev["over"] and "context" in ev["reason"] and ev["context_share"] >= 0.6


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


def test_context_trigger_stays_fired_when_the_window_guess_flips_to_1m(tmp_path):
    t = tmp_path / "s.jsonl"
    _write(t, [_user("one"), _assistant(tokens=130_000)])  # 65% of an assumed 200,000
    scan = budget.scan_transcript(t)
    ev = budget.evaluate(scan, env={})
    assert ev["window"] == 200_000 and ev["over"] and ev["context_latched"]
    _write(t, [_user("two"), _assistant(tokens=210_000)])  # past 200,000: the guess becomes 1,000,000
    scan = budget.scan_transcript(t, scan)
    ev = budget.evaluate(scan, env={})
    assert ev["window"] == 1_000_000 and not ev["over"]  # without the latch it would go quiet
    ev = budget.evaluate(scan, env={}, context_latched=True)
    assert ev["over"] and "earlier" in ev["reason"] and ev["context_latched"]


def test_hook_keeps_the_context_trigger_fired_across_the_window_flip(tmp_path):
    t = tmp_path / "s.jsonl"
    payload = {"session_id": "flip", "transcript_path": str(t)}
    with _health_server() as url:
        env = _env(tmp_path / "state", url)
        _write(t, [_user("one"), _assistant(tokens=130_000)])
        out = _run_hook(payload, env)[1]  # prompt 2 of 5: under the prompt budget, over on context
        assert "context at 65% of 200,000" in out
        _write(t, [_user("two"), _assistant(tokens=210_000)])
        assert _run_hook(payload, env)[1] == ""  # prompt 3: the every-second-prompt rule, not the flip
        st = json.loads((tmp_path / "state" / "budget" / "flip.json").read_text())
        assert st["context_latched"] and st["last"]["window"] == 1_000_000 and st["last"]["over"]
        _write(t, [_user("three"), _assistant(tokens=211_000)])
        assert "context passed 60% earlier" in _run_hook(payload, env)[1]  # prompt 4: still fired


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
