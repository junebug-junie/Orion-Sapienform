"""Budget kind and trigger, and the UserPromptSubmit budget hook."""

from __future__ import annotations

import io
import json
import subprocess
import sys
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
    env = {"ORION_DEV_UNIVERSE_STATE": str(tmp_path / "state")}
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
    assert _run_hook(payload, {"ORION_DEV_UNIVERSE_STATE": str(state), "ORION_DEV_UNIVERSE_HANDOFF": "0"})[1] == ""
    assert _run_hook(payload, {"ORION_DEV_UNIVERSE_STATE": str(state), "CLAUDE_CODE_ENTRYPOINT": "sdk-cli"})[1] == ""
    state.mkdir()
    (state / "handoff.off").write_text("")
    assert _run_hook(payload, {"ORION_DEV_UNIVERSE_STATE": str(state)})[1] == ""
    (state / "handoff.off").unlink()
    assert _run_hook(payload, {"ORION_DEV_UNIVERSE_STATE": str(state)})[1] != ""
    t2 = tmp_path / "h.jsonl"
    _write(t2, [{**_user(str(i)), "entrypoint": "sdk-cli"} for i in range(9)])
    assert _run_hook({"session_id": "h", "transcript_path": str(t2)}, {"ORION_DEV_UNIVERSE_STATE": str(state)})[1] == ""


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
    env = {"ORION_DEV_UNIVERSE_STATE": str(tmp_path / "state")}
    start = time.monotonic()
    _run_hook(payload, env)
    assert time.monotonic() - start < 1.0
    _write(t, [_user("next")])
    start = time.monotonic()
    _run_hook(payload, env)
    assert time.monotonic() - start < 0.3
    st = json.loads((tmp_path / "state" / "budget" / "big.json").read_text())
    assert st["scan"]["prompts"] == 51
