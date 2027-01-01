from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from orion.common_ground.fence import Fence, fence_exec_ctx, their_lines, turn_listener
from orion.common_ground.producers import FULL_CONTEXT_DOORS
from orion.harness import fcc_motor
from orion.schemas.listener import ListenerV1, decide_listener, is_fenced, juniper_alone

REPO = Path(__file__).resolve().parents[3]
A, B = "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427", "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca428"


@pytest.mark.parametrize("speaker, hearers, kind", [
    ("juniper", [], "juniper"), ("juniper", ["orion", "juniper"], "juniper"), (A, [], "someone"), ("reddit:somebody", [], "someone"),
    (A, ["orion", A], "someone"), ("juniper", [A], "several"), (A, [B], "several"),
    # The one nobody knows hears it too.
    ("unknown", [], "unknown"), ("juniper", ["unknown"], "unknown"), (A, [None], "unknown"), (None, [], "unknown"), ("", [], "unknown"),
    ("orion", [], "unknown"), ("a name", [], "unknown"), ("Juniper", [], "unknown"), ("person-", [], "unknown")])
def test_who_is_listening(speaker, hearers, kind):
    assert decide_listener(speaker=speaker, hearers=hearers).kind == kind


def test_public_is_only_ever_said_by_a_door():
    assert decide_listener(speaker="juniper", public=True) == ListenerV1(kind="public")


@pytest.mark.parametrize("origin", ["juniper", "orion"])
def test_junipers_and_orions_own_turns_are_never_fenced(origin):
    assert turn_listener(None, utterance_origin=origin, fence_on=True) is None
    assert turn_listener(juniper_alone(), utterance_origin=None, fence_on=True) is None


def test_a_door_that_says_nothing_is_unknown_and_not_juniper():
    assert turn_listener(None, utterance_origin=None, fence_on=True) == ListenerV1(kind="unknown")
    assert turn_listener(None, utterance_origin="guest", fence_on=True) == ListenerV1(kind="unknown")


def test_juniper_speaking_with_somebody_there_is_fenced():
    there = decide_listener(speaker="juniper", hearers=[A])
    assert turn_listener(there, utterance_origin="juniper", fence_on=True) is there and is_fenced(there)


def test_switch_off_and_the_named_door_are_not_fenced():
    assert turn_listener(ListenerV1(kind="unknown"), utterance_origin=None, fence_on=False) is None
    assert FULL_CONTEXT_DOORS == {"callsyne"}
    assert turn_listener(ListenerV1(kind="public"), utterance_origin=None, door="callsyne", fence_on=True) is None
    assert is_fenced(turn_listener(None, utterance_origin=None, door="somewhere", fence_on=True))


def test_what_no_list_names_is_dropped_and_counted(caplog):
    fence = Fence(ListenerV1(kind="someone", people=[A]), "stance", "c-1")
    assert fence.mapping("stance", {"new_block": "words", "mind_coloring": {"a": 1}, "user_message": "hi", "autonomy_slice": None}) == {
        "new_block": "", "mind_coloring": {}, "user_message": "hi", "autonomy_slice": None}
    with caplog.at_level(logging.INFO, logger="orion.common_ground.fence"):
        fence.log()
    assert "gate=stance listener=someone dropped=mind_reading:1,unlisted:stance:new_block:1" in caplog.text


def rows():
    at = datetime(2026, 12, 30, tzinfo=timezone.utc)
    return [{"speaker": s, "door": "reddit", "speaker_basis": "session", "prompt": f"from {s}", "response": f"to {s}", "created_at": at}
            for s in (A, "reddit:somebody", "juniper", "unknown", None, B)]


def test_somebody_gets_back_only_what_they_were_part_of():
    someone = ListenerV1(kind="someone", people=[A])
    assert [t.content for t in their_lines(rows(), someone, limit=10)] == [f"from {A}", f"to {A}"]
    both = their_lines(rows(), someone, stored_ids=lambda person: ["reddit:somebody"], limit=10)
    assert [t.content for t in both] == [f"from {A}", f"to {A}", "from reddit:somebody", "to reddit:somebody"]
    assert [t.content for t in their_lines(rows(), someone, limit=1)] == [f"to {A}"]


def test_a_reply_that_was_given_to_juniper_about_them_is_not_given_back():
    """A letter Juniper pasted, or a guest's words answered on her page: the words are theirs, the answer was hers."""
    someone, (row,) = ListenerV1(kind="someone", people=[A]), rows()[:1]
    for given_to_juniper in ({"door": "hub"}, {"door": None}, {"speaker_basis": "carrier_said"}):
        assert [t.content for t in their_lines([{**row, **given_to_juniper}], someone, limit=10)] == [f"from {A}"]


def test_the_listener_says_what_it_means():
    for bad in ({"kind": "juniper", "people": ["juniper", A]}, {"kind": "juniper", "people": [A]}, {"kind": "juniper", "people": ["unknown"]},
                {"kind": "someone"}, {"kind": "someone", "people": ["juniper"]}, {"kind": "someone", "people": [A, B]}):
        with pytest.raises(ValidationError):
            ListenerV1(**bad)


@pytest.mark.parametrize("kind", ["several", "unknown", "public"])
def test_nobody_else_gets_any(kind):
    assert their_lines(rows(), ListenerV1(kind=kind, people=[A, B] if kind == "several" else []), limit=10) == []


def test_cortex_exec_does_not_touch_a_turn_without_a_listener():
    for ctx in ({"recall": {"enabled": True}}, {"listener": juniper_alone().model_dump(), "mind_coloring": {"a": 1}}):
        before = dict(ctx)
        assert fence_exec_ctx(ctx) is False and ctx == before


def test_the_cli_of_a_fenced_turn_has_nothing(monkeypatch, tmp_path):
    kwargs = dict(claude_bin="claude", model_id="m", prompt="p", correlation_id="c-1")
    argv = fcc_motor.build_claude_argv(**kwargs, no_tools=True)
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == "" and "--strict-mcp-config" in argv
    assert "--mcp-config" not in argv and "--append-system-prompt" not in argv
    assert "--tools" not in fcc_motor.build_claude_argv(**kwargs)
    env = fcc_motor._build_subprocess_env(fcc_server_url="http://x", auth_token="t", fcc_env=None, no_tools=True)
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and env["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] == "1"
    assert "--no-session-persistence" in argv and "--no-session-persistence" not in fcc_motor.build_claude_argv(**kwargs)
    assert "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS" not in fcc_motor._build_subprocess_env(fcc_server_url="http://x", auth_token="t", fcc_env=None)


@pytest.mark.asyncio
async def test_a_fenced_turn_starts_its_own_process_without_servers_credentials_or_resume(monkeypatch):
    started: dict = {}

    class IO:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            started["env"], started["cwd"] = kwargs["env"], kwargs["cwd"]
            started["empty"] = not list(Path(kwargs["cwd"]).iterdir())

    def never(*a, **k):
        raise AssertionError("not for a fenced turn")

    monkeypatch.setattr(fcc_motor, "load_fcc_env", lambda path: {"MODEL_SONNET": "llamacpp/chat", "ORION_CURIOSITY_PG_DSN": "secret"})
    monkeypatch.setattr(fcc_motor, "label_to_claude_model_id", lambda label, env: "m")
    monkeypatch.setattr(fcc_motor, "probe_route_runtime", _none_pair)
    monkeypatch.setattr(fcc_motor, "_preflight_fcc_server", lambda url: None)
    monkeypatch.setattr(fcc_motor, "_acquire_warm_turn", never)
    monkeypatch.setattr(fcc_motor, "_maybe_render_mcp_config", never)
    monkeypatch.setattr(fcc_motor, "_resume_held_final", never)
    monkeypatch.setattr(fcc_motor, "_SpawnTurnIO", IO)

    async def drive(*, io, **kwargs):
        started["argv"] = io.argv
        yield {"type": "final", "llm_response": "<tool_call>\n<function=Bash>\n</function>\n</tool_call>", "metadata": {}}

    monkeypatch.setattr(fcc_motor, "_drive_fcc_turn", drive)
    frames = [f async for f in fcc_motor.run_fcc_turn(
        prompt="p", correlation_id="c-1", workspace=str(REPO), fcc_server_url="http://x", auth_token="t", claude_bin="claude",
        timeout_sec=60.0, chat_reply=True, resume_key="run-1", task_anchor="ANCHOR", no_tools=True)]
    assert len(frames) == 1
    assert started["argv"][started["argv"].index("--tools") + 1] == "" and "ANCHOR" not in started["argv"] and "--session-id" not in started["argv"]
    assert "secret" not in str(started["env"])
    cwd = Path(started["cwd"]).resolve()
    assert REPO not in (cwd, *cwd.parents) and started["empty"] and not cwd.exists(), "a new one, gone after the turn"
    assert not any((p / ".git").exists() for p in (cwd, *cwd.parents)), "the CLI writes the branch, its commits and its author into the prompt"


def test_every_turn_gets_its_own_empty_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(fcc_motor.tempfile, "tempdir", str(tmp_path))
    with fcc_motor.empty_folder() as one:
        (one / "CLAUDE.md").write_text("read this")
        with fcc_motor.empty_folder() as other:
            assert other != one and not list(other.iterdir()), "what one turn left stands in the way of no other"
    assert not list(tmp_path.iterdir())
    (tmp_path / ".git").mkdir()
    with pytest.raises(RuntimeError):
        with fcc_motor.empty_folder():
            pass
    assert [p.name for p in tmp_path.iterdir()] == [".git"]


@pytest.mark.asyncio
@pytest.mark.parametrize("not_kept", [False, True])
async def test_a_turn_that_is_not_kept_leaves_no_transcript(monkeypatch, tmp_path, not_kept):
    """"Just me" with "Don't keep": her tools, and a process of its own that writes nothing down."""
    warm, started = [], {}

    async def acquire(*a, **k):
        warm.append(1)
        return None, "none here"

    class IO:
        def __init__(self, argv, *, cwd, env, limit, claude_bin):
            started.update(argv=argv, cwd=cwd, env=env)

    async def drive(*, io, **kwargs):
        yield {"type": "final", "llm_response": "<tool_call>\n<function=Bash>\n</function>\n</tool_call>", "metadata": {"claude_session_id": "s"}}

    async def resume(held, **kwargs):
        started["resumed"] = True
        yield held

    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_SETTING_SOURCES", "user")
    monkeypatch.setattr(fcc_motor, "load_fcc_env", lambda path: {"MODEL_SONNET": "llamacpp/chat"})
    monkeypatch.setattr(fcc_motor, "label_to_claude_model_id", lambda label, env: "m")
    monkeypatch.setattr(fcc_motor, "probe_route_runtime", _none_pair)
    monkeypatch.setattr(fcc_motor, "_preflight_fcc_server", lambda url: None)
    monkeypatch.setattr(fcc_motor, "_acquire_warm_turn", acquire)
    monkeypatch.setattr("orion.harness.fcc_warm_pool.get_warm_pool", lambda: object())
    monkeypatch.setattr(fcc_motor, "_maybe_render_mcp_config", lambda **k: None)
    monkeypatch.setattr(fcc_motor, "_resume_held_final", resume)
    monkeypatch.setattr(fcc_motor, "_SpawnTurnIO", IO)
    monkeypatch.setattr(fcc_motor, "_drive_fcc_turn", drive)
    async for _ in fcc_motor.run_fcc_turn(
            prompt="p", correlation_id="c-1", workspace=str(tmp_path), fcc_server_url="http://x", auth_token="t", claude_bin="claude",
            timeout_sec=60.0, chat_reply=True, no_transcript=not_kept):
        pass
    argv, env = started["argv"], started["env"]
    assert started["cwd"] == str(tmp_path) and "--tools" not in argv, "it is still her turn"
    assert ("--no-session-persistence" in argv, not warm, "resumed" not in started, "CONTEXT_MODE_DIR" not in env,
            argv[argv.index("--setting-sources") + 1] == "") == (not_kept,) * 5
    assert not not_kept or env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"


async def _none_pair(*a, **k):
    return None, None
