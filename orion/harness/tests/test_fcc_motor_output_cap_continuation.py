"""An answer the CLI's output cap split across two responses reaches the draft whole.

Live 2026-10-31 (reading stage-2 turn c5df42da): the model's JSON answer ran past
CLAUDE_CODE_MAX_OUTPUT_TOKENS (16384, mostly thinking). The CLI sent its fixed
"Output token limit hit. Resume directly ..." user message and the model wrote
the rest in a new response. The CLI's ``result`` held only that last piece, so the
harness draft started mid-string and ``parse_json_object`` failed.

The stream shape below is the one the real CLI (2.1.316) printed against a fake
Messages server that cut the first response with ``stop_reason: max_tokens``:
``stop_reason`` is null on both assistant events; the resume message is a plain
``user`` event; ``result`` is the tail alone.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from orion.core.llm_json import parse_json_object
from orion.fcc.output_cap_continuation import OutputCapStitcher, is_output_cap_resume_event
from orion.harness import fcc_motor as motor
from orion.harness.tests.test_fcc_motor_cancel import _FakeProc, _patch_spawn
from orion.harness.tests.test_fcc_motor_write_stamp import _Proc, _Stream, _patch_motor

RESUME = ("Output token limit hit. Resume directly — no apology, no recap of what you were doing. "
          "Pick up mid-thought if that is where the cut happened. Break remaining work into smaller pieces.")
HEAD = '```json\n{\n  "summary": "the page states the counts, not the ratio", "weight": 0.'
TAIL = '047,\n  "need_stage1_urls": ["https://example.org/a b"]\n}\n```'


def _assistant(msg_id: str, *blocks: dict) -> dict:
    return {"type": "assistant", "message": {"id": msg_id, "role": "assistant", "stop_reason": None,
                                             "content": list(blocks)}}


def _text(t: str) -> dict:
    return {"type": "text", "text": t}


def _user_text(t: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": t}]}}


def _tool_result(tool_id: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}]}}


CUT_STREAM = [
    {"type": "system", "subtype": "init", "session_id": "s1"},
    _assistant("m1", {"type": "thinking", "thinking": "long reasoning"}),
    _assistant("m1", _text(HEAD)),
    _user_text(RESUME),
    _assistant("m2", {"type": "thinking", "thinking": "more"}),
    _assistant("m2", _text(TAIL)),
    {"type": "result", "subtype": "success", "result": TAIL, "session_id": "s1"},
]


def _replay(events: list[dict], *, long_answer: bool = False) -> tuple[str, OutputCapStitcher]:
    """The motor's own per-event draft update, without the subprocess."""
    st = OutputCapStitcher(long_answer=long_answer)
    acc = ""
    for ev in events:
        st.observe(ev)
        text, _sid, _dur = motor.extract_final_from_stream_event(ev, accumulated=acc)
        if text:
            acc = st.draft_for(ev, text, acc)
    return acc, st


def test_resume_marker_detected_only_on_user_events() -> None:
    assert is_output_cap_resume_event(_user_text(RESUME))
    assert not is_output_cap_resume_event(_assistant("x", _text(RESUME)))
    assert not is_output_cap_resume_event(_tool_result("t1"))


def test_cut_answer_is_stitched_and_parses() -> None:
    draft, st = _replay(CUT_STREAM)
    assert st.continuations == 1
    assert draft.startswith("```json")
    parsed = parse_json_object(draft)
    assert parsed["weight"] == 0.047
    assert parsed["need_stage1_urls"] == ["https://example.org/a b"]


def test_cut_mid_word_keeps_the_space_the_tail_starts_with() -> None:
    events = [_assistant("m1", _text("The answer is")), _user_text(RESUME),
              _assistant("m2", _text(" forty-two.")),
              {"type": "result", "result": "forty-two.", "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == "The answer is forty-two."


def test_two_cuts_stitch_three_pieces() -> None:
    events = [_assistant("m1", _text('{"a": "x')), _user_text(RESUME),
              _assistant("m2", {"type": "thinking", "thinking": "t"}), _user_text(RESUME),
              _assistant("m3", _text('y')), _user_text(RESUME),
              _assistant("m4", _text('z"}')),
              {"type": "result", "result": 'z"}', "session_id": "s"}]
    draft, st = _replay(events)
    assert st.continuations == 3
    assert parse_json_object(draft) == {"a": "xyz"}


def test_tool_call_between_ends_the_continuation() -> None:
    """A cut piece followed by tool work was mid-work prose, not the start of the answer."""
    events = [_assistant("m1", _text("Let me check one more")), _user_text(RESUME),
              _assistant("m2", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}),
              _tool_result("t1"),
              _assistant("m3", _text('{"ok": true}')),
              {"type": "result", "result": '{"ok": true}', "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == '{"ok": true}'


def test_uncut_turn_is_unchanged() -> None:
    events = [_assistant("m1", _text('{"ok": true}')),
              {"type": "result", "result": '{"ok": true}', "session_id": "s"}]
    draft, st = _replay(events)
    assert draft == '{"ok": true}'
    assert st.continuations == 0


async def _drain(**kwargs: Any) -> list:
    events = []
    async for ev in motor.run_fcc_turn(
        prompt="hi", correlation_id="corr-cap", workspace="/tmp",
        fcc_server_url="http://127.0.0.1:8082", auth_token="tok", claude_bin="claude",
        timeout_sec=5.0, **kwargs,
    ):
        events.append(ev)
    return events


@pytest.mark.asyncio
async def test_motor_final_frame_carries_the_whole_answer(monkeypatch) -> None:
    proc = _Proc(_Stream([json.dumps(e) for e in CUT_STREAM]))
    _patch_motor(monkeypatch, proc, None)
    events = await _drain()
    final = events[-1]
    assert final["type"] == "final"
    # Before the fix this was TAIL alone ("047, ..."), which no JSON parser can read.
    assert final["llm_response"].startswith("```json")
    assert parse_json_object(final["llm_response"])["weight"] == 0.047
    assert final["metadata"]["fcc_output_cap_continuations"] == 1


def test_turn_ending_on_a_thinking_only_response_keeps_one_copy_of_the_head() -> None:
    """Killed after the resume, mid-thinking: the draft is the head once, never doubled."""
    events = [_assistant("m1", _text('{"a": "x')), _user_text(RESUME),
              _assistant("m2", {"type": "thinking", "thinking": "t"})]
    draft, _ = _replay(events)
    assert draft == '{"a": "x'


def test_rewrite_from_the_top_replaces_the_head() -> None:
    """Live: in 9 of 23 cut JSON answers the model ignored "resume directly" and began again.
    Stitching the old head onto a fresh full answer would break an answer that already parses."""
    full = '```json\n{\n  "summary": "Stage 2 read of the story", "n": 2\n}\n```'
    events = [_assistant("m1", _text('```json\n{\n  "summary": "Stage 2 read of the sto')), _user_text(RESUME),
              _assistant("m2", _text(full)),
              {"type": "result", "result": full, "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == full
    assert parse_json_object(draft)["n"] == 2


def test_provider_error_after_a_cut_stays_bare_so_the_error_check_sees_it() -> None:
    """Review: head + "Upstream provider ... HTTP 500" would hide the envelope from
    is_provider_error_envelope and ship the error as an answer."""
    from orion.fcc.context_budget import is_provider_error_envelope

    envelope = "Upstream provider llamacpp returned HTTP 500: boom"
    assert is_provider_error_envelope(envelope)
    events = [_assistant("m1", _text('{"a": "hello world')), _user_text(RESUME),
              _assistant("m2", _text(envelope)),
              {"type": "result", "subtype": "success", "result": envelope, "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == envelope


def test_error_result_is_never_stitched() -> None:
    events = [_assistant("m1", _text('{"a": "x')), _user_text(RESUME),
              {"type": "result", "subtype": "error_during_execution", "is_error": True,
               "result": "API Error: 500", "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == "API Error: 500"


def test_resume_instruction_never_becomes_the_draft_after_a_thinking_only_cut() -> None:
    events = [_assistant("m0", _text("Reading the page now.")),
              _assistant("m1", {"type": "thinking", "thinking": "a whole budget of thinking"}),
              _user_text(RESUME),
              _assistant("m2", {"type": "thinking", "thinking": "more"})]
    draft, _ = _replay(events)
    assert not draft.startswith("Output token limit hit")
    assert draft == "Reading the page now."


@pytest.mark.parametrize("lead", ["```json\n", "Here is the full answer again:\n\n"])
def test_rewrite_with_a_different_opening_replaces_the_head(lead: str) -> None:
    body = '{\n  "summary": "Stage 2 read of the story", "n": 2\n}'
    rewrite = lead + body + ("\n```" if lead.startswith("```") else "")
    events = [_assistant("m1", _text('{\n  "summary": "Stage 2 read of the sto')), _user_text(RESUME),
              _assistant("m2", _text(rewrite)),
              {"type": "result", "result": rewrite, "session_id": "s"}]
    draft, _ = _replay(events)
    assert parse_json_object(draft)["n"] == 2


def test_two_text_blocks_in_the_continuation_are_both_kept() -> None:
    events = [_assistant("m1", _text("HEAD ")), _user_text(RESUME),
              _assistant("m2", _text("part one, ")), _assistant("m2", _text("part two")),
              {"type": "result", "result": "part two", "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == "HEAD part one, part two"


def test_compaction_between_pieces_drops_the_head_on_purpose() -> None:
    """The model lost its own head too once the CLI compacted; the next piece cannot be a
    continuation of text the model no longer sees, so it stands alone."""
    events = [_assistant("m1", _text('{"a": "x')), _user_text(RESUME),
              _user_text("This session is being continued from a previous conversation. Summary: ..."),
              _assistant("m2", _text('{"a": "fresh"}')),
              {"type": "result", "result": '{"a": "fresh"}', "session_id": "s"}]
    draft, _ = _replay(events)
    assert draft == '{"a": "fresh"}'


# Live 2026-11-02 (reading a17a5397, trimmed): the cut landed mid-string inside the
# fenced answer and the continuation re-opened a ```json fence before the rest.
REFENCE_HEAD = ('```json\n{\n  "label": "Switch radix as the unit of GPU scale-out",\n'
                '  "definition": "Reading \'N GPUs at ')
REFENCE_TAIL = ('```json\nspeed to one switch\'s port count rather than as a cluster-size claim.",\n'
                '  "link_hints": ["ConnectX-8 PCIe switch board"]\n}\n```')


def test_a_reopened_fence_at_the_top_of_a_continuation_is_dropped() -> None:
    draft, st = _replay([
        _assistant("m1", _text(REFENCE_HEAD)),
        _user_text(RESUME),
        _assistant("m2", _text(REFENCE_TAIL)),
        {"type": "result", "subtype": "success", "result": REFENCE_TAIL, "session_id": "s1"},
    ])
    assert st.continuations == 1
    assert "```json\nspeed" not in draft
    assert parse_json_object(draft)["definition"].startswith("Reading 'N GPUs at speed to one switch")


def test_a_fence_opening_a_continuation_outside_any_fence_is_kept() -> None:
    """Only a head still inside its own fence makes the tail's fence spurious."""
    head = "Notes so far: the page states the counts"
    tail = '```json\n"a": 1}\n```'  # not a whole object, so not a rewrite from the top
    draft, _st = _replay([
        _assistant("m1", _text(head)), _user_text(RESUME), _assistant("m2", _text(tail)),
        {"type": "result", "subtype": "success", "result": tail, "session_id": "s1"},
    ])
    assert draft == head + tail


def test_a_bare_closing_fence_at_the_top_of_a_continuation_is_kept() -> None:
    """The cut landed just before the answer's own closing fence: that ``` is not a re-open."""
    head = "Here is the function:\n```python\ndef f():\n    return 1\n"
    tail = "```\n\nThat is the function."
    draft, _st = _replay([
        _assistant("m1", _text(head)), _user_text(RESUME), _assistant("m2", _text(tail)),
        {"type": "result", "subtype": "success", "result": tail, "session_id": "s1"},
    ])
    assert draft == (head + tail).strip()


def test_a_reopened_fence_in_a_middle_piece_is_dropped_too() -> None:
    """Three pieces, the second and third both re-open the fence: neither fence survives."""
    p1 = '```json\n{\n  "summary": "the page states the'
    p2 = '```json\n counts, not the ratio", "weight": 0.'
    p3 = '```json\n047\n}\n```'
    draft, st = _replay([
        _assistant("m1", _text(p1)), _user_text(RESUME),
        _assistant("m2", _text(p2)), _user_text(RESUME),
        _assistant("m3", _text(p3)),
        {"type": "result", "subtype": "success", "result": p3, "session_id": "s1"},
    ])
    assert st.continuations == 2
    assert draft.count("```") == 2
    assert parse_json_object(draft) == {"summary": "the page states the counts, not the ratio", "weight": 0.047}


COMPACTED = _user_text("This session is being continued from a previous conversation that ran out of context. Summary: ...")


def _cut_then_compacted(head: str, tail: str, *, long_answer: bool = True) -> tuple[str, OutputCapStitcher]:
    """2026-12-21's day letter (session 26004ae9): cut, compaction, tool calls to find the place, the rest."""
    return _replay(_cut_then_compacted_events(head, tail), long_answer=long_answer)


def _cut_then_compacted_events(head: str, tail: str) -> list[dict]:
    return [
        _assistant("m1", _text(head)), _user_text(RESUME),
        {"type": "system", "subtype": "compact_boundary", "session_id": "s"}, COMPACTED,
        _assistant("m2", {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "grep x"}}),
        _tool_result("t1"),
        _assistant("m3", _text(tail)),
        {"type": "result", "subtype": "success", "result": tail, "session_id": "s"}]


def test_a_half_letter_from_before_a_compaction_is_joined_to_the_rest() -> None:
    head = "# My day\n\nThe day closed at 80 arcs. At 22:58 I told her I'd had two dreams, glass"
    tail = "corridors and missed timeouts, but the closed day has no dream row."
    for piece in (tail, f"glass {tail}"):    # the model may repeat the last word
        draft, st = _cut_then_compacted(head, piece)
        assert draft == f"{head} {tail}" and not st.lost_head(draft)


HALF = "# My day\n\nThe day closed at 80 arcs. " + "I read and wrote. " * 25 + "At 22:58 I told her I'd had two dreams, glass"


@pytest.mark.parametrize("tail, lost", [
    ("# My day\n\nThe day closed at 80 arcs. All of it.", False),  # written again from the top
    ("Juniper asked about it.", True), ("## Later\n\nMore.", True), ("22:58 was late.", True), ("**arcs** closed.", True)])
def test_a_rest_that_does_not_continue_the_half_stands_alone_and_says_the_half_is_lost(tail: str, lost: bool) -> None:
    draft, st = _cut_then_compacted(HALF, tail)
    assert draft == tail and st.lost_head(draft) is lost


@pytest.mark.parametrize("head, letter", [
    ("Let me read the day record first, all of", "## My day\n\nIt closed."),    # a lead-in was cut, not a letter
    (HALF, "# Eighty arcs\n\nThe day closed.")])                                 # written again under another title
def test_a_whole_letter_after_a_cut_piece_is_kept(head: str, letter: str) -> None:
    draft, st = _cut_then_compacted(head, letter)
    assert draft == letter and not st.lost_head(draft)


def test_a_half_lost_before_a_second_cut_is_still_lost() -> None:
    second = "Juniper asked me about the lamp " * 20 + "and then"
    events = _cut_then_compacted_events(HALF, second)[:-1]
    events += [_user_text(RESUME), COMPACTED, _assistant("m4", _text("left.")),
               {"type": "result", "subtype": "success", "result": "left.", "session_id": "s"}]
    draft, st = _replay(events, long_answer=True)
    assert draft.startswith("Juniper") and draft.endswith("and then left.") and st.lost_head(draft)


def test_other_turns_drop_the_half_before_a_compaction_as_before() -> None:
    draft, st = _cut_then_compacted("Checking the governor and", "orion-hub is healthy.", long_answer=False)
    assert draft == "orion-hub is healthy." and not st.lost_head(draft)


def test_the_clis_error_line_is_never_the_rest_of_an_answer() -> None:
    error = {"type": "assistant", "message": {"id": "m2", "model": "<synthetic>", "content": [_text("API Error: Claude's response ...")]}}
    draft, _ = _replay([_assistant("m1", _text("two dreams, glass")), _user_text(RESUME), error])
    assert draft == "API Error: Claude's response ..."


async def _run_motor(monkeypatch, events: list[dict], cap: int | None, **kw) -> dict:
    _patch_spawn(monkeypatch, _FakeProc([json.dumps(e) for e in events], returncode=0))
    return [e async for e in motor.run_fcc_turn(
        prompt="hi", correlation_id="c", workspace="/tmp", fcc_server_url="http://127.0.0.1:8082", auth_token="tok",
        claude_bin="claude", timeout_sec=5.0, max_output_tokens=cap, **kw)][-1]


@pytest.mark.asyncio
async def test_half_a_long_answer_is_a_failed_turn_and_a_chat_turn_is_untouched(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "262144")
    events = _cut_then_compacted_events(HALF, "Juniper asked about it.")
    lost = await _run_motor(monkeypatch, events, 32768)
    assert (lost["type"], lost["error_code"]) == ("error", "fcc_answer_half_lost") and not lost.get("llm_response")
    assert (await _run_motor(monkeypatch, events, None))["llm_response"] == "Juniper asked about it."


@pytest.mark.asyncio
@pytest.mark.parametrize("window, used", [("262144", 32768), ("131072", 16384)])
async def test_the_larger_cap_needs_a_large_window_and_the_turn_records_what_it_ran_under(monkeypatch, window, used) -> None:
    """On 131,072 one full 32,768-token reply after the letter's 73,000-token prompt passes the compaction line."""
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", window)
    monkeypatch.setenv("HARNESS_FCC_MAX_OUTPUT_TOKENS", "16384")
    monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    built, real = [], motor._build_subprocess_env
    monkeypatch.setattr(motor, "_build_subprocess_env", lambda **kw: built.append(real(**kw)) or built[-1])
    done = await _run_motor(monkeypatch, [_assistant("m1", _text("My day.")),
                                          {"type": "result", "subtype": "success", "result": "My day.", "session_id": "s"}], 32768)
    assert done["metadata"]["fcc_max_output_tokens"] == used
    assert built[-1]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == str(used)
    # Half a letter is a failed turn on either window.
    lost = await _run_motor(monkeypatch, _cut_then_compacted_events(HALF, "Juniper asked about it."), 32768)
    assert lost["error_code"] == "fcc_answer_half_lost"


@pytest.mark.asyncio
@pytest.mark.parametrize("window, used", [(262144, 32768), (131072, 16384)])
async def test_the_granted_lanes_window_decides_the_cap_not_the_env_ceiling(monkeypatch, caplog, window, used) -> None:
    """Live, the governor's env ceiling is 262,144 on every lane: only the pool's window tells circe's lanes apart."""
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "262144")
    monkeypatch.setenv("HARNESS_FCC_MAX_OUTPUT_TOKENS", "16384")
    monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    caps, real = [], motor._stream_stall_timeout_sec
    monkeypatch.setattr(motor, "_stream_stall_timeout_sec", lambda t, cap=None: caps.append(cap) or real(t, cap))
    pool = {"roles": [{"role": "agent", "kind": "llm", "cards": ["gpu1"], "url": "http://h:8016", "status": "confirmed",
                       "model_file": "m.gguf", "ctx_per_slot": window}]}
    with caplog.at_level("INFO", logger=motor.logger.name):
        done = await _run_motor(monkeypatch, [{"type": "result", "subtype": "success", "result": "ok"}], 32768, pool_state=pool,
                                gpu_lease={"lease_id": "L1", "generation": 1, "role": "agent", "holder": "durable-runs:r1"})
    assert (done["metadata"]["fcc_max_output_tokens"], done["metadata"]["fcc_lane_n_ctx"]) == (used, window)
    assert caps == [32768 if used == 32768 else None]
    assert f"role=agent cap={used} window={window} window_known=True" in caplog.text


def test_an_error_after_a_compaction_is_never_glued_to_the_half() -> None:
    draft, _ = _replay([_assistant("m1", _text("The day was glass")), _user_text(RESUME), COMPACTED,
                        {"type": "result", "subtype": "success", "is_error": True, "result": "API Error: x", "session_id": "s"}],
                       long_answer=True)
    assert draft == "API Error: x"


@pytest.mark.parametrize("cap, expected", [(32768, "32768"), (None, "16384")])
def test_a_turns_own_output_cap_reaches_the_cli(monkeypatch, cap, expected) -> None:
    monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.setenv("HARNESS_FCC_MAX_OUTPUT_TOKENS", "16384")
    env = motor._build_subprocess_env(fcc_server_url="http://x", auth_token="t", max_output_tokens=cap)
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == expected


def test_only_the_day_letter_gets_the_larger_cap() -> None:
    from types import SimpleNamespace

    from orion.harness.runner import max_output_tokens_for

    assert max_output_tokens_for(SimpleNamespace(workflow="orion_day_letter")) == 32768
    assert [max_output_tokens_for(SimpleNamespace(workflow=w)) for w in ("chat", "world_pulse_read", None)] == [None] * 3


@pytest.mark.parametrize("cap, turn, expected", [(32768, 1800.0, 840.0), (32768, 600.0, 600.0), (None, 1800.0, 420.0), (8192, 1800.0, 420.0)])
def test_a_longer_reply_gets_a_longer_silence_before_the_turn_is_cut(monkeypatch, cap, turn, expected) -> None:
    monkeypatch.setenv("HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC", "420")
    monkeypatch.setenv("HARNESS_FCC_MAX_OUTPUT_TOKENS", "16384")
    assert motor._stream_stall_timeout_sec(turn, cap) == expected


@pytest.mark.asyncio
async def test_the_turns_cap_reaches_its_silence_timer(monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_FCC_MAX_CONTEXT_TOKENS", "262144")
    seen = []

    def stall(turn_timeout_sec, max_output_tokens=None):
        seen.append(max_output_tokens)
        return 5.0

    monkeypatch.setattr(motor, "_stream_stall_timeout_sec", stall)
    await _run_motor(monkeypatch, [{"type": "result", "subtype": "success", "result": "ok"}], 32768)
    assert seen == [32768]
