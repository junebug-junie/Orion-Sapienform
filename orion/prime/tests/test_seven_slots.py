"""Prime with 7 slots (PR #5608's design, part 1): the block names what it leaves out, and what Prime holds all reaches the now."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime import slots
from orion.prime.block import BLOCK_CAP, render_prime_block
from orion.prime.consent import FRAME_CAP, build_consent_frame, prime_block_room
from orion.prime.state import MAX_CONCERNS, PrimeConcernsViewV1, PrimeConcernV1, PrimeStateV1, concerns_view
from orion.prime.thought import CONTEST_PROMPT, SYSTEM_PROMPT, Applied, held_now_refs, summary_note
from orion.schemas.claude_tools import PrimeConsentPastAnswerV1, PrimeConsentRequestV1

NOW = datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc)


def _state(n: int = 7, words: str = "w" * 290) -> PrimeStateV1:
    at = NOW - timedelta(hours=1)
    return PrimeStateV1(concerns=[
        PrimeConcernV1(concern_id=f"{i:016x}", text=words, event_ref=f"chore:{i}", arc_id=f"{i:015x}a", opened_at=at,
                       last_evidence_at=at) for i in range(n)],
        last_thought_at=at, last_reading="r" * 200, last_thought_id="t1", seen_binding=[])


def _render(state, cap=BLOCK_CAP):
    return render_prime_block(state, ticked_at=NOW, now=NOW, cap=cap)


def test_prime_holds_seven_and_the_eighth_waits_and_the_view_carries_all():
    assert MAX_CONCERNS == 7
    state = PrimeStateV1()
    for c in _state(8).concerns:
        state, _ = slots.seat_or_wait(state, c, NOW)
    assert (len(state.concerns), len(state.waiting)) == (7, 1)
    view = concerns_view(state, now=NOW)
    assert len(PrimeConcernsViewV1.model_validate_json(view.model_dump_json()).concerns) == 7


def test_the_prompts_say_seven():
    assert "at most 7 concerns" in SYSTEM_PROMPT and "Your 7 slots" in CONTEST_PROMPT and "all 7 are full" in CONTEST_PROMPT
    assert "<MAX_CONCERNS>" not in SYSTEM_PROMPT + CONTEST_PROMPT


def test_every_ref_of_seven_concerns_reaches_the_now():
    assert len(held_now_refs(_state())) == 21


def test_seven_long_concerns_all_show_in_chat_and_the_cut_is_counted():
    b = _render(_state())
    assert len(b.text) <= 1600 and b.dropped_lines == b.dropped_concerns == 0 and b.cut_concerns == 7
    assert _render(_state(words="short")).cut_concerns == 0


@pytest.mark.parametrize("cap", range(260, 1000, 37))
def test_a_dropped_concern_is_named_inside_the_cap_and_the_counts_add_up(cap):
    b = _render(_state(), cap)
    shown = b.text.count("- Holding (")
    assert len(b.text) <= cap and shown + b.dropped_concerns == 7
    if b.dropped_concerns:
        other = b.dropped_lines - b.dropped_concerns
        assert f"{b.dropped_concerns} more concern" in b.text.splitlines()[-1]
        assert ("did not fit" in b.text.splitlines()[-1]) is (other > 0)


@pytest.mark.parametrize("cap", range(0, 260, 7))
def test_a_tiny_cap_is_never_exceeded(cap):
    assert len(_render(_state(), cap).text) <= cap


def test_the_consent_frame_keeps_the_ask_and_the_blocks_footer_at_the_longest_inputs():
    past = [PrimeConsentPastAnswerV1(at=NOW, tool="t" * 60, answer="no", reason="n" * 200)] * 5
    req = PrimeConsentRequestV1(
        call_id="call-00000001", turn_request_id="room-claude-req-1", room_id="hub-room", claude_session_id="sess-a",
        tool="body_economy", category="body", tool_summary="s" * 300, reason="r" * 300, topic="t" * 300,
        topic_from="Juniper", recent_answers=past, history_note="h" * 300)
    room = prime_block_room(req)
    assert room > 700, "less than the old clip would be a step back"
    asks = _state().model_copy(update={"seen_binding": ["b" * 60] * 4})
    b = _render(asks, cap=min(BLOCK_CAP, room - 500))  # tight enough to drop concerns
    frame = build_consent_frame(req, b.text)
    assert b.dropped_concerns and b.text in frame and len(frame) <= FRAME_CAP
    assert frame.endswith("Answer with the one JSON object.")
    full = _render(asks, cap=min(BLOCK_CAP, room))
    assert len(full.text) > 700 and full.text in build_consent_frame(req, full.text), "the old 700 clip is gone"
    assert build_consent_frame(req, "x" * 9000).endswith("Answer with the one JSON object.")


def test_the_thought_note_says_how_many_are_held_and_waiting():
    import inspect

    fields = {k: ([] if "list" in str(p.annotation) else None) for k, p in inspect.signature(Applied).parameters.items()
              if p.default is inspect.Parameter.empty}
    note = summary_note(Applied(**fields), slots=(7, 2))
    assert note.split(" | ")[1] == "held=7 waiting=2"
