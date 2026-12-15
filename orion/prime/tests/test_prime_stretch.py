"""WHAT HAPPENED, IN ORDER: the thought's section, its cites, and the Prime block's unread line."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime.block import BLOCK_CAP, PRIME_STATE_KEY, check_prime_citations, fetch_prime_block, render_prime_block
from orion.prime.state import (
    PRIME_CONCERNS_KEY,
    PRIME_STRETCH_KEY,
    PrimeConcernV1,
    PrimeStateV1,
    concerns_view,
    stretch_view,
)
from orion.prime.stretch import episode_ids, shown_note, split_cites, stretch_lines
from orion.prime.thought import FrameInputs, build_frame, shown_cites, system_prompt
from orion.schemas.temporal_self import TemporalCatchupV1

NOW = datetime(2026, 12, 11, 21, 17, tzinfo=timezone.utc)
T0 = datetime(2026, 12, 11, 21, 15, tzinfo=timezone.utc)


def at(sec):
    return (T0 + timedelta(seconds=sec)).isoformat()


def page(**kw):
    body = {
        "shown_id": "s1", "since": at(-60), "as_of": at(15),
        "episodes": [
            {"episode_id": "memory_episode:oven", "at": at(0), "source_kind": "memory_episode", "text": "the oven was off"},
            {"episode_id": "embodied_body_event:blow", "at": at(1), "source_kind": "embodied_body_event", "text": "a blow"},
            {"episode_id": "embodied_action:dog", "at": at(5), "source_kind": "embodied_action",
             "text": "revised: landed on the dog", "revised": True},
        ],
        "gaps": [{"from_at": at(0), "to_at": at(1), "seconds": 1}, {"from_at": at(1), "to_at": at(5), "seconds": 4},
                 {"from_at": at(5), "to_at": at(10), "seconds": 5, "sensing": {"vision_percept": 14, "attention_row": 3}}],
        "remaining": 0,
        "latest": {"episode_id": "embodied_action:dog", "at": at(5), "source_kind": "embodied_action"},
    }
    return TemporalCatchupV1.model_validate({**body, **kw})


def test_the_section_reads_in_order_with_the_gaps_between():
    lines = stretch_lines(page(), None)
    assert [ln.split("] ")[-1].strip() for ln in lines] == [
        "the oven was off", "... 1s with no episode", "a blow", "... 4s with no episode", "revised: landed on the dog",
        "... 5s with no episode, 14 camera rows, 3 attention rows"]
    assert "[experience:memory_episode:oven]" in lines[0]


def test_late_remaining_and_already_read_are_said():
    p = page(remaining=2)
    p.episodes[0].late = True
    p.gaps[0].already_read = 3
    text = "\n".join(stretch_lines(p, None))
    assert "(arrived late)" in text and "2 more unread episodes waiting" in text
    assert "1s with no unread episode, 3 you already read" in text


def test_a_failed_read_is_never_an_empty_stretch():
    [line] = stretch_lines(None, "timed out")
    assert "was not read: timed out" in line and "does not mean nothing happened" in line
    assert stretch_lines(page(episodes=[], gaps=[], latest=None), None) == ["(nothing unread)"]


def test_off_means_no_section():
    off = build_frame(PrimeStateV1(), FrameInputs(now=NOW))
    on = build_frame(PrimeStateV1(), FrameInputs(now=NOW, stretch_on=True, stretch=page()))
    assert "WHAT HAPPENED, IN ORDER" not in off and "WHAT HAPPENED, IN ORDER" in on
    # The model is given the key to cite with even when the now was not read.
    assert '"kind": "experience"' in system_prompt(None, stretch=True)
    assert "WHAT HAPPENED, IN ORDER" not in system_prompt(None)


def test_shown_cites_keeps_a_stretch_id_and_rejects_one_the_frame_did_not_hold():
    stretch = episode_ids(page())
    kept, warnings = shown_cites(["memory_episode:oven", "memory_episode:invented"], stretch)
    assert kept == ["memory_episode:oven"] and "memory_episode:invented" in warnings[0]


def test_each_cite_goes_to_the_one_read_that_held_it():
    assert split_cites(["a", "b", "c", "x"], ["a", "b"], ["b", "c"]) == (["a", "b"], ["c"])
    assert split_cites(["c"], None, ["c"]) == ([], ["c"])


def test_the_note_lists_every_id_and_nothing_when_nothing_was_shown():
    assert shown_note(["a", "b"]) == "shown_episodes: a, b" and shown_note([]) == ""
    long = [f"k:{i:02d}" + "x" * 136 for i in range(12)]  # the longest ids any source kind has today are 140
    note = shown_note(long)
    assert len(note) <= 1050 and note.endswith(" more") and all(p in long for p in note[16:].split(", ")[:-1])


# --- the block -------------------------------------------------------------------------------------------------------


def _state(n=1, words="heat"):
    t = NOW - timedelta(hours=1)
    return PrimeStateV1(concerns=[PrimeConcernV1(concern_id=f"c{i}", text=words, opened_at=t, last_evidence_at=t)
                                  for i in range(n)], last_thought_at=t, thoughts_total=3, last_reading="q", seen_binding=[])


def _block(state, p, *, age=10):
    view = stretch_view(p, now=NOW - timedelta(seconds=age)) if p is not None else None
    return render_prime_block(state, ticked_at=NOW - timedelta(seconds=5), now=NOW, stretch=view)


def test_the_block_names_the_unread_count_and_the_latest_beat():
    b = _block(_state(), page(remaining=4))
    assert "- Not read yet: 7 things that happened; latest: embodied action" in b.text
    assert "stretch:embodied_action:dog" in b.refs
    assert check_prime_citations("so [stretch:embodied_action:dog] then", b.refs).label == "verified"


@pytest.mark.parametrize("p,age", [(None, 10), ("empty", 10), ("full", 3600)])
def test_no_line_when_nothing_is_unread_never_read_or_the_read_is_old(p, age):
    p = {"empty": page(episodes=[], latest=None), "full": page(), None: None}[p]
    assert "Not read yet" not in _block(_state(), p, age=age).text


def test_a_glance_cite_is_not_a_stretch_ref():
    b = _block(_state(), page())
    c = check_prime_citations("as [experience:reading_turn:act_1] showed", b.refs)
    assert c.rejected_unknown == () and c.label == "no_prime_claims"


def test_an_id_with_a_time_zone_in_it_is_one_whole_ref():
    ref = "rest_transition:hecate:resting:2026-12-15T17:21:40.238987+00:00"
    assert check_prime_citations(f"[stretch:{ref}]", [f"stretch:{ref}"]).label == "verified"


def test_the_unread_line_outlives_every_other_line_and_the_text_says_how_many_were_dropped():
    b = render_prime_block(_state(3, "x" * 200), ticked_at=NOW, now=NOW, cap=220, stretch=stretch_view(page(), now=NOW))
    assert "Not read yet" in b.text and b.dropped_lines > 0 and len(b.text) <= 220
    assert b.text.endswith(f"({b.dropped_lines} lines did not fit)")
    full = _block(_state(3, "x" * 300), page())
    assert len(full.text) <= BLOCK_CAP


def test_the_block_reads_the_summary_from_redis_and_survives_a_bad_one():
    import asyncio

    class R:
        def __init__(self, raw):
            self.kv = {PRIME_STATE_KEY: _state().model_dump_json(),
                       PRIME_CONCERNS_KEY: concerns_view(_state(), now=NOW).model_dump_json(), PRIME_STRETCH_KEY: raw}

        async def get(self, key):
            return self.kv.get(key)

    good = asyncio.run(fetch_prime_block(R(stretch_view(page(), now=NOW).model_dump_json()), now=NOW))
    assert "Not read yet: 3" in good.text
    for raw in (None, "not json"):
        b = asyncio.run(fetch_prime_block(R(raw), now=NOW))
        assert b.status == "ok" and "Not read yet" not in b.text
