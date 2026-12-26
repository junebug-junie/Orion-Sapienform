from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.living_memory.reading import MAX_DECOYS, ReadingReplyError, build_prompt, make_sheet, read_answer
from orion.schemas.living_memory import MemoryHoldV1, MemoryUseReadingV1

TEXTS = {f"episode_memory:{c}": f"Juniper planted {c * 3} by the shed." for c in "abcdefgh"}
SHOWN = ["episode_memory:a", "episode_memory:b"]
REPLY = "You told me about the aaa you planted by the shed, so start there."


def sheet():
    return make_sheet("corr-1", SHOWN, list(TEXTS), TEXTS)


def label(s, ref):
    return next(i.label for i in s.items if i.ref == ref)


def answer(*uses):
    return json.dumps({"uses": [{"note": n, "quote": q} for n, q in uses]})


def test_a_decoy_is_never_something_the_reply_was_shown():
    s = sheet()
    assert sorted(s.offered) == SHOWN and len(s.decoys) == 2 <= MAX_DECOYS
    assert not set(s.decoys) & set(SHOWN)


def test_a_decoy_with_the_same_words_as_a_shown_memory_is_left_out():
    texts = {"episode_memory:a": "Same words here.", "episode_memory:b": "Same  words here."}
    assert make_sheet("c", ["episode_memory:a"], list(texts), texts).decoys == []


def test_the_sheet_is_the_same_each_time_and_does_not_tell_which_is_which():
    assert sheet() == sheet()
    prompt = build_prompt(sheet(), message="Where do I start?", reply=REPLY)
    assert "decoy" not in prompt.lower() and "not shown" not in prompt.lower()


def test_a_memory_whose_words_are_gone_is_named_not_dropped():
    s = make_sheet("c", ["episode_memory:a", "episode_memory:zz"], [], TEXTS)
    assert s.offered == ["episode_memory:a"] and s.without_text == ("episode_memory:zz",)


def test_only_a_quote_that_is_in_the_reply_counts():
    s = sheet()
    good = read_answer(answer((label(s, SHOWN[0]), "the aaa you planted by the shed")), s, REPLY)
    assert good.used == [(SHOWN[0], "the aaa you planted by the shed")]
    bad = read_answer(answer((label(s, SHOWN[0]), "you love gardening so much"), ("M99", "start there, by the shed")), s, REPLY)
    assert bad.used == [] and bad.quote_not_in_reply == 1 and bad.unknown_label == 1


def test_a_claimed_decoy_is_counted_and_makes_no_use():
    s = sheet()
    u = read_answer(answer((label(s, s.decoys[0]), "planted by the shed")), s, REPLY)
    assert u.used == [] and u.decoys_claimed == [s.decoys[0]]


def test_an_answer_that_is_not_the_shape_is_not_used_nothing():
    for raw in ("no idea", "{}", '{"uses": "none"}'):
        with pytest.raises(ReadingReplyError):
            read_answer(raw, sheet(), REPLY)
    assert read_answer('{"uses": []}', sheet(), REPLY).used == []


def reading(**more):
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    return MemoryUseReadingV1(**{
        "reading_id": "memuse_0123456789", "correlation_id": "c", "output_ref": "chat_history_log:1",
        "list_refs": ["recall_telemetry:1"], "output_at": now, "read_at": now, "status": "read", "offered": SHOWN,
        "prompt_version": "memory_use.v1", **more})


def test_the_record_refuses_a_mark_on_something_not_offered():
    q = "planted by the shed"
    assert reading(marks=[{"memory_ref": SHOWN[0], "quote": q}]).marks
    for bad in ({"marks": [{"memory_ref": "episode_memory:h", "quote": q}]}, {"decoys": SHOWN[:1]},
                {"marks": [{"memory_ref": SHOWN[0], "quote": q}] * 2}, {"decoys_claimed": ["episode_memory:h"]},
                {"status": "unreadable", "marks": [{"memory_ref": SHOWN[0], "quote": q}]}):
        with pytest.raises(ValidationError):
            reading(**bad)


def test_a_hold_needs_words():
    ok = dict(event_id="memhold_0123456789ab", memory_ref=SHOWN[0], action="hold", at=datetime.now(timezone.utc))
    assert MemoryHoldV1(because="It was the first snow.", **ok)
    with pytest.raises(ValidationError):
        MemoryHoldV1(because="   ", **ok)
