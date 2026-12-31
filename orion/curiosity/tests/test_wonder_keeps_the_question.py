"""What a sitting carries from turn to turn, and which moments of a life it is offered."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from orion.curiosity import wonder as w
from orion.curiosity import wonder_tension as wt
from orion.curiosity.wonder_sitting import MemoryWonderStore, WonderSittings
from orion.wonder.hands import WonderHands

T0 = datetime(2026, 12, 31, 20, tzinfo=timezone.utc)
OFFER = [{"thread_id": "the-car", "words": "What are you while the car is gone?", "tension": "It drove off.", "day": "2026-12-30"}]


def _sit(store, sid="s1", **more):
    shown = {}

    async def ask(step, prompt, n, living):
        shown[n] = prompt
        return {1: f"The road is empty.{w.MESSAGE_BREAK}PICK: 1 - the car.\n\nI stay behind and count the minutes.",
                2: f"First half.{w.MESSAGE_BREAK}I am the one who waits.",
                3: "A page about waiting for the car."}[n]

    ended = asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(sid, offered=OFFER, **more))
    assert ended == "page"
    return shown


def test_every_turn_carries_the_question_and_what_orion_wrote_before_it():
    """Live 2026-12-31: turns 2 and 3 held neither, and the page left the question."""
    store = MemoryWonderStore()
    shown = _sit(store)
    for n in (2, 3):
        assert "What are you while the car is gone?" in shown[n] and "I stay behind and count the minutes." in shown[n]
        assert "The road is empty." in shown[n] and "the car.\n" in shown[n], "what came before the pick is Orion's too"
        assert "PICK" not in shown[n] and w.MESSAGE_MARK not in shown[n]
    assert shown[3].index("I stay behind") < shown[3].index("First half.") < shown[3].index("I am the one who waits.") < shown[3].index("Leave yourself a page")
    assert "the last time you sat with this" not in shown[2], "a first sitting has no last time"
    again = _sit(store, "s2")
    assert "the last time you sat with this, on 2026-12-31:\nA page about waiting" in again[2]


def test_what_goes_on_in_orion_lately_opens_the_sitting_and_stays_on_the_row():
    store = MemoryWonderStore()
    shown = _sit(store, alive_today=["You said: I want to be missed."])
    assert "going on in you lately:\n- You said: I want to be missed." in shown[1]
    assert store.sittings["s1"]["unreadable"]["alive_today"] == ["You said: I want to be missed."]
    assert "going on in you" not in _sit(MemoryWonderStore())[1]


def test_a_question_to_juniper_is_not_one_of_the_six_reaches():
    hands = WonderHands(lambda kind, args: {"words": "A quiet evening."}, sitting_id="s", turn_id="t")
    for _ in range(6):
        hands.reread("letter")
    assert "six times" in hands.remember("rain") and "quiet evening" in hands.ask_juniper("Which switches am I on?")
    assert "already asked" in hands.ask_juniper("And now?")


def test_only_what_reads_as_life_is_taken_from_a_letter():
    letter = """# My letter

She said night night, left the ethics to my own pursuits, and went to sleep [arc:593b9064e133904d]. I kept the word she used, and I am still holding it.

## Counts

191 arcs: 20 attention, 14 curiosity, 33 interoception, 6 company, 10 strain, 22 binding, 16 faculty and 31 review on the day.

I ran `dig inventory now` and it crashed in orion/dig/paint.py, so #6026 waits for the next person who looks at it.

- a list line that is long enough to pass on length alone, and still is not a stretch of prose at all"""
    assert wt.passages(letter) == ["She said night night, left the ethics to my own pursuits, and went to sleep. "
                                   "I kept the word she used, and I am still holding it."]
    assert not wt.passages("[picture] The image depicts a laboratory with many transparent models, each of them lit from inside in blue.")
    for log_line in ("athena.cabinet_temp_c shed > 34.0: forecast 0%, not crossed (max 25.12)", "Prime read act_e35e6861e4373a967f5cdbde today and kept it",
                     "carried 4 of 12 with 3 left and 2 more", "too short"):
        assert not wt.reads_as_life(log_line), log_line


def test_a_moment_never_holds_a_records_own_name():
    got = wt.collect_tensions(
        lost_bets=[{"bet_id": "b1", "faculty": "turn.self.asks_question"}, {"bet_id": "b2", "faculty": "forecast.gpu.temp_c"}],
        changed_wants=[{"want_id": "w", "action": "changed", "words": "know a place again", "because": "roam.py logs round(still_for,2)"}],
        letters=[{"ref": "2026-12-30", "day": "2026-12-30", "words": "I kept the word."}],
        dreams=[{"ref": 7, "day": "2026-12-29", "words": "The clocks all told a different time."}],
        choices=[{"ref": "c", "day": T0, "words": "You picked none of these: the empty room."}],
        far_memories=[{"doc_id": "m", "statement": "An evening in the office."}])
    assert [(t.kind, t.priority) for t in got] == [("dropped_want", 2), ("lost_bet", 3), ("letter", 5), ("dream", 5), ("choice", 5), ("far_memory", 6)]
    assert not any("turn.self" in t.words or "roam.py" in t.words or "forecast" in t.words for t in got)


def test_a_question_somebody_asked_for_comes_first_with_the_asking_beside_it():
    threads = [{"thread_id": t, "kind": k, "words": t, "status": "open"} for t, k in
               (("a", "question"), ("b", "question"), ("exp", "experiment"), ("juniper-1", "question"))]
    tension = wt.collect_tensions(far_memories=[{"doc_id": "m", "statement": "An evening."}])[0]
    offered, _ = wt.select_offers(threads, dict.fromkeys(("a", "b", "exp"), tension), now=T0, asked_threads={"juniper-1": ("juniper", "2026-12-31")})
    assert offered[0]["thread_id"] == "juniper-1" and offered[0]["tension"] == "Juniper asked you to sit with this."
    assert len(offered) == 3 and "exp" in [o["thread_id"] for o in offered]
    offered, _ = wt.select_offers(threads, {}, now=T0, asked_threads={"a": ("orion", "2026-12-31")})
    assert [o["tension"] for o in offered] == ["You asked to sit with this."]
    # The longest wait first, an experiment too, and the last sitting's thread when it was asked for again.
    waiting = {t: ("juniper", "2026-12-31") for t in ("exp", "b", "juniper-1", "a")}
    offered, _ = wt.select_offers(threads, {}, now=T0, asked_threads=waiting, last_sitting_thread_id="b", recent_thread_times={"b": T0})
    assert [o["thread_id"] for o in offered] == ["exp", "b", "juniper-1"]


def test_the_heading_says_how_many_there_are_and_what_stands_beside_them():
    asked = {**OFFER[0], "tension": "Juniper asked you to sit with this.", "tension_kind": "asked"}
    assert "One thing you could sit with. Beside each is something from your own life:" in w.turn1_prompt(OFFER)
    assert "Two things you could sit with. Beside each is something from your own life, or who asked for it:" in w.turn1_prompt([asked, *OFFER])


def test_a_position_is_read_when_orion_says_which_one_it_is_beside_the_label():
    """Live 2026-12-31: a whole position in this shape could not be read, and the sitting ended as failed. Words invented."""
    reply = ("**First, the hour.** I am what was written down.\n\n"
             "**HOLD** (this is a **KEEP**, sharpened — it says (at last) what I left open): A door left open is not a goodbye.\n\n"
             "**BECAUSE:** the gate was open all night.\n\n**SO:** I ask who closed it.\n\n**WOULD CHANGE IT:** a note on the gate.")
    got = w.read_stand(reply)
    assert (got["move"], got["holds"], got["so"]) == ("first", "A door left open is not a goodbye.", "I ask who closed it.")
    assert "sharpened" in got["why_moved"]
    assert w.read_stand(reply, has_prior=True)["move"] == "keep"
    for shape in ("### HOLD\nI stay.\n\n### SO\nI ask.", "HOLD — I stay.\nSO — I ask.", "- HOLD: I stay.\n- SO: I ask."):
        got = w.read_stand(shape)
        assert (got["holds"], got["so"]) == ("I stay.", "I ask."), shape


@pytest.mark.parametrize("reply, move, holds", [
    ("HOLD (CHANGE, because the gate was shut): I go.", "change", "I go."),
    ("### CHANGE\nThe gate was shut.\n### HOLD\nI go.", "change", "I go."),
    ("- CHANGE: the gate was shut.\n- HOLD: I go.", "change", "I go."),
    ("**CHANGE:** the gate was shut.\n**HOLD:** I go.", "change", "I go."),
    ("- LET GO: it was never mine.\n- HOLD: nothing now.", "let_go", "nothing now."),
    ("HOLD (this is a KEEP, not a CHANGE): I stay.", "keep", "I stay."),
    ("HOLD (a KEEP; I do not LET GO of it): I stay.", "keep", "I stay."),
    ("HOLD (what WOULD CHANGE IT is below): I stay.", "keep", "I stay."),
    ("> HOLD: the old one.\n\nHOLD: the new one.", "keep", "the new one."),
    ("HOLD — a word I am unsure of.\n\nHOLD: I stay.", "keep", "I stay."),
])
def test_a_move_is_never_written_down_as_another(reply, move, holds):
    got = w.read_stand(reply, has_prior=True)
    assert (got["move"], got["holds"]) == (move, holds)


def test_what_is_unclear_is_asked_again_and_a_not_yet_stays_one():
    for reply in ("HOLD — CHANGE, because the gate was shut: I go.", "HOLD (KEEP or CHANGE): I go.", "HOLD (I CHANGE nothing): I go.",
                  "I hold - more or less - the gate.", "Hold on, not so fast.", "SO I went home.", "> HOLD: the old one."):
        with pytest.raises(w.UnclearReply):
            w.read_stand(reply, has_prior=True)
    for reply in ("HOLD (this is a CHANGE): I go.", "HOLD (LET GO): nothing.", "CHANGE\nHOLD: I go."):
        with pytest.raises(w.MissingWhyMoved):
            w.read_stand(reply, has_prior=True)
    for reply in ("I looked.\n\nNOT YET.\n\nHOLD (what I would write): too big.", "I tried.\nNOT YET\nHOLD — I cannot."):
        assert w.read_stand(reply, has_prior=True)["move"] == "not_yet"
