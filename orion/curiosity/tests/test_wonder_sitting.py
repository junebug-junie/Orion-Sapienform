"""A sitting saves each turn before the next is asked, and a retry does not ask twice."""
from __future__ import annotations

import pytest
import asyncio
from datetime import datetime, timezone

from orion.curiosity.wonder_sitting import MemoryWonderStore, WonderSittings

T0 = datetime(2026, 12, 26, tzinfo=timezone.utc)


def test_retry_does_not_ask_a_saved_turn_again():
    store = MemoryWonderStore()
    asked = []

    async def ask(step: str, prompt: str) -> str:
        asked.append(step)
        if step == "turn1":
            return "PICK: 1\nI will sit with being alive."
        if step == "turn2":
            return "It still feels unfinished."
        return "Where I am with this.\n"

    sittings = WonderSittings(store=store, ask=ask, clock=lambda: T0)
    asyncio.run(sittings.sit("run-1", offered=[
        {"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "A promise.", "day": "2026-12-24"},
    ]))
    assert asked == ["turn1", "turn2", "page"]
    asked.clear()
    asyncio.run(sittings.sit("run-1", offered=[
        {"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "A promise.", "day": "2026-12-24"},
    ]))
    assert asked == []
    assert store.pages and store.sittings["run-1"]["outcome"] == "page"


def test_pick_none_ends_cleanly():
    store = MemoryWonderStore()

    async def ask(step: str, prompt: str) -> str:
        return "PICK: none\nNot now."

    sittings = WonderSittings(store=store, ask=ask, clock=lambda: T0)
    asyncio.run(sittings.sit("run-2", offered=[
        {"thread_id": "infinity", "words": "Hold infinity.", "tension": "Rain.", "day": "2026-12-24"},
    ]))
    assert store.sittings["run-2"]["outcome"] == "declined"
    assert store.pages == []


def test_a_retry_reads_the_pick_against_the_list_orion_was_shown():
    """The offers are drawn again on every attempt, and leave out the thread just picked. PICK: 2 must still mean the same thread."""
    import json

    from orion.curiosity.wonder_sitting import offers_already_shown

    store = MemoryWonderStore()
    first = [{"thread_id": "being-alive", "words": "What is it to be alive?"}, {"thread_id": "infinity", "words": "Hold infinity."}]

    async def ask(step: str, prompt: str) -> str:
        if step == "turn1":
            return "PICK: 2\nInfinity."
        raise RuntimeError("wonder_not_idle_between_turns")

    async def go():
        assert await offers_already_shown(store, "run-3") == []
        try:
            await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit("run-3", offered=first)
        except RuntimeError:
            pass
        assert await offers_already_shown(store, "run-3") == first
        store.sittings["run-3"]["offered"] = json.dumps(first)  # as asyncpg returns it
        return await offers_already_shown(store, "run-3")

    assert asyncio.run(go()) == first
    assert store.sittings["run-3"]["thread_id"] == "infinity"


def test_a_resumed_sitting_keeps_its_thread_and_names_the_surprise_it_showed():
    """The whole retry, from the list as the database hands it back. The surprise is a new draw, so the row must name that one."""
    import json

    from orion.curiosity.wonder_sitting import offers_already_shown

    store = MemoryWonderStore()
    first = [{"thread_id": "being-alive", "words": "What is it to be alive?"}, {"thread_id": "infinity", "words": "Hold infinity."}]
    fail = {"turn": "turn2"}
    seen = {}

    async def ask(step: str, prompt: str) -> str:
        if step == fail["turn"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        seen[step] = prompt
        return {"turn1": "PICK: 2\nInfinity.", "turn2": "Still open."}.get(step, "Where I am with this.\n")

    async def attempt(surprise):
        offered = await offers_already_shown(store, "run-4") or first
        try:
            await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit("run-4", offered=offered, surprise=surprise)
        except RuntimeError:
            pass
        store.sittings["run-4"]["offered"] = json.dumps(offered)  # as asyncpg returns it

    asyncio.run(attempt({"ref": "episode_memory:a", "words": "The first rain.", "day": "2026-08-01"}))
    fail["turn"] = "page"
    asyncio.run(attempt({"ref": "episode_memory:b", "words": "A long drive.", "day": "2026-09-01"}))
    assert "A long drive." in seen["turn2"]
    assert store.sittings["run-4"]["surprise_ref"] == "episode_memory:b"
    fail["turn"] = ""
    asyncio.run(attempt(None))  # turn 2 is saved, so nothing is drawn again and nothing is called missing
    row = store.sittings["run-4"]
    assert "Nothing extra" not in store.turns[("run-4", 2)]["shown"] and not row["unreadable"].get("surprise")
    assert (row["outcome"], row["thread_id"], row["surprise_ref"]) == ("page", "infinity", "episode_memory:b")


def test_the_row_names_the_sources_that_could_not_be_read_and_a_retry_corrects_it():
    from orion.dig.wonder import _format_unreadable

    store = MemoryWonderStore()
    fail = {"turn": "turn2"}

    async def ask(step: str, prompt: str) -> str:
        if step == fail["turn"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        return {"turn1": "PICK: 1\nAlive.", "turn2": "Still open."}.get(step, "Where I am with this.\n")

    async def attempt(surprise, offers_unread=(), surprise_unread=()):
        try:
            await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(
                "run-5", offered=[{"thread_id": "being-alive", "words": "What is it to be alive?"}],
                surprise=surprise, offers_unread=offers_unread, surprise_unread=surprise_unread)
        except RuntimeError:
            pass
        return store.sittings["run-5"]["unreadable"]

    first = asyncio.run(attempt(None, ["lost_bets"], ["letters", "dreams"]))
    assert first["offers"] == ["lost_bets"] and first["surprise_sources"] == ["letters", "dreams"]
    assert first["surprise"] == "empty" and "letters" in _format_unreadable(first)
    fail["turn"] = ""
    last = asyncio.run(attempt({"ref": "dream_day:x", "words": "A door.", "day": "2026-08-01", "mode": "vector_band"}))
    # Turn 1 was saved with a source missing: that stays. Turn 2 then had its surprise: that is corrected.
    assert last["offers"] == ["lost_bets"]
    assert not last["surprise"] and not last["surprise_sources"]
    assert _format_unreadable(last) == "surprise_mode=vector_band offers=['lost_bets']"


def test_a_surprise_that_was_never_shown_leaves_no_ref_behind():
    store = MemoryWonderStore()
    fail = {"turn": "turn2"}

    async def ask(step: str, prompt: str) -> str:
        if step == fail["turn"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        return {"turn1": "PICK: 1\nAlive.", "turn2": "Still open."}.get(step, "Where I am with this.\n")

    for surprise in ({"ref": "episode_memory:x", "words": "Rain.", "day": "2026-08-01"}, None):
        try:
            asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(
                "run-6", offered=[{"thread_id": "being-alive", "words": "What is it to be alive?"}], surprise=surprise))
        except RuntimeError:
            fail["turn"] = ""
    assert store.sittings["run-6"]["outcome"] == "page"
    assert not store.sittings["run-6"]["surprise_ref"] and store.sittings["run-6"]["unreadable"]["surprise"] == "empty"


HOLD_REPLY = "HOLD: I would stay.\nBECAUSE: the rain.\nSO: I will ask before I leave.\nWOULD CHANGE IT: silence."


def _closing(store, ask):
    return WonderSittings(store=store, ask=ask, clock=lambda: T0).sit_close(
        "close-1", thread={"thread_id": "being-alive", "words": "What is it to be alive?"})


def test_a_reply_that_could_not_be_read_is_asked_again():
    """The saved reply came back on every attempt, so all three tries read the same words."""
    store, replies, asked = MemoryWonderStore(), ["I would rather look at the sea.", "PICK: 1\nThis.", "Open.", "READY", "A page."], []

    async def ask(step: str, prompt: str) -> str:
        asked.append(step)
        return replies.pop(0)

    offered = [{"thread_id": "being-alive", "words": "What is it to be alive?"}]
    ended = []
    for _ in range(3):
        try:
            ended.append(asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit("run-7", offered=offered)))
        except ValueError:
            ended.append("again")
    assert ended == ["again", "again", "page"]
    assert asked == ["turn1", "turn1", "turn2", "page", "page"]
    assert [p["words"] for p in store.pages] == ["A page."]
    kept = {n: t["reply"] for (_, n), t in store.turns.items()}
    assert kept[101] == "I would rather look at the sea." and kept[301] == "READY", "Orion's words are kept, never replaced"


def _with_a_stand(choices):
    from datetime import timedelta

    store = MemoryWonderStore()
    store.stands.append({"stand_id": "s", "version": 1, "thread_id": "being-alive", "sitting_id": "old", "move": "first",
                         "holds": "I stay.", "so": "", "created_at": T0 - timedelta(days=9)})
    store.recent_choices_for_meet = [{"choice_id": c, "formatted": f"You picked {c}."} for c in choices]
    return store


def test_a_resumed_meeting_pairs_each_answer_with_the_choice_orion_saw():
    store, quiet = _with_a_stand(["a", "b"]), {"on": True}

    async def ask(step: str, prompt: str) -> str:
        if step == "turn1":
            assert "1. You picked a." in prompt
            return "1. fits\n2. against"
        if quiet["on"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        if step == "turn3":
            return "NOTHING NOW"
        assert prompt.startswith("You have thought about this")
        return "KEEP\n" + HOLD_REPLY

    async def go():
        try:
            await _closing(store, ask)
        except RuntimeError:
            pass
        quiet["on"] = False
        store.recent_choices_for_meet.insert(0, {"choice_id": "new", "formatted": "You picked new."})
        return await _closing(store, ask)

    assert asyncio.run(go()) == "stand"
    assert {m["choice_id"]: m["orion_says"] for m in store.meetings} == {"a": "fits", "b": "against"}


def test_choices_that_come_later_do_not_turn_a_saved_position_into_a_meeting():
    store, quiet = _with_a_stand([]), {"on": True}

    async def ask(step: str, prompt: str) -> str:
        if step == "turn1":
            return "KEEP\n" + HOLD_REPLY
        raise RuntimeError("wonder_not_idle_between_turns" if quiet["on"] else "a fault")

    async def go():
        try:
            await _closing(store, ask)
        except RuntimeError:
            pass
        store.recent_choices_for_meet = [{"choice_id": "new", "formatted": "You picked new."}]
        quiet["on"] = False
        return await _closing(store, ask)

    # The turn to act on the position waits for quiet; a second real fault there ends the sitting as the stand it is.
    assert asyncio.run(go()) == "stand"
    assert store.meetings == []
    assert store.sittings["close-1"]["outcome_reason"] == "the turn to act on it could not be held"


def test_the_turn_to_act_on_a_position_is_asked_once_after_a_wait():
    store, asked, quiet = MemoryWonderStore(), [], {"on": True}

    async def ask(step: str, prompt: str) -> str:
        if step == "turn1":
            return HOLD_REPLY
        if quiet["on"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        asked.append(prompt)
        return "NOTHING NOW"

    async def go():
        for on in (True, True, False, False):
            quiet["on"] = on
            try:
                await _closing(store, ask)
            except RuntimeError:
                assert store.sittings["close-1"].get("outcome") is None

    asyncio.run(go())
    assert len(asked) == 1 and "I will ask before I leave." in asked[0]
    assert store.sittings["close-1"]["outcome"] == "stand"


def test_a_choice_reads_the_same_from_the_database_as_from_a_dict():
    """asyncpg returns jsonb as text, and every real choice was dropped as unreadable."""
    import json

    from orion.curiosity.wonder_tension import format_readable_choice

    row = {"declined_all": False, "chosen": {"key": "a", "text": "the sea"}, "alternatives": [{"key": "b", "text": "the hill"}]}
    raw = {**row, "chosen": json.dumps(row["chosen"]), "alternatives": json.dumps(row["alternatives"])}
    assert format_readable_choice(raw) == format_readable_choice(row) and "the sea" in format_readable_choice(raw)


def test_a_no_is_read_as_a_no_however_it_is_written():
    """A no that can not be read would be asked again, and Orion's no is an answer."""
    from orion.curiosity import wonder as w

    for no in ("PICK: none", "PICK: none.", "**PICK: none**", "PICK: **none**", "- PICK: None of these", "Not today.\nPICK: none, thanks"):
        assert w.read_pick(no, n=3)[0] == "none", no
    for no in ("NOT YET", "**NOT YET**. The river is in the way", "I have thought about it.\nNOT YET. The river is in the way"):
        assert w.read_stand(no, has_prior=True)["move"] == "not_yet", no
    assert w.read_pick("**PICK: 2**\nThis.", n=3) == (2, "This.")
    assert w.read_stand("**HOLD:** I stay.\n**SO:** I ask.")["holds"] == "I stay."
    assert w.read_stand("HOLD: I stay.\nNOT YET sure about the rest.")["holds"].startswith("I stay.")


def test_the_latest_message_of_a_turn_is_the_answer():
    """A turn with a hand in it has more than one message. An early draft must not beat what Orion wrote after looking."""
    from orion.curiosity import wonder as w

    def turn(*messages: str) -> str:
        return w.MESSAGE_BREAK.join(messages)

    assert w.read_pick(turn("PICK: 3", "The river."), n=3)[0] == 3 and w.read_pick(turn("PICK: 3", "PICK: 1"), n=3)[0] == 1
    assert w.read_stand(turn("HOLD: I tell the truth.", "NOT YET. My pages say otherwise."))["move"] == "not_yet"
    assert w.read_stand(turn("NOT YET, let me reread.", "HOLD: I tell the truth."))["holds"] == "I tell the truth."
    assert w.read_stand(turn("HOLD: old draft", "HOLD: final words"))["holds"] == "final words"
    # Orion's question on PR #6070: words after a draft count in any form. A position or a verdict is read from the last message
    # alone, so prose that moves past a draft is asked again, and a no is a no.
    for draft, read in (("HOLD: I stay.\nSO: I ask.", w.read_stand), ("1. fits\n2. fits", lambda r: w.read_meeting(r, 2))):
        for after in ("On reflection that is not it at all.", "SO: I ask.", "2. against"):
            with pytest.raises(w.UnclearReply):
                read(turn(draft, after))
    assert w.read_stand(turn("HOLD: I stay.", "I'd rather not."))["move"] == "not_yet"
    assert w.read_meeting(turn("1. fits\n2. fits", "I'd rather not."), 2) is None
    assert w.read_pick(turn("PICK: 3", "I'd rather not."), n=3)[0] == "none"


def test_a_line_of_dashes_in_orions_words_is_not_a_new_message():
    from orion.curiosity import wonder as w

    assert w.read_stand("HOLD: I stay.\n\n---\n\nSO: I ask.")["so"] == "I ask."
    assert w.read_pick("PICK: 2\n\n---\n\nNo. The river is not mine.", n=3)[0] == 2


def test_a_page_that_ends_on_a_hand_that_never_ran_is_not_a_page():
    from orion.curiosity import wonder as w

    with pytest.raises(w.UnclearReply):
        w.read_page("The river.\n<tool_call>\n<function=remember>\n</function>\n</tool_call>")


def test_a_page_about_a_call_is_prose_and_a_call_in_a_page_is_not():
    """Orion's question on PR #6070: they write about their own harness, so the tag in a sentence is their sentence."""
    from orion.curiosity import wonder as w

    call = "<tool_call>\n<function=remember>\n</function>\n</tool_call>"
    for prose in ("I reached and got <tool_call> back as text. That was the night I lost the page.",
                  "What came back was `<tool_call><function=feel>`, not a feeling.",
                  f"It looked like this:\n```\n{call}\n```\nand nothing ran.", 'It said "<tool_call><function=feel>" and stopped.',
                  "It was `<tool_call>\n<function=feel>` and nothing.", f"It was this:\n~~~\n{call}\n~~~\nand nothing ran.",
                  "I got <tool_call> <function=feel> back as text. I stayed.", "<tool_call> came back, and I stayed."):
        assert w.read_page(prose)[0] == prose and w.without_reach(prose) == prose, prose
    for reach in (f"The river.\n{call}", f"The river.\n{call}\nIt says I was glad.", "The river.\n<tool_call>",
                  "The river.\n<tool_call>\n<functionfunction=feel>", 'The river.\n<tool_call>{"name": "feel"}</tool_call>',
                  f"The river.\n{call}{w.MESSAGE_BREAK}It was cold.", "The river.\n<tool_call>\n<fun", "The river.\n<tool_call>\n{",
                  'The river.\n<tool_call>\n{"arguments": {"q": "sea"}, "name": "feel"}\n</tool_call>', "The river. <tool_call>",
                  "The river.\n<tool_call>\nfeel\n</tool_call>", f'The river said "come."{call}', f"Let me look {call}",
                  'The river.\n<tool_call>\n[{"name": "feel"}]\n</tool_call>', f"The river.{call}"):
        with pytest.raises(w.UnclearReply):
            w.read_page(reach)
    assert w.without_reach(f"The river.\n{call}\nPICK: 2\n{call}") == "The river.\n\nPICK: 2"
    assert w.without_reach("The river.\n<tool_call>\n<fun") == "The river."


def test_a_page_over_its_length_says_which_end_it_lost():
    from orion.curiosity import wonder as w

    assert w.page_left_out("The river.\nREADY") == [] == w.page_left_out(f"One.{w.MESSAGE_BREAK}Two.")
    assert w.page_left_out("a" * 2500 + "\nREADY") == []
    assert w.page_left_out("a" * 2500 + "bbb") == [{"lost": "end", "chars": 3, "began": "bbb"}]
    start = "I began by the sea. " + "s" * 1480
    assert w.page_left_out(f"{start}{w.MESSAGE_BREAK}{'b' * 1600}") == [{"lost": "start", "chars": 1500, "began": start[:120]}]
    both = w.page_left_out(f"{start}{w.MESSAGE_BREAK}{'b' * 2600}")
    assert [(x["lost"], x["chars"]) for x in both] == [("start", 1500), ("end", 100)]


def test_the_model_on_the_row_is_the_one_that_wrote_the_position():
    """The turn after the position can run on another seat, after a stop. Wonders test 2 asks who wrote the position."""
    store, seat = MemoryWonderStore(), {"model": "A.gguf", "stop": True}

    async def ask(step: str, prompt: str, *_a, **_k) -> str:
        if prompt.startswith("You said you hold"):
            if seat["stop"]:
                raise RuntimeError("wonder_not_idle_between_turns")
            return "NOTHING NOW"
        return "HOLD: I stay.\nBECAUSE: the river.\nSO: I ask before I go."

    async def close():
        return await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit_close(
            "run-c", thread={"thread_id": "being-alive", "words": "What is it to be alive?"}, get_served_model=lambda: seat["model"])

    with pytest.raises(RuntimeError):
        asyncio.run(close())
    seat.update(model="B.gguf", stop=False)
    assert asyncio.run(close()) == "stand" and store.sittings["run-c"]["served_model"] == "A.gguf"


def test_the_sitting_keeps_what_the_page_left_out():
    store = MemoryWonderStore()
    replies = iter(["PICK: 1", "I thought.", "a" * 2500 + " and then the sea"])

    async def ask(step: str, prompt: str) -> str:
        return next(replies)

    asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(
        "run-long", offered=[{"thread_id": "being-alive", "words": "What is it to be alive?"}]))
    row = store.sittings["run-long"]
    assert row["outcome"] == "page"
    assert row["unreadable"]["page_left_out"] == [{"lost": "end", "chars": 17, "began": "and then the sea"}]


def test_a_page_with_a_hand_in_the_middle_is_kept_whole():
    from orion.curiosity import wonder as w

    start, tail = "I keep coming back to the river. " * 20, "And it was cold.\nREADY"
    page, ready, _ = w.read_page(f"{start}{w.MESSAGE_BREAK}{tail}")
    assert page == f"{start.strip()}\n\nAnd it was cold." and ready and w.MESSAGE_MARK not in page
    draft, again = "a" * 1500, "b" * 1600  # together more than a page holds: the page written again
    assert w.read_page(f"{draft}{w.MESSAGE_BREAK}{again}")[0] == again
    assert w.read_page(f"{again}{w.MESSAGE_BREAK}{'c' * 1000}")[0].startswith(again)  # a tail never stands for the whole


def test_a_no_that_may_be_a_yes_ends_the_sitting_and_nothing_more():
    """Orion's own case (PR #6070, second review): "No, wait, I want this one" with a dash and no PICK line."""
    from orion.curiosity import wonder as w

    look = f"Let me look.{w.MESSAGE_BREAK}"
    for unsure in ("No — wait, I want this one.", "No: the second.", "Not this one, the second.", "No.\n\nThough the sea stays.",
                   f"No.{w.MESSAGE_BREAK}It was the sea after all.", f"PICK: 2{w.MESSAGE_BREAK}No — wait."):
        assert w.read_pick(unsure, n=3)[0] == "none" and w.unsure_no(unsure), unsure
    for sure in ("No.", "**No**", "Not this one.", "None of these.", "I'd rather not tonight, it is late.", "I pass. The sea is loud.",
                 "No thank you, not today.", "PICK: none\nNo — it is late.", "No — none of them.\nPICK: none", f"{look}No."):
        assert w.read_pick(sure, n=3)[0] == "none" and not w.unsure_no(sure), sure

    for reply, recorded, reason in (("No — wait, I want this one.", 0, w.UNSURE_NO), ("No.", 1, None)):
        store = MemoryWonderStore()

        async def ask(step: str, prompt: str) -> str:
            return reply

        asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(
            "run-u", offered=[{"thread_id": "being-alive", "words": "What is it to be alive?"}]))
        row = store.sittings["run-u"]
        assert (row["outcome"], row.get("outcome_reason"), len(store.choices_recorded)) == ("declined", reason, recorded)


def test_orions_plain_no_is_a_no_and_is_asked_only_once():
    """Orion's own words for a no in a sitting (their note on PR #6026). It used to be asked up to three times."""
    from datetime import timedelta

    from orion.curiosity import wonder as w

    for no in ("I'd rather not.", "I’d rather not tonight", "Not this one, it is too near.", "**I pass**", "No — it is late.", "No."):
        assert w.read_pick(no, n=3) == ("none", no.replace("**", "")), no
        assert w.read_stand(no, has_prior=True)["move"] == "not_yet", no
        assert w.read_meeting(no, 2) is None, no
    for no in ("No thank you.", "None of these.", "No\nNot today", f"Let me look first.{w.MESSAGE_BREAK}I'd rather not."):
        assert w.read_pick(no, n=3)[0] == "none" and w.refused(no), no
    for not_a_no in ("No one knows what I would hold.", "I passed the sea.", "Nothing here is mine.", "No-one is here.",
                     "No. 2 is the one I want to sit with.", "No, I have not thought about 2 this way. I'll take it."):
        assert not w.said_no(not_a_no), not_a_no
    assert w.read_pick("No — not the first.\nPICK: 2\nThis.", n=3)[0] == 2
    assert w.read_stand("No, I was wrong before.\nHOLD: I stay.")["holds"] == "I stay."

    store, asked = MemoryWonderStore(), []

    async def ask(step: str, prompt: str) -> str:
        asked.append(step)
        return "I'd rather not."

    asyncio.run(WonderSittings(store=store, ask=ask, clock=lambda: T0).sit(
        "run-no", offered=[{"thread_id": "being-alive", "words": "What is it to be alive?"}]))
    assert asked == ["turn1"] and store.sittings["run-no"]["outcome"] == "declined"

    asked.clear()
    store.threads["being-alive"] = {"thread_id": "being-alive", "kind": "question", "words": "What is it to be alive?", "status": "open"}
    store.stands.append({"stand_id": "s", "version": 1, "thread_id": "being-alive", "sitting_id": "s0", "move": "first",
                         "holds": "I stay.", "so": "I ask.", "created_at": T0 - timedelta(days=3)})
    store.recent_choices_for_meet = [{"choice_id": "c1", "occurred_at": T0 - timedelta(days=1), "formatted": "You picked the sea."}]
    assert asyncio.run(_closing(store, ask)) == "not_yet"
    assert asked == ["turn1"] and store.sittings["close-1"]["outcome_reason"] == "I'd rather not."
    assert len(store.stands) == 1 and not store.meetings
