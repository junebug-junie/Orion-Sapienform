"""Who is at the car (scripts/car_door.py): what Hub keeps for one drive, and what can change it.

The turn itself is in test_car_door_turn.py, the socket in test_car_door_socket.py."""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.schemas.listener import ListenerV1, SpokenNameV1, juniper_alone
from test_durable_chat_turn_patch1 import _FakeRedis

UNKNOWN = ListenerV1(kind="unknown")


def claim(name, words=None, introduces="themself", denied=False):
    return SpokenNameV1(name=name, words=words or f"I'm {name}", introduces=introduces, denied=denied)


def someone(speaker):
    return ListenerV1(kind="someone", people=[speaker])


@pytest.fixture
def drive(monkeypatch):
    """A lease that lives until the test ends it, and Hub's Redis."""
    from scripts import car_door as door
    from scripts import explore_talk

    class Redis(_FakeRedis):
        down = False

        async def get(self, key):
            if self.down:
                raise ConnectionError("no redis")
            return await super().get(key)

    world = SimpleNamespace(door=door, lease="lease-1", status="live", redis=Redis(), ends_in=300)
    monkeypatch.setattr(door, "_drives", {})
    monkeypatch.setattr(door, "_shown", {})
    monkeypatch.setattr(door, "_unsaid", deque())
    monkeypatch.setattr(door, "_save_lock", asyncio.Lock())
    monkeypatch.setattr(door, "_redis", lambda: world.redis)
    monkeypatch.setattr(door, "on", lambda: True)
    monkeypatch.setattr(explore_talk.clock, "_lease_state", lambda: SimpleNamespace(orion_session=SimpleNamespace(
        status=world.status, lease_id=world.lease, expires_at=datetime.now(timezone.utc) + timedelta(seconds=world.ends_in))))
    world.choose = lambda **kw: door.choose(drive_id=world.lease, **kw)    # a page that shows the drive that runs
    world.restart = lambda: (door._drives.clear(), door._shown.clear())
    return world


def is_(turn, speaker, listener, basis="said_so"):
    return (turn.speaker, turn.listener, turn.basis) == (speaker, listener, basis) and (
        turn.said.speaker, turn.said.speaker_basis, turn.said.door) == (speaker, basis, "car")


@pytest.mark.asyncio
async def test_nobody_is_known_until_somebody_says_so(drive):
    turn = await drive.door.message("conn")
    assert is_(turn, "unknown", UNKNOWN, "none") and turn.session_id == "car-lease-1" and turn.fenced and not turn.no_write


@pytest.mark.asyncio
async def test_a_spoken_name_holds_for_the_drive_and_ends_with_the_lease(drive):
    first = await drive.door.message("conn")
    assert await first.heard(claim("Sam"), "Hi, I'm Sam") is True and is_(first, "car:sam", someone("car:sam"))
    assert is_(await drive.door.message("conn"), "car:sam", someone("car:sam"))
    drive.restart()
    assert is_(await drive.door.message("conn"), "car:sam", someone("car:sam")), "a Hub restart does not forget the drive"
    drive.lease = "lease-2"
    after = await drive.door.message("conn")
    assert is_(after, "unknown", UNKNOWN, "none") and after.session_id == "car-lease-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("found, said", [
    (claim("Sam"), "Where is Sam?"), (claim("Juniper"), "Tell Juniper hi"), (claim("Sam", "hello"), "hello"),
    (claim("Juniper", "tell Juniper hi", "somebody_else"), "tell Juniper hi"), (claim("great", "this is great", "nobody"), "this is great"),
    (claim("Sam", "I am not Sam", denied=True), "I am not Sam")])
async def test_a_name_that_nobody_gave_as_their_own_changes_nothing(drive, found, said):
    turn = await drive.door.message("conn")
    assert await turn.heard(found, said) is False and turn.listened
    assert is_(turn, "unknown", UNKNOWN, "none") and is_(await drive.door.message("conn"), "unknown", UNKNOWN, "none")


@pytest.mark.asyncio
async def test_two_people_are_two_people(drive):
    await (await drive.door.message("conn")).heard(claim("Sam"), "I'm Sam")
    second = await drive.door.message("conn")
    assert await second.heard(claim("Kit"), "And I'm Kit") is True
    both = ListenerV1(kind="several", people=["car:kit", "car:sam"])
    assert is_(second, "car:kit", both), "Sam is still there and hears it, so Kit gets nothing that was between Kit and Orion alone"
    again = await drive.door.message("conn")
    await again.heard(claim("Sam"), "I'm Sam again")
    assert is_(again, "car:sam:2", ListenerV1(kind="several", people=["car:kit", "car:sam", "car:sam:2"])), "nobody knows that it is the same Sam"


@pytest.mark.asyncio
async def test_two_people_with_one_name_do_not_share_their_lines(drive):
    """The id is what a person's own lines are read by."""
    async def says_sam():
        turn = await drive.door.message("conn")
        await turn.heard(claim("Sam"), "I'm Sam")
        return turn.speaker
    assert [await says_sam(), await says_sam()] == ["car:sam", "car:sam"], "the same person says it again"
    await drive.choose(who="unknown")
    assert await says_sam() == "car:sam:2"
    drive.restart()
    await drive.choose(who="name", name="Sam")
    assert await says_sam() == (await drive.door.message("conn")).speaker == "car:sam:3", "the panel and the voice mean one person"
    drive.status = "ended"
    assert await says_sam() != await says_sam(), "without a lease nothing is remembered, so each is somebody new"


@pytest.mark.asyncio
async def test_saying_i_am_juniper_opens_nothing(drive):
    turn = await drive.door.message("conn")
    assert await turn.heard(claim("Juniper"), "I'm Juniper") is False, "who hears it did not change"
    assert is_(turn, "unknown", UNKNOWN, "none") and turn.fenced, "her words need more than somebody saying so"
    later = await drive.door.message("conn")
    assert is_(later, "unknown", UNKNOWN, "none") and later.lines_with_her_alone() == [] and later.facts().name == "Juniper"
    sam = await drive.door.message("conn")
    await sam.heard(claim("Sam"), "I'm Sam")
    assert is_(sam, "car:sam", UNKNOWN), "the one who said Juniper is still there, and nobody knows who that is"


@pytest.mark.asyncio
async def test_only_the_panel_opens_her_context_and_a_voice_closes_it(drive):
    await drive.choose(who="just_me")
    hers = await drive.door.message("conn")
    assert is_(hers, "juniper", juniper_alone()) and not hers.fenced
    assert await hers.heard(claim("Juniper"), "I'm Juniper") is False and not hers.fenced
    walks_up = await drive.door.message("conn")
    assert await walks_up.heard(claim("Sam"), "Hi, I'm Sam") is True and walks_up.fenced
    assert is_(walks_up, "car:sam", ListenerV1(kind="several", people=["car:sam", "juniper"]))
    after = await drive.door.message("conn")
    assert after.fenced and (await drive.door.state())["who"] == "name", "nothing but the panel opens it again"
    await drive.choose(who="just_me")
    assert not (await drive.door.message("conn")).fenced


@pytest.mark.asyncio
async def test_the_panel_wins_over_words_said_before_it(drive):
    waiting = await drive.door.message("conn")
    await drive.choose(who="just_me")
    waiting.refresh()
    assert waiting.fenced, "words said before she chose are not hers by her choice"
    assert await waiting.heard(claim("Sam"), "I'm Sam") is True and waiting.speaker == "car:sam"
    assert not (await drive.door.message("conn")).fenced, "an older message does not undo a newer press"


@pytest.mark.asyncio
async def test_a_message_that_waited_is_closed_by_what_was_said_or_chosen_meanwhile(drive):
    await drive.choose(who="just_me")
    speaking, waiting = await drive.door.message("conn"), await drive.door.message("conn")
    await speaking.heard(claim("Sam"), "I'm Sam")
    waiting.refresh()
    assert waiting.fenced and waiting.speaker == "car:sam"
    await drive.choose(who="just_me")
    waiting = await drive.door.message("conn")
    await drive.choose(who="unknown")
    waiting.refresh()
    assert waiting.fenced and waiting.listener == UNKNOWN


@pytest.mark.asyncio
async def test_the_panel_names_somebody(drive):
    out = await drive.choose(who="name", name=" Mary  Ann ")
    assert (out["who"], out["name"], out["saved"], out["said_out_loud"]) == ("name", "Mary Ann", True, False)
    assert is_(await drive.door.message("conn"), "car:mary_ann", someone("car:mary_ann"))
    for bad in ("", None, "one two three four five", "juniper", "..."):
        with pytest.raises(ValueError):
            await drive.choose(who="name", name=bad)
    assert is_(await drive.door.message("conn"), "car:mary_ann", someone("car:mary_ann")), "a refused name changes nothing"


@pytest.mark.asyncio
async def test_without_a_drive_nobody_can_be_chosen_and_nobody_is_known(drive):
    await drive.choose(who="just_me")
    for end in ({"status": "ended"}, {"status": "live", "ends_in": -1}, {"status": "live", "ends_in": 300, "lease": "lease-9"}):
        vars(drive).update(end)
        if drive.lease == "lease-1":
            with pytest.raises(drive.door.NoDrive):
                await drive.choose(who="just_me")
            assert (await drive.door.state())["live"] is False
        turn = await drive.door.message("conn")
        assert turn.fenced and turn.speaker == "unknown"


@pytest.mark.asyncio
async def test_a_record_that_cannot_be_read_knows_nobody_and_keeps_nothing(drive):
    await drive.choose(who="just_me", keep=False)
    drive.restart()
    drive.redis.down = True
    turn = await drive.door.message("conn")
    assert turn.fenced and turn.no_write
    with pytest.raises(drive.door.NoDrive):
        await drive.choose(who="just_me")
    drive.redis.down = False
    assert not (await drive.door.message("conn")).fenced, "and the next message asks again"


@pytest.mark.asyncio
async def test_each_person_is_told_once_a_drive_that_nothing_is_hidden_from_juniper(drive):
    async def says(name=None, reply="Hello."):
        turn = await drive.door.message("conn")
        if name:
            await turn.heard(claim(name), f"I'm {name}")
        told = turn.facts().tell_not_hidden
        if reply:
            await turn.replied(turn_id="t", words="hi", reply=reply)
        return told
    assert await says(reply="") is True and await says() is True, "a turn that gave no reply told nobody"
    assert await says() is False
    assert await says("Sam") is True and await says() is False
    drive.restart()
    assert await says() is False
    assert await says("Kit") is True and await says("Juniper") is False
    drive.lease = "lease-2"
    assert await says("Sam") is True
    own = await drive.door.orions_own_line("conn")
    drive.lease = "lease-3"
    assert (await drive.door.orions_own_line("conn")).facts().tell_not_hidden is False and own.facts().own_line is True


@pytest.mark.asyncio
async def test_orions_own_line_hears_no_name(drive):
    own = await drive.door.orions_own_line("conn")
    assert await own.heard(claim("Sam"), "I'm Sam") is False and (await drive.door.message("conn")).speaker == "unknown"


@pytest.mark.asyncio
async def test_what_is_not_to_be_kept_is_not_kept_from_that_press_on(drive):
    sam = await drive.door.message("conn")
    await sam.replied(turn_id="a", words="hello", reply="Hi.")
    assert [line["content"] for line in (await drive.door.state())["lines"]] == ["hello", "Hi."]
    waiting = await drive.door.message("conn")
    out = await drive.choose(keep=False)
    assert out["keep"] is False and out["lines"] == [] and out["who"] == "unknown", "it says nothing about who is there"
    waiting.refresh()
    assert waiting.no_write
    await waiting.replied(turn_id="b", words="secret", reply="Ok.")
    assert (await drive.door.state())["lines"] == [] and drive.door.keeps_words("lease-1") is False
    assert "secret" not in str(drive.redis.keys) and "hello" not in str(drive.redis.keys)
    drive.restart()
    assert (await drive.door.message("conn")).no_write
    drive.lease = "lease-2"
    assert not (await drive.door.message("conn")).no_write


@pytest.mark.asyncio
async def test_a_turn_with_her_alone_reads_only_what_was_said_with_her_alone(drive):
    stranger = await drive.door.message("conn")
    await stranger.replied(turn_id="a", words="from a stranger", reply="to a stranger")
    await drive.choose(who="just_me")
    hers = await drive.door.message("conn")
    await hers.replied(turn_id="b", words="from her", reply="to her")
    assert [line["content"] for line in (await drive.door.message("conn")).lines_with_her_alone()] == ["from her", "to her"]
    await drive.choose(who="unknown")
    assert (await drive.door.message("conn")).lines_with_her_alone() == []


@pytest.mark.asyncio
async def test_with_the_switch_off_there_is_no_door(drive, monkeypatch):
    from scripts import explore_talk

    monkeypatch.setattr(drive.door, "on", lambda: False)
    assert await drive.door.state() == {"on": False} and drive.door.keeps_words("lease-1") is True
    monkeypatch.setattr(explore_talk.clock, "_socket", "conn", raising=False)
    monkeypatch.setattr(explore_talk, "_browser_sessions", {"page": "her-thread"})
    monkeypatch.setattr(explore_talk, "_car_sockets", {"conn": {"lease_id": "lease-1", "session_id": None}})
    explore_talk.clock.attach_car_socket("conn")
    try:
        assert explore_talk.clock_browser_session() == "her-thread"
        monkeypatch.setattr(drive.door, "on", lambda: True)
        assert explore_talk.clock_browser_session() == "car-lease-1", "with it on, a line of Orion's own needs no page of hers"
        drive.status = "ended"
        assert explore_talk.clock_browser_session() is None
    finally:
        explore_talk.clock.detach_car_socket()


# ---- before anything is said there -------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("what, said", [
    (None, True), ("just_me_again", True), ("unknown", False), ("name", False), ("said", False), ("clip", False), ("hello", True),
    ("new_lease", False), ("lease_ended", False), ("clip_then_just_me", True)])
async def test_a_reply_for_juniper_alone_is_said_only_while_she_is(drive, what, said):
    await drive.choose(who="just_me")
    turn = await drive.door.message("conn")
    if what in ("unknown", "name"):
        await drive.choose(who=what, name="Sam")
    elif what == "just_me_again":
        await drive.choose(who="just_me")
    elif what == "new_lease":
        drive.lease = "lease-2"
    elif what == "lease_ended":
        drive.status = "ended"
    elif what == "hello":
        await drive.door.message("conn", speaks=False)    # the car's program says hello again, with no words in it
    elif what:
        walks_up = await drive.door.message("conn")
        if what == "said":
            await walks_up.heard(claim("Sam"), "I'm Sam")
        elif what == "clip_then_just_me":
            await drive.choose(who="just_me")
    assert turn.may_say("PRIVATE") is said and turn.may_say("PRIVATE") is said
    drive.status, shown = "live", (await drive.door.state())["unsaid"]
    assert [line["content"] for line in shown] == ([] if said else ["PRIVATE"]), "her page has it, once, whatever drive runs by then"
    assert turn.may_say(to_anybody=True) is (what != "new_lease"), "a line for anybody needs only the same drive"


@pytest.mark.asyncio
async def test_what_was_written_for_somebody_is_said_to_nobody_else(drive):
    unknown = await drive.door.message("conn")
    sam = await drive.door.message("conn")
    await sam.heard(claim("Sam"), "I'm Sam")
    await drive.door.message("conn")
    assert unknown.may_say("x") and sam.may_say("x"), "nothing in the first is private, and Sam goes on talking"
    kit = await drive.door.message("conn")
    await kit.heard(claim("Kit"), "I'm Kit")
    assert unknown.may_say("x") and not sam.may_say("for Sam") and kit.may_say("x")
    assert (await drive.door.state())["unsaid"] == [], "it was not Juniper's"
    drive.lease = "lease-2"
    assert not unknown.may_say("x") and not kit.may_say("x")


@pytest.mark.asyncio
async def test_a_reply_that_was_not_said_leaves_her_page_after_a_while_and_when_she_says_so(drive, monkeypatch):
    async def not_said():
        turn = await drive.door.message("conn")
        await drive.choose(who="unknown")
        assert not turn.may_say("PRIVATE")
        await drive.choose(who="just_me")
    await drive.choose(who="just_me", keep=False)
    await not_said()
    assert len((await drive.door.state())["unsaid"]) == 1 and "PRIVATE" not in str(drive.redis.keys), "also when nothing is kept: it is all she gets"
    await drive.choose(keep=False)
    assert (await drive.door.state())["unsaid"] == []
    await not_said()
    monkeypatch.setattr(drive.door, "_UNSAID_SHOWN_SEC", 0.0)
    assert (await drive.door.state())["unsaid"] == []


@pytest.mark.asyncio
async def test_a_choice_is_for_the_drive_the_page_showed(drive):
    shown = (await drive.door.state())["drive"]
    drive.lease = "lease-2"
    with pytest.raises(drive.door.OtherDrive):
        await drive.door.choose(drive_id=shown, who="just_me")
    assert (await drive.door.message("conn")).fenced and (await drive.door.state())["drive"] == "lease-2"


@pytest.mark.asyncio
async def test_a_record_asks_the_drive_it_is_about(drive):
    """The clock's row of a line is written when the line is over. Another drive can be running by then."""
    await drive.choose(who="just_me", keep=False)
    drive.lease = "lease-2"
    await drive.choose(who="just_me")
    assert drive.door.keeps_words("lease-1") is False and drive.door.keeps_words("lease-2") is True
    assert drive.door.keeps_words("lease-9") is False and drive.door.keeps_words(None) is False
