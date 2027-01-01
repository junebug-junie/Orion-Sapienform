"""One turn from the car through the real unified turn: who hears it, what is stored under whose name, and what is kept.

Only orion-thought, the governor and Hub's own reads are stand-ins (test_listener_fence_hub.turn)."""
from __future__ import annotations

import pytest

from orion.regulation.juniper_turns import is_juniper_turn
from orion.schemas.listener import ListenerV1
from orion.schemas.said import SaidV1, somebody_elses_words
from test_car_door import claim, drive, someone  # noqa: F401 -- drive is the fixture
from test_listener_fence_hub import LISTENERS, SOMEONE, mark, turn


def words(name):
    """A claim that holds: the message of these tests is "I'm <name>"."""
    return {"user_message": f"I'm {name}", "hears": claim(name)}


async def at_the_car(monkeypatch, drive, door=None, **more):  # noqa: F811
    door = door or await drive.door.message("conn")
    out = await turn(monkeypatch, at_the_door=door, utterance_origin=None, turn_origin="car_voice", session_id=door.session_id, **more)
    return out, door


def rows(out):
    """What orion-sql-writer would store of the turn and its two lines."""
    kept = {}
    for channel, envelope in out.published:
        payload = envelope.payload if isinstance(envelope.payload, dict) else envelope.payload.model_dump(mode="json")
        kept.setdefault(channel, []).append(payload)
    return kept


def turn_row(out):
    (row,) = rows(out)["orion:chat:history:turn"]
    return row


@pytest.mark.asyncio
async def test_an_unknown_person_gets_nothing_and_is_nobody_in_the_row(monkeypatch, drive):  # noqa: F811
    out, _ = await at_the_car(monkeypatch, drive)
    assert out.stance.listener == out.run.listener == ListenerV1(kind="unknown") and out.run.at_the_door.tell_not_hidden is True
    assert "MARK" not in out.text.replace(mark("first_reply"), "").replace(mark("time_and_cabinet"), "")
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"], row["session_id"]) == ("unknown", "none", "car", "car-lease-1")
    assert not is_juniper_turn(row) and somebody_elses_words(row)
    line = next(r for r in rows(out)["orion:chat:history:log"] if r["role"] == "user")
    assert line["said"]["speaker"] == "unknown" and somebody_elses_words(line)


@pytest.mark.asyncio
async def test_a_name_said_in_the_message_counts_for_this_very_reply(monkeypatch, drive):  # noqa: F811
    out, door = await at_the_car(monkeypatch, drive, **words("Sam"))
    assert out.stance.listener.kind == "unknown" and out.run.listener == someone("car:sam") and len(out.stances) == 1
    assert (out.run.at_the_door.speaker, out.run.at_the_door.name) == ("car:sam", "Sam")
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"]) == ("car:sam", "said_so", "car") and not is_juniper_turn(row) and somebody_elses_words(row)
    assert out.rows[-1][0] == ["car:sam"] and out.rows[-1][1]["only_session"] == "car-lease-1", "another drive's Sam may be somebody else"
    assert out.run.thought_event.spoken_name is None


@pytest.mark.asyncio
async def test_a_known_name_reads_only_this_drives_lines(monkeypatch, drive):  # noqa: F811
    await drive.choose(who="name", name="Sam")
    out, _ = await at_the_car(monkeypatch, drive)
    assert out.stance.listener == someone("car:sam") and [k["only_session"] for _ids, k in out.rows] == ["car-lease-1"]


@pytest.mark.asyncio
async def test_a_name_that_is_not_in_the_transcript_is_not_taken(monkeypatch, drive):  # noqa: F811
    out, _ = await at_the_car(monkeypatch, drive, hears=claim("Sam"))
    assert out.run.listener.kind == "unknown" and turn_row(out)["speaker"] == "unknown" and out.run.at_the_door.name is None


@pytest.mark.asyncio
async def test_i_am_juniper_said_out_loud_makes_nothing_hers(monkeypatch, drive):  # noqa: F811
    """Anybody can say it. Memory, the clocks and the day letter take a row for hers by its speaker."""
    out, _ = await at_the_car(monkeypatch, drive, **words("Juniper"))
    assert out.run.listener.kind == "unknown" and (out.run.at_the_door.speaker, out.run.at_the_door.name) == ("unknown", "Juniper")
    assert mark("prime") not in out.text and out.run.recent_turns == []
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"]) == ("unknown", "none", "car")
    assert not is_juniper_turn(row) and somebody_elses_words(row)


@pytest.mark.asyncio
async def test_just_me_is_her_own_turn(monkeypatch, drive):  # noqa: F811
    await drive.choose(who="just_me")
    out, _ = await at_the_car(monkeypatch, drive)
    assert out.stance.listener is None and out.run.listener is None and out.run.at_the_door is None
    assert {n for n in ("prime", "full_situation", "session_recent_lines", "recall") if mark(n) in out.text} == {
        "prime", "full_situation", "session_recent_lines", "recall"}
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"], row["session_id"]) == ("juniper", "said_so", "car", "car-lease-1")
    assert is_juniper_turn(row) and not somebody_elses_words(row)


@pytest.mark.asyncio
async def test_somebody_who_walks_up_to_just_me_gets_a_turn_that_starts_again_from_nothing(monkeypatch, drive):  # noqa: F811
    await drive.choose(who="just_me")
    out, _ = await at_the_car(monkeypatch, drive, **words("Sam"))
    first, second = out.stances
    assert first.listener is None and mark("recall") in first.model_dump_json()
    both = ListenerV1(kind="several", people=["car:sam", "juniper"])
    assert second.listener == out.run.listener == both
    left = second.model_dump_json() + out.run.model_dump_json()
    assert "MARK" not in left.replace(mark("first_reply"), "").replace(mark("time_and_cabinet"), "")
    assert turn_row(out)["speaker"] == "car:sam"
    assert len(out.observed) == 1, "heard once"
    # orion-sql-writer keeps the first line of each number. So the second start counts on, and its own lines are all there.
    hops = rows(out)["orion:cockpit:hop"]
    assert [h["seq"] for h in hops] == list(range(len(hops)))
    assert [h["stage"] for h in hops].count("ingress") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("before", ["unknown", "just_me"])
async def test_what_changed_while_it_waited_counts(monkeypatch, drive, before):  # noqa: F811
    """The message came in, then somebody else said who they are, then its turn started."""
    await drive.choose(who=before)
    speaking, waiting = await drive.door.message("conn"), await drive.door.message("conn")
    await speaking.heard(claim("Sam"), "I'm Sam")
    out, _ = await at_the_car(monkeypatch, drive, door=waiting)
    assert out.stance.listener is not None and mark("prime") not in out.text and turn_row(out)["speaker"] == "car:sam"


@pytest.mark.asyncio
async def test_the_lease_ends_while_the_turn_runs(monkeypatch, drive):  # noqa: F811
    await drive.choose(who="just_me")
    door = await drive.door.message("conn")
    drive.lease = "lease-2"
    next_drive = await drive.door.message("conn")
    out, _ = await at_the_car(monkeypatch, drive, door=door)
    assert turn_row(out)["session_id"] == "car-lease-1"
    after, _ = await at_the_car(monkeypatch, drive, door=next_drive)
    assert after.run.listener.kind == "unknown" and turn_row(after)["session_id"] == "car-lease-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["thought_says", "run_says"])
@pytest.mark.parametrize("says", [None, "someone"])
async def test_a_service_that_does_not_say_it_fenced_ends_the_turn(monkeypatch, drive, who, says):  # noqa: F811
    out, _ = await at_the_car(monkeypatch, drive, **{who: lambda req: says})
    (frame,) = out.frames
    assert (frame["type"], frame["error"]) == ("turn_error", "listener_fence_not_applied")
    assert "orion:chat:history:turn" not in rows(out) and (out.run is None) is (who == "thought_says")
    hers = await turn(monkeypatch, **{who: lambda req: None})
    assert hers.frames[-1]["type"] == "final", "an older service is no trouble for Juniper's turns"


@pytest.mark.asyncio
@pytest.mark.parametrize("who", [None, "just_me"])
async def test_do_not_keep_what_is_said_keeps_nothing(monkeypatch, drive, who):  # noqa: F811
    await drive.choose(who=who, keep=False)
    silent = await drive.door.message("conn")
    await drive.choose(who=who, keep=True)
    kept = await drive.door.message("conn")
    out, _ = await at_the_car(monkeypatch, drive, door=silent)
    assert out.frames[-1]["type"] == "final" and out.published == [] and out.observed == []
    assert out.stance.keep_nothing is True and out.run.keep_nothing is True and out.stance.background_metacog is False
    out, _ = await at_the_car(monkeypatch, drive, door=kept)
    assert out.stance.keep_nothing is False and turn_row(out)["prompt"].startswith("THE MESSAGE")


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["unknown", "just_me"])
@pytest.mark.parametrize("when", ["thought_says", "run_says"])
async def test_do_not_keep_pressed_while_the_turn_runs_stops_what_is_not_stored_yet(monkeypatch, drive, who, when):  # noqa: F811
    await drive.choose(who=who)
    door = await drive.door.message("conn")

    def press(request):
        door.drive.no_write = True
        return request.listener.kind if request.listener else None
    out, _ = await at_the_car(monkeypatch, drive, door=door, **{when: press})
    assert out.frames[-1]["type"] == "final"
    assert not {"orion:chat:history:turn", "orion:chat:history:log"} & set(rows(out)) and "a reply" not in str(rows(out))
    assert out.stance.keep_nothing is False and out.run.keep_nothing is (when == "thought_says"), "the motor's request is asked again too"


@pytest.mark.asyncio
async def test_a_turn_nobody_can_run_says_why(monkeypatch, drive):  # noqa: F811
    from orion.common_ground.fence import NobodyRunsFencedTurns

    def none(_request):
        raise NobodyRunsFencedTurns("no governor listened")
    out, _ = await at_the_car(monkeypatch, drive, run_says=none)
    assert (out.frames[-1]["type"], out.frames[-1]["error"]) == ("turn_error", "no_governor_for_fenced_turn")


@pytest.mark.asyncio
async def test_orions_own_line_at_the_car(monkeypatch, drive):  # noqa: F811
    own = await drive.door.orions_own_line("conn")
    out = await turn(monkeypatch, at_the_door=own, utterance_origin=None, turn_origin="car_clock", session_id=own.session_id, hears=claim("Sam", "THE MESSAGE"))
    assert out.stance.asks_who_speaks is False and out.run.at_the_door.own_line is True
    row = turn_row(out)
    assert (row["speaker"], row["session_id"]) == ("orion", "car-lease-1") and not is_juniper_turn(row)


# ---- every other fenced turn: a guest at the game page, a relayed room, a door that comes later -----------------------------

ACT = "orion:grammar:event"


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_a_fenced_turn_is_never_junipers_by_default(monkeypatch, listener):
    out = await turn(monkeypatch, listener=listener, utterance_origin=None)
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"]) == ("unknown", "none", "hub") and not is_juniper_turn(row) and somebody_elses_words(row)
    assert not rows(out).get(ACT), "no act waits for Juniper to answer, and no trace says that she spoke"
    named = await turn(monkeypatch, listener=listener, utterance_origin=None, said=SaidV1(speaker=SOMEONE, speaker_basis="login", door="other"))
    assert (turn_row(named)["speaker"], turn_row(named)["speaker_basis"], turn_row(named)["door"]) == (SOMEONE, "login", "other")


@pytest.mark.asyncio
async def test_her_own_turn_still_opens_its_act_and_its_trace(monkeypatch):
    out = await turn(monkeypatch)
    row = turn_row(out)
    assert (row["speaker"], row["speaker_basis"], row["door"]) == ("juniper", "assumed", "hub")
    assert "hub.chat_reply" in str(rows(out)[ACT]) and "hub.chat:" in str(rows(out)[ACT])


@pytest.mark.asyncio
async def test_a_guests_page_does_not_make_the_first_line_junipers(monkeypatch):
    """orion/regulation/juniper_turns.py JUNIPER_INGRESS_PREDICATE: a page's surface on that line is "she started a turn"."""
    surface = {"mode": "orion", "surface_context": {"surface": "hub_desktop"}}
    first = [next(p for p in rows(out)["orion:cockpit:hop"] if p["stage"] == "ingress") for out in (
        await turn(monkeypatch, payload=surface), await turn(monkeypatch, payload=surface, listener=LISTENERS[2], utterance_origin=None))]
    assert "surface_context" in first[0]["raw"] and "surface_context" not in first[1]["raw"] and first[1]["raw"]["user_message"] == "THE MESSAGE"


@pytest.mark.asyncio
async def test_a_known_person_gets_their_own_exchanges(monkeypatch):
    out = await turn(monkeypatch, listener=LISTENERS[0], utterance_origin=None)
    assert [t.content for t in out.run.recent_turns] == [f"{mark('their_exchanges')} {SOMEONE}"], "the answer went to Juniper's page"
    assert out.rows[0][1]["only_session"] == ""


def test_hubs_own_log_lines_hold_no_words_of_a_turn_that_is_not_kept(caplog, monkeypatch):
    from orion.core.bus.not_kept import keeping_nothing
    from scripts import websocket_handler as wh

    caplog.set_level("INFO")
    monkeypatch.setattr(wh.settings, "HUB_DEBUG_RECALL", True, raising=False)
    for kept in (True, False):
        caplog.clear()
        with keeping_nothing(not kept):
            wh._log_hub_route_decision(corr_id="c", session_id="s", route_debug={}, user_prompt="a quillfeather")
            assert ("quillfeather" in wh._preview_text("a quillfeather")) is kept
        assert "hub_route_egress" in caplog.text and ("quillfeather" in caplog.text) is kept
