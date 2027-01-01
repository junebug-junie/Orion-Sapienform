"""A CallSyne message is never stored as Juniper's (docs/superpowers/specs/2026-12-31-callsyne-threads-design.md)."""
import pytest

from orion.schemas.said import said_at_door, somebody_elses_words, speaker_is_juniper, words_are_junipers

ROOM = {"platform": "callsyne", "room_id": "world"}


@pytest.mark.parametrize("meta, speaker, basis", [
    ({"external_participant": {"participant_id": "ana"}}, "callsyne:ana", "login"),
    ({"external_participants": [{"participant_id": "ana"}, {"participant_id": "ana"}]}, "callsyne:ana", "login"),
    ({"external_participants": [{"participant_id": "ana"}, {"participant_id": "ben"}]}, "callsyne:several", "login"),
    ({"external_participant": {"participant_id": " "}}, "unknown", "none"),
    ({}, "unknown", "none"),
    ({"external_participant": {"participant_id": "juniper"}}, "callsyne:juniper", "login"),    # an account may take any name
])
def test_who_spoke_on_callsyne(meta, speaker, basis):
    said = said_at_door(source="hub_orion", prompt="hello", client_meta={"external_room": ROOM, **meta})
    assert (said.speaker, said.speaker_basis, said.door) == (speaker, basis, "other")
    assert not speaker_is_juniper(said.speaker)
    fields = {"speaker": said.speaker, "speaker_basis": said.speaker_basis, "door": said.door}
    assert not words_are_junipers(**fields)
    assert basis == "none" or somebody_elses_words(fields)


def test_the_other_rooms_read_as_before():
    said = said_at_door(source="hub_orion", prompt="hello", client_meta={"external_room": {"platform": "hub"}})
    assert (said.speaker, said.door) == ("juniper", "hub")


@pytest.mark.parametrize("origin, fence_on, speaker", [("car_voice", False, "juniper"), ("car_voice", True, "unknown"), (None, True, "juniper")])
def test_a_car_row_nobody_decided_about_is_not_hers_while_the_car_decides(origin, fence_on, speaker):
    said = said_at_door(source="hub_orion", prompt="hello", turn_origin=origin, fence_on=fence_on)
    assert said.speaker == speaker and words_are_junipers(speaker=said.speaker, speaker_basis=said.speaker_basis, door=said.door) is (origin is None)
