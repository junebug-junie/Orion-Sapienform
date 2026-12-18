"""A daydream outreach message records its picture as a hash, never as caption text."""

from __future__ import annotations

import json
from datetime import datetime

from orion.temporal_self.sources import chat_turn

SHA = "ab" * 32
AT = datetime(2026, 10, 9, 18, 0)


def _row(**extra: object) -> dict:
    row = {
        "id": "1", "correlation_id": "c", "session_id": "s", "source": "hub_orion",
        "created_at": AT, "has_prompt": False, "unsolicited": True,
    }
    row.update(extra)
    return row


def test_a_row_with_no_attach_keeps_todays_payload():
    event = chat_turn(_row())
    assert event is not None
    assert event.payload == {"source": "hub_orion", "speaker": "orion_outreach"}


def test_attach_copies_the_sha_and_the_state_and_drops_the_caption():
    event = chat_turn(_row(attach={"sha256": SHA, "state": "reposted", "caption": "the sea at dusk"}))
    assert event is not None
    assert event.payload["attach"] == {"sha256": SHA, "state": "reposted"}
    assert "sea" not in json.dumps(event.payload)
    assert event.privacy_class == "juniper_chat"


def test_attach_arrives_as_a_json_string_and_is_normalised():
    raw = json.dumps({"sha256": SHA.upper(), "state": "Live", "caption": "nope"})
    event = chat_turn(_row(attach=raw))
    assert event is not None
    assert event.payload["attach"] == {"sha256": SHA, "state": "live"}


def test_a_bad_sha_or_a_prose_state_is_left_out():
    bad_sha = chat_turn(_row(attach={"sha256": "not-a-hash", "state": "live"}))
    prose = chat_turn(_row(attach={"sha256": SHA, "state": "I saw the sea"}))
    # Underscores used to pass the old [a-z_]{1,32} pattern and ride into the payload.
    labelled = chat_turn(_row(attach={"sha256": SHA, "state": "the_sea_at_dusk_private"}))
    empty = chat_turn(_row(attach=None))
    junk = chat_turn(_row(attach="not json"))
    assert bad_sha is not None and "attach" not in bad_sha.payload
    assert prose is not None and "attach" not in prose.payload
    assert labelled is not None and "attach" not in labelled.payload
    assert "sea" not in json.dumps(labelled.payload)
    assert empty is not None and "attach" not in empty.payload
    assert junk is not None and "attach" not in junk.payload


def test_only_the_four_attach_states_are_copied():
    for state in ("live", "reposted", "repost_refused", "missing"):
        event = chat_turn(_row(attach={"sha256": SHA, "state": state}))
        assert event is not None
        assert event.payload["attach"] == {"sha256": SHA, "state": state}
    faded = chat_turn(_row(attach={"sha256": SHA, "state": "faded"}))
    assert faded is not None and "attach" not in faded.payload
    off = chat_turn(_row(attach={"sha256": SHA, "state": "off"}))
    assert off is not None and "attach" not in off.payload


def test_the_now_label_shows_the_picture_hash_and_state():
    """The chronicle record has a reader: the now line names the picture."""
    from orion.temporal_self.now import now_label

    event = chat_turn(_row(attach={"sha256": SHA, "state": "reposted"}))
    assert event is not None
    text = now_label("chat_turn", event.label, None, event.payload)
    assert text == f"chat turn by orion_outreach, with picture {SHA[:12]} (reposted)"
    plain = chat_turn(_row())
    assert now_label("chat_turn", plain.label, None, plain.payload) == "chat turn by orion_outreach"


def test_a_dropped_attach_is_logged_with_its_state_word_never_the_caption(caplog):
    """Orion's third review, question 4: a fifth word must not vanish without a trace."""
    import logging

    with caplog.at_level(logging.WARNING, logger="orion.temporal_self.sources"):
        off = chat_turn(_row(attach={"sha256": SHA, "state": "off", "caption": "the sea at dusk"}))
        bad = chat_turn(_row(attach={"sha256": "nope", "state": "live", "caption": "the sea at dusk"}))
        # A caption written into the state field itself is logged by length only.
        swapped = chat_turn(_row(attach={"sha256": SHA, "state": "the sea at dusk"}))
        underscored = chat_turn(_row(attach={"sha256": SHA, "state": "the_sea_at_dusk_private"}))
    assert swapped is not None and "attach" not in swapped.payload
    assert underscored is not None and "attach" not in underscored.payload
    assert "<not a word, 15 chars>" in caplog.text
    assert off is not None and "attach" not in off.payload
    assert bad is not None and "attach" not in bad.payload
    text = caplog.text
    assert "unknown state word 'off'" in text
    assert "not 64 hex (state='live')" in text
    assert "sea" not in text
