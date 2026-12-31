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


# --- shown_to_juniper (issue #5736): the paintings the message carried to her ---

OTHER = "cd" * 32


def _picture(sha: object, origin: object = "daydream") -> dict:
    return {"origin": origin, "sha256": sha, "caption": "the sea at dusk"}


def test_a_shown_painting_is_recorded_by_hash_and_the_caption_stays_out():
    event = chat_turn(_row(attachments=[_picture(SHA.upper())]))
    assert event.payload == {"source": "hub_orion", "speaker": "orion_outreach", "shown_to_juniper": [{"sha256": SHA}]}
    assert chat_turn(_row(attachments=json.dumps([_picture(SHA)]))).payload["shown_to_juniper"] == [{"sha256": SHA}]


def test_every_picture_orion_can_show_is_recorded():
    from orion.schemas.introspect import PICTURE_ORIGINS

    for origin in PICTURE_ORIGINS:
        assert chat_turn(_row(attachments=[_picture(SHA, origin)])).payload["shown_to_juniper"] == [{"sha256": SHA}]


def test_the_day_export_keeps_the_same_origins():
    from pathlib import Path

    from orion.schemas.introspect import PICTURE_ORIGINS

    sql = (Path(__file__).parents[1] / "evals/export_fixture_day.sql").read_text()
    assert f"x.a->>'origin' IN ({', '.join(repr(o) for o in PICTURE_ORIGINS)})" in sql


def test_junipers_uploads_and_broken_hashes_never_count():
    upload = {"sha256": OTHER, "mime": "image/png", "filename": "me.png", "kind": "image"}
    event = chat_turn(_row(has_prompt=True, attachments=[
        upload, _picture(OTHER, "unvouched"), _picture("the sea"), _picture(None), "x", _picture(SHA)]))
    assert event.payload["shown_to_juniper"] == [{"sha256": SHA}]
    for nothing in (None, [], [upload], {"origin": "daydream", "sha256": SHA}, "not json"):
        assert "shown_to_juniper" not in chat_turn(_row(attachments=nothing)).payload


def test_several_pictures_keep_their_order_once_each_and_stop_at_four():
    shas = [c * 64 for c in "abcde"]
    event = chat_turn(_row(attachments=[_picture(s) for s in [shas[1], shas[0], shas[1], *shas[2:]]]))
    assert [p["sha256"] for p in event.payload["shown_to_juniper"]] == [shas[1], shas[0], shas[2], shas[3]]


def test_the_now_label_names_what_was_sent_and_stays_silent_when_nothing_is_recorded():
    from orion.temporal_self.now import now_label

    def label(**extra: object) -> str:
        event = chat_turn(_row(**extra))
        return now_label("chat_turn", event.label, None, event.payload)

    assert label(attachments=[_picture(SHA)]) == f"chat turn by orion_outreach, sent Juniper picture {SHA[:12]}"
    both = label(attach={"sha256": SHA, "state": "live"}, attachments=[_picture(SHA), _picture(OTHER)])
    assert both == (f"chat turn by orion_outreach, with picture {SHA[:12]} (live), "
                    f"sent Juniper pictures {SHA[:12]}, {OTHER[:12]}")
    assert label() == "chat turn by orion_outreach"
    full = label(attach={"sha256": SHA, "state": "repost_refused"}, attachments=[_picture(c * 64) for c in "abcd"])
    assert full.endswith("d" * 12)  # four pictures fit inside the 200-character label


def test_a_picture_under_a_reply_is_never_told_as_sent_by_juniper():
    """An ordinary turn is one row: her words and Orion's reply. The picture belongs to the reply (issue #5432)."""
    from orion.temporal_self.now import now_label

    def label(*shas: str, **extra: object) -> str:
        event = chat_turn(_row(has_prompt=True, attachments=[_picture(s) for s in shas], **extra))
        return now_label("chat_turn", event.label, None, event.payload)

    assert label(SHA) == f"chat turn by juniper, Orion's reply showed Juniper picture {SHA[:12]}"
    four = label(*[c * 64 for c in "abcd"], attach={"sha256": SHA, "state": "repost_refused"})
    assert "Orion's reply showed Juniper pictures " in four and four.endswith("d" * 12)
    assert label() == "chat turn by juniper"
