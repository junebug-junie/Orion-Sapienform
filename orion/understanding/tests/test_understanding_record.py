"""What a run stores beside the verifier's own answer. Pure."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding.record import with_concern_text

NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)


def claim(name, **links):
    cite = UnderstandingCitationV1(event_id="e", source_kind="chat_turn", occurred_at=NOW, label="words")
    return UnderstandingClaimV1(claim_id=name, claim_text="The fan is still loud at night.", citations=[cite], **links)


def test_a_claim_keeps_the_words_of_its_concern_after_prime_let_it_go():
    """Prime's concerns live only in Redis: once let go, an id alone could never be read back."""
    [held] = with_concern_text([claim("a", concern_id="k1")], {"k1": "The fan noise"}, [])
    assert held.concern_text == "The fan noise"
    [let_go] = with_concern_text([claim("b", released_concern_id="k1")], {"k2": "Something else"}, [held])
    [still] = with_concern_text([claim("c", released_concern_id="k1")], {}, [let_go])
    assert (let_go.concern_text, still.concern_text) == ("The fan noise", "The fan noise")


def test_a_concern_held_now_is_shown_in_its_words_of_now_and_no_concern_has_none():
    old = claim("a", concern_id="k1", concern_text="The fan noise")
    [now, none] = with_concern_text([claim("b", concern_id="k1"), claim("c")], {"k1": "The fan noise at night"}, [old])
    assert (now.concern_text, none.concern_text) == ("The fan noise at night", None)
