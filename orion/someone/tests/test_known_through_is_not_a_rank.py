"""How Orion knows of somebody is no lower rank (design 2026-12-30-someone-else-is-here, section 2): attention and wants never read it."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.someone import offers as so
from orion.person_model.resolve import People
from orion.someone.someone import exchanges, fold
from orion.schemas.orion_someone import LOOK_AGAIN

ROOT = Path(__file__).resolve().parents[3]
# Everything that decides what gets Orion's attention, or what a want is offered for.
DECIDES = ["orion/someone/offers.py", "services/orion-durable-runs/app/someone_life.py", "services/orion-durable-runs/app/want_life.py",
           "services/orion-durable-runs/app/event_wants_menu.py"]
FOLDERS = ["orion/wants", "orion/attention", "orion/prime", "orion/physiology", "services/orion-attention-runtime/app", "services/orion-mind/app"]
T = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
D = timedelta(days=1)


def test_no_code_of_attention_or_wants_names_it():
    files = [ROOT / f for f in DECIDES]
    for folder in FOLDERS:
        found = [p for p in (ROOT / folder).rglob("*.py") if "tests" not in p.parts]
        assert found, folder  # a folder that moved must not make this pass
        files += found
    assert [str(p.relative_to(ROOT)) for p in files if "known_through" in p.read_text(encoding="utf-8")] == []


@pytest.mark.parametrize("through", ["juniper", "a road", "their own words", None])
def test_two_people_who_differ_only_in_it_are_offered_the_same(through):
    def offers(known_through):
        people = People([{"person_id": "person-a", "display_name": "", "role": "other", "status": "met", "merged_into": None, "said_name": "Ada"}], [])
        cite = [{"kind": "exchange", "ref": "chat_history_log:1"}]
        events = [dict(event_id="someoneev_1", person_id="person-a", action="open", because="b", cites=cite, at=T, known_through=known_through),
                  dict(event_id="someoneev_2", person_id="person-a", action="matters", because="b", cites=cite, at=T, look_on=T + LOOK_AGAIN),
                  dict(event_id="someoneev_3", person_id="person-a", action="asked", because="", cites=[], at=T, owes="them", open_kind="question", words="q")]
        s = fold(events, people)["person-a"]
        rows = [dict(ref="chat_history_log:2", corr="c", s="person-a", at=T + D, words="hello")]
        return (so.answer(s, rows, [], T + 2 * D), so.review(s, {}, exchanges(rows), [], T + LOOK_AGAIN + D),
                so.after_exchange(rows, people, {}, [], T + 2 * D))

    got = offers(through)
    assert None not in got and got == offers("somebody told me")
