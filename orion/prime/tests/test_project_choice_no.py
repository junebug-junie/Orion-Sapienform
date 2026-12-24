"""A project, or the choosing turn, that Orion let go of today does not come back the same day (issue: a no opened again at once)."""

from datetime import timedelta

import pytest

from orion.prime.project_choice import ChoiceOffer
from orion.prime.project_concerns import choice_concern, open_missing_project_concerns
from orion.prime.state import PrimeStateV1, close_concern
from orion.prime.tests.test_project_concerns import NOW, PID, _held, _row

OFFER = ChoiceOffer(n=4, idea_n=2, born=NOW - timedelta(days=3), text="2 ideas on the shelf, and a project slot is free")


@pytest.mark.parametrize("end,opens", [("dropped", False), ("faded", False), ("settled", False), ("displaced", True)])
def test_a_project_or_choosing_turn_that_had_its_turn_waits_for_the_next_day(end, opens):
    for held, rows, choice in ((_held(PID), [_row()], None), (choice_concern(OFFER, NOW, set()), [], OFFER)):
        state = close_concern(PrimeStateV1(), held, end=end, now=NOW, note="n")
        assert bool(open_missing_project_concerns(state, rows, NOW + timedelta(minutes=1), choice=choice)[1]) is opens
        assert open_missing_project_concerns(state, rows, NOW + timedelta(days=1), choice=choice)[1]
