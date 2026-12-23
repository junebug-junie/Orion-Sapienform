from __future__ import annotations

import pytest


@pytest.fixture
def three_slots():
    """The slot rules at capacity, in scenarios written when Prime had 3 slots. The rules do not depend on the number."""
    from orion.prime.evals.slot_limit import slot_limit

    with slot_limit(3):
        yield
