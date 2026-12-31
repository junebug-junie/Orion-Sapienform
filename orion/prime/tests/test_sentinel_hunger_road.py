"""A sentinel's change reaches hunger only when both services have the road open (issue #5158)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.prime.hunger import surprise_needs
from orion.schemas.temporal_self import TemporalHungerInputsV1

NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


def body(kind="exploration_finding", **more):
    """What orion-durable-runs sends: the model's own dump, so a renamed field fails here. The kind goes in afterwards, because
    orion-durable-runs' part of Stage D is what adds exploration_finding to the model's list."""
    row = {"event_id": "e1", "organ": "exploration", "source_kind": "prediction_surprise", "label": "power use at night changed",
           "surprise_nats": 4.0, "occurred_at": NOW}
    out = TemporalHungerInputsV1(organ="prime", as_of=NOW, surprises=[row], **more).model_dump(mode="json")
    out["surprises"][0]["source_kind"] = kind
    return out


@pytest.mark.parametrize("theirs, ours, count", [(True, True, 1), (True, False, 0), (False, True, 0), (False, False, 0)])
def test_a_sentinels_change_counts_only_with_the_road_open_on_both_sides(theirs, ours, count):
    assert len(surprise_needs(body(sentinel_hunger_road=theirs), sentinel_road=ours)) == count
    assert surprise_needs(body(sentinel_hunger_road=theirs)) == []


def test_every_other_surprise_counts_as_before():
    assert len(surprise_needs(body(kind="prediction_surprise"))) == 1


def test_a_closed_road_is_left_out_of_the_answer():
    """An orion-mind built before the field refuses a body that carries it."""
    assert "sentinel_hunger_road" not in body() and body(sentinel_hunger_road=True)["sentinel_hunger_road"] is True
