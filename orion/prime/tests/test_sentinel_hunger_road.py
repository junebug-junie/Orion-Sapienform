"""A sentinel's change reaches hunger only when both services have the road open and an act was checked (issue #5158)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.prime.hunger import surprise_needs
from orion.schemas.temporal_self import HungerSurpriseV1, TemporalHungerInputsV1

NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


def row(kind="exploration_finding", **more):
    return {"event_id": "e1", "organ": "sentinels", "source_kind": kind, "label": "power use at night changed", "surprise_nats": 4.0, **more}


def needs(*rows, theirs=True, ours=True):
    return surprise_needs({"surprises": list(rows), "sentinel_road": theirs}, sentinel_road=ours)


def test_an_independent_change_counts_only_with_the_road_open_on_both_sides():
    good = row(independent=True, acts_checked=2)
    assert len(needs(good)) == 1
    assert needs(good, ours=False) == needs(good, theirs=False) == needs(good, theirs=None) == []
    assert surprise_needs({"surprises": [good]}) == []  # neither says anything: closed


@pytest.mark.parametrize("graded", [{"independent": True, "acts_checked": 0}, {"independent": True}, {"independent": False, "acts_checked": 2}, {}])
def test_a_change_nobody_checked_or_whose_cause_was_found_never_counts(graded):
    assert needs(row(**graded)) == []


def test_every_other_surprise_counts_as_before():
    assert len(needs(row(kind="prediction_surprise"), theirs=None, ours=False)) == 1


def test_the_new_fields_are_left_out_until_they_say_something():
    """An orion-mind built before them refuses a field it does not know, and orion-durable-runs is rebuilt first."""
    plain = {"event_id": "e", "organ": "o", "source_kind": "prediction_surprise", "label": "l", "occurred_at": NOW, "surprise_nats": 3.0}
    out = TemporalHungerInputsV1(organ="prime", as_of=NOW, surprises=[plain]).model_dump(mode="json")
    assert "sentinel_road" not in out and not {"independent", "acts_checked"} & set(out["surprises"][0])
    said = HungerSurpriseV1(**plain, independent=False, acts_checked=0).model_dump()
    assert said["independent"] is False and said["acts_checked"] == 0
    assert TemporalHungerInputsV1(organ="prime", as_of=NOW, sentinel_road=False).model_dump()["sentinel_road"] is False
