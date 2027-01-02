"""With-you ask schemas resolve in both registries. HTTP only; no bus channel."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.schemas.orion_with_you import OrionWithYouEventV1, OrionWithYouV1, WithYouOpenV1
from orion.schemas.registry import SCHEMA_REGISTRY, resolve

T = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)


def test_both_registries_resolve_the_with_you_shapes():
    for name, kind in (
        ("OrionWithYouV1", "orion.with_you.v1"),
        ("OrionWithYouEventV1", "orion.with_you.event.v1"),
        ("WithYouOpenV1", "orion.with_you.open.v1"),
        ("WithYouReplyV1", "orion.with_you.reply.v1"),
        ("WithYouDecisionV1", "orion.with_you.decision.v1"),
    ):
        assert resolve(name).__name__ == name
        assert SCHEMA_REGISTRY[name].kind == kind
        assert SCHEMA_REGISTRY[name].model is resolve(name)


def test_an_ask_and_an_event_keep_the_ids():
    ask = OrionWithYouV1(
        ask_id="with_aaaaaaaaaaaa", words="play", why_juniper="needs you",
        source_kind="want", source_ref="want:want_9b6f1ddff16a", want_id="want_9b6f1ddff16a",
        opened_corr="turn-1", status="waiting", opened_at=T,
    )
    ev = OrionWithYouEventV1(event_id="withev_bbbbbbbbbbbb", ask_id=ask.ask_id, act="opened", words="play", at=T)
    assert ask.pin_held is False and ev.told_at is None
    assert WithYouOpenV1(turn_id="turn-1", words="play", why_juniper="needs you",
                         source_kind="want", source_ref="want:want_9b6f1ddff16a").turn_id == "turn-1"
