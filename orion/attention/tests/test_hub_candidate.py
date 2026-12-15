"""world:hub must compete when a browse is fresh (Orion PR #4627 q1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.attention.world_first import HUB_BROWSE_FRESH_SEC, hub_candidate, judge_candidate
from orion.schemas.attention_candidate import WORLD_HUB_SOURCE_ID


def test_fresh_hub_browse_is_eligible() -> None:
    now = datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc)
    cand = hub_candidate(now - timedelta(seconds=30), now=now, browse_path="/#inner-sky")
    assert cand.source_id == WORLD_HUB_SOURCE_ID
    assert cand.absent is False
    assert cand.unusualness.band != "insufficient_history"
    assert cand.unusualness.percentile_now is not None
    verdict = judge_candidate(cand)
    assert verdict.eligible is True
    # Against synthetic all-zero calm history a fresh 1.0 is always top-band.
    # This does not prove habituation with real browse history (r2 q3/q4).
    assert verdict.score is not None and verdict.score >= 0.99


def test_stale_hub_browse_not_unusual() -> None:
    now = datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc)
    cand = hub_candidate(now - timedelta(seconds=HUB_BROWSE_FRESH_SEC + 60), now=now)
    verdict = judge_candidate(cand)
    # Quiet trigger may be eligible at a low score, but must not be "unusual".
    assert cand.unusualness.band in ("quiet", "usual")
    assert verdict.band in ("quiet", "usual", "high")
