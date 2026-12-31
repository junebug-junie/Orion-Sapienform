from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.situational.perception_reader import format_named_scene_age_wording


def test_named_scene_now_wording() -> None:
    now = datetime(2026, 11, 3, 14, 10, tzinfo=timezone.utc)
    at = now - timedelta(minutes=3)
    out = format_named_scene_age_wording("A person came in.", observed_at=at, now=now, max_age_sec=1800)
    assert out.startswith("3 min ago:")


def test_named_scene_past_wording_includes_date() -> None:
    now = datetime(2026, 11, 3, 15, 0, tzinfo=timezone.utc)
    at = datetime(2026, 11, 3, 14, 12, tzinfo=timezone.utc)
    out = format_named_scene_age_wording("Scene.", observed_at=at, now=now, max_age_sec=1800)
    assert out.startswith("Earlier, on 2026-11-03 14:12:")
    assert "Scene." in out
