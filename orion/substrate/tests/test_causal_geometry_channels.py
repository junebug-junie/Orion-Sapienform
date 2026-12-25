"""Wide-channel surprise fetch: TOD residuals, 90% presence, no DB."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from orion.substrate import causal_geometry_channels as cgch
from orion.substrate.whole_body_structure import BUCKETS_PER_DAY, PROFILE_DAYS


def test_matrix_to_channel_series_drops_nan_and_empty() -> None:
    idx = np.array([100, 101, 102], dtype=np.int64)
    values = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
    channels = cgch.matrix_to_channel_series(values, idx, ["keep", "empty"])
    assert "keep" in channels and "empty" not in channels
    assert len(channels["keep"]) == 3
    assert channels["keep"][0][1] == 1.0


def test_fetch_surprise_channels_uses_tod_and_drops_constant(monkeypatch) -> None:
    day = BUCKETS_PER_DAY
    n = 20 * day
    idx = np.arange(1_700_000 * day, 1_700_000 * day + n)
    rng = np.random.default_rng(0)
    clock = 5.0 * np.sin(2 * np.pi * (idx % day) / day)
    names = ["body:cpu", "body:const", "mind:turns"]
    x = np.column_stack(
        [
            clock + rng.normal(0, 0.3, n),
            np.full(n, 4.0),
            rng.normal(size=n),
        ]
    )
    groups = {name: ("body" if name.startswith("body:") else "mind") for name in names}

    def fake_load(uri, since, **kwargs):
        return x, names, groups, idx, {"orion_biometrics_summary": n}

    monkeypatch.setattr(cgch, "load", fake_load)
    window_end = datetime.fromtimestamp(int(idx[-1] + 1) * 300, tz=timezone.utc)
    window_start = window_end - timedelta(days=7)
    channels, counts, members = cgch.fetch_surprise_channels("postgresql://unused", window_start, window_end)
    assert counts["orion_biometrics_summary"] == n
    assert "body:const" not in channels
    assert "body:cpu" in channels
    assert "mind:turns" in channels
    assert counts.get("meta:dropped_constant:body") == 1
    # Lookback is 14 days before the window, matching PROFILE_DAYS.
    assert PROFILE_DAYS == 14


def test_loader_sets_statement_timeout() -> None:
    source = Path(cgch.__file__).read_text(encoding="utf-8")
    assert "SET statement_timeout" in source
    assert cgch.LOADER_STATEMENT_TIMEOUT_MS == 120_000


def test_loader_sql_pins_the_queries_that_run_live() -> None:
    assert "GROUP BY correlation_id" in cgch.SQL_TURNS
    assert "coalesce(stale, false)" in cgch.SQL_COOLING
    assert "bus_traffic_rollup_5m" in cgch.SQL_BUS_ROLLUP
    assert "chat_message" in cgch.SQL_CHAT_USER
    assert "role = 'user'" in cgch.SQL_CHAT_USER
    source = Path(cgch.__file__).read_text(encoding="utf-8")
    for name in (
        "SQL_BIOMETRICS",
        "SQL_BUS_ROLLUP",
        "SQL_TURNS",
        "SQL_CHAT_USER",
        "SQL_COOLING",
        "SQL_VISION",
        "SQL_HUB_BEATS",
    ):
        assert name in source
        assert getattr(cgch, name) in cgch.LOADER_SQL


def test_the_body_cars_view_is_not_a_world_channel() -> None:
    """What the car sees changes because Orion drives. Rows with no stream id are still counted."""
    assert cgch.SQL_VISION.endswith("AND (stream_id IS NULL OR stream_id NOT IN ('body_car', 'orion-body'))")
    assert cgch.SQL_VISION.count("%s") == 1  # psycopg2 gets one parameter


def test_fetch_surprise_channels_merges_near_exact_copies(monkeypatch) -> None:
    day = BUCKETS_PER_DAY
    n = 20 * day
    idx = np.arange(1_700_000 * day, 1_700_000 * day + n)
    rng = np.random.default_rng(1)
    surprise = rng.normal(size=n)
    names = ["bus:req", "bus:reply", "mind:turns"]
    x = np.column_stack(
        [
            surprise,
            surprise + 1e-4 * rng.normal(size=n),
            rng.normal(size=n),
        ]
    )
    groups = {name: ("mind" if name.startswith("mind:") else "mind") for name in names}

    def fake_load(uri, since, **kwargs):
        return x, names, groups, idx, {"bus_traffic_rollup_5m": n}

    monkeypatch.setattr(cgch, "load", fake_load)
    window_end = datetime.fromtimestamp(int(idx[-1] + 1) * 300, tz=timezone.utc)
    window_start = window_end - timedelta(days=7)
    channels, counts, members = cgch.fetch_surprise_channels("postgresql://unused", window_start, window_end)
    assert counts["meta:copy_groups_merged"] >= 1
    assert counts["meta:channels_after_copy_merge"] < counts["meta:channels_before_copy_merge"]
    assert "bus:reply" not in channels
    merged = next(name for name in channels if "copies" in name)
    assert members[merged] == ["bus:req", "bus:reply"]  # the link check needs every copy
    assert members["mind:turns"] == ["mind:turns"]
    assert "mind:turns" in channels


def test_fetch_merge_then_divergence_joins_stripped_copy_suffix(monkeypatch) -> None:
    from orion.schemas.causal_geometry import CausalGeometryEdgeV2
    from orion.substrate.causal_geometry_engine import build_divergence

    day = BUCKETS_PER_DAY
    n = 20 * day
    idx = np.arange(1_700_000 * day, 1_700_000 * day + n)
    rng = np.random.default_rng(2)
    surprise = rng.normal(size=n)
    names = ["body:pressure", "body:pressure_dup", "mind:turns"]
    x = np.column_stack(
        [
            surprise,
            surprise + 1e-4 * rng.normal(size=n),
            rng.normal(size=n),
        ]
    )
    groups = {name: ("body" if name.startswith("body:") else "mind") for name in names}

    def fake_load(uri, since, **kwargs):
        return x, names, groups, idx, {"orion_biometrics_summary": n}

    monkeypatch.setattr(cgch, "load", fake_load)
    window_end = datetime.fromtimestamp(int(idx[-1] + 1) * 300, tz=timezone.utc)
    window_start = window_end - timedelta(days=7)
    channels, counts, members = cgch.fetch_surprise_channels("postgresql://unused", window_start, window_end)
    assert counts["meta:copy_groups_merged"] >= 1
    merged_name = next(name for name in channels if "copies" in name)
    assert merged_name.startswith("body:pressure")
    edge = CausalGeometryEdgeV2(
        source_id=merged_name,
        target_id="mind:turns",
        lag_sec=0,
        strength=0.5,
        significance=0.9,
        n_samples=80,
        window_start=window_start,
        window_end=window_end,
    )
    topology = {
        "edges": [
            {
                "source_id": "capability:transport",
                "target_id": "capability:orchestration",
                "weight": 0.2,
                "channel_map": {"cpu_pressure": "pressure"},
            }
        ]
    }
    divergence = build_divergence([edge], [], topology)
    both = [entry for entry in divergence if entry.status == "both"]
    assert len(both) == 1
    assert both[0].target_id.endswith("#pressure")


def test_biometrics_derived_bus_channels_are_body() -> None:
    """Orion's review of PR #4846: spark:signal is the biometrics strain composite, and
    telemetry:biometrics is the raw sensor feed. Both come from orion-biometrics, so both are body."""
    from orion.substrate.causal_geometry_channels import bus_channel_group

    assert bus_channel_group("orion:spark:signal") == "body"
    assert bus_channel_group("orion:telemetry:biometrics") == "body"
    assert bus_channel_group("orion:biometrics:cluster") == "body"
    assert bus_channel_group("orion:cognition:trace") == "mind"
    assert bus_channel_group("orion:spark:telemetry") == "mind"
