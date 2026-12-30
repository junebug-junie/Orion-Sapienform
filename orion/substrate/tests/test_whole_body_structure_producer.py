"""Layer 2 producer (Patch 4): loaded levels -> WholeBodyStructureV1 -> bus. Never raises."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from orion.schemas.causal_geometry import WholeBodyStructureV1
from orion.substrate import whole_body_structure_producer as prod
from orion.substrate.causal_geometry_channels import bucket_index
from orion.substrate.causal_geometry_links import ChannelLinks

END = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _no_database(monkeypatch):
    monkeypatch.setattr(prod, "load_links_twice", lambda uri, start, end, **k: ChannelLinks())


def _levels(days=21, seed=0):
    rng = np.random.default_rng(seed)
    b1 = bucket_index(END) - 1
    idx = np.arange(b1 - days * 288 + 1, b1 + 1)
    t = len(idx)
    clock = np.sin(2 * np.pi * (idx % 288) / 288)  # a daily rhythm every channel shares
    shared = rng.standard_normal(t)
    body = 5 + clock[:, None] + rng.standard_normal((t, 4)) + shared[:, None]
    mind = 3 + clock[:, None] + rng.standard_normal((t, 3)) + 0.8 * shared[:, None]
    names = ["body:cpu", "body:gpu_util", "body:power", "body:thermal", "bus:orion:a", "bus:orion:b", "mind:salience_traces"]
    group = {n: ("body" if n.startswith("body:") else "mind") for n in names}
    return np.concatenate([body, mind], axis=1), names, group, idx


def test_build_structure_publishes_only_the_kept_features_with_their_verdicts():
    raw, names, group, idx = _levels()
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={"t": 1})
    assert isinstance(row, WholeBodyStructureV1)
    assert row.structure_id == "wbs:2026-12-09T09:00:00+00:00"
    assert row.window_start == END - timedelta(hours=24)
    assert row.span_start == END - timedelta(days=7)
    assert row.body_coupling.gate_verdict == "keep"
    assert row.body_mind_coupling.gate_verdict == "keep_provisional_display_only"
    assert row.body_coupling.channels == 4
    assert row.body_mind_coupling.channels_by_group["body"] == 4
    assert not row.insufficient_data
    dumped = row.model_dump()
    for dropped in ("modes_effective", "leading_share", "structure_drift", "redundancy_synergy"):
        assert dropped not in dumped


def test_shared_daily_rhythm_alone_is_not_coupling():
    """Surprise removes the clock: channels that only share the daily rhythm read near chance."""
    rng = np.random.default_rng(3)
    raw, names, group, idx = _levels()
    clock = np.sin(2 * np.pi * (idx % 288) / 288)
    raw = 5 + 3 * clock[:, None] + rng.standard_normal(raw.shape)
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert abs(row.body_coupling.z) < 3


def test_body_null_draws_from_the_long_span_like_the_replay():
    """Review finding: a 7-day body null put copies ~55 buckets apart; the replay's 30-day block
    put them ~235 apart. The body block now uses every row with body surprise."""
    raw, names, group, idx = _levels(days=30)
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    rows_with_surprise = (30 - 3) * 288  # the first 3 days only build the profile
    assert row.body_coupling.null_min_gap_buckets >= (rows_with_surprise - 288) // 4 // 2
    assert row.body_mind_coupling.null_min_gap_buckets < row.body_coupling.null_min_gap_buckets


def test_same_hour_is_reproducible_and_deterministic_id_dedups():
    raw, names, group, idx = _levels()
    a = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    b = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert a.structure_id == b.structure_id
    assert a.body_coupling == b.body_coupling


def test_too_little_history_is_insufficient_with_a_reason():
    raw, names, group, idx = _levels(days=4)  # 3 days of profile leave < 24 h of surprise
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert row.insufficient_data
    assert row.body_coupling is None and row.body_mind_coupling is None
    assert row.notes


def _with_bus_holes(share: float, *, hours: int, days: int = 21):
    """Every bus reading missing in ``share`` of the buckets of the last ``hours``, spread evenly."""
    raw, names, group, idx = _levels(days=days)
    raw, names = raw[:, :-1], names[:-1]  # as live: only bus channels are steady enough on the mind side
    rows = np.arange(len(idx) - hours * 12, len(idx))
    bad = rows[np.floor(np.arange(len(rows)) * share) != np.floor((np.arange(len(rows)) + 1) * share)]
    raw[np.ix_(bad, [j for j, n in enumerate(names) if n.startswith("bus:")])] = np.nan
    return raw, names, group, idx


def test_an_hour_emptied_by_bus_holes_says_when_the_number_can_return():
    raw, names, group, idx = _with_bus_holes(0.25, hours=72)  # 216 of 2,016 buckets, 14 too many
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert row.body_coupling is not None and row.body_mind_coupling is None
    [note] = [n for n in row.notes if "the bus record has holes" in n]
    assert "89.3% of the last 7 days (needs 90%), 75.0% of the last 24 h (needs 75%)" in note
    promised = datetime.strptime(note.split("with a number: ")[1][:17], "%Y-%m-%d %H:%MZ").replace(tzinfo=timezone.utc)
    # The first hole is 72 h old, so none leaves the 7 days for 96 h. 15 more must go: 5 hours.
    assert promised == END + timedelta(hours=96 + 5)

    def scored_at(end: datetime) -> bool:
        """The same history with a perfect bus from END on, scored by the real rule."""
        more = int((end - END).total_seconds() // 300)
        full = _levels(days=30)[0][:, :-1]
        later = np.concatenate([raw, full[:more]])
        later_idx = np.arange(idx[0], idx[0] + len(later))
        return prod.build_structure(
            later, names, group, later_idx, window_end=end, source_row_counts={}
        ).body_mind_coupling is not None

    assert scored_at(promised)
    assert not scored_at(promised - timedelta(hours=1))


def test_a_gap_in_the_body_record_is_named_and_can_set_the_date():
    raw, names, group, idx = _with_bus_holes(0.25, hours=72)
    raw[-120 * 12:, [j for j, n in enumerate(names) if n.startswith("body:")]] = np.nan  # five days
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    [note] = [n for n in row.notes if "holes" in n]
    assert "the bus and body records have holes" in note
    # 1,440 of 2,016 rows: 1,239 must leave the 7 days, and the oldest is 5 days old: 48 h + 104 h.
    assert f"with a number: {END + timedelta(hours=48 + 104):%Y-%m-%d %H:%M}Z" in note


def test_the_return_note_is_only_about_holes_in_the_bus_record():
    raw, names, group, idx = _levels()
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert not [n for n in row.notes if "holes" in n]  # scored
    raw[:, [j for j, n in enumerate(names) if n.startswith("body:")]] = np.nan
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert row.body_mind_coupling is None and not [n for n in row.notes if "holes" in n]


# 06:02 on 11 Dec. The live cycle owns 06:00. The backlog is the 48 hours before that.
_NOW = datetime(2026, 12, 11, 6, 2, tzinfo=timezone.utc)
_BACKLOG_START = datetime(2026, 12, 9, 6, tzinfo=timezone.utc)


def _stored(end: datetime, *, missing: int = 6, note: str = "") -> prod.StoredStructureHour:
    return prod.StoredStructureHour(
        window_end=end,
        source_row_counts={
            "meta:window_bus_buckets_missing": missing,
            "meta:window_body_buckets_missing": 0,
        },
        notes=(note,) if note else (),
    )


def _filled(*, gap: datetime | None = None, degraded: dict[datetime, str] | None = None):
    degraded = degraded or {}
    rows = []
    for i in range(48):
        hour = _BACKLOG_START + timedelta(hours=i)
        if hour == gap:
            continue
        note = degraded.get(hour, "")
        rows.append(_stored(hour, missing=37 if note else 6, note=note))
    return rows


def test_degraded_is_the_never_stored_note_or_more_than_a_quarter_of_the_buckets():
    from orion.schemas.causal_geometry import (
        STRUCTURE_BUCKETS_MISSING_DEGRADED,
        STRUCTURE_PUBLISHED_DEGRADED_KEY,
        structure_row_degraded,
        structure_row_should_replace,
    )
    from orion.substrate.whole_body_structure_live import WINDOW_BUCKETS

    assert WINDOW_BUCKETS // 4 == STRUCTURE_BUCKETS_MISSING_DEGRADED
    assert not structure_row_degraded({"meta:window_bus_buckets_missing": 6}, [])
    assert not structure_row_degraded({"meta:window_bus_buckets_missing": 72}, [])
    assert structure_row_degraded({"meta:window_bus_buckets_missing": 73}, [])
    assert structure_row_degraded(
        {"meta:window_bus_buckets_missing": 37},
        ["window's last bucket was never stored (bus or body)"],
    )
    # The stamp flags a row even when the note is gone and the hole count is under 72.
    assert structure_row_degraded({STRUCTURE_PUBLISHED_DEGRADED_KEY: 1, "meta:window_bus_buckets_missing": 6}, [])
    clean = {"meta:window_bus_buckets_missing": 50, "meta:window_body_buckets_missing": 0}
    worse = {"meta:window_bus_buckets_missing": 60, "meta:window_body_buckets_missing": 0}
    noted = {"meta:window_bus_buckets_missing": 37, "meta:window_body_buckets_missing": 0}
    note = ["window's last bucket was never stored"]
    assert structure_row_should_replace(worse, [], clean, [])
    assert not structure_row_should_replace(clean, [], worse, [])
    assert not structure_row_should_replace(clean, [], clean, [])
    assert structure_row_should_replace(noted, note, clean, [])
    # Fewer holes do not win while the new row is still degraded.
    assert not structure_row_should_replace(worse, [], {**clean, STRUCTURE_PUBLISHED_DEGRADED_KEY: 1}, [])


def test_backlog_picks_the_oldest_gap_before_a_degraded_hour():
    gap = datetime(2026, 12, 10, 3, tzinfo=timezone.utc)
    degraded = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    stored = _filled(gap=gap, degraded={degraded: "window's last bucket was never stored"})
    assert prod.next_backlog_hour(stored, now=_NOW) == gap


def test_backlog_picks_the_oldest_degraded_hour_when_nothing_is_missing():
    older = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    newer = datetime(2026, 12, 10, 18, tzinfo=timezone.utc)
    note = "window's last bucket was never stored"
    stored = _filled(degraded={older: note, newer: note})
    assert prod.next_backlog_hour(stored, now=_NOW) == older
    assert prod.next_backlog_hour(stored, now=_NOW, skip={older}) == newer


def test_hours_before_the_first_stored_row_are_not_gaps():
    first = datetime(2026, 12, 9, 19, tzinfo=timezone.utc)
    hole = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    stored = []
    hour = first
    while hour < datetime(2026, 12, 11, 6, tzinfo=timezone.utc):
        if hour != hole:
            stored.append(_stored(hour))
        hour += timedelta(hours=1)
    assert prod.next_backlog_hour(stored, now=_NOW, first_window_end=first) == hole
    assert prod.next_backlog_hour([], now=_NOW, first_window_end=None) is None


def test_backlog_ignores_the_current_hour_and_anything_older_than_48_hours():
    current = datetime(2026, 12, 11, 6, tzinfo=timezone.utc)
    too_old = datetime(2026, 12, 9, 5, tzinfo=timezone.utc)
    stored = _filled()
    stored.append(_stored(too_old, missing=80))
    assert prod.next_backlog_hour(stored, now=_NOW) is None
    assert current not in {row.window_end for row in stored}


def test_stored_rows_floor_to_the_hour():
    parsed = prod.stored_hours_from_rows([
        (datetime(2026, 12, 10, 1, 0, 1), {"meta:window_bus_buckets_missing": 37}, "never stored"),
    ])
    assert parsed[0].window_end == datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    from orion.schemas.causal_geometry import structure_row_degraded
    assert structure_row_degraded(parsed[0].source_row_counts, parsed[0].notes)


def test_backlog_does_not_publish_a_hour_that_is_still_degraded(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr(prod, "load", lambda *a, **k: (np.zeros((1, 1)), ["body:a"], {}, np.array([0]), {}))
    monkeypatch.setattr(prod, "window_closed", lambda *a, **k: True)
    row = WholeBodyStructureV1(
        structure_id=f"wbs:{END.isoformat()}",
        generated_at=END,
        window_start=END - timedelta(hours=24),
        window_end=END,
        span_start=END - timedelta(days=7),
        source_row_counts={"meta:window_bus_buckets_missing": 80, "meta:window_body_buckets_missing": 0},
    )
    monkeypatch.setattr(prod, "build_structure", lambda *a, **k: row)
    published = MagicMock()
    monkeypatch.setattr(prod, "publish_structure", published)
    result = prod.run_structure_cycle(
        postgres_uri="postgresql://unused",
        bus_url="redis://unused",
        bus_enabled=False,
        publish_degraded=False,
        now=END + timedelta(minutes=2),
    )
    published.assert_not_called()
    assert result["stage"] == "still_degraded"
    assert result["published"] is False
    assert result["structure_id"] == row.structure_id


def test_empty_load_is_insufficient_not_an_exception():
    row = prod.build_structure(np.zeros((0, 0)), [], {}, np.arange(0), window_end=END, source_row_counts={})
    assert row.insufficient_data and row.notes == ["loader returned no channels"]


def test_cycle_never_raises_when_the_load_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(prod, "load", boom)
    out = prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END)
    assert out["ok"] is False and out["stage"] == "measurement" and "db down" in out["error"]


def test_cycle_loads_profile_plus_span_and_publishes_the_hour(monkeypatch):
    raw, names, group, idx = _levels()
    seen = {}

    def fake_load(uri, since, *, until, biometrics_node):
        seen["since"], seen["until"] = since, until
        return raw, names, group, idx, {"orion_biometrics_summary": 9}

    published = []
    monkeypatch.setattr(prod, "load", fake_load)
    monkeypatch.setattr(prod, "publish_structure", lambda **kw: published.append(kw) or {"ok": True, "error": None})
    out = prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=2))
    assert seen["until"] == END  # floored to the hour
    assert seen["since"] == END - timedelta(days=30)
    assert out["ok"] and out["structure_id"] == "wbs:2026-12-09T09:00:00+00:00"
    counts = published[0]["structure"].source_row_counts
    assert counts["orion_biometrics_summary"] == 9
    assert counts["meta:window_bus_buckets_missing"] == 0 and counts["meta:window_body_buckets_missing"] == 0


def _patch_load(monkeypatch, raw, names, group, idx):
    monkeypatch.setattr(prod, "load", lambda uri, since, *, until, biometrics_node: (raw, names, group, idx, {}))
    published = []
    monkeypatch.setattr(prod, "publish_structure", lambda **kw: published.append(kw) or {"ok": True, "error": None})
    return published


def test_hour_with_its_last_bus_bucket_missing_is_not_published(monkeypatch):
    """Orion's review of PR #4846: rows are insert-only, so a half-written hour must wait."""
    raw, names, group, idx = _levels()
    raw = raw.copy()
    bus = [j for j, n in enumerate(names) if n.startswith("bus:")]
    raw[-1, bus] = np.nan  # the bus mirror has not stored 08:55-09:00 yet
    assert not prod.window_closed(raw, names, idx, END)
    published = _patch_load(monkeypatch, raw, names, group, idx)
    out = prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=2))
    assert out["stage"] == "window_incomplete" and not out["published"] and not published
    out = prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=17),
                                   require_closed=False)
    assert out["published"]
    assert any("never stored" in n for n in published[0]["structure"].notes)
    from orion.schemas.causal_geometry import STRUCTURE_PUBLISHED_DEGRADED_KEY
    assert published[0]["structure"].source_row_counts[STRUCTURE_PUBLISHED_DEGRADED_KEY] == 1


def test_closed_hour_is_published_without_a_note(monkeypatch):
    raw, names, group, idx = _levels()
    assert prod.window_closed(raw, names, idx, END)
    published = _patch_load(monkeypatch, raw, names, group, idx)
    prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=2))
    assert not any("never stored" in n for n in published[0]["structure"].notes)
    from orion.schemas.causal_geometry import STRUCTURE_PUBLISHED_DEGRADED_KEY
    assert STRUCTURE_PUBLISHED_DEGRADED_KEY not in published[0]["structure"].source_row_counts


def test_hour_with_its_last_body_bucket_missing_is_not_closed():
    """Orion's round 2: body_coupling reads body:* alone, so the body source is gated too."""
    raw, names, group, idx = _levels()
    raw = raw.copy()
    raw[-1, [j for j, n in enumerate(names) if n.startswith("body:")]] = np.nan
    assert not prod.window_closed(raw, names, idx, END)


def test_degraded_hour_records_how_much_is_missing(monkeypatch):
    """Orion's round 2: 5 minutes lost and 3 hours lost must not look the same."""
    raw, names, group, idx = _levels()
    raw = raw.copy()
    raw[-36:, [j for j, n in enumerate(names) if n.startswith("bus:")]] = np.nan  # 3 h of bus lost
    published = _patch_load(monkeypatch, raw, names, group, idx)
    prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=17), require_closed=False)
    row = published[0]["structure"]
    assert row.source_row_counts["meta:window_bus_buckets_missing"] == 36
    assert row.source_row_counts["meta:window_body_buckets_missing"] == 0
    assert any("36 bus and 0 body buckets of 288 missing" in n for n in row.notes)


def _links_for(names):
    from orion.substrate.causal_geometry_links import links_from_rows

    return links_from_rows(
        [("bus:orion:a", "bus:orion:a", 50, 50, 50)],
        [("bus:orion:a", "svc", 9), ("bus:orion:b", "biometrics", 9), ("bus:orion:biometrics:cluster", "biometrics", 9)],
    )


def test_hour_names_pairs_with_their_traffic_link(monkeypatch):
    raw, names, group, idx = _levels()
    cluster = "bus:orion:biometrics:cluster"  # body, but a message count: it can share a sender
    names = [cluster if n == "body:thermal" else n for n in names][1:]  # 3 x 3: every pair is named
    raw, group = raw[:, 1:], {**group, cluster: "body"}
    published = _patch_load(monkeypatch, raw, names, group, idx)
    asked = []
    monkeypatch.setattr(prod, "load_links_twice", lambda uri, start, end, **k: asked.append((start, end, k)) or _links_for(names))
    prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=2))
    # The scored window, not the 30-day load; and a limit that leaves room for two tries in one 10-minute cycle.
    assert asked == [(END - timedelta(hours=24), END, {"budget_sec": prod.LINK_BUDGET_SEC})]
    assert 2 * prod.LINK_BUDGET_SEC < 600
    row = published[0]["structure"]
    pairs = row.body_mind_coupling.top_pairs
    assert 0 < len(pairs) <= 10
    got = {(p.body == cluster, p.mind, p.link) for p in pairs}
    want = {
        (True, "bus:orion:a", "none"), (True, "bus:orion:b", "same_publisher"), (True, "mind:salience_traces", "unknown"),
        (False, "bus:orion:a", "none"), (False, "bus:orion:b", "sensor_service"), (False, "mind:salience_traces", "unknown"),
    }
    assert got == want
    assert row.body_coupling.top_pairs is None
    assert not any("pair links unknown" in n for n in row.notes)


def test_failed_link_read_still_publishes_and_says_unknown(monkeypatch):
    raw, names, group, idx = _levels()
    published = _patch_load(monkeypatch, raw, names, group, idx)

    def boom(*a, **k):
        raise RuntimeError("postgresql://secret")

    monkeypatch.setattr(prod, "load_links_twice", boom)
    out = prod.run_structure_cycle(postgres_uri="x", bus_url="y", now=END + timedelta(minutes=2))
    row = published[0]["structure"]
    assert out["published"]
    assert {p.link for p in row.body_mind_coupling.top_pairs} == {"unknown"}
    assert any("pair links unknown" in n for n in row.notes) and "secret" not in str(row.notes)
    from orion.schemas.causal_geometry import structure_row_degraded
    assert not structure_row_degraded(row.source_row_counts, row.notes)  # the numbers are still whole


def test_every_body_mind_row_says_which_channel_is_left_out():
    """The series steps down when this ships (median z 4.43 to 2.88), with no change in Orion (review of PR #5651)."""
    from orion.schemas.causal_geometry import structure_row_degraded

    raw, names, group, idx = _levels()
    row = prod.build_structure(raw, names, group, idx, window_end=END, source_row_counts={})
    assert [n for n in row.notes if "bus:orion:signals:*, bus:orion:spark:signal" in n and "#5650" in n and "#5674" in n]
    assert not structure_row_degraded(row.source_row_counts, row.notes)
