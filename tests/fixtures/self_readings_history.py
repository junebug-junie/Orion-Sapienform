"""Deterministic 7-day prediction-error histories shaped like the live table (2026-10-14).

Live shapes (substrate_node_prediction_error_history, 7 days to 2026-10-14 03:26 UTC):
biometrics 0% zeros, p50 0.022, p90 0.077; bus_synaptic p50 0.032, p90 0.065; execution 73%
zeros, p90 0.53; chat 70% zeros; route 87% zeros, values in quarters; codebase 89% zeros;
cabinet 98.4% zeros (a trigger); strain news one 1.0 row per event (a trigger); harness_closure a constant 0.65 placeholder. Steps are coarser
than live so the tests stay fast; every node still clears the 200-reading history floor.

2026-11: bus_synaptic and route were retired (PE suite rebuild step 5) and left
this fixture; chat followed 2026-11-13 (step 6), replaced by node:prediction.chat_turn,
and codebase the same day (a churn z, no successor). The continuous body source that must be SUSTAINED to win
(orion/attention/sustained.py) was bus_synaptic, then biometrics. Biometrics was retired
2026-11-18 (#3575) and no live glossary node is continuous any more, so the rule is tested on
a TEST-ONLY probe node (``CONTINUOUS_BODY``) that a test registers in the glossary with
``install_probe_glossary(monkeypatch)``: a per-tick level body signal shaped like biometrics was.

2026-11-24 (#3576): node:substrate.execution, the last event-written level body node, was retired
too. Its shape lives on as a second TEST-ONLY probe, ``EVENT_BODY`` (same installer): written only
when a batch arrives, ~73% exact zeros, spikes to 1.0. No live glossary node has that shape now
(the node:prediction.* successors are surprise_excess), so tests of the event-written rules use it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

NOW = datetime(2026, 10, 14, 3, 30, tzinfo=timezone.utc)
CONTINUOUS_BODY = "node:substrate.probe"
EVENT_BODY = "node:substrate.probe_event"
Row = tuple[str, datetime, float]

# The retired biometrics entry's semantics, minus the metacog prompt site (biometrics retired
# 2026-11-18, #3575): a per-tick level body signal that reaches the self-readings prompt.
PROBE_SEMANTICS = {
    "value_kind": "level",
    "rest": "about 0.02-0.03 (test-only probe)",
    "rest_range": [0.0, 0.03],
    "sparsity": "per_tick",
    "absent_means": "carried forward between samples (test-only probe).",
    "prompt_sites": ["orion.attention.self_readings:render_self_readings"],
}


# The retired execution entry's semantics (retired 2026-11-24, #3576), minus the metacog prompt
# site: an event-written level body signal that reaches the self-readings prompt.
EVENT_SEMANTICS = {
    "value_kind": "level",
    "rest": "0.0 = change at or below its usual (test-only probe). Mostly zero by design.",
    "rest_range": [0.0, 0.0],
    "sparsity": "designed_sparse",
    "absent_means": (
        "only written when a batch carried events; between batches the last value is carried "
        "forward in node_vectors (test-only probe)."
    ),
    "prompt_sites": ["orion.attention.self_readings:render_self_readings"],
}


def install_probe_glossary(monkeypatch) -> None:
    """Add glossary entries for ``CONTINUOUS_BODY`` and ``EVENT_BODY`` (test only) and clear every
    cache that read the glossary, so world-first, self-readings and the episode gate see one
    continuous and one event-written body node."""
    import orion.attention.self_readings as sr
    import orion.attention.world_first as wf
    import orion.field.channel_glossary as cg

    real = cg.load_glossary()
    probe = cg.FieldChannelGlossaryEntry(
        channel="prediction_error", level=("node",), category="physical_substrate",
        meaning="TEST-ONLY per-tick level body signal (stands in for the retired node:substrate.biometrics)",
        node=CONTINUOUS_BODY, semantics=cg._freeze_semantics(PROBE_SEMANTICS),
    )
    event = cg.FieldChannelGlossaryEntry(
        channel="prediction_error", level=("node",), category="self_monitoring",
        meaning="TEST-ONLY event-written level body signal (stands in for the retired node:substrate.execution)",
        node=EVENT_BODY, semantics=cg._freeze_semantics(EVENT_SEMANTICS),
    )
    patched = {**real, "entries": tuple(real["entries"]) + (probe, event)}
    real_load = cg.load_glossary
    monkeypatch.setattr(cg, "load_glossary", lambda path=None: patched if path is None else real_load(path))
    for name in ("_SEMANTICS_CACHE", "_EVENT_WRITTEN_CACHE", "_CONTINUOUS_CACHE"):
        monkeypatch.setattr(wf, name, {})
    monkeypatch.setattr(sr, "_NODES_CACHE", None)


def _series(node: str, step_min: float, fn, *, now: datetime = NOW, days: float = 7.0) -> list[Row]:
    n = int(days * 24 * 60 / step_min)
    return [(node, now - timedelta(minutes=step_min * k), float(fn(k))) for k in range(n, 0, -1)]


# Six historical warming episodes (onsets) in the week, each 30 minutes of "on" rows.
_CABINET_BURSTS = (300, 600, 900, 1200, 1500, 1800)
# Eight historical strain news events in the week (one 1.0 row each).
_STRAIN_EVENTS = (150, 400, 650, 900, 1150, 1400, 1650, 1900)


def calm_rows(now: datetime = NOW) -> list[Row]:
    """Every node in its usual range; event-written nodes' last event long past."""
    rows: list[Row] = []
    rows += _series(CONTINUOUS_BODY, 5, lambda k: 0.005 + (k * 37 % 100) / 1400.0, now=now)
    rows += _series(EVENT_BODY, 10, lambda k: 0.0 if k % 4 else 0.2 + (k % 7) / 10.0, now=now)
    # chat-turn surprise (node:prediction.chat_turn, 2026-11-13; replaced node:substrate.chat): one
    # write per settled chat turn, ~80% exact 0.0 (live replay shape).
    rows += _series("node:prediction.chat_turn", 15, lambda k: 0.0 if k % 5 else (k * 23 % 100) / 120.0, now=now)
    # cabinet: a trigger. A few historical bursts (k in a 12-reading run), zero otherwise.
    rows += _series("node:substrate.cabinet", 5, lambda k: 0.7 if any(b <= k < b + 6 for b in _CABINET_BURSTS) else 0.0, now=now)
    rows += _series("node:substrate.harness_closure", 60, lambda k: 0.65, now=now)
    # strain news: a trigger. A 0.0 every tick, one 1.0 row per news event (budgeted, rare).
    rows += _series("node:substrate.strain", 5, lambda k: 1.0 if k in _STRAIN_EVENTS else 0.0, now=now)
    # feeling news: same trigger shape as strain news.
    rows += _series("node:substrate.feeling", 5, lambda k: 1.0 if k in _STRAIN_EVENTS else 0.0, now=now)
    # forecast surprise (node:prediction.*, 2026-11-11): one write per scored outcome (~5 min),
    # ~60% exact 0.0, otherwise clip(z / 3) mostly below 0.55 (live replay shape).
    rows += _series("node:prediction.room", 5, lambda k: 0.0 if k % 5 < 3 else (k * 29 % 100) / 180.0, now=now)
    rows += _series("node:prediction.body", 5, lambda k: 0.0 if k % 5 < 3 else (k * 31 % 100) / 200.0, now=now)
    # family A body joint surprise (2026-11-18, #3575, successor of node:substrate.biometrics): same
    # shape, one write per scored bucket, ~58% exact 0.0 (live replay of stored joint rows).
    rows += _series("node:prediction.body_joint", 5, lambda k: 0.0 if k % 5 < 3 else (k * 41 % 100) / 210.0, now=now)
    # perception is the world, not the body: never a self-reading.
    rows += _series("node:substrate.perception", 5, lambda k: 0.0 if k % 2 else 0.9, now=now)
    return rows


def busy_body_rows(now: datetime = NOW) -> list[Row]:
    """Calm history, then: an event-body (execution-shaped) spike 30 s ago, biometrics at its week's top for the
    last ~9 minutes (biometrics reads every tick, so one hot reading is not enough: it must be
    sustained, orion/attention/sustained.py), and the cabinet warming alarm going off twice in
    the last hour (30 s cadence, like live)."""
    hour_ago = now - timedelta(hours=1)
    ten_min_ago = now - timedelta(minutes=10)
    # The cabinet's real cadence in the last hour: a row every 30 s, "on" (>0) while warming.
    rows = [
        r for r in calm_rows(now)
        if not (r[0] == "node:substrate.cabinet" and r[1] > hour_ago)
        and not (r[0] == CONTINUOUS_BODY and r[1] > ten_min_ago)
    ]
    rows.append((EVENT_BODY, now - timedelta(seconds=30), 1.0))
    # biometrics at a ~60 s cadence: hot from 560 s ago to now (> 300 s of the last 600).
    for s in range(560, 0, -60):
        rows.append((CONTINUOUS_BODY, now - timedelta(seconds=s - 20), 0.2))
    for i in range(1, 120):  # 119 checks, two warming episodes -> 2 onsets, not 36 "firings"
        t = hour_ago + timedelta(seconds=30 * i)
        on = (10 * 60 <= 30 * i < 20 * 60) or (40 * 60 <= 30 * i < 44 * 60)
        rows.append(("node:substrate.cabinet", t, 0.8 if on else 0.0))
    return rows


def body_spike_rows(now: datetime = NOW) -> list[Row]:
    """Calm history at a 60 s cadence for the last 10 minutes on the continuous body node
    (biometrics), then ONE reading at its week's top 20 s ago: high for itself now, but a
    one-reading flicker."""
    ten_min_ago = now - timedelta(minutes=10)
    rows = [r for r in calm_rows(now) if not (r[0] == CONTINUOUS_BODY and r[1] > ten_min_ago)]
    for s in range(620, 80, -60):
        rows.append((CONTINUOUS_BODY, now - timedelta(seconds=s), 0.02))
    rows.append((CONTINUOUS_BODY, now - timedelta(seconds=20), 0.2))
    return rows
