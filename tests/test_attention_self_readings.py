"""Self-readings (self-calibration spec section C): build + render, pure."""

from __future__ import annotations

import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest

import orion.attention.self_readings as sr
import orion.attention.world_first as wf
from orion.attention.pe_history_cache import NodePeHistoryCache

_spec = importlib.util.spec_from_file_location(
    "self_readings_history", Path(__file__).parent / "fixtures" / "self_readings_history.py"
)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)  # type: ignore[union-attr]
NOW = fx.NOW
# node:substrate.execution was retired 2026-11-24 (#3576). Its role in these tests (an
# event-written level body signal that reaches the prompt) is played by the test-only EVENT_BODY
# probe; the glossary probes are installed for every test except the one pinning the real list.
EVENT_BODY = fx.EVENT_BODY
_REAL_GLOSSARY_TESTS = {"test_prompt_reaching_nodes_come_from_the_glossary_and_exclude_world_and_placeholder"}


@pytest.fixture(autouse=True)
def _install_probe_glossary(request, monkeypatch):
    if request.function.__name__ not in _REAL_GLOSSARY_TESTS:
        fx.install_probe_glossary(monkeypatch)


def _cache(rows, now=NOW) -> NodePeHistoryCache:
    cache = NodePeHistoryCache()
    cache.refresh(lambda since: [r for r in rows if r[1] >= since], now=now)
    return cache


def _by_id(readings):
    return {r.source_id: r for r in readings}


def test_prompt_reaching_nodes_come_from_the_glossary_and_exclude_world_and_placeholder() -> None:
    nodes = sr.prompt_reaching_nodes()
    assert nodes == sorted([
        "node:substrate.cabinet",
        "node:substrate.feeling",
        "node:substrate.strain",
        # forecast surprise (value_kind surprise_excess, 2026-11-11): a measurement, the body.
        "node:prediction.body", "node:prediction.room",
        # chat-turn surprise (2026-11-13), successor of node:substrate.chat.
        "node:prediction.chat_turn",
        # family A body joint (2026-11-18, #3575), successor of node:substrate.biometrics. The room
        # joint is a world source: never a self-reading.
        "node:prediction.body_joint",
    ])
    assert "node:prediction.room_joint" not in nodes
    assert "node:substrate.biometrics" not in nodes
    assert "node:substrate.execution" not in nodes  # retired 2026-11-24 (#3576)
    # bus_synaptic and route retired 2026-11 (PE suite rebuild step 5), chat 2026-11-13 (step 6).
    assert "node:substrate.bus_synaptic" not in nodes and "node:substrate.route" not in nodes
    assert "node:substrate.chat" not in nodes
    assert "node:substrate.perception" not in nodes  # the world, not the body
    assert "node:substrate.harness_closure" not in nodes  # placeholder


def test_calm_body_renders_nothing() -> None:
    block = sr.project_self_readings(_cache(fx.calm_rows()), now=NOW)
    assert block.text == ""
    assert block.skip_reason == "all_calm"
    assert all(not r.unusual for r in block.readings)
    assert {r.state for r in block.readings} == {"live"}


def test_missing_history_renders_nothing_and_is_not_calm() -> None:
    block = sr.project_self_readings(NodePeHistoryCache(), now=NOW)
    assert block.text == ""
    assert block.skip_reason == "no_history"  # never "all_calm" without a single live reading
    assert {r.state for r in block.readings} == {"no_reading"}
    assert all(r.value is None and r.score_0_10 is None for r in block.readings)


def test_stale_history_renders_nothing() -> None:
    later = NOW + timedelta(hours=2)  # every reading older than the 1800 s horizon
    block = sr.project_self_readings(_cache(fx.busy_body_rows()), now=later)
    assert block.text == ""
    assert {r.state for r in block.readings} == {"stale"}


def test_a_real_high_signal_renders_with_its_row_ref() -> None:
    block = sr.project_self_readings(_cache(fx.busy_body_rows()), now=NOW)
    assert block.skip_reason is None
    by = _by_id(block.readings)
    ex = by[EVENT_BODY]
    assert ex.unusual and ex.state == "live" and ex.value == 1.0
    assert ex.ref == "pe:probe_event@2026-10-14T03:29:30Z"
    assert ex.source_ref.startswith("substrate_node_prediction_error_history:node:substrate.probe_event@")
    assert f"[{ex.ref}]" in block.text
    assert EVENT_BODY in block.shown
    assert block.text.endswith("Nothing else I can read is unusual right now.")


def test_trigger_reads_as_a_rate_never_a_magnitude() -> None:
    block = sr.project_self_readings(_cache(fx.busy_body_rows()), now=NOW)
    cab = _by_id(block.readings)["node:substrate.cabinet"]
    assert cab.value_kind == "trigger"
    assert cab.rate_window_sec == 3600.0
    assert cab.value == 2.0  # 2 onsets in the last hour: not 36 "on" checks, not the 0.8 magnitude
    assert cab.unusual
    assert "went off 2 times in the last hour" in cab.plain
    # The ref names the newest ON row, not the trailing 0.0 write.
    # An alarm cites its firing as alarm:, never pe: (PE suite rebuild, 2026-11-13).
    assert cab.ref == "alarm:cabinet@2026-10-14T03:13:30Z"


def test_trigger_onsets_count_transitions_not_rows() -> None:
    t = [NOW - timedelta(seconds=30 * i) for i in range(10, 0, -1)]
    vals = [0, 1, 1, 1, 0, 0, 1, 1, 0, 1]
    assert sr.trigger_onsets(list(zip(t, vals))) == [t[1], t[6], t[9]]


def test_placeholder_never_rendered_as_a_measurement() -> None:
    rows = fx.busy_body_rows() + [("node:substrate.harness_closure", NOW - timedelta(seconds=5), 0.65)]
    readings = sr.build_self_readings(_cache(rows), now=NOW, nodes=["node:substrate.harness_closure"])
    assert readings == []
    block = sr.project_self_readings(_cache(rows), now=NOW)
    assert "harness" not in block.text and "0.65" not in block.text


def test_absent_signal_is_named_unreadable_not_calm() -> None:
    rows = [r for r in fx.busy_body_rows() if r[0] != "node:prediction.room"]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    room = _by_id(block.readings)["node:prediction.room"]
    assert room.state == "no_reading" and not room.unusual
    assert "Can't read right now: prediction.room (no reading)." in block.text


def test_event_signal_with_no_event_in_its_whole_history_is_quiet_not_unreadable() -> None:
    """node:prediction.chat_turn is written only when a chat turn settles: a week with no chat
    leaves it with no reading at all. That is quiet by design, not broken (review 2026-11-13)."""
    rows = [r for r in fx.busy_body_rows() if r[0] != "node:prediction.chat_turn"]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    turn = _by_id(block.readings)["node:prediction.chat_turn"]
    assert turn.state == "no_reading" and not turn.unusual
    assert "No recent events: prediction.chat_turn." in block.text
    assert "prediction.chat_turn (no reading)" not in block.text
    calm = [r for r in fx.calm_rows() if r[0] != "node:prediction.chat_turn"]
    assert sr.project_self_readings(_cache(calm), now=NOW).skip_reason == "all_calm"


def test_score_is_polarity_aware(monkeypatch) -> None:
    fx.install_probe_glossary(monkeypatch)  # continuous body probe (biometrics retired, #3575)
    rows = fx.busy_body_rows()
    base = _by_id(sr.build_self_readings(_cache(rows), now=NOW))[fx.CONTINUOUS_BODY]
    assert base.score_0_10 == 10 and base.unusual

    real = wf.node_prediction_error_semantics

    def flipped(node_id):
        vk, pol = real(node_id)
        return (vk, "higher_is_better") if node_id == fx.CONTINUOUS_BODY else (vk, pol)

    monkeypatch.setattr(wf, "node_prediction_error_semantics", flipped)
    monkeypatch.setattr(sr, "node_prediction_error_semantics", flipped)
    inv = _by_id(sr.build_self_readings(_cache(rows), now=NOW))[fx.CONTINUOUS_BODY]
    # At the top of its week: great if higher is better, so its bad-direction score is 0.
    assert inv.score_0_10 == 0 and not inv.unusual


def test_caps_on_count_and_chars() -> None:
    readings = sr.build_self_readings(_cache(fx.busy_body_rows()), now=NOW)
    many = [r.model_copy(update={"source_id": f"node:substrate.x{i}", "plain": r.plain})
            for i in range(5) for r in readings if r.unusual][:5]
    block = sr.render_self_readings(many, now=NOW, max_shown=3)
    assert len(block.shown) == 3 and block.lines_dropped == 2
    assert "2 more unusual signals not shown." in block.text
    assert len(block.text) <= 600
    tight = sr.render_self_readings(many, now=NOW, max_chars=250)
    assert len(tight.text) <= 250
    assert all(line.startswith("- ") or "unusual" in line for line in tight.text.splitlines())
    nothing_fits = sr.render_self_readings(many, now=NOW, max_chars=40)
    assert nothing_fits.text == "" and nothing_fits.skip_reason == "render_failed"


def test_event_reading_past_its_orienting_window_is_not_news() -> None:
    later = NOW + timedelta(seconds=400)  # the event probe's spike is now 430 s old
    readings = _by_id(sr.build_self_readings(_cache(fx.busy_body_rows()), now=later))
    ex = readings[EVENT_BODY]
    assert ex.state == "live" and not ex.unusual
    assert "orienting window" in ex.reason


def test_score_0_10_rounding() -> None:
    assert sr.score_0_10(None) is None
    assert sr.score_0_10(0.0) == 0
    assert sr.score_0_10(0.94) == 9
    assert sr.score_0_10(0.95) == 10
    assert sr.score_0_10(1.0) == 10


def test_unreadable_glossary_renders_nothing(monkeypatch) -> None:
    import orion.field.channel_glossary as cg

    monkeypatch.setattr(sr, "_NODES_CACHE", None)
    monkeypatch.setattr(cg, "load_glossary", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("x")))
    assert sr.prompt_reaching_nodes() == []
    block = sr.project_self_readings(_cache(fx.busy_body_rows()), now=NOW)
    assert block.text == "" and block.skip_reason == "no_history"


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_latest_value_is_no_reading_never_a_measurement(bad) -> None:
    rows = fx.busy_body_rows() + [(EVENT_BODY, NOW - timedelta(seconds=3), bad)]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    execution = _by_id(block.readings)[EVENT_BODY]
    assert execution.state == "no_reading" and execution.value is None and not execution.unusual
    assert "inf" not in block.text and "nan" not in block.text
    assert "probe_event (no reading)" in block.text


def test_calm_with_unread_signals_is_not_logged_all_calm(monkeypatch) -> None:
    fx.install_probe_glossary(monkeypatch)  # continuous body probe (biometrics retired, #3575)
    rows = [r for r in fx.calm_rows() if r[0] in (fx.CONTINUOUS_BODY,)]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    assert block.text == "" and block.skip_reason == "calm_partial"


def test_trigger_with_too_little_history_is_neither_calm_nor_unreadable() -> None:
    rows = [r for r in fx.busy_body_rows() if r[0] != "node:substrate.cabinet"]
    rows += [("node:substrate.cabinet", NOW - timedelta(minutes=5 * k), 0.0) for k in range(1, 300)]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    cab = _by_id(block.readings)["node:substrate.cabinet"]
    assert cab.state == "insufficient_history" and not cab.unusual
    assert "cabinet" not in block.text


def test_event_signal_with_no_recent_event_is_not_called_unreadable() -> None:
    rows = [r for r in fx.busy_body_rows()
            if not (r[0] == "node:prediction.chat_turn" and r[1] > NOW - timedelta(hours=1))]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    assert _by_id(block.readings)["node:prediction.chat_turn"].state == "stale"
    assert "No recent events: prediction.chat_turn." in block.text
    assert "prediction.chat_turn (stale)" not in block.text


def test_per_tick_signal_gone_stale_is_unreadable(monkeypatch) -> None:
    fx.install_probe_glossary(monkeypatch)  # continuous body probe (biometrics retired, #3575)
    rows = [r for r in fx.busy_body_rows()
            if not (r[0] == fx.CONTINUOUS_BODY and r[1] > NOW - timedelta(hours=1))]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    assert "Can't read right now: probe (stale)." in block.text


# --- what it tends to lead to (spec section E) --------------------------------------------------

from datetime import datetime, timezone  # noqa: E402

from orion.schemas.self_signal_outcome import SelfSignalOutcomeAssociationV1  # noqa: E402

_CLAUSE = ("when this is high, my next hour had a failed turn 3.1x as often at equal activity (31% of 42 high hours vs "
           "10% of 120 normal) [assoc:ssa-0123456789]")


def _assoc(signal: str, clause: str = _CLAUSE) -> SelfSignalOutcomeAssociationV1:
    return SelfSignalOutcomeAssociationV1(
        association_id="ssa-0123456789", computed_at=datetime(2026, 10, 14, 3, tzinfo=timezone.utc),
        signal_id=signal, outcome="turn_failed", n_high=42, events_high=13, n_normal=120, events_normal=12,
        rate_high=13 / 42, rate_normal=0.1, ratio=3.0952, ci_low=1.5, ci_high=6.3, min_hours=24,
        verdict="tends_more", clause=clause,
    )


def test_no_association_is_byte_identical_to_before() -> None:
    cache = _cache(fx.busy_body_rows())
    before = sr.project_self_readings(cache, now=NOW)
    assert sr.project_self_readings(cache, now=NOW, associations=None).text == before.text
    assert sr.project_self_readings(cache, now=NOW, associations={}).text == before.text
    assert before.text and "when this is high" not in before.text


def test_an_unusual_reading_gets_its_cited_clause() -> None:
    exe = EVENT_BODY
    readings = sr.build_self_readings(_cache(fx.busy_body_rows()), now=NOW, associations={exe: _assoc(exe)})
    # Two readings shown leave room for the clause under the 600-char cap (three do not: see below).
    block = sr.render_self_readings(readings, now=NOW, max_shown=2)
    line = next(ln for ln in block.text.splitlines() if "probe_event signal" in ln)
    assert line.endswith("[pe:probe_event@2026-10-14T03:29:30Z]; " + _CLAUSE)
    r = _by_id(block.readings)[exe]
    assert r.tends_to == _CLAUSE and r.outcome_association_id == "ssa-0123456789"


def test_a_clause_never_attaches_to_a_calm_or_unread_signal() -> None:
    block = sr.project_self_readings(
        _cache(fx.calm_rows()), now=NOW,
        associations={n: _assoc(n) for n in sr.prompt_reaching_nodes()},
    )
    assert block.text == ""  # calm body: nothing rendered, clause or not


def test_the_clause_is_dropped_before_a_reading_would_be(monkeypatch) -> None:
    fx.install_probe_glossary(monkeypatch)  # continuous body probe (biometrics retired, #3575)
    nodes = [EVENT_BODY, fx.CONTINUOUS_BODY, "node:substrate.cabinet"]
    readings = sr.build_self_readings(_cache(fx.busy_body_rows()), now=NOW,
                                      associations={n: _assoc(n) for n in nodes})
    plain = sr.render_self_readings(sr.build_self_readings(_cache(fx.busy_body_rows()), now=NOW), now=NOW)
    # The probes' short labels leave room under the real 600-char cap that execution's long label
    # did not (retired 2026-11-24, #3576), so the cap is set just above the clause-free block: three
    # readings fit, no clause does.
    cap = len(plain.text) + 20
    assert cap <= 600
    block = sr.render_self_readings(readings, now=NOW, max_chars=cap)
    assert len(block.text) <= cap
    assert block.shown == plain.shown  # every reading still shown
    assert block.text == plain.text  # three readings fill the cap: every clause gave way


def test_stale_trigger_is_unreadable_not_no_recent_events() -> None:
    """Strain news writes 0.0 every tick with a known regulation reading. Its last write going
    stale means regulation was unreadable, not "no events": it must not read as calm."""
    cut = NOW - timedelta(hours=2)
    rows = [r for r in fx.busy_body_rows() if not (r[0] == "node:substrate.strain" and r[1] > cut)]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    strain = next(r for r in block.readings if r.source_id == "node:substrate.strain")
    assert strain.state == "stale"
    assert "strain (stale)" in block.text
    assert "No recent events: strain" not in block.text
    calm = [r for r in fx.calm_rows() if not (r[0] == "node:substrate.strain" and r[1] > cut)]
    assert sr.project_self_readings(_cache(calm), now=NOW).skip_reason == "calm_partial"


def test_a_surprising_forecast_renders_in_plain_words_with_its_row_ref() -> None:
    """node:prediction.room (value_kind surprise_excess, 2026-11-11) is ranked like a level against
    its own week and, when high, gets a line Orion can read."""
    rows = fx.calm_rows() + [("node:prediction.room", NOW - timedelta(seconds=40), 1.0)]
    block = sr.project_self_readings(_cache(rows), now=NOW)
    by = _by_id(block.readings)
    room = by["node:prediction.room"]
    assert room.value_kind == "surprise_excess" and room.unusual and room.state == "live"
    assert "node:prediction.room" in block.shown
    assert "office's temperature is surprising my own forecast" in block.text
    assert f"[{room.ref}]" in block.text and room.ref.startswith("pe:prediction.room@")
    # Its calm sibling stays silent.
    assert not by["node:prediction.body"].unusual
