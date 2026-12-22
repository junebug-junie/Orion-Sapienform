"""A chat reply and a car act stamp different loops on one broadcast row.

The chat path stays the 90 second contest. The car path stamps the hold on
the newest row only, inside the stored ceiling, and does not write acted
while the posterior flag is off.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.grammar import act_ledger
from orion.grammar.act_ledger import bind_act_to_workspace
from orion.grammar.body_act_build import build_traverse_act
from orion.substrate.attention.scoring import open_loop_id

NOW = datetime(2026, 12, 12, 4, 0, tzinfo=timezone.utc)
LEASE = "lease-arm-1"
HOLD = open_loop_id(f"world:body {LEASE}")
CHAT = "open-loop-chat"


class _Result:
    def __init__(self, row):
        self._row = row

    def mappings(self):
        return self

    def first(self):
        return self._row


class _Conn:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def execute(self, sql, params):
        self.calls.append((str(sql), dict(params)))
        return _Result(self.row)


def _row(*, age_sec: float, hold: str | None, dwell: int = 3, node: str = "world:chat"):
    return {
        "log_id": "broadcast-1",
        "generated_at": NOW - timedelta(seconds=age_sec),
        "selected_action_type": "reply",
        "selected_open_loop_id": CHAT,
        "attended_node_ids": [node],
        "dwell_ticks": dwell,
        "held_open_loop_id": hold,
        "held_node_ids": ["world:body", LEASE] if hold else [],
        "held_since": (NOW - timedelta(hours=5)).isoformat(),
    }


def setup_function() -> None:
    act_ledger.configure_act_workspace_binding(True)
    act_ledger.configure_world_body_stamp_max_age(360)
    act_ledger.configure_body_traverse_posterior(False)


def test_chat_and_the_car_stamp_different_loops_on_one_row() -> None:
    row = _row(age_sec=10, hold=HOLD)
    chat = bind_act_to_workspace(_Conn(row), actor="hub.chat_reply", opened_at=NOW)
    body = bind_act_to_workspace(_Conn(row), actor="orion-body-runtime", opened_at=NOW)
    assert chat == CHAT
    assert body == HOLD
    assert chat != body


def test_body_stamp_ignores_dwell_selected_winner_and_held_since() -> None:
    row = _row(age_sec=10, hold=HOLD, dwell=0)
    assert bind_act_to_workspace(_Conn(row), actor="hub.chat_reply", opened_at=NOW) is None
    assert bind_act_to_workspace(_Conn(row), actor="orion-body-runtime", opened_at=NOW) == HOLD
    # generated_at is inside 360s. held_since is five hours old and is not the clock.
    slow = _row(age_sec=200, hold=HOLD)
    assert bind_act_to_workspace(_Conn(slow), actor="hub.chat_reply", opened_at=NOW) is None
    assert bind_act_to_workspace(_Conn(slow), actor="orion-body-runtime", opened_at=NOW) == HOLD


def test_empty_newest_row_does_not_fall_through(caplog) -> None:
    conn = _Conn(_row(age_sec=10, hold=None))
    with caplog.at_level("INFO", logger="orion.grammar.act_ledger"):
        assert bind_act_to_workspace(conn, actor="orion-body-runtime", opened_at=NOW) is None
    assert any("world_body_bind_miss" in rec.message for rec in caplog.records)
    assert len(conn.calls) == 1
    _sql, params = conn.calls[0]
    assert params["since"] == NOW - timedelta(seconds=360)
    chat = _Conn(_row(age_sec=10, hold=HOLD))
    bind_act_to_workspace(chat, actor="hub.chat_reply", opened_at=NOW)
    assert chat.calls[0][1]["since"] == NOW - timedelta(seconds=90)


def test_a_move_does_not_stamp_a_different_sessions_hold() -> None:
    row = _row(age_sec=10, hold=HOLD)
    assert bind_act_to_workspace(
        _Conn(row), actor="orion-body-runtime", opened_at=NOW, lease_id="lease-other",
    ) is None
    assert bind_act_to_workspace(
        _Conn(row), actor="orion-body-runtime", opened_at=NOW, lease_id=LEASE,
    ) == HOLD


def test_body_stamp_reads_held_nodes_when_the_driver_returns_json_text() -> None:
    row = _row(age_sec=10, hold=HOLD)
    row["held_node_ids"] = '["world:body", "%s"]' % LEASE
    assert bind_act_to_workspace(_Conn(row), actor="orion-body-runtime", opened_at=NOW) == HOLD
    broken = _row(age_sec=10, hold=HOLD)
    broken["held_node_ids"] = "not-json"
    assert bind_act_to_workspace(_Conn(broken), actor="orion-body-runtime", opened_at=NOW) is None


def test_selected_world_body_does_not_stamp_without_a_hold() -> None:
    row = _row(age_sec=10, hold=None, node="world:body")
    row["selected_open_loop_id"] = "open-loop-pretend-body"
    assert bind_act_to_workspace(_Conn(row), actor="orion-body-runtime", opened_at=NOW) is None


def test_traverse_close_does_not_write_acted_while_posterior_is_off() -> None:
    act = build_traverse_act("move-1")
    assert act_ledger.act_may_answer_loop(act, "completed") is False
    witnessed = build_traverse_act("move-1", signal_id="motion_witnessed")
    assert act_ledger.act_may_answer_loop(witnessed, "completed") is False
