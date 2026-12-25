"""trace.py and learn.py: what a sample is, and the per-speed table. Expected values are worked out by hand."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from orion.embodiment.roam import learn, trace

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_samples_take_duration_from_the_next_row_and_drop_the_last():
    rows = [[0, 100, 120, 80, 10, 0], [250, 100, 100, 60, 20, 1], [500, 0, 0, 50, 0, 3]]
    got = trace.samples(rows)
    assert len(got) == 2  # the last row has no duration
    a, b = got
    assert (a.t_ms, a.left, a.right, a.free_ahead, a.shift_px, a.phase, a.dt_s) == (0, 100, 120, 0.8, 1.0, 0, 0.25)
    assert a.speed == 110.0 and a.driven and a.shift_per_s == 4.0  # 1.0 px in 0.25 s
    assert (b.shift_px, b.dt_s, b.shift_per_s) == (2.0, 0.25, 8.0)


def test_a_hole_in_the_trace_is_not_one_long_sample():
    rows = [[0, 100, 100, 80, 10, 0], [5000, 100, 100, 80, 10, 0], [5250, 100, 100, 80, 10, 0]]
    assert [s.t_ms for s in trace.samples(rows)] == [5000]


def test_stuck_within_two_seconds_comes_from_events_and_from_the_escaping_phase():
    rows = [[t, 100, 100, 80, 0, 0] for t in range(0, 5001, 250)]
    got = trace.samples(rows, [[2600, "stuck", ""]])
    # A stuck at 2600 is in (t, t + 2000] for t = 750 .. 2500.
    assert [s.t_ms for s in got if s.stuck_within_2s] == list(range(750, 2501, 250))
    # No event, but the phase turns to escaping (2) at 1000 ms: samples 0..750 are flagged.
    rows2 = [[0, 100, 100, 80, 0, 0], [250, 100, 100, 80, 0, 0], [500, 100, 100, 80, 0, 0],
             [750, 100, 100, 80, 0, 0], [1000, -100, -100, 80, 0, 2], [1250, -100, -100, 80, 0, 2]]
    assert [s.t_ms for s in trace.samples(rows2) if s.stuck_within_2s] == [0, 250, 500, 750]


def test_minus_one_is_not_known_and_never_zero():
    """The Pi writes -1 for "no fresh frame" and for "shift not measured"."""
    a, b = trace.samples([[0, 100, 100, -1, 10, 0], [250, 100, 100, 80, -1, 0], [500, 0, 0, 0, 0, 3]])
    assert a.free_ahead is None and a.shift_px == 1.0
    assert b.free_ahead == 0.8 and b.shift_px is None and b.shift_per_s is None


def test_the_speed_table_leaves_unmeasured_shift_out_of_the_sum_and_the_seconds():
    # 10 samples of 0.25 s at speed 150. Every fifth is measured: 3.0 px in 0.25 s. The rest are -1.
    rows = [[i * 250, 150, 150, 80, -1 if i % 5 else 30, 0] for i in range(11)]
    (b,) = learn.fit([{"trace": rows, "events": []}])["bins"]
    assert (b["samples"], b["seconds"], b["shift_per_s"]) == (10, 0.5, 12.0)
    (none,) = learn.fit([{"trace": [[0, 150, 150, 80, -1, 0], [250, 150, 150, 80, -1, 0]], "events": []}])["bins"]
    assert none["shift_per_s"] is None and none["samples"] == 1


def test_bad_rows_are_skipped_not_guessed():
    assert trace.samples([[0, 1, 1], "x", None, [0, 100, 100, 80, 10, 0], [250, 100, 100, 80, 10, 0]])[0].t_ms == 0
    assert trace.samples(None) == [] and trace.samples([]) == []


def test_speed_bins():
    assert learn.speed_bin(0) == (0, 0)
    assert learn.speed_bin(1) == (1, 32) and learn.speed_bin(32) == (1, 32)
    assert learn.speed_bin(33) == (33, 64) and learn.speed_bin(110) == (97, 128)
    assert learn.speed_bin(255) == (225, 255)


def _segment(speed, shift_x10, n, events=()):
    return {"segment_id": f"s{speed}", "roam_id": "r1",
            "trace": [[i * 250, speed, speed, 80, shift_x10, 0] for i in range(n + 1)], "events": list(events)}


def test_fit_gives_time_weighted_shift_and_stuck_share_per_bin():
    # 8 samples of 0.25 s at speed 60, 0.1 px each: 2 s, 0.8 px -> 0.4 px/s. No stuck.
    # 8 samples at speed 150, 1.5 px each: 2 s, 12 px -> 6 px/s. A stuck at 2100 ms flags samples 250..1750: 7 of 8.
    model = learn.fit([_segment(60, 1, 8), _segment(150, 15, 8, events=[[2100, "stuck", ""]])])
    assert model["segments"] == 2 and model["samples"] == 16
    slow, fast = model["bins"]
    assert (slow["speed_lo"], slow["speed_hi"], slow["samples"], slow["seconds"]) == (33, 64, 8, 2.0)
    assert slow["shift_per_s"] == 0.4 and slow["stuck_share"] == 0.0
    assert (fast["speed_lo"], fast["speed_hi"]) == (129, 160)
    assert fast["shift_per_s"] == 6.0 and fast["stuck_share"] == 0.875
    table = learn.format_table(model)
    assert "2 segments, 16 samples" in table and "33-64" in table and "87.5%" in table


def test_motors_off_samples_are_the_noise_floor_bin():
    model = learn.fit([_segment(0, 2, 4)])
    assert model["bins"][0]["speed_hi"] == 0 and "stopped" in learn.format_table(model)


def test_fit_of_nothing_is_none():
    assert learn.fit([]) is None
    assert learn.fit([{"segment_id": "s", "trace": [], "events": []}]) is None


class FakeConn:
    """Answers the statements learn_once runs. Records every write."""

    def __init__(self, rows, present=True):
        self.rows, self.present, self.writes = rows, present, []

    def execute(self, stmt, params=None):
        conn = self

        class Result:
            def scalar(self):
                return conn.present

            def mappings(self):
                return self

            def all(self):
                return conn.rows

        if str(stmt).startswith("INSERT"):
            self.writes.append(params)
        return Result()


def test_learn_once_with_no_rows_says_so_and_writes_nothing():
    conn = FakeConn([])
    assert learn.learn_once(conn) == (None, None, "no segments yet") and conn.writes == []
    conn = FakeConn([], present=False)
    model, model_id, out = learn.learn_once(conn)
    assert model is None and out.startswith("no segments yet") and conn.writes == []


def test_learn_once_stores_one_row_that_holds_the_printed_table():
    conn = FakeConn([_segment(150, 15, 8)])
    model, model_id, out = learn.learn_once(conn, now=T0, fitted_by="orion-body-roam")
    assert len(conn.writes) == 1
    w = conn.writes[0]
    assert w["model_id"] == model_id and w["segments"] == 1 and w["samples"] == 8 and w["fitted_by"] == "orion-body-roam"
    assert json.loads(w["bins"]) == model["bins"] and f"stored as {model_id}" in out
    conn2 = FakeConn([_segment(150, 15, 8)])
    _, none_id, out2 = learn.learn_once(conn2, store=False)
    assert none_id is None and conn2.writes == [] and "not stored" in out2


def test_cli_without_a_database_url_exits_2(monkeypatch, capsys):
    for k in learn.DSN_ENVS:
        monkeypatch.delenv(k, raising=False)
    assert learn.main([]) == 2
    assert "no database URL" in capsys.readouterr().err
