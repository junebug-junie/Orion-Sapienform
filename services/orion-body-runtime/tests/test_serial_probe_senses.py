"""The bench tool that shows the car's own sensors (firmware/orion-body-uno/host_serial_probe.py senses), fed the
line the REAL firmware core prints."""

from __future__ import annotations

import importlib.util
import os
import threading
import time

import pytest

from sim import REPO, Clock, SimTransport, build_sim

_spec = importlib.util.spec_from_file_location("host_serial_probe", REPO / "firmware/orion-body-uno/host_serial_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


@pytest.fixture(scope="module")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_probe"))


def test_the_firmware_tells_far_from_a_sensor_that_is_not_there(sim_exe):
    tr = SimTransport(sim_exe, Clock())
    try:
        tr.open()
        tr.read_lines(0)
        said = []
        # An echo after 580 us is 10 cm; never rose: no sensor; never fell: far. Then a line that stays high.
        for ask in ("#echo 1 1 580", "#echo 0 0 0", "#echo 1 0 0", "#high 60", "#high 300", "#high 301"):
            tr._send_raw(ask)
            said += [x for x in tr.read_lines(0) if x.startswith("echo ")]
    finally:
        tr.kill()
    assert said == ["echo 10", "echo -2", "echo -1", "echo -1", "echo -1", "echo -2"]


def test_the_bench_tool_measures_the_firmware_loop(sim_exe):
    clock = Clock()
    tr = SimTransport(sim_exe, clock)
    try:
        tr.open()
        tr._send_raw("#sense 42 1 2 3 0 0 0 0 0 0 0 700")
        lines = []
        for step in (0.07, 0.07, 0.09, 0.07):
            clock.advance(step)
            lines += tr.read_lines(0)
    finally:
        tr.kill()
    assert probe.loop_ms(lines) == "loop_ms      min=70 mid=70 max=90 of 3"
    assert probe.loop_ms(lines[:2]).endswith("no number")


def _sense_line(up: int) -> bytes:
    body = f"s dist=42 line=1,2,3 acc=nf gyr=nf volt=700 up={up}"
    x = 0
    for byte in body.encode():
        x ^= byte
    return f"{body} x={x:02x}\n".encode()


def test_a_line_cut_by_the_end_of_a_read_comes_out_whole_in_the_next():
    cut = _sense_line(170)
    r, w = os.pipe()
    try:
        tail = bytearray()
        os.write(w, _sense_line(100) + cut[:20])
        lines = probe.read_seconds(r, 0.1, tail)
        assert len(lines) == 1 and bytes(tail) == cut[:20]
        os.write(w, cut[20:] + _sense_line(240))
        lines += probe.read_seconds(r, 0.1, tail)
        assert not tail
    finally:
        os.close(r)
        os.close(w)
    assert [x + "\n" for x in lines] == [_sense_line(up).decode() for up in (100, 170, 240)]
    assert probe.loop_ms(lines) == "loop_ms      min=70 mid=70 max=70 of 2"


def test_the_senses_command_loses_no_line_between_its_reads(monkeypatch, capsys):
    """The reads are cut at 0.1 s here. The writer stops in the middle of a line for longer than that."""
    real = probe.read_seconds
    monkeypatch.setattr(probe, "read_seconds", lambda fd, seconds, *tail: real(fd, 0.1, *tail))
    r, w = os.pipe()

    def write():
        for up in range(100, 100 + 70 * 5, 70):
            line = _sense_line(up)
            os.write(w, line[:20])
            time.sleep(0.15)
            os.write(w, line[20:])

    writer = threading.Thread(target=write)
    writer.start()
    try:
        assert probe.cmd_senses(r, "bench", 1.5) == 0
    finally:
        writer.join()
        os.close(r)
        os.close(w)
    assert "# loop_ms      min=70 mid=70 max=70 of 4" in capsys.readouterr().out


def test_the_bench_tool_drops_a_damaged_line():
    body = "s dist=42 line=1,2,3 acc=nf gyr=nf volt=700 up=9"
    x = 0
    for byte in body.encode():
        x ^= byte
    line = f"{body} x={x:02x}"
    assert probe.sense_values(line)["dist_cm"] == 42
    assert probe.sense_values(line.replace("dist=42", "dist=4")) is None


def test_the_bench_tool_reads_the_firmware_line_and_sums_it_up(sim_exe):
    tr = SimTransport(sim_exe, Clock())
    try:
        tr.open()
        lines = []
        for sense in ("42 610 598 -1 1 12 -30 1004 1 -2 35 700", "40 600 598 -1 1 12 -30 990 1 -2 30 701",
                      "-1 600 598 -1 0 0 0 0 0 0 0 702"):
            tr._send_raw(f"#sense {sense}")
            lines += tr.read_lines(0)
    finally:
        tr.kill()
    rows = [v for v in map(probe.sense_values, lines) if v]
    assert len(rows) == 3, "telemetry and boot lines are not readings"
    assert rows[0]["dist_cm"] == 42 and rows[2]["dist_cm"] == "far" and rows[2]["acc_x"] is None
    told = {line.split()[0]: line for line in probe.sense_summary(rows)}
    assert "min=40 mid=42 max=42 not_read=0 far=1 of 3" in told["dist_cm"]
    assert "no number not_read=3" in told["line_right"] and "min=990" in told["acc_z"]
