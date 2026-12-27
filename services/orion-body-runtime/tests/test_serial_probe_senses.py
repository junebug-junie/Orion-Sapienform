"""The bench tool that shows the car's own sensors (firmware/orion-body-uno/host_serial_probe.py senses), fed the
line the REAL firmware core prints."""

from __future__ import annotations

import importlib.util

import pytest

from sim import REPO, Clock, SimTransport, build_sim

_spec = importlib.util.spec_from_file_location("host_serial_probe", REPO / "firmware/orion-body-uno/host_serial_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


@pytest.fixture(scope="module")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_probe"))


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
