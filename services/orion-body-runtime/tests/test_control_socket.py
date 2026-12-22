"""Control socket: bad local input must never take the body loop down."""

from __future__ import annotations

import json
import socket

import pytest

from app.runtime import Runtime
from app.store import BodyStore
from sim import Clock, FakePublisher, SimTransport, build_sim


@pytest.fixture(scope="module")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim"))


@pytest.fixture
def rt_sock(sim_exe, tmp_path):
    clock = Clock()
    tr = SimTransport(sim_exe, clock)
    rt = Runtime(transport=tr, store=BodyStore(":memory:"), publisher=FakePublisher(), port="/dev/ttyUSB0",
                 wall=clock.wall, mono=clock.mono, node="t")
    path = str(tmp_path / "c.sock")
    rt.open_control_socket(path)
    yield clock, tr, rt, path
    tr.kill()


def _ask(rt, path, raw: bytes, clock) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(path)
    s.sendall(raw)
    s.settimeout(0.05)
    buf = b""
    for _ in range(200):
        clock.advance(0.05)
        rt.step(read_timeout=0)
        try:
            buf += s.recv(4096)
        except (socket.timeout, BlockingIOError):
            pass
        if b"\n" in buf:
            break
    s.close()
    return json.loads(buf)


@pytest.mark.parametrize("raw", [b"[1]\n", b'"x"\n', b"not json\n",
                                 b'{"op":"nudge","left":1e999,"right":0,"ttl_ms":200,"i_am_present":true}\n',
                                 b'{"op":"nudge","left":"a","right":0,"ttl_ms":200,"i_am_present":true}\n',
                                 b'{"op":"nope"}\n'])
def test_bad_requests_rejected_loop_survives(rt_sock, raw):
    clock, tr, rt, path = rt_sock
    res = _ask(rt, path, raw, clock)
    assert res["status"] == "rejected"
    rt.step(read_timeout=0)  # still alive


def test_string_false_is_not_presence(rt_sock):
    clock, tr, rt, path = rt_sock
    for _ in range(6):
        clock.advance(0.05)
        rt.step(read_timeout=0)
    res = _ask(rt, path, b'{"op":"nudge","left":10,"right":10,"ttl_ms":200,"i_am_present":"false"}\n', clock)
    assert res["status"] == "rejected" and res["reason"] == "gate:operator_not_present"
    assert not [l for l in tr.raw_written if l.startswith("m ")]


def test_idle_client_is_dropped(rt_sock):
    clock, tr, rt, path = rt_sock
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(path)
    rt.step(read_timeout=0)
    assert len(rt._clients) == 1
    clock.advance(6.0)
    rt.step(read_timeout=0)
    assert not rt._clients
    s.close()


def test_status_op(rt_sock):
    clock, tr, rt, path = rt_sock
    res = _ask(rt, path, b'{"op":"status"}\n', clock)
    assert res["status"] == "ok" and res["state"]["kind"] == "physical_body.state.v1"


# ------------------------------------------------------------------ Phase 6 session ops
def _boot(clock, rt):
    for _ in range(6):
        clock.advance(0.05)
        rt.step(read_timeout=0)
    assert rt.tracker.link_ready


def test_arm_label_end_over_the_socket(rt_sock):
    clock, tr, rt, path = rt_sock
    _boot(clock, rt)
    assert _ask(rt, path, b'{"op":"label","label":"moved","who":"juniper"}\n', clock)["reason"] == "no_session"
    assert _ask(rt, path, b'{"op":"end"}\n', clock)["reason"] == "no_session"
    res = _ask(rt, path, b'{"op":"arm","who":"juniper","i_am_present":true,"minutes":15,"moves":10}\n', clock)
    assert res["status"] == "ok" and res["lease_id"].startswith("session:juniper:")
    assert res["session"]["status"] == "pending_rc_proof" and res["rc_proof_window_s"] == 60.0
    st = _ask(rt, path, b'{"op":"status"}\n', clock)
    assert st["state"]["orion_session"]["lease_id"] == res["lease_id"] and st["orion_command_enabled"] is True
    assert _ask(rt, path, b'{"op":"label","label":"fast"}\n', clock)["reason"] == "bad_label"
    lab = _ask(rt, path, b'{"op":"label","label":"wheels_up","who":"juniper"}\n', clock)
    assert lab["status"] == "ok" and lab["label_by"] == "juniper"
    assert _ask(rt, path, b'{"op":"status"}\n', clock)["session_label"] == "wheels_up"
    end = _ask(rt, path, b'{"op":"end","who":"juniper"}\n', clock)
    assert end["status"] == "ok" and end["ended_reason"] == "ended_by_operator"
    assert end["session"]["status"] == "ended" and rt.lease.ended_reason == "ended_by_operator"
    assert _ask(rt, path, b'{"op":"status"}\n', clock)["session_label"] is None


@pytest.mark.parametrize("raw,reason", [
    (b'{"op":"arm","who":"j","minutes":15,"moves":10}\n', "operator_not_present"),
    (b'{"op":"arm","who":"j","i_am_present":"true","minutes":15,"moves":10}\n', "operator_not_present"),
    (b'{"op":"arm","who":"j","i_am_present":true,"minutes":"15","moves":10}\n', "bad_request"),
    (b'{"op":"arm","who":"j","i_am_present":true,"minutes":15,"moves":true}\n', "bad_request"),
    (b'{"op":"arm","who":"j","i_am_present":true,"minutes":1e999,"moves":10}\n', "bad_request"),
    (b'{"op":"arm","who":"j","i_am_present":true,"minutes":31,"moves":10}\n', "minutes_out_of_range"),
])
def test_bad_arm_requests_are_refused_and_arm_nothing(rt_sock, raw, reason):
    clock, tr, rt, path = rt_sock
    _boot(clock, rt)
    res = _ask(rt, path, raw, clock)
    assert res == {"status": "rejected", "reason": reason} and rt.lease is None
    rt.step(read_timeout=0)  # still alive
