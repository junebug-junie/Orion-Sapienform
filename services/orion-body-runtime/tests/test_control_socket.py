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
