"""A subscription whose socket stays open while the bus is gone. Real redis client, a tiny Redis-shaped server."""
from __future__ import annotations

import socketserver
import threading
import time

import pytest

from app import bus as bus_mod


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        while True:
            head = self.rfile.readline()
            if not head:
                return
            args = []
            for _ in range(int(head[1:])):
                self.rfile.readline()
                args.append(self.rfile.readline().rstrip(b"\r\n"))
            if self.server.silent.is_set():
                continue  # the socket stays open and nothing comes back
            word = args[0].upper()
            if word == b"SUBSCRIBE":
                self.server.subscribed += 1
                self.wfile.write(b"*3\r\n$9\r\nsubscribe\r\n$%d\r\n%s\r\n:1\r\n" % (len(args[1]), args[1]))
            elif word == b"PING":
                self.server.pings += 1
                self.wfile.write(b"*2\r\n$4\r\npong\r\n$0\r\n\r\n")
            else:
                self.wfile.write(b"+OK\r\n")


@pytest.fixture()
def server():
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads, srv.silent, srv.subscribed, srv.pings = True, threading.Event(), 0, 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _until(cond, limit_s=6.0):
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_a_bus_that_goes_silent_on_an_open_socket_is_noticed_and_a_quiet_one_is_kept(server, monkeypatch):
    monkeypatch.setattr(bus_mod, "LISTEN_PING_EVERY_S", 0.2)
    monkeypatch.setattr(bus_mod, "LISTEN_SILENT_MAX_S", 1.5)
    stop, said = threading.Event(), []
    li = bus_mod.RequestListener(f"redis://127.0.0.1:{server.server_address[1]}/0", lambda raw: None, log=said.append)
    th = li.start(stop)
    try:
        assert _until(lambda: li.connected)
        # No request for longer than the limit: the answers to the pings keep it.
        assert not _until(lambda: not li.connected, limit_s=2.5) and server.pings >= 2
        server.silent.set()
        assert _until(lambda: not li.connected), "STOP could not arrive, and nothing said so"
        assert any("no answer from the bus" in s for s in said)
        server.silent.clear()
        assert _until(lambda: li.connected and server.subscribed == 2, limit_s=9.0), "it comes back by itself"
    finally:
        stop.set()
        th.join(3)
