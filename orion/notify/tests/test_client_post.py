"""NotifyClient.post and never_reached: what a caller needs to know before it may try an email again (Prime's gate)."""

from __future__ import annotations

import socket

import pytest
import requests

from orion.notify.client import NotifyClient
from orion.schemas.notify import NotificationRequest

REQ = NotificationRequest(source_service="orion-hub", event_kind="orion.chat.message", severity="info", title="t", body_text="b")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("url", [f"http://127.0.0.1:{free_port()}", "http://no-such-host.invalid:7140"])
def test_no_connection_means_nothing_was_received_and_send_still_does_not_raise(url):
    client = NotifyClient(base_url=url)
    with pytest.raises(requests.exceptions.ConnectionError) as got:
        client.post(REQ)
    assert NotifyClient.never_reached(got.value) is True
    assert client.send(REQ).ok is False


def test_a_connection_that_broke_after_the_request_may_have_carried_it():
    import threading

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()

        def hang_up():
            conn, _ = s.accept()
            conn.recv(65536)
            conn.close()
        t = threading.Thread(target=hang_up, daemon=True)
        t.start()
        with pytest.raises(requests.exceptions.ConnectionError) as got:
            NotifyClient(base_url=f"http://127.0.0.1:{s.getsockname()[1]}").post(REQ)
        t.join()
    assert NotifyClient.never_reached(got.value) is False


@pytest.mark.parametrize("exc,never", [(requests.exceptions.ConnectTimeout("x"), True), (requests.exceptions.ReadTimeout("x"), False),
                                       (requests.exceptions.HTTPError("500"), False), (ValueError("x"), False)])
def test_the_rest(exc, never):
    assert NotifyClient.never_reached(exc) is never
