"""How a failed send is named, held against the one reader that decides by it: Prime's gate sends an email again only when the name says
the mail server cannot have taken it (orion/prime/gate.py ``safe_to_retry``). A changed wording here would turn every retry into
"not known", and that email would never go out."""
from __future__ import annotations

import smtplib
import socket
import sys
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.email_delivery import maybe_send_email
from orion.prime.gate import status_after
from orion.schemas.notify import NotificationRequest


@pytest.mark.parametrize("error, next_status", [
    (ConnectionRefusedError(111, "Connection refused"), "pending"),
    (socket.gaierror(-2, "Name or service not known"), "pending"),
    (OSError(113, "No route to host"), "pending"),
    (smtplib.SMTPConnectError(421, b"busy"), "pending"),
    (smtplib.SMTPAuthenticationError(535, b"no"), "pending"),
    (smtplib.SMTPRecipientsRefused({"a@example.com": (550, b"no")}), "pending"),
    (smtplib.SMTPDataError(554, b"refused"), "pending"),
    # The message may have been taken: never sent again.
    (smtplib.SMTPServerDisconnected("Connection unexpectedly closed"), "unknown"),
    (TimeoutError("timed out"), "unknown"),
])
def test_a_failed_sends_name_tells_the_gate_whether_it_may_try_again(error, next_status):
    class _Transport:
        def send(self, payload):
            raise error

    payload = NotificationRequest(source_service="orion-hub", event_kind="prime_gate", severity="info", title="t", body_text="b",
                                  channels_requested=["email"])
    outcome = maybe_send_email(_Transport(), payload)
    assert outcome.status == "failed"
    assert status_after(outcome.status, outcome.reason) == next_status
