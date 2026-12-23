"""Start one durable run through Cortex (``orion:cortex:request`` -> ``dispatch_durable_run``).

The letter chore's order goes this way instead of straight to orion-durable-runs. The answer is one of three words,
so the caller never reads a transport failure as a refusal:

``accepted``      Cortex holds a receipt: the run is registered.
``disabled``      Cortex runs with durable admission off. Nothing was registered.
``unconfirmed``   anything else (no bus, no answer, no receipt). It may have been registered: ask the registry
                  (``GET /runs/<id>``) before sending the order again.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional
from uuid import NAMESPACE_URL, uuid5

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

logger = logging.getLogger("orion-hub.cortex_kickoff")

# Cortex itself waits 10 s for the receipt (CORTEX_DURABLE_RECEIPT_TIMEOUT_SEC).
KICKOFF_TIMEOUT_SEC = 20.0
ADMISSION_DISABLED = "durable admission is disabled at Cortex"


class CortexKickoff:
    def __init__(self, *, bus_provider: Callable[[], Any], source: ServiceRef, request_channel: str,
                 result_prefix: str, session_id: str, timeout_sec: float = KICKOFF_TIMEOUT_SEC) -> None:
        self._bus_provider = bus_provider
        self._source = source
        self._channel = request_channel
        self._prefix = result_prefix
        self._session_id = session_id
        self._timeout_sec = timeout_sec

    async def __call__(self, request: Any, *, label: str) -> tuple[str, Optional[str]]:
        """``request`` is a DurableRunRequestV1. (answer, what Cortex said when it is not ``accepted``).

        What it said is whole: the caller takes private names out before it cuts, because a cut name is not found."""
        bus = self._bus_provider()
        if bus is None or not getattr(bus, "enabled", False):
            return "unconfirmed", "the bus is down"
        reply_channel = f"{self._prefix}:{request.correlation_id}"
        envelope = BaseEnvelope(
            kind="cortex.orch.request", source=self._source,
            correlation_id=uuid5(NAMESPACE_URL, f"durable_kickoff:{request.run_id}"), reply_to=reply_channel,
            payload={"mode": "brain", "context": {
                "messages": [{"role": "user", "content": label}], "user_message": label, "session_id": self._session_id,
                "metadata": {"durable_run": request.model_dump(mode="json", exclude_none=True)}}})
        try:
            raw = await bus.rpc_request(self._channel, envelope, reply_channel=reply_channel, timeout_sec=self._timeout_sec)
            decoded = bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
            result = decoded.envelope.payload if decoded.ok else None
        except Exception as exc:  # noqa: BLE001 -- a timeout or a dead bus: the caller asks again later
            return "unconfirmed", f"{type(exc).__name__}: {exc}"
        result = result if isinstance(result, dict) else {}
        if result.get("status") == "accepted":
            return "accepted", None
        error = result.get("error") if isinstance(result.get("error"), dict) else {}
        said = str(error.get("message") or result.get("status") or "no readable answer")
        return ("disabled" if ADMISSION_DISABLED in said else "unconfirmed"), said


__all__ = ["ADMISSION_DISABLED", "CortexKickoff", "KICKOFF_TIMEOUT_SEC"]
