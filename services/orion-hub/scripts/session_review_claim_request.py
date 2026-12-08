"""Bus consumer for ``orion:session_threads:review_claim:request``.

cortex-orch's ``pr_review_claim`` workflow publishes one ``PrReviewClaimRequestV1`` here.
Hub answers by calling ``SessionRoundupLoop.claim_pr_review`` when that method exists on the
live round-up loop. Invalid payloads are logged and dropped.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from orion.schemas.pr_review_claim_request import (
    PR_REVIEW_CLAIM_REQUEST_CHANNEL,
    PrReviewClaimRequestV1,
)

logger = logging.getLogger("orion-hub.session_review_claim_request")

RESUBSCRIBE_DELAY_SEC = 5.0


async def handle_review_claim_request(bus: Any, roundup_loop: Any, msg: dict[str, Any]) -> str | None:
    """Returns the claim outcome label, or ``invalid`` for a bad payload."""
    try:
        decoded = bus.codec.decode(msg.get("data"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("review_claim_request_invalid err=undecodable: %s", exc)
        return "invalid"
    if not decoded.ok:
        logger.warning("review_claim_request_invalid err=undecodable: %s", getattr(decoded, "error", ""))
        return "invalid"
    try:
        request = PrReviewClaimRequestV1.model_validate(decoded.envelope.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("review_claim_request_invalid err=%s", str(exc)[:500])
        return "invalid"
    claim = getattr(roundup_loop, "claim_pr_review", None)
    if claim is None:
        logger.warning(
            "review_claim_request_unhandled pr=%s requested_by=%s corr=%s: SessionRoundupLoop.claim_pr_review missing",
            request.pr_number,
            request.requested_by,
            request.correlation_id,
        )
        return "unimplemented"
    logger.warning(
        "session_review_claim_requested_by_bus pr=%s requested_by=%s corr=%s allow_over_allot=%s",
        request.pr_number,
        request.requested_by,
        request.correlation_id,
        request.allow_over_allot,
    )
    if asyncio.iscoroutinefunction(claim):
        outcome = await claim(
            pr_number=request.pr_number,
            requested_by=request.requested_by,
            correlation_id=request.correlation_id,
            allow_over_allot=request.allow_over_allot,
        )
    else:
        outcome = claim(
            pr_number=request.pr_number,
            requested_by=request.requested_by,
            correlation_id=request.correlation_id,
            allow_over_allot=request.allow_over_allot,
        )
    label = outcome.get("outcome") if isinstance(outcome, dict) else outcome
    logger.info(
        "review_claim_request_handled pr=%s requested_by=%s corr=%s outcome=%s",
        request.pr_number,
        request.requested_by,
        request.correlation_id,
        label,
    )
    return str(label) if label is not None else None


async def _serve(bus: Any, roundup_loop: Any, msg: dict[str, Any]) -> None:
    try:
        await handle_review_claim_request(bus, roundup_loop, msg)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("review_claim_request_failed")


async def review_claim_request_loop(bus: Any, roundup_loop: Any) -> None:
    """Each claim is served as its own task; resubscribe after bus failure."""
    tasks: set[asyncio.Task] = set()
    try:
        while True:
            try:
                async with bus.subscribe(PR_REVIEW_CLAIM_REQUEST_CHANNEL) as pubsub:
                    logger.info("review_claim_request_loop subscribed channel=%s", PR_REVIEW_CLAIM_REQUEST_CHANNEL)
                    async for msg in bus.iter_messages(pubsub):
                        task = asyncio.create_task(_serve(bus, roundup_loop, msg))
                        tasks.add(task)
                        task.add_done_callback(tasks.discard)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.exception("review_claim_request_loop_failed; resubscribing in %ss", RESUBSCRIBE_DELAY_SEC)
            await asyncio.sleep(RESUBSCRIBE_DELAY_SEC)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)