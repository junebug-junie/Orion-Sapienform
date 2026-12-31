"""Unified-chat early intercept for ``pr_review_claim``.

Orion/Agent mode normally skips workflow aliases (it goes straight to the unified turn /
FCC path). A chat ask like "review PR #1234" starts that PR's round-up review now
(``SessionRoundupLoop.claim_pr_review``): the same review as any round-up, with no queue wait. Hub's
reply says Orion is reviewing it; Orion's review then lands in the same chat window.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from orion.cognition.workflows.registry import (
    parse_pr_review_claim_number,
    resolve_user_workflow_invocation,
)

logger = logging.getLogger("orion-hub.pr_review_claim_chat")

CHAT_ROUTE_PR_REVIEW_CLAIM = "pr_review_claim"


def match_pr_review_claim(prompt: str) -> Optional[Dict[str, Any]]:
    """Return ``{pr_number, matched_alias}`` when the prompt is a review-claim ask, else None."""
    match = resolve_user_workflow_invocation(prompt or "", allow_workflow_ids=["pr_review_claim"])
    if match is None or match.workflow_id != "pr_review_claim" or match.pr_number is None:
        return None
    return {"pr_number": int(match.pr_number), "matched_alias": match.matched_alias}


async def handle_pr_review_claim_chat(
    prompt: str,
    *,
    correlation_id: str = "",
    requested_by: str = "chat:unified",
) -> Optional[Dict[str, Any]]:
    """Run the claim when the prompt matches; None means "not this workflow, continue the turn"."""
    matched = match_pr_review_claim(prompt)
    if matched is None:
        # A miss is silent in chat, so leave a line. Her words are in chat_history_log under the same correlation id:
        # an unclaimed message is a normal turn. our_pr_link=False is often an issue number or another repo's PR.
        mentioned = parse_pr_review_claim_number(prompt or "")
        if mentioned is not None:
            logger.info(
                "pr_review_claim_chat_not_an_ask number=%s our_pr_link=%s says_review=%s chars=%d corr=%s",
                mentioned,
                "github.com/junebug-junie/orion-sapienform/pull/" in prompt.lower(),
                "review" in prompt.lower(),
                len(prompt),
                correlation_id,
            )
        return None

    from scripts import main as hub_main

    loop = getattr(hub_main, "session_roundup_loop", None)
    if loop is None or not hasattr(loop, "claim_pr_review"):
        text = (
            "I heard the review-claim ask for "
            f"PR #{matched['pr_number']}, but Hub's session round-up loop is not running."
        )
        return {
            "ok": False,
            "type": "chat_response",
            "text": text,
            "chat_route": CHAT_ROUTE_PR_REVIEW_CLAIM,
            "pr_number": matched["pr_number"],
            "outcome": "roundup_unavailable",
        }

    result = await loop.claim_pr_review(
        pr_number=matched["pr_number"],
        requested_by=requested_by,
        correlation_id=str(correlation_id or "")[:128],
        asked_words=prompt,
    )
    text = str(result.get("receipt") or result.get("error") or "Claim finished with no receipt.")
    logger.info(
        "pr_review_claim_chat pr=%s outcome=%s ok=%s corr=%s words=%r",
        matched["pr_number"],
        result.get("outcome"),
        result.get("ok"),
        correlation_id,
        " ".join(prompt.split()),  # the only record when Hub has no thread for the PR, or its write failed
    )
    return {
        "ok": bool(result.get("ok")),
        "type": "chat_response",
        "text": text,
        "chat_route": CHAT_ROUTE_PR_REVIEW_CLAIM,
        "pr_number": matched["pr_number"],
        "matched_alias": matched["matched_alias"],
        "claim": result,
        "outcome": result.get("outcome"),
    }
