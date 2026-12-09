"""Ask Hub to claim and prioritize a PR code-review session thread.

cortex-orch's ``pr_review_claim`` workflow publishes one ``PrReviewClaimRequestV1`` on
``orion:session_threads:review_claim:request``. Hub answers by calling
``SessionRoundupLoop.claim_pr_review`` when that path is available.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PR_REVIEW_CLAIM_REQUEST_CHANNEL = "orion:session_threads:review_claim:request"
PR_REVIEW_CLAIM_REQUEST_KIND = "session_threads.review_claim.request.v1"


class PrReviewClaimRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["session_threads.review_claim.request.v1"] = (
        "session_threads.review_claim.request.v1"
    )
    pr_number: int = Field(ge=1)
    requested_by: str = Field(min_length=1, max_length=64)
    correlation_id: str = Field(default="", max_length=128)
    # Ignored by Hub since the claim became "review now": no seat cap, so nothing to over-allot. Kept because the
    # model forbids extra fields and a cortex-orch built before that change still sends it.
    allow_over_allot: bool = True
    requested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))