"""Phase 1: chat-driven PR review claim workflow resolution and contracts."""

from __future__ import annotations

from pathlib import Path

import yaml

from orion.cognition.workflows.registry import (
    get_workflow_definition,
    parse_pr_review_claim_number,
    resolve_user_workflow_invocation,
)
from orion.schemas.pr_review_claim_request import (
    PR_REVIEW_CLAIM_REQUEST_CHANNEL,
    PR_REVIEW_CLAIM_REQUEST_KIND,
    PrReviewClaimRequestV1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_parse_pr_review_claim_number_formats() -> None:
    assert parse_pr_review_claim_number("review PR #4192 please") == 4192
    assert parse_pr_review_claim_number("orion review pr 1234") == 1234
    assert parse_pr_review_claim_number("take this code review pr:5678") == 5678
    assert parse_pr_review_claim_number("see https://github.com/org/repo/pull/9012") == 9012
    assert parse_pr_review_claim_number("review this pr") is None
    assert parse_pr_review_claim_number("compact recent prs") is None


def test_resolve_pr_review_claim_requires_pr_number() -> None:
    assert resolve_user_workflow_invocation("orion review this pr") is None
    assert resolve_user_workflow_invocation("review pr") is None


def test_resolve_pr_review_claim_with_pr_number() -> None:
    for phrase in (
        "Hey Orion, review this pr #4200",
        "take this code review for PR 4200",
        "please review pull/4200",
        "Orion, review #4200",
    ):
        match = resolve_user_workflow_invocation(phrase)
        assert match is not None, phrase
        assert match.workflow_id == "pr_review_claim", phrase
        assert match.pr_number == 4200, phrase


def test_pr_review_claim_workflow_publishes_review_claim_request() -> None:
    workflow = get_workflow_definition("pr_review_claim")
    assert workflow is not None
    assert [step.adapter for step in workflow.steps] == [f"bus:{PR_REVIEW_CLAIM_REQUEST_CHANNEL}"]


def test_pr_review_claim_channel_and_schema_are_registered() -> None:
    from orion.schemas.registry import SCHEMA_REGISTRY, resolve

    channels = yaml.safe_load((REPO_ROOT / "orion" / "bus" / "channels.yaml").read_text(encoding="utf-8"))
    [entry] = [c for c in channels["channels"] if c["name"] == PR_REVIEW_CLAIM_REQUEST_CHANNEL]
    assert entry["schema_id"] == "PrReviewClaimRequestV1"
    assert entry["message_kind"] == PR_REVIEW_CLAIM_REQUEST_KIND
    assert entry["producer_services"] == ["orion-cortex-orch"]
    assert entry["consumer_services"] == ["orion-hub"]
    assert SCHEMA_REGISTRY["PrReviewClaimRequestV1"].kind == PR_REVIEW_CLAIM_REQUEST_KIND
    assert resolve("PrReviewClaimRequestV1") is PrReviewClaimRequestV1