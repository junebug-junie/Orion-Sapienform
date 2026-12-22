"""Phase 1: chat-driven PR review claim workflow resolution and contracts."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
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


LINK = "https://github.com/junebug-junie/Orion-Sapienform/pull/4200"


@pytest.mark.parametrize("phrase", [
    f"review {LINK}",
    f"Orion, please review this PR: {LINK}",
    f"can you review {LINK}/files?",
    f"review PR #4200 {LINK}",
    f"{LINK} review this please",
    f"review {LINK}#issuecomment-99",
    "review PR 4200 again please",
    "do a code review on PR #4200",
    "re-review pull request 4200, thanks!",
    "review\n#4200",
    "force review PR #4200",
    "force a review of PR #4200",
    "plz review PR #4200 right now",
    "can u review PR #4200? thx",
    "just review PR #4200",
    f"PR review: {LINK}",
    f"{LINK} can you review this?",
    f"review [PR #4200]({LINK})",
    f"review <{LINK}>",
    f"review PR #4200 — {LINK}",
    f"review {LINK}#4201",
    f"review {LINK}/files?a=pr:7",
])
def test_a_message_that_is_only_a_review_ask_claims_the_pr(phrase: str) -> None:
    match = resolve_user_workflow_invocation(phrase)
    assert match is not None and match.workflow_id == "pr_review_claim"
    assert match.pr_number == 4200


@pytest.mark.parametrize("phrase", [
    # The reported bug: work on a PR that holds a spec.
    f"implement this {LINK}",
    f"implement {LINK} please. the spec is in it, don't review it",
    f"is this dated? {LINK}",
    LINK,
    # Juniper's real chat messages (2026-11-25 to 2026-12-14), shortened.
    f"hey, looks like you missed a few reviews here: {LINK}",
    f"#3763, implemented here: {LINK}! Thanks for your help!",
    "That design is merged PR #5022. Build it as a pull request. Do not mark it ready until the review is answered.",
    "ughhh, do the actual implementation of PR #4200 not a pr review",
    "Thanks for submitting your PR review round 1 on #4200. Would you please address feedback?",
    # A longer message that only starts or ends like an ask.
    "review PR #4200 and then implement the spec in it",
    "implement the spec, then review PR #4200",
    "don't review PR #4200",
    "review issue #4200",
    "review PR #4200 and PR #4201",
    "review PR #4200 PR #4201",
    "thanks for the review on PR #4200",
    "review the review on PR #4200",
    "did you review PR #4200?",
    "should I review PR #4200?",
    "I can review PR #4200",
    "can you review PR #4200? no",
    "PR #4200",
    # Another repo's PR is not ours.
    "review https://github.com/other/repo/pull/4200",
])
def test_a_message_that_mentions_a_pr_is_not_a_review_ask(phrase: str) -> None:
    assert resolve_user_workflow_invocation(phrase) is None


def test_an_ask_is_at_most_400_characters() -> None:
    ask = "review PR #4200"
    for length, number in ((400, 4200), (401, None)):
        match = resolve_user_workflow_invocation(ask + " please" * 55 + "!" * (length - len(ask) - 7 * 55))
        assert (match and match.pr_number) == number


def test_finding_a_number_in_a_long_message_is_fast() -> None:
    start = time.monotonic()
    assert parse_pr_review_claim_number("pr" + " " * 50_000 + "x") is None
    assert time.monotonic() - start < 2


def test_a_long_message_is_rejected_fast() -> None:
    start = time.monotonic()
    for filler in ("please ", " ", "- ", "#1 ", "review ", "orion, "):
        assert resolve_user_workflow_invocation("review PR #4200 " + filler * 4000 + "x") is None
        assert resolve_user_workflow_invocation(filler * 4000 + "x") is None
    assert resolve_user_workflow_invocation("review pr" + " " * 16000 + "x") is None
    assert time.monotonic() - start < 5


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