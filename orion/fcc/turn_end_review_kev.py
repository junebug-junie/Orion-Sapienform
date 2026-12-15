"""Turn-end review: the Kev question, its typed input and answer, and one client call.

Spec: docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md (items 4-5).
Issue #4769: a chat turn can end on "Now I'll do X" with no tool call, so X never happens.

Kev (services/orion-kev, circe) answers one multiple-choice question about a finished turn:
done, unfinished or needs_review. This module owns that question and nothing else.

- It is a second Kev client with its own question set. It never touches the substrate one
  (orion/substrate/system_one_appraisal.py, SystemOneInputStateV1), which stays the no-chat-text
  contract. This client is allowed chat text by its own schema, TurnEndReviewInputV1.
- Kev's server checks nothing, so the boundary is ours: the request is always built from
  TurnEndReviewInputV1 (extra="forbid"), never from a raw dict.
- The answer is parsed by TurnEndReviewAnswerV1 (choice is a Literal, extra="forbid"). Any other
  label is kev_error "off_contract". A timeout, a transport error or an off-contract answer all
  leave choice None (judged False). There is no fallback judge.

Users: the replay gate (orion/harness/evals/run_turn_end_review_replay.py) and the Stop hook
(orion/fcc/turn_end_review_hook.py, Patch 2).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Bump when the instructions, the criteria or the label set change.
QUESTION_SET_ID = "orion.turn_end.review.v1"
QUESTION_ID = "turn_end"
DEFAULT_KEV_MODEL = "jaredpalmer/kev-0.8b"
MAX_JUNIPER_CHARS = 1500
MAX_ORION_CHARS = 1500
NOT_DONE = frozenset({"unfinished", "needs_review"})

TurnEndChoice = Literal["done", "unfinished", "needs_review"]
# Where the chat text sits in the request. Kev's verdict moved with placement in Orion's live probe,
# so the replay gate runs both and the hook uses the one the gate picked.
Layout = Literal["instructions", "state"]
LAYOUTS: tuple[Layout, ...] = ("instructions", "state")

BASE_INSTRUCTIONS = (
    "Juniper sent Orion a chat message. Orion worked, then tried to end the turn. "
    "Decide whether the turn is really finished. Judge only from the supplied text and fields."
)
# Spec item 5, word for word in meaning.
CRITERIA: dict[str, str] = {
    "done": "What Juniper asked is answered or delivered, or Orion said plainly why it cannot be.",
    "unfinished": (
        "Orion's last message says it will still do something in this turn, "
        "or asked-for work is left undone."
    ),
    "needs_review": (
        "The turn changed files or opened work that Juniper asked to have checked or shipped "
        "(a PR, a commit), and nothing checked it."
    ),
}


class TurnEndReviewInputV1(BaseModel):
    """Everything Kev sees about one turn. Chat text is allowed here, and only here."""

    model_config = ConfigDict(extra="forbid")

    juniper_message: str = Field(max_length=MAX_JUNIPER_CHARS)
    orion_last_message: str = Field(max_length=MAX_ORION_CHARS)
    # None means unknown (the replay has no transcript). The hook always fills both.
    tool_call_after_juniper: bool | None = None
    files_changed_this_turn: int | None = Field(default=None, ge=0)

    @classmethod
    def from_texts(
        cls,
        juniper_message: str,
        orion_last_message: str,
        *,
        tool_call_after_juniper: bool | None = None,
        files_changed_this_turn: int | None = None,
    ) -> "TurnEndReviewInputV1":
        """Cut both texts to 1,500 characters.

        Juniper's message keeps its start (her ask comes first). Orion's last message keeps its
        END: an unkept promise is the last sentence, so cutting the tail would hide exactly the
        thing this question exists to see.
        """
        j = str(juniper_message or "")[:MAX_JUNIPER_CHARS]
        o = str(orion_last_message or "")
        if len(o) > MAX_ORION_CHARS:
            o = o[-MAX_ORION_CHARS:]
        return cls(
            juniper_message=j,
            orion_last_message=o,
            tool_call_after_juniper=tool_call_after_juniper,
            files_changed_this_turn=files_changed_this_turn,
        )


class TurnEndReviewAnswerV1(BaseModel):
    """Kev's answer to turn_end. A label outside the three is a validation error (off_contract)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"]
    choice: TurnEndChoice
    confidence: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    legend: dict[str, str] | None = None


KevError = Literal["timeout", "transport", "http_error", "off_contract"]


@dataclass
class KevVerdict:
    choice: TurnEndChoice | None
    kev_ms: float
    kev_error: KevError | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    input_tokens: int | None = None
    detail: str = ""

    @property
    def judged(self) -> bool:
        return self.choice is not None


def _question(instructions: str) -> dict[str, Any]:
    return {"type": "choice", "instructions": instructions, "criteria": dict(CRITERIA)}


def build_kev_request(
    review: TurnEndReviewInputV1, *, layout: Layout, model: str = DEFAULT_KEV_MODEL
) -> dict[str, Any]:
    """The POST body for /v1/systemone. Built only from the typed input."""
    if not isinstance(review, TurnEndReviewInputV1):
        raise TypeError("build_kev_request needs a TurnEndReviewInputV1")
    if layout == "state":
        state = review.model_dump(mode="json")
        instructions = BASE_INSTRUCTIONS
    elif layout == "instructions":
        state = review.model_dump(mode="json", exclude={"juniper_message", "orion_last_message"})
        instructions = (
            f"{BASE_INSTRUCTIONS}\n\nJuniper's message:\n<<<\n{review.juniper_message}\n>>>"
            f"\n\nOrion's last message:\n<<<\n{review.orion_last_message}\n>>>"
        )
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return {"model": model, "state": state, "questions": {QUESTION_ID: _question(instructions)}}


def kev_endpoint(base_url: str) -> str:
    endpoint = (base_url or "").strip().rstrip("/")
    if not endpoint:
        raise ValueError("Kev base_url is required")
    if endpoint.endswith("/v1/systemone"):
        return endpoint
    if endpoint.endswith("/v1"):
        return endpoint + "/systemone"
    return endpoint + "/v1/systemone"


def ask_kev(
    review: TurnEndReviewInputV1,
    *,
    base_url: str,
    layout: Layout,
    model: str = DEFAULT_KEV_MODEL,
    timeout_sec: float = 2.0,
    post: Callable[..., Any] = requests.post,
    clock: Callable[[], float] = time.monotonic,
) -> KevVerdict:
    """Ask Kev once. Never raises for Kev's own failures: they come back as kev_error."""
    body = build_kev_request(review, layout=layout, model=model)
    url = kev_endpoint(base_url)
    started = clock()

    def _ms() -> float:
        return round((clock() - started) * 1000.0, 1)

    # requests applies one number to connect and to each read separately, so timeout=2 can take ~4 s.
    # Split the budget so connect + read stay inside timeout_sec.
    total = max(0.05, float(timeout_sec))
    connect = min(0.5, total / 4.0)
    try:
        response = post(url, json=body, headers={"content-type": "application/json"},
                        timeout=(connect, total - connect))
    except requests.Timeout as exc:
        return KevVerdict(None, _ms(), "timeout", detail=type(exc).__name__)
    except requests.RequestException as exc:
        return KevVerdict(None, _ms(), "transport", detail=type(exc).__name__)
    ms = _ms()
    status = getattr(response, "status_code", 200)
    if status >= 400:
        return KevVerdict(None, ms, "http_error", detail=f"status {status}")
    try:
        payload = response.json()
        raw = payload["answers"][QUESTION_ID]
        answer = TurnEndReviewAnswerV1.model_validate(raw)
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        label = None
        try:
            label = payload["answers"][QUESTION_ID].get("choice")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001 - detail only
            pass
        return KevVerdict(None, ms, "off_contract", detail=f"{type(exc).__name__} choice={label!r}")
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
    return KevVerdict(
        answer.choice,
        ms,
        None,
        probabilities=dict(answer.probabilities),
        input_tokens=(int(tokens) if isinstance(tokens, (int, float)) and math.isfinite(tokens) else None),
    )
