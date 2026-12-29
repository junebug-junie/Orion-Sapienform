"""The curiosity replica's review of one finding on Prime's agenda (issue #5159, step 7b). Pure: the run is
services/orion-durable-runs/app/commission_graph.py.

A replicant is a viewpoint: the same mind holding one organ's material. This one holds what curiosity has been finding and failing. Prime asks it to
support, challenge or refuse a finding, and gets one stance and its reason. It answers no act of Prime's here, so nothing of
orion/curiosity/replica/answers.py applies: no delivery, no holdback, no daily cap of its own. The answer changes nothing by itself.

It is switched on only when a replicant has been shown to disagree (issue #5099). The fixed cases for that are in
evals/fixtures/review_cases.json, and ``evals/run_review_eval.py`` runs them through this same prompt and parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Optional

from pydantic import ValidationError

from orion.core.llm_json import not_said, parse_json_object
from orion.curiosity.replica.frame import _one_line, _runs_lines
from orion.schemas.exploration_commission import CLAIM_CAP, ReviewAnswerV1

VERB = "review_finding"

SYSTEM_PROMPT = """You are curiosity's planner (the curiosity replica): a small helper inside Orion's curiosity organ. You are not Orion. Never write as Orion.

Prime, Orion's slow between-conversations thinking, holds a finding that code made by following stored links. Prime asks what curiosity's own runs say
about it. Judge the finding, not Prime.

Answer with ONE JSON object and nothing else:
{"stance": "support" | "challenge" | "refuse",
 "reason": "one or two sentences that name the run or the record they rest on"}

Rules:
- "support": what you see speaks for the finding, and nothing you see speaks against it.
- "challenge": something you see speaks against it, or it says no more than what is already known or true by construction.
- "refuse": curiosity's runs and these records have nothing to say about it. Do not guess a side.
- A finding that is only two things at the same time, or two mentions of one record, deserves a challenge.
- A section marked "(unavailable: ...)" could not be read. Do not treat it as empty, and do not rest your answer on it."""


@dataclass
class ReviewInputs:
    """What was read. ``*_error`` set means that read failed. ``runs`` and ``outcomes`` are the ones the replica's other frames read."""

    now: datetime
    question: str
    finding: str
    evidence: list[str] = field(default_factory=list)       # the words of the records it rests on
    evidence_wordless: int = 0
    runs: Optional[list[dict[str, Any]]] = None
    runs_error: Optional[str] = None
    outcomes: Optional[dict[str, Mapping[str, Any]]] = None
    outcomes_error: Optional[str] = None


def build_prompt(inp: ReviewInputs, *, problem: Optional[str] = None) -> str:
    lines = [SYSTEM_PROMPT, "", f"NOW: {inp.now:%Y-%m-%d %H:%M} UTC.", "", f"WHAT PRIME ASKS: {_one_line(inp.question, 300)}",
             f"THE FINDING: {_one_line(inp.finding, 300)}", "THE RECORDS IT RESTS ON:"]
    lines += [f"- {_one_line(w, 280)}" for w in inp.evidence] or ["(none of them has words of its own)"]
    if inp.evidence and inp.evidence_wordless:
        lines.append(f"- ({inp.evidence_wordless} more, with no words of their own)")
    lines += ["", "CURIOSITY'S RECENT RUNS (newest first):", *_runs_lines(inp)]  # type: ignore[arg-type]  -- the same fields as a plan's inputs
    if problem:
        lines += ["", f"Your last answer could not be used: {_one_line(problem, 200)}. Answer again."]
    return "\n".join(lines)


def read_review(text: str) -> tuple[Optional[ReviewAnswerV1], Optional[str]]:
    """(the answer, why there is none). A stance without a reason in words of its own is no answer. "refuse" is one, like the other two."""
    try:
        got = parse_json_object(text)
    except Exception:  # noqa: BLE001 -- any shape of bad JSON
        return None, "it was not one JSON object"
    if not isinstance(got, Mapping):
        return None, "it was not one JSON object"
    reason = _one_line(got.get("reason"), CLAIM_CAP) if isinstance(got.get("reason"), str) else ""
    try:
        answer = ReviewAnswerV1(stance=str(got.get("stance") or "").strip().lower(), reason=reason)
    except ValidationError as exc:
        return None, f"{exc.errors()[0]['loc'][-1]} could not be read"
    why = not_said(answer.reason, SYSTEM_PROMPT)
    return (None, f"reason {why}") if why else (answer, None)


__all__ = ["ReviewInputs", "SYSTEM_PROMPT", "VERB", "build_prompt", "read_review"]
