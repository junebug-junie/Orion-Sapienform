"""What Prime said about its processes, read one by one (issue #5158, task D6). Pure.

A thought can answer several threads and make one larger move. Each part is read alone: one that is malformed becomes a line Prime sees next
time, and the rest of the thought stands. Whether an answer may be carried out is decided by orion/prime/agenda.py, the same way for Prime and
for Juniper. Nothing here guesses what an unreadable answer meant.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Collection, Iterable, Optional, Union, get_args

from pydantic import ValidationError

from orion.exploration.domains import domain_of
from orion.prime.agenda import STEERS
from orion.prime.processes import Shown
from orion.prime.state import new_id
from orion.prime.thought import CommissionLookMoveV1, InvestigateMoveV1, RequestReviewMoveV1, SteerMoveV1
from orion.refs import canonical_ref
from orion.schemas.agenda import (MISS_ID, REASON_CAP, REQUEST_REF, THINGS_MAX, AgendaAnswerV1, AgendaWorkV1, AnswerAction, CommissionedLookV1,
                                  PrimeAgendaV1)
from orion.schemas.exploration import Domain
from orion.schemas.exploration_commission import FINDINGS_MAX

ANSWERS = tuple(a for a in get_args(AnswerAction) if a not in STEERS)
DOMAINS = get_args(Domain)


def _listed(raw: Any) -> list[Any]:
    return [] if raw is None else list(raw) if isinstance(raw, (list, tuple)) else [raw]


def _text(raw: Any) -> Optional[str]:
    return " ".join(raw.split())[:REASON_CAP] or None if isinstance(raw, str) else None


def _id(raw: Any) -> Optional[str]:
    return raw.strip().strip("[]") or None if isinstance(raw, str) and raw.strip().lower() not in ("null", "none") else None


def _ref(raw: Any, shown: Shown) -> Optional[str]:
    """A ref the frame printed: ``kind:id``, in brackets or not, or as {kind, id}. None for any other."""
    if isinstance(raw, dict) and isinstance(raw.get("kind"), str) and isinstance(raw.get("id"), str):
        raw = raw["id"] if raw["id"].startswith(raw["kind"] + ":") else f"{raw['kind']}:{raw['id']}"
    if not isinstance(raw, str):
        return None
    raw = raw.strip().strip("[]")
    return next((r for r in (raw, canonical_ref(raw)) if r in shown.refs), None)


class LeftOut(str):
    """A line of ``read_answers`` about a field that was trimmed from a thread's answer. The answer itself still stands, unless the
    agenda refuses it afterwards. Every other line is an answer that was lost."""
    thread: Optional[str] = None

    @classmethod
    def of(cls, text: str, thread: Optional[str]) -> "LeftOut":
        line = cls(text)
        line.thread = thread
        return line


def _refs(raw: Any, shown: Shown, problems: list[str], about: str, line: Callable[[str], str] = str) -> list[str]:
    good = []
    for x in _listed(raw):
        ref = _ref(x, shown)
        if ref is None:
            problems.append(line(f"{about}: {str(x)[:80]!r} is not a ref that WHAT YOUR PROCESSES ARE DOING showed, so it was left out"))
        elif ref not in good:
            good.append(ref)
    return good[:THINGS_MAX]


def _domains(raw: Any, problems: list[str], about: str) -> list[str]:
    words = [str(x).strip().lower() for x in _listed(raw)]
    if bad := [w for w in words if w not in DOMAINS]:
        problems.append(f"{about}: {bad[0][:40]!r} is not a domain ({', '.join(DOMAINS)})")
    return list(dict.fromkeys(w for w in words if w in DOMAINS))


def _entries(raw: Any) -> Iterable[Any]:
    """The answers as a list: a list, one answer, ``{"answers": [...]}``, or ``{"<thread_id>": {...}}``."""
    if isinstance(raw, dict) and not {"thread_id", "action"} & set(raw):
        if len(raw) == 1 and isinstance(next(iter(raw.values())), list):
            return next(iter(raw.values()))
        return [{"thread_id": k, **v} if isinstance(v, dict) else {"thread_id": k, "action": v} for k, v in raw.items()]
    return _listed(raw)


def read_answers(raw: Any, shown: Shown, *, thought_id: str, at: datetime) -> tuple[list[AgendaAnswerV1], list[str]]:
    """(the answers that could be read, what could not be and why)."""
    out: list[AgendaAnswerV1] = []
    problems: list[str] = []
    for x in _entries(raw):
        if isinstance(x, dict) and len(x) == 1 and isinstance(next(iter(x.values())), dict):
            x = next(iter(x.values()))  # one answer under a key of its own
        if not isinstance(x, dict):
            problems.append(f"one answer to a thread could not be read: {str(x)[:80]!r}")
            continue
        thread, action = _id(x.get("thread_id")), str(x.get("action") or "").strip().lower().replace(" ", "_").replace("-", "_")
        about = f"the answer {action[:20] or '(none)'} for thread {thread or '(none)'}"
        if action in STEERS:
            problems.append(f"{about} was not carried out: it is a steer, which is a move of its own")
            continue
        if action not in ANSWERS:
            problems.append(f"{about} was not carried out: the answers are {', '.join(ANSWERS)}")
            continue
        items = [i for i in map(_id, _listed(x.get("item_ids"))) if i]
        if len(items) != len(_listed(x.get("item_ids"))):
            problems.append(f"{about} was not carried out: it names a finding that could not be read")
            continue
        trims, trimmed = len(problems), lambda text: LeftOut.of(text, thread)
        if _listed(x.get("domains")):
            # A domain list here takes every start outside it out of the draw until a widen, and Prime is not shown the domain of a start:
            # in the replay of 2026-12-23, 23 of 37 such answers cut a start of their own thread. The steer move narrows by domain.
            problems.append(trimmed(f"{about}: domains is not taken on a thread answer, so it was left out; the steer move narrows by domain"))
        prefer, avoid = _refs(x.get("prefer_refs"), shown, problems, about, trimmed), _refs(x.get("avoid_refs"), shown, problems, about, trimmed)
        if both := [r for r in prefer if r in avoid]:
            # The agenda refuses a whole answer that prefers and avoids one thing. The keep or set_aside itself is still meant.
            problems.append(trimmed(f"{about}: {both[0][:80]!r} is in both prefer_refs and avoid_refs, so it was left out of both"))
            prefer, avoid = [r for r in prefer if r not in both], [r for r in avoid if r not in both]
        try:
            out.append(AgendaAnswerV1(
                action=action, thread_id=thread, with_thread_id=_id(x.get("with_thread_id")), item_ids=items, reason=_text(x.get("reason") or x.get("why")),
                prefer_refs=prefer, avoid_refs=avoid, at=at, by="prime", thought_id=thought_id))
        except ValidationError as exc:
            del problems[trims:]    # the whole answer is lost, so what was trimmed from it first is no news
            problems.append(f"{about} was not carried out: {exc.errors()[0]['loc'][0]} could not be read")
    return out, problems


def read_look(move: CommissionLookMoveV1, shown: Shown, *, thought_id: str, at: datetime, held: Collection[str],
              added: Collection[str] = ()) -> tuple[Optional[CommissionedLookV1], Optional[str], list[str]]:
    """(the look, why there is none, what was left out of it). ``held``: the concerns Prime holds."""
    problems: list[str] = []
    start, why, thread = _ref(move.start_ref, shown), _text(move.why), _id(move.thread_id)
    if start is None:
        return None, f"a look starts from a ref shown in WHAT YOUR PROCESSES ARE DOING, and {str(move.start_ref)[:80]!r} is not one", problems
    if why is None:
        return None, "a look needs a why", problems
    if thread is not None and thread not in shown.threads:
        return None, f"the frame showed no thread {thread[:40]!r}", problems
    concern = _id(move.concern_id)
    if concern == "new":
        concern = next(iter(added), None)
    if concern is not None and concern not in held:
        problems.append(f"the look names a concern that is not held ({concern[:40]!r}), so it was left out")
        concern = None
    return CommissionedLookV1(
        request_id=new_id(), start_ref=start, domain=domain_of(start), why=why, prefer_refs=_refs(move.prefer_refs, shown, problems, "the look"),
        avoid_refs=_refs(move.avoid_refs, shown, problems, "the look"), domains=_domains(move.domains, problems, "the look"), asked_at=at,
        thought_id=thought_id, thread_id=thread, concern_id=concern), None, problems


def read_steer(move: SteerMoveV1, shown: Shown, *, thought_id: str, at: datetime) -> tuple[Optional[AgendaAnswerV1], Optional[str], list[str]]:
    """(the steer, why there is none, what was left out of it)."""
    problems: list[str] = []
    action, thread, request = str(move.action or "").strip().lower(), _id(move.thread_id), _id(move.request_id)
    if action not in STEERS:
        return None, f"a steer is one of {', '.join(sorted(STEERS))}, not {str(move.action)[:40]!r}", problems
    if (thread is None) == (request is None):
        return None, "a steer names one thread or one commissioned look", problems
    if request is not None:
        request = request.removeprefix(REQUEST_REF)
        if request not in shown.requests:
            return None, f"the frame showed no commissioned look {request[:40]!r}", problems
    elif thread not in shown.threads:
        return None, f"the frame showed no thread {thread[:40]!r}", problems
    return AgendaAnswerV1(
        action=action, thread_id=thread, applies_to=[REQUEST_REF + request] if request else [], reason=_text(move.reason),
        prefer_refs=_refs(move.prefer_refs, shown, problems, "the steer"), avoid_refs=_refs(move.avoid_refs, shown, problems, "the steer"),
        domains=_domains(move.domains, problems, "the steer"), at=at, by="prime", thought_id=thought_id), None, problems


def read_work(move: Union[InvestigateMoveV1, RequestReviewMoveV1], shown: Shown, agenda: PrimeAgendaV1, *, thought_id: str,
              at: datetime) -> tuple[Optional[AgendaWorkV1], Optional[str]]:
    """(the investigation or review, why there is none). Only about what the frame showed: an investigation gets the newest findings Prime saw of
    the thread, a review the one finding it names. A guess that went wrong is no explorer's finding: a thread of nothing else is refused."""
    review = isinstance(move, RequestReviewMoveV1)
    what, thread, question = "a review" if review else "an investigation", _id(move.thread_id), _text(move.question)
    if thread is None:
        return None, f"{what} names a thread"
    if thread not in shown.threads:
        return None, f"the frame showed no thread {thread[:40]!r}"
    if question is None:
        return None, f"{what} needs a question"
    findings = sorted((i for i in agenda.items if i.kind == "finding" and i.thread_id == thread and i.item_id in shown.items), key=lambda i: i.n, reverse=True)
    if review:
        item = _id(move.item_id)
        findings = [i for i in findings if i.item_id == item]
        if not findings:
            return None, f"a review is about one finding of that thread, and the frame showed none with item_id {str(move.item_id)[:40]!r}"
    if not findings:
        return None, "the frame showed no finding of that thread"
    findings = [i for i in findings if not i.finding_id.startswith(MISS_ID)]
    if not findings and not review:     # guesses come three at a time, as many as the frame shows of a thread. They do not hide what an explorer found
        findings = sorted((i for i in agenda.items if i.kind == "finding" and i.thread_id == thread and not i.finding_id.startswith(MISS_ID)
                           and (i.state == "open" or i.outcome == "kept")), key=lambda i: i.n, reverse=True)
    if not findings:
        return None, f"{what} opens the records of what an explorer found, and no explorer found this: it is a guess that went wrong"
    return AgendaWorkV1(request_id=new_id(), ask="review" if review else "investigate", thread_id=thread, question=question,
                        finding_ids=[i.finding_id for i in findings[:FINDINGS_MAX]], thought_id=thought_id, asked_at=at), None


__all__ = ["ANSWERS", "LeftOut", "read_answers", "read_look", "read_steer", "read_work"]
