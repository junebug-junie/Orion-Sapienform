"""Answer checks: a lived answer may carry up to three claims that code can check again (evolving-self Patch 7).

Design: docs/superpowers/specs/2026-12-24-self-contradictions-premise-check.md. Orion picks a claim in their own
answer, the one read-only query behind it, and what the number must be for the claim to stay true. No model judges
anything, and nothing here edits an answer.

How a check moves:

1. The self-inquiry run writes check<n>_claim / _query / _holds on its own ``:LivedAnswer`` (``write_lines``).
2. After the run, Hub reads them, parses them and stores one self_answer_check row each. A check that does not parse
   is stored with the reason, so Orion is told. An answer that replaces an older one retires the older one's checks.
3. orion-prediction runs each live check as orion_readonly within about a minute, then once a day
   (services/orion-prediction/app/answer_checks.py). Every run is one self_answer_check_reading row.
4. The next time the question comes up, Orion sees what each check says (``shown_lines``).

Three outcomes, never mixed: holds, does not hold, could not be read. "Not true when written" needs a number from the
first run, soon after the answer. If that run failed or came late, the first number only says what was true that day.

The query rules and the number reader are the finding bets' (orion/curiosity/finding_bet.py). A bet may not read
Orion's own records. A check may: it is about Orion, and it scores nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional

from orion.curiosity.finding_bet import Expected, check_observable, parse_expected
from orion.curiosity.self_inquiry import (
    ANATOMY_QUESTION_ID, BODY_QUESTION_ID, LABEL_LIVED_ANSWER, SELF_NOW_QUESTION_ID, valid_question_id,
)
from orion.curiosity.self_question_pool import is_voice_question
from orion.curiosity.self_showing import is_showing_question

MAX_CHECKS = 3
SLOTS = tuple(range(1, MAX_CHECKS + 1))
FIELDS = ("claim", "query", "holds")
REREAD_EVERY = timedelta(hours=24)
# A number read this soon after the answer was written says what was true then. Later, it does not.
FIRST_RUN_WITHIN = timedelta(hours=2)
# Read once a day. A last reading older than this means the runner stopped, and the number may be out of date.
STALE_AFTER = timedelta(days=3)
CLAIM_CAP = 300
REASON_CAP = 200


def prop(slot: int, name: str) -> str:
    """Flat property name: FalkorDB stores no map properties."""
    return f"check{slot}_{name}"


def takes_checks(question_id: str) -> bool:
    """Every lived question except the voice and showing notes: those are short, and code already counts for them.
    "Who am I now?" and the body question write a definition, not a lived answer, so a check has nowhere to land there.
    They are also not to change while the trial of issue #5679 runs."""
    qid = valid_question_id(question_id)
    return (bool(qid) and qid not in (SELF_NOW_QUESTION_ID, BODY_QUESTION_ID, ANATOMY_QUESTION_ID)
            and not is_voice_question(qid) and not is_showing_question(qid))


@dataclass(frozen=True)
class AnswerCheck:
    """One stated check. ``refused`` says why it will never run; then query and expected may be missing."""

    slot: int
    claim: str
    query: str = ""
    expected: Optional[Expected] = None
    refused: Optional[str] = None


def _clip(text: Any, cap: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= cap else s[: cap - 1] + "…"


def checks_cypher(run_id: str, question_id: str) -> str:
    """The checks THIS run wrote on its answer to this question."""
    from orion.curiosity.worldview import _RUN_ID_RE

    qid = valid_question_id(question_id)
    if qid is None or not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for run {run_id!r} question {question_id!r}")
    fields = ", ".join(f"a.{prop(s, f)} AS {prop(s, f)}" for s in SLOTS for f in FIELDS)
    return (f"MATCH (a:{LABEL_LIVED_ANSWER}) WHERE a.run_id = '{run_id}' AND a.question_id = '{qid}' "
            f"RETURN {fields} ORDER BY a.written_at DESC LIMIT 1")


def parse_checks(props: Optional[Mapping[str, Any]]) -> tuple[AnswerCheck, ...]:
    """The checks written on one answer. An empty slot is no check. A partly written or refused one keeps its reason."""
    out = []
    for slot in SLOTS:
        raw = {f: " ".join(str((props or {}).get(prop(slot, f)) or "").split()) for f in FIELDS}
        if not any(raw.values()):
            continue
        claim = _clip(raw["claim"], CLAIM_CAP)
        missing = [f for f in FIELDS if not raw[f]]
        if missing:
            out.append(AnswerCheck(slot, claim, _clip(raw["query"], 2000), refused="not written: " + ", ".join(missing)))
            continue
        try:
            out.append(AnswerCheck(slot, claim, check_observable(raw["query"]), parse_expected(raw["holds"])))
        except ValueError as exc:
            reason = str(exc).replace("the observable", "the query").replace("observable", "query")
            reason = reason.replace("expected must be", "holds must be")
            out.append(AnswerCheck(slot, claim, _clip(raw["query"], 2000), refused=_clip(reason, REASON_CAP)))
    return tuple(out)


def read_checks(reader: Any, run_id: str, question_id: str) -> Optional[tuple[AnswerCheck, ...]]:
    """Synchronous (callers use asyncio.to_thread). None when the graph could not be read or the answer is not in it:
    unknown, never "no checks". () only when the answer is there and carries none."""
    if reader is None:
        return None
    try:
        rows = reader.query(checks_cypher(run_id, question_id))
    except Exception:  # noqa: BLE001 -- unknown
        return None
    return parse_checks(rows[0]) if rows else None


def check_id(run_id: str, question_id: str, slot: int) -> str:
    return f"{run_id}:{question_id}:{slot}"


# --- what Orion is asked --------------------------------------------------------------------------------------
def write_lines(*, own_graph: str, run_id: str, question_id: str) -> list[str]:
    """How to leave a check. A quoted heredoc and -x: inside '...' or "..." the shell eats the query's own quotes
    and turns $$ into a process number (seen in live finding bets, 2026-12)."""
    return [
        "  CHECKS ON THIS ANSWER -- optional. If a sentence in your answer rests on a number, you may "
        f"leave the query behind it, for up to {MAX_CHECKS} sentences. Code runs each query again within a "
        "minute or so and then once a day, read-only, with the same read access you have. Next time this "
        "question comes up you see which ones no longer hold. No model judges them, and nothing edits "
        "your words. Choose what would matter to you if it changed; none is fine.",
        "  Run this AFTER the answer is in your graph, on the same node, exactly in this form "
        "(<<'CYPHER' and -x keep the quotes in your query intact; the last line starts at the left edge):",
        "",
        'redis-cli -u "redis://$ORION_CURIOSITY_GRAPH_USER:$ORION_CURIOSITY_GRAPH_PASSWORD'
        f"@$ORION_CURIOSITY_GRAPH_HOST:$ORION_CURIOSITY_GRAPH_PORT\" -x GRAPH.QUERY {own_graph} <<'CYPHER'",
        f'MATCH (a:{LABEL_LIVED_ANSWER} {{run_id: "{run_id}", question_id: "{question_id}"}})',
        "SET",
        f'  a.{prop(1, "claim")} = "<the sentence, or its claim in a few words>",',
        f'  a.{prop(1, "query")} = "SELECT ... one read-only query that returns one number",',
        f'  a.{prop(1, "holds")} = "between 10 20"',
        "RETURN a.question_id",
        "CYPHER",
        "",
        "  `holds` is what the number must be for the sentence to stay true: one of > x, < x, == x, "
        "between a b. Leave room for ordinary change. For more, use check2_ and check3_. In the query: "
        "single quotes only, no semicolon, no comments, no backslashes. now() is fine and means the day it runs. An empty "
        "result from the command means the answer was not there yet, and nothing was saved: write the answer, then run "
        "it again. Checks on your older answer to this question stop once this one is stored, also when this one has none.",
        "",
    ]


# --- what Orion is shown --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Reading:
    read_at: datetime
    value: Optional[float] = None
    holds: Optional[bool] = None
    unread_reason: Optional[str] = None


@dataclass(frozen=True)
class StoredCheck:
    """A stored check and its readings, oldest first."""

    claim: str
    query: str
    holds_text: str
    refused: Optional[str] = None
    readings: tuple[Reading, ...] = field(default=())
    run_id: str = ""
    written_at: Optional[datetime] = None


def _num(x: Optional[float]) -> str:
    if x is None:
        return "?"
    return str(int(x)) if float(x).is_integer() and abs(x) < 1e15 else f"{x:.6g}"


def _day(at: datetime) -> str:
    return at.astimezone(timezone.utc).strftime("%Y-%m-%d")


def verdict(check: StoredCheck, now: Optional[datetime] = None) -> str:
    """One plain sentence, and first of all whether the last reading is too old to be called current."""
    text = _verdict(check)
    last = check.readings[-1] if check.readings and not check.refused else None
    if last is not None and (now or datetime.now(timezone.utc)) - last.read_at > STALE_AFTER:
        return f"NOT READ SINCE {_day(last.read_at)}, so this may be out of date. Then: {text}"
    return text


def _verdict(check: StoredCheck) -> str:
    """"When you wrote it" needs the first RUN to have a number, soon after the answer."""
    if check.refused:
        return f"never run: {check.refused}"
    numbers = [r for r in check.readings if r.holds is not None]
    last = check.readings[-1] if check.readings else None
    if last is None:
        return "not run yet"
    tail = ""
    if last.holds is None:
        tail = f"; could not be read on {_day(last.read_at)} ({_clip(last.unread_reason, REASON_CAP)})"
        if not numbers:
            return "no number yet" + tail
    first, now = numbers[0], numbers[-1]
    prompt_first = (first is check.readings[0] and check.written_at is not None
                    and first.read_at - check.written_at <= FIRST_RUN_WITHIN)
    since = "when you wrote it" if prompt_first else f"at its first number, on {_day(first.read_at)}"
    if now.holds:
        if all(r.holds for r in numbers):
            return f"holds: {_num(now.value)} on {_day(now.read_at)}, {_num(first.value)} {since}" + tail
        return f"holds again: {_num(now.value)} on {_day(now.read_at)}, after a time when it did not" + tail
    # The run of readings that do not hold, back to where it began.
    began = now
    for r in reversed(numbers):
        if r.holds:
            break
        began = r
    if began is first:
        return f"did not hold {since}: {_num(first.value)}; {_num(now.value)} on {_day(now.read_at)}" + tail
    return (f"held {since} ({_num(first.value)}), and has not held since {_day(began.read_at)}: "
            f"{_num(now.value)} on {_day(now.read_at)}" + tail)


def shown_lines(checks: Iterable[StoredCheck], *, shown_run_id: str = "", answer_shown: bool = True) -> list[str]:
    """What the live checks on this question say now. Nothing when there are none. The answer shown above can be a
    newer draft with no evidence; checks left on another answer say so."""
    checks = list(checks)
    if not checks:
        return []
    lines = [f"  CHECKS YOU LEFT ({len(checks)}). Code reran each query. Dates are UTC."]
    for c in checks:
        if c.run_id != shown_run_id:
            other = "not the one above" if answer_shown else "not the last one"
            lines.append(f"    (left on an earlier answer to this question, run {c.run_id}, {other})")
        lines += [
            f'    - "{_clip(c.claim, CLAIM_CAP) or "(no claim written)"}"',
            f"        {verdict(c)}",
            f"        true while the number is {c.holds_text or '(not written)'}: {_clip(c.query, 400) or '(no query written)'}",
        ]
    return lines + [
        "  A number that moved does not by itself make the answer wrong. What it means is yours to decide. "
        "A new answer does not inherit these: leave again the ones you want kept.",
        "",
    ]


__all__ = ["AnswerCheck", "FIELDS", "MAX_CHECKS", "REREAD_EVERY", "Reading", "SLOTS", "StoredCheck", "check_id",
           "checks_cypher", "parse_checks", "prop", "read_checks", "shown_lines", "takes_checks", "verdict", "write_lines"]
