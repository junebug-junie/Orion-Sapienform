"""What an investigation asks a local model, and what code accepts back (issue #5159, step 7b). Pure: the run is
services/orion-durable-runs/app/commission_graph.py, the reads are services/orion-explorer/app/investigations.py.

"Do these belong together, and would I be wrong?" The model gets the findings, the records opened so far as R1, R2 ..., and what could be opened next as
O1, O2 .... It never sees a ref, so it can not copy one wrongly or make one up. Code maps the numbers back, and refuses:

* text that cites a record this run did not open, in its lists or in its words;
* text with no words in it, or with the words of the template in place of an answer;
* "connected" when no record outside the findings' own evidence was opened after the claim was first made. The run then never looked for what would make the claim false.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

from pydantic import ValidationError

from orion.core.llm_json import not_said, parse_json_object
from orion.schemas.exploration_commission import (CLAIM_CAP, QUESTION_CAP, RECORDS_MAX, InvestigationAnswerV1, InvestigationOptionV1, InvestigationPageV1,
                                                  Verdict)

VERB = "investigate_thread"
EVIDENCE_FIRST = 4          # records of the findings themselves, opened before the model is asked anything
OPEN_AT_ONCE = 3
ROUNDS_MAX = 3              # times the model may say what to open. The first of them states the claim
CALLS_PLANNED = ROUNDS_MAX + 1
OPTIONS_SHOWN = 8
WORDS_SHOWN = 280

NUMBER = re.compile(r"^\s*\[?\s*([RO])?\s*(\d{1,2})\s*\]?\s*$", re.IGNORECASE)
IN_TEXT = r"\[?\b(?:[Rr](\d{1,2})|O(\d{1,2}))\b\]?"

RULES = """You check whether some findings of Orion's belong together. You are a checker, not Orion: never write as Orion.

Rules:
- The findings were made by code that follows stored links. A finding can be true and still mean nothing.
- Work from the records below only. A record that "could not be read" says nothing, for or against.
- Your job is to try to break the claim, not to defend it. "not_connected" and "unclear" are good answers.
- Name a record as R1, R2 and so on, and only one that is listed as opened.
- Two records at the same time, or about the same person, are not joined by that alone.
- Answer with ONE JSON object and nothing else."""

LOOK_SHAPE = """{"claim": "one sentence: what these findings would mean together, as you see it now",
 "would_be_false_if": "one sentence: what a record would have to say for the claim to be wrong",
 "open": ["O1"]}
"open": up to %d records to open next, the ones most likely to show the claim is wrong. [] when none of them could."""

QUESTION_SHAPE = "one question worth a longer look of its own, or null"

END_SHAPE = """{"verdict": "connected" | "not_connected" | "unclear",
 "claim": "at most 3 sentences: what the records show",
 "for": ["R1"], "against": ["R2"],
 "still_open": ["what is still not known, one short sentence each, at most 4"],
 "question_for_curiosity": null}
"for" and "against": opened records only, each in at most one of the two.
"connected" needs a record in "for". "not_connected" needs the record it rests on, in either list. "unclear" needs something in "still_open".
"question_for_curiosity": """ + QUESTION_SHAPE + "."

ASKED = f'{LOOK_SHAPE}\n{END_SHAPE}\n"{QUESTION_SHAPE}"'      # every line a reply could copy in place of an answer


class Unusable(ValueError):
    """The reply can not be used, and why. The model is asked once more with this line."""


def _line(text: Any, cap: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= cap else text[:cap - 3] + "..."


def opened(page: InvestigationPageV1) -> dict[int, str]:
    """number -> ref of what was really read."""
    return {n: r.ref for n, r in enumerate(page.records, 1) if r.status == "opened"}


def build_prompt(page: InvestigationPageV1, *, question: str, claim: Optional[str], false_if: Optional[str], last: bool,
                 problem: Optional[str] = None, tested: bool = True) -> str:
    """``last``: ask for the answer. ``tested``: the claim was tried against a record outside the findings. ``problem``: why the reply before this one could not be used."""
    lines = [RULES, "", f"THE QUESTION: {_line(question, QUESTION_CAP)}", "", "THE FINDINGS:"]
    lines += [f"- {_line(f.label, 300)}" for f in page.findings]
    lines += ["", "RECORDS OPENED:"]
    for n, r in enumerate(page.records, 1):
        lines.append(f"R{n}: " + (_line(r.words, WORDS_SHOWN) or "opened, and it has no words of its own" if r.status == "opened"
                                  else f"could not be read ({_line(r.reason, 80) or 'no reason given'})"))
    if not page.records:
        lines.append("(none)")
    if claim:
        lines += ["", f"THE CLAIM SO FAR: {_line(claim, CLAIM_CAP)}", f"IT WOULD BE FALSE IF: {_line(false_if, QUESTION_CAP)}"]
    if last:
        lines += ["", "No more records can be opened. Give your answer in this shape:", END_SHAPE]
        if not tested:
            lines.append('No record outside the findings was opened to test the claim, so "connected" can not be the answer here.')
    else:
        lines += ["", "COULD BE OPENED NEXT:", *(f"O{n}: {_line(o.words, WORDS_SHOWN)}" for n, o in enumerate(page.options[:OPTIONS_SHOWN], 1)),
                  "", "Say what the claim is and what to open to break it, in this shape:", LOOK_SHAPE % OPEN_AT_ONCE]
    if problem:
        lines += ["", f"Your last answer could not be used: {_line(problem, 200)}. Answer again."]
    return "\n".join(lines)


def _parsed(text: str) -> Mapping[str, Any]:
    try:
        got = parse_json_object(text)
    except Exception as exc:  # noqa: BLE001 -- any shape of bad JSON
        raise Unusable("it was not one JSON object") from exc
    if not isinstance(got, Mapping):
        raise Unusable("it was not one JSON object")
    return got


def _numbers(raw: Any, letter: str, field: str) -> list[int]:
    out = []
    for x in raw if isinstance(raw, (list, tuple)) else [] if raw is None else [raw]:
        m = NUMBER.match(str(x))
        if m is None or (m.group(1) or letter).upper() != letter:
            raise Unusable(f"{field} names {str(x)[:40]!r}, which is not one of {letter}1, {letter}2, ...")
        if int(m.group(2)) not in out:
            out.append(int(m.group(2)))
    return out


def _said(got: Mapping[str, Any], key: str) -> str:
    text = got.get(key)
    if not isinstance(text, str) or not text.strip():
        raise Unusable(f"{key} is missing")
    if why := not_said(text, ASKED):
        raise Unusable(f"{key} {why}")
    return " ".join(text.split())


def read_look(text: str, page: InvestigationPageV1) -> tuple[str, str, list[str]]:
    """(the claim, what would make it false, the refs to open next)."""
    got, offered = _parsed(text), page.options[:OPTIONS_SHOWN]
    wanted = _numbers(got.get("open"), "O", "open")
    if bad := [n for n in wanted if not 1 <= n <= len(offered)]:
        raise Unusable(f"open names O{bad[0]}, which was not offered")
    room = RECORDS_MAX - len(page.records)
    # What would make it false may speak of a record that could be opened next. The numbers change with every page, so it gets its words too.
    return _in_words(_said(got, "claim"), page)[:CLAIM_CAP], _in_words(_said(got, "would_be_false_if"), page, offered)[:QUESTION_CAP], [
        offered[n - 1].ref for n in wanted][:min(OPEN_AT_ONCE, room)]


def _quote(words: Optional[str]) -> str:
    return f"“{_line(words, 60) or 'a record with no words'}”"


def _in_words(text: str, page: InvestigationPageV1, offered: Sequence[InvestigationOptionV1] = ()) -> str:
    """Prime never sees the numbers, so a record named in the text gets its words. One that was not opened is refused. ``offered``: options this text may
    name too. One pass over what the model wrote: a record's own words can hold an "R33", and that is no cite. For the same reason a quote made here earlier,
    which the model copied from the claim so far, stays as it is."""
    real = opened(page)

    def named(m: re.Match[str]) -> str:
        if m.group(1):
            return m.group(1)
        if m.group(2):
            if (n := int(m.group(2))) not in real:
                raise Unusable(f"the text cites R{n}, which was not opened")
            return _quote(page.records[n - 1].words)
        if not 1 <= (n := int(m.group(3))) <= len(offered):
            raise Unusable(f"the text cites O{n}, which was offered and not opened")
        return _quote(offered[n - 1].words)
    quotes = sorted({_quote(x.words) for x in (*page.records, *page.options)}, key=len, reverse=True)
    return re.sub(f"({'|'.join(map(re.escape, quotes)) or '(?!)'})|{IN_TEXT}", named, text)


def read_answer(text: str, page: InvestigationPageV1, *, false_if: str, looked_after_claim: int) -> InvestigationAnswerV1:
    """``looked_after_claim``: how many records outside the findings' own evidence were opened after the claim was first made."""
    got, real = _parsed(text), opened(page)
    lists = {k: _numbers(got.get(k), "R", k) for k in ("for", "against")}
    for k, ns in lists.items():
        if bad := [n for n in ns if n not in real]:
            raise Unusable(f"{k} cites R{bad[0]}, which was not opened")
    if got.get("verdict") not in Verdict.__args__:
        raise Unusable("verdict is not connected, not_connected or unclear")
    if got["verdict"] == "connected" and looked_after_claim < 1:
        raise Unusable("connected needs a record that was opened to break the claim, and none was")
    still_open = got.get("still_open")
    still_open = [still_open] if isinstance(still_open, str) else still_open if isinstance(still_open, Sequence) else []
    ask = got.get("question_for_curiosity")
    try:
        return InvestigationAnswerV1(
            verdict=got["verdict"], claim=_in_words(_said(got, "claim"), page)[:CLAIM_CAP], refs_for=[real[n] for n in lists["for"]],
            refs_against=[real[n] for n in lists["against"]],
            # Only what is asked for as a must is refused without words. Here such a line is left out, and "unclear" with none left is refused below.
            still_open=[_in_words(_line(x, QUESTION_CAP), page)[:QUESTION_CAP] for x in still_open if isinstance(x, str) and not not_said(x, ASKED)][:4],
            would_be_false_if=false_if[:QUESTION_CAP],
            curiosity_question=_in_words(_line(ask, QUESTION_CAP), page)[:QUESTION_CAP] if isinstance(ask, str) and not not_said(ask, ASKED) else None,
            opened=len(real))
    except ValidationError as exc:
        raise Unusable(str(exc.errors()[0]["msg"]).removeprefix("Value error, ")) from exc


__all__ = ["CALLS_PLANNED", "EVIDENCE_FIRST", "OPEN_AT_ONCE", "OPTIONS_SHOWN", "ROUNDS_MAX", "Unusable", "VERB", "build_prompt", "opened", "read_answer",
           "read_look"]
