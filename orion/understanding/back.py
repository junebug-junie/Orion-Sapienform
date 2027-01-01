"""What came back to a picture run, and what Orion said about it (Join 6, part 6c, WAY_ROUND_ANSWERS_ENABLED). Pure.

Two kinds of wrong guess are asked about: of a claim the picture holds (orion/expecting/misses.py, as before), and of a claim that left the
picture before its guess was settled. The second kind is asked under the claim's old words. Its answer rewrites and drops nothing, because
there is nothing left to rewrite or drop. With an answer Orion can say that they want to go after it.

With the switch off nothing here runs, and the prompt is what it was, byte for byte (tested)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from orion.expecting.misses import ANSWERS, Miss, expected, in_100, waiting
from orion.mind_answer import FULL_HOUSE, answer_id_for, from_miss_answer, one_line, read_word
from orion.schemas.expecting import UnderstandingMissAnswerV1

LEFT_WITHIN = timedelta(days=7)
LEFT_SHOWN_MAX = 3  # in one prompt; the others wait for the next run
PURSUE_WORDS_MAX = 300
PURSUE_HOURS_MAX = 72
LEFT_TITLE = "Guesses that went wrong, from claims that have left the picture"
TOLD_TITLE = "What became of what you asked to go after (context only, not evidence)"

NOT_SURE_RULE = """  "not_sure": you do not know yet. That is a full answer, and you are not asked about this one again.
"""
LEFT_RULE = f"""- Under "{LEFT_TITLE}" is the same for a claim you do not hold any more. Answer every one in "answers", by its handle (L1), with "why" in one sentence and one of four words:
  "keep": what the claim said still holds.
  "change": you would say it in another way now. Say how in "why".
  "let_go": it did not hold.
  "not_sure": you do not know yet. That is a full answer.
  The claim is not in the picture, so write nothing for it in "claims" or "dropped".
"""
PURSUE_RULE = """- An answer can also say that you want to go after the thing: "pursue": {"what": "...", "next": "now"}. "what" is what you want to find out or do, in one plain sentence. "next" is "now", "in 12 hours", "when Juniper writes", or null for some other time. When you do not want to, "pursue" is null.
"""
SHAPE = ', "answers": [{"miss": "M1", "why": "...", "answer": "...", "pursue": null}]'


@dataclass(frozen=True)
class LeftMiss:
    """A wrong guess of a claim that is not in the picture any more. ``miss.claim_id`` is the claim's root."""

    miss: Miss
    words: str  # the claim's, as they were

    def plain(self) -> dict[str, Any]:
        return {"miss": self.miss.plain(), "words": self.words}

    @classmethod
    def read(cls, value: Mapping[str, Any]) -> "LeftMiss":
        return cls(Miss.read(value["miss"]), value["words"])


@dataclass(frozen=True)
class Pursue:
    what: str
    next: Optional[str] = None  # now, at, wait, or None: it rests until Orion picks it up
    hours: Optional[int] = None


@dataclass(frozen=True)
class Said:
    word: str  # for a claim of the picture one of misses.ANSWERS or not_sure, for one that left a mind_answer word
    why: str
    pursue: Optional[Pursue] = None


def left_misses(words_of: Mapping[str, str], results: Sequence[Mapping[str, Any]], answers: Iterable[Mapping[str, Any]], *,
                line: float, now: datetime) -> list[LeftMiss]:
    """``words_of``: root claim id -> its words, for claims that are not in the picture. They come back by the same rule as the others
    (orion/expecting/misses.py waiting), and only while the result is recent."""
    since = (now - LEFT_WITHIN).isoformat()
    found = waiting({root: root for root in words_of}, results, answers, line=line, now=now)
    return [LeftMiss(m, words_of[m.root_claim_id]) for m in found if datetime.fromisoformat(m.settled_at) >= datetime.fromisoformat(since)]


def left_line(handle: str, left: LeftMiss) -> str:
    m = left.miss
    why = f' I had said: "{one_line(m.why)}"' if m.why.strip() else ""
    return (f'{handle} I used to say: "{one_line(left.words, 1000)}" From it I expected {expected(m.item_text, m.word)}. It usually happens '
            f"{in_100(m.usual)} times in 100, counted on {m.usual_n} cases, and I made it {in_100(m.stated)}. "
            f"{'It happened.' if m.happened else 'It did not happen.'}{why}")


def told_lines(refused: Iterable[Mapping[str, Any]]) -> list[str]:
    """``refused``: {what the guess was about, pursue_refused} of the last picture that was asked. Told once."""
    return [f'About "{one_line(r["words"], 300)}": no pursuit was opened, because {r["pursue_refused"]}.'
            + (" Finish one or let one go, and there is room again." if r["pursue_refused"] == FULL_HOUSE else "") for r in refused]


def read_pursue(value: Any) -> Optional[Pursue]:
    """None when it asks for nothing, or does not say for what."""
    if isinstance(value, str) and value.strip().lower() not in ("null", "none", "no", "false"):
        value = {"what": value}
    if not isinstance(value, Mapping):
        return None
    what = one_line(value.get("what"), PURSUE_WORDS_MAX)
    if not any(ch.isalnum() for ch in what) or what.lower() in ("null", "none"):
        return None
    when = " ".join(str(value.get("next") or "").lower().split())
    if when == "now":
        return Pursue(what, "now")
    if re.fullmatch(r"(when )?juniper( writes)?", when):
        return Pursue(what, "wait")
    if (found := re.fullmatch(r"(?:in )?(\d+(?:\.\d+)?) ?h(?:ours?)?", when)) and float(found[1]) > 0:
        return Pursue(what, "at", min(PURSUE_HOURS_MAX, max(1, round(float(found[1])))))
    return Pursue(what)


def read_said(item: Mapping[str, Any], handles: Iterable[str], *, misses: Collection[str], left: Collection[str]) -> dict[str, Said]:
    """handle -> what one entry of "answers" says about it. An entry with another word says nothing."""
    raw = "_".join(str(item.get("answer") or "").lower().replace("-", " ").replace("_", " ").split())
    why, pursue = one_line(item.get("why")), read_pursue(item.get("pursue"))
    out = {}
    for h in handles:
        word = (raw if raw in ANSWERS or raw == "not_sure" else None) if h in misses else read_word(raw) if h in left else None
        if word is not None:
            out[h] = Said(word, why, pursue)
    return out


def back_rows(run_id: str, *, misses: Mapping[str, Miss], left: Mapping[str, LeftMiss], said: Mapping[str, Said],
              native: Sequence[UnderstandingMissAnswerV1], at: datetime) -> list[dict[str, Any]]:
    """One mind_answer row for each question that was in the prompt, as plain data for the checkpoint. ``native``: what was stored about the
    claims of the picture; it decides, not what the model said. ``ask`` is what Orion wants to go after; it is no column."""
    stored = {(a.expectation_id, a.root_claim_id): a for a in native}
    out: dict[str, dict[str, Any]] = {}

    def add(row: dict[str, Any], one: Optional[Said]) -> None:
        want = one.pursue if one is not None else None
        out.setdefault(row["answer_id"], {**row, "answered_at": at.isoformat(), "ask": asdict(want) if want else None})

    for h, m in misses.items():
        one, kept = said.get(h), stored.get((m.expectation_id, m.root_claim_id))
        if kept is None:
            continue
        row = from_miss_answer(kept.model_dump())
        if row["answer"] == "not_answered" and one is not None and one.word == "not_sure":
            row = {**row, "answer": "not_sure", "reason": one.why}
        add(row, one)
    for h, lm in left.items():
        one = said.get(h)
        source, about = f"mind_expectation:{lm.miss.expectation_id}", f"understanding_claim:{lm.miss.root_claim_id}"
        add({"answer_id": answer_id_for(source, about, run_id), "source_ref": source, "about_ref": about, "run_id": run_id,
             "shown_count": lm.miss.shown_count, "answer": one.word if one else "not_answered", "reason": one.why if one else "",
             "pursue": False, "pursuit_id": None, "pursue_refused": None}, one)
    return list(out.values())
