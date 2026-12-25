"""Which guesses come back to the claims they were made from, and what Orion's answer to each one was. Pure.

A miss belongs to one guess and one claim. It comes back once the claim's unanswered losses add up (score.comes_back), is shown at
most twice, and is closed by an answer. Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md, part 3 "Correct"."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from orion.expecting.score import RECORD_LOST, chance_of_result, comes_back, counts_for_record, record, starts_a_run
from orion.schemas.expecting import MissAnswer, UnderstandingMissAnswerV1

MISSES_SHOWN_MAX = 6  # in one prompt; the others wait for the next run
CAME_TRUE_SHOWN = 3
MISS_REASON_MAX = 400
STAYS: tuple[MissAnswer, ...] = ("wrong_link", "disputed", "bad_luck")  # the claim stays as it is
OFF_THE_RECORD: tuple[MissAnswer, ...] = ("wrong_link", "disputed")  # and the miss is not the claim's: see set_aside
ANSWERS: tuple[MissAnswer, ...] = ("changed", "dropped", *STAYS)


@dataclass(frozen=True)
class Miss:
    """One guess that did worse than the usual rate, as it is shown beside its claim. Plain values: it is checkpointed."""

    claim_id: str
    root_claim_id: str
    expectation_id: str
    shown_count: int  # with this showing: 1 or 2
    item_text: str
    word: str
    usual: float
    usual_n: int
    stated: float
    happened: bool
    why: str
    record: float  # the claim's, over every guess that counts
    counted: int
    better: int  # how many of those did better than the usual rate
    thin: int  # results that do not count, because their usual rate rests on too few windows
    came_true: tuple[str, ...]  # what the claim's better guesses said, newest first
    event_id: Optional[str]  # the timeline's event of this result, once it is stored: a new claim may cite it
    settled_at: str
    size: float  # what the waiting misses are ordered by
    aside: int = 0  # misses that were taken off the record, because Orion said why they are not the claim's

    @property
    def chance(self) -> float:
        return chance_of_result(self.stated, self.happened)

    @property
    def lost(self) -> bool:
        return self.record <= RECORD_LOST

    def plain(self) -> dict[str, Any]:
        return {**asdict(self), "came_true": list(self.came_true)}

    @classmethod
    def read(cls, value: Mapping[str, Any]) -> "Miss":
        return cls(**{**value, "came_true": tuple(value["came_true"])})


def size(chance: float, line: float, waited_hours: float) -> float:
    """How far a miss is past the line that starts a run, plus a point for each day it has waited. The more activated Orion is, the
    higher the line, so the more the surprise counts against the waiting."""
    return math.log(chance) / math.log(line) + max(0.0, waited_hours) / 24


def set_aside(results: Iterable[Mapping[str, Any]], answers: Iterable[Mapping[str, Any]]) -> set[tuple[str, str]]:
    """The (expectation id, root claim id) pairs that say nothing about the claim: Orion answered that it never implied this, or that the
    result itself is not right. Once for each claim and family: the same excuse for the same kind of thing does not work twice, or a
    claim could never lose. The first one, by when it was settled."""
    said = {(a["expectation_id"], a["root_claim_id"]) for a in answers if a["answer"] in OFF_THE_RECORD}
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for r in sorted(results, key=lambda r: (r["settled_at"], r["expectation_id"])):
        for root in r["root_claim_ids"]:
            if (r["expectation_id"], root) in said and counts_for_record(int(r["usual_n"]), r["weight"]) and r["weight"] < 0:
                out.setdefault((root, r["family"]), (r["expectation_id"], root))
    return set(out.values())


def records(results: Iterable[Mapping[str, Any]], aside: Collection[tuple[str, str]] = ()) -> dict[str, float]:
    """root claim id -> its record. ``results``: settled guesses with the picture (mind_expectation joined with its result).
    ``aside``: what set_aside() gave."""
    weights: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if counts_for_record(int(r["usual_n"]), r["weight"]):
            for root in set(r["root_claim_ids"]):
                if (r["expectation_id"], root) not in aside:
                    weights[root].append(float(r["weight"]))
    return {root: record(w) for root, w in weights.items()}


def waiting(roots: Mapping[str, str], results: Sequence[Mapping[str, Any]], answers: Iterable[Mapping[str, Any]], *,
            line: float, now: datetime) -> list[Miss]:
    """The misses that wait for an answer, the ones to look at first in front. ``roots``: claim id -> root claim id, for the claims
    of the picture. ``answers``: {expectation_id, root_claim_id, answer, shown_count}."""
    answers = list(answers)
    shown: dict[tuple[str, str], int] = {}
    closed: set[tuple[str, str]] = set()
    for a in answers:
        pair = (a["expectation_id"], a["root_claim_id"])
        shown[pair] = max(shown.get(pair, 0), int(a["shown_count"]))
        if a["answer"] != "not_answered" or int(a["shown_count"]) >= 2:
            closed.add(pair)
    aside = set_aside(results, answers)
    totals = records(results, aside)
    out: list[Miss] = []
    for claim_id, root in roots.items():
        mine = sorted((r for r in results if root in r["root_claim_ids"] and r["weight"] is not None),
                      key=lambda r: r["settled_at"], reverse=True)
        fair = [r for r in mine if counts_for_record(int(r["usual_n"]), r["weight"])]
        counted = [r for r in fair if (r["expectation_id"], root) not in aside]
        open_losses = [r for r in counted if r["weight"] < 0 and (r["expectation_id"], root) not in closed]
        total = totals.get(root, 0.0)
        # A record that is lost by a small miss still has to be asked about before the claim may leave.
        if not open_losses or not (comes_back([float(r["weight"]) for r in open_losses]) or total <= RECORD_LOST):
            continue
        for r in open_losses:
            happened = r["result"] == "happened"
            chance = chance_of_result(float(r["stated"]), happened)
            out.append(Miss(
                claim_id=claim_id, root_claim_id=root, expectation_id=r["expectation_id"],
                shown_count=shown.get((r["expectation_id"], root), 0) + 1, item_text=r["item_text"], word=r["word"],
                usual=float(r["usual"]), usual_n=int(r["usual_n"]), stated=float(r["stated"]), happened=happened, why=r["why"] or "",
                record=round(total, 6), counted=len(counted), better=sum(x["weight"] > 0 for x in counted), thin=len(mine) - len(fair), aside=len(fair) - len(counted),
                came_true=tuple(expected(x["item_text"], x["word"]) for x in mine if x["weight"] > 0)[:CAME_TRUE_SHOWN],
                event_id=r.get("event_id"), settled_at=r["settled_at"].isoformat(),
                size=round(size(chance, line, (now - r["settled_at"]).total_seconds() / 3600), 6)))
    out.sort(key=lambda m: (not m.lost, -m.size, m.expectation_id, m.claim_id))
    return out


def big(misses: Iterable[Miss], line: float) -> list[Miss]:
    """The ones that may start a run by themselves, one per guess."""
    out: dict[str, Miss] = {}
    for m in misses:
        if starts_a_run(m.chance, line):
            out.setdefault(m.expectation_id, m)
    return list(out.values())


def expected(item_text: str, word: str) -> str:
    return f'"{item_text}": {word} likely than usual' if word != "as usual" else f'"{item_text}": as likely as usual'


def in_100(p: float) -> int:
    return round(100 * p)


def miss_lines(handle: str, claim_handle: str, miss: Miss, event_handle: Optional[str]) -> str:
    """Facts only, with the record, because the record tells bad luck from a claim that keeps failing."""
    result = "It happened." if miss.happened else "It did not happen."
    seen = f" This result is {event_handle}." if event_handle else ""
    why = f' I had said: "{" ".join(miss.why.split())}"' if miss.why.strip() else ""
    lines = [f"{handle} (from {claim_handle}) I expected {expected(miss.item_text, miss.word)}. It usually happens {in_100(miss.usual)} times "
             f"in 100, counted on {miss.usual_n} cases, and I made it {in_100(miss.stated)}. {result}{seen}{why}",
             f"   {claim_handle} so far: {miss.counted} guesses counted, {miss.better} did better than the usual rate, record {miss.record:+.2f} "
             "(below 0 is worse than knowing nothing)."
             + (f" Not counted, because their usual rate rests on too few cases: {miss.thin}." if miss.thin else "")
             + (f" Taken off the record, because of my answer: {miss.aside}." if miss.aside else "")]
    if miss.came_true:
        lines.append(f"   Came true from {claim_handle}: " + "; ".join(miss.came_true) + ".")
    if miss.lost:
        lines.append(f"   {claim_handle} has failed too often to stay: only \"changed\" or \"dropped\" is accepted for it now.")
    return "\n".join(lines)


def answer_id_for(run_id: str, miss: Miss) -> str:
    return "ua_" + hashlib.sha256(f"{run_id}|{miss.expectation_id}|{miss.root_claim_id}".encode()).hexdigest()[:24]


def answer_rows(run_id: str, misses: Sequence[Miss], said: Mapping[tuple[str, str], tuple[str, str]], *,
                rewritten: Mapping[str, str], dropped: Mapping[str, str], wake_line: float, at: datetime) -> list[UnderstandingMissAnswerV1]:
    """One row per miss that was shown. What was stored decides, not what the model said about it.

    ``said``: (expectation id, claim id) -> (answer, why). ``rewritten``: claim id -> the stored claim with other words that took its
    place. ``dropped``: claim id -> why the model ended it, for the claims that left the picture that way."""
    rows = []
    for miss in misses:
        answer, why = said.get((miss.expectation_id, miss.claim_id), ("", ""))
        why = " ".join(why.split())
        final: MissAnswer = "not_answered"
        new_claim = None
        if miss.claim_id in rewritten:
            final, new_claim = "changed", rewritten[miss.claim_id]
        elif miss.claim_id in dropped:
            final, why = "dropped", why or dropped[miss.claim_id]
        elif answer in STAYS and miss.lost:
            why = f"{answer} is not accepted at a record of {miss.record:+.2f}. {why}"
        elif answer in STAYS and not why:
            why = f"{answer} was said without a reason"
        elif answer in STAYS:
            final = answer  # type: ignore[assignment]
        elif answer:
            why = f"said {answer}, but the claim stands: no linked new claim, and no drop. {why}"
        rows.append(UnderstandingMissAnswerV1(
            answer_id=answer_id_for(run_id, miss), expectation_id=miss.expectation_id, root_claim_id=miss.root_claim_id, run_id=run_id,
            shown_count=miss.shown_count, answer=final, reason=why.strip()[:MISS_REASON_MAX], new_claim_id=new_claim,
            record_before=miss.record, wake_line=wake_line, answered_at=at))
    return rows
