"""A miss goes back to the claim it came from, and Orion answers it. Pure.

A claim comes back when its losses since it was last answered reach RETURN_LINE: one wrong "more" on an even chance, or two on something
that is usually rare. Code never changes a claim's words, and no claim leaves the picture because of its record alone: that rule waits for
Juniper's answer and for the four sizes to be checked (design, "A claim cannot be excused forever"). Its record is shown instead."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.expecting.words import THIN_USUAL_N, chance_of_result
from orion.schemas.expecting import ReturnedClaimV1, UnderstandingMissAnswerV1
from orion.schemas.understanding import UnderstandingClaimV1, UnderstandingVersionV1
from orion.core.llm_json import parse_json_object
from orion.understanding.prompt import (
    ANSWER_KEYS, ParsedReply, PromptInputs, UnderstandingReplyError, answer_of, handles_of, parse_reply, same_text,
)
from orion.understanding.verify import ModelDrop, as_candidate

RETURN_LINE = -0.4
BIG_MISS_CHANCE = 0.25  # what happened had this chance or less: it may start a run by itself
RETURNED_MAX = 3  # claims brought back to one run
LINES_MAX = 6
SHOWN_MAX = 2  # not answered twice: closed that way, and counted
REASON_MAX = 300
_NEVER = datetime.min.replace(tzinfo=timezone.utc)


def counts(row: Mapping[str, Any]) -> bool:
    return row["result"] != "unknown" and int(row["usual_n"]) >= THIN_USUAL_N


def roots_of(row: Mapping[str, Any]) -> set[str]:
    return {str(c["root_claim_id"]) for c in row["claims"]}


def _line(row: Mapping[str, Any]) -> str:
    went = "it happened" if row["result"] == "happened" else "it did not happen"
    thin = "" if counts(row) else f". That usual rate rests on only {row['usual_n']} times, so this one does not count"
    return (f"\"{row['item_text']}\": usual {round(100 * row['usual'])} in 100, I expected {round(100 * row["stated_p"])}, and {went}{thin}")


def _is_miss(row: Mapping[str, Any]) -> bool:
    return row["result"] != "unknown" and row["weight"] < 0


def returned_claims(claims: Sequence[UnderstandingClaimV1], roots: Mapping[str, str], settled: Sequence[Mapping[str, Any]],
                    answers: Sequence[Mapping[str, Any]]) -> list[ReturnedClaimV1]:
    """``settled``: guesses made with the picture that have a result. ``answers``: understanding_miss_answer rows of these words."""
    due: list[tuple[float, ReturnedClaimV1]] = []
    seen: set[str] = set()
    for claim in claims:
        root = roots.get(claim.claim_id, claim.claim_id)
        if root in seen:
            continue
        seen.add(root)
        mine = sorted((r for r in settled if root in roots_of(r) and r["result"] != "unknown"), key=lambda r: r["settled_at"])
        given = [a for a in answers if a["root_claim_id"] == root]
        closed = max((a["created_at"] for a in given if a["closed"]), default=_NEVER)
        new = [r for r in mine if r["settled_at"] > closed]
        losses = sum(min(0.0, r["weight"]) for r in new if counts(r))
        if losses > RETURN_LINE:
            continue
        counted = [r for r in mine if counts(r)]
        # The ones that came true stand beside the misses: only misses would push every claim one way.
        shown = sorted(sorted(new, key=lambda r: (not (_is_miss(r) and counts(r)), r["settled_at"]))[:LINES_MAX], key=lambda r: r["settled_at"])
        due.append((losses, ReturnedClaimV1(
            claim_id=claim.claim_id, root_claim_id=root, expectation_ids=[r["expectation_id"] for r in shown],
            seen_refs=list(dict.fromkeys(str(r["seen_ref"]) for r in shown if r.get("seen_ref"))), lines=[_line(r) for r in shown],
            record=round(sum(r["weight"] for r in counted), 4), settled=len(counted),
            times_shown=sum(not a["closed"] and a["created_at"] > closed for a in given))))
    return [r for _, r in sorted(due, key=lambda d: (d[0], d[1].root_claim_id))[:RETURNED_MAX]]


def big_miss(row: Mapping[str, Any]) -> bool:
    chance = chance_of_result(row["stated_p"], row["result"])
    return chance is not None and chance <= BIG_MISS_CHANCE and _is_miss(row) and counts(row)


_RULES = """- Some claims made you expect something that did not come true. They are listed as M1, M2 below, each with what happened and with the record of its words so far. Answer every one of them in "misses", with your reason in "why":
  "changed": you write a new claim and name the old handle in "replaces". It must rest on an event the old one rested on, on the event that settled the guess, or on another event of the same kind about the same thing.
  "dropped": the claim no longer holds, and it leaves the picture.
  "link_wrong": the claim still holds, but it never implied this. Say why not.
  "bad_luck": the claim still holds, and this time it went the other way.
  One wrong guess can be bad luck. A record that keeps falling is not.
  Add to the same JSON object, also when nothing else changed: "misses": [{"miss": "M1", "answer": "bad_luck", "why": "..."}]"""


def miss_sections(returned: Sequence[ReturnedClaimV1], shown_claims: Mapping[str, UnderstandingClaimV1]) -> tuple[str, str, dict[str, str]]:
    """(the rules, the section, miss handle -> claim id). A claim the prompt does not show can not be answered, so it is left out."""
    handle_of = {c.claim_id: h for h, c in shown_claims.items()}
    lines: list[str] = []
    ids: dict[str, str] = {}
    for back in returned:
        if back.claim_id not in handle_of:
            continue
        handle = f"M{len(ids) + 1}"
        ids[handle] = back.claim_id
        lines.append(f"{handle} about {handle_of[back.claim_id]}: " + "; ".join(back.lines)
                     + f". Record of these words: {back.settled} guesses that count, {back.record:+.2f} against the usual rate "
                       "(0 is no better and no worse).")
    return (_RULES, "Claims whose guesses went wrong:\n" + "\n".join(lines), ids) if ids else ("", "", {})


@dataclass(frozen=True)
class SaidAnswer:
    claim_id: str
    answer: str
    why: str


_ANSWERS = {"changed": "changed", "dropped": "dropped", "link_wrong": "link_wrong", "the link was wrong": "link_wrong", "link wrong": "link_wrong",
            "bad_luck": "bad_luck", "bad luck": "bad_luck"}


def read_with_answers(text: str, shown: PromptInputs, ids: Mapping[str, str]) -> tuple[ParsedReply, dict[str, SaidAnswer]]:
    """A reply that was also asked about misses. One that only answers them says nothing else about the picture: nothing else changed."""
    try:
        root = answer_of(text)
    except UnderstandingReplyError:
        try:
            root = parse_json_object(str(text or ""))
        except (ValueError, RecursionError):
            root = {}
        if not isinstance(root, Mapping) or not root.get("misses"):
            raise
    if root.get("misses") and not any(root.get(k) for k in ANSWER_KEYS):
        text = json.dumps({**root, "nothing_changed": True})
    said = read_answers(root, ids)
    return apply_answers(parse_reply(text, shown), said, shown), said


def read_answers(root: Mapping[str, Any], ids: Mapping[str, str]) -> dict[str, SaidAnswer]:
    """claim id -> what the model answered. The first answer to a miss counts."""
    out: dict[str, SaidAnswer] = {}
    said = root.get("misses")
    for item in said if isinstance(said, list) else [said] if isinstance(said, Mapping) else []:
        if not isinstance(item, Mapping):
            continue
        for handle in handles_of(item.get("miss")):
            if handle in ids and ids[handle] not in out:
                answer = _ANSWERS.get(" ".join(str(item.get("answer") or "").lower().split()), "")
                out[ids[handle]] = SaidAnswer(ids[handle], answer, " ".join(str(item.get("why") or "").split())[:REASON_MAX])
    return out


def apply_answers(parsed: ParsedReply, said: Mapping[str, SaidAnswer], shown: PromptInputs) -> ParsedReply:
    """The reply with what the answers mean for the claims: "dropped" drops it, "link_wrong" and "bad_luck" keep it, also when the model
    forgot to say so in "dropped" or "keep". An answer with no reason changes nothing."""
    by_id = {c.claim_id: c for c in shown.previous.values()}
    rewritten = {i for c in parsed.candidates or () for i in (c.carried_from_claim_id, *c.also_replaces)
                 if i in by_id and c != as_candidate(by_id[i])}
    drop = {i: a for i, a in said.items() if a.answer == "dropped" and a.why and i in by_id and i not in rewritten}
    keep = {i for i, a in said.items() if a.answer in ("link_wrong", "bad_luck") and a.why and i in by_id}
    if not drop and not keep:
        return parsed
    if parsed.candidates is None and not drop:
        return parsed  # nothing changed: every claim stands
    candidates = list(parsed.candidates) if parsed.candidates is not None else [as_candidate(c) for c in by_id.values()]
    already = {d.claim_id for d in parsed.drops}
    candidates = [c for c in candidates if not (c.carried_from_claim_id in drop and c == as_candidate(by_id[c.carried_from_claim_id]))]
    named = {i for c in candidates for i in (c.carried_from_claim_id, *c.also_replaces)} | already
    candidates += [as_candidate(by_id[i]) for i in by_id if i in keep and i not in named]
    drops = (*parsed.drops, *(ModelDrop(i, "contradicted", f"what it made me expect did not come true: {a.why}")
                              for i, a in drop.items() if i not in already))
    return replace(parsed, candidates=tuple(candidates), drops=tuple(drops))


def judge_answers(run_id: str, record: Any, returned: Sequence[ReturnedClaimV1], ids: Mapping[str, str],
                  said: Mapping[str, SaidAnswer], previous: Sequence[UnderstandingClaimV1], at: datetime) -> list[UnderstandingMissAnswerV1]:
    """One row per miss that was shown. What the model says it did must be what the stored picture shows, or it is "not_answered"."""
    before = {c.claim_id: c for c in previous}
    is_version = isinstance(record, UnderstandingVersionV1)
    stays = {c.carried_from_claim_id: c for c in record.claims} if is_version else {}
    dropped = {d.claim_id: d for d in record.dropped_claims}
    out: list[UnderstandingMissAnswerV1] = []
    for back in returned:
        if back.claim_id not in ids.values():
            continue
        answer = said.get(back.claim_id)
        old = before[back.claim_id]
        now, gone = stays.get(back.claim_id), dropped.get(back.claim_id)
        rewritten = now if now is not None and same_text(now.claim_text) != same_text(old.claim_text) else None
        merged = gone is not None and gone.merged
        stands = gone is None and rewritten is None
        refused: Optional[str] = None
        if answer is None:
            refused = "no answer"
        elif not answer.answer:
            refused = "not one of the four answers"
        elif not answer.why:
            refused = "no reason given"
        elif answer.answer == "changed" and rewritten is None and not merged:
            refused = "no new claim took its place"
        elif answer.answer == "dropped" and (gone is None or merged):
            refused = "the claim did not leave the picture"
        elif answer.answer in ("link_wrong", "bad_luck") and not stands:
            refused = "the claim did not stay as it was"
        out.append(UnderstandingMissAnswerV1(
            answer_id="ua_" + hashlib.sha256(f"{run_id}|{back.root_claim_id}".encode()).hexdigest()[:24], run_id=run_id,
            claim_id=back.claim_id, root_claim_id=back.root_claim_id, expectation_ids=back.expectation_ids,
            answer="not_answered" if refused else answer.answer, reason=(answer.why or None) if answer else None, refused=refused,
            new_claim_id=rewritten.claim_id if rewritten is not None else None, record_before=back.record,
            closed=refused is None or back.times_shown + 1 >= SHOWN_MAX, created_at=at))
    return out
