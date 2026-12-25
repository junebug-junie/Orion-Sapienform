"""Wrong guesses about one thing that keep coming with no known cause: offered to Prime as a thread. Pure.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md, part 5 and "What the causal work can and cannot do here".

Three misses on the same family make one offer. Each miss is one finding on Prime's agenda (orion/prime/agenda.py), all three found at the
moment the third one settled: a single miss never reaches the agenda, and a thread wakes Prime once and not three times. Prime decides
what becomes of it, as with every thread.

A measured cause is named only when an experiment measured it (``experimental_effect``) on the same thing, by exact id. A lead is two
things that move together. It is shown as that, and never as a reason."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.expecting.menu import OFFICE_CAMERA
from orion.expecting.misses import expected
from orion.expecting.score import counts_for_record
from orion.schemas.agenda import LABEL_CAP, AgendaFindingV1

MISSES_FOR_A_THREAD = 3
LEADS_SHOWN = 2
LEAD_Q_MAX = 0.10  # the share of false leads accepted; a lead that was never scored has none and is not shown
NOT_A_LEAD = frozenset({"same_trail", "same_publisher"})  # one message seen twice, or one sender: not two things
ITEM_WORDS_MAX = 120

# The ids the prediction service and the causal geometry use for the very thing a family is about. No entry: nothing measured can match.
SAME_THING: dict[str, frozenset[str]] = {
    "juniper_message": frozenset({"world:juniper_messages"}),
    "office_session": frozenset({f"vision_events:person_presence@{OFFICE_CAMERA}", f"vision_events:person_presence@{OFFICE_CAMERA}~visit300s",
                                 f"world:vision:{OFFICE_CAMERA}:person_presence"}),
}
FAMILY_WORDS = {
    "juniper_message": "when Juniper writes", "juniper_answered": "whether Juniper answers", "promise": "keeping a promise",
    "concern": "what comes of a concern", "office_session": "someone in the office", "street_event": "the street camera",
    "project_step": "project steps", "forecast:finding": "bets on findings", "forecast:street": "forecasts about the street",
}
_COPIES = re.compile(r"\(\+\d+ copies\)$")


def family_words(family: str) -> str:
    if family.startswith("topic:"):
        return f"the topic {re.sub(r'[-_]+', ' ', family.rsplit(':', 1)[-1]).strip()}"
    return FAMILY_WORDS.get(family, family.replace("_", " "))


def family_ref(family: str) -> str:
    return f"guess_family:{family}"[:500]


def measured_cause(family: str, effects: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """The action an experiment showed to move this thing: its 95% range leaves out zero. None: nobody has measured one."""
    same = SAME_THING.get(family, frozenset())
    for e in effects:
        lo, hi = e.get("ci_lo"), e.get("ci_hi")
        if e["claim_kind"] == "experimental_effect" and e["series_id"] in same and lo is not None and hi is not None and (lo > 0 or hi < 0):
            return str(e["action"])
    return None


def leads(family: str, edges: Iterable[Mapping[str, Any]]) -> list[str]:
    """What moves together with this thing, the strongest first."""
    same = SAME_THING.get(family, frozenset())
    found: dict[str, float] = {}
    for e in edges:
        a, b = (_COPIES.sub("", str(e[k])) for k in ("source_id", "target_id"))
        q = e.get("bh_q")
        if q is None or q > LEAD_Q_MAX or e.get("link") in NOT_A_LEAD or (a in same) == (b in same):
            continue
        other = b if a in same else a
        found[other] = max(found.get(other, 0.0), abs(float(e["strength"])))
    return sorted(found, key=lambda x: (-found[x], x))[:LEADS_SHOWN]


def why_words(family: str, effects: Iterable[Mapping[str, Any]], edges: Optional[Iterable[Mapping[str, Any]]]) -> str:
    """``edges`` None: the leads could not be read, and that is said."""
    if cause := measured_cause(family, effects):
        return f"an experiment showed that {cause} moves this"
    if edges is None:
        return "cause not known; what moves together with it could not be read"
    with_it = leads(family, edges)
    return "cause not known" + (f"; moves together with {' and '.join(with_it)}" if with_it else "")


def separate(misses: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """In the order they settled, without those whose window overlaps one already kept: one event can settle both."""
    kept: list[Mapping[str, Any]] = []
    for m in sorted(misses, key=lambda m: (m["settled_at"], m["expectation_id"])):
        if all(m["opened_at"] >= k["deadline"] or k["opened_at"] >= m["deadline"] for k in kept):
            kept.append(m)
    return kept


def findings(results: Iterable[Mapping[str, Any]], *, effects: Sequence[Mapping[str, Any]], edges: Optional[Sequence[Mapping[str, Any]]],
             since: datetime) -> list[AgendaFindingV1]:
    """The misses to offer, oldest first. ``results``: every settled guess with the picture that did worse than usual, over all time, so that
    which three belong together never changes. ``since``: only those offered from then on are returned."""
    families: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in results:
        if r.get("claim_ids") and r["weight"] is not None and r["weight"] < 0 and counts_for_record(int(r["usual_n"]), r["weight"]):
            families[r["family"]].append(r)
    out: list[AgendaFindingV1] = []
    for family, rows in families.items():
        if measured_cause(family, effects):
            continue
        why, rows = why_words(family, effects, edges), separate(rows)
        for n in range(0, len(rows) - len(rows) % MISSES_FOR_A_THREAD, MISSES_FOR_A_THREAD):
            three = rows[n:n + MISSES_FOR_A_THREAD]
            found_at = three[-1]["settled_at"]
            if found_at < since:
                continue
            out += [_finding(r, family, why, seen=n + MISSES_FOR_A_THREAD, found_at=found_at) for r in three]
    return sorted(out, key=lambda f: (f.found_at, f.finding_id))


def _finding(r: Mapping[str, Any], family: str, why: str, *, seen: int, found_at: datetime) -> AgendaFindingV1:
    text = " ".join(str(r["item_text"]).split())
    text = text if len(text) <= ITEM_WORDS_MAX else text[:ITEM_WORDS_MAX - 1] + "…"
    happened = "it happened" if r["result"] == "happened" else "it did not happen"
    label = f"{seen} guesses about {family_words(family)} went wrong. This one: {expected(text, r['word'])}, and {happened}. {why[0].upper()}{why[1:]}."
    event, guess = f"expectation_result:{r['expectation_id']}", f"mind_expectation:{r['expectation_id']}"
    return AgendaFindingV1(
        finding_id=f"miss-{r['expectation_id']}", kind="contradiction", things=[family_ref(family), event],
        evidence_refs=[event, *([f"act:{r['act_id']}"] if r.get("act_id") else [])], upstream=guess, source_keys=[guess],
        linked_refs=[], hub_things=[], chain_id="misses-" + hashlib.sha256(family.encode()).hexdigest()[:16], started_by_prime=False,
        names_prime_act=None, measure=float(r["weight"]), measure_json={"family": family, "misses": seen, "orion_can_cause": bool(r.get("orion_can_cause"))},
        found_at=found_at, label=label[:LABEL_CAP], start_ref=event, domain="intention")
