"""May a clue name people to Orion at a camera? Counted from Juniper's own checks, nothing else.

She checks past visits picked at random (``vision_belief_check``, the Hub's sitting). A clue speaks at a camera when
that clue has CHECKED visits over PEOPLE people with at most WRONG wrong, and the camera itself has CAMERA_CHECKED with at
most WRONG wrong. A camera is judged by its own numbers, so a good one cannot carry a bad one. "Can't tell" does not count.
The checks must be of the running model: a new rule starts from zero. Only finished sittings count, so no name starts while she
is still answering.

Design: docs/superpowers/specs/2026-12-24-recognize-anyone-build-contract.md
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

CHECKED, PEOPLE, CAMERA_CHECKED, WRONG, PER_PERSON = 60, 8, 20, 1, 10

CHECKS_SQL = ("SELECT k.clue, k.stream_id, k.said_label, k.true_label, k.verdict, k.model_version FROM vision_belief_check k "
              "WHERE k.source = 'belief' AND k.verdict IN ('right', 'wrong') AND k.model_version = :model "
              "AND NOT EXISTS (SELECT 1 FROM vision_belief_check o WHERE o.sitting_id = k.sitting_id AND o.verdict IS NULL) "
              "ORDER BY k.answered_at, k.check_id")

PEOPLE_SQL = "SELECT person_id, display_name, merged_into FROM person"


@dataclass(frozen=True)
class Gate:
    checked: int      # at this camera
    wrong: int
    people: int
    passed: bool
    why: str          # in words, for the page and the log


def person_key(label: str) -> str:
    return label.strip().casefold()


def kept_names(people: Iterable[Tuple[str, str, Optional[str]]]) -> Dict[str, str]:
    """casefolded name -> the name of the person Juniper merged it into ("same person as"). Rows: PEOPLE_SQL. A name somebody else
    still carries is left alone, and so is one that was merged into two different people."""
    by_id = {pid: (name.strip(), into) for pid, name, into in people}
    own = {person_key(name) for name, into in by_id.values() if into is None}
    out: Dict[str, set] = {}
    for name, into in by_id.values():
        seen = set()
        while into in by_id and into not in seen:
            seen.add(into)
            target, into = by_id[into]
            if into is None and person_key(name) not in own:
                out.setdefault(person_key(name), set()).add(target)
    return {name: next(iter(targets)) for name, targets in out.items() if len(targets) == 1}


def under_kept_names(rows: Iterable[Mapping[str, Any]], kept: Mapping[str, str], field: str = "said_label") -> List[Dict[str, Any]]:
    """The same rows, each under the name that person is kept as: two names of one person are one person to the gate and the picker.
    "No, it was B" on a card for A counts for nothing once she says A and B are one person."""
    name = lambda label: kept.get(person_key(label), label)  # noqa: E731
    return [{**r, field: name(r[field])} for r in rows
            if not (r.get("verdict") == "wrong" and r.get("true_label") and person_key(name(r["true_label"])) == person_key(name(r[field])))]


def _capped(rows: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """At most PER_PERSON right answers per person, so one regular cannot fill the count. A wrong one always stays."""
    seen: Counter = Counter()
    out = []
    for r in rows:
        if r["verdict"] == "right":
            seen[person_key(r["said_label"])] += 1
            if seen[person_key(r["said_label"])] > PER_PERSON:
                continue
        out.append(r)
    return out


def gate(checks: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, str], Gate]:
    """(clue, camera) -> may it speak there. Rows: clue, stream_id, said_label, verdict, after ``under_kept_names``."""
    rows = [r for r in checks if r.get("verdict") in ("right", "wrong")]
    out: Dict[Tuple[str, str], Gate] = {}
    for clue in sorted({r["clue"] for r in rows}):
        mine = _capped(r for r in rows if r["clue"] == clue)
        wrong, people = sum(r["verdict"] == "wrong" for r in mine), len({person_key(r["said_label"]) for r in mine})
        for cam in sorted({r["stream_id"] for r in rows if r["clue"] == clue}):
            here = _capped(r for r in rows if r["clue"] == clue and r["stream_id"] == cam)   # its own cap: order at other cameras is nothing to it
            bad = sum(r["verdict"] == "wrong" for r in here)
            short = []
            if bad > WRONG:
                short.append(f"{bad} wrong here, at most {WRONG} allowed")
            if len(here) < CAMERA_CHECKED:
                short.append(f"{len(here)} of {CAMERA_CHECKED} checks here")
            if wrong > WRONG and bad <= WRONG:
                short.append(f"{wrong} wrong over all cameras, at most {WRONG} allowed")
            if len(mine) < CHECKED:
                short.append(f"{len(mine)} of {CHECKED} checks over all cameras")
            if people < PEOPLE:
                short.append(f"{people} of {PEOPLE} people")
            out[(clue, cam)] = Gate(len(here), bad, len({person_key(r["said_label"]) for r in here}), not short, "; ".join(short) or "passed")
    return out
