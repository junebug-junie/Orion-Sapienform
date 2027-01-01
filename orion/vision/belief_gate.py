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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

CHECKED, PEOPLE, CAMERA_CHECKED, WRONG, PER_PERSON = 60, 8, 20, 1, 10

CHECKS_SQL = ("SELECT k.clue, k.stream_id, k.said_label, k.true_label, k.verdict, k.model_version FROM vision_belief_check k "
              "WHERE k.source = 'belief' AND k.verdict IN ('right', 'wrong') AND k.model_version = :model "
              "AND NOT EXISTS (SELECT 1 FROM vision_belief_check o WHERE o.sitting_id = k.sitting_id AND o.verdict IS NULL) "
              "ORDER BY k.answered_at, k.check_id")

# The rule that puts a name to a visit by the face (orion-sql-writer app/vision_belief.py). Whoever changes the rule changes this name in the same
# change: the count starts again. The sitting offers only visits this rule decided, so no answer is spent on a rule that has ended.
FACE_RULE = "face-belief-v2"      # v1 (to 2026-12-30) also named from one small face

# How a picture joins a named group by the body: the model behind vision_crop_observation.embedding and the lines in IndividualsConfig
# (orion-sql-writer). Whoever changes one of them gives this a new name, in the same change: the count starts again, and every quiet camera
# gives body names again until Juniper finds them wrong. So measure the new rule first. BODY_RULE_SINCE is the day it
# began to run: the sitting picks no earlier visit, because a card gets the name of the rule that runs when it is picked.
BODY_RULE, BODY_RULE_SINCE = "body-join-v1", "2026-10-16"
# A visit that joined a named group by the body alone (source 'body_join'). Only checks of the running rule count (BODY_RULE); rows
# from before 2026-12-29 have no version and are of the first one. Unlike the face gate it
# does not wait for the end of a sitting: it only takes names away, and one answer taken back must not make a camera speak again.
BODY_CHECKS_SQL = ("SELECT k.stream_id, k.said_label, k.true_label, k.verdict FROM vision_belief_check k "
                   "WHERE k.source = 'body_join' AND k.verdict IN ('right', 'wrong') "
                   f"AND coalesce(k.model_version, 'body-join-v1') = '{BODY_RULE}' "
                   "ORDER BY k.answered_at, k.check_id")
BODY_WRONG, BODY_ONE_IN = 5, 5     # a camera stops giving body names at this many wrong, when more than one in five is wrong

PEOPLE_SQL = "SELECT person_id, display_name, merged_into FROM person WHERE status <> 'met'"  # 'met': opened by Orion, with no camera name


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


def body_quiet(rows: Iterable[Mapping[str, Any]]) -> Set[str]:
    """Cameras that got names from the body alone wrong too often. Rows: stream_id, verdict (BODY_CHECKS_SQL, after ``under_kept_names``).
    "Can't tell" does not count. A quiet camera makes no new body names, so it gets no new checks and does not come back by itself."""
    n: Dict[str, Counter] = {}
    for r in rows:
        n.setdefault(r["stream_id"], Counter())[r["verdict"]] += 1
    return {cam for cam, c in n.items() if c["wrong"] >= BODY_WRONG and c["wrong"] * BODY_ONE_IN > c["wrong"] + c["right"]}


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
