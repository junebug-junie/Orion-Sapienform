"""Two things that may belong together: who proposes them, and what confirms them (issue #5157, task C11).

A matching name or a near vector only proposes. A candidate carries no strength and the working context never reads it. Rules:
docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, "When two records mean the same thing".
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional, Sequence

from orion.exploration.trail import HUB_OVER, Opened
from orion.schemas.exploration import LinkCandidateV1

NAME_MIN = 4    # a shorter name matches by accident


def slug(text: str) -> str:
    return "-" + "-".join(re.findall(r"[a-z0-9]+", str(text or "").lower())) + "-"


def names_in(text: str, names: Mapping[str, str], degree: Mapping[str, int]) -> list[str]:
    """The known things whose whole name is in the text. ``names``: ref -> name key (``person:taylor``). A hub is left out: a
    name that is in everything proposes nothing."""
    said = slug(text)
    out = []
    for ref, key in names.items():
        name = slug(key.split(":", 1)[-1])
        if len(name) - 2 >= NAME_MIN and degree.get(ref, 0) <= HUB_OVER and name in said:
            out.append(ref)
    return sorted(out)


def pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def reopens(old: LinkCandidateV1, record: str, names: Iterable[str]) -> bool:
    """A rejected candidate is checked again only when a record that check did not open names both."""
    return (old.state == "rejected" and record not in old.opened_refs and record not in (old.a_ref, old.b_ref)
            and {old.a_ref, old.b_ref} <= set(names))


def verdict(a: Opened, b: Opened) -> tuple[str, list[str], Optional[str]]:
    """(state, evidence, what joins them) once both records were opened. The records show it when one holds a stored link to the
    other, or both hold a stored link to one same thing that is not a hub. The same words are not enough."""
    def ends(x: Opened) -> set[str]:
        return {r for link in x.links for r in (link.a, link.b)} - {x.ref}

    if b.ref in ends(a) or a.ref in ends(b):
        return "confirmed", [a.ref, b.ref], "a stored link"
    degree = {**a.degree, **b.degree}
    shared = sorted(r for r in ends(a) & ends(b) if degree.get(r, 0) <= HUB_OVER)
    if shared:
        return "confirmed", [a.ref, b.ref], shared[0]
    return "rejected", [], None


def mutual_nearest(nearest: Mapping[str, Sequence[str]]) -> list[tuple[str, str]]:
    """Pairs that are each other's nearest. No distance cut to tune: a thing near to everything is the nearest of few."""
    first = {a: near[0] for a, near in nearest.items() if near}
    return sorted({pair(a, b) for a, b in first.items() if a != b and first.get(b) == a})


__all__ = ["NAME_MIN", "mutual_nearest", "names_in", "pair", "reopens", "slug", "verdict"]
