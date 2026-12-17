"""Sky ref grammar: ``<kind>:<id>``. One string for anything you can click on the Inner Sky.

The kind is everything before the FIRST colon. Every stored event_id holds colons itself
(``body_binding:attention:juniper:<ts>:keepalive:<ts>``), so the id is never split further.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

REF_KINDS = ("experience", "cite", "corr", "organ", "service", "link", "arc", "review_brief", "rb",
             "personality_choice")
MAX_ID_CHARS = 400
# No backslash: the dig path renders ids into psql text, and ReadOnlyPsql refuses any backslash (meta commands).
_ID_RE = re.compile(r"[^\s\x00-\x1f\x7f\\]{1,%d}" % MAX_ID_CHARS)
_KIND_HEAD_RE = re.compile(r"[a-z][a-z0-9_]*")
_REVIEW_BRIEF_ID_RE = re.compile(r"rb:\d+:[0-9a-f]{10}")
# The day letter cites ``[rb:<pr>:<hex>]``. That string is the brief id with the kind already in it.
_RB_ID_RE = re.compile(r"\d+:[0-9a-f]{10}")


class SkyRefError(ValueError):
    """Not a sky ref at all (no prefix, unknown prefix, empty id). The route answers 400."""


class SkyRefUnknown(LookupError):
    """A known prefix, but the id has no known shape (an experience kind no adapter emits, an organ not in
    the registry, a link without an arrow). The route answers 404."""


@dataclass(frozen=True)
class SkyRef:
    kind: str
    id: str

    def __str__(self) -> str:
        return f"{self.kind}:{self.id}"

    @property
    def link_ends(self) -> tuple[str, str]:
        a, _, b = self.id.partition("->")
        return a, b


def parse_sky_ref(text: str) -> SkyRef:
    raw = (text or "").strip()
    kind, sep, rid = raw.partition(":")
    if not sep:
        raise SkyRefError("a sky ref is <kind>:<id>, for example experience:gpu_wait:006ff733")
    if kind not in REF_KINDS:
        raise SkyRefError(f"unknown sky ref prefix {kind!r}; known: {', '.join(REF_KINDS)}")
    if not _ID_RE.fullmatch(rid):
        raise SkyRefError(f"{kind}: the id is empty, has spaces, control characters or a backslash, or is over {MAX_ID_CHARS} chars")
    return SkyRef(kind, rid)


def check_shape(ref: SkyRef, *, experience_kinds: Iterable[str], organs: Iterable[str]) -> None:
    """Raise SkyRefUnknown when the id cannot name anything of this kind. Never touches the database."""
    if ref.kind == "experience":
        head, sep, rest = ref.id.partition(":")
        if not sep or not rest or not _KIND_HEAD_RE.fullmatch(head):
            raise SkyRefUnknown(f"experience ids are <source_kind>:<ref>, got {ref.id!r}")
        if head not in set(experience_kinds):
            raise SkyRefUnknown(f"no experience kind {head!r}")
    elif ref.kind == "organ":
        if ref.id not in set(organs):
            raise SkyRefUnknown(f"no organ {ref.id!r} in config/integration/organs.yaml")
    elif ref.kind == "review_brief":
        if not _REVIEW_BRIEF_ID_RE.fullmatch(ref.id):
            raise SkyRefUnknown(f"review brief ids are rb:<pr>:<10 hex>, got {ref.id!r}")
    elif ref.kind == "rb":
        if not _RB_ID_RE.fullmatch(ref.id):
            raise SkyRefUnknown(f"review brief cites are rb:<pr>:<10 hex>, got rb:{ref.id!r}")
    elif ref.kind == "link":
        a, b = ref.link_ends
        if "->" not in ref.id or not a or not b:
            raise SkyRefUnknown(f"link ids are <from>-><to>, got {ref.id!r}")
