"""Former-name update for the Arturo Sol → el Coco rename (Epic 2).

The four 2026-11-08 event rows stay events. Each gets a successor statement that
keeps the story and marks the old name former. ``apply_link`` (relation
``update``) retires the prior-name row: past-tense reads still reach it, live
recall and ``page:juniper`` do not serve it as a current peer.

This is not a blank supersede (that would drop the adoption) and not a new
column. The rename row itself is left active: it is the record that the two
names are one dog. One ``supersedes_memory_id`` pointer cannot cover four
events, so each event gets its own successor.

Ids and the rename moment are the live rows named in
``docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md``.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.memory.episode.supersede import SUPERSEDE_NAMESPACE

ACTOR = "memory.arturo_rename_alias"
CHECK_VERSION = "rename_alias.v1"
CURRENT_NAME = "el Coco"
FORMER_FULL = "Arturo Sol"
FORMER_SHORT = "Arturo"
REASON = "former name Arturo Sol aliased to el Coco; event kept"

# UTC created_at of the rename row is 2026-11-27; occurred_at is the evening before (PT).
RENAME_MEMORY_ID = "bf26841e-3208-5837-8459-00a849c4e6ad"

# adoption / crate / nap / follow_up, all occurred 2026-11-08, all still active on the evidence read.
EVENT_ROWS: dict[str, str] = {
    "ec39f0db-f7f7-50a5-be04-901c208900a6": "adoption",
    "7247d2c9-2905-515d-8392-bf8496043208": "crate",
    "71a74d69-4b27-5279-bf5f-9534286ed196": "nap",
    "e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01": "follow_up",
}
EVENT_PURPOSE = {
    "adoption": "happened",
    "crate": "happened",
    "nap": "happened",
    "follow_up": "follow_up",
}

_FORMERLY_SPAN = re.compile(r"\(formerly [^)]*\)", re.IGNORECASE)
_FORMERLY_NAMED = re.compile(r"formerly named [^,.;]+", re.IGNORECASE)
# "the name Arturo" is the word, not a second dog. "named Arturo" (a living dog) does not match.
_NAME_AS_WORD = re.compile(r"\bthe name Arturo(?: Sol)?\b", re.IGNORECASE)
_SAME_DOG = re.compile(r"\bsame dog\b", re.IGNORECASE)
# A rename distilled as the dog ending. "is no more" on any other sentence does not match.
_RENAME_NOT_DEATH = re.compile(
    r"\bthe dog formerly named Arturo Sol is no more, and he has been renamed\b",
    re.IGNORECASE,
)


class PlanError(ValueError):
    """The live rows are not the four events plus the rename row this pass knows."""


@dataclass(frozen=True)
class RenamePair:
    old_id: str
    new_id: str
    label: str
    purpose: str
    before: str
    after: str
    allow_purpose: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "old_id": self.old_id,
            "new_id": self.new_id,
            "label": self.label,
            "purpose": self.purpose,
            "before": self.before,
            "after": self.after,
            "relation": "update",
            "allow_purpose": self.allow_purpose,
            "check_version": CHECK_VERSION,
            "path": "operator",
            "reason": REASON,
        }


def successor_memory_id(old_id: str, current: str = CURRENT_NAME) -> str:
    """Stable id so a second apply finds the same successor and writes nothing twice."""
    return str(uuid.uuid5(SUPERSEDE_NAMESPACE, f"former-name|{old_id}|{current}"))


def _sub_outside_former_spans(text: str, pattern: str, replacement: str) -> str:
    parts: list[str] = []
    idx = 0
    for span in _FORMERLY_SPAN.finditer(text):
        parts.append(re.sub(pattern, replacement, text[idx:span.start()], flags=re.IGNORECASE))
        parts.append(span.group(0))
        idx = span.end()
    parts.append(re.sub(pattern, replacement, text[idx:], flags=re.IGNORECASE))
    return "".join(parts)


def alias_former_name(statement: str, *, current: str = CURRENT_NAME,
                      former_full: str = FORMER_FULL, former_short: str = FORMER_SHORT) -> str:
    """Replace a living former name with ``current (formerly …)``.

    Longer form first, so "Arturo Sol" does not become "el Coco (formerly Arturo) Sol".
    Text already inside "(formerly …)" is left alone, so a second pass is a no-op.
    """
    text = " ".join(str(statement or "").split())
    text = _sub_outside_former_spans(
        text, rf"\b{re.escape(former_full)}\b", f"{current} (formerly {former_full})")
    text = _sub_outside_former_spans(
        text, rf"\b{re.escape(former_short)}\b", f"{current} (formerly {former_short})")
    return text


def _name_residue(statement: str, *, current: str = CURRENT_NAME,
                  former_full: str = FORMER_FULL, former_short: str = FORMER_SHORT) -> str:
    """The statement with the name span removed, so a rename can be checked to have kept the event."""
    text = statement
    text = text.replace(f"{current} (formerly {former_full})", "")
    text = text.replace(f"{current} (formerly {former_short})", "")
    text = re.sub(rf"\b{re.escape(former_full)}\b", "", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b{re.escape(former_short)}\b", "", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def restate_rename_not_death(statement: str) -> str:
    """Drop "is no more" when the sentence is a rename, not a death.

    The live distill said the dog formerly named Arturo Sol "is no more, and he
    has been renamed el Coco." Read cold, the dog died. The name changed.
    A second pass is a no-op. Any other "is no more" stays.
    """
    text = " ".join(str(statement or "").split())
    return _RENAME_NOT_DEATH.sub("the dog formerly named Arturo Sol has been renamed", text)


def unmarked_former_name(statement: str, *, former_full: str = FORMER_FULL,
                         former_short: str = FORMER_SHORT) -> bool:
    """True when the former name is still spoken as a living name.

    A "(formerly …)" span, a "formerly named …" phrase, "the name Arturo"
    (the word, as in asking whether he turned around for it), and the rename
    sentence ("the same dog") do not count. Those are the alias, not a second dog.
    "named Arturo" still counts: that is a living dog.
    """
    text = _FORMERLY_SPAN.sub(" ", str(statement or ""))
    text = _FORMERLY_NAMED.sub(" ", text)
    text = _NAME_AS_WORD.sub(" ", text)
    if _SAME_DOG.search(text):
        text = re.sub(rf"\b{re.escape(former_full)}\b", " ", text, flags=re.IGNORECASE)
        text = re.sub(rf"\b{re.escape(former_short)}\b", " ", text, flags=re.IGNORECASE)
    return re.search(rf"\b{re.escape(former_short)}\b", text, flags=re.IGNORECASE) is not None


def two_living_name_peers(statements: Iterable[str], *, current: str = CURRENT_NAME,
                          former_short: str = FORMER_SHORT) -> bool:
    """True when one active statement still uses the former name as living and another uses the current name."""
    rows = [str(s) for s in statements if str(s or "").strip()]
    unmarked = any(unmarked_former_name(s, former_short=former_short) for s in rows)
    has_current = any(re.search(rf"\b{re.escape(current)}\b", s, flags=re.IGNORECASE) for s in rows)
    return unmarked and has_current


def page_juniper_statements(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Statements ``page:juniper`` would read.

    Same gates as ``EPISODE_MEMORY_SQL`` in ``orion/memory/pages/juniper.py``: ``status = active``,
    ``confirmation_state <> 'rejected'`` (a missing state does not pass, matching ``<>``), and
    ``EPISODE_SCOPE_SQL`` (``about_juniper``, or ``happened`` whose text names Juniper).
    """
    out: list[str] = []
    for row in rows:
        if str(row.get("status") or "active") != "active":
            continue
        state = row.get("confirmation_state")
        if state is None or str(state) == "rejected":
            continue
        statement = " ".join(str(row.get("statement") or "").split())
        if not statement:
            continue
        purpose = str(row.get("purpose") or "")
        if purpose == "about_juniper" or (purpose == "happened" and "juniper" in statement.lower()):
            out.append(statement)
    return out


def _norm_statement(value: Any) -> str:
    return " ".join(str(value or "").split())


def _as_dt(value: Any) -> Optional[datetime]:
    return value if isinstance(value, datetime) else None


def event_time(row: Mapping[str, Any]) -> Optional[datetime]:
    """When the event happened. A successor keeps this time.

    The rename moment is not this time. ``apply_link`` writes it as ``invalid_at`` on the
    prior-name row, then the script puts this time back on the successor.
    """
    return _as_dt(row.get("occurred_at")) or _as_dt(row.get("created_at"))


def unexpected_living_arturo(rows: Iterable[Mapping[str, Any]], *,
                             known_ids: Iterable[str] = ()) -> list[dict[str, str]]:
    """Active rows outside ``known_ids`` that still speak the former name as a living name.

    Not limited to one calendar day. A "(formerly …)" span, "the name Arturo" (the word),
    and the same-dog sentence are the alias, so they are not unexpected. ``known_ids`` is
    the rename row, the four events, and their successors.
    """
    known = {str(i) for i in known_ids}
    out: list[dict[str, str]] = []
    for row in rows:
        mid = str(row.get("memory_id") or "")
        if not mid or mid in known:
            continue
        if str(row.get("status") or "active") != "active":
            continue
        statement = " ".join(str(row.get("statement") or "").split())
        if unmarked_former_name(statement):
            out.append({"memory_id": mid, "purpose": str(row.get("purpose") or ""), "statement": statement})
    return out


@dataclass(frozen=True)
class ArturoPlan:
    pending: tuple[RenamePair, ...]
    done: tuple[RenamePair, ...]
    rename_id: str
    rename_statement: str
    rename_at: datetime

    @property
    def pairs(self) -> tuple[RenamePair, ...]:
        return self.pending + self.done

    @property
    def kept_event(self) -> bool:
        return bool(self.pairs) and all(
            _name_residue(p.before) == _name_residue(p.after) and p.before != p.after for p in self.pairs)


def plan_arturo_pairs(rows: Sequence[Mapping[str, Any]]) -> ArturoPlan:
    """Build the four update pairs from the loaded rows. Refuses a different shape.

    ``rows`` must include the rename row and the four event rows (by id). Extra
    rows are ignored here; the script refuses any other active row that still
    uses Arturo as a living name, on any date, before it calls this.
    """
    by_id = {str(r["memory_id"]): r for r in rows}
    missing = [mid for mid in (RENAME_MEMORY_ID, *EVENT_ROWS) if mid not in by_id]
    if missing:
        raise PlanError(f"missing rows: {', '.join(missing)}")
    rename = by_id[RENAME_MEMORY_ID]
    if str(rename.get("status") or "") != "active":
        raise PlanError(f"rename row {RENAME_MEMORY_ID} is {rename.get('status')}, not active")
    rename_statement = _norm_statement(rename.get("statement"))
    if not _SAME_DOG.search(rename_statement):
        raise PlanError("rename row does not say the two names are the same dog")
    if not re.search(r"el coco", rename_statement, flags=re.IGNORECASE):
        raise PlanError("rename row does not name el Coco")
    rename_at = event_time(rename)
    if rename_at is None:
        raise PlanError("rename row has no time, so an update cannot place invalid_at")
    pending: list[RenamePair] = []
    done: list[RenamePair] = []
    for mid, label in EVENT_ROWS.items():
        row = by_id[mid]
        purpose = str(row.get("purpose") or "")
        if purpose != EVENT_PURPOSE[label]:
            raise PlanError(f"{label} row {mid} purpose is {purpose}, expected {EVENT_PURPOSE[label]}")
        new_id = successor_memory_id(mid)
        successor = by_id.get(new_id)
        before = _norm_statement(row.get("statement"))
        after = alias_former_name(before)
        if after == before or _name_residue(before) != _name_residue(after):
            raise PlanError(f"{label} row {mid} alias would change the event, not only the name")
        pair = RenamePair(
            old_id=mid, new_id=new_id, label=label, purpose=purpose,
            before=before, after=after, allow_purpose=purpose == "follow_up")
        status = str(row.get("status") or "")
        if _already_linked(row, successor, new_id, after):
            done.append(pair)
            continue
        state = str(row.get("confirmation_state") or "")
        # auto only. A Juniper-confirmed row stays (her word outranks this pass). The successor
        # copies auto, which is a state apply_link accepts on the new side.
        if state != "auto":
            raise PlanError(
                f"{label} row {mid} confirmation_state is {state}; this pass only retires auto rows")
        if status != "active":
            raise PlanError(f"{label} row {mid} status is {status}, not an update link to its successor")
        if not unmarked_former_name(before):
            raise PlanError(f"{label} row {mid} does not still use Arturo as a living name")
        old_start = event_time(row)
        if old_start is None or rename_at <= old_start:
            raise PlanError(f"{label} row {mid} is not older than the rename, so update would hide history")
        pending.append(pair)
    plan = ArturoPlan(pending=tuple(pending), done=tuple(done), rename_id=RENAME_MEMORY_ID,
                      rename_statement=rename_statement, rename_at=rename_at)
    if not plan.kept_event:
        raise PlanError("alias did not keep the event text")
    return plan


def _already_linked(old: Mapping[str, Any], successor: Optional[Mapping[str, Any]],
                    new_id: str, after: str) -> bool:
    """True when this event was already retired by its former-name successor."""
    if str(old.get("status") or "") != "superseded":
        return False
    if str(old.get("invalid_reason") or "") != "update":
        return False
    if str(old.get("invalidated_by") or "") != new_id:
        return False
    if successor is None:
        return False
    return (str(successor.get("status") or "") == "active"
            and str(successor.get("supersedes_memory_id") or "") == str(old.get("memory_id"))
            and _norm_statement(successor.get("statement")) == after)


def fold_inputs_two_dogs(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the rows ``page:juniper`` would read still hold two living dog-name peers."""
    return two_living_name_peers(page_juniper_statements(rows))
