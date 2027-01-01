"""Last known words: what Orion's beliefs, findings and concepts said when Hub last read them, and what changed since.

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d. Everything here is a read or a comparison. Hub does the writing
(services/orion-hub/scripts/mind_changes.py).

- A change is new words, closed, opened again, gone from the graph, or back in it. A move in confidence alone is not one.
- A node read for the first time gives no change. A node with no id is not read at all.
- A read that failed, or that filled the row limit, is no read (``None``): it has no order, so what is missing from it says nothing.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.curiosity.value import valid_confidence
from orion.curiosity.worldview import (
    CLOSED_STATUSES,
    LABEL_CONCEPT,
    LABEL_FINDING,
    LABEL_PRIOR,
    WorldviewReader,
    WorldviewUnavailable,
    _as_int,
    flat_text,
)

logger = logging.getLogger("orion.curiosity.last_words")

#: label -> (its own id property, the properties a sentence can stand in, first choice first).
LABELS: dict[str, tuple[str, tuple[str, ...]]] = {
    LABEL_PRIOR: ("prior_id", ("claim", "statement", "text", "claim_text", "line")),
    LABEL_FINDING: ("finding_id", ("text", "claim", "summary", "finding", "statement", "note", "title", "observation", "description")),
    LABEL_CONCEPT: ("concept_id", ("note", "definition", "text", "claim", "name")),
}
#: FalkorDB cuts every answer at RESULTSET_SIZE (10000) rows without saying so.
READ_LIMIT = 10_000
NEAR_LIMIT = 0.8  # of READ_LIMIT: from here each read warns, long before one is cut
GONE = "gone"


def node_key(label: str, node_id: str) -> str:
    """``prior:<id>``: the same key an answer's ``about_ref`` has."""
    return f"{label.lower()}:{node_id}"


def label_of(key: str) -> Optional[str]:
    kind = str(key or "").partition(":")[0]
    return next((label for label in LABELS if label.lower() == kind), None)


def words_sha(words: Optional[str]) -> Optional[str]:
    """Spaces and line breaks alone are no change."""
    return hashlib.sha256(" ".join(words.split()).encode()).hexdigest()[:32] if words else None


def is_closed(status: Optional[str]) -> bool:
    return str(status or "") in CLOSED_STATUSES


@dataclass(frozen=True)
class NodeNow:
    label: str
    node_id: str
    sentences: Mapping[str, str]  # property -> its text, only those that hold one
    confidence: Optional[float] = None
    status: Optional[str] = None
    times_tested: Optional[int] = None
    run_id: Optional[str] = None
    last_run_id: Optional[str] = None
    rank: tuple = field(default=(), compare=False)

    @property
    def key(self) -> str:
        return node_key(self.label, self.node_id)

    def words(self, prefer: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        """(the sentence, its property). ``prefer``: where it stood last time, so a second property beside it is not a change."""
        order = LABELS[self.label][1]
        for prop in ((prefer,) if prefer else ()) + order:
            if prop in self.sentences:
                return self.sentences[prop], prop
        return None, None


def nodes_cypher(label: str) -> str:
    id_prop, sentences = LABELS[label]
    props = (id_prop, "id", *sentences, "confidence", "status", "times_tested", "last_tested_at", "written_at", "run_id", "last_run_id")
    return f"MATCH (n:{label}) RETURN id(n) AS graph_id, " + ", ".join(f"n.{p} AS {p}" for p in props) + f" LIMIT {READ_LIMIT}"


def _node(label: str, row: Mapping[str, Any]) -> Optional[NodeNow]:
    id_prop, props = LABELS[label]
    node_id = flat_text(row.get(id_prop)).strip() or flat_text(row.get("id")).strip()
    if not node_id:
        return None
    tested = _as_int(row.get("times_tested")) if label == LABEL_PRIOR else None
    return NodeNow(
        label=label, node_id=node_id, sentences={p: t for p in props if (t := flat_text(row.get(p)).replace("\x00", "").strip())},
        confidence=valid_confidence(row.get("confidence")), status=flat_text(row.get("status")).strip().lower() or None, times_tested=tested,
        run_id=flat_text(row.get("run_id")).strip() or None, last_run_id=flat_text(row.get("last_run_id")).strip() or None,
        # One id on two nodes: the copy Orion is shown (Prior.fork_rank), then the newer one. The same graph always gives the same copy.
        rank=(tested or 0, flat_text(row.get("last_tested_at")), flat_text(row.get("written_at")), _as_int(row.get("graph_id"))),
    )


def read_nodes(reader: WorldviewReader) -> Optional[dict[str, NodeNow]]:
    """Every belief, finding and concept with an id. None when any part of the read failed or was cut. Sync: call it in a thread."""
    found: dict[str, NodeNow] = {}
    for label in LABELS:
        try:
            rows = reader.query(nodes_cypher(label))
        except WorldviewUnavailable as exc:
            logger.warning("last_words_unreadable label=%s err=%s", label, str(exc)[:200])
            return None
        if len(rows) >= READ_LIMIT:
            logger.warning("last_words_read_cut label=%s rows=%s: nothing is compared until this read is split", label, len(rows))
            return None
        if len(rows) >= NEAR_LIMIT * READ_LIMIT:
            logger.warning("last_words_read_near_limit label=%s rows=%s limit=%s: split this read before it is cut", label, len(rows), READ_LIMIT)
        without_id = 0
        for row in rows:
            node = _node(label, row)
            without_id += node is None
            if node is not None and (node.key not in found or node.rank > found[node.key].rank):
                found[node.key] = node
        if without_id:
            logger.info("last_words_without_id label=%s nodes=%s: a change in these is not seen", label, without_id)
    return found


@dataclass(frozen=True)
class Change:
    kind: str  # words, closed, reopened, gone or returned
    old_words: Optional[str]
    new_words: Optional[str]
    old_status: Optional[str]
    new_status: Optional[str]


def last_row(node: NodeNow, stored: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The row to keep for this node. A sentence that is gone from the node keeps its last words: they are what a later change is from."""
    words, prop = node.words(stored["words_property"] if stored else None)
    if words is None and stored:
        words, prop = stored["words"], stored["words_property"]
    return {
        "node_key": node.key, "label": node.label, "node_id": node.node_id, "words": words, "words_property": prop, "words_sha": words_sha(words),
        "confidence": node.confidence, "status": node.status, "times_tested": node.times_tested, "run_id": node.run_id,
        "last_run_id": node.last_run_id,
    }


def change_between(stored: Mapping[str, Any], row: Mapping[str, Any]) -> Optional[Change]:
    if stored.get("gone_at") is not None:
        return Change("returned", stored["words"], row["words"], stored["status"], row["status"])
    was, now = is_closed(stored["status"]), is_closed(row["status"])
    if was != now:
        kind = "closed" if now else "reopened"
    elif stored["words_sha"] != row["words_sha"]:
        kind = "words"
    else:
        return None
    return Change(kind, stored["words"], row["words"], stored["status"], row["status"])


def change_id(key: str, stored: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """The same change found twice is one row."""
    was = GONE if stored.get("gone_at") is not None else stored["status"]
    parts = (key, stored["words_sha"], row["words_sha"], was, row["status"], stored["seen_at"].isoformat())
    return "mc_" + hashlib.sha256("|".join(str(p or "") for p in parts).encode()).hexdigest()[:24]


def gone_from(stored: Mapping[str, Any]) -> tuple[NodeNow, dict[str, Any], Change]:
    """A node that was there at the last read and is not now. Its last words stay in the row."""
    node = NodeNow(label=stored["label"], node_id=stored["node_id"], sentences={}, times_tested=stored["times_tested"])
    return node, {"words_sha": None, "status": GONE}, Change(GONE, stored["words"], None, stored["status"], None)


def emptied(stored: Iterable[Mapping[str, Any]], nodes: Mapping[str, NodeNow]) -> list[str]:
    """Labels that held something at the last read and hold nothing now: a graph that is being rebuilt, not a mind that let go of all of it."""
    return sorted({r["label"] for r in stored if r["gone_at"] is None} - {n.label for n in nodes.values()})


@dataclass(frozen=True)
class Turn:
    """One turn that could write to the graph. ``run_id`` is None for a turn that is no curiosity run. ``ended_at`` None: still open."""

    turn_id: str
    run_id: Optional[str]
    started_at: datetime
    ended_at: Optional[datetime] = None


def run_behind(
    node: NodeNow, stored: Mapping[str, Any], turns: Iterable[Turn], *, between_from: datetime, between_to: datetime, watching_since: datetime,
) -> Optional[str]:
    """The run that changed it, or None: an unknown hand. A run is named when the node carries its id (a stamp
    that is new, or that of a run still open), or when it was open all the time
    and nothing else was. ``watching_since``: before it, nobody kept a list of turns."""
    there: Sequence[Turn] = [t for t in turns if t.started_at <= between_to and (t.ended_at is None or t.ended_at >= between_from)]
    carried = node.last_run_id or node.run_id
    # Of the runs, only one that is still open: a run that is over was compared at its end, and its old stamp stays on the node.
    if carried and (carried in {t.run_id for t in there if t.ended_at is None} or (node.last_run_id and node.last_run_id != stored["last_run_id"])):
        return carried
    if watching_since <= between_from and len(there) == 1 and there[0].started_at <= between_from and there[0].ended_at is None:
        return there[0].run_id
    return None
