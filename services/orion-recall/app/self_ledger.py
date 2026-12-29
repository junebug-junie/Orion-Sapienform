"""Recall reads Orion's self ledgers (issue #4546; Juniper opened the partition gate).

The FIFTH named exception to ``tests/test_organ_names_partition.py``, and the first that
lets recall read. Named ledgers only: this module lists every file it may open. It does
not glob ``self/``. Read-only. A query that shares no content word with a live line
returns nothing, so a normal chat turn does not receive every hop.

Cite/read, not a dump: each hit is one capped line with the ledger name, the record id,
and the date it was written. Body and gap snapshots cite counts; a gap's own text is
included only when the query matches that gap. Recall never writes these files.

The design kept this gate as the partition allowlist, not a config flag
(``docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md``). Opening it is this
named reader. ``RECALL_SELF_LEDGER_DIR`` is the directory path, not an on/off switch.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from orion.body_atlas import claims, field_notes, names, organ_ids, portrait, reminiscence as rm
from orion.body_atlas import capacities, review_briefs

logger = logging.getLogger("orion-recall.self_ledger")

SOURCE = "self_ledger"
HEADER = "[Self ledger lines that fit this turn -- stored text, not re-checked, ledger, record id, date written]"
LINE_MAX_CHARS = 240
DEFAULT_MAX_LINES = 3
MIN_TOKEN_CHARS = 4

# Every file this reader may open. A new ledger needs a new name here and a partition-test
# line; a silent glob of the directory is refused by the tests.
NAMED_LEDGERS: tuple[str, ...] = (
    "organ_names.jsonl",
    "organ_ids.jsonl",
    "capacity_claims.jsonl",
    "capacities.jsonl",
    "portrait.jsonl",
    "pr_field_notes.jsonl",
    "pr_review_briefs.jsonl",
    "reminiscence.jsonl",
    "reminiscence_body.jsonl",
    "reminiscence_gaps.jsonl",
)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_:-]{2,}", re.I)
# Retrieval stop words only: they keep a query of "what did I" from matching every line.
_STOP = frozenset({
    "that", "this", "with", "from", "have", "what", "when", "were", "been", "they",
    "them", "then", "than", "your", "you", "the", "and", "for", "are", "was", "did",
    "does", "about", "into", "just", "like", "over", "also", "some", "more", "will",
})


@dataclass(frozen=True)
class Cite:
    ledger: str
    record_id: str
    written: str
    text: str
    score: float


@dataclass
class SelfLedgerRecall:
    lines: list[str] = field(default_factory=list)
    chosen: list[Cite] = field(default_factory=list)
    rendered: str = ""
    debug: dict[str, Any] = field(default_factory=dict)


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text or "") if t.lower() not in _STOP and len(t) >= MIN_TOKEN_CHARS}


def _cap(text: str, n: int = LINE_MAX_CHARS) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= n:
        return text
    return text[: n - 1].rstrip() + "…"


def _snippet(text: str, query_toks: set[str], n: int = LINE_MAX_CHARS) -> str:
    """The capped text, moved to the first matched word when the plain cap would cut it off.
    Without this a long line was cited with none of the words that chose it on show."""
    text = " ".join(str(text or "").split())
    first = next((m.start() for m in _TOKEN.finditer(text) if m.group().lower() in query_toks), None)
    if first is None or query_toks & _tokens(_cap(text, n)):
        return _cap(text, n)
    # The max() covers a match deep inside one long unbroken string, such as a URL.
    start = max(text.rfind(" ", 0, max(1, first - n // 3)) + 1, first - n // 2)
    return "…" + _cap(text[start:], n - 1)


def _day(at: str | None) -> str:
    raw = str(at or "")
    return raw[:10] if len(raw) >= 10 else raw


def _latest_by(records: Iterable[Any], key, when) -> list[Any]:
    latest: dict[Any, Any] = {}
    for rec in records:
        k = key(rec)
        prev = latest.get(k)
        if prev is None or str(when(rec)) >= str(when(prev)):
            latest[k] = rec
    return list(latest.values())


def _score(query_toks: set[str], text: str) -> float:
    if not query_toks:
        return 0.0
    hit = query_toks & _tokens(text)
    if not hit:
        return 0.0
    return len(hit) / len(query_toks)


def _cite(ledger: str, record_id: str, written: str, text: str, query_toks: set[str]) -> Cite | None:
    blob = f"{record_id} {text}"
    score = _score(query_toks, blob)
    if score <= 0:
        return None
    return Cite(ledger=ledger, record_id=record_id, written=_day(written), text=_snippet(text, query_toks), score=score)


def _load_cites(self_dir: Path, query_toks: set[str]) -> tuple[list[Cite], dict[str, int]]:
    skipped: dict[str, int] = {}
    out: list[Cite] = []

    def add(cite: Cite | None) -> None:
        nonlocal out
        if cite is not None:
            out = [*out, cite]

    names_path = self_dir / "organ_names.jsonl"
    recs, skip = names.load(names_path)
    skipped["organ_names.jsonl"] = skip
    replaced = {oid for rec in recs for oid in rec.replaces}
    live_names = [r for r in _latest_by(recs, lambda r: r.organ_id, lambda r: r.named_at) if r.organ_id not in replaced]
    for rec in live_names:
        add(_cite("organ_names", rec.organ_id, rec.named_at, f"{rec.name}: {rec.because}", query_toks))

    ids_path = self_dir / "organ_ids.jsonl"
    recs, skip = organ_ids.load(ids_path)
    skipped["organ_ids.jsonl"] = skip
    for rec in _latest_by(recs, lambda r: r.organ_id, lambda r: r.as_of):
        add(_cite("organ_ids", rec.organ_id, rec.as_of, f"{len(rec.members)} parts", query_toks))

    claims_path = self_dir / "capacity_claims.jsonl"
    recs, skip = claims.load_ledger(claims_path, capacities.CapacityClaimV1)
    skipped["capacity_claims.jsonl"] = skip
    for rec in capacities.active_claims(recs).values():
        add(_cite("capacity_claims", f"{rec.part_id}:{rec.role}", rec.at, f"{rec.kind} {rec.role}: {rec.because}", query_toks))

    caps_path = self_dir / "capacities.jsonl"
    recs, skip = claims.load_ledger(caps_path, capacities.CapacityV1)
    skipped["capacities.jsonl"] = skip
    for rec in _latest_by(recs, lambda r: r.cap_id, lambda r: r.at):
        add(_cite("capacities", rec.cap_id, rec.at, rec.sentence, query_toks))

    portrait_path = self_dir / "portrait.jsonl"
    recs, skip = claims.load_ledger(portrait_path, portrait.PortraitLineV1)
    skipped["portrait.jsonl"] = skip
    for rec in portrait.latest(recs).values():
        add(_cite("portrait", rec.subject, rec.at, rec.sentence, query_toks))

    notes_path = self_dir / "pr_field_notes.jsonl"
    recs, skip = field_notes.load(notes_path)
    skipped["pr_field_notes.jsonl"] = skip
    for rec in field_notes.live(recs).values():
        body = rec.note if rec.note else f"code record: {rec.title}"
        add(_cite("pr_field_notes", rec.note_id, rec.written_at, f"PR {rec.pr_number}: {body}", query_toks))

    briefs_path = self_dir / "pr_review_briefs.jsonl"
    recs, skip = review_briefs.load(briefs_path)
    skipped["pr_review_briefs.jsonl"] = skip
    for rec in review_briefs.live(recs).values():
        if not rec.impact:
            continue
        add(_cite("pr_review_briefs", rec.brief_id, rec.written_at, f"PR {rec.pr_number}: {rec.impact}", query_toks))

    hops_path = self_dir / rm.LEDGER_FILE
    recs, skip = rm.load(hops_path)
    skipped["reminiscence.jsonl"] = skip
    for rec in rm.live(recs).values():
        add(_cite("reminiscence", rec.hop_id, rec.written_at,
                  f"{rec.hop} {rec.period_start}..{rec.period_end}: {rec.note}", query_toks))

    bodies_path = self_dir / rm.BODY_FILE
    recs, skip = rm.load_bodies(bodies_path)
    skipped["reminiscence_body.jsonl"] = skip
    for rec in _latest_by(recs, lambda r: r.episode, lambda r: r.taken_at):
        add(_cite("reminiscence_body", rec.episode, rec.taken_at,
                  f"body snapshot: {len(rec.parts)} parts, {len(rec.organs)} organs", query_toks))

    gaps_path = self_dir / rm.GAPS_FILE
    recs, skip = rm.load_gaps(gaps_path)
    skipped["reminiscence_gaps.jsonl"] = skip
    for rec in _latest_by(recs, lambda r: r.episode, lambda r: r.taken_at):
        add(_cite("reminiscence_gaps", rec.episode, rec.taken_at,
                  f"gap snapshot: {len(rec.gaps)} gaps", query_toks))
    # Every night's snapshot repeats the gaps still open, so one gap could fill all the slots.
    # Cite each gap once, from the newest snapshot that holds it.
    pairs = [(rec, gap) for rec in recs for gap in rec.gaps]
    for rec, gap in _latest_by(pairs, lambda p: p[1].gap_id, lambda p: p[0].taken_at):
        add(_cite("reminiscence_gaps", f"{rec.episode}:{gap.gap_id}", rec.taken_at, gap.text, query_toks))

    return out, skipped


def recall_cites(query_text: str, *, self_dir: str | Path, max_lines: int = DEFAULT_MAX_LINES) -> SelfLedgerRecall:
    """Live ledger lines whose text shares a content word with ``query_text``. Empty is a valid answer."""
    query_toks = _tokens(query_text)
    debug: dict[str, Any] = {"ledgers": list(NAMED_LEDGERS), "query_tokens": len(query_toks)}
    if int(max_lines) <= 0:
        debug["skipped"] = "max_lines_zero"
        return SelfLedgerRecall(debug=debug)
    if not query_toks:
        debug["skipped"] = "no_content_tokens"
        return SelfLedgerRecall(debug=debug)
    root = Path(self_dir)
    if not root.is_dir():
        debug["skipped"] = "missing_dir"
        logger.warning("self_ledger_dir_missing dir=%s", root)
        return SelfLedgerRecall(debug=debug)
    try:
        cites, skipped = _load_cites(root, query_toks)
    except (OSError, ValueError) as exc:
        debug["skipped"] = f"unreadable:{type(exc).__name__}"
        logger.warning("self_ledger_unreadable dir=%s", root, exc_info=True)
        return SelfLedgerRecall(debug=debug)
    cites.sort(key=lambda c: (c.score, c.written, c.record_id), reverse=True)
    chosen = cites[: int(max_lines)]
    lines = [render_line(c) for c in chosen]
    rendered = (HEADER + "\n" + "\n".join(lines)) if lines else ""
    debug.update({
        "skipped_lines": skipped,
        "matched": len(cites),
        "injected_ids": [c.record_id for c in chosen],
        "injected": len(chosen),
    })
    return SelfLedgerRecall(lines=lines, chosen=chosen, rendered=rendered, debug=debug)


def render_line(cite: Cite) -> str:
    return f"- (stored, not re-checked · {cite.ledger} · {cite.record_id} · {cite.written}) {cite.text}"


def items_for(chosen: list[Cite]) -> list[dict[str, Any]]:
    """MemoryItemV1 kwargs. Ids land in recall_telemetry.selected_ids: the read log."""
    out = []
    for cite in chosen:
        out += [{
            "id": f"self:{cite.ledger}:{cite.record_id}",
            "source": SOURCE,
            "source_ref": cite.ledger,
            "score": round(cite.score, 4),
            "title": cite.record_id,
            "snippet": cite.text,
            "tags": [SOURCE, cite.ledger, "stored"],
        }]
    return out
