"""A stored ref in short, true words: what an explorer's finding is about, and what a model that picks an explorer's next step sees
(issues #5744 and #5717).

One reader for both. Code makes the words from the stored row, and the ref stays beside them (``Words``). A record with nothing to say
gives ``why`` in place of words: never its id, its kind or a guess. Nothing here is stored. A finding's words are read again each time, so a
memory that was replaced since says so.

What an event says is ``evidence_text`` of orion/understanding/evidence.py, so both readers agree on which events say something.
``LABELS_SQL`` (labels.py) is what Prime's own page reads. It is not used and not changed here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence, get_args

from orion.refs import ref_kind
from orion.schemas.temporal_self import TemporalSourceKind
from orion.temporal_self.now import HELD_FROM_READERS, SHADOW_NOW_EXCLUDED_KINDS
from orion.understanding.evidence import ALLOWED_KINDS, evidence_text
from orion.understanding.sql import BODY_SQL, EVENTS_BY_ID_SQL, bodies_by_event, body_params

WORDS_MAX = 300             # PickThingV1.label
THING_IN_FINDING_MAX = 140  # each end of a finding
MIDDLE_MAX = 60             # each thing that joins them
MIDDLES_SHOWN = 2
FINDING_WORDS_MAX = 560

# A reader of the database: the statement and its named parameters. Raises when it can not read.
Rows = Callable[[str, dict[str, Any]], Awaitable[Sequence[Mapping[str, Any]]]]

CHRONICLE_KINDS = frozenset(get_args(TemporalSourceKind))
# Closed to readers that lead to Prime: the dream experiment's join key, and the kinds held while a test runs.
HELD_KINDS = frozenset({"dream_hypothesis"}) | SHADOW_NOW_EXCLUDED_KINDS | HELD_FROM_READERS.get("prime", frozenset())
# Not on an HTTP page (``private=False``). A memory is often made from a chat: of 727 memories in the findings of 30 days, 280 repeat six
# or more words of one in a row (129 of what was said to Orion, 172 of what Orion said), and of 916 other texts 27 do (2026-12-25).
PRIVATE_KINDS = {"chat_turn": "private_chat", "memory_episode": "private_memory"}
# The kinds of event that are made from an act, under the act's own id. The act row holds who, which verb and a status such as "completed".
# What happened is in the event, so an act with no such event has no words.
ACT_EVENTS = ("prime_thought", "reading_turn", "intention_close", "replica_thought")

MEMORY_SQL = "SELECT memory_id::text AS id, statement, status, invalid_at FROM episode_memory WHERE memory_id::text = ANY(%(ids)s)"
REFERENT_SQL = "SELECT node_id AS id, min(referent_key) AS name FROM episode_memory_referent WHERE node_id = ANY(%(ids)s) GROUP BY node_id"
WANT_SQL = """
SELECT DISTINCT ON (want_id) want_id AS id, words, status FROM orion_want_event WHERE want_id = ANY(%(ids)s) ORDER BY want_id, at DESC
"""
PROJECT_SQL = "SELECT project_id AS id, title, status FROM orion_project WHERE project_id = ANY(%(ids)s)"
ENERGY_SQL = """
SELECT host || ':' || to_char(hour_start AT TIME ZONE 'UTC', 'YYYYMMDD"T"HH24') AS id, host, hour_start, rest_wh, above_rest_wh
FROM orion_energy_attribution_hourly
WHERE hour_start = ANY(%(hours)s) AND host = ANY(%(hosts)s)
"""
ORGAN_SQL = """
SELECT source_kind AS id, count(*) FILTER (WHERE occurred_at > now() - interval '7 days') AS n, max(occurred_at) AS at
FROM temporal_self_event WHERE source_kind = ANY(%(ids)s) GROUP BY source_kind
"""
# Never picked_by or reach: they are hidden from Orion.
SCOUT_SQL = "SELECT look_id AS id, region_id, status, surprise_nats, reason FROM scout_look WHERE look_id = ANY(%(ids)s)"

_SEPARATORS = re.compile(r"[-_:/]+")
_STAMP = re.compile(r"(?=.*[0-9])[0-9a-f]{6,}|[0-9a-f]{12,}")    # a hash or a date in a name. A bare year stays: it is part of the name


@dataclass(frozen=True)
class Words:
    """``text`` or ``why``, never both and never neither. ``replaced``: the record itself no longer holds."""

    ref: str
    kind: str                   # in plain words
    text: str = ""
    why: Optional[str] = None   # a fixed word, then a detail: "bookkeeping", "unread: UndefinedTable"
    replaced: bool = False
    named: bool = False         # ``text`` is only what its id is called. No row was read, so it says nothing about what the record holds

    def __post_init__(self) -> None:
        if bool(self.text) == bool(self.why):
            raise ValueError("a record has words, or a reason why not")


def clip(text: Any, limit: int) -> str:
    said = " ".join(str(text if text is not None else "").replace("\x00", "").split())
    return said if len(said) <= limit else said[: limit - 1].rstrip() + "…"


def _says(text: str) -> bool:
    return any(ch.isalpha() for ch in text) and text not in ("None", "null")


def _utc(at: datetime) -> str:
    return f"{at.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"


def kind_words(ref: str) -> str:
    kind = ref_kind(ref)
    return {"memory_episode": "memory", "referent": "thing", "scout_look": "sentinel look", "prior": "belief",
            "reading_concept": "concept"}.get(kind, kind.replace("_", " "))


def _made(ref: str, text: str, limit: int, *, why: str = "no_content", replaced: bool = False) -> Words:
    text = clip(text, limit)
    return Words(ref, kind_words(ref), text, None, replaced) if _says(text) else Words(ref, kind_words(ref), why=why)


# --- what one row says ----------------------------------------------------------------------------------------------------


def _event(ref: str, row: Mapping[str, Any], body: Optional[Mapping[str, Any]], limit: int) -> Words:
    kind = str(row["source_kind"])
    if kind in HELD_KINDS:
        return Words(ref, kind_words(ref), why="held")
    if kind not in ALLOWED_KINDS:       # a GPU wait, a price: a record of the machinery. Only what its writer said about it counts
        return _made(ref, row["label"], limit, why="bookkeeping")
    got = evidence_text(row, body)
    if not got.readable:
        return Words(ref, kind_words(ref), why=str(got.reason))
    return _made(ref, got.text.removeprefix(f"{kind.replace('_', ' ')}: "), limit)


def _memory(ref: str, r: Mapping[str, Any], limit: int) -> Words:
    gone = r["status"] != "active" or r["invalid_at"] is not None
    said = "replaced" if r["status"] in ("active", "superseded") else str(r["status"])
    if not _says(clip(r["statement"], limit)):
        return Words(ref, kind_words(ref), why="no_content")
    return _made(ref, f"({said}) {r['statement']}" if gone else r["statement"], limit, replaced=gone)


def _act(ref: str, events: Mapping[str, Words]) -> Words:
    made = [w for k in ACT_EVENTS if (w := events.get(f"{k}:{ref.split(':', 1)[1]}")) is not None]
    if (best := next((w for w in made if w.text), None)) is not None:
        return Words(ref, best.kind, best.text)
    why = next((w.why for w in made if w.why != "not_found"), None)
    return Words(ref, kind_words(ref), why=why or "no_content")


def _state(ref: str, text: Any, status: Any, limit: int) -> Words:
    if not _says(clip(text, limit)):
        return Words(ref, kind_words(ref), why="no_content")
    return _made(ref, str(text) if status == "active" else f"({status}) {text}", limit)


def _energy(ref: str, r: Mapping[str, Any], limit: int) -> Words:
    if r["rest_wh"] is None or r["above_rest_wh"] is None:
        return Words(ref, kind_words(ref), why="fields_missing")
    return _made(ref, f"{r['host']} in the hour from {_utc(r['hour_start'])}: {r['rest_wh']:.0f} Wh at rest and "
                      f"{r['above_rest_wh']:.0f} Wh above it", limit)


def _held_region(name: str) -> bool:
    return name.removeprefix("chronicle:") in HELD_KINDS


def _organ(ref: str, r: Mapping[str, Any], limit: int) -> Words:
    if _held_region(str(r["id"])):
        return Words(ref, kind_words(ref), why="held")
    return _made(ref, f"{str(r['id']).replace('_', ' ')}: {r['n']} record{'' if r['n'] == 1 else 's'} in the last 7 days, the newest from {_utc(r['at'])}", limit)


def _scout(ref: str, r: Mapping[str, Any], limit: int) -> Words:
    if _held_region(str(r["region_id"])):
        return Words(ref, kind_words(ref), why="held")
    nats = f", {r['surprise_nats']:.1f} nats against its own forecast" if r["surprise_nats"] is not None else ""
    return _made(ref, f"{str(r['region_id']).split(':', 1)[-1].replace('_', ' ')} was {r['status']}{nats}"
                      + (f" ({r['reason']})" if r["reason"] else ""), limit)


def _named(ref: str, limit: int) -> Words:
    """A belief and a reading's concept have no row of their own. Their id is their name, when it is made of words."""
    parts = [p for p in _SEPARATORS.split(ref.split(":", 1)[1]) if p and not _STAMP.fullmatch(p.lower())]
    if not any(len(p) > 3 and p.isalpha() for p in parts):
        return Words(ref, kind_words(ref), why="no_name")
    made = _made(ref, " ".join(parts), limit)
    return replace(made, named=bool(made.text))


_BY_ID: dict[str, tuple[str, Callable[[str, Mapping[str, Any], int], Words]]] = {
    "memory_episode": (MEMORY_SQL, _memory),
    "referent": (REFERENT_SQL, lambda ref, r, n: _made(ref, r["name"], n)),
    "want": (WANT_SQL, lambda ref, r, n: _state(ref, r["words"], r["status"], n)),
    "project": (PROJECT_SQL, lambda ref, r, n: _state(ref, r["title"], r["status"], n)),
    "energy_hour": (ENERGY_SQL, _energy),
    "organ": (ORGAN_SQL, _organ),
    "scout_look": (SCOUT_SQL, _scout),
}
_NAMED = frozenset({"prior", "reading_concept"})
_ONLY_IN_THE_GRAPH = frozenset({"graph_node"})


def _params(kind: str, ids: Sequence[str]) -> dict[str, Any]:
    if kind != "energy_hour":
        return {"ids": list(ids)}
    hours, hosts = set(), set()
    for i in ids:
        host, _, hour = i.partition(":")
        try:
            hours.add(datetime.strptime(hour, "%Y%m%dT%H").replace(tzinfo=timezone.utc))
            hosts.add(host)
        except ValueError:
            continue
    return {"hours": sorted(hours), "hosts": sorted(hosts)}


async def _read_events(rows: Rows, refs: Sequence[str], limit: int) -> dict[str, Words]:
    if not refs:
        return {}

    def all_of(some: Iterable[str], why: str) -> dict[str, Words]:
        return {r: Words(r, kind_words(r), why=why) for r in some}
    try:
        found = {str(r["event_id"]): r for r in await rows(EVENTS_BY_ID_SQL, {"ids": list(refs)})}
    except Exception as exc:  # noqa: BLE001
        return all_of(refs, f"unread: {type(exc).__name__}")
    out = all_of((r for r in refs if r not in found), "not_found")
    # A memory's own row is read elsewhere, with its status.
    bodies: dict[str, Sequence[Mapping[str, Any]]] = {}
    for kind, (_, sql) in BODY_SQL.items():
        params = body_params(kind, found.values())
        if not params["refs"] or kind == "memory_episode":
            continue
        try:
            bodies[kind] = await rows(sql, {k: v for k, v in params.items() if f"%({k})s" in sql})
        except Exception as exc:  # noqa: BLE001
            out.update(all_of((r for r, row in found.items() if row["source_kind"] == kind), f"unread: {type(exc).__name__}"))
    body_of = bodies_by_event(found.values(), bodies)
    out.update({r: _event(r, row, body_of.get(r), limit) for r, row in found.items() if r not in out})
    return out


async def read_words(rows: Rows, refs: Iterable[str], *, limit: int = WORDS_MAX, private: bool = True) -> dict[str, Words]:
    """Every ref asked about, each with its words or why it has none. One kind that can not be read costs only that kind.

    ``private`` False: a chat, a memory and a person's name stay in the database."""
    out: dict[str, Words] = {}
    by_kind: dict[str, list[str]] = defaultdict(list)
    events: list[str] = []
    asked = set(refs)
    for ref in sorted(asked):
        kind, _, ident = ref.partition(":")

        def no(why: str) -> None:
            out[ref] = Words(ref, kind_words(ref), why=why)
        if kind in HELD_KINDS:
            no("held")
        elif kind in PRIVATE_KINDS and not private:
            no(PRIVATE_KINDS[kind])
        elif kind in _NAMED:
            out[ref] = _named(ref, limit)
        elif kind in _ONLY_IN_THE_GRAPH:
            no("only_in_the_graph")
        elif kind == "act":
            events += [f"{k}:{ident}" for k in ACT_EVENTS]
        elif kind in _BY_ID:
            by_kind[kind].append(ident)
        elif kind in CHRONICLE_KINDS:
            events.append(ref)
        else:
            no("unknown_kind")
    said = await _read_events(rows, sorted(set(events)), limit)
    out.update({r: w for r, w in said.items() if r in asked})
    out.update({r: _act(r, said) for r in asked if ref_kind(r) == "act"})
    for kind, ids in by_kind.items():
        sql, make = _BY_ID[kind]
        try:
            found = {str(r["id"]): r for r in await rows(sql, _params(kind, ids))}
        except Exception as exc:  # noqa: BLE001 -- said for each of them
            found, why = {}, f"unread: {type(exc).__name__}"
        else:
            why = "not_found"
        for ident in ids:
            ref = f"{kind}:{ident}"
            out[ref] = make(ref, found[ident], limit) if ident in found else Words(ref, kind_words(ref), why=why)
            if not private and kind == "referent" and out[ref].text.startswith("person:"):      # its ref is only a hash
                out[ref] = Words(ref, kind_words(ref), why="private_name")
    return out


# --- what a finding says ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FindingWords:
    """``text``: one sentence for a reader that has its own handle for the finding, so no ref is in it. ``parts``: each thing it is about,
    its ref beside its words."""

    text: str = ""
    why: Optional[str] = None
    parts: tuple[Words, ...] = ()


def finding_refs(finding: Mapping[str, Any]) -> list[str]:
    """What has to be read to say this finding. A sentinel's region has no row; the look that saw it change has."""
    return list(dict.fromkeys(finding["evidence_refs"][:1] if finding["kind"] == "deviation" else finding["things"]))


def finding_words(finding: Mapping[str, Any], words: Mapping[str, Words]) -> FindingWords:
    """What one stored finding found. ``words``: of ``finding_refs``. No sentence when what it is about has no words, or was replaced since:
    a sentence round an id would only invite a guess."""
    parts = tuple(words.get(r) or Words(r, kind_words(r), why="not_read") for r in finding_refs(finding))
    kind, first, last, middles = finding["kind"], parts[0], parts[-1], parts[1:-1]
    detail, measure = finding.get("measure_json") or {}, float(finding["measure"])

    def no(why: str) -> FindingWords:
        return FindingWords(why=why, parts=parts)

    def said(w: Words, limit: int = THING_IN_FINDING_MAX) -> str:
        return f'the {w.kind} {"named " if w.named else ""}"{clip(w.text, limit)}"'
    ends = (first, last) if kind in ("connection", "bridge", "contradiction") else (first,)
    for w in ends:
        if not w.text:
            return no(f"no_words: {w.ref}: {w.why}")
    # The memory that was replaced no longer holds, and that is what this finding says. No other finding may rest on one.
    standing = (first,) if kind == "contradiction" else ends
    if gone := next((w for w in standing if w.replaced), None):
        return no(f"replaced: {gone.ref}")
    if kind in ("connection", "bridge"):
        # An act and its own event read the same: one record can not join itself to another.
        new = [w for w in middles if w.text not in (first.text, last.text)]
        shown = [w for w in new if w.text and not w.replaced][:MIDDLES_SHOWN]
        if not shown:
            return no("no_words: nothing that joins them has words" if new else "same_record: what joins them is one of them")
        through = " and ".join([said(w, MIDDLE_MAX) for w in shown] + ([f"{left} more"] if (left := len(new) - len(shown)) else []))
        # The join is the explorer's, made from stored links. The stored measure is how many separate links, and no confidence.
        links = int(measure)
        text = (f"{said(first)} and {said(last)} are joined through {through}, by {links} separate stored link{'' if links == 1 else 's'}" if kind == "connection" else
                f"{said(first)} and {said(last)} are both joined to {through}, and no record joined them when this was found")
    elif kind == "contradiction":
        # A later memory that supersedes an earlier one. That may be an update, so it does not say the earlier one was wrong. The stored
        # measure is no time it stood: a revised memory keeps the time of the one it replaces.
        text = f"{said(first)} replaced {said(last)}"
    elif kind == "gap":
        if detail.get("silent_days") is None or detail.get("usual_days") is None:
            return no("fields_missing")
        text = (f"{said(first)} had been silent for {detail['silent_days']} days when this was found, and up to {detail['usual_days']} days is usual for "
                + ("it" if detail.get("usual_from") == "own" else "its kind"))
    elif kind == "convergence":
        text = f"{measure:.0f} organs wrote about {said(first)} in the same days: {', '.join(map(str, detail.get('organs') or ()))}".rstrip(": ")
    elif kind == "deviation":
        text = f"something changed: {said(first)}"
    else:
        return no("unknown_kind")
    return FindingWords(clip(text, FINDING_WORDS_MAX), None, parts)


async def read_finding_words(rows: Rows, findings: Iterable[Mapping[str, Any]], *, private: bool = True) -> dict[str, FindingWords]:
    """finding_id -> what it found, for rows of ``exploration_finding``."""
    findings = list(findings)
    words = await read_words(rows, {r for f in findings for r in finding_refs(f)}, private=private) if findings else {}
    return {str(f["finding_id"]): finding_words(f, words) for f in findings}


__all__ = ["FINDING_WORDS_MAX", "FindingWords", "HELD_KINDS", "WORDS_MAX", "Words", "clip", "finding_refs", "finding_words", "kind_words", "read_finding_words",
           "read_words"]
