"""Orion's mind as a map: ``config/mind_view/mind_map.yaml``, its rules, and what the Mind view works out from rows.

Pure functions, plus one cached file read. No database here: ``services/orion-hub/scripts/mind_view_routes.py`` reads the
rows and hands them in. ``scripts/check_integration_seam.py`` rule 8 runs ``check_map`` in CI.

Spec: docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.mind_atlas.normalize import is_door, normalize_node

REPO_ROOT = Path(__file__).resolve().parents[2]
MAP = "config/mind_view/mind_map.yaml"
ORGANS = "config/integration/organs.yaml"
WRITERS = "config/integration/postgres_table_writers.yaml"
SKY_TABLE = "temporal_self_event"

BUILT, JOIN_STATES = "built", ("built", "unproven", "not_built")
SHARED, OUTSIDE, UNMAPPED = "shared", "outside", "unmapped"

# A feed with fewer rows than this in 28 days, or one whose rows can land a day late, has no honest window.
MIN_ROWS = 30
LATE_SEC = 86400.0
# A newest row older than this never reads "running", however long the feed's usual gap is.
RUNNING_MAX_SEC = 86400.0
# The writer was "seen" when it published anything on the bus inside this many seconds.
WRITER_SEEN_SEC = 3600.0
RUNNING, QUIET, WRITER_UNSEEN, NOT_KNOWN, RARE, NEVER, RETIRED, NOT_READ = (
    "running", "quiet", "writer_not_seen", "not_known", "rare", "never", "retired", "not_read")

# What a stored row must show before a join may be called built: name -> (in words, a query that gives n and last over :days days).
# :kinds are the "from" part's kinds and :organs the "to" part's organs. A row shows that it crossed, not that it always does.
PROOFS: dict[str, tuple[str, str]] = {
    "cabinet_heat_in_arousal": ("changes of arousal that carry the cabinet's temperature", """
        SELECT count(*) AS n, max(occurred_at) AS last FROM temporal_self_event WHERE source_kind = 'arousal_transition'
          AND occurred_at > now() - make_interval(days => :days) AND payload_json->'reading'->>'cabinet_temp_c' IS NOT NULL"""),
    "body_state_in_feeling": ("changes of feeling that name a change of arousal as evidence", """
        SELECT count(*) AS n, max(occurred_at) AS last FROM temporal_self_event WHERE source_kind = 'feeling_transition'
          AND occurred_at > now() - make_interval(days => :days)
          AND payload_json->>'evidence_refs' LIKE '%temporal_self_event:arousal_transition:%'"""),
    "need_woke_prime": ("Prime thoughts with a need among the reasons that woke them", """
        SELECT count(*) AS n, max(occurred_at) AS last FROM temporal_self_event WHERE source_kind = 'prime_thought'
          AND occurred_at > now() - make_interval(days => :days) AND payload_json::text LIKE '%"need:%'"""),
    "act_with_prime_parent": ("acts of other organs whose parent is an act of Prime", """
        SELECT count(*) AS n, max(c.opened_at) AS last FROM grammar_acts c JOIN grammar_acts p ON p.act_id = c.parent_act_id
        WHERE p.actor = 'prime' AND c.actor <> 'prime' AND c.opened_at > now() - make_interval(days => :days)"""),
    "outcome_names_act": ("outcomes in the now that name a stored act", """
        SELECT count(*) AS n, max(e.occurred_at) AS last FROM temporal_self_event e
        JOIN grammar_acts a ON a.act_id = e.payload_json->>'act_id'
        WHERE e.source_kind = 'action_outcome' AND e.occurred_at > now() - make_interval(days => :days)"""),
    "reply_is_act": ("reply acts that share their id with a stored turn", """
        SELECT count(*) AS n, max(a.opened_at) AS last FROM grammar_acts a
        WHERE a.actor = 'hub.chat_reply' AND a.opened_at > now() - make_interval(days => :days)
          AND EXISTS (SELECT 1 FROM chat_history_log c WHERE c.correlation_id = a.correlation_id)"""),
    "winner_was_raised": ("raised thoughts whose id is on a winner's row", """
        SELECT count(*) AS n, max(l.occurred_at) AS last FROM temporal_self_event l
        WHERE l.source_kind = 'attention_loop_raised' AND l.occurred_at > now() - make_interval(days => :days)
          AND EXISTS (SELECT 1 FROM temporal_self_event r WHERE r.source_kind = 'attention_row' AND r.correlation_id = l.correlation_id)"""),
    "turn_row_has_path": ("chat turns in the now that have a stored path on the bus", """
        SELECT count(*) AS n, max(e.occurred_at) AS last FROM temporal_self_event e
        WHERE e.source_kind = 'chat_turn' AND e.occurred_at > now() - make_interval(days => :days)
          AND EXISTS (SELECT 1 FROM bus_tract b WHERE b.correlation_id = e.correlation_id)"""),
    "arc_names_now_row": ("stretches of the day that name a row of the now as evidence", """
        SELECT count(DISTINCT x.arc_id) AS n, max(x.began_at) AS last FROM (
          SELECT arc_id, began_at, jsonb_array_elements_text(arc_json->'evidence_refs') AS ref FROM temporal_self_arc
          WHERE began_at > now() - make_interval(days => :days)) x
        JOIN temporal_self_event e ON e.event_id = x.ref"""),
    "guess_about_act": ("guesses about what an act will bring", """
        SELECT count(*) AS n, max(placed_at) AS last FROM mind_expectation
        WHERE act_id IS NOT NULL AND placed_at > now() - make_interval(days => :days)"""),
    "claim_became_guess": ("guesses made from a claim of the picture", """
        SELECT count(*) AS n, max(placed_at) AS last FROM mind_expectation
        WHERE cardinality(claim_ids) > 0 AND placed_at > now() - make_interval(days => :days)"""),
    "miss_was_answered": ("misses that the picture answered", """
        SELECT count(*) AS n, max(answered_at) AS last FROM understanding_miss_answer
        WHERE answer <> 'not_answered' AND answered_at > now() - make_interval(days => :days)"""),
    "cited": ("cites of its rows", """
        SELECT count(*) AS n, max(u.cited_at) AS last FROM experience_use u JOIN temporal_self_event e ON e.event_id = u.event_id
        WHERE u.cited_at > now() - make_interval(days => :days) AND e.source_kind = ANY(:kinds) AND u.citing_organ = ANY(:organs)"""),
}

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


@dataclass(frozen=True)
class Feed:
    """One kind of row a part draws its lights from."""

    key: str  # the source kind, or the table
    part: str
    table: str
    at: str
    kind: Optional[str] = None  # set when the feed is one kind inside the sky table
    organ: Optional[str] = None
    label: Optional[str] = None
    writer: Optional[str] = None
    retired: Optional[str] = None  # the date, when the registry says it has no producer any more


@dataclass(frozen=True)
class MindMap:
    raw: Mapping[str, Any]
    feeds: tuple[Feed, ...]
    channels: Mapping[str, tuple[str, Optional[str]]]  # channel -> (part or SHARED, turn step)
    services: Mapping[str, tuple[str, Optional[str]]]
    readers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # table -> services declared to read it

    @property
    def parts(self) -> Mapping[str, Any]:
        return self.raw.get("parts") or {}


# --------------------------------------------------------------------------- load


def channel_key(name: Any) -> str:
    """``orion:mind:llm:reply:*`` and ``orion:mind:llm:reply:<id>`` are looked up by their fixed part."""
    return str(name or "").strip().rstrip("*").rstrip(":")


def _public(name: Any) -> str:
    return str(name or "").replace("public.", "", 1)


def table_writers(doc: Mapping[str, Any]) -> dict[str, str]:
    """table -> the service that is its primary writer."""
    out: dict[str, str] = {}
    for service, spec in ((doc or {}).get("services") or {}).items():
        for entry in (spec or {}).get("tables") or []:
            if isinstance(entry, Mapping) and entry.get("name"):
                out[_public(entry["name"])] = normalize_node(service)
    return out


def table_readers(doc: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {}
    for service, spec in ((doc or {}).get("services") or {}).items():
        for name in (spec or {}).get("reads") or []:
            if isinstance(name, str):
                out.setdefault(_public(name), []).append(normalize_node(service))
    return {t: tuple(sorted(s)) for t, s in out.items()}


def _claims(raw: Mapping[str, Any], key: str) -> list[tuple[str, str, Optional[str]]]:
    """(name, part or SHARED, turn step) for every channel or service the map names, repeats kept."""
    norm = channel_key if key == "channels" else normalize_node
    out: list[tuple[str, str, Optional[str]]] = []
    for part, spec in (raw.get("parts") or {}).items():
        out += [(norm(x), str(part), None) for x in (spec or {}).get(key) or []]
        for step in (spec or {}).get("steps") or []:
            out += [(norm(x), str(part), str(step.get("id"))) for x in step.get(key) or []]
    return out + [(norm(x), SHARED, None) for x in ((raw.get("shared") or {}).get(key) or {})]


def build_map(raw: Mapping[str, Any], organs: Mapping[str, Any], writers: Mapping[str, Any]) -> MindMap:
    """Feeds are derived: an organ's kinds from organs.yaml, a table's writer from postgres_table_writers.yaml."""
    specs = organs.get("organs") or {}
    organ_of = {k: str(o) for o, s in specs.items() for k in (s or {}).get("temporal_sources") or []}
    retired = {k: str((v or {}).get("last") or "") for k, v in (raw.get("retired_kinds") or {}).items()}
    writer_of = table_writers(writers)
    taken = {k for s in (raw.get("parts") or {}).values() for k in (s or {}).get("kinds") or []}
    feeds: list[Feed] = []

    def sky(kind: str, part: str) -> Feed:
        return Feed(key=kind, part=part, table=SKY_TABLE, at="occurred_at", kind=kind, organ=organ_of.get(kind),
                    label="label", writer=writer_of.get(SKY_TABLE), retired=retired.get(kind))

    for part, spec in (raw.get("parts") or {}).items():
        spec = spec or {}
        for organ in spec.get("organs") or []:
            feeds += [sky(k, part) for k in (specs.get(organ) or {}).get("temporal_sources") or [] if k not in taken]
        feeds += [sky(k, part) for k in spec.get("kinds") or []]
        for table, col in (spec.get("tables") or {}).items():
            feeds.append(Feed(key=table, part=part, table=table, at=str((col or {}).get("at") or ""),
                              label=(col or {}).get("label"), writer=writer_of.get(table)))
    return MindMap(raw=raw, feeds=tuple(feeds),
                   channels={n: (p, s) for n, p, s in _claims(raw, "channels")},
                   services={n: (p, s) for n, p, s in _claims(raw, "services")},
                   readers=table_readers(writers))


def readable_by(doc: Mapping[str, Any], service: str) -> set[str]:
    """The tables ``service`` has SELECT on: its declared reads, the tables it owns, and those it shares the writing of."""
    out: set[str] = set()
    for name, spec in ((doc or {}).get("services") or {}).items():
        mine = normalize_node(name) == service
        out |= {_public(x) for x in (spec or {}).get("reads") or [] if mine and isinstance(x, str)}
        for entry in (spec or {}).get("tables") or []:
            if isinstance(entry, Mapping) and (mine or any(normalize_node(s.get("service")) == service and "SELECT" in (s.get("privileges") or [])
                                                          for s in entry.get("shared_writers") or [])):
                out.add(_public(entry.get("name")))
    return out


def tables_read(m: MindMap) -> set[str]:
    """Every table the Mind view's queries name: the feeds, the proofs, and the replay's own."""
    proofs = {t for _says, sql in PROOFS.values() for t in re.findall(r"(?:FROM|JOIN) ([a-z_]+)\b(?!\()", sql)}
    return {f.table for f in m.feeds} | proofs | {"bus_tract", "experience_use", "grammar_acts", "chat_history_log"}


@lru_cache(maxsize=4)
def load_map(root: Path = REPO_ROOT) -> MindMap:
    import yaml

    raw, organs, writers = (yaml.safe_load((root / p).read_text(encoding="utf-8")) or {} for p in (MAP, ORGANS, WRITERS))
    return build_map(raw, organs, writers)


# --------------------------------------------------------------------------- rules (CI)


@lru_cache(maxsize=4)
def _declarations(root: Path) -> str:
    """Every place the repo declares a table: the SQL files, and sql-writer's models."""
    files = [*sorted((root / "services/orion-sql-db").glob("*.sql")), *sorted((root / "services/orion-sql-writer/app/models").glob("*.py"))]
    return "\n\n".join(p.read_text(encoding="utf-8") for p in files)


def declares_column(root: Path, table: str, column: str) -> bool:
    """True when a CREATE TABLE, an ALTER TABLE or a model of this table names the column at the start of a line."""
    text, t = _declarations(root), re.escape(table)
    blocks = re.findall(rf"(?is)CREATE TABLE (?:IF NOT EXISTS )?(?:public\.)?{t}\s*\((.*?)\n\)", text)
    blocks += re.findall(rf"(?s)__tablename__ = [\"']{t}[\"'](.*?)(?=\nclass |\Z)", text)
    blocks += ["\n" + x for x in re.findall(rf"(?i)ALTER TABLE (?:IF EXISTS )?(?:public\.)?{t}\s+ADD COLUMN (?:IF NOT EXISTS )?(\w+ )", text)]
    return any(re.search(rf"(?m)^\s*{re.escape(column)}\b", b) for b in blocks)


def _twice(what: str, claims: Iterable[tuple[str, str]]) -> list[str]:
    owners: dict[str, list[str]] = {}
    for item, part in claims:
        owners.setdefault(item, []).append(part)
    return [f"{what} {item!r} is in {len(p)} places ({', '.join(p)}) in {MAP}; one each."
            for item, p in owners.items() if len(p) > 1]


def _said(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def check_map(raw: Mapping[str, Any], organs: Mapping[str, Any], writers: Mapping[str, Any], *,
              channels: Iterable[str], services: Iterable[str], root: Path) -> list[str]:
    """Every way the map can drift from the repo, as sentences that name the fix. Empty: it is true."""
    parts = raw.get("parts") or {}
    if not parts:
        return [f"{MAP}: no parts"]
    specs = organs.get("organs") or {}
    exempt = raw.get("exempt_parts") or {}
    errs: list[str] = []
    placed = [(str(o), str(p)) for p, s in parts.items() for o in (s or {}).get("organs") or []]
    errs += _twice("organ", placed)
    where = dict(placed)
    for organ in specs:
        if organ in where and organ in exempt:
            errs.append(f"organ {organ!r} is both in part {where[organ]!r} and in exempt_parts in {MAP}; pick one.")
        elif organ not in where and not _said(exempt.get(organ)):
            errs.append(f"organ {organ!r} is in no part of the mind. Fix: add it to one part's organs in {MAP}, or to "
                        f"exempt_parts with a reason.")
    errs += [f"organ {o!r} is named in {MAP} but not in {ORGANS}; remove it."
             for o in sorted((set(where) | set(exempt)) - set(specs))]

    organ_of = {k: str(o) for o, s in specs.items() for k in (s or {}).get("temporal_sources") or []}
    kinds = [(str(k), str(p)) for p, s in parts.items() for k in (s or {}).get("kinds") or []]
    errs += _twice("kind", kinds)
    for kind, part in kinds:
        if kind not in organ_of:
            errs.append(f"part {part!r} takes kind {kind!r}, which no organ declares in {ORGANS}.")
        elif where.get(organ_of[kind]) == part:
            errs.append(f"part {part!r} takes kind {kind!r}, and already holds its organ {organ_of[kind]!r}; remove the kind.")

    writer_of = table_writers(writers)
    errs += _twice("table", [(str(t), str(p)) for p, s in parts.items() for t in (s or {}).get("tables") or {}])
    built = build_map(raw, organs, writers)
    errs += [f"the Mind view reads table {t!r}, and Hub's own login may not. Add public.{t} to orion-hub's reads in {WRITERS}; the "
             f"grant is applied from there." for t in sorted(tables_read(built) - readable_by(writers, "hub")) if t in writer_of]
    fed = Counter(f.part for f in built.feeds)
    steps: list[str] = []
    for part, spec in parts.items():
        spec = spec or {}
        for key in ("title", "ask", "holds"):
            if not _said(spec.get(key)):
                errs.append(f"part {part!r} has no {key} in {MAP}.")
        for key in ("pos", "size"):
            v = spec.get(key)
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(n, (int, float)) for n in v)):
                errs.append(f"part {part!r} needs {key}: three numbers, in {MAP}.")
        for table, col in (spec.get("tables") or {}).items():
            col = col or {}
            if table not in writer_of:
                errs.append(f"part {part!r} draws from table {table!r}, which has no writer in {WRITERS}.")
            for key in ("at", "label"):
                if (key == "at" or col.get(key) is not None) and not _IDENT.match(str(col.get(key) or "")):
                    errs.append(f"part {part!r}: table {table!r} needs {key}: a column name, in {MAP}.")
                elif col.get(key) is not None and table in writer_of and not declares_column(root, table, str(col[key])):
                    errs.append(f"part {part!r}: table {table!r} has no column {col[key]!r} (looked in services/orion-sql-db "
                                f"and sql-writer's models). Fix {key} in {MAP}.")
        if "proposal" in spec:
            if fed[part]:
                errs.append(f"part {part!r} is a proposal and has a feed; it is one or the other. Drop proposal in {MAP}.")
            if not (_said(spec["proposal"]) and (root / spec["proposal"]).is_file()):
                errs.append(f"part {part!r} is a proposal, and its design file {spec['proposal']!r} does not exist.")
        elif not fed[part]:
            errs.append(f"part {part!r} has no feed, so its box would stay dark. Give it organs, kinds or tables, or a "
                        f"proposal: the design file that will build it.")
        for step in spec.get("steps") or []:
            steps.append(str(step.get("id")))
            if not (_said(step.get("title")) and (step.get("channels") or step.get("services") or _said(step.get("unseen")))):
                errs.append(f"step {step.get('id')!r} of part {part!r} needs a title, and channels, services or unseen "
                            f"(why no bus step shows it).")
    errs += _twice("part or step", [(str(n), MAP) for n in [*parts, *steps]])

    # Rails. A map channel may be a family ("orion:chat:history"), so it must be a real channel or the start of one.
    known = {channel_key(c) for c in channels}
    folders = {normalize_node(s) for s in services}
    for key, what in (("channels", "channel"), ("services", "service")):
        claims = _claims(raw, key)
        errs += _twice(what, [(n, step or part) for n, part, step in claims])
        for name, _part, _step in claims:
            if key == "channels" and not (name in known or any(k.startswith(name + ":") for k in known)):
                errs.append(f"channel {name!r} in {MAP} is not in orion/bus/channels.yaml.")
            if key == "services" and name not in folders:
                errs.append(f"service {name!r} in {MAP} has no folder under services/.")
        for name, why in ((raw.get("shared") or {}).get(key) or {}).items():
            if not _said(why):
                errs.append(f"shared.{key}.{name} in {MAP} has no reason.")

    seen: set[tuple[str, str]] = set()
    for join in raw.get("joins") or []:
        if not (isinstance(join, list) and len(join) in (4, 5) and join[3] in JOIN_STATES and _said(join[2])):
            errs.append(f"join {join!r} in {MAP} must be [from, to, what passes, {' | '.join(JOIN_STATES)}], and a proof when built.")
            continue
        proof = join[4] if len(join) == 5 else None
        if join[3] == BUILT and proof not in PROOFS:
            errs.append(f"join {join[0]} -> {join[1]} in {MAP} says built and names no proof ({proof!r}). Name the query in PROOFS "
                        f"({__name__}) that finds a stored row of it, or write unproven or not_built.")
        elif join[3] != BUILT and proof is not None:
            errs.append(f"join {join[0]} -> {join[1]} in {MAP} has a proof and does not say built. It is one or the other.")
        errs += [f"join {join[0]} -> {join[1]} in {MAP} names {end!r}, which is no part and no step."
                 for end in join[:2] if end not in parts and end not in steps]
        if (join[0], join[1]) in seen:
            errs.append(f"join {join[0]} -> {join[1]} is in {MAP} twice.")
        seen.add((join[0], join[1]))

    for kind, entry in (raw.get("retired_kinds") or {}).items():
        entry = entry if isinstance(entry, Mapping) else {}
        if kind not in organ_of:
            errs.append(f"retired kind {kind!r} in {MAP} is a kind no organ declares in {ORGANS}.")
        if type(entry.get("last")) is not date or not _said(entry.get("why")):
            errs.append(f"retired kind {kind!r} in {MAP} needs last: YYYY-MM-DD (unquoted) and a why.")
    return errs


def exemptions(raw: Mapping[str, Any]) -> dict[str, str]:
    """What a reviewer must read when it is new: organs in no part, machinery in no part, steps nothing shows."""
    out = {f"mind_map.exempt_parts.{o}": str(w) for o, w in ((raw or {}).get("exempt_parts") or {}).items()}
    for key, items in ((raw or {}).get("shared") or {}).items():
        out.update({f"mind_map.shared.{key}.{n}": str(w) for n, w in (items or {}).items()})
    for part, spec in ((raw or {}).get("parts") or {}).items():
        if (spec or {}).get("proposal"):
            out[f"mind_map.parts.{part}.proposal"] = str(spec["proposal"])
        for step in (spec or {}).get("steps") or []:
            if step.get("unseen"):
                out[f"mind_map.parts.{part}.{step.get('id')}.unseen"] = str(step["unseen"])
    return out


# --------------------------------------------------------------------------- status


def window_sec(gap_p99: Optional[float], delay_p99: Optional[float]) -> Optional[float]:
    """How old a feed's newest row may be before the feed is quiet: its long gap plus how late its rows arrive."""
    return None if gap_p99 is None else float(gap_p99) + max(0.0, float(delay_p99 or 0.0))


def feed_status(*, now: float, last: Optional[float], rows_28d: int, gap_p99: Optional[float],
                delay_p99: Optional[float], writer_last: Optional[float], writer_known: bool,
                retired: bool = False) -> str:
    if retired:
        return RETIRED
    if last is None:
        return NEVER
    window = window_sec(gap_p99, delay_p99)
    if rows_28d < MIN_ROWS or window is None or float(delay_p99 or 0.0) > LATE_SEC:
        return RARE
    if now - last <= window:  # a gap of days can be usual, and still says nothing about today
        return RUNNING if now - last <= RUNNING_MAX_SEC else RARE
    if not writer_known:
        return NOT_KNOWN
    return QUIET if writer_last is not None and now - writer_last <= WRITER_SEEN_SEC else WRITER_UNSEEN


# --------------------------------------------------------------------------- replay


def place(m: MindMap, channel: Any, service: Any) -> tuple[str, Optional[str]]:
    """Where one bus step belongs: (part, turn step), or (SHARED | OUTSIDE | UNMAPPED, None).

    The channel decides first, by the longest name that matches at a ":" boundary. A channel that is shared says
    nothing about whose step it is, so the service is asked next."""
    name = channel_key(channel)
    found: Optional[tuple[str, Optional[str]]] = None
    while name:
        if name in m.channels:
            found = m.channels[name]
            break
        name = name.rpartition(":")[0]
    if found and found[0] != SHARED:
        return found
    if str(service or "").strip().lower().startswith("operator:") or is_door(service):
        return OUTSIDE, None
    node = normalize_node(service)
    while node:
        if node in m.services:
            return m.services[node]
        node = node.rpartition("-")[0]  # vision-retina-office is vision-retina
    return found or (UNMAPPED, None)


def _missing(segment: Mapping[str, Any], stored: int) -> int:
    return max(0, int(segment.get("step_count") or 0) - stored) if segment.get("truncated") else 0


def shape_replay(m: MindMap, segments: Sequence[Mapping[str, Any]], max_steps: int = 200) -> dict[str, Any]:
    """One exchange, placed on the map. ``segments`` are ``bus_tract`` rows in time order: ``start`` and ``end``
    (epoch s), ``steps``, ``step_count``, ``truncated``, ``closed_by``.

    ``beats`` is what the page plays: runs of steps on one box, and the holes between them. A pause (no stored step
    between two stretches) and a cut (steps that were counted and not stored) are never the same beat. A pause does not
    prove that nothing happened: the recorder drops a stretch that stays inside one service, and after a restart
    (``closed_by`` shutdown) it can miss messages."""
    beats: list[dict[str, Any]] = []
    where: Counter[str] = Counter()
    unmapped: Counter[str] = Counter()
    lit: Counter[str] = Counter()
    stored = lost = 0
    began = float(segments[0]["start"]) if segments else 0.0
    prev_end: Optional[float] = None
    restarted = False
    for seg in segments:
        steps = [s for s in seg.get("steps") or [] if isinstance(s, Mapping)]
        start = float(seg["start"])
        stored += len(steps)
        gone = _missing(seg, len(steps))
        lost += gone
        if prev_end is not None:
            beats.append({"hole": "pause", "t": max(0.0, prev_end - began), "seconds": max(0.0, start - prev_end),
                          "restart": restarted})
        at_end = gone > 0 and len(steps) >= max_steps  # the cap keeps the newest step in the last slot
        for i, step in enumerate(steps):
            if gone and not at_end and i == 1:  # the recorder keeps the first step and drops the ones right after it
                beats.append({"hole": "cut", "t": start - began + float(steps[0].get("offset_ms") or 0) / 1000,
                              "missing": gone, "stored": len(steps), "why": "before the path reached a second service"})
            if at_end and i == len(steps) - 1:
                beats.append({"hole": "cut", "t": start - began + float(step.get("offset_ms") or 0) / 1000,
                              "missing": gone, "stored": len(steps), "why": f"the path is longer than {max_steps} steps"})
            t = start - began + float(step.get("offset_ms") or 0) / 1000
            service, channel = str(step.get("organ") or ""), str(step.get("channel") or "")
            part, turn_step = place(m, channel, service)
            if part in (SHARED, OUTSIDE, UNMAPPED):
                where[part] += 1
                if part == UNMAPPED:
                    unmapped[f"{service} on {channel_key(channel)}"] += 1
                continue
            where["placed"] += 1
            target = turn_step or part
            lit[target] += 1
            last = beats[-1] if beats else None
            if last and last.get("target") == target:
                last["n"] += 1
                last["until"] = t
                if channel not in last["channels"] and len(last["channels"]) < 6:
                    last["channels"].append(channel)
            else:
                beats.append({"target": target, "part": part, "t": t, "until": t, "n": 1, "service": service,
                              "channels": [channel]})
        prev_end = float(seg["end"])
        restarted = seg.get("closed_by") == "shutdown"
    return {"began": began, "ended": prev_end, "beats": beats, "lit": dict(lit),
            "counts": {"stored": stored, "missing": lost, "placed": where["placed"], SHARED: where[SHARED],
                       OUTSIDE: where[OUTSIDE], UNMAPPED: where[UNMAPPED]},
            "unmapped": [{"what": k, "n": n} for k, n in unmapped.most_common(12)]}


def page_map(m: MindMap) -> dict[str, Any]:
    """The map as the page draws it. Status is not in it: that comes from rows."""
    feeds: dict[str, list[dict[str, Any]]] = {}
    for f in m.feeds:
        feeds.setdefault(f.part, []).append({"key": f.key, "kind": f.kind, "table": f.table, "organ": f.organ,
                                             "writer": f.writer, "retired": f.retired,
                                             "readers": list(m.readers.get(f.table, ())) if f.kind is None else []})
    keep = ("title", "ask", "holds", "pos", "size", "proposal", "note", "organs")
    parts = []
    for ident, spec in m.parts.items():
        steps = [{"id": s["id"], "title": s["title"], "ask": s.get("ask"), "unseen": s.get("unseen")}
                 for s in spec.get("steps") or []]
        parts.append({"id": ident, **{k: spec[k] for k in keep if spec.get(k) is not None}, "steps": steps,
                      "feeds": feeds.get(ident, [])})
    return {"parts": parts,
            "joins": [{"from": j[0], "to": j[1], "what": j[2], "state": j[3], "built": j[3] == BUILT,
                       "proof": PROOFS[j[4]][0] if len(j) == 5 else None} for j in m.raw.get("joins") or []],
            "exempt_parts": m.raw.get("exempt_parts") or {}}
