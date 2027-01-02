"""Per-source-table walks from one experience to the rows behind it.

``HOPS[source_table]`` is a hand-written walk; every other table gets ``GENERIC_HOP`` (the source row by its
primary key, same-correlation siblings, the arc of its subject). ``GENERIC_OK`` names each experience kind that
is fine with the generic hop, with one reason. ``uncovered_kinds()`` is the CI coverage check: a new adapter in
``orion/temporal_self/sources.py`` or ``history_sources.py`` must get a hop or a written reason.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from orion.schemas.sky_dossier import SkyFactV1, SkyHopV1, SkyRowV1
from orion.sky_trail.blind import hidden_gap, row_hidden, scrub
from orion.sky_trail.db import NoGrant, NoRelation, SkyDb, SkyDbError
from orion.sky_trail.relations import SCOPED_VIEWS, is_ident, rel

MAX_FIELD_CHARS = 2048
DETAIL_CHARS = 300
MAX_RELATED = 5
# The source row's own words for what happened, in the order they are trusted.
DETAIL_FIELDS = ("reason", "reasons", "trigger_reason", "outcome_note", "detail", "last_error", "error", "unknown_reason",
                 "stage2_error", "why", "summary")
_TYPE_RE = re.compile(r"[a-z][a-z0-9 _()]{0,40}")


@dataclass
class HopResult:
    trail: list[SkyHopV1] = field(default_factory=list)
    facts: list[SkyFactV1] = field(default_factory=list)
    row: Optional[SkyRowV1] = None
    gaps: list[str] = field(default_factory=list)
    plain: list[str] = field(default_factory=list)
    title: Optional[str] = None
    detail: Optional[str] = None


Hop = Callable[[Mapping[str, Any], SkyDb], HopResult]


# --- small helpers ---------------------------------------------------------------------------------------------

def clip_value(value: Any, limit: int = MAX_FIELD_CHARS) -> Any:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, default=str)
        return value if len(text) <= limit else text[:limit] + f"... (clipped, {len(text)} chars)"
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"... (clipped, {len(value)} chars)"
    return value


def duration_words(ms: Any) -> str:
    try:
        sec = float(ms) / 1000.0
    except (TypeError, ValueError):
        return "an unknown time"
    if sec < 1:
        return f"{sec * 1000:.0f} ms"
    if sec < 60:
        return f"{sec:.1f} s"
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f"{m} min {s} s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def _clip_detail(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= DETAIL_CHARS else text[: DETAIL_CHARS - 3] + "..."


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def detail_of(fields: Mapping[str, Any]) -> Optional[str]:
    """The first field that holds words. A bare number is not a reason: grammar_acts.error is a prediction error."""
    for name in DETAIL_FIELDS:
        value = fields.get(name)
        if value in (None, "", [], {}) or _is_number(value):
            continue
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            value = "; ".join(value)
        return _clip_detail(value if isinstance(value, str) else json.dumps(value, default=str))
    return None


def gap_of(exc: SkyDbError) -> str:
    """A failed hop read, as a gap. Every hop catches SkyDbError: one unreadable table never fails the dossier."""
    if isinstance(exc, NoGrant):
        return f"no read grant on {exc.table}"
    if isinstance(exc, NoRelation):
        return f"{exc.table} does not exist here"
    return f"a hop read failed ({str(exc)[:120]})"


def soft_query(db: SkyDb, sql: str, params: Mapping[str, Any], gaps: list[str]) -> list[dict[str, Any]]:
    try:
        return db.query(sql, params)
    except SkyDbError as exc:
        gaps.append(gap_of(exc))
        return []


HUB_ONLY_GAP = ("hub-only: orion_readonly has no read grant on {table}, so dig sky cannot open this row; "
                "the row and any reason taken from it are not visible to Orion")


def _hub_only(table: str, db: SkyDb) -> list[str]:
    """A gap when this caller read a row Orion's role cannot. As orion_readonly the read itself fails first, so
    this only fires for the Hub (role postgres): a pasted dossier then says which parts Orion cannot re-open.
    Asked for each column, as grants here name their columns: a table-wide question reads "no" for every one of those."""
    got = soft_query(db, "SELECT bool_and(has_column_privilege('orion_readonly', a.attrelid, a.attnum, 'SELECT')) AS ro FROM pg_catalog.pg_attribute a "
                         "WHERE a.attrelid = to_regclass(:tbl) AND a.attnum > 0 AND NOT a.attisdropped",
                     {"tbl": rel(table)}, [])
    return [HUB_ONLY_GAP.format(table=table)] if got and got[0].get("ro") is False else []


REF_COLUMN = {"reverie_visual_attempt": "attempt_id"}


def source_row(table: str, ref: str, db: SkyDb) -> tuple[Optional[SkyRowV1], list[str]]:
    """The row an experience came from, by the table's one-column primary key, clipped and blind-filtered."""
    if not is_ident(table):
        return None, [f"source table {table!r} is not a plain table name"]
    gaps: list[str] = []
    keys = soft_query(
        db,
        "SELECT a.attname AS col, format_type(a.atttypid, a.atttypmod) AS typ "
        "FROM pg_catalog.pg_index i JOIN pg_catalog.pg_attribute a "
        "ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) "
        "WHERE i.indrelid = to_regclass(:tbl) AND i.indisprimary",
        {"tbl": f"public.{table}"}, gaps,
    )
    if gaps:
        return None, gaps
    if not keys:
        exists = soft_query(db, "SELECT to_regclass(:tbl) IS NOT NULL AS ok", {"tbl": f"public.{table}"}, gaps)
        if not (exists and exists[0].get("ok")):
            return None, [f"{table} is not a stored table (this kind comes from a live snapshot), so there is no "
                          "source row to open"]
        return None, [f"{table} has no primary key, so its row cannot be found by source_ref"]
    if len(keys) > 1:
        return None, [f"{table} has a {len(keys)}-column key; source_ref alone cannot find its row"]
    col, typ = str(keys[0]["col"]), str(keys[0]["typ"])
    if table in REF_COLUMN:  # its experiences name the row by another id than the primary key
        col, typ = REF_COLUMN[table], "text"
    if not is_ident(col) or not _TYPE_RE.fullmatch(typ):
        return None, [f"{table} key {col!r} of type {typ!r} is not one this resolver can query"]
    try:
        rows = db.query(f'SELECT * FROM {rel(table)} WHERE "{col}" = CAST(:ref AS {typ}) LIMIT 1', {"ref": ref})
    except (NoGrant, NoRelation) as exc:
        return None, [gap_of(exc)]
    except SkyDbError as exc:  # a bad cast (ref of the wrong shape) is a gap, not a crash
        return None, [f"source row {table}.{col}={ref} could not be read ({str(exc)[:120]})"]
    if not rows:
        if table in SCOPED_VIEWS:
            return None, [f"source row {table}.{col}={ref} is gone, or the orion_scope view does not show it"]
        return None, [f"source row {table}.{col}={ref} is gone (deleted or pruned)"]
    if (whole := row_hidden(table, rows[0])) is not None:
        return None, [whole]
    fields, hidden = scrub(table, rows[0])
    gaps = [hidden_gap(table, hidden)] if hidden else []
    gaps += _hub_only(table, db)
    return SkyRowV1(table=table, key=f"{col}={ref}", fields={k: clip_value(v) for k, v in fields.items()}), gaps


def corr_hop(corr: Any, event_id: str, db: SkyDb, id_from: Optional[str] = None) -> tuple[list[SkyHopV1], list[str]]:
    if not corr:
        return [], ["no correlation id on this row"]
    gaps: list[str] = []
    counts = soft_query(
        db, f"SELECT (SELECT count(*) FROM {rel('temporal_self_event')} WHERE correlation_id = :c AND event_id <> :e) AS n",
        {"c": str(corr), "e": event_id}, gaps)
    n = int((counts[0] or {}).get("n") or 0) if counts else 0
    got = soft_query(db, f"SELECT count(*) AS m FROM {rel('cockpit_turn_sighting')} WHERE correlation_id = :c",
                     {"c": str(corr)}, gaps)
    stages = int((got[0] or {}).get("m") or 0) if got else 0
    if not n and not stages:
        # A failed read is not a zero: then the gaps say which read failed, and nothing claims "no other".
        return [], gaps or [f"correlation id {corr} is on no other experience and no turn stage"]
    return [SkyHopV1(ref=f"corr:{corr}", relation="same correlation",
                     label=f"{n} other experiences and {stages} turn stages share this correlation id",
                     source=(f"id from {id_from}; counted in temporal_self_event, cockpit_turn_sighting" if id_from
                             else "temporal_self_event.correlation_id, cockpit_turn_sighting"))], gaps


def arc_hop(subject_ref: Any, db: SkyDb) -> tuple[list[SkyHopV1], list[str]]:
    if not subject_ref:
        return [], []
    gaps: list[str] = []
    rows = soft_query(db, f"SELECT arc_id, kind, status FROM {rel('temporal_self_arc')} WHERE subject_ref = :s "
                          "ORDER BY began_at DESC LIMIT 1", {"s": str(subject_ref)}, gaps)
    if gaps:
        return [], gaps
    if not rows:
        return [], []
    r = rows[0]
    return [SkyHopV1(ref=f"arc:{r['arc_id']}", relation="part of arc", label=f"{r['kind']} arc ({r['status']})",
                     source="temporal_self_arc.subject_ref")], []


def related_hops(related: Any) -> list[SkyHopV1]:
    refs = related if isinstance(related, list) else []
    hops = []
    for r in refs[:MAX_RELATED]:
        text = str(r)
        hint = f" (dig {text.split(':', 1)[0]} {text.split(':', 1)[1]})" if text.split(":", 1)[0] in ("act", "arc") \
            and ":" in text else ""
        opens = text.startswith("personality_choice:")  # the same string is a sky ref
        hops.append(SkyHopV1(ref=text if opens else None, relation="related", label=text + hint,
                             source="temporal_self_event.related_refs"))
    return hops


# --- the generic hop -------------------------------------------------------------------------------------------

def generic_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    out = HopResult()
    out.row, gaps = source_row(str(ev.get("source_table") or ""), str(ev.get("source_ref") or ""), db)
    out.gaps += gaps
    if out.row is not None:
        out.detail = detail_of(out.row.fields)
    trail, gaps = corr_hop(ev.get("correlation_id"), str(ev.get("event_id") or ""), db)
    out.trail += trail
    out.gaps += gaps
    subject = ev.get("subject_ref")
    if ev.get("source_kind") == "pursuit_moment":      # it has no subject of its own; its arc's subject is the pursuit
        subject = next((r for r in ev.get("related_refs") or [] if str(r).startswith("pursuit:")), None)
    trail, gaps = arc_hop(subject, db)
    out.trail += trail
    out.gaps += gaps
    out.trail += related_hops(ev.get("related_refs"))
    return out


GENERIC_HOP: Hop = generic_hop


def metacog_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """The trigger's exact reason first, then the sentence written about it."""
    out = generic_hop(ev, db)
    if out.row is not None:
        said = [str(out.row.fields.get(k) or "").strip() for k in ("trigger_reason", "summary")]
        out.detail = _clip_detail(". ".join(dict.fromkeys(s for s in said if s))) or None
    return out


def action_outcome_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """A claim that did not hold, in words: what was expected, on what, and the chance the act ledger gave it."""
    out = generic_hop(ev, db)
    if ev.get("verdict") != "claim_upheld=false" or out.row is None:
        return out
    row = out.row.fields
    what = f"{row.get('signal_id') or 'an unnamed signal'} on {row.get('target_id') or 'an unnamed target'}"

    def num(name: str) -> Optional[float]:
        return float(row[name]) if _is_number(row.get(name)) else None

    if str(row.get("dispatch_kind") or "").startswith("act:"):
        words = f"Expected {what}; it did not happen"
        chance = num("predicted_delta")
        if chance is not None and 0.0 <= chance <= 1.0:
            words += f". The act ledger had given it a {chance:.0%} chance"
    else:  # a self_regulate row expects a reading to move, so its direction is the claim
        way = {"increase": "to go up", "decrease": "to go down", "no_change": "to stay the same"}.get(
            str(row.get("direction") or ""), "to change as predicted")
        before, after = num("baseline"), num("observed_after")
        words = f"Expected {what} {way}; " + (f"it went from {before:.3g} to {after:.3g}"
                                               if before is not None and after is not None else "it did not")
    out.detail = _clip_detail(words + ".")
    return out


def reverie_question_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """Its ``why`` is why the question was asked. A refused one opens with why it was refused."""
    out = generic_hop(ev, db)
    if ev.get("verdict") == "refused" and out.row is not None:
        said = [str(out.row.fields.get(k) or "").strip() for k in ("refused_reason", "refused_detail")]
        out.detail = _clip_detail(": ".join(s for s in said if s)) or None
    return out


# --- gpu_pool_events: who waited, for what, and who held the card -----------------------------------------------

_URL_RE = re.compile(r"url=(\S+)")
_REQUESTED_BY_RE = re.compile(r"'requested_by': '([^']+)'")
TOP_HOLDERS = 3


def _reading_of(run_id: str, db: SkyDb) -> tuple[list[SkyHopV1], list[SkyFactV1], list[str]]:
    gaps: list[str] = []
    rows = soft_query(db, f"SELECT request_json FROM {rel('reading_durable_turn')} WHERE run_id = :r",
                      {"r": run_id}, gaps)
    if gaps:
        return [], [], gaps
    if not rows:
        return [], [], [f"no reading_durable_turn row for {run_id}"]
    req = rows[0].get("request_json") or {}
    brief = req.get("brief") or {} if isinstance(req, Mapping) else {}
    prompt = str(brief.get("prompt") or "")
    url = brief.get("retrieval_query") or (m.group(1) if (m := _URL_RE.search(prompt)) else None)
    who = m.group(1) if (m := _REQUESTED_BY_RE.search(prompt)) else None
    facts = [SkyFactV1(name="reading url", value=url, source="reading_durable_turn.request_json")] if url else []
    if who:
        facts.append(SkyFactV1(name="requested by", value=who, source="reading_durable_turn.request_json"))
    label = f"reading {url or '(no url in the request)'}" + (f" (asked by {who})" if who else "")
    gaps = [] if who else ["the reading request does not say who asked for it"]
    return [SkyHopV1(ref=None, relation="requested by", label=label, source="reading_durable_turn.request_json")], \
        facts, gaps


# No hard hold limit exists: most roles have no max_hold_sec, and one trial hold ran 25,126 s (config/gpu_pool.yaml).
# A release claiming more than the background cap plus the recall grace (9000 + 600 s) is kept, but the card says it
# may be counted from an old grant (#4239), so a long hold is never silently believed. Pinned to the config in
# orion/sky_trail/tests/test_resolve.py.
LONG_HOLD_S = 9600.0
# How far after the wait a release can land and still be read: one day keeps the read on the generated_at index.
_RELEASE_HORIZON_S = 86400

# A release row overlaps the wait when the lease it ends was held at some time in [start, end]: it was released after
# the wait began, and granted (release time minus held_ms) before the wait ended. The release can land long after the
# wait; the upper bound on generated_at (end + the hold ceiling) keeps the read on the generated_at index.
_OVERLAPS_WAIT = ("generated_at > to_timestamp(:start) "
                  f"AND generated_at <= to_timestamp(:end) + interval '{_RELEASE_HORIZON_S} seconds' "
                  "AND generated_at - coalesce(held_ms, 0) * interval '1 millisecond' < to_timestamp(:end)")


def _holders_during(cards: list[str], start: float, end: float, self_lease: Optional[str], self_holder: str, db: SkyDb,
                    gaps: list[str]) -> list[tuple[str, str, float, int, list[tuple[float, float]]]]:
    """(holder, priority, seconds held inside [start, end], leases, the clipped lease intervals) for every lease on a
    card the waiting lease wanted whose hold overlaps the wait (see _OVERLAPS_WAIT; its release may come later). These are other leases than the waiting one: the waiting lease's
    own rows never name who held the card. The filter is each release's own cards column, so "held gpu1" is read,
    never inferred from the role. A grant always names a card (every role has at least one, RoleSpec.cards
    min_length=1), so there is no role fallback: a wait row with no card is not read at all."""
    params: dict[str, object] = {"start": start, "end": end}
    params.update({f"c{i}": json.dumps([c]) for i, c in enumerate(cards)})
    on = "(" + " OR ".join(f"cards::jsonb @> CAST(:c{i} AS jsonb)" for i in range(len(cards))) + ")"
    rows = db.query(
        f"SELECT lease_id, holder, priority, extract(epoch FROM generated_at) AS t, held_ms "
        f"FROM {rel('gpu_pool_events')} WHERE event = 'released' AND {on} "
        f"AND {_OVERLAPS_WAIT}",
        params,
    )
    total: dict[tuple[str, str], float] = {}
    spans: dict[tuple[str, str], list[tuple[float, float]]] = {}
    seen: set[str] = set()
    repeats = 0
    too_long = 0
    for r in rows:
        # The waiting lease is left out by its lease_id: holder names a service, and another lease of the same service
        # can be what it waited behind. Only a row with no lease_id falls back to the holder.
        own = (str(r.get("lease_id")) == self_lease) if (self_lease and r.get("lease_id") is not None) \
            else r.get("holder") == self_holder
        if own or r.get("held_ms") is None or r.get("t") is None:
            continue
        # `released` is the lease graph's only final state (orion/gpu_pool/lease_graph.py FINAL): no transition leaves
        # it, so one lease is released once. A second row for the same lease_id is a duplicate write, not more
        # contention; it is skipped (it would double the hold and fake an overlap) and said as a gap, not hidden.
        if (lease := r.get("lease_id")) is not None:
            if str(lease) in seen:
                repeats += 1
                continue
            seen.add(str(lease))
        t, held = float(r["t"]), float(r["held_ms"]) / 1000.0
        if held > LONG_HOLD_S:
            too_long += 1
        overlap = min(t, end) - max(t - held, start)
        if overlap > 0:
            key = (str(r.get("holder")), str(r.get("priority") or "?"))
            total[key] = total.get(key, 0.0) + overlap
            spans.setdefault(key, []).append((max(t - held, start), min(t, end)))
    if repeats:
        gaps.append(f"{repeats} release row(s) in the wait repeat a lease_id already counted; a lease is released "
                    "once, so these are duplicate writes and were skipped")
    if too_long:
        gaps.append(f"{too_long} release row(s) here claim a hold over {int(LONG_HOLD_S)} s; such a hold can be "
                    "counted from an old grant (#4239), so their times may be too long")
    return sorted(((h, p, s, len(spans[(h, p)]), spans[(h, p)]) for (h, p), s in total.items()), key=lambda x: -x[2])


def _grants_in_wait(cards: list[str], start: float, end: float, self_lease: Optional[str], self_holder: str,
                    db: SkyDb, gaps: list[str]) -> Optional[int]:
    """Other leases granted one of these cards inside the wait (None when the read failed). Each is evidence somebody
    took the card even when no counted release row covers the wait."""
    params: dict[str, object] = {"start": start, "end": end, "me": self_lease or self_holder}
    who = "lease_id" if self_lease else "holder"
    params.update({f"c{i}": json.dumps([c]) for i, c in enumerate(cards)})
    on = "(" + " OR ".join(f"cards::jsonb @> CAST(:c{i} AS jsonb)" for i in range(len(cards))) + ")"
    got = soft_query(
        db,
        f"SELECT count(*) AS n FROM {rel('gpu_pool_events')} WHERE event = 'granted' AND {on} "
        f"AND {who} IS DISTINCT FROM :me AND generated_at >= to_timestamp(:start) AND generated_at < to_timestamp(:end)",
        params,
        gaps,
    )
    return int(got[0].get("n") or 0) if got else None


# A release row the card filter can place names its cards as a JSON array holding at least one string. Anything else
# (SQL NULL, JSON null, [], a bare string, an object, an array with no string in it) is counted as unplaced, so a new
# shape from a producer shows up as a number on the card instead of vanishing from both the holders and the count.
# An array with one string beside junk (["gpu1", null]) is placed by the holder read, so it is not counted twice.
_UNPLACED_CARDS = ("(CASE WHEN cards IS NULL THEN true "
                   "WHEN jsonb_typeof(cards::jsonb) <> 'array' THEN true "
                   "WHEN jsonb_array_length(cards::jsonb) = 0 THEN true "
                   "ELSE NOT EXISTS (SELECT 1 FROM pg_catalog.jsonb_array_elements(cards::jsonb) AS e "
                   "WHERE jsonb_typeof(e) = 'string') END)")


def _swaps_in_wait(cards: list[str], start: float, end: float, db: SkyDb, gaps: list[str]) -> Optional[int]:
    """Model swaps on these cards inside the wait (swap_started / swapped rows; None when the read failed). A wait with
    no holder is often the card loading another model, not a lease holding it."""
    params: dict[str, object] = {"start": start, "end": end}
    params.update({f"c{i}": json.dumps([c]) for i, c in enumerate(cards)})
    on = "(" + " OR ".join(f"cards::jsonb @> CAST(:c{i} AS jsonb)" for i in range(len(cards))) + ")"
    got = soft_query(
        db,
        f"SELECT count(*) AS n FROM {rel('gpu_pool_events')} WHERE event IN ('swap_started', 'swapped') AND {on} "
        "AND generated_at >= to_timestamp(:start) AND generated_at < to_timestamp(:end)",
        params,
        gaps,
    )
    return int(got[0].get("n") or 0) if got else None


def _unnamed_releases(start: float, end: float, self_lease: Optional[str], self_holder: str, db: SkyDb,
                      gaps: list[str]) -> int:
    """Release rows overlapping the wait that the holder read cannot place (#4239): every row whose cards is not a JSON array
    holding at least one string. One of them may have held the card, so the card says how many instead of reading their
    absence as nobody."""
    got = soft_query(
        db,
        f"SELECT count(*) AS n FROM {rel('gpu_pool_events')} WHERE event = 'released' AND {_UNPLACED_CARDS} "
        f"AND {'lease_id' if self_lease else 'holder'} IS DISTINCT FROM :me AND {_OVERLAPS_WAIT}",
        {"me": self_lease or self_holder, "start": start, "end": end},
        gaps,
    )
    return int(got[0].get("n") or 0) if got else 0


def _first_overlap(shown: list[tuple[str, str, float, int, list[tuple[float, float]]]]) -> Optional[tuple[str, str]]:
    """The first two shown holders whose leases ran at the same time (by more than 1 s), else None."""
    for i, (h1, _, _, _, s1) in enumerate(shown):
        for h2, _, _, _, s2 in shown[i + 1:]:
            if any(min(b1, b2) - max(a1, a2) > 1.0 for a1, b1 in s1 for a2, b2 in s2):
                return h1, h2
    return None


def gpu_pool_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    out = generic_hop(ev, db)
    if out.row is None:
        return out
    f = out.row.fields
    holder, event = str(f.get("holder") or "?"), str(f.get("event") or "?")
    role, cards, priority = str(f.get("role") or "?"), f.get("cards") or [], str(f.get("priority") or "?")
    waited = f.get("waited_ms")
    # gpu_pool_events.detail is the grant blob (url, model file), not a reason: only `reason` explains a row.
    out.detail = detail_of({"reason": f.get("reason")})
    card_words = ", ".join(str(c) for c in cards) if isinstance(cards, list) else str(cards)
    src = "gpu_pool_events"
    out.facts += [
        SkyFactV1(name="holder", value=holder, source=f"{src}.holder"),
        SkyFactV1(name="event", value=event, source=f"{src}.event"),
        SkyFactV1(name="priority", value=priority, source=f"{src}.priority"),
        SkyFactV1(name="role / cards", value=f"{role} / {card_words}", source=f"{src}.role, {src}.cards"),
    ]
    if waited is not None:
        out.facts.append(SkyFactV1(name="waited", value=duration_words(waited), source=f"{src}.waited_ms"))
    if f.get("reason"):
        out.facts.append(SkyFactV1(name="reason", value=f.get("reason"), source=f"{src}.reason"))

    who = f"{holder} ({priority})"
    if holder.startswith("durable-runs:"):
        run_id = holder.split(":", 1)[1]
        runs = soft_query(db, f"SELECT workflow, terminal FROM {rel('durable_run_workflow')} WHERE run_id = :r",
                          {"r": run_id}, out.gaps)
        if runs:
            wf, term = runs[0].get("workflow"), runs[0].get("terminal") or "not finished"
            out.trail.append(SkyHopV1(ref=None, relation="the waiting run", label=f"durable run {run_id}: {wf}, {term}",
                                      source="durable_run_workflow"))
            out.facts.append(SkyFactV1(name="durable run", value=f"{wf} ({term})", source="durable_run_workflow"))
            if wf == "reading.turn":
                who = f"A {priority} reading run"
        if run_id.startswith("reading-"):
            trail, facts, gaps = _reading_of(run_id, db)
            out.trail += trail
            out.facts += facts
            out.gaps += gaps

    wait_words = duration_words(waited)
    if event == "granted":
        subject = who.split(" (")[0][:60].removeprefix("A ")
        out.title = f"{subject[:1].upper()}{subject[1:]} waited {wait_words} for a GPU"
        out.plain.append(f"{who} waited {wait_words} for the {role} GPU ({card_words}), then got it.")
        out.plain.append("\"Granted\" means it worked; nothing failed.")
        # Every granted wait is read, whatever its length: the gpu_wait card exists from 500 ms, and a card that is
        # silent about who held the GPU reads like nobody did. Each card names holders or says it cannot.
        waited_any = bool(waited) and float(waited) > 0
        card_list = [str(c) for c in cards] if isinstance(cards, list) else []
        held, read_ok, unnamed, granted = [], False, 0, None
        lease = str(f.get("lease_id")) if f.get("lease_id") else None
        end = float(ev.get("at") or 0.0)
        start = end - float(waited or 0.0) / 1000.0
        if waited_any and ev.get("at") is None:
            out.gaps.append("the wait has no time, so its window is unknown and no holder was read")
        elif waited_any and not card_list:
            # No grant writes this shape today (every role has a card); if one does, say so and do not guess a card.
            out.plain.append("This wait row names no usable card, so this card cannot say who held the GPU.")
        elif waited_any:
            try:
                held = _holders_during(card_list, start, end, lease, holder, db, out.gaps)
                read_ok = True
            except SkyDbError as exc:
                out.gaps.append(gap_of(exc))
            unnamed = _unnamed_releases(start, end, lease, holder, db, out.gaps)
            if read_ok:
                granted = _grants_in_wait(card_list, start, end, lease, holder, db, out.gaps)
        if unnamed:
            out.facts.append(SkyFactV1(name="release rows in the wait that name no usable card",
                                       value=str(unnamed),
                                       source="gpu_pool_events released rows with no usable cards (#4239)"))
        if read_ok and not held:
            # An empty holder list is missing data, not a claim that nobody held the card.
            rows_words = "1 release row in the wait names" if unnamed == 1 else f"{unnamed} release rows in the wait name"
            out.plain.append(f"No other holder's release row on {card_words} covers part of the wait, so this card "
                             "cannot say who held it" + (f"; {rows_words} no usable card, and one of them may have."
                                                         if unnamed else "."))
            # Name which read came back empty: a grant inside the wait means somebody took the card even though
            # no release covers the wait yet (that lease may still be held).
            if granted:
                leases = "1 other lease was" if granted == 1 else f"{granted} other leases were"
                out.plain.append(f"{leases} granted {card_words} during the wait, so the card was taken; no release "
                                 "row this card could count covers the wait (the lease may still be held).")
            elif granted == 0:
                out.plain.append(f"No other lease was granted {card_words} during the wait either.")
            if granted == 0 and _swaps_in_wait(card_list, start, end, db, out.gaps):
                out.plain.append(f"{card_words} was swapping models during the wait, so the wait was the model "
                                 "loading, not another lease holding the card.")
        for h, p, s, n, _ in held[:TOP_HOLDERS]:
            over = f", in total over {n} leases" if n > 1 else ""
            out.trail.append(SkyHopV1(ref=None, relation="held the card",
                                      label=f"{h} ({p}) held it {duration_words(s * 1000)} of the wait{over}",
                                      source="gpu_pool_events released rows whose hold overlaps the wait"))
        shown = held[:TOP_HOLDERS]
        if shown and sum(x[2] for x in shown) > end - start + 1:
            # Each line is one holder's total over its leases. A pair is named only when two shown lines overlapped by
            # more than 1 s; otherwise the words name no cause (one holder's own leases, or many sub-second handoffs).
            pair = _first_overlap(shown)
            why = (f"{pair[0]} and {pair[1]} held {card_words} at the same time" if pair
                   else "some leases ran at the same time")
            out.plain.append(f"Each holder's time below is its total over all its leases. {why} ({card_words} serves "
                             "more than one lease at once), so the times add up to more than the wait.")
        if len(held) > TOP_HOLDERS:
            out.facts.append(SkyFactV1(name="other holders in the wait", value=str(len(held) - TOP_HOLDERS),
                                       source="gpu_pool_events released rows whose hold overlaps the wait"))
        if priority == "background" and any(x[1] == "system" for x in held):
            out.plain.append("Background work waits behind system work by design.")
    else:
        out.title = f"GPU pool: {holder} {event}"
        reason = f" Reason: {f.get('reason')}." if f.get("reason") else ""
        out.plain.append(f"The GPU pool recorded \"{event}\" for {who} on the {role} GPU ({card_words}).{reason}")
    return out


_REVIEW_BRIEF_ID = re.compile(r"^rb:\d+:[0-9a-f]{10}$")


def _organ_phrase(organs: list[str], organ_map: str | None) -> str:
    names = ", ".join(organs) if organs else "none named"
    if organs and organ_map == "write":
        return f"Organs (from changed files): {names}"
    if organs and organ_map == "prompt":
        return f"Organs (from the map I was shown): {names}"
    return f"Organs: {names}"


def _review_names(raw: Any) -> list[str]:
    if isinstance(raw, Mapping):
        return [str(k) for k, v in raw.items() if v]
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x or "").strip()]
    return []


def body_change_review_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """One written review brief. The experience payload always supplies the plain. The SQL mirror is optional.

    The mirror's primary key is turn_id, and the experience points at the brief id, so the generic hop cannot
    find the row. A code record says ``code record``. It does not say a body change was noticed.
    """
    out = HopResult()
    payload = ev.get("payload_json") if isinstance(ev.get("payload_json"), Mapping) else {}
    brief_id = str(payload.get("brief_id") or ev.get("source_ref") or "")
    pr = payload.get("pr_number")
    organs = _review_names(payload.get("organ_ids"))
    flags = _review_names(payload.get("flags"))
    organ_map = payload.get("organ_map") if payload.get("organ_map") in ("prompt", "write") else None
    code = str(ev.get("verdict") or "") == "code_record" or not payload.get("has_impact")
    words = "code record" if code else "impact recorded"
    organ_phrase = _organ_phrase(organs, organ_map)
    flag_words = ", ".join(flags) if flags else "none"
    out.plain.append(f"PR #{pr}: {words}. {organ_phrase}. Flags: {flag_words}.")
    if brief_id:
        out.plain.append(f"dig review-brief {brief_id}.")
    if pr is not None:
        out.plain.append(f"dig field-note {pr}.")
    if _REVIEW_BRIEF_ID.fullmatch(brief_id):
        out.trail.append(SkyHopV1(ref=f"review_brief:{brief_id}", relation="review brief",
                                  label=brief_id, source="temporal_self_event.payload_json.brief_id"))
        gaps: list[str] = []
        mirror = soft_query(
            db,
            "SELECT brief_id, pr_number, NULLIF(btrim(payload_json->>'impact'), '') AS impact, "
            "NULLIF(btrim(payload_json->>'refusal_reason'), '') AS refusal_reason, "
            "(fence_json IS NOT NULL) AS had_fence "
            f"FROM {rel('body_change_review_event')} WHERE brief_id = :b LIMIT 1",
            {"b": brief_id}, gaps)
        out.gaps.extend(gaps)
        if not gaps and not mirror:
            out.gaps.append(f"review brief {brief_id} is not in the SQL mirror")
        elif mirror and not code:
            impact = " ".join(str(mirror[0].get("impact") or "").split())
            if impact:
                out.plain[0] = f"PR #{pr}: {impact}. {organ_phrase}. Flags: {flag_words}."
        elif mirror and code:
            reason = " ".join(str(mirror[0].get("refusal_reason") or "").split())
            had_fence = mirror[0].get("had_fence")
            if isinstance(had_fence, str):
                had_fence = had_fence.strip().lower() in {"t", "true", "1"}
            else:
                had_fence = bool(had_fence)
            if reason:
                mark = f"a refused claim (reason: {reason})"
            elif had_fence:
                mark = "no impact line written"
            else:
                mark = "no review fence"
            out.plain[0] = f"PR #{pr}: {mark}. {organ_phrase}. Flags: {flag_words}."
    else:
        out.gaps.append("no review brief id on this experience")
    trail, cgaps = corr_hop(ev.get("correlation_id"), str(ev.get("event_id") or ""), db)
    out.trail.extend(trail)
    out.gaps.extend(cgaps)
    return out


def choice_sitting_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """One sitting is several personality_choice rows, so there is no single source row: each pick opens by its own ref."""
    out = HopResult()
    out.trail, out.gaps = corr_hop(ev.get("correlation_id"), str(ev.get("event_id") or ""), db)
    out.trail += related_hops(ev.get("related_refs"))
    payload = ev.get("payload_json") if isinstance(ev.get("payload_json"), Mapping) else {}
    ids = payload.get("choice_ids")
    named = sum(1 for h in out.trail if str(h.ref or "").startswith("personality_choice:"))
    if isinstance(ids, list) and len(ids) > named:
        out.gaps.append(f"this sitting has {len(ids)} stored choices; {named} are linked here, the rest are in payload choice_ids")
    return out


def _pursuit_words(f: Mapping[str, Any]) -> str:
    """What one moment of a pursuit was, in plain words. Only a choice is told as Orion's."""
    v, turn = str(f.get("verdict") or ""), f"turn {f.get('turn_no')}"
    if v == "waiting":
        what = {"now": "go on now", "at": f"come back at {f.get('wake_at')}", "wait": f"wait for {f.get('wait_ref')}"}
        return f"At the end of {turn} Orion chose to {what.get(str(f.get('next_kind')), 'wait')}."
    if v == "starved":
        held = f.get("held_sec")
        return ("A turn was due and got no place" + (f" for {duration_words(float(held) * 1000)}" if _is_number(held) else "")
                + (f", held by {f['held_by']}" if f.get("held_by") else "") + ". Orion did not choose this.")
    if v == "stopped":
        return f"It was stopped by {f.get('said_by')}. What is on the trail stays."
    if v == "turn_ended" and f.get("ran") is False:
        return f"{turn.capitalize()} never got its place."
    said = {"opened": "Orion took this up on purpose.", "picked_up": f"Orion picked it up again, as {turn}.", "turn_ended": f"{turn.capitalize()} ended.",
            "paused": f"{turn.capitalize()} ended with no choice of what is next, so nothing goes on by itself.",
            "finished": "Orion finished it.", "let_go": "Orion let it go. That is a full ending."}
    return said.get(v, f"Its moment was {v!r}.")


def pursuit_moment_hop(ev: Mapping[str, Any], db: SkyDb) -> HopResult:
    """One moment of a pursuit, with what the pursuit is after and where it stands now. The moment's row holds neither."""
    out = generic_hop(ev, db)
    if out.row is None:
        return out
    f, src = out.row.fields, "orion_pursuit_moment"
    pid = str(f.get("pursuit_id") or "")
    because = " ".join(str(f.get("because") or "").split())
    # A turn that took in outside content, or whose end nobody saw: its words are told as such, never as plain words of Orion's.
    ends = soft_query(db, f"SELECT turn_no, outside_sources FROM {rel('orion_pursuit_moment')} WHERE pursuit_id = :p AND verdict = 'turn_ended'",
                      {"p": pid}, out.gaps) or []
    clean = {r.get("turn_no") for r in ends if r.get("outside_sources") is not None and not r["outside_sources"]}
    after = "written after outside content, or in a turn whose end nobody saw"
    out.detail = _clip_detail(because) if because else None
    if out.detail and f.get("said_by") == "orion" and f.get("turn_no") not in clean:
        out.detail = f"({after}) {out.detail}"
    got = soft_query(db, f"SELECT words, state, want_id FROM {rel('orion_pursuit')} WHERE pursuit_id = :p", {"p": pid}, out.gaps)
    if got:
        words = _clip_detail(" ".join(str(got[0].get("words") or "").split()))
        state = str(got[0].get("state") or "?").replace("_", " ")
        out.plain.append(f"A pursuit of Orion's{'' if 1 in clean else f' ({after})'}: \"{words}\".")
        out.facts += [SkyFactV1(name="what Orion is after", value=words, source="orion_pursuit.words"),
                      SkyFactV1(name="where it stands now", value=state, source="orion_pursuit.state")]
        if got[0].get("want_id"):
            out.facts.append(SkyFactV1(name="the want it serves", value=got[0]["want_id"], source="orion_pursuit.want_id"))
        out.trail.append(SkyHopV1(ref=None, relation="its pursuit", label=f"{pid}: {state} now (dig pursue show {pid})", source="orion_pursuit"))
    elif not out.gaps:
        out.gaps.append(f"pursuit {pid} has no row in orion_pursuit")
    out.plain.append(_pursuit_words(f))
    if because:
        out.facts.append(SkyFactV1(name="because", value=out.detail, source=f"{src}.because"))
    if f.get("verdict") == "turn_ended":
        took = f.get("outside_sources")
        words = "nobody knows, so it counts as marked" if took is None else (", ".join(map(str, took)) if took else "none")
        out.facts.append(SkyFactV1(name="outside content in that turn", value=words, source=f"{src}.outside_sources"))
    if f.get("act_id"):
        out.trail.append(SkyHopV1(ref=None, relation="filed as an act", label=f"act:{f['act_id']} (dig act {f['act_id']})", source=f"{src}.act_id"))
    return out


HOPS: dict[str, Hop] = {
    "orion_pursuit_moment": pursuit_moment_hop,
    "personality_choice": choice_sitting_hop,
    "gpu_pool_events": gpu_pool_hop,
    "body_change_review_event": body_change_review_hop,
    "orion_metacog": metacog_hop,
    "substrate_action_outcomes": action_outcome_hop,
    "reverie_question": reverie_question_hop,
}

# Names experiences give as their source that are no table: built from live state, so their words are in the payload.
SNAPSHOT_SOURCES = frozenset({"feeling", "hub", "physiology", "prime_look", "regulation", "rest_mode", "self_monitor", "wiki_ways"})
# Tables the Hub's login must not read whole: Orion reads integration_measure by named columns only.
HUB_LEFT_OUT = frozenset({"integration_measure"})
_SNAPSHOT = "built from a live state snapshot (no stored source row); same-correlation and arc hops cover it"
_GENERIC = "the source row by its key plus same-correlation and arc hops answer what it is"
GENERIC_OK: dict[str, str] = {
    "chat_turn": "the corr: hop opens every turn stage of the chat (cockpit_turn_sighting)",
    "curiosity_run": _GENERIC,
    "visual_run": _GENERIC,
    "visual_deferral": _GENERIC,
    "dream_cycle": _GENERIC,
    "dream_hypothesis": "source row is dream_hypothesis; its arm column is hidden by blind.py",
    "action_outcome": "source row comes through orion_scope.substrate_action_outcomes; arm columns hidden by blind.py",
    "metacog_observation": "source row trigger_reason/summary gives status.detail; corr: hop opens the turn",
    "consolidation_window_close": _GENERIC,
    "attention_row": "the corr: hop opens the chat turn it came from",
    "attention_loop_raised": "the corr: hop opens the chat turn it came from",
    "attention_loop_verdict": _GENERIC,
    "field_dominance_run": _GENERIC,
    "vision_percept": _GENERIC,
    "memory_episode": _GENERIC,
    "presence_transition": _GENERIC,
    "arousal_transition": _SNAPSHOT,
    "retro_play": _GENERIC,
    "retro_look": _GENERIC,
    "street_event": _GENERIC,
    "room_arrival": _GENERIC,
    "embodied_action": "source row is embodied_action by action_id (requested/applied/timeline/witness); same-correlation and arc hops cover it",
    "embodied_body_event": "source row is embodied_body_event by event_id (kind, from/to, detail); same-correlation and arc hops cover it",
    "embodied_roam": "source rows are embodied_roam_segment by roam_id and body_roam_decision by decision_id (the event carries both id lists); same-correlation and arc hops cover it",
    "rest_transition": "the row itself (temporal_self_event) holds the host, the change and who asked",
    "hub_browse": "Hub browse ping (temporal_self_event); same-correlation and arc hops cover it",
    "body_binding": _SNAPSHOT,
    "faculty_status_changed": _SNAPSHOT,
    "office_session": _GENERIC,
    "reading_turn": "the corr: hop opens the reading turn's stages",
    "prediction_surprise": _GENERIC,
    "prime_thought": _GENERIC,
    "experiment_result": _GENERIC,
    "dream_day": _GENERIC,
    "reverie_question": _GENERIC,
    "intention_close": _GENERIC,
    "day_letter": _GENERIC,
    "personality_choice": _GENERIC,
    "goal_episode": _GENERIC,
    "project_step": _GENERIC,
    "rhythm_measure": _GENERIC,
    "finding_bet": _GENERIC,
    "expectation_result": _GENERIC,
    "name_told": "the row itself (temporal_self_event) holds the name, camera, visit and belief id; the corr: hop opens the turn that carried it",
    "name_correction": _GENERIC,
    "who_told": _GENERIC,
    "autopilot_turn": "source rows are chat_autopilot_line by message_id (one per line, with the words); the corr: hop opens the turn",
    "someone_moment": _GENERIC,  # one act on somebody Orion opened
    "with_you_ask": _GENERIC,  # one event of a with-you ask
    "orion_want": _GENERIC,  # issue #4693: one act on one of Orion's wants
    "replica_thought": _GENERIC,
    "exploration_finding": "source row is exploration_finding by finding_id (things, evidence_refs, measure); its look is orion_scope.scout_look",
    "chore": "the row itself (temporal_self_event) holds the issue, the verdict and the act",
    "letter_chore": "the row itself (temporal_self_event) holds the letter date, the verdict, the act and the run",
    "camera_switch": "the row itself (temporal_self_event) holds the camera and whether it was turned off or on",
    "camera_answer": "the row itself (temporal_self_event) holds the camera, the time of the picture, the question, the answer and the thought that asked",
    "feeling_transition": "the row itself (temporal_self_event) holds the FeelingTransitionV1 coordinates, causes, evidence_refs, and arousal freshness audit",
    "integration_measure": _GENERIC,
    "feeling_noticed": "the row itself (temporal_self_event) holds the change's id, the run or chat it reached, and Orion's own words. withdrawn_at: Orion took those words back, so do not quote them",
    "feeling_rollup_lane_failed": "the row itself (temporal_self_event) holds the local day and the error class of the first failed rollup write",
    "mind_change": "source row is mind_change by change_id: the old words, the new ones, the reason and the two times",
    "look_back_day": "the row itself (temporal_self_event) holds the day and the act ids; what Orion said is in dig look-back alone",
    "wonder_sitting": "the row itself (temporal_self_event) holds the sitting outcome; turns, stands, and meetings stay closed to orion_readonly until test 2 is read",
    "understanding_version": "source row is understanding_version by version_id; its claims are in understanding_claim, each with the events it cites",
    "way_moment": "file-backed wiki_ways snapshot; the row itself holds the slug, version, verdict, and clean title, or why the title is withheld",
    "reverie_chain": "retired kind (history rows only); generic hop",
    "expectation_verdict": "retired kind (history rows only); generic hop",
}

_TABLE_RE = re.compile(r"""table=["'](\w+)["']""")


def adapter_tables(fn: Callable[..., Any]) -> set[str]:
    """The source tables an adapter names (``_event(..., table="x")``), read from its code."""
    try:
        return set(_TABLE_RE.findall(inspect.getsource(fn)))
    except (OSError, TypeError):
        return set()


def uncovered_kinds(registries: Iterable[Mapping[str, Callable[..., Any]]] | None = None) -> list[str]:
    """Kinds with neither a hand-written hop for every table they name nor a GENERIC_OK reason."""
    if registries is None:
        from orion.temporal_self.history_sources import HISTORY_ADAPTERS
        from orion.temporal_self.sources import ADAPTERS

        registries = (ADAPTERS, HISTORY_ADAPTERS)
    missing = []
    for reg in registries:
        for kind, fn in reg.items():
            tables = adapter_tables(fn)
            if kind in GENERIC_OK or (tables and tables <= set(HOPS)):
                continue
            missing.append(kind)
    return sorted(missing)
