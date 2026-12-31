"""``resolve(ref, db) -> SkyDossierV1``: one registry for every kind of thing on the Inner Sky.

Deterministic: facts from rows, sentences from templates, no model. A hop the role cannot read, a row past
retention, a link with no message ids: each becomes a ``gaps`` entry, never an error and never an empty trail
shown as if nothing were there.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, get_args
from zoneinfo import ZoneInfo

from orion.schemas.sky_dossier import SkyDossierV1, SkyFactV1, SkyHopV1, SkyRowV1, SkyStatusV1
from orion.schemas.temporal_self import split_citing_ref
from orion.sky_trail.blind import hidden_gap, keeps_arm, scrub
from orion.sky_trail.db import NoGrant, SkyDb, SkyDbError
from orion.sky_trail.hops import (GENERIC_HOP, HOPS, HopResult, clip_value, corr_hop, detail_of, duration_words, gap_of,
                                  soft_query, source_row)
from orion.sky_trail.refs import SkyRef, check_shape, parse_sky_ref
from orion.sky_trail.relations import rel
from orion.sky_trail.retention import retention_gap
from orion.sky_trail.verdicts import VERDICT_NOT_JUDGED, rule_of, severity_of, verdict_is_classified

ZONE = ZoneInfo("America/Denver")
MAX_PAYLOAD_FACTS = 12
CORR_EXPERIENCES = 30
CORR_STAGES = 40
ORGAN_RECENT = 8
ARC_RECENT = 8
DETAIL_KEYS = ("reason", "reasons", "detail", "error", "why", "summary")
# What an organ's card counts as trouble: the page's own window (inner_sky_routes.WINDOW_HOURS), newest first.
TROUBLE_HOURS = 12
TROUBLE_SHOWN = 6
TROUBLE_SCAN = 5000
TROUBLE_WORD = {"red": "broke", "amber": "went wrong"}
READ_FAILED = ("no read grant", "a hop read failed", "source row")  # gaps that mean "not read", never "nothing there"
NO_TABLE = "is not a stored table"  # hops.source_row: this kind has no row to read, which is not "no reason stored"
# The page draws a service red for about 20 s when it passes one hour of silence, then dim (inner-sky.js, LIVE_SEC).
SILENT_AFTER_SEC = 3600
JUST_SILENT_SEC = 120
# The bus always talks, so when no service at all has a newer time than this, the graph's recorder stopped, not the services.
GRAPH_STALE_SEC = 300
# The recorder's average keeps 80% of itself at each hop (MIRROR_GRAPH_EWMA_ALPHA 0.2), so under this many hops the
# first ones still weigh on a link's "usual" time and it is a rough guess.
LINK_FEW_HOPS = 15

GraphRead = Callable[[], Mapping[str, Any]]


def _epoch(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    text = str(value).strip().replace(" ", "T", 1)
    if len(text) > 3 and text[-3] in "+-" and text[-2:].isdigit():
        text += ":00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


def clock(epoch: Optional[float]) -> str:
    if epoch is None:
        return "an unknown time"
    dt = datetime.fromtimestamp(epoch, ZONE)
    return dt.strftime("%Y-%m-%d %-I:%M %p %Z")


def _words(kind: str) -> str:
    return kind.replace("_", " ")


def a_or_an(word: str) -> str:
    return ("an " if str(word)[:1].lower() in "aeiou" else "a ") + str(word)


class _Ctx:
    def __init__(self, db: SkyDb, organ_of: Mapping[str, str], organs: Iterable[str], graph: Optional[GraphRead],
                 read_at: float) -> None:
        self.db, self.organ_of, self.organs, self.graph, self.read_at = db, organ_of, tuple(organs), graph, read_at


def _dossier(ref: SkyRef, ctx: _Ctx, **kw: Any) -> SkyDossierV1:
    gaps = list(dict.fromkeys(kw.pop("gaps", [])))  # keep order, drop repeats
    trail = kw.pop("trail", [])
    if not trail and not gaps:
        gaps = ["nothing links this to another row"]
    return SkyDossierV1(ref=str(ref), dig=f"dig sky {ref}", read_at=ctx.read_at, gaps=gaps, trail=trail, **kw)


def _not_found(ref: SkyRef, ctx: _Ctx, what: str, extra_gaps: list[str] | None = None) -> SkyDossierV1:
    return _dossier(ref, ctx, title=f"{what} not found", plain=f"No {what} with id {ref.id} is stored now.",
                    status=SkyStatusV1(severity="unknown", rule="not found"),
                    gaps=[retention_gap(ref.kind, ctx.db), *(extra_gaps or [])])


def _no_grant(ref: SkyRef, ctx: _Ctx, table: str) -> SkyDossierV1:
    return _dossier(ref, ctx, title=f"{ref.kind} could not be read", plain=f"This reader has no grant on {table}.",
                    status=SkyStatusV1(severity="unknown", rule="no read grant"), gaps=[f"no read grant on {table}"])


# --- experience ------------------------------------------------------------------------------------------------

EVENT_COLUMNS = ("event_id, extract(epoch FROM occurred_at) AS at, source_kind, source_table, source_ref, "
                 "correlation_id, subject_ref, related_refs, label, verdict, payload_json, salience")


def _experience_facts(ev: Mapping[str, Any], organ: str) -> list[SkyFactV1]:
    t = "temporal_self_event"
    facts = [
        SkyFactV1(name="kind", value=ev.get("source_kind"), source=f"{t}.source_kind"),
        SkyFactV1(name="organ", value=organ, source="config/integration/organs.yaml"),
        SkyFactV1(name="when", value=clock(_epoch(ev.get("at"))), source=f"{t}.occurred_at"),
        SkyFactV1(name="verdict", value=ev.get("verdict"), source=f"{t}.verdict"),
        SkyFactV1(name="salience", value=ev.get("salience"), source=f"{t}.salience"),
        SkyFactV1(name="source", value=f"{ev.get('source_table')}:{ev.get('source_ref')}",
                  source=f"{t}.source_table, {t}.source_ref"),
    ]
    for name in ("correlation_id", "subject_ref"):
        if ev.get(name):
            facts.append(SkyFactV1(name=name.replace("_", " "), value=ev.get(name), source=f"{t}.{name}"))
    payload = ev.get("payload_json") if isinstance(ev.get("payload_json"), Mapping) else {}
    for k, v in list(payload.items())[:MAX_PAYLOAD_FACTS]:
        if v in (None, "", [], {}):
            continue
        facts.append(SkyFactV1(name=f"payload.{k}", value=clip_value(v, 300), source=f"{t}.payload_json"))
    return facts


def _resolve_experience(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    from orion.feeling.noticed import NOTICED_KIND, without_taken_back
    from orion.temporal_self.now import now_label

    try:
        rows = ctx.db.query(f"SELECT {EVENT_COLUMNS} FROM {rel('temporal_self_event')} WHERE event_id = :id",
                            {"id": ref.id})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    if not rows:
        return _not_found(ref, ctx, "experience")
    raw = rows[0]
    kind = str(raw.get("source_kind") or "")
    payload = raw.get("payload_json") if isinstance(raw.get("payload_json"), Mapping) else {}
    ev, hidden = scrub("temporal_self_event", raw,
                       keep=frozenset({"payload_json.arm"}) if keeps_arm(kind, payload) else frozenset())
    gaps = [hidden_gap("temporal_self_event", hidden)] if hidden else []
    if kind == NOTICED_KIND and payload:
        ev["payload_json"] = without_taken_back(ev["payload_json"])
        if payload.get("withdrawn_at"):
            gaps.append("Orion took their words back, so they are not shown here")
    organ = ctx.organ_of.get(kind, "unregistered")
    hop = HOPS.get(str(ev.get("source_table") or ""), GENERIC_HOP)
    res: HopResult = hop(ev, ctx.db)
    payload = ev.get("payload_json") if isinstance(ev.get("payload_json"), Mapping) else {}
    label = now_label(kind, ev.get("label"), ev.get("verdict"), payload)
    severity, rule = rule_of(ev.get("verdict"), payload)
    detail = res.detail or detail_of({k: payload.get(k) for k in DETAIL_KEYS})
    if not detail and severity == "amber" and ev.get("verdict") == "crossed" and None not in (payload.get("max_raw"), payload.get("threshold")):
        p = payload.get("probability")
        detail = (f"{payload.get('series_id')} reached {payload.get('max_raw')}, at or over its {payload.get('name')} line "
                  f"of {payload.get('threshold')}." + (f" The forecast had given that {p:.0%}." if isinstance(p, (int, float)) else ""))
    if severity in ("red", "amber") and not detail:
        gaps.append("no reason text on the source row or in the experience payload")
    at = _epoch(ev.get("at"))
    plain = res.plain or [f"{organ.capitalize()} recorded {a_or_an(_words(kind))} at {clock(at)}: {label}."]
    if ev.get("verdict") and not res.plain:
        plain.append(f"Its own verdict was \"{ev.get('verdict')}\", which reads {severity}.")
    facts = _experience_facts(ev, organ) + res.facts
    row = res.row or SkyRowV1(table="temporal_self_event", key=f"event_id={ref.id}",
                              fields={k: clip_value(v) for k, v in ev.items()})
    title = res.title or (label[:1].upper() + label[1:])[:160]
    return _dossier(ref, ctx, title=title, plain=" ".join(plain), at=at,
                    status=SkyStatusV1(severity=severity, rule=rule, detail=detail),
                    facts=facts, trail=res.trail, row=row, gaps=gaps + res.gaps)


# --- cite ------------------------------------------------------------------------------------------------------

def _resolve_cite(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    try:
        rows = ctx.db.query(
            "SELECT use_id, event_id, citing_organ, citing_ref, shown_id, extract(epoch FROM cited_at) AS at "
            f"FROM {rel('experience_use')} WHERE use_id = :id", {"id": ref.id})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    if not rows:
        return _not_found(ref, ctx, "citation")
    u = rows[0]
    at = _epoch(u.get("at"))
    event_id, organ, raw_citing = str(u["event_id"]), str(u["citing_organ"]), str(u.get("citing_ref") or "")
    # A cite code wrote (|seed: reverie #4090, |arc: stance #4097) is not the organ's own model cite (#4241).
    citing, mark, via_ref = split_citing_ref(raw_citing)
    trail = [SkyHopV1(ref=f"experience:{event_id}", relation="cited experience", label=event_id,
                      source="experience_use.event_id")]
    gaps: list[str] = []
    found = soft_query(ctx.db, f"SELECT 1 AS ok FROM {rel('temporal_self_event')} WHERE event_id = :e",
                       {"e": citing}, gaps) if citing else []
    if found:
        trail.append(SkyHopV1(ref=f"experience:{citing}", relation="cited by", label=f"{organ}: {citing}",
                              source="experience_use.citing_ref"))
    elif citing:
        trail.append(SkyHopV1(ref=None, relation="cited by", label=f"{organ}: {citing}",
                              source="experience_use.citing_ref"))
    src = "experience_use"
    facts = [SkyFactV1(name="citing organ", value=organ, source=f"{src}.citing_organ"),
             SkyFactV1(name="cited at", value=clock(at), source=f"{src}.cited_at"),
             SkyFactV1(name="citing ref", value=raw_citing, source=f"{src}.citing_ref"),
             SkyFactV1(name="shown id", value=u.get("shown_id"), source=f"{src}.shown_id")]
    if mark == "seed":
        facts.append(SkyFactV1(name="cite written by", value=f"code, via seed {via_ref} (not {organ}'s model)",
                               source=f"{src}.citing_ref"))
        return _dossier(ref, ctx, title=f"Code linked an experience to {organ}'s work (via seed)", at=at,
                        plain=f"Code, not {organ}'s model, linked the experience {event_id} to {citing} at {clock(at)}: "
                              f"that work grew from {via_ref}, and this experience is about {via_ref} (exact id "
                              f"match). {organ.capitalize()} did not cite it itself.",
                        status=SkyStatusV1(severity="normal", rule="a citation has no verdict"), facts=facts,
                        trail=trail, row=SkyRowV1(table=src, key=f"use_id={ref.id}",
                                                  fields={k: clip_value(v) for k, v in u.items()}), gaps=gaps)
    if mark == "arc":
        facts.append(SkyFactV1(name="cite written by", value=f"code, via arc {via_ref} (not {organ}'s model)",
                               source=f"{src}.citing_ref"))
        return _dossier(ref, ctx, title=f"Code linked an experience to {organ}'s work (via arc)", at=at,
                        plain=f"Code, not {organ}'s model, linked the experience {event_id} to {citing} at {clock(at)}: "
                              f"the stance named arc {via_ref}, and this experience sits behind that arc. "
                              f"{organ.capitalize()} did not cite this experience one by one.",
                        status=SkyStatusV1(severity="normal", rule="a citation has no verdict"), facts=facts,
                        trail=trail, row=SkyRowV1(table=src, key=f"use_id={ref.id}",
                                                  fields={k: clip_value(v) for k, v in u.items()}), gaps=gaps)
    if mark is not None:
        # Future CODE_CITE_MARKS kinds: still code-written, never the organ's model (Orion PR #4456 Q8).
        facts.append(SkyFactV1(name="cite written by",
                               value=f"code, via {mark} {via_ref or ''} (not {organ}'s model)".strip(),
                               source=f"{src}.citing_ref"))
        return _dossier(ref, ctx, title=f"Code linked an experience to {organ}'s work (via {mark})", at=at,
                        plain=f"Code, not {organ}'s model, linked the experience {event_id} to {citing} at {clock(at)} "
                              f"via {mark} {via_ref or '(unnamed)'}.".strip(),
                        status=SkyStatusV1(severity="normal", rule="a citation has no verdict"), facts=facts,
                        trail=trail, row=SkyRowV1(table=src, key=f"use_id={ref.id}",
                                                  fields={k: clip_value(v) for k, v in u.items()}), gaps=gaps)
    return _dossier(ref, ctx, title=f"{organ.capitalize()} used an experience", at=at,
                    plain=f"{organ.capitalize()} cited the experience {event_id} at {clock(at)}, while working on "
                          f"{citing or 'an unnamed piece of work'}.",
                    status=SkyStatusV1(severity="normal", rule="a citation has no verdict"), facts=facts,
                    trail=trail, row=SkyRowV1(table=src, key=f"use_id={ref.id}",
                                              fields={k: clip_value(v) for k, v in u.items()}), gaps=gaps)


# --- corr ------------------------------------------------------------------------------------------------------

def _resolve_corr(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    from orion.temporal_self.now import now_label

    gaps: list[str] = []
    try:
        evs = ctx.db.query(
            f"SELECT event_id, extract(epoch FROM occurred_at) AS at, source_kind, label, verdict, payload_json "
            f"FROM {rel('temporal_self_event')} WHERE correlation_id = :c ORDER BY occurred_at LIMIT {CORR_EXPERIENCES}",
            {"c": ref.id})
    except SkyDbError as exc:
        evs, gaps = [], [gap_of(exc)]
    try:
        stages = ctx.db.query(
            "SELECT seq, stage, status, visor_line, extract(epoch FROM ts AT TIME ZONE 'UTC') AS at "
            f"FROM {rel('cockpit_turn_sighting')} WHERE correlation_id = :c ORDER BY seq LIMIT {CORR_STAGES}",
            {"c": ref.id})
    except SkyDbError as exc:
        stages = []
        gaps.append(gap_of(exc))
    if not evs and not stages:
        return _not_found(ref, ctx, "correlation", gaps)
    trail: list[SkyHopV1] = []
    times: list[float] = []
    for e in evs:
        kind = str(e.get("source_kind") or "")
        payload = e.get("payload_json") if isinstance(e.get("payload_json"), Mapping) else {}
        label = now_label(kind, e.get("label"), e.get("verdict"), payload)
        trail.append(SkyHopV1(ref=f"experience:{e['event_id']}", relation="experience",
                              label=f"{clock(_epoch(e.get('at')))} {label}"[:200],
                              source="temporal_self_event.correlation_id"))
        if (t := _epoch(e.get("at"))) is not None:
            times.append(t)
    for s in stages:
        trail.append(SkyHopV1(ref=None, relation="turn stage",
                              label=f"{s.get('seq')}. {s.get('stage')}: {s.get('status')} {s.get('visor_line') or ''}"[:200],
                              source="cockpit_turn_sighting"))
        if (t := _epoch(s.get("at"))) is not None:
            times.append(t)
    if len(evs) >= CORR_EXPERIENCES or len(stages) >= CORR_STAGES:
        gaps.append(f"list cut at {CORR_EXPERIENCES} experiences / {CORR_STAGES} stages")
    t0, t1 = (min(times), max(times)) if times else (None, None)
    return _dossier(ref, ctx, title=f"Everything with correlation {ref.id[:8]}", at=t0,
                    plain=f"{len(evs)} experiences and {len(stages)} turn stages share this correlation id, "
                          f"from {clock(t0)} to {clock(t1)}.",
                    status=SkyStatusV1(severity="normal", rule="a correlation has no verdict of its own"),
                    facts=[SkyFactV1(name="experiences", value=len(evs), source="temporal_self_event"),
                           SkyFactV1(name="turn stages", value=len(stages), source="cockpit_turn_sighting")],
                    trail=trail, gaps=gaps)


# --- organ -----------------------------------------------------------------------------------------------------

def _same_cause(found: list[Mapping[str, Any]], ctx: _Ctx, gaps: list[str]) -> str:
    """One cause can write many records, so the count never reads as that many separate failures."""
    if len(found) < 2:
        return ""
    out = " These are records, not separate failures."
    corrs = {e.get("correlation_id") for e in found if e.get("correlation_id")}
    if corrs and len(corrs) < len(found) and all(e.get("correlation_id") for e in found):
        out += f" They come from {len(corrs)} piece{'s' if len(corrs) > 1 else ''} of work."
    ids = [str(e.get("source_ref")) for e in found if e.get("source_table") == "orion_metacog"]
    if ids:
        top = soft_query(ctx.db, f"SELECT trigger_reason AS reason, count(*) AS n FROM {rel('orion_metacog')} "
                         "WHERE id::text = ANY(:ids) AND trigger_reason IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 1",
                         {"ids": ids}, gaps)
        if top and int(top[0].get("n") or 0) > 1:
            out += f" The most common reason, {top[0]['n']} times: {clip_value(top[0].get('reason'), 160)}."
    return out


def _organ_trouble(kinds: list[str], ctx: _Ctx) -> tuple[SkyStatusV1, str, list[SkyHopV1], list[str]]:
    """(status, a sentence, the newest red and amber experiences each with its own reason, gaps) for one organ."""
    gaps: list[str] = []
    rows = soft_query(
        ctx.db,
        f"SELECT event_id, extract(epoch FROM occurred_at) AS at, source_kind, verdict, payload_json, source_table, "
        f"source_ref, correlation_id FROM {rel('temporal_self_event')} WHERE source_kind = ANY(:kinds) AND verdict IS NOT NULL "
        f"AND occurred_at > now() - interval '{TROUBLE_HOURS} hours' ORDER BY occurred_at DESC LIMIT {TROUBLE_SCAN}",
        {"kinds": kinds}, gaps)
    if gaps:
        return SkyStatusV1(severity="unknown", rule="its recent verdicts could not be read"), "", [], gaps
    if len(rows) >= TROUBLE_SCAN:
        gaps.append(f"only the newest {TROUBLE_SCAN} verdicts were checked for trouble")
    found = [(e, sev) for e in rows if (sev := severity_of(e.get("verdict"), e.get("payload_json")))]
    unsorted: dict[str, int] = {}
    for e in rows:
        if not verdict_is_classified(e.get("verdict")):
            word = str(e.get("verdict")).split(":", 1)[0]
            unsorted[word] = unsorted.get(word, 0) + 1
    if unsorted:  # never a calm card over a word nobody has sorted
        gaps.append("verdicts this card cannot sort as trouble or not: "
                    + ", ".join(f"{w} {n}" for w, n in sorted(unsorted.items(), key=lambda i: (-i[1], i[0]))))
    if not found:
        # "normal" is a claim, so it needs verdicts that were all looked at. Live 2026-12-25: chat, prime, curiosity,
        # exploration and dream had records and no verdict at all, and read as graded clean.
        clean = f"nothing red or amber in the last {TROUBLE_HOURS} h"
        if unsorted:
            return SkyStatusV1(severity="unknown", rule=f"{clean}, but {sum(unsorted.values())} verdicts are unsorted"), "", [], gaps
        if len(rows) >= TROUBLE_SCAN:
            return SkyStatusV1(severity="unknown", rule=f"nothing red or amber in the newest {len(rows)} verdicts; "
                               "older ones were not checked"), "", [], gaps
        count = soft_query(
            ctx.db, f"SELECT count(*) AS n FROM {rel('temporal_self_event')} WHERE source_kind = ANY(:kinds) "
            f"AND occurred_at > now() - interval '{TROUBLE_HOURS} hours'", {"kinds": kinds}, gaps)
        n = int(count[0].get("n") or 0) if count else None
        judged = sum(1 for e in rows if str(e.get("verdict")).strip() not in VERDICT_NOT_JUDGED)
        if not judged:
            rule = (f"no usable verdict in the last {TROUBLE_HOURS} h, so nothing was judged" if n is None
                    else f"it recorded nothing in the last {TROUBLE_HOURS} h, so there is nothing to judge" if n == 0
                    else f"none of its {n} records in the last {TROUBLE_HOURS} h was judged")
            return SkyStatusV1(severity="unknown", rule=rule), "", [], gaps
        of = "" if n is None else f" ({judged} of {n} records were judged)"
        return SkyStatusV1(severity="normal", rule=clean + of), "", [], gaps
    counts: dict[tuple[str, str], int] = {}
    for e, sev in found:
        key = (sev, str(e.get("verdict")).split(":", 1)[0])
        counts[key] = counts.get(key, 0) + 1
    said = []
    for sev in ("red", "amber"):
        of = sorted(((n, v) for (s, v), n in counts.items() if s == sev), reverse=True)
        if of:
            said.append(f"{sum(n for n, _ in of)} {TROUBLE_WORD[sev]} ({', '.join(f'{v} {n}' for n, v in of)})")
    say = f" In the last {TROUBLE_HOURS} h {' and '.join(said)}." + _same_cause([e for e, _ in found], ctx, gaps)
    trail: list[SkyHopV1] = []
    first = None
    # The newest few, but always the newest red one: 6 fresh ambers must not hide what broke.
    shown = found[:TROUBLE_SHOWN]
    newest_red = next(((e, s) for e, s in found if s == "red"), None)
    if newest_red and newest_red not in shown:
        shown = [newest_red, *shown[:-1]]
    for e, sev in shown:
        d = _resolve_experience(SkyRef("experience", str(e["event_id"])), ctx)
        unread = [g for g in d.gaps if g.startswith(READ_FAILED) or NO_TABLE in g]
        why = d.status.detail or f"{d.title} ({unread[0] if unread else 'no reason stored'})"
        if not d.status.detail:
            gaps += unread
        if d.status.detail and " " not in why:  # one code word ("deadline") needs to say of what
            why = f"{d.title}: {why}"
        line = f"{clock(_epoch(e.get('at')))} {e.get('verdict')}: {why}"
        if first is None or (sev == "red" and first[0] != "red"):
            first = (sev, line)
        trail.append(SkyHopV1(ref=f"experience:{e['event_id']}", relation=TROUBLE_WORD[sev], label=line[:400],
                              source="temporal_self_event.verdict"))
    status = SkyStatusV1(severity=first[0], rule=f"its own verdicts, last {TROUBLE_HOURS} h", detail=first[1])
    return status, say, trail, gaps


def _resolve_organ(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    from orion.temporal_self.now import now_label

    kinds = sorted(k for k, o in ctx.organ_of.items() if o == ref.id)
    if not kinds:
        return _dossier(ref, ctx, title=f"{ref.id} (no experience kinds)",
                        plain=f"{ref.id} is a registered organ with no experience kind of its own.",
                        status=SkyStatusV1(severity="normal", rule="an organ has no verdict"),
                        gaps=["this organ emits no experiences, so there is nothing to list"])
    try:
        recent = ctx.db.query(
            f"SELECT event_id, extract(epoch FROM occurred_at) AS at, source_kind, label, verdict, payload_json "
            f"FROM {rel('temporal_self_event')} WHERE source_kind = ANY(:kinds) "
            f"ORDER BY occurred_at DESC LIMIT {ORGAN_RECENT}", {"kinds": kinds})
        count = ctx.db.query(
            f"SELECT count(*) AS n FROM {rel('temporal_self_event')} WHERE source_kind = ANY(:kinds) "
            "AND occurred_at > now() - interval '24 hours'", {"kinds": kinds})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    n = int((count[0] or {}).get("n") or 0) if count else 0
    status, trouble, trail, trouble_gaps = _organ_trouble(kinds, ctx)
    for e in recent:
        kind = str(e.get("source_kind") or "")
        payload = e.get("payload_json") if isinstance(e.get("payload_json"), Mapping) else {}
        trail.append(SkyHopV1(ref=f"experience:{e['event_id']}", relation="recent experience",
                              label=f"{clock(_epoch(e.get('at')))} {now_label(kind, e.get('label'), e.get('verdict'), payload)}"[:200],
                              source="temporal_self_event"))
    last = _epoch(recent[0].get("at")) if recent else None
    gaps = trouble_gaps + ([] if recent else ["no experience of this organ is stored now"])
    return _dossier(ref, ctx, title=f"Organ {ref.id}", at=last,
                    plain=f"{ref.id.capitalize()} is a part of Orion. It records {', '.join(_words(k) for k in kinds)}. "
                          f"In the last 24 h it recorded {n} experiences; the latest at {clock(last)}.{trouble}",
                    status=status,
                    facts=[SkyFactV1(name="kinds", value=kinds, source="config/integration/organs.yaml"),
                           SkyFactV1(name="experiences, last 24 h", value=n, source="temporal_self_event")],
                    trail=trail, gaps=gaps)


# --- service and link (bus synapse graph) ----------------------------------------------------------------------

def _graph(ctx: _Ctx) -> tuple[Optional[Mapping[str, Any]], Optional[str]]:
    if ctx.graph is None:
        return None, "the bus graph (FalkorDB) is not read here; the Hub's Inner Sky shows its numbers"
    try:
        return ctx.graph(), None
    except Exception as exc:  # noqa: BLE001 - a down graph is a gap
        return None, f"the bus graph could not be read ({str(exc)[:120]})"


def _resolve_service(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    body, why = _graph(ctx)
    gaps = ["services store no experience rows; their dossier is the bus graph's counts"]
    facts: list[SkyFactV1] = []
    trail: list[SkyHopV1] = []
    at = None
    status = SkyStatusV1(severity="normal", rule="a service has no verdict")
    if body is None:
        gaps.append(why or "")
        plain = f"{ref.id} is a service on the bus."
    else:
        svc = next((s for s in body.get("services") or [] if s.get("id") == ref.id), None)
        if svc is None:
            gaps.append("not seen on the bus graph")
            plain = f"{ref.id} is not on the bus graph."
        else:
            at = svc.get("last")
            facts += [SkyFactV1(name="messages published (since the bus graph began counting)", value=svc.get("n"), source="orion_bus_synapse PUBLISHES.count"),
                      SkyFactV1(name="last published", value=clock(at), source="orion_bus_synapse PUBLISHES.last_seen_epoch")]
            for link in body.get("links") or []:
                if ref.id in (link.get("a"), link.get("b")):
                    trail.append(SkyHopV1(ref=f"link:{link['a']}->{link['b']}", relation="bus link",
                                          label=f"{link['a']} -> {link['b']}: {link.get('n')} hops"
                                                + (" (slow now)" if link.get("slow") else ""),
                                          source="orion_bus_synapse CAUSALLY_FOLLOWED_BY"))
            plain = (f"{ref.id} has published {svc.get('n')} messages on the channels the bus graph still holds, since the graph "
                     "began counting (not all time: the graph stores no start date, and a channel deleted by the hand-run "
                     "stale_channel_node_cleanup.py script takes its count with it; nothing runs that script on a schedule). "
                     f"The last at {clock(at)}.")
            silent = ctx.read_at - float(at) if at is not None else None
            newest = max((float(s["last"]) for s in body.get("services") or [] if s.get("last") is not None), default=None)
            if newest is not None and ctx.read_at - newest > GRAPH_STALE_SEC:
                status = SkyStatusV1(severity="unknown", rule="the bus graph has stopped recording",
                                     detail=f"The bus graph has stored no message from any service since {clock(newest)}, so it "
                                            f"cannot say whether {ref.id} is silent.")
            elif silent is not None and silent > SILENT_AFTER_SEC:
                words = f"No message stored for {duration_words(silent * 1000)}. The last was at {clock(at)}."
                fresh = silent <= SILENT_AFTER_SEC + JUST_SILENT_SEC
                status = SkyStatusV1(severity="red" if fresh else "unknown", detail=words,
                                     rule="just went silent (one hour without a message)" if fresh
                                     else "silent for over an hour: idle or down, this cannot tell")
                gaps.append("a message the bus graph failed to store looks the same as silence")
    return _dossier(ref, ctx, title=f"Service {ref.id}", plain=plain, at=at,
                    status=status, facts=facts,
                    trail=trail[:12], gaps=gaps)


def _resolve_link(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    a, b = ref.link_ends
    body, why = _graph(ctx)
    gaps = ["links store no per-message ids, so no single message can be opened"]
    trail = [SkyHopV1(ref=f"service:{a}", relation="from", label=a, source="link id"),
             SkyHopV1(ref=f"service:{b}", relation="to", label=b, source="link id")]
    facts: list[SkyFactV1] = []
    severity, rule, at, detail = "normal", "latest hop within its usual time", None, None
    if body is None:
        gaps.append(why or "")
        severity, rule = "unknown", "bus graph not read"
        plain = f"A cause-and-effect link on the bus: {a} then {b}."
    else:
        link = next((l for l in body.get("links") or [] if l.get("a") == a and l.get("b") == b), None)
        if link is None:
            gaps.append("not seen on the bus graph in the last day")
            severity, rule = "unknown", "link not seen"
            plain = f"No link {a} -> {b} was seen on the bus in the last day."
        else:
            at = link.get("last")
            src = "orion_bus_synapse CAUSALLY_FOLLOWED_BY"
            facts += [SkyFactV1(name="hops (since the bus graph began counting)", value=link.get("n"), source=f"{src}.count"),
                      SkyFactV1(name="last hop", value=clock(at), source=f"{src}.last_seen_epoch"),
                      SkyFactV1(name="latest hop z-score", value=link.get("z"), source=f"{src}.latency_zscore")]
            if link.get("slow"):
                severity, rule = "amber", "latest hop slower than z 3 (slow link)"
                usual = link.get("usual_sec")
                detail = (f"The hop at {clock(at)} was far slower than usual for this link"
                          + (f": {float(link['z']):.1f} times its normal spread above its average" if link.get("z") is not None else "")
                          + (f". Its running average is {duration_words(float(usual) * 1000)}" if usual is not None else "") + ".")
                hops_n = int(link.get("n") or 0)
                if hops_n < LINK_FEW_HOPS:
                    detail += f" Only {hops_n} hops are counted, so its usual time is still a rough guess."
            plain = (f"A message from {a} was followed by one from {b} {link.get('n')} times since the count began "
                     "(a running total since the bus graph began counting, which it stores no date for; not all time, and not "
                     "today's traffic). "
                     f"The last hop was at {clock(at)}" + (", and it was slow for this link." if link.get("slow") else "."))
    return _dossier(ref, ctx, title=f"Link {a} -> {b}", plain=plain, at=at,
                    status=SkyStatusV1(severity=severity, rule=rule, detail=detail), facts=facts, trail=trail, gaps=gaps)


# --- arc -------------------------------------------------------------------------------------------------------

def _resolve_arc(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    from orion.temporal_self.now import now_label

    try:
        rows = ctx.db.query(
            "SELECT arc_id, kind, subject_ref, extract(epoch FROM began_at) AS began, "
            "extract(epoch FROM ended_at) AS ended, status, attention_returns, arc_json->>'subject_label' AS subject_label "
            f"FROM {rel('temporal_self_arc')} WHERE arc_id = :id", {"id": ref.id})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    if not rows:
        return _not_found(ref, ctx, "arc")
    a = rows[0]
    began, ended = _epoch(a.get("began")), _epoch(a.get("ended"))
    subject = a.get("subject_label") or a.get("subject_ref")
    trail: list[SkyHopV1] = []
    gaps: list[str] = []
    # A pursuit's experiences have no subject: they name the pursuit in their payload.
    joined, subject_id = "subject_ref = :s", str(a.get("subject_ref"))
    if a.get("kind") == "pursuit":
        joined, subject_id = "source_kind = 'pursuit_moment' AND payload_json->>'pursuit_id' = :s", subject_id.removeprefix("pursuit:")
    try:
        evs = ctx.db.query(
            f"SELECT event_id, extract(epoch FROM occurred_at) AS at, source_kind, label, verdict, payload_json "
            f"FROM {rel('temporal_self_event')} WHERE {joined} ORDER BY occurred_at DESC LIMIT {ARC_RECENT}",
            {"s": subject_id})
    except SkyDbError as exc:
        evs, gaps = [], [gap_of(exc)]
    for e in evs:
        kind = str(e.get("source_kind") or "")
        payload = e.get("payload_json") if isinstance(e.get("payload_json"), Mapping) else {}
        trail.append(SkyHopV1(ref=f"experience:{e['event_id']}", relation="experience in this arc",
                              label=f"{clock(_epoch(e.get('at')))} {now_label(kind, e.get('label'), e.get('verdict'), payload)}"[:200],
                              source="temporal_self_event." + ("payload_json.pursuit_id" if a.get("kind") == "pursuit" else "subject_ref")))
    if not evs and not gaps:
        gaps.append("no stored experience names this arc's subject")
    status = str(a.get("status") or "?")
    end_words = f", ended {clock(ended)}" if ended else ""
    src = "temporal_self_arc"
    return _dossier(ref, ctx, title=f"{str(a.get('kind')).capitalize()} arc: {subject}"[:160], at=began,
                    plain=f"{a_or_an(a.get('kind')).capitalize()} arc on {subject} began {clock(began)}{end_words}. It is {status}; "
                          f"attention came back to it {a.get('attention_returns') or 0} times.",
                    status=SkyStatusV1(severity="normal", rule=f"arc {status}"),
                    facts=[SkyFactV1(name="kind", value=a.get("kind"), source=f"{src}.kind"),
                           SkyFactV1(name="subject", value=a.get("subject_ref"), source=f"{src}.subject_ref"),
                           SkyFactV1(name="status", value=status, source=f"{src}.status"),
                           SkyFactV1(name="attention returns", value=a.get("attention_returns"),
                                     source=f"{src}.attention_returns")],
                    trail=trail, gaps=gaps,
                    row=SkyRowV1(table=src, key=f"arc_id={ref.id}", fields={k: clip_value(v) for k, v in a.items()}))


# Named keys only. The prompt-time body_map wins when it has entries; otherwise the write-time map.
# Organ ids are taken in Python, off the two map columns.
REVIEW_BRIEF_SQL = f"""
SELECT brief_id, pr_number, status, round_index,
  NULLIF(btrim(payload_json->>'impact'), '') AS impact,
  NULLIF(btrim(payload_json->>'refusal_reason'), '') AS refusal_reason,
  (fence_json IS NOT NULL) AS had_fence,
  payload_json->'flags' AS flags,
  payload_json->'body_map' AS body_map,
  payload_json->'write_body_map' AS write_body_map
FROM {rel('body_change_review_event')}
WHERE brief_id = :b AND status = 'written'
LIMIT 1
"""


def _json_list(raw: Any) -> list:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return list(raw) if isinstance(raw, list) else []


def _organ_phrase(organs: list[str], organ_map: str | None) -> str:
    """Name where the organ ids came from. A write-time id was not on the map Orion was shown."""
    names = ", ".join(organs) if organs else "none named"
    if organs and organ_map == "write":
        return f"Organs (from changed files): {names}"
    if organs and organ_map == "prompt":
        return f"Organs (from the map I was shown): {names}"
    return f"Organs: {names}"


def _flag_names(raw: Any) -> list[str]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if isinstance(raw, Mapping):
        return [str(k) for k, v in raw.items() if v]
    return [str(x) for x in raw if x] if isinstance(raw, list) else []


def _resolve_review_brief(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    """One review brief from the SQL mirror. Plain is a template. No model writes it.

    ``dig field-note <pr>`` is a pointer. This does not claim the note exists.
    ``rb:<pr>:<hex>`` is the letter's cite of the same brief.
    """
    brief_id = ref.id if ref.kind == "review_brief" else f"rb:{ref.id}"
    try:
        rows = ctx.db.query(REVIEW_BRIEF_SQL, {"b": brief_id})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    if not rows:
        return _not_found(ref, ctx, "review brief")
    row = rows[0]
    impact = " ".join(str(row.get("impact") or "").split())
    reason = " ".join(str(row.get("refusal_reason") or "").split())
    had_fence = row.get("had_fence")
    if isinstance(had_fence, str):
        had_fence = had_fence.strip().lower() in {"t", "true", "1"}
    else:
        had_fence = bool(had_fence)
    if impact:
        words = impact
    elif reason:
        words = f"a refused claim (reason: {reason})"
    elif had_fence:
        words = "no impact line written"
    else:
        words = "no review fence"
    body_map = _json_list(row.get("body_map"))
    write_map = _json_list(row.get("write_body_map"))
    organs = []
    for entry in body_map or write_map:
        if isinstance(entry, Mapping):
            organ = str(entry.get("organ_id") or "").strip()
            if organ:
                organs.append(organ)
    organ_map = "prompt" if body_map else ("write" if write_map else None)
    flags = _flag_names(row.get("flags"))
    pr = row.get("pr_number")
    plain = " ".join((
        f"PR #{pr}: {words}.",
        f"{_organ_phrase(organs, organ_map)}.",
        f"Flags: {', '.join(flags) if flags else 'none'}.",
        f"dig review-brief {brief_id}.",
        f"dig field-note {pr}.",
    ))
    event_id = f"body_change_review:{brief_id}"
    read_gaps: list[str] = []
    found = soft_query(ctx.db, f"SELECT event_id FROM {rel('temporal_self_event')} WHERE event_id = :e",
                       {"e": event_id}, read_gaps)
    trail: list[SkyHopV1] = []
    gaps = list(read_gaps)
    if not read_gaps and found:
        trail.append(SkyHopV1(ref=f"experience:{event_id}", relation="experience", label=event_id,
                              source="temporal_self_event.event_id"))
    elif not read_gaps:
        gaps.append("no experience row for this brief yet")
    return _dossier(ref, ctx, title=f"Review brief {brief_id}"[:160], plain=plain,
                    status=SkyStatusV1(severity="normal", rule="code record" if not impact else "impact"),
                    facts=[SkyFactV1(name="pull request", value=pr, source="body_change_review_event.pr_number"),
                           SkyFactV1(name="brief", value=brief_id, source="body_change_review_event.brief_id")],
                    trail=trail, gaps=gaps)


# --- personality_choice ------------------------------------------------------------------------------------------

# Evidence written before 2026-11-13 cites one id per curiosity run. The stored choices are one row per pick,
# ``curiosity:<run>:<key>``, so an old cite opens the list of that run's picks.
OLD_RUN_CITE = "curiosity_prior_selection:"
# The oldest personality_choice event (2026-11-25 17:58:24 UTC). Prime choices before it were never made experiences.
CHOICE_EVENTS_BEGAN = datetime(2026, 11, 25, 17, 58, 24, tzinfo=timezone.utc).timestamp()
CHOICE_EVENT_LAG_SEC = 3600.0
MAX_RUN_PICKS = 20
MAX_CHOICE_EVENTS = 3


def _choice_words(chosen: Any) -> str:
    if not isinstance(chosen, Mapping):
        return "none of them"
    return str(chosen.get("text") or chosen.get("key") or "(this option was stored without words or a key)")


def _no_choice_event_gap(lane: str, at: Optional[float], ctx: _Ctx, gaps: list[str]) -> str:
    """Why no experience names this choice. Several causes, so one sentence must not stand for all of them."""
    none = "no stored experience names this choice"
    if lane == "chat":
        return f"{none}: choices made in chat do not become experiences"
    if lane != "prime":
        first = soft_query(ctx.db, "SELECT extract(epoch FROM min(occurred_at)) AS sitting_first FROM "
                                   f"{rel('temporal_self_event')} WHERE source_kind = 'choice_sitting' "
                                   "AND payload_json->>'lane' = :lane", {"lane": lane}, gaps)
        began = _epoch(first[0].get("sitting_first")) if first else None
        if began is None:
            return f"{none}: no {lane} sitting has become an experience yet"
        if at is not None and at < began:
            return f"{none}: {lane} sittings only began to become experiences at {clock(began)}, after this one"
    elif at is not None and at < CHOICE_EVENTS_BEGAN:
        return f"{none}: choices only began to become experiences at {clock(CHOICE_EVENTS_BEGAN)}, after this one"
    if at is not None and ctx.read_at - at < CHOICE_EVENT_LAG_SEC:
        return f"{none} yet: that usually takes up to half an hour after the choice"
    got = soft_query(ctx.db, f"SELECT extract(epoch FROM min(occurred_at)) AS oldest FROM {rel('temporal_self_event')}", {}, gaps)
    oldest = _epoch(got[0].get("oldest")) if got else None
    if at is not None and oldest is not None and at < oldest:
        return (f"{none} now: experiences from before {clock(oldest)} have been deleted "
                "(retention: TEMPORAL_SELF_EVENT_RETENTION_DAYS in orion-durable-runs)")
    return none


def _resolve_old_run_cite(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    run = ref.id[len(OLD_RUN_CITE):]
    try:
        rows = ctx.db.query(
            f"SELECT choice_id, chosen, extract(epoch FROM occurred_at) AS at FROM {rel('personality_choice')} "
            "WHERE lane = 'curiosity' AND split_part(choice_id, ':', 2) = :run ORDER BY choice_id "
            f"LIMIT {MAX_RUN_PICKS + 1}", {"run": run})
    except NoGrant as exc:
        return _no_grant(ref, ctx, exc.table)
    if not rows:
        return _not_found(ref, ctx, "choice")
    more, rows = len(rows) > MAX_RUN_PICKS, rows[:MAX_RUN_PICKS]
    return _dossier(ref, ctx, title=f"Choices of curiosity run {run}", at=_epoch(rows[0].get("at")),
                    gaps=[f"this run has more choices; only the first {MAX_RUN_PICKS} are listed"] if more else [],
                    plain=f"This is an older id for a whole curiosity run. It has {'more than ' if more else ''}{len(rows)} "
                          f"stored choice{'' if len(rows) == 1 else 's'}, listed below.",
                    status=SkyStatusV1(severity="normal", rule="stored choice"),
                    trail=[SkyHopV1(ref=f"personality_choice:{r['choice_id']}", relation="choice in this run",
                                    label=f"picked: {_choice_words(r.get('chosen'))}"[:200],
                                    source="personality_choice.choice_id") for r in rows])


def _resolve_personality_choice(ref: SkyRef, ctx: _Ctx) -> SkyDossierV1:
    if ref.id.startswith(OLD_RUN_CITE):
        return _resolve_old_run_cite(ref, ctx)
    row, gaps = source_row("personality_choice", ref.id, ctx.db)
    if row is None:
        return _not_found(ref, ctx, "choice", gaps)
    # The options again, unclipped: the row above shortens a long list to text.
    got = soft_query(ctx.db, "SELECT chosen, alternatives, declined_all, lane, extract(epoch FROM occurred_at) AS at "
                             f"FROM {rel('personality_choice')} WHERE choice_id = :id", {"id": ref.id}, gaps)
    c = got[0] if got else {}
    options = [o for o in _json_list(c.get("alternatives")) if isinstance(o, Mapping)]
    chosen, lane, at = c.get("chosen"), str(c.get("lane") or "unknown"), _epoch(c.get("at"))
    source = "personality_choice.alternatives"
    facts = [SkyFactV1(name="lane", value=lane, source="personality_choice.lane"),
             SkyFactV1(name="chosen", value=_choice_words(chosen), source="personality_choice.chosen")]
    # The stored list holds only the options turned down, so the picked one is added back.
    shown = options + ([chosen] if isinstance(chosen, Mapping) else [])
    facts += [SkyFactV1(name="option", value=f"{clip_value(_choice_words(o), 300)}  [key {o.get('key') or 'missing'}]", source=source)
              for o in sorted(shown, key=lambda o: str(o.get("key") or ""))]
    events = soft_query(ctx.db, f"SELECT event_id FROM {rel('temporal_self_event')} WHERE (source_kind = 'personality_choice' "
                                "AND payload_json->>'choice_id' = :id) OR (source_kind = 'choice_sitting' "
                                "AND payload_json->'choice_ids' @> to_jsonb(CAST(:id AS text))) ORDER BY occurred_at "
                                f"LIMIT {MAX_CHOICE_EVENTS + 1}", {"id": ref.id}, gaps)
    if len(events) > MAX_CHOICE_EVENTS:
        events = events[:MAX_CHOICE_EVENTS]
        gaps.append(f"more experiences name this choice; only the first {MAX_CHOICE_EVENTS} are listed")
    trail = [SkyHopV1(ref=f"experience:{e['event_id']}", relation="the experience of this choice",
                      label=str(e["event_id"]), source="temporal_self_event.payload_json") for e in events]
    if not events:
        gaps.append(_no_choice_event_gap(lane, at, ctx, gaps))
    # A read of its own: a view without the column loses only this link, not the whole choice.
    turn_gaps: list[str] = []
    corr = (soft_query(ctx.db, f"SELECT correlation_id FROM {rel('personality_choice')} WHERE choice_id = :id",
                       {"id": ref.id}, turn_gaps) or [{}])[0].get("correlation_id")
    if corr:
        # The choice's own experience is not "another" experience of its turn.
        turn, turn_gaps = corr_hop(corr, events[0]["event_id"] if events else "", ctx.db,
                                   id_from="personality_choice.correlation_id")
        trail += turn
    elif not turn_gaps:
        turn_gaps = [f"no link to the turn: {lane} choices store no turn id"]
    gaps += turn_gaps
    words = {_choice_words(o) for o in shown}
    if len(words) < len(shown):
        gaps.append(f"the same words were offered more than once, under different keys: {len(shown)} options, "
                    f"{len(words)} distinct")
    said = "Declined every option" if c.get("declined_all") else f"Picked: {_choice_words(chosen)}"
    return _dossier(ref, ctx, title=said[:160], at=at,
                    plain=f"{a_or_an(lane).capitalize()} choice at {clock(at)}, from {len(shown)} "
                          f"option{'' if len(shown) == 1 else 's'}. {said}.",
                    status=SkyStatusV1(severity="normal", rule="stored choice"),
                    facts=facts, trail=trail, row=row, gaps=gaps)


RESOLVERS: dict[str, Callable[[SkyRef, _Ctx], SkyDossierV1]] = {
    "experience": _resolve_experience,
    "cite": _resolve_cite,
    "corr": _resolve_corr,
    "organ": _resolve_organ,
    "service": _resolve_service,
    "link": _resolve_link,
    "arc": _resolve_arc,
    "review_brief": _resolve_review_brief,
    # The letter cites [rb:<pr>:<hex>]. Same dossier as review_brief:rb:<pr>:<hex>.
    "rb": _resolve_review_brief,
    "personality_choice": _resolve_personality_choice,
}


def known_experience_kinds() -> set[str]:
    from orion.schemas.temporal_self import TemporalSourceKind

    return set(get_args(TemporalSourceKind))


def resolve(ref_text: str, db: SkyDb, *, organ_of: Optional[Mapping[str, str]] = None,
            organs: Optional[Iterable[str]] = None, graph: Optional[GraphRead] = None,
            now: Optional[float] = None) -> SkyDossierV1:
    """Raises SkyRefError (not a ref: 400) or SkyRefUnknown (no such shape: 404); everything else is a dossier."""
    if organ_of is None or organs is None:
        from orion.integration.organs import load_organs

        reg = load_organs()
        organ_of = reg.organ_of if organ_of is None else organ_of
        organs = reg.organs if organs is None else organs
    ref = parse_sky_ref(ref_text)
    check_shape(ref, experience_kinds=known_experience_kinds(), organs=organs)
    ctx = _Ctx(db, organ_of, organs, graph, time.time() if now is None else now)
    return RESOLVERS[ref.kind](ref, ctx)


def dossier_lines(d: SkyDossierV1) -> list[str]:
    """The dossier as short lines (``dig sky``, chat paste): title, status, plain, facts, trail, gaps."""
    lines = [f"{d.title}  [{d.status.severity}: {d.status.rule}]", d.plain]
    if d.status.detail:
        lines.append(f"detail: {d.status.detail}")
    for f in d.facts:
        lines.append(f"  {f.name}: {f.value}  ({f.source})")
    for h in d.trail:
        lines.append(f"  -> {h.relation}: {h.label}" + (f"  [dig sky {h.ref}]" if h.ref else ""))
    for g in d.gaps:
        lines.append(f"  gap: {g}")
    lines.append(f"read {datetime.fromtimestamp(d.read_at, ZONE).date().isoformat()}; ref {d.ref}")
    return lines
