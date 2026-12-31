"""The findings as Prime's agenda reads them: GET /exploration/findings (issue #5158, task D2).

The reply is ``orion.schemas.agenda.AgendaFindingsPageV1``. The rules that read it are in orion/prime/agenda.py. Everything here is read
as Orion reads it (``Readers.rows``: orion_readonly, read-only, with a time limit), a whole page in a few queries.

What joins two findings is a stored link and never a name:

* ``linked_refs``: for each thing, what a row of ``experience_edge`` joins to it, what its own record names, and what the same run wrote.
  For a region: the organ it watches, and the records its look counted. Hubs are left out.
* ``source_keys``: the evidence, and everything the evidence was made from, followed back along ``cites`` and ``caused``.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from app.readers import FED_BY_SQL, SIBLINGS, SKIP_KINDS, Readers, openable
from orion.exploration.findings import source_keys
from orion.exploration.trail import HUB_OVER
from orion.refs import canonical_ref, ref_kind
from orion.schemas.agenda import (FINDINGS_PAGE_MAX, LABEL_CAP, LINKED_MAX, REASON_CAP, REQUEST_REF, SOURCE_KEYS_MAX, THREAD_REF, AgendaFindingsPageV1, AgendaFindingV1,
                                  CommissionedLookReportV1)
from orion.schemas.exploration import ExplorationFindingV1

logger = logging.getLogger("orion-explorer.agenda_page")

PRIME_ACTOR = "prime"           # orion/prime/acts.py ACTOR: whose acts in a grading record are Prime's
SURPRISE_KIND = "surprisal"     # a sentinel's nats are the surprisal of what it saw under the forecast it stored first
ROOM_FOR_TIES = 20              # a page ends with every finding of its last instant, and still fits FINDINGS_PAGE_MAX
FED_HOPS = 5                    # how far back what fed a record is followed
EXPIRED = "expired:"            # app/store.py EXPIRE: how the reason of work that waited too long begins

# With ties, so that findings of one instant are never cut in two: the next page asks for what is later.
PAGE_SQL = f"""
SELECT {', '.join('f.' + c for c in ExplorationFindingV1.model_fields)}, c.started_by_prime, c.state = 'closed' AS chain_closed,
       w.start_ref, w.domain, r.asked_by AS chain_asked_by
  FROM exploration_finding f
  LEFT JOIN work_chain c ON c.chain_id = f.chain_id
  LEFT JOIN exploration_work w ON w.work_id = f.work_id
  LEFT JOIN LATERAL (SELECT x.asked_by FROM exploration_work x WHERE x.chain_id = f.chain_id AND x.parent_id IS NULL LIMIT 1) r ON true
 WHERE f.found_at > %(since)s ORDER BY f.found_at FETCH FIRST (%(n)s) ROWS WITH TIES
"""
MORE_SQL = "SELECT EXISTS (SELECT 1 FROM exploration_finding WHERE found_at > %(last)s) AS more"
REGIONS_SQL = """
SELECT r.region_id, (SELECT l.status FROM scout_look l WHERE l.region_id = r.region_id AND l.status IN ('changed', 'stable')
                      ORDER BY l.forecast_at DESC LIMIT 1) AS status
  FROM (SELECT DISTINCT things[1] AS region_id FROM exploration_finding WHERE kind = 'deviation') r
"""
GRADED_SQL = "SELECT look_id, independent, grading_json, opened_json FROM scout_look WHERE look_id = ANY(%(ids)s)"
ASKED_SQL = """
SELECT asked_by, state, work_id, chain_id, reason, coalesce(finished_at, admitted_at, requested_at) AS at FROM exploration_work
 WHERE starts_with(asked_by, %(p)s) AND kind = 'explorer' AND parent_id IS NULL AND coalesce(finished_at, admitted_at, requested_at) > %(since)s ORDER BY at
"""
EDGES_SQL = """
SELECT from_ref, to_ref FROM experience_edge WHERE (from_ref = ANY(%(refs)s) OR to_ref = ANY(%(refs)s)) AND NOT (written_by = ANY(%(skip)s))
 ORDER BY observed_at DESC, from_ref, to_ref
"""
OWN_REFS_SQL = """
SELECT event_id AS ref, array_prepend(subject_ref, related_refs) AS names, correlation_id AS run FROM temporal_self_event
 WHERE event_id = ANY(%(refs)s)
UNION ALL
SELECT 'act:' || act_id, ARRAY[object_ref, goal_ref, 'act:' || parent_act_id], correlation_id FROM grammar_acts WHERE act_id = ANY(%(acts)s)
"""
SAME_RUN_SQL = """
SELECT t.event_id, r AS run FROM unnest(%(runs)s::text[]) r
 CROSS JOIN LATERAL (SELECT event_id FROM temporal_self_event WHERE correlation_id = r AND NOT (source_kind = ANY(%(no)s))
                      ORDER BY occurred_at LIMIT %(n)s) t
"""


@dataclass
class Links:
    """What one page needs to know about its things. ``near``: thing -> what one stored link joins to it, hubs too."""

    near: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    degree: dict[str, int] = field(default_factory=dict)

    def add(self, thing: str, raw: Any) -> None:
        ref = openable(raw)
        if ref and ref != thing and ref not in self.near[thing]:
            self.near[thing].append(ref)

    def add_origin(self, thing: str, raw: Any) -> None:
        """The agenda thread a reverie started from, which its own row names. It is no record to open, so ``add`` leaves it out,
        but the agenda has to know it: such a finding is no second source for that thread. First, so that no cap drops it."""
        ref = canonical_ref(raw)
        if ref and ref.startswith(THREAD_REF) and ref not in self.near[thing]:
            self.near[thing].insert(0, ref)

    def is_hub(self, ref: str) -> bool:
        return self.degree.get(ref, 0) > HUB_OVER

    def linked(self, things: Sequence[str], hubs: Iterable[str]) -> list[str]:
        """The nearest first from each thing in turn, so one thing with many links does not push out another one's."""
        hubs = set(hubs)
        lists = [[r for r in self.near.get(t, ()) if r not in things and r not in hubs and not self.is_hub(r)] for t in things if t not in hubs]
        turns = (x[n] for n in range(max(map(len, lists), default=0)) for x in lists if n < len(x))
        return list(dict.fromkeys(turns))[:LINKED_MAX]


def _acts(refs: Iterable[str]) -> list[str]:
    return [r.split(":", 1)[1] for r in refs if ref_kind(r) == "act"]


async def read_links(eyes: Readers, things: Iterable[str], looks: Iterable[tuple[str, Mapping[str, Any]]]) -> Links:
    """``looks``: a region, and a look that found it changed."""
    things, out = sorted(set(things)), Links()
    out.degree.update(await eyes.degrees(things))
    for region, look in looks:
        out.add(region, region.replace("chronicle:", "organ:", 1))
        for raw in (look["opened_json"] or {}).get("refs") or ():
            out.add(region, raw)
    here = [t for t in things if not out.is_hub(t)]
    if not here:
        return out
    inside = set(here)
    for e in await eyes.rows(EDGES_SQL, refs=here, skip=eyes.skip):
        for a, b in ((e["from_ref"], e["to_ref"]), (e["to_ref"], e["from_ref"])):
            if a in inside:
                out.add(a, b)
    runs = defaultdict(list)
    for r in await eyes.rows(OWN_REFS_SQL, refs=here, acts=_acts(here)):
        for raw in r["names"]:
            out.add(r["ref"], raw)
            out.add_origin(r["ref"], raw)
        if r["run"]:
            runs[r["run"]].append(r["ref"])
    for r in await eyes.rows(SAME_RUN_SQL, runs=sorted(runs), no=sorted(SKIP_KINDS), n=SIBLINGS) if runs else ():
        for thing in runs[r["run"]]:
            out.add(thing, r["event_id"])
    out.degree.update(await eyes.degrees({r for near in out.near.values() for r in near} - set(out.degree)))
    return out


async def read_sources(eyes: Readers, evidence: Iterable[str], looks: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """record -> what it was made from, followed back ``FED_HOPS`` times."""
    fed: dict[str, list[str]] = defaultdict(list)
    for look in looks:      # a look is made from the records it counted
        fed[f"scout_look:{look['look_id']}"] += [r for raw in (look["opened_json"] or {}).get("refs") or () if (r := openable(raw))]
    ahead, seen = {*evidence, *(r for rs in fed.values() for r in rs)}, set()
    for _ in range(FED_HOPS):
        refs = sorted(ahead - seen)
        if not refs:
            break
        seen |= set(refs)
        pairs = [(r["from_ref"], r["to_ref"]) for r in await eyes.rows(FED_BY_SQL, refs=refs, skip=eyes.skip)]
        ahead = {b for _, b in pairs}
        own = await eyes.rows(OWN_REFS_SQL, refs=refs, acts=_acts(refs))
        pairs += [(r["ref"], f"correlation:{r['run']}") for r in own if r["run"]]
        # The question a reverie took from an agenda thread, and so what a curiosity run made of that question.
        pairs += [(r["ref"], ref) for r in own for raw in r["names"] or () if (ref := canonical_ref(raw)) and ref.startswith(THREAD_REF)]
        for a, b in pairs:
            fed[a].append(b)
    return fed


def keys_of(f: ExplorationFindingV1, fed: Mapping[str, Sequence[str]]) -> list[str]:
    """Only what lies behind this finding's own evidence, ``FED_HOPS`` back, so the answer does not depend on what else is on the page."""
    pairs, ahead, seen = [], list(f.evidence_refs), set()
    for _ in range(FED_HOPS):
        now, ahead = [r for r in dict.fromkeys(ahead) if r not in seen], []
        seen |= set(now)
        for made in now:
            pairs += [(made, source) for source in fed.get(made, ())]
            ahead += fed.get(made, ())
    keys = source_keys(f.evidence_refs, pairs, f.upstream, cap=SOURCE_KEYS_MAX)
    threads = [source for _, source in pairs if source.startswith(THREAD_REF)]  # near the front, so the cap can not drop them
    return list(dict.fromkeys([*keys[:1], *threads, *keys]))[:SOURCE_KEYS_MAX] if threads else keys


def names_prime_act(grading: Optional[Mapping[str, Any]]) -> Optional[bool]:
    """None: there is no record, or it lists fewer acts than it found and none of those is Prime's."""
    if not grading:
        return None
    listed = [*(grading.get("acts") or ()), *(grading.get("untraced_acts") or ())]
    if any(a["actor"] == PRIME_ACTOR for a in listed):
        return True
    found = [grading.get("acts_found"), grading.get("acts_untraced")]
    return None if None in found or sum(found) > len(listed) else False


def label_of(f: ExplorationFindingV1) -> str:
    """One line from the finding itself. Never evidence."""
    t, m = f.things, f.measure_json
    if f.kind == "deviation":
        line = f"{t[0]} changed: {f.measure:.1f} nats against its own forecast"
    elif f.kind == "connection":
        line = f"{t[0]} and {t[-1]} are joined through {', '.join(t[1:-1])}"
    elif f.kind == "bridge":
        line = f"{t[0]} and {t[-1]} are both joined to {', '.join(t[1:-1])}, and no record joins them"
    elif f.kind == "convergence":
        line = f"{f.measure:.0f} organs wrote about {t[0]} in the same days: {', '.join(m.get('organs') or ())}"
    elif f.kind == "contradiction":
        line = f"{t[0]} corrects {t[-1]}, which had stood {f.measure:.1f} days"
    else:
        line = f"{t[0]} has been silent {f.measure:.1f} times its longest usual silence"
    return line[:LABEL_CAP]


def as_agenda_finding(row: Mapping[str, Any], links: Links, fed: Mapping[str, Sequence[str]], looks: Mapping[str, Mapping[str, Any]],
                      regions: Mapping[str, str]) -> AgendaFindingV1:
    f = ExplorationFindingV1.model_validate(row)
    hubs = [t for t in f.things if links.is_hub(t) or t in (f.measure_json.get("hubs") or ())]
    asked = row["chain_asked_by"] or ""
    out = dict(
        **f.model_dump(include={"finding_id", "kind", "things", "evidence_refs", "upstream", "chain_id", "measure", "measure_json", "shares_with",
                                "replaces", "found_at"}),
        source_keys=keys_of(f, fed), linked_refs=links.linked(f.things, hubs), hub_things=hubs, label=label_of(f),
        started_by_prime=row["started_by_prime"], chain_closed=row["chain_closed"],
        request_id=asked.removeprefix(REQUEST_REF) if asked.startswith(REQUEST_REF) else None,
        start_ref=row["start_ref"] or f"scout_look:{f.look_id}", domain=row["domain"] or "organ", names_prime_act=None)
    if f.kind == "deviation":
        look = looks.get(f.look_id or "") or {}
        grading = look.get("grading_json")
        out |= dict(region_id=f.things[0], region_status=regions.get(f.things[0], "unread"), surprise_kind=SURPRISE_KIND,
                    surprise_nats=f.measure, names_prime_act=names_prime_act(grading), acts_checked=(grading or {}).get("acts_checked"),
                    independent=look["independent"] if look else f.measure_json.get("independent"))
    return AgendaFindingV1(**out)


def check_readable(f: ExplorationFindingV1) -> None:
    """ValueError for a finding that the page could not hold. Asked before it is stored: one such row would stop every page it is on."""
    if not math.isfinite(f.measure):
        raise ValueError(f"its measure is {f.measure}")
    as_agenda_finding({**f.model_dump(), "started_by_prime": False, "chain_closed": False, "start_ref": f.things[0], "domain": "memory",
                       "chain_asked_by": None}, Links(), {}, {}, {})


def look_report(row: Mapping[str, Any]) -> CommissionedLookReportV1:
    """A look that failed or was stopped has ended, and says how."""
    state, reason = row["state"], row["reason"]
    if state == "stopped" and reason.startswith(EXPIRED):
        state = "expired"
    elif state in ("failed", "stopped"):
        state, reason = "done", f"{state}: {reason}"[:REASON_CAP]
    elif state == "running":
        state = "admitted"
    return CommissionedLookReportV1(request_id=row["asked_by"].removeprefix(REQUEST_REF), state=state, reason=reason, at=row["at"],
                                    work_id=row["work_id"], chain_id=row["chain_id"])


async def _or_none(what: str, read: Any) -> Any:
    try:
        return await read
    except Exception as exc:  # noqa: BLE001 -- null in the reply says that it could not be read
        logger.warning("findings_page_null part=%s err=%s", what, f"{type(exc).__name__}: {str(exc)[:200]}")
        return None


async def _looks(eyes: Readers, since: datetime) -> list[CommissionedLookReportV1]:
    return [look_report(r) for r in await eyes.rows(ASKED_SQL, p=REQUEST_REF, since=since)]


async def findings_page(eyes: Readers, since: datetime, limit: int) -> AgendaFindingsPageV1:
    return (await page_and_links(eyes, since, limit))[0]


async def page_and_links(eyes: Readers, since: datetime, limit: int) -> tuple[AgendaFindingsPageV1, Links]:
    limit = min(limit, FINDINGS_PAGE_MAX - ROOM_FOR_TIES)
    rows = sorted(await eyes.rows(PAGE_SQL, since=since, n=limit), key=lambda r: (r["found_at"], r["finding_id"]))
    more = len(rows) >= limit and (await eyes.rows(MORE_SQL, last=rows[-1]["found_at"]))[0]["more"]
    states = await _or_none("regions", eyes.rows(REGIONS_SQL))
    regions = None if states is None else {r["region_id"]: r["status"] or "unread" for r in states}
    asked = await _or_none("looks", _looks(eyes, since))
    look_ids = sorted({r["look_id"] for r in rows if r["kind"] == "deviation" and r["look_id"]})
    looks = {r["look_id"]: r for r in await eyes.rows(GRADED_SQL, ids=look_ids)} if look_ids else {}
    links = await read_links(eyes, (t for r in rows for t in r["things"]),
                             [(r["things"][0], looks[r["look_id"]]) for r in rows if r["kind"] == "deviation" and r["look_id"] in looks])
    fed = await read_sources(eyes, (e for r in rows for e in r["evidence_refs"]), looks.values())
    found = []
    for r in rows:
        try:
            found.append(as_agenda_finding(r, links, fed, looks, regions or {}))
        except ValueError as exc:       # never left out in silence: the log names the row that is in the way
            raise ValueError(f"finding {r['finding_id']} does not fit the page: {str(exc)[:300]}") from exc
    return AgendaFindingsPageV1(findings=found, more=more, regions=regions, looks=asked), links


__all__ = ["Links", "as_agenda_finding", "check_readable", "findings_page", "label_of", "look_report", "names_prime_act", "page_and_links",
           "read_links", "read_sources"]
