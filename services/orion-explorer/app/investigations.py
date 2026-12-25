"""The record of an investigation Prime asked for (issue #5159, step 7b). Off unless EXPLORER_INVESTIGATIONS_ENABLED.

The run itself is in orion-durable-runs (app/commission_graph.py): it asks the model and decides what to open. This service opens the records with
the explorers' own read functions and keeps the row in ``exploration_work`` (``kind = 'investigator'``), because it is that table's only writer.

Every call can be sent again: the same request gives the same row, a step that is stored is not done twice, and an end that is stored stays. Nothing
here calls a model, and the coordinator never takes one of these rows.
"""

from __future__ import annotations

import asyncio
from itertools import zip_longest
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional

from app.agenda_page import label_of
from app.readers import Readers
from app.store import Store
from orion.exploration.domains import domain_of
from orion.exploration.trail import HUB_OVER, Opened
from orion.prime.agenda_view import named_in, say
from orion.schemas.agenda import REQUEST_REF
from orion.schemas.exploration import ExplorationFindingV1, ExplorationOptionV1, ExplorationStepV1, ExplorationWorkV1, WorkChainV1
from orion.schemas.exploration_commission import (RECORDS_MAX, EvidencePageV1, InvestigationEndV1, InvestigationFindingV1, InvestigationOpenV1,
                                                  InvestigationOptionV1, InvestigationPageV1, InvestigationRecordV1, InvestigationStepV1)
from orion.schemas.exploration_commission import investigation_work_id as work_id_for

STEP_DB_SEC = 10.0
OPTIONS_A_STEP = 20
OPTIONS_SHOWN = 20
STATES = {"running": "running", "done": "done", "failed": "failed", "stopped": "expired"}


class Refused(ValueError):
    """The request can not be done as asked, now or later."""


class NotThere(LookupError):
    pass


def in_turn(lists: Iterable[Iterable[str]]) -> list[str]:
    """The first of each, then the second of each, and so on, each ref once."""
    return list(dict.fromkeys(r for row in zip_longest(*lists) for r in row if r is not None))


def options_of(got: Opened, visits: dict[str, int]) -> tuple[list[ExplorationOptionV1], int]:
    """What one record points at: stored links first, the least looked at first. Hubs are left out."""
    near = {x.b if x.a == got.ref else x.a for x in got.links if got.ref in (x.a, x.b)} - {got.ref}
    hubs = {r for r in near if got.degree.get(r, 0) > HUB_OVER}
    out = [ExplorationOptionV1(ref=r, links=1, visits=visits.get(r, 0)) for r in near - hubs]
    out += [ExplorationOptionV1(ref=r, links=0, visits=visits.get(r, 0), via="time") for r in got.same_time if r not in near and r != got.ref]
    return sorted(out, key=lambda o: (-o.links, o.visits, o.ref))[:OPTIONS_A_STEP], len(hubs)


class Investigations:
    def __init__(self, store: Store, readers: Readers, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.store, self.readers, self.now = store, readers, now
        self._one = asyncio.Lock()      # one investigation runs at a time, so its steps never overlap

    async def evidence(self, finding_ids: Iterable[str]) -> EvidencePageV1:
        found = await self._findings(finding_ids)
        lines, words = await self._in_words(found)
        return EvidencePageV1(findings=lines, words=words)

    async def open(self, ask: InvestigationOpenV1) -> InvestigationPageV1:
        async with self._one:
            work_id = work_id_for(ask.request_id)
            if (work := await self._work(work_id)) is None:
                found, now = await self._findings(ask.finding_ids), self.now()
                before = await self._work(work_id_for(ask.parent_request_id)) if ask.parent_request_id else None
                start, chain = found[0].evidence_refs[0], None
                if before is None:
                    chain = WorkChainV1(chain_id=work_id, root_ref=start, root_kind="prime_request", started_by_prime=True,
                                        limits_json={"steps": RECORDS_MAX}, state="open", opened_at=now)
                work = ExplorationWorkV1(
                    work_id=work_id, kind="investigator", chain_id=before.chain_id if before else work_id, parent_id=before.work_id if before else None,
                    domain=domain_of(start), start_ref=start, mode="request", depth=before.depth + 1 if before else 1, why=ask.question,
                    asked_by=REQUEST_REF + ask.request_id, limits_json={"steps": RECORDS_MAX, "finding_ids": [f.finding_id for f in found]},
                    state="running", requested_at=now, admitted_at=now, started_at=now)
                if before is not None:
                    await self.store.reopen_chain(before.chain_id)
                await self.store.add_work(work, chain)
            return await self._page(work)

    async def page(self, work_id: str) -> InvestigationPageV1:
        return await self._page(await self._need(work_id))

    async def step(self, work_id: str, step: InvestigationStepV1) -> InvestigationPageV1:
        async with self._one:
            work = await self._need(work_id)
            stored = {s.n: s for s in work.steps_json}
            if step.n in stored:
                if stored[step.n].ref != step.ref:
                    raise Refused(f"step {step.n} is stored already, and it opened another record")
                return await self._page(work)
            if work.state != "running":
                raise Refused(f"this investigation is over ({work.state})")
            if step.n != len(work.steps_json) + 1:
                raise Refused(f"the next step is {len(work.steps_json) + 1}")
            offered = {r for f in await self._findings(work.limits_json["finding_ids"]) for r in f.evidence_refs}
            offered |= {o.ref for s in work.steps_json for o in s.options}
            if step.ref not in offered or step.ref in {s.ref for s in work.steps_json}:
                raise Refused("that record was not one it could open next")
            eyes = self.readers.fresh()
            got = await eyes.open(step.ref, domain=domain_of(step.ref), limit_sec=STEP_DB_SEC)
            options, hubs = [], 0
            if got.status == "opened":
                near = {r for x in got.links for r in (x.a, x.b)} | set(got.same_time)
                options, hubs = options_of(got, await self.store.visits(near - {step.ref}))
                work.opened_refs.append(step.ref)
            work.steps_json.append(ExplorationStepV1(n=step.n, at=self.now(), ref=step.ref, status=got.status, reason=got.reason, options=options,
                                                     hubs_left_out=hubs, more=got.more, db_seconds=got.db_seconds))
            work.db_seconds = round(work.db_seconds + got.db_seconds, 4)
            await self.store.save_work(work)
            return await self._page(work)

    async def end(self, work_id: str, end: InvestigationEndV1) -> InvestigationPageV1:
        """The first end stays. An answer that cites a record this investigation did not open is refused here too, whatever the run checked."""
        async with self._one:
            work = await self._need(work_id)
            if work.state == "running":
                if end.answer and (strange := {*end.answer.refs_for, *end.answer.refs_against} - set(work.opened_refs)):
                    raise Refused(f"the claim cites {sorted(strange)[0]}, which this investigation did not open")
                now = self.now()
                work.state = {"done": "done", "failed": "failed", "expired": "stopped"}[end.state]
                work.reason, work.finished_at = end.reason, now
                work.wall_seconds = round((now - (work.started_at or work.requested_at)).total_seconds(), 2)
                if end.answer:
                    work.result_json = {"answer": end.answer.model_dump(mode="json")}
                await self.store.save_work(work)
            await self.store.close_chain(work.chain_id, work.finished_at or self.now())
            return await self._page(work)

    # --- reads ----------------------------------------------------------------------------------------------------------------------

    async def _work(self, work_id: str) -> Optional[ExplorationWorkV1]:
        got = await self.store.work("work_id = %(w)s AND kind = 'investigator'", {"w": work_id}, limit=1)
        return got[0] if got else None

    async def _need(self, work_id: str) -> ExplorationWorkV1:
        if (work := await self._work(work_id)) is None:
            raise NotThere("no such investigation")
        return work

    async def _findings(self, finding_ids: Iterable[str]) -> list[ExplorationFindingV1]:
        ids = list(dict.fromkeys(finding_ids))
        rows = {f.finding_id: f for f in await self.store.findings_by_id(ids)}
        if gone := [i for i in ids if i not in rows]:
            raise NotThere(f"no finding {gone[0]}")
        return [rows[i] for i in ids]

    async def _in_words(self, found: list[ExplorationFindingV1], more: Iterable[str] = ()) -> tuple[list[InvestigationFindingV1], dict[str, str]]:
        lines = {f.finding_id: label_of(f) for f in found}
        refs = {r for f in found for r in (*f.things, *f.evidence_refs, *named_in(lines[f.finding_id]))} | set(more)
        words = {r: w for r, (_, w) in (await self.readers.fresh().labels(refs)).items()}
        return [InvestigationFindingV1(finding_id=f.finding_id, label=say(lines[f.finding_id], f.things, words)[:300],
                                       evidence_refs=f.evidence_refs) for f in found], words

    async def _page(self, work: ExplorationWorkV1) -> InvestigationPageV1:
        found = await self._findings(work.limits_json["finding_ids"])
        gone = {s.ref for s in work.steps_json}
        going = work.state == "running" and len(gone) < RECORDS_MAX
        own = [r for r in in_turn(f.evidence_refs for f in found) if going and r not in gone]
        led_to = in_turn([o.ref for o in sorted(s.options, key=lambda o: (-o.links, o.visits, o.ref))] for s in work.steps_json)
        led_to = [r for r in led_to if going and r not in gone and r not in own]
        lines, words = await self._in_words(found, [*gone, *own, *led_to])
        # A record without words could not be judged, so it is not offered. Every second place is for what lies outside the findings: only that can
        # break a claim made from them.
        ahead = in_turn([r for r in part if words.get(r)] for part in (own, led_to))
        return InvestigationPageV1(
            work_id=work.work_id, state=STATES[work.state], findings=lines,
            records=[InvestigationRecordV1(ref=s.ref, status="opened" if s.status == "opened" else "unavailable", words=words.get(s.ref),
                                           reason=s.reason) for s in work.steps_json],
            options=[InvestigationOptionV1(ref=r, words=words[r]) for r in ahead[:OPTIONS_SHOWN]])


__all__ = ["Investigations", "NotThere", "Refused", "options_of", "work_id_for"]
