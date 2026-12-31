"""Possible links: names found in new records as they arrive, and once a day the nearest stored vectors (issue #5157, task C11).

No model is called. The vectors are the ones Orion's memory search already keeps (collection orion_lived_memory); a memory with no link
to a named thing is compared with the others by its own stored vector. Both only propose: an explorer opens the two records and checks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Callable, Optional
from uuid import uuid4

from app.readers import JOINED_PAIRS_SQL, NAMES_SQL, NEW_RECORDS_SQL, SKIP_KINDS, UNLINKED_MEMORIES_SQL, Readers, openable
from app.store import Store
from orion.exploration.candidates import mutual_nearest, names_in, pair, reopens
from orion.refs import ref_kind
from orion.schemas.exploration import LinkCandidateV1

logger = logging.getLogger("orion-explorer.proposer")

NAMES_EVERY = timedelta(minutes=5)
VECTORS_EVERY = timedelta(hours=24)
PER_PASS = 20
LOOK_BACK = timedelta(hours=24)
READ_MAX = 500
TICK = timedelta(microseconds=1)
COLLECTION = "orion_lived_memory"
# A memory's named things were resolved when it was kept; these rows would only repeat that.
ALREADY_RESOLVED = frozenset({"memory_episode"})


def _http(url: str, body: Optional[dict] = None) -> Any:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10.0) as resp:  # noqa: S310 -- an internal service URL
        return json.loads(resp.read())


class Proposer:
    def __init__(self, store: Store, readers: Readers, chroma_url: str, http: Callable[..., Any] = _http) -> None:
        self.store, self.readers, self.chroma, self.http = store, readers, chroma_url.rstrip("/"), http
        self.since: Optional[datetime] = None
        self.names_at: Optional[datetime] = None
        self.vectors_at: Optional[datetime] = None
        self.last_error: Optional[str] = None

    async def run(self, now: datetime) -> int:
        """Propose what is due. Never raises."""
        made = 0
        for due, every, work in ((self.names_at, NAMES_EVERY, self.by_name), (self.vectors_at, VECTORS_EVERY, self.by_vector)):
            if due is not None and now - due < every:
                continue
            setattr(self, "names_at" if work == self.by_name else "vectors_at", now)
            try:
                made += await work(now)
                self.last_error = None
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{work.__name__}: {type(exc).__name__}: {str(exc)[:200]}"
                logger.warning("possible_links_not_proposed err=%s", self.last_error)
        return made

    async def by_name(self, now: datetime) -> int:
        if self.since is None:
            self.since = now - LOOK_BACK        # after a restart too: a pair that is stored already proposes nothing new
        read = await self.readers.rows(NEW_RECORDS_SQL, since=self.since, no=sorted(SKIP_KINDS | ALREADY_RESOLVED), n=READ_MAX)
        if not read:
            return 0
        rows = [r for r in read if openable(r["event_id"])]
        # One chronicle commit gives all its rows one time. A cut read starts again at that time; a repeat proposes nothing new.
        last, cut = read[-1]["ingested_at"], len(read) == READ_MAX and read[0]["ingested_at"] != read[-1]["ingested_at"]
        upto = last - TICK if cut else last
        known = await self.readers.rows(NAMES_SQL)
        names, degree = {r["ref"]: r["key"] for r in known}, {r["ref"]: r["n"] for r in known}
        found = {r["event_id"]: names_in(r["label"], names, degree) for r in rows}
        linked = await self._joined([e for e, refs in found.items() if refs])
        made = 0
        for r in rows:
            about = {x for x in (openable(x) for x in [r["subject_ref"], *(r["related_refs"] or [])]) if x}
            for ref in found[r["event_id"]]:
                if made < PER_PASS and pair(r["event_id"], ref) not in linked and ref not in about:
                    made += await self._propose(r["event_id"], ref, "name", r["event_id"], now)
            if found[r["event_id"]]:
                await self._reopen(r["event_id"], about | set(found[r["event_id"]]))
            if made >= PER_PASS:
                upto = min(upto, r["ingested_at"] - TICK)
                break
        self.since = max(self.since, upto)
        return made

    async def by_vector(self, now: datetime) -> int:
        last = await self.store.last_proposed("vector")
        if last is not None and now - last < VECTORS_EVERY:
            return 0
        alone = [f"episode_memory:{r['id']}" for r in await self.readers.rows(UNLINKED_MEMORIES_SQL)]
        if not alone:
            return 0
        collections = await self._chroma("/api/v1/collections")
        cid = next(c["id"] for c in collections if c["name"] == COLLECTION)
        near = await self._nearest(cid, alone)
        near |= await self._nearest(cid, sorted({n[0] for n in near.values() if n} - set(near)))
        pairs = [(openable(a), openable(b)) for a, b in mutual_nearest(near) if a in alone or b in alone]
        pairs = [p for p in pairs if p[0] and p[1]]
        linked = await self._joined([p[0] for p in pairs])
        made = 0
        for a, b in pairs:
            if made < PER_PASS and pair(a, b) not in linked:
                made += await self._propose(a, b, "vector", f"vector_search:{COLLECTION}:{now.date().isoformat()}", now)
        return made

    async def _nearest(self, collection: str, ids: list[str]) -> dict[str, list[str]]:
        """id -> its nearest other ids, by the vectors already stored."""
        if not ids:
            return {}
        base = f"/api/v1/collections/{collection}"
        got = await self._chroma(f"{base}/get", {"ids": ids, "include": ["embeddings"]})
        if not got.get("ids"):
            return {}
        hits = await self._chroma(f"{base}/query", {"query_embeddings": got["embeddings"], "n_results": 3, "include": ["distances"]})
        return {i: [h for h in row if h != i] for i, row in zip(got["ids"], hits["ids"])}

    async def _chroma(self, path: str, body: Optional[dict] = None) -> Any:
        began = time.perf_counter()
        try:
            return await asyncio.to_thread(self.http, self.chroma + path, *([body] if body is not None else []))
        finally:
            self.readers.seconds += time.perf_counter() - began

    async def _joined(self, refs: list[str]) -> set[tuple[str, str]]:
        return {pair(r["from_ref"], r["to_ref"]) for r in await self.readers.rows(JOINED_PAIRS_SQL, refs=refs, skip=self.readers.skip)} if refs else set()

    async def _propose(self, a: str, b: str, by: str, source: str, now: datetime) -> int:
        a, b = pair(a, b)
        return int(await self.store.add_candidate(LinkCandidateV1(
            candidate_id=uuid4().hex, a_ref=a, b_ref=b, proposed_by=by, proposed_from=source, proposed_at=now)))

    async def _reopen(self, record: str, names: set[str]) -> None:
        """A new record names both sides of a rejected link that its check never saw: look again."""
        for old in await self.store.candidates("state = 'rejected' AND a_ref = ANY(%(n)s) AND b_ref = ANY(%(n)s)", {"n": sorted(names)}):
            if reopens(old, record, names):
                await self.store.save_candidate(old.model_copy(update={"state": "open", "proposed_from": record}))


def check_domain(candidate: LinkCandidateV1) -> str:
    from app.readers import domain_of

    return domain_of(candidate.a_ref if ref_kind(candidate.b_ref) == "referent" else candidate.b_ref)


__all__ = ["Proposer", "check_domain"]
