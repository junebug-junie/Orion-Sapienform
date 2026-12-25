"""Reads and the one write of ``mind.understanding`` (Understanding Step 1a, shadow; issue #5159, checklist #5743).

This service is the only writer of the five ``understanding_*`` tables, and only ever inserts. It writes nothing else:
no ``temporal_self_event``, no ``experience_use``, no act. The event reads are the benchmark's own statements
(orion/understanding/sql.py)."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from orion.feeling.shift import (
    READ_BACK, SPELL_ROWS_SQL, crossed_between, said_in_labels, shift_words, shifts_by_event, understanding_arm, with_words,
)
from orion.schemas.understanding import (
    UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingMissV1, UnderstandingRunBriefV1, UnderstandingVersionV1,
)
from orion.understanding.evidence import ALLOWED_KINDS
from orion.understanding.gather import gather
from orion.understanding.prompt import Concern, build_prompt
from orion.understanding.record import UnderstandingRecord, miss_id_for, version_id_for
from orion.understanding.sql import (
    ARC_SUBJECTS_SQL, BODY_SQL, EVENTS_BY_ID_SQL, WINDOW_EVENTS_SQL, bodies_by_event, body_params,
)
from orion.understanding.verify import claim_id_for, standing_text

PRIME_STATE_KEY = "orion:prime:state"
FIRST_WINDOW = timedelta(hours=24)  # what a run with no earlier version looks back on
# An event's ingested_at is its transaction's start, so a row can appear a little after its own stamp. The window ends
# this far back, or the next window would start after a row nobody saw. The poller waits as long before it starts a run for
# a message, so the window always covers the message too.
WINDOW_SETTLE = timedelta(seconds=60)
_LOCK = "SELECT pg_advisory_xact_lock(hashtext('understanding_version'))"

LATEST_VERSION_SQL = "SELECT * FROM understanding_version ORDER BY created_at DESC, version_id DESC LIMIT 1"
CLAIMS_SQL = "SELECT * FROM understanding_claim WHERE version_id = %(version_id)s"
LATER_DROPS_SQL = """
SELECT dropped_claims FROM understanding_miss WHERE created_at >= %(since)s AND dropped_claims <> '[]'::jsonb
"""

_CLAIM_COLUMNS = ("claim_id", "version_id", "claim_text", "citations_json", "concern_id", "open_thread_ref",
                  "carried_from_claim_id", "released_concern_id", "concern_text", "created_at")


def _insert(table: str, columns: Iterable[str], key: str) -> str:
    cols = list(columns)
    return (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(f'%({c})s' for c in cols)}) "
            f"ON CONFLICT ({key}) DO NOTHING RETURNING {key}")


VERSION_COLUMNS = tuple(f for f in UnderstandingVersionV1.model_fields if f not in ("schema_version", "claims", "grade_status"))
MISS_COLUMNS = tuple(UnderstandingMissV1.model_fields)
INSERT_VERSION_SQL = _insert("understanding_version", VERSION_COLUMNS, "version_id")
INSERT_CLAIM_SQL = _insert("understanding_claim", _CLAIM_COLUMNS, "claim_id")
INSERT_MISS_SQL = _insert("understanding_miss", MISS_COLUMNS, "miss_id")


class ParentMoved(RuntimeError):
    """Another version was stored since this run read the picture. Storing now would lose its claims."""


async def _all(conn: Any, sql: str, params: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def read_bodies(conn: Any, events: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    found = {}
    for kind, (_, sql) in BODY_SQL.items():
        params = body_params(kind, events)
        if params["refs"]:
            found[kind] = await _all(conn, sql, {k: v for k, v in params.items() if f"%({k})s" in sql})
    return bodies_by_event(events, found)


async def read_events(conn: Any, ids: Sequence[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Mapping[str, Any]]]:
    """(the rows that exist now for these ids, their bodies)."""
    if not ids:
        return {}, {}
    rows = await _all(conn, EVENTS_BY_ID_SQL, {"ids": list(ids)})
    return {str(r["event_id"]): r for r in rows}, await read_bodies(conn, rows)


async def read_cited(conn: Any, claims: Sequence[UnderstandingClaimV1], also: Iterable[str] = ()) -> tuple[
        dict[str, dict[str, Any]], dict[str, Mapping[str, Any]]]:
    """``read_events`` for what stored claims cite, with the words each was told. For everyone who judges or shows them later."""
    events, bodies = await read_events(conn, sorted({*also, *(x.event_id for c in claims for x in c.citations)}))
    return events, with_words(bodies, said_in_labels(claims))


def claim_from_row(row: Mapping[str, Any]) -> UnderstandingClaimV1:
    return UnderstandingClaimV1(
        claim_id=row["claim_id"], claim_text=row["claim_text"],
        citations=[UnderstandingCitationV1.model_validate(c) for c in row["citations_json"]],
        concern_id=row["concern_id"], open_thread_ref=row["open_thread_ref"],
        carried_from_claim_id=row["carried_from_claim_id"], released_concern_id=row["released_concern_id"],
        concern_text=row["concern_text"])


async def read_claims(conn: Any, version_id: str) -> list[UnderstandingClaimV1]:
    """A version's claims in the order they were stored: a claim id is made from its place."""
    claims = [claim_from_row(r) for r in await _all(conn, CLAIMS_SQL, {"version_id": version_id})]
    place = {claim_id_for(version_id, i): i for i in range(len(claims))}
    return sorted(claims, key=lambda c: (place.get(c.claim_id, len(claims)), c.claim_id))


async def read_picture(conn: Any) -> tuple[Optional[dict[str, Any]], list[UnderstandingClaimV1]]:
    """(the newest version's row, its claims without those a later miss dropped)."""
    rows = await _all(conn, LATEST_VERSION_SQL)
    if not rows:
        return None, []
    gone = {d["claim_id"] for r in await _all(conn, LATER_DROPS_SQL, {"since": rows[0]["created_at"]})
            for d in r["dropped_claims"]}
    return rows[0], [c for c in await read_claims(conn, rows[0]["version_id"]) if c.claim_id not in gone]


def prime_view(raw: Any) -> tuple[list[Concern], list[str], str]:
    """(the concerns Prime holds, their refs, which saved state this was). Raises when there is no state: reading that as
    "no concerns" would cut every claim loose from the concern it is about."""
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import held_now_refs

    if not raw:
        raise RuntimeError(f"{PRIME_STATE_KEY} is empty: Prime's concerns are not known")
    state = PrimeStateV1.model_validate(json.loads(raw))
    ref = state.last_thought_id or (f"prime_state:{state.last_thought_at.isoformat()}" if state.last_thought_at else "prime_state:new")
    return [Concern(c.concern_id, c.text) for c in state.concerns], held_now_refs(state), ref


async def feeling_part(conn: Any, trigger_ref: str, *, since: datetime, as_of: datetime) -> dict[str, Any]:
    """The run's half of the comparison, and the spells that became a feeling since the last picture. The event that opened one
    is usually older than the window, so it is read by id."""
    spells = await _all(conn, SPELL_ROWS_SQL, {"since": since - 2 * READ_BACK, "until": as_of})
    new = crossed_between(shifts_by_event(spells, now=as_of).values(), since, as_of)
    words = {s.spell.event_id: shift_words(s) for s in new}
    return {"arm": understanding_arm(trigger_ref), "words": words,
            "rows": await _all(conn, EVENTS_BY_ID_SQL, {"ids": list(words)}) if words else []}


async def gather_run(pool: Any, redis_get: Callable[[str], Awaitable[Any]], brief: UnderstandingRunBriefV1, run_id: str, *,
                     now: datetime, feeling: bool = False) -> dict[str, Any]:
    """Everything the run needs, as plain data for its checkpoint. ``feeling``: AROUSAL_SPELL_UNDERSTANDING_ENABLED."""
    from orion.integration.organs import load_organs

    concerns, held, prime_ref = prime_view(await asyncio.wait_for(redis_get(PRIME_STATE_KEY), timeout=5.0))
    as_of = now - WINDOW_SETTLE
    if brief.trigger_kind == "chat_turn":  # its message is always in the window. An away trigger's time is only a boundary of the day
        as_of = max(brief.trigger_at, as_of)
    async with pool.connection() as conn:
        parent, previous = await read_picture(conn)
        since = parent["created_at"] if parent else as_of - FIRST_WINDOW
        arcs = [r[4:] for r in held if r.startswith("arc:")]
        subjects = {r["arc_id"]: r["subject_ref"] for r in await _all(conn, ARC_SUBJECTS_SQL, {"ids": arcs})} if arcs else {}
        rows = await _all(conn, WINDOW_EVENTS_SQL, {"since": since, "as_of": as_of, "kinds": sorted(ALLOWED_KINDS)})
        bodies = await read_bodies(conn, rows)
        cited, cited_bodies = await read_events(conn, sorted({x.event_id for c in previous for x in c.citations}))
        felt = await feeling_part(conn, brief.trigger_ref, since=since, as_of=as_of) if feeling else None
    # What an earlier claim was told stays with it, in both halves and also after the switch went off. No claim: no words.
    told = said_in_labels(previous)
    pinned: list[str] = []
    if felt is not None and felt["arm"] == "shown":
        here = {str(r["event_id"]) for r in rows}
        rows = [*rows, *(r for r in felt["rows"] if str(r["event_id"]) not in here)]
        told = {**felt["words"], **told}
        pinned = list(felt["words"])  # newer arousal rows would take the two seats of their organ, and the spell would not be shown
    if told:
        bodies, cited_bodies = with_words(bodies, told), with_words(cited_bodies, told)

    def build() -> dict[str, Any]:
        got = gather(rows, bodies, since=since, as_of=as_of, run_ref=run_id, registry=load_organs(), held=held,
                     arc_subjects=subjects, pinned=pinned)
        shown = build_prompt(got.events, as_of=as_of, concerns=concerns, previous=previous,
                             standing=standing_text(previous, events=cited, bodies=cited_bodies, as_of=as_of))
        return {
            "as_of": as_of.isoformat(), "since": since.isoformat(),
            "parent_version_id": parent["version_id"] if parent else None,
            "parent_model_id": parent["model_id"] if parent else None, "prime_state_ref": prime_ref,
            "previous": [c.model_dump(mode="json") for c in previous],
            "concerns": {c.concern_id: c.text for c in concerns},
            "events_shown": len(got.events),
            "shown": {"prompt": shown.prompt, "events": dict(shown.events), "concerns": dict(shown.concerns),
                      "previous": {h: c.claim_id for h, c in shown.previous.items()}},
            "label_lost_by_kind": got.label_lost_by_kind,
            "counts": {"claims_before": len(previous), "seen_by_kind": got.seen_by_kind, "read_by_kind": got.read_by_kind,
                       "unreadable_by_kind": got.unreadable_by_kind, "too_old_by_kind": got.too_old_by_kind,
                       "gathered_by_kind": got.gathered_by_kind},
            # The words this run was shown, for its own check of the reply: a spell may cross its line while it waits.
            **({"told": told} if told else {}),
            **({"feeling": {"arm": felt["arm"], "event_ids": list(felt["words"]),
                            "seated": [e.event_id for e in got.events if e.event_id in pinned]}} if felt is not None else {}),
        }

    return await asyncio.to_thread(build)  # up to 1,000 rows of each kind: never on the event loop


def _row(record: UnderstandingRecord, columns: Sequence[str]) -> dict[str, Any]:
    from psycopg.types.json import Jsonb

    plain, stored = record.model_dump(mode="json"), record.model_dump()
    return {c: stored[c] if c in ("created_at", "expectation_ids") else Jsonb(plain[c]) if isinstance(plain[c], (dict, list))
            else plain[c] for c in columns}


async def stored_outcome(conn: Any, run_id: str) -> Optional[dict[str, Any]]:
    """What this run already stored, or None."""
    version_id, miss_id = version_id_for(run_id), miss_id_for(run_id)
    if await _all(conn, "SELECT version_id FROM understanding_version WHERE version_id = %(id)s", {"id": version_id}):
        n = await _all(conn, "SELECT count(*) AS n FROM understanding_claim WHERE version_id = %(id)s", {"id": version_id})
        return {"outcome": "version", "version_id": version_id, "claims": int(n[0]["n"])}
    miss = await _all(conn, "SELECT outcome, detail FROM understanding_miss WHERE miss_id = %(id)s", {"id": miss_id})
    return {"outcome": miss[0]["outcome"], "miss_id": miss_id, "detail": miss[0]["detail"]} if miss else None


async def persist(pool: Any, run_id: str, record: UnderstandingRecord) -> dict[str, Any]:
    """The run's one version (with its claims) or one miss, in one transaction. A second call stores nothing and returns
    what the first stored, even when the evidence reads differently by then."""
    from psycopg.types.json import Jsonb

    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(_LOCK)
            done = await stored_outcome(conn, run_id)
            if done is not None:
                return done
            if isinstance(record, UnderstandingMissV1):
                await conn.execute(INSERT_MISS_SQL, _row(record, MISS_COLUMNS))
            else:
                newest = await _all(conn, LATEST_VERSION_SQL)
                if (newest[0]["version_id"] if newest else None) != record.parent_version_id:
                    raise ParentMoved(f"parent {record.parent_version_id} is not the newest version")
                await conn.execute(INSERT_VERSION_SQL, _row(record, VERSION_COLUMNS))
                for claim in record.claims:
                    row = claim.model_dump()
                    row["citations_json"] = Jsonb([c.model_dump(mode="json") for c in claim.citations])
                    await conn.execute(INSERT_CLAIM_SQL, {**{c: row.get(c) for c in _CLAIM_COLUMNS},
                                                          "version_id": record.version_id, "created_at": record.created_at})
            return await stored_outcome(conn, run_id) or {}


async def record_skip(pool: Any, miss: UnderstandingMissV1) -> bool:
    """A trigger that got no run (capped, or Prime off). True: it was not on record yet."""
    async with pool.connection() as conn:
        return bool(await (await conn.execute(INSERT_MISS_SQL, _row(miss, MISS_COLUMNS))).fetchone())
