"""Reads and the one write of ``mind.understanding`` (Understanding Step 1a, shadow; issue #5159, checklist #5743).

This service is the only writer of the ``understanding_*`` tables, and only ever inserts. It writes nothing else:
no ``temporal_self_event``, no ``experience_use``, no act. The event reads are the benchmark's own statements
(orion/understanding/sql.py)."""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from psycopg import OperationalError

from app.expecting_store import feeling_line, insert_answers, read_left, read_refused, read_roots, read_waiting
from orion.expecting.misses import Miss
from orion.expecting.score import WAKE_LINE
from orion.exploration.words import read_finding_words
from orion.feeling.shift import (
    READ_BACK, SPELL_ROWS_SQL, crossed_between, said_in_labels, shift_words, shifts_by_event, understanding_arm, with_words,
)
from orion.schemas.expecting import UnderstandingMissAnswerV1
from orion.schemas.understanding import (
    UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingMissV1, UnderstandingRunBriefV1, UnderstandingVersionV1,
)
from orion.understanding.back import LeftMiss, told_lines
from orion.understanding.evidence import ALLOWED_KINDS
from orion.understanding.gather import gather
from orion.understanding.prompt import Concern, build_prompt
from orion.understanding.self_context import (
    JUNIPER_PAGE_SQL, PAGES_BY_ID_SQL, SELF_DEFINITION_SQL, SELF_PLACE, STORY_SQL, WANTS_BY_ID_SQL, WANTS_SQL, SelfContext,
)
from orion.understanding.record import NO_NEW_EVENTS, UnderstandingRecord, miss_id_for, version_id_for
from orion.understanding.sql import (
    ARC_SUBJECTS_SQL, BODY_SQL, EVENTS_BY_ID_SQL, WINDOW_EVENTS_SQL, bodies_by_event, body_params,
)
from orion.understanding.verify import claim_id_for, standing_text

logger = logging.getLogger("orion-durable-runs.understanding.store")

# UNDERSTANDING_FINDINGS_ENABLED, set where the service builds its runs (AdmissionRuntime._understanding_deps). One value for the run, the grader
# and the routes: were they to differ, the grader would call evidence gone that the run had read.
findings_on = False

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
# When a model was last shown the picture. created_at is the time the run read the world, and 0 ms means that no model was asked.
LAST_ASKED_SQL = """
SELECT greatest((SELECT max(created_at) FROM understanding_version WHERE elapsed_ms > 0),
                (SELECT max(created_at) FROM understanding_miss WHERE outcome IN ('nothing_changed', 'no_valid_claims')
                   AND detail IS DISTINCT FROM %(not_asked)s)) AS at
"""

# What the explorers found, for UNDERSTANDING_FINDINGS_ENABLED. Never the finding's label: it is only ids.
FINDINGS_SQL = """
SELECT finding_id, kind, things, evidence_refs, measure, measure_json FROM exploration_finding WHERE finding_id = ANY(%(ids)s)
"""

_CLAIM_COLUMNS = ("claim_id", "version_id", "claim_text", "citations_json", "concern_id", "open_thread_ref",
                  "carried_from_claim_id", "released_concern_id", "concern_text", "expects", "expect_by", "ends_when", "created_at")


def _insert(table: str, columns: Iterable[str], key: str) -> str:
    cols = list(columns)
    return (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(f'%({c})s' for c in cols)}) "
            f"ON CONFLICT ({key}) DO NOTHING RETURNING {key}")


VERSION_COLUMNS = tuple(f for f in UnderstandingVersionV1.model_fields 
                        if f not in ("schema_version", "claims", "grade_status", "expectation_ids"))
MISS_COLUMNS = tuple(UnderstandingMissV1.model_fields)
INSERT_VERSION_SQL = _insert("understanding_version", VERSION_COLUMNS, "version_id")
INSERT_CLAIM_SQL = _insert("understanding_claim", _CLAIM_COLUMNS, "claim_id")
INSERT_MISS_SQL = _insert("understanding_miss", MISS_COLUMNS, "miss_id")

Situation = Callable[[datetime, datetime], Awaitable[list[str]]]
Links = Callable[..., Awaitable[tuple[list[dict[str, Any]], dict[str, list[str]]]]]  # WayRoundStore.linked
# Each of these has a comparison that holds it back on half of the runs, so a link must not bring one in by another door.
NOT_BY_LINK = frozenset({"arousal_transition", "feeling_transition", "feeling_noticed"})


class ParentMoved(RuntimeError):
    """Another version was stored since this run read the picture. Storing now would lose its claims."""


async def _all(conn: Any, sql: str, params: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def read_findings(conn: Any, events: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """event_id -> {words, why} of the explorers' findings among the events. A finding with no words, or that can not be read, has a
    ``why`` and supports nothing; the run goes on. A database that is away fails the run, as every other read here does."""
    at = {str(e["source_ref"]): str(e["event_id"]) for e in events if e["source_kind"] == "exploration_finding" and e.get("source_ref")}
    if not at:
        return {}

    away: list[OperationalError] = []

    async def rows(sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            async with conn.transaction():  # a read that fails must not end the caller's own transaction
                return await _all(conn, sql, params)
        except OperationalError as exc:
            away.append(exc)
            raise
    try:
        said = await read_finding_words(rows, await rows(FINDINGS_SQL, {"ids": sorted(at)}))
    except Exception as exc:  # noqa: BLE001 -- no such table, or no right to read it
        if isinstance(exc, OperationalError):
            raise
        logger.warning("understanding_findings_unread n=%d err=%s", len(at), type(exc).__name__)
        return {event_id: {"words": "", "why": f"unread: {type(exc).__name__}"} for event_id in at.values()}
    if away:    # read_words says "unread" and goes on. Here that would end every claim that rests on a finding
        raise away[0]
    # The reasons without their refs, so the line stays short. GET /exploration/chain/{id} on orion-explorer says them for each finding.
    if silent := Counter(str(f.why).split(": ")[0] for f in said.values() if f.why):
        logger.info("understanding_findings_without_words of=%d why=%s", len(said), dict(silent))
    return {at[i]: {"words": f.text, "why": f.why} for i, f in said.items()}


async def read_bodies(conn: Any, events: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    found = {}
    for kind, (_, sql) in BODY_SQL.items():
        params = body_params(kind, events)
        if params["refs"]:
            found[kind] = await _all(conn, sql, {k: v for k, v in params.items() if f"%({k})s" in sql})
    bodies = bodies_by_event(events, found)
    # Off: no read and no body, so evidence_text finds no words in a finding, as before.
    return bodies | await read_findings(conn, events) if findings_on else bodies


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
        concern_text=row["concern_text"], expects=row["expects"], expect_by=row["expect_by"], ends_when=row["ends_when"])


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


SELF_READ_SEC = 5.0


async def read_self(pool: Any) -> tuple[Optional[SelfContext], Optional[str]]:
    """(Orion's current words about themself, why there are none). On a connection of its own, and it never raises: the picture is
    then made without a self, as before, and the run's last event says why."""
    async def one(name: str, sql: str, params: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        async def read() -> list[dict[str, Any]]:
            async with pool.connection() as conn:
                return await _all(conn, sql, params)

        try:
            return await asyncio.wait_for(read(), SELF_READ_SEC)  # a locked table must not hold the run
        except Exception as exc:  # noqa: BLE001
            logger.warning("understanding_self_unread part=%s err=%s: %s", name, type(exc).__name__, str(exc)[:200])
            unread.append(name)
            return []

    unread: list[str] = []
    definition = await one("definition", SELF_DEFINITION_SQL)
    if not definition or not (definition[0]["content"] or "").strip():
        return None, "unread" if unread else "no_answer_yet"
    if not await one("story", STORY_SQL, {"entry_id": definition[0]["entry_id"]}):
        return None, "unread" if unread else "before_the_story"
    juniper = [r for r in await one("juniper", JUNIPER_PAGE_SQL) if (r["content"] or "").strip()]
    wants = [r for r in await one("wants", WANTS_SQL) if (r["words"] or "").strip()]
    return SelfContext(definition[0], juniper[0] if juniper else None, [r["words"] for r in wants], tuple(unread), [r["event_id"] for r in wants]), None


class AnswerTakenBack(LookupError):
    """Orion took the answer back after the run chose it."""


async def read_self_again(pool: Any, shown: Mapping[str, Any], *, to_show: bool) -> SelfContext:
    """The very words a run chose, by the ids it saved (SelfContext.refs). The words themselves are never saved with the run.
    ``to_show``: they are about to be shown, so an answer that Orion took back meanwhile raises AnswerTakenBack. False: the model has
    seen them, and its answer is checked against them. Raises when a row cannot be read."""
    async def read() -> SelfContext:
        async with pool.connection() as conn:
            pages = {r["entry_id"]: r for r in await _all(conn, PAGES_BY_ID_SQL, {"ids": [i for i in (shown["definition"], shown["juniper"]) if i]})}
            wants = {r["event_id"]: r["words"] for r in await _all(conn, WANTS_BY_ID_SQL, {"ids": shown["wants"]})} if shown["wants"] else {}
        if to_show and pages[shown["definition"]]["withdrawn_at"] is not None:
            raise AnswerTakenBack(shown["definition"])
        return SelfContext(pages[shown["definition"]], pages[shown["juniper"]] if shown["juniper"] else None,
                           [wants[i] for i in shown["wants"]], tuple(shown["unread"]), list(shown["wants"]))

    return await asyncio.wait_for(read(), SELF_READ_SEC)


async def feeling_part(conn: Any, trigger_ref: str, *, since: datetime, as_of: datetime) -> dict[str, Any]:
    """The run's half of the comparison, and the spells that became a feeling since the last picture. The event that opened one
    is usually older than the window, so it is read by id."""
    spells = await _all(conn, SPELL_ROWS_SQL, {"since": since - 2 * READ_BACK, "until": as_of})
    new = crossed_between(shifts_by_event(spells, now=as_of).values(), since, as_of)
    words = {s.spell.event_id: shift_words(s) for s in new}
    return {"arm": understanding_arm(trigger_ref), "words": words,
            "rows": await _all(conn, EVENTS_BY_ID_SQL, {"ids": list(words)}) if words else []}


async def _with_links(pool: Any, links: Links, previous: Sequence[UnderstandingClaimV1], rows: list[dict[str, Any]],
                      bodies: dict[str, Any], *, as_of: datetime) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[str]]]:
    """The run's rows and bodies with the linked events from before its window, and what each linked one is about. A read that fails
    leaves the run as it was."""
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    try:
        async with pool.connection() as conn:
            roots = await read_roots(conn, previous) if previous else {}
        found, linked = await links([f"understanding_claim:{r}" for r in dict.fromkeys(roots.values())], reader="understanding", as_of=as_of,
                                    hidden_kinds=set(get_args(TemporalSourceKind)) - (set(ALLOWED_KINDS) - NOT_BY_LINK))
        here = {str(r["event_id"]) for r in rows}
        older = [str(r["event_id"]) for r in found if str(r["event_id"]) not in here]
        if older:
            async with pool.connection() as conn:
                extra = await _all(conn, EVENTS_BY_ID_SQL, {"ids": older})
                bodies = {**await read_bodies(conn, extra), **bodies}
            rows = [*rows, *extra]
        return rows, bodies, linked
    except Exception as exc:  # noqa: BLE001
        logger.warning("understanding_links_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
        return rows, bodies, {}


async def gather_run(pool: Any, redis_get: Callable[[str], Awaitable[Any]], brief: UnderstandingRunBriefV1, run_id: str, *,
                     now: datetime, expecting: bool = True, feeling: bool = False, reads_self: bool = False,
                     feeling_transitions: bool = False, asks_back: bool = False,
                     situation: Optional[Situation] = None, links: Optional[Links] = None) -> dict[str, Any]:
    """Everything the run needs, as plain data for its checkpoint. ``expecting`` False: no guess that went wrong is asked about.
    ``feeling``: AROUSAL_SPELL_UNDERSTANDING_ENABLED.
    ``feeling_transitions``: FEELING_UNDERSTANDING_ENABLED. Half of the runs are held back.
    ``situation`` (UNDERSTANDING_REPLY_OUTCOMES_ENABLED): what came of the replies since the last picture, one line of context, apart
    from the guesses. None: nothing is read and the prompt has no such line.
    ``asks_back``: WAY_ROUND_ANSWERS_ENABLED. Read without looking at any arm, so both halves of every comparison get the same questions.
    While mind_answer cannot be read nobody can say how often a thing was asked, so the run goes on as with the switch off.
    ``reads_self``: the model is also shown Orion's own words about themself (step 9b).
    ``links`` (WAY_ROUND_SEATS_ENABLED): WayRoundStore.linked. What happened to the picture's claims, the held wants and the live pursuits
    gets up to three seats. None: nothing is read, and the run is what it was."""
    from orion.integration.organs import load_organs

    concerns, held, prime_ref = prime_view(await asyncio.wait_for(redis_get(PRIME_STATE_KEY), timeout=5.0))
    as_of = now - WINDOW_SETTLE
    if brief.trigger_kind == "chat_turn":  # its message is always in the window. An away trigger's time is only a boundary of the day
        as_of = max(brief.trigger_at, as_of)
    line = brief.wake_line or await feeling_line(redis_get)
    misses: list[Miss] = []
    lost: list[str] = []
    left: list[LeftMiss] = []
    told_back: list[str] = []
    asks_back = asks_back and expecting
    async with pool.connection() as conn:
        parent, previous = await read_picture(conn)
        asked_at = (await _all(conn, LAST_ASKED_SQL, {"not_asked": NO_NEW_EVENTS}))[0]["at"]
        since = parent["created_at"] if parent else as_of - FIRST_WINDOW
        arcs = [r[4:] for r in held if r.startswith("arc:")]
        subjects = {r["arc_id"]: r["subject_ref"] for r in await _all(conn, ARC_SUBJECTS_SQL, {"ids": arcs})} if arcs else {}
        kinds = set(ALLOWED_KINDS)
        from orion.feeling.attention import KIND as FEELING_TRANSITION_KIND, feeling_transition_arm
        if not feeling_transitions:
            kinds.discard(FEELING_TRANSITION_KIND)
        rows = await _all(conn, WINDOW_EVENTS_SQL, {"since": since, "as_of": as_of, "kinds": sorted(kinds)})
        transitions: Optional[dict[str, Any]] = None
        if feeling_transitions:  # counted in both halves: a run with none in its window says nothing about showing them
            # The ids too: a transition counts only in the first run that had it (scripts/analysis/feeling_understanding_compare.sql).
            here = sorted(str(r["event_id"]) for r in rows if r["source_kind"] == FEELING_TRANSITION_KIND)
            transitions = {"arm": feeling_transition_arm(brief.trigger_ref), "in_window": len(here), "event_ids": here}
            if transitions["arm"] != "shown":
                rows = [r for r in rows if r["source_kind"] != FEELING_TRANSITION_KIND]
        bodies = await read_bodies(conn, rows)
        cited, cited_bodies = await read_events(conn, sorted({x.event_id for c in previous for x in c.citations}))
        felt = await feeling_part(conn, brief.trigger_ref, since=since, as_of=as_of) if feeling else None
    linked: Optional[dict[str, list[str]]] = None
    about_seats: dict[str, list[str]] = {}
    in_window = {str(r["event_id"]) for r in rows}
    if links is not None:
        rows, bodies, linked = await _with_links(pool, links, previous, rows, bodies, as_of=as_of)
    # What an earlier claim was told stays with it, in both halves and also after the switch went off. No claim: no words.
    told = said_in_labels(previous)
    pinned: list[str] = []
    before_pin = rows
    if felt is not None and felt["arm"] == "shown":
        here = {str(r["event_id"]) for r in rows}
        rows = [*rows, *(r for r in felt["rows"] if str(r["event_id"]) not in here)]
        told = {**felt["words"], **told}
        pinned = list(felt["words"])  # newer arousal rows would take the two seats of their organ, and the spell would not be shown
    if told:
        bodies, cited_bodies = with_words(bodies, told), with_words(cited_bodies, told)
    lines = await situation(since, as_of) if situation is not None else []

    if asks_back:
        try:
            async with pool.connection() as conn:
                left = await read_left(conn, previous, line=line, now=now)
                told_back = told_lines(await read_refused(conn, asked_at)) if asked_at is not None else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("understanding_back_unread run=%s err=%s: %s", run_id, type(exc).__name__, str(exc)[:200])
            asks_back, left, told_back = False, [], []
    if expecting:
        try:  # on a connection of its own: what cannot be read is not asked about, and the picture goes on
            async with pool.connection() as conn:
                misses, lost = await read_waiting(conn, previous, line=line, now=now, **({"asks_back": True} if asks_back else {}))
        except Exception as exc:  # noqa: BLE001
            logger.warning("understanding_misses_unread run=%s err=%s: %s", run_id, type(exc).__name__, str(exc)[:200])
    due = [c for c in previous if c.expect_by is not None and c.expect_by <= as_of]
    me, no_self = await read_self(pool) if reads_self else (None, "switch_off")

    def build() -> dict[str, Any]:
        got = gather(rows, bodies, since=since, as_of=as_of, run_ref=run_id, registry=load_organs(), held=held,
                     arc_subjects=subjects, pinned=pinned, linked=linked, about_seats=about_seats)
        displaced: list[dict[str, str]] = []
        if pinned:  # the same run without the spell: what lost its seat to it
            kept = {e.event_id for e in got.events}
            plain = gather(before_pin, bodies, since=since, as_of=as_of, run_ref=run_id, registry=load_organs(), held=held, arc_subjects=subjects, linked=linked)
            displaced = [{"event_id": e.event_id, "source_kind": e.source_kind} for e in plain.events if e.event_id not in kept]
        ask_with = dict(as_of=as_of, concerns=concerns, previous=previous, misses=misses, situation=lines,
                        standing=standing_text(previous, events=cited, bodies=cited_bodies, as_of=as_of),
                        **({"left": left, "told_back": told_back, "asks_back": True} if asks_back else {}))
        shown = build_prompt(got.events, **ask_with)
        # The same prompt with a place for Orion's words. The graph puts them in when it asks, and asks without them when it cannot.
        place = build_prompt(got.events, **ask_with, self_lines=(SELF_PLACE,)).prompt if me else None
        # Over MISSES_SHOWN_MAX a miss waits for the next run. A claim nobody was asked about now does not leave now.
        unasked = {m.claim_id for m in misses} - {m.claim_id for m in shown.misses.values()}
        spared = {c.claim_text for c in previous if c.claim_id in unasked}
        return {
            "as_of": as_of.isoformat(), "since": since.isoformat(),
            "parent_version_id": parent["version_id"] if parent else None,
            "parent_model_id": parent["model_id"] if parent else None, "prime_state_ref": prime_ref,
            "previous": [c.model_dump(mode="json") for c in previous],
            "concerns": {c.concern_id: c.text for c in concerns},
            "events_shown": len(got.events),
            # A claim that ran out of time, or a guess that went wrong, is a question of its own: no new event is needed to ask it.
            # An older row that only a link brought in is not new either: while a pursuit is live it would ask in every run.
            "ask": bool(shown.due or shown.misses or any(linked is None or not linked.get(str(e.event_id)) or str(e.event_id) in in_window for e in got.events)),
            # Shown before with its time already up, so this is the second and last time.
            "time_up": sorted(c.claim_id for c in due if asked_at is not None and asked_at >= c.expect_by),
            "lost_texts": [t for t in lost if t not in spared], "wake_line": line,
            "shown": {"prompt": shown.prompt, "events": dict(shown.events), "concerns": dict(shown.concerns),
                      "previous": {h: c.claim_id for h, c in shown.previous.items()}, "due": sorted(shown.due),
                      "misses": {h: m.plain() for h, m in shown.misses.items()},
                      # A claim that left asks for no model call of its own: it is asked about when a run asks something anyway.
                      **({"left": {h: m.plain() for h, m in shown.left.items()}, "asks_back": True} if asks_back else {})},
            "label_lost_by_kind": got.label_lost_by_kind,
            "self": {"shown": me.refs() if me else None, "why_not": no_self, "prompt": place},
            "counts": {"claims_before": len(previous), "seen_by_kind": got.seen_by_kind, "read_by_kind": got.read_by_kind,
                       "unreadable_by_kind": got.unreadable_by_kind, "too_old_by_kind": got.too_old_by_kind,
                       "gathered_by_kind": got.gathered_by_kind},
            # The words this run was shown, for its own check of the reply: a spell may cross its line while it waits.
            **({"told": told} if told else {}),
            **({"about_seats": about_seats} if about_seats else {}),
            **({"feeling": {"arm": felt["arm"], "event_ids": list(felt["words"]),
                            "seated": [e.event_id for e in got.events if e.event_id in pinned], "displaced": displaced}} if felt is not None else {}),
            **({"feeling_transitions": {**transitions, "seated": sum(e.source_kind == FEELING_TRANSITION_KIND for e in got.events)}}
               if transitions is not None else {}),
        }

    return await asyncio.to_thread(build)  # up to 1,000 rows of each kind: never on the event loop


def _row(record: UnderstandingRecord, columns: Sequence[str]) -> dict[str, Any]:
    from psycopg.types.json import Jsonb

    plain, stored = record.model_dump(mode="json"), record.model_dump()
    return {c: stored[c] if c == "created_at" else Jsonb(plain[c]) if isinstance(plain[c], (dict, list))
            else plain[c] for c in columns}


async def stored_outcome(conn: Any, run_id: str) -> Optional[dict[str, Any]]:
    """What this run already stored, or None."""
    version_id, miss_id = version_id_for(run_id), miss_id_for(run_id)
    if await _all(conn, "SELECT version_id FROM understanding_version WHERE version_id = %(id)s", {"id": version_id}):
        n = await _all(conn, "SELECT count(*) AS n FROM understanding_claim WHERE version_id = %(id)s", {"id": version_id})
        return {"outcome": "version", "version_id": version_id, "claims": int(n[0]["n"])}
    miss = await _all(conn, "SELECT outcome, detail FROM understanding_miss WHERE miss_id = %(id)s", {"id": miss_id})
    return {"outcome": miss[0]["outcome"], "miss_id": miss_id, "detail": miss[0]["detail"]} if miss else None


async def persist(pool: Any, run_id: str, record: UnderstandingRecord, answers: Sequence[UnderstandingMissAnswerV1] = ()) -> dict[str, Any]:
    """The run's one version (with its claims) or one miss, with its answers to the guesses that went wrong, in one transaction. A second call stores nothing and returns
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
            await insert_answers(conn, answers)
            return await stored_outcome(conn, run_id) or {}


async def record_skip(pool: Any, miss: UnderstandingMissV1) -> bool:
    """A trigger that got no run (capped, or Prime off). True: it was not on record yet."""
    async with pool.connection() as conn:
        return bool(await (await conn.execute(INSERT_MISS_SQL, _row(miss, MISS_COLUMNS))).fetchone())
