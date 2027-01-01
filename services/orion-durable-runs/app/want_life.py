"""What touches the wants Orion holds, and the offers to Prime (design docs/superpowers/specs/2026-12-24-life-of-a-want-design.md).

One loop beside the link writers (app/experience_graph.py). Each pass, for each held want:

1. finds the new records at its anchors by exact id and stores each as one ``orion_want_touch`` row (``find_touches``);
2. when something new touched it or its plan came due (rules: orion/wants/offers.py), bids for one offer in the market, as
   app/attention_win_offers.py does. A funded offer becomes one ``orion_want_offer`` row, and only then does Prime's list show it
   (app/event_wants_menu.py). A deferred one is bid again on the next pass, so a row always means "offered".

Between Orion's own plans and what touched a want, a need that rose may bring one held want Orion named for it, or come as an open need
(``_needs_turn``; rules: orion/wants/needs.py; ORION_NEED_REACH_ENABLED, off by default). A funded one is one ``orion_need_reach`` row. The same step
notes when a need went quiet. Its offers share the day's room with all the others. A rise that a rule refused is one ``orion_need_refusal`` row
for each reason, written after the offer and apart from it: a record that can not be written costs no offer.

The people Orion opened come through here too (app/someone_life.py, ORION_SOMEONE_ENABLED): an answer from somebody who matters, the day to
look again, a camera name Juniper corrected, and one line after an exchange. They share the day's room. A want can be about somebody and wait for them.

A link Orion drew by hand (a mark that names a want and a record) becomes a touch first, held or not (``store_links``).

**One timer.** While a turn holds an open pursuit for a want (app/pursuit_store.py), the want makes no offer, not for its plan and not for a need
that rose: Orion is on it now. Touches are still kept, and what came due meanwhile is offered after the turn. A pursuit that waits quiets its
want too, because its own choice starts the next turn (app/pursuit_turns.py). With ORION_PURSUIT_ENABLED=false, or when that loop has not passed for 5 minutes, nothing starts, so then it does not.

Code never holds, changes or drops a want. ORION_WANT_OFFERS_ENABLED=false stops step 2 at once, plans too; touches are still kept,
and a plan that came due meanwhile fires when it is on again. Until the migration and its grants are in place the loop says so once and waits.

Logs and /health carry counts and error types only: a want's words can name people.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from psycopg.errors import InsufficientPrivilege, UndefinedColumn, UndefinedTable

from orion.physiology.appetite import no_slot_cost
from orion.physiology.event_wants import event_want
from orion.schemas.grammar import ActCostV2
from orion.schemas.orion_pursuit import LIVE_STATES
from orion.schemas.orion_someone import person_of_ref
from orion.schemas.orion_want import UNKNOWN_PERSON_REF, WAIT_JUNIPER_CHAT
from orion.schemas.physiology_want import WantV1
from orion.schemas.said import speaker_is_juniper_sql
from orion.someone.someone import EXCHANGE_GAP
from orion.temporal_self.now import HELD_FROM_READERS, SHADOW_NOW_EXCLUDED_KINDS, now_label
from orion.wants import needs as wn
from orion.wants import offers as wo
from orion.wants.refusals import NOT_FUNDED, REASONS, REFUSALS_SHOWN, WANT_IN_A_TURN, Refusal, refusal_text
from orion.wants.shown import offer_rows, shown_by_id, shown_sql
from orion.wants.story import NOTHING_CAN_TOUCH, HeldWant, as_time, began_as, fold_story, held_wants, serves_in_force, story_text

from app.someone_life import SomeoneLife, room_left

logger = logging.getLogger("orion-durable-runs.want_life")

INTERVAL_SEC = 300.0  # a plan for Juniper's next chat turn should reach Prime while she may still be there
LOOKBACK = timedelta(days=4)  # by arrival, the link writers' own: what the last pass missed is found again
VISIT_CHAIN = timedelta(days=1)  # how far before the hold a visit is followed, to see that it began before it
# A camera visit counts only when somebody unknown stayed: the head count that needs an unknown person held for this many windows in a
# row. The visit row alone can not say so: its count needs two windows, which may be hours apart. Live 2026-12-24: of 9 closed visits
# with somebody unknown, all by head count alone, 5 pass and 4 do not.
STEADY_WINDOWS = 3
WINDOW_GAP_SEC = 60
FORECAST_REF = "faculty:forecast."
FORECAST_NATS = 2.0  # a forecast this wrong counts without a crossing. None ever was: the most is 0.65 (2026-11-15 to 2026-12-31). Juniper keeps the rule
FORECAST_SPELL = timedelta(hours=24)
BID_TIMEOUT_SEC = 10.0
STATEMENT_TIMEOUT_MS = 20_000
STORY_CHARS = 6000
# What Prime is not shown must not reach Prime as a touch either (orion/temporal_self/now.py).
NOT_FOR_PRIME = sorted(SHADOW_NOW_EXCLUDED_KINDS | HELD_FROM_READERS.get("prime", frozenset()))

READY_SQL = """
SELECT (SELECT coalesce(bool_and(coalesce(has_table_privilege(to_regclass(t)::oid, p), false)), false) FROM (VALUES
     ('orion_want_touch', 'SELECT'), ('orion_want_touch', 'INSERT'), ('orion_want_offer', 'SELECT'), ('orion_want_offer', 'INSERT'),
     ('orion_want_touch_mark', 'SELECT')) v(t, p))
   AND (SELECT count(*) = 4 FROM pg_attribute WHERE NOT attisdropped AND (
     (attrelid = to_regclass('orion_want_event') AND attname IN ('about', 'expect'))
     OR (attrelid = to_regclass('orion_want_touch_mark') AND attname IN ('want_id', 'record_ref')))) AS y
"""
# Every event of every want that was ever held: held_wants decides which still are.
HELD_EVENTS_SQL = """
SELECT * FROM orion_want_event e WHERE e.at <= %(at)s
  AND e.want_id IN (SELECT x.want_id FROM orion_want_event x WHERE x.action = 'held' AND x.at <= %(at)s)
"""
# One row per conversation (or dream) that began after the hold and has a memory of an anchor. When it was lived, not when it was
# written down: a memory is stored hours later. The conversation the want was said in, or held in, is never one.
CONVERSATIONS_SQL = """
WITH hit AS (
  SELECT m.episode_id, bool_or(m.channel = 'chat') AS chat, min(m.channel) AS channel,
    (array_agg(coalesce(k.ref, r.referent_key) ORDER BY m.occurred_at, m.memory_id))[1] AS anchor_ref,
    (array_agg(m.statement ORDER BY m.occurred_at, m.memory_id))[1] AS statement
  FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
  LEFT JOIN LATERAL (SELECT 'referent:' || r.node_id AS ref WHERE 'referent:' || r.node_id = ANY(%(anchors)s::text[])) k ON true
  WHERE r.node_id IS NOT NULL AND (r.referent_key = ANY(%(anchors)s::text[]) OR k.ref IS NOT NULL)
    AND m.invalid_at IS NULL AND m.episode_id IS NOT NULL AND m.created_at > %(held_at)s
  GROUP BY m.episode_id),
lived AS (
  SELECT m.episode_id, least(min(coalesce(m.occurred_at, m.created_at)), min(c.created_at AT TIME ZONE 'UTC')) AS began,
    coalesce(bool_or(c.correlation_id = ANY(%(said_in)s::text[]) OR c.reply_turn_id = ANY(%(said_in)s::text[])), false) AS own
  FROM episode_memory m
  LEFT JOIN episode_memory_evidence v ON v.memory_id = m.memory_id AND v.source_kind IN ('chat_prompt', 'chat_response', 'chat_carried')
  LEFT JOIN chat_history_log c ON c.id = CASE WHEN v.source_kind = 'chat_carried' THEN split_part(v.source_id, '#', 1) ELSE v.source_id END
  WHERE m.episode_id IN (SELECT episode_id FROM hit) GROUP BY m.episode_id)
SELECT hit.*, lived.began FROM hit JOIN lived USING (episode_id) WHERE lived.began > %(held_at)s AND NOT lived.own
"""
DIARY_SQL = """
SELECT e.event_id, e.occurred_at, e.source_kind, e.subject_ref, e.label, e.verdict, e.payload_json, b.occurred_at AS base_at
FROM temporal_self_event e LEFT JOIN temporal_self_event b ON b.event_id = split_part(e.event_id, ':at:', 1)
WHERE e.ingested_at > %(since)s AND e.subject_ref = ANY(%(anchors)s::text[]) AND NOT (e.source_kind = ANY(%(hidden)s::text[]))
"""
# A forecast that was wrong touches a want that holds faculty:forecast.<series>, exactly that series. The row names its series only in its
# payload. A hot spell scores a crossing every few minutes, so only the first of a spell counts: none like it in the FORECAST_SPELL before.
# Live 2026-12-31: 1642 crossings since 2026-10-20 are 4 spells; rows that say "not crossed" (about 560 a day) are none.
FORECASTS_SQL = """
WITH wrong AS (
  SELECT event_id, occurred_at, source_kind, label, verdict, payload_json, payload_json->>'series_id' AS series,
    lag(occurred_at) OVER (PARTITION BY payload_json->>'series_id' ORDER BY occurred_at, event_id) AS before
  FROM temporal_self_event WHERE source_kind = 'prediction_surprise' AND occurred_at > %(since)s::timestamptz - %(spell)s::interval
    AND payload_json->>'series_id' = ANY(%(series)s::text[]) AND (verdict = 'crossed' OR surprise_nats >= %(nats)s))
SELECT * FROM wrong w WHERE w.occurred_at > %(since)s AND (before IS NULL OR before < occurred_at - %(spell)s::interval)
  AND NOT EXISTS (SELECT 1 FROM orion_want_touch t WHERE t.want_id = %(want_id)s AND t.anchor_ref = %(ref)s || w.series  -- a first row stored late
    AND t.record_ref LIKE 'prediction_surprise:%%' AND t.touched_at > w.occurred_at - %(spell)s::interval AND t.touched_at < w.occurred_at + %(spell)s::interval)
"""
VISITS_SQL = """
SELECT event_id, occurred_at, source_kind, label, verdict, payload_json FROM temporal_self_event
WHERE source_kind = 'office_session' AND occurred_at > %(since)s
  AND CASE WHEN payload_json->>'unknown_people' ~ '^[0-9]{1,6}$' THEN (payload_json->>'unknown_people')::int > 0 ELSE false END
"""
# Closed visits only, so an answer is final. heads: the fewest people in view that need somebody unknown among them.
STEADY_SQL = """
WITH s AS (
  SELECT session_id, stream_id, started_at, ended_at,  -- with no readable peak nobody can say how many heads are one too many: no touch
    greatest(1, CASE WHEN who->>'peak_people' ~ '^[0-9]{1,6}$' THEN (who->>'peak_people')::int END - unknown_people + 1) AS heads
  FROM vision_office_session WHERE session_id = ANY(%(ids)s::text[]) AND status = 'closed' AND who->>'peak_people' ~ '^[0-9]{1,6}$'),
w AS (
  SELECT s.session_id, i.observed_at, i.window_id,
    CASE WHEN i.counts->>'person' ~ '^[0-9]{1,6}$' THEN (i.counts->>'person')::int ELSE 0 END >= s.heads AS there,
    i.observed_at - lag(i.observed_at) OVER o > make_interval(secs => %(gap)s) AS gap
  FROM s JOIN vision_scene_inventory i ON i.stream_id = s.stream_id AND i.observed_at BETWEEN s.started_at AND s.ended_at
  WINDOW o AS (PARTITION BY s.session_id ORDER BY i.observed_at, i.window_id)),
r AS (SELECT *, count(*) FILTER (WHERE NOT there OR gap) OVER (PARTITION BY session_id ORDER BY observed_at, window_id) AS run FROM w)
SELECT session_id, max(n) >= %(windows)s AS steady
FROM (SELECT session_id, count(*) FILTER (WHERE there) AS n FROM r GROUP BY session_id, run) x GROUP BY session_id
"""
CITES_SQL = """
SELECT DISTINCT ON (e.from_ref) e.from_ref, e.to_ref, e.observed_at, t.source_kind, t.label, t.verdict, t.payload_json
FROM experience_edge e LEFT JOIN temporal_self_event t ON t.event_id = e.from_ref
WHERE e.kind = 'cites' AND e.to_ref = ANY(%(nodes)s::text[]) AND e.observed_at > %(held_at)s
  AND NOT (e.from_ref LIKE 'orion_want:%%') AND NOT (coalesce(t.source_kind, '') = ANY(%(hidden)s::text[]))
ORDER BY e.from_ref, e.observed_at
"""
ACTS_SQL = """
SELECT act_id, actor, verb, object_ref, outcome_value, outcome_note, opened_at, closed_at FROM grammar_acts WHERE goal_ref = %(goal)s
"""
LINKS_SQL = """
SELECT DISTINCT ON (m.touch_id) m.touch_id, m.want_id, m.record_ref, m.at, t.source_kind, t.label, t.verdict, t.payload_json,
  e.statement, a.actor, a.verb, coalesce(t.occurred_at, e.lived, a.closed_at, a.opened_at, m.at) AS touched_at
FROM orion_want_touch_mark m
LEFT JOIN temporal_self_event t ON t.event_id = m.record_ref
LEFT JOIN LATERAL (SELECT statement, coalesce(occurred_at, created_at) AS lived FROM episode_memory
  WHERE m.record_ref LIKE 'episode:%%' AND episode_id = substr(m.record_ref, 9) AND invalid_at IS NULL
  ORDER BY 2, memory_id LIMIT 1) e ON true
LEFT JOIN LATERAL (SELECT actor, verb, opened_at, closed_at FROM grammar_acts
  WHERE m.record_ref LIKE 'act:%%' AND act_id = substr(m.record_ref, 5) LIMIT 1) a ON true
WHERE m.want_id IS NOT NULL AND m.record_ref IS NOT NULL AND EXISTS (SELECT 1 FROM orion_want_event w WHERE w.want_id = m.want_id)
  AND NOT EXISTS (SELECT 1 FROM orion_want_touch x WHERE x.want_id = m.want_id AND x.record_ref = m.record_ref)
ORDER BY m.touch_id, m.stored_at
"""
# How often a match was right, by kind, from Orion's newest mark on each touch. Kinds are never added up: the camera is the weak one.
MARKED_SQL = """
SELECT t.kind, count(*) AS marked, count(*) FILTER (WHERE m.about_this) AS about FROM orion_want_touch t
JOIN (SELECT DISTINCT ON (touch_id) touch_id, about_this FROM orion_want_touch_mark ORDER BY touch_id, stored_at DESC, at DESC, mark_id DESC) m
  USING (touch_id) WHERE t.kind <> 'link' GROUP BY t.kind
"""
TOUCHES_SQL = "SELECT * FROM orion_want_touch WHERE want_id = ANY(%(ids)s::text[])"
MARKS_SQL = "SELECT m.* FROM orion_want_touch_mark m JOIN orion_want_touch t USING (touch_id) WHERE t.want_id = ANY(%(ids)s::text[])"
OFFERS_SQL = "SELECT * FROM orion_want_offer WHERE want_id = ANY(%(ids)s::text[])"
PURSUIT_TABLE_SQL = "SELECT to_regclass('orion_pursuit') IS NOT NULL AS y"
HELD_PURSUIT_SQL = "SELECT want_id FROM orion_pursuit WHERE want_id IS NOT NULL AND state = ANY(%(live)s::text[]) AND (active_turn_id IS NOT NULL OR %(start)s)"
ALL_OFFERS_SQL = "SELECT * FROM orion_want_offer WHERE want_id = ANY(%(ids)s::text[]) OR offered_at > %(since)s"
TODAY_SQL = "SELECT count(*) AS n FROM orion_want_offer WHERE offered_at > %(since)s"
IN_LEDGER_SQL = "SELECT want_id FROM want_ledger WHERE want_id = ANY(%(ids)s::text[]) AND outcome = 'funded'"
INSERT_TOUCH_SQL = """
INSERT INTO orion_want_touch (touch_id, want_id, record_ref, anchor_ref, kind, label, touched_at)
VALUES (%(touch_id)s, %(want_id)s, %(record_ref)s, %(anchor_ref)s, %(kind)s, %(label)s, %(touched_at)s) ON CONFLICT DO NOTHING
"""
INSERT_OFFER_SQL = """
INSERT INTO orion_want_offer (offer_id, want_id, reason, touch_ids, label, offered_at)
VALUES (%(offer_id)s, %(want_id)s, %(reason)s, %(touch_ids)s, %(label)s, %(offered_at)s) ON CONFLICT DO NOTHING
"""
# Juniper's own turns (as temporal_self_store.HUNGER_JUNIPER_SQL reads them). A turn's row is stored after the turn, so the turn the
# plan was made in is stored after the plan: it is left out by its id. A retried turn runs under an id of its own (``reply_turn_id``).
JUNIPER_CHAT_SQL = f"""
SELECT min(created_at) AT TIME ZONE 'UTC' AS at FROM chat_history_log
WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> '' AND {speaker_is_juniper_sql()}
  AND created_at > (%(plan_at)s::timestamptz AT TIME ZONE 'UTC')
  AND correlation_id IS DISTINCT FROM %(own_turn)s AND reply_turn_id IS DISTINCT FROM %(own_turn)s
"""

NEED_READY_SQL = """
SELECT to_regclass('orion_need_reach') IS NOT NULL AS there, coalesce(has_table_privilege(to_regclass('orion_need_reach')::oid, 'SELECT')
    AND has_table_privilege(to_regclass('orion_need_reach')::oid, 'INSERT')
    AND has_column_privilege(to_regclass('orion_need_reach')::oid, 'quiet_at', 'UPDATE'), false)
  AND (SELECT count(*) = 2 FROM pg_attribute WHERE NOT attisdropped AND attrelid = to_regclass('orion_want_event')
    AND attname IN ('serves', 'from_need')) AS y
"""
REACHES_SQL = "SELECT * FROM orion_need_reach"  # at most two rows a day, and a need's whole past says whether this rise is new
INSERT_REACH_SQL = """
INSERT INTO orion_need_reach (reach_id, need, need_ref, line, want_id, reached_at)
VALUES (%(reach_id)s, %(need)s, %(need_ref)s, %(line)s, %(want_id)s, %(reached_at)s) ON CONFLICT DO NOTHING
"""
QUIET_SQL = "UPDATE orion_need_reach SET quiet_at = %(at)s WHERE reach_id = ANY(%(ids)s::text[]) AND quiet_at IS NULL"

REFUSAL_READY_SQL = """
SELECT coalesce(has_table_privilege(to_regclass('orion_need_refusal')::oid, 'SELECT')
    AND has_table_privilege(to_regclass('orion_need_refusal')::oid, 'INSERT')
    AND has_column_privilege(to_regclass('orion_need_refusal')::oid, 'last_at', 'UPDATE')
    AND has_column_privilege(to_regclass('orion_need_refusal')::oid, 'passes', 'UPDATE'), false) AS y
"""
KEEP_REFUSAL_SQL = """
INSERT INTO orion_need_refusal (need, need_ref, reason, first_at, last_at) VALUES (%(need)s, %(need_ref)s, %(reason)s, %(at)s, %(at)s)
ON CONFLICT (need, need_ref, reason) DO UPDATE SET last_at = EXCLUDED.last_at, passes = orion_need_refusal.passes + 1
"""
REFUSAL_TIMEOUT_MS = 3_000  # a record must not hold up the offers of the wants that come after it


async def _rows(conn: Any, sql: str, **params: Any) -> list[dict]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


def _event_label(r: dict, fallback: str) -> str:
    return now_label(r["source_kind"], r["label"], r["verdict"], r["payload_json"] or {}) if r["source_kind"] else fallback


async def _steady(conn: Any, visits: list[dict], judged: dict[str, bool]) -> list[dict]:
    """The visits where somebody unknown really stayed (STEADY_SQL). A visit whose windows are not there to read is not one."""
    ask = [i for i in (r["event_id"].split(":", 1)[1] for r in visits) if i not in judged]
    if ask:
        for r in await _rows(conn, STEADY_SQL, ids=ask, gap=WINDOW_GAP_SEC, windows=STEADY_WINDOWS):
            judged[r["session_id"]] = bool(r["steady"])
    return [r for r in visits if judged.get(r["event_id"].split(":", 1)[1])]


async def store_links(conn: Any, refused: set[str]) -> int:
    """A touch for each link Orion drew. One whose touch id is not the id of that want and record is never stored: its mark would
    not be found by the touch. ``refused`` collects those ids."""
    stored = 0
    for r in await _rows(conn, LINKS_SQL):
        if r["touch_id"] != wo.touch_id_for(r["want_id"], r["record_ref"]):
            refused.add(r["touch_id"])
            continue
        # A kind Prime is not shown: the link is kept, its words are not, for an offer can show them.
        label = r["record_ref"] if r["source_kind"] in NOT_FOR_PRIME else _event_label(r, r["statement"] or " ".join(x for x in (r["actor"], r["verb"]) if x) or r["record_ref"])
        t = wo.Touch(r["want_id"], r["record_ref"], wo.goal_ref(r["want_id"]), "link", " ".join(label.split())[:300], r["touched_at"])
        stored += (await conn.execute(INSERT_TOUCH_SQL, t.row())).rowcount
    return stored


async def find_touches(conn: Any, want: HeldWant, events: list[dict], known: set[str], now: datetime,
                       judged: Optional[dict[str, bool]] = None) -> list[wo.Touch]:
    """Every record at one held want's anchors, by exact id, since it was held. ``events``: the want's own. ``known``: the record
    refs already stored as its touches. ``judged``: camera visits already looked at, and whether somebody unknown stayed."""
    anchors, out = list(want.about), {}

    def add(ref: str, anchor: str, kind: str, label: str, at: datetime) -> None:
        out.setdefault(ref, wo.Touch(want.want_id, ref, anchor, kind, " ".join(label.split())[:300], at))

    said_in = [str(e["turn_corr"]) for e in events if e["action"] in ("spoke", "held") and e["turn_corr"]]
    if anchors:
        for r in await _rows(conn, CONVERSATIONS_SQL, anchors=anchors, held_at=want.held_at, said_in=said_in):
            kind = "conversation" if r["chat"] else str(r["channel"] or "conversation")
            add(f"episode:{r['episode_id']}", r["anchor_ref"], kind, f"a {kind}: {r['statement']}", r["began"])
        diary = await _rows(conn, DIARY_SQL, anchors=anchors, since=now - LOOKBACK, hidden=NOT_FOR_PRIME)
        for r in wo.fresh_facts(diary, want.held_at):
            add(wo.same_fact(r["event_id"]), r["subject_ref"], "diary", _event_label(r, ""), r["occurred_at"])
        if series := [a.removeprefix(FORECAST_REF) for a in anchors if a.startswith(FORECAST_REF)]:
            for r in await _rows(conn, FORECASTS_SQL, series=series, since=max(want.held_at, now - LOOKBACK), nats=FORECAST_NATS, spell=FORECAST_SPELL,
                                 want_id=want.want_id, ref=FORECAST_REF):
                add(r["event_id"], FORECAST_REF + r["series"], "diary", _event_label(r, ""), r["occurred_at"])
    if UNKNOWN_PERSON_REF in anchors:
        seen = await _steady(conn, await _rows(conn, VISITS_SQL, since=want.held_at - VISIT_CHAIN), {} if judged is None else judged)
        for r in wo.fresh_visits(seen, want.held_at, known):
            add(r["event_id"], UNKNOWN_PERSON_REF, "camera", _event_label(r, ""), r["occurred_at"])
    nodes = [f"orion_want:{e['event_id']}" for e in events]
    for r in await _rows(conn, CITES_SQL, nodes=nodes, held_at=want.held_at, hidden=NOT_FOR_PRIME):
        add(r["from_ref"], r["to_ref"], "cite", "cited by " + _event_label(r, r["from_ref"]), r["observed_at"])
    for r in await _rows(conn, ACTS_SQL, goal=wo.goal_ref(want.want_id)):
        if r["closed_at"] is not None and r["closed_at"] > want.held_at:
            how = r["outcome_note"] or (f"outcome {r['outcome_value']}" if r["outcome_value"] is not None else "closed with no result")
            add(f"act:{r['act_id']}", wo.goal_ref(want.want_id), "act", f"an act for it came back: {r['actor']} {r['verb']}, {how}",
                r["closed_at"])
    return [t for ref, t in out.items() if ref not in known]


class WantLifeLoop:
    """``market_getter`` returns the process's Market or None: with none, touches are kept and nothing is offered. ``need_inputs``: the body of
    GET /temporal-self/hunger, and ``learning`` that of GET /learning-progress; without the first no need reaches for a want."""

    def __init__(self, pool: Any, market_getter: Callable[[], Any], *, offers_enabled: bool = True, interval_sec: float = INTERVAL_SEC,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 need_inputs: Optional[Callable[[], Awaitable[Any]]] = None,
                 learning: Optional[Callable[[], Awaitable[Any]]] = None,
                 pursuits_start: Callable[[], bool] = lambda: False, someone: Optional[SomeoneLife] = None) -> None:
        self.pool, self.market_getter, self.now = pool, market_getter, now
        self.offers_enabled, self.interval_sec = bool(offers_enabled), interval_sec
        self.pursuits_start = pursuits_start
        self.someone, self.seen = someone, None  # the people Orion opened (app/someone_life.py), and what this pass read of them
        self.need_inputs, self.learning = need_inputs, learning
        self.needs_state = "starting" if need_inputs is not None else "off"
        self.need_totals = {"reached_with_a_want": 0, "reached_open": 0, "went_quiet": 0, "bids_not_funded": 0, "bid_again": 0}
        self.refused = dict.fromkeys(REASONS, 0)  # passes, not rises: one long silence adds one in each pass
        self.refusals_state = self.needs_state
        self.state = "starting"
        self.last: dict[str, Any] = {}
        self.totals = {"passes": 0, "touches": 0, "offers": 0, "bids_not_funded": 0, "held_by_day_cap": 0, "bid_again": 0,
                       "quiet_for_pursuit": 0}
        self.errors: dict[str, int] = {}
        self.judged: dict[str, bool] = {}  # camera visit -> somebody unknown stayed; a closed visit never changes
        self.refused_links: set[str] = set()
        self.marked: dict[str, dict[str, int]] = {}

    def health(self) -> dict[str, Any]:
        return {"state": self.state, "offers_enabled": self.offers_enabled, "interval_sec": self.interval_sec, "last": dict(self.last),
                "since_boot": dict(self.totals), "errors": dict(self.errors), "marked_by_kind": dict(self.marked),
                "camera_visits": {"stayed": sum(self.judged.values()), "too_brief": len(self.judged) - sum(self.judged.values())},
                "links_refused": len(self.refused_links), "someone": self.someone.health() if self.someone is not None else {"state": "off"}, "needs": {
                    "state": self.needs_state, "refusal_records": self.refusals_state,
                    "since_boot": {**self.need_totals, "refused_passes": dict(self.refused)}}}

    def _error(self, where: str, exc: BaseException) -> None:
        # Type only: a database error's text can hold a row's words.
        key = f"{where}:{type(exc).__name__}"
        self.errors[key] = self.errors.get(key, 0) + 1
        logger.warning("want_life_error where=%s type=%s", where, type(exc).__name__)

    def _needs_on(self) -> bool:
        return self.offers_enabled and self.need_inputs is not None

    async def _read_needs(self) -> tuple[Any, Any]:
        """(hunger inputs, learning progress), each None when it could not be read. Read before the pass takes its own connection."""
        async def one(where: str, read: Optional[Callable[[], Awaitable[Any]]]) -> Any:
            try:
                return await read() if read is not None else None
            except Exception as exc:  # noqa: BLE001 -- one unread source gives no need, and never a quiet one
                self._error(where, exc)
                return None
        return await one("need_inputs", self.need_inputs), await one("learning", self.learning)

    async def tick(self) -> None:
        read = await self._read_needs() if self._needs_on() else None
        now = self.now()
        try:
            async with self.pool.connection() as conn:
                ready = bool((await _rows(conn, READY_SQL))[0]["y"])
                if not ready:
                    if self.state != "waiting_for_tables":
                        logger.warning("want_life_waiting reason=manual_migration_orion_want_life_v1.sql or its grants are not in place")
                    self.state = "waiting_for_tables"
                    return
                links = 0
                try:
                    async with conn.transaction():
                        await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                        links = await store_links(conn, self.refused_links)
                        self.marked = {r["kind"]: {"marked": r["marked"], "about": r["about"]} for r in await _rows(conn, MARKED_SQL)}
                except Exception as exc:  # noqa: BLE001 -- a link waits for the next pass
                    self._error("link", exc)
                events = await _rows(conn, HELD_EVENTS_SQL, at=now)
                held = held_wants(events)
                last = {"at": now.isoformat(), "held": len(held), "nothing_can_touch": sum(not w.touchable for w in held),
                        "touches": links, "offers": 0, "not_funded": 0}
                reaches, known = await self._known_reaches(conn) if read is not None else (None, True)
                self.seen = await self.someone.load(conn) if self.someone is not None else None
                # Orion's own plans first, while the day has room; then the needs; then the people Orion opened; then what touched a want; and
                # last the line after an exchange.
                for want in (w for w in held if w.wait_for):
                    await self._want_turn(conn, want, events, reaches, now, last, known=known)
                if reaches is not None:
                    reaches = await self._needs_turn(conn, *read, reaches, events, now, last)
                if self.seen is not None and self.offers_enabled:
                    last["offers"] += await self.someone.turn(conn, self.seen, now, await self._room(conn, reaches, known, now), lambda b: self._bid(b, now),
                                                              lambda bids: self._bid_lost(conn, bids, now))
                for want in (w for w in held if not w.wait_for):
                    await self._want_turn(conn, want, events, reaches, now, last, known=known)
                if self.seen is not None and self.offers_enabled:
                    last["offers"] += await self.someone.after(conn, self.seen, now, await self._room(conn, reaches, known, now), lambda b: self._bid(b, now))
        except Exception as exc:  # noqa: BLE001 -- a failed pass is counted, the service stays up
            self.state = "failing"
            self._error("pass", exc)
            return
        self.state, self.last = "running", last
        self.totals["passes"] += 1
        self.totals["touches"] += last["touches"]
        self.totals["offers"] += last["offers"]
        self.totals["bids_not_funded"] += last["not_funded"]
        if last["touches"] or last["offers"] or last["not_funded"]:
            logger.info("want_life_pass %s", last)

    async def _room(self, conn: Any, reaches: Optional[Sequence[Mapping[str, Any]]], known: bool, now: datetime) -> int:
        """How many offers the day still has, over wants, needs and people together."""
        needs = sum(r["reached_at"] > now - wo.OFFER_LIFE for r in reaches or ()) if known else wn.NEED_OFFERS_A_DAY
        people = len(self.seen.today(now)) if self.seen is not None else 0
        return room_left((await _rows(conn, TODAY_SQL, since=now - wo.OFFER_LIFE))[0]["n"] + needs + people)

    async def _want_turn(self, conn: Any, want: HeldWant, events: list[dict], reaches: Optional[list[dict]], now: datetime,
                         last: dict[str, Any], *, known: bool) -> None:
        """``known``: whether what the needs offered could be read. If not, a want that a need may have brought today waits, or it could come
        twice in a day. A plan for a moment Orion chose never waits for that."""
        mine = [e for e in events if e["want_id"] == want.want_id]
        may_offer = self.offers_enabled and (known or wo.has_a_moment(want) or not any(e.get("serves", True) for e in mine))
        try:
            last["touches"] += await self._touch(conn, want, mine, now)
        except Exception as exc:  # noqa: BLE001 -- one want's read never stops the others
            self._error("touch", exc)
        try:
            made = await self._offer(conn, want.want_id, mine, now, reaches or (), known=known) if may_offer else None
            if made is not None:
                last["offers" if made else "not_funded"] += 1
        except Exception as exc:  # noqa: BLE001 -- nothing stored: tried again on the next pass
            self._error("offer", exc)

    async def _known_reaches(self, conn: Any) -> tuple[Optional[list[dict]], bool]:
        """(the rows of ``orion_need_reach``, or None when no need can reach in this pass; whether it is known what the needs offered). With
        no table no need ever offered anything. A table that is there and can not be read costs the wants named for a need their turn, and the
        others the two places a day that needs may have used (``_want_turn``, ``_offer``)."""
        there = True
        try:
            ready = (await _rows(conn, NEED_READY_SQL))[0]
            there = bool(ready["there"])
            if ready["y"]:
                return await _rows(conn, REACHES_SQL), True
            if self.needs_state != "waiting_for_tables":
                logger.warning("want_life_needs_waiting reason=manual_migration_orion_need_reach_v1.sql or its grants are not in place")
            self.needs_state = "waiting_for_tables"
        except Exception as exc:  # noqa: BLE001
            self.needs_state = "failing"
            self._error("need", exc)
        return None, not there

    async def _needs_turn(self, conn: Any, inputs: Any, learning: Any, reaches: list[dict], events: list[dict], now: datetime,
                          last: dict[str, Any]) -> list[dict]:
        """Notes which needs went quiet, makes at most one offer for a need that rose, and then records what a rule refused. The rows as they are after it."""
        refused: list[Refusal] = []
        try:
            quiet = wn.gone_quiet(reaches, inputs, learning, now)
            if quiet:
                self.need_totals["went_quiet"] += (await conn.execute(QUIET_SQL, {"at": now, "ids": quiet})).rowcount
                reaches = [{**r, "quiet_at": now} if r["reach_id"] in quiet else r for r in reaches]
            in_a_turn = await self._in_a_turn(conn)
            self.need_totals["bid_again"] += await self._bid_lost(conn, [
                self._bid_reach(wn.reach_of(r), r["reached_at"]) for r in reaches
                if r["quiet_at"] is None and now < r["reached_at"] + wo.OFFER_LIFE and r["want_id"] not in in_a_turn], now)
            offers = await _rows(conn, ALL_OFFERS_SQL, ids=sorted({e["want_id"] for e in events}), since=now - wo.OFFER_LIFE)
            offers += self.seen.as_want_offers(now) if self.seen is not None else []
            reach, refused = wn.judge_rises(wn.risen(inputs, learning, now), held=held_wants(events, offers), reaches=reaches, offers=offers, now=now)
            if reach is not None and reach.want_id in in_a_turn:
                self.totals["quiet_for_pursuit"] += 1
                refused.append((reach.need, reach.need_ref, WANT_IN_A_TURN))
                reach = None  # the need waits for the turn to end
            if reach is not None and await self._bid(self._bid_reach(reach, now), now):
                await conn.execute(INSERT_REACH_SQL, reach.row(now))
                reaches = [*reaches, {**reach.row(now), "quiet_at": None}]
                self.need_totals["reached_with_a_want" if reach.want_id else "reached_open"] += 1
                last["offers"] += 1
            elif reach is not None:
                self.need_totals["bids_not_funded"] += 1
                last["not_funded"] += 1
                refused.append((reach.need, reach.need_ref, NOT_FUNDED))
            self.needs_state = "running"
        except Exception as exc:  # noqa: BLE001 -- nothing stored: tried again on the next pass
            self.needs_state = "failing"
            self._error("need", exc)
        await self._keep_refused(conn, refused, now)
        return reaches

    async def _keep_refused(self, conn: Any, refused: Sequence[Refusal], now: datetime) -> None:
        """After the offer, in a transaction of its own: whatever goes wrong here undoes no offer and stops none."""
        for _need, _ref, reason in refused:
            self.refused[reason] += 1
        try:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = {REFUSAL_TIMEOUT_MS}")
                if not (await _rows(conn, REFUSAL_READY_SQL))[0]["y"]:
                    if self.refusals_state != "waiting_for_tables":
                        logger.warning("want_life_refusals_waiting reason=manual_migration_orion_need_refusal_v1.sql or its grants are not in place")
                    self.refusals_state = "waiting_for_tables"
                    return
                for need, need_ref, reason in refused:
                    await conn.execute(KEEP_REFUSAL_SQL, {"need": need, "need_ref": need_ref, "reason": reason, "at": now})
            self.refusals_state = "running"
        except Exception as exc:  # noqa: BLE001 -- counted; the next pass refuses the same rise again
            self.refusals_state = "failing"
            self._error("refusal", exc)

    async def _touch(self, conn: Any, want: HeldWant, events: list[dict], now: datetime) -> int:
        async with conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            known = {t["record_ref"] for t in await _rows(conn, TOUCHES_SQL, ids=[want.want_id])}
            stored = 0
            for t in await find_touches(conn, want, events, known, now, self.judged):
                stored += (await conn.execute(INSERT_TOUCH_SQL, t.row())).rowcount
            for t in await self._words_of(conn, want, events) if self.seen is not None else ():
                if t.record_ref not in known:
                    stored += (await conn.execute(INSERT_TOUCH_SQL, t.row())).rowcount
        return stored

    async def _words_of(self, conn: Any, want: HeldWant, events: list[dict]) -> list[wo.Touch]:
        """An exchange with somebody the want is about is one touch. The turn the want was said or held in is never one."""
        own = [str(e["turn_corr"]) for e in events if e["turn_corr"]]
        return [wo.Touch(want.want_id, x.first_ref, ref, "conversation", " ".join(f"they said: {x.rows[0]['words']}".split())[:300], x.began)
                for ref in want.about if person_of_ref(ref) for x in await self.someone.said_since(conn, self.seen, ref, want.held_at, not_in=own)]

    async def _in_a_turn(self, conn: Any) -> set[str]:
        """The wants whose pursuit a turn holds now, or whose waiting pursuit starts its own next turn: neither their plan, a touch nor a need offers them."""
        if not (await _rows(conn, PURSUIT_TABLE_SQL))[0]["y"]:
            return set()
        return {r["want_id"] for r in await _rows(conn, HELD_PURSUIT_SQL, live=list(LIVE_STATES), start=bool(self.pursuits_start()))}

    async def _bid_lost(self, conn: Any, bids: Sequence[WantV1], now: datetime) -> int:
        """Funded and stored, but not in the ledger: the decision was lost on its way, so Prime's list never had it. The same want again,
        with its first window."""
        there = {r["want_id"] for r in await _rows(conn, IN_LEDGER_SQL, ids=[b.want_id for b in bids])} if bids else set()
        return sum([await self._bid(b, now) for b in bids if b.want_id not in there])

    async def _offer(self, conn: Any, want_id: str, events: list[dict], now: datetime,
                     reaches: Sequence[Mapping[str, Any]] = (), *, known: bool = True) -> Optional[bool]:
        """``reaches``: what needs brought; one of this want counts among its offers. Not ``known``: as many as they may bring count for the day. None: nothing to offer. True: the market funded it and it is stored. False: not funded, so it is bid again."""
        if want_id in await self._in_a_turn(conn):
            self.totals["quiet_for_pursuit"] += 1
            return None
        rows = {k: await _rows(conn, sql, ids=[want_id]) for k, sql in (("touches", TOUCHES_SQL), ("marks", MARKS_SQL), ("offers", OFFERS_SQL))}
        self.totals["bid_again"] += await self._bid_lost(
            conn, [self._bid_want(want_id, o["offer_id"], o["offered_at"]) for o in rows["offers"] if now < o["offered_at"] + wo.OFFER_LIFE], now)
        [want] = held_wants(events, rows["offers"])
        chat_at = someone_at = someone_ended = None
        silence_read = False  # nobody looked: then nobody can say that they said nothing
        if person_of_ref(want.wait_for) and self.seen is not None:
            own = [str(e["turn_corr"]) for e in events if e["event_id"] == want.plan_event_id]
            spoke = await self.someone.said_since(conn, self.seen, want.wait_for, want.plan_at, not_in=own)
            someone_at = next((x.began for x in spoke if now - x.ended >= EXCHANGE_GAP), None)  # when it has ended: a greeting is not all of it
            silence_read = someone_at is not None or not spoke
            someone_ended = self.someone.ended(self.seen, want.wait_for)
        if want.wait_for == WAIT_JUNIPER_CHAT:
            own_turn = next((e["turn_corr"] for e in events if e["event_id"] == want.plan_event_id), None)
            chat_at = (await _rows(conn, JUNIPER_CHAT_SQL, plan_at=want.plan_at, own_turn=own_turn))[0]["at"]
        offer = wo.due_offer(want, **{**rows, "offers": [*rows["offers"], *wn.as_offers(reaches)]}, juniper_chat_at=chat_at, now=now,
                             someone_at=someone_at, someone_ended=someone_ended, someone_read=silence_read)
        if offer is None:
            return None
        if not await self._room(conn, reaches, known, now):
            self.totals["held_by_day_cap"] += 1
            return None
        if not await self._bid(self._bid_want(want_id, offer.offer_id, now), now):
            return False
        await conn.execute(INSERT_OFFER_SQL, offer.row(now))
        return True

    @staticmethod
    def _bid_want(want_id: str, offer_id: str, offered_at: datetime) -> WantV1:
        return event_want(source="want_touch", key=offer_id, family=wo.FAMILY, producer=wo.PRODUCER, verb="infer", tier=2,
                          event_ref=wo.offer_ref(want_id, offer_id), salience=wo.SALIENCE, opened_at=offered_at,
                          latest=offered_at + wo.OFFER_LIFE, cost=ActCostV2(**no_slot_cost()))

    @staticmethod
    def _bid_reach(reach: wn.Reach, reached_at: datetime) -> WantV1:
        return event_want(source="need_reach", key=reach.reach_id, family=reach.family, producer=wn.PRODUCER, verb="infer", tier=2,
                          event_ref=reach.event_ref, salience=wo.SALIENCE, opened_at=reached_at, latest=reached_at + wo.OFFER_LIFE,
                          cost=ActCostV2(**no_slot_cost()))

    async def _bid(self, bid: WantV1, now: datetime) -> bool:
        """Whether the market funded it."""
        market = self.market_getter()
        if market is None:
            return False
        try:
            decision = await asyncio.wait_for(market.bid(bid, now), BID_TIMEOUT_SEC)
        finally:
            market.release(bid.want_id)  # an offer holds no lane
        return decision.outcome == "funded"

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                continue
            return


# --- the story ------------------------------------------------------------------------------------------------------------

STORY_READS = {
    "touches": "SELECT * FROM orion_want_touch WHERE want_id = %(id)s",
    # A link Orion drew counts before its touch row exists.
    "marks": """SELECT m.* FROM orion_want_touch_mark m WHERE m.want_id = %(id)s
      OR m.touch_id IN (SELECT touch_id FROM orion_want_touch WHERE want_id = %(id)s)
      OR m.touch_id IN (SELECT touch_id FROM orion_want_touch_mark WHERE want_id = %(id)s)""",
    "offers": "SELECT * FROM orion_want_offer WHERE want_id = %(id)s",
}
# Only with ORION_NEED_REACH_ENABLED.
NEED_STORY_READS = {
    # The needs that brought it, and the open one it was said or held in answer to.
    "reaches": """SELECT r.* FROM orion_need_reach r WHERE r.want_id = %(id)s
      OR r.reach_id IN (SELECT from_need FROM orion_want_event WHERE want_id = %(id)s)""",
    # The projects opened from it: its goals.
    "projects": "SELECT project_id, title, status, opened_at FROM orion_project WHERE from_want_id = %(id)s",
}

PURSUITS_OF_SQL = "SELECT pursuit_id, state, opened_at, ended_at FROM orion_pursuit WHERE want_id = %(id)s"
SHOWN_SQL = shown_sql("SELECT * FROM unnest(%(ids)s::text[], %(refs)s::text[], %(ats)s::timestamptz[])")
REFUSED_SQL = f"SELECT * FROM orion_need_refusal WHERE need = ANY(%(needs)s::text[]) ORDER BY (reason = 'already_offered'), last_at DESC LIMIT {REFUSALS_SHOWN}"
_CLOSED = (UndefinedTable, UndefinedColumn, InsufficientPrivilege)


async def _shown(conn: Any, offers: Sequence[dict], reaches: Sequence[dict]) -> dict[str, str]:
    """How often Prime saw each offer, in words, by its row id. Empty when that could not be read: the story then says so on each line."""
    asked = offer_rows(offers, reaches)
    if not asked:
        return {}
    ids, refs, ats = (list(x) for x in zip(*asked))
    try:
        return shown_by_id(await _rows(conn, SHOWN_SQL, ids=ids, refs=refs, ats=ats))
    except _CLOSED:
        return {}


async def read_story(pool: Any, want_id: str, *, limit: int = STORY_CHARS, need_reach: bool = False) -> Optional[dict[str, Any]]:
    """One want's story, or None when there is no such want. A table that could not be read is named in ``unread``, never shown as
    "nothing happened". ``need_reach``: ORION_NEED_REACH_ENABLED. Off, the story is the one from before needs reached for wants."""
    rows: dict[str, list[dict]] = {}
    unread: list[str] = []
    async with pool.connection() as conn:
        events = await _rows(conn, "SELECT * FROM orion_want_event WHERE want_id = %(id)s", id=want_id)
        if not events:
            return None
        for name, sql in (*STORY_READS.items(), ("acts", ACTS_SQL), *(NEED_STORY_READS.items() if need_reach else ())):
            try:
                rows[name] = await _rows(conn, sql, id=want_id, goal=wo.goal_ref(want_id))
            except _CLOSED:
                rows[name] = []
                unread.append(name)
        shown = await _shown(conn, rows["offers"], rows.get("reaches", ()))
        pursuits: list[dict] = []
        try:
            if (await _rows(conn, PURSUIT_TABLE_SQL))[0]["y"]:
                pursuits = await _rows(conn, PURSUITS_OF_SQL, id=want_id)
        except _CLOSED:
            unread.append("pursuits")
        refused, needs = [], list(serves_in_force(events)) if need_reach else []
        try:
            refused = await _rows(conn, REFUSED_SQL, needs=needs) if needs else []
        except _CLOSED:
            unread.append("refusals")
    lines = fold_story(events, **rows, pursuits=pursuits, shown=shown)
    held = next(iter(held_wants(events, rows["offers"])), None)
    return {
        "want_id": want_id, "held": held is not None, "words": held.words if held else None,
        "held_at": as_time(held.held_at) if held else None, "about": list(held.about) if held else [],
        "wait_for": held.wait_for if held else None,
        **({"serves": list(serves_in_force(events)), "began_as": began_as(events, rows["reaches"]),
            "refused_rises": [refusal_text(r) for r in refused]} if need_reach else {}),
        "nothing_can_touch": NOTHING_CAN_TOUCH if held is not None and not held.touchable else None,
        "unread": unread, "lines": [{"at": x.at, "what": x.what, "text": x.text, "ref": x.ref} for x in lines],
        "text": story_text(lines, limit),
    }


__all__ = ["HELD_EVENTS_SQL", "WantLifeLoop", "find_touches", "read_story"]
