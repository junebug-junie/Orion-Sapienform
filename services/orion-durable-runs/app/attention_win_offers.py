"""Offers Orion's attention winners to Prime, and holds back a random half (attention winner design, patch 3).

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md; rules: orion/attention/win_offers.py.
Every ATTENTION_WIN_OFFERS_TICK_SEC: read the broadcast log, judge each new win once, store it, flip the coin for a win that
counts, and bid for the offered ones. Off = today's behaviour.

BLIND. Orion reads this service's logs and /health, so neither may hold a win id, a source, an arm, or whether a win
counted: only how many wins were seen today, and errors by type (tests/test_attention_win_offers.py checks it).
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

from app import attention_win_evidence as ev
from app.prime_presence import LAST_SWITCH_SQL
from orion.attention import win_offers as wo
from orion.physiology.appetite import no_slot_cost
from orion.physiology.event_wants import event_want, event_want_id
from orion.prime.reads import known_changes
from orion.schemas.grammar import ActCostV2

logger = logging.getLogger("orion.durable_runs.attention_win")

LOOK_BACK = timedelta(hours=3)
FRESH = timedelta(minutes=15)  # a win first seen later than this (the reader was down) is never offered: its moment has passed
REBID = timedelta(minutes=5)
BID_TIMEOUT_SEC = 10.0
ROOM_CAMERA = "node:substrate.perception"

TICKS_SQL = """
SELECT generated_at, projection_json#>'{frame,debug,world_first}' AS contest, projection_json->>'selected_open_loop_id' AS loop_id
  FROM substrate_attention_broadcast_log WHERE generated_at > %(since)s AND generated_at <= %(now)s ORDER BY generated_at
"""
GAPS_SQL = """
INSERT INTO attention_contest_gap (started_at, ended_at)
SELECT prev, generated_at FROM (
  SELECT generated_at, lag(generated_at) OVER (ORDER BY generated_at) AS prev FROM substrate_attention_broadcast_log) g
 WHERE generated_at - prev > %(over)s ON CONFLICT (started_at) DO NOTHING
"""
ROWS_SQL = """
SELECT win_id, test_id, source, won_at, counted, proof, arm, offered_at, last_bid_at, market_outcome, salience
  FROM attention_win_offer WHERE test_id = %(test_id)s OR won_at > %(since)s ORDER BY won_at
"""
PROVEN_SQL = """
SELECT min(t.thought_at) AS at FROM attention_win_offer o JOIN prime_thought_attention t ON t.woke_ref = %(prefix)s || o.win_id
 WHERE o.test_id = %(test_id)s AND o.proof AND o.market_outcome = 'funded' AND t.prime_reads IS NOT NULL  -- no clock without the guard
   AND t.thought_at >= o.offered_at AND t.thought_at <= o.offered_at + %(soon)s
"""
# The first thought since the clock started is what the test measures; the first later one that could read something else ends it.
# NULL is "not recorded", never a change. But when a change shows after thoughts that recorded nothing, it may have come with the first of
# those, so it counts from there.
READS_SQL = """
WITH seen AS (SELECT thought_at, prime_reads FROM prime_thought_attention WHERE thought_at >= %(since)s AND prime_reads IS NOT NULL),
     base AS (SELECT thought_at, prime_reads FROM seen ORDER BY thought_at LIMIT 1)
SELECT base.prime_reads AS before, base.thought_at AS first_at, later.at, later.prime_reads AS after,
       (SELECT count(*) FROM prime_thought_attention WHERE thought_at >= %(since)s AND prime_reads IS NULL) AS unrecorded
  FROM base LEFT JOIN LATERAL (
    SELECT d.prime_reads, least(d.thought_at, (SELECT min(t.thought_at) FROM prime_thought_attention t WHERE t.thought_at > (
               SELECT max(s.thought_at) FROM seen s WHERE s.prime_reads = base.prime_reads AND s.thought_at < d.thought_at))) AS at
      FROM seen d WHERE d.prime_reads <> base.prime_reads ORDER BY d.thought_at LIMIT 1) later ON true
"""
LAST_READS_SQL = """
SELECT prime_reads IS NOT NULL AS recorded FROM prime_thought_attention WHERE thought_at >= %(since)s ORDER BY thought_at DESC LIMIT 1
"""
# What the newest thought could read. A deploy restarts this service before orion-mind, so a new test can meet the old Prime.
NEWEST_READS_SQL = "SELECT prime_reads FROM prime_thought_attention ORDER BY thought_at DESC LIMIT 1"
# What Orion may see (issue #5339). The total keeps its value until the next day, so a restart or a new state never shows a fresher one.
PROGRESS_SQL = """
INSERT INTO attention_test_progress AS p (test_id, state, counted_at_least, counted_needed, guard, counted_on, updated_at)
VALUES (%(test_id)s, %(state)s, %(at_least)s, %(needed)s, %(guard)s, %(day)s, %(now)s)
ON CONFLICT (test_id) DO UPDATE SET state = EXCLUDED.state, guard = EXCLUDED.guard, updated_at = EXCLUDED.updated_at,
  counted_at_least = CASE WHEN EXCLUDED.counted_on > p.counted_on THEN EXCLUDED.counted_at_least ELSE p.counted_at_least END,
  counted_on = greatest(EXCLUDED.counted_on, p.counted_on)
"""
# A new test id ends the test before it. Nothing else would ever write that row again, and Orion would go on reading "running".
REPLACED_SQL = """
UPDATE attention_test_progress SET state = 'replaced', updated_at = %(now)s
 WHERE test_id <> %(test_id)s AND state IN ('proving', 'running')
"""
GAP_ROWS_SQL = "SELECT started_at, ended_at FROM attention_contest_gap"
# Prime's thoughts only: claude_tools rows also carry actor prime.
THOUGHTS_SQL = """
SELECT count(DISTINCT act_id) AS n FROM grammar_acts
 WHERE actor = 'prime' AND object_ref LIKE 'prime_thought:%%' AND opened_at > %(since)s AND opened_at <= %(now)s
"""
LAST_OFFER_SQL = """
SELECT win_id, offered_at FROM attention_win_offer
 WHERE source = %(source)s AND offered_at IS NOT NULL ORDER BY offered_at DESC LIMIT 1
"""
LEDGER_SQL = "SELECT 1 FROM want_ledger WHERE want_id = %(want_id)s AND outcome = 'funded' LIMIT 1"
LAST_ROW_SQL = "SELECT max(generated_at) AS at FROM substrate_attention_broadcast_log"
WOKE_SQL = "SELECT did_something FROM prime_thought_attention WHERE woke_ref = %(ref)s"
OFFICE_WANT_SQL = """
SELECT 1 FROM vision_office_session s
 WHERE s.stream_id = 'cam0' AND s.started_at <= %(won)s AND coalesce(s.ended_at, %(won)s) >= %(first)s
   AND EXISTS (SELECT 1 FROM want_ledger w WHERE w.decided_at > %(won)s - interval '1 day'
                AND w.decision->'want'->>'event_ref' = 'office_session:' || s.session_id) LIMIT 1
"""
INSERT_SQL = """
INSERT INTO attention_win_offer (win_id, test_id, source, loop_id, first_row_at, won_at, what_happened, evidence_ref, evidence,
                                 salience, counted, why_not, arm, proof)
VALUES (%(win_id)s, %(test_id)s, %(source)s, %(loop_id)s, %(first_row_at)s, %(won_at)s, %(what_happened)s, %(evidence_ref)s,
        %(evidence)s::jsonb, %(salience)s, %(counted)s, %(why_not)s, %(arm)s, %(proof)s)
ON CONFLICT (win_id) DO NOTHING
"""
BID_SQL = """
UPDATE attention_win_offer SET offered_at = coalesce(offered_at, %(now)s), last_bid_at = %(now)s,
       market_outcome = %(outcome)s, market_reason = %(reason)s WHERE win_id = %(win_id)s
"""


def want_id(win_id: str) -> str:
    return event_want_id("attention_win", win_id)


class AttentionWinOffers:
    """``pool_getter``/``market_getter`` return the process's database pool and Market (or None)."""

    def __init__(self, *, test_id: str, expects: Sequence[str], tick_sec: float, pool_getter: Callable[[], Any], market_getter: Callable[[], Any], is_open: bool = True,
                 feelings_noticed: bool = True,
                 clock: Optional[Callable[[], datetime]] = None, draw: Callable[[], str] = wo.draw_arm) -> None:
        self._test_id, self._tick_sec = test_id, float(tick_sec)
        self._expects = set(expects)  # what Prime reads in this test (config/attention_win_test.json)
        self._open = is_open  # False: closed by hand before it ended. No win is judged and no coin is flipped.
        self._feelings_noticed = feelings_noticed  # FEELING_NOTICED_ENABLED: a feeling win carries the id of its change
        self._not_ready = False
        self._pool, self._market = pool_getter, market_getter
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._draw = draw
        self._day, self._seen_today = "", 0
        self._errors: dict[str, int] = {}
        self._last_tick: Optional[datetime] = None
        self._state = self._shown = "starting"
        self._reads: dict[str, Any] = {"state": "not_started"}
        self._progress: Optional[tuple[Any, ...]] = None  # the (day, shown state, guard) last written
        try:
            self._known_changes = known_changes(test_id)
        except Exception as exc:  # noqa: BLE001 -- a lost note never stops the reader
            logger.warning("attention_win_known_changes_unread type=%s", type(exc).__name__)
            self._known_changes = ["not known: the file could not be read"]

    def health(self) -> dict[str, Any]:
        return {"enabled": True, "last_tick_at": self._last_tick.isoformat() if self._last_tick else None,
                "wins_seen_today": self._seen_today, "errors": dict(self._errors),
                "clock_started": self._shown in ("running", "over", "changed"),
                "stopped": self._shown in ("failed", "over", "changed", "closed"),
                "prime_reads": dict(self._reads), "known_changes": list(self._known_changes)}

    async def run(self, stop: asyncio.Event) -> None:
        logger.info("attention_win_reader_started")
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- a tick never kills the loop. Type only: the text can hold a win id.
                self._error("tick", exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._tick_sec)
            except asyncio.TimeoutError:
                continue

    def _error(self, where: str, exc: BaseException) -> None:
        key = f"{where}:{type(exc).__name__}"
        self._errors[key] = self._errors.get(key, 0) + 1
        logger.warning("attention_win_error where=%s type=%s", where, type(exc).__name__)

    async def tick(self) -> str:
        now = self._clock()
        self._roll_day(now)
        async with self._pool().connection() as conn:
            async def rows(sql: str, **p: Any) -> list[Any]:
                return await (await conn.execute(sql, p)).fetchall()

            await conn.execute(GAPS_SQL, {"over": wo.LOST_DAY_GAP})
            # Wins of an earlier test in the last day too: a new test id must not judge one again or crowd its offer.
            stored = await rows(ROWS_SQL, test_id=self._test_id, since=now - wo.DAY)
            mine = [r for r in stored if r["test_id"] == self._test_id]
            proven_at = (await rows(PROVEN_SQL, test_id=self._test_id, prefix=wo.REF_PREFIX, soon=wo.PROOF_WAKE))[0]["at"]
            first_proof = min((r["won_at"] for r in mine if r["proof"]), default=None)
            state = wo.proof_state(first_proof_at=first_proof, proven_at=proven_at, now=now)
            changed_at = None
            if state == "running":
                changed_at = self._watch_reads(await rows(READS_SQL, since=proven_at))
                gaps = [(g["started_at"], g["ended_at"]) for g in await rows(GAP_ROWS_SQL)]
                last_row = (await rows(LAST_ROW_SQL))[0]["at"]
                if last_row is not None:
                    gaps.append((last_row, now))  # a silence still going on
                state = wo.trial_state(started_at=proven_at, now=now, counted_at=[r["won_at"] for r in mine if r["counted"]],
                                       gaps=gaps, changed_at=changed_at)
            if not self._open and state in ("proving", "running"):
                state = "closed"
            # Orion can match the moment the last win ends the test to that win. So "over" is told only once its offer would have passed.
            last_counted = max((r["won_at"] for r in mine if r["counted"]), default=None)
            early = state == "over" and last_counted is not None and now <= last_counted + wo.OFFER_LIFE
            shown = "running" if early else state
            if shown in ("failed", "over", "changed", "closed") and shown != self._shown:
                logger.warning("attention_win_reader_stopped state=%s", shown)
            self._state, self._shown = state, shown
            self._not_ready = self._state == "proving" and not self._is_this_tests_prime(await rows(NEWEST_READS_SQL))
            if not self._not_ready and self._reads["state"] == "waiting_for_the_new_prime":
                self._reads = {"state": "not_started"}  # it came, or the test failed while waiting
            if self._state in ("proving", "running"):
                known = {r["win_id"] for r in stored}
                ticks = [wo.tick_from_row(r["generated_at"], r["contest"], r["loop_id"])
                         for r in await rows(TICKS_SQL, since=now - LOOK_BACK, now=now)]
                for win in wo.find_wins(ticks):
                    late = now - win.won_at > FRESH
                    if win.first_at == ticks[0].at and win.first_at - (now - LOOK_BACK) <= wo.MAX_ROW_GAP:
                        continue  # its run may have begun before the window: then this is not its first row, so not its id
                    if win.win_id not in known:
                        try:
                            await self._judge(conn, rows, win, stored, now, late=late)
                            self._seen_today += 1
                        except Exception as exc:  # noqa: BLE001 -- nothing stored: tried again next tick, others go on
                            self._error("judge", exc)
                stored = await rows(ROWS_SQL, test_id=self._test_id, since=now - wo.DAY)
            guard = "waiting for the new Prime" if self._not_ready else "waiting"
            if proven_at is not None:
                last = await rows(LAST_READS_SQL, since=proven_at)
                guard = "recording" if last and last[0]["recorded"] else "not recording"
            counted = sum(1 for r in stored if r["test_id"] == self._test_id and r["counted"])
            for r in stored:  # an offer already drawn is still bid for, whatever the state became
                if (r["arm"] == "offered" or r["proof"]) and now < r["won_at"] + wo.OFFER_LIFE \
                        and (r["last_bid_at"] is None or now - r["last_bid_at"] >= REBID) \
                        and not (r["market_outcome"] == "funded" and await rows(LEDGER_SQL, want_id=want_id(r["win_id"]))):
                    # Funded but not in the ledger: the decision was lost on its way, so Prime's list never had it.
                    await self._bid(conn, r, now)
        await self._tell_progress(now, counted, guard)
        self._last_tick = now
        return self._state

    async def _tell_progress(self, now: datetime, counted: int, guard: str) -> None:
        """One row Orion can read, on its own connection: a failure here costs no win. Once a day, or when the state or guard changes."""
        key = (now.date(), self._shown, guard)
        if key == self._progress:
            return
        try:
            async with self._pool().connection() as conn:
                await conn.execute(PROGRESS_SQL, {"test_id": self._test_id, "state": self._shown, "at_least": counted // 10 * 10,
                                                  "needed": wo.TARGET_COUNTED, "guard": guard, "day": now.date(), "now": now})
                await conn.execute(REPLACED_SQL, {"test_id": self._test_id, "now": now})
            self._progress = key
        except Exception as exc:  # noqa: BLE001
            self._error("progress", exc)

    def _is_this_tests_prime(self, got: list[Any]) -> bool:
        """True once the newest thought could read exactly what this test was set up for. Until then no proof offer is made: the old
        Prime could take it and set the list, and the new one would end the test as "changed" (Orion, PR #5769). An offer already
        made is not taken back, so a setting changed in the half hour after it still ends the test as "changed"."""
        reads = set(got[0]["prime_reads"] or ()) if got else set()
        if reads == self._expects:
            return True
        now_reads = {"state": "waiting_for_the_new_prime", "missing": sorted(self._expects - reads), "extra": sorted(reads - self._expects)}
        if now_reads != self._reads:
            logger.warning("attention_win_prime_reads %s", json.dumps(now_reads))
        self._reads = now_reads
        return False

    def _watch_reads(self, got: list[Any]) -> Optional[datetime]:
        """When what Prime reads first differed from the test's first thought, or None. ``unrecorded``: no thought since the
        start says what it could read, so a change would not be seen. Names only: they say nothing about a win."""
        if not got:
            now_reads: dict[str, Any] = {"state": "unrecorded"}
        elif got[0]["at"] is None:
            now_reads = {"state": "same"}
            if got[0]["unrecorded"]:  # a change among these would not be seen: an older orion-mind, or a list it could not build
                now_reads.update(recorded_since=got[0]["first_at"].isoformat(), unrecorded_thoughts=got[0]["unrecorded"])
        else:
            before, after = set(got[0]["before"]), set(got[0]["after"])
            now_reads = {"state": "changed", "at": got[0]["at"].isoformat(), "added": sorted(after - before),
                         "removed": sorted(before - after)}
        if now_reads != self._reads and now_reads != {"state": "same"}:
            logger.warning("attention_win_prime_reads %s", json.dumps(now_reads))
        self._reads = now_reads
        return got[0]["at"] if got else None

    def _roll_day(self, now: datetime) -> None:
        day = now.strftime("%Y-%m-%d")
        if day != self._day:
            if self._day:
                logger.info("attention_win_day day=%s wins_seen=%d", self._day, self._seen_today)
            self._day, self._seen_today = day, 0

    async def _judge(self, conn: Any, rows: Any, win: wo.Win, stored: list[Any], now: datetime, *,
                     late: bool = False) -> None:
        failed = False
        try:
            found = None if late or win.source in wo.OWN_PATH else await ev.find(
                conn, win.source, win.won_at, win.transition_id, feelings_noticed=self._feelings_noticed)
        except Exception as exc:  # noqa: BLE001 -- a broken lookup costs this win, not the reader
            self._error("lookup", exc)
            found, failed = None, True
        thoughts = (await rows(THOUGHTS_SQL, since=now - wo.DAY, now=now))[0]["n"]
        last = await rows(LAST_OFFER_SQL, source=win.source)
        woke = [r["did_something"] for r in await rows(WOKE_SQL, ref=wo.offer_ref(last[0]["win_id"]))] if last else []
        switch = await rows(LAST_SWITCH_SQL)  # Hub's OFF switch for Prime. No row: never switched, so on
        own = win.source == ROOM_CAMERA and bool(await rows(OFFICE_WANT_SQL, won=win.won_at, first=win.first_at))
        why = wo.why_not_counted(
            win, [wo.Prior(r["source"], r["won_at"]) for r in stored if r["counted"] or r["proof"]],
            prime_thoughts_24h=thoughts, quiet=wo.source_is_quiet(last[0]["offered_at"] if last else None, woke, now),
            has_own_want=own, what_happened=found.text if found else None, prime_off=bool(switch and switch[0]["off"]))
        if why == "nothing_found":  # say which: the lookup broke, or a new or renamed source has none
            why = "lookup_failed" if failed else why if win.source in ev.KNOWN else "no_lookup"
        if late:
            why = "seen_late"  # the reader was down: stored, so the report can say how many wins that cost
        if why is None and self._not_ready:
            why = "prime_not_ready"
        proof = why is None and self._state == "proving"
        counted = why is None and not proof
        row = {"win_id": win.win_id, "test_id": self._test_id, "source": win.source, "loop_id": win.loop_id,
               "first_row_at": win.first_at, "won_at": win.won_at, "what_happened": found.text if found else None,
               "evidence_ref": found.ref if found else None, "evidence": json.dumps(found.evidence if found else {}),
               "salience": win.salience, "counted": counted, "why_not": "proof_offer" if proof else why,
               "arm": self._draw() if counted else None, "proof": proof}
        await conn.execute(INSERT_SQL, row)  # the first write wins: a restart never draws again
        stored.append({**row, "offered_at": None, "last_bid_at": None, "market_outcome": None})

    async def _bid(self, conn: Any, r: Any, now: datetime) -> None:
        market = self._market()
        outcome, reason = "no_answer", "no_market"
        if market is not None:
            want = event_want(source="attention_win", key=r["win_id"], family=wo.FAMILY, producer=wo.PRODUCER, verb="infer",
                              tier=2, event_ref=wo.offer_ref(r["win_id"]), salience=r["salience"], opened_at=r["won_at"],
                              latest=r["won_at"] + wo.OFFER_LIFE, cost=ActCostV2(**no_slot_cost()))
            try:
                d = await asyncio.wait_for(market.bid(want, now), BID_TIMEOUT_SEC)
                outcome, reason = d.outcome, d.reason
            except Exception as exc:  # noqa: BLE001 -- no answer, never "funded"; tried again in 5 minutes
                self._error("bid", exc)
                reason = type(exc).__name__
            finally:
                market.release(want.want_id)  # an offer holds no lane
        await conn.execute(BID_SQL, {"win_id": r["win_id"], "now": now, "outcome": outcome, "reason": reason})
