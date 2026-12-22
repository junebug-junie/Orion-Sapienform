"""The bid market's reads and state (body economy Patch C1: Appetite + Choice, SHADOW).

``POST /physiology/bid`` (app.main) calls ``Market.bid``. Per bid:

1. the latest ``PhysiologyStateV1`` from Redis ``orion:physiology:latest`` (the posted prices);
2. the act history: ``grammar_acts`` for the last 30 days plus each actor's newest close, and
   ``act_downstream_use`` for the same window -- cached for ``ORION_PHYSIOLOGY_BID_HISTORY_TTL_SEC``
   (default 300 s; weights move at most 0.1 per day, appetite by minutes). The cache is kept warm in the
   background (``Market.run_refresher``) and served stale-while-revalidate, so a bid never waits on these
   reads or the weights replay while any snapshot is servable (issue #3382). The weights replay runs in a
   worker process (``app.weights_worker``), so its CPU work cannot hold the bid loop's GIL, and only the
   refresher starts one (a history refresh, a personality refresh, a new UTC day); a bid uses the last
   weights. The per-bid appetite is built for the want's own family only (the only one a decision reads);
3. the pure decision (``orion.physiology.choice.decide_priced``, after the consent gate) against the in-memory reservation book;
4. the decision published on ``orion:physiology:want:decision`` (sql-writer -> ``want_ledger``).

The exploration floor's weekly quota counts ACTS STARTED per family over the rolling 7 days
(attention patch 3b; ``choice.acts_started`` over this same act history read), re-seeded with each
history refresh. Before 3b it counted funded wants from ``want_ledger``.

Bid sites in this process (Patch C3a): durable-runs' own admission (``app.run_bids``) calls
``Market.bid`` in-process, ``mark_opened`` at the run's first grant and ``release`` at its terminal.

Event rank (attention as the want competition, patch 2). An event want (``WantV1.salience``) ranks
against the family's own past event wants: their recorded intensities, read from ``want_ledger``
(30 days, the first decision per want, real producers only) with the act history. A failed read keeps
the last one; with none, an event want is ranked as any want (``event_cold:<basis>``).

Prime's regulate signals (Orion Prime step 3, ``orion.physiology.prime_charge``). When
``prime_regulation`` is on and the want's family declares the signal's direction as a receptor
(config/physiology/families.yaml), each bid reads ``orion:prime:regulate:<family>`` from the same Redis
as the prices. A TREATED signal in force is applied as a bounded charge (slow) or credit (quicken) in
``decide``; a CONTROL signal (Prime's holdback) is not applied, but what it would have done is computed.
Either way the market writes what the charge did to this want back into the same hash
(``w:<want_id>``), which is how Prime grades its signal and sees "did curiosity outbid me, and why".
Off, unreadable, expired or not received: no charge, exactly as before. A Redis error never fails a bid.
Only bids from ``orion.physiology.binding.BINDING_PRODUCERS`` (the obeyed ones) read the signal: a shadow bid of
the same family (its producer rolled back to shadow, or a forced dream sleep) is never charged or recorded.
The receiving organ may REFUSE the signal (curiosity replica patch 4: field ``refusal`` of the same hash,
``prime_charge.PrimeChargeRefusalV1``). From the next bid on the charge is not applied on either arm; the
decision's ``why`` names the refusal (treated arm), and each want's record is ``unchanged`` -- what really
happened -- with what the charge would have done in its ``why``.

The consent gate (attention patch 3d, ``orion.physiology.consent``). A want with a ``consent_request`` is
answered by the gate BEFORE the body state or the history is read: ``refuse`` or ``needs_consent`` is the
decision (deferred, reason ``consent``); ``allow`` goes on to be priced, with the verdict on the decision.
Every verdict is one ``physiology_consent verdict=... rule=... want=...`` log line. Rules:
config/physiology/consent.yaml (``ORION_PHYSIOLOGY_CONSENT_PATH``); unread -> such a want is refused.

Personality values (rev 4 Move 2, binding, no shadow; ``app.personality_values``). With
``PHYSIOLOGY_PERSONALITY_VALUES=on``: family weights carry source (c), Orion's endorsement from
``personality_choice`` (minus any family whose (c) correlates above 0.8 with Juniper's engagement, logged as
``personality_values_endorsement``), and each bid gets an arm: ``care`` (care from the want's object text,
``bid(..., object_text=...)``) or ``holdback`` (20%: care 0, weights without (c)). Both arms bind. The arm,
care and endorsement are in the decision's ``warnings``. Off: no read, no term, decided exactly as before.

Read-only on Postgres. A failed history refresh keeps the last snapshot (up to ``MAX_STALE_TTLS`` TTLs old);
with no servable snapshot, a failed read is ``physiology_unavailable`` for that bid, never a fund. SHADOW: the decision is returned and logged; nobody obeys it yet.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import logging
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from orion.physiology.appetite import ActRecord
from orion.physiology.choice import (
    MarketContext,
    ReservationBook,
    acts_started,
    with_personality_arm,
    SYNTHETIC_PRODUCERS,
    build_context,
    consent_gate,
    decide_priced,
    unavailable,
    with_consent,
)
from orion.physiology.consent import ConsentRules
from orion.physiology import prime_charge as pc
from orion.physiology.binding import BINDING_PRODUCERS
from orion.physiology.families import FamiliesConfig
from orion.physiology.personality_values import trace_arm, trace_care
from orion.physiology.weights import UseRecord
from orion.schemas.physiology import PhysiologyStateV1, parse_physiology_state
from orion.schemas.physiology_want import WantDecisionV1, WantV1

from app import weights_worker

logger = logging.getLogger("orion-durable-runs.physiology_market")

HISTORY_WINDOW = timedelta(days=30)

# History cache (issue #3382). A bid never waits on a database read while a snapshot is servable: past the
# TTL the last one is served and one background refresh runs. A snapshot older than MAX_STALE_TTLS TTLs
# (30 min at the 300 s default: five missed refreshes in a row) is not served; the bid waits on the
# refresh and a failure is physiology_unavailable, as before. run_refresher refreshes every
# REFRESH_FRACTION of the TTL so a bid after a quiet gap finds a fresh snapshot. After a failed refresh,
# bids retry it at most once per RETRY_SEC.
MAX_STALE_TTLS = 6.0
REFRESH_FRACTION = 0.8
RETRY_SEC = 60.0
# A refresh that hangs (a stuck connection) is abandoned after this, so single-flight cannot wedge forever.
REFRESH_TIMEOUT_SEC = 60.0

ACTS_SQL = """
SELECT act_id, actor, opened_at, closed_at, outcome_value, outcome_source, signal_id, cost_json
  FROM grammar_acts
 WHERE coalesce(opened_at, closed_at, created_at) >= %(since)s
UNION
(SELECT DISTINCT ON (actor) act_id, actor, opened_at, closed_at, outcome_value, outcome_source, signal_id, cost_json
   FROM grammar_acts
  WHERE closed_at IS NOT NULL AND closed_at < %(since)s
  ORDER BY actor, closed_at DESC)
"""

USES_SQL = """
SELECT act_id, actor, started_at, link_status, used, window_closed
  FROM act_downstream_use
 WHERE started_at >= %(since)s
"""


# The first decision per event want (a re-bid of the same want is not a new event), with the family's grading
# when it was decided (``graded``; NULL when the decision did not say): a want ranks only against past events
# decided with the same grading (``orion.physiology.appetite.same_grading_events``, issue #3364).
EVENT_HISTORY_SQL = """
SELECT DISTINCT ON (want_id) family, (decision->>'intensity')::float AS intensity,
       CASE jsonb_typeof(decision->'graded') WHEN 'boolean' THEN (decision->>'graded')::boolean END AS graded
  FROM want_ledger
 WHERE decided_at >= %(since)s AND decision->'want' ? 'salience' AND decision->>'intensity' IS NOT NULL
   AND NOT (producer = ANY(%(synthetic)s))
 ORDER BY want_id, decided_at
"""


def _utc(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    return v if v.tzinfo else v.replace(tzinfo=timezone.utc)


def act_from_row(r: Any) -> ActRecord:
    cost = r.get("cost_json")
    if isinstance(cost, str):
        try:
            cost = json.loads(cost)
        except ValueError:
            cost = {}
    return ActRecord(act_id=str(r["act_id"]), family=str(r["actor"]), opened_at=_utc(r.get("opened_at")),
                     closed_at=_utc(r.get("closed_at")),
                     outcome_value=float(r["outcome_value"]) if r.get("outcome_value") is not None else None,
                     outcome_source=r.get("outcome_source"), signal_id=r.get("signal_id"),
                     cost=cost if isinstance(cost, dict) else {})


def use_from_row(r: Any) -> UseRecord:
    return UseRecord(act_id=str(r["act_id"]), family=str(r["actor"]), started_at=_utc(r.get("started_at")),
                     link_status=str(r["link_status"]), used=r.get("used"), window_closed=bool(r.get("window_closed")))


async def read_history(pool: Any, now: datetime) -> tuple[list[ActRecord], list[UseRecord]]:
    """Raises on a failed read (the caller turns it into physiology_unavailable)."""
    since = now - HISTORY_WINDOW
    async with pool.connection() as conn:
        acts = [act_from_row(r) for r in await (await conn.execute(ACTS_SQL, {"since": since})).fetchall()]
        uses = [use_from_row(r) for r in await (await conn.execute(USES_SQL, {"since": since})).fetchall()]
    return acts, uses


async def read_event_history(pool: Any, now: datetime) -> dict[str, list[tuple[float, Optional[bool]]]]:
    """family -> (intensity, graded) of its past event wants (30 days). Raises on a failed read."""
    async with pool.connection() as conn:
        rows = await (await conn.execute(EVENT_HISTORY_SQL, {"since": now - HISTORY_WINDOW,
                                                             "synthetic": sorted(SYNTHETIC_PRODUCERS)})).fetchall()
    out: dict[str, list[tuple[float, Optional[bool]]]] = {}
    for r in rows:
        if r["intensity"] is not None:
            g = r.get("graded")
            out.setdefault(str(r["family"]), []).append((float(r["intensity"]), g if isinstance(g, bool) else None))
    return out


@dataclass
class _Cached:
    at: datetime
    acts: list[ActRecord]
    uses: list[UseRecord]
    events: Optional[dict[str, list[tuple[float, Optional[bool]]]]] = None


class Market:
    """One per durable-runs process: the families config, the history cache, the reservation book."""

    def __init__(self, *, families: Optional[FamiliesConfig], families_error: Optional[str], pool_getter,
                 redis_getter, publish, history_ttl_sec: float = 300.0, lane_window_sec: float = 3600.0,
                 stale_after_sec: float = 360.0, prime_regulation: bool = False,
                 consent_rules: Optional[ConsentRules] = None, consent_error: Optional[str] = None,
                 personality: Optional[Any] = None,
                 weights_executor: Optional[Callable[[], concurrent.futures.Executor]] = None,
                 energy_charge: bool = True) -> None:
        # needs-not-cost M5 (ORION_PHYSIOLOGY_ENERGY_CHARGE): charge a want its family's measured energy.
        self.energy_charge = bool(energy_charge)
        self.families = families
        self.families_error = families_error
        # The consent gate (attention patch 3d): config/physiology/consent.yaml. None (missing or malformed):
        # every want WITH a consent request is refused (rules_unavailable); wants without one are unaffected.
        self.consent_rules = consent_rules
        self.consent_error = consent_error
        self._pool_getter = pool_getter
        self._redis_getter = redis_getter
        self._publish = publish
        self._ttl = history_ttl_sec
        self._lane_window = lane_window_sec
        self._stale = stale_after_sec
        self._cache: Optional[_Cached] = None
        # Weights are a 30-day daily replay: computed once per history snapshot, UTC day and personality
        # snapshot. (key, with source (c), without it -- the holdback arm's, endorsement checks)
        self._weights: Optional[tuple[Any, dict, dict, dict]] = None
        # Personality values (rev 4 Move 2): app.personality_values.PersonalityValues, or None (off).
        self.personality = personality
        # Stale-while-revalidate (issue #3382): the one history refresh in flight, and when the last refresh
        # was started (bid-path retries after a failure are spaced by RETRY_SEC).
        self._refresh_task: Optional[asyncio.Task] = None
        self._last_attempt: Optional[datetime] = None
        # The weights replay's worker process (issue #3382): a factory (app.weights_worker.process_executor),
        # built on first use and rebuilt after the worker dies. None: the replay runs in a thread (tests).
        self._executor_factory = weights_executor
        self._executor: Optional[concurrent.futures.Executor] = None
        # The replay the worker runs: a module-level function (pickled by name).
        self._replay = weights_worker.compute_weights
        self.book = ReservationBook()
        # Orion Prime step 3: apply Prime's regulate charges (ORION_PHYSIOLOGY_PRIME_REGULATION). Off: the
        # signal is never read; bids are exactly as before.
        self.prime_regulation = bool(prime_regulation)
        self.counts = {"funded": 0, "deferred": 0, "publish_failed": 0, "prime_applied": 0, "prime_control": 0,
                       "prime_refused": 0,
                       "prime_read_failed": 0, "consent_allow": 0, "consent_refuse": 0, "consent_needs_consent": 0,
                       "history_served_stale": 0, "history_refresh_failed": 0,
                       "weights_refresh_failed": 0}

    def _kick_refresh(self, now: datetime) -> asyncio.Task:
        """The one history refresh in flight, started if none is (issue #3382: never two at once).
        Its failure is logged here and keeps the last snapshot."""
        t = self._refresh_task
        if t is not None and not t.done():
            return t
        self._last_attempt = now
        t = asyncio.create_task(self._refresh_bounded(now))
        t.add_done_callback(self._refresh_done)
        self._refresh_task = t
        return t

    async def _refresh_bounded(self, now: datetime) -> _Cached:
        # The refresh coroutine is created inside the task, so a task cancelled before it starts (shutdown)
        # leaves no never-awaited coroutine behind.
        return await asyncio.wait_for(self._refresh(now), timeout=min(REFRESH_TIMEOUT_SEC, self._ttl))

    def _refresh_done(self, t: asyncio.Task) -> None:
        if t.cancelled():
            return
        exc = t.exception()       # retrieved here, so a background failure is never "never retrieved"
        if exc is not None:
            self.counts["history_refresh_failed"] += 1
            logger.warning("physiology_bid_history_refresh_failed kept_snapshot_at=%s err=%r",
                           self._cache.at.isoformat() if self._cache is not None else None, exc)

    async def _refresh(self, now: datetime) -> _Cached:
        """Read the history and compute its weights, then swap both in together. Raises on a failed act
        read or weights replay: the last snapshot (and its weights) stays."""
        acts, uses = await read_history(self._pool_getter(), now)
        if not acts:
            # An act ledger read that returns nothing is not "no hunger anywhere": unknown.
            raise RuntimeError("grammar_acts returned no rows")
        try:
            events = await read_event_history(self._pool_getter(), now)
        except Exception:  # noqa: BLE001 -- keep the last one; none yet: event wants rank as any want
            logger.warning("physiology_bid_event_history_read_failed", exc_info=True)
            events = self._cache.events if self._cache is not None else None
        hist = _Cached(at=now, acts=acts, uses=uses, events=events)
        weights = await self._compute_weights_entry(hist, now)
        self._cache, self._weights = hist, weights
        # Attention patch 3b: the exploration floor counts acts started (this same act read),
        # not funded bids. No separate query, so no separate failure: no history, no bid.
        self.book.seed_started(acts_started(acts, self.families, now), now)
        return hist

    async def _history(self, now: datetime) -> _Cached:
        """The history snapshot for a bid. Stale-while-revalidate (issue #3382): past the TTL the last
        snapshot is served at once and ONE background refresh starts; a bid waits on a database read only
        when there is no servable snapshot (none yet, or older than ``MAX_STALE_TTLS`` TTLs because every
        refresh since has failed -- then it waits on the refresh, and a failure is physiology_unavailable)."""
        c = self._cache
        if c is not None:
            age = (now - c.at).total_seconds()
            # A negative age (a caller's ``now`` taken before the refresher stamped the snapshot) is fresh:
            # refreshing on it would move the snapshot time backwards.
            if age <= self._ttl:
                return c
            if age <= self._ttl * MAX_STALE_TTLS:
                self.counts["history_served_stale"] += 1
                last = self._last_attempt
                # After a failed refresh, retry at most once per RETRY_SEC from bids, not on every bid.
                if last is None or (now - last).total_seconds() >= min(RETRY_SEC, self._ttl):
                    self._kick_refresh(now)
                return c
        # Nothing servable: wait on the refresh (shielded: a caller that gives up does not cancel it).
        return await asyncio.shield(self._kick_refresh(now))

    async def run_refresher(self, stop: asyncio.Event) -> None:
        """Keep the snapshot warm (issue #3382): refresh at boot, then every ``REFRESH_FRACTION`` of the
        TTL, so a bid after a quiet gap finds a fresh snapshot instead of paying a cold read. A failed
        refresh keeps the last snapshot and is retried next interval. Each cycle: the personality read
        first (its TTL decides whether it reads), then the history (whose replay then uses that personality),
        then ``reconcile_weights`` (a new UTC day or personality read the history refresh did not cover).
        The only place a weights replay starts once weights exist: never a bid."""
        if self.families is None:
            return
        interval = max(1.0, self._ttl * REFRESH_FRACTION)
        while not stop.is_set():
            # At boot (no snapshot yet) the personality read is started but not awaited: a cold read (empty
            # embedding cache) must not delay the first snapshot; reconcile_weights picks it up next cycle.
            await self._refresh_personality(datetime.now(timezone.utc), wait=self._cache is not None)
            try:
                await asyncio.shield(self._kick_refresh(datetime.now(timezone.utc)))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- logged by _refresh_done; keep the loop alive
                pass
            await self.reconcile_weights(datetime.now(timezone.utc))
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def _refresh_personality(self, now: datetime, *, wait: bool = True) -> None:
        """Start the personality read when its TTL is up (``PersonalityValues.kick``) and wait for it, bounded.
        Never raises: a failed or slow read keeps the last personality snapshot."""
        if self.personality is None:
            return
        t = self.personality.kick(now)
        if t is None or not wait:
            return
        try:
            await asyncio.wait_for(asyncio.shield(t), timeout=REFRESH_TIMEOUT_SEC)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- the read logs its own failure; a slow one finishes in the background
            logger.warning("personality_values_refresh_wait_failed", exc_info=True)

    async def reconcile_weights(self, now: datetime) -> None:
        """Replay the weights when the current snapshot's key moved (a new UTC day, a new personality read) and
        no history refresh is in flight (that one brings its own). Called by the refresher only. Never raises:
        a failure keeps the last weights."""
        hist = self._cache
        if hist is None or (self._refresh_task is not None and not self._refresh_task.done()):
            return
        if self._weights is not None:
            if self._weights[0] == self._weights_key(hist, now):
                return
            if now.astimezone(timezone.utc).date() < self._weights[0][1]:
                return          # a late caller's earlier day must not replace today's weights
        try:
            w = await self._compute_weights_entry(hist, now)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.counts["weights_refresh_failed"] += 1
            logger.warning("physiology_bid_weights_refresh_failed err=%r (kept the last weights)", exc)
            return
        if self._cache is hist:             # a refresh that landed meanwhile brought its own weights
            self._weights = w

    async def _state(self) -> Optional[PhysiologyStateV1]:
        from orion.schemas.physiology import PHYSIOLOGY_STATE_REDIS_KEY

        redis = self._redis_getter()
        if redis is None:
            return None
        try:
            return parse_physiology_state(await redis.get(PHYSIOLOGY_STATE_REDIS_KEY))
        except Exception:  # noqa: BLE001 -- unread is unknown
            logger.warning("physiology_bid_state_read_failed", exc_info=True)
            return None

    async def context(self, state: Optional[PhysiologyStateV1], now: datetime,
                      family: Optional[str] = None) -> Optional[MarketContext]:
        """``family``: build the appetite for that family only (a bid reads only its own; ~40 ms instead of
        ~0.2 s on the live history, 2026-11-16). None: every bidding family."""
        if self.families is None:
            return None
        try:
            hist = await self._history(now)
        except Exception:  # noqa: BLE001
            logger.warning("physiology_bid_history_read_failed", exc_info=True)
            return None
        await self._ensure_weights(hist, now)
        with_c, without_c = self._weights[1], self._weights[2]
        ctx = build_context(self.families, hist.acts, hist.uses, state, now, lane_window_sec=self._lane_window,
                            weights=with_c, event_history=hist.events,
                            only_families=None if family is None else (family,))
        # dataclasses.replace keeps every field (C1 rebuilt the context by hand and dropped
        # tier1_recent_use, so Tier 2's line forgot Tier 1's measured use).
        return dataclasses.replace(ctx, stale_after_sec=self._stale,
                                   weights_holdback=without_c if with_c is not without_c else None,
                                   energy_charge=self.energy_charge)

    def _weights_key(self, hist: "_Cached", now: datetime) -> tuple:
        return (hist.at, now.astimezone(timezone.utc).date(),
                self.personality.snapshot_at() if self.personality is not None else None)

    async def _ensure_weights(self, hist: "_Cached", now: datetime) -> None:
        """Weights exist: use them, whatever their key (issue #3382). A bid never starts a replay: a new UTC
        day or a new personality read is replayed by the refresher (``reconcile_weights``), and a history
        refresh brings its own. Only when there are no weights at all (boot) is the replay awaited here."""
        if self._weights is not None:
            return
        w = await self._compute_weights_entry(hist, now)
        if self._weights is None or self._cache is hist:    # never overwrite a newer snapshot's weights
            self._weights = w

    async def _compute_weights_entry(self, hist: "_Cached", now: datetime) -> tuple[Any, dict, dict, dict]:
        """(key, with source (c), without it, endorsement checks). The replay (~1.8-3.3 s on the live 30-day
        history) runs in the worker process when there is one (``app.weights_worker``), else in a thread."""
        choices = self.personality.choices() if self.personality is not None else None
        key = self._weights_key(hist, now)
        if self._executor_factory is not None:
            base, with_c, checks = await self._replay_in_process(hist, now, choices)
        else:
            base, with_c, checks = await asyncio.to_thread(self._compute_weights, hist, now, choices)
        if choices is None:
            # No source (c): one set of weights. Said here, not left to object identity surviving a pickle
            # (context() reads ``with_c is not without_c`` to decide whether the holdback arm has its own).
            with_c = base
        if choices is not None:
            for f, w in sorted(with_c.items()):
                chk = checks.get(f)
                if w.evidence.endorsement_rate is None and chk is None:
                    continue
                logger.info("personality_values_endorsement family=%s rate=%s n=%d corr_with_engagement=%s "
                            "paired_days=%s excluded=%s weight=%.3f weight_without=%.3f", f,
                            None if w.evidence.endorsement_rate is None else round(w.evidence.endorsement_rate, 3),
                            w.evidence.endorsement_n, chk.correlation if chk else None,
                            chk.paired_days if chk else 0, bool(chk and chk.excluded), w.weight, base[f].weight)
        return (key, with_c, base, checks)

    async def _replay_in_process(self, hist: "_Cached", now: datetime,
                                 choices: Optional[list]) -> tuple[dict, dict, dict]:
        """Pack the inputs in a thread (chunked pickles: the GIL goes back to the loop between chunks), then
        replay in the worker process. A dead worker is dropped, so the next replay starts a new one."""
        packed = await asyncio.to_thread(weights_worker.pack, self.families, hist.acts, hist.uses, now, choices)
        if self._executor is None:
            self._executor = self._executor_factory()
        ex = self._executor
        try:
            return await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(ex, weights_worker.run_packed, self._replay, packed),
                timeout=REFRESH_TIMEOUT_SEC)
        except (concurrent.futures.BrokenExecutor, asyncio.TimeoutError):
            # Dead or stuck: drop it (a stuck one is killed, which a thread could not be), so the next replay
            # starts a new worker instead of queueing behind it.
            if self._executor is ex:
                self._executor = None
                weights_worker.kill(ex)
            raise

    def _compute_weights(self, hist: "_Cached", now: datetime, choices: Optional[list]) -> tuple[dict, dict, dict]:
        return weights_worker.compute_weights(self.families, hist.acts, hist.uses, now, choices)

    async def _personality_term(self, want: WantV1, object_text: Optional[str], ctx: MarketContext,
                                checks: dict, embed_wait_sec: Optional[float] = None) -> Optional[Any]:
        """The want's personality term (arm, care, endorsement), or None (off). Never raises. Reads the
        weights that price THIS bid (``ctx``), so the trace matches the decision."""
        if self.personality is None or not self.personality.enabled:
            return None
        try:
            fw = ctx.weights.get(want.family)
            chk = checks.get(want.family)
            return await self.personality.term(
                want.want_id, object_text,
                endorsement_rate=fw.evidence.endorsement_rate if fw is not None else None,
                endorsement_n=fw.evidence.endorsement_n if fw is not None else 0,
                endorsement_excluded=chk.reason if chk is not None else "", embed_wait_sec=embed_wait_sec)
        except Exception:  # noqa: BLE001 -- never fail a bid on personality: decided as before
            logger.warning("personality_values_term_failed want=%s", want.want_id, exc_info=True)
            return None

    async def bid(self, want: WantV1, now: Optional[datetime] = None, *, reserve_at_open: bool = False,
                  object_text: Optional[str] = None, embed_wait_sec: Optional[float] = None) -> WantDecisionV1:
        """``object_text``: what the want's object says (a curiosity question, a reading's query, an outreach
        topic), for the care term. None: care 0 (``no_object_text``). ``embed_wait_sec``: the most this bid
        waits for that text's embedding (HTTP callers have a short budget); past it, care 0."""
        now = now or datetime.now(timezone.utc)
        # The consent gate first (patch 3d): a refused or unconsented act is deferred before any read, so no
        # missing market ("no answer", which binding producers admit) can let it through.
        verdict, deferral = consent_gate(want, self.consent_rules, now, families=self.families)
        state = await self._state() if deferral is None else None
        ctx = await self.context(state, now, family=want.family) if deferral is None else None
        checks = self._weights[3] if self._weights is not None else {}
        if deferral is not None:
            decision = deferral
        elif ctx is None:
            why = (f"families config unavailable ({self.families_error})" if self.families is None
                   else "act history unread")
            # Never fund on a missing market: physiology_unavailable.
            decision = with_consent(unavailable(want, now, why=why, state=state), verdict)
        else:
            # Only an OBEYED bid takes Prime's charge (a shadow bid would grade Prime on holds that never happened).
            term = await self._personality_term(want, object_text, ctx, checks, embed_wait_sec)
            sig = await self._prime_signal(want.family, now) if want.producer in BINDING_PRODUCERS else None
            refusal = await self._prime_refusal(sig) if sig is not None else None
            applied = sig if sig is not None and sig.arm == "treated" and refusal is None else None
            other = None
            if sig is not None:
                # The same bid decided the other way, on a throwaway copy of the book (it must not reserve or
                # count anything): what the charge changed is read from two real decisions, both arms alike.
                # Refused: the "other way" is the charge as Prime sent it (what the refusal took away).
                other = decide_priced(want, state, ctx, copy.deepcopy(self.book), now, reserve_at_open=reserve_at_open,
                                      prime=None if applied is not None else sig, personality=term)
            if refusal is not None and sig.arm == "treated":
                # Not applied, and the decision says why (the refusal names the charge it removed).
                decision = decide_priced(want, state, ctx, self.book, now, reserve_at_open=reserve_at_open, prime=sig,
                                         prime_refusal=refusal, personality=term)
            else:
                decision = decide_priced(want, state, ctx, self.book, now, reserve_at_open=reserve_at_open,
                                         prime=applied, personality=term)
            # The gate ran once, above, before any read: attach its (allow) verdict, if any.
            decision = with_personality_arm(with_consent(decision, verdict), term)
            if sig is not None and other is not None:
                await self._record_prime_effect(sig, want, decision, other, now, applied=applied is not None,
                                                refusal=refusal)
        self.counts[decision.outcome] = self.counts.get(decision.outcome, 0) + 1
        if decision.consent is not None:
            self.counts[f"consent_{decision.consent.verdict}"] = self.counts.get(f"consent_{decision.consent.verdict}", 0) + 1
            logger.info("physiology_consent verdict=%s rule=%s want=%s family=%s verb=%s object=%s consent_ref=%s "
                        "outcome=%s reason=%s why=%s", decision.consent.verdict, decision.consent.rule_id,
                        want.want_id, want.family, want.verb, want.object_ref, decision.consent.consent_ref,
                        decision.outcome, decision.reason, decision.consent.reason)
        try:
            await self._publish(decision)
        except Exception:  # noqa: BLE001 -- the caller still gets its decision; the ledger row is lost
            self.counts["publish_failed"] += 1
            logger.warning("physiology_bid_publish_failed want=%s", want.want_id, exc_info=True)
        logger.info("physiology_bid family=%s outcome=%s reason=%s lane=%s net=%s binding=%s personality_arm=%s "
                    "care=%s shadow=true", decision.family, decision.outcome, decision.reason, decision.lane,
                    decision.net, decision.binding_constraint, trace_arm(decision.warnings),
                    trace_care(decision.warnings))
        return decision

    async def _prime_signal(self, family: str, now: datetime) -> Optional[pc.PrimeRegulationV1]:
        """The Prime signal in force for ``family``, or None (flag off, no receptor, absent, expired,
        unreadable). Never raises: an unread signal is no charge."""
        if not self.prime_regulation or self.families is None:
            return None
        cfg = self.families.get(family)
        if cfg is None or not cfg.receptors:
            return None
        redis = self._redis_getter()
        if redis is None:
            return None
        try:
            raw = await redis.hget(pc.key(family), pc.SIGNAL_FIELD)
        except Exception:  # noqa: BLE001
            self.counts["prime_read_failed"] += 1
            logger.warning("prime_charge_read_failed family=%s", family, exc_info=True)
            return None
        sig = pc.parse_signal(raw)
        if sig is None or sig.family != family or not pc.active(sig, now):
            return None
        if not pc.receives(cfg.receptors, sig.direction):
            logger.warning("prime_charge_not_received family=%s direction=%s receptors=%s signal=%s",
                           family, sig.direction, list(cfg.receptors), sig.signal_id)
            return None
        return sig

    async def _prime_refusal(self, sig: pc.PrimeRegulationV1) -> Optional[pc.PrimeChargeRefusalV1]:
        """The organ's refusal of exactly ``sig`` (curiosity replica patch 4), or None. Never raises: an
        unread refusal is no refusal, so the charge applies as Prime sent it."""
        redis = self._redis_getter()
        if redis is None:
            return None
        try:
            raw = await redis.hget(pc.key(sig.family), pc.REFUSAL_FIELD)
        except Exception:  # noqa: BLE001
            self.counts["prime_read_failed"] += 1
            logger.warning("prime_refusal_read_failed family=%s", sig.family, exc_info=True)
            return None
        return pc.refusal_for(sig, pc.parse_refusal(raw))

    async def _record_prime_effect(self, sig: pc.PrimeRegulationV1, want: WantV1, decision: WantDecisionV1,
                                   other: WantDecisionV1, now: datetime, *, applied: bool,
                                   refusal: Optional[pc.PrimeChargeRefusalV1] = None) -> None:
        """Write what the charge did (treated) or would have done (control) to this want. Best-effort.
        ``decision`` is the one the market made; ``other`` the same bid decided the other way. Refused by the
        organ: the charge did nothing (``unchanged``), whatever the arm; what it would have done is in ``why``."""
        if decision.net is None or other.net is None:
            return          # the market could not price the want: nothing to say about the charge
        with_c, without_c = (decision, other) if applied else (other, decision)
        eff = pc.effect_between(sig.direction, with_c, without_c)
        if refusal is not None:
            self.counts["prime_refused"] += 1
            arm = "" if sig.arm == "treated" else " (a control signal: never applied either way)"
            why = (f"refused by {refusal.by}{arm}: {refusal.reason[:160]}; without the refusal it would have "
                   f"been {eff}: {with_c.why}")
            eff = "unchanged"
        else:
            self.counts["prime_applied" if applied else "prime_control"] += 1
            why = decision.why if applied else f"held back (control, not applied): with it, {with_c.why}"
        net_with, net_without = with_c.net, without_c.net
        redis = self._redis_getter()
        if redis is None:
            return
        k, field_name = pc.key(sig.family), f"{pc.WANT_FIELD_PREFIX}{want.want_id}"
        try:
            prev = await redis.hget(k, field_name)
            if prev is None and await redis.hlen(k) >= pc.MAX_WANT_FIELDS + 2:      # + the signal and refusal fields
                return
            prev_m = None
            if prev is not None:
                try:
                    prev_m = pc.PrimeChargeEffectV1.model_validate_json(prev.decode() if isinstance(prev, bytes) else prev)
                except Exception:  # noqa: BLE001
                    prev_m = None
            rec = pc.merge(prev_m, want.want_id, eff, now, why, signal_id=sig.signal_id)
            await redis.hset(k, field_name, pc.dumps(rec))
            # Never leave a key without an expiry (hset on a key that just expired would recreate it).
            await redis.expire(k, max(1, int((sig.expires_at - now).total_seconds() + pc.GRACE_SEC)))
        except Exception:  # noqa: BLE001
            logger.warning("prime_charge_record_failed family=%s want=%s", sig.family, want.want_id, exc_info=True)
            return
        logger.info("prime_charge family=%s want=%s arm=%s direction=%s effect=%s net_with=%.3f net_without=%.3f "
                    "signal=%s act=%s", sig.family, want.want_id, sig.arm, sig.direction, eff, net_with, net_without,
                    sig.signal_id, sig.act_id)

    async def aclose(self) -> None:
        """Cancel the refresh in flight (shutdown, before the pool closes) and stop the replay worker."""
        tasks = [t for t in (self._refresh_task,) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._executor is not None:
            weights_worker.kill(self._executor)
            self._executor = None

    def release(self, want_id: str) -> int:
        return self.book.release(want_id)

    def mark_opened(self, want_id: str, at: Optional[datetime] = None) -> int:
        return self.book.mark_opened(want_id, at or datetime.now(timezone.utc))

    async def family_weights(self, now: Optional[datetime] = None) -> dict:
        """Today's learned family weights with their evidence (the same ones bids use), for the
        read-only report. Raises when the families config or the act history is unavailable."""
        now = now or datetime.now(timezone.utc)
        if self.families is None:
            raise RuntimeError(f"families config unavailable ({self.families_error})")
        hist = await self._history(now)
        await self._ensure_weights(hist, now)
        return dict(self._weights[1])

    def health(self, now: Optional[datetime] = None) -> dict:
        now = now or datetime.now(timezone.utc)
        return {"families": len(self.families.families) if self.families else 0,
                "families_error": self.families_error, "history_cached_at": self._cache.at.isoformat() if self._cache else None,
                # The weights' key (issue #3382): which snapshot, UTC day and personality read they were replayed for.
                "weights_history_at": self._weights[0][0].isoformat() if self._weights else None,
                "weights_day": self._weights[0][1].isoformat() if self._weights else None,
                "weights_personality_at": (self._weights[0][2].isoformat()
                                           if self._weights and self._weights[0][2] is not None else None),
                "weights_worker": self._executor is not None,
                "reservations": len(self.book.snapshot(now)), "funded_seeded": self.book.funded_seeded,
                "prime_regulation": self.prime_regulation,
                "energy_charge": self.energy_charge,
                "consent_rules": len(self.consent_rules.rules) if self.consent_rules else 0,
                "consent_standing": len(self.consent_rules.standing) if self.consent_rules else 0,
                "consent_error": self.consent_error,
                "personality_values": self.personality.health() if self.personality is not None else {"enabled": False},
                **self.counts}


__all__ = ["Market", "act_from_row", "read_event_history", "read_history", "use_from_row"]
