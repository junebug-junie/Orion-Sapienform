"""Hub producers for the act ledger (rung 2, "doing on one track").

Two hub acts publish here (the chat reply's ``say`` lives next to the reply in
orion/hub/turn_orchestrator.py):

- Endogenous outreach -> ``say`` (or ``ask`` when the delivered text contains a
  question mark: a syntactic test of whether the message asks Juniper
  something, not a guess at intent). Expects Juniper to send a chat turn within
  OUTREACH_REPLY_HORIZON_SEC; orion-sql-writer's resolver closes it.
- World-pulse reading, stage 1 -> ``look``. Opened once, when the read's durable
  run starts real work (not when it is queued: the GPU queue wait is not the read).
  Expects a read with real evidence (stage1_completed) within READ_HORIZON_SEC of
  that start; closed here on stage1_completed (1) or stage1_failed (0), expired at
  0 by the writer if neither arrives. A read refused before work never opens.

- Retro leisure session -> ``play`` (Orion plays Zelda, 2026-10-22, spec section E). Opened by
  scripts/retro_leisure_self_start.py, Hub's own leisure timer, when it starts a session (key: the
  act id ``retro_self_start:<uuid>``; test_before ``retro_leisure_dispatch:<act id>``, the prefix kept
  from the dispatch era so the act key reads the same in grammar_acts). Expects a session summary with
  at least one real planner decision within PLAY_HORIZON_SEC; closed by
  scripts/retro_memory_export.py at session end (1, or 0 for an empty or unexportable session),
  expired at 0 by the writer if neither arrives.
- Retro look -> ``look`` (actor ``hub.retro_watch``, game company patch 2, 2026-11-18). Orion looks at a
  person's game screen. Opened by scripts/retro_watch.py only after the market funded the look; closed by the
  same module when the look ends (1: a stored note; 0: no seat, a failed call, or an empty, unclear or copied
  note). Key and correlation id: the want id, which the look's GPU hold and model call carry too.
- Retro co-play handoff -> ``play`` (actor ``hub.retro_coplay``, 2026-10-23). Juniper hands her
  controller to Orion's goal motor from the Retro page. Opened by scripts/retro_routes.py
  watch_coplay when it first sees a Zelda cognition policy on the grant (key: the session row key
  ``<retro session id>:<handoff start epoch>``, also the act's correlation id); closed by
  scripts/retro_memory_export.py when that handoff's row is exported (1 with >= 1 real planner
  decision, else 0). Until 10-23 co-play opened no act at all, and it is the path every played
  session took, so ``grammar_acts`` held 0 retro acts while sessions ran.

Every function is best-effort and never raises: the act is a trace of doing,
and losing one must never block the doing itself. Gated by
HUB_ACT_LEDGER_ENABLED.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

logger = logging.getLogger("orion-hub.act_emit")

# Outreach: 36000 s. Measured 2026-10-16 over 60 days of chat_history_log
# (n=238 unsolicited outreach rows): median time from an outreach message to
# Juniper's next chat turn is 36792 s; P(turn <= 1800 s) = 0.04, <= 4 h = 0.18,
# <= 12 h = 0.63. Re-measured the same day on the resolver's clock (when her next
# turn STARTED, see orion/grammar/act_ledger.py _JUNIPER_REPLY_SQL): median 36554 s,
# P(<= 36000 s) = 0.49 on both clocks, so the horizon stands. The same "horizon at the median" rule as chat replies, so the
# binary outcome is not saturated. Known confound: at this horizon the outcome
# is dominated by Juniper's daily rhythm, not the message (recorded in the PR). Since #3392 the
# sql-writer stamps the act's predicted with her base rate for that time of day
# (orion/grammar/reply_base_rate.py), so error = outcome - predicted reads against her rhythm.
OUTREACH_REPLY_HORIZON_SEC = 36000.0
OUTREACH_REPLY_BASIS = (
    "juniper_replied by 36000s: median time from an outreach message to Juniper's next chat turn "
    "start over 60d (36554s, n=238, measured 2026-10-16); same horizon-at-median rule as chat replies"
)

# Reading: 3600 s from the moment the read's durable run starts work (its first
# run.started event). Re-measured 2026-10-16 over 30 days of reading.turn runs on
# that clock: started -> completed p50 484 s, p90 1840 s, p99 3757 s (n=386). The
# horizon is the p90 rounded up to the hour: "a read finishes in the time Orion's
# own reads usually take". The first measurement (p90 2734 s) was taken from run
# creation, which counts the GPU queue wait; on 2026-10-16 that wait alone was
# 0.5 to 3.3 h, so 6 of 7 reads that produced were graded late. The queue wait is
# still recorded per run (durable-runs queue_wait_seconds); it is not the read.
READ_HORIZON_SEC = 3600.0
READ_BASIS = (
    "artifact_produced (stage1_completed with read evidence) by 3600s after the read's durable "
    "run starts work: p90 of reading.turn run.started->completed over 30d is 1840s "
    "(n=386, measured 2026-10-16), rounded up to the hour; GPU queue wait before the first start "
    "excluded (a retried read's re-queue still counts: the act is the seed, retries included)"
)


def _enabled() -> bool:
    try:
        from scripts.settings import settings

        return bool(getattr(settings, "HUB_ACT_LEDGER_ENABLED", True))
    except Exception:  # noqa: BLE001
        return True


async def publish_outreach_act(
    bus: Any,
    *,
    text: str,
    message_id: str,
    correlation_id: str,
    session_id: str | None,
    source_tag: str | None,
) -> bool:
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_opened_event, build_act
        from orion.grammar.publish import publish_grammar_event

        act = build_act(
            actor="hub.outreach",
            verb="ask" if "?" in (text or "") else "say",
            key=str(message_id),
            signal_id="juniper_replied",
            horizon_sec=OUTREACH_REPLY_HORIZON_SEC,
            basis=OUTREACH_REPLY_BASIS,
            object_ref="juniper",
            test_before=f"outreach:{source_tag or 'self'}",
        )
        event = act_opened_event(
            act, source_service="orion-hub", source_component="endogenous_outreach.act",
            correlation_id=str(correlation_id), session_id=session_id,
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("outreach_act_publish_failed message_id=%s error=%s", message_id, exc)
        return False


READ_ACTOR = "hub.world_pulse_read"


def _read_act(seed: Any, *, parent_act_id: str | None = None):
    from orion.grammar.acts import build_act
    from orion.grammar.output_used_families import act_signal_for

    return build_act(
        actor=READ_ACTOR,
        verb="look",
        key=str(getattr(seed, "seed_id", "")),
        **act_signal_for("look", READ_ACTOR, horizon_sec=READ_HORIZON_SEC, basis=READ_BASIS),
        object_ref=str(getattr(seed, "url", "") or "")[:500] or None,
        test_before=f"read_seed:{getattr(seed, 'seed_id', '')}",
        parent_act_id=parent_act_id,
    )


async def read_parent_act_id(conn: Any, seed: Any) -> str | None:
    """The act that asked for this read (issue #5590), or None. Two cases, each checked against the ledger:

    * a read that an earlier read led to (``parent_request_id``): that read's own act;
    * a read Orion asked for inside a curiosity run: the run's act. The seed holds the run id but not the run's line,
      so both lines' ids are looked up, and at most one is in the ledger. An urgent or in-process run opened no act.

    A read from a chat, the World Pulse or Juniper has no act named here."""
    from orion.grammar.acts import stable_act_id
    from orion.grammar.durable_run_acts import durable_run_act_id

    request = getattr(seed, "request", None)
    if request is None:
        return None
    if request.parent_request_id:
        parent_seed = await conn.fetchval(
            "SELECT seed_id FROM world_pulse_read_seed WHERE request_id = $1 AND duplicate_of IS NULL",
            request.parent_request_id)
        candidates = [stable_act_id(READ_ACTOR, "look", str(parent_seed))] if parent_seed else []
    elif request.invocation_context == "curiosity" and request.parent_run_id:
        candidates = [durable_run_act_id(f, request.parent_run_id) for f in ("curiosity_investigate", "self_inquiry")]
    else:
        candidates = []
    if not candidates:
        return None
    return await conn.fetchval("SELECT act_id FROM grammar_acts WHERE act_id = ANY($1::text[])", candidates)


def _seed_correlation(seed: Any) -> str | None:
    request = getattr(seed, "request", None)
    rid = getattr(request, "request_id", None)
    return str(rid) if rid else None


async def publish_read_opened(bus: Any, seed: Any, *, at: Any = None, parent_act_id: str | None = None) -> bool:
    """Open the seed's `look` act. ``at`` is when the read's work started (the
    writer sets opened_at and the horizon from it); None means now. The open alone
    carries ``parent_act_id``: the writer keeps it when the close arrives."""
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_opened_event
        from orion.grammar.publish import publish_grammar_event

        event = act_opened_event(
            _read_act(seed, parent_act_id=parent_act_id), source_service="orion-hub",
            source_component="world_pulse_read.act", correlation_id=_seed_correlation(seed), at=at,
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("read_act_open_failed seed=%s error=%s", getattr(seed, "seed_id", None), exc)
        return False


async def publish_read_closed(bus: Any, seed: Any, *, produced: bool, note: str = "") -> bool:
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_closed_event
        from orion.grammar.publish import publish_grammar_event

        event = act_closed_event(
            _read_act(seed), produced=produced, note=note,
            source_service="orion-hub", source_component="world_pulse_read.act",
            correlation_id=_seed_correlation(seed),
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("read_act_close_failed seed=%s error=%s", getattr(seed, "seed_id", None), exc)
        return False


# Play: 2400 s from the session start. Not measured yet (no session has run): it is the leisure
# runner's own enforced session cap, 1800 s (docs/superpowers/specs/2026-10-22-orion-plays-zelda-design.md
# section E, "Maximum 30 minutes per session"), plus 600 s for the end-of-session save state and the
# memory export that closes the act. (Until 2026-11-05 also the retired dispatch route's act horizon.)
PLAY_HORIZON_SEC = 2400.0
PLAY_BASIS = (
    "artifact_produced (a session summary with >= 1 real planner decision) by 2400s after the leisure "
    "session starts: the runner's 1800s session cap (spec 2026-10-22 section E) + 600s for the "
    "end-of-session save and memory export; not yet measured (no session has run)"
)


# Co-play: 2400 s from the handoff start. Same bound as leisure: a handoff grant is capped at 1800 s
# by orion-retro (services/orion-retro/app/contracts.py duration_seconds le=1800, default 60), plus
# 600 s for the session row and memory export that close the act. First live handoffs (2026-10-23,
# n=7) lasted 5 to 60 s, so the outcome is decided long before the horizon; the horizon only bounds
# a handoff whose watcher died (gateway restart) before export.
COPLAY_HORIZON_SEC = 2400.0
COPLAY_BASIS = (
    "artifact_produced (a co-play handoff summary with >= 1 real planner decision) by 2400s after the "
    "handoff starts: orion-retro's 1800s grant cap + 600s for the session row and memory export; "
    "first 7 live handoffs (2026-10-23) lasted 5-60s"
)
COPLAY_ACTOR = "hub.retro_coplay"


def _coplay_act(key: str, retro_session_id: str | None):
    from orion.grammar.acts import build_act
    from orion.grammar.output_used_families import act_signal_for

    return build_act(
        actor=COPLAY_ACTOR,
        verb="play",
        key=str(key),
        **act_signal_for("play", COPLAY_ACTOR, horizon_sec=COPLAY_HORIZON_SEC, basis=COPLAY_BASIS),
        object_ref=(f"retro_session:{retro_session_id}" if retro_session_id else None),
        test_before=f"retro_play_sessions:{key}",
    )


def coplay_turn_id(key: str) -> str:
    """The handoff's one correlation id, a stable UUID (the row key is not one). The play act, its
    shadow bid (want_id) and every planner call of the handoff carry it, so the act ledger charges
    the act the planner's GPU leases (fill_close_cost joins leases on the act's correlation id).
    Acts opened before 2026-10-29 carry the row key instead and stay uncharged."""
    from uuid import NAMESPACE_URL, uuid5

    return str(uuid5(NAMESPACE_URL, f"orion:retro_coplay:{key}"))


async def publish_coplay_opened(bus: Any, *, key: str, retro_session_id: str | None,
                                started_at: float | None = None) -> bool:
    """Open a co-play handoff's `play` act, stamped at the handoff start (epoch seconds)."""
    if bus is None or not key or not _enabled():
        return False
    try:
        from datetime import datetime, timezone

        from orion.grammar.acts import act_opened_event
        from orion.grammar.publish import publish_grammar_event

        at = datetime.fromtimestamp(float(started_at), tz=timezone.utc) if started_at is not None else None
        event = act_opened_event(
            _coplay_act(key, retro_session_id), source_service="orion-hub", source_component="retro_coplay.act",
            correlation_id=coplay_turn_id(key), at=at,
        )
        await publish_grammar_event(bus, event, source_name="orion-hub", correlation_id=UUID(coplay_turn_id(key)))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("coplay_act_open_failed key=%s error=%s", key, exc)
        return False


async def publish_coplay_closed(bus: Any, *, key: str, retro_session_id: str | None, produced: bool,
                                note: str = "") -> bool:
    if bus is None or not key or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_closed_event
        from orion.grammar.publish import publish_grammar_event

        event = act_closed_event(
            _coplay_act(key, retro_session_id), produced=produced, note=note,
            source_service="orion-hub", source_component="retro_coplay.act", correlation_id=coplay_turn_id(key),
        )
        await publish_grammar_event(bus, event, source_name="orion-hub", correlation_id=UUID(coplay_turn_id(key)))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("coplay_act_close_failed key=%s error=%s", key, exc)
        return False


# The leisure play act's key (grammar_acts.test_before) and the shadow want's object_ref. The prefix
# dates from the dispatch era (ladder retirement PR 1 moved the trigger into Hub, 2026-11-05) and is
# kept so every hub.retro_leisure act key has one shape.
PLAY_OBJECT_PREFIX = "retro_leisure_dispatch:"


def play_object_ref(act_id: str) -> str:
    return f"{PLAY_OBJECT_PREFIX}{act_id}"


def _play_act(dispatch_id: str, session_id: str | None):
    """``dispatch_id`` is the play act's id (a self-start id since 2026-11-05; the name is historic)."""
    from orion.grammar.acts import build_act
    from orion.grammar.output_used_families import act_signal_for

    return build_act(
        actor="hub.retro_leisure",
        verb="play",
        key=str(dispatch_id),
        **act_signal_for("play", "hub.retro_leisure", horizon_sec=PLAY_HORIZON_SEC, basis=PLAY_BASIS),
        object_ref=(f"retro_session:{session_id}" if session_id else None),
        test_before=play_object_ref(str(dispatch_id)),
    )


async def publish_play_opened(bus: Any, *, dispatch_id: str, session_id: str | None) -> bool:
    """Open the leisure session's `play` act, now (the session has just started)."""
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_opened_event
        from orion.grammar.publish import publish_grammar_event

        event = act_opened_event(
            _play_act(dispatch_id, session_id), source_service="orion-hub", source_component="retro_leisure.act",
            correlation_id=str(dispatch_id),
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("play_act_open_failed dispatch_id=%s error=%s", dispatch_id, exc)
        return False


async def publish_play_closed(bus: Any, *, dispatch_id: str, session_id: str | None, produced: bool,
                              note: str = "") -> bool:
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_closed_event
        from orion.grammar.publish import publish_grammar_event

        event = act_closed_event(
            _play_act(dispatch_id, session_id), produced=produced, note=note,
            source_service="orion-hub", source_component="retro_leisure.act",
            correlation_id=str(dispatch_id),
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("play_act_close_failed dispatch_id=%s error=%s", dispatch_id, exc)
        return False


# Look: Orion's look at a person's game screen (game company patch 2, 2026-11-18, spec section 3). Actor
# hub.retro_watch, verb look, object retro_sitting:<id>. Opened only after the market FUNDED the look (a refused
# bid opens no act); closed by scripts/retro_watch.py the moment the look ends: 1 when a note and its frame hashes
# were stored, 0 when the seat or the lane failed or the note was empty, "unclear" or a copy. The act's id and its
# correlation id are the want id, which the look's GPU hold and its model call also carry, so the ledger charges
# the act its own lease (fill_close_cost). 120 s: the hold waits at most 30 s for a seat and the call is bounded
# at 60 s (step 0: 5.6 s median on an idle lane), so a look that has not closed by then died with its process.
LOOK_HORIZON_SEC = 120.0
LOOK_BASIS = (
    "artifact_produced (a stored note with its frame hashes) by 120s after the funded bid: <= 30s seat wait + "
    "<= 60s model call (step 0 median 5.6s, 11 looks, idle lane, 2026-11-17); empty/unclear/copied notes are 0"
)
LOOK_ACTOR = "hub.retro_watch"


def _look_act(want_id: str, sitting_id: str):
    from orion.grammar.acts import build_act
    from orion.grammar.output_used_families import act_signal_for

    return build_act(
        actor=LOOK_ACTOR, verb="look", key=str(want_id),
        **act_signal_for("look", LOOK_ACTOR, horizon_sec=LOOK_HORIZON_SEC, basis=LOOK_BASIS),
        object_ref=f"retro_sitting:{sitting_id}", test_before=f"retro_watch_look:{want_id}",
    )


async def publish_look_opened(bus: Any, *, want_id: str, sitting_id: str) -> bool:
    """Open one look's act, now (its bid was just funded)."""
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_opened_event
        from orion.grammar.publish import publish_grammar_event

        event = act_opened_event(_look_act(want_id, sitting_id), source_service="orion-hub",
                                 source_component="retro_watch.act", correlation_id=str(want_id))
        await publish_grammar_event(bus, event, source_name="orion-hub", correlation_id=UUID(str(want_id)))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("look_act_open_failed want_id=%s error=%s", want_id, exc)
        return False


async def publish_look_closed(bus: Any, *, want_id: str, sitting_id: str, produced: bool, note: str = "",
                              ran: bool | None = None) -> bool:
    if bus is None or not _enabled():
        return False
    try:
        from orion.grammar.acts import act_closed_event
        from orion.grammar.publish import publish_grammar_event

        event = act_closed_event(_look_act(want_id, sitting_id), produced=produced, note=note[:500], ran=ran,
                                 source_service="orion-hub", source_component="retro_watch.act",
                                 correlation_id=str(want_id))
        await publish_grammar_event(bus, event, source_name="orion-hub", correlation_id=UUID(str(want_id)))
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("look_act_close_failed want_id=%s error=%s", want_id, exc)
        return False


# Line: Orion speaks to a person who plays (game company patch 3, 2026-11-18, spec section 4). Actor
# hub.retro_commentary, verb say, object retro_sitting:<id>. Published only on DELIVERY (a pass, a yield, no frames or
# a failed turn opens no act). The act's id and correlation id are the line id, which the line's GPU hold and want
# also carry.
#
# Patch 4 (2026-11-24): what JUNIPER made of the line is the family weight's engagement term (the "same record" as
# outreach: a juniper_replied act closed by the horizon resolver, orion/physiology/weights.py source (b)). So a line
# said while the page was told "Juniper" opens with signal juniper_replied and horizon LINE_ENGAGE_HORIZON_SEC, and
# the resolver grades it from her thumb or her reply within 2 min (orion/grammar/line_engagement.py). A line said to
# a guest, or with nobody stated, keeps patch 3's act: opened and closed in one step, produced 1 (it is no record of
# Juniper's engagement, so a guest's thumb never reaches the weight).
LINE_ACTOR = "hub.retro_commentary"
LINE_HORIZON_SEC = 60.0
LINE_BASIS = "artifact_produced (the line pushed to the game page and written to chat history) at delivery"
LINE_ENGAGE_BASIS = (
    "juniper_replied by 300s: Juniper's thumb on the line (up 1, down 0) or her reply within 120 s; graded by the "
    "horizon resolver (orion/grammar/line_engagement.py), spec 2026-11-16 section 4"
)


def _line_act(line_id: str, sitting_id: str, *, juniper: bool = False):
    from orion.grammar.acts import build_act
    from orion.grammar.output_used_families import act_signal_for
    from orion.grammar.line_engagement import LINE_ENGAGE_HORIZON_SEC

    # A line said to Juniper bets on her (juniper_replied); otherwise the act-open helper decides. This actor is
    # never listed in config/grammar/output_used_families.yaml: its guest / Juniper split in orion/self_monitor
    # is keyed on signal (SIGNAL_FACULTY_NAMES, RECEIPT_SPLITS).
    expect = (
        {"signal_id": "juniper_replied", "horizon_sec": LINE_ENGAGE_HORIZON_SEC, "basis": LINE_ENGAGE_BASIS}
        if juniper else act_signal_for("say", LINE_ACTOR, horizon_sec=LINE_HORIZON_SEC, basis=LINE_BASIS)
    )
    return build_act(
        actor=LINE_ACTOR, verb="say", key=str(line_id), **expect,
        object_ref=f"retro_sitting:{sitting_id}", test_before=f"retro_line:{line_id}",
    )


def line_act_id(line_id: str) -> str:
    """The ``say`` act a delivered line opens (``_line_act``), for the line's cites (#5591)."""
    from orion.grammar.acts import stable_act_id

    return stable_act_id(LINE_ACTOR, "say", str(line_id))


async def publish_line_said(bus: Any, *, line_id: str, sitting_id: str, text: str = "",
                            player_stated: str | None = None) -> bool:
    """One delivered line's act. Juniper stated: opened only (the resolver grades her engagement at the horizon).
    Otherwise opened and closed in one step (produced 1). Best-effort: False when not published."""
    if bus is None or not _enabled():
        return False
    juniper = str(player_stated or "") == "juniper"
    try:
        from orion.grammar.acts import act_closed_event, act_opened_event
        from orion.grammar.publish import publish_grammar_event

        act = _line_act(line_id, sitting_id, juniper=juniper)
        corr = UUID(str(line_id))
        opened = act_opened_event(act, source_service="orion-hub", source_component="retro_commentary.act",
                                  correlation_id=str(line_id))
        await publish_grammar_event(bus, opened, source_name="orion-hub", correlation_id=corr)
        if juniper:
            return True
        closed = act_closed_event(act, produced=True, note=f"line delivered: {' '.join(str(text).split())}"[:500],
                                  source_service="orion-hub", source_component="retro_commentary.act",
                                  correlation_id=str(line_id))
        await publish_grammar_event(bus, closed, source_name="orion-hub", correlation_id=corr)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("line_act_failed line_id=%s error=%s", line_id, exc)
        return False
