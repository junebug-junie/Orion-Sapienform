"""One pure adapter per source kind: a row dict in, a ``TemporalSelfEventV1`` (or None) out.

The patch-3 driver reads rows; this module only shapes them. Each adapter states its
occurrence-time column and its cast (see ``day.py``), its subject ref, and why a row is
dropped. Nothing here copies model prose: labels are the row's own short label or "".

Source drift found live on 2026-10-10 (recorded in the PR report):

* ``reverie_visual_attempt.outcome`` adds ``abandoned`` (31 rows in 30 days, the only
  deferral word in the last 7) to the spec's ``deferred_thermal`` / ``deferred_resource`` /
  ``failed``. Any non-``produced`` outcome is a constraint, kept in the source's own word.
* (Retired 2026-11-24: the reverie_chain and expectation_verdict adapters went with the narration
  reverie. A reverie is now one ``reverie_question`` row, an experience only.)
* Curiosity attention rows carry a uuid5 ``correlation_id`` that matches no ``run_id``
  (0 of 41 over 3 days), so they bind to curiosity arcs by time, labelled co-occurrence.
* ``vision_events.entities`` is non-empty on 74 of 1,806 room rows in 7 days; rows with no
  entities carry no percept and are not emitted.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import date, datetime, timedelta
from typing import Any, Callable, Iterable, Mapping
from zoneinfo import ZoneInfo

from orion.curiosity.returned_bets import RETURNED_BETS_ESTIMATOR
from orion.embodiment.roam.house_map_result import HOUSE_MAP_ESTIMATOR
from orion.dream.correlation import cycle_correlation_id
from orion.embodiment.body_motion_table import words_for_speeds
from orion.embodiment.roam.experience import roam_label, roam_summary
from orion.fcc.feeling_hook import run_label
from orion.pursuit.words import PURSUIT_WORDS_NOTES
from orion.regulation.arousal import strain_causes
from orion.retro.sitting import SITTING_SUBJECT_PREFIX, who_words
from orion.schemas.introspect import PICTURE_ORIGINS
from orion.schemas.orion_want import UNKNOWN_PERSON_REF
from orion.schemas.said import GAME_GUEST_SOURCE, SPEAKER_ORION, speaker_is_juniper
from orion.schemas.temporal_self import LABEL_MAX, NOW_LABEL_MAX, TemporalSelfEventV1
from orion.temporal_self.attach_states import ATTACH_STATES
from orion.temporal_self.day import DEFAULT_TZ, as_utc, day_id_for
from orion.vision.motion_story_gate import gate_passed, tally_from_counts

Row = Mapping[str, Any]

# Same predicate as services/orion-cortex-exec/app/admission_cue.py:85-97 (WAIT_THRESHOLD_MS).
GPU_WAIT_THRESHOLD_MS = 500.0
METACOG_SEVERITIES = frozenset({"degraded", "critical"})
ROOM_STREAMS = frozenset({"cam0", "carbon"})
_log = logging.getLogger(__name__)

# A real state word is one or two short lowercase words (live, repost_refused). Anything
# else in the state field may be prose, so a drop logs only its length, never its text.
_STATE_WORD_SHAPE = re.compile(r"[a-z]+(?:_[a-z]+)?")


def _state_for_log(state: str) -> str:
    if len(state) <= 16 and _STATE_WORD_SHAPE.fullmatch(state):
        return repr(state)
    return f"<not a word, {len(state)} chars>"


def clip(text: Any, limit: int = LABEL_MAX) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _json(value: Any) -> Any:
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _event(
    *,
    kind: str,
    table: str,
    ref: Any,
    at: datetime | str | None,
    tz_name: str,
    ended: datetime | str | None = None,
    **fields: Any,
) -> TemporalSelfEventV1 | None:
    occurred = as_utc(at)
    if occurred is None or ref in (None, ""):
        return None
    end = as_utc(ended)
    if end is not None and end < occurred:
        end = occurred
    return TemporalSelfEventV1(
        event_id=f"{kind}:{ref}",
        day_id=day_id_for(occurred, tz_name),
        occurred_at=occurred,
        ended_at=end,
        source_kind=kind,  # type: ignore[arg-type]
        source_table=table,
        source_ref=str(ref),
        **fields,
    )


# chat_history_log.source of a guest's typed turn on the game page (orion-hub, game company patch 3).
RETRO_GUEST_SOURCE = GAME_GUEST_SOURCE


def _speaker(row: Row) -> str:
    """Who wrote the row, from flags only (the driver selects booleans, never the text).

    Juniper's turn has a non-empty prompt (the same rule as
    scripts/analysis/measure_arousal_replay.py). Orion's outreach has no prompt and
    ``client_meta.unsolicited`` true. Live 10-09: all four rows on the session that looked
    like a conversation were unsolicited outreach with no reply.

    A guest's message from the game page (game company patch 3, spec rev 4 section 5) has a
    prompt too, on Juniper's own session: its row's ``source`` is ``retro_guest`` (Hub sets it
    server side). It is ``guest``, never ``juniper``. Each row keeps the source it was sent with,
    so a flip to "Juniper is playing" mid-sitting makes only the later rows hers.

    A row whose ``speaker`` names somebody else is ``guest`` too: a person, not known to be her.
    """
    has_prompt = row.get("has_prompt")
    if has_prompt is None:
        has_prompt = bool(str(row.get("prompt") or "").strip())
    meta = _json(row.get("client_meta")) or {}
    unsolicited = row.get("unsolicited")
    if unsolicited is None:
        unsolicited = bool(meta.get("unsolicited")) if isinstance(meta, dict) else False
    if has_prompt:
        if row.get("speaker") == SPEAKER_ORION:
            return "orion"
        return "juniper" if speaker_is_juniper(row.get("speaker")) and row.get("source") != RETRO_GUEST_SOURCE else "guest"
    return "orion_outreach" if unsolicited else "orion"


# Words the outreach sender writes on client_meta.attach.state (owned by
# orion.temporal_self.attach_states). Anything else is prose and stays out of the
# experience payload.


def _attach_record(row: Row) -> dict[str, str] | None:
    """The picture hash and a state word from ``client_meta.attach``. Never the caption.

    A chat_turn stays text-free. A sha that is not 64 hex, or a state outside
    ``ATTACH_STATES``, is dropped rather than copied into the experience payload.
    """
    raw = _json(row.get("attach"))
    if not isinstance(raw, dict):
        return None
    sha = raw.get("sha256")
    state = raw.get("state")
    if not isinstance(sha, str) or not isinstance(state, str):
        return None
    sha = sha.strip().lower()
    state = state.strip().lower()
    # A drop is logged with the state word, never the caption, so a sender that writes a
    # new word shows up here instead of the picture vanishing from the chronicle.
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        _log.warning("chat_turn attach dropped: sha256 is not 64 hex (state=%s) row=%s", _state_for_log(state), row.get("id"))
        return None
    if state not in ATTACH_STATES:
        _log.warning("chat_turn attach dropped: unknown state word %s row=%s", _state_for_log(state), row.get("id"))
        return None
    return {"sha256": sha, "state": state}


MAX_SHOWN_PICTURES = 4


def _shown_to_juniper(row: Row) -> list[dict[str, str]]:
    """The hashes of the pictures Orion put on this message, which it carried to Juniper (``client_meta.attachments``).

    Only an origin in ``PICTURE_ORIGINS`` with a 64-hex sha counts, in order, once each, at most
    ``MAX_SHOWN_PICTURES``. Juniper's own uploads carry no such origin and never appear. The
    caption stays out: a chat_turn is text-free. The row says the message carried the picture. It
    does not say that her browser drew it, or that she looked.
    """
    raw = _json(row.get("attachments"))
    out: list[dict[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("origin") not in PICTURE_ORIGINS:
            continue
        sha = item.get("sha256")
        sha = sha.strip().lower() if isinstance(sha, str) else ""
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            _log.warning("chat_turn shown picture dropped: sha256 is not 64 hex row=%s", row.get("id"))
            continue
        if {"sha256": sha} not in out:
            out.append({"sha256": sha})
    if len(out) > MAX_SHOWN_PICTURES:
        _log.warning("chat_turn shown pictures cut from %d to %d row=%s", len(out), MAX_SHOWN_PICTURES, row.get("id"))
    return out[:MAX_SHOWN_PICTURES]


def chat_turn(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """chat_history_log. Time: created_at (naive UTC). No text copied.

    Subject: session_id, for Juniper's turns only (another person's turn is not hers). Orion's own rows (outreach, journal
    replies with no prompt) carry the session in ``related_refs`` and no subject, so they
    bind by time as context and never open or extend a conversation (danger mode 9: Orion's
    outreach must not read as Juniper speaking).

    When the row carries ``attach``, the payload gains ``{"sha256", "state"}`` only. The
    caption stays out. A row with no attach (every row before daydream outreach) keeps
    the payload it has today.

    ``shown_to_juniper`` is ``[{"sha256"}]``: the pictures Orion put on this message for her. ``attach``
    is the other fact, whether *Orion* was shown the picture on that turn. A row with no
    ``shown_to_juniper`` means NOT RECORDED, never "she got no picture": Hub has
    written ``client_meta.attachments`` since PR #5725 went live (2026-12-23 03:19Z). Her page drew no
    daydream picture before that, so there is nothing to back-fill.
    """
    session = row.get("session_id") or None
    speaker = _speaker(row)
    payload: dict[str, Any] = {"source": row.get("source"), "speaker": speaker}
    attach = _attach_record(row)
    if attach is not None:
        payload["attach"] = attach
    shown = _shown_to_juniper(row)
    if shown:
        payload["shown_to_juniper"] = shown
    return _event(
        kind="chat_turn", table="chat_history_log", ref=row.get("id"), at=row.get("created_at"),
        tz_name=tz_name, correlation_id=row.get("correlation_id") or None,
        subject_ref=session if speaker == "juniper" else None,
        related_refs=[str(session)] if session else [],
        privacy_class="juniper_chat", payload=payload,
    )


AUTOPILOT_ENDS = {"answered": "and the turn answered", "stopped": "and Juniper stopped the turn before a reply",
                  "failed": "and the turn failed with no reply", "declined": "and Orion declined",
                  "deferred": "and Orion put the turn off",
                  "dropped": "and the message never got a turn"}
# Nobody saw the end and no row says it: Hub concluded it, and the time is that of the conclusion.
AUTOPILOT_NO_END = "and no reply and no end of the turn was found, as Hub noted at this time"
AUTOPILOT_LEFT = {"open": " and left something of the quick ack unsettled, as the check at the turn's end judged",
                  "unseen": " and was written without knowing of the quick ack"}


def autopilot_turn(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """chat_autopilot_line, one event per chat message of Juniper's that got a line on autopilot: how many lines, how its turn ended,
    and whether the reply settled the quick ack. Time: when the turn ended, or when Hub concluded it (end_inferred). No words of any line, and none of Juniper's.

    A turn that died has no chat row, so this is its only trace here. An end can be corrected: a reply saved after its turn was
    marked failed. Then the same row is offered again and the store rewrites its words (_REVISED)."""
    end, acks, mutters = row.get("turn_end"), int(row.get("acks") or 0), int(row.get("mutters") or 0)
    if end not in AUTOPILOT_ENDS or acks + mutters < 1:
        return None
    said = " and ".join(p for p in ("a quick ack" if acks else "", f"{mutters} mutter{'s' if mutters > 1 else ''}" if mutters else "") if p)
    left = AUTOPILOT_LEFT.get(row.get("settled") or "", "")
    how = AUTOPILOT_NO_END if row.get("end_inferred") else AUTOPILOT_ENDS[end]
    return _event(
        kind="autopilot_turn", table="chat_autopilot_line", ref=row.get("message_id"), at=row.get("ended_at"), tz_name=tz_name,
        correlation_id=row.get("message_id") or None, subject_ref=None,
        related_refs=[str(row["session_id"])] if row.get("session_id") else [], privacy_class="juniper_chat",
        label=f"on autopilot beside a chat turn: {said}, {how}{left}",
        payload={"acks": acks, "mutters": mutters, "turn_end": end, "end_inferred": bool(row.get("end_inferred")), "settled": row.get("settled")})


def curiosity_run(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """curiosity_offer_decisions joined to curiosity_run_outcomes on run_id.

    Emitted only once ``completed_at`` exists, so the arc is born with its interval.
    Time: turn_started_at, else decided_at. Subject: run_id. related_refs: offered prior ids.
    """
    if row.get("completed_at") is None:
        return None
    offered = _json(row.get("offered")) or []
    priors = sorted({str(o.get("prior_id")) for o in offered if isinstance(o, dict) and o.get("prior_id")})
    return _event(
        kind="curiosity_run", table="curiosity_run_outcomes", ref=row.get("run_id"),
        at=row.get("turn_started_at") or row.get("decided_at"), ended=row.get("completed_at"),
        tz_name=tz_name, subject_ref=str(row.get("run_id")), related_refs=priors,
        payload={k: row.get(k) for k in ("turn_ok", "n_tested", "n_moved", "n_formed", "arm")},
    )


def visual_run(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """reverie_visual_chain (created_at is stamped at the END of the run) joined to the
    attempt whose result_json.chain_id matches (``row['attempt_started_at']``,
    ``row['thermal_state']``, ``row['act_correlation_id']`` from stage_json). Time: attempt
    start, else a point at created_at. ``act_correlation_id`` is the painting act's id
    (issue #4317) so output_used path (a) can join."""
    end = row.get("created_at")
    return _event(
        kind="visual_run", table="reverie_visual_chain", ref=row.get("chain_id"),
        at=row.get("attempt_started_at") or end, ended=end, tz_name=tz_name,
        subject_ref=str(row.get("chain_id")), label=clip(row.get("theme_key")),
        correlation_id=row.get("act_correlation_id") or None,
        payload={"terminal_reason": row.get("terminal_reason"),
                 "thermal_state": row.get("thermal_state")},
    )


def visual_deferral(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """reverie_visual_attempt with any outcome other than ``produced``. Time: started_at."""
    outcome = row.get("outcome")
    if not outcome or outcome == "produced":
        return None
    result = _json(row.get("result_json")) or {}
    detail = result.get("detail") if isinstance(result.get("detail"), dict) else {}
    return _event(
        kind="visual_deferral", table="reverie_visual_attempt", ref=row.get("attempt_id"),
        at=row.get("started_at"), tz_name=tz_name, verdict=str(outcome),
        payload={"reason": result.get("reason"), "thermal_state": detail.get("state"),
                 "refused": result.get("refused")},
    )


def gpu_wait(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """gpu_pool_events: Orion's own background lease that waited >= 500 ms or was never
    served -- the admission cue's deferral predicate, exactly. Time: generated_at."""
    if str(row.get("holder") or "").startswith("http:") or row.get("priority") != "background":
        return None
    event = row.get("event")
    waited = row.get("waited_ms")
    if not (event == "unavailable" or (event == "granted" and waited is not None and waited >= GPU_WAIT_THRESHOLD_MS)):
        return None
    return _event(
        kind="gpu_wait", table="gpu_pool_events", ref=row.get("event_id"), at=row.get("generated_at"),
        tz_name=tz_name, verdict=str(event), correlation_id=row.get("turn_correlation_id") or None,
        payload={"waited_ms": waited, "holder": row.get("holder"), "work_class": row.get("work_class")},
    )


def dream_cycle(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """dream_cycle, completed only. Time: started_at .. ended_at. Subject: cycle_id.

    ``correlation_id`` matches the dream.cycle act (orion.dream.correlation.cycle_correlation_id;
    issue #4317)."""
    if row.get("status") != "completed" or row.get("ended_at") is None:
        return None
    pressure = (_json(row.get("cycle_json")) or {}).get("pressure") or {}
    cycle_id = row.get("cycle_id")
    return _event(
        kind="dream_cycle", table="dream_cycle", ref=cycle_id, at=row.get("started_at"),
        ended=row.get("ended_at"), tz_name=tz_name, subject_ref=str(cycle_id),
        label=clip(row.get("trigger")),
        correlation_id=cycle_correlation_id(str(cycle_id)) if cycle_id else None,
        payload={"pressure": row.get("pressure"), "replay_count": row.get("replay_count"),
                 "hypothesis_count": row.get("hypothesis_count"),
                 "covered_since": pressure.get("since") if isinstance(pressure, dict) else None},
    )


def dream_hypothesis(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """dream_hypothesis. Time: created_at. Attaches to its sleep arc by cycle_id, never by
    time. ``claim``/``why`` are model prose and are not copied.

    ``correlation_id`` is the parent sleep's act id (issue #4317) so a cite of the hypothesis
    can grade the dream.cycle act on output_used path (a)."""
    cycle_id = row.get("cycle_id")
    return _event(
        kind="dream_hypothesis", table="dream_hypothesis", ref=row.get("hypothesis_id"),
        at=row.get("created_at"), tz_name=tz_name, related_refs=[str(cycle_id)] if cycle_id else [],
        correlation_id=cycle_correlation_id(str(cycle_id)) if cycle_id else None,
        payload={"arm": row.get("arm"),
                 "expires_at": _iso(row.get("expires_at")), "offered_at": _iso(row.get("offered_at")),
                 "offered_run_id": row.get("offered_run_id")},
    )


# Act rows only (2026-11-07, ladder retirement PR 6): the act ledger's ``act:<verb>`` rows and the
# cooling world act's ``self_regulate`` rows. The retired dispatch ladder's own kinds (summarize,
# maintain, inspect) are dropped here too, not only in the live SQL
# (services/orion-durable-runs/app/temporal_self_sources.py), so the pure replay over stored
# fixtures and the live chronicle read the same events.
def _surprise_kind(row: Row) -> dict:
    """The act close's ``surprise_kind`` ('surprisal' | 'kl'; grammar_acts / substrate_action_outcomes, shared bet
    primitives B0) when the row has one. Absent on older rows: a reader reads absent as 'kl'
    (orion.prime.hunger.is_outcome_surprisal), so payloads of rows written before the column stay byte-identical."""
    kind = row.get("surprise_kind")
    return {"surprise_kind": str(kind)} if kind else {}


def is_act_outcome_kind(dispatch_kind: object) -> bool:
    kind = str(dispatch_kind or "")
    return kind.startswith("act:") or kind == "self_regulate"


def action_outcome(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """substrate_action_outcomes. Time: observed_at, else created_at. Verdict: claim_upheld.
    Act rows only (``is_act_outcome_kind``)."""
    if not is_act_outcome_kind(row.get("dispatch_kind")):
        return None
    upheld = row.get("claim_upheld")
    word = "null" if upheld is None else ("true" if upheld else "false")
    return _event(
        kind="action_outcome", table="substrate_action_outcomes", ref=row.get("id"),
        at=row.get("observed_at") or row.get("created_at"), tz_name=tz_name,
        verdict=f"claim_upheld={word}",
        payload={"dispatch_kind": row.get("dispatch_kind"), "target_id": row.get("target_id"),
                 "prediction_error": row.get("prediction_error"),
                 # Which act this grade belongs to (Orion's review of #4086, question 3): an act row's dispatch_id
                 # is its grammar_acts.act_id (live 12-01: 942 of 942 in 3 days), so a wake on this row can be
                 # looked up. Only when the read selected them (older fixtures do not).
                 **({"act_id": row.get("dispatch_id")}
                    if row.get("dispatch_id") and str(row.get("dispatch_kind") or "").startswith("act:") else {}),
                 **({"signal_id": row.get("signal_id")} if row.get("signal_id") else {}),
                 # How many closes the act ledger's pooled estimate rests on after this one (Orion's review of
                 # #4103, question 5): the now's label names the chance's basis. Only when the read selected it.
                 **({"posterior_n": int(row["posterior_n"])} if row.get("posterior_n") is not None
                    and str(row.get("dispatch_kind") or "").startswith("act:") else {}),
                 # An outreach act's chance is Juniper's usual reply rate for that hour, stored as the row's baseline
                 # (orion/grammar/reply_base_rate.py; Jeffreys-smoothed, never 0). Every other act row stores 0.
                 **({"base_rate": float(row["baseline"])} if _finite(row.get("baseline"))
                    and str(row.get("dispatch_kind") or "").startswith("act:") else {}),
                 # Orion's now (integration patch 1): the row's own surprisal, for temporal_self_event
                 # .surprise_nats and the prediction organ's salience. Absent on rows read before it.
                 **({"surprise_nats": _finite(row.get("surprise_nats"))} if "surprise_nats" in row else {}),
                 **_surprise_kind(row)},
    )


def metacog_observation(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """orion_metacog (degraded / critical only) left-joined to metacog_trigger on
    correlation_id. Time: the trigger's naive-UTC ``trigger_timestamp`` when joined, else the
    TEXT ``timestamp`` of the metacog row. ``summary``/``mantra`` are LLM prose: not copied."""
    if row.get("severity") not in METACOG_SEVERITIES:
        return None
    return _event(
        kind="metacog_observation", table="orion_metacog", ref=row.get("id"),
        at=row.get("trigger_timestamp") or row.get("timestamp"), tz_name=tz_name,
        verdict=str(row["severity"]), correlation_id=row.get("correlation_id") or None,
        payload={"trigger_kind": row.get("trigger_kind")},
    )


def consolidation_window_close(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """memory_consolidation_windows once closed. Time: closed_at. Binds to the conversation
    arc whose turns it holds, by correlation id. Context only, never closes the arc: windows
    close when the *next* turn arrives, so treating them as authority would split a live
    conversation."""
    if row.get("closed_at") is None:
        return None
    turns = _json(row.get("turn_correlation_ids")) or []
    # Live rows hold one object per turn (correlation_id, prompt, response, ...), not bare ids: str() of one put a
    # whole chat turn into a ref (7.5k chars in Prime's frame, #4752 measurement). Keep the id only.
    ids = (t.get("correlation_id") if isinstance(t, dict) else t for t in turns)
    return _event(
        kind="consolidation_window_close", table="memory_consolidation_windows",
        ref=row.get("memory_window_id"), at=row.get("closed_at"), tz_name=tz_name,
        related_refs=sorted({str(t) for t in ids if t and not isinstance(t, (dict, list))}),
        payload={"close_reason": row.get("close_reason"), "source_platform": row.get("source_platform")},
    )


def attention_row(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """substrate_attention_schema. Time: generated_at. Never a subject (attended_id is a text
    hash); folds into per-arc lane counts and reason words. Labels are not copied."""
    return _event(
        kind="attention_row", table="substrate_attention_schema", ref=row.get("entry_id"),
        at=row.get("generated_at"), tz_name=tz_name, correlation_id=row.get("correlation_id") or None,
        payload={"process": row.get("process"), "reason": row.get("attention_reason")},
    )


# Types whose chat-raised rows were all read and were all Juniper's topics, mostly reworded (104 rows in 60 days, read
# 2026-12-23, PR #5842). Any other type, a new one too, needs its phrase in her message. "other" is also what the
# situation detector writes for the chat frame; none of its labels was in the 104.
CHAT_LOOP_TYPES = frozenset({"activity", "belief", "other", "person", "place", "plan"})


def attention_loop_raised(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """attention_salience_trace, scope='chat', and only when its correlation_id resolves to a
    real chat turn (``row['chat_turn']``: the driver's EXISTS against chat_history_log).

    Live 10-09: one chat-scope loop got 381 traces, each with a distinct correlation_id,
    across all 24 hours, and only 6 resolved to a chat turn. The rest are the scorer
    re-emitting on its own cadence; counting them would make concern dwell measure the
    scorer, not Juniper raising the loop. Subject: loop_id. The label is cut from
    Juniper's turn text, so it is marked juniper_chat (outward boundary only).

    A chat turn can also select a loop from Orion's own insides: one sensor name from their concept store was 1,061 of
    about 1,190 chat raises in 60 days (2026-12-23). The trace does not say where a loop came from, so a type outside
    CHAT_LOOP_TYPES keeps its words only when Juniper's message holds them; otherwise it stays an id."""
    if row.get("scope") != "chat" or not row.get("loop_id") or not row.get("chat_turn"):
        return None
    hers = row.get("target_type") in CHAT_LOOP_TYPES or row.get("words_in_prompt")
    return _event(
        kind="attention_loop_raised", table="attention_salience_trace", ref=row.get("trace_id"),
        at=row.get("created_at"), tz_name=tz_name, subject_ref=str(row["loop_id"]),
        correlation_id=row.get("correlation_id") or None, label=clip(row.get("description")) if hers else "",
        privacy_class="juniper_chat",
    )


def attention_loop_verdict(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """attention_loop_outcome. Time: created_at (for decayed_unattended, when the digest ran,
    not when silence began). Subject: loop_id. Verdict: the row's own word."""
    if not row.get("loop_id"):
        return None
    return _event(
        kind="attention_loop_verdict", table="attention_loop_outcome", ref=row.get("outcome_id"),
        at=row.get("created_at"), tz_name=tz_name, subject_ref=str(row["loop_id"]),
        verdict=str(row.get("verdict") or ""), payload={"actor": row.get("actor")},
    )


def field_dominance_run(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """field_dominance_run (seam S2, live since 10-09). Time: started_at .. ended_at.
    Subject: target_id."""
    return _event(
        kind="field_dominance_run", table="field_dominance_run", ref=row.get("run_id"),
        at=row.get("started_at"), ended=row.get("ended_at"), tz_name=tz_name,
        subject_ref=str(row.get("target_id")), label=clip(row.get("target_id")),
        payload={"tick_count": row.get("tick_count"), "min_streak_at_run": row.get("min_streak_at_run"),
                 "target_kind": row.get("target_kind"), "left_censored": bool(row.get("left_censored"))},
    )


def vision_percept(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """vision_events from a room stream (or NULL stream_id), with entities. Time: created_at
    (write time; no observation time exists). event_type and entities only, never narrative."""
    stream = row.get("stream_id")
    if stream is not None and stream not in ROOM_STREAMS:
        return None
    entities = sorted({clip(e, 64) for e in (_json(row.get("entities")) or []) if e})
    if not entities:
        return None
    return _event(
        kind="vision_percept", table="vision_events", ref=row.get("event_id"), at=row.get("created_at"),
        tz_name=tz_name, payload={"event_type": row.get("event_type"), "entities": entities},
    )


def memory_episode(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """episode_memory. Time: occurred_at, the moment the memory is about. Available at created_at
    (``payload.available_at``): the row is distilled hours later, and the reducer folds it then (#3400).
    episode_id and purpose only; statement is prose. A memory of a question card has no episode, so no related ref.

    ``correlation_id`` is the parent ``dream.cycle`` act when ``channel='dream'`` and SourceQuery joined
    ``grammar_acts`` on ``durable_run:<run_id>`` (issue #4514). Chat distill has no act — stays NULL."""
    return _event(
        kind="memory_episode", table="episode_memory", ref=row.get("memory_id"),
        at=row.get("occurred_at"), tz_name=tz_name, related_refs=[str(row["episode_id"])] if row.get("episode_id") else [],
        correlation_id=row.get("act_correlation_id") or None,
        payload={"purpose": row.get("purpose"), **_available_payload(row.get("created_at"))},
    )


PRESENCE_STATES = frozenset({"present", "recent", "absent", "unknown"})


def presence_transition(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """vision_presence_transition (seam S1), room streams only (a walkway camera seeing a
    passer-by is not company). Time: occurred_at (the state machine's own state_since; for
    ``unknown``, the last observation). Subject: presence_id. Verdict: to_state.

    The label is the enrolled identity label and is copied ONLY when ``identity_confirmed``: an
    unconfirmed guess never reaches the chronology. ``from_state`` NULL marks the producer's first
    row after a restart."""
    stream = row.get("presence_id")
    to_state = row.get("to_state")
    if stream not in ROOM_STREAMS or to_state not in PRESENCE_STATES:
        return None
    confirmed = bool(row.get("identity_confirmed")) and bool(str(row.get("label") or "").strip())
    return _event(
        kind="presence_transition", table="vision_presence_transition", ref=row.get("transition_id"),
        at=row.get("occurred_at"), tz_name=tz_name, subject_ref=str(stream),
        label=clip(row.get("label")) if confirmed else "", verdict=str(to_state),
        payload={"from_state": row.get("from_state"), "to_state": to_state, "identity_confirmed": confirmed},
    )


AROUSAL_LEVELS = frozenset({"engaged", "idle", "strained", "unknown"})
AROUSAL_EVENT_PREFIX = "arousal_transition:"


def arousal_transition(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows the regulation step wrote itself (``source_table='regulation'``,
    ``services/orion-durable-runs/app/regulation_store.py``): one per level change, plus one per
    strain cause that joins an episode already strained. Time: occurred_at. Subject:
    ``orion:arousal``. Verdict: the new level.

    The event keeps the row's OWN ``event_id``. The chronicle stores every event it folds in that
    same table: a new id would make each fold insert a copy that the next read folds again.

    ``since`` is the reading's episode start (when the level was entered); ``causes`` are the
    strain causes in the reading (``orion.regulation.arousal.STRAIN_CAUSES``)."""
    event_id = str(row.get("event_id") or "")
    payload = _json(row.get("payload_json")) or {}
    if not event_id.startswith(AROUSAL_EVENT_PREFIX) or not isinstance(payload, dict):
        return None
    to_level = payload.get("to")
    reading = payload.get("reading") if isinstance(payload.get("reading"), dict) else {}
    if to_level not in AROUSAL_LEVELS:
        return None
    return _event(
        kind="arousal_transition", table="regulation", ref=event_id[len(AROUSAL_EVENT_PREFIX):],
        at=row.get("occurred_at"), tz_name=tz_name, subject_ref="orion:arousal", label=str(to_level),
        verdict=str(to_level),
        payload={
            "from": payload.get("from"), "to": to_level, "since": _iso(reading.get("since")),
            "causes": strain_causes(reading.get("reasons") or []),
            "cabinet_temp_c": reading.get("cabinet_temp_c"), "gpu_queue_depth": reading.get("gpu_queue_depth"),
            # The previous reading was too old to carry (an outage): what happened in the gap is unseen.
            "gap": "prev_dropped:gap" in (reading.get("reasons") or []),
        },
    )


BODY_BINDING_EVENT_PREFIX = "body_binding:"
BODY_BINDING_ROWS = frozenset({"onset", "change", "keepalive", "release"})
BODY_BOUND_STATES = frozenset({"binding", "exogenous_bind", "stuck_at_ceiling"})
BODY_SUBJECT_PREFIX = "orion:body:"


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def body_binding(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows the physiology node wrote itself (``source_kind='body_binding'``,
    ``source_table='physiology'``, ``services/orion-durable-runs/app/body_binding.py``): one per
    onset, bound-state change, keepalive and release of one body-economy constraint whose price
    binds. Time: occurred_at (when the row was written). Subject: ``orion:body:<constraint>``.
    Verdict: the row kind.

    The event keeps the row's OWN ``event_id``. The chronicle stores every event it folds in that
    same table: a new id would make each fold insert a copy that the next read folds again."""
    event_id = str(row.get("event_id") or "")
    payload = _json(row.get("payload_json")) or {}
    if not event_id.startswith(BODY_BINDING_EVENT_PREFIX) or not isinstance(payload, dict):
        return None
    kind, constraint = payload.get("row"), payload.get("constraint")
    if kind not in BODY_BINDING_ROWS or not isinstance(constraint, str) or not constraint:
        return None
    state = payload.get("bind_state")
    if kind != "release" and state not in BODY_BOUND_STATES:
        return None
    began = _iso(payload.get("began_at"))
    if began is None:
        return None
    return _event(
        kind="body_binding", table="physiology", ref=event_id[len(BODY_BINDING_EVENT_PREFIX):],
        at=row.get("occurred_at"), tz_name=tz_name, subject_ref=f"{BODY_SUBJECT_PREFIX}{constraint}",
        label=constraint[:LABEL_MAX], verdict=str(kind),
        payload={
            "row": kind, "constraint": constraint, "bind_state": state, "began_at": began,
            "slack_since": _iso(payload.get("slack_since")),
            "unit": payload.get("unit") if isinstance(payload.get("unit"), str) else None,
            "level": _num(payload.get("level")), "line": _num(payload.get("line")),
            "price": _num(payload.get("price")), "ceiling": _num(payload.get("ceiling")),
            "self_spent": bool(payload.get("self_spent")), "after_gap": bool(payload.get("after_gap")),
            "why": str(payload.get("why") or "")[:LABEL_MAX],
        },
    )


FACULTY_STATUSES = frozenset({"reliable", "unreliable", "broken", "miscalibrated", "unknown"})
FACULTY_EVENT_PREFIX = "faculty_status_changed:"


def faculty_status_changed(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows the self_monitor node wrote itself (``source_table='self_monitor'``,
    ``orion/self_monitor/host.py`` ``event_row``): one per held faculty status change, plus a keepalive
    every 12 h while a notable status holds and one row when a notable faculty leaves the window.
    Time: occurred_at. Subject: ``faculty:<name>``. Verdict: the new status.

    Keeps the row's OWN ``event_id`` (the chronicle stores folded events in that same table, see
    ``arousal_transition``). ``since`` is when the held status began."""
    event_id = str(row.get("event_id") or "")
    payload = _json(row.get("payload_json")) or {}
    if not event_id.startswith(FACULTY_EVENT_PREFIX) or not isinstance(payload, dict):
        return None
    faculty = str(payload.get("faculty") or "").strip()
    to_status = payload.get("to")
    if not faculty or to_status not in FACULTY_STATUSES:
        return None
    return _event(
        kind="faculty_status_changed", table="self_monitor", ref=event_id[len(FACULTY_EVENT_PREFIX):],
        at=row.get("occurred_at"), tz_name=tz_name, subject_ref=f"faculty:{faculty}", label=clip(faculty),
        verdict=str(to_status),
        payload={
            "faculty": faculty, "from": payload.get("from"), "to": to_status, "since": _iso(payload.get("since")),
            "keepalive": bool(payload.get("keepalive")), "dropped": bool(payload.get("dropped")),
            "reasons": [clip(r, 120) for r in (payload.get("reasons") or [])][:4],
        },
    )


def retro_play_label(row: Row) -> str:
    """A short, deterministic phrase for one session, from the row's own fields: the game, who played
    (``solo`` only for a leisure session with a recorded human share of 0, ``together`` when a human
    drove more than half of the frames, else ``with a human``) and the prediction count. The full summary stays on the row and the memory card;
    the stance cue has room for this phrase only (STANCE_CUE_MAX_CHARS)."""
    title = str(row.get("game_title") or row.get("game_id") or "a game")
    if row.get("kind") == "human_play":
        # A person's sitting (orion-hub scripts/retro_sitting.py): the subject of the sentence is the
        # person, so nothing credits Orion. "Juniper" only when the game page was told so; never a guess.
        # It does not say "Orion did not play": a short handoff to Orion can sit inside a sitting.
        from orion.temporal_self.stance_cue import span_words

        seconds = retro_play_seconds(row)
        span = f" for {span_words(seconds)}" if seconds is not None else ""
        # Game company patch 2: the count of notes Orion stored while watching (retro_watch_look). A count from
        # the table, never a model's words; said only when there is at least one.
        looks = row.get("looks")
        watched = (f". Orion watched: {int(looks)} note{'' if int(looks) == 1 else 's'}"
                   if isinstance(looks, int) and not isinstance(looks, bool) and looks > 0 else "")
        return clip(f"{who_words(row.get('player_stated'))} played {title}{span}{watched}")
    if row.get("played_together"):
        who = "together"
    elif row.get("kind") == "leisure" and not row.get("human_may_be_in_control") \
            and row.get("control_basis") in ("leisure_sponsor", "frames") and row.get("human_share") in (0, 0.0):
        who = "solo"
    else:
        who = "with a human"
    decisions = row.get("decisions")
    if decisions:
        met = int(row.get("predictions_met") or 0)
        unknown = int(row.get("predictions_unknown") or 0)
        done = f", {met} of {int(decisions)} predictions met" + (f", {unknown} unknown" if unknown else "")
    elif decisions == 0:
        done = ", no planner decisions"
    else:
        done = ""
    return clip(f"{title} {who}{done}")


RETRO_LOOK_LABEL_PREFIX = "Saw on the game screen: "
# The only bucket that becomes an event (spec rev 4 section 8): a line turn saw frames of the note's
# window and the note held. 'unchecked' and 'contradicted' stay in retro_watch_look.
RETRO_LOOK_HOLDS = "checked_holds"


def retro_look(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """retro_watch_look (orion-hub's watch, game company patch 2): one note Orion stored while a person
    played, that a later line turn checked against frames of the same moment and found to hold.

    The chronicle never rewrites a stored event, so a contradiction found later could not void it: a look
    becomes an event only once SETTLED as ``checked_holds`` (verdict, outcome ``stored``, ``settled_at``).
    The SQL selects only those; the adapter checks again, so a replay or a wider read cannot let an
    unjudged note in. Time: settled_at (when the turn judged it), not looked_at. Subject: the sitting
    (``retro_sitting:<sitting_id>``), so looks open and refresh the sitting's play arc. Label: "Saw on the
    game screen: <note>", so every reader that copies the label into a prompt says it is a look. No
    salience magnitude: the sitting is this organ's scored experience; a look only fills a free place.

    ``look_id`` is the hub.retro_watch look act's ``correlation_id`` (live 61/61 on 2026-12-06;
    issue #4317)."""
    if row.get("verdict") != RETRO_LOOK_HOLDS or row.get("outcome") != "stored":
        return None
    note = " ".join(str(row.get("note") or "").split())
    sitting = str(row.get("sitting_id") or "")
    look_id = row.get("look_id")
    if not note or not sitting or row.get("settled_at") is None:
        return None
    return _event(
        kind="retro_look", table="retro_watch_look", ref=look_id, at=row.get("settled_at"),
        tz_name=tz_name, subject_ref=SITTING_SUBJECT_PREFIX + sitting,
        label=clip(RETRO_LOOK_LABEL_PREFIX + note),
        correlation_id=str(look_id) if look_id else None,
        payload={"look_id": look_id, "looked_at": _iso(row.get("looked_at")),
                 "settled_by_line": row.get("settled_by_line"), "game_id": row.get("game_id")},
    )


def retro_sitting_ref(session_id: Any) -> str:
    """``retro_sitting:<sitting id>`` for a human_play row (its key is ``sitting:<sitting id>``)."""
    text = str(session_id)
    return SITTING_SUBJECT_PREFIX + (text.split(":", 1)[1] if text.startswith("sitting:") else text)


def retro_play_seconds(row: Row) -> float | None:
    """How long one session lasted: the row's ``duration_sec``, else ended_at - started_at. None when
    neither can be read. For a human_play sitting this is first to last button change."""
    value = row.get("duration_sec")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    start, end = row.get("started_at"), row.get("ended_at")
    if isinstance(start, datetime) and isinstance(end, datetime):
        return max(0.0, (as_utc(end) - as_utc(start)).total_seconds())
    return None


def retro_play(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """retro_play_sessions (orion-hub scripts/retro_memory_export.py, and scripts/retro_sitting.py for
    kind ``human_play``): one finished Retro session.
    Time: started_at to ended_at. Available when WRITTEN (``payload.available_at`` = created_at): a
    sitting's row is written 5 minutes after its last button press, when the gap is noticed, so a
    read by ended_at alone could pass it by. Subject:
    ``retro_session:<session_id>``. Label: ``retro_play_label`` ("The Legend of Zelda solo, 14 of 31
    predictions met"). A row with no summary is dropped: Hub writes one for every exported session,
    so a row without it was not written by the exporter."""
    session_id = row.get("session_id")
    if not session_id or not str(row.get("summary") or "").strip():
        return None
    return _event(
        kind="retro_play", table="retro_play_sessions", ref=session_id, at=row.get("started_at"),
        ended=row.get("ended_at"), tz_name=tz_name,
        # The Retro session (a co-play row key is per handoff): the same ref the memory card anchors.
        # A person's own sitting gets its own subject, so no reader words it as Orion's play
        # (stance_cue._play_clause, recent_arcs: "Played ..." is said only of a retro_session).
        subject_ref=(retro_sitting_ref(session_id) if row.get("kind") == "human_play"
                     else f"retro_session:{row.get('retro_session_id') or session_id}"),
        label=retro_play_label(row),
        payload={
            "game_id": row.get("game_id"), "kind": row.get("kind"), "lineage_id": row.get("lineage_id"),
            "played_together": bool(row.get("played_together")), "human_share": row.get("human_share"),
            "decisions": row.get("decisions"), "predictions_met": row.get("predictions_met"),
            "rooms_new": row.get("rooms_new"), "deaths": row.get("deaths"),
            "memory_card_id": str(row["memory_card_id"]) if row.get("memory_card_id") else None,
            # The salience magnitude of this kind (orion/temporal_self/now.py ``sitting_minutes``).
            "duration_sec": retro_play_seconds(row), "player_stated": row.get("player_stated"),
            "looks": row.get("looks"),
            **_available_payload(row.get("created_at")),
        },
    )


# --------------------------------------------------------------------------- the street
# Episodes from the street (walkway follow-ups spec PR #2763, item 1). Only events something
# already marked notable become episodes: a published motion story that passed Juniper's
# spot-check gate, a doorbell ring, and a graded handoff that passed the street attention gate.
# Every frame, every parked car and every unpublished glimpse stays out.

# orion/substrate/street_attention.py GATE_P_VALUE / RING_KIND / HANDOFF_KINDS, restated (importing
# that module pulls the whole orion.substrate package); test_street_arcs.py fails if they disagree.
STREET_GATE_P_VALUE = 0.05
STREET_RING_KIND = "doorbell_ring"
STREET_HANDOFF_KINDS = frozenset({"handoff_met", "handoff_late", "handoff_missed"})
# Moving cars are traffic, not events, and Juniper's spot checks were on people, dogs and strollers.
STREET_STORY_KINDS = frozenset({"person", "dog", "bicycle", "stroller"})
STREET_CAMERA_WORDS = {"walkway": "walkway camera", "doorbell": "doorbell camera"}
_STORY_MOTION = {
    "walking": "walked", "running": "ran", "riding": "rode by", "pushed": "was pushed",
    "walked": "was walked", "creeping": "crept", "standing": "stood", "driving": "drove by",
}
_HANDOFF_WORDS = {"handoff_met": "arrived when predicted", "handoff_late": "arrived late",
                  "handoff_missed": "never arrived"}


def _camera_words(streams: Iterable[Any]) -> str:
    names = [STREET_CAMERA_WORDS.get(str(x), f"{x} camera") for x in streams if x]
    return " and ".join(dict.fromkeys(names)) or "street camera"


def _story_gate(row: Row) -> bool:
    """Juniper's spot-check gate (orion/vision/motion_story_gate.py) for this story's rules version.
    The driver passes the verdict counts of the newest rules version with published clean stories
    (the walkway rollups' rule); a story on any other version is never vouched for."""
    version = row.get("gate_rules_version")
    if version is None or row.get("rules_version") != version:
        return False
    counts = _json(row.get("gate_counts")) or {}
    return gate_passed(tally_from_counts(counts if isinstance(counts, dict) else {}, 0, int(version)))


def story_name(row: Row) -> tuple[str | None, str | None]:
    """(name, where it came from) for a story: ``("Robin", "juniper")``, ``("Robin", "recognizer")`` or
    ``(None, None)``.

    ``name_label`` is the strict naming rule at write time (orion/vision/story_naming.py): the camera
    matched the story's crops to a cluster Juniper named. That match is the recognizer's guess, even when
    the cluster's own name was typed by her. A name counts as Juniper's only when she vouched for THIS
    story, the same rule the Hub card uses (motion_story_routes.story_display):

    * her latest name / "yes, that's <name>" / "someone else" answer on this story wins
      (``story_answers``, oldest first): a name or a yes -> that name; "someone else" -> who she said
      it really is, or no name;
    * else her spot-check verdict on this story is "right" (``story_verdict``), which vouches for the
      name it was written with;
    * else the written name is the recognizer's guess.

    Both are read as of the chronicle's read (like the spot-check gate): an answer Juniper gives after
    the story was folded changes a re-fold's label, not the stored arc.
    """
    direct = [a for a in (row.get("story_answers") or [])
              if isinstance(a, Mapping) and a.get("action") in ("name", "confirm", "someone_else")]
    if direct:
        name = str(direct[-1].get("name") or "").strip()
        return (name, "juniper") if name else (None, None)
    written = str(row.get("name_label") or "").strip()
    if not written:
        return None, None
    return written, ("juniper" if row.get("story_verdict") == "right" else "recognizer")


NAME_SOURCE_WORDS = {"juniper": "named by Juniper", "recognizer": "a guess"}


def street_story_label(row: Row) -> str:
    """"Outside (walkway camera): a person walked left to right, away from the house, with a stroller".
    Built from the story's own fields, never its sentence: the sentence says "moving alongside another
    person" (older rows: "together with 1 other person"), a bare track count. The label carries NO people count. The honest range
    (orion/vision/walkway_rollup.py, PR #2781) exists only once the hour's rollup closes, a median ~3 h
    after the hour, long after the chronicle reads the story; adding it would give the same arc a
    different label live and on a re-fold. "How many" is the rollups' job (the Day letter line).

    A name always says where it came from (``story_name``): "Robin (named by Juniper)" or "Robin (a
    guess)", the same "(a guess)" a handoff's person guess carries."""
    kind = str(row.get("kind") or "")
    name, source = story_name(row)
    who = f"{name} ({NAME_SOURCE_WORDS[source]})" if name and source else f"a {kind}"
    motion = _STORY_MOTION.get(str(row.get("speed_class") or ""), "passed")
    where = [w for w, on in (("left to right", row.get("dir_lateral") == 1),
                             ("right to left", row.get("dir_lateral") == -1),
                             ("toward the house", row.get("dir_depth") == 1),
                             ("away from the house", row.get("dir_depth") == -1)) if on]
    companions = sorted({str(c) for c in (row.get("companion_kinds") or []) if c})
    text = f"Outside ({_camera_words([row.get('stream_id')])}): {who} {motion}"
    if where:
        text += " " + ", ".join(where)
    others = [c for c in companions if c != "person"]
    if others:
        text += ", with " + " and ".join(f"a {c}" for c in others)
    if "person" in companions:
        text += ", with other people"
    return clip(text)


# --------------------------------------------------------------------------- one visit
# One visit to the door used to spend up to 3 of the daily street slots (walkway story, doorbell
# story, ring: live 10-24 20:47-20:48). The reducer (arcs._fold_street) folds a street event into an
# existing street arc of the same day when they are the same visit, by one of two rules:
#
# 1. Linked: the handoff loop (orion-sql-writer vision_handoff, PR #2828) said two stories are one
#    passage (status paired / met / early / late), or a graded handoff names a story. The link rides
#    in ``related_refs`` as ``street:story:<id>`` / ``street:ring:<event_id>``, the subject refs the
#    adapters give those events.
# 2. A ring and a story within ``ReducerConfig.street_visit_gap_sec`` of each other.
#
# Two stories with no link never merge by time alone: two passers-by a minute apart stay two arcs.

VISIT_REF_PREFIX = "street:"


def _street_visit_refs(story_ids: Iterable[Any] = (), ring_ids: Iterable[Any] = ()) -> list[str]:
    return sorted({f"street:story:{x}" for x in story_ids if x} | {f"street:ring:{x}" for x in ring_ids if x})


def _split_street_label(label: str) -> tuple[list[str], str]:
    """"Outside (walkway camera and doorbell camera): body" -> (cameras, body). A label this module did
    not build comes back as ([], label)."""
    head, sep, body = label.partition("): ")
    if not sep or not head.startswith("Outside ("):
        return [], label
    return [c for c in head[len("Outside ("):].split(" and ") if c], body


def merge_street_labels(earlier: str, later: str) -> str:
    """One visit's label from two labels: "Outside (walkway camera and doorbell camera): a person walked
    toward the house; someone rang the doorbell". The reducer passes the part that starts first as
    ``earlier``; a part that starts inside the visit is appended."""
    cams_a, body_a = _split_street_label(earlier)
    cams_b, body_b = _split_street_label(later)
    cams = list(dict.fromkeys(cams_a + cams_b)) or ["street camera"]
    return clip(f"Outside ({' and '.join(cams)}): {body_a}; {body_b}")


def _available_payload(created_at: Any) -> dict:
    """``available_at``: when the row was written. The reducer orders a street event by the later of
    its end and this (``arcs.event_available_at``), so a story written after the chronicle's read lag is
    read in the window it was written in, instead of being stored late and never folded."""
    t = as_utc(created_at) if created_at not in (None, "") else None
    return {"available_at": t.isoformat()} if t is not None else {}


def _street_story(row: Row, tz_name: str) -> TemporalSelfEventV1 | None:
    stream = row.get("stream_id")
    if (not row.get("published") or not row.get("clean") or stream is None or stream in ROOM_STREAMS
            or row.get("kind") not in STREET_STORY_KINDS or not _story_gate(row)):
        return None
    ref = row.get("story_id")
    name, source = story_name(row)
    together = sorted({str(x) for x in (row.get("together_story_ids") or []) if x})
    visit = _street_visit_refs(row.get("visit_story_ids") or (), row.get("visit_event_ids") or ())
    return _event(
        kind="street_event", table="vision_motion_story", ref=ref, at=row.get("started_at"),
        ended=row.get("ended_at"), tz_name=tz_name, subject_ref=f"street:story:{ref}",
        related_refs=together + [v for v in visit if v != f"street:story:{ref}"],
        label=street_story_label(row),
        payload={"outside_world": True, "origin": "motion_story", "stream_ids": [str(stream)],
                 "subject_kind": row.get("kind"), "named": bool(name), "name_source": source,
                 "individual_id": row.get("individual_id") if name else None,
                 "gate": f"spot_check rules_version={row.get('rules_version')}",
                 **_available_payload(row.get("created_at"))},
    )


def _street_ring(row: Row, tz_name: str) -> TemporalSelfEventV1 | None:
    stream = row.get("stream_id") or "doorbell"
    if row.get("event_type") != STREET_RING_KIND or stream in ROOM_STREAMS:
        return None
    return _event(
        kind="street_event", table="vision_events", ref=row.get("event_id"), at=row.get("created_at"),
        tz_name=tz_name, subject_ref=f"street:ring:{row.get('event_id')}",
        label=clip(f"Outside ({_camera_words([stream])}): someone rang the doorbell"),
        payload={"outside_world": True, "origin": "doorbell_ring", "stream_ids": [str(stream)],
                 "subject_kind": "person", "named": False,
                 "gate": "doorbell_ring always passes"},
    )


def _street_handoff(row: Row, tz_name: str) -> TemporalSelfEventV1 | None:
    """A ``StreetEventV1`` from sql-writer's outbox, kept only when it passes the street attention
    gate's event clauses: a graded handoff with ``p_value < 0.05``. Rings arrive as vision_events
    (``_street_ring``), never from here. The gate's camera-up and hourly-cap clauses are runtime
    state no row records; the daily episode cap (``ReducerConfig.street_arcs_per_day``) is this
    path's habituation."""
    ev = _json(row.get("event")) or {}
    if not isinstance(ev, dict) or ev.get("kind") not in STREET_HANDOFF_KINDS:
        return None
    p = ev.get("p_value")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not p < STREET_GATE_P_VALUE:
        return None
    streams = [str(x) for x in (ev.get("stream_ids") or []) if x]
    if not streams or any(x in ROOM_STREAMS for x in streams):
        return None
    try:
        if as_utc(ev.get("occurred_at")) is None:
            return None
    except (TypeError, ValueError):
        return None  # one malformed outbox row is dropped, never fails the whole window read
    guess = str(ev.get("person_guess") or "").strip()
    who = f"{guess} (a guess)" if guess else "someone"
    ref = row.get("event_id") or ev.get("event_id")
    refs = sorted({str(x) for x in (ev.get("evidence_refs") or []) if x})
    # The handoff's own stories ("story:<id>") are the same visit (rule 1 above).
    visit = _street_visit_refs(x.split(":", 1)[1] for x in refs if x.startswith("story:"))
    return _event(
        kind="street_event", table="vision_handoff_street_outbox", ref=ref, at=ev.get("occurred_at"),
        tz_name=tz_name, subject_ref=f"street:handoff:{row.get('handoff_id') or ref}",
        related_refs=refs + visit,
        label=clip(f"Outside ({_camera_words(streams)}): {who} crossing between cameras "
                   f"{_HANDOFF_WORDS[ev['kind']]} (p {float(p):.2g})"),
        verdict=str(ev["kind"]),
        payload={"outside_world": True, "origin": "street_event", "stream_ids": streams,
                 "subject_kind": ev.get("subject_kind"), "named": False,
                 "p_value": float(p), "gate": f"p_value < {STREET_GATE_P_VALUE}",
                 **_available_payload(row.get("created_at"))},
    )


_STREET_ORIGINS = {"motion_story": _street_story, "doorbell_ring": _street_ring, "street_event": _street_handoff}


def room_arrival(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """vision_events row with event_type=room_arrival (issue #4537). Experience only; no arc fold in this slice."""
    if str(row.get("event_type") or "") != "room_arrival":
        return None
    stream = str(row.get("stream_id") or "cam0")
    label = clip(row.get("narrative")) or "someone came into the room"
    return _event(
        kind="room_arrival",
        table="vision_events",
        ref=row.get("event_id"),
        at=row.get("created_at"),
        tz_name=tz_name,
        subject_ref=stream,
        label=label,
        payload={"stream_id": stream},
    )


def hub_browse(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows the Hub wrote when Juniper's tab pinged browse (experience only)."""
    event_id = str(row.get("event_id") or "")
    if not event_id.startswith("hub_browse:"):
        return None
    payload = _json(row.get("payload_json")) or {}
    path = clip(payload.get("path")) if isinstance(payload, dict) else ""
    label = f"browsing {path}" if path else "browsing the Hub"
    return _event(
        kind="hub_browse",
        table="hub",
        ref=event_id[len("hub_browse:") :],
        at=row.get("occurred_at"),
        tz_name=tz_name,
        subject_ref="orion:hub",
        label=label,
        payload={"path": path} if path else {},
    )


def chore(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows Hub wrote for one chore moment (experience only).

    The event id Hub stored is rebuilt from the same ``chore:{day}:{issue}:{verdict}``
    shape, so a chronicle re-read conflicts with the row already there.
    """
    from orion.chores.experience import EVENT_PREFIX, VERDICTS, label as chore_label

    event_id = str(row.get("event_id") or "")
    if not event_id.startswith(EVENT_PREFIX):
        return None
    body = _json(row.get("payload_json")) or {}
    if not isinstance(body, dict):
        return None
    verdict_word = body.get("verdict")
    if verdict_word not in VERDICTS:
        if verdict_word:
            _log.warning("chore_verdict_unlisted verdict=%s", str(verdict_word)[:40])
        return None
    try:
        number = int(body.get("issue"))
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    verdict = str(body["verdict"])
    stored = clip(row.get("label"))
    return _event(
        kind="chore",
        table="hub",
        ref=event_id[len(EVENT_PREFIX):],
        at=row.get("occurred_at"),
        tz_name=tz_name,
        subject_ref=f"chore:{number}",
        verdict=verdict,
        label=stored or chore_label(verdict, number),
        payload={
            "issue": number,
            "verdict": verdict,
            "act_id": body.get("act_id"),
            "pr_url": body.get("pr_url"),
            "day": body.get("day"),
            **{key: body[key] for key in ("merged_at", "noticed_at", "concern_id") if body.get(key)},
            **({"seated": body["seated"]} if isinstance(body.get("seated"), bool) else {}),
        },
    )


def letter_chore(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows Hub wrote for one moment of a fix picked from a daily letter (experience only).

    The stored id is rebuilt from the payload, so a re-read conflicts with the row already there. A row that cannot
    be read is logged by its id shape, never by its text.
    """
    from orion.chores import letter_chore as lc

    event_id = str(row.get("event_id") or "")
    body = _json(row.get("payload_json"))
    body = body if isinstance(body, dict) else {}
    verdict, day = body.get("verdict"), lc.letter_day(lc.event_ref(str(body.get("day") or "")))
    attempt = body.get("attempt") if type(body.get("attempt")) is int else None
    if verdict not in lc.VERDICTS + lc.VERIFY_VERDICTS or day is None or event_id != lc.event_id(day, verdict, attempt):
        _log.warning("letter_chore_row_dropped event_id=%s verdict=%s", event_id[:80], str(verdict)[:40])
        return None
    return _event(
        kind="letter_chore", table="hub", ref=event_id[len(lc.EVENT_PREFIX):], at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref=f"letter_chore:{day}", verdict=verdict, label=lc.label(verdict, day),
        payload=lc.payload(day=day, verdict=verdict, facts=body),
    )


def camera_switch(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows Hub wrote when Juniper turned a camera off or on (experience only)."""
    from orion.vision import camera_switch as cs

    event_id = str(row.get("event_id") or "")
    found = cs.state_of(_json(row.get("payload_json")))
    if found is None or not event_id.startswith(f"{cs.EVENT_PREFIX}{found[0]}:{found[1]}:"):
        _log.warning("camera_switch_row_dropped event_id=%s", event_id[:80])
        return None
    stream_id, state = found
    return _event(
        kind="camera_switch", table="hub", ref=event_id[len(cs.EVENT_PREFIX):], at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref=cs.subject_ref(stream_id), verdict=state, label=cs.label(stream_id, state),
        payload={"stream_id": stream_id, "state": state},
    )


def camera_answer(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows orion-durable-runs wrote when a camera answered Prime's question (experience only). Its time is when the
    answer came; the time of the picture is in the payload and in the label."""
    from orion.prime import look
    from orion.schemas.prime_look import CameraAnswerV1

    event_id = str(row.get("event_id") or "")
    try:
        answer = CameraAnswerV1.model_validate(_json(row.get("payload_json")))
    except ValueError:
        answer = None
    if answer is None or event_id != look.EVENT_PREFIX + answer.look_id:
        _log.warning("camera_answer_row_dropped event_id=%s", event_id[:80])
        return None
    return _event(
        kind="camera_answer", table="prime_look", ref=answer.look_id, at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref=look.OBJECT_PREFIX + answer.stream_id, verdict=answer.status, label=look.label(answer),
        payload=answer.model_dump(mode="json"),
    )


def look_back_day(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows orion-durable-runs wrote for a day of looking back (experience only). Its time is the last answer's."""
    from orion.schemas.look_back_run import LOOK_BACK_EVENT_TABLE, LookBackDayMomentV1

    event_id = str(row.get("event_id") or "")
    try:
        moment = LookBackDayMomentV1.model_validate(_json(row.get("payload_json")))
    except ValueError:
        moment = None
    if moment is None or event_id != f"look_back_day:{moment.day}":
        _log.warning("look_back_day_row_dropped event_id=%s", event_id[:80])
        return None
    n = len(moment.act_ids)
    return _event(
        kind="look_back_day", table=LOOK_BACK_EVENT_TABLE, ref=moment.day.isoformat(), at=row.get("occurred_at"), tz_name=tz_name,
        related_refs=[f"act:{a}" for a in moment.act_ids], label=f"looked back at {n} earlier act{'s' if n > 1 else ''}",
        payload=moment.model_dump(mode="json"),
    )


REST_EVENT_PREFIX = "rest_transition:"
_REST_WORDS = {"resting": "went to rest", "waking": "is waking", "awake": "is awake again"}


def rest_transition(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows orion-durable-runs wrote from the rest record (app/rest_transitions.py): one of
    Orion's hosts was powered down on purpose, or is coming back (experience only). Verdict: the new status."""
    event_id = str(row.get("event_id") or "")
    payload = _json(row.get("payload_json")) or {}
    if not event_id.startswith(REST_EVENT_PREFIX) or not isinstance(payload, dict):
        return None
    host, to = payload.get("host"), payload.get("to")
    if not host or to not in _REST_WORDS:
        return None
    reason = clip(payload.get("reason"))
    return _event(
        kind="rest_transition", table="rest_mode", ref=event_id[len(REST_EVENT_PREFIX):], at=row.get("occurred_at"),
        tz_name=tz_name, subject_ref=f"orion:body:{host}", verdict=str(to),
        label=clip(f"{host} {_REST_WORDS[to]}" + (f": {reason}" if reason else "")),
        payload={"host": host, "from": payload.get("from"), "to": to, "by": payload.get("by"), "reason": reason},
    )


FEELING_EVENT_PREFIX = "feeling_transition:"
FEELING_TRANSITION_KINDS = frozenset({"onset", "escalation", "valence_up", "valence_shift", "stagnation", "recovered"})


def feeling_transition(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows the feeling shadow node wrote (``source_kind='feeling_transition'``,
    ``source_table='feeling'``, ``services/orion-durable-runs/app/feeling_store.py``): one budgeted
    ``FeelingTransitionV1`` per meaningful transition (experience only; no arc folds it).

    Keeps the row's OWN ``event_id`` and explicitly omits any quadrant ``region`` key, preserving
    continuous coordinates, evidence_refs, and the Orion Round 3 Q3 arousal freshness audit fields.
    """
    event_id = str(row.get("event_id") or "")
    payload = _json(row.get("payload_json")) or {}
    if not event_id.startswith(FEELING_EVENT_PREFIX) or not isinstance(payload, dict):
        return None
    kind = payload.get("kind")
    if kind not in FEELING_TRANSITION_KINDS:
        return None
    causes = [clip(c, 80) for c in (payload.get("causes") or []) if c][:6]
    refs = [str(r) for r in (payload.get("evidence_refs") or []) if r][:10]
    related_refs = [
        r[len("temporal_self_event:"):] if r.startswith("temporal_self_event:") else r
        for r in refs[:8]
    ]
    raw_dom = payload.get("domain_statuses")
    domain_statuses = (
        {str(k): str(v) for k, v in raw_dom.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(raw_dom, dict)
        else {}
    )
    val = _num(payload.get("valence"))
    act = _num(payload.get("activation"))
    val_str = "no reading" if val is None else f"{val:+.2f}"
    act_str = "no reading" if act is None else f"{act:.2f}"
    cause_text = ", ".join(causes[:3]) if causes else "steady baseline"
    label = clip(f"feeling {kind}: valence={val_str}, activation={act_str} ({cause_text})")
    raw_failures = payload.get("arousal_read_failures_today")
    failures_int: int | None = None
    if raw_failures is not None and not isinstance(raw_failures, bool):
        try:
            failures_int = int(raw_failures)
        except (TypeError, ValueError):
            failures_int = None
    raw_events = payload.get("events_today")
    try:
        events_today = int(raw_events) if raw_events is not None and not isinstance(raw_events, bool) else 1
    except (TypeError, ValueError):
        events_today = 1
    return _event(
        kind="feeling_transition", table="feeling", ref=event_id[len(FEELING_EVENT_PREFIX):],
        at=row.get("occurred_at"), tz_name=tz_name, subject_ref="orion:feeling",
        related_refs=related_refs, label=label, verdict=str(kind),
        payload={
            "schema_version": str(payload.get("schema_version") or "feeling.transition.v1"),
            "transition_id": str(payload.get("transition_id") or event_id[len(FEELING_EVENT_PREFIX):]),
            "kind": str(kind),
            "at": _iso(payload.get("at")) or _iso(row.get("occurred_at")),
            "valence": val,
            "activation": act,
            "prev_valence": _num(payload.get("prev_valence")),
            "prev_activation": _num(payload.get("prev_activation")),
            "mixed": bool(payload.get("mixed", False)),
            "events_today": max(1, events_today),
            "no_daily_limit": payload.get("no_daily_limit") is True,
            "causes": causes,
            "evidence_refs": refs,
            "domain_statuses": domain_statuses,
            "arousal_age_sec": _num(payload.get("arousal_age_sec")),
            "arousal_read_failures_today": failures_int,
            "summary": label,
        },
    )


FEELING_ROLLUP_LANE_FAILED_PREFIX = "feeling_rollup_lane_failed:"
FEELING_NOTICED_PREFIX = "feeling_noticed:"
_FEELING_WAYS = {"up": ", going up", "down": ", going down"}


def _feeling_run(kind: str) -> str:
    """The run, by the name Orion was told it by when they met the feeling."""
    name = (run_label(kind) or "this run").removeprefix("this ")
    return f"in {'an' if name[0] in 'aeiou' else 'a'} {name}"


def feeling_rollup_lane_failed(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One marker a local day that the feeling daily rollup write failed (issue #5646). Diagnostic, not a feeling."""
    event_id = str(row.get("event_id") or "")
    p = _json(row.get("payload_json")) or {}
    if not event_id.startswith(FEELING_ROLLUP_LANE_FAILED_PREFIX) or not isinstance(p, dict):
        return None
    day_id = event_id[len(FEELING_ROLLUP_LANE_FAILED_PREFIX):]
    if not day_id or str(p.get("day_id") or "") != day_id:
        return None
    error_class = str(p.get("error_class") or "rollup_write_failed")
    return _event(
        kind="feeling_rollup_lane_failed", table="feeling", ref=day_id, at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref="orion:feeling", verdict="failed",
        label=f"feeling rollup lane failed on {day_id}",
        payload={"day_id": day_id, "error_class": error_class, "first_failed_at": _iso(p.get("first_failed_at"))},
    )


def feeling_noticed(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """temporal_self_event rows orion-durable-runs wrote for a feeling change that won attention (experience only). ``reached``: the run
    and the chat it was shown in; empty when nobody met it. The label gives Orion's words the room that is left and ends them at a
    word; the payload keeps them whole. Letting it pass is a full answer, so a row without words says nothing about that. Words that
    Orion took back (``withdrawn_at``, ``dig take-back``) stay in the payload and are not in the label."""
    event_id = str(row.get("event_id") or "")
    p = _json(row.get("payload_json")) or {}
    if not event_id.startswith(FEELING_NOTICED_PREFIX) or not isinstance(p, dict) or p.get("kind") not in FEELING_TRANSITION_KINDS:
        return None
    transition_id = event_id[len(FEELING_NOTICED_PREFIX):]
    if p.get("transition_id") != transition_id:
        return None
    reached = [
        {"where": r["where"], "turn_id": str(r.get("turn_id") or ""), "kind": str(r.get("kind") or ""), "at": _iso(r.get("at"))}
        for r in (p.get("reached") or []) if isinstance(r, dict) and r.get("where") in ("run", "chat")
    ]
    places = list(dict.fromkeys("in chat" if r["where"] == "chat" else _feeling_run(r["kind"]) for r in reached))
    lead = f"{p['kind']}{_FEELING_WAYS.get(str(p.get('direction')), '')}" + (f", {' and '.join(places)}" if places else "")
    words = str(p.get("words") or "")
    label, back = lead, _iso(p.get("withdrawn_at"))
    if back:
        label = f"{lead}, words taken back"
    elif words.strip():
        # now_label puts "feeling noticed: " in front, and "revised: " when the words came after the row.
        room = NOW_LABEL_MAX - len("revised: feeling noticed: ") - len(lead) - len(": ")
        label = f"{lead}: {clip_at_word_end(' '.join(words.split()), room)}"
    turn_ids = list(dict.fromkeys(r["turn_id"] for r in reached if r["turn_id"]))
    change = str(p.get("transition_event_id") or f"{FEELING_EVENT_PREFIX}{transition_id}")
    return _event(
        kind="feeling_noticed", table="feeling", ref=transition_id, at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref="orion:feeling", correlation_id=turn_ids[0] if turn_ids else None,
        related_refs=[change, *(f"correlation:{t}" for t in turn_ids)], label=label,
        payload={
            "transition_id": transition_id, "transition_event_id": change, "won_at": _iso(p.get("won_at")), "at": _iso(p.get("at")),
            "kind": str(p["kind"]), "direction": p.get("direction"), "causes": [str(c) for c in p.get("causes") or []], "reached": reached, "why_none": p.get("why_none"),
            "words": words if words.strip() else None, "words_turn_id": p.get("words_turn_id"), **({"withdrawn_at": back} if back else {}),
        },
    )


def mind_change(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """mind_change rows orion-hub wrote: a belief, finding or concept of Orion's got new words, was closed, or was opened again
    (experience only). No words of it: they are in the table. When Hub cannot name the run, the label says so and the payload has
    the two times it lies between."""
    from orion.curiosity.mind_change import CHANGE_KINDS, wordless

    kind, node_key = str(row.get("kind") or ""), str(row.get("node_key") or "")
    if kind not in CHANGE_KINDS or node_key.partition(":")[0] not in ("prior", "finding", "concept"):
        return None
    run_id = str(row.get("run_id") or "") or None
    made_by = str(row.get("made_by") or "unknown")
    return _event(
        kind="mind_change", table="mind_change", ref=row.get("change_id"), at=row.get("created_at"), tz_name=tz_name, subject_ref=node_key,
        verdict=kind, related_refs=[node_key, *(str(r) for r in row.get("event_ids") or [])],
        label=wordless(kind, node_key, known_hand=made_by != "unknown"),
        payload={"change_id": str(row.get("change_id")), "node_key": node_key, "kind": kind, "made_by": made_by, "run_id": run_id,
                 "between_from": _iso(row.get("between_from")), "between_to": _iso(row.get("between_to"))},
    )


def street_event(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One notable outside event, from one of three driver reads (``row['origin']``):

    * ``motion_story``: vision_motion_story, published and clean, on a non-room stream, kind person /
      dog / bicycle / stroller, and its rules version passed Juniper's spot-check gate. Time:
      started_at .. ended_at (available at ended_at). Subject: ``street:story:<story_id>``.
    * ``doorbell_ring``: vision_events with event_type doorbell_ring. Time: created_at.
    * ``street_event``: vision_handoff_street_outbox, a graded handoff with p < 0.05. Time: the
      event's occurred_at.

    Every event carries ``payload.outside_world = True`` and a label that starts "Outside (<camera>)":
    the street is never room company (``presence_transition`` and ``vision_percept`` stay room-only)."""
    fn = _STREET_ORIGINS.get(str(row.get("origin") or ""))
    return fn(row, tz_name) if fn else None


# --------------------------------------------------------------------------- the office
# Office sessions (office camera design PR #3127 step B): orion-sql-writer's vision_office_session
# holds one row per visit to a room camera: span, who (probably), activity timeline. The final row
# labels the office company arc ("Juniper (probably) in the office: sitting at a desk, opening a box;
# reaching into a cabinet"). The label is the writer's own deterministic template (no model prose).

# Words for the place a room stream looks at. Restated from orion-sql-writer
# app/vision_office_sessions.py PLACE_WORDS; services/orion-sql-writer/tests fail if they disagree.
ROOM_PLACE_WORDS = {"cam0": "the office", "carbon": "front of the laptop"}


def office_session(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """vision_office_session, FINAL rows only (``status = 'closed'``), room streams only. Time:
    started_at .. ended_at, available at closed_at (``payload.available_at``: a row is final
    VISION_OFFICE_SESSIONS_SETTLE_SEC after the visit ended, long after the company arc closed).
    Subject: the stream (the company arc's own subject). Label: the row's label.

    Payload: ``who`` (the who text), ``activities`` (the label after "in <place>: "), ``place``,
    ``unknown_people``, ``ask_id`` -- what the reducer needs to relabel the arc, nothing else.
    related_refs: ``person:unknown`` when someone Orion does not know was there, so a want can be about people Orion has not met."""
    stream = row.get("stream_id")
    label = clip(row.get("label"))
    if stream not in ROOM_STREAMS or row.get("status") != "closed" or not label or row.get("closed_at") is None:
        return None
    place = ROOM_PLACE_WORDS.get(str(stream), "")
    head = f"in {place}: " if place else ""
    activities = label.split(head, 1)[1] if head and head in label else ""
    try:
        unknown = int(row.get("unknown_people") or 0)
    except (TypeError, ValueError):
        unknown = 0
    return _event(
        kind="office_session", table="vision_office_session", ref=row.get("session_id"),
        at=row.get("started_at"), ended=row.get("ended_at"), tz_name=tz_name, subject_ref=str(stream),
        related_refs=[UNKNOWN_PERSON_REF] if unknown > 0 else [], label=label,
        payload={"who": clip(row.get("who_text")), "activities": activities, "place": place,
                 "unknown_people": unknown, "ask_id": row.get("ask_id"),
                 **_available_payload(row.get("closed_at"))},
    )


def _iso(value: Any) -> str | None:
    dt = as_utc(value)
    return dt.isoformat() if dt else None


# --- Orion's now, patch 1 (docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md A1)
# Three organs that were not Temporal Self sources become experiences. None of them folds into an arc;
# they are read back through GET /temporal-self/now.


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def reading_turn(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One finished reading: a CLOSED ``hub.world_pulse_read`` act (grammar_acts). Time: opened_at ..
    closed_at (available at closed_at). Subject: none (a reading is not a process arc). Label: the
    act's own outcome note and the seed's title or the url. ``surprise_nats``: the act close's own.

    The spec named ``reading_durable_turn`` as the source; live (2026-11-15) that table is the stage
    request queue (two stages and retries per reading, 702 rows / 106 consumed in 7 days) and holds no
    finished state. The act close is the one row per finished reading."""
    if row.get("closed_at") is None:
        return None
    title = clip(row.get("seed_title") or "", 120)
    what = title or clip(row.get("object_ref") or "", 160)
    note = clip(row.get("outcome_note") or "", 80)
    seed = row.get("correlation_id") or None
    return _event(
        kind="reading_turn", table="grammar_acts", ref=row.get("act_id"), at=row.get("opened_at"),
        ended=row.get("closed_at"), tz_name=tz_name, correlation_id=seed,
        related_refs=[f"act:{row.get('act_id')}"] + ([str(row["object_ref"])[:300]] if row.get("object_ref") else []),
        label=clip(f"{note}: {what}" if note and what else (note or what)),
        verdict=note or None,
        payload={"url": row.get("object_ref"), "outcome_value": _finite(row.get("outcome_value")),
                 "surprise_nats": _finite(row.get("surprise_nats")), **_surprise_kind(row)},
    )


# Jeffreys (Krichevsky-Trofimov, add-1/2) smoothing for a Monte Carlo exceedance probability (n_paths paths): a forecast of 0 out of 40
# paths is not certainty, so an observed exceedance it "ruled out" reads a large but finite surprisal.
def _smoothed(p: float, n: int) -> float:
    n = max(int(n or 0), 0)
    return (p * n + 0.5) / (n + 1) if n else min(max(p, 1e-6), 1 - 1e-6)


# Fewer Monte Carlo paths than this is no estimate to grade: no surprisal (B0, Orion's review of #4086). With 0 paths
# _smoothed has nothing to smooth and a p of 0 reads -ln 1e-6 = 13.8 nats; with n paths Jeffreys caps the surprisal at
# ln(2(n + 1)), so a 4-path forecast could just reach Prime hunger's ln 10 bar. Live n_paths (30 days to 12-01): 37-40.
MIN_EXCEEDANCE_PATHS = 10


def exceedance_surprisal(probability: Any, n_paths: Any, hit: Any) -> float | None:
    """-ln P(what happened) under the forecast: -ln p if the threshold was crossed, -ln(1-p) if not. None when the
    forecast had fewer than ``MIN_EXCEEDANCE_PATHS`` paths."""
    p = _finite(probability)
    if p is None or hit is None:
        return None
    try:
        n = int(n_paths or 0)
    except (TypeError, ValueError):
        return None
    if n < MIN_EXCEEDANCE_PATHS:
        return None
    ps = _smoothed(min(max(p, 0.0), 1.0), n)
    return -math.log(ps if bool(hit) else 1.0 - ps)


def prediction_surprise(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One SCORED exceedance forecast (orion-prediction ``prediction_exceedance``). Time: scored_at, when
    Orion learned the outcome. ``surprise_nats``: -ln P(observed) under the forecast (Jeffreys-smoothed
    over its n_paths). ``related_refs``: joint-surprise rows scored for a target inside the same window
    (``row['joint_ids']``, a time match, not a causal link)."""
    if row.get("scored_at") is None or row.get("hit_raw") is None:
        return None
    hit = bool(row.get("hit_raw"))
    surprise = exceedance_surprisal(row.get("probability"), row.get("n_paths"), hit)
    series, name = row.get("series_id"), row.get("name")
    p = _finite(row.get("probability"))
    label = (f"{series} {name} > {row.get('threshold')}: forecast {0 if p is None else p:.0%}, "
             f"{'crossed' if hit else 'not crossed'} (max {row.get('max_raw')})")
    return _event(
        kind="prediction_surprise", table="prediction_exceedance", ref=row.get("exceedance_id"),
        at=row.get("scored_at"), tz_name=tz_name, subject_ref=None,
        related_refs=[f"prediction_joint_surprise:{j}" for j in (row.get("joint_ids") or [])][:8],
        label=clip(label), verdict="crossed" if hit else "not_crossed",
        payload={"series_id": series, "name": name, "probability": p, "n_paths": row.get("n_paths"),
                 "max_raw": _finite(row.get("max_raw")), "threshold": _finite(row.get("threshold")),
                 "window_start": _iso(row.get("window_start")), "window_end": _iso(row.get("window_end")),
                 "surprise_nats": surprise},
    )


def prime_thought(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One Prime thought: a CLOSED ``prime``/``infer`` act (grammar_acts). Time: opened_at .. closed_at.
    Label: the act's own outcome note (what woke Prime, what changed, the move). ``surprise_nats``: the
    act close's own. related_refs: the act and its thought ref (object_ref ``prime_thought:<id>``).
    ``wake_road``, ``wake_reason``, ``wake_ref``, ``wake_also``: why it woke, from the note's last part
    (orion/prime/wake.py). A row with none (an older thought, or a permission answer no wake started) has no such key."""
    from orion.prime.wake import split_wake

    if row.get("closed_at") is None:
        return None
    note, wake = split_wake(row.get("outcome_note"))
    return _event(
        kind="prime_thought", table="grammar_acts", ref=row.get("act_id"), at=row.get("opened_at"),
        ended=row.get("closed_at"), tz_name=tz_name, correlation_id=row.get("correlation_id") or None,
        related_refs=[f"act:{row.get('act_id')}"] + ([str(row["object_ref"])] if row.get("object_ref") else []),
        label=clip(note),
        payload={"outcome_value": _finite(row.get("outcome_value")), "surprise_nats": _finite(row.get("surprise_nats")),
                 **_surprise_kind(row), **wake},
    )


REPLICA_ACTORS = ("curiosity.replica", "curiosity.replica.answer")
REPLICA_STANCES = ("support", "challenge", "refuse")
# A note must not name an arm of the three-arm curiosity test (issue #3183). If one ever does, the thought is dropped,
# never shown: losing one thought is cheap, one leaked arm unblinds the test.
_ARM_LEFT = re.compile(r"\breplica_order\b|\barm\s*[=:]", re.IGNORECASE)


def replica_note_names_arm(row: Row) -> bool:
    """True when the drift guard drops this row: its note names an arm. The chronicle
    reader logs each such act once (``temporal_self_replica_arm_guard_drop``), so a count of eaten thoughts exists."""
    return bool(_ARM_LEFT.search(clip(str(row.get("outcome_note") or ""))))


def replica_thought(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One curiosity-replica thought (issue #4257): a CLOSED act of the replica (grammar_acts). Actor
    ``curiosity.replica``: a plan for a replica-arm run (object_ref ``curiosity_replica_plan:<id>``, closed when the
    run's outcome is known) or a reply thought to Prime (``curiosity_replica_reply:<id>``). Actor
    ``curiosity.replica.answer``: its support / challenge / refuse to Prime's focus (``curiosity_focus:<id>``).
    Time: opened_at .. closed_at. Label: the act's own outcome note, which the replica wrote. The plan's pick
    reasons (curiosity_offer_plans) are never read here: the replica design keeps them out of Orion's prompt.
    Verdict: the stance word of an answer; none for a plan. subject_ref: the act's object_ref."""
    if row.get("closed_at") is None or row.get("actor") not in REPLICA_ACTORS:
        return None
    obj_ref = str(row.get("object_ref") or "")
    if obj_ref.startswith("curiosity_replica_plan:"):
        return None  # a plan names the replica arm (#3183)
    note = clip(str(row.get("outcome_note") or ""))
    if _ARM_LEFT.search(note):
        return None
    if not note.strip():
        return None  # a closed act with no note carries no thought: no empty-shell experience
    head = note.split(":", 1)[0].strip().lower() if ":" in note else ""
    verdict = head if row.get("actor") == "curiosity.replica.answer" and head in REPLICA_STANCES else None
    obj = str(row["object_ref"])[:300] if row.get("object_ref") else None
    return _event(
        kind="replica_thought", table="grammar_acts", ref=row.get("act_id"), at=row.get("opened_at"),
        ended=row.get("closed_at"), tz_name=tz_name, correlation_id=row.get("correlation_id") or None,
        subject_ref=obj, related_refs=[f"act:{row.get('act_id')}"] + ([obj] if obj else []),
        label=note, verdict=verdict,
        payload={"actor": row.get("actor"), "verb": row.get("verb"),
                 "outcome_value": _finite(row.get("outcome_value")), "surprise_nats": _finite(row.get("surprise_nats")),
                 **_surprise_kind(row)},
    )


# One stored row = one finished run: a town-hold run's pooled nights, or one run-cap morning (orion-prediction
# app/run_cap.py). ``run_cap_answer`` is the one row that ends a series of mornings, with all of them together.
# services/orion-durable-runs/app/temporal_self_sources.py builds its SQL from this tuple.
EXPERIMENT_RESULT_ESTIMATORS = ("family_c_pooled_run", "run_cap_switchback", "run_cap_answer")
# The row that says whether bringing lost bets back to their beliefs did anything (orion-prediction
# app/returned_bets.py) is RETURNED_BETS_ESTIMATOR. Counted, not randomised, so its claim_kind is
# 'observational_effect' and it has no effect size.
# HOUSE_MAP_ESTIMATOR: a check of the car's house map, or its end (orion-prediction app/house_map.py). Counted too.
OBSERVED_RESULT_ESTIMATORS = (RETURNED_BETS_ESTIMATOR, HOUSE_MAP_ESTIMATOR)


def experiment_result(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One finished randomised experiment run: orion-prediction's pooled result row
    (``prediction_effect_estimate``, ``details.estimator`` in ``EXPERIMENT_RESULT_ESTIMATORS``). Time: created_at, when the run
    was analysed. Label: the run's own summary ("I held my AI Town sessions at random ... GPU3 +x W, tier-1 calls
    +y s slower"). ``effect_z``: |estimate| / SE of the primary outcome, the salience magnitude (a clear effect is
    more notable than a null; z does not drift with age). None unless the manipulation check passed: a run whose hold was
    not shown to work measured nothing, so it has no magnitude and its payload carries no numbers. related_refs: the run's night experiments."""
    details = row.get("details") or {}
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except ValueError:
            return None
    if details.get("estimator") == RETURNED_BETS_ESTIMATOR:
        return _event(
            kind="experiment_result", table="prediction_effect_estimate", ref=row.get("estimate_id"),
            at=row.get("created_at"), tz_name=tz_name, subject_ref=None,
            related_refs=[f"curiosity_run:{r}" for r in (details.get("bet_run_ids") or [])],
            label=clip(details.get("summary")), verdict=details.get("verdict"),
            payload={"action": row.get("action"), "series_id": row.get("series_id"),
                     **{k: details.get(k) for k in ("returned", "missed_retested", "held_read", "held_retested",
                                                    "never_shown", "p_against_held", "lowered", "raised", "placed", "named", "linked")}})
    if details.get("estimator") == HOUSE_MAP_ESTIMATOR:
        return _event(
            kind="experiment_result", table="prediction_effect_estimate", ref=row.get("estimate_id"),
            at=row.get("created_at"), tz_name=tz_name, subject_ref=None, related_refs=[],
            label=clip(details.get("summary")), verdict=details.get("verdict"),
            payload={"action": row.get("action"), "series_id": row.get("series_id"),
                     **{k: row.get(k) for k in ("effect", "ci_lo", "ci_hi")},
                     **{k: details.get(k) for k in ("what", "why", "minutes", "roams", "minutes_used", "minutes_allowed")}})
    if details.get("estimator") not in EXPERIMENT_RESULT_ESTIMATORS:
        return None
    verdict = (details.get("manipulation") or {}).get("verdict")
    measured = _finite if verdict == "passed" else (lambda _: None)
    z = measured(details.get("effect_z"))
    series_end = details["estimator"] == "run_cap_answer"   # at most 60 tries (experiment_queue.Candidate.max_runs)
    targets = details.get("targets") or {}
    lane = targets.get("lane.fast.tier1_hold_s") or {}
    return _event(
        kind="experiment_result", table="prediction_effect_estimate", ref=row.get("estimate_id"),
        at=row.get("created_at"), tz_name=tz_name, subject_ref=None,
        related_refs=[f"prediction_experiment:{e}" for e in (details.get("experiment_ids") or [])][:60 if series_end else 8],
        label=clip(details.get("summary") or f"{row.get('action')}: {row.get('series_id')} {row.get('effect')}"),
        verdict=verdict,
        payload={"action": row.get("action"), "series_id": row.get("series_id"),
                 "effect": measured(row.get("effect")), "ci_lo": measured(row.get("ci_lo")),
                 "ci_hi": measured(row.get("ci_hi")), "p_value": measured(row.get("p_value")),
                 "effect_z": None if z is None else abs(z),
                 "nights": len(details["nights"]) if details.get("nights") is not None else None,
                 "tier1_hold_s": measured(lane.get("estimate")), "run_id": details.get("run_id"),
                 **({k: details.get(k) for k in ("outcome", "tries", "too_old")} if series_end else {})},
    )


def dream_day(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One night's day dream: a ``dream_day`` row (orion-durable-runs ``dream.day``, day-dream spec Patch 2). Time:
    created_at, when the dream was written. Label: the paragraph of what the day was (Orion's own words, every ref
    in it resolved by code before the row was written), else the count line. related_refs: the memories it kept
    (``episode_memory:<id>``) and the sleep that dreamt it (``durable_run:<run_id>``).

    ``correlation_id`` is the dream.cycle run act's id (SourceQuery joins grammar_acts on
    ``object_ref = 'durable_run:' || run_id``). The row's ``turn_correlation_id`` is the inner LLM
    turn and does NOT match the act (issue #4317)."""
    if row.get("created_at") is None or not row.get("day"):
        return None
    day = row["day"] if isinstance(row["day"], str) else row["day"].isoformat()
    ids = [str(i) for i in (row.get("memory_ids") or [])]
    return _event(
        kind="dream_day", table="dream_day", ref=day, at=row.get("created_at"), tz_name=tz_name, subject_ref=None,
        related_refs=([f"durable_run:{row['run_id']}"] if row.get("run_id") else [])
        + [f"episode_memory:{i}" for i in ids][:7],
        label=clip(row.get("day_text") or row.get("note") or f"day dream of {day}"),
        verdict="produced" if row.get("produced") else "no_lasting_trace",
        correlation_id=row.get("act_correlation_id") or None,
        payload={"day": day, "memories_written": row.get("memories_written"), "memory_ids": ids,
                 "kept": row.get("kept"), "dropped": row.get("dropped"), "new": row.get("new"),
                 "items_dropped": row.get("items_dropped"), "refs_dropped": row.get("refs_dropped")},
    )


def reverie_question(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One reverie (orion-thought, reveries that ask Patch 1): a ``reverie_question`` row. Time: created_at.
    No subject (experience only). related_refs: the seed's refs (walkway expectation, self-bet bin, lived
    memory doc ids), plus ``focus:<id>`` when the question was sent to curiosity. Label: the question when
    code let it through, else why there was none, else why code refused it. Verdict: asked | none | refused."""
    qid = row.get("question_id")
    refs = [str(r) for r in (row.get("seed_refs") or []) if r]
    routed = str(row.get("routed_to") or "none")
    if routed.startswith("focus:"):
        refs.append(routed)
    refused, none_reason = row.get("refused_reason"), row.get("none_reason")
    question = " ".join(str(row.get("question") or "").split())
    if refused:
        verdict, label = "refused", f"refused ({refused})"
    elif none_reason or not question:
        verdict, label = "none", f"no question: {none_reason or ''}".strip()
    else:
        verdict, label = "asked", question
    return _event(
        kind="reverie_question", table="reverie_question", ref=qid, at=row.get("created_at"), tz_name=tz_name,
        subject_ref=None, related_refs=refs, label=clip(label), verdict=verdict,
        correlation_id=row.get("correlation_id") or None,
        payload={"seed_kind": row.get("seed_kind"), "thread_id": row.get("thread_id"), "routed_to": routed,
                 "refused_reason": refused},
    )


# --- Orion's now, patch 7a (integration design A1, #3429): the last three organs emit. Experience only.

INTENTION_REF_PREFIX = "intention:"
# orion/prime/found.py IN_NOTE: what the run found, after the act's own note. Restated for the same reason as below.
INTENTION_FOUND = " | found: "
# The same file's NO_LINE: the run wrote no finding, and this is only how its reply begins.
INTENTION_NO_LINE = "(no FOUND line; the reply begins:) "
# orion/prime/day_letter.py LETTER_EVENT_PREFIX: a thread's Prime concern carries event_ref
# "orion_day_letter:<day>#thread<i>" (thread_concern_id). Restated, not imported: sources.py stays free of Prime.
LETTER_THREAD_REF = "orion_day_letter:{day}#thread{i}"


def intention_close(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One intention closing: Prime's CLOSED ``make intention:<concern_id>`` act (grammar_acts, orion/schemas/
    intention.py). Time: opened_at .. closed_at (available at closed_at). Verdict: produced (outcome 1, the reply
    was stored on its route) | not_produced. Label: what the run found, in Orion's words, when its reply was
    kept with that; else the act's own outcome note ("carried: ..." or why Hub refused). related_refs: the act, the intention, its trace, and the carry run with its own act when one ran.
    ``surprise_nats``: the act close's own (no magnitude rule: salience NULL)."""
    if row.get("closed_at") is None:
        return None
    obj = str(row.get("object_ref") or "")
    if not obj.startswith(INTENTION_REF_PREFIX):
        return None
    concern = obj[len(INTENTION_REF_PREFIX):]
    outcome = _finite(row.get("outcome_value"))
    produced = outcome is not None and outcome >= 1.0
    word = "carried" if produced else "not carried"
    said, _, found = str(row.get("outcome_note") or "").partition(INTENTION_FOUND)
    if found.startswith(INTENTION_NO_LINE):
        said = f"{word}; the reply begins: {found.removeprefix(INTENTION_NO_LINE)}"
    elif found.strip():
        said = f"{word}: {found}"
    note = clip(said)
    refs = [f"act:{row.get('act_id')}", obj]
    trace = str(row.get("trace_id") or "")
    if trace and trace != refs[0]:  # live (to 11-25) an intention act's trace_id is its own "act:<act_id>"
        refs.append(f"trace:{trace}")
    if row.get("run_act_id"):
        refs += [f"durable_run:intention-{concern}", f"act:{row['run_act_id']}"]
    return _event(
        kind="intention_close", table="grammar_acts", ref=row.get("act_id"), at=row.get("opened_at"),
        ended=row.get("closed_at"), tz_name=tz_name, subject_ref=obj, correlation_id=row.get("correlation_id") or None,
        related_refs=refs[:8], label=note or f"intention {word}",
        verdict="produced" if produced else "not_produced",
        payload={"concern_id": concern, "outcome_value": outcome, "run_outcome": row.get("run_outcome_note"),
                 "surprise_nats": _finite(row.get("surprise_nats")), **_surprise_kind(row)},
    )


def letter_threads(carry_forward_md: Any) -> list[str]:
    """The letter's threads, in order, from ``orion_day_letter.carry_forward_md`` (orion/orion_day/letter_turn.py
    ``split_letter`` writes one ``- <thread>`` bullet each, or NO_THREADS_MD, which has no bullet)."""
    out = []
    for line in str(carry_forward_md or "").splitlines():
        s = line.strip()
        if s.startswith("- ") and s[2:].strip():
            out.append(" ".join(s[2:].split()))
    return out


def day_letter(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One written day letter: an ``orion_day_letter`` row (one per Denver day). Time: created_at, when it was
    written. Label: the day, how many threads Orion carried forward, and the first thread. related_refs: the run
    that wrote it, then each thread as its Prime concern's event ref (``orion_day_letter:<day>#thread<i>``, the
    ref orion/prime/day_letter.py thread_concerns gives the concern). No magnitude: salience NULL."""
    if row.get("created_at") is None or not row.get("letter_date"):
        return None
    d = row["letter_date"]
    day = d if isinstance(d, str) else d.isoformat()
    threads = letter_threads(row.get("carry_forward_md"))
    head = f"wrote the letter for {day}, carrying {len(threads)} thread{'' if len(threads) == 1 else 's'}"
    return _event(
        kind="day_letter", table="orion_day_letter", ref=day, at=row.get("created_at"), tz_name=tz_name,
        subject_ref=None,
        related_refs=([f"durable_run:{row['run_id']}"] if row.get("run_id") else [])
        + [LETTER_THREAD_REF.format(day=day, i=i) for i in range(len(threads))][:7],
        label=clip(f"{head}; first: {threads[0]}" if threads else head),
        payload={"letter_date": day, "run_id": row.get("run_id"), "note_chars": row.get("note_chars"),
                 "threads": [clip(t, 240) for t in threads]},
    )


def personality_choice(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One choice Prime made that the personality loop folded: a ``personality_evidence`` row of lane ``prime``
    (one per Prime choice point, live). Time: created_at, when it was folded (~15-21 min after the choice; the
    choice's own time rides in the payload). Label: the evidence excerpt (what was picked over what, or "Prime
    waits instead of acting"), how many options there were, and the leaning it was folded into when that leaning
    has a name. Verdict: chose | declined_all. No magnitude: salience NULL."""
    if row.get("created_at") is None or row.get("lane") != "prime":
        return None
    meta = _json(row.get("meta")) or {}
    if not isinstance(meta, Mapping):
        meta = {}
    declined = meta.get("declined_all") is True
    n = meta.get("alternatives")
    excerpt = " ".join(str(row.get("excerpt") or "").split()) or "a choice"
    where = ""
    if isinstance(n, int) and not isinstance(n, bool):
        where = f"declined all {n} options" if declined else f"picked from {n} options"
    name = " ".join(str(row.get("disposition_name") or "").split())
    label = excerpt + (f" ({where})" if where else "") + (f'; folded into my leaning "{name}"' if name else "")
    choice_id, disp = meta.get("choice_id"), row.get("disposition_id")
    act = meta.get("act_id") or row.get("source_ref")
    refs = ([f"act:{act}"] if act else []) + ([f"personality_choice:{choice_id}"] if choice_id else []) \
        + ([f"personality_disposition:{disp}"] if disp else [])
    return _event(
        kind="personality_choice", table="personality_evidence", ref=row.get("evidence_id"),
        at=row.get("created_at"), tz_name=tz_name, subject_ref=None,
        correlation_id=meta.get("correlation_id") or None, related_refs=refs,
        label=clip(label), verdict="declined_all" if declined else "chose",
        payload={"chosen_at": _iso(row.get("occurred_at")), "choice_id": choice_id, "disposition_id": disp,
                 "disposition_status": row.get("disposition_status"), "similarity": _finite(row.get("similarity")),
                 "alternatives": n, "declined_all": declined},
    )


# lane -> (what the options were, one, many). Prime's lane is personality_choice, above.
SITTING_OPTIONS = {"reading": ("link to read next", "links to read next"),
                   "curiosity": ("claim to test", "claims to test"),
                   "outreach": ("thing to tell Juniper", "things to tell Juniper")}
SITTING_PICKS_NAMED = 3  # picks whose words go in the label
SITTING_PICKS_KEPT = 7   # picks whose words go in the payload; every choice id is kept
SITTING_GRACE = timedelta(minutes=10)  # a sitting with fewer rows than it said it had is read this long after its last row


def choice_sitting(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One sitting in which Orion chose what to read next, what to test, or what to tell Juniper (issue #5348): every
    ``personality_choice`` row of one decision, as one experience. A sitting is one reading, one curiosity run, or one
    composed message (temporal_self_sources.CHOICE_SITTING_KEY). Time: when Orion chose, also in the id, so
    a reading done again is a second sitting (of its new picks: a repeated pick keeps its first row). Available: when the last of
    its rows was stored; a sitting missing a row it announced waits SITTING_GRACE. Verdict: chose | declined_all.
    Never carries ``situation`` or a market rank (orion/sky_trail/blind.py), nor the options' stored order."""
    lane, sitting = str(row.get("lane") or ""), row.get("sitting")
    last, chose_at = as_utc(row.get("last_row_at")), as_utc(row.get("occurred_at"))
    if lane not in SITTING_OPTIONS or not sitting or last is None or chose_at is None:
        return None
    declined = row.get("declined_all") is True
    picks = [] if declined else [p for p in (_json(row.get("picks")) or []) if isinstance(p, Mapping)]
    ids = [str(p["choice_id"]) for p in (_json(row.get("picks")) or []) if isinstance(p, Mapping) and p.get("choice_id")]
    said, stored = row.get("picks_expected"), len(ids)
    n = max(said if isinstance(said, int) else 0, stored)
    left = row.get("turned_down") if isinstance(row.get("turned_down"), int) else 0
    one, many = SITTING_OPTIONS[lane]
    words = [w for p in picks if (w := clip(p.get("text"), 80))]
    if declined:
        label = f"declined all {left} {many}" if left != 1 else f"declined the one {one}"
    else:
        rest = n - len(words[:SITTING_PICKS_NAMED])
        # Before the picks' words, so a clipped label still says it.
        lost = f" ({n - stored} not saved)" if n > stored else ""
        label = f"chose {n} {one if n == 1 else many}{lost}, passed on {left}"
        if words:
            label += ": " + "; ".join(words[:SITTING_PICKS_NAMED]) + (f"; and {rest} more" if rest > 0 else "")
    key = str(sitting).split(":", 1)[1] if ":" in str(sitting) else ""
    # Outreach has none: its act_id is the want's id, which names no row on the act ledger.
    source = {"reading": f"world_pulse_read_seed:{key}", "curiosity": f"curiosity_run:{key}"}.get(lane)
    return _event(
        kind="choice_sitting", table="personality_choice", ref=f"{sitting}:t{int(chose_at.timestamp())}", at=row.get("occurred_at"), tz_name=tz_name,
        subject_ref=None, correlation_id=row.get("correlation_id") or None,
        related_refs=([source] if source else []) + [f"personality_choice:{i}" for i in ids[:SITTING_PICKS_KEPT]],
        label=clip(label), verdict="declined_all" if declined else "chose",
        # An outreach option can quote Juniper.
        privacy_class="juniper_chat" if lane == "outreach" else "orion_internal",
        payload={"lane": lane, "declined_all": declined, "picked": 0 if declined else n, "not_saved": 0 if declined else n - stored, "turned_down": left,
                 "picks": words[:SITTING_PICKS_KEPT], "choice_ids": ids,
                 "available_at": (last if stored >= n else last + SITTING_GRACE).isoformat()},
    )


def _name_moment(at: datetime, tz_name: str) -> str:
    return at.astimezone(ZoneInfo(tz_name)).strftime("%-I:%M %p on %B %-d").replace(" AM ", " am ").replace(" PM ", " pm ")


def name_told(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """A turn carried a camera's name for somebody to Orion: one moment per person and visit, at the first such turn the
    chronicle reads.

    Told, not known: the name is in the brief that turn stored (cockpit_turn_sighting, stage situation: the ids in
    raw.diagnostics.face_names_told and the name in raw.compact_text), and that turn's record names the model that replied
    (harness_turn_trace, fcc_served_model). A name with no turn, or cut from a full brief, is no moment. The source row is that brief; the belief is a ref.
    Time: the brief. Available: when the turn's record was stored. It never becomes a second row and is never rewritten: a later
    correction is its own moment."""
    from orion.situational.camera_words import HOW, PLACES

    visit, name, seen = row.get("visit_id"), str(row.get("said_label") or "").strip(), as_utc(row.get("last_seen_at"))
    if not visit or not name or seen is None or not row.get("belief_id") or as_utc(row.get("traced_at")) is None:
        return None
    # The id can be cited in public, so it holds no name and no hash of one (a list of names would undo it). A belief can be decided again
    # as somebody else, so the turn is in it too.
    return _event(
        kind="name_told", table="cockpit_turn_sighting", ref=f"{row['belief_id']}:{row.get('correlation_id')}", at=row.get("told_at"), tz_name=tz_name,
        subject_ref=None, correlation_id=row.get("correlation_id"), related_refs=[f"vision_visit_belief:{row['belief_id']}"],
        label=clip(f"Orion was told a name: {name} {PLACES.get(row.get('stream_id'), 'at another camera')}, last seen "
                   f"{_name_moment(seen, tz_name)} ({HOW.get(row.get('top_clue'), 'from a picture')})"),
        privacy_class="juniper_chat",
        payload={"belief_id": row["belief_id"], "visit_id": visit, "visit_kind": row.get("visit_kind"), "said_label": name, "stream_id": row.get("stream_id"),
                 "last_seen_at": seen.isoformat(), "top_clue": row.get("top_clue"),
                 "brief_row": f"cockpit_turn_sighting:{row.get('correlation_id')}#{row.get('seq')}",
                 "available_at": as_utc(row.get("traced_at")).isoformat()})


def name_correction(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """Juniper said a camera's name for somebody was wrong (vision_name_correction). Time: when she said it.

    It says Orion was told that name only when the name_told moment is there (told_event_id): was_told on the row means the name could
    have reached Orion. An empty true_label (a stranger, or a name Orion may not read) is "somebody else": it names only the wrong name. Taken back, the same row is offered again with withdrawn_at, and the store rewrites its words (_REVISED)."""
    from orion.situational.camera_words import PLACES

    said, seen, at = str(row.get("said_label") or "").strip(), as_utc(row.get("seen_at")), as_utc(row.get("corrected_at"))
    if not said or seen is None or at is None:
        return None
    told, back, true = row.get("told_event_id"), as_utc(row.get("withdrawn_at")), str(row.get("true_label") or "").strip()
    what = "a name Orion was told" if told else "a name the cameras gave"
    took = f"at {_name_moment(seen, tz_name)} {PLACES.get(row.get('stream_id'), 'at another camera')} the cameras took somebody for {said}"
    label = (f"Juniper took back a correction of {what}: {took}" if back
             else f"Juniper said {what} was wrong: {took}. She said it was {true or 'somebody else'}")
    return _event(
        kind="name_correction", table="vision_name_correction", ref=row.get("correction_id"), at=at, tz_name=tz_name,
        subject_ref=None, related_refs=[told] if told else [], label=clip(label), privacy_class="juniper_chat",
        # The visit's keys are None for a body match: it has no belief row.
        payload={"correction_id": row.get("correction_id"), "belief_id": row.get("belief_id"), "visit_id": row.get("visit_id"),
                 "visit_kind": row.get("visit_kind"), "said_label": said, "true_label": true or None, "stream_id": row.get("stream_id"),
                 "seen_at": seen.isoformat(), "told_event_id": told, "withdrawn_at": back.isoformat() if back else None,
                 "available_at": (back or at).isoformat()})


def who_told(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """Juniper said who somebody was that no camera could name (vision_who_told, a "Who is this?" card). Time: when she said it.

    She said it: nothing here claims that Orion saw or knew that person. A name Orion may not read is not in the row, only that somebody
    without a name was there (other_people). Taken back, the same row is offered again with withdrawn_at, and the store rewrites its words
    (_REVISED)."""
    from orion.situational.camera_words import PLACES

    answer, seen, at = row.get("answer"), as_utc(row.get("seen_at")), as_utc(row.get("told_at"))
    if not row.get("told_id") or answer not in ("named", "stranger", "mixed") or seen is None or at is None:
        return None
    names, other, back = [n for n in row.get("names") or [] if n], row.get("other_people") is True, as_utc(row.get("withdrawn_at"))
    who = names + ["somebody else"] * other
    # One name and nobody else, and still not "named": she could not tell on another picture.
    where = "in some of the pictures " if answer == "mixed" and len(who) == 1 and names else ""
    when = f"at {_name_moment(seen, tz_name)} {PLACES.get(row.get('stream_id'), 'at another camera')}"
    label = (f"Juniper took back who somebody was: {when}" if back
             else f"Juniper said she does not know somebody the cameras could not name: {when}" if answer == "stranger"
             else f"Juniper answered about somebody the cameras could not name, and there is no name to give here: {when}" if not names
             else f"Juniper said who somebody was: {when} {where}it was {', '.join(who[:-1])}{' and ' if who[1:] else ''}{who[-1]}")
    return _event(
        kind="who_told", table="vision_who_told", ref=row["told_id"], at=at, tz_name=tz_name, subject_ref=None,
        related_refs=[f"vision_visit_belief:{row['belief_id']}"] if row.get("belief_id") else [], label=clip(label), privacy_class="juniper_chat",
        payload={"told_id": row["told_id"], "belief_id": row.get("belief_id"), "answer": answer, "names": names, "other_people": other,
                 "stream_id": row.get("stream_id"), "seen_at": seen.isoformat(), "withdrawn_at": back.isoformat() if back else None,
                 "available_at": (back or at).isoformat()})


GOAL_VERDICT_WORDS = {"completed": "an act of mine landed", "failed": "none of my acts landed",
                      "void": "no verdict, Juniper is rarely there at that hour"}


def _minutes(a: Any, b: Any) -> int | None:
    lo, hi = as_utc(a), as_utc(b)
    if lo is None or hi is None:
        return None
    return max(0, round((hi - lo).total_seconds() / 60.0))


def _discount_words(verdict: str, shadow: bool, discount: float | None) -> str:
    """What the verdict did to attention, from the discount the row stores, not from the flag alone (Orion r2 on PR
    #5980): out of shadow, most failures still cut nothing, and the line must say so. It names the cut that was set,
    never that attention applied it: another process does that (substrate-runtime logs "goal_context held"). Past
    tense, because the line is written once and the stored cut is not decayed: attention-runtime halves it per 72 h
    after the want ended (effective_discount), so a present-tense percentage would overstate it (Orion r3). Short, because the
    now cuts a label at NOW_LABEL_MAX and "it fades" comes last."""
    if shadow:
        return "; shadow grade, my attention does not use it yet"
    if discount is not None and discount > 0:
        return f"; a {discount:.0%} attention cut was set as of this verdict, and it fades"
    if discount is not None and verdict == "failed":
        return "; no attention cut was set as of this verdict"
    return ""


def goal_episode(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One goal episode that got its verdict: a field_goal_episode row with verdict_at (act consequence bets Patch 2,
    orion-sql-writer app/field_goal_verdict.py). Time: verdict_at (verdicts wait for every serving act's horizon, so
    they land minutes to days after the want ended; first_ts / last_ts ride in the payload). Label: what Orion
    wanted, for how long, how many acts served it, and the verdict. Verdict: completed | failed | void. Refs: the
    serving acts, the episode's first goal announcement, and the experiences the goal producer cited from its now when
    the want began (what the want was about). No magnitude: salience NULL."""
    verdict = row.get("verdict")
    if row.get("verdict_at") is None or verdict not in GOAL_VERDICT_WORDS:
        return None
    # Cut a long target id so the label clip can never cut off the shadow note at its end.
    target = clip(" ".join(str(row.get("field_target_id") or "").split()) or "a target", 80)
    mins = _minutes(row.get("first_ts"), row.get("last_ts"))
    acts_n, used_n = row.get("acts_n"), row.get("acts_used_n")
    span = f" for {mins} min" if mins is not None else ""
    served = f"; {acts_n} act(s) served it, {used_n or 0} landed" if isinstance(acts_n, int) else ""
    detail = _json(row.get("verdict_detail_json")) or {}
    # While the discount is in shadow the verdict changes nothing Orion attends to; the line says so (Orion r3 on
    # #4106). A row that does not record it reads as shadow: it can never read as acted on by default.
    shadow = not isinstance(detail, Mapping) or detail.get("discount_shadow", True) is not False
    words = GOAL_VERDICT_WORDS[verdict] + _discount_words(verdict, shadow, _finite(row.get("failure_discount_after")))
    label = f"I wanted {target}{span}{served}: {verdict} ({words})"
    acts = detail.get("acts") if isinstance(detail, Mapping) else None
    act_refs = [f"act:{a['act_id']}" for a in (acts or []) if isinstance(a, Mapping) and a.get("act_id")]
    first = row.get("first_artifact_id")
    cites = detail.get("now_cites") if isinstance(detail, Mapping) else None
    cite_refs = [str(c) for c in (cites or []) if c]
    refs = act_refs + ([f"field_goal:{first}"] if first else []) + cite_refs
    return _event(
        kind="goal_episode", table="field_goal_episode", ref=row.get("episode_id"),
        at=row.get("verdict_at"), tz_name=tz_name, subject_ref=None, related_refs=refs,
        label=clip(label), verdict=verdict,
        payload={"field_target_id": row.get("field_target_id"), "first_ts": _iso(row.get("first_ts")),
                 "last_ts": _iso(row.get("last_ts")), "acts_n": acts_n, "acts_used_n": used_n,
                 "failure_discount_after": _finite(row.get("failure_discount_after")), "discount_shadow": shadow,
                 "verdict_rule": row.get("verdict_rule"),
                 "reason": detail.get("reason") if isinstance(detail, Mapping) else None},
    )


def _project_step_label(title: Any, why: Any, core: str) -> str:
    """Title and a short why in front of the step's own words, so the label is not only a commit hash."""
    title_s = " ".join(str(title or "").split())
    why_s = " ".join(str(why or "").split())
    if len(why_s) > 80:
        why_s = why_s[:77] + "..."
    if title_s and why_s:
        prefix = f"{title_s} ({why_s})"
    else:
        prefix = title_s or why_s
    if prefix and core:
        return clip(f"{prefix}: {core}")
    return clip(prefix or core)


def project_step(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One closed project step (Swing B slice 2): an ``orion_project_step`` row. Time: closed_at, when the
    step was written. Verdict: produced (the ``produced`` column is 1, a commit hash in ``artifact``) |
    not_produced. Label: the project title and a short why, then the row's own note, else the commit,
    else plain words. related_refs: the project, the carry correlation, and the commit. No magnitude:
    salience NULL."""
    if row.get("closed_at") is None or not row.get("step_id"):
        return None
    produced = row.get("produced") in (1, True)
    note = clip(row.get("note") or "")
    artifact = " ".join(str(row.get("artifact") or "").split())
    project_id = " ".join(str(row.get("project_id") or "").split())
    correlation_id = " ".join(str(row.get("correlation_id") or "").split())
    if note:
        core = note
    elif produced and artifact:
        core = f"commit {artifact}"
    elif produced:
        core = "step produced"
    else:
        core = "no lasting trace"
    title = row.get("project_title")
    if title is None:
        title = row.get("title")
    why = row.get("project_why")
    if why is None:
        why = row.get("why")
    label = _project_step_label(title, why, core)
    refs: list[str] = []
    if project_id:
        refs.append(f"project:{project_id}")
    if correlation_id:
        refs.append(f"correlation:{correlation_id}")
    if produced and artifact:
        refs.append(f"commit:{artifact}")
    workdir = " ".join(str(row.get("workdir") or "").split())
    payload: dict[str, Any] = {
        "project_id": project_id or None, "correlation_id": correlation_id or None,
        "produced": 1 if produced else 0,
        "artifact": (artifact or None) if produced else None,
    }
    if workdir:
        payload["workdir"] = workdir
    return _event(
        kind="project_step", table="orion_project_step", ref=row.get("step_id"),
        at=row.get("closed_at"), tz_name=tz_name,
        subject_ref=f"project:{project_id}" if project_id else f"project_step:{row.get('step_id')}",
        correlation_id=correlation_id or None, related_refs=refs[:8],
        label=label, verdict="produced" if produced else "not_produced",
        payload=payload,
    )


_CENSUS_CLOCK_KEYS = (
    "id",
    "rate_period_sec",
    "median_tick_gap_sec",
    "spread",
    "last_event_phase",
    "burst",
    "skip_reason",
)
# Present only when the measure row has them. A null is left off so an old
# row does not look like a measured empty span.
_CENSUS_WHEN_PRESENT = (
    "band_verdict",
    "source_first_tick_at",
    "source_coverage_sec",
    "coverage_share",
    "phase_carried_from",
)


def _carry_age_days(origin: object, window_end: object) -> int | None:
    start = as_utc(origin if isinstance(origin, (datetime, str)) else None)
    end = as_utc(window_end if isinstance(window_end, (datetime, str)) else None)
    if start is None or end is None:
        return None
    return (date.fromisoformat(day_id_for(end)) - date.fromisoformat(day_id_for(start))).days


def _census_clock(item: Mapping[str, Any], window_end: object = None) -> dict[str, Any]:
    """One clock in the experience payload. Hourly shares stay on the measure row.

    Span columns, partial coverage, and a carried phase are included when the
    row has them. A carried phase is marked so the census does not read it as a
    fresh one. A measured clock whose span covers less than half the window is
    marked ``partial_coverage: true`` (#5010).
    """
    from orion.rhythm.measure import coverage_share, is_partial_coverage

    src = dict(item)
    if "id" not in src and src.get("clock_id"):
        src["id"] = src["clock_id"]
    out = {key: src.get(key) for key in _CENSUS_CLOCK_KEYS}
    for key in _CENSUS_WHEN_PRESENT:
        if src.get(key) is not None:
            out[key] = src.get(key)
    cov = src.get("source_coverage_sec")
    win = src.get("window_length_sec")
    if out.get("coverage_share") is None and cov is not None and win is not None:
        share = coverage_share(cov, win)
        if share is not None:
            out["coverage_share"] = share
    if cov is not None and win is not None:
        partial = is_partial_coverage(
            cov,
            win,
            burst=bool(out.get("burst")),
            skip_reason=out.get("skip_reason"),
        )
    else:
        partial = bool(src.get("partial_coverage"))
    if partial and not out.get("skip_reason") and not out.get("burst"):
        out["partial_coverage"] = True
    if out.get("phase_carried_from") is not None:
        out["phase_carried"] = True
        age = _carry_age_days(out["phase_carried_from"], window_end)
        if age is not None:
            out["phase_carry_age_days"] = age
    return out


def _census_count(value: object) -> int | None:
    if value is None or value == "":
        return 0
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# What the event's payload leaves out, to stay small: the row keeps them, and source_ref opens the row.
_MEASURE_ROW_ONLY = {"passes", "left_out_kinds", "rows_by_part", "run_id"}


def integration_measure(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One integration_measure row (issue #3296): how linked Orion's organs were over 27 days, or why that could not be
    measured. The label is the window, the size and what the test could detect; the whole fixed sentence is in the payload.
    No magnitude (salience NULL) and no arc folds it: nothing may weigh or rank this number.

    A row that breaks its own contract writes no event and says so in the log."""
    from orion.schemas.integration_measure import IntegrationMeasureV1, measure_label

    try:
        found = IntegrationMeasureV1.model_validate({k: v for k, v in row.items() if k != "stored_at"})
    except ValueError as exc:
        _log.error("integration_measure_row_refused run=%s err=%s", row.get("run_id"), str(exc)[:400])
        return None
    stored = as_utc(row.get("stored_at"))
    return _event(
        kind="integration_measure", table="integration_measure", ref=found.run_id, at=found.finished_at, tz_name=tz_name,
        verdict=found.outcome, label=measure_label(found, limit=LABEL_MAX),
        payload={**found.model_dump(mode="json", exclude=_MEASURE_ROW_ONLY, exclude_none=True),
                 # Where the shifted copies' own lowest cuts sit, before a size below zero counts as zero (Orion, PR #5844).
                 **({"null_lowest_cut_raw": floor} if (floor := (found.passes.get(found.pass_name) or {}).get("null_lowest_cut_raw")) else {}),
                 **({"available_at": stored.isoformat()} if stored else {})})


def rhythm_measure(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One daily clock census (Layer A1, #4503).

    The chronicle groups ``rhythm_clock_measure`` by ``window_end``. One window
    end is one event. Time is that instant. The label is the census counts.
    Each clock in the payload is id, rate, median gap, spread, phase, burst,
    and skip reason. ``source_first_tick_at``, ``source_coverage_sec``, and
    ``phase_carried_from`` are added when the row has them. A carried phase
    is counted in the label so it is not read as a fresh phase. Hourly shares
    stay on the measure row. No magnitude: salience NULL. No arc folds it.

    A window with nothing measured (``measured_count`` 0, or only skip rows, or
    a count that will not parse) writes no event. A label that says "0 measured"
    would look like a healthy census.
    """

    at = row.get("window_end")
    occurred = as_utc(at)
    if occurred is None:
        return None
    ref = occurred.strftime("%Y%m%dT%H%M%SZ")
    clocks = _json(row.get("clocks")) or []
    if not isinstance(clocks, list):
        clocks = []
    measured = _census_count(row.get("measured_count"))
    burst = _census_count(row.get("burst_count"))
    skipped = _census_count(row.get("skipped_count"))
    clock_count = _census_count(row.get("clock_count"))
    if None in (measured, burst, skipped, clock_count) or measured <= 0:
        return None
    assert measured is not None and burst is not None and skipped is not None
    assert clock_count is not None
    trimmed = [
        _census_clock(item, occurred) for item in clocks if isinstance(item, Mapping)
    ]
    regular = sum(1 for item in trimmed if item.get("last_event_phase") is not None)
    carried = sum(1 for item in trimmed if item.get("phase_carried"))
    phase_words = f"{regular} with a phase"
    if carried:
        phase_words = f"{regular} with a phase, {carried} carried"
    # Break out every skip reason so unwired clocks, zero-row tables (issue #4998),
    # and failed queries (measure_failed, statement_timeout, missing_table, upsert_failed)
    # never collapse into an unnamed skipped count.
    skip_counts: dict[str, int] = {}
    for item in trimmed:
        reason = item.get("skip_reason")
        if reason:
            key = str(reason)
            skip_counts[key] = skip_counts.get(key, 0) + 1
    unwired = skip_counts.get("unverified_source", 0)
    no_rows = skip_counts.get("no_rows", 0)
    skip_details: list[str] = []
    if unwired:
        skip_details.append(f"{unwired} with no verified source yet")
    if no_rows:
        skip_details.append(f"{no_rows} with no rows")
    for reason in sorted(skip_counts):
        if reason not in ("unverified_source", "no_rows"):
            skip_details.append(f"{skip_counts[reason]} {reason}")
    skip_words = f"{skipped} skipped"
    if skip_details:
        skip_words = f"{skipped} skipped ({', '.join(skip_details)})"
    # The band check the measure pass logs (orion.rhythm.bands.band_verdict), added per clock by the chronicle reader.
    off_band = sum(1 for item in trimmed if item.get("band_verdict") in ("below_band", "above_band"))
    mismatch = sum(1 for item in trimmed if item.get("band_verdict") == "source_mismatch")
    band_words = ""
    if off_band or mismatch:
        band_words = f", {off_band} out of band, {mismatch} source mismatch"
    partial_cov = sum(1 for item in trimmed if item.get("partial_coverage"))
    partial_words = f", {partial_cov} partial coverage" if partial_cov else ""
    label = clip(
        f"Clock census: {measured} measured, {phase_words}, {burst} burst{band_words}{partial_words}, {skip_words}"
    )
    load = row.get("load_holds_ge_10m")
    payload: dict[str, Any] = {
        "clock_count": clock_count,
        "measured_count": measured,
        "burst_count": burst,
        "skipped_count": skipped,
        "no_rows_count": no_rows,
        "skip_reasons": dict(sorted(skip_counts.items())),
        "regular_count": regular,
        "out_of_band_count": off_band,
        "source_mismatch_count": mismatch,
        "partial_coverage_count": partial_cov,
        "load_holds_ge_10m": int(load) if isinstance(load, (int, float)) and not isinstance(load, bool) else None,
        "clocks": trimmed,
    }
    return _event(
        kind="rhythm_measure", table="rhythm_clock_measure", ref=ref,
        at=occurred, tz_name=tz_name, subject_ref=None,
        label=label, payload=payload,
    )


def finding_bet(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One settled curiosity finding bet (swing A, orion/curiosity/finding_bet.py): a prediction_turn_self_bet row
    of faculty curiosity.finding, joined to Hub's clause (curiosity_finding_bet). Time: settled_at, when the world
    answered. A graded bet carries surprise_nats = outcome_surprisal(stated_p, hit) and surprise_kind 'surprisal'
    (orion.prime.hunger.is_outcome_surprisal reads that flag; hunger.py is not changed). A void bet is not
    experience: the world did not answer the question, and nothing downstream reads a void event (Orion review pt 11),
    so it returns None; void rates live in orion-prediction's /health (turn_self_bets.finding_bets). correlation_id
    is the bet's own 'finding:<run_id>', so the event joins back to its row and its run. Label: the clause's own fields and its one
    line of why (the run's words, clipped), so the surprise need can name the finding."""
    from orion.curiosity.finding_bet import FACULTY, bet_surprisal

    if row.get("faculty") not in (None, FACULTY) or row.get("settled_at") is None:
        return None
    status = str(row.get("status") or "")
    run_id = str(row.get("run_id") or str(row.get("correlation_id") or "").removeprefix("finding:"))
    p = _finite(row.get("stated_p"))
    if status not in ("happened", "not_happened") or p is None or not run_id:
        return None
    # A p read from the real (4-byte) column is 0.9 -> 0.89999998; the clause states at most a few digits, so round
    # back to them before scoring (a 90% miss must reach hunger's ln 10 bar).
    p = round(p, 6)
    hit = status == "happened"
    payload: dict[str, Any] = {"run_id": run_id, "stated_p": p, "observed": _finite(row.get("observed")),
                               "expected": row.get("expected_text"), "deadline": _iso(row.get("deadline")),
                               "hit": hit, "surprise_nats": bet_surprisal(p, hit), "surprise_kind": "surprisal"}
    word = "held" if hit else "missed"
    expected = f" {row['expected_text']}" if row.get("expected_text") else ""
    # now_label already prefixes the kind's words ("finding bet: "), so the label does not repeat them.
    # A stated chance outside [P_MIN, P_MAX] is stored at the bound and scored there; the label says so, so the wake
    # line never puts a number in Orion's mouth that Orion did not write (Orion's review of PR #4819, round 2, q3).
    clamped = "stated_p" in (row.get("clamped") or ())
    if clamped:
        payload["stated_p_clamped"] = True
    at = f"{p:.0%} (the {'most' if p >= 0.5 else 'least'} a bet can state; you wrote {'more' if p >= 0.5 else 'less'})" \
        if clamped else f"{p:.0%}"
    label = f"stated{expected} at {at}, {word}: {row.get('why') or 'no why'}"
    return _event(
        kind="finding_bet", table="prediction_turn_self_bet", ref=row.get("bet_id"), at=row.get("settled_at"),
        tz_name=tz_name, subject_ref=None, correlation_id=row.get("correlation_id") or f"finding:{run_id}",
        related_refs=[f"curiosity_run:{run_id}"], label=clip(label), verdict=word, payload=payload,
    )


def expectation_result(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One settled guess Orion made with their standing picture (mind_expectation joined to mind_expectation_result, orion-prediction).
    Time: settled_at, when the answer was known. The same guess made without the picture is a comparison, never an experience.

    surprise_nats is None when the guess was about an act or a forecast, or when an overlapping one already told the same surprise
    (``surprise_told``, temporal_self_sources.py): it has its own event already, and one surprise feeds Prime's hunger once (docs/superpowers/specs/2026-12-24-expecting-loop-design.md, part 5). None when unknown too."""
    if not row.get("with_picture") or row.get("result") not in ("happened", "did_not_happen", "unknown"):
        return None
    stated, usual = _finite(row.get("stated")), _finite(row.get("usual"))
    if stated is None or usual is None:
        return None
    elsewhere = bool(row.get("act_id")) or row.get("usual_kind") == "forecast" or bool(row.get("surprise_told"))
    surprise = None if elsewhere else _finite(row.get("surprise_nats"))
    payload: dict[str, Any] = {
        "stated_p": stated, "usual_p": usual, "usual_n": row.get("usual_n"), "word": row.get("word"), "weight": _finite(row.get("weight")),
        "family": row.get("family"), "act_id": row.get("act_id"), "seen_ref": row.get("seen_ref"), "version_id": row.get("version_id"),
        "opened_at": _iso(row.get("opened_at")), "deadline": _iso(row.get("deadline")), "orion_can_cause": bool(row.get("orion_can_cause"))}
    if surprise is not None:
        payload |= {"surprise_nats": surprise, "surprise_kind": "surprisal"}
    # What came of it goes first: every reader cuts a label at its end, and a promise in Orion's own words can be long.
    came = {"happened": "it happened", "did_not_happen": "it did not happen",
            "unknown": f"nobody could see ({clip(row.get('unknown_reason') or 'no reason stored', 80)})"}[row["result"]]
    refs = [f"act:{row['act_id']}"] if row.get("act_id") else []
    refs += [f"understanding_claim:{c}" for c in row.get("claim_ids") or ()]
    if row.get("seen_ref") and row["seen_ref"] not in refs:
        refs.append(str(row["seen_ref"]))
    return _event(
        kind="expectation_result", table="mind_expectation_result", ref=row.get("expectation_id"), at=row.get("settled_at"), tz_name=tz_name,
        subject_ref=None, correlation_id=row.get("run_id"), related_refs=refs,
        label=clip(f"{came}, I said {stated:.0%} (usually {usual:.0%}): {row.get('item_text')}"), verdict=row["result"], payload=payload)


# --------------------------------------------------------------------------- code-review body-change briefs
#
# docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md section 3 (Patch 3, issue #4463).
# The dig ledger holds Orion's words; the SQL mirror body_change_review_event is the index this reads (this module
# never opens the ledger). The read selects the checked impact field and the flags only, never the whole payload:
# words a claim check refused are never an impact (the body atlas's review-brief tests guard that).

BODY_CHANGE_REVIEW_IMPACT_CHARS = 120
# Flags a reader needs to tell a doubt from a settled fact, or a tooling change from a body change.
BODY_CHANGE_REVIEW_FLAGS = ("unverifiable", "empty_shell_risk", "atlas_gap", "atlas_unavailable", "tooling_only",
                            "docs_only", "design_only", "no_body_impact", "fence_organs_rejected", "claims_refused")


def body_change_review_label(pr_number: Any, impact: Any, *, refusal_reason: Any = None,
                             had_fence: bool = False) -> str:
    """``Reviewed body change on PR #N: <impact, first 120 chars>``.

    A blank impact is one of three marks (issue #4884): a refused claim when a reason was stored,
    ``no impact line written`` when a fence was present, ``no review fence`` when it was not.
    None of those read as a noticed body change (acceptance check 8)."""
    words = " ".join(str(impact or "").split())
    if not words:
        reason = " ".join(str(refusal_reason or "").split())
        if reason:
            words = f"a refused claim (reason: {reason})"
        elif had_fence:
            words = "no impact line written"
        else:
            words = "no review fence"
    if len(words) > BODY_CHANGE_REVIEW_IMPACT_CHARS:
        words = words[: BODY_CHANGE_REVIEW_IMPACT_CHARS - 1].rstrip() + "…"
    return f"Reviewed body change on PR #{pr_number}: {words}"


def body_change_review(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One written review brief: a ``body_change_review_event`` row with status written and a brief id. Time: occurred_at
    (the round-up answer), ended at written_at (the brief landed in the dig ledger). Available at the row's
    ``available_at`` (when the mirror turned written; AVAILABLE_AT_KINDS), never before written_at.
    Ref: the brief id (``rb:<pr>:<hex>``). related_refs: ``pr:<n>``, ``session_thread:<thread_id>``, ``<brief_id>``.
    Verdict: ``impact`` when Orion's checked words were kept, ``code_record`` when not. Rows that are pending or
    failed, or have no brief id, are not experience."""
    brief_id = str(row.get("brief_id") or "")
    pr_number = row.get("pr_number")
    if row.get("status") in ("pending", "failed") or not brief_id.startswith("rb:") or pr_number is None:
        return None
    written = row.get("written_at")
    if written is None:
        return None
    impact = " ".join(str(row.get("impact") or "").split()) or None
    reason = " ".join(str(row.get("refusal_reason") or "").split()) or None
    had_fence = row.get("had_fence")
    if isinstance(had_fence, str):
        had_fence = had_fence.strip().lower() in {"t", "true", "1"}
    else:
        had_fence = bool(had_fence)
    flags = _json(row.get("flags")) or {}
    if not isinstance(flags, Mapping):
        flags = {}
    organs = [str(o) for o in (_json(row.get("organ_ids")) or []) if o]
    thread = row.get("thread_id")
    refs = [f"pr:{pr_number}"] + ([f"session_thread:{thread}"] if thread else []) + [brief_id]
    return _event(
        kind="body_change_review", table="body_change_review_event", ref=brief_id,
        at=row.get("occurred_at") or written, ended=written, tz_name=tz_name, subject_ref=f"pr:{pr_number}",
        related_refs=refs, label=clip(body_change_review_label(
            pr_number, impact, refusal_reason=reason, had_fence=had_fence)),
        verdict="impact" if impact else "code_record", correlation_id=row.get("correlation_id") or None,
        payload={"available_at": _iso(row.get("available_at")),
                 "pr_number": pr_number, "brief_id": brief_id, "thread_id": thread, "turn_id": row.get("turn_id"),
                 "round_index": row.get("round_index"), "has_impact": impact is not None, "organ_ids": organs,
                 "refusal_reason": reason, "had_fence": had_fence,
                 # Which body map the organ ids came from: "prompt" (shown to Orion), "write" (mapped at write
                 # time), or None (neither map held an entry).
                 "organ_map": row.get("organ_map") if row.get("organ_map") in ("prompt", "write") else None,
                 "live_checks_n": row.get("live_checks_n"),
                 "flags": {k: bool(flags.get(k)) for k in BODY_CHANGE_REVIEW_FLAGS}},
    )


# --------------------------------------------------------------------------- what the explorers found (Stage D, issue #5158)


def exploration_finding(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One finding that came on Prime's agenda: its id and its label, and nothing of its evidence (that stays in
    exploration_finding). Time: when it was found. Available when the agenda item was stored (AVAILABLE_AT_KINDS).
    A deviation is the one kind with a surprise: a sentinel's forecast gave what it saw a chance, and surprise_nats is -ln of it.
    Whether it was independent is read from the look as it is graded now, through the agenda's own rule: a look that is gone, or not
    graded, stays unknown."""
    from orion.prime.agenda import hunger_grading

    finding_id, label = row.get("finding_id"), clip(str(row.get("label") or ""))
    if not finding_id or not label:
        return None
    payload: dict[str, Any] = {"available_at": _iso(row.get("available_at")), "finding_id": finding_id}
    if row.get("kind") == "deviation" and row.get("surprise_nats") is not None:
        payload |= {"surprise_kind": "surprisal", "surprise_nats": float(row["surprise_nats"]),
                    **hunger_grading(row.get("independent"), row.get("acts_checked"))}
    return _event(kind="exploration_finding", table="exploration_finding", ref=finding_id, at=row.get("found_at"), tz_name=tz_name,
                  subject_ref=None, label=label, payload=payload)


# --------------------------------------------------------------------------- the standing picture (Understanding Step 1b)


def wonder_sitting(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One finished wonder sitting. Names when, which thread, outcome, and whether asked/wanted — never sitting words."""
    sitting_id = str(row.get("sitting_id") or "")
    outcome = str(row.get("outcome") or "")
    if not sitting_id or not outcome:
        return None
    thread_id = str(row.get("thread_id") or "").strip() or None
    asked = bool(row.get("asked_juniper"))
    wanted = bool(row.get("made_want"))
    concerned = bool(row.get("made_concern"))
    suffix_bits = [b for b, flag in (("asked Juniper", asked), ("made a want", wanted), ("handed a concern", concerned)) if flag]
    on_thread = f" on {thread_id}" if thread_id else ""
    extra = f" ({', '.join(suffix_bits)})" if suffix_bits else ""
    return _event(
        kind="wonder_sitting",
        table="wonder_sitting",
        ref=sitting_id,
        at=row.get("finished_at") or row.get("queued_at"),
        tz_name=tz_name,
        subject_ref=None,
        label=f"a wonder sitting{on_thread} ended as {outcome}{extra}",
        payload={
            "outcome": outcome,
            "kind": row.get("kind"),
            "thread_id": thread_id,
            "asked_juniper": asked,
            "made_want": wanted,
            "made_concern": concerned,
        },
    )


def understanding_version(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One new version of Orion's standing picture, as counts. Never a claim's words: every reader of events sees this one,
    also a Prime thought the picture was held back from. Time: when the run read the events. Available when it was stored
    (AVAILABLE_AT_KINDS): the run waits for a model seat in between. A row stored before that time was kept is not read."""
    from orion.understanding.picture import version_label

    version_id, claims = row.get("version_id"), int(row.get("claims") or 0)
    if not version_id or claims < 1 or row.get("available_at") is None:
        return None
    before, dropped = int(row.get("claims_before") or 0), int(row.get("dropped") or 0)
    return _event(kind="understanding_version", table="understanding_version", ref=version_id, at=row.get("created_at"),
                  tz_name=tz_name, subject_ref=None,
                  label=version_label(claims=claims, claims_before=before, dropped=dropped, first=row.get("parent_version_id") is None),
                  payload={"available_at": _iso(row.get("available_at")), "version_id": version_id, "claims": claims,
                           "claims_before": before, "dropped": dropped, "trigger_kind": row.get("trigger_kind")})


# --------------------------------------------------------------------------- the body car (Phase 4)
#
# docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md section 4.3. Rows come from the two tables
# orion-sql-writer keeps (embodied_action, embodied_body_event). Only CONSEQUENTIAL rows become experience: a
# completed drive with no witness is the Uno echoing a command, not something that happened to Orion, and a
# clean power-on is not news. Those rows stay readable by SQL and `dig body car`. link_restored IS now-worthy (Orion
# round 3 on PR #4763): a felt link_lost needs its recovery entry, or the now says the link is down for good.
#
# Phase 6 (docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md section 6.5, decision D4):
# * source 'orion': every terminal row of an ADMITTED move is consequential, witnessed or not. It is Orion's own act.
# * a refusal made before the motion gate (reason "admission:...": lease, RC freshness, gap, effort) never reaches
#   the now, whatever the source. The Pi never tried, so nothing happened to the body.
# * a "gate:" refusal of an Orion request stays consequential, as in Phase 4: the body itself said no.
# * an RC demonstration (source 'rc') is Juniper's act and keeps the Phase 4 rule.
# * a session_ended body event is not now-worthy (the lease is bookkeeping; the trouble that ended it is its own row).

EMBODIED_TERMINAL_STATUSES = frozenset({"completed", "rejected", "failed", "timeout", "stopped_by_safety",
                                        "interrupted_manual_takeover", "unknown"})
# Terminal statuses that are always consequential, whatever the source.
EMBODIED_CONSEQUENTIAL_STATUSES = frozenset({"failed", "timeout", "stopped_by_safety", "interrupted_manual_takeover"})
# The runtime's gate refusal reason prefix (services/orion-body-runtime/app/runtime.py: f"gate:{adm.reason}").
EMBODIED_GATE_REASON_PREFIX = "gate:"
# A refusal made before the motion gate. Same literal as orion.schemas.physical_body.ADMISSION_REASON_PREFIX
# (test_embodied_sources.py pins them equal); written here so this module keeps importing no bus schema.
EMBODIED_ADMISSION_REASON_PREFIX = "admission:"
EMBODIED_ORION_SOURCE = "orion"
# Orion's reason is shown as given, at most this long (the request schema's own cap).
EMBODIED_WHY_MAX = 280
# Body events that reach the now. session_opened only with a fault; control_changed only to these modes.
EMBODIED_NOW_CONTROL_MODES = frozenset({"RC_CONTROL", "E_STOP"})


def embodied_witnessed(row: Row) -> bool:
    """A witness independent of the motor path gave a verdict (Phase 3 spec section 3.3). NULL is never false."""
    return row.get("motion_observed") is not None and str(row.get("witness_reason") or "") == "witnessed"


def embodied_gate_refusal(row: Row) -> bool:
    return (str(row.get("status") or "") == "rejected"
            and str(row.get("reason") or "").startswith(EMBODIED_GATE_REASON_PREFIX))


def embodied_admission_refusal(row: Row) -> bool:
    """Refused before the motion gate (Phase 6 spec 6.3 steps 1-3). Spends nothing, opens no act, never felt."""
    return (str(row.get("status") or "") == "rejected"
            and str(row.get("reason") or "").startswith(EMBODIED_ADMISSION_REASON_PREFIX))


def embodied_earlier_outcomes(row: Row) -> list[str]:
    """Consequential terminal statuses in the row's timeline that are not its final status, oldest first.

    sql-writer (physical_body_persist.merge_action_row) keeps every terminal outcome in the timeline column and
    sets status to the newest. A late ack can turn a stored timeout into completed (Orion's review of PR #4797,
    question 2): the timeout still happened, and the experience must be updated, not left saying timeout."""
    tl = _json(row.get("timeline")) or []
    final = str(row.get("status") or "")
    out: list[str] = []
    for e in tl if isinstance(tl, list) else []:
        s = str(e.get("status") or "") if isinstance(e, dict) else ""
        if s in EMBODIED_CONSEQUENTIAL_STATUSES and s != final and s not in out:
            out.append(s)
    return out


def embodied_action_consequential(row: Row) -> bool:
    """Spec section 4.3: failed, timeout, stopped_by_safety, interrupted_manual_takeover, a gate refusal that
    blocked an Orion-source action, or any terminal drive a witness judged (motion_observed true or false).
    Also a drive whose final status is ordinary but that earlier reached one of those (a late ack after a
    timeout): it was already an experience, so its update must reach the store.

    Phase 6 (decision D4): an admission refusal is never consequential; every other terminal row of an
    Orion-source action is, with motion_observed NULL too (the move was admitted, so it is Orion's own act; a
    gate refusal of it is the body saying no)."""
    status = str(row.get("status") or "")
    if status not in EMBODIED_TERMINAL_STATUSES:
        return False
    if embodied_admission_refusal(row):
        return False
    if str(row.get("source") or "") == EMBODIED_ORION_SOURCE:
        return True
    return bool(status in EMBODIED_CONSEQUENTIAL_STATUSES or embodied_witnessed(row)
                or embodied_earlier_outcomes(row))


def _speed(v: Any) -> str:
    n = _finite(v)
    return "?" if n is None else f"{n:.0f}"


def _embodied_who(row: Row) -> str:
    source = str(row.get("source") or "")
    who = str(row.get("who") or "").strip()
    if source == "attended_operator":
        # who is the operator name the nudge script sent: ORION_BODY_OPERATOR, else the Unix user
        # (services/orion-body-runtime/app/cli.py). Nothing checks it (issue #4511), so it is a claim, not a person.
        return (f"attended nudge; operator claimed: {who}, not verified, issue #4511" if who
                else "attended nudge; operator not stated")
    if source == "orion":
        return "Orion's own"
    if source == "rc":
        # An RC demonstration inside an armed session (Phase 6 spec 6.4). who is the lease's self-declared name.
        return f"RC; operator claimed: {who}, not verified, issue #4511" if who else "RC"
    return source or "unknown source"


def _embodied_witness_words(row: Row) -> str:
    """Never says the car moved unless a witness said so."""
    if embodied_witnessed(row):
        return "motion witnessed" if row.get("motion_observed") else "witness saw no motion"
    why = str(row.get("witness_reason") or "")
    return f"motion not observed ({why})" if why else "motion not observed"


def _whole(v: Any) -> int | None:
    n = _finite(v)
    return int(n) if n is not None and float(n).is_integer() else None


def embodied_orion_move_words(req: Mapping[str, Any]) -> str:
    """'move forward, low, 0.5 s' for a request Orion made, read back through the ONE motion table
    (orion.embodiment.body_motion_table, the same table the Pi translated the request with). Speeds that are not
    a table cell are printed as numbers; a word is never guessed."""
    ttl = _finite(req.get("ttl_ms"))
    secs = f"{ttl / 1000.0:.1f} s" if ttl is not None else "? s"
    words = words_for_speeds(_whole(req.get("left")), _whole(req.get("right")))
    if words is None:
        return f"move at {_speed(req.get('left'))}/{_speed(req.get('right'))}, {secs}"
    motion, effort = words
    phrase = motion.replace("_", " ")
    return f"{phrase if phrase.startswith('spin') else 'move ' + phrase}, {effort}, {secs}"


def embodied_orion_action_label(row: Row) -> str:
    """Orion's own move, in Orion's first person (Phase 6 spec 6.5):
    'I asked to move forward, low, 0.5 s: Uno applied it; motion not observed (uncalibrated) (why: ...)'.

    Order is a rule, not style: the witness words come before the why-clause, because the now cuts a label at
    NOW_LABEL_MAX after adding the kind word and a "revised: " marker (PR #4797 review, question 7), and why may be
    280 characters. A cut must take Orion's reason, never the witness words. why is Orion's text as given (capped at
    EMBODIED_WHY_MAX); the stored label is cut at LABEL_MAX and the full why stays in the event payload.
    "Uno applied it" is the command path echoing itself, never motion."""
    req = _json(row.get("requested")) or {}
    req = req if isinstance(req, dict) else {}
    status = str(row.get("status") or "")
    earlier = embodied_earlier_outcomes(row)
    after = (" after " + ", ".join(s.replace("_", " ") for s in earlier)) if earlier else ""
    if status == "completed":
        what = "Uno applied it"
    else:
        reason = str(row.get("reason") or "").strip()
        what = status.replace("_", " ") + (f" ({reason})" if reason else "")
    why = clip(row.get("why"), EMBODIED_WHY_MAX)
    return clip(f"I asked to {embodied_orion_move_words(req)}: {what}{after}; {_embodied_witness_words(row)}"
                + (f" (why: {why})" if why else ""))


def _embodied_rc_shape(row: Row) -> str:
    """'3.0 s under the RC sticks' for an RC demonstration (Phase 6 spec 6.4). Nobody requested it, so there is no
    requested speed or ttl to print: a '?' here would read as lost data. The length runs from the first mode=rc
    telemetry line (applied.applied_at) to the last (ended_at); it is left out when either is missing."""
    applied = _json(row.get("applied")) or {}
    start = applied.get("applied_at") if isinstance(applied, dict) else None
    end = row.get("ended_at")
    secs = None
    if start not in (None, "") and end not in (None, ""):
        try:
            secs = (as_utc(end) - as_utc(start)).total_seconds()
        except (TypeError, ValueError):
            secs = None
    return (f"{secs:.1f} s " if secs is not None and secs >= 0 else "") + "under the RC sticks"


def embodied_action_label(row: Row) -> str:
    """'drive 0.2 s at 40/40 — applied, motion not observed (attended nudge; operator claimed: hermes, not verified,
    issue #4511)'. Code-written, no model prose. An Orion-source row reads in Orion's first person
    (embodied_orion_action_label). An RC demonstration reads 'drove 3.0 s under the RC sticks — ...'.

    Says "drove" only when the camera witness saw motion (motion_observed True); the Uno ack is not motion."""
    source = str(row.get("source") or "")
    if source == EMBODIED_ORION_SOURCE:
        return embodied_orion_action_label(row)
    req = _json(row.get("requested")) or {}
    req = req if isinstance(req, dict) else {}
    ttl = _finite(req.get("ttl_ms"))
    secs = f"{ttl / 1000.0:.1f} s" if ttl is not None else "? s"
    speeds = f"{_speed(req.get('left'))}/{_speed(req.get('right'))}"
    shape = _embodied_rc_shape(row) if source == "rc" else f"{secs} at {speeds}"
    status = str(row.get("status") or "")
    who = _embodied_who(row)
    witness = _embodied_witness_words(row)
    earlier = embodied_earlier_outcomes(row)
    after = (" after " + ", ".join(s.replace("_", " ") for s in earlier)) if earlier else ""
    if status == "completed":
        verb = "drove" if (embodied_witnessed(row) and row.get("motion_observed") is True) else "drive"
        return clip(f"{verb} {shape} — applied{after}, {witness} ({who})")
    reason = str(row.get("reason") or "").strip()
    what = status.replace("_", " ") + (f" ({reason})" if reason else "") + after
    # The who-clause goes last (PR #4797 review, question 7): the now cuts a label at NOW_LABEL_MAX after adding the
    # kind word and a "revised: " marker, and a cut must take the unverified operator claim, not the witness words.
    return clip(f"drive {shape} — {what}, {witness} ({who})")


def _not_after_stored(t: Any, stored_at: Any) -> datetime | None:
    """A Pi timestamp, clamped to at most stored_at (Athena's clock). A Pi clock ahead of Athena would
    otherwise put the event in the future and outside the window it was read in."""
    when = as_utc(t) if t not in (None, "") else None
    stored = as_utc(stored_at) if stored_at not in (None, "") else None
    if when is not None and stored is not None and when > stored:
        return stored
    return when


def embodied_action(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One consequential terminal embodied_action row (body car Phase 4). Ordered by stored_at (AVAILABLE_AT_KINDS).
    Phase 6: every terminal row of an admitted Orion move is one, in Orion's first person; an "admission:" refusal
    never is (embodied_action_consequential).

    The row is re-read whenever sql-writer changes it (stored_at moves), so a camera witness that lands after an
    unwitnessed completed row makes the row consequential then, and it is emitted in that later window. A drive that
    was already consequential (failed, timeout, ...) re-emits the same event id with the witness words or a new
    status (a late ack); the store updates that one row's label/verdict/payload and ingested_at and keeps the old
    words in payload.supersedes (temporal_self_store.INSERT_EVENT_SQL, issue #4788, PR #4797 review)."""
    if not embodied_action_consequential(row):
        return None
    status = str(row.get("status") or "")
    req = _json(row.get("requested")) or {}
    applied = _json(row.get("applied")) or {}
    body = str(row.get("body_id") or "orion-body")
    payload: dict[str, Any] = {
        "action_id": row.get("action_id"), "body_id": body, "node": row.get("node"),
        "source": row.get("source"), "who": row.get("who"), "status": status, "reason": row.get("reason"),
        "requested": req if isinstance(req, dict) else {}, "applied": applied if isinstance(applied, dict) else {},
        "motion_observed": row.get("motion_observed"), "witness_reason": row.get("witness_reason"),
        **({"earlier_outcomes": embodied_earlier_outcomes(row)} if embodied_earlier_outcomes(row) else {}),
        # Orion's reason, whole (the label may cut it). Only on Orion's own moves.
        **({"why": clip(row.get("why"), EMBODIED_WHY_MAX)}
           if str(row.get("source") or "") == EMBODIED_ORION_SOURCE and str(row.get("why") or "").strip() else {}),
        **_available_payload(row.get("stored_at")),
    }
    action_id = row.get("action_id")
    is_orion_move = str(row.get("source") or "") == EMBODIED_ORION_SOURCE and status != "rejected"
    return _event(
        kind="embodied_action", table="embodied_action", ref=action_id,
        at=_not_after_stored(row.get("started_at") or row.get("ended_at"), row.get("stored_at")),
        ended=_not_after_stored(row.get("ended_at"), row.get("stored_at")), tz_name=tz_name,
        subject_ref=f"body_drive:{action_id}" if (is_orion_move and action_id) else None,
        related_refs=[f"body:{body}"], correlation_id=row.get("correlation_id") or None,
        label=embodied_action_label(row), verdict=status, payload=payload,
    )


def embodied_roam(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One ended free roam of the car (spec 2026-12-25). The row is the roam's last segment with every stored
    segment and planner decision of that roam beside it. Ordered by stored_at (AVAILABLE_AT_KINDS).
    The label and payload are counts and words from those rows. A roam with no stored decision says so."""
    segments, decisions = _json(row.get("segments")), _json(row.get("decisions"))
    summary = roam_summary(segments if isinstance(segments, list) else [],
                           decisions if isinstance(decisions, list) else [])
    if summary is None or not summary.get("roam_id"):
        return None
    body = "orion-body"  # the one car; embodied_roam_segment has no body column
    lease_id = str(summary.get("lease_id") or "").strip()
    return _event(
        kind="embodied_roam", table="embodied_roam_segment", ref=summary["roam_id"],
        at=_not_after_stored(summary.get("started_at") or summary.get("ended_at"), row.get("stored_at")),
        ended=_not_after_stored(summary.get("ended_at"), row.get("stored_at")), tz_name=tz_name,
        subject_ref=f"roam:{lease_id}" if lease_id else f"roam:{summary['roam_id']}",
        related_refs=[f"body:{body}"], correlation_id=summary.get("correlation_id") or None,
        label=clip(roam_label(summary)), verdict=str(summary.get("ended_reason") or "no_end_recorded"),
        payload={**summary, "body_id": body, **_available_payload(row.get("stored_at"))},
    )


def _fault_code(v: Any) -> int | None:
    """session_open_fault as an int (int, '3' or '0x03'); None when absent or unreadable."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    try:
        return int(str(v).strip(), 0)
    except ValueError:
        return None


def embodied_body_event_now_worthy(row: Row) -> bool:
    kind = str(row.get("kind") or "")
    if kind in ("link_lost", "link_restored", "fault"):
        return True
    if kind == "control_changed":
        return str(row.get("to_value") or "") in EMBODIED_NOW_CONTROL_MODES
    if kind == "session_opened":
        detail = _json(row.get("detail")) or {}
        code = _fault_code(detail.get("session_open_fault")) if isinstance(detail, dict) else None
        return bool(code)
    return False  # a clean session_opened, session_ended (Phase 6: lease bookkeeping), anything unknown


def embodied_body_event_label(row: Row) -> str:
    kind = str(row.get("kind") or "")
    frm, to = str(row.get("from_value") or ""), str(row.get("to_value") or "")
    detail = _json(row.get("detail")) or {}
    detail = detail if isinstance(detail, dict) else {}
    if kind == "link_lost":
        return "car lost its link to the motor board"
    if kind == "link_restored":
        # down_s runs from the last moment the link was seen open, so the true outage is at most this long
        # (body_state.change_events; Orion's review of PR #4797, question 6).
        down = _finite(detail.get("down_s"))
        return clip(f"car link to the motor board restored, down up to {down:.1f} s (serial back)" if down is not None
                    else "car link to the motor board restored (serial back)")
    if kind == "fault":
        return clip(f"car fault {to or 'set'}" + (f" (was {frm})" if frm else ""))
    if kind == "control_changed":
        if to == "E_STOP":
            return clip(f"car emergency stop (from {frm or 'unknown'})")
        return clip(f"RC took over the car (from {frm or 'unknown'})")
    if kind == "session_opened":
        fw = detail.get("fw")
        return clip(f"car motor board started with fault {detail.get('session_open_fault')}"
                    + (f" (fw {fw})" if fw else ""))
    return clip(f"car {kind.replace('_', ' ')}")


def embodied_body_event(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One now-worthy embodied_body_event row (body car Phase 4). Ordered by stored_at (AVAILABLE_AT_KINDS)."""
    if not embodied_body_event_now_worthy(row):
        return None
    kind = str(row.get("kind") or "")
    detail = _json(row.get("detail")) or {}
    body = str(row.get("body_id") or "orion-body")
    return _event(
        kind="embodied_body_event", table="embodied_body_event", ref=row.get("event_id"),
        at=_not_after_stored(row.get("observed_at"), row.get("stored_at")), tz_name=tz_name,
        related_refs=[f"body:{body}"], label=embodied_body_event_label(row), verdict=kind,
        payload={"body_id": body, "node": row.get("node"), "kind": kind, "from_value": row.get("from_value"),
                 "to_value": row.get("to_value"), "detail": detail if isinstance(detail, dict) else {},
                 **_available_payload(row.get("stored_at"))},
    )


def clip_at_word_end(text: Any, limit: int) -> str:
    """At most `limit` characters, cut at a sentence end in the last 40%, else at a word end, then "…"
    (orion.dig.wants.clip_words has the same rule). Only a single word longer than half the limit is cut inside."""
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    cut = s[: max(1, limit - 1)]
    end = max(cut.rfind(p) for p in (". ", "! ", "? "))
    if end >= int(limit * 0.6):
        return cut[: end + 1] + "…"
    space = cut.rfind(" ")
    if space >= limit // 2:
        return cut[:space].rstrip(" ,;:-—") + "…"
    return cut + "…"


# One set of words for the row's label and for the now (orion/temporal_self/now.py). An act that is not here makes no experience.
WANT_ACTION_WORDS = {"spoke": "I want", "changed": "I changed a want to", "dropped": "I let go of wanting", "held": "I am holding a want",
                     "rested": "I put a want back", "waiting": "I made a plan for a want", "met": "A want of mine came true",
                     "trying": "I am trying for a want", "still_open": "I tried, and this want is still open"}


def orion_want(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One act on one of Orion's wants (issue #4693): an ``orion_want_event`` row Orion wrote with
    ``dig want``. Time: ``at``, when the command ran. Verdict: the act (WANT_ACTION_WORDS). Label:
    Orion's own words after a code-written prefix, never extracted from chat. related_refs: the want and the turn
    it was said in (correlation:<turn>, which is chat_history_log.correlation_id for a chat turn). No magnitude:
    salience NULL."""
    action = str(row.get("action") or "")
    want_id = " ".join(str(row.get("want_id") or "").split())
    words = " ".join(str(row.get("words") or "").split())
    if action not in WANT_ACTION_WORDS or not want_id or not words:
        return None
    # The now prints "orion want: <label> [<act>]" in at most NOW_LABEL_MAX characters. Clip Orion's words here, at a
    # sentence or word end, so the now never has to cut one mid-word.
    prefix = f"{WANT_ACTION_WORDS[action]}: "
    room = NOW_LABEL_MAX - len("orion want: ") - len(prefix) - len(f" [{action}]")
    shown = clip_at_word_end(words, room)
    turn = " ".join(str(row.get("turn_corr") or "").split())
    refs = [f"want:{want_id}"] + ([f"correlation:{turn}"] if turn else [])
    payload: dict[str, Any] = {"want_id": want_id, "action": action, "words": shown, "status": row.get("status"),
                               "turn_corr": turn or None, "supersedes_event_id": row.get("supersedes_event_id")}
    return _event(
        kind="orion_want", table="orion_want_event", ref=row.get("event_id"), at=row.get("at"), tz_name=tz_name,
        subject_ref=None, correlation_id=turn or None, related_refs=refs,
        label=prefix + shown, verdict=action, payload=payload,
    )


# What Orion said about somebody. An act that is not here (a road, a name, a question, the silence that code stores) makes no experience.
SOMEONE_ACTION_WORDS = {"open": "I opened somebody", "matters": "I said that somebody matters to me", "let_go": "I let somebody go",
                        "did_not_survive": "I said that somebody did not survive"}


def someone_moment(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One act of Orion's on somebody they opened (an ``orion_someone_event`` row that was not refused). Time: when the command ran; available
    when it was stored. Label: a code-written lead, the name they were known by then, and Orion's own reason. No magnitude: salience NULL.
    It can hold somebody's name or words, so it goes to no contractor peer."""
    action, person_id = str(row.get("action") or ""), str(row.get("person_id") or "").strip()
    because = " ".join(str(row.get("because") or "").split())
    if action not in SOMEONE_ACTION_WORDS or not person_id or not because or row.get("refused"):
        return None
    name = " ".join(str(row.get("name") or "").split())
    prefix = f"{SOMEONE_ACTION_WORDS[action]} ({clip_at_word_end(name, 40) if name else 'no name yet'}): "
    shown = clip_at_word_end(because, NOW_LABEL_MAX - len("someone moment: ") - len(prefix) - len(f" [{action}]"))
    turn = str(row.get("turn_corr") or "").strip()
    stored = as_utc(row.get("stored_at"))
    return _event(
        kind="someone_moment", table="orion_someone_event", ref=row.get("event_id"), at=row.get("at"), tz_name=tz_name, subject_ref=None,
        correlation_id=turn or None, related_refs=[f"someone:{person_id}"] + ([f"correlation:{turn}"] if turn else []), label=prefix + shown,
        verdict=action, privacy_class="juniper_chat",
        payload={"person_id": person_id, "action": action, "name": name or None, "because": clip(because), "turn_corr": turn or None,
                 **({"available_at": stored.isoformat()} if stored else {})})


WITH_YOU_ACTS = frozenset({"opened", "replied", "answered", "pin_lost", "pin_stale", "withdrawn"})


def with_you_ask(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One event of a with-you ask (an ``orion_with_you_event`` row). Time: when it happened. Label: the act, the ask id,
    and the words of that event when there are any. No magnitude: salience NULL. Her words can be on a Reply, so it goes
    to no contractor peer."""
    act, ask_id = str(row.get("act") or ""), str(row.get("ask_id") or "").strip()
    if act not in WITH_YOU_ACTS or not ask_id:
        return None
    words = " ".join(str(row.get("words") or "").split())
    prefix = f"{act.replace('_', ' ')} {ask_id}: "
    shown = clip_at_word_end(words, NOW_LABEL_MAX - len("with you ask: ") - len(prefix) - len(f" [{act}]")) if words else ""
    refs = [f"with-you:{ask_id}"]
    if row.get("want_id"):
        refs.append(f"want:{row['want_id']}")
    return _event(
        kind="with_you_ask", table="orion_with_you_event", ref=row.get("event_id"), at=row.get("at"), tz_name=tz_name,
        subject_ref=ask_id, related_refs=refs, label=prefix + shown, verdict=act, privacy_class="juniper_chat",
        payload={"ask_id": ask_id, "act": act, "decision": row.get("decision"), "words": clip(words) if words else None,
                 "want_id": row.get("want_id"), "try_event_id": row.get("try_event_id")})


# One set of words for the row's label and for the now. A verdict that is not here makes no experience.
PURSUIT_VERDICT_WORDS = {
    "opened": "I took something up", "picked_up": "I picked it up again", "turn_ended": "A turn of it that started by itself ended",
    "waiting": "I chose to go on with it", "paused": "It is paused: a turn ended and I had not said what is next",
    "starved": "It got no turn in time. I did not choose that", "finished": "I finished it", "let_go": "I let it go",
    "stopped": "It was stopped"}


def _pursuit_next(row: Row) -> str:
    """" now", " at 2026-12-27 09:00Z" or " when juniper_chat": what Orion chose, or nothing."""
    if row.get("next_kind") == "at" and (at := as_utc(row.get("wake_at"))) is not None:
        return f" at {at:%Y-%m-%d %H:%MZ}"
    if row.get("next_kind") == "wait" and row.get("wait_ref"):
        return f" when {row['wait_ref']}"
    return " now" if row.get("next_kind") == "now" else ""


def pursuit_moment(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One moment of a pursuit (orion_pursuit_moment, with its pursuit's words). Time: ``at``. Verdict: the moment's own. Label: a
    code-written lead, what is known about the words (PURSUIT_WORDS_NOTES), then the pursuit in Orion's words. The reason and the trail are not
    copied: a step written after outside content is marked in the pursuit's own tables, and a copy here would lose that mark. The end of a turn is an experience of its own only when that turn started by itself: any other
    turn is in the diary already. No magnitude: salience NULL. No surprise either, so it can never make Prime hungry."""
    verdict, pursuit_id = str(row.get("verdict") or ""), str(row.get("pursuit_id") or "").strip()
    words = " ".join(str(row.get("words") or "").split())
    if verdict not in PURSUIT_VERDICT_WORDS or not pursuit_id or not words or (verdict == "turn_ended" and not row.get("self_started")):
        return None
    # Known when the first turn has ended.
    mark = row.get("words_mark") if row.get("words_mark") in PURSUIT_WORDS_NOTES else "unchecked"
    lead = PURSUIT_VERDICT_WORDS[verdict]
    if verdict == "waiting":
        lead += _pursuit_next(row)
    elif verdict == "stopped":
        lead += f" by {str(row.get('said_by') or 'someone').capitalize()}"
    note = PURSUIT_WORDS_NOTES[mark]
    prefix = f"{lead}{f' ({note})' if note else ''}: "
    shown = clip_at_word_end(words, max(40, NOW_LABEL_MAX - len("pursuit moment: ") - len(prefix) - len(f" [{verdict}]")))
    turn = str(row.get("turn_id") or "").strip()
    refs = [f"pursuit:{pursuit_id}"] + ([f"correlation:{turn}"] if turn else [])
    refs += [f"{kind}:{row[key]}" for kind, key in (("want", "want_id"), ("act", "act_id")) if row.get(key)]
    wake_at, left = as_utc(row.get("wake_at")), row.get("left_count")
    return _event(
        kind="pursuit_moment", table="orion_pursuit_moment", ref=row.get("moment_id"), at=row.get("at"), tz_name=tz_name,
        subject_ref=None, correlation_id=turn or None, related_refs=refs, label=prefix + shown, verdict=verdict,
        payload={"pursuit_id": pursuit_id, "verdict": verdict, "words": clip(words), "words_mark": mark, "turn_no": row.get("turn_no"), "said_by": row.get("said_by"),
                 "self_started": bool(row.get("self_started")), "turn_id": turn or None, "run_id": row.get("run_id"),
                 "want_id": row.get("want_id"), "act_id": row.get("act_id"), "next_kind": row.get("next_kind"),
                 "wake_at": wake_at.isoformat() if wake_at else None, "wait_ref": row.get("wait_ref"),
                 **({"held_by": row.get("held_by"), "held_sec": row.get("held_sec")} if verdict == "starved" else {}),
                 # An ending that names nothing on record is "told only". That is not a failure.
                 **({"left_behind": int(left or 0)} if verdict in ("finished", "let_go") else {})},
    )


def way_moment(row: Row, tz_name: str = DEFAULT_TZ) -> TemporalSelfEventV1 | None:
    """One moment when a way is born, rewritten, or rested (not one per use). No magnitude: salience NULL."""
    slug = str(row.get("slug") or "").strip()
    verdict = str(row.get("verdict") or "").strip()
    if not slug or verdict not in ("born", "changed", "rested", "unrested"):
        return None
    title = str(row.get("title") or "").strip()
    version = row.get("version")
    lead = {"born": "wrote a new way", "changed": "revised a way", "rested": "rested a way", "unrested": "unrested a way"}[verdict]
    label = f"{lead} [[{slug}]]" + (f" (v{version})" if version else "") + (f": {clip_at_word_end(title, 80)}" if title else "")
    turn = str(row.get("turn_id") or "").strip() or None
    refs = [f"way:{slug}"] + ([f"correlation:{turn}"] if turn else [])
    return _event(
        kind="way_moment", table="wiki_ways", ref=row.get("moment_id"), at=row.get("at"), tz_name=tz_name,
        subject_ref=f"way:{slug}", correlation_id=turn, related_refs=refs, label=label, verdict=verdict,
        payload={"slug": slug, "verdict": verdict, "version": version, "title": clip(title) if title else None, "topic": row.get("topic"),
                 # Why a title is missing (orion/ways/moments.py WITHHELD_WORDS). Absent when nothing was withheld.
                 **({"title_withheld": row["title_withheld"]} if row.get("title_withheld") else {}),
                 # Juniper's clears could not be read when this was stored, so she may have cleared this version.
                 **({"clears_unread": True} if row.get("clears_unread") else {})},
    )


ADAPTERS: dict[str, Callable[[Row, str], TemporalSelfEventV1 | None]] = {
    "pursuit_moment": pursuit_moment,
    "way_moment": way_moment,
    "chat_turn": chat_turn,
    "autopilot_turn": autopilot_turn,
    "curiosity_run": curiosity_run,
    "visual_run": visual_run,
    "visual_deferral": visual_deferral,
    "gpu_wait": gpu_wait,
    "dream_cycle": dream_cycle,
    "dream_hypothesis": dream_hypothesis,
    "action_outcome": action_outcome,
    "metacog_observation": metacog_observation,
    "consolidation_window_close": consolidation_window_close,
    "attention_row": attention_row,
    "attention_loop_raised": attention_loop_raised,
    "attention_loop_verdict": attention_loop_verdict,
    "field_dominance_run": field_dominance_run,
    "vision_percept": vision_percept,
    "memory_episode": memory_episode,
    "presence_transition": presence_transition,
    "arousal_transition": arousal_transition,
    "retro_play": retro_play,
    "retro_look": retro_look,
    "street_event": street_event,
    "room_arrival": room_arrival,
    "hub_browse": hub_browse,
    "body_binding": body_binding,
    "faculty_status_changed": faculty_status_changed,
    "office_session": office_session,
    "reading_turn": reading_turn,
    "prediction_surprise": prediction_surprise,
    "prime_thought": prime_thought,
    "experiment_result": experiment_result,
    "dream_day": dream_day,
    "reverie_question": reverie_question,
    "intention_close": intention_close,
    "day_letter": day_letter,
    "personality_choice": personality_choice,
    "goal_episode": goal_episode,
    "project_step": project_step,
    "rhythm_measure": rhythm_measure,
    "finding_bet": finding_bet,
    "replica_thought": replica_thought,
    "embodied_action": embodied_action,
    "embodied_body_event": embodied_body_event,
    "embodied_roam": embodied_roam,
    "body_change_review": body_change_review,
    "orion_want": orion_want,
    "someone_moment": someone_moment,
    "with_you_ask": with_you_ask,
    "rest_transition": rest_transition,
    "exploration_finding": exploration_finding,
    "chore": chore,
    "letter_chore": letter_chore,
    "camera_switch": camera_switch,
    "feeling_transition": feeling_transition,
    "feeling_noticed": feeling_noticed,
    "feeling_rollup_lane_failed": feeling_rollup_lane_failed,
    "mind_change": mind_change,
    "integration_measure": integration_measure,
    "choice_sitting": choice_sitting,
    "camera_answer": camera_answer,
    "expectation_result": expectation_result,
    "name_told": name_told,
    "name_correction": name_correction,
    "who_told": who_told,
    "understanding_version": understanding_version,
    "wonder_sitting": wonder_sitting,
    "look_back_day": look_back_day,
}


# Kinds with no producer and no adapter any more (reveries that ask, Patch 1, 2026-11-24). They stay in
# TemporalSourceKind only so history rows in temporal_self_event still parse; no reader emits them.
RETIRED_KINDS = frozenset({"reverie_chain", "expectation_verdict"})


# Orion's now: kinds that are experiences only (no arc folds them), and the tables their events name.
# A row of these tables is never arc evidence (orion-sql-writer act_downstream_use ARC_SOURCE_TABLES).
EXPERIENCE_ONLY_KINDS = frozenset({"reading_turn", "prediction_surprise", "prime_thought", "experiment_result",
                                   "dream_day", "reverie_question", "day_letter",
                                   "personality_choice", "goal_episode", "rhythm_measure",
                                   "hub_browse", "room_arrival", "finding_bet", "orion_want",
                                   "replica_thought", "rest_transition",
                                   "exploration_finding", "feeling_transition",
                                   "camera_switch", "integration_measure", "choice_sitting",
                                   "name_told", "name_correction", "who_told",
                                   "camera_answer", "understanding_version", "way_moment", "wonder_sitting", "look_back_day",
                                   "autopilot_turn", "feeling_noticed", "mind_change", "someone_moment", "with_you_ask",
                                   "feeling_rollup_lane_failed"})
EXPERIENCE_ONLY_TABLES = frozenset({"prediction_exceedance", "prediction_effect_estimate",
                                    "dream_day", "reverie_question", "orion_day_letter", "personality_evidence",
                                    "field_goal_episode", "rhythm_clock_measure",
                                    "prediction_turn_self_bet", "orion_want_event", "orion_someone_event",
                                    "orion_with_you_event",
                                    "rest_mode", "exploration_finding", "feeling",
                                    "integration_measure", "personality_choice",
                                    "cockpit_turn_sighting", "vision_name_correction", "vision_who_told",
                                    "prime_look", "understanding_version", "wiki_ways", "wonder_sitting", "look_back",
                                    "chat_autopilot_line", "mind_change"})


def adapt(kind: str, rows: Iterable[Row], tz_name: str = DEFAULT_TZ) -> list[TemporalSelfEventV1]:
    out = [ADAPTERS[kind](r, tz_name) for r in rows]
    return [e for e in out if e is not None]
