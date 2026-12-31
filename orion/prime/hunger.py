"""Prime's hunger: needs that carry content (integration design Part B, patch 5). Pure: no I/O, no model.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, "Part B: Prime hunger, built as
designed". Juniper approved the bracketed defaults (threshold 0.5, budget 24 thoughts a day).

Hunger is a short list of **needs**. Each need has a **drive** (0..1, computed here by code) and a **content line**
(the specific thing to think about, with its ref). Prime's frame shows the content lines, never the numbers. A need
with drive 0 is not shown. Total hunger is the strongest need (max), not a sum: a sum would let six weak needs look
like one strong one.

The needs built here (each has a live producer; see the PR report's metric gate for the live checks):

* ``horizon`` -- a held concern (24 h) or a promise (72 h, or its intention adapter's own deadline) nears its end.
  drive = (elapsed / horizon - 0.5) / 0.5, clamped to 0..1: 0 until half the horizon has passed, 0.5 at three
  quarters, 1 at the end. Source: Prime's own state. This is the job the 6-hour quiet floor did, with content.
  Also a funded event want Prime does not hold yet (event mode, PRIME_CONCERNS_FROM_EVENT_WANTS: Prime's only concern
  source) nearing its ``expires_at``, counted from its ``decided_at``. Its drive stops at ``EVENT_DRIVE_CAP`` (0.5):
  the event is offered to one thought before it expires, never re-offered as it rises. Without this, an event with a
  short window (a reading's look 3 h, an office visit 2 h, a curiosity finding 12 h) could expire between thoughts
  once the floor is gone: the replay's longest stretch with no thought is 20-27 h. Only an event in the top tenth of
  its own source (``salience`` >= ``EVENT_WAKE_SALIENCE``) may wake Prime this way. An ordinary funded event is
  shown at Prime's next thought only if it is still open then and in the top ``PRIME_EVENT_WANTS_LIMIT`` by net:
  a 3 h read or a 15 min cooling act below the band is often never seen by Prime (the cooling act itself runs on
  its own clock either way). Deliberate: salience (how unusual for its source), not net, decides the wake. Live 11-16 18:06Z..11-17 03:00Z, with no gate, 11 of 12 thoughts were woken by
  funded reading wants (3-day mean salience 0.09: reads that made no link) and all 11 ended "no move".
* ``surprise`` -- an experience of another organ that no organ has cited yet, whose surprise is an OUTCOME
  surprisal (-ln of the chance a stated p gave what happened; ``is_outcome_surprisal``) of at least ln 10: the
  outcome had a stated chance of 10% or less (shared bet primitives B0, #3989; Juniper 11-26). Under a calibrated
  p, an outcome of surprisal s happens with chance e^-s, so one fixed bar fits every kind: no per-kind p90 and no
  history minimum (the move #3917 made for attention). A KL row (an act close before the act-surprise switch, and
  the cooling act always) is never read: its units differ. drive = 1 - exp(-nats) = 1 - stated chance: 0.9 at the
  bar. At most ``HUNGER_SURPRISES_CAP`` rows, picked by ``pick_surprises`` (each kind's top row first, then by s).
  Source: orion-durable-runs GET /temporal-self/hunger (temporal_self_event, experience_use).
* ``connection`` -- Juniper has not written to Orion for longer than her own usual gap between conversations.
  Gaps shorter than ``CONVERSATION_PAUSE`` are pauses inside one conversation and are not gaps between them.
  drive = the share of her past gaps between conversations (30 days, at least ``MIN_HISTORY``) strictly shorter
  than the current one: 0.5 at her median gap. Source: the same endpoint (chat_history_log, source hub_orion).

* ``learning`` -- a forecast series' skill against its baseline moved this week (Oudeyer-Kaplan learning progress;
  choice-as-EFE design Step 1). Source: orion-prediction GET /learning-progress, read by the Prime loop. Only a
  ``better`` or ``worse`` reading is a need; ``flat`` (the rest point: under Student's two-sided 5% cut at the
  Welch df, or under 0.05 skill) and ``insufficient`` are not. drive = 1 - the producer's two-sided p-value. A move
  already passed p < 0.05, so in practice the drive is 0.95-1: a gate that wakes Prime once per move, not a graded
  intensity (it is not "P(the change is real)"). The ref names the series and the direction
  (``learning:<series_id>:<better|worse>``), so a flip to the opposite direction is a new line. One move is one line
  until the series reads flat again (guard 5's trough). Each series is damped on its own key (``learning:<series>``):
  refs are stable, so one shown series must not hold another's wake. An unread source is unknown, never flat.
  Halving recovers over the 7-day window.

Not built here, each because its source does not exist yet (no placeholder need ships; the PR report links the
tickets): ``coherence`` (the contradiction finder) and ``project`` (Part C projects).

When Prime thinks (``pick_wake`` + orion/prime/state.py ``wants_to_think``): a pending change, OR a need whose
damped drive is at least the threshold; AND the refractory interval passed; AND no back-off; AND, for a need wake
only, the daily budget is not spent. Anti-swamp guards, all here:

1. A thought that shows needs and changes nothing (no move sent, no concern added or dropped) halves each shown
   need's drive, except a need whose own ref the thought answered (``touched``: the concern it kept or dropped, the
   event it took up as a concern, the experience it cited). With the evidence clock off, keeping a concern is the
   answer to its horizon need, so it is never "nothing". With it on (PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED, design
   2026-11-17 patch 1, #3574) a bare keep answers nothing: the runtime leaves kept ids out of ``answered_refs``, and
   a thought that only keeps halves the horizon need like any other untouched need. A sent move, a take-on or a
   drop still answers it. Live 11-16..11-17, 17 of 18 thoughts ended "kept 3, no move". The halving is kept per **damp key** (``NeedV1.damp_key``): the need name, except an
   unheld funded event want's horizon need, which is kept under ``horizon:event:<its family>``
   (``event_damp_key``). A key with any answered shown need is not halved. Why not per name: keeping a held concern
   answers ``horizon``, and an event want is also ``horizon``, so before #3552 a thought that kept its 3 concerns
   and ignored the reading want that woke it halved nothing; live, every new reading (a new ref, so guard 5 cannot
   hold it) woke Prime again, about 1 an hour. Why not per ref: every reading is a new ref, so per-ref halving would
   not hold the next one either. Per family: an ignored reading damps the next readings, not an office visit, and
   not a held concern's own horizon. The ``attention.win`` family is never halved (``after_answer`` says why). A
   ``want.touched`` offer (orion/prime/wants.py) wakes at once too, and its key is per want, until that offer ends. At the default threshold (= ``EVENT_DRIVE_CAP``; ``PRIME_HUNGER_THRESHOLD`` can
   lower it) an event need never exceeds the threshold, so any halving holds that family until it fully recovers: at
   most one event wake per family per recovery window. Any thought that shows a family and changes nothing halves it
   again and restarts its window (the same rule as every other need). The
   halving recovers linearly over the fired content's own horizon. Kept in ``PrimeNeedsStateV1`` inside Prime's
   persisted state, so it survives a restart (older saved state, keyed by name only, still loads and means the same).
2. Concern TTLs stay (24 h, 72 h for a promise): orion/prime/state.py.
3. The refractory interval stays: orion/prime/state.py ``wants_to_think``.
4. Daily budget: at most ``DAILY_BUDGET`` thoughts in any 24 hours. Past that only a pending change wakes Prime.
5. The same content line (need name + ref) cannot wake Prime twice unless its raw drive rose since it last did, by at
   least ``MIN_RISE``, measured from the lowest the drive went since then (``track_troughs``: a concern kept falls
   to 0 and may rise again; a need pinned at 1.0 never re-arms). Without the margin a stepped drive refires on every step: the connection drive moves in
   1/40 steps (40 conversation gaps in 30 days, live), and the replay eval had it wake Prime 20 times in 10 days.

6. A need that reaches for a want (orion/prime/wants.py, ORION_NEED_REACH_ENABLED; off, none of this runs). One rise is one thought: a
   surprise, connection or learning need waits ``OFFER_WAIT`` for its offer before it wakes Prime by itself, and does not while that offer
   is open (``held_back``). With no offer it wakes Prime as before. A thought that had the offer in its frame, or that the need woke, was
   this rise's thought, whatever woke it: ``PrimeNeedsStateV1.reached`` keeps that until the need is gone (``track_rises``), and until
   then neither the need nor an offer that comes later wakes Prime. The offer's own key is kept for a day too, so an offer that is still
   listed after its need is gone, or while the need is unread, wakes nobody. Guard 5's ``MIN_RISE`` does not count here: a silence that gets
   longer is the same silence. All of it is still shown.

The trace (stable, read by the daily roundup and the 14-day check): a thought a need woke has an act close note
(``grammar_acts.outcome_note``) that starts ``woke: need:<name> <ref>`` (``woke_prefix``, ``WOKE_NEED_RE``; when a
change was pending too: ``woke: need:<name> <ref> (also: <changes>)``; a ref never holds a space, ``;``, ``|`` or a
parenthesis). A thought
a pending change woke starts ``woke: <the changes>`` as before. The same string is the ``prime_thought`` experience's
label in temporal_self_event.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from orion.act_consequence import ACT_CONSEQUENCE_READERS_LIVE
from orion.prime.state import (NeedDampV1, NeedFiredV1, PrimeNeedsStateV1, PrimeStateV1, concern_ttl,
                               is_promise_concern)
from orion.prime.someone import SOMEONE_FAMILY, SOMEONE_WHY, someone_of
from orion.prime.wants import (NEED_FAMILY, NEED_REF, WANT_FAMILY, WANT_REF, is_need_offer, is_offer_of, need_brought, need_of, offer_of, plan_came_due,
                               want_id_of)
from orion.prime.wants_menu import MOVE_KIND as TAKE_UP_WANT
from orion.schemas.orion_pursuit import PURSUIT_ACTOR, PURSUIT_FAMILY
from orion.schemas.temporal_self import sql_model_cite

NeedName = Literal["horizon", "surprise", "connection", "learning"]
NEED_NAMES: tuple[str, ...] = ("horizon", "surprise", "connection", "learning")

THRESHOLD = 0.5  # [default, accepted 2026-11-15]: a need wakes Prime at this damped drive
DAILY_BUDGET = 24  # [default, accepted 2026-11-15]: thoughts in any 24 hours before only changes wake Prime
BUDGET_WINDOW = timedelta(hours=24)
HORIZON_START = 0.5  # the horizon drive counts from half the horizon
PRIME_NEED_EVENT_PREFIX = "prime_need:"
EVENT_DAMP_PREFIX = "horizon:event:"  # guard 1's key for an unheld event want's horizon need, per family
EVENT_DRIVE_CAP = 0.5  # an unheld funded event want is offered once, at three quarters of its window
ATTENTION_WIN_FAMILY = "attention.win"  # what just won Orion's attention (orion/attention/win_offers.py): wakes Prime at once
ATTENTION_WIN_REF = "attention_win:"
# A new offer of a want waits while Prime still has an older one of the same want, but only this far into its own life.
WANT_WAIT_SHARE = 0.75
# Guard 6: longer than one pass of the loop that makes the offers (orion-durable-runs app/want_life.py, 300 s).
OFFER_WAIT = timedelta(minutes=6)
REACHING_NEEDS = ("connection", "surprise", "learning")
MAX_SILENCE_OFFERS = 20  # saved; there are at most 2 need offers a day, and a concern about one ends within days
EVENT_WAKE_SALIENCE = 0.9  # only the top tenth of an event's own source may wake Prime (curiosity wants' band)
SURPRISE_BAR_NATS = math.log(10.0)  # the outcome had a stated chance of 10% or less (B0, Juniper 11-26)
# What the bar is compared against: a stated chance of exactly 10% scores ln 10 to the last bit only by luck of the
# float path (Orion's review of PR #4819, q1), so "10% or less" is read with a tolerance far under any real chance
# step (1e-10 nats is a chance change of about 1e-11). Hunger's SQL (durable-runs) passes this same floor.
SURPRISE_BAR_FLOOR = SURPRISE_BAR_NATS - 1e-10
# Kinds whose surprise_nats is an outcome surprisal by construction: -ln P(observed) under the forecast
# (orion/temporal_self/sources.py prediction_surprise). Any other kind qualifies only row by row, when its payload
# says surprise_kind = 'surprisal' (an act close after the act-surprise switch); a missing value reads as 'kl'.
OUTCOME_SURPRISAL_KINDS: frozenset[str] = frozenset({"prediction_surprise", "expectation_result"})
# A guess Orion made from their standing picture (orion/expecting). When it is about an act or a forecast its row carries no
# surprise: that surprise has its own row already, and one surprise feeds hunger once.
GUESS_KIND = "expectation_result"
SURPRISAL_KIND = "surprisal"
# Kinds whose chance is one Orion stated for this one claim: a curiosity finding bet (orion/curiosity/finding_bet.py,
# graded by orion-prediction). Only chance_words reads it; it changes what the content line says, never what is read.
STATED_BET_KINDS: frozenset[str] = frozenset({"finding_bet"})
SURPRISE_RECOVERY = timedelta(hours=24)  # the now's use window: an experience counts as used within 24 h
CONVERSATION_PAUSE = timedelta(hours=2)
LEARNING_RECOVERY = timedelta(days=7)  # learning progress compares 7-day windows
LEARNING_LABELS = {"athena.cabinet_temp_c": "cabinet temperature", "office.temp_c": "office temperature"}
MIN_HISTORY = 20  # the salience rule's own minimum (orion.physiology.event_wants.MIN_SOURCE_HISTORY)
DAMPING = 0.5
MIN_RISE = 0.1  # guard 5: how much a content line's raw drive must rise before it may wake Prime again
MAX_SHOWN = 5
MAX_FIRED = 50
CONTENT_CAP = 300
REF_CAP = 120  # also bounds the trace prefix, so the close note keeps room for what the thought did
# The trace's stable shape (module docstring): "woke: need:<name> <ref>".
WOKE_NEED_RE = re.compile(r"^woke: need:(horizon|surprise|connection|learning) ([^\s;|()]+)")


class NeedV1(BaseModel):
    """One need now. ``drive``: the raw drive. ``damped``: after guard 1 (what is compared to the threshold)."""

    model_config = ConfigDict(extra="forbid")

    name: NeedName
    drive: float = Field(ge=0.0, le=1.0)
    damped: float = Field(ge=0.0, le=1.0)
    content: str = Field(min_length=1, max_length=CONTENT_CAP)
    ref: str = Field(min_length=1, max_length=REF_CAP)
    # How long a halving caused by this need takes to recover (its own horizon).
    recover_sec: float = Field(gt=0.0)
    # The experience this need's content cites, when it is not the ref itself (connection: the ref is the chat
    # message, stable for the whole silence; the experience appears once the chronicle ingests the chat turn).
    experience: Optional[str] = Field(default=None, max_length=REF_CAP)
    # Guard 1's key, when it is not the need name (an unheld event want: ``event_damp_key(family)``).
    damp_as: Optional[str] = Field(default=None, max_length=REF_CAP)

    @property
    def key(self) -> str:
        return f"{self.name}:{self.ref}"

    @property
    def damp_key(self) -> str:
        """Guard 1's key: the halving this need reads and writes (module docstring)."""
        return self.damp_as or self.name

    @property
    def experience_id(self) -> Optional[str]:
        if self.experience:
            return self.experience
        return self.ref[len("experience:"):] if self.ref.startswith("experience:") else None


def _clamp(x: float) -> float:
    return 0.0 if not math.isfinite(x) else min(1.0, max(0.0, x))


def _hours(td: timedelta) -> float:
    return td.total_seconds() / 3600.0


# --- the drives ---------------------------------------------------------------------------------------------


def horizon_drive(elapsed: timedelta, horizon: timedelta) -> float:
    """0 until half the horizon, then linear to 1 at the horizon."""
    if horizon.total_seconds() <= 0:
        return 0.0
    frac = elapsed / horizon
    return _clamp((frac - HORIZON_START) / (1.0 - HORIZON_START))


def _when(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def event_damp_key(family: Any) -> str:
    """Guard 1's key for an unheld event want of ``family`` (module docstring)."""
    fam = "".join(str(family or "").split())[:REF_CAP - len(EVENT_DAMP_PREFIX)] or "unknown"
    return f"{EVENT_DAMP_PREFIX}{fam}"


def event_horizon_needs(state: PrimeStateV1, now: datetime,
                        events: Optional[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Funded event wants (GET /physiology/event-wants, FundedEventWantsV1) Prime does not hold as a concern, nearing
    their expiry. Drive capped at EVENT_DRIVE_CAP (module docstring)."""
    held = {c.event_ref for c in state.concerns if c.event_ref}
    has = {c.event_ref for c in (*state.concerns, *state.waiting) if c.event_ref}
    wants_had = {want_id_of(r) for r in has}
    out = []
    for w in (events or {}).get("wants") or []:
        ref = str(w.get("event_ref") or "")
        start, end = _when(w.get("decided_at")), _when(w.get("expires_at"))
        if not ref or ref in held or start is None or end is None or end <= start:
            continue
        if w.get("family") == "prime" or ref.startswith(PRIME_NEED_EVENT_PREFIX):
            continue  # Prime's own thought bid is never an event for Prime (a self-feeding loop)
        if w.get("family") == ATTENTION_WIN_FAMILY:
            # At once, not at three quarters of its life: attention that waits 90 minutes is late. Same pull as any event,
            # so a promise past three quarters of its life still goes first. Guard 5 stops a second wake.
            # No words, no wake: an offer is the win plus what happened. The next read may have them.
            label = " ".join(str(w.get("label") or "").split())[:200]
            if now < end and label:
                out.append(("horizon", EVENT_DRIVE_CAP, f"this just won your attention: {label} [event_id {ref}]",
                            ref[:REF_CAP], (end - start).total_seconds(), None, event_damp_key(ATTENTION_WIN_FAMILY)))
            continue
        if w.get("family") == WANT_FAMILY:
            # At once, like a win, and quieted for each offer apart: an ignored one must not silence another want, or a plan
            # Orion made later for the same want.
            want_id = want_id_of(ref)
            label = " ".join(str(w.get("label") or "").split())[:200]
            if want_id is None or not label or now >= end or ref in has:
                continue
            if want_id in wants_had and now < start + WANT_WAIT_SHARE * (end - start):
                continue  # read together with what Prime already has of it; never for the offer's whole life
            why = ("a plan you made for a want came due" if plan_came_due(label) else
                   "a need of yours rose, and you named a want for it" if is_need_offer(w) else "something touched a want you hold")
            out.append(("horizon", EVENT_DRIVE_CAP, f"{why}: {label} [event_id {ref}]",
                        ref[:REF_CAP], max(1.0, (end - now).total_seconds()), None, event_damp_key(f"{WANT_FAMILY}:{ref.rsplit(':', 1)[-1]}")))
            continue
        if w.get("family") == SOMEONE_FAMILY:
            # At once, as a want is, and quieted for each offer apart: somebody's answer is no reason to miss somebody else's.
            label = " ".join(str(w.get("label") or "").split())[:200]
            if someone_of(ref) is not None and label and now < end and ref not in has:
                out.append(("horizon", EVENT_DRIVE_CAP, f"{SOMEONE_WHY}: {label} [event_id {ref}]", ref[:REF_CAP],
                            max(1.0, (end - now).total_seconds()), None, event_damp_key(f"{SOMEONE_FAMILY}:{ref.rsplit(':', 1)[-1]}")))
            continue
        if w.get("family") == NEED_FAMILY:
            label = " ".join(str(w.get("label") or "").split())[:200]
            if need_of(ref) is not None and label and now < end and ref not in has:
                out.append(("horizon", EVENT_DRIVE_CAP, f"a need of yours rose: {label} [event_id {ref}]", ref[:REF_CAP],
                            max(1.0, (end - now).total_seconds()), None, event_damp_key(f"{NEED_FAMILY}:{ref.rsplit(':', 1)[-1]}")))
            continue
        salience = w.get("salience")
        if not isinstance(salience, (int, float)) or salience < EVENT_WAKE_SALIENCE:
            continue  # an ordinary event waits in the frame for the next thought; it does not wake Prime
        drive = min(EVENT_DRIVE_CAP, horizon_drive(now - start, end - start))
        if drive <= 0.0:
            continue
        label = " ".join(str(w.get("label") or w.get("family") or "").split())[:160]
        content = (f"{label} ({w.get('family') or '?'}) stops being worth effort in "
                   f"{max(0.0, _hours(end - now)):.0f} h unless you take it up [event_id {ref}]")
        # (name, drive, content, ref, recover_sec, experience, damp_as)
        out.append(("horizon", drive, content, ref[:REF_CAP], (end - start).total_seconds(), None,
                    event_damp_key(w.get("family"))))
    return out


def horizon_needs(state: PrimeStateV1, now: datetime, *, taken_on: Iterable[str] = (),
                  horizon_of: Optional[Any] = None,
                  evidence_clock: bool = False) -> list[tuple[NeedName, float, str, str, float]]:
    """(name, drive, content, ref, recover_sec) per open concern. A concern taken on (its run is open) or already
    settled has nothing left to decide. ``horizon_of(concern)``: the intention adapter's deadline, or None.
    ``evidence_clock``: the content says a keep will not save it (PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED)."""
    skip = set(taken_on)
    out = []
    for c in state.concerns:
        if c.concern_id in skip or c.graded == "settled":
            continue
        ttl = concern_ttl(c)
        fade_at = c.last_evidence_at + ttl
        drive = horizon_drive(now - c.last_evidence_at, ttl)
        end, verb = fade_at, ("fades unless I act on it (keeping it does not renew it)" if evidence_clock
                              else "fades unless I keep it")
        deadline = horizon_of(c) if horizon_of is not None else None
        if deadline is not None and deadline > c.opened_at:
            d2 = horizon_drive(now - c.opened_at, deadline - c.opened_at)
            if d2 > drive:
                drive, end, verb = d2, deadline, "ends"
        if drive <= 0.0:
            continue
        left = max(0.0, _hours(end - now))
        what = "promise" if is_promise_concern(c) else "concern"
        content = f"{what} {c.text[:160]!r} {verb} in {left:.0f} h [prime_concern:{c.concern_id}]"
        out.append(("horizon", drive, content, f"prime_concern:{c.concern_id}", ttl.total_seconds()))
    return out


def is_outcome_surprisal(source_kind: Any, payload: Any) -> bool:
    """True when a row's surprise_nats is -ln p(outcome) of a stated p: its kind is one by construction, or its
    payload says ``surprise_kind = 'surprisal'``. A missing or other value (a KL act close, the cooling act) is False."""
    if str(source_kind or "") in OUTCOME_SURPRISAL_KINDS:
        return True
    return isinstance(payload, dict) and payload.get("surprise_kind") == SURPRISAL_KIND


# Prime's own thought act also reaches the now as an action_outcome row (dispatch_kind act:infer, target_id prime;
# live 11-24..12-01: 150 rows). Like prime_thought and Prime's own need bid, it is never a surprise for Prime: a
# thought that woke on its own last thought's surprise is a self-feeding loop. Prime's other acts (predict, ask,
# make) are bets about the world and do count.
PRIME_THOUGHT_ACT = ("act:infer", "prime")


def is_own_thought_act(source_kind: Any, payload: Any) -> bool:
    return (str(source_kind or "") == "action_outcome" and isinstance(payload, dict)
            and (payload.get("dispatch_kind"), payload.get("target_id")) == PRIME_THOUGHT_ACT)


# A choice in a pursuit (orion/pursuit/acts.py: open, pick up, what is next, stop) and the run of a turn it started by itself
# (services/orion-durable-runs/app/run_acts.py) are never a surprise for Prime either. Orion's own work
# would become a need, and the 2026-12-08 rule says it must not (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, Prime,
# "Not a wake"). An act row carries its actor as target_id (orion/grammar/act_ledger.py). The act stays in the diary; only hunger skips it.
# The same for what Orion says about somebody (orion/dig/someone.py): opening a person is Orion's own doing, and no news to them.
OWN_PURSUIT_ACTORS = (PURSUIT_ACTOR, PURSUIT_FAMILY, "orion.someone")


def is_own_pursuit_act(source_kind: Any, payload: Any) -> bool:
    return (str(source_kind or "") == "action_outcome" and isinstance(payload, dict)
            and payload.get("target_id") in OWN_PURSUIT_ACTORS and str(payload.get("dispatch_kind") or "").startswith("act:"))


# An act that bets output_used (act consequence bets Patch 1b) is held out of the surprise need until Patch 3. The
# spec's rule: hunger must not read the output_used posterior until at least 3 organs cite act output and no one of
# them holds more than 70% of the cites. Today every credited use comes from one site, the chat stance's day
# citations (#4295), so a use of an act whose family is priced near the 0.01 floor would score ~4.6 nats and wake
# Prime on a single reader's habit (Orion's review of #4263, round 2, question 3). Counted in the log line
# (skipped_output_used), never read. Patch 3 replaces this hold with the citing-organ gate, and only while
# ACT_CONSEQUENCE_READERS_LIVE is True (orion/act_consequence.py; ships False). While the switch is off the hold stays.
# Fails closed (Orion's review of #4263, round 3, question 4): an act row whose payload names no signal is held too.
# Every act close since the act-surprise switch carries signal_id (the column is in substrate_action_outcomes' dedup
# key, and the action_outcome reader copies it), so only a row from an unknown path lacks it; holding it means an
# output_used use can never reach hunger through such a row. Lifting this hold also means rewording surprise_needs'
# "nobody has used it yet": for a used output_used act, the surprise IS that it was used
# (orion/prime/tests/test_prime_hunger.py pins both together).
HELD_ACT_SIGNAL = "output_used"


def is_held_output_used_act(source_kind: Any, payload: Any, *,
                           citing: Optional[dict[str, Any]] = None,
                           live: Optional[bool] = None) -> bool:
    if str(source_kind or "") != "action_outcome" or not isinstance(payload, dict):
        return False
    # Fails closed even when ACT_CONSEQUENCE_READERS_LIVE is True and the citing gate is open.
    if str(payload.get("dispatch_kind") or "").startswith("act:") and not payload.get("signal_id"):
        return True
    if payload.get("signal_id") != HELD_ACT_SIGNAL:
        return False
    from orion.act_consequence import hold_output_used
    return hold_output_used(live=live, citing=citing)


# An unusual change a sentinel saw (issue #5158). It counts only when SENTINEL_HUNGER_ROAD is true in
# orion-durable-runs, which filters (orion-mind has the same setting and asks for both), and only when the look found that nothing of Orion's could have caused it:
# false, unknown and missing all fail. Every other kind of row passes.
SENTINEL_KIND = "exploration_finding"
# The same rule for the two queries that repeat hunger's filter (orion-durable-runs app/temporal_self_store.py HUNGER_SURPRISES_SQL and
# app/relief_store.py SURPRISE_SQL). Alias e; %(sentinel_road)s is the setting. Its tests/test_exploration_finding_postgres.py holds the three together.
SENTINEL_COUNTS_SQL = (f"(e.source_kind <> '{SENTINEL_KIND}'"
                       " OR (%(sentinel_road)s AND coalesce(e.payload_json->'independent' = 'true'::jsonb, false)))")


# The whole rule in SQL, for the reads that repeat it: orion-durable-runs app/temporal_self_store.py HUNGER_SURPRISES_SQL (what makes Prime
# hungry), app/relief_store.py SURPRISE_SQL (what the relief learner counts) and scripts/analysis/prime_picture_holdback.py --hunger.
# One text, so they can not disagree. Alias e. coalesce: a row with no surprise_kind key must read FALSE, not NULL.
HUNGER_OUTCOME = ("(e.source_kind = ANY(%(outcome_kinds)s)"
                  " OR coalesce(e.payload_json->>'surprise_kind', '') = 'surprisal')")
# is_own_thought_act: Prime's own thought act (action_outcome act:infer by prime) never wakes it.
HUNGER_OWN_THOUGHT = ("(e.source_kind = 'action_outcome'"
                      " AND coalesce(e.payload_json->>'dispatch_kind', '') = 'act:infer'"
                      " AND coalesce(e.payload_json->>'target_id', '') = 'prime')")
# is_own_pursuit_act: neither a choice Orion made in a pursuit nor a turn it started wakes Prime.
_OWN_PURSUIT_IN = ", ".join("'" + a + "'" for a in OWN_PURSUIT_ACTORS)     # apart: Python 3.10 reads no quote of the same kind inside an f-string
HUNGER_OWN_PURSUIT = ("(e.source_kind = 'action_outcome'"
                      " AND coalesce(e.payload_json->>'dispatch_kind', '') LIKE 'act:%%'"
                      f" AND coalesce(e.payload_json->>'target_id', '') IN ({_OWN_PURSUIT_IN}))")
# is_held_output_used_act: an output_used act's outcome is held out until Patch 3's citing-organ gate,
# and so is an act row that names no signal (fails closed; Orion's review of #4263, round 3, question 4).
# Durable-runs runs HUNGER_COUNTS_SQL on psycopg (and Hub's seed path does not use this clause); using left()
# avoids driver-specific percent escaping altogether. A real-Postgres fixture holds a no-signal act row
# (services/orion-durable-runs/tests/test_prime_hunger_sql_postgres.py).
_HUNGER_NO_SIGNAL_ACT_SQL = ("(e.source_kind = 'action_outcome'"
                             " AND left(coalesce(e.payload_json->>'dispatch_kind', ''), 4) = 'act:'"
                             " AND coalesce(e.payload_json->>'signal_id', '') = '')")
_HUNGER_HELD_OUTPUT_USED_SQL = ("(e.source_kind = 'action_outcome'"
                                " AND (coalesce(e.payload_json->>'signal_id', '') = 'output_used'"
                                " OR (left(coalesce(e.payload_json->>'dispatch_kind', ''), 4) = 'act:'"
                                " AND coalesce(e.payload_json->>'signal_id', '') = '')))")
# While ACT_CONSEQUENCE_READERS_LIVE is False (ships False), hunger SQL still holds output_used and no-signal acts.
# When the switch is on, SQL lets output_used rows through so is_held_output_used_act can apply the citing-organ gate,
# while no-signal act rows stay held in SQL (and fail closed in Python too).
HUNGER_HELD_OUTPUT_USED = _HUNGER_NO_SIGNAL_ACT_SQL if ACT_CONSEQUENCE_READERS_LIVE else _HUNGER_HELD_OUTPUT_USED_SQL
HUNGER_COUNTS_SQL = (f"{HUNGER_OUTCOME} AND NOT {HUNGER_OWN_THOUGHT} AND NOT {HUNGER_OWN_PURSUIT} AND NOT {HUNGER_HELD_OUTPUT_USED}"
                     f" AND {SENTINEL_COUNTS_SQL}")
# Relief still holds output_used even if the switch flips: the learner is not a Patch 3 hunger reader.
HUNGER_COUNTS_SQL_RELIEF = (
    f"{HUNGER_OUTCOME} AND NOT {HUNGER_OWN_THOUGHT} AND NOT {HUNGER_OWN_PURSUIT} AND NOT {_HUNGER_HELD_OUTPUT_USED_SQL}"
    f" AND {SENTINEL_COUNTS_SQL}"
)
# Which use ends a surprise's pull (alias u). A cite that code expanded does not: a stance arc cite ('...|arc:<id>', #4097) and a
# reverie seed cite ('...|seed:<ref>', #4090), #4186. A cite by any organ does, Understanding's too.
HUNGER_USED_SQL = sql_model_cite("u.citing_ref")


def sentinel_counts(source_kind: Any, payload: Any, road: bool) -> bool:
    if str(source_kind or "") != SENTINEL_KIND:
        return True
    return road is True and isinstance(payload, dict) and payload.get("independent") is True


def pick_surprises(rows: Iterable[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """At most ``cap`` rows (each with ``source_kind``, ``surprise_nats``, ``event_id``), ordered by s, largest first.
    Pass 1 takes each kind's single most surprising row, in order of s, until the cap is full; pass 2 fills the
    remaining places by s across all kinds. So every kind with a row gets a place whenever at most ``cap`` kinds
    have rows, and the cap always wins. Ties: newest first, then event id (deterministic)."""
    def key(r: dict[str, Any]) -> tuple:
        at = r.get("occurred_at")
        ts = at.timestamp() if isinstance(at, datetime) else 0.0
        return (-float(r.get("surprise_nats") or 0.0), -ts, str(r.get("event_id") or ""))

    ordered = sorted(rows, key=key)
    if cap <= 0:
        return []
    first: dict[str, dict[str, Any]] = {}
    for r in ordered:
        first.setdefault(str(r.get("source_kind") or ""), r)
    chosen = sorted(first.values(), key=key)[:cap]
    taken = {id(r) for r in chosen}
    chosen += [r for r in ordered if id(r) not in taken][:cap - len(chosen)]
    return sorted(chosen, key=key)


def surprise_drive(nats: float) -> float:
    """1 - stated chance of what happened (1 - e^-s), only for an outcome surprisal of at least ln 10; else 0."""
    if not math.isfinite(nats) or nats < SURPRISE_BAR_FLOOR:
        return 0.0
    return _clamp(1.0 - math.exp(-nats))


def chance_words(source_kind: Any, chance: float) -> str:
    """Where the chance came from, said truthfully (Orion's review of #4086, question 3). A forecast states its own p.
    An act's p is the act ledger's running estimate for that kind of act (verb, actor, signal), stamped at open: a
    base rate for the family, not a chance Orion stated for this one act. A finding bet's p is the one Orion stated in
    the run's bet clause, so it is said as Orion's own bet."""
    if str(source_kind or "") == GUESS_KIND:
        return f"your own guess, made from your picture of what is going on, gave what happened a {chance:.1%} chance"
    if str(source_kind or "") in OUTCOME_SURPRISAL_KINDS:
        return f"the forecast gave what happened a {chance:.1%} chance"
    if str(source_kind or "") in STATED_BET_KINDS:
        from orion.curiosity.finding_bet import P_MIN
        # At the bound the stated chance may have been clamped (you wrote 99.9%, it was scored at 98%), so the true
        # chance you gave what happened is at most the bound (Orion's review of PR #4819, round 3, q2).
        at = f"{P_MIN:.1%} or smaller" if chance <= P_MIN + 1e-9 else f"{chance:.1%}"
        return f"your own bet in a curiosity run gave what happened a {at} chance"
    if str(source_kind or "") == SENTINEL_KIND:
        return f"a sentinel's forecast gave what it saw a {chance:.1%} chance"
    return f"the act ledger's estimate for this kind of act gave what happened a {chance:.1%} chance"


def surprise_needs(inputs: Optional[dict[str, Any]], *, sentinel_road: bool = False) -> list[tuple[NeedName, float, str, str, float]]:
    """``sentinel_road``: orion-mind's SENTINEL_HUNGER_ROAD. A sentinel's change counts only with that setting and orion-durable-runs' own
    both true. orion-durable-runs also leaves out each change not found to be independent of Orion's acts, so its rows are not graded again."""
    open_ = sentinel_road and (inputs or {}).get("sentinel_hunger_road") is True
    out = []
    for s in (inputs or {}).get("surprises") or []:
        if s.get("source_kind") == "exploration_finding" and not open_:
            continue
        drive = surprise_drive(float(s.get("surprise_nats") or 0.0))
        if drive <= 0.0:
            continue
        head = f"{s.get('organ') or '?'}: "
        tail = (f" -- {float(s['surprise_nats']):.2f} nats: "
                f"{chance_words(s.get('source_kind'), math.exp(-float(s['surprise_nats'])))}")
        from orion.act_consequence import readers_live
        verdict = str(s.get("verdict") or "")
        if readers_live() and str(s.get("signal_id") or "") == HELD_ACT_SIGNAL:
            if verdict.endswith("true") or s.get("claim_upheld") is True:
                extra = "; this output was used"
            elif verdict.endswith("false") or s.get("claim_upheld") is False:
                extra = "; this output was not used"
            else:
                extra = "; nobody has used it yet"
        else:
            extra = "; nobody has used it yet"
        cite = f" [experience:{s['event_id']}]"
        # What gives way when the line is too long (compute_needs cuts content at CONTENT_CAP): first the stock
        # "nobody has used it yet", then the label, then the explanation; never the cite. The cite is bookkeeping
        # (record_use; Prime cannot open an experience by id), so the label is the need's only subject and outlives
        # the boilerplate (Orion's review of PR #4819, round 2, q5).
        full = " ".join(str(s.get("label") or s.get("source_kind") or "").split())[:160]
        budget = max(0, CONTENT_CAP - len(cite))
        if len(head) + len(full) + len(tail) + len(extra) > budget:
            extra = ""
        label = full[:max(0, budget - len(head) - len(tail) - len(extra))]
        content = f"{head}{label}{tail}{extra}"[:budget] + cite
        out.append(("surprise", drive, content, f"experience:{s['event_id']}", SURPRISE_RECOVERY.total_seconds()))
    return out


def conversation_gaps(times: Sequence[datetime]) -> list[timedelta]:
    """Gaps between Juniper's conversations: consecutive message gaps of at least ``CONVERSATION_PAUSE``."""
    ts = sorted(times)
    return [b - a for a, b in zip(ts, ts[1:]) if b - a >= CONVERSATION_PAUSE]


def connection_drive(times: Sequence[datetime], now: datetime) -> Optional[float]:
    """Share of her past gaps between conversations strictly shorter than the current gap. None: too little
    history to say what her usual gap is (unknown, never "calm"). 0 while the current gap is a pause."""
    gaps = conversation_gaps(times)
    if len(gaps) < MIN_HISTORY or not times:
        return None
    current = now - max(times)
    if current < CONVERSATION_PAUSE:
        return 0.0
    return sum(1 for g in gaps if g < current) / len(gaps)


def _silence_ref(juniper: Mapping[str, Any]) -> str:
    return f"chat_history_log:{juniper.get('last_chat_id') or 'unknown'}"


def connection_needs(inputs: Optional[dict[str, Any]], now: datetime) -> list[tuple[NeedName, float, str, str, float]]:
    j = (inputs or {}).get("juniper") or {}
    times = [t if isinstance(t, datetime) else datetime.fromisoformat(str(t).replace("Z", "+00:00"))
             for t in j.get("message_times") or []]
    drive = connection_drive(times, now)
    if not drive:
        return []
    gaps = sorted(conversation_gaps(times))
    median = gaps[len(gaps) // 2]
    since = _hours(now - max(times))
    quote = " ".join(str(j.get("last_prompt") or "").split())[:200]
    # The ref (guard 5's key, the trace) is the message itself, so one silence is one line even after the chronicle
    # ingests the chat turn and it becomes citable.
    ref = _silence_ref(j)
    exp = str(j["last_event_id"]) if j.get("last_event_id") else None
    tail = f"[experience:{exp}]" if exp else f"(chat {j.get('last_chat_id') or '?'}, not yet an experience you can cite)"
    content = (f"Juniper last wrote {since:.0f} h ago; her usual gap between conversations is {_hours(median):.0f} h. "
               f"Her last message: {quote!r} {tail}")
    return [("connection", drive, content[:CONTENT_CAP], ref[:REF_CAP], max(median.total_seconds(), 3600.0), exp)]


def learning_drive(direction: Any, p_value: Any) -> float:
    """1 - the two-sided p-value of the skill change. 0 unless better or worse; 0 when the p-value is unreadable."""
    if direction not in ("better", "worse"):
        return 0.0
    try:
        p = float(p_value)
    except (TypeError, ValueError):
        return 0.0
    return _clamp(1.0 - p) if math.isfinite(p) else 0.0


def learning_needs(learning: Optional[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """``learning``: orion-prediction GET /learning-progress as read (None = unread)."""
    out = []
    for s in (learning or {}).get("series") or []:
        sid = str(s.get("series_id") or "")
        drive = learning_drive(s.get("direction"), s.get("p_value"))
        if drive <= 0.0 or not sid:
            continue
        recent, prior = s.get("recent") or {}, s.get("prior") or {}
        try:
            rs, ps = float(recent["mean_skill"]), float(prior["mean_skill"])
        except (KeyError, TypeError, ValueError):
            continue
        name = LEARNING_LABELS.get(sid, sid)
        word = "better" if s.get("direction") == "better" else "worse"
        ref = f"learning:{sid}:{word}"
        content = (f"Your {name} forecasts got {word} this week: skill against the naive baseline went from "
                   f"{ps:.2f} ({prior.get('start')} to {prior.get('end')}) to {rs:.2f} ({recent.get('start')} to "
                   f"{recent.get('end')}), with the same models on both sides [{ref}]")
        out.append(("learning", drive, content, ref, LEARNING_RECOVERY.total_seconds(), None, f"learning:{sid}"))
    return out


# --- guards ---------------------------------------------------------------------------------------------------


def damp_factor(needs: PrimeNeedsStateV1, key: str, now: datetime) -> float:
    """Guard 1: the multiplier now on the drive of needs with damp key ``key`` (``NeedV1.damp_key``: the need name,
    or ``event_damp_key(family)``; 1 = undamped), recovering linearly over its horizon."""
    d = needs.damp.get(key)
    if d is None:
        return 1.0
    left = 1.0 - (now - d.at).total_seconds() / d.recover_sec
    return 1.0 if left <= 0 else _clamp(1.0 - (1.0 - d.factor) * left)


def compute_needs(state: PrimeStateV1, now: datetime, inputs: Optional[dict[str, Any]], *,
                  taken_on: Iterable[str] = (), horizon_of: Optional[Any] = None,
                  events: Optional[dict[str, Any]] = None, evidence_clock: bool = False,
                  learning: Optional[dict[str, Any]] = None, sentinel_road: bool = False,
                  readers_live: Optional[bool] = None) -> list[NeedV1]:
    """Every need with drive above 0, strongest (damped) first. ``inputs``: the durable-runs hunger read
    (TemporalHungerInputsV1 as a dict; None = unread). ``events``: the funded event wants Prime read this tick.
    ``learning``: the orion-prediction GET /learning-progress read (None = unread). ``sentinel_road``: SENTINEL_HUNGER_ROAD."""
    from orion.act_consequence import use_drop_needs
    raw = [*horizon_needs(state, now, taken_on=taken_on, horizon_of=horizon_of, evidence_clock=evidence_clock),
           *event_horizon_needs(state, now, events),
           *surprise_needs(inputs, sentinel_road=sentinel_road), *connection_needs(inputs, now), *learning_needs(learning),
           *use_drop_needs([
               d.model_dump() if hasattr(d, "model_dump") else d
               for d in ((inputs or {}).get("use_drops") or [])
           ], live=readers_live)]
    out = []
    for name, drive, content, ref, recover, *extra in raw:
        drive = _clamp(drive)
        if drive <= 0.0:
            continue
        experience = extra[0] if extra else None
        damp_as = extra[1][:REF_CAP] if len(extra) > 1 and extra[1] is not None else None
        damped = _clamp(drive * damp_factor(state.needs, damp_as or name, now))
        out.append(NeedV1(name=name, drive=drive, damped=damped, content=content[:CONTENT_CAP], ref=ref[:REF_CAP],
                          recover_sec=recover, experience=experience, damp_as=damp_as))
    out.sort(key=lambda n: (-n.damped, -n.drive, n.key))
    return out


def thoughts_in_window(needs: PrimeNeedsStateV1, now: datetime) -> int:
    return sum(1 for t in needs.thoughts_at if now - t < BUDGET_WINDOW)


def budget_spent(needs: PrimeNeedsStateV1, now: datetime, budget: int = DAILY_BUDGET) -> bool:
    return thoughts_in_window(needs, now) >= budget


def may_fire(need: NeedV1, needs: PrimeNeedsStateV1) -> bool:
    """Guard 5: this content line has not woken Prime yet, or its raw drive rose by at least ``MIN_RISE`` since."""
    f = needs.fired.get(need.key)
    return f is None or need.drive >= f.drive + MIN_RISE - 1e-9


USE_DROP_REARM_WINDOW = timedelta(days=14)  # both 7-day drop windows are newer than the last wake


def track_troughs(state: PrimeStateV1, needs_now: Sequence[NeedV1], *, events_read: bool = True,
                  hunger_read: bool = True, learning_read: bool = True,
                  now: Optional[datetime] = None) -> PrimeStateV1:
    """Guard 5's memory: for every content line that fired, keep the lowest raw drive seen since. A line absent now
    counts as drive 0 only where its absence means it fell:

    * a held concern (``prime_concern:``): kept, dropped or faded -- always known;
    * an event want's line: only when the event wants were read this tick (``events_read``);
    * connection: only when the hunger read is current (``hunger_read``);
    * learning: only when the learning-progress read is current (``learning_read``): the series read flat again;
    * use_drop (``surprise:use_drop:<actor>``): only when the hunger read is current AND both 7-day windows are newer
      than the last wake (``USE_DROP_REARM_WINDOW``), so a flapping citing gate cannot re-fire the same drop mid-week;
    * other surprise: never. An experience's surprisal is fixed; it leaves the read when cited, aged out or cut by the
      read's cap, none of which is the same surprise becoming calm.
    An unread source is unknown, not calm, and must not re-arm its lines."""
    if not state.needs.fired:
        return state
    now_drive = {n.key: n.drive for n in needs_now}
    fired = {}
    changed = False
    for key, f in state.needs.fired.items():
        name, _, ref = key.partition(":")
        if key in now_drive:
            d = now_drive[key]
        elif name == "horizon" and ref.startswith("prime_concern:"):
            d = 0.0
        elif name == "horizon" and ref.startswith((ATTENTION_WIN_REF, WANT_REF, NEED_REF)):
            d = f.drive  # never: its line leaves when Prime takes it up, and an offer wakes Prime once
        elif name == "horizon":
            d = 0.0 if events_read else f.drive
        elif name == "connection":
            d = 0.0 if hunger_read else f.drive
        elif name == "learning":
            d = 0.0 if learning_read else f.drive
        elif name == "surprise" and ref.startswith("use_drop:"):
            window_fresh = now is not None and (now - f.at) >= USE_DROP_REARM_WINDOW
            d = 0.0 if (hunger_read and window_fresh) else f.drive
        else:
            d = f.drive
        if d < f.drive:
            fired[key] = f.model_copy(update={"drive": d})
            changed = True
        else:
            fired[key] = f
    if not changed:
        return state
    return state.model_copy(update={"needs": state.needs.model_copy(update={"fired": fired})})


def offers_of_needs(needs_now: Sequence[NeedV1], events: Optional[dict[str, Any]], now: datetime) -> dict[str, str]:
    """Need key -> the event_ref of the open offer that this rise of the need already has (guard 6)."""
    listed = (events or {}).get("wants") or []
    found = {n.key: offer_of(n.name, n.ref, listed, now) for n in needs_now if n.name in REACHING_NEEDS}
    return {key: ref for key, ref in found.items() if ref is not None}


def held_back(needs_now: Sequence[NeedV1], offers: Mapping[str, str], risen_at: Mapping[str, datetime], now: datetime,
              reached: Collection[str] = ()) -> tuple[set[str], dict[str, datetime]]:
    """Guard 6: (the need keys that do not wake Prime now, when each need passed the bar). ``risen_at``: what the last tick returned.
    ``reached``: the needs whose rise had its thought, and their offers (``track_rises``)."""
    up = {n.key: risen_at.get(n.key, now) for n in needs_now if n.name in REACHING_NEEDS and n.drive >= THRESHOLD}
    waiting = {key for key, at in up.items() if now - at < OFFER_WAIT}
    return waiting | set(offers) | set(reached), up


def _event_key(event_ref: str) -> str:
    return f"horizon:{event_ref}"


def track_rises(state: PrimeStateV1, needs_now: Sequence[NeedV1], offers: Mapping[str, str], now: datetime, *,
                hunger_read: bool = True, learning_read: bool = True, silence: Optional[str] = None) -> PrimeStateV1:
    """Guard 6's memory, after ``track_troughs``: which rises had their thought. A rise is forgotten when its need is gone from what was
    read: her next message, or a series under the bar. ``silence`` (``silence_key``): the silence that goes on by what was read. It is never
    forgotten: her usual gap moves under it, so its need can go to nothing and rise again while she has not written. A surprise that is missing may only be crowded out, so it is kept for a day.
    One that woke Prime before this memory was kept counts too. Each offer of such a rise is remembered beside it, by its own ref, for as
    long as it can be listed: a need that is gone or unread must not leave its offer free to wake Prime."""
    now_drive = {n.key: n.drive for n in needs_now if n.name != "learning" or n.drive >= THRESHOLD}
    read = {"connection": hunger_read, "learning": learning_read}

    def over(key: str, at: datetime) -> bool:
        if key in now_drive or key == silence:
            return False
        if key.startswith("surprise:use_drop:"):
            return hunger_read and (now - at) >= USE_DROP_REARM_WINDOW
        return read.get(key.partition(":")[0], now - at >= BUDGET_WINDOW)

    reached = {key: at for key, at in state.needs.reached.items() if not over(key, at)}
    fired = state.needs.fired
    for n in needs_now:
        if n.name not in REACHING_NEEDS or n.key not in now_drive or n.key in reached:
            continue
        own, event_key = fired.get(n.key), _event_key(offers.get(n.key, ""))
        if own is not None and own.drive >= THRESHOLD:  # guard 5 lowers it when the need goes
            reached[n.key] = own.at
        elif event_key in reached or event_key in fired:
            reached[n.key] = reached.get(event_key) or fired[event_key].at
    # The rises known before this tick count here: the need can go in the very tick its offer is first listed.
    rises = [key.split(":", 1) for key in {**state.needs.reached, **reached} if not key.startswith("horizon:")]
    late = {_event_key(ref) for key, ref in offers.items() if key in reached}
    late |= {n.key for n in needs_now if n.name == "horizon" and n.key not in reached and any(is_offer_of(name, ref, n.ref, now) for name, ref in rises)}
    reached.update({key: now for key in late if key not in reached})
    if reached == state.needs.reached:
        return state
    return state.model_copy(update={"needs": state.needs.model_copy(update={"reached": reached})})


def note_offers_shown(state: PrimeStateV1, offers: Mapping[str, str], now: datetime, listed: Iterable[str] = ()) -> PrimeStateV1:
    """A thought that reached the model had these offers in its frame, whatever woke it (guard 6). ``listed``: every need's offer in the
    frame, also one whose need could not be read."""
    keys = [*offers, *(_event_key(ref) for ref in (*offers.values(), *listed))]
    if not keys:
        return state
    return state.model_copy(update={"needs": state.needs.model_copy(update={
        "reached": {**state.needs.reached, **{key: now for key in keys if key not in state.needs.reached}}})})


# --- one silence, one message (ORION_NEED_REACH_ENABLED) ---------------------------------------------------------
# A silence of Juniper's makes one offer, so the offer's ref names the silence. The limit is on what the offer leads to and on nothing
# else Prime writes to her. orion-mind applies it (services/orion-mind/app/prime_gate_side.py).


def note_silence_offers(state: PrimeStateV1, events: Optional[dict[str, Any]]) -> PrimeStateV1:
    """Remember the offers a silence brought, for as long as Prime can hold a concern about one."""
    had = state.needs.silence_offers
    new = [str(e.get("event_ref")) for e in (events or {}).get("wants") or [] if need_brought(e) == "connection"]
    if all(ref in had for ref in new):
        return state
    known = {**had, **{ref: None for ref in new if ref not in had}}
    return _with_silence_offers(state, dict(list(known.items())[-MAX_SILENCE_OFFERS:]))


def silences_acted_on(state: PrimeStateV1, answer: Any, woke_ref: Optional[str]) -> list[str]:
    """The silence offers a message in this answer comes from. None when it picks or acts on a concern that is not from a silence: the
    words are then about that, and in doubt they go. A drop or an add counts only when nothing was picked or acted on, and nothing else
    was dropped or added. A bare keep never counts, or a held concern would stand in the way of every other word to her."""
    if getattr(answer.move, "kind", None) == TAKE_UP_WANT:      # a want no silence brought (orion/prime/wants_menu.py)
        return []
    silences = state.needs.silence_offers
    of = {c.concern_id: c.event_ref for c in (*state.concerns, *state.waiting)}
    added = [a.event_id for a in answer.concerns.add]
    ids = [answer.pick, getattr(answer.move, "concern_id", None), *(m.concern_id for m in answer.take_on)]
    chosen = [of[i] for i in ids if i in of] + (added[:1] if "new" in ids else [])
    if any(ref not in silences for ref in chosen):
        return []
    edited = [] if chosen else [*added, *(of[d.concern_id] for d in answer.concerns.drop if d.concern_id in of)]
    if any(ref not in silences for ref in edited):
        edited = []
    return [ref for ref in silences if ref in (woke_ref, *chosen, *edited)]


def silence_key(inputs: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The need key of the silence that goes on, by her last message as read. None when it is unread or has no id."""
    juniper = (inputs or {}).get("juniper") or {}
    return f"connection:{_silence_ref(juniper)[:REF_CAP]}" if juniper.get("last_chat_id") is not None else None


def silence_goes_on(offer_ref: str, inputs: Optional[Mapping[str, Any]]) -> bool:
    """Whether her last message is still the one this offer's silence began with. The offer's ref is a hash of that message's id."""
    juniper = (inputs or {}).get("juniper") or {}
    return juniper.get("last_chat_id") is not None and is_offer_of("connection", _silence_ref(juniper)[:REF_CAP], offer_ref, datetime.min)


def note_message(state: PrimeStateV1, refs: Collection[str], now: datetime) -> PrimeStateV1:
    return _with_silence_offers(state, {ref: now if ref in refs else at for ref, at in state.needs.silence_offers.items()})


def _with_silence_offers(state: PrimeStateV1, offers: dict[str, Optional[datetime]]) -> PrimeStateV1:
    return state.model_copy(update={"needs": state.needs.model_copy(update={"silence_offers": offers})})


def without_reaches(state: PrimeStateV1) -> PrimeStateV1:
    """The switch is off: the state is saved as it was before there was one."""
    if not state.needs.reached and not state.needs.silence_offers:
        return state
    return state.model_copy(update={"needs": state.needs.model_copy(update={"reached": {}, "silence_offers": {}})})


def pick_wake(needs_now: Sequence[NeedV1], state: PrimeStateV1, now: datetime, *, threshold: float = THRESHOLD,
              budget: int = DAILY_BUDGET, held: Collection[str] = ()) -> Optional[NeedV1]:
    """The need that wakes Prime now, or None: the strongest damped need at or over the threshold that guard 5
    allows; never while the daily budget is spent (guard 4). ``held``: the keys guard 6 holds back."""
    if budget_spent(state.needs, now, budget):
        return None
    for n in needs_now:
        if n.damped >= threshold and n.key not in held and may_fire(n, state.needs):
            return n
    return None


def note_thought(state: PrimeStateV1, now: datetime, fired: Optional[NeedV1], *, agenda: bool = False,
                 with_it: Sequence[NeedV1] = ()) -> PrimeStateV1:
    """A thought started (the model was reached): count it for the budget; record the content line that woke it.
    ``with_it``: the needs whose offer that line is (guard 6); they fired too.
    ``agenda``: the agenda woke it, so it is on the agenda's own list (8 a day) and not on this one."""
    if agenda:
        kept = [t for t in state.agenda_thoughts_at if now - t < BUDGET_WINDOW]
        return state.model_copy(update={"agenda_thoughts_at": [*kept, now]})
    n = state.needs
    thoughts = [t for t in n.thoughts_at if now - t < BUDGET_WINDOW] + [now]
    fired_map = dict(n.fired)
    if fired is not None:
        fired_map.update({n.key: NeedFiredV1(drive=n.drive, at=now) for n in (*with_it, fired)})
        if len(fired_map) > MAX_FIRED:
            fired_map = dict(sorted(fired_map.items(), key=lambda kv: kv[1].at)[-MAX_FIRED:])
    return state.model_copy(update={"needs": n.model_copy(update={"thoughts_at": thoughts, "fired": fired_map})})


def after_answer(state: PrimeStateV1, shown: Sequence[NeedV1], now: datetime, *, acted: bool,
                 touched: Iterable[str] = (), woke_ref: Optional[str] = None) -> PrimeStateV1:
    """Guard 1: a thought that was shown needs and changed nothing halves each shown need (by damp key,
    ``NeedV1.damp_key``), except needs whose ref is in ``touched`` (the thought answered that one). A damp key with
    any answered need is not halved. Kept concerns answer ``horizon`` (evidence clock off; with it on the runtime
    passes no kept ids); they never shield an event want's key (#3552)."""
    if acted or not shown:
        return state
    if str(woke_ref or "").startswith(ATTENTION_WIN_REF):
        # An attention win is an experiment with a held-back arm: a thought it woke must leave Prime's other needs as they
        # were, or ignoring an offer would quiet a surprise that still wakes Prime in the held-back arm.
        return state
    hit = set(touched)
    answered = {n.damp_key for n in shown if n.ref in hit}
    damp = dict(state.needs.damp)
    # An ignored win quiets its own SOURCE for a day, before the coin flip (win_offers.source_is_quiet). Halving here is per
    # family, so one ignored room win would silence every other source, after the coin.
    seen: set[str] = answered | {event_damp_key(ATTENTION_WIN_FAMILY)}
    for n in shown:
        k = n.damp_key
        if k in seen:
            continue
        seen.add(k)
        damp[k] = NeedDampV1(factor=_clamp(damp_factor(state.needs, k, now) * DAMPING), at=now,
                             recover_sec=n.recover_sec)
    return state.model_copy(update={"needs": state.needs.model_copy(update={"damp": damp})})


def answered_refs(*, kept: Iterable[str] = (), dropped: Iterable[str] = (), added_event_refs: Iterable[str] = (),
                  cited: Iterable[str] = ()) -> set[str]:
    """The need refs a thought answered: ``prime_concern:<id>`` for each concern kept or dropped (``dropped`` items
    may carry a reason after the id), each event it took up as a concern, ``experience:<id>`` for each cite."""
    out = {f"prime_concern:{c}" for c in kept}
    out |= {f"prime_concern:{str(d).split(' ', 1)[0]}" for d in dropped}
    out |= {str(e) for e in added_event_refs if e}
    out |= {f"experience:{c}" for c in cited}
    return out


def prune(state: PrimeStateV1, now: datetime) -> PrimeStateV1:
    """Drop recovered halvings and budget entries outside the window (keeps the saved state small)."""
    woke = [t for t in state.agenda_thoughts_at if now - t < BUDGET_WINDOW]
    if woke != state.agenda_thoughts_at:
        state = state.model_copy(update={"agenda_thoughts_at": woke})
    n = state.needs
    damp = {k: d for k, d in n.damp.items() if (now - d.at).total_seconds() < d.recover_sec}
    thoughts = [t for t in n.thoughts_at if now - t < BUDGET_WINDOW]
    if damp == n.damp and thoughts == n.thoughts_at:
        return state
    return state.model_copy(update={"needs": n.model_copy(update={"damp": damp, "thoughts_at": thoughts})})


# --- what Prime sees, and the trace ------------------------------------------------------------------------------


def shown_needs(needs_now: Sequence[NeedV1], woke: Optional[NeedV1] = None) -> list[NeedV1]:
    """At most MAX_SHOWN, strongest first, and always the need that woke the thought (first)."""
    if woke is None:
        return list(needs_now[:MAX_SHOWN])
    rest = [n for n in needs_now if n.key != woke.key]
    return [woke, *rest[:MAX_SHOWN - 1]]


def frame_lines(needs_now: Sequence[NeedV1], woke: Optional[NeedV1], *, unread: Optional[str] = None,
                learning_unread: Optional[str] = None) -> list[str]:
    """Content lines only, strongest first; the one that woke this thought is marked. No numbers (spec)."""
    lines = [f"- [{n.name}] {n.content}" + (" (this is what woke you)" if woke is not None and n.key == woke.key else "")
             for n in shown_needs(needs_now, woke)]
    if unread:
        lines.append(f"(surprise and connection could not be read: {unread})")
    if learning_unread:
        lines.append(f"(whether your forecasts are improving could not be read: {learning_unread})")
    return lines or ["(nothing is pulling at you right now)"]


def woke_prefix(need: NeedV1) -> str:
    """The trace (module docstring): ``woke: need:<name> <ref>``."""
    return f"woke: need:{need.name} {need.ref}"


def parse_woke_need(note: Optional[str]) -> Optional[tuple[str, str]]:
    """(need name, ref) from a thought act's close note, or None when a pending change woke it."""
    m = WOKE_NEED_RE.match(note or "")
    return (m.group(1), m.group(2)) if m else None


__all__ = [
    "OFFER_WAIT", "held_back", "note_message", "note_offers_shown", "note_silence_offers", "offers_of_needs", "silence_goes_on", "silence_key", "silences_acted_on",
    "track_rises", "without_reaches",
    "BUDGET_WINDOW", "CONVERSATION_PAUSE", "EVENT_DAMP_PREFIX", "EVENT_DRIVE_CAP", "EVENT_WAKE_SALIENCE",
    "PRIME_NEED_EVENT_PREFIX", "event_damp_key", "event_horizon_needs", "DAILY_BUDGET", "DAMPING", "MIN_HISTORY",
    "LEARNING_RECOVERY", "learning_drive", "learning_needs",
    "MIN_RISE", "NEED_NAMES", "NeedDampV1",
    "NeedFiredV1", "NeedName", "NeedV1", "OUTCOME_SURPRISAL_KINDS", "PrimeNeedsStateV1", "STATED_BET_KINDS",
    "SURPRISAL_KIND",
    "PRIME_THOUGHT_ACT", "SURPRISE_BAR_FLOOR", "SURPRISE_BAR_NATS", "THRESHOLD", "WOKE_NEED_RE", "is_outcome_surprisal",
    "is_own_pursuit_act", "is_own_thought_act", "pick_surprises", "chance_words",
    "after_answer", "answered_refs", "budget_spent", "compute_needs", "connection_drive", "conversation_gaps", "damp_factor",
    "frame_lines", "horizon_drive", "horizon_needs", "may_fire", "note_thought", "parse_woke_need", "pick_wake",
    "prune", "shown_needs", "surprise_drive", "thoughts_in_window", "track_troughs", "woke_prefix",
]
