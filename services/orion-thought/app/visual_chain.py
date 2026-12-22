"""Reverie VISUAL chain — Patch 2 of docs/superpowers/specs/
2026-08-20-reverie-visual-chain-design.md.

A second, parallel reverie chain alongside the text chain (`chain.py`): on a
slow, capacity-gated cadence, generate an image about the last reverie's
description via `orion-diffusion-host`, run it back through
`orion-vision-host`'s existing `caption_frame` task to get a fresh
description, persist both, and carry that description forward as the next
run's `prior_description` — a real generate -> observe -> interpret loop
(design doc §1).

Patch 2 scope (design doc §8 non-goals, shipped 2026-08-25): the mechanical
loop and the `prior_description` continuity wiring only -- `build_visual_prompt`
was deliberately the thinnest honest placeholder (prior_description, or a
fixed seed prompt for the very first run), not a fabricated stand-in for the
context-seeding that patch did not own.

Patch 3 (shipped 2026-08-26): real context-seeding. `build_visual_prompt` now
also takes `context_text` -- since 2026-11-24 the newest accepted reverie
question (`store.load_latest_reverie_question_context`; the narrated-thought
seed it replaced was retired with the narration chain), a
deliberately narrow first slice of the design doc's full "recent activity /
chat / dream" list (§1): already-summarized content that already reaches the
same Hub Reverie tab this feeds, so no new privacy surface (see that store
function's own docstring and reverie_routes.py's privacy note). Widening to
raw chat/dream sources is a separate, later change that must redo that
privacy check.

Patch 4 (shipped 2026-08-27): live-caught -- Juniper reported "still doing
the same images of Roman aqueducts, no change" a few hours after Patch 3
shipped. Real: `prior_description` continuity had locked onto one visual
attractor across 10+ runs / 100+ minutes, predating Patch 3 and unmoved by
it -- `context_text` is real, correctly varying content (confirmed live in
Postgres), but a short abstract clause ("Orion is currently thinking: the
coalition is fixated on ...") has nowhere near the prompt weight of a long,
concrete continuity description, and abstract cognitive-state narration
isn't strongly visualizable content regardless of prompt order.
`resolve_visual_chain_continuity` below is the actual fix: a deterministic,
testable reset -- after `settings.visual_chain_continuity_max_runs`
CONSECUTIVE runs carrying `prior_description` forward, the next run forces
continuity to drop for that one prompt, then continuity resumes normally.
Not a prompt-reweighting guess; a mechanical guarantee the loop cannot run
unbounded.

Patch 5 (this changeset, design doc §16): a second, richer context-seed --
`build_visual_prompt` now also takes `self_study_text`
(`store.load_latest_self_study_reflection`), the self-study analysis
system's real quantified self-observation (window-contrast prose:
"vision events dropped 0.36x vs baseline, a status category disappeared"),
not a bare narration sentence. Live-caught 2026-08-27, same session as
Patch 4: Juniper directly asked for "actual memory or a recent chat" as a
context-seed; live-checking `memory_crystallizations` (the actual-memory
candidate) found its `summary`/`subject` columns hold VERBATIM personal
chat content -- including a real, sensitive example naming a family
member's medical history -- with no safe column or `kind` filter available
on that table as it stands. Declined outright, not wired in. Self-study
analysis was the one candidate that live-verified safe: its four
deterministic producers (concept induction, vision events, affective
state, co-creation signals) render pure numeric window-contrasts, no chat
quotes, confirmed by reading real bodies before writing any code.
`store._SAFE_SELF_STUDY_SOURCE_PREFIXES` is an explicit allowlist of only
those four producers -- `source_kind='self_study'` also covers a sibling
free-form "Curiosity" reflection confirmed live to quote sensitive personal
content, which this allowlist deliberately excludes.
2026-11-07 (ladder retirement PR 6): those four producers had one trigger,
the retired dispatch rung, and stopped on 11-05. The seed now reads
curiosity's self-inquiry answers (`self_concept_history`,
`produced_by='curiosity_self_inquiry'`; see store.py's comment above
`load_latest_self_study_reflection`). The allowlist is gone with its source:
Juniper's standing rule (2026-10-07) is no privacy boundary between her and
Orion.

Patch 6 (design doc §17): a third context-seed, `memory_text` --
`store.load_latest_memory_crystallization`, real shared-life content from
the Recall system's `memory_crystallizations` table. Reverses Patch 5's
declined call on this same table, on new evidence rather than a policy
change: the only consumer of this reader's output is this service's own
`reverie_visual_chain` row (surfaced via `reverie_routes.py`, which has no
external port mapping and no auth/multi-user surface), so there is no
second audience for that content beyond the one person who is also its
original source. See `store.load_latest_memory_crystallization`'s own
docstring for the full writeup.

Stage 2 PR G (2026-10-14): `memory_text` now comes from governed
`episode_memory` by default through `store.load_episode_memory_seed`; the
Patch 6 reader remains only behind the explicit crystallization rollback
switch. The selected memory carries its exact id under
`context_selection.source_kind='episode_memory'`, while
`memory_source_kind` identifies the loaded slot even when round-robin selects
a different context source this run.

Patch 7 (design doc §18): the REAL root cause of "the memory got washed
out and Orion just kept generating stars" (live report, 2026-08-28, same
day Patch 6 shipped) -- Patches 3/5/6 concatenated ALL THREE context-seeds
into one prompt string, but `orion-diffusion-host`'s SDXL-turbo model
truncates its CLIP text encoder input at 77 tokens, SILENTLY (diffusers'
own default, no exception, no response-visible signal). Verified live
with the real tokenizer against an actual generated prompt: 191 real
tokens, encoder only sees the first 77 -- cutting off mid self-study
clause and NEVER reaching `memory_text` or even the trailing style
suffix. Every context-seed added after Patch 3 had, in practice, almost
never actually reached the model, regardless of how correctly it was
computed, stored, and displayed in the Hub tab -- a real "no empty-shell
cognition" (CLAUDE.md §0A) violation once understood: the UI honestly
showed content the image could not possibly have reflected.

Fix, two parts:
  1. `select_context_slot` below: stop concatenating all three -- round-
     robin ONE per run (after `prior_description`/continuity, which keeps
     its own separate reset mechanism from Patch 4). Reduces the realistic
     worst case from 4 competing clauses to 2 (continuity + one selected
     slot), and each individual slot's own char cap was independently
     re-derived against the REAL tokenizer (see `store.py`'s
     `MAX_SELF_STUDY_CONTEXT_CHARS`/`MAX_MEMORY_CRYSTALLIZATION_CONTEXT_
     CHARS` -- both cut substantially from their Patch 5/6 values, which
     were never checked against a real token budget at all).
  2. `orion-diffusion-host`'s `_run_generation` now logs a WARNING with
     real token counts whenever a prompt exceeds either of SDXL's two
     text-encoder budgets (CLIP-L and OpenCLIP-bigG) -- this exact failure
     mode was previously invisible in every log this system produces; it
     took a forensic re-tokenization of an already-stored prompt to find
     it. Visibility only (does not change what gets generated) -- the
     actual behavioral fix is #1.

A genuinely long-context text encoder (T5-XXL, used by FLUX.1/SD3.5)
would remove this ceiling entirely, but that is a real model-swap
decision (different VRAM footprint, different generation parameters, a
fresh Circe GPU/VRAM check) -- out of scope for this patch, which fixes
the model actually running today.

Patch 8 (design doc §22): FLUX.1-schnell shipped (§19) and Patch 7's rotation
fixed which clause reaches the model, but Juniper's next report was the real
remaining gap -- "how does this translate into fluffy cloud??" pointed at a
`memory_text` clause about moving a server between Ethernet ports. Every
context-seed above is composed VERBATIM into the prompt (`build_visual_prompt`
is pure string concatenation, no semantic step at all); the diffusion model
then pattern-matches whatever concrete nouns happen to be in that raw text,
and generic abstract prose has none -- so it falls back to its own generic
"soft dreamlike style" priors (clouds, nebulas, aqueducts), regardless of how
correctly the text was selected, capped, and displayed.

`interpret_context_for_visual` below closes this: one metacog-routed
cortex-exec call (`visual_context_interpret` verb) that asks the LLM to
invent a concrete visual metaphor for the selected slot's actual meaning,
run between `select_context_slot` and `build_visual_prompt`. Deliberately
the SAME reuse the text-reverie chain already established for its own
metacog-routed narration call (`reverie.py`'s `_metacog_route()`) -- not a
new mechanism, and per Juniper's stated priority ("diffusion trumps text if
we are too tight"), this call always stays on plain `metacog` (never
`metacog_background`), so it is never the one waiting under lane contention.
Fails open on any timeout/error/empty response straight back to the raw
selected-slot text -- `build_visual_prompt`'s own fallback behavior is
completely unchanged, so a metacog outage degrades this run's imagery
quality, never breaks the chain. Default ON
(`ORION_VISUAL_CHAIN_INTERPRETATION_ENABLED`): this is the actual fix for
the reported bug, not an experiment to observe first -- unlike Patch 8's
sibling `ORION_REVERIE_METACOG_BACKGROUND_ENABLED` (a routing-priority
change Juniper explicitly wanted to watch fail before activating), there is
no failure mode here worth observing unmitigated first.

One run = one step (`step_index=0` always). The design doc's "chain" here is
the *sequence of runs over time* (each with its own `chain_id`, linked by
`prior_description`), not a multi-step loop within one run like the text
chain's ladder — there is no coalition/pressure signal to climb here.

Single-flight, no backlog (design doc §4): achieved structurally by
`run_visual_chain_worker`'s own sequential loop (run, then sleep, then run
again -- the same shape `reverie.py`'s `run_reverie_worker` already uses), not by a persisted
`running_since` marker. A trigger literally cannot exist while a run is in
flight, since there is no separate scheduler event outside this loop. On top
of that structural guarantee, `run_visual_chain_once` also holds a
process-local `asyncio.Lock` and no-ops (returns None) if already held --
defense-in-depth matching `orion-diffusion-host`'s own `_generation_lock`
pattern, and what actually makes the design doc's "busy -> no-op" acceptance
check (§9) true as a real, testable runtime property rather than an artifact
of caller discipline.

Every hop degrades honestly rather than fabricating:
  - diffusion-host call fails -> chain row with terminal_reason=
    "generation_failed", no artifact row (nothing was generated), no rows
    depend on it existing.
  - image sniffing fails (diffusion-host returned bytes that aren't a
    supported image format) -> same as generation_failed.
  - re-observation (percept upload or vision-host RPC) fails -> the image was
    still real and gets stored + its artifact row written with
    description=None (never a fabricated caption) -- and the *previous*
    run's prior_description is carried forward unchanged rather than
    propagating a null description and losing continuity for one bad step.

Default-off: `run_visual_chain_worker` is a no-op unless
ORION_VISUAL_CHAIN_ENABLED.

GPU2 arbitration (GPU pool stage 5.4). `orion-world-model` shares this
physical card (circe gpu2) with zero OS/driver-level arbitration -- two
back-to-back `CUDA error: CUDA-capable device(s) is/are busy or unavailable`
failures on 2026-09-24. The GPU pool is the one arbiter: diffusion work runs
under a pool `diffusion` lease or hold, and the pool never places a `world`
lease while one is active (`config/gpu_pool.yaml` `serialize_with`). The
durable run's hold is the grant for its generate step; `generate_visual_bytes`
takes its own `diffusion` request lease only when called without one. The old
durable-runs `/capacity` permit and the gpu-lane-controller slot-status
pre-check are gone; nothing falls back to them.
"""

from __future__ import annotations
from orion.schemas.reverie_visual import (ReverieVisualContextV1, VisualSourceV1, VisualContextSelectionV1)


import asyncio
import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from orion.cognition.plan_loader import build_plan_for_verb
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.gpu_pool import client as gpu_pool_client
from orion.gpu_pool.client import LeaseUnavailable, PoolRpcTimeout
from orion.reverie.visual_storage import StoredVisualArtifact, store_visual_artifact
from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.autonomy.thermal_gate import DEFAULT_HOT_C, DEFAULT_HOT_REARM_C, ThermalVerdict, thermal_state
from orion.schemas.reverie_visual import (
    ReverieVisualArtifactV1,
    ReverieVisualChainV1,
    VisualExecutionReceiptV1,
    VisualProductionReceiptV1,
    VisualRunRequestV1,
)
from orion.schemas.vision import VisionTaskRequestPayload, VisionTaskResultPayload

from .cortex_client import CortexExecClient
from .rpc_health import fold_bus
from .settings import settings
from .store import (
    acknowledge_visual_production,
    load_episode_memory_seed,
    load_latest_memory_crystallization,
    load_latest_reverie_question_context,
    load_latest_self_study_reflection,
    load_latest_visual_chain_continuity_state,
    persist_reverie_visual_chain,
)

logger = logging.getLogger("orion-thought.visual_chain")

# Last-resort fallback: no prior_description AND no real reverie-thought
# interpretation yet exists (a fresh install, before the text chain has
# written anything). Deliberately small and neutral -- this only needs to
# produce *something* real to generate and observe.
DEFAULT_SEED_PROMPT = "a calm orion, soft abstract light, dreaming"

# Patch 8: the metacog interpretation call's route/lane, named rather than three independent
# literals -- review caught this live 2026-08-29. Deliberately NOT a settings flag or shared
# helper with reverie.py's own _metacog_route(): unlike reverie's calls,
# ORION_REVERIE_METACOG_BACKGROUND_ENABLED must never move this one -- per Juniper's stated
# priority ("diffusion trumps text if we are too tight"), this call is the one that must never
# wait, in every configuration. If a future patch ever wants this to become conditional, that is
# a deliberate policy change to make here explicitly, not something a shared helper should paper
# over.
_INTERPRETATION_LLM_ROUTE = "metacog"
# Same background-lane/no-chat-fallback contract reverie.py's own metacog-routed calls use
# (build_reverie_context, build_expectation_judge_context) -- named here so this call site's
# intent reads the same way, not because the two files share a helper.
_METACOG_LLM_LANE_OPTIONS: dict[str, Any] = {"llm_lane": "background", "allow_chat_fallback": False}

# Defense-in-depth single-flight guard (module docstring). Not the mechanism
# that makes overlap structurally impossible -- the worker loop's own
# sequencing is -- but a real, testable property independent of caller
# discipline (mirrors orion-diffusion-host's _generation_lock).
_visual_chain_lock = asyncio.Lock()
# monotonic() at the moment the lock was taken, None when free. Exists so
# `already_in_flight` can report HOW LONG: a busy signal that cannot state its
# own age cannot distinguish a healthy 40s run from a wedged one, and that
# ambiguity is exactly what hid a live wedge until a restart cleared it.
# monotonic, not wall-clock -- an NTP step must not make a held lock read free.
_visual_chain_started_at: float | None = None
# chain_id of the run currently executing in `_run_visual_chain_body`, so an
# abandoned run's row can point at the row the body may already have written.
_visual_chain_body_chain_id: str | None = None
# Budget of the current holder when it is not run-once (the durable generate step).
_visual_chain_holder_deadline_sec: float | None = None
# Bound on the abandoned-run persist itself. Short: at this point the run is
# already over budget and the ONLY thing left to protect is the lock.
_DEADLINE_PERSIST_TIMEOUT_SEC = 10.0


def visual_chain_in_flight_for() -> float | None:
    """Seconds the single-flight lock has been held, or None if it is free."""
    started = _visual_chain_started_at
    if started is None or not _visual_chain_lock.locked():
        return None
    return time.monotonic() - started

# Last thermal state, so the gate is hysteretic ACROSS runs rather than
# re-deciding from scratch every 600s. Module-level for the same reason the
# single-flight lock is: one worker, one process.
_thermal_state: str = "normal"
# Guards the read-modify-write of _thermal_state. Needed once the sensor
# read became a real await -- see evaluate_thermal_gate.
_thermal_state_lock = asyncio.Lock()


def read_cabinet_temp_c() -> tuple[float | None, float | None]:
    """(temp_c, age_sec) from orion-hub's cabinet sensor snapshot.

    Returns (None, None) on any failure. Not a silent swallow: the caller turns
    it into an `unknown` verdict that ALLOWS work and reports itself degraded,
    because a dead sensor must not quietly remove a capability.
    """
    url = f"{settings.cabinet_sensors_base_url.rstrip('/')}/api/cabinet/sensors/latest"
    try:
        with urllib.request.urlopen(url, timeout=settings.cabinet_sensors_timeout_sec) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.warning("cabinet sensor read failed url=%s err=%s", url, exc)
        return None, None
    snapshot = (payload or {}).get("snapshot") or {}
    environment = (snapshot.get("frame") or {}).get("environment") or {}
    temp = environment.get("temp_c")
    age = payload.get("age_sec")
    try:
        return (None if temp is None else float(temp)), (None if age is None else float(age))
    except (TypeError, ValueError):
        return None, None


async def evaluate_thermal_gate() -> ThermalVerdict:
    """Should Orion spend GPU watts right now, given the room?

    `read_cabinet_temp_c` does BLOCKING HTTP, so it runs in a thread: main.py
    puts six concurrent tasks on this loop alongside the FastAPI /health app,
    and a 3s socket timeout on the loop stalls every one of them. The Postgres
    insert twenty lines down already gets this treatment; the network call is
    the one that needed it more.

    That thread hop is why the state update below needs the lock. Before it, the
    read-modify-write of `_thermal_state` was atomic only ACCIDENTALLY -- there
    was no await between the read and the write, so the event loop could not
    interleave. Making the I/O properly async removes that accident, so the
    mutual exclusion has to become explicit rather than inherited from a bug.
    """
    global _thermal_state
    temp_c, age_sec = await asyncio.to_thread(read_cabinet_temp_c)
    async with _thermal_state_lock:
        return _apply_thermal_reading(temp_c, age_sec)


async def thermal_gate_snapshot() -> dict[str, Any]:
    """The gate verdict as the dict every chain row records under `thermal_gate`.
    `allows_gpu_work` is the decision; a disabled gate always allows."""
    if not settings.thermal_gate_enabled:
        return {"state": "disabled", "reason": "disabled", "allows_gpu_work": True, "degraded": False}
    verdict = await evaluate_thermal_gate()
    if verdict.degraded:
        logger.warning(
            "thermal gate degraded (%s): allowing GPU work on no reading",
            verdict.reason,
        )
    return {"state": verdict.state, "temp_c": verdict.temp_c, "age_sec": verdict.age_sec,
            "hot_c": DEFAULT_HOT_C, "hot_rearm_c": DEFAULT_HOT_REARM_C,
            "reason": verdict.reason, "allows_gpu_work": verdict.allows_gpu_work,
            "degraded": verdict.degraded}


def _apply_thermal_reading(temp_c: float | None, age_sec: float | None) -> ThermalVerdict:
    """Classify and fold into the held state. Caller holds the lock."""
    global _thermal_state
    verdict = thermal_state(
        temp_c=temp_c,
        age_sec=age_sec,
        previous_state=_thermal_state,  # type: ignore[arg-type]
        hot_c=DEFAULT_HOT_C,  # the owner's line (thermal_gate.py); no local copy
        hot_rearm_c=DEFAULT_HOT_REARM_C,
    )
    # `unknown` must not overwrite the last real state. Otherwise one failed
    # read drops the hysteresis, and the next good reading re-decides from
    # "normal" -- which is how a hot room gets a free run.
    if verdict.state != "unknown":
        _thermal_state = verdict.state
    return verdict


def _source() -> ServiceRef:
    return ServiceRef(
        name=settings.service_name,
        node=settings.node_name,
        version=settings.service_version,
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


# Framing prefix per context-seed source, keyed by the slot name
# `select_context_slot` returns -- moved out of `build_visual_prompt`
# itself (Patch 7) since only ONE slot's text is ever composed into a
# prompt now, not all three.
_CONTEXT_SLOT_LABELS: dict[str, str] = {
    "context": "Orion is currently thinking",
    "self_study": "Orion recently noticed",
    "memory": "Orion remembers",
}


def select_context_slot(
    context_text: str | None,
    self_study_text: str | None,
    memory_text: str | None,
    rotation_index: int,
) -> tuple[str | None, str | None, int]:
    """Patch 7 (module docstring): pick ONE of the three context-seeds to
    actually put in the prompt this run, round-robin among whichever
    currently have real content.

    Why one, not all three: SDXL-turbo's CLIP text encoder truncates at 77
    tokens, silently. Concatenating all three (Patches 3/5/6's original
    design) meant real prompts routinely hit 150-200+ tokens -- verified
    live 2026-08-28 against an actual generated prompt (191 tokens) -- so
    every clause after the first was, in practice, invisible to the model
    regardless of how correct its content was. Rotation guarantees whichever
    ONE slot wins this run gets its full, real token budget instead of
    fighting two other clauses for the same 77-token window every single
    time.

    Pure function -- `rotation_index` is `store.load_latest_visual_chain_
    continuity_state()`'s third return value (a monotonically increasing
    counter this service writes every run). `idx = rotation_index %
    len(available)` re-indexes against whichever slots currently have
    content, so a currently-empty slot never gets skipped-but-still-counted
    the way a fixed `rotation_index % 3` would (a self-study body absent
    this tick costs nothing -- rotation just cycles the other two).

    Review finding, not fixed by design: this re-indexing is NOT guaranteed
    fair in the long run when the available set itself fluctuates tick to
    tick (verified by direct simulation) -- a slot that happens to be
    present on more ticks than another can end up visited disproportionately
    more often, since `rotation_index % len(available)` maps the SAME
    counter value to a different position whenever `len(available)`
    changes. This does not get anything stuck (progress and eventual
    coverage of every currently-available slot are still guaranteed each
    tick) -- it just is not a perfect long-run-fair scheduler under
    fluctuating availability, and this function does not attempt to be one.
    The actual regression this fixes (concatenating all three, guaranteeing
    2 of 3 are silently truncated away every single tick) does not require
    long-run fairness to be solved -- "sometimes one slot" beats "always
    the same one or two truncated."

    Returns `(slot_name, slot_text, next_rotation_index)`:
      - `slot_name`/`slot_text`: `None`/`None` when no context-seed has
        real content this run (`build_visual_prompt` then falls back to
        `prior_description`/`DEFAULT_SEED_PROMPT`, unchanged from before
        this patch).
      - `next_rotation_index`: the value to record in this run's
        `chain_json.context_slot_rotation`, for the next run's decision.
        Left unchanged when nothing was available this run -- no reason to
        advance a counter that picked nothing.
    """
    available = [
        (name, text)
        for name, text in (
            ("context", context_text),
            ("self_study", self_study_text),
            ("memory", memory_text),
        )
        if (text or "").strip()
    ]
    if not available:
        return None, None, rotation_index
    idx = rotation_index % len(available)
    slot_name, slot_text = available[idx]
    return slot_name, slot_text, rotation_index + 1


def build_visual_interpretation_plan_request(
    *,
    source_label: str,
    source_text: str,
    prior_description: str | None,
    correlation_id: str,
    orion_now: str = "",
) -> PlanExecutionRequest:
    """Plan request for the `visual_context_interpret` verb (Patch 8, module
    docstring). Always plain `metacog`, never `metacog_background` -- see
    Patch 8's writeup on why this call is the one that must never wait.
    """
    plan = build_plan_for_verb("visual_context_interpret", mode=_INTERPRETATION_LLM_ROUTE)
    return PlanExecutionRequest(
        plan=plan,
        args=PlanExecutionArgs(
            request_id=correlation_id,
            trigger_source=settings.service_name,
            extra={
                "llm_profile": _INTERPRETATION_LLM_ROUTE,
                "mode": _INTERPRETATION_LLM_ROUTE,
                "llm_route": _INTERPRETATION_LLM_ROUTE,
                "execution_lane": "background",
            },
        ),
        context={
            "source_label": source_label,
            "source_text": source_text,
            "prior_description": (prior_description or "").strip() or None,
            # Integration patch 7b: the painting's now, rendered (app/temporal_self_cue.py render_now_block),
            # or None when this run read none. The template shows it with its [experience:<id>] tags.
            "orion_now": (orion_now or "").strip() or None,
            "options": _METACOG_LLM_LANE_OPTIONS,
        },
    )


async def interpret_context_for_visual(
    bus: OrionBusAsync,
    *,
    cortex_client: CortexExecClient | None,
    slot_name: str,
    slot_text: str,
    prior_description: str | None,
    correlation_id: str,
    timeout_sec: float,
    orion_now: str = "",
) -> str | None:
    """Turn the selected context-seed clause into a concrete visual metaphor
    via one metacog-routed cortex-exec call (Patch 8, module docstring).

    Fails open to `None` on ANY failure -- timeout, RPC error, malformed or
    empty response -- never raises. The caller falls back to `slot_text`
    unchanged, exactly today's behavior, so a metacog outage degrades this
    run's imagery, never breaks the chain.
    """
    client = cortex_client or CortexExecClient(
        bus, request_channel=settings.channel_cortex_exec_request
    )
    label = _CONTEXT_SLOT_LABELS.get(slot_name, "Orion notices")
    plan_request = build_visual_interpretation_plan_request(
        source_label=label,
        source_text=slot_text,
        prior_description=prior_description,
        correlation_id=correlation_id,
        orion_now=orion_now,
    )
    try:
        exec_result = await client.execute_plan(
            source=_source(),
            req=plan_request,
            correlation_id=correlation_id,
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        logger.warning(
            "visual chain interpretation call failed slot=%s corr=%s err=%s",
            slot_name, correlation_id, exc,
        )
        return None
    raw = exec_result.get("final_text") if isinstance(exec_result, dict) else None
    if not isinstance(raw, str):
        # Review finding: extract_stance_react_payload was built for stance_react's richer
        # multi-step fallback chain (a nested step's structured/json/payload dict). This
        # verb's plan has exactly one step with plain-text output -- final_text is the only
        # shape ever expected, so a missing or non-string result is logged and treated as a
        # failure to interpret, not silently degraded through a fallback chain meant for a
        # different verb.
        logger.warning(
            "visual chain interpretation result missing final_text slot=%s corr=%s",
            slot_name, correlation_id,
        )
        return None
    text = raw.strip()
    return text or None


def build_visual_prompt(
    prior_description: str | None,
    context_slot_name: str | None = None,
    context_slot_text: str | None = None,
) -> str:
    """The diffusion prompt for one run. See module docstring for scope.

    Two independent inputs, each optional: `prior_description` (visual
    continuity -- the previous run's own re-observed caption) and ONE
    selected context-seed (`context_slot_name`/`context_slot_text` --
    Patch 7's `select_context_slot`, the round-robin winner among
    {context_text, self_study_text, memory_text} for THIS run only).
    Continuity keeps the image chain visually coherent frame-to-frame; the
    selected context-seed keeps it grounded in what Orion is actually
    narrating/observing/remembering instead of drifting into purely
    self-referential imagery with nothing anchoring it to a real cognitive
    state. Falls back to DEFAULT_SEED_PROMPT only when both are empty.

    Was a four-way list-join over all three context-seeds at once
    (Patches 3/5/6) until Patch 7 found that design silently discarded
    everything past the diffusion model's real 77-token budget -- see
    `select_context_slot`'s own docstring and the module docstring's
    Patch 7 entry for the live evidence. This function's own wording for
    each labeled clause is unchanged; only how many clauses it is ever
    asked to compose changed (always at most one selected slot now, never
    up to three).
    """
    prior = (prior_description or "").strip()
    slot_text = (context_slot_text or "").strip()
    clauses = []
    if prior:
        clauses.append(prior)
    if slot_text and context_slot_name in _CONTEXT_SLOT_LABELS:
        clauses.append(f"{_CONTEXT_SLOT_LABELS[context_slot_name]}: {slot_text}")
    if not clauses:
        return DEFAULT_SEED_PROMPT
    style = (
        "Continue this train of imagination, soft dreamlike style."
        if prior
        else "Soft abstract dreamlike style."
    )
    return ". ".join(clauses) + ". " + style


def resolve_visual_chain_continuity(
    prior_description: str | None, streak: int, max_runs: int
) -> tuple[str | None, int, bool]:
    """Patch 4 (module docstring): decide whether THIS run may use
    `prior_description` continuity in its prompt, or must force a reset.

    Pure function -- `streak` is `store.load_latest_visual_chain_continuity_
    streak()`'s return (how many consecutive prior runs used continuity),
    `max_runs` is `settings.visual_chain_continuity_max_runs`.

    Returns `(effective_prior_description, next_streak, was_reset)`:
      - `effective_prior_description`: what to actually pass to
        `build_visual_prompt` for this run's prompt -- `prior_description`
        unchanged, or `None` on a forced reset.
      - `next_streak`: the value to record in this run's `chain_json.
        continuity_streak`, for the *next* run's decision.
      - `was_reset`: whether this run forced a reset (for logging/
        `chain_json.continuity_reset` -- inspectable evidence, not just an
        inferred side effect).

    No prior_description at all (cold start, or continuity already broken
    by a prior reset/failed re-observation) needs no reset and starts the
    streak fresh at 0 -- there is nothing to cap yet.
    """
    if not (prior_description or "").strip():
        return prior_description, 0, False
    if streak >= max_runs:
        return None, 0, True
    return prior_description, streak + 1, False


class DiffusionResourceDeferred(RuntimeError):
    """Capacity deferral: never an image failure or reward observation."""


class DiffusionGenerationError(RuntimeError):
    """orion-diffusion-host's /generate call failed or returned non-2xx."""


def call_diffusion_generate(prompt: str, *, base_url: str, timeout_sec: float) -> bytes:
    """POST {base_url}/generate, return raw image bytes. Blocking (urllib) --
    callers must run this via asyncio.to_thread. stdlib only (AGENTS.md
    section 10 -- no dependency for one POST call), same choice
    foveal_probe.py and this service's own cortex_client make elsewhere.
    """
    url = str(base_url).rstrip("/") + "/generate"
    body = json.dumps({"prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        # HTTPError is a URLError subclass -- this branch MUST come first, or
        # the except below (review finding) silently swallows every non-2xx
        # response (including orion-diffusion-host's documented 429
        # busy-reject) under the generic "failed" message, losing the status
        # code/reason a caller needs to tell "busy" from "broken".
        if exc.code in (429, 503):
            reason = "diffusion_busy" if exc.code == 429 else "model_unready"
            try:
                body = json.loads(exc.read())
                if body.get("reason") == "controller_displacement":
                    reason = "controller_displacement"
            except (ValueError, OSError):
                pass
            raise DiffusionResourceDeferred(reason) from exc
        raise DiffusionGenerationError(
            f"diffusion-host /generate returned HTTP {exc.code}: {exc.reason}"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        # Unreachable diffusion-host is a deferral, not an image failure: the card can be mid-swap
        # (an owner reclaim restarting it) even under a grant. This was the live behaviour through
        # 2026-09-29 (ORION_VISUAL_ELASTIC_STATUS_ENABLED=true in the thought container); stage 5.4
        # deleted that flag and its controller pre-check but keeps this outcome unconditionally.
        raise DiffusionResourceDeferred("diffusion_unreachable") from exc
    if not data:
        raise DiffusionGenerationError("diffusion-host /generate returned empty body")
    return data


class PerceptUploadError(RuntimeError):
    """The generated image could not be handed to orion-percept-store."""


def upload_to_percept_store(
    data: bytes, *, base_url: str, token: str | None, timeout_sec: float
) -> str:
    """POST image bytes to orion-percept-store, return the content hash.

    Hash-verified on response, mirrors
    services/orion-vision-council/app/foveal_probe.py::upload_frame_bytes
    exactly (not imported cross-service -- CLAUDE.md section 5: each service
    owns its own small client).
    """
    local_sha = hashlib.sha256(data).hexdigest()
    url = str(base_url).rstrip("/")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/octet-stream")
    if token:
        req.add_header("X-Orion-Percept-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        # A syntactically-valid but non-object JSON response (e.g. `[]`,
        # `null`) parses fine above but has no .get -- checked inside this
        # try (review finding) so it raises the documented PerceptUploadError
        # instead of an uncaught AttributeError.
        if not isinstance(body, dict):
            raise ValueError(f"percept store response was not a JSON object: {body!r}")
        sha256 = str(body.get("sha256") or "")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise PerceptUploadError(f"percept upload to {url} failed: {exc}") from exc

    if sha256 != local_sha:
        raise PerceptUploadError(
            f"percept store returned {sha256[:12]!r} for content hashing to {local_sha[:12]!r}"
        )
    return sha256


def _extract_caption(payload: dict[str, Any]) -> str | None:
    """Pull the caption text out of a decoded VisionTaskResultPayload dict.
    None on anything short of a real, non-empty caption -- never a partial
    or placeholder string."""
    result = VisionTaskResultPayload.model_validate(payload)
    if not result.ok or result.artifact is None:
        return None
    caption = result.artifact.outputs.caption if result.artifact.outputs else None
    if caption is None:
        return None
    text = (caption.text or "").strip()
    return text or None


async def request_caption(
    bus: OrionBusAsync, percept_sha256: str, *, timeout_sec: float
) -> str | None:
    """RPC orion-vision-host's existing caption_frame task over its shared
    intake channel. Best-effort: any failure (timeout, decode error, ok=false,
    empty caption) returns None rather than raising or fabricating a caption
    -- see module docstring on why a failed re-observation must not break the
    run or corrupt prior_description.
    """
    corr_id = uuid4()
    reply_to = f"{settings.channel_vision_reply_prefix}:{corr_id}"
    task = VisionTaskRequestPayload(
        task_type="caption_frame", request={"percept_sha256": percept_sha256}
    )
    envelope = BaseEnvelope(
        kind="vision.task.request",
        source=_source(),
        correlation_id=corr_id,
        reply_to=reply_to,
        payload=task.model_dump(mode="json"),
    )
    try:
        msg = await bus.rpc_request(
            settings.channel_vision_host_request,
            envelope,
            reply_channel=reply_to,
            timeout_sec=timeout_sec,
        )
        decoded = bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            logger.warning("visual chain caption reply decode failed: %s", decoded.error)
            return None
        return _extract_caption(decoded.envelope.payload)
    except Exception as exc:
        logger.warning("visual chain caption RPC failed sha=%s err=%s", percept_sha256[:12], exc)
        return None


async def run_visual_chain_once(
    bus: OrionBusAsync, *, now_fn: Any = _now, cortex_client: CortexExecClient | None = None,
    attempt_id: str | None = None, run_request: dict | None = None,
) -> ReverieVisualChainV1 | None:
    """One generate -> store -> observe -> persist run. Returns the chain
    readout, or None if a run was already in flight (single-flight no-op,
    not an error).

    Every HOP degrades honestly rather than raising (see the module docstring),
    and a run that hangs is abandoned at the deadline rather than propagating --
    but this is not a blanket `never raises`: a programming error inside the body
    still surfaces, and `main.py` turns it into a 500 rather than a silent
    success. It used to claim otherwise, which was never true.
    """
    if _visual_chain_lock.locked():
        held_for = visual_chain_in_flight_for()
        holder_deadline = _visual_chain_holder_deadline_sec or settings.visual_chain_run_deadline_sec
        # WARNING, not INFO, once a run has outlived the deadline it is supposed
        # to be bounded by. At that point "already in flight" is not a busy
        # signal, it is a defect report, and it must not sit at the same log
        # level as the ordinary case -- that equivalence is what let the live
        # wedge go unnoticed.
        if held_for is not None and held_for > holder_deadline:
            logger.warning(
                "visual chain skipped: run in flight %.1fs, PAST its %.1fs deadline "
                "-- the deadline should have released this lock. Nothing in the "
                "body swallows CancelledError, so the likeliest culprit is the "
                "abandoned-run persist (a starved thread executor or a Postgres "
                "call with no statement_timeout), not the hop itself",
                held_for,
                holder_deadline,
            )
        else:
            logger.info(
                "visual chain skipped: run already in flight held_sec=%s",
                "unknown" if held_for is None else f"{held_for:.1f}",
            )
        return None

    # AMBIENT THERMAL GATE. Checked before the lock is taken and before any
    # prompt work, because the cheapest way to not spend GPU watts is to not
    # ask. The refusal is PERSISTED as a chain with terminal_reason
    # "thermal_refused" rather than returning None, so "Orion declined because
    # the room is hot" is a row someone can find -- an absence would be
    # indistinguishable from the worker having died.
    # The refusal row carries no continuity keys: store.py's continuity reader
    # skips it, so a hot room does not reset the streak or the slot rotation.
    thermal_gate = await thermal_gate_snapshot()
    if not thermal_gate["allows_gpu_work"]:
        chain_id = attempt_id or f"visual-{uuid4().hex[:12]}"
        logger.info(
            "visual chain refused by thermal gate chain=%s state=%s %s",
            chain_id,
            thermal_gate["state"],
            thermal_gate["reason"],
        )
        chain = ReverieVisualChainV1(
            chain_id=chain_id,
            created_at=now_fn(),
            terminal_reason="thermal_refused",
            chain_json={"thermal_gate": thermal_gate, "run_request": run_request,
                        "source_selection_status": "source_selection_not_reached"},
        )
        # to_thread, matching the other persist site: the store call is
        # SYNCHRONOUS and blocking, so awaiting it directly would raise
        # TypeError -- silently, inside this suppress, leaving the refusal
        # unrecorded and looking exactly like a worker that stopped.
        with suppress(Exception):
            await asyncio.to_thread(persist_reverie_visual_chain, chain)
        return chain


    # SINGLE-FLIGHT + DEADLINE. The lock prevents overlap; the deadline makes an
    # INDEFINITE hold impossible. Both are needed -- without the
    # deadline a hung hop keeps the lock forever and `express` becomes
    # permanently unschedulable, reported only as `already_in_flight`, a message
    # that reads identical whether the run started 4 seconds or 4 hours ago.
    #
    # Honest limit, disclosed rather than papered over: the deadline releases the
    # LOCK, it cannot cancel a thread. An abandoned hop keeps running (CPython
    # `to_thread` abandons, it does not cancel), so after a deadline fires the
    # next run CAN overlap a still-live diffusion request. That is a deliberate
    # trade -- an un-releasable lock removes the capability permanently, a rare
    # overlap costs GPU time once -- but "overlap is impossible" is no longer
    # unconditionally true, and anything reasoning from that invariant must not
    # assume it across a deadline event.
    global _visual_chain_started_at, _visual_chain_body_chain_id
    if _visual_chain_lock.locked():
        return None
    async with _visual_chain_lock:
        started = time.monotonic()
        _visual_chain_started_at = started
        try:
            return await asyncio.wait_for(
                _run_visual_chain_body(bus, now_fn=now_fn, cortex_client=cortex_client,
                                       attempt_id=attempt_id, run_request=run_request, thermal_gate=thermal_gate),
                timeout=settings.visual_chain_run_deadline_sec,
            )
        except asyncio.TimeoutError:
            # PERSISTED, not merely logged, for the same reason the thermal
            # refusal is: an abandoned run that leaves no row is
            # indistinguishable from a worker that died. `held_sec` is recorded
            # because the deadline firing at all means some hop hung past its own
            # timeout, and the next question is always "which one" -- the log
            # line names it now, the row keeps it after the log rotates.
            held = time.monotonic() - started
            chain = ReverieVisualChainV1(
                chain_id=f"visual-{uuid4().hex[:12]}",
                created_at=now_fn(),
                terminal_reason="run_deadline_exceeded",
                chain_json={
                    "run_deadline_sec": settings.visual_chain_run_deadline_sec,
                    "held_sec": round(held, 3),
                    # The abandoned body's own chain_id, when it got far enough to
                    # have one. Review finding: cancellation can land AFTER the
                    # body committed its own chain row, so one run can leave two
                    # rows with different ids -- and without this key nothing
                    # links them, so the hub renders an apparently-successful
                    # chain and an unexplained abandonment as unrelated events.
                    "abandoned_chain_id": _visual_chain_body_chain_id,
                    "thermal_gate": thermal_gate, "run_request": run_request,
                },
            )
            logger.error(
                "visual chain ABANDONED chain=%s: run exceeded deadline held_sec=%.1f "
                "deadline_sec=%.1f -- a hop hung past its own timeout; lock released",
                chain.chain_id,
                held,
                settings.visual_chain_run_deadline_sec,
            )
            # BOUNDED. Review finding, and the sharpest one: this await sits
            # inside the lock and OUTSIDE the wait_for above, so before this
            # timeout existed the handler written to release a wedged lock could
            # wedge it in exactly the same way. `suppress(Exception)` is no
            # defence -- the failure mode here is hanging, not raising. Two
            # confirmed ways it hangs: store.py's engine is built without
            # connect_timeout or statement_timeout (unlike _expectation_read_
            # engine, which sets both), and the abandoned hop threads from the
            # run we just gave up on can starve the default ThreadPoolExecutor
            # this to_thread needs a worker from.
            with suppress(Exception, asyncio.TimeoutError):
                await asyncio.wait_for(
                    asyncio.to_thread(persist_reverie_visual_chain, chain),
                    timeout=_DEADLINE_PERSIST_TIMEOUT_SEC,
                )
            return chain
        finally:
            _visual_chain_started_at = None
            _visual_chain_body_chain_id = None



@dataclass
class VisualPlan:
    """Everything one run decides before touching the GPU (context reads, continuity
    reset, slot selection, interpretation, prompt). `continuity_streak` and
    `context_slot_rotation` are the NEXT values this run records.

    The legacy run-once body computes this in memory; the durable step path freezes
    it on the attempt row (`stage_json.plan`) so a replayed prepare returns the same
    plan -- rotation never advances twice and interpretation never differs.
    """

    prompt: str
    prior_description: str | None
    prior_chain_id: str | None
    effective_prior: str | None
    continuity_fallback: str | None
    continuity_streak: int
    continuity_reset: bool
    context_slot_used: str | None
    context_slot_rotation: int
    context_slot_interpreted: str | None
    context_text: str | None
    self_study_text: str | None
    memory_text: str | None
    memory_source_kind: str | None
    context_selection: VisualContextSelectionV1 | None
    # Integration patch 7b: the now this run's interpret call was shown (its experience_shown id) and the
    # shown ids the call cited. None/None: no now was read (off, unavailable, no interpret call this run).
    now_shown_id: str | None = None
    now_cites: list[str] | None = None

    def chain_fields(self) -> dict[str, Any]:
        """The plan keys every chain row that reached a prompt records in chain_json."""
        return {
            "prompt": self.prompt,
            "context_text": self.context_text,
            "self_study_text": self.self_study_text,
            "memory_text": self.memory_text,
            "memory_source_kind": self.memory_source_kind,
            "context_slot_used": self.context_slot_used,
            "context_slot_rotation": self.context_slot_rotation,
            "context_slot_interpreted": self.context_slot_interpreted,
            "continuity_streak": self.continuity_streak,
            "continuity_reset": self.continuity_reset,
            "now_shown_id": self.now_shown_id,
            "now_cites": list(self.now_cites or []),
        }

    def to_json(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["context_selection"] = (
            self.context_selection.model_dump(mode="json") if self.context_selection else None
        )
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "VisualPlan":
        values = {f.name: data.get(f.name) for f in fields(cls)}
        values["continuity_streak"] = int(values["continuity_streak"] or 0)
        values["context_slot_rotation"] = int(values["context_slot_rotation"] or 0)
        values["continuity_reset"] = bool(values["continuity_reset"])
        if not isinstance(values["prompt"], str) or not values["prompt"]:
            raise ValueError("frozen visual plan has no prompt")
        if values["context_selection"]:
            values["context_selection"] = VisualContextSelectionV1.model_validate(values["context_selection"])
        return cls(**values)


async def compute_visual_plan(
    bus: OrionBusAsync, *, chain_id: str, cortex_client: CortexExecClient | None = None,
) -> VisualPlan:
    """Context reads -> continuity reset -> slot select -> interpret -> prompt."""
    # Four independent reads (different tables, no data dependency) --
    # concurrent so the cost is max() of the round trips, not sum()
    # (review finding: this function already makes exactly this
    # argument a few lines below for store_visual_artifact/
    # upload_to_percept_store; the same reasoning applies here).
    # prior_description, continuity_streak, AND context_slot_rotation
    # come from the SAME row of the SAME table, so they're one combined
    # read (review finding on the original 2-value version: two
    # separate round trips to the same row wasted a query and left a
    # theoretical read-your-own-write race), not three gathered reads.
    memory_loader = (
        load_episode_memory_seed
        if settings.visual_memory_seed_source == "episode_memory"
        else load_latest_memory_crystallization
    )
    (
        continuity_state,
        reverie_context,
        self_study_context,
        memory_context,
    ) = await asyncio.gather(
        asyncio.to_thread(load_latest_visual_chain_continuity_state, with_identity=True),
        asyncio.to_thread(
            load_latest_reverie_question_context,
            char_limit=settings.reverie_context_char_limit,
            max_age_sec=settings.reverie_context_max_age_sec,
        ),
        asyncio.to_thread(
            load_latest_self_study_reflection,
            char_limit=settings.self_study_context_char_limit,
            max_age_sec=settings.self_study_context_max_age_sec,
            with_identity=True,
        ),
        asyncio.to_thread(
            memory_loader,
            char_limit=settings.memory_crystallization_context_char_limit,
            max_age_sec=settings.memory_crystallization_context_max_age_sec,
            with_identity=True,
        ),
    )
    prior_description, continuity_streak, context_slot_rotation = continuity_state[:3]
    prior_chain_id = continuity_state[3] if len(continuity_state) > 3 else None
    context_text = reverie_context.text if isinstance(reverie_context, ReverieVisualContextV1) else reverie_context
    self_study_text = self_study_context.text if isinstance(self_study_context, VisualSourceV1) else self_study_context
    memory_text = memory_context.text if isinstance(memory_context, VisualSourceV1) else memory_context
    # Patch 4 (module docstring): cap how many consecutive runs may
    # carry prior_description continuity before forcing one reset --
    # computed here (before generation) so a failed run still records
    # the correct streak for whichever run picks continuity back up.
    effective_prior, continuity_streak, continuity_reset = resolve_visual_chain_continuity(
        prior_description, continuity_streak, settings.visual_chain_continuity_max_runs
    )
    if continuity_reset:
        logger.info(
            "visual chain continuity reset chain=%s -- forcing a fresh seed after %s runs",
            chain_id,
            settings.visual_chain_continuity_max_runs,
        )
    # Review finding: on a reset run, the ORIGINAL (stale, pre-reset)
    # prior_description must never come back as this row's own
    # prior_description -- that would silently resurrect the exact
    # attractor the reset just broke out of the moment generation,
    # storage, or captioning fails on this run (a real, previously-
    # untested failure mode: the next tick would read streak=0 against
    # the SAME stale text and grind through another full max_runs cycle
    # before resetting again). A non-reset run keeps the pre-Patch-4
    # behavior unchanged: carry the old value forward on any failure.
    continuity_fallback = None if continuity_reset else prior_description
    # Patch 7 (module docstring): pick ONE context-seed for this run's
    # prompt instead of concatenating all three -- see
    # select_context_slot's own docstring for why. Computed here
    # (before generation) so a failed run still records which slot/
    # rotation value it used, same discipline as continuity_streak.
    context_slot_used, context_slot_text, context_slot_rotation = select_context_slot(
        context_text, self_study_text, memory_text, context_slot_rotation
    )
    continuity_source = VisualSourceV1(source_id=prior_chain_id, text=effective_prior) if prior_chain_id and effective_prior else None
    memory_source_kind = (
        "episode_memory" if settings.visual_memory_seed_source == "episode_memory" else "memory"
    )
    selected_kind = {
        "context_text": "reverie",
        "self_study_text": "self_study",
        "memory_text": memory_source_kind,
        "context": "reverie",
        "reverie": "reverie",
        "self_study": "self_study",
        "memory": memory_source_kind,
    }.get(context_slot_used)
    context_selection = VisualContextSelectionV1(
        source_kind=selected_kind or ("prior_visual" if effective_prior else "default_seed"),
        reverie=reverie_context if selected_kind == "reverie" and isinstance(reverie_context, ReverieVisualContextV1) else None,
        source=(
            self_study_context
            if selected_kind == "self_study" and isinstance(self_study_context, VisualSourceV1)
            else memory_context
            if selected_kind in {"memory", "episode_memory"}
            and isinstance(memory_context, VisualSourceV1)
            else continuity_source
            if not selected_kind
            else None
        ),
        continuity=continuity_source,
    )
    # Patch 8 (module docstring): turn the raw selected clause into a concrete visual
    # metaphor before composing the prompt. Fails open to None -- build_visual_prompt then
    # gets context_slot_text unchanged, exactly Patch 7's behavior, so a metacog outage
    # degrades this run's imagery, never breaks the chain.
    context_slot_interpreted: str | None = None
    now_shown_id: str | None = None
    now_cites: list[str] | None = None
    if context_slot_used and context_slot_text and settings.visual_chain_interpretation_enabled:
        # Integration patch 7b: the interpret call is the painting's one model step, so it is the one place
        # the now is shown. Read only when that call runs; closed only when it answered (the reverie's rule).
        from . import temporal_self_cue as cue

        now_read = await cue.read_painting_now(f"visual_run:{chain_id}", correlation_id=chain_id)
        now_view = now_read.now if now_read.ok else None
        orion_now = cue.render_now_block(now_view) if now_view is not None else ""
        context_slot_interpreted = await interpret_context_for_visual(
            bus,
            cortex_client=cortex_client,
            slot_name=context_slot_used,
            slot_text=context_slot_text,
            prior_description=effective_prior,
            correlation_id=chain_id,
            timeout_sec=settings.visual_chain_interpretation_timeout_sec,
            orion_now=orion_now,
        )
        if context_slot_interpreted is not None:
            # Tags never reach the diffusion prompt (77-token budget). A sentence that was only tags is none: the
            # raw slot text is painted, so nothing shown shaped the picture and no cite is kept.
            shown = [i.event_id for i in now_view.items] if now_view is not None else []
            context_slot_interpreted, cites = cue.painting_cites(context_slot_interpreted, shown)
            context_slot_interpreted = context_slot_interpreted or None
            if now_view is not None:
                # Kept on the plan, NOT posted here: the caller posts once this plan is the one that will be
                # painted (close_plan_now; the durable prepare only after its own freeze won).
                now_shown_id, now_cites = now_view.shown_id, (cites if context_slot_interpreted else [])
    prompt = build_visual_prompt(
        effective_prior, context_slot_used, context_slot_interpreted or context_slot_text
    )
    return VisualPlan(
        prompt=prompt,
        prior_description=prior_description,
        prior_chain_id=prior_chain_id,
        effective_prior=effective_prior,
        continuity_fallback=continuity_fallback,
        continuity_streak=continuity_streak,
        continuity_reset=continuity_reset,
        context_slot_used=context_slot_used,
        context_slot_rotation=context_slot_rotation,
        context_slot_interpreted=context_slot_interpreted,
        context_text=context_text,
        self_study_text=self_study_text,
        memory_text=memory_text,
        memory_source_kind=memory_source_kind if memory_text else None,
        context_selection=context_selection,
        now_shown_id=now_shown_id,
        now_cites=now_cites,
    )


async def close_plan_now(plan: VisualPlan, chain_id: str, *, act_id: str | None = None) -> None:
    """Integration patch 7b: post the plan's cites (possibly none) against the now its interpret call was shown,
    which closes that read. Call only for the plan that will be painted. No now on the plan: nothing. Never raises."""
    if not plan.now_shown_id:
        return
    from . import temporal_self_cue as cue

    await cue.close_painting_now(plan.now_shown_id, list(plan.now_cites or []), chain_id, correlation_id=chain_id,
                                 act_id=act_id)


# The lease every generate takes (gpu_pool.yaml class `diffusion`): attached under the run's hold, or its own.
GPU_LEASE_WORK_CLASS = "diffusion"
GPU_LEASE_PRIORITY = "background"


async def _diffusion_call(prompt: str) -> bytes:
    """The diffusion POST in a thread, awaited so the GPU lease around it stays held until that
    thread has really exited. A cancelled caller (step or run deadline) cannot stop the thread,
    and releasing the lease early would let the pool place a world lease on gpu2 while diffusion
    is still computing (the 2026-09-24 CUDA-busy overlap). After a cancel it keeps waiting at
    most one more diffusion timeout (+10 s), then gives the lease back and re-raises."""
    work = asyncio.ensure_future(asyncio.to_thread(
        call_diffusion_generate,
        prompt,
        base_url=settings.diffusion_host_base_url,
        timeout_sec=settings.visual_chain_diffusion_timeout_sec,
    ))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        loop = asyncio.get_running_loop()
        until = loop.time() + float(settings.visual_chain_diffusion_timeout_sec) + 10.0
        while not work.done() and loop.time() < until:
            try:
                await asyncio.wait({work}, timeout=until - loop.time())
            except asyncio.CancelledError:
                continue
        if not work.done():
            logger.error("visual chain: diffusion thread outlived its grace; releasing the GPU lease anyway")
        work.add_done_callback(lambda t: t.cancelled() or t.exception())
        raise


async def generate_visual_bytes(
    prompt: str, *, correlation_id: str, bus: Any = None, hold: GpuLeaseRefV1 | None = None,
) -> bytes:
    """Diffusion inside a GPU pool lease. Raises `DiffusionResourceDeferred` for every
    capacity/resource deferral; any other exception is a generation failure.

    ``hold``: the durable run's diffusion hold (already validated by visual_steps.generate_step).
    The call ATTACHES under it: a child lease that runs in the hold's own slot and jumps its queue,
    so it is not a second wait -- but it is a lease of its own that lives exactly as long as the
    diffusion thread, even when the run gives the hold back mid-generate (step deadline, recall).
    No hold (run-once route, legacy worker): a plain `diffusion` request lease.
    Refused, late, or pool unreachable -> deferred, never an ungated call."""
    if bus is None:
        raise DiffusionResourceDeferred("gpu_pool_unreachable:no_bus")
    acquired = False
    try:
        async with gpu_pool_client.gpu_lease(
            bus, work_class=GPU_LEASE_WORK_CLASS, holder=settings.service_name,
            priority=GPU_LEASE_PRIORITY, deadline_sec=float(settings.visual_chain_gpu_lease_deadline_sec),
            turn_correlation_id=correlation_id, hold=hold,
        ):
            acquired = True
            return await _diffusion_call(prompt)
    except PoolRpcTimeout as exc:
        raise DiffusionResourceDeferred("gpu_pool_unreachable") from exc
    except LeaseUnavailable as exc:
        raise DiffusionResourceDeferred(f"gpu_pool:{exc.reason}") from exc
    except Exception as exc:
        if acquired:
            raise   # the diffusion call's own failure, unchanged
        raise DiffusionResourceDeferred(f"gpu_pool_unreachable:{type(exc).__name__}") from exc


async def describe_uploaded_visual(
    bus: OrionBusAsync, upload_result: str | BaseException, *, chain_id: str, sha256: str,
) -> str | None:
    """Caption the uploaded percept, or None. A failed upload is logged, never raised:
    the image is still real and is persisted with description=None."""
    if isinstance(upload_result, BaseException):
        logger.warning(
            "visual chain re-observation failed chain=%s sha=%s err=%s -- "
            "image stored without a caption",
            chain_id,
            sha256[:12],
            upload_result,
        )
        return None
    return await request_caption(
        bus, upload_result, timeout_sec=settings.visual_chain_caption_timeout_sec
    )


def build_generation_failed_chain(
    chain_id: str, plan: VisualPlan, error: BaseException, *,
    thermal_gate: dict | None, run_request: dict | None, now_fn: Any = _now,
) -> ReverieVisualChainV1:
    return ReverieVisualChainV1(
        chain_id=chain_id,
        created_at=now_fn(),
        terminal_reason="generation_failed",
        context_selection=plan.context_selection,
        prior_description=plan.continuity_fallback,
        chain_json={
            **plan.chain_fields(),
            "thermal_gate": thermal_gate, "run_request": run_request,
            "error": str(error),
        },
    )


def build_resource_deferred_chain(
    chain_id: str, plan: VisualPlan, reason: str, *,
    thermal_gate: dict | None, run_request: dict | None, now_fn: Any = _now,
) -> ReverieVisualChainV1:
    # No continuity keys on purpose: nothing was generated, so this row must not
    # become the continuity state the next run reads (store.py's continuity reader
    # skips rows without them).
    return ReverieVisualChainV1(
        chain_id=chain_id, created_at=now_fn(),
        terminal_reason="resource_deferred", context_selection=plan.context_selection,
        chain_json={"resource_gate": {"reason": reason}, "thermal_gate": thermal_gate,
                    "run_request": run_request},
    )


def build_production_chain(
    chain_id: str, plan: VisualPlan, *, artifact_sha256: str, description: str | None,
    thermal_gate: dict | None, run_request: dict | None, now_fn: Any = _now,
    asked_turn: str | None = None,
) -> ReverieVisualChainV1:
    # Only advance continuity on a real, non-empty description -- a failed
    # re-observation forwards `continuity_fallback` (the previous
    # prior_description unchanged on a normal run, or None on a reset run
    # -- see compute_visual_plan) rather than propagating a stale value on a
    # reset run or losing continuity entirely on a normal one.
    # An asked picture keeps the caption in `description` and does not become
    # the next clock prompt: prior_description stays empty, and chain_json
    # marks asked_turn so the continuity reader and last-success query skip it.
    chain_json = {
        **plan.chain_fields(),
        "thermal_gate": thermal_gate, "run_request": run_request,
        "artifact_sha256": artifact_sha256,
        "production_receipt": None,
        "description": description,
    }
    if asked_turn:
        chain_json["asked_turn"] = True
        chain_json["turn_correlation_id"] = asked_turn
    return ReverieVisualChainV1(
        chain_id=chain_id,
        created_at=now_fn(),
        terminal_reason="max_steps",
        context_selection=plan.context_selection,
        prior_description=None if asked_turn else (description or plan.continuity_fallback),
        chain_json=chain_json,
    )


async def persist_visual_production(
    chain: ReverieVisualChainV1, stored: StoredVisualArtifact, description: str | None,
) -> tuple[bool, VisualProductionReceiptV1 | None]:
    """Chain row, then artifact row + production acknowledgement. Both idempotent
    (chain insert is ON CONFLICT DO NOTHING; acknowledgement returns the existing
    receipt for the same bytes). Returns (chain_persisted, receipt)."""
    # Chain row before artifact row: reverie_visual_artifact.chain_id is a
    # real FK (manual_migration_reverie_visual_chain.sql). The artifact
    # insert is skipped (not just attempted-and-swallowed) when the chain
    # row itself failed to persist -- review finding: persisting the
    # artifact unconditionally meant a transient chain-row failure still
    # attempted the artifact insert, which would then also fail its own
    # FK check, burying the real cause behind a second, confusing warning.
    if not await asyncio.to_thread(persist_reverie_visual_chain, chain):
        logger.warning(
            "visual chain artifact skipped chain=%s: chain row failed to persist", chain.chain_id
        )
        return False, None
    artifact = ReverieVisualArtifactV1(
        sha256=stored.sha256,
        chain_id=chain.chain_id,
        step_index=0,
        mime=stored.mime,
        bytes=stored.bytes,
        width=stored.width,
        height=stored.height,
        path=stored.path,
        description=description,
    )
    receipt = await asyncio.to_thread(acknowledge_visual_production, chain, artifact)
    if receipt is not None:
        chain.chain_json["production_receipt"] = receipt.model_dump(mode="json")
    return True, receipt


def visual_outcome_for_chain(chain: ReverieVisualChainV1 | None) -> str:
    """The typed outcome a run-once result reports for its terminal chain."""
    production = chain.chain_json.get("production_receipt") if chain else None
    return ("produced" if production else "deferred_busy" if chain is None else
            "deferred_thermal" if chain.terminal_reason == "thermal_refused" else
            "deferred_resource" if chain.terminal_reason == "resource_deferred" else
            "unknown" if chain.terminal_reason == "run_deadline_exceeded" else "failed")


def build_visual_execution_receipt(
    request: VisualRunRequestV1, attempt_id: str | None, chain: ReverieVisualChainV1 | None, outcome: str,
) -> VisualExecutionReceiptV1:
    production = chain.chain_json.get("production_receipt") if chain else None
    thermal = chain.chain_json.get("thermal_gate") if chain else {"reason": "thermal_not_evaluated"}
    selection = chain.context_selection if chain else None
    return VisualExecutionReceiptV1(
        request=request, attempt_id=attempt_id or (chain.chain_id if chain else None),
        outcome=outcome, gate_reason=chain.terminal_reason if chain else "already_in_flight",
        thermal_gate=thermal or {},
        source_selection_status="selected" if selection else "source_selection_not_reached",
        source_kind=selection.source_kind if selection else None,
        source_refs=([selection.reverie.thought_id, selection.reverie.text_chain_id]
                     if selection and selection.reverie else
                     [selection.source.source_id] if selection and selection.source else []),
        artifact_persisted=production is not None,
        production_receipt=VisualProductionReceiptV1.model_validate(production) if production else None,
    )


@asynccontextmanager
async def visual_chain_single_flight(*, deadline_sec: float):
    """Hold the process single-flight lock shared by run-once and the durable
    generate step. Yields False immediately (no wait) when it is already held.
    `deadline_sec` is how long this holder may legitimately keep it, so run-once's
    past-deadline warning judges the holder by its own budget."""
    global _visual_chain_started_at, _visual_chain_holder_deadline_sec
    if _visual_chain_lock.locked():
        yield False
        return
    async with _visual_chain_lock:
        _visual_chain_started_at = time.monotonic()
        _visual_chain_holder_deadline_sec = deadline_sec
        try:
            yield True
        finally:
            _visual_chain_started_at = None
            _visual_chain_holder_deadline_sec = None


async def _run_visual_chain_body(
    bus: OrionBusAsync, *, now_fn: Any = _now, cortex_client: CortexExecClient | None = None,
    attempt_id: str | None = None, run_request: dict | None = None, thermal_gate: dict | None = None,
) -> ReverieVisualChainV1:
    """The actual run. Called only by `run_visual_chain_once`, which owns the
    single-flight lock and the deadline around this.

    Split out of `run_visual_chain_once` 2026-08-31 so the lock hold can be
    bounded by `asyncio.wait_for`. Every hop in here already has its own
    timeout, but per-hop timeouts do not bound the WHOLE run -- they sum, and
    a `urlopen` socket timeout is not a total-operation deadline (a peer that
    dribbles bytes resets it on every chunk). Before the split, a run that
    outlived its caller kept the lock and every later dispatch got
    `already_in_flight`, indistinguishable from healthy busy-ness; observed
    live holding it long enough to need a container restart. `express` is
    dispatched by the motor allocator, so a held lock silently un-schedules
    Orion's only outward action, with no error raised anywhere.

    The stages are the same functions the durable step path (`visual_steps.py`)
    runs one at a time; this body runs them back to back in memory.
    """
    global _visual_chain_body_chain_id
    chain_id = attempt_id or str(uuid4())
    _visual_chain_body_chain_id = chain_id
    plan = await compute_visual_plan(bus, chain_id=chain_id, cortex_client=cortex_client)
    await close_plan_now(plan, chain_id)

    async def _generation_failed(error: BaseException) -> ReverieVisualChainV1:
        logger.warning("visual chain generation failed chain=%s err=%s", chain_id, error)
        chain = build_generation_failed_chain(
            chain_id, plan, error, thermal_gate=thermal_gate, run_request=run_request, now_fn=now_fn
        )
        with suppress(Exception):
            await asyncio.to_thread(persist_reverie_visual_chain, chain)
        return chain

    try:
        # This run-once route opens no act (acts open in visual_steps.py), so the chain id is the lease's turn.
        png_bytes = await generate_visual_bytes(plan.prompt, correlation_id=chain_id, bus=bus)
    except DiffusionResourceDeferred as exc:
        chain = build_resource_deferred_chain(
            chain_id, plan, str(exc), thermal_gate=thermal_gate, run_request=run_request, now_fn=now_fn
        )
        await asyncio.to_thread(persist_reverie_visual_chain, chain)
        return chain
    except Exception as exc:
        return await _generation_failed(exc)

    # store_visual_artifact (disk write) and upload_to_percept_store (a
    # network round trip) both operate on the same immutable png_bytes
    # with no data dependency between them -- run concurrently so the
    # wall-clock cost is max(), not sum() (review finding). A store
    # failure is a real generation failure (nothing to persist); an
    # upload failure only degrades the re-observation step below (module
    # docstring) -- handled separately despite running concurrently.
    store_result, upload_result = await asyncio.gather(
        asyncio.to_thread(
            store_visual_artifact, png_bytes, base_dir=settings.visual_chain_storage_dir
        ),
        asyncio.to_thread(
            upload_to_percept_store,
            png_bytes,
            base_url=settings.visual_chain_percept_store_url,
            token=settings.visual_chain_percept_store_token,
            timeout_sec=settings.visual_chain_percept_upload_timeout_sec,
        ),
        return_exceptions=True,
    )

    if isinstance(store_result, BaseException):
        return await _generation_failed(store_result)
    stored: StoredVisualArtifact = store_result

    description = await describe_uploaded_visual(
        bus, upload_result, chain_id=chain_id, sha256=stored.sha256
    )
    chain = build_production_chain(
        chain_id, plan, artifact_sha256=stored.sha256, description=description,
        thermal_gate=thermal_gate, run_request=run_request, now_fn=now_fn,
    )
    chain_persisted, _ = await persist_visual_production(chain, stored, description)
    if not chain_persisted:
        return chain

    logger.info(
        "visual chain complete chain=%s sha=%s described=%s",
        chain_id,
        stored.sha256[:12],
        bool(description),
    )
    return chain


async def run_visual_chain_worker(stop_event: asyncio.Event | None = None) -> None:
    """Self-driven visual-chain loop. Default-off; no-op unless
    ORION_VISUAL_CHAIN_ENABLED. Sequential run-then-sleep shape (module
    docstring) is what gives the single-flight/no-backlog guarantee its
    structural teeth.
    """
    if not settings.visual_chain_enabled:
        logger.info("visual chain disabled; worker not started")
        return
    if not settings.orion_bus_enabled:
        logger.info("bus disabled; visual chain worker not started")
        return

    bus = OrionBusAsync(url=settings.orion_bus_url)
    await bus.connect()

    logger.info(
        "visual chain worker started interval=%ss diffusion_host=%s",
        settings.visual_chain_interval_sec,
        settings.diffusion_host_base_url,
    )
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                await run_visual_chain_once(bus)
            except Exception:
                logger.exception("unhandled visual chain error")
            fold_bus(bus)  # per run: this worker bus lives for the process (app/rpc_health.py)
            try:
                if stop_event is not None:
                    await asyncio.wait_for(
                        stop_event.wait(), timeout=settings.visual_chain_interval_sec
                    )
                    break
                await asyncio.sleep(settings.visual_chain_interval_sec)
            except asyncio.TimeoutError:
                continue
    except asyncio.CancelledError:
        raise
    finally:
        with suppress(Exception):
            await bus.close()


async def run_visual_chain_watchdog(stop_event: asyncio.Event | None = None) -> None:
    """Independent staleness check for the visual-chain worker above.

    Deliberately a SEPARATE asyncio task, not something called from inside
    `run_visual_chain_worker`'s own loop: a worker that has wedged (confirmed
    live 2026-09-04, 24+ hours silent, zero errors) can never call anything
    about its own staleness -- the only place this is observable from is
    outside it, by asking Postgres directly how old the newest
    `reverie_visual_chain` row is. Mirrors `run_visual_chain_worker`'s own
    run-then-sleep shape (module docstring) and
    `orion-field-digester/app/worker.py`'s `_health_loop`.

    Default-off unless BOTH `visual_chain_enabled` AND `orion_bus_enabled` --
    matching `run_visual_chain_worker`'s own two-flag guard exactly (review
    finding: an earlier version of this function checked only the first flag,
    so `ORION_VISUAL_CHAIN_ENABLED=true` with the bus off -- where the worker
    legitimately never produces a row, by design -- would eventually cross
    the staleness threshold and fire a permanent false attention request for
    a pipeline that was never supposed to run in that config).
    """
    if not settings.visual_chain_enabled:
        logger.info("visual chain disabled; watchdog not started")
        return
    if not settings.orion_bus_enabled:
        logger.info("bus disabled; visual chain watchdog not started")
        return

    from .store import visual_chain_age_minutes
    from .visual_chain_health_monitor import check_visual_chain_staleness

    logger.info(
        "visual chain watchdog started interval=%ss threshold_min=%s",
        settings.visual_chain_watchdog_check_interval_sec,
        settings.visual_chain_staleness_threshold_min,
    )
    while True:
        if stop_event is not None and stop_event.is_set():
            break
        try:
            age_min = await asyncio.to_thread(visual_chain_age_minutes)
            # Review finding: check_visual_chain_staleness makes synchronous
            # requests.get/post calls to orion-notify (up to ~20s across
            # both) -- calling it inline would block this whole process's
            # event loop (FastAPI, the bus worker, reverie's own loop) for
            # that window, worst-cased exactly when orion-notify itself is
            # slow during the incident being alerted on. to_thread here for
            # the same reason it's already used for the DB read above.
            await asyncio.to_thread(check_visual_chain_staleness, age_min)
        except Exception:
            logger.exception("visual_chain_watchdog_tick_failed")
        try:
            if stop_event is not None:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=settings.visual_chain_watchdog_check_interval_sec
                )
                break
            await asyncio.sleep(settings.visual_chain_watchdog_check_interval_sec)
        except asyncio.TimeoutError:
            continue
