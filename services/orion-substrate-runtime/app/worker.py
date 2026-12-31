from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field as _dataclass_field
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence
from uuid import uuid4

import requests

from orion.biometrics.node_catalog import NodeCatalog
from orion.rest_mode.store import RestReader
from orion.grammar.publish import publish_grammar_event
from orion.core.bus.resilience import run_subscription
from orion.core.schemas.drives import DriveStateV1
from orion.schemas.attention_candidate import PERCEPTION_NODE_ID, PERCEPTION_WALKWAY_NODE_ID
from orion.schemas.biometrics_projection import (
    ActiveNodePressureProjectionV1,
    NodeBiometricsProjectionV1,
)
from orion.schemas.codebase_delta import CodebaseDeltaV1
from orion.schemas.grammar import GrammarEventV1
from orion.schemas.harness_finalize import HarnessPostTurnClosureV1
from orion.schemas.reduction_receipt import ReductionReceiptV1
from orion.schemas.telemetry.cabinet_ambient_spike import CabinetAmbientSpikeV1
from orion.schemas.world_model import WorldModelTaskRequestPayload
from orion.structural_mass.git_delta import GitChurnDelta
from orion.vision.stream_ids import BODY_CAR_STREAM_ID, CAR_VIEW_STREAM_IDS, safe_camera_name
from orion.structural_mass.graph_delta import GraphStructuralDelta
from orion.structural_mass.pr_lifecycle import PrLifecycleDelta
from orion.substrate.biometrics_loop.constants import (
    ACTIVE_NODE_PRESSURE_PROJECTION_ID,
    GRAMMAR_CURSOR_NAME,
    NODE_BIOMETRICS_PROJECTION_ID,
)
from orion.substrate.biometrics_loop.pipeline import (
    _empty_node_bio,
    _empty_pressure,
    process_biometrics_grammar_events,
)
from orion.substrate.cabinet_ambient_spike_consumer import (
    apply_cabinet_ambient_spike_bump,
    build_cabinet_ambient_spike_grammar_events,
)
from orion.substrate.biometrics_loop.pressure_organ import (
    build_absence_trigger_event,
    sweep_absent_nodes,
    sweep_suppressible_nodes,
)
from orion.substrate.execution_loop.constants import (
    EXECUTION_GRAMMAR_CURSOR_NAME,
    EXECUTION_TRAJECTORY_PROJECTION_ID,
)
from orion.substrate.execution_loop.pipeline import process_execution_grammar_events
from orion.substrate.falkor_codec import ACTIVATION_STATE_KEYS as _ACTIVATION_STATE_KEYS
from orion.substrate.falkor_codec import TICK_OWNED_NODE_PROPERTIES as _TICK_OWNED_NODE_PROPERTIES
from orion.substrate.execution_loop.projection import empty_execution_projection
from orion.substrate.transport_loop.constants import (
    TRANSPORT_BUS_PROJECTION_ID,
    TRANSPORT_GRAMMAR_CURSOR_NAME,
)
from orion.substrate.prediction_error_freshness import is_retired_prediction_error_node
from orion.substrate.prediction_error import (
    CodebaseMassBaseline,
    perception_prediction_error,
    vision_channel_staleness_pressure,
    codebase_prediction_error,
)
from orion.substrate.transport_loop.pipeline import (
    empty_transport_projection,
    process_transport_grammar_events,
)
from orion.schemas.chat_projection import ChatSessionProjectionV1
from orion.substrate.chat_loop.constants import (
    CHAT_GRAMMAR_CURSOR_NAME,
    CHAT_SESSION_PROJECTION_ID,
)
from orion.substrate.chat_loop.pipeline import process_chat_grammar_events
from orion.substrate.route_loop.constants import (
    ROUTE_ARBITRATION_PROJECTION_ID,
    ROUTE_GRAMMAR_CURSOR_NAME,
)
from orion.substrate.route_loop.pipeline import process_route_grammar_events
from orion.substrate.route_loop.projection import empty_route_projection
from orion.substrate.llm_inference_loop.constants import (
    LLM_INFERENCE_GRAMMAR_CURSOR_NAME,
    LLM_INFERENCE_PROJECTION_ID,
    LLM_INFERENCE_SOURCE_SERVICE,
)
from orion.substrate.llm_inference_loop.pipeline import (
    empty_llm_inference_projection,
    process_llm_inference_grammar_events,
)
from orion.substrate.storage_write_loop.constants import (
    STORAGE_WRITE_GRAMMAR_CURSOR_NAME,
    STORAGE_WRITE_PROJECTION_ID,
    STORAGE_WRITE_SOURCE_SERVICE,
)
from orion.substrate.storage_write_loop.pipeline import (
    empty_storage_write_projection,
    process_storage_write_grammar_events,
)
from orion.substrate.vision_organ_loop.constants import (
    VISION_ORGAN_GRAMMAR_CURSOR_NAME,
    VISION_ORGAN_PROJECTION_ID,
    VISION_ORGAN_SOURCE_SERVICE,
)
from orion.substrate.vision_organ_loop.pipeline import (
    empty_vision_organ_projection,
    process_vision_organ_grammar_events,
)
from orion.substrate.vision_organ_loop.reducer import (
    silence_age_seconds,
    vision_organ_silence_receipt,
)

from .health_monitor import HealthMonitor
from .loop_guard import TickRunner, keep_running, tick_abandoned
from .publish import publish_accepted_events
from .reducer_health import (
    health_snapshots,
    record_cursor_advance,
    record_error,
    record_quarantine,
    record_success,
    record_tick,
)
from .settings import Settings, get_settings
from .store import AlarmReadMisuse, BiometricsSubstrateStore, dead_peer_connect_args
from .world_model_features import (
    WorldModelFeatureDims,
    assemble_world_model_trajectory_step,
)

logger = logging.getLogger("orion.substrate.runtime")


def _graph_read_ok(store: Any, receipt: Any) -> bool:
    """False when the graph read failed and the tick ran on the last good copy.

    Only FalkorDB's store makes scan receipts. From it, no receipt means no scan
    happened. The other stores cannot answer, see ``_warn_if_graph_age_unknown``.
    """
    if receipt is None:
        return not hasattr(store, "last_scan_receipt")
    return bool(receipt.complete)


def _warn_if_graph_age_unknown(store: Any) -> None:
    """Say once, at start, that a failed graph read will not raise the stall card."""
    from orion.substrate.store import InMemorySubstrateGraphStore

    if hasattr(store, "last_scan_receipt") or isinstance(store, InMemorySubstrateGraphStore):
        return  # an in-memory graph has no copy that can go old
    logger.warning(
        "substrate_graph_copy_age_unknown store=%s: a tick on an old graph copy counts as progress",
        type(store).__name__,
    )

_PREDICTION_ERROR_NODE_FLAG = "SUBSTRATE_WRITE_PREDICTION_ERROR_NODES"

_TRUTHY = {"1", "true", "yes", "on"}
# Limit on the bus publishes inside the attention and dynamics loops. Each is
# one or a few small messages; a publish that hangs must not stop the loop (#5004).
_LOOP_PUBLISH_TIMEOUT_SEC = 30.0
# How often an idle vision organ poll re-reads its projection to check for router
# silence. Far below VISION_ORGAN_SILENCE_SEC (180 s), so the alarm is late by
# at most this much.
_VISION_ORGAN_SILENCE_CHECK_SEC = 10.0
# Staleness gate for the cached drive state: a stalled drive publisher must not
# keep forcing involuntary movement forever off a frozen snapshot. Fail-open
# toward *not* moving.
_DRIVE_STATE_MAX_AGE_SEC = 300.0
# node_id -> domain key, matching the fixed identities _write_prediction_error_node()
# upserts to and the domain names orion.substrate.attention_self_model expects in
# prediction_error_by_domain. (node:substrate.harness_closure was never in this
# map and its producer was removed 2026-11-11.)
# node:substrate.codebase (codebase_prediction_error(), 2026-07-31) is ALSO
# intentionally excluded here, for a different reason: the design spec
# (docs/superpowers/specs/2026-07-30-codebase-mass-signal-design.md, Phase 3)
# explicitly defers wiring any downstream consumer -- including this reducer's
# own prediction_error_by_domain -- until Phase 1's replay reads MET. Confirmed
# live by code review 2026-07-31: without this comment, a future "complete the
# domain parity" pass could add this entry without realizing that decision was
# already made deliberately, not an oversight. Revisit only alongside a real
# Phase 3 patch, not as a drive-by fix.
#
# node:substrate.transport REMOVED 2026-07-31 -- the last live read of the
# retired transport domain. Its producer write was killed 2026-07-26
# (docs/superpowers/specs/2026-07-26-transport-domain-retirement-bus-synaptic-
# successor-design.md) but this entry stayed, so the reducer kept reading a node
# that had stopped moving: live at removal time it held prediction_error=0.556
# with observed_at=2026-07-24, five days after its last write and seven days
# stale. This entry was the leftover. (Its 2026-07 successor,
# node:substrate.bus_synaptic, and node:substrate.route were themselves retired
# 2026-11 in PE suite rebuild step 5 -- neither was a forecast.)
#
# Kept as a set-equality test (tests/test_prediction_error_domain_map.py)
# against ACTIVE_INFERENCE_DOMAINS rather than a comment, because "the write is
# dead but a reader still lists it" is exactly the partial retirement CLAUDE.md
# §0A forbids, and a comment does not stop the next patch re-adding it.
# node:substrate.chat left 2026-11-13 (PE suite rebuild retire step 6): its
# successor, node:prediction.chat_turn, is a scored forecast that rests at 0
# and is absent between chat turns, so it is not a self-model domain.
# node:substrate.biometrics left 2026-11-18 (retire step 6, #3575): mean change
# of pressure hints / 0.30, not a forecast. Its successors, node:prediction.
# body_joint / .room_joint (family A joint surprise), are written per scored
# 5-min bucket and go stale between, so they are not self-model domains either.
# node:substrate.execution left 2026-11-24 (retire step 6, #3576), the last one:
# a clipped EWMA z of cortex-exec pressure-hint change, not a forecast. The map
# is now EMPTY (it still equals ACTIVE_INFERENCE_DOMAINS, also empty), so the
# self-model tick passes no prediction_error_by_domain and its PE confidence
# reads unknown.
_PREDICTION_ERROR_DOMAIN_NODE_IDS: dict[str, str] = {}


def _prediction_error_nodes_enabled() -> bool:
    return os.getenv(_PREDICTION_ERROR_NODE_FLAG, "true").strip().lower() in _TRUTHY


# docs/superpowers/specs/2026-07-22-transport-bus-signal-quality-measurement-design.md
# item 1: log any bus whose incident-bearing pressure signals are nonzero, so a
# real incident does not pass unnoticed. `backpressure` (and its raw input
# `max_stream_depth`) left this set 2026-09-25 when the XLEN depth family was
# retired (fix/bus-observer-scope): it never fired once in 24,633 live ticks
# and XLEN is retained length, not backlog.
_TRANSPORT_INCIDENT_FIELDS = (
    "catalog_drift_pressure",
    # observer_failure_pressure retired 2026-10-07 (#2534 decision 4).
    "reliability_pressure",
)


def _log_transport_incident_signals(projection: Any) -> None:
    """Log (INFO) any bus whose pressure/count signals are non-trivially nonzero
    this tick -- see docs/superpowers/specs/2026-07-22-transport-bus-signal-
    quality-measurement-design.md item 1. Read-only w.r.t. the projection;
    never raises, so a malformed row can't take down the transport tick."""
    try:
        for bus_id, bus in (projection.buses or {}).items():
            nonzero = {
                field: value
                for field in _TRANSPORT_INCIDENT_FIELDS
                if (value := getattr(bus, field, 0.0)) > 0.0
            }
            if nonzero:
                logger.info(
                    "transport_incident_signal bus=%s nonzero=%s",
                    bus_id,
                    nonzero,
                )
    except Exception:
        logger.warning("failed to check transport incident signals", exc_info=True)


# 2026-07-31 (PR #1547 proposal): the grammar-event-batch-driven domains
# below (biometrics/execution/chat/route) always have the real batch of
# GrammarEventV1 events that this tick fetched sitting in scope right where
# this receipt gets built -- every sibling reducer in this codebase
# (orion/substrate/chat_loop/reducer.py, execution_loop/reducer.py,
# route_loop/reducer.py, transport_loop/reducer.py) already threads that
# same batch's event_ids into its own StateDeltaV1.caused_by_event_ids.
# These four call sites were the sole holdouts among the batch-driven ticks
# hardcoding `[]` -- meaning the receipts backing
# prediction_error_confidence/prediction_error_by_domain (orion/substrate/
# attention_self_model.py), the exact composite "mood" signal Juniper was
# asking to explain causally, carried no evidence trail at all, even though
# services/orion-hub/scripts/substrate_biometrics_routes.py's
# /biometrics-node/{node_id}/latest route and orion/substrate/receipts/
# retention.py::primary_event_id() both already read this field on every
# OTHER receipt. `bus_synaptic` and `codebase` are separate, deliberate
# exclusions -- see the comments at their own call sites, not oversights
# this comment is claiming to have closed.
#
# Same `_EVIDENCE_CAP` convention as chat_loop/reducer.py -- an unbounded
# list here would grow with EXECUTION_GRAMMAR_BATCH_LIMIT etc. exactly the
# way `evidence_event_ids` did in the pressure and execution-merge reducers
# before those got capped. Kept as its own local constant rather than a
# shared cross-module constant (review finding, 2026-07-31): chat_loop/
# reducer.py and chat_loop/grammar_extract.py already each define their own
# `=50` independently, so a new shared constant here would fix the
# duplication for one of four existing copies, not all of them -- a real
# consolidation is a separate, dedicated patch, not a rider on this one.
_PREDICTION_ERROR_EVIDENCE_CAP = 50

# The tick-owned fields _write_prediction_error_node must not write on an
# existing node (pressure, dormancy, activation, recency, decay stamp). Set only
# when the write creates the node. See that method's docstring.
_PE_WRITER_SKIPS_TICK_OWNED: frozenset[str] = _TICK_OWNED_NODE_PROPERTIES | _ACTIVATION_STATE_KEYS


def _prediction_error_evidence_event_ids(
    events: Sequence[GrammarEventV1], *, quarantined_event_ids: Sequence[str] = ()
) -> list[str]:
    """Real, atom-backed event_ids from a tick's fetched batch, minus any this
    same tick quarantined as poison.

    Review finding, 2026-07-31: `_process_events_with_poison_isolation` can
    return a quarantined event's id as its own `last_id`/cursor-advance
    value (a poison event still needs the cursor to move past it), which is
    a different, cursor-advancement concern from this function's job. But
    that same quarantined event is *also* recorded with
    `rejected_event_ids=[event.event_id]` in its own quarantine receipt
    (`_quarantine_poison_event`) -- it never actually contributed to the
    projection diff that produced this tick's prediction_error. Naming it as
    `caused_by_event_ids` evidence here would contradict that quarantine
    receipt's own "rejected" verdict, so it is excluded explicitly rather
    than left to slip through a bare `events` scan.
    """
    quarantined = set(quarantined_event_ids)
    return [e.event_id for e in events if e.atom and e.event_id not in quarantined]


# Every prediction-error domain saves this receipt on EVERY tick, including a
# calm tick whose value is exactly 0.0 (2026-09-25). It used to be gated on
# `error > 0.0` as an "audit trail of notable events", but the receipt is not
# only an audit trail -- it is the ONLY path into two current-state reads:
#   1. orion-field-digester's field node vector `prediction_error` channel
#      (state_deltas.py's `target_kind == "prediction_signal"` perturbation,
#      mode="replace", which also stamps node_vector_updated_at), and
#   2. orion-attention-runtime's Candidate A precision baseline
#      (substrate_node_prediction_error_baseline, folded one receipt at a time,
#      with `last_value` used as the target's current error).
# A gated receipt left both frozen at the last NON-ZERO value. Confirmed live
# 2026-09-24/25: node:substrate.route's field value sat at 0.0003 with
# node_vector_updated_at 12h+ old while its tick kept running and writing a
# real 0.0 to the FalkorDB node every time. `prediction_error` is not decayed
# (absent from NODE_DECAY_CHANNELS), so nothing else ever corrected it.
# vision/perception already emitted every tick for this reason; this extends
# it to biometrics/execution/chat/codebase (route and bus_synaptic too, until
# their retirement 2026-11).
# tests/test_prediction_error_receipt_not_gated.py enforces it structurally.
def _prediction_error_receipt(
    *,
    reducer_key: str,
    node_id: str,
    prediction_error: float | None,
    now: datetime,
    caused_by_event_ids: Sequence[str] = (),
    definition_version: int | None = None,
    missing_reason: str | None = None,
) -> Any:
    """Field-bound receipt for one prediction-error write.

    ``missing_reason`` set (2026-11-10, PE suite rebuild spec retire step 8):
    the producer has no reading this tick. The delta then carries NO
    ``pressure_hints.prediction_error`` and names the reason under
    ``after[PREDICTION_ERROR_MISSING_REASON_KEY]``; orion-field-digester
    (state_deltas.py) drops the node's ``prediction_error`` channel instead of
    writing a value. Before this, the perception tick sent a 0.0 placeholder
    here, and the field read a dead camera as a calm one (live 2026-11-08
    09:00:33-09:01:34: three 0.0 field writes over a 95 s embedding gap).
    ``prediction_error`` must be None exactly when ``missing_reason`` is set.
    """
    from orion.schemas.prediction_error_definitions import prediction_error_definition_version
    from orion.schemas.reduction_receipt import ReductionReceiptV1
    from orion.schemas.state_delta import StateDeltaV1
    from orion.substrate.prediction_error_freshness import PREDICTION_ERROR_MISSING_REASON_KEY
    import uuid

    reason = str(missing_reason).strip() if missing_reason is not None else ""
    if bool(reason) == (prediction_error is not None):
        raise ValueError(
            "_prediction_error_receipt needs exactly one of prediction_error or missing_reason"
        )
    delta_id = f"prediction_error:{reducer_key}:{now.isoformat()}"
    receipt_id = f"receipt:prediction_error:{reducer_key}:{uuid.uuid4().hex[:8]}"
    after: dict[str, Any] = {
        "node_id": node_id,
        "pressure_hints": (
            {} if prediction_error is None else {"prediction_error": round(prediction_error, 4)}
        ),
        # Which formula produced this number. The attention runtime
        # restarts its precision baseline for this target when the
        # version moves and folds only matching receipts
        # (orion/schemas/prediction_error_definitions.py). Kept out of
        # pressure_hints so no digester channel is created for it.
        "definition_version": (
            definition_version
            if definition_version is not None
            else prediction_error_definition_version(reducer_key)
        ),
    }
    if reason:
        after[PREDICTION_ERROR_MISSING_REASON_KEY] = reason
    return ReductionReceiptV1(
        receipt_id=receipt_id,
        state_deltas=[
            StateDeltaV1(
                delta_id=delta_id,
                target_projection=f"substrate.{reducer_key}.projection",
                target_kind="prediction_signal",
                target_id=node_id,
                operation="update",
                after=after,
                caused_by_event_ids=list(
                    caused_by_event_ids[:_PREDICTION_ERROR_EVIDENCE_CAP]
                ),
                reducer_id=f"substrate.{reducer_key}",
            )
        ],
        created_at=now,
    )


# Streams whose frame-embedding surprise feeds PERCEPTION_WALKWAY_NODE_ID
# instead of PERCEPTION_NODE_ID (settings.perception_walkway_stream_ids).
_DEFAULT_PERCEPTION_WALKWAY_STREAM_IDS = "walkway"
# Streams whose surprise is scored, logged and kept in their own per-stream
# baseline, but feeds NO node (settings.perception_log_only_stream_ids). The
# Ring doorbell (2026-10-17): sharing the walkway node let a doorbell burst
# overwrite the walkway's score/warm-up count and keep a dead walkway from
# reading stale; the room node is worse. Its own node needs the metric gate.
# The body car's view (2026-12-25) is the other one: it changes because Orion drives.
_DEFAULT_PERCEPTION_LOG_ONLY_STREAM_IDS = f"doorbell,{BODY_CAR_STREAM_ID}"


def _parse_stream_ids(raw: Any, default: str) -> frozenset[str]:
    """Comma-separated stream names -> set. A non-string (unset, or a test
    double's MagicMock) falls back to ``default``; an explicit empty string
    is an empty set, i.e. every stream feeds the room node."""
    if not isinstance(raw, str):
        raw = default
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


@dataclass
class _PerceptionGroupState:
    """Latest perceptual prediction-error reading for one published node.

    Same four facts the room node keeps in the ``_last_perception_*``
    attributes, for the walkway node: the latest real score not yet published
    (``_take_perception_score``; None once the tick has published it), how many surprise
    samples its scalar baseline has seen (still-warming check), when its last
    embedding arrived (staleness clock) and which stream sent it. In-memory
    "how is this lately" cache; the durable state is the per-stream row in
    substrate_perception_embedding_baseline.
    """

    score: float | None = None
    surprise_n: int = 0
    embedding_at: datetime | None = None
    stream_id: str | None = None
    lock: threading.Lock = _dataclass_field(default_factory=threading.Lock, repr=False, compare=False)


# Why a node's published prediction_error is a placeholder, not a reading
# (orion/substrate/prediction_error_freshness.py PREDICTION_ERROR_MISSING_REASON_KEY).
PERCEPTION_MISSING_STALE = "stale"
PERCEPTION_MISSING_WARMING = "warming"
PERCEPTION_MISSING_NO_FRAME = "no_scored_frame_since_last_tick"


@dataclass(frozen=True)
class ReducerSpec:
    reducer_key: str
    cursor_name: str
    source_service: str
    enabled: Callable[[Settings], bool]
    batch_limit: Callable[[Settings], int]


REDUCER_SPECS: tuple[ReducerSpec, ...] = (
    ReducerSpec(
        reducer_key="biometrics",
        cursor_name=GRAMMAR_CURSOR_NAME,
        source_service="orion-biometrics",
        enabled=lambda s: True,
        batch_limit=lambda s: s.biometrics_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="execution_trajectory",
        cursor_name=EXECUTION_GRAMMAR_CURSOR_NAME,
        source_service="orion-cortex-exec",
        enabled=lambda s: s.enable_execution_trajectory_reducer,
        batch_limit=lambda s: s.execution_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="transport_bus",
        cursor_name=TRANSPORT_GRAMMAR_CURSOR_NAME,
        source_service="orion-bus",
        enabled=lambda s: s.enable_transport_bus_reducer,
        batch_limit=lambda s: s.transport_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="chat_grammar",
        cursor_name=CHAT_GRAMMAR_CURSOR_NAME,
        source_service="orion-hub",
        enabled=lambda s: s.enable_chat_grammar_reducer,
        batch_limit=lambda s: s.chat_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="route_grammar",
        cursor_name=ROUTE_GRAMMAR_CURSOR_NAME,
        source_service="orion-cortex-orch",
        enabled=lambda s: s.enable_route_grammar_reducer,
        batch_limit=lambda s: s.route_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="llm_inference",
        cursor_name=LLM_INFERENCE_GRAMMAR_CURSOR_NAME,
        source_service=LLM_INFERENCE_SOURCE_SERVICE,
        enabled=lambda s: s.enable_llm_inference_reducer,
        batch_limit=lambda s: s.llm_inference_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="storage_write",
        cursor_name=STORAGE_WRITE_GRAMMAR_CURSOR_NAME,
        source_service=STORAGE_WRITE_SOURCE_SERVICE,
        enabled=lambda s: s.enable_storage_write_reducer,
        batch_limit=lambda s: s.storage_write_grammar_batch_limit,
    ),
    ReducerSpec(
        reducer_key="vision_organ",
        cursor_name=VISION_ORGAN_GRAMMAR_CURSOR_NAME,
        source_service=VISION_ORGAN_SOURCE_SERVICE,
        enabled=lambda s: s.enable_vision_organ_reducer,
        batch_limit=lambda s: s.vision_organ_grammar_batch_limit,
    ),
)


# Lanes after the first six look their spec up by reducer_key, not by position:
# two lanes added in parallel (storage_write, vision_organ) both claimed index 6.
REDUCER_SPEC_BY_KEY: dict[str, ReducerSpec] = {spec.reducer_key: spec for spec in REDUCER_SPECS}
assert len(REDUCER_SPEC_BY_KEY) == len(REDUCER_SPECS), "duplicate reducer_key in REDUCER_SPECS"

def _prediction_error_label(node_id: str) -> str:
    """Human-readable label for a substrate prediction-error concept node.

    These nodes render in the Concept Atlas alongside organically-discovered
    topics, so their label is read by a person. It used to be
    ``f"substrate:{node_id}"``, i.e. ``substrate:node:substrate.perception``
    -- a non-empty string that is not a label, just the id said twice. See
    docs/superpowers/specs/2026-08-28-concept-induction-topic-model-rebuild-design.md.

    ``node:substrate.chat`` -> ``"Chat prediction error"``; a signal node gets its own name
    (``node:substrate.perception`` -> ``"Room camera scene change"``).
    Falls back to the raw node_id if it does not match the expected shape --
    never returns an empty label (the schema requires one) and never invents a
    domain name that is not in the id.
    """
    from orion.substrate.prediction_error_freshness import SIGNAL_NODE_LABELS

    alarm = SIGNAL_NODE_LABELS.get(str(node_id or "").strip())
    if alarm:
        # An alarm or a camera is not a prediction error (cabinet warming alarm,
        # strain news, street event alarm; room / walkway camera scene change):
        # the atlas and reverie read this label.
        return f"{alarm[:1].upper()}{alarm[1:]}"
    domain = str(node_id or "").strip()
    for prefix in ("node:substrate.", "node:", "substrate."):
        if domain.startswith(prefix):
            domain = domain[len(prefix) :]
            break
    domain = domain.replace("_", " ").replace(".", " ").strip()
    if not domain:
        # .strip() matters: a whitespace-only node_id would otherwise return
        # "   " -- long enough to pass ConceptNodeV1's min_length=1 while
        # rendering as a blank label in the atlas. Caught by this function's
        # own test.
        return str(node_id or "").strip() or "substrate prediction error"
    return f"{domain[:1].upper()}{domain[1:]} prediction error"


def _on_event_loop_thread() -> bool:
    """True when called from a thread that is running an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class BiometricsSubstrateWorker:
    # Single-flight build of the shared substrate store (_get_substrate_graph_store).
    # A Falkor store hydrates the whole graph in its constructor. Before 2026-10-20
    # six tick threads raced past the None check at boot and each hydrated its own
    # copy, while a loop-thread caller built one inline and froze the event loop
    # ~3 min. The build lock is held for the whole hydrate, so the event loop
    # never waits on it; the warm lock only guards the warming flag. Class-level
    # defaults so workers built via __new__ (tests) have them; one worker per process.
    _substrate_graph_store_lock = threading.Lock()
    _substrate_graph_store_warm_lock = threading.Lock()
    _substrate_graph_store_warming = False
    _substrate_graph_store: Any = None
    _contest_runner: TickRunner | None = None
    _dynamics_runner: TickRunner | None = None
    _rest: RestReader | None = None

    def __init__(self) -> None:
        self._settings = get_settings()
        self._store = BiometricsSubstrateStore(self._settings.postgres_uri)
        self._catalog = NodeCatalog.load(self._settings.node_catalog_path)
        self._rest = RestReader(self._settings.orion_bus_url)
        self._health_monitor = HealthMonitor(
            self._store, self._settings, graph_loop_status=self.graph_loop_status
        )
        self._graph_loop_runners()  # the stall clock starts with the process
        self._stop = asyncio.Event()
        self._bus = None
        # AttentionSchemaV1 projected by the most recent self-model tick,
        # handed from the sync tick (runs in a thread) to the async broadcast
        # loop, which is the only place this worker can publish from. One
        # slot, overwritten each tick: a missed publish loses one ~30s row,
        # never queues up.
        self._pending_attention_schema: Any = None
        # System One runs in the same sync attention tick. Grammar publication
        # must happen back on the async loop, so use a bounded one-tick handoff
        # just like _pending_attention_schema above. Each tick replaces the
        # prior batch; no backlog can accumulate if the bus is unavailable.
        self._pending_system_one_grammar_events: list[GrammarEventV1] = []
        # One-slot handoff for the typed operational System One frame published
        # on orion:system_one:appraisal (distinct from the grammar shadow).
        self._pending_system_one_appraisal_frame: Any = None
        self._tasks: list[asyncio.Task[None]] = []
        self._substrate_graph_store: Any = None
        # Bounds the cold-start case of every clock-driven reading: without it, a
        # restart during an ongoing outage would skip the write forever and
        # report silence (vision organ silence path, perception tick).
        self._process_started_at: datetime = datetime.now(timezone.utc)
        self._sql_engine: Any = None
        # Wall clock of the vision organ lane's last silence write (rate limit),
        # and of its last idle silence check (the poll runs every second; the
        # projection read behind the check does not need to).
        self._vision_organ_last_silence_write: datetime | None = None
        self._vision_organ_last_silence_check: datetime | None = None
        # Orion embodiment (C producer): latest drive state cached off the bus,
        # mapped to one involuntary intent per dynamics tick. Default-off.
        self._latest_drive_state: DriveStateV1 | None = None
        self._latest_drive_state_at: datetime | None = None
        self._brain_frame_seq: int = 0
        # AST/HOT self-model tick's in-process trend buffer (docs/superpowers/
        # specs/2026-07-29-ast-hot-reducer-live-ticking-design.md). Private,
        # per-process state -- never persisted mid-computation, only the
        # reducer's own final prediction_error_trend_by_domain output is
        # written anywhere (to substrate_attention_self_model, this tick's
        # sole owned table). Restart-loses-window by design (see settings.py's
        # attention_self_model_trend_window_ticks docstring).
        self._attention_self_model_trend_buffer: deque[dict[str, float]] = deque(
            maxlen=max(2, int(self._settings.attention_self_model_trend_window_ticks))
        )
        # Perceptual prediction error (P2) state: the most recent real score
        # this process has computed (in-memory cache, read by the clock-driven
        # tick below; the durable source of truth is per-stream
        # substrate_perception_embedding_baseline), and the clock reference
        # used to detect silence -- same "how is this lately" bounded-window
        # shape as the vision-channel state above, not an audit trail. None
        # until any real embedding-bearing artifact has been observed this
        # process lifetime.
        self._last_perception_prediction_error: float | None = None
        self._last_perception_embedding_at: datetime | None = None
        self._last_perception_stream_id: str | None = None
        # The actual embedding vector, cached alongside the state above so
        # the world-model publish tick (world_model_features.py) has a real
        # vision_embedding group to send -- NOT previously cached here; the
        # P2 tick only ever needed the timestamp/stream_id/score above,
        # never the raw vector itself. Bounded-window "most recent real
        # embedding" cache, same shape as every other _last_* attribute in
        # this block, not an audit trail.
        self._last_perception_embedding_vector: list[float] | None = None
        # Cached alongside the score above so the tick below can tell "no
        # real anomaly, confirmed calm" apart from "real embeddings are
        # arriving but the scalar surprise EWMA (2026-08-19 z-score
        # migration) hasn't seen enough real magnitudes yet to compute a
        # z-score" -- review finding, 2026-08-19: without this, the tick's
        # `self._last_perception_prediction_error or 0.0` fallback silently
        # treated both cases identically, and the z-score migration widened
        # the still-warming window from one real observation to two.
        self._last_perception_surprise_n: int = 0
        # The walkway camera's own reading (2026-10-15). Everything above is
        # the ROOM cameras only (cam0, carbon) and feeds node:substrate.
        # perception; streams in settings.perception_walkway_stream_ids feed
        # node:substrate.perception_walkway from this state instead, so a busy
        # street at 2 frames/s cannot overwrite the room reading. The walkway
        # never touches _last_perception_embedding_vector above either: the
        # world-model vision_embedding group stays a room embedding.
        self._perception_walkway = _PerceptionGroupState()
        # Guards the room score's take-and-clear: the listener and the tick run
        # on different threads. Built here, not lazily, so the two first callers
        # cannot each build their own lock (review 2026-10-21).
        self._perception_room_score_lock = threading.Lock()
        # Camera scene change (PE retire Patch 3): one scorer per camera node, shared by the frame
        # listener (stage 1) and the tick (stage 2). Built here for the same reason as the lock above.
        self._scene_change_scorer_lock = threading.Lock()
        self._scene_change_scorers: dict[str, Any] = {}
        # World-model publish tick: the execution prediction-error scalar it
        # used to cache here (_last_execution_prediction_error) was retired
        # 2026-11-24 with node:substrate.execution (#3576). The
        # execution_context group is now zero-filled and flagged
        # (world_model_features.py).
        self._world_reading_link_events_cache: list[tuple[datetime, str, str]] | None = None
        self._world_reading_link_events_cache_at: datetime | None = None
        # RPC delivery bridge (orion/substrate/rpc_delivery.py): the listener
        # folds orion:rpc_health:snapshot into this rolling window, the tick
        # reads it. Built lazily-cheap here even when the flag is off.
        from orion.substrate.rpc_delivery import (
            RpcDeliveryConfig,
            RpcDeliveryWindow,
            parse_exclude_labels,
        )

        self._rpc_delivery_window = RpcDeliveryWindow(
            RpcDeliveryConfig(
                window_s=float(self._settings.rpc_delivery_window_sec),
                min_denominator=int(self._settings.rpc_delivery_min_denominator),
                exclude_labels=parse_exclude_labels(
                    self._settings.rpc_delivery_exclude_labels_raw
                ),
            )
        )
        # Newest physical-body state. The attention tick copies a live car
        # session onto the broadcast as a hold. The listener and the tick
        # do not share a thread.
        from orion.substrate.world_body_hold import WorldBodyHold

        self._world_body_lock = threading.Lock()
        self._world_body_state = None
        self._world_body_received_at = None
        self._world_body_hold = WorldBodyHold()

    @property
    def bus(self):
        return self._bus

    @property
    def stop_event(self) -> asyncio.Event:
        return self._stop

    async def start(self) -> None:
        s = self._settings
        self._start_substrate_graph_store_warm()
        if s.orion_bus_enabled:
            from orion.core.bus.async_service import OrionBusAsync

            self._bus = OrionBusAsync(url=s.orion_bus_url)
            await self._bus.connect()
        self._tasks = [
            asyncio.create_task(self._biometrics_poll_loop(), name="biometrics-substrate-poll"),
            asyncio.create_task(self._execution_poll_loop(), name="execution-substrate-poll"),
            asyncio.create_task(self._transport_poll_loop(), name="transport-substrate-poll"),
            asyncio.create_task(self._chat_poll_loop(), name="chat-substrate-poll"),
            asyncio.create_task(self._route_poll_loop(), name="route-substrate-poll"),
            asyncio.create_task(
                self._llm_inference_poll_loop(), name="llm-inference-substrate-poll"
            ),
            asyncio.create_task(
                self._storage_write_poll_loop(), name="storage-write-substrate-poll"
            ),
            asyncio.create_task(
                self._vision_organ_poll_loop(), name="vision-organ-substrate-poll"
            ),
            asyncio.create_task(self._prune_loop(), name="substrate-receipt-pruner"),
            asyncio.create_task(self._health_loop(), name="substrate-health-monitor"),
            asyncio.create_task(
                keep_running("substrate_dynamics", self._dynamics_tick_loop, self._stop),
                name="substrate-dynamics-tick",
            ),
            asyncio.create_task(self._episodic_tick_loop(), name="substrate-episodic-tick"),
            asyncio.create_task(
                self._perception_prediction_error_tick_loop(),
                name="substrate-perception-prediction-error-tick",
            ),
            asyncio.create_task(
                keep_running(
                    "substrate_attention_broadcast", self._attention_broadcast_loop, self._stop
                ),
                name="substrate-attention-broadcast",
            ),
        ]
        if (
            self._bus is not None
            and s.attention_world_body_enabled
            and s.enable_attention_broadcast
        ):
            self._tasks.append(
                asyncio.create_task(
                    self._world_body_state_listener_loop(),
                    name="substrate-world-body-state",
                )
            )
        self._tasks += [
            asyncio.create_task(
                self._endogenous_curiosity_loop(), name="substrate-endogenous-curiosity"
            ),
            asyncio.create_task(self._brain_frame_loop(), name="substrate-brain-frame"),
        ]
        # Drive-state listener: feeds the embodiment C producer
        # (embodiment_c_tick_enabled, default off). Chat stance / Mind measurement
        # SoR is Postgres drive_audits, not this listener. The optional legacy
        # substrate-graph materialization that used to also gate this task (plus
        # its own drive-audit listener) was removed 2026-07-30: DriveStateV1/
        # DriveAuditV1 are write-never now that DriveEngine (the only producer)
        # is deleted, so that path could never fire again regardless of flag.
        if self._bus is not None and s.embodiment_c_tick_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._drive_state_listener_loop(), name="substrate-embodiment-drive-listener"
                )
            )
        # Orion embodiment perception ingest: fold town perception into the
        # substrate graph. Gated + fail-open; perception cadence is slower than
        # the drive tick and contributions are bounded, so this does not form a
        # runaway feedback loop with the C producer (see embodiment CD spec).
        if self._bus is not None and s.embodiment_perception_substrate_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._perception_ingest_loop(),
                    name="substrate-embodiment-perception-ingest",
                )
            )
        # Cabinet ambient spike cognition consumer: grammar trace + node
        # biometrics bump when biometrics emits cabinet.ambient.spike.v1.
        if self._bus is not None and s.enable_cabinet_ambient_spike_consumer:
            self._tasks.append(
                asyncio.create_task(
                    self._cabinet_ambient_spike_listener_loop(),
                    name="substrate-cabinet-ambient-spike-listener",
                )
            )
        # Perceptual prediction error (P2): own listener, own flag. capability:vision's
        # availability no longer comes from an artifact listener here at all -- the
        # frame router reports on the eye itself (vision_organ lane, below).
        if self._bus is not None and s.enable_perception_prediction_error_tick:
            self._tasks.append(
                asyncio.create_task(
                    self._perception_prediction_error_listener_loop(),
                    name="substrate-perception-prediction-error-listener",
                )
            )
        # Codebase delta listener (docs/superpowers/specs/2026-07-30-codebase-
        # mass-signal-design.md): delta log + baseline only since 2026-11-13,
        # when node:substrate.codebase was retired.
        if self._bus is not None and s.enable_codebase_delta_listener:
            self._tasks.append(
                asyncio.create_task(
                    self._codebase_delta_listener_loop(),
                    name="substrate-codebase-delta-listener",
                )
            )
        # RPC delivery bridge: listener + tick share one flag. Without the bus
        # there is nothing to fold, so the tick is not started either.
        if self._bus is not None and s.enable_rpc_delivery_bridge:
            self._tasks.append(
                asyncio.create_task(
                    self._rpc_health_listener_loop(), name="substrate-rpc-health-listener"
                )
            )
            self._tasks.append(
                asyncio.create_task(
                    self._rpc_delivery_tick_loop(), name="substrate-rpc-delivery-tick"
                )
            )
        # Street events -> node:substrate.street (spec 2026-10-20 street
        # continuity, section 6). Listener + tick share one flag; without the
        # bus there are no events, so the tick does not run either (the node
        # then ages out and attention reads it absent, never calm).
        if self._bus is not None and s.street_attention_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._street_events_listener_loop(), name="substrate-street-events-listener"
                )
            )
            self._tasks.append(
                asyncio.create_task(
                    self._street_attention_tick_loop(), name="substrate-street-attention-tick"
                )
            )
        if self._bus is not None and s.room_attention_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._room_events_listener_loop(), name="substrate-room-events-listener"
                )
            )
            self._tasks.append(
                asyncio.create_task(
                    self._room_attention_tick_loop(), name="substrate-room-attention-tick"
                )
            )
        if s.enable_cabinet_heat_attention:
            self._tasks.append(
                asyncio.create_task(
                    self._cabinet_heat_tick_loop(), name="substrate-cabinet-heat-tick"
                )
            )
        # Forecast surprise -> node:prediction.room / node:prediction.body
        # (orion/substrate/prediction_surprise.py). Event-driven only: no events,
        # no writes, and the nodes age to stale (absent, never calm).
        if self._bus is not None and s.prediction_surprise_nodes_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._prediction_surprise_listener_loop(),
                    name="substrate-prediction-surprise-listener",
                )
            )
        # Chat-turn surprise -> node:prediction.chat_turn
        # (orion/substrate/prediction_turn_surprise.py). Event-driven only: no
        # chat turn, no writes, and the node ages to stale (absent, never calm).
        if self._bus is not None and s.prediction_turn_surprise_node_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._prediction_turn_surprise_listener_loop(),
                    name="substrate-prediction-turn-surprise-listener",
                )
            )
        # Family A joint surprise -> node:prediction.body_joint / .room_joint
        # (orion/substrate/prediction_joint_surprise.py; successor of
        # node:substrate.biometrics). Event-driven only: no events, no writes.
        if self._bus is not None and s.prediction_joint_surprise_nodes_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._prediction_joint_surprise_listener_loop(),
                    name="substrate-prediction-joint-surprise-listener",
                )
            )
        # Street rhythm surprise -> node:prediction.street_rhythm
        # (orion/substrate/prediction_street_rhythm.py; PE retire rev 4 item 5). Event-driven only:
        # no scored outcome, no writes, and the node ages to absent (never calm).
        # SHADOW (orion/schemas/attention_candidate.py STREET_RHYTHM_SHADOW): written, fenced.
        if self._bus is not None and s.prediction_street_rhythm_node_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._prediction_street_rhythm_listener_loop(),
                    name="substrate-prediction-street-rhythm-listener",
                )
            )
        if s.enable_strain_attention:
            self._tasks.append(
                asyncio.create_task(
                    self._strain_attention_tick_loop(), name="substrate-strain-news-tick"
                )
            )
        if s.feeling_attention_enabled:
            self._tasks.append(
                asyncio.create_task(
                    self._feeling_attention_tick_loop(), name="substrate-feeling-news-tick"
                )
            )
        # World-model publish tick: the first real producer for
        # orion:exec:request:WorldModelService. Requires the bus (it is a
        # pure publisher, no listener half) -- default-off, see settings.py's
        # enable_world_model_publish_tick docstring.
        if self._bus is not None and s.enable_world_model_publish_tick:
            self._tasks.append(
                asyncio.create_task(
                    self._world_model_publish_tick_loop(),
                    name="substrate-world-model-publish-tick",
                )
            )

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._bus is not None:
            await self._bus.close()

    async def _prune_loop(self) -> None:
        interval = float(self._settings.receipt_prune_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._prune_tick)
            except Exception:
                logger.exception("substrate_receipt_prune_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _prune_tick(self) -> None:
        from app.receipt_pruner import (
            log_receipt_pressure,
            maybe_run_emergency_prune,
            refresh_pressure_cache,
            run_safe_prune,
        )

        refresh_pressure_cache(self._store._engine, self._settings)
        run_safe_prune(
            self._store._engine,
            batch_size=int(self._settings.receipt_prune_batch_size),
        )
        maybe_run_emergency_prune(self._store._engine, self._settings)
        log_receipt_pressure(self._store._engine, self._settings)

    def _graph_loop_runners(self) -> tuple[TickRunner, TickRunner]:
        """(contest, dynamics). One each per process: ``keep_running`` restarts the
        loop function, and a new runner there would forget the stuck threads."""
        s = self._settings
        if self._contest_runner is None:
            self._contest_runner = TickRunner(
                "substrate_attention_broadcast",
                s.attention_broadcast_tick_timeout_sec,
                interval_sec=s.attention_broadcast_interval_sec,
            )
        if self._dynamics_runner is None:
            self._dynamics_runner = TickRunner(
                "substrate_dynamics",
                s.dynamics_tick_timeout_sec,
                interval_sec=s.dynamics_tick_interval_sec,
            )
        return self._contest_runner, self._dynamics_runner

    def graph_loop_status(self) -> dict[str, dict[str, object]]:
        """Is each switched-on graph loop still producing output? For /health and the monitor."""
        contest, dynamics = self._graph_loop_runners()
        out: dict[str, dict[str, object]] = {}
        if self._settings.enable_attention_broadcast:
            out["attention_contest"] = contest.status()
        if self._settings.enable_dynamics_tick:
            out["dynamics"] = dynamics.status()
        # Both loops can run on time and still produce nothing: a failed graph read
        # is not progress. Say so, or the card sends the reader to look for hung ticks.
        receipt = getattr(self._substrate_graph_store, "last_scan_receipt", None)
        if receipt is not None and not receipt.complete:
            for loop in out.values():
                loop["graph_read_error"] = str(getattr(receipt, "reason", None) or "no reason given")[:300]
                loop["graph_last_good_read_at"] = getattr(receipt, "last_successful_refresh_at", None)
        return out

    async def _health_loop(self) -> None:
        # Its own thread: hung calls can fill the shared pool, and then the alert
        # about them would never run.
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="substrate-health")
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                await loop.run_in_executor(pool, self._health_monitor.run_tick)
            except Exception:
                logger.exception("substrate_runtime_health_check_failed")
            try:
                await asyncio.wait_for(
                    self._stop.wait(),
                    timeout=float(self._settings.health_check_interval_sec),
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _biometrics_poll_loop(self) -> None:
        spec = REDUCER_SPECS[0]
        interval = float(self._settings.grammar_poll_interval_sec)
        while not self._stop.is_set():
            enabled = spec.enabled(self._settings)
            record_tick(spec.reducer_key, cursor_name=spec.cursor_name, enabled=enabled)
            try:
                last_event_id, to_publish = await asyncio.to_thread(self._tick)
                if self._bus and to_publish:
                    await publish_accepted_events(
                        self._bus,
                        to_publish,
                        channel=self._settings.accepted_pressure_grammar_channel,
                    )
                if last_event_id:
                    await asyncio.to_thread(
                        self._advance_cursor,
                        spec,
                        last_event_id,
                        self._store.advance_cursor,
                    )
            except Exception:
                logger.exception("biometrics_substrate_tick_failed")
                record_error(
                    spec.reducer_key,
                    cursor_name=spec.cursor_name,
                    enabled=enabled,
                    event_id=None,
                    reason="biometrics_substrate_tick_failed",
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _execution_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPECS[1], self._execution_tick)

    async def _transport_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPECS[2], self._transport_tick)

    async def _chat_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPECS[3], self._chat_tick)

    async def _route_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPECS[4], self._route_tick)

    async def _llm_inference_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPECS[5], self._llm_inference_tick)

    async def _storage_write_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPEC_BY_KEY["storage_write"], self._storage_write_tick)

    async def _vision_organ_poll_loop(self) -> None:
        await self._grammar_reducer_poll_loop(REDUCER_SPEC_BY_KEY["vision_organ"], self._vision_organ_tick)

    async def _grammar_reducer_poll_loop(
        self,
        spec: ReducerSpec,
        tick_fn: Callable[[], str | None],
    ) -> None:
        interval = float(self._settings.grammar_poll_interval_sec)
        while not self._stop.is_set():
            enabled = spec.enabled(self._settings)
            if not enabled:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break
                continue

            record_tick(spec.reducer_key, cursor_name=spec.cursor_name, enabled=True)
            try:
                last_event_id = await asyncio.to_thread(tick_fn)
                if last_event_id:
                    if spec.cursor_name == EXECUTION_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_execution_cursor
                    elif spec.cursor_name == CHAT_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_chat_cursor
                    elif spec.cursor_name == ROUTE_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_route_cursor
                    elif spec.cursor_name == LLM_INFERENCE_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_llm_inference_cursor
                    elif spec.cursor_name == STORAGE_WRITE_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_storage_write_cursor
                    elif spec.cursor_name == VISION_ORGAN_GRAMMAR_CURSOR_NAME:
                        advance_fn = self._store.advance_vision_organ_cursor
                    else:
                        advance_fn = self._store.advance_transport_cursor
                    await asyncio.to_thread(
                        self._advance_cursor,
                        spec,
                        last_event_id,
                        advance_fn,
                    )
            except Exception:
                logger.exception("%s_substrate_tick_failed", spec.reducer_key)
                record_error(
                    spec.reducer_key,
                    cursor_name=spec.cursor_name,
                    enabled=True,
                    event_id=None,
                    reason=f"{spec.reducer_key}_substrate_tick_failed",
                )
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _advance_cursor(
        self,
        spec: ReducerSpec,
        event_id: str,
        advance_fn: Callable[..., None],
    ) -> None:
        created_at = self._store.grammar_event_created_at(event_id)
        if not created_at:
            reason = "grammar_event_created_at_missing"
            logger.error(
                "substrate_cursor_commit_failed reducer=%s cursor=%s event_id=%s reason=%s",
                spec.reducer_key,
                spec.cursor_name,
                event_id,
                reason,
            )
            record_error(
                spec.reducer_key,
                cursor_name=spec.cursor_name,
                enabled=spec.enabled(self._settings),
                event_id=event_id,
                reason=reason,
            )
            return
        try:
            advance_fn(event_id=event_id, created_at=created_at)
            record_cursor_advance(
                spec.reducer_key,
                cursor_name=spec.cursor_name,
                enabled=spec.enabled(self._settings),
            )
        except Exception as exc:
            reason = f"cursor_advance_failed:{exc}"
            logger.exception(
                "substrate_cursor_commit_failed reducer=%s cursor=%s event_id=%s reason=%s",
                spec.reducer_key,
                spec.cursor_name,
                event_id,
                reason,
            )
            record_error(
                spec.reducer_key,
                cursor_name=spec.cursor_name,
                enabled=spec.enabled(self._settings),
                event_id=event_id,
                reason=reason,
            )
            raise

    def _process_events_with_poison_isolation(
        self,
        *,
        spec: ReducerSpec,
        events: list[GrammarEventV1],
        process_batch: Callable[[list[GrammarEventV1]], None],
        quarantined_out: list[str] | None = None,
    ) -> str | None:
        """`quarantined_out` (review finding, 2026-07-31): optional side-channel
        list a caller can pass to learn which event_ids this call quarantined
        as poison. Additive-only -- every existing caller that doesn't pass it
        behaves exactly as before. Needed because a quarantined event's id can
        become this function's own `last_id`/cursor-advance return value (the
        cursor still needs to move past a poison event) while simultaneously
        being recorded as `rejected_event_ids=[event.event_id]` in its own
        quarantine receipt -- callers that build evidence trails from `events`
        need a way to exclude it without re-deriving quarantine state
        themselves.
        """
        if not events:
            return None

        try:
            process_batch(events)
            record_success(
                spec.reducer_key,
                cursor_name=spec.cursor_name,
                enabled=spec.enabled(self._settings),
                batch_events=len(events),
            )
            return events[-1].event_id
        except Exception as batch_exc:
            if len(events) == 1:
                event = events[0]
                if self._should_quarantine_poison(spec, event.event_id):
                    result = self._quarantine_poison_event(
                        spec=spec,
                        event=event,
                        reason=str(batch_exc),
                    )
                    if quarantined_out is not None:
                        quarantined_out.append(event.event_id)
                    return result
                record_error(
                    spec.reducer_key,
                    cursor_name=spec.cursor_name,
                    enabled=spec.enabled(self._settings),
                    event_id=event.event_id,
                    reason=str(batch_exc),
                )
                raise

            logger.warning(
                "substrate_batch_failed_isolating_poison reducer=%s cursor=%s "
                "batch_size=%d reason=%s",
                spec.reducer_key,
                spec.cursor_name,
                len(events),
                batch_exc,
            )
            last_good: str | None = None
            for event in events:
                try:
                    process_batch([event])
                    last_good = event.event_id
                except Exception as exc:
                    if self._should_quarantine_poison(spec, event.event_id):
                        last_good = self._quarantine_poison_event(
                            spec=spec,
                            event=event,
                            reason=str(exc),
                        )
                        if quarantined_out is not None:
                            quarantined_out.append(event.event_id)
                    else:
                        record_error(
                            spec.reducer_key,
                            cursor_name=spec.cursor_name,
                            enabled=spec.enabled(self._settings),
                            event_id=event.event_id,
                            reason=str(exc),
                        )
                        raise
            if last_good:
                record_success(
                    spec.reducer_key,
                    cursor_name=spec.cursor_name,
                    enabled=spec.enabled(self._settings),
                    batch_events=1,
                )
            return last_good

    def _should_quarantine_poison(self, spec: ReducerSpec, event_id: str) -> bool:
        snap = health_snapshots().get(spec.reducer_key)
        if snap is None:
            return False
        if snap.blocked_event_id != event_id:
            return False
        return snap.blocked_failures >= int(self._settings.reducer_poison_max_retries)

    def _quarantine_poison_event(
        self,
        *,
        spec: ReducerSpec,
        event: GrammarEventV1,
        reason: str,
    ) -> str:
        logger.error(
            "substrate_poison_event_quarantined reducer=%s cursor=%s stream=%s "
            "event_id=%s trace_id=%s reason=%s",
            spec.reducer_key,
            spec.cursor_name,
            spec.source_service,
            event.event_id,
            event.trace_id,
            reason,
        )
        record_error(
            spec.reducer_key,
            cursor_name=spec.cursor_name,
            enabled=spec.enabled(self._settings),
            event_id=event.event_id,
            reason=reason,
        )
        record_quarantine(
            spec.reducer_key,
            cursor_name=spec.cursor_name,
            enabled=spec.enabled(self._settings),
            event_id=event.event_id,
        )
        self._store.save_quarantine(
            reducer_key=spec.reducer_key,
            cursor_name=spec.cursor_name,
            event_id=event.event_id,
            trace_id=event.trace_id,
            reason=reason,
        )
        self._store.save_receipt(
            ReductionReceiptV1(
                receipt_id=f"quarantine:{spec.reducer_key}:{event.event_id}",
                rejected_event_ids=[event.event_id],
                warnings=[f"quarantined:{reason}"],
                created_at=datetime.now(timezone.utc),
            )
        )
        return event.event_id

    def _live_catalog(self) -> NodeCatalog:
        """The node catalog with resting hosts (orion/rest_mode) expected offline, so a planned power-down is
        suppressed instead of raising an availability concern. Blocking read: call it from the tick's thread."""
        return self._catalog if self._rest is None else self._catalog.with_resting(self._rest.refresh_sync())

    def _absence_sweep(self, now: datetime) -> list[GrammarEventV1]:
        """Evaluate nodes that are sending nothing.

        The event-driven path below can only ever assess a node that is currently
        reporting: `invoke_biometrics_pressure()` resolves its subject from the
        incoming event. A node that goes fully dark produces no trigger and is
        therefore never assessed at all -- confirmed live 2026-08-29, when circe
        (`expected_online: true`, 5 declared capabilities) was gone 00:01:16Z ->
        00:47:04Z and its `last_accepted_at["availability"]` never moved off
        2026-08-19.

        Runs BEFORE `_tick`'s `if not events` early return, deliberately. If every
        node goes silent at once there are no biometrics events to fetch, the tick
        would return early, and the sweep would be skipped in exactly the total
        outage it exists to catch.

        Feeds synthetic triggers through the same pipeline as real events with
        `enable_node_reducer=False`: the organ, the pressure reducer, the receipts
        and the publish path are all shared, and only the node-biometrics projection
        is left untouched, since a synthetic trigger is not a report and must never
        refresh `last_seen_at`.
        """
        if not self._settings.enable_biometrics_pressure_organ:
            return []

        node_bio = self._store.load_node_biometrics(NODE_BIOMETRICS_PROJECTION_ID)
        if node_bio is None:
            return []

        pressure_now = (
            self._store.load_active_pressure(ACTIVE_NODE_PRESSURE_PROJECTION_ID)
            or _empty_pressure(now)
        )
        catalog = self._live_catalog()
        absent = sweep_absent_nodes(
            node_bio=node_bio,
            catalog=catalog,
            stale_after_sec=self._settings.biometrics_node_stale_after_sec,
            now=now,
        )
        # Retired nodes carrying state nothing else can clear. Self-terminating: a
        # node only qualifies while it still has something to clear, so this stops
        # on its own once the suppression lands.
        suppressible = sweep_suppressible_nodes(
            node_bio=node_bio,
            active_pressure=pressure_now,
            catalog=catalog,
            stale_after_sec=self._settings.biometrics_node_stale_after_sec,
            now=now,
        )
        if suppressible:
            logger.info(
                "biometrics_suppression_sweep nodes=%s (clearing stale state on "
                "expected_online=false nodes)",
                ",".join(suppressible),
            )
        targets = absent + suppressible
        if not targets:
            return []

        logger.warning(
            "biometrics_absence_sweep nodes=%s stale_after_sec=%s",
            ",".join(absent),
            self._settings.biometrics_node_stale_after_sec,
        )

        published: list[GrammarEventV1] = []
        try:
            process_biometrics_grammar_events(
                events=[build_absence_trigger_event(n, now=now) for n in targets],
                catalog=catalog,
                load_node_bio=lambda: node_bio,
                save_node_bio=lambda _p: None,
                load_pressure=lambda: (
                    self._store.load_active_pressure(ACTIVE_NODE_PRESSURE_PROJECTION_ID)
                    or _empty_pressure(now)
                ),
                save_pressure=self._store.save_active_pressure,
                save_receipt=self._store.save_receipt,
                save_emission=self._store.save_emission,
                publish_accepted=published.extend,
                enable_node_reducer=False,
                enable_organ=True,
                enable_pressure_reducer=self._settings.enable_node_pressure_reducer,
                stale_after_sec=self._settings.biometrics_node_stale_after_sec,
                min_confidence=self._settings.biometrics_pressure_min_confidence,
                now=now,
                offline_frozen_hint_guard=self._settings.biometrics_offline_frozen_hint_guard,
            )
        except Exception:
            # Never let the absence path take down the ordinary tick: a node being
            # gone must not also stop the nodes that are still reporting.
            logger.warning("biometrics_absence_sweep failed", exc_info=True)
            return []
        return published

    def _tick(self) -> tuple[str | None, list[GrammarEventV1]]:
        spec = REDUCER_SPECS[0]
        events = self._store.fetch_biometrics_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        now = datetime.now(timezone.utc)
        absence_published = self._absence_sweep(now)
        catalog = self._live_catalog()

        if not events:
            return None, absence_published
        published: list[GrammarEventV1] = list(absence_published)

        def load_node_bio() -> NodeBiometricsProjectionV1:
            loaded = self._store.load_node_biometrics(NODE_BIOMETRICS_PROJECTION_ID)
            return loaded or _empty_node_bio(now)

        def load_pressure() -> ActiveNodePressureProjectionV1:
            loaded = self._store.load_active_pressure(ACTIVE_NODE_PRESSURE_PROJECTION_ID)
            return loaded or _empty_pressure(now)

        def publish_hook(accepted: list[GrammarEventV1]) -> None:
            published.extend(accepted)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_biometrics_grammar_events(
                events=batch,
                catalog=catalog,
                load_node_bio=load_node_bio,
                save_node_bio=self._store.save_node_biometrics,
                load_pressure=load_pressure,
                save_pressure=self._store.save_active_pressure,
                save_receipt=self._store.save_receipt,
                save_emission=self._store.save_emission,
                publish_accepted=publish_hook,
                enable_node_reducer=self._settings.enable_biometrics_node_reducer,
                enable_organ=self._settings.enable_biometrics_pressure_organ,
                enable_pressure_reducer=self._settings.enable_node_pressure_reducer,
                stale_after_sec=self._settings.biometrics_node_stale_after_sec,
                min_confidence=self._settings.biometrics_pressure_min_confidence,
                now=now,
                offline_frozen_hint_guard=self._settings.biometrics_offline_frozen_hint_guard,
            )

        quarantined: list[str] = []
        last_id = self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
            quarantined_out=quarantined,
        )

        # No prediction error here since 2026-11-18 (#3575, PE suite rebuild retire step 6):
        # node:substrate.biometrics (mean change of the machines' pressure hints / 0.30) was not a
        # forecast. Its successors are node:prediction.body_joint / .room_joint (family A joint
        # surprise from orion-prediction, _process_prediction_joint_surprise). This tick still
        # reduces biometrics grammar into the node projection, pressure organ and active pressure.
        return last_id, published

    def _get_substrate_graph_store(self, *, log_label: str):
        """Return the cached shared substrate graph store, building it on first use.

        Shared by ``_write_prediction_error_node`` and ``_dynamics_tick`` — both
        need the same durable store and cache it on ``self._substrate_graph_store``
        so repeated ticks don't rebuild it. Fail-open: returns None on init error
        (caller decides whether that means "skip this tick").

        Built once, under a lock. Never built on the event-loop thread: building
        hydrates the whole graph, so a loop-thread caller that arrives first gets
        None (it skips, as on an init error) and the build starts in a background
        thread instead.
        """
        store = self._substrate_graph_store
        if store is not None:
            return store
        if _on_event_loop_thread():
            self._start_substrate_graph_store_warm()
            logger.info("substrate_store_warming caller=%s", log_label)
            return None
        with self._substrate_graph_store_lock:
            if self._substrate_graph_store is None:
                try:
                    from orion.substrate.graphdb_store import build_substrate_store_from_env

                    # Without a read limit, a FalkorDB that stops answering holds
                    # snapshot()'s lock forever and every tick that needs the graph
                    # stops with no log line (issue #5004).
                    self._substrate_graph_store = build_substrate_store_from_env(
                        falkor_socket_timeout_s=float(self._settings.falkor_socket_timeout_sec),
                        falkor_socket_connect_timeout_s=float(
                            self._settings.falkor_connect_timeout_sec
                        ),
                    )
                    _warn_if_graph_age_unknown(self._substrate_graph_store)
                except Exception:
                    logger.exception(log_label)
                    return None
            return self._substrate_graph_store

    def _start_substrate_graph_store_warm(self) -> None:
        """Build the shared store in a daemon thread, once; never blocks the caller."""
        with self._substrate_graph_store_warm_lock:
            if self._substrate_graph_store is not None or self._substrate_graph_store_warming:
                return
            self._substrate_graph_store_warming = True

        def _warm() -> None:
            try:
                self._get_substrate_graph_store(log_label="substrate_store_warm_failed")
            finally:
                with self._substrate_graph_store_warm_lock:
                    self._substrate_graph_store_warming = False

        threading.Thread(target=_warm, name="substrate-store-warm", daemon=True).start()

    async def _rpc_health_listener_loop(self) -> None:
        """Subscribe to orion:rpc_health:snapshot and fold each snapshot into
        the RPC delivery window. Same subscribe shape as the vision listener."""
        await run_subscription(
            self._bus,
            self._settings.rpc_health_snapshot_channel,
            self._handle_rpc_health_message,
            stop_event=self._stop,
            name="substrate_rpc_health_listener",
        )

    def _handle_rpc_health_message(self, raw_msg: dict[str, Any]) -> bool:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_rpc_health_decode_failed: %s", decoded.error)
            return False
        payload = decoded.envelope.payload
        if not isinstance(payload, dict):
            return False
        return self._rpc_delivery_window.fold(payload)

    def _rpc_delivery_tick(self) -> None:
        """Write node:substrate.rpc_delivery's rpc_timeout_pressure.

        Clock-driven, so a hop that stops answering keeps being re-read every
        tick instead of freezing at its last value. Writes nothing when no
        counted bus RPC call happened inside the window: "nothing was called"
        is not "everything answered". Fail-open: never raises out of a tick.
        """
        if not self._settings.enable_rpc_delivery_bridge:
            return
        from orion.substrate.rpc_delivery import rpc_delivery_receipt

        try:
            now = datetime.now(timezone.utc)
            reading = self._rpc_delivery_window.reading(now.timestamp())
            if reading is None:
                logger.info("substrate_rpc_delivery_tick_unmeasured no_counted_calls_in_window")
                return
            self._store.save_receipt(rpc_delivery_receipt(reading, now=now))
            logger.info(
                "substrate_rpc_delivery_tick_completed pressure=%.4f worst_hop=%s "
                "worst=%d/%d hops=%d calls=%d timeouts=%d producers=%d",
                reading.pressure,
                reading.worst_hop,
                reading.worst_timeouts,
                reading.worst_calls,
                reading.measured_hops,
                reading.total_calls,
                reading.total_timeouts,
                reading.producers,
            )
        except Exception:
            logger.exception("substrate_rpc_delivery_tick_failed")

    def _cabinet_heat_tick(self) -> None:
        """Write node:substrate.cabinet's alarm value (signal_value): the cabinet warming error.

        Clock-driven and written EVERY tick (a calm 0.0 included), same rule as biometrics: a node
        written only when non-zero would hold its last high-water mark forever. A missing or stale
        reading writes nothing and says so -- "no reading" is not "calm". Fail-open.
        """
        from orion.autonomy.cabinet_heat import CABINET_NODE_ID, read_cabinet_heat

        try:
            now = datetime.now(timezone.utc)
            # Two hours of history so the thermal gate's hysteresis state is real, not reset by the
            # window edge (re-arm at 28.0 C needs to know the cabinet was elevated before).
            points = self._store.load_cabinet_points(since=now - timedelta(hours=2), until=now)
            reading = read_cabinet_heat(
                points, now, rise_threshold_c=float(self._settings.cabinet_heat_rise_threshold_c)
            )
            if reading.thermal_state == "unknown":
                logger.info("substrate_cabinet_heat_tick_unmeasured rows=%d", len(points))
                return
            self._write_signal_node(
                node_id=CABINET_NODE_ID,
                value=reading.warming_error,
                now=now,
                reducer_key="cabinet_heat",
            )
            logger.info(
                "substrate_cabinet_heat_tick_completed temp_c=%.2f state=%s rise_c=%s "
                "threshold_c=%.2f warming_error=%.3f cabinet_heat_pressure=%s",
                reading.temp_c, reading.thermal_state, reading.rise_c,
                reading.rise_threshold_c, reading.warming_error, reading.pressure,
            )
        except Exception:
            logger.exception("substrate_cabinet_heat_tick_failed")

    async def _cabinet_heat_tick_loop(self) -> None:
        interval = float(self._settings.cabinet_heat_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._cabinet_heat_tick)
            except Exception:
                logger.exception("substrate_cabinet_heat_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    # ------------------------------------------------------------------
    # Forecast surprise -> node:prediction.room / node:prediction.body
    # (orion/substrate/prediction_surprise.py; spec 2026-11-08 PE suite rebuild, item 3)
    # ------------------------------------------------------------------

    _PREDICTION_SURPRISE_LISTENER_NAME = "substrate_prediction_surprise_listener"

    def _prediction_surprise_state(self):
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_prediction_surprise", None)
        if state is None:
            from orion.substrate.prediction_surprise import PredictionSurpriseState

            state = PredictionSurpriseState()
            self._prediction_surprise = state
        return state

    def prediction_surprise_status(self) -> dict[str, Any]:
        """Counters and current window per node, for /health (``prediction_surprise``)."""
        from orion.substrate.prediction_surprise import PREDICTION_SURPRISE_NODE_IDS

        state = self._prediction_surprise_state()
        now = datetime.now(timezone.utc)
        nodes: dict[str, Any] = {}
        for node_id in sorted(PREDICTION_SURPRISE_NODE_IDS):
            r = state.reading(node_id, now=now)
            nodes[node_id] = None if r is None else {
                "mean_excess": round(r.mean_excess, 4), "value": round(r.value, 4), "n": r.n,
                "newest_target_ts": r.newest_target_ts.isoformat(),
            }
        return {
            "enabled": bool(self._settings.prediction_surprise_nodes_enabled),
            "counts": state.counts_snapshot(),
            "nodes": nodes,
        }

    async def _prediction_surprise_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.prediction_surprise_channel,
            self._handle_prediction_surprise_message,
            stop_event=self._stop,
            name=self._PREDICTION_SURPRISE_LISTENER_NAME,
        )

    async def _handle_prediction_surprise_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._prediction_surprise_state().bump("invalid_total")
            logger.warning("substrate_prediction_surprise_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_prediction_surprise, decoded.envelope.payload or {})

    def _process_prediction_surprise(self, payload: Any, *, now: datetime | None = None) -> None:
        """Fold one PredictionSurpriseV1 into its node's window and write the node. Fail-open.

        One ``substrate_prediction_surprise`` log line per event (series, horizon, excess,
        verdict). Writes only on an accepted event, so a quiet or dead producer leaves the node to
        age (stale = absent to every reader). FalkorDB node only, no field receipt: the node is
        not a FieldStateV1 node vector, so the field digester's decay/expiry never touches it."""
        from orion.schemas.prediction import PredictionSurpriseV1
        from orion.substrate.prediction_surprise import REDUCER_KEY

        state = self._prediction_surprise_state()
        try:
            event = PredictionSurpriseV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_prediction_surprise_invalid err=%s", exc)
            return
        try:
            now = now or datetime.now(timezone.utc)
            node_id, verdict = state.add(event, now=now)
            state.bump(verdict)
            reading = state.reading(node_id, now=now) if verdict == "accepted" and node_id else None
            logger.info(
                "substrate_prediction_surprise series=%s h=%d target=%s excess=%+.3f verdict=%s "
                "node=%s mean_excess=%s n=%s forecast_id=%s",
                event.series_id, event.horizon_min, event.target_ts.isoformat(), event.excess, verdict,
                node_id or "none",
                "none" if reading is None else f"{reading.mean_excess:+.4f}",
                "none" if reading is None else reading.n,
                event.forecast_id,
            )
            if reading is None:
                return
            written = self._write_prediction_error_node(
                node_id=reading.node_id,
                error=reading.value,
                now=now,
                reducer_key=REDUCER_KEY,
                evidence_event_ids=[f"prediction_forecast:{fid}" for fid in reading.forecast_ids],
            )
            # Only a real upsert counts (the shared writer is a no-op with
            # SUBSTRATE_WRITE_PREDICTION_ERROR_NODES off or no graph store).
            state.bump("node_writes_total" if written else "node_write_skipped_total")
        except Exception:
            state.bump("failed_total")
            logger.exception("substrate_prediction_surprise_failed")

    # ------------------------------------------------------------------
    # Chat-turn surprise -> node:prediction.chat_turn
    # (orion/substrate/prediction_turn_surprise.py; successor of node:substrate.chat)
    # ------------------------------------------------------------------

    _PREDICTION_TURN_SURPRISE_LISTENER_NAME = "substrate_prediction_turn_surprise_listener"

    def _prediction_turn_surprise_state(self):
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_prediction_turn_surprise", None)
        if state is None:
            from orion.substrate.prediction_turn_surprise import TurnSurpriseState

            state = TurnSurpriseState()
            self._prediction_turn_surprise = state
        return state

    def prediction_turn_surprise_status(self) -> dict[str, Any]:
        """Counters and current window, for /health (``prediction_turn_surprise``)."""
        from orion.substrate.prediction_turn_surprise import PREDICTION_TURN_SURPRISE_NODE_IDS

        state = self._prediction_turn_surprise_state()
        now = datetime.now(timezone.utc)
        nodes: dict[str, Any] = {}
        for node_id in sorted(PREDICTION_TURN_SURPRISE_NODE_IDS):
            r = state.reading(node_id, now=now)
            nodes[node_id] = None if r is None else {
                "z": round(r.z, 4), "value": round(r.value, 4), "n": r.n,
                "newest_settled_at": r.newest_settled_at.isoformat(),
            }
        return {
            "enabled": bool(self._settings.prediction_turn_surprise_node_enabled),
            "counts": state.counts_snapshot(),
            "nodes": nodes,
        }

    async def _prediction_turn_surprise_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.prediction_turn_surprise_channel,
            self._handle_prediction_turn_surprise_message,
            stop_event=self._stop,
            name=self._PREDICTION_TURN_SURPRISE_LISTENER_NAME,
        )

    async def _handle_prediction_turn_surprise_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._prediction_turn_surprise_state().bump("invalid_total")
            logger.warning("substrate_prediction_turn_surprise_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_prediction_turn_surprise, decoded.envelope.payload or {})

    def _process_prediction_turn_surprise(self, payload: Any, *, now: datetime | None = None) -> None:
        """Fold one PredictionTurnSurpriseV1 into the chat-turn window and write the node. Fail-open.

        One ``substrate_prediction_turn_surprise`` log line per event. Writes only on an accepted
        event, so no chat (or a dead producer) leaves the node to age to stale = absent to every
        reader. FalkorDB node only, no field receipt: the field digester's decay never touches it."""
        from orion.schemas.prediction import PredictionTurnSurpriseV1
        from orion.substrate.prediction_turn_surprise import REDUCER_KEY

        state = self._prediction_turn_surprise_state()
        try:
            event = PredictionTurnSurpriseV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_prediction_turn_surprise_invalid err=%s", exc)
            return
        try:
            now = now or datetime.now(timezone.utc)
            node_id, verdict = state.add(event, now=now)
            state.bump(verdict)
            reading = state.reading(node_id, now=now) if verdict == "accepted" and node_id else None
            logger.info(
                "substrate_prediction_turn_surprise correlation_id=%s z=%+.3f bets=%d verdict=%s "
                "node=%s window_z=%s n=%s",
                event.correlation_id, event.z, len(event.bets), verdict, node_id or "none",
                "none" if reading is None else f"{reading.z:+.3f}",
                "none" if reading is None else reading.n,
            )
            if reading is None:
                return
            written = self._write_prediction_error_node(
                node_id=reading.node_id,
                error=reading.value,
                now=now,
                reducer_key=REDUCER_KEY,
                evidence_event_ids=[f"prediction_turn_self_bet:{cid}" for cid in reading.correlation_ids],
            )
            state.bump("node_writes_total" if written else "node_write_skipped_total")
        except Exception:
            state.bump("failed_total")
            logger.exception("substrate_prediction_turn_surprise_failed")

    # ------------------------------------------------------------------
    # Family A joint surprise -> node:prediction.body_joint / .room_joint
    # (orion/substrate/prediction_joint_surprise.py; successor of node:substrate.biometrics, #3575)
    # ------------------------------------------------------------------

    _PREDICTION_JOINT_SURPRISE_LISTENER_NAME = "substrate_prediction_joint_surprise_listener"

    def _prediction_joint_surprise_state(self):
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_prediction_joint_surprise", None)
        if state is None:
            from orion.substrate.prediction_joint_surprise import JointSurpriseState

            state = JointSurpriseState()
            self._prediction_joint_surprise = state
        return state

    def prediction_joint_surprise_status(self) -> dict[str, Any]:
        """Counters and current window per node, for /health (``prediction_joint_surprise``)."""
        from orion.substrate.prediction_joint_surprise import PREDICTION_JOINT_SURPRISE_NODE_IDS

        state = self._prediction_joint_surprise_state()
        now = datetime.now(timezone.utc)
        nodes: dict[str, Any] = {}
        for node_id in sorted(PREDICTION_JOINT_SURPRISE_NODE_IDS):
            r = state.reading(node_id, now=now)
            nodes[node_id] = None if r is None else {
                "z": round(r.z, 4), "value": round(r.value, 4), "n": r.n,
                "newest_target_ts": r.newest_target_ts.isoformat(), "top_reading": r.top_reading,
            }
        return {
            "enabled": bool(self._settings.prediction_joint_surprise_nodes_enabled),
            "counts": state.counts_snapshot(),
            "nodes": nodes,
        }

    async def _prediction_joint_surprise_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.prediction_joint_surprise_channel,
            self._handle_prediction_joint_surprise_message,
            stop_event=self._stop,
            name=self._PREDICTION_JOINT_SURPRISE_LISTENER_NAME,
        )

    async def _handle_prediction_joint_surprise_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._prediction_joint_surprise_state().bump("invalid_total")
            logger.warning("substrate_prediction_joint_surprise_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_prediction_joint_surprise, decoded.envelope.payload or {})

    def _process_prediction_joint_surprise(self, payload: Any, *, now: datetime | None = None) -> None:
        """Fold one PredictionJointSurpriseV1 into its group's window and write the node. Fail-open.

        One ``substrate_prediction_joint_surprise`` log line per event (group, horizon, excess, top reading,
        verdict). Writes only on an accepted event, so a quiet or dead producer leaves both nodes to age
        to stale = absent to every reader. FalkorDB node only, no field receipt: the field digester's
        decay never touches it."""
        from orion.schemas.prediction import PredictionJointSurpriseV1
        from orion.substrate.prediction_joint_surprise import REDUCER_KEY

        state = self._prediction_joint_surprise_state()
        try:
            event = PredictionJointSurpriseV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_prediction_joint_surprise_invalid err=%s", exc)
            return
        try:
            now = now or datetime.now(timezone.utc)
            node_id, verdict = state.add(event, now=now)
            state.bump(verdict)
            reading = state.reading(node_id, now=now) if verdict == "accepted" and node_id else None
            logger.info(
                "substrate_prediction_joint_surprise group=%s h=%d target=%s excess=%+.3f top=%s verdict=%s "
                "node=%s window_z=%s n=%s joint_id=%s",
                event.group, event.horizon_min, event.target_ts.isoformat(), event.excess,
                max(event.top_shares, key=lambda k: event.top_shares[k]) if event.top_shares else "none",
                verdict, node_id or "none",
                "none" if reading is None else f"{reading.z:+.3f}",
                "none" if reading is None else reading.n,
                event.joint_id,
            )
            if reading is None:
                return
            written = self._write_prediction_error_node(
                node_id=reading.node_id,
                error=reading.value,
                now=now,
                reducer_key=REDUCER_KEY,
                evidence_event_ids=[f"prediction_joint_surprise:{jid}" for jid in reading.joint_ids],
            )
            state.bump("node_writes_total" if written else "node_write_skipped_total")
        except Exception:
            state.bump("failed_total")
            logger.exception("substrate_prediction_joint_surprise_failed")

    # ------------------------------------------------------------------
    # Street rhythm surprise -> node:prediction.street_rhythm
    # (orion/substrate/prediction_street_rhythm.py; PE retire design rev 4, item 5)
    # ------------------------------------------------------------------

    _PREDICTION_STREET_RHYTHM_LISTENER_NAME = "substrate_prediction_street_rhythm_listener"

    def _prediction_street_rhythm_state(self):
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_prediction_street_rhythm", None)
        if state is None:
            from orion.substrate.prediction_street_rhythm import StreetRhythmState

            state = StreetRhythmState()
            self._prediction_street_rhythm = state
        return state

    def prediction_street_rhythm_status(self) -> dict[str, Any]:
        """Counters, current window and shadow state, for /health (``prediction_street_rhythm``)."""
        from orion.schemas.attention_candidate import SHADOW_NODE_IDS
        from orion.substrate.prediction_street_rhythm import STREET_RHYTHM_NODE_ID

        state = self._prediction_street_rhythm_state()
        r = state.reading(now=datetime.now(timezone.utc))
        return {
            "enabled": bool(self._settings.prediction_street_rhythm_node_enabled),
            "shadow": STREET_RHYTHM_NODE_ID in SHADOW_NODE_IDS,
            "counts": state.counts_snapshot(),
            "node": None if r is None else {
                "z": round(r.z, 4), "value": round(r.value, 4), "n": r.n,
                "mean_excess": round(r.mean_excess, 4), "newest_scored_at": r.newest_scored_at.isoformat(),
            },
        }

    async def _prediction_street_rhythm_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.prediction_street_rhythm_channel,
            self._handle_prediction_street_rhythm_message,
            stop_event=self._stop,
            name=self._PREDICTION_STREET_RHYTHM_LISTENER_NAME,
        )

    async def _handle_prediction_street_rhythm_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._prediction_street_rhythm_state().bump("invalid_total")
            logger.warning("substrate_prediction_street_rhythm_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_prediction_street_rhythm, decoded.envelope.payload or {})

    def _write_prediction_street_rhythm_node(self, *, now: datetime | None = None) -> bool:
        """Write the node from the current 30-min window. Nothing in the window = no write (the node ages
        to absent, never calm). FalkorDB node only, no field receipt."""
        from orion.substrate.prediction_street_rhythm import REDUCER_KEY

        state = self._prediction_street_rhythm_state()
        now = now or datetime.now(timezone.utc)
        reading = state.reading(now=now)
        if reading is None:
            state.bump("no_information")
            return False
        written = self._write_prediction_error_node(
            node_id=reading.node_id,
            error=reading.value,
            now=now,
            reducer_key=REDUCER_KEY,
            evidence_event_ids=[
                # A band's id already names its table (street_band_forecast:<id>, orion-prediction store.py).
                eid if ":" in eid else f"vision_percept_expectation:{eid}" for eid in reading.expectation_ids],
        )
        state.bump("node_writes_total" if written else "node_write_skipped_total")
        return bool(written)

    def _process_prediction_street_rhythm(self, payload: Any, *, now: datetime | None = None) -> None:
        """Fold one PredictionStreetRhythmSurpriseV1 into the 30-min window and write the node. Fail-open.
        One ``substrate_prediction_street_rhythm`` log line per event. Writes only on an accepted event."""
        from orion.schemas.prediction import PredictionStreetRhythmSurpriseV1

        state = self._prediction_street_rhythm_state()
        try:
            event = PredictionStreetRhythmSurpriseV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_prediction_street_rhythm_invalid err=%s", exc)
            return
        try:
            now = now or datetime.now(timezone.utc)
            node_id, verdict = state.add(event, now=now)
            state.bump(verdict)
            reading = state.reading(now=now) if verdict == "accepted" else None
            logger.info(
                "substrate_prediction_street_rhythm expectation_id=%s kind=%s p=%.3f happened=%s "
                "excess=%+.3f verdict=%s window_z=%s n=%s",
                event.expectation_id, event.subject_kind, event.p, event.happened, event.excess, verdict,
                "none" if reading is None else f"{reading.z:+.3f}",
                "none" if reading is None else reading.n,
            )
            if verdict == "accepted":
                self._write_prediction_street_rhythm_node(now=now)
        except Exception:
            state.bump("failed_total")
            logger.exception("substrate_prediction_street_rhythm_failed")

    # ------------------------------------------------------------------
    # Street events -> node:substrate.street (orion/substrate/street_attention.py)
    # ------------------------------------------------------------------

    _STREET_LISTENER_NAME = "substrate_street_events_listener"

    def _street_state(self):
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_street", None)
        if state is None:
            from orion.substrate.street_attention import StreetAttentionState

            state = StreetAttentionState()
            self._street = state
        return state

    def street_attention_status(self) -> dict[str, Any]:
        """Counters for /health (``street_attention``)."""
        s = self._settings
        status = self._street_state().status(time.time(), float(s.street_attention_hold_sec))
        status["enabled"] = bool(s.street_attention_enabled)
        status["max_per_hour"] = int(s.street_attention_max_per_hour)
        return status

    def _street_camera_stream_ids(self) -> frozenset[str]:
        # The log-only list is the doorbell plus the body car. A car frame says nothing about the street.
        return (self._perception_walkway_stream_ids() | _parse_stream_ids(
            getattr(self._settings, "perception_log_only_stream_ids", None),
            _DEFAULT_PERCEPTION_LOG_ONLY_STREAM_IDS,
        )) - {BODY_CAR_STREAM_ID}

    async def _street_events_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.street_events_channel,
            self._handle_street_event_message,
            stop_event=self._stop,
            name=self._STREET_LISTENER_NAME,
        )

    async def _handle_street_event_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._street_state().bump("invalid_total")
            logger.warning("substrate_street_event_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_street_event, decoded.envelope.payload or {})

    def _process_street_event(self, payload: Any, *, now: datetime | None = None) -> None:
        """Gate one StreetEventV1, log the verdict, score handoff surprise, write on pass.

        One ``substrate_street_event`` log line per received event (kind,
        salience, verdict, reason, correlation_id). Fail-open."""
        from orion.schemas.vision import StreetEventV1
        from orion.substrate.street_attention import (
            STREET_HANDOFF_EWMA_ALPHA,
            STREET_HANDOFF_MIN_VARIANCE,
            STREET_NODE_ID,
            street_handoff_raw_reading,
        )

        s = self._settings
        state = self._street_state()
        try:
            event = StreetEventV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_street_event_invalid err=%s", exc)
            return
        now = now or datetime.now(timezone.utc)
        now_epoch = now.timestamp()
        verdict = state.judge(
            event,
            now_epoch=now_epoch,
            max_per_hour=int(s.street_attention_max_per_hour),
            camera_up_max_age_sec=float(s.street_camera_up_max_age_sec),
        )
        raw = street_handoff_raw_reading(event)
        surprise_z: float | None = None
        if raw is not None:
            surprise_z = state.handoff_surprise_z(
                raw, alpha=STREET_HANDOFF_EWMA_ALPHA, min_variance=STREET_HANDOFF_MIN_VARIANCE
            )
        logger.info(
            "substrate_street_event kind=%s salience=%.3f p_value=%s verdict=%s reason=%r "
            "correlation_id=%s event_id=%s streams=%s person_guess=%s raw_nats=%s handoff_surprise_z=%s",
            event.kind,
            event.salience,
            "none" if event.p_value is None else f"{event.p_value:.4g}",
            "pass" if verdict.passed else "block",
            verdict.reason,
            event.correlation_id,
            event.event_id,
            ",".join(event.stream_ids),
            event.person_guess or "none",
            "none" if raw is None else f"{raw:.4f}",
            "none" if surprise_z is None else f"{surprise_z:.3f}",
        )
        if verdict.passed:
            # Write now, not at the next tick: the event's correlation id rides
            # on the node (contributing_turn_ids) into the broadcast's
            # evidence_refs, so a ring is traceable retina -> attention.
            self._write_street_node(now=now, node_id=STREET_NODE_ID)

    def _write_street_node(self, *, now: datetime, node_id: str) -> None:
        s = self._settings
        state = self._street_state()
        value, held = state.held_reading(now.timestamp(), float(s.street_attention_hold_sec))
        # Each held event's correlation id was appended when it passed; the
        # writer dedupes, so re-sending the newest one here is a no-op.
        last_corr = held[-1].correlation_id if held else None
        self._write_signal_node(
            node_id=node_id,
            value=value,
            now=now,
            reducer_key="street_attention",
            contributing_id=last_corr,
            evidence_event_ids=[f"street_event:{h.event_id}" for h in held],
        )
        state.last_written_value = value
        state.bump("node_writes_total")

    def _street_attention_tick(self, *, now: datetime | None = None) -> None:
        """Write node:substrate.street every tick: held salience, else a real 0.0.

        Writes NOTHING when the runtime cannot see the street -- the street
        listener is not subscribed, or no street camera delivered a frame
        within SUBSTRATE_STREET_CAMERA_UP_MAX_AGE_SEC -- unless an event is
        being held (a passed ring is a fact even with the cameras dark). The
        reading then ages and attention marks the node absent: silence is not
        calm. Fail-open."""
        from orion.core.bus.resilience import subscription_health
        from orion.substrate.street_attention import STREET_NODE_ID

        s = self._settings
        try:
            now = now or datetime.now(timezone.utc)
            now_epoch = now.timestamp()
            state = self._street_state()
            value, held = state.held_reading(now_epoch, float(s.street_attention_hold_sec))
            listener = next(
                (
                    row
                    for row in subscription_health(now_epoch)["listeners"]
                    if row.get("name") == self._STREET_LISTENER_NAME
                ),
                None,
            )
            reason = None
            if listener is None or not listener.get("subscribed"):
                reason = "street listener not subscribed"
            elif not state.street_visible(
                sorted(self._street_camera_stream_ids()),
                now_epoch,
                float(s.street_camera_up_max_age_sec),
            ):
                reason = "no street camera frame in the last %.0fs" % float(s.street_camera_up_max_age_sec)
            if reason is not None and not held and state.last_written_value > 0.0:
                # The hold just ended while the street is unmeasurable: write
                # one 0.0 so the held value does not keep competing as fresh
                # for another 180 s, then go silent (absent) from the next tick.
                logger.info("substrate_street_attention_hold_closed reason=%r", reason)
            elif reason is not None and not held:
                state.bump("ticks_unmeasured_total")
                logger.info("substrate_street_attention_tick_unmeasured reason=%r", reason)
                return
            self._write_street_node(now=now, node_id=STREET_NODE_ID)
            logger.info(
                "substrate_street_attention_tick_completed value=%.3f held=%d passes_last_hour=%d",
                value,
                len(held),
                state.status(now_epoch, float(s.street_attention_hold_sec))["passes_last_hour"],
            )
        except Exception:
            logger.exception("substrate_street_attention_tick_failed")

    async def _street_attention_tick_loop(self) -> None:
        interval = float(self._settings.street_attention_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._street_attention_tick)
            except Exception:
                logger.exception("substrate_street_attention_tick_loop_failed")
            await asyncio.sleep(interval)

    # ------------------------------------------------------------------
    # Room arrival -> node:substrate.room_arrival (orion/substrate/room_attention.py)
    # ------------------------------------------------------------------

    _ROOM_LISTENER_NAME = "substrate_room_events_listener"

    def _room_state(self):
        state = getattr(self, "_room", None)
        if state is None:
            from orion.substrate.room_attention import RoomAttentionState

            state = RoomAttentionState()
            self._room = state
        return state

    def room_attention_status(self) -> dict[str, Any]:
        s = self._settings
        status = self._room_state().status(time.time())
        status["enabled"] = bool(s.room_attention_enabled)
        return status

    def _room_camera_stream_ids(self) -> frozenset[str]:
        return _parse_stream_ids(
            getattr(self._settings, "room_attention_stream_ids", None),
            ("cam0",),
        )

    async def _room_events_listener_loop(self) -> None:
        await run_subscription(
            self._bus,
            self._settings.room_events_channel,
            self._handle_room_event_message,
            stop_event=self._stop,
            name=self._ROOM_LISTENER_NAME,
        )

    async def _handle_room_event_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            self._room_state().bump("invalid_total")
            logger.warning("substrate_room_event_decode_failed: %s", decoded.error)
            return
        await asyncio.to_thread(self._process_room_event, decoded.envelope.payload or {})

    def _process_room_event(self, payload: Any, *, now: datetime | None = None) -> None:
        from orion.schemas.vision import RoomArrivalEventV1
        from orion.schemas.attention_candidate import ROOM_ARRIVAL_NODE_ID

        state = self._room_state()
        try:
            event = RoomArrivalEventV1.model_validate(payload)
        except ValueError as exc:
            state.bump("invalid_total")
            logger.error("substrate_room_event_invalid err=%s", exc)
            return
        now = now or datetime.now(timezone.utc)
        accepted = state.accept(event, now_epoch=now.timestamp())
        logger.info(
            "substrate_room_event stream=%s event_id=%s accepted=%s correlation_id=%s",
            event.stream_id,
            event.event_id,
            accepted,
            event.correlation_id,
        )
        if accepted:
            self._write_room_node(now=now, node_id=ROOM_ARRIVAL_NODE_ID)

    def _write_room_node(self, *, now: datetime, node_id: str) -> None:
        state = self._room_state()
        value, live = state.held_reading(now.timestamp())
        last_corr = live[-1].correlation_id if live else None
        self._write_signal_node(
            node_id=node_id,
            value=value,
            now=now,
            reducer_key="room_attention",
            contributing_id=last_corr,
            evidence_event_ids=[f"room_arrival:{h.event_id}" for h in live],
        )
        state.last_written_value = value
        state.bump("node_writes_total")

    def _room_attention_tick(self, *, now: datetime | None = None) -> None:
        from orion.core.bus.resilience import subscription_health
        from orion.schemas.attention_candidate import ROOM_ARRIVAL_NODE_ID

        s = self._settings
        try:
            now = now or datetime.now(timezone.utc)
            now_epoch = now.timestamp()
            state = self._room_state()
            value, live = state.held_reading(now_epoch)
            listener = next(
                (
                    row
                    for row in subscription_health(now_epoch)["listeners"]
                    if row.get("name") == self._ROOM_LISTENER_NAME
                ),
                None,
            )
            reason = None
            if listener is None or not listener.get("subscribed"):
                reason = "room listener not subscribed"
            elif not state.room_visible(
                sorted(self._room_camera_stream_ids()),
                now_epoch,
                float(s.room_camera_up_max_age_sec),
            ):
                reason = (
                    "no room camera frame in the last %.0fs"
                    % float(s.room_camera_up_max_age_sec)
                )
            if reason is not None and not live and state.last_written_value > 0.0:
                logger.info("substrate_room_attention_hold_closed reason=%r", reason)
            elif reason is not None and not live:
                state.bump("ticks_unmeasured_total")
                logger.info("substrate_room_attention_tick_unmeasured reason=%r", reason)
                return
            self._write_room_node(now=now, node_id=ROOM_ARRIVAL_NODE_ID)
            logger.info(
                "substrate_room_attention_tick_completed value=%.3f held=%d",
                value,
                len(live),
            )
        except Exception:
            logger.exception("substrate_room_attention_tick_failed")

    async def _room_attention_tick_loop(self) -> None:
        interval = float(self._settings.room_attention_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._room_attention_tick)
            except Exception:
                logger.exception("substrate_room_attention_tick_loop_failed")
            await asyncio.sleep(interval)

    async def _maybe_trigger_room_arrival_look(self) -> None:
        from orion.substrate.room_arrival_look_trigger import maybe_publish_room_arrival_look

        s = self._settings
        state = self._room_state()
        _value, live = state.held_reading(datetime.now(timezone.utc).timestamp())
        stream = next(iter(self._room_camera_stream_ids()), "cam0")
        try:
            published = await maybe_publish_room_arrival_look(
                self._bus,
                channel=s.room_look_request_channel,
                service_name=s.service_name,
                service_version=s.service_version,
                held_event_ids=[h.event_id for h in live],
                look_requested=state.look_requested_event_ids,
                stream_id=stream,
                mark_look_requested=state.mark_look_requested,
            )
            if published:
                logger.info("substrate_room_arrival_look_requested event_id=%s", published)
        except Exception:
            logger.exception("substrate_room_arrival_look_publish_failed")

    # Strain news (docs/superpowers/specs/2026-10-20-strain-loop-design.md Part 2). Per-process
    # state; rebuilt from the node's own persisted event rows on the first known reading.
    _strain_news_state: Any = None
    _strain_history_warm: bool = False
    _strain_warm_checked_at: Any = None
    _strain_failed_at: Any = None
    _strain_pe_off_logged: bool = False
    _strain_redis: Any = None
    # A failed tick (DB down) is retried after this, not every 30 s with a traceback each time.
    _STRAIN_FAILURE_BACKOFF = timedelta(minutes=5)
    # The 7-day history size is re-counted this often (it can fall back under 200).
    _STRAIN_WARM_RECHECK = timedelta(minutes=30)

    def _read_regulation_reading(self, now: datetime) -> tuple[Any, Any]:
        """(ArousalReadingV1 or None, ArousalView). None whenever ``arousal_view`` says unknown
        (absent, unparseable, stale, future-stamped, producer unknown, Redis error)."""
        from orion.regulation.arousal_view import ArousalView, arousal_view
        from orion.schemas.regulation import REGULATION_STATE_REDIS_KEY, parse_regulation_state

        try:
            client = self._strain_redis
            if client is None:
                import redis

                client = redis.Redis.from_url(
                    self._settings.orion_bus_url, socket_timeout=2.0, socket_connect_timeout=2.0
                )
                self._strain_redis = client
            raw = client.get(REGULATION_STATE_REDIS_KEY)
        except Exception as exc:  # noqa: BLE001 -- unreadable is unknown, never strained
            self._strain_redis = None
            logger.warning("substrate_strain_news_regulation_read_failed err=%s", exc)
            return None, ArousalView(level="unknown", reason="read_failed")
        view = arousal_view(raw, now=now)
        if not view.known:
            return None, view
        state = parse_regulation_state(raw)
        return (state.arousal if state is not None else None), view

    def _strain_attention_tick(self) -> None:
        """Write node:substrate.strain's alarm value (signal_value): 1.0 on a strain news event, else 0.0.

        The strain LEVEL never competes for attention (it would win every tick of a 54 h
        episode). Only rare news events do (orion/regulation/strain_news.py: onset, escalation,
        reminders; <= 8 per local day, >= 30 min apart). An event's 1.0 is carried unwritten for
        attention's orienting window (world-first fades it by its age and stops it at 300 s);
        every other tick with a known reading writes a calm 0.0, so the node has the history
        world-first needs to call a 1.0 unusual. An unknown or stale regulation reading writes
        nothing. Each event is also recorded in substrate_node_signal_history directly (PE retire
        Patch 2; read back from that table), so a restart
        rebuilds the budget from it and never re-fires an onset. Fail-open.
        """
        if not self._settings.enable_strain_attention:
            return
        if not _prediction_error_nodes_enabled():
            # The node can never be written, so its history can never warm: say so once.
            if not self._strain_pe_off_logged:
                self._strain_pe_off_logged = True
                logger.warning(
                    "substrate_strain_news_skipped prediction_error_nodes_disabled "
                    "(SUBSTRATE_WRITE_PREDICTION_ERROR_NODES is off)"
                )
            return
        from zoneinfo import ZoneInfo

        from orion.attention.sustained import EVENT_ORIENTING_WINDOW_SEC
        from orion.regulation.strain_news import (
            EVENT_VALUE,
            REST_VALUE,
            STRAIN_NODE_ID,
            rest_write_allowed,
            seed_state,
            strain_news,
        )
        from orion.substrate.prediction_error_magnitude import DEFAULT_MIN_READINGS, WINDOW_7D

        now = datetime.now(timezone.utc)
        failed_at = self._strain_failed_at
        if failed_at is not None and now - failed_at < self._STRAIN_FAILURE_BACKOFF:
            return
        try:
            tz = ZoneInfo(str(self._settings.orion_situation_timezone or "UTC"))
            reading, view = self._read_regulation_reading(now)
            if reading is None:
                logger.info(
                    "substrate_strain_news_tick_unmeasured reason=%s age_sec=%s",
                    view.reason, view.age_sec,
                )
                return
            if self._strain_news_state is None:
                local_midnight = now.astimezone(tz).replace(hour=0, minute=0, second=0, microsecond=0)
                since = min(local_midnight, reading.since, now - timedelta(hours=1))
                since = max(since, now - WINDOW_7D)
                # The signal table (PE retire Patch 2; signal-only since #3831), so a restart
                # never forgets an event already spent.
                times = self._store.fetch_alarm_event_times(
                    node_id=STRAIN_NODE_ID, since=since
                )
                self._strain_news_state = seed_state(times, reading, now, tz)
                logger.info(
                    "substrate_strain_news_seeded events_found=%d events_today=%d "
                    "episode_since=%s last_event_at=%s",
                    len(times), self._strain_news_state.events_today,
                    self._strain_news_state.episode_since, self._strain_news_state.last_event_at,
                )
            checked = self._strain_warm_checked_at
            if checked is None or now - checked >= self._STRAIN_WARM_RECHECK:
                # World-first needs DEFAULT_MIN_READINGS 7-day readings before it can call any
                # value unusual. Until then an event would be spent where attention cannot see
                # it: build the calm history first, step the news later. Re-counted every
                # _STRAIN_WARM_RECHECK (cheap while warming, and history can shrink).
                n = self._store.count_alarm_signal_history(
                    node_id=STRAIN_NODE_ID, since=now - WINDOW_7D
                )
                self._strain_warm_checked_at = now
                self._strain_history_warm = n >= DEFAULT_MIN_READINGS
                if not self._strain_history_warm:
                    logger.info(
                        "substrate_strain_news_tick_warming history_rows=%d needed=%d level=%s",
                        n, DEFAULT_MIN_READINGS, reading.arousal_level,
                    )
            if not self._strain_history_warm:
                if rest_write_allowed(self._strain_news_state, now, EVENT_ORIENTING_WINDOW_SEC):
                    self._write_signal_node(
                        node_id=STRAIN_NODE_ID, value=REST_VALUE, now=now, reducer_key="strain_news"
                    )
                return
            event, self._strain_news_state = strain_news(
                self._strain_news_state, reading, now, tz
            )
            state = self._strain_news_state
            if event is not None:
                self._write_signal_node(
                    node_id=STRAIN_NODE_ID, value=EVENT_VALUE, now=now, reducer_key="strain_news"
                )
                # The event row lands in substrate_node_signal_history now (PE retire Patch 2),
                # never the PE table; a failed write is kept and retried with the next write.
                if self._write_signal_history([(STRAIN_NODE_ID, now, EVENT_VALUE)]) is None:
                    logger.warning("substrate_strain_news_event_record_failed (pending retry)")
                logger.info(
                    "substrate_strain_news_event node_id=%s value=%.1f %s",
                    STRAIN_NODE_ID, EVENT_VALUE, event.as_log_fields(),
                )
                return
            wrote = "none"
            if rest_write_allowed(state, now, EVENT_ORIENTING_WINDOW_SEC):
                self._write_signal_node(
                    node_id=STRAIN_NODE_ID, value=REST_VALUE, now=now, reducer_key="strain_news"
                )
                wrote = "0.0"
            logger.info(
                "substrate_strain_news_tick_completed level=%s causes=%s cabinet_temp_c=%s "
                "episode_since=%s events_today=%d last_event_at=%s onset_pending=%s "
                "escalation_pending=%s reminders_consumed=%d wrote=%s",
                reading.arousal_level,
                "+".join(sorted(state.episode_causes)) or "-",
                reading.cabinet_temp_c,
                None if state.episode_since is None else state.episode_since.isoformat(),
                state.events_today,
                None if state.last_event_at is None else state.last_event_at.isoformat(),
                state.onset_pending,
                state.escalation_pending,
                state.reminders_consumed,
                wrote,
            )
            self._strain_failed_at = None
        except AlarmReadMisuse as exc:
            # A code bug (wrong node for the alarm-only SQL), not a flapping DB: its own key, at
            # ERROR on every retry, so it never reads as a transient outage. Strain news stays
            # dark (no seed, no event stepped -- an onset is never re-fired) until the code is fixed.
            logger.error("substrate_strain_news_misconfigured error=%s", exc)
            self._strain_failed_at = now
        except Exception as exc:
            if self._strain_failed_at is None:
                logger.exception("substrate_strain_news_tick_failed")
            else:
                logger.warning(
                    "substrate_strain_news_tick_failed again; backing off error=%s: %s",
                    type(exc).__name__, exc,
                )
            self._strain_failed_at = now

    def _feeling_attention_tick(self) -> None:
        """Write node:substrate.feeling: 1.0 on a new feeling_transition, else 0.0 after the orienting window."""
        if not self._settings.feeling_attention_enabled:
            return
        if not _prediction_error_nodes_enabled():
            return
        from orion.feeling.attention import (
            EVENT_VALUE,
            FEELING_NEWS_REDIS_KEY,
            FEELING_NODE_ID,
            REST_VALUE,
            already_fired,
            parse_news,
            tick_value,
        )

        from orion.attention.sustained import EVENT_ORIENTING_WINDOW_SEC
        from orion.substrate.prediction_error_magnitude import DEFAULT_MIN_READINGS, WINDOW_7D

        now = datetime.now(timezone.utc)
        try:
            news = parse_news(self._feeling_redis_client().get(FEELING_NEWS_REDIS_KEY))
        except Exception as exc:  # noqa: BLE001
            self._feeling_redis = None
            logger.warning("substrate_feeling_news_read_failed err=%s", exc)
            return
        if getattr(self, "_feeling_seeded", False) is False:
            times = self._store.fetch_alarm_event_times(
                node_id=FEELING_NODE_ID, since=now - WINDOW_7D
            )
            if times:
                self._feeling_last_event_at = max(times)
                if already_fired(news, self._feeling_last_event_at):
                    # One transition orients once: a restart inside its window must not write a second 1.0.
                    self._feeling_last_seen_id = str(news["transition_id"])
                    self._feeling_pulse = (news, self._feeling_last_event_at)
            self._feeling_seeded = True
        n = self._store.count_alarm_signal_history(node_id=FEELING_NODE_ID, since=now - WINDOW_7D)
        last_id = getattr(self, "_feeling_last_seen_id", None)
        last_at = getattr(self, "_feeling_last_event_at", None)
        value, seen = tick_value(news, last_seen_id=last_id, last_event_at=last_at, now=now)
        if value is None:
            return
        warming = n < DEFAULT_MIN_READINGS
        new_event = bool(seen and seen != last_id and value == EVENT_VALUE and not warming)
        if new_event:
            # Before the write: a contest in another thread can meet the 1.0 the moment it lands. The pulse before this one is
            # over by now (the minimum gap is longer than the window), so nothing else can win under this name.
            self._feeling_pulse = (news, now)
            if not self._write_signal_node(
                node_id=FEELING_NODE_ID, value=EVENT_VALUE, now=now, reducer_key="feeling_news"
            ):
                # Attention never saw it, so it is not spent: the next tick tries again while the news is fresh.
                logger.warning("substrate_feeling_news_node_write_failed (retry next tick)")
                return
            self._feeling_last_event_at = now
            self._feeling_last_seen_id = seen
            if self._write_signal_history([(FEELING_NODE_ID, now, EVENT_VALUE)]) is None:
                logger.warning("substrate_feeling_news_event_record_failed (pending retry)")
            return
        if seen and seen != last_id:
            # Stale news or still warming: remember the id so it is not fired later. Its row stands; Attention never gets it.
            self._feeling_last_seen_id = seen
            logger.info("substrate_feeling_news_dropped transition_id=%s reason=%s history_rows=%d needed=%d",
                        seen, "warming" if warming and value == EVENT_VALUE else "stale", n, DEFAULT_MIN_READINGS)
        hold = last_at is not None and (now - last_at).total_seconds() < EVENT_ORIENTING_WINDOW_SEC
        if hold:
            return
        self._write_signal_node(
            node_id=FEELING_NODE_ID, value=REST_VALUE, now=now, reducer_key="feeling_news",
        )

    def _feeling_redis_client(self) -> Any:
        client = getattr(self, "_feeling_redis", None)
        if client is None:
            import redis

            client = redis.Redis.from_url(
                self._settings.orion_bus_url, socket_timeout=2.0, socket_connect_timeout=2.0
            )
            self._feeling_redis = client
        return client

    def _name_the_feeling_that_won(self, projection: Any, now: datetime) -> dict[str, Any] | None:
        """Attention went to the feeling node: put the id of the change that made its pulse in the contest row, and return
        that news. None: another loop or none was selected, or the pulse can not be named (never a guess)."""
        from orion.attention.sustained import EVENT_ORIENTING_WINDOW_SEC
        from orion.feeling.attention import FEELING_NODE_ID, WON_ID_KEY

        # The SELECTED loop. The ranking's first can still lose to chat, a goal loop or "none".
        if FEELING_NODE_ID not in (projection.attended_node_ids or ()) or not self._settings.feeling_noticed_enabled:
            return None
        news, fired_at = getattr(self, "_feeling_pulse", None) or (None, None)
        # The node keeps its 1.0 until the first tick after the window.
        longest = EVENT_ORIENTING_WINDOW_SEC + float(self._settings.feeling_attention_tick_interval_sec)
        contest = projection.frame.debug.get("world_first")
        if news is None or (now - fired_at).total_seconds() > longest or not isinstance(contest, dict):
            logger.warning("substrate_feeling_won_unnamed loop=%s", projection.selected_open_loop_id)
            return None
        contest[WON_ID_KEY] = news["transition_id"]
        return news

    def _hand_on_the_feeling_that_won(self, news: dict[str, Any], won_at: datetime) -> None:
        """Redis orion:feeling:won, once per transition. A failure is logged and the contest goes on."""
        import json

        from orion.feeling.attention import FEELING_WON_REDIS_KEY, FEELING_WON_TTL_SEC, parse_news, won_from_news

        try:
            client = self._feeling_redis_client()
            # Read back, not remembered: a restart must not hand the same feeling on again. The key outlives the pulse.
            before = parse_news(client.get(FEELING_WON_REDIS_KEY))
            if before is not None and before["transition_id"] == news["transition_id"]:
                return
            client.set(FEELING_WON_REDIS_KEY, json.dumps(won_from_news(news, won_at)), ex=FEELING_WON_TTL_SEC)
            logger.info("substrate_feeling_won transition_id=%s", news["transition_id"])
        except Exception as exc:  # noqa: BLE001
            self._feeling_redis = None
            logger.warning("substrate_feeling_won_write_failed transition_id=%s err=%s", news["transition_id"], exc)

    async def _feeling_attention_tick_loop(self) -> None:
        interval = float(self._settings.feeling_attention_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._feeling_attention_tick)
            except Exception:
                logger.exception("substrate_feeling_news_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _strain_attention_tick_loop(self) -> None:
        interval = float(self._settings.strain_attention_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._strain_attention_tick)
            except Exception:
                logger.exception("substrate_strain_news_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _rpc_delivery_tick_loop(self) -> None:
        interval = float(self._settings.rpc_delivery_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._rpc_delivery_tick)
            except Exception:
                logger.exception("substrate_rpc_delivery_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _perception_prediction_error_listener_loop(self) -> None:
        """Subscribe to the same channel node:substrate.vision's listener
        uses, and score each real embedding-bearing artifact's cosine
        deviation from its own camera stream's running EWMA (P2, docs/
        superpowers/specs/2026-08-12-perception-frontier-design.md).

        A separate subscription from the retired vision-channel artifact listener,
        deliberately -- see this task's own registration comment in
        ``start()`` for why folding this into that listener would defeat the
        point of giving this domain its own independent flag.
        """
        await run_subscription(
            self._bus,
            self._settings.vision_artifacts_channel,
            self._handle_perception_prediction_error_message,
            stop_event=self._stop,
            name="substrate_perception_prediction_error_listener",
        )

    def _handle_perception_prediction_error_message(self, raw_msg: dict[str, Any]) -> None:
        """Score one real ``orion:vision:artifacts`` message that carries an
        inline embedding vector (``outputs.embedding.vector`` -- added by the
        wire-contract patch this same PR ships, ``orion/schemas/vision.py``'s
        ``VisionEmbedding.vector``).

        A missing/absent vector is not evidence of anything wrong -- most
        artifacts are detect-only (``want_embeddings`` unset for that task),
        and even after this patch's config flip, not every task_type routes
        through the baseline tier. Mirrors
        the retired vision-channel handler's "missing key is not a
        failure" reasoning for the sibling ``objects`` field.
        """
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_perception_prediction_error_decode_failed: %s", decoded.error)
            return
        payload = decoded.envelope.payload or {}
        if not isinstance(payload, dict):
            return
        # Street camera-up check (street_attention.py): ANY artifact from a
        # stream, embedding or not, proves that camera is delivering frames.
        try:
            frame_inputs = payload.get("inputs")
            frame_inputs = frame_inputs if isinstance(frame_inputs, dict) else {}
            seen_at = time.time()
            street = self._street_state()
            street.frame_seen(
                safe_camera_name(frame_inputs.get("camera_id"), frame_inputs.get("stream_id")), seen_at
            )
            street.frame_seen(frame_inputs.get("stream_id"), seen_at)
            if getattr(self._settings, "room_attention_enabled", False):
                room = self._room_state()
                room.frame_seen(
                    safe_camera_name(frame_inputs.get("camera_id"), frame_inputs.get("stream_id")), seen_at
                )
                room.frame_seen(frame_inputs.get("stream_id"), seen_at)
        except Exception:  # noqa: BLE001 -- never costs the perception score
            logger.debug("substrate_street_frame_seen_failed", exc_info=True)
        outputs = payload.get("outputs")
        embedding = (outputs or {}).get("embedding") if isinstance(outputs, dict) else None
        vector = embedding.get("vector") if isinstance(embedding, dict) else None
        if not isinstance(vector, list) or not vector:
            return
        try:
            embedding_vec = [float(x) for x in vector]
        except (TypeError, ValueError):
            logger.warning("substrate_perception_prediction_error_malformed_vector")
            return

        inputs = payload.get("inputs")
        inputs = inputs if isinstance(inputs, dict) else {}
        # The car's own view leaves nothing here, not even a baseline row: two neighbouring rows of the running average
        # give one look's embedding back, and Orion can forget or refuse a place the car saw. Its retina sends a plain
        # camera_id (hermes-c920), so both names are read.
        if inputs.get("stream_id") in CAR_VIEW_STREAM_IDS or inputs.get("camera_id") in CAR_VIEW_STREAM_IDS:
            return
        # Camera NAME, never a source URL. orion-vision-edge used to publish
        # its RTSP URL (password included) as camera_id, and this line keyed
        # on camera_id first, so ~480k baseline rows carry the password
        # (walkway spec, 2026-09-22). camera_id still wins when it is a plain
        # name (carbon's "carbon-webcam" keeps its warm baseline); a URL-shaped
        # camera_id falls through to stream_id ("cam0").
        stream_id = safe_camera_name(inputs.get("camera_id"), inputs.get("stream_id"))

        baseline = self._store.get_latest_perception_embedding_baseline(stream_id)
        result = perception_prediction_error(embedding_vec, baseline)
        self._store.save_perception_embedding_baseline(
            stream_id,
            result.baseline,
            retention_days=self._settings.perception_baseline_retention_days,
        )
        now = datetime.now(timezone.utc)
        if stream_id in _parse_stream_ids(
            getattr(self._settings, "perception_log_only_stream_ids", None),
            _DEFAULT_PERCEPTION_LOG_ONLY_STREAM_IDS,
        ):
            self._log_perception_score(stream_id, result, node_id="none")
            return
        walkway_stream = stream_id in self._perception_walkway_stream_ids()
        if result.raw_surprise is not None:
            # Camera scene change stage 1 (PE retire Patch 3): rank this frame's raw 1 - cos
            # against the same stream's last 2 h.
            self._scene_change_observe(
                PERCEPTION_WALKWAY_NODE_ID if walkway_stream else PERCEPTION_NODE_ID,
                stream_id,
                now,
                result.raw_surprise,
            )
        if walkway_stream:
            # Walkway group: its own node. Nothing below this branch (room
            # vector cache) moves.
            walkway = self._perception_walkway_state()
            walkway.embedding_at = now
            walkway.stream_id = stream_id
            self._log_perception_score(stream_id, result, node_id=PERCEPTION_WALKWAY_NODE_ID)
            return
        self._last_perception_embedding_at = now
        self._last_perception_stream_id = stream_id
        # Real vector cache for the world-model publish tick's
        # vision_embedding group (world_model_features.py) -- this handler's
        # own P2 scoring above only ever needed embedding_vec locally, never
        # cached it.
        self._last_perception_embedding_vector = embedding_vec
        self._log_perception_score(stream_id, result, node_id=PERCEPTION_NODE_ID)

    # --- camera scene change (PE retire Patch 3, orion/substrate/scene_change.py) ------------

    def _scene_change_lock(self) -> threading.Lock:
        # getattr: tests build the worker via __new__ and skip __init__.
        lock = getattr(self, "_scene_change_scorer_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._scene_change_scorer_lock = lock
        return lock

    def _scene_change_scorer_for(self, node_id: str) -> Any:
        """The node's scorer (caller holds ``_scene_change_lock``)."""
        from orion.substrate.scene_change import SceneChangeScorer

        scorers = getattr(self, "_scene_change_scorers", None)
        if scorers is None:
            scorers = self._scene_change_scorers = {}
        scorer = scorers.get(node_id)
        if scorer is None:
            scorer = scorers[node_id] = SceneChangeScorer()
        return scorer

    def _scene_change_observe(self, node_id: str, stream_id: str, now: datetime, raw: float) -> None:
        try:
            with self._scene_change_lock():
                self._scene_change_scorer_for(node_id).observe(stream_id, now, raw)
        except Exception:  # noqa: BLE001 -- never costs the legacy score or the frame
            logger.warning("substrate_scene_change_observe_failed node_id=%s", node_id, exc_info=True)

    def _scene_change_tick(self, node_id: str, now: datetime) -> Any:
        """Stage 2 for one camera node this tick. Restores the saved stage-2 history on the first
        tick (a failed load is retried next tick and nothing is saved until it succeeds, so a DB
        hiccup at boot never overwrites 24 h of saved values), and saves it when a value is added.
        """
        with self._scene_change_lock():
            needs_restore = not self._scene_change_scorer_for(node_id).restored
        if needs_restore:
            # The DB read happens outside the lock: the frame listener never waits on Postgres.
            try:
                payload = self._store.load_scene_change_stage2(node_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("substrate_scene_change_stage2_load_failed node_id=%s err=%s", node_id, exc)
                payload = False
        with self._scene_change_lock():
            scorer = self._scene_change_scorer_for(node_id)
            if needs_restore and payload is not False and not scorer.restored:
                n = scorer.restore_stage2(payload, now=now)
                logger.info("substrate_scene_change_stage2_restored node_id=%s values=%d", node_id, n)
            reading, sampled = scorer.tick(now)
            snapshot = scorer.stage2_to_json() if sampled and scorer.restored else None
        if snapshot is not None:
            try:
                self._store.save_scene_change_stage2(node_id, snapshot)
            except Exception as exc:  # noqa: BLE001 -- the in-memory window keeps going
                logger.warning("substrate_scene_change_stage2_save_failed node_id=%s err=%s", node_id, exc)
        return reading

    def _perception_walkway_stream_ids(self) -> frozenset[str]:
        return _parse_stream_ids(
            getattr(self._settings, "perception_walkway_stream_ids", None),
            _DEFAULT_PERCEPTION_WALKWAY_STREAM_IDS,
        )

    def _perception_room_lock(self) -> threading.Lock:
        # Set in __init__; the getattr fallback is only for tests that build
        # the worker via __new__ and skip __init__.
        lock = getattr(self, "_perception_room_score_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._perception_room_score_lock = lock
        return lock

    def _perception_walkway_state(self) -> _PerceptionGroupState:
        # getattr: tests build the worker via __new__ and skip __init__.
        state = getattr(self, "_perception_walkway", None)
        if state is None:
            state = _PerceptionGroupState()
            self._perception_walkway = state
        return state

    @staticmethod
    def _log_perception_score(stream_id: str, result: Any, *, node_id: str) -> None:
        if result.raw_surprise is not None:
            logger.info(
                "substrate_perception_raw_surprise stream_id=%s raw=%.5f n=%d node_id=%s",
                stream_id,
                result.raw_surprise,
                result.baseline.n,
                node_id,
            )
        else:
            logger.info(
                "substrate_perception_prediction_error_baseline_seeded stream_id=%s "
                "raw=none n=%d node_id=%s",
                stream_id,
                result.baseline.n,
                node_id,
            )

    def _perception_prediction_error_tick(self) -> None:
        """Clock-driven companion to the event-driven listener above -- writes
        node:substrate.perception (room cameras) AND node:substrate.
        perception_walkway (walkway camera) on a fixed interval regardless of
        whether a new embedding arrived this tick. Each node is written under
        the identical contract by ``_publish_perception_group``; neither is
        exempt, and a failure writing one never skips the other.

        Not optional ceremony: an event-only write here would reproduce the
        exact node:substrate.route decay-to-zero incident CLAUDE.md section
        0A names -- silence (camera stopped, or embedding-bearing artifacts
        simply stop arriving) would mean this node is never rewritten again,
        and orion-field-digester's generic per-tick staleness decay would
        multiply whatever value was last written toward 0.0 forever,
        indistinguishable from genuine calm. Mirrors the retired vision-channel tick's
        own reasoning for the identical failure mode on the sibling node.

        Default-off, fail-open: never raises out of a tick.
        """
        if not self._settings.enable_perception_prediction_error_tick:
            return
        now = datetime.now(timezone.utc)
        try:
            self._publish_perception_group(
                node_id=PERCEPTION_NODE_ID,
                reducer_key="perception",
                log_prefix="substrate_perception_prediction_error",
                embedding_at=self._last_perception_embedding_at,
                stream_id=self._last_perception_stream_id,
                now=now,
            )
        except Exception:
            logger.exception("substrate_perception_prediction_error_tick_failed")
        try:
            walkway = self._perception_walkway_state()
            self._publish_perception_group(
                node_id=PERCEPTION_WALKWAY_NODE_ID,
                reducer_key="perception_walkway",
                log_prefix="substrate_perception_walkway_prediction_error",
                embedding_at=walkway.embedding_at,
                stream_id=walkway.stream_id,
                now=now,
            )
        except Exception:
            logger.exception("substrate_perception_walkway_prediction_error_tick_failed")

    def _publish_perception_group(
        self,
        *,
        node_id: str,
        reducer_key: str,
        log_prefix: str,
        embedding_at: datetime | None,
        stream_id: str | None,
        now: datetime,
    ) -> None:
        """One camera node's tick: camera scene change stage 2 (PE retire Patch 3 / 5b).

        Stage 2 of the two-stage rank (``_scene_change_tick``) over the trailing 5 min
        of frames, in nats. The legacy clipped-z path and
        ``SUBSTRATE_PERCEPTION_SCENE_CHANGE_SCORER`` were deleted in issue #3851; rollback
        is a git revert.

        A real reading writes the value to the node's ``signal_value`` with its ``signal_scale``.
        Missing input -- embeddings stale or scorer still warming -- still writes the graph
        node as a 0.0 placeholder marked ``prediction_error_missing_reason``, so it is never
        recorded in substrate_node_signal_history and never read as calm. No field receipt.
        Raises on failure; the caller isolates each node."""
        last_at = embedding_at
        if last_at is None:
            startup_age = max(0.0, (now - self._process_started_at).total_seconds())
            if vision_channel_staleness_pressure(startup_age) <= 0.0:
                logger.info("%s_tick_awaiting_first_embedding", log_prefix)
                return
            age_seconds = startup_age
        else:
            age_seconds = max(0.0, (now - last_at).total_seconds())

        staleness = vision_channel_staleness_pressure(age_seconds)
        missing_reason: str | None = None
        scale: str | None = None
        # Ticked even while stale, so its trailing window and stage-2 clock keep moving.
        reading = self._scene_change_tick(node_id, now)
        if staleness >= 1.0:
            score, missing_reason = 0.0, PERCEPTION_MISSING_STALE
        elif reading.missing_reason is not None:
            score, missing_reason = 0.0, reading.missing_reason
            if reading.missing_reason == PERCEPTION_MISSING_WARMING:
                logger.info(
                    "%s_tick_still_warming stream_id=%s stage2_values=%d",
                    log_prefix, stream_id or "none", reading.n_stage2,
                )
        else:
            score, scale = float(reading.value), reading.scale
        detail = (
            f" m={reading.m:.5f}" if reading.m is not None else " m=none"
        ) + (
            f" p2={reading.p2:.5f}" if reading.p2 is not None else " p2=none"
        ) + f" stage2_n={reading.n_stage2} recent_n={reading.n_recent}"

        self._write_signal_node(
            node_id=node_id,
            value=score,
            now=now,
            reducer_key=reducer_key,
            extra_channels={"embedding_staleness": staleness},
            missing_reason=missing_reason,
            signal_scale=None if missing_reason else scale,
        )
        logger.info(
            "%s_tick_completed age_sec=%.1f staleness=%.3f scene_change=%.3f scale=%s stream_id=%s "
            "missing=%s%s",
            log_prefix,
            age_seconds,
            staleness,
            score,
            scale or "none",
            stream_id or "none",
            missing_reason or "no",
            detail,
        )

    async def _perception_prediction_error_tick_loop(self) -> None:
        interval = float(self._settings.perception_prediction_error_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._perception_prediction_error_tick)
            except Exception:
                logger.exception("substrate_perception_prediction_error_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _world_model_publish_tick(self) -> None:
        """The first real producer for ``orion:exec:request:WorldModelService``
        (services/orion-world-model, PR #1775/#1861) -- previously only a
        manual test-publish CLI issued requests. See
        ``app/world_model_features.py``'s module docstring for the full
        honesty split (which feature groups are real vs. explicitly
        zero-filled) and ``services/orion-substrate-runtime/README.md``
        "World-model publish tick".

        Async (not ``asyncio.to_thread``-dispatched like most ticks in this
        file) because the only real work here is an in-memory feature
        assembly plus a bus publish -- both already async-safe, no blocking
        Postgres/FalkorDB I/O in this tick's own critical path. Default-off,
        fail-open: never raises out of a tick.

        Publishes one single-step trajectory per tick, not a buffered
        rolling window -- ``services/orion-world-model/app/main.py``'s
        ``WorldModelService`` holds no session/window state across requests
        (confirmed: its ``__init__`` has no trajectory cache), so a
        1-length ``trajectory`` list is a fully valid, complete request.
        """
        if not self._settings.enable_world_model_publish_tick:
            return
        if self._bus is None:
            return
        try:
            now = datetime.now(timezone.utc)
            dims = WorldModelFeatureDims(
                biometrics=self._settings.world_model_dim_biometrics,
                affect=self._settings.world_model_dim_affect,
                execution_context=self._settings.world_model_dim_execution_context,
                memory_pointers=self._settings.world_model_dim_memory_pointers,
                temporal=self._settings.world_model_dim_temporal,
                vision_embedding=self._settings.world_model_dim_vision_embedding,
            )
            step, meta = assemble_world_model_trajectory_step(
                now=now,
                process_started_at=self._process_started_at,
                dims=dims,
                vision_embedding_vector=self._last_perception_embedding_vector,
                # Staleness floor (review finding): checking dim alone let a
                # P2 listener outage keep publishing vision_source="real" off
                # an arbitrarily stale vector forever -- see
                # world_model_features.build_vision_embedding_group's own
                # docstring.
                vision_embedding_at=self._last_perception_embedding_at,
                vision_embedding_max_age_sec=(
                    self._settings.world_model_vision_embedding_max_age_sec
                ),
            )
            payload = WorldModelTaskRequestPayload(
                task_type="predict_next_state",
                trajectory=[step],
                meta=meta,
            )
            # Local imports + self._service_ref()/publish_with_reconnect
            # (review findings): match this file's own established
            # convention for every other outbound bus publish (see
            # _publish_embodiment_intent and its sibling a few hundred lines
            # below) rather than constructing ServiceRef by hand (which
            # silently dropped source.node) or calling self._bus.publish
            # directly (which skips this file's one-retry-on-reconnect
            # resilience wrapper).
            from orion.core.bus.bus_schemas import BaseEnvelope
            from orion.core.bus.resilience import publish_with_reconnect

            envelope = BaseEnvelope(
                kind="world_model.task.request",
                source=self._service_ref(),
                correlation_id=uuid4(),
                # reply_to deliberately left unset: WorldModelService falls
                # back to its own orion:worldmodel:reply:<correlation_id>
                # (registered wildcard channel) when absent. Setting a
                # non-catalog reply_to here would risk
                # ORION_BUS_ENFORCE_CATALOG rejecting the *reply* publish on
                # the world-model side -- this producer is fire-and-forget;
                # nothing in this repo consumes the reply yet (see README).
                payload=payload.model_dump(mode="json"),
            )
            await publish_with_reconnect(
                self._bus,
                self._settings.world_model_request_channel,
                envelope,
                log_label="substrate_world_model_publish",
            )
            logger.info(
                "substrate_world_model_publish_tick_completed zero_filled_groups=%s "
                "real_execution_context_domains=%s vision_source=%s",
                meta.get("zero_filled_groups"),
                meta.get("real_execution_context_domains"),
                meta.get("vision_source"),
            )
        except Exception:
            logger.exception("substrate_world_model_publish_tick_failed")

    async def _world_model_publish_tick_loop(self) -> None:
        interval = float(self._settings.world_model_publish_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await self._world_model_publish_tick()
            except Exception:
                logger.exception("substrate_world_model_publish_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _get_sql_engine(self):
        """Return a cached SQLAlchemy engine for direct Postgres writes.

        Graph substrate store does not expose ``.engine``; turn referent persistence
        uses ``settings.postgres_uri`` like the orion-thought store pattern.
        Fail-open: returns None on init error.
        """
        try:
            engine = self._sql_engine
            if engine is None:
                from sqlalchemy import create_engine

                engine = create_engine(
                    self._settings.postgres_uri,
                    pool_pre_ping=True,
                    connect_args=dead_peer_connect_args(self._settings.postgres_uri),
                )
                self._sql_engine = engine
            return engine
        except Exception:
            logger.exception("turn_referent_sql_engine_init_failed")
            return None

    # Cap on how many per-turn attribution ids a shared prediction-error node
    # accumulates in metadata['contributing_turn_ids']. This is attribution
    # (who last touched this node), not functional evidence like
    # pressure_reducer.py's evidence_event_ids -- so a smaller cap is enough.
    _CONTRIBUTING_ID_CAP = 20

    def _write_prediction_error_node(
        self,
        *,
        node_id: str,
        error: float,
        now: datetime,
        reducer_key: str = "",
        contributing_id: str | None = None,
        evidence_event_ids: Sequence[str] = (),
        extra_channels: dict[str, float] | None = None,
        missing_reason: str | None = None,
    ) -> bool:
        """Write a node's ``prediction_error``. Refuses a moved signal node (the alarms, PE retire
        Patch 2): an alarm is not a prediction error, and writes through ``_write_signal_node``.
        CI (scripts/check_pe_alarm_readers.py) fails any call that names an alarm id here."""
        from orion.substrate.signal_history import is_moved_signal_node

        if is_moved_signal_node(node_id):
            logger.error(
                "substrate_prediction_error_write_refused_moved_node node_id=%s reducer_key=%s",
                node_id, reducer_key,
            )
            return False
        return self._upsert_value_node(
            node_id=node_id,
            error=error,
            now=now,
            reducer_key=reducer_key,
            contributing_id=contributing_id,
            evidence_event_ids=evidence_event_ids,
            extra_channels=extra_channels,
            missing_reason=missing_reason,
        )

    def _write_signal_node(
        self,
        *,
        node_id: str,
        value: float,
        now: datetime,
        reducer_key: str = "",
        contributing_id: str | None = None,
        evidence_event_ids: Sequence[str] = (),
        extra_channels: dict[str, float] | None = None,
        missing_reason: str | None = None,
        signal_scale: str | None = None,
    ) -> bool:
        """Write a moved signal node: the cabinet, strain and street alarms (PE retire Patch 2) and
        the two camera scene-change nodes (Patch 3).

        Same node, identity and ownership as ``_write_prediction_error_node``, but the value goes
        in ``metadata['signal_value']`` with ``signal_kind`` (``alarm`` / ``scene_change``), and
        ``prediction_error`` is not set -- so the first write after deploy clears the old key on
        the graph (the codec encodes an absent key as None). A camera also writes
        ``signal_scale`` (the history row's scale), ``embedding_staleness`` and, for a placeholder,
        ``prediction_error_missing_reason``. Refuses any node that is not moved."""
        from orion.substrate.signal_history import is_moved_signal_node, signal_kind_for

        if not is_moved_signal_node(node_id):
            logger.error(
                "substrate_signal_write_refused_not_a_signal_node node_id=%s reducer_key=%s",
                node_id, reducer_key,
            )
            return False
        return self._upsert_value_node(
            node_id=node_id,
            error=value,
            now=now,
            reducer_key=reducer_key,
            contributing_id=contributing_id,
            evidence_event_ids=evidence_event_ids,
            extra_channels=extra_channels,
            missing_reason=missing_reason,
            signal_kind=signal_kind_for(node_id),
            signal_scale=signal_scale,
        )

    def _upsert_value_node(
        self,
        *,
        node_id: str,
        error: float,
        now: datetime,
        reducer_key: str = "",
        contributing_id: str | None = None,
        evidence_event_ids: Sequence[str] = (),
        extra_channels: dict[str, float] | None = None,
        missing_reason: str | None = None,
        signal_kind: str | None = None,
        signal_scale: str | None = None,
    ) -> bool:
        """Upsert a durable substrate node carrying the surprise (Rung 1 bridge).

        ``signal_kind`` (PE retire Patch 2): set for a moved signal node. The value is written to
        ``signal_value`` / ``signal_kind`` instead of ``prediction_error``. An alarm's value is
        clamped to 0..1 as before; a camera's scene change (Patch 3) is nats and is written
        unclamped, with ``signal_scale``; its salience is the 0..1 ``signal_unit_value``.

        ``missing_reason`` (2026-10-21): set when ``error`` is a placeholder
        because the producer's input is missing; written to
        ``metadata[PREDICTION_ERROR_MISSING_REASON_KEY]``. Every write replaces
        the node's metadata, so a later real reading clears it.

        Default-off (env flag), fail-open: never raises out of a tick. When
        enabled it writes a single node under a fixed identity_key so re-writes
        collapse (no unbounded node growth), letting the dynamics engine seed
        pressure from ``metadata['prediction_error']``.

        Ownership (2026-10-12). This writer owns ``prediction_error``, the
        extra channels, the evidence ids, ``contributing_turn_ids``, and the
        node's own stamps (``observed_at``, salience, label, provenance).
        SubstrateDynamicsEngine.tick() owns pressure, dormancy, activation,
        recency and the decay stamp. This builds a fresh ``ConceptNodeV1``
        every call, so it names the tick's fields in ``skip_metadata_keys``
        (``_PE_WRITER_SKIPS_TICK_OWNED``): they are set only when this call
        creates the node, never on an existing one. The old approach -- read
        the node, carry the tick's values forward, write them back -- lost
        any tick write landing between that read and this write, and wrote
        the fresh model's validator-seeded activation (= salience) and
        recency 0.0 over the tick's every time.

        Waking a dormant node is the tick's job, not a field this writer
        stomps: this write moves ``observed_at`` to now and salience to the
        error, which the very next tick reads as fresh seed activation
        (recency 1.0) and pressure (``prediction_error_pressure``), and the
        tick's own revival threshold clears ``dormant``.

        ``contributing_id`` (optional) is a per-call identifier -- e.g. a
        harness turn's ``correlation_id`` -- appended to
        ``metadata['contributing_turn_ids']`` so repeat writes to a shared
        node_id keep bounded per-incident attribution instead of only the
        latest error magnitude. Appended in order (oldest first), deduped,
        and capped to the most recent ``_CONTRIBUTING_ID_CAP`` entries. This
        method must stay fail-open, so any malformed carried-forward value is
        tolerated rather than raised.

        ``evidence_event_ids`` (optional, 2026-08-11 -- durable evidence
        follow-up to PR #1547/#1551) is written to
        ``metadata['prediction_error_evidence_event_ids']`` as a full
        REPLACE on every call, not carried forward/accumulated like
        ``contributing_turn_ids`` above -- it names the real grammar events
        behind *this* write's own ``prediction_error`` value, so it must
        change in lockstep with that value, never lag behind it the way an
        accumulated list would. This is what closes the gap PR #1551 shipped
        with: that patch's ``caused_by_event_ids`` only ever reached
        ``substrate_reduction_receipts``, which prunes in 30 minutes
        (``ORION_RECEIPT_RETENTION_SUCCESS_MINUTES``); this FalkorDB node has
        no such retention window, and ``reduce_attention_self_model()``
        already reads this same node's ``prediction_error`` for
        ``prediction_error_by_domain`` -- so stamping the evidence here too
        means it survives on the same object as the domain breakdown it
        explains, with nothing further to join.
        """
        if not _prediction_error_nodes_enabled():
            return False

        store = self._get_substrate_graph_store(
            log_label="substrate_prediction_error_store_init_failed"
        )
        if store is None:
            logger.warning(
                "substrate_prediction_error_node_skipped_no_store node_id=%s reducer_key=%s",
                node_id,
                reducer_key,
            )
            return False

        try:
            from orion.core.schemas.cognitive_substrate import (
                ConceptNodeV1,
                SubstrateProvenanceV1,
                SubstrateSignalBundleV1,
            )
            from orion.substrate.adapters._common import make_temporal

            salience = max(0.0, min(1.0, error))
            if signal_kind:
                from orion.substrate.signal_history import (
                    SIGNAL_KIND_KEY,
                    SIGNAL_KIND_SCENE_CHANGE,
                    SIGNAL_SCALE_KEY,
                    SIGNAL_VALUE_KEY,
                    signal_unit_value,
                )

                stored = salience
                if signal_kind == SIGNAL_KIND_SCENE_CHANGE:
                    # Nats (0 .. 4.67), not a 0..1 score: never clamped at 1.
                    stored = max(0.0, float(error))
                    salience = max(0.0, min(1.0, signal_unit_value(node_id, stored)))
                metadata: dict[str, Any] = {
                    "source_kind": "substrate_signal",
                    SIGNAL_VALUE_KEY: round(stored, 6),
                    SIGNAL_KIND_KEY: signal_kind,
                    "reducer_key": reducer_key,
                }
                if signal_scale:
                    metadata[SIGNAL_SCALE_KEY] = str(signal_scale)
            else:
                metadata = {
                    "source_kind": "substrate_prediction_error",
                    "prediction_error": round(salience, 6),
                    "reducer_key": reducer_key,
                }
            # Additional field channels this node carries beyond prediction_error
            # (node:substrate.vision's perception_staleness / perception_yield).
            # Deliberately NOT clamped to [0, 1]: pressure-typed channels are
            # already bounded by the functions that produce them, and
            # perception_yield is a raw count mean -- live values run 6-8 objects
            # per frame, so a [0,1] clamp here would silently crush every healthy
            # reading to 1.0 and make a blinded eye indistinguishable from a busy
            # one, which is the whole distinction the channel exists to carry.
            for extra_key, extra_value in (extra_channels or {}).items():
                metadata[extra_key] = round(float(extra_value), 6)
            if missing_reason:
                from orion.substrate.prediction_error_freshness import (
                    PREDICTION_ERROR_MISSING_REASON_KEY,
                )

                metadata[PREDICTION_ERROR_MISSING_REASON_KEY] = str(missing_reason)
            if evidence_event_ids:
                metadata["prediction_error_evidence_event_ids"] = list(
                    evidence_event_ids[:_PREDICTION_ERROR_EVIDENCE_CAP]
                )
            # Best-effort: not every injected store double implements
            # get_node_by_id (e.g. unit-test fakes that only cover
            # upsert_node), and a lookup failure must not block the write
            # itself -- this stays fail-open like the rest of this method.
            try:
                existing = store.get_node_by_id(node_id)
            except Exception:
                existing = None
            contributing_ids: list[str] = []
            if existing is not None:
                # Carry forward prior per-turn attribution. Tolerate a
                # missing/malformed stored value (not a list, or a list of
                # non-strings) rather than raising -- this write must stay
                # fail-open.
                try:
                    stored = existing.metadata.get("contributing_turn_ids")
                    if isinstance(stored, list):
                        contributing_ids = [str(item) for item in stored]
                except Exception:
                    contributing_ids = []
            if contributing_id is not None and contributing_id not in contributing_ids:
                contributing_ids.append(contributing_id)
            if contributing_ids:
                metadata["contributing_turn_ids"] = contributing_ids[-self._CONTRIBUTING_ID_CAP :]
            node = ConceptNodeV1(
                node_id=node_id,
                anchor_scope="orion",
                subject_ref="entity:orion",
                label=_prediction_error_label(node_id),
                temporal=make_temporal(observed_at=now),
                provenance=SubstrateProvenanceV1(
                    authority="local_inferred",
                    source_kind="substrate_prediction_error",
                    source_channel="substrate.runtime",
                    producer="substrate_runtime_worker",
                    tier_rank=2,
                ),
                signals=SubstrateSignalBundleV1(confidence=1.0, salience=salience),
                metadata=metadata,
            )
            store.upsert_node(
                identity_key=f"substrate_prediction_error|{node_id}",
                node=node,
                skip_metadata_keys=_PE_WRITER_SKIPS_TICK_OWNED,
            )
            logger.info(
                "substrate_%s_node_written node_id=%s %s=%.3f reducer_key=%s",
                "signal" if signal_kind else "prediction_error",
                node_id,
                "value" if signal_kind else "error",
                error,
                reducer_key,
            )
            return True
        except Exception:
            logger.warning(
                "substrate_prediction_error_node_upsert_failed node_id=%s",
                node_id,
                exc_info=True,
            )
            return False

    def handle_post_turn_closure(self, closure: HarnessPostTurnClosureV1) -> None:
        """Persist the turn referent for an unresolved harness turn.

        No prediction_error write. ``node:substrate.harness_closure`` (a fixed
        0.65 written here on every unresolved closure, never a measured size)
        was retired 2026-11-11 (retire step 3 of
        docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md).
        Its successor is a turn-level self-bet, not a substrate node.
        """
        if not closure.surprise_unresolved:
            return

        try:
            from .turn_referent_store import persist_turn_referent

            store = self._get_substrate_graph_store(log_label="turn_referent_store_init_failed")
            engine = getattr(store, "engine", None) if store is not None else None
            if engine is None:
                engine = self._get_sql_engine()
            if engine is not None:
                persist_turn_referent(closure, engine=engine)
        except Exception:
            logger.warning(
                "turn_referent_persist_failed corr=%s",
                closure.correlation_id,
                exc_info=True,
            )

    def _dynamics_tick(self) -> None:
        """Periodic pacemaker for the graph substrate (closes PR #766 rung-1 gap).

        Runs SubstrateDynamicsEngine.tick() against the same durable store
        _write_prediction_error_node writes to, so pressure seeded from
        metadata['prediction_error'] actually propagates instead of sitting
        inert. Default-on (sole activation-decay writer since 2026-10-06),
        fail-open: never raises out of a tick.
        """
        if not self._settings.enable_dynamics_tick:
            return

        store = self._get_substrate_graph_store(
            log_label="substrate_dynamics_store_init_failed"
        )
        if store is None:
            return

        try:
            from orion.substrate.dynamics import SubstrateDynamicsEngine

            engine = SubstrateDynamicsEngine(
                store=store,
                decay_mode=self._settings.dynamics_decay_mode,
                propagation_decay_mode=self._settings.dynamics_propagation_decay_mode,
            )
            result = engine.tick(now=datetime.now(timezone.utc), should_stop=tick_abandoned)
            if result.stopped_early is True:
                logger.warning(
                    "substrate_dynamics_tick_stopped_early activation_updates=%d",
                    len(result.activation_updates),
                )
                return
            logger.info(
                "substrate_dynamics_tick_completed activation_updates=%d "
                "pressure_updates=%d dormancy_transitions=%d activation_cas_skips=%d",
                len(result.activation_updates),
                len(result.pressure_updates),
                len(result.dormancy_transitions),
                result.activation_cas_skips,
            )
            if _graph_read_ok(store, getattr(store, "last_scan_receipt", None)):
                self._graph_loop_runners()[1].mark_progress()
        except Exception:
            logger.exception("substrate_dynamics_tick_failed")

    async def _dynamics_tick_loop(self) -> None:
        interval = float(self._settings.dynamics_tick_interval_sec)
        runner = self._graph_loop_runners()[1]
        while not self._stop.is_set():
            try:
                await runner.run(self._dynamics_tick)
            except Exception:
                logger.exception("substrate_dynamics_tick_loop_failed")
            # Orion embodiment C producer reuses the dynamics cadence (no new
            # timer, real drive source). Gated + fail-open inside _emit_c_intent.
            try:
                await asyncio.wait_for(self._emit_c_intent(), timeout=_LOOP_PUBLISH_TIMEOUT_SEC)
            except Exception:
                logger.exception("substrate_embodiment_c_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _service_ref(self):
        from orion.core.bus.bus_schemas import ServiceRef

        return ServiceRef(
            name=self._settings.service_name,
            version=self._settings.service_version,
            node=self._settings.node_name,
        )

    def _build_c_intent(self) -> Any:
        """Sync core of the C producer: map the cached drive state to one intent.

        Returns an ``EmbodimentIntentV1`` (or ``None``). Fail-open: gated by
        ``embodiment_c_tick_enabled``; returns ``None`` when disabled, when no
        drive state has been observed yet, or when the cached drive state is
        stale — so neither a missing nor a stalled drive source forces movement.
        """
        if not self._settings.embodiment_c_tick_enabled:
            return None
        drive = self._latest_drive_state
        if drive is None:
            return None
        observed_at = self._latest_drive_state_at
        if observed_at is not None:
            if observed_at.tzinfo is None:
                observed_at = observed_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - observed_at).total_seconds()
            if age > _DRIVE_STATE_MAX_AGE_SEC:
                logger.info(
                    "substrate_embodiment_c_intent_skipped_stale age_sec=%.1f", age
                )
                return None
        from orion.embodiment.drive_map import map_drive_state_to_intent

        return map_drive_state_to_intent(
            drive,
            correlation_id=f"substrate-c-tick:{uuid4().hex[:12]}",
            in_conversation=False,
        )

    async def _emit_c_intent(self) -> None:
        """Publish at most one involuntary embodiment intent per dynamics tick.

        Gated + fail-open: builds the intent from the latest cached drive state
        and publishes it as an ``embodiment.intent.v1`` envelope. Never raises.
        """
        if self._bus is None:
            return
        try:
            intent = self._build_c_intent()
        except Exception:
            logger.exception("substrate_embodiment_c_intent_build_failed")
            return
        if intent is None:
            return
        try:
            from orion.core.bus.bus_schemas import BaseEnvelope
            from orion.core.bus.resilience import publish_with_reconnect
            from orion.schemas.embodiment import EMBODIMENT_INTENT_KIND

            env = BaseEnvelope(
                kind=EMBODIMENT_INTENT_KIND,
                source=self._service_ref(),
                correlation_id=uuid4(),
                payload=intent.model_dump(mode="json"),
            )
            await publish_with_reconnect(
                self._bus,
                self._settings.embodiment_channel_intent,
                env,
                log_label="substrate_embodiment_intent",
            )
            logger.info(
                "substrate_embodiment_c_intent_published kind=%s source=%s reason=%s",
                intent.kind,
                intent.source,
                intent.reason,
            )
        except Exception:
            logger.exception("substrate_embodiment_c_intent_publish_failed")

    async def _drive_state_listener_loop(self) -> None:
        """Subscribe to the drive-state channel and cache the latest DriveStateV1.

        Mirrors the post-turn-closure decode pattern. Gated at task-creation by
        ``embodiment_c_tick_enabled``; fail-open on decode/validate errors.
        """
        await run_subscription(
            self._bus,
            self._settings.drives_state_channel,
            self._cache_drive_state_message,
            stop_event=self._stop,
            name="substrate_embodiment_drive_listener",
        )

    def _cache_drive_state_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_embodiment_drive_state_decode_failed: %s", decoded.error)
            return
        try:
            drive = DriveStateV1.model_validate(decoded.envelope.payload or {})
        except ValueError as exc:
            logger.error("substrate_embodiment_drive_state_invalid err=%s", exc)
            return
        self._latest_drive_state = drive
        self._latest_drive_state_at = datetime.now(timezone.utc)

    async def _cabinet_ambient_spike_listener_loop(self) -> None:
        """Subscribe to sustained cabinet ambient audio spikes for cognition."""
        await run_subscription(
            self._bus,
            self._settings.cabinet_ambient_spike_channel,
            self._handle_cabinet_ambient_spike_message,
            stop_event=self._stop,
            name="substrate_cabinet_ambient_spike_listener",
        )

    async def _handle_cabinet_ambient_spike_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_cabinet_ambient_spike_decode_failed: %s", decoded.error)
            return
        try:
            spike = CabinetAmbientSpikeV1.model_validate(decoded.envelope.payload or {})
        except ValueError as exc:
            logger.error("substrate_cabinet_ambient_spike_invalid err=%s", exc)
            return

        if spike.activity < spike.activity_threshold:
            logger.warning(
                "substrate_cabinet_ambient_spike_below_threshold node=%s activity=%.3f threshold=%.3f",
                spike.node,
                spike.activity,
                spike.activity_threshold,
            )
            return

        grammar_events = build_cabinet_ambient_spike_grammar_events(spike)

        def _apply_bump() -> None:
            clock = spike.timestamp
            projection = self._store.load_node_biometrics(NODE_BIOMETRICS_PROJECTION_ID)
            if projection is None:
                projection = _empty_node_bio(clock)
            updated, receipt = apply_cabinet_ambient_spike_bump(
                projection=projection,
                spike=spike,
                catalog=self._catalog,
                grammar_events=grammar_events,
                now=clock,
            )
            self._store.save_node_biometrics(updated)
            self._store.save_receipt(receipt)

        await asyncio.to_thread(_apply_bump)

        for event in grammar_events:
            await publish_grammar_event(
                self._bus,
                event,
                source_name=self._settings.service_name,
                channel=self._settings.grammar_event_channel,
            )

        logger.info(
            "substrate_cabinet_ambient_spike_consumed node=%s activity=%.3f spike_id=%s",
            spike.node,
            spike.activity,
            spike.spike_id,
        )

    async def _codebase_delta_listener_loop(self) -> None:
        """Subscribe to the codebase-mass domain's bus channel and score+write
        each real event (docs/superpowers/specs/2026-07-30-codebase-mass-
        signal-design.md, "Producer + consumer patch design").

        Mirrors `_drive_state_listener_loop`'s subscribe shape, but
        does real work per message rather than caching a value: reads the
        persisted `CodebaseMassBaseline` (own dedicated table, see
        `store.get_latest_codebase_mass_baseline()`'s own docstring for why
        this domain can't reuse `_write_prediction_error_node()`'s node
        metadata the way it was first proposed), reconstructs whichever one
        of git/pr_lifecycle/graph the event carries, scores it via
        `codebase_prediction_error()`, writes the score to
        `node:substrate.codebase` via the same shared
        `_write_prediction_error_node()` writer every other domain uses, and
        persists the updated baseline for the next tick. This service still
        does zero external I/O of its own for this domain -- all git/GitHub/
        graphify access lives in `orion-cocreation-signals`, the producer of
        this channel.
        """
        await run_subscription(
            self._bus,
            self._settings.codebase_delta_channel,
            lambda msg: asyncio.to_thread(self._handle_codebase_delta_message, msg),
            stop_event=self._stop,
            name="substrate_codebase_delta_listener",
        )

    def _handle_codebase_delta_message(self, raw_msg: dict[str, Any]) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_codebase_delta_decode_failed: %s", decoded.error)
            return
        try:
            event = CodebaseDeltaV1.model_validate(decoded.envelope.payload or {})
        except ValueError as exc:
            logger.error("substrate_codebase_delta_invalid err=%s", exc)
            return

        git_delta = pr_delta = graph_delta = None
        if event.domain == "git" and event.git is not None:
            g = event.git
            git_delta = GitChurnDelta(
                prev_sha=g.prev_sha, head_sha=g.head_sha, commit_count=g.commit_count,
                files_added=g.files_added, files_deleted=g.files_deleted,
                files_modified=g.files_modified, lines_added=g.lines_added,
                lines_removed=g.lines_removed,
            )
        elif event.domain == "pr_lifecycle" and event.pr_lifecycle is not None:
            p = event.pr_lifecycle
            pr_delta = PrLifecycleDelta(
                since=p.since, until=p.until, submitted_count=p.submitted_count,
                merged_count=p.merged_count, closed_without_merge_count=p.closed_without_merge_count,
                submitted_numbers=tuple(p.submitted_numbers), merged_numbers=tuple(p.merged_numbers),
                closed_without_merge_numbers=tuple(p.closed_without_merge_numbers),
                possibly_truncated=p.possibly_truncated,
            )
        elif event.domain == "graph" and event.graph is not None:
            gr = event.graph
            graph_delta = GraphStructuralDelta(
                node_count_delta=gr.node_count_delta, edge_count_delta=gr.edge_count_delta,
                community_count_delta=gr.community_count_delta,
                god_node_jaccard_similarity=gr.god_node_jaccard_similarity,
                god_nodes_entered=tuple(gr.god_nodes_entered) if gr.god_nodes_entered is not None else None,
                god_nodes_exited=tuple(gr.god_nodes_exited) if gr.god_nodes_exited is not None else None,
            )
        else:
            # Schema-illegal given CodebaseDeltaV1's own model_validator (the
            # producer can't construct/publish this shape), but a live
            # consumer must not trust a wire payload just because the
            # producer's own validator would have rejected it -- fail open,
            # not silently proceed with three None deltas (a real
            # codebase_prediction_error() call with nothing populated is a
            # legitimate "no-op tick" elsewhere; here it would misrepresent a
            # decode-time data problem as one).
            logger.error(
                "substrate_codebase_delta_domain_field_mismatch domain=%s", event.domain
            )
            return

        baseline = self._store.get_latest_codebase_mass_baseline()
        result = codebase_prediction_error(
            git_delta=git_delta, pr_delta=pr_delta, graph_delta=graph_delta, baseline=baseline,
        )
        # node:substrate.codebase RETIRED 2026-11-13 (PE suite rebuild): the
        # churn z was never a forecast, yet it won 2.8% of attention frames and
        # seeded 128 curiosity candidates in 7 days. No field receipt and no
        # graph node any more (RETIRED_PREDICTION_ERROR_NODE_IDS). The score
        # stays in this domain's own log for the Hub co-creation tab and the
        # self-study reader, neither of which reads it as prediction error.
        self._store.save_codebase_mass_baseline(
            result.baseline, retention_days=self._settings.codebase_mass_baseline_retention_days,
        )
        # Unconditional raw-event history (docs/superpowers/specs/2026-07-30-
        # codebase-mass-signal-design.md follow-on: real per-tick payload for
        # a future Hub "cocreation signals" analytics tab). Not gated on
        # score > 0.0 -- this is meant to be a complete history.
        self._store.save_codebase_delta_log(
            event, score=result.score,
            retention_days=self._settings.codebase_delta_log_retention_days,
        )
        logger.info(
            "substrate_codebase_delta_scored domain=%s score=%.3f",
            event.domain, result.score,
        )

    async def _perception_ingest_loop(self) -> None:
        """Subscribe to town perception and fold it into the substrate graph.

        Gated at task-creation by ``embodiment_perception_substrate_enabled``;
        fail-open on decode/validate/store errors.
        """
        await run_subscription(
            self._bus,
            self._settings.embodiment_channel_perception,
            lambda msg: asyncio.to_thread(self._ingest_perception_message, msg),
            stop_event=self._stop,
            name="substrate_embodiment_perception_ingest",
        )

    def _ingest_perception_message(self, raw_msg: dict[str, Any]) -> None:
        # Defense-in-depth gate (the loop is only spawned when enabled, but keep
        # the flag check here too, mirroring the C-hook and self-state consumers).
        if not self._settings.embodiment_perception_substrate_enabled:
            return
        from orion.schemas.embodiment import WorldPerceptionV1
        from orion.substrate.relational.adapters import map_town_perception_to_substrate

        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_embodiment_perception_decode_failed: %s", decoded.error)
            return
        try:
            perception = WorldPerceptionV1.model_validate(decoded.envelope.payload or {})
        except ValueError as exc:
            logger.error("substrate_embodiment_perception_invalid err=%s", exc)
            return

        record = map_town_perception_to_substrate({"perception": perception})
        if record is None or not record.nodes:
            return

        store = self._get_substrate_graph_store(
            log_label="substrate_embodiment_perception_store_init_failed"
        )
        if store is None:
            logger.warning("substrate_embodiment_perception_skipped_no_store")
            return

        written = 0
        for node in record.nodes:
            player_id = str(node.metadata.get("player_id") or node.label)
            try:
                store.upsert_node(
                    identity_key=f"town_perception|{player_id}",
                    node=node,
                )
                written += 1
            except Exception:
                logger.warning(
                    "substrate_embodiment_perception_node_upsert_failed player=%s",
                    player_id,
                    exc_info=True,
                )
        logger.info(
            "substrate_embodiment_perception_ingested nodes=%d player_id=%s",
            written,
            perception.player_id,
        )

    def _episodic_tick(self) -> None:
        """Rung 4: roll the last *completed* receipt window into an episode.

        Windows are clock-aligned to episodic_window_seconds, so every tick
        inside the same period sees the same completed window and the same
        receipt set — the derived episode_id is stable and the insert is
        idempotent (ON CONFLICT DO NOTHING). Output is proposal-marked and
        never mutates accepted truth. Default-off, fail-open.
        """
        s = self._settings
        if not s.enable_episodic_tick:
            return
        try:
            from datetime import timedelta

            from orion.substrate.episodic_consolidation import (
                EpisodicConsolidationEvaluator,
            )

            window = max(1, int(s.episodic_window_seconds))
            now = datetime.now(timezone.utc)
            end = datetime.fromtimestamp(
                (int(now.timestamp()) // window) * window, tz=timezone.utc
            )
            start = end - timedelta(seconds=window)
            cap = max(1, int(s.episodic_max_receipts))
            # Fetch past the cap so the evaluator can flag truncation honestly.
            receipts = self._store.fetch_receipts_between(
                start=start, end=end, limit=max(cap * 4, 256)
            )
            evaluator = EpisodicConsolidationEvaluator(
                window_seconds=window, max_receipts_per_episode=cap
            )
            episode = evaluator.consolidate(receipts=receipts, window_end=end)
            if episode is None:
                return
            inserted = self._store.save_episode_summary(episode)
            pruned = self._store.prune_episode_summaries(
                older_than=now - timedelta(days=float(s.episodic_retention_days))
            )
            logger.info(
                "substrate_episodic_tick_completed episode_id=%s receipts=%d "
                "inserted=%s pruned=%d",
                episode.episode_id,
                episode.receipt_count_total,
                inserted,
                pruned,
            )
        except Exception:
            logger.exception("substrate_episodic_tick_failed")

    def _attention_broadcast_tick(self) -> None:
        """Rung 3: run the workspace competition over the substrate graph.

        High-pressure nodes (dynamic_pressure from rung 1, prediction_error,
        and the belief-derived nodes the rung-2 lanes materialize) compete via
        the same select_actions policy the chat frame uses; the winning
        coalition is persisted as a single-row projection other organs can
        query. No action is taken from the broadcast. Default-off, fail-open.
        """
        s = self._settings
        if not s.enable_attention_broadcast:
            return

        store = self._get_substrate_graph_store(
            log_label="substrate_attention_broadcast_store_init_failed"
        )
        if store is None:
            return

        winner_stored = "unconfirmed"  # the write may have failed, and then the winner never stood
        acted_unlogged: str | None = None  # what the reactions and feeling switches did, while no contest row says it
        try:
            from orion.substrate.attention_broadcast import (
                broadcast_projection_from_frame,
                build_substrate_attention_frame,
            )

            state = store.snapshot()
            if tick_abandoned():
                return
            graph_ok = _graph_read_ok(store, getattr(state, "scan_receipt", None))
            tick_now = datetime.now(timezone.utc)
            magnitudes = None
            if s.pe_history_enabled:
                try:
                    magnitudes = self._prediction_error_magnitudes(
                        nodes=list(state.nodes.values()), now=tick_now
                    )
                except Exception:
                    # Fail-open: a history/magnitude fault must never cost the
                    # broadcast itself -- loops just carry magnitude=None.
                    logger.exception("substrate_pe_history_tick_failed")
                    magnitudes = None
            world_first = bool(getattr(s, "attention_world_first_enabled", False))
            mind_joins = world_first and self._mind_joins_may_act(contest_is_logged=graph_ok)
            self._contest_row_missing = True  # until this tick's row is stored: a tick that fails or is abandoned leaves none
            external = self._world_first_external_candidates(tick_now) if world_first else None
            if mind_joins and bool(getattr(s, "attention_reactions_enabled", False)):
                external = [*external, self._reaction_candidate(tick_now)]
            frame = build_substrate_attention_frame(
                nodes=list(state.nodes.values()),
                min_salience=float(s.attention_broadcast_min_salience),
                now=tick_now,
                magnitude_by_node_id=magnitudes,
                world_first=world_first,
                external_candidates=external,
                rank_percentile_by_node_id=(
                    getattr(self, "_pe_rank_percentiles", None) if magnitudes else None
                ),
                event_decay=bool(getattr(s, "attention_event_decay_enabled", True)),
                # Each node's in-memory 7-day readings: a continuous body node
                # competes only when its high has lasted (spec 2026-10-16).
                pe_history_by_node_id=(
                    getattr(self, "_pe_history_cache", None) if magnitudes else None
                ),
                sustain=bool(getattr(s, "attention_sustained_body_enabled", True)),
                feeling=self._feeling_for_attention(tick_now) if mind_joins else None,
            )
            if world_first and self._mind_joins_held:
                frame.debug["world_first"]["mind_joins_held"] = self._mind_joins_held
            projection = broadcast_projection_from_frame(frame)
            acted = self._mind_joins_trace(frame) if mind_joins else None  # None: held, or both switches off
            if tick_abandoned():
                # The loop gave up on this tick and a newer one may have run. An
                # old win must not reset hunger or count as a win either.
                return
            if world_first:
                # Hunger resets only when attention actually went to play: the SELECTED loop carries
                # world:play (the ranking's top can still lose to a goal loop or "none").
                attended_refs = list(getattr(projection, "attended_node_ids", None) or [])
                self._note_world_play_winner(
                    "world:play" if "world:play" in attended_refs else None, tick_now,
                    sitting_id=next((r.removeprefix("retro_sitting:") for r in attended_refs
                                     if str(r).startswith("retro_sitting:")), None),
                )
                self._note_reaction_winner(attended_refs)
            try:
                from orion.substrate.street_attention import STREET_NODE_ID

                attended = list(getattr(projection, "attended_node_ids", None) or [])
                if STREET_NODE_ID in attended:
                    self._street_state().bump("attention_wins_total")
                    logger.info(
                        "substrate_street_attention_won loop=%s",
                        projection.selected_open_loop_id,
                    )
                from orion.schemas.attention_candidate import ROOM_ARRIVAL_NODE_ID

                if ROOM_ARRIVAL_NODE_ID in attended:
                    self._room_state().bump("attention_wins_total")
                    logger.info(
                        "substrate_room_attention_won loop=%s",
                        projection.selected_open_loop_id,
                    )
                    if bool(getattr(s, "room_arrival_look_enabled", True)) and self._bus is not None:
                        asyncio.create_task(self._maybe_trigger_room_arrival_look())
            except Exception:  # noqa: BLE001 -- a counter must not cost the broadcast
                logger.debug("substrate_street_win_count_failed", exc_info=True)
            feeling_won = None
            try:
                feeling_won = self._name_the_feeling_that_won(projection, tick_now)
            except Exception:  # noqa: BLE001 -- a name must not cost the broadcast
                logger.exception("substrate_feeling_won_name_failed")
            include_hold = False
            if bool(getattr(s, "attention_world_body_enabled", True)):
                try:
                    include_hold = self._apply_cached_world_body_hold(projection, now=tick_now)
                except Exception:
                    logger.exception("substrate_world_body_hold_failed")
                    projection.held_open_loop_id = None
                    projection.held_node_ids = []
                    projection.held_since = None
                    include_hold = False
            if tick_abandoned():
                return
            acted_unlogged = acted  # from here the winner may stand, and it has no contest row yet
            stored = self._store.save_attention_broadcast(
                projection, include_world_body_hold=include_hold
            )
            winner_stored = "no" if stored is False else "yes"  # no: a newer winner was already there
            if stored is not False and graph_ok:
                # Neither a skipped older write nor a round on an old graph copy
                # is progress: the contest would look alive while it is frozen.
                self._graph_loop_runners()[0].mark_progress()
            if tick_abandoned():
                return
            try:
                self._store.save_coalition_dwell(projection)
            except Exception:
                logger.exception("substrate_coalition_dwell_persist_failed")
            if tick_abandoned():
                return
            if graph_ok:
                try:
                    self._store.save_attention_broadcast_history(
                        projection,
                        retention_hours=s.attention_broadcast_log_retention_hours,
                        include_world_body_hold=include_hold,
                    )
                    self._contest_row_missing = False
                    acted_unlogged = None
                    if feeling_won is not None and stored is not False:
                        self._hand_on_the_feeling_that_won(feeling_won, tick_now)
                except Exception:
                    logger.exception("substrate_attention_broadcast_history_persist_failed")
            else:
                # The row cannot say it came from an old copy (issue #5128), and Orion
                # reads this table as their own attention. A gap is the honest record.
                logger.warning("substrate_attention_broadcast_history_skipped reason=old_graph_copy")
            logger.info(
                "substrate_attention_broadcast_completed selected=%s loop=%s "
                "open_loops=%d",
                projection.selected_action_type,
                projection.selected_open_loop_id,
                len(frame.open_loops),
            )
            if tick_abandoned():
                return
            if s.enable_attention_self_model_tick:
                try:
                    self._attention_self_model_tick(state=state, broadcast=projection)
                except Exception:
                    logger.exception("substrate_attention_self_model_tick_failed")
            if tick_abandoned():
                return
            if s.enable_system_one_appraisal:
                try:
                    self._system_one_appraisal_tick(broadcast=projection)
                except Exception:
                    # Shadow-only and fail-open: Kev unavailability must never
                    # impair the existing workspace/attention tick.
                    logger.exception("substrate_system_one_appraisal_tick_failed")
        except Exception:
            logger.exception("substrate_attention_broadcast_failed")
        finally:
            if acted_unlogged:
                logger.error("substrate_attention_switches_acted_without_row winner_stored=%s %s", winner_stored, acted_unlogged)

    def _apply_cached_world_body_hold(self, projection: Any, *, now: datetime) -> bool:
        """Copy a live car session onto the projection. Does not edit the contest.

        Returns False when this worker has no body-state cache, so a half-built
        test object does not write the keys. The lock covers the read and the
        stored hold together: a session that ends during the decision cannot
        be written back as still live.
        """
        from orion.substrate.world_body_hold import apply_world_body_hold, resolve_world_body_hold

        lock = getattr(self, "_world_body_lock", None)
        if lock is None:
            return False
        with lock:
            hold = resolve_world_body_hold(
                previous=self._world_body_hold,
                state=self._world_body_state,
                now=now,
                last_received_at=self._world_body_received_at,
            )
            self._world_body_hold = hold
        apply_world_body_hold(projection, hold)
        return True

    def ingest_world_body_state(self, payload: Any, *, received_at: datetime | None = None) -> bool:
        """Keep the newest body state. A bad payload does not clear the last good one."""
        from pydantic import ValidationError

        from orion.embodiment import physical_body_freshness as freshness
        from orion.schemas.physical_body import PhysicalBodyStateV1

        try:
            state = PhysicalBodyStateV1.model_validate(payload)
        except (ValidationError, TypeError, ValueError):
            logger.warning("substrate_world_body_state_invalid")
            return False
        when = received_at or datetime.now(timezone.utc)
        with self._world_body_lock:
            if freshness.newer(self._world_body_state, state):
                self._world_body_state = state
                self._world_body_received_at = when
        return True

    async def _world_body_state_listener_loop(self) -> None:
        from orion.substrate.world_body_hold import PHYSICAL_BODY_STATE_CHANNEL

        await run_subscription(
            self._bus,
            PHYSICAL_BODY_STATE_CHANNEL,
            self._handle_world_body_state_message,
            stop_event=self._stop,
            name="substrate_world_body_state_listener",
        )

    async def _handle_world_body_state_message(self, raw_msg: dict[str, Any]) -> None:
        if self._bus is None:
            return
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("substrate_world_body_state_decode_failed: %s", decoded.error)
            return
        self.ingest_world_body_state(getattr(decoded.envelope, "payload", None))

    def _world_first_external_candidates(self, now: datetime) -> list[Any]:
        """World sources that are not graph nodes (spec 2026-10-07 section A):
        chat activity, Juniper's turns in the last 15 min against the same
        count over her last 7 days. A failed read is an ABSENT candidate,
        never a calm one. (Camera surprise competes as the
        ``node:substrate.perception`` graph node.)"""
        from orion.attention.world_first import (
            CHAT_RATE_WINDOW,
            READING_RATE_WINDOW,
            chat_candidate,
            reading_candidate,
        )
        from orion.substrate.prediction_error_magnitude import WINDOW_7D

        try:
            turns = self._store.fetch_chat_turn_times(since=now - WINDOW_7D - CHAT_RATE_WINDOW)
        except Exception as exc:  # noqa: BLE001 -- absent, not calm
            logger.warning("substrate_world_first_chat_read_failed err=%s", exc)
            turns = None
        latest = None
        # Evidence only (Juniper's latest message for reverie), read only when a
        # turn is in the counting window: a failed read costs the excerpt, never
        # the candidate. The text is never logged.
        try:
            if turns and any(t > now - CHAT_RATE_WINDOW for t in turns):
                latest = self._store.fetch_latest_chat_turn(since=now - CHAT_RATE_WINDOW)
        except Exception as exc:  # noqa: BLE001
            logger.warning("substrate_world_first_chat_latest_read_failed err=%s", type(exc).__name__)
            latest = None
        candidates = [chat_candidate(turns, now=now, latest_turn=latest)]
        if bool(getattr(self._settings, "attention_world_hub_enabled", True)):
            candidates.append(self._world_hub_candidate(now))
        if bool(getattr(self._settings, "attention_world_play_enabled", False)):
            candidates.append(self._world_play_candidate(now))
        if not bool(getattr(self._settings, "attention_world_reading_enabled", False)):
            return candidates

        cache_at = getattr(self, "_world_reading_link_events_cache_at", None)
        cached = getattr(self, "_world_reading_link_events_cache", None)
        if cache_at is not None and now - cache_at < timedelta(minutes=1):
            events = cached
        else:
            try:
                events = self._store.fetch_accepted_reading_link_events(
                    since=now - WINDOW_7D - READING_RATE_WINDOW
                )
                events = list(events)
                self._world_reading_link_events_cache = events
                self._world_reading_link_events_cache_at = now
            except Exception as exc:  # noqa: BLE001 -- absent, not calm
                logger.warning("substrate_world_first_reading_read_failed err=%s", exc)
                events = None
                self._world_reading_link_events_cache = None
                self._world_reading_link_events_cache_at = now
        candidates.append(reading_candidate(events, now=now))
        return candidates

    # Mind design step 5 and step 6 (orion/attention/reactions.py, orion/feeling/shift.py). Both off by default. Both read
    # rows that other services wrote, at most once a minute. A failed read is kept for that minute too.
    _MIND_JOIN_CACHE = timedelta(minutes=1)
    _mind_joins_held: str | None = None  # why this tick's switches did not act; None: they did, or both are off

    def _mind_joins_may_act(self, *, contest_is_logged: bool) -> bool:
        """Neither switch goes on changing who wins while no contest row is stored: nobody could trace a reaction or judge the feeling
        (24 Dec 2026: 11 hours without a row, issue #5919). No row is written on an old graph copy, which is known beforehand. A new
        process does not know what the last one left, so its first tick is held too. Any other missing row is known only afterwards, so
        there one tick can act first. A row is still tried each tick, so this ends by itself. A held tick says why in its own row."""
        self._mind_joins_held = None
        on = self._mind_joins_on()
        if not on:
            return True
        missing = getattr(self, "_contest_row_missing", None)  # None: this process has not finished a tick yet
        why = ("old_graph_copy" if not contest_is_logged else "first_tick_of_this_process" if missing is None
               else "last_tick_left_no_row" if missing else None)
        self._mind_joins_held = why
        if why:
            logger.error("substrate_attention_switches_held switches=%s reason=no_contest_row cause=%s", ",".join(on), why)
        return why is None

    def _mind_joins_on(self) -> list[str]:
        return [name for name in ("attention_reactions_enabled", "arousal_spell_attention_enabled")
                if bool(getattr(self._settings, name, False))]

    def _mind_joins_trace(self, frame: Any) -> str | None:
        """What the two switches did in this contest, in one line. It is logged only when the tick leaves no contest row: with a row,
        ``frame.debug`` says it. None: both are off."""
        on = self._mind_joins_on()
        if not on:
            return None
        contest = frame.debug["world_first"]
        felt = contest.get("feeling") or {}
        lane = next((c for c in contest.get("candidates") or () if c.get("source_id") == "thought:reaction"), None)
        reaction = ("off" if "attention_reactions_enabled" not in on else "not_in_contest" if lane is None else "unread" if lane.get("absent")
                    else getattr(self, "_last_reaction", None) or "none")
        return (f"switches={','.join(on)} winner={contest.get('winner')} feeling_on={felt.get('on')} level={felt.get('level')} "
                f"winner_without={felt.get('winner_without')} held={','.join(felt.get('held') or ()) or 'none'} reaction={reaction} "
                f"why={felt.get('why')!r}")

    def _mind_join_rows(self, name: str, now: datetime, read: Any) -> Any:
        cache = self.__dict__.setdefault("_mind_join_cache", {})
        at, rows = cache.get(name, (None, None))
        if at is None or not timedelta(0) <= now - at < self._MIND_JOIN_CACHE:
            try:
                rows = read()
            except Exception as exc:  # noqa: BLE001 -- unread, which is not the same as nothing there
                logger.warning("substrate_%s_read_failed err=%s", name, type(exc).__name__)
                rows = None
            cache[name] = (now, rows)
        return rows

    def _reaction_candidate(self, now: datetime) -> Any:
        from orion.attention.reactions import reaction_candidate

        won = self.__dict__.setdefault("_reactions_won", deque(maxlen=200))
        found = self._mind_join_rows("reactions", now, lambda: self._store.fetch_reactions(now=now))
        if found is not None and (len(found.found), found.left_out) != getattr(self, "_reactions_said", None):
            self._reactions_said = (len(found.found), found.left_out)  # said when it changes, so a silent lane shows its reason
            logger.info("substrate_reactions_read found=%d left_out=%s read=%s", len(found.found), found.left_out, found.read)
        candidate = reaction_candidate(found, now=now, won=won)
        self._last_reaction = (candidate.evidence or {}).get("reaction_ref")
        return candidate

    def _note_reaction_winner(self, attended_refs: list[Any]) -> None:
        """A reaction wins once. This memory is for the first minute; after a restart the attention rows say what won (WON_SQL)."""
        from orion.attention.reactions import REACTION_SOURCE_ID

        ref = getattr(self, "_last_reaction", None)
        if ref and REACTION_SOURCE_ID in attended_refs:
            self._reactions_won.append(ref)
            logger.info("substrate_reaction_won reaction=%s", ref)

    def _feeling_for_attention(self, now: datetime) -> Any:
        """None: the switch is off, and the contest never hears of it."""
        if not bool(getattr(self._settings, "arousal_spell_attention_enabled", False)):
            return None
        from orion.feeling.shift import FeelingNow, feeling_now

        _, view = self._read_regulation_reading(now)
        rows = self._mind_join_rows("arousal_spells", now, lambda: self._store.fetch_arousal_spell_rows(now=now))
        if rows is None:
            return FeelingNow(None, "the stored arousal spells could not be read")
        return feeling_now(rows, live_level=view.level if view.known else None, now=now)

    # world:play (game company patch 4): the sitting table, the open sitting's watch and newest note, read
    # at most every 30 s (the field of play moves on minutes; a note goes stale after 180 s).
    _WORLD_PLAY_CACHE_SEC = 30.0
    _WORLD_PLAY_LOG_TAG = "substrate"

    def _world_hub_candidate(self, now: datetime) -> Any:
        from orion.attention.world_first import hub_candidate

        try:
            last_browse_at, browse_path, absent = self._store.fetch_hub_browse_inputs()
        except Exception as exc:  # noqa: BLE001
            logger.warning("substrate_world_first_hub_read_failed err=%s", type(exc).__name__)
            last_browse_at, browse_path, absent = None, None, f"hub browse unreadable ({type(exc).__name__})"
        return hub_candidate(
            last_browse_at,
            now=now,
            browse_path=browse_path,
            absent_reason=absent,
        )

    def _world_play_candidate(self, now: datetime) -> Any:
        from orion.attention.world_first import open_play_sitting, play_candidate

        cache_at = getattr(self, "_world_play_cache_at", None)
        cached = getattr(self, "_world_play_cache", None)
        if cache_at is not None and cached is not None and 0 <= (now - cache_at).total_seconds() < self._WORLD_PLAY_CACHE_SEC:
            sittings, watch, absent = cached
        else:
            try:
                sittings, watch, absent = self._store.fetch_play_inputs(now=now)
            except Exception as exc:  # noqa: BLE001 -- absent, not calm
                logger.warning("substrate_world_first_play_read_failed err=%s", type(exc).__name__)
                sittings, watch, absent = None, None, f"retro_sitting unreadable ({type(exc).__name__})"
            self._world_play_cache, self._world_play_cache_at = (sittings, watch, absent), now
        # Hunger (2026-11-25): this contest's own clock of when attention last went to play, per sitting.
        hunger = bool(getattr(self._settings, "attention_world_play_hunger_enabled", True))
        clock = self._world_play_hunger_clock()
        sitting = open_play_sitting(sittings, now=now) if sittings else None
        cand = play_candidate(
            sittings, now=now, watch=watch, absent_reason=absent, hunger=hunger,
            last_won_at=clock.last_won_at(sitting.sitting_id if sitting is not None else None),
        )
        self._world_play_last_candidate = cand
        return cand

    def _world_play_hunger_clock(self):
        from orion.attention.world_first import PlayHungerClock

        clock = getattr(self, "_world_play_clock", None)
        if clock is None:
            clock = self._world_play_clock = PlayHungerClock()
        return clock

    def _note_world_play_winner(
        self, winner_source_id: str | None, now: datetime, *, sitting_id: str | None = None
    ) -> None:
        """A play win resets that sitting's hunger in this contest. Never raises."""
        try:
            from orion.attention.world_first import play_sitting_id

            sid = sitting_id or play_sitting_id(getattr(self, "_world_play_last_candidate", None))
            if self._world_play_hunger_clock().note_winner(winner_source_id, sid, now=now):
                logger.debug("%s_world_play_won sitting=%s", self._WORLD_PLAY_LOG_TAG, sid)
        except Exception:  # noqa: BLE001 -- a hunger record must not cost the tick
            logger.debug("world_play_winner_note_failed", exc_info=True)

    # Prediction-error magnitude history (spec 2026-10-02, step 1). In-memory
    # per-node window seeded once from Postgres, so the 7-day percentiles do
    # not re-read ~200k rows every ~35 s tick. Instance attrs are read with
    # getattr() because tests build the worker via __new__.
    # node:prediction.* (forecast surprise, orion/substrate/prediction_surprise.py, 2026-11-11) is
    # recorded too: the attention contests, self-readings and the episode history all rank a node
    # against this table.
    _PE_HISTORY_NODE_PREFIX = ("node:substrate.", "node:prediction.")
    _PE_HISTORY_PRUNE_INTERVAL = timedelta(hours=1)
    _PE_HISTORY_SEED_RETRY = timedelta(minutes=5)
    # A reading stamped further ahead than this is treated as producer clock
    # skew and not recorded: it would otherwise pin last_observed in the
    # future and silently drop every correct reading until the clock caught up.
    _PE_HISTORY_MAX_FUTURE_SKEW = timedelta(minutes=5)
    # Failed signal-history rows kept for retry (PR #3781 Patch 1). ~5 rows per ~35 s tick, so
    # 500 rows covers about an hour of a missing table; older rows are left to the backfill.
    _SIGNAL_HISTORY_PENDING_MAX = 500

    def _write_signal_history(
        self,
        samples: list[tuple[str, datetime, float]],
        scales: dict[tuple[str, datetime], str] | None = None,
    ) -> list[Any] | None:
        """Write the signal nodes' readings into substrate_node_signal_history.

        A moved node (the alarms since PE retire Patch 2, the cameras since Patch 3) lives ONLY
        here; every signal node is moved now, so there is no flag. Fails open (a missing table
        logs, never costs the tick). A failed write is kept (newest _SIGNAL_HISTORY_PENDING_MAX
        rows, deduped on (node_id, observed_at)) and retried with the next write. Returns the
        rows that landed (this call's and any retried pending ones, so the caller can put a
        retried alarm reading into its window too), or None when the write failed.

        Each row carries its ``scale`` (``scales``: (node_id, observed_at) -> the camera node's
        ``signal_scale``; 'v1' when absent, i.e. every alarm row)."""
        from orion.substrate.signal_history import is_moved_signal_node, signal_samples

        rows: list[Any] = list(getattr(self, "_signal_history_pending", None) or [])
        try:
            rows += [r for r in signal_samples(samples, scales) if is_moved_signal_node(r[0])]
            # A failed alarm row is re-sampled next tick (its observed_at did not advance), so
            # dedupe: the cap must hold distinct readings, not copies of one.
            rows = list({(r[0], r[1]): r for r in rows}.values())
            if not rows:
                return []
            self._store.save_signal_history_samples(rows)
            # Only what this call wrote: a late write must not drop rows a newer round queued.
            written = {(r[0], r[1]) for r in rows}
            self._signal_history_pending = [
                r for r in getattr(self, "_signal_history_pending", None) or []
                if (r[0], r[1]) not in written
            ]
            return rows
        except Exception as exc:
            self._signal_history_pending = rows[-self._SIGNAL_HISTORY_PENDING_MAX:]
            logger.warning(
                "substrate_signal_history_write_failed rows=%d pending=%d err=%s",
                len(rows), len(self._signal_history_pending), exc,
            )
            return None

    @staticmethod
    def _node_prediction_error_reading(node: Any) -> tuple[float, datetime] | None:
        """(value, observed_at) for a node, or None if unusable. The value is
        ``prediction_error``, or ``signal_value`` for a moved alarm (PE retire Patch 2).

        A placeholder written for missing input (camera stale/warming/no frame,
        ``prediction_error_missing_reason``) is unusable: it is not recorded in
        the history and has no magnitude. Missing is a gap, never a 0.0."""
        from orion.substrate.prediction_error_freshness import missing_input_reason

        from orion.substrate.signal_history import node_signal_value

        if missing_input_reason(node) is not None:
            return None
        metadata = getattr(node, "metadata", None) or {}
        # A moved alarm's value is signal_value; its stale prediction_error key is never read.
        raw = node_signal_value(getattr(node, "node_id", None), metadata)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        observed_at = getattr(getattr(node, "temporal", None), "observed_at", None)
        if not isinstance(observed_at, datetime):
            return None
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
        return value, observed_at

    def _prediction_error_magnitudes(
        self, *, nodes: list[Any], now: datetime
    ) -> dict[str, Any] | None:
        """Record new readings, prune, and compute each node's magnitude.

        A node adds a history row only when its observed_at moved past the
        last recorded sample -- a stale node (a carried-forward reading that
        nothing rewrote for hours) must not fill its own history with copies of itself, which
        would drag its percentiles toward the stale value. Returns None (no
        magnitudes attached this tick) when the seed read fails, e.g. the
        migration has not been applied yet.
        """
        from orion.substrate.prediction_error_magnitude import (
            WINDOW_7D,
            compute_prediction_error_magnitude,
        )

        s = self._settings
        cache: dict[str, deque] | None = getattr(self, "_pe_history_cache", None)
        if cache is None:
            # Back off after a failed seed (e.g. flag on before the migration):
            # do not re-run a 7-day read and log a traceback every ~35 s tick.
            failed_at = getattr(self, "_pe_history_seed_failed_at", None)
            if failed_at is not None and now - failed_at < self._PE_HISTORY_SEED_RETRY:
                return None
            try:
                rows = self._store.fetch_prediction_error_history(since=now - WINDOW_7D)
            except Exception as exc:
                if failed_at is None:
                    logger.exception("substrate_pe_history_seed_failed")
                else:
                    logger.warning("substrate_pe_history_seed_failed err=%s", exc)
                if not tick_abandoned():
                    self._pe_history_seed_failed_at = now
                return None
            if tick_abandoned():
                # A newer round may have loaded and extended the window already.
                return None
            self._pe_history_seed_failed_at = None
            cache = {}
            for node_id, observed_at, value in rows:
                if is_retired_prediction_error_node(node_id):
                    continue
                if observed_at.tzinfo is None:
                    observed_at = observed_at.replace(tzinfo=timezone.utc)
                cache.setdefault(node_id, deque()).append((observed_at, float(value)))
            self._pe_history_cache = cache
            # Kept apart from the 7-day window: trimming can empty a window
            # whose node has not moved in a week, and that must still read as
            # "already recorded", not trigger a rewrite every tick.
            self._pe_history_last_observed = {
                node_id: window[-1][0] for node_id, window in cache.items() if window
            }
        last_observed: dict[str, datetime] = self._pe_history_last_observed

        from orion.substrate.signal_history import (
            CURRENT_SCALES,
            SCALE_V1,
            SIGNAL_SCALE_KEY,
            is_camera_scene_change_node,
        )

        current: dict[str, tuple[float, datetime]] = {}
        new_samples: list[tuple[str, datetime, float]] = []
        sample_scales: dict[tuple[str, datetime], str] = {}
        for node in nodes:
            node_id = str(getattr(node, "node_id", "") or "")
            if not node_id.startswith(self._PE_HISTORY_NODE_PREFIX):
                continue
            # A retired node's stored value is not a reading: no new history
            # row, no magnitude (RETIRED_PREDICTION_ERROR_NODE_IDS).
            if is_retired_prediction_error_node(node_id):
                continue
            reading = self._node_prediction_error_reading(node)
            if reading is None:
                continue
            value, observed_at = reading
            if observed_at > now + self._PE_HISTORY_MAX_FUTURE_SKEW:
                logger.warning(
                    "substrate_pe_history_future_reading_skipped node_id=%s observed_at=%s",
                    node_id,
                    observed_at.isoformat(),
                )
                continue
            scale: str | None = None
            if is_camera_scene_change_node(node_id):
                # The row's scale is the node's own (PE retire Patch 3): v2 / v2_partial, or v1
                # under the retired clipped-z scorer. An old-scale reading is stored, but it gets
                # no magnitude: it would be ranked against a window of the other scale.
                metadata = getattr(node, "metadata", None) or {}
                scale = str(metadata.get(SIGNAL_SCALE_KEY) or SCALE_V1)
            if scale is None or scale in CURRENT_SCALES:
                current[node_id] = reading
            previous = last_observed.get(node_id)
            if previous is not None and previous >= observed_at:
                continue  # observed_at has not moved: stale, no new sample
            new_samples.append((node_id, observed_at, value))
            if scale is not None:
                sample_scales[(node_id, observed_at)] = scale

        if new_samples:
            from orion.substrate.signal_history import is_moved_signal_node, split_history_samples

            # PE retire Patch 2/3: a moved node's reading (alarms, cameras) goes to the signal
            # table only; every other node keeps its PE row.
            pe_rows, _ = split_history_samples(new_samples)
            landed: list[tuple[str, datetime, float]] = []
            try:
                if pe_rows:
                    self._store.save_prediction_error_history_samples(pe_rows)
            except Exception:
                # Not added to the in-memory window either, so the next tick
                # retries the same reading instead of silently diverging.
                logger.exception("substrate_pe_history_write_failed")
            else:
                landed += pe_rows
            # Alarm rows (this tick's and any retried pending ones) enter the window only once
            # they landed in their one table. A retry that lands late is inserted in order.
            signal_rows = (
                None if tick_abandoned() else self._write_signal_history(new_samples, sample_scales)
            )
            for row in signal_rows or []:
                node_id, observed_at, value = row[0], row[1], row[2]
                if not is_moved_signal_node(node_id):
                    continue
                # A camera row on the old clipped-z scale (v1) is stored but never enters
                # the ranking window: readers read current-scale camera rows only.
                if is_camera_scene_change_node(node_id) and (row[4] if len(row) > 4 else SCALE_V1) not in CURRENT_SCALES:
                    if last_observed.get(node_id) is None or observed_at > last_observed[node_id]:
                        last_observed[node_id] = observed_at
                    continue
                landed.append((node_id, observed_at, value))
            for node_id, observed_at, value in sorted(landed, key=lambda r: r[1]):
                window = cache.setdefault(node_id, deque())
                if window and observed_at <= window[-1][0]:
                    if any(t == observed_at for t, _ in window):
                        continue
                    items = sorted([*window, (observed_at, value)], key=lambda x: x[0])
                    window.clear()
                    window.extend(items)
                else:
                    window.append((observed_at, value))
                if last_observed.get(node_id) is None or observed_at > last_observed[node_id]:
                    last_observed[node_id] = observed_at

        if tick_abandoned():
            return None
        horizon = now - WINDOW_7D
        for window in cache.values():
            while window and window[0][0] < horizon:
                window.popleft()

        last_prune = getattr(self, "_pe_history_last_prune_at", None)
        if last_prune is None or now - last_prune >= self._PE_HISTORY_PRUNE_INTERVAL:
            self._pe_history_last_prune_at = now
            try:
                pruned = self._store.prune_prediction_error_history(
                    older_than=now - timedelta(hours=float(s.pe_history_retention_hours))
                )
                logger.info("substrate_pe_history_pruned rows=%d", pruned)
            except Exception:
                logger.exception("substrate_pe_history_prune_failed")
            # Always pruned: the alarms live only in this table since PE retire Patch 2.
            try:
                pruned = self._store.prune_signal_history(
                    older_than=now - timedelta(hours=float(s.pe_history_retention_hours))
                )
                logger.info("substrate_signal_history_pruned rows=%d", pruned)
            except Exception as exc:
                logger.warning("substrate_signal_history_prune_failed err=%s", exc)

        magnitudes: dict[str, Any] = {}
        # World-first ranking key (mid-rank: share below + half the share
        # equal), computed from the same window so ceiling ties rank fairly.
        rank_percentiles: dict[str, float | None] = {}
        from orion.attention.world_first import node_rank_percentile

        for node_id, (value, observed_at) in current.items():
            history = list(cache.get(node_id) or ())
            magnitudes[node_id] = compute_prediction_error_magnitude(
                value=value,
                observed_at=observed_at,
                history=history,
                now=now,
                trend_min_delta=float(s.pe_trend_min_delta),
                node_id=node_id,
            )
            rank_percentiles[node_id] = node_rank_percentile(node_id, value, [v for _, v in history])
        self._pe_rank_percentiles = rank_percentiles
        logger.info(
            "substrate_pe_history_tick nodes=%d new_samples=%d",
            len(current),
            len(new_samples),
        )
        return magnitudes

    def _fetch_heartbeat_h1(self) -> dict | None:
        """One synchronous GET to orion-heartbeat's own `/h1` endpoint, same
        blocking-call-inside-an-async-tick pattern this file's other synchronous
        SQL reads already use (e.g. `_brain_frame_lane_health()` above) --
        this tick already does a cross-service Postgres read for the field
        lane, so one more short-timeout cross-service call is not a new kind
        of I/O for it.

        Returns the `/h1` response's `"h1"` dict verbatim (already the shape
        `reduce_attention_self_model()`'s `heartbeat_h1` param expects), or
        `None` if disabled (`heartbeat_h1_url` unset -- the default), the
        service hasn't computed its first tick yet (`{"ok": false, ...}`),
        or the request fails for any reason. Fail-open: orion-heartbeat is
        an additive, independently-owned service; its unavailability must
        never fail or delay this tick.
        """
        url = self._settings.heartbeat_h1_url
        if not url:
            return None
        try:
            response = requests.get(
                url, timeout=self._settings.heartbeat_h1_fetch_timeout_sec
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:
            logger.exception("substrate_heartbeat_h1_fetch_failed")
            return None
        if not isinstance(payload, dict) or not payload.get("ok"):
            return None
        h1 = payload.get("h1")
        return h1 if isinstance(h1, dict) else None

    def _attention_self_model_tick(self, *, state: Any, broadcast: Any) -> None:
        """AST/HOT self-model live tick (docs/superpowers/specs/2026-07-29-
        ast-hot-reducer-live-ticking-design.md).

        Read-only against every existing live input: `state` is the same
        FalkorDB graph snapshot `_attention_broadcast_tick()` already fetched
        for its own broadcast computation (no extra store round-trip),
        `broadcast` is the projection that same tick just built, and the
        field lane is one cross-service Postgres read
        (`get_latest_field_attention_frame()`) -- this method never calls
        `upsert_node`/`save_attention_broadcast`/any existing writer. Its only
        write is `save_attention_self_model()`, into a table nothing else in
        the repo touches. Called from a context that already wraps this in
        its own try/except (see caller) -- this method itself does not need
        one, but keeps its own for a clean, itself-named log line
        (`substrate_attention_self_model_tick_failed`) distinguishable from
        the broadcast tick's own failure log if something upstream changes.

        **NOT this codebase's first live caller of `reduce_attention_self_model()`
        -- review finding 2026-07-29, correcting this patch's own original
        premise.** `_brain_frame_tick()` (below, `SUBSTRATE_BRAIN_FRAME_ENABLED`
        default `True`) already calls it live, every `brain_frame_interval_sec`
        (~5s default), with `field_frame=None` and no
        `prediction_error_trend_by_domain` -- a narrower computation whose
        result is embedded inline into one brain-frame UI dimension
        (`assemble_brain_frame(attention_payload=...)`'s `honesty_metrics`),
        never persisted as its own durable, queryable artifact. This tick is
        the first to compute the *complete* self-model (real field lane +
        real trend) and the first to persist it durably
        (`substrate_attention_self_model`) for future consumers -- e.g. the
        CollapseMirror "insight" trigger design doc this patch exists to
        unblock. The two computations are intentionally left un-unified here
        (different purposes, different tables, no write-path collision --
        confirmed via code review) rather than refactored to share one call,
        which was judged out of scope for this patch; revisit if having two
        independently-computed self-models live at once ever causes real
        confusion for a consumer.
        """
        from orion.substrate.attention_self_model import (
            reduce_attention_self_model,
            to_attention_schema,
        )
        from orion.substrate.prediction_error_trend import compute_prediction_error_trend

        pe_by_domain, pe_evidence_by_domain, pe_omitted = (
            self._fresh_prediction_error_and_evidence_by_domain(
                state.nodes.values(), now=datetime.now(timezone.utc)
            )
        )
        # Stale domains are already absent from pe_by_domain, so the trend
        # buffer is not re-appended with a stale value every tick.
        if pe_by_domain:
            self._attention_self_model_trend_buffer.append(pe_by_domain)
        pe_trend_by_domain = compute_prediction_error_trend(
            list(self._attention_self_model_trend_buffer)
        )
        field_frame = self._store.get_latest_field_attention_frame()
        heartbeat_h1 = self._fetch_heartbeat_h1()
        # now= must be passed explicitly (matching _brain_frame_tick()'s own
        # existing reduce_attention_self_model() call, worker.py's other live
        # caller -- see this method's docstring). Without it, reduce_
        # attention_self_model() falls back to field_frame.generated_at for
        # this tick's own generated_at, which is an upstream, independently-
        # owned poll-cadence timestamp, not this tick's own. Review finding
        # 2026-07-29: save_attention_self_model()'s dedup key is derived from
        # generated_at -- if the field lane ever stalls, every subsequent
        # tick would silently no-op via ON CONFLICT DO NOTHING while this
        # method's own completion log kept firing every tick looking
        # healthy, exactly the "ticks alive, table frozen" failure shape
        # this whole design was meant to be immune to.
        self_model = reduce_attention_self_model(
            broadcast=broadcast,
            field_frame=field_frame,
            now=datetime.now(timezone.utc),
            prediction_error_by_domain=pe_by_domain or None,
            prediction_error_evidence_by_domain=pe_evidence_by_domain or None,
            prediction_error_trend_by_domain=pe_trend_by_domain or None,
            prediction_error_omitted_by_domain=pe_omitted or None,
            heartbeat_h1=heartbeat_h1,
        )
        if tick_abandoned():
            # This row is stamped now but describes an old contest: readers take
            # the newest row, so it would show an old winner as the current one.
            return
        self._store.save_attention_self_model(
            self_model,
            retention_hours=self._settings.attention_self_model_log_retention_hours,
        )
        if tick_abandoned():
            return
        # Projected here, published by _attention_broadcast_loop() once this
        # thread returns -- the shared attention surface (orion/schemas/
        # attention_schema.py) rides the bus, not a second direct table write.
        self._pending_attention_schema = to_attention_schema(self_model)
        logger.info(
            "substrate_attention_self_model_tick_completed attention_reason=%s "
            "confidence=%s prediction_error_confidence=%s predicted_shift=%s graph_read_ok=%s",
            self_model.attention_reason,
            self_model.confidence,
            self_model.prediction_error_confidence,
            self_model.predicted_shift,
            # The row cannot say it came from an old graph copy (issue #5128).
            getattr(getattr(state, "scan_receipt", None), "complete", None),
        )

    def _system_one_appraisal_tick(self, *, broadcast: Any) -> None:
        """Compile current attention state, call System One, and persist output.

        Persists the typed frame, queues a grammar shadow event, and queues the
        same typed frame for the operational bus channel. Per-question consumers
        decide independently whether a given appraisal is live.
        """
        from orion.substrate.system_one_appraisal import (
            build_system_one_grammar_events,
            run_system_one_appraisal,
        )

        s = self._settings
        field_frame = self._store.get_latest_field_attention_frame()
        now = datetime.now(timezone.utc)
        if field_frame is not None:
            field_at = field_frame.generated_at
            if field_at.tzinfo is None:
                field_at = field_at.replace(tzinfo=timezone.utc)
            age_sec = max(0.0, (now - field_at).total_seconds())
            if age_sec > float(s.system_one_field_frame_max_age_sec):
                logger.warning(
                    "substrate_system_one_field_frame_stale age_sec=%.2f max_age_sec=%.2f",
                    age_sec,
                    float(s.system_one_field_frame_max_age_sec),
                )
                field_frame = None

        frame = run_system_one_appraisal(
            broadcast=broadcast,
            field_frame=field_frame,
            base_url=s.system_one_base_url,
            model=s.system_one_model,
            provider=s.system_one_provider,
            api_key=s.system_one_api_key,
            timeout_sec=s.system_one_timeout_sec,
            ttl_sec=s.system_one_ttl_sec,
            max_open_loops=s.system_one_max_open_loops,
            max_targets=s.system_one_max_targets,
            now=now,
        )
        if tick_abandoned():
            return
        self._store.save_system_one_appraisal(
            frame,
            retention_hours=s.system_one_retention_hours,
        )
        if tick_abandoned():
            return
        self._pending_system_one_grammar_events = build_system_one_grammar_events(frame)
        self._pending_system_one_appraisal_frame = frame

        score_log = {
            key: answer.score
            for key, answer in frame.answers.items()
            if answer.type == "score"
        }
        logger.info(
            "substrate_system_one_appraisal_completed frame_id=%s model=%s "
            "latency_ms=%s scores=%s",
            frame.frame_id,
            frame.model_id,
            frame.latency_ms,
            score_log,
        )

    async def _publish_pending_system_one_appraisal(self) -> None:
        """Publish the typed operational System One frame (not the grammar shadow)."""
        frame = self._pending_system_one_appraisal_frame
        self._pending_system_one_appraisal_frame = None
        if frame is None or self._bus is None:
            return
        try:
            from orion.core.bus.bus_schemas import BaseEnvelope
            from orion.core.bus.resilience import publish_with_reconnect
            from orion.schemas.system_one_appraisal import (
                SYSTEM_ONE_APPRAISAL_CHANNEL,
                SYSTEM_ONE_APPRAISAL_KIND,
                system_one_appraisal_correlation_id,
            )

            await publish_with_reconnect(
                self._bus,
                SYSTEM_ONE_APPRAISAL_CHANNEL,
                BaseEnvelope(
                    kind=SYSTEM_ONE_APPRAISAL_KIND,
                    source=self._service_ref(),
                    correlation_id=system_one_appraisal_correlation_id(
                        frame.frame_id
                    ),
                    payload=frame.model_dump(mode="json"),
                ),
                log_label="substrate_system_one_appraisal_publish",
            )
        except Exception:
            logger.exception(
                "substrate_system_one_appraisal_publish_failed frame_id=%s",
                getattr(frame, "frame_id", None),
            )

    async def _publish_pending_system_one_grammar(self) -> None:
        """Publish the causal shadow of the latest compiled System One frame."""
        events = self._pending_system_one_grammar_events
        self._pending_system_one_grammar_events = []
        if not events or self._bus is None:
            return
        for event in events:
            try:
                await publish_grammar_event(
                    self._bus,
                    event,
                    source_name=self._settings.service_name,
                )
            except Exception:
                logger.exception(
                    "substrate_system_one_grammar_publish_failed event_id=%s",
                    event.event_id,
                )

    async def _publish_pending_attention_schema(self) -> None:
        """Publish the AttentionSchemaV1 the last self-model tick projected.

        Consumes the one-slot handoff `_attention_self_model_tick()` fills.
        Fail-open: a bus hiccup logs and drops this tick's row; the self-model
        table write already happened and is unaffected.
        """
        row = self._pending_attention_schema
        if row is None:
            return
        self._pending_attention_schema = None
        if self._bus is None:
            return
        try:
            from orion.core.bus.bus_schemas import BaseEnvelope
            from orion.core.bus.resilience import publish_with_reconnect
            from orion.schemas.attention_schema import (
                ATTENTION_SCHEMA_CHANNEL,
                ATTENTION_SCHEMA_KIND,
                bind_correlation,
            )

            row, corr = bind_correlation(row)
            await publish_with_reconnect(
                self._bus,
                ATTENTION_SCHEMA_CHANNEL,
                BaseEnvelope(
                    kind=ATTENTION_SCHEMA_KIND,
                    source=self._service_ref(),
                    correlation_id=corr,
                    payload=row.model_dump(mode="json"),
                ),
                log_label="substrate_attention_schema_publish",
            )
        except Exception:
            logger.exception("substrate_attention_schema_publish_failed")

    async def _attention_broadcast_loop(self) -> None:
        interval = float(self._settings.attention_broadcast_interval_sec)
        runner = self._graph_loop_runners()[0]
        while not self._stop.is_set():
            finished = False
            try:
                finished = await runner.run(self._attention_broadcast_tick)
            except Exception:
                logger.exception("substrate_attention_broadcast_loop_failed")
            if finished:
                for name, publish in (
                    ("attention_schema", self._publish_pending_attention_schema),
                    ("system_one_grammar", self._publish_pending_system_one_grammar),
                    ("system_one_appraisal", self._publish_pending_system_one_appraisal),
                ):
                    # Each on its own: one that hangs must not cost the others.
                    try:
                        await asyncio.wait_for(publish(), timeout=_LOOP_PUBLISH_TIMEOUT_SEC)
                    except Exception:
                        logger.exception("substrate_attention_broadcast_publish_failed which=%s", name)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _brain_frame_lane_health(self) -> dict:
        """Fetch reducer lane health for lane regions, remapped to friendly lane keys.

        ``build_substrate_grammar_truth`` keys its lag/backlog dicts by cursor_name
        (e.g. ``execution_grammar_reducer``); the brain-frame producer and UI expect
        the friendly reducer keys (e.g. ``execution_trajectory``). Quarantine entries
        are already keyed by reducer_key ({"unacknowledged_count", "recent_examples"}
        per lane); the remap is a no-op for them. Remap here so no phantom/mislabeled
        lanes reach the frame. Fail-open to {}.
        """
        try:
            from app.grammar_truth import (
                REDUCER_KEY_BY_CURSOR,
                build_substrate_grammar_truth,
            )

            truth = build_substrate_grammar_truth(self._store)

            def _remap(d):
                out = {}
                for k, v in (d or {}).items():
                    out[REDUCER_KEY_BY_CURSOR.get(k, k)] = v
                return out

            return {
                "cursor_lag_by_reducer": _remap(truth.get("cursor_lag_by_reducer")),
                "pending_backlog_by_reducer": _remap(truth.get("pending_backlog_by_reducer")),
                "quarantine_by_reducer": _remap(truth.get("quarantine_by_reducer")),
            }
        except Exception:
            logger.exception("brain_frame_lane_health_failed")
            return {}

    def _brain_frame_prediction_error_by_domain(self, nodes: Iterable[Any]) -> dict:
        """Read each Active-Inference domain's latest prediction_error off the
        already-fetched node snapshot -- zero extra I/O.

        ``_write_prediction_error_node()`` durably upserts one fixed-identity
        ``ConceptNodeV1`` per domain (``node:substrate.<domain>``,
        ``metadata['prediction_error']``) every tick it fires
        (``SUBSTRATE_WRITE_PREDICTION_ERROR_NODES=true``). Those nodes are
        already part of the same graph snapshot ``assemble_brain_frame()``
        uses for node_kind regions, so this just reads them back rather than
        making a second store round-trip.

        Kept as its own directly-callable/testable method (same reasoning as
        its evidence sibling below -- see that method's docstring); the two
        live per-tick call sites use `_brain_frame_prediction_error_and_
        evidence_by_domain()` instead of calling this and its sibling
        back-to-back over the same node snapshot (review finding, 2026-08-11).
        """
        pe_by_domain, _ = self._brain_frame_prediction_error_and_evidence_by_domain(nodes)
        return pe_by_domain

    def _brain_frame_prediction_error_evidence_by_domain(
        self, nodes: Iterable[Any]
    ) -> dict:
        """Companion to `_brain_frame_prediction_error_by_domain()` above --
        same node snapshot, same zero-extra-I/O shape, reading
        `metadata['prediction_error_evidence_event_ids']` (2026-08-11,
        `_write_prediction_error_node()`'s `evidence_event_ids` param)
        instead of `metadata['prediction_error']`.

        This is the durable-evidence follow-up to PR #1547/#1551:
        `caused_by_event_ids` on `substrate_reduction_receipts` explains a
        domain's error reading but is pruned in 30 minutes
        (`ORION_RECEIPT_RETENTION_SUCCESS_MINUTES`). This FalkorDB node has
        no such window, and it's the exact node the sibling method above
        already reads for the scalar -- stamping evidence here means the
        scalar and its explanation live on the same durable object, with no
        separate join required.

        Kept as its own directly-callable/testable method (review finding,
        2026-08-11: don't remove a name with its own direct unit tests --
        `test_worker_prediction_error_evidence_by_domain.py`), but the two
        live per-tick call sites use `_brain_frame_prediction_error_and_
        evidence_by_domain()` below instead of calling this and its sibling
        back-to-back, which walked the same node snapshot twice for no
        reason.
        """
        _, evidence_by_domain = self._brain_frame_prediction_error_and_evidence_by_domain(
            nodes
        )
        return evidence_by_domain

    def _brain_frame_prediction_error_and_evidence_by_domain(
        self, nodes: Iterable[Any]
    ) -> tuple[dict, dict]:
        """Single-pass combination of `_brain_frame_prediction_error_by_domain()`
        and `_brain_frame_prediction_error_evidence_by_domain()` above --
        same node snapshot, same per-node lookup, computed together instead
        of via two separate full walks. Both live callers
        (`_attention_broadcast_tick()`, `_brain_frame_tick()`) always want
        both dicts together, so this is what they actually call; the two
        individual methods above stay real for direct unit testing and any
        future caller that only wants one.
        """
        pe_by_domain: dict[str, float] = {}
        evidence_by_domain: dict[str, list[str]] = {}
        for node in nodes:
            node_id = str(getattr(node, "node_id", "") or "")
            domain = _PREDICTION_ERROR_DOMAIN_NODE_IDS.get(node_id)
            if domain is None:
                continue
            md = getattr(node, "metadata", None) or {}
            value = md.get("prediction_error")
            if value is not None:
                try:
                    pe_by_domain[domain] = float(value)
                except (TypeError, ValueError):
                    pass
            evidence = md.get("prediction_error_evidence_event_ids")
            if isinstance(evidence, list) and evidence:
                evidence_by_domain[domain] = [str(item) for item in evidence]
        return pe_by_domain, evidence_by_domain

    def _fresh_prediction_error_and_evidence_by_domain(
        self, nodes: Iterable[Any], *, now: datetime
    ) -> tuple[dict, dict, dict]:
        """Same read as `_brain_frame_prediction_error_and_evidence_by_domain()`,
        minus domains whose node reading is older than the shared horizon.

        Returns ``(pe_by_domain, evidence_by_domain, omitted)`` where
        ``omitted`` is ``{domain: age_sec | None}`` (None = observed_at
        missing/unparseable, omitted conservatively). Omit, not fade: a faded
        value reads as calm. Setting off -> old behavior, omitted == {}.
        Stored node values are never rewritten.
        """
        nodes = list(nodes)
        pe_by_domain, evidence_by_domain = (
            self._brain_frame_prediction_error_and_evidence_by_domain(nodes)
        )
        settings = getattr(self, "_settings", None)
        if not bool(getattr(settings, "attention_self_model_omit_stale_pe", True)):
            return pe_by_domain, evidence_by_domain, {}
        from orion.substrate.prediction_error_freshness import (
            STATUS_FRESH,
            classify_reading,
        )

        omitted: dict[str, float | None] = {}
        for node in nodes:
            domain = _PREDICTION_ERROR_DOMAIN_NODE_IDS.get(
                str(getattr(node, "node_id", "") or "")
            )
            if domain is None or domain not in pe_by_domain:
                continue
            status, age = classify_reading(node, now=now)
            if status != STATUS_FRESH:
                omitted[domain] = age
        for domain in omitted:
            pe_by_domain.pop(domain, None)
            evidence_by_domain.pop(domain, None)
        key = tuple(sorted(omitted))
        if key != getattr(self, "_last_pe_omitted_key", None):
            self._last_pe_omitted_key = key
            logger.info(
                "attention_self_model_pe_omitted domains=%s ages_sec=%s used=%d",
                list(key),
                {d: (None if a is None else int(a)) for d, a in omitted.items()},
                len(pe_by_domain),
            )
        return pe_by_domain, evidence_by_domain, omitted

    def _brain_frame_tick(self):
        """Assemble + persist one brain frame. Returns the frame or None."""
        s = self._settings
        if not s.brain_frame_enabled:
            return None
        try:
            from app.brain_frame_producer import assemble_brain_frame

            store = self._get_substrate_graph_store(
                log_label="brain_frame_graph_store_init_failed"
            )
            nodes: list[Any] = []
            edges: list[Any] = []
            if store is not None:
                try:
                    state = store.snapshot()
                    # Cognitive subgraph only: assertions, memory referents and
                    # their provenance edges are not brain regions (eligibility.py).
                    from orion.substrate.eligibility import cognitive_view

                    raw_edges = getattr(state, "edges", None) or {}
                    if not isinstance(raw_edges, dict):
                        raw_edges = {e.edge_id: e for e in raw_edges}
                    kept_nodes, kept_edges = cognitive_view(state.nodes, raw_edges)
                    nodes = list(kept_nodes.values())
                    edges = list(kept_edges.values())
                except Exception:
                    logger.exception("brain_frame_snapshot_failed")

            attention = None
            try:
                attention = self._store.load_attention_broadcast()
            except Exception:
                logger.exception("brain_frame_attention_load_failed")

            now = datetime.now(timezone.utc)

            # AttentionSelfModelV1 (carries the unconditional
            # prediction_error_confidence field the honesty_metrics brain-frame
            # dimension reads) has no live producer anywhere in this codebase --
            # reduce_attention_self_model() was, until this call, only ever
            # invoked by offline analysis scripts (scripts/analysis/
            # measure_ast_hot_reducer.py). Compute it live here from real,
            # already-available inputs rather than passing the narrower
            # AttentionBroadcastProjectionV1 (`attention` above), which has no
            # prediction_error_confidence field at all.
            attention_self_model = None
            try:
                from orion.substrate.attention_self_model import (
                    reduce_attention_self_model,
                )

                pe_by_domain, pe_evidence_by_domain, pe_omitted = (
                    self._fresh_prediction_error_and_evidence_by_domain(nodes, now=now)
                )
                attention_self_model = reduce_attention_self_model(
                    broadcast=attention,
                    field_frame=None,
                    now=now,
                    prediction_error_by_domain=pe_by_domain or None,
                    prediction_error_evidence_by_domain=pe_evidence_by_domain or None,
                    prediction_error_omitted_by_domain=pe_omitted or None,
                )
            except Exception:
                logger.exception("brain_frame_attention_self_model_failed")

            frame = assemble_brain_frame(
                nodes=nodes,
                edges=edges,
                lane_health=self._brain_frame_lane_health(),
                attention=attention,
                attention_payload=attention_self_model,
                settings=s,
                now=now,
                tick_seq=self._brain_frame_seq,
            )
            self._brain_frame_seq += 1
            try:
                self._store.save_brain_frame(
                    frame, retention_hours=int(s.brain_frame_retention_hours)
                )
            except Exception:
                logger.exception("brain_frame_persist_failed")
            logger.info(
                "brain_frame_tick_completed phase=%s regions=%d nodes=%d frame_id=%s",
                frame.phase,
                len(frame.regions),
                len(frame.nodes),
                frame.frame_id,
            )
            return frame
        except Exception:
            logger.exception("brain_frame_tick_failed")
            return None

    async def _publish_brain_frame(self, frame) -> None:
        if self._bus is None or frame is None:
            return
        try:
            from orion.core.bus.bus_schemas import BaseEnvelope
            from orion.core.bus.resilience import publish_with_reconnect
            from orion.schemas.brain_frame import SUBSTRATE_BRAIN_FRAME_KIND

            env = BaseEnvelope(
                kind=SUBSTRATE_BRAIN_FRAME_KIND,
                source=self._service_ref(),
                correlation_id=uuid4(),
                payload=frame.model_dump(mode="json"),
            )
            await publish_with_reconnect(
                self._bus,
                "orion:substrate:brain_frame",
                env,
                log_label="substrate_brain_frame",
            )
        except Exception:
            logger.exception("brain_frame_publish_failed")

    async def _brain_frame_loop(self) -> None:
        interval = float(self._settings.brain_frame_interval_sec)
        while not self._stop.is_set():
            try:
                frame = await asyncio.to_thread(self._brain_frame_tick)
                await self._publish_brain_frame(frame)
            except Exception:
                logger.exception("substrate_brain_frame_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _repair_appraisal_from_chat(self, *, now: datetime | None = None) -> Any | None:
        """Best-effort *recent* repair-pressure input for endogenous curiosity seeds.

        Staleness-decayed per turn (``repair_appraisal_from_chat_turns``), not the
        all-time max over the projection -- see that function for the live replay
        bug this fixes.
        """
        try:
            from orion.substrate.endogenous_curiosity import repair_appraisal_from_chat_turns

            projection = self._store.load_chat_session_projection(CHAT_SESSION_PROJECTION_ID)
            if projection is None or not projection.turns:
                return None
            return repair_appraisal_from_chat_turns(
                list(projection.turns.values()),
                now=now or datetime.now(timezone.utc),
            )
        except Exception:
            logger.exception("substrate_endogenous_curiosity_repair_load_failed")
            return None

    def _link_accepted_curiosity_seeds(self) -> tuple[list[Any], dict[str, Any] | None]:
        """Seeds for newly accepted reading links (orion/substrate/link_accepted_seeds.py).

        Returns (seeds, receipt); receipt is None when the flag is off. Never raises:
        a failed read mints nothing this tick and is named in the receipt.
        """
        s = self._settings
        if not s.endogenous_curiosity_link_seeds_enabled:
            return [], None
        from orion.substrate.link_accepted_seeds import (
            CLOCK_SKEW_SLACK_HOURS,
            HARD_LINK_SEED_CEILING,
            link_accepted_seeds,
            links_from_rows,
        )

        cap = max(0, min(int(s.endogenous_curiosity_link_seed_cap), HARD_LINK_SEED_CEILING))
        receipt: dict[str, Any] = {"cap": cap, "minted": 0, "keys": [], "skipped": 0}
        if cap == 0:
            return [], receipt
        # Inside retention minus the skew slack, so a stored seed is never pruned
        # while its link is still in the window (that would re-mint it).
        lookback = max(1.0, min(
            float(s.endogenous_curiosity_link_seed_lookback_hours),
            float(s.endogenous_curiosity_candidate_retention_hours) - 2 * CLOCK_SKEW_SLACK_HOURS,
        ))
        try:
            rows = self._store.load_unseeded_accepted_reading_links(
                # A few extra rows so a malformed one cannot hold the queue.
                lookback_hours=lookback, limit=cap + 8,
            )
            links, skipped = links_from_rows(rows if isinstance(rows, list) else [])
            seeds = link_accepted_seeds(links, cap=cap)
        except Exception as exc:
            logger.exception("substrate_endogenous_curiosity_link_seed_load_failed")
            receipt["error"] = type(exc).__name__
            return [], receipt
        receipt["minted"] = len(seeds)
        receipt["skipped"] = skipped
        if skipped:
            logger.warning(
                "substrate_endogenous_curiosity_link_rows_skipped count=%d "
                "(accepted+applied but projection edge missing from the materialization)",
                skipped,
            )
        receipt["keys"] = [
            next((n for n in sig.notes if n.startswith("link_assertion:")), "") for sig in seeds
        ]
        return seeds, receipt

    def _attach_curiosity_seed_neighborhood(
        self, signals: list[Any], store: Any, gate_telemetry: dict[str, Any]
    ) -> list[Any]:
        """After the decision: copy each seed's accepted-claim links onto it.

        Same signals, same order; only the stored copy gains edge fields. The
        receipt lands in gate_json.neighborhood. Never raises.
        """
        if not self._settings.endogenous_curiosity_seed_neighborhood_enabled:
            return list(signals)
        try:
            from orion.substrate.curiosity_seed_neighborhood import attach_seed_neighborhoods

            out, receipt = attach_seed_neighborhoods(signals, store=store)
        except Exception:
            logger.exception("substrate_endogenous_curiosity_neighborhood_failed")
            return list(signals)
        gate_telemetry["neighborhood"] = receipt
        logger.info(
            "substrate_endogenous_curiosity_neighborhood reads=%d nonempty=%d internal=%d "
            "boundary=%d legacy_excluded=%d reasons=%s duration_ms=%.1f",
            receipt["reads"], receipt["nonempty"], receipt["internal_edges"],
            receipt["boundary_edges"], receipt["legacy_edges_excluded"],
            receipt["degraded_reasons"], receipt["duration_ms"],
        )
        return out

    def _endogenous_curiosity_tick(self) -> None:
        """Rung 5: seed curiosity candidates from intrinsic substrate signals.

        Reads prediction-error nodes (rung 1), the latest attention broadcast
        (rung 3), and chat repair pressure, then routes bounded
        ``curiosity_candidate`` signals through ``FrontierCuriosityEvaluator``
        without operator_requested. Output is decision/plan only — no expansion,
        landing, or auto-apply. Default-off; kill switch beats enable.

        When System One is live, ``curiosity_pull`` is a categorical admission
        gate over already-built seeds (level 0 = skip evaluator; levels 1 and 2
        = admit). System One never invents candidates. Missing/stale/malformed
        frames fail open to legacy evaluator-on-seeds behavior.
        """
        s = self._settings
        if not s.enable_endogenous_curiosity or s.endogenous_curiosity_kill_switch:
            return

        from orion.substrate.endogenous_curiosity import (
            EndogenousCuriosityConfig,
            endogenous_curiosity_candidates,
        )
        from orion.substrate.system_one_access import decide_curiosity_admission

        config = EndogenousCuriosityConfig(
            enabled=True,
            kill_switch=False,
            budget=max(1, int(s.endogenous_curiosity_budget)),
            min_repair_level=float(s.endogenous_curiosity_min_repair_level),
        )

        nodes: list[Any] = []
        store = self._get_substrate_graph_store(
            log_label="substrate_endogenous_curiosity_store_init_failed"
        )
        if store is not None:
            try:
                nodes = list(store.snapshot().nodes.values())
            except Exception:
                logger.exception("substrate_endogenous_curiosity_snapshot_failed")

        attention_frame = None
        try:
            broadcast = self._store.load_attention_broadcast()
            if broadcast is not None:
                attention_frame = broadcast.frame
        except Exception:
            logger.exception("substrate_endogenous_curiosity_broadcast_load_failed")

        tick_now = datetime.now(timezone.utc)
        seeds = endogenous_curiosity_candidates(
            nodes=nodes,
            repair_appraisal=self._repair_appraisal_from_chat(now=tick_now),
            attention_frame=attention_frame,
            config=config,
            now=tick_now,
        )
        # Link-accepted seeds are events, not candidates for the decision: they
        # never pass System One admission or the evaluator, never count in
        # seed_count/evidence_refs, and are appended only to the list being
        # stored, after the scored seeds (so they never displace one).
        link_seeds, link_receipt = self._link_accepted_curiosity_seeds()
        try:
            from orion.substrate.resonance_seeds import resonance_seeds
            lookback = max(1, min(24, self._settings.endogenous_curiosity_candidate_retention_hours - 2))
            reading_resonances = resonance_seeds(self._store.load_unseeded_reading_resonances(lookback_hours=lookback))
            link_seeds += reading_resonances
            if reading_resonances:
                logger.info("reading_resonance_seeds minted=%d", len(reading_resonances))
        except Exception:
            logger.warning("reading_resonance_seeds_unavailable", exc_info=True)

        if seeds:
            # Visibility, 2026-07-26: which source/node actually won a budget
            # slot this tick. _prediction_error_candidates() (orion/substrate/
            # endogenous_curiosity.py) iterates every substrate node generically
            # -- a new node with a `prediction_error` metadata field joins this
            # consumer automatically, with no code change and no announcement
            # here otherwise (this is exactly how bus_synaptic started feeding
            # this tick the moment PR #1377 wrote to its node, and exactly how
            # the old broken transport domain went unnoticed winning slots for
            # weeks). Cheap, best-effort, never raises.
            try:
                sources = [
                    f"{next((n.split(':', 1)[1] for n in (sig.notes or []) if n.startswith('source:')), 'unknown')}"
                    f"={sig.focal_node_refs[0] if sig.focal_node_refs else '-'}"
                    for sig in seeds
                ]
                logger.info(
                    "substrate_endogenous_curiosity_seed_sources sources=%s",
                    ",".join(sources)[:500],
                )
            except Exception:
                logger.exception("substrate_endogenous_curiosity_seed_source_log_failed")
        if not seeds:
            link_gate: dict[str, Any] | None = None
            stored_links: list[Any] = []
            if link_seeds:
                # Idle tick that still has a new accepted link: store just the
                # event seeds, with a gate that says no decision ran.
                link_gate = {"link_only": True, "link_seeds": link_receipt}
                stored_links = self._attach_curiosity_seed_neighborhood(
                    list(link_seeds), store, link_gate
                )
            try:
                if link_gate is not None:
                    self._store.save_endogenous_curiosity_candidates(
                        stored_links,
                        gate=link_gate,
                        retention_hours=float(s.endogenous_curiosity_candidate_retention_hours),
                    )
                else:
                    # Say why the set is empty. With no gate these rows read as
                    # decisions that left no trace; no decision ran (#3394).
                    self._store.save_endogenous_curiosity_candidates(
                        [],
                        gate={"gate_result": "idle_no_seeds"},
                        retention_hours=float(s.endogenous_curiosity_candidate_retention_hours),
                    )
            except Exception:
                logger.exception("substrate_endogenous_curiosity_persist_failed")
            logger.info(
                "substrate_endogenous_curiosity_tick_completed seeds=0 outcome=noop link_seeds=%d",
                len(stored_links),
            )
            return

        if store is None:
            logger.info(
                "substrate_endogenous_curiosity_tick_completed seeds=%d outcome=skipped_no_store",
                len(seeds),
            )
            return

        # System One admission over existing seeds — never mint candidates.
        frame = None
        try:
            frame = self._store.load_latest_system_one_appraisal()
        except Exception:
            logger.exception("substrate_endogenous_curiosity_system_one_load_failed")
            frame = None

        admission = decide_curiosity_admission(
            frame,
            kill_switch=bool(s.system_one_curiosity_gate_kill_switch),
            max_age_sec=float(s.system_one_curiosity_max_age_sec),
        )
        gate_telemetry: dict[str, Any] = admission.to_telemetry()
        gate_telemetry["seed_count"] = len(seeds)
        if link_receipt is not None:
            gate_telemetry["link_seeds"] = link_receipt
        gate_telemetry["evidence_refs"] = [
            str(ref)
            for sig in seeds
            for ref in (getattr(sig, "focal_node_refs", None) or [])
        ][:32]

        if not admission.admit_evaluator:
            gate_telemetry["evaluator_outcome"] = None
            gate_telemetry["evaluator_task"] = None
            gate_telemetry["decision_id"] = None
            lineage_ok = False
            try:
                vetoed = self._attach_curiosity_seed_neighborhood(
                    list(seeds)[:8] + list(link_seeds), store, gate_telemetry
                )
                persist = self._store.save_endogenous_curiosity_candidates(
                    vetoed,
                    gate=gate_telemetry,
                    retention_hours=float(s.endogenous_curiosity_candidate_retention_hours),
                    require_gate_lineage=True,
                )
                lineage_ok = bool(persist.gate_lineage_persisted)
            except Exception:
                logger.exception("substrate_endogenous_curiosity_persist_failed")
                lineage_ok = False

            if lineage_ok:
                logger.info(
                    "substrate_endogenous_curiosity_tick_completed seeds=%d outcome=%s "
                    "system_one_gate=%s frame_id=%s level=%s",
                    len(seeds),
                    admission.gate_result,
                    admission.gate_result,
                    admission.frame_id,
                    admission.selected_level,
                )
                return

            # Causal veto requires durable gate lineage. Missing migration /
            # gate_json must not silently suppress the evaluator.
            gate_telemetry["gate_result"] = "system_one_unavailable_fallback"
            gate_telemetry["admit_evaluator"] = True
            gate_telemetry["fallback_reason"] = "lineage_store_unavailable"
            logger.warning(
                "substrate_endogenous_curiosity_system_one_veto_without_lineage "
                "falling_back_to_evaluator frame_id=%s",
                admission.frame_id,
            )
            # Fall through to evaluator with updated telemetry.

        try:
            from orion.substrate.frontier_curiosity import FrontierCuriosityEvaluator

            # The hardcoded "all calm" metacog report this used to pass was
            # retired 2026-11-16 with the evaluator branches it fed (#3393).
            evaluator = FrontierCuriosityEvaluator(store=store)
            result = evaluator.evaluate(
                anchor_scope="orion",
                subject_ref="entity:orion",
                operator_requested=False,
                endogenous_signals=seeds,
            )
            endogenous_count = sum(
                1 for sig in result.signals if "endogenous_seed" in (sig.notes or [])
            )
            gate_telemetry["evaluator_outcome"] = result.decision.outcome
            gate_telemetry["evaluator_task"] = result.decision.chosen_task_type
            gate_telemetry["decision_id"] = getattr(result.decision, "decision_id", None)
            gate_telemetry["bounded_context_reason"] = getattr(
                result.decision, "bounded_context_reason", None
            )
            # Persist a bounded candidate set for the felt-state curiosity lane;
            # endogenous seeds first, then the rest, capped at 8. Best-effort:
            # the tick must never fail because persistence failed.
            try:
                preferred = [
                    sig for sig in result.signals if "endogenous_seed" in (sig.notes or [])
                ]
                rest = [
                    sig for sig in result.signals if "endogenous_seed" not in (sig.notes or [])
                ]
                persisted = (preferred + rest)[:8] + list(link_seeds)
                # After _decide: edge fields never feed the decision above.
                persisted = self._attach_curiosity_seed_neighborhood(
                    persisted, store, gate_telemetry
                )
                self._store.save_endogenous_curiosity_candidates(
                    persisted,
                    gate=gate_telemetry,
                    retention_hours=float(s.endogenous_curiosity_candidate_retention_hours),
                )
            except Exception:
                logger.exception("substrate_endogenous_curiosity_persist_failed")
            logger.info(
                "substrate_endogenous_curiosity_tick_completed seeds=%d outcome=%s "
                "task=%s endogenous_signals=%d system_one_gate=%s frame_id=%s level=%s",
                len(seeds),
                result.decision.outcome,
                result.decision.chosen_task_type,
                endogenous_count,
                admission.gate_result,
                admission.frame_id,
                admission.selected_level,
            )
        except Exception:
            logger.exception("substrate_endogenous_curiosity_tick_failed")

    async def _endogenous_curiosity_loop(self) -> None:
        interval = float(self._settings.endogenous_curiosity_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._endogenous_curiosity_tick)
            except Exception:
                logger.exception("substrate_endogenous_curiosity_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _episodic_tick_loop(self) -> None:
        interval = float(self._settings.episodic_tick_interval_sec)
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self._episodic_tick)
            except Exception:
                logger.exception("substrate_episodic_tick_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    def _execution_tick(self) -> str | None:
        spec = REDUCER_SPECS[1]
        events = self._store.fetch_execution_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None

        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_execution_trajectory(EXECUTION_TRAJECTORY_PROJECTION_ID)
            return loaded or empty_execution_projection(now=now)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_execution_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_execution_trajectory,
                save_receipt=self._store.save_receipt,
                now=now,
                max_runs=self._settings.execution_trajectory_max_runs,
                max_age_sec=self._settings.execution_trajectory_max_age_sec,
            )

        # node:substrate.execution (execution_prediction_error, its receipt and
        # node write) was retired 2026-11-24, PE suite rebuild retire step 6
        # (#3576): a clipped EWMA z of cortex-exec pressure-hint change, not a
        # forecast. This tick now only reduces execution grammar into the
        # trajectory projection (/projections/execution_trajectory and the Hub
        # chat-turn trace read it). Its successors are scored forecasts written
        # elsewhere: node:prediction.chat_turn (the "more steps than usual" turn
        # self-bet) and node:prediction.body_joint.
        return self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

    def _chat_tick(self) -> str | None:
        spec = REDUCER_SPECS[3]
        events = self._store.fetch_chat_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None

        now = datetime.now(timezone.utc)

        def _load_chat_projection() -> ChatSessionProjectionV1:
            return self._store.load_chat_session_projection(
                CHAT_SESSION_PROJECTION_ID
            ) or ChatSessionProjectionV1(
                projection_id=CHAT_SESSION_PROJECTION_ID,
                generated_at=datetime.now(timezone.utc),
            )

        def _save_chat_projection(p: ChatSessionProjectionV1) -> None:
            self._store.save_chat_session_projection(p)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_chat_grammar_events(
                events=batch,
                load_projection=_load_chat_projection,
                save_projection=_save_chat_projection,
                save_receipt=self._store.save_receipt,
                now=now,
            )

        quarantined: list[str] = []
        last_id = self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
            quarantined_out=quarantined,
        )

        # node:substrate.chat (chat_prediction_error) was retired 2026-11-13, PE
        # suite rebuild retire step 6: this tick now only reduces chat grammar
        # into the projection (repair appraisal and /projections/chat_session
        # read it). The chat prediction error is node:prediction.chat_turn,
        # written from orion-prediction's settled turn self-bets
        # (_process_prediction_turn_surprise).
        return last_id

    def _route_tick(self) -> str | None:
        spec = REDUCER_SPECS[4]
        events = self._store.fetch_route_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None

        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_route_arbitration(ROUTE_ARBITRATION_PROJECTION_ID)
            return loaded or empty_route_projection(now=now)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_route_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_route_arbitration,
                save_receipt=self._store.save_receipt,
                now=now,
            )

        # The route prediction-error half of this tick (route_prediction_error,
        # node:substrate.route, its receipt) was retired 2026-11 (PE suite
        # rebuild step 5): a categorical decision-mismatch rate, not a forecast.
        # The reducer/projection above stays -- cortex-orch's route grammar and
        # every route_arbitration reader still need it.
        return self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

    def _llm_inference_tick(self) -> str | None:
        """orion-llm-gateway's own per-window call outcomes -> one llm_inference_node
        delta per serving node (orion/substrate/llm_inference_loop/). No prediction-
        error node and no per-tick side writes: the field digester is the only
        consumer, gated separately by ENABLE_LLM_INFERENCE_FIELD_DIGESTION."""
        spec = REDUCER_SPECS[5]
        events = self._store.fetch_llm_inference_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None
        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_llm_inference_projection(LLM_INFERENCE_PROJECTION_ID)
            return loaded or empty_llm_inference_projection(now=now)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_llm_inference_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_llm_inference_projection,
                save_receipt=self._store.save_receipt,
                now=now,
            )

        return self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

    def _storage_write_tick(self) -> str | None:
        """orion-sql-writer's own per-window write outcomes -> one storage_write
        delta on node:substrate.storage_write (orion/substrate/storage_write_loop/).
        The field digester is the only consumer, gated separately by
        ENABLE_STORAGE_WRITE_FIELD_DIGESTION."""
        spec = REDUCER_SPEC_BY_KEY["storage_write"]
        events = self._store.fetch_storage_write_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None
        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_storage_write_projection(STORAGE_WRITE_PROJECTION_ID)
            return loaded or empty_storage_write_projection(now=now)

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_storage_write_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_storage_write_projection,
                save_receipt=self._store.save_receipt,
                now=now,
            )

        return self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

    def _vision_organ_tick(self) -> str | None:
        """orion-vision-frame-router's own per-window report on the eye -> one
        vision_organ delta on node:substrate.vision_organ per completed window
        (orion/substrate/vision_organ_loop/). The field digester is the only
        consumer, gated separately by ENABLE_VISION_ORGAN_FIELD_DIGESTION.

        Clock path: with no new windows, once the router has been silent longer
        than VISION_ORGAN_SILENCE_SEC, write staleness 1.0 (at most once per
        silence interval / 3). A reading that only moves when reports arrive would
        hold its last calm value through a router outage."""
        spec = REDUCER_SPEC_BY_KEY["vision_organ"]
        events = self._store.fetch_vision_organ_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_vision_organ_projection(VISION_ORGAN_PROJECTION_ID)
            return loaded or empty_vision_organ_projection(now=now)

        if not events:
            last_check = getattr(self, "_vision_organ_last_silence_check", None)
            if last_check is None or (now - last_check).total_seconds() >= _VISION_ORGAN_SILENCE_CHECK_SEC:
                self._vision_organ_last_silence_check = now
                self._vision_organ_silence_check(load_projection(), now=now)
            return None

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_vision_organ_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_vision_organ_projection,
                save_receipt=self._store.save_receipt,
                now=now,
            )

        return self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

    def _vision_organ_silence_check(self, projection: Any, *, now: datetime) -> None:
        silence_sec = max(1.0, float(self._settings.vision_organ_silence_sec))
        age = silence_age_seconds(
            projection if projection.last_window_end is not None else None,
            now=now,
            process_started_at=self._process_started_at,
        )
        if age <= silence_sec:
            return
        last = self._vision_organ_last_silence_write
        # Capped at 60 s so the digester's 300 s expiry (decay.py) can never fire
        # between two silence writes, whatever VISION_ORGAN_SILENCE_SEC is.
        if last is not None and (now - last).total_seconds() < min(silence_sec / 3.0, 60.0):
            return
        updated, receipt = vision_organ_silence_receipt(projection, now=now, silent_for_sec=age)
        self._store.save_receipt(receipt)
        self._store.save_vision_organ_projection(updated)
        self._vision_organ_last_silence_write = now
        logger.warning("vision_organ_silent silent_for_sec=%.0f", age)

    def _transport_tick(self) -> str | None:
        spec = REDUCER_SPECS[2]
        events = self._store.fetch_transport_grammar_events(
            limit=spec.batch_limit(self._settings),
        )
        if not events:
            return None

        now = datetime.now(timezone.utc)

        def load_projection():
            loaded = self._store.load_transport_bus_projection(TRANSPORT_BUS_PROJECTION_ID)
            return loaded or empty_transport_projection(now=now)

        # 2026-07-26: prev_projection removed here -- it was only ever read by
        # the now-removed transport_prediction_error(prev_projection,
        # curr_projection) call below. Keeping it would be a wasted Postgres
        # read every tick for a value nobody consumes (review caught this).

        def process_batch(batch: list[GrammarEventV1]) -> None:
            process_transport_grammar_events(
                events=batch,
                load_projection=load_projection,
                save_projection=self._store.save_transport_bus_projection,
                save_receipt=self._store.save_receipt,
                now=now,
                load_trace_events=self._store.fetch_transport_trace_events,
            )

        last_id = self._process_events_with_poison_isolation(
            spec=spec,
            events=events,
            process_batch=process_batch,
        )

        if last_id is not None:
            curr_projection = load_projection()
            _log_transport_incident_signals(curr_projection)
            # 2026-07-26: node:substrate.transport's prediction_error write REMOVED
            # (docs/superpowers/specs/2026-07-26-transport-domain-retirement-bus-
            # synaptic-successor-design.md). transport_prediction_error() itself
            # (orion/substrate/prediction_error.py) is a narrow 2-Redis-Stream
            # "world_pulse" census, not real bus traffic, already excluded from
            # attention_self_model.py's ACTIVE_INFERENCE_DOMAINS -- but the write
            # here kept running regardless, and orion/substrate/endogenous_
            # curiosity.py's generic node iteration kept reading it, once pinned
            # at signal_strength=1.0 for a full 24h (2026-07-16, see that module's
            # comment) and winning real curiosity-candidate budget slots on a fake
            # signal. bus_synaptic_prediction_error() (node:substrate.bus_synaptic)
            # flowed into that same consumer automatically until it was itself
            # retired 2026-11 -- killing this write was the entire change. Everything
            # else in this reducer (event processing, projection state, incident
            # logging above, catalog_drift_pressure (observer_failure_pressure retired 2026-10-07) via
            # config/field/orion_field_topology.v1.yaml's still-live edge) is
            # unaffected -- confirmed via _grammar_reducer_poll_loop that reducer-
            # health/cursor tracking is driven by last_id, not by this block.
            # 2026-07-31: transport_prediction_error() is now DELETED outright,
            # and so is _PREDICTION_ERROR_DOMAIN_NODE_IDS' node:substrate.transport
            # entry above. The 2026-07-26 pass kept both "as the cheapest option
            # (deleting it buys nothing)" -- and the cost showed up: that reader
            # entry went on feeding a node that had stopped moving for another
            # five days (live at removal: prediction_error=0.556,
            # observed_at=2026-07-24), because nothing failed while it stayed.
            # Killing the write is NOT the entire change when a reader still
            # lists the dead identity.

        return last_id
