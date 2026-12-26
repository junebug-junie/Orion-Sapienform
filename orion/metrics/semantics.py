"""Per-metric "why is it in this state" semantics, and the gate over them.

R6 of docs/superpowers/specs/2026-08-13-phase5-liveness-scope.md asked "can a
metric express rest?". The lineage layer recorded what a metric MEANS and
where it GOES, but not what its resting value is, whether it is supposed to
be mostly zero, or what a missing reading means. Nothing could tell "calm"
from "dead" without reading docstrings: a 2026-10-07 sweep called seven
designed signals dead for exactly that reason (spec
docs/superpowers/specs/2026-10-07-orion-self-calibration-design.md, section B).

These fields live on the EXISTING registry entries (the field channel
glossary and the inner-state registry), never in a new registry. lineage.py
projects them onto MetricNode, the metric lock records them, and
scripts/check_definition_drift.py reports any change to them.

Fields
------
value_kind   what shape the number has (see VALUE_KINDS)
rest         the designed resting value, and what 0 means
rest_range   optional machine-readable band [lo, hi] (finite, lo <= hi) that a
             genuinely calm reading falls inside, so a runtime sweep can test
             a value against rest instead of a sentence. Chosen from `rest`
             and checked against live data; never widened to fit data that
             contradicts the prose. Not allowed on a `placeholder` (it has no
             designed rest). Not required by the prompt gate.
sparsity     how often a real reading is expected (see SPARSITIES)
absent_means what happens when there is no reading at all
polarity     field channels: DERIVED from
             orion.field.pressure.HIGHER_IS_BETTER_CHANNELS, never declared.
             Inner-state fields may declare it, since no channel set covers
             them.
prompt_sites the `module:callable` sites that put this number into an Orion
             LLM prompt. Juniper's 2026-10-10 decision: the semantic fields
             are CI-enforced only for metrics that reach a prompt. Whether a
             number reaches a prompt cannot be derived from the lineage
             graph (the AST consumer scan sees string reads, not whether the
             reader renders a template), so it is declared here, populated
             from the 2026-10-07 code trace of what reaches Orion's prompts,
             and each site is checked to exist by the same callable check
             the declared-consumer gate uses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

# level       a magnitude on a continuous scale; percentile/band readings apply
# trigger     fires on a condition; the value is "it fired", not a size
# binary      two values in practice (e.g. 0 / 1, or 0 / one fixed level)
# count       a small integer count, possibly scaled (few distinct values)
# bucket      a few fixed tiers dressed as a number (e.g. 0.9 / 0.6 / 0.3)
# placeholder a hard-coded constant standing in for a measurement not built yet
# surprise_excess  mean excess surprise of scored forecasts (-ln p minus its calibrated
#             calm point 0.95): rests at 0 by theory, positive = the world did what the
#             forecast did not expect (node:prediction.*, 2026-11-11)
# scene_change_excess  camera scene change, max(0, -ln p2 - 1) nats of a calibrated rank of the
#             camera's own picture change: rests at 0 by theory, NOT a forecast miss
#             (node:substrate.perception / perception_walkway, 2026-11-24, PE retire Patch 3)
VALUE_KINDS: frozenset[str] = frozenset(
    {"level", "trigger", "binary", "count", "bucket", "placeholder", "surprise_excess",
     "scene_change_excess"}
)

# per_tick         a reading every producer tick; long zero runs mean calm
# event_gated      a reading only when an event happens; silence is normal
# designed_sparse  mostly exact zeros by construction (e.g. negatives clipped)
# Precedence when both apply: designed_sparse wins if the zeros are the
# point (a reader would otherwise call the metric dead); write cadence then
# goes in absent_means. Applied to every entry populated 2026-10-10 except
# where noted in the entry's own comment.
SPARSITIES: frozenset[str] = frozenset({"per_tick", "event_gated", "designed_sparse"})

POLARITIES: frozenset[str] = frozenset({"higher_is_better", "higher_is_worse"})

# Metrics the 2026-10-07 code trace found reaching an Orion prompt, that have
# a URN in the lineage graph. Pinned so the prompt gate cannot be passed by
# deleting a `prompt_sites` marker: dropping one of these from a prompt is a
# real change, and it must edit this set in the same diff, where review sees
# it. Inventory: docs/superpowers/specs/2026-10-07-orion-self-calibration-
# design.md (rev 1, "What reaches Orion's prompts"), re-verified 2026-10-10.
#
# LIMIT, stated: the gate checks that each prompt site exists, not that it
# reads this metric or renders a template (it cannot: the AST consumer scan
# does not read .j2 files or follow context dicts). The pin below is the
# guard against a marker being dropped; the reverse check (a marker on an
# unpinned URN fails) keeps the pin growing with the markers.
#
# Inventory items with NO URN, so this gate cannot see them (listed so the
# gap is a recorded decision, not an oversight):
#   - mind frontier score / appraisal confidence (SelectedFrontierMatterV1.
#     score, AppraisalFeatureVectorV1.confidence -> stance_react.j2:44,51):
#     LLM-assigned, no registry entry.
#   - curiosity prior confidence (CuriosityPriorSummaryV1.confidence ->
#     orion/situational/context.py:2513): LLM-written belief, no entry.
#   - metacog biometrics cue strain/homeostasis/stability and fleet_watts
#     (BiometricsClusterV1.composites / .measurements dicts ->
#     executor.py:_metacog_biometrics_cue): dict-valued, not enumerable as
#     scalar URNs. peak_pressure has a URN but is NOT in that cue today.
#   - metacog transport severity (orion/metacog/evidence_map.py banding):
#     computed per trigger, no schema field.
#   - attended prediction-error node LABELS (reverie coalition_projection):
#     a string chosen by ranking; the node-qualified PE entries carry the
#     numbers behind it.
PROMPT_INVENTORY_URNS: frozenset[str] = frozenset(
    {
        "metric://field_channel/orion-substrate-runtime/node:substrate.cabinet.alarm",
        "metric://field_channel/orion-substrate-runtime/node:substrate.strain.alarm",
        "metric://field_channel/orion-substrate-runtime/node:substrate.feeling.alarm",
        # Forecast surprise (2026-11-11): self-readings render it like any body signal.
        "metric://field_channel/orion-substrate-runtime/node:prediction.room.prediction_error",
        "metric://field_channel/orion-substrate-runtime/node:prediction.body.prediction_error",
        # Chat-turn surprise (2026-11-13), successor of node:substrate.chat.
        "metric://field_channel/orion-substrate-runtime/node:prediction.chat_turn.prediction_error",
        # Family A joint surprise (2026-11-18), successor of node:substrate.biometrics. Body only:
        # node:prediction.room_joint is a world source and reaches no self-readings prompt.
        "metric://field_channel/orion-substrate-runtime/node:prediction.body_joint.prediction_error",
        "metric://inner_state/orion-field-digester/field_state.v1#queue_contention_score",
        "metric://inner_state/orion-cortex-exec/attention_salience_trace.v1#salience",
        # Self-signal outcome association (spec 2026-10-07 section E): the "tends to" clause.
        "metric://inner_state/orion-equilibrium-service/self_signal_outcome_association.v1#ratio",
        "metric://inner_state/orion-equilibrium-service/self_signal_outcome_association.v1#rate_high",
        "metric://inner_state/orion-equilibrium-service/self_signal_outcome_association.v1#rate_normal",
        # Self-monitor track record (2026-11-03): the numbers the stance/reverie cue and the E2
        # self-question print about one faculty (the E3 self-finding prompt was retired 2026-11-10,
        # and with it reliability_lo's only prompt site).
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#reliability",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#reliability_hi",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#execution_failure_lo",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#stated_mean",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#calibrated_share",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#calibrated_lo",
        "metric://inner_state/orion-durable-runs/self_monitor.faculty_record.v1#calibrated_hi",
    }
)

# The three fields the prompt gate requires. absent_means and polarity are
# recorded and drift-tracked but not required: a number can reach a prompt
# without ever being absent, and polarity is meaningless for a trigger.
REQUIRED_FOR_PROMPT: tuple[str, ...] = ("value_kind", "rest", "sparsity")

DECLARABLE_FIELDS: tuple[str, ...] = (
    "value_kind",
    "rest",
    "sparsity",
    "absent_means",
    "polarity",
    "rest_range",
)


def rest_range_problem(value: Any, value_kind: str | None = None) -> str | None:
    """Why `value` is not a valid rest_range, or None if it is (or is absent).

    Valid: a 2-element list/tuple of finite real numbers (bool excluded) with
    lo <= hi, on any value_kind except `placeholder`.
    """
    if value is None:
        return None
    if value_kind == "placeholder":
        return "rest_range on a placeholder: a placeholder has no designed rest"
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return f"rest_range must be a 2-element [lo, hi] list, got {value!r}"
    for bound in value:
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            return f"rest_range bounds must be numbers, got {value!r}"
        if not math.isfinite(bound):
            return f"rest_range bounds must be finite, got {value!r}"
    lo, hi = value
    if lo > hi:
        return f"rest_range lo > hi: {value!r}"
    return None


@dataclass(frozen=True)
class MetricSemantics:
    """Semantics for one inner-state metric (signal or scalar field).

    Field-channel glossary entries carry the same keys as YAML under a
    `semantics:` mapping; this dataclass is the Python-registry form.
    """

    value_kind: str | None = None
    rest: str | None = None
    sparsity: str | None = None
    absent_means: str | None = None
    polarity: str | None = None
    prompt_sites: tuple[str, ...] = ()
    rest_range: tuple[float, float] | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "MetricSemantics":
        raw = dict(raw or {})
        unknown = set(raw) - set(DECLARABLE_FIELDS) - {"prompt_sites"}
        if unknown:
            raise ValueError(f"unknown semantics keys: {sorted(unknown)}")
        rest_range = raw.get("rest_range")
        problem = rest_range_problem(rest_range, raw.get("value_kind"))
        if problem:
            raise ValueError(problem)
        return cls(
            value_kind=raw.get("value_kind"),
            rest=raw.get("rest"),
            sparsity=raw.get("sparsity"),
            absent_means=raw.get("absent_means"),
            polarity=raw.get("polarity"),
            prompt_sites=tuple(raw.get("prompt_sites") or ()),
            rest_range=(
                (float(rest_range[0]), float(rest_range[1]))
                if rest_range is not None
                else None
            ),
        )


def derived_channel_polarity(channel: str, value_kind: str | None = None) -> str | None:
    """Polarity of a field channel, from the two sets that already decide it.

    orion.field.pressure merges HIGHER_IS_BETTER_CHANNELS with min() and
    PRESSURE_CHANNELS with max() (keeping a calm 0.0); those two sets ARE the
    repo's polarity decision. Every other channel is max-merged only because
    max() is the default, which says nothing about whether more is worse
    (expected_offline_suppression is a suppression flag; cabinet_*_activity and
    context_gathering_ratio are neutral), so they get None rather than an
    invented label. A trigger has no polarity either: its value is "it fired".
    """
    from orion.field.pressure import HIGHER_IS_BETTER_CHANNELS, PRESSURE_CHANNELS

    if value_kind == "trigger":
        return None
    if channel in HIGHER_IS_BETTER_CHANNELS:
        return "higher_is_better"
    if channel in PRESSURE_CHANNELS:
        return "higher_is_worse"
    return None


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def check_prompt_inventory(
    nodes: Iterable[Any], inventory: frozenset[str] = PROMPT_INVENTORY_URNS
) -> list[str]:
    """Every pinned prompt-reaching URN must still exist and still declare a
    prompt site. A missing URN means a rename or removal that left this pin
    stale; a URN with no prompt_sites means the marker that switches the gate
    on was dropped."""
    by_urn = {n.urn: n for n in nodes}
    failures: list[str] = []
    for urn in sorted(inventory):
        node = by_urn.get(urn)
        if node is None:
            failures.append(
                f"{urn} is pinned as prompt-reaching (PROMPT_INVENTORY_URNS) but "
                "no longer resolves -- renamed or removed? Update the pin."
            )
        elif not node.prompt_sites:
            failures.append(
                f"{urn} is pinned as prompt-reaching but declares no prompt_sites "
                "-- restore them, or remove it from PROMPT_INVENTORY_URNS in the "
                "same diff if it really stopped reaching a prompt."
            )
    for node in by_urn.values():
        if node.prompt_sites and node.urn not in inventory:
            failures.append(
                f"{node.urn} declares prompt_sites but is not in "
                "PROMPT_INVENTORY_URNS -- pin it in the same diff so the marker "
                "cannot later be dropped silently."
            )
    return failures


def check_node_semantics(nodes: Iterable[Any]) -> list[str]:
    """Gate over resolved MetricNodes. Returns failure lines (empty = pass).

    1. Any declared value_kind / sparsity / polarity must be a known value,
       and any rest_range must pass rest_range_problem().
    2. A node with prompt_sites must carry every REQUIRED_FOR_PROMPT field.
    3. Every prompt site must be a checkable `module:callable` claim (the
       existence half is checked by orion.metrics.gate, which already knows
       how to resolve a callable on disk).
    """
    failures: list[str] = []
    for node in nodes:
        urn = node.urn
        if node.value_kind is not None and node.value_kind not in VALUE_KINDS:
            failures.append(
                f"{urn}: value_kind {node.value_kind!r} not in {sorted(VALUE_KINDS)}"
            )
        if node.sparsity is not None and node.sparsity not in SPARSITIES:
            failures.append(f"{urn}: sparsity {node.sparsity!r} not in {sorted(SPARSITIES)}")
        if node.polarity is not None and node.polarity not in POLARITIES:
            failures.append(f"{urn}: polarity {node.polarity!r} not in {sorted(POLARITIES)}")
        problem = rest_range_problem(getattr(node, "rest_range", None), node.value_kind)
        if problem:
            failures.append(f"{urn}: {problem}")
        if not node.prompt_sites:
            continue
        missing = [f for f in REQUIRED_FOR_PROMPT if not _is_text(getattr(node, f, None))]
        if missing:
            failures.append(
                f"{urn} reaches an Orion prompt ({', '.join(node.prompt_sites)}) "
                f"but has no {'/'.join(missing)} -- add them to its registry entry "
                f"in {node.registry_source}"
            )
        for site in node.prompt_sites:
            module, _, func = site.partition(":")
            if not func or not func.strip().isidentifier() or "." not in module:
                failures.append(
                    f"{urn}: prompt site {site!r} is not a checkable "
                    "'dotted.module:callable' claim"
                )
    return failures
