"""Resolver: joins the four metric-bearing registries into one URN space.

URN form:

    metric://<surface>/<producer>/<name>[#<field>]

Examples::

    metric://field_channel/orion-field-digester/cpu_pressure
    metric://inner_state/orion-field-digester/field_state.v1#queue_contention_score
    metric://organ_signal/biometrics/gpu_load#level
    metric://bus_channel/orion-substrate-runtime/orion:substrate:brain_frame

Nothing here is hand-authored. Each resolver reads an existing registry and
projects it. A registry entry that disappears takes its URNs with it, which is
the point -- a static mirror of these lists is exactly what goes stale.

Liveness is deliberately absent from this module. Verdicts are computed from
real sampled history (orion/field/channel_glossary.py::classify_channel_series),
never declared in a file. See the field glossary YAML header for the incident
that established that rule.
"""
from __future__ import annotations

import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

GLOSSARY_PATH = REPO_ROOT / "config" / "field" / "field_channel_glossary.v1.yaml"
CHANNELS_PATH = REPO_ROOT / "orion" / "bus" / "channels.yaml"

FIELD_DIGESTER = "orion-field-digester"

# NOTE: an earlier version excluded canonical dimension names (`level`,
# `confidence`, `valence`, ...) from the scan-token set by NAME, to stop them
# matching every dict access in the repo. That was both unnecessary and
# actively wrong:
#
#   - unnecessary, because scan_token is `node.name` (a field channel, a
#     signal_kind, or a scalar field name) and never `node.metric_field`, so
#     a bare dimension name is only ever a token when some registry really
#     declares a metric by that name;
#   - wrong, because it then deleted those real metrics. The glossary channel
#     `confidence` and five real inner-state scalars (autonomy_state_v2
#     #confidence, mood_arc_corpus.v1 #valence/#coherence/#novelty,
#     drive_state.v1 #confidence) got no blast radius AND never appeared in
#     the orphan list -- invisible in both outputs.
#
# Role, not name, decides: the `#field` half of a URN is already excluded
# structurally by scan_token's definition.


@dataclass(frozen=True)
class MetricNode:
    """One addressable metric, resolved from an existing registry entry."""

    urn: str
    surface: str  # field_channel | inner_state | organ_signal | bus_channel
    producer_service: str
    name: str
    registry_source: str  # the file this was projected from
    metric_field: str | None = None
    # Parent URNs. Every entry MUST resolve to a real node in the graph --
    # see test_no_dangling_upstream_urns.
    upstream: tuple[str, ...] = ()
    # Organ-level causal parents (organ_ids, NOT URNs). Kept separate because
    # an organ is not itself an addressable metric; synthesising URNs for them
    # produced 14 permanently-dangling parents.
    upstream_organs: tuple[str, ...] = ()
    # Declared DOWNSTREAM consumer *services / call sites*, as recorded by the
    # source registry. Service-shaped only.
    declared_consumers: tuple[str, ...] = ()
    # Field channels only: the self-state/evidence dimension this channel
    # FEEDS. Deliberately not folded into declared_consumers -- these are
    # dimension names, not services, and printing both under one label gave a
    # reader two incompatible meanings from one field.
    feeds_dimensions: tuple[str, ...] = ()
    # All producer services, when a channel has more than one.
    all_producers: tuple[str, ...] = ()
    schema_id: str | None = None
    meaning: str | None = None
    notes: str | None = None
    # "Why is it in this state" semantics (2026-10-10, closes R6 of the
    # phase-5 liveness scope). Declared on the source registry entry, never
    # here; see orion/metrics/semantics.py for each field's vocabulary.
    # `polarity` is DERIVED for field channels from
    # orion.field.pressure.HIGHER_IS_BETTER_CHANNELS.
    value_kind: str | None = None
    rest: str | None = None
    sparsity: str | None = None
    absent_means: str | None = None
    polarity: str | None = None
    # Machine-readable calm band [lo, hi] (orion.metrics.semantics); a tuple
    # so the node stays hashable/frozen. Ordered, never sorted.
    rest_range: tuple[float, float] | None = None
    # `module:callable` sites that render this number into an Orion LLM
    # prompt. Non-empty means the prompt gate requires value_kind/rest/
    # sparsity (orion.metrics.semantics.check_node_semantics).
    prompt_sites: tuple[str, ...] = ()

    @property
    def reaches_prompt(self) -> bool:
        return bool(self.prompt_sites)

    @property
    def scan_token(self) -> str:
        """The string literal a consumer would use to read this metric.

        Metrics are string dict keys in this codebase, not symbols, so the
        token -- not the URN -- is what downstream discovery searches for.
        """
        return self.name


def _urn(surface: str, producer: str, name: str, metric_field: str | None = None) -> str:
    base = f"metric://{surface}/{producer}/{name}"
    return f"{base}#{metric_field}" if metric_field else base


# --------------------------------------------------------------------------
# field channels
# --------------------------------------------------------------------------


def resolve_field_channels(path: Path | None = None) -> list[MetricNode]:
    """Project config/field/field_channel_glossary.v1.yaml."""
    from orion.metrics.semantics import MetricSemantics, derived_channel_polarity

    target = path or GLOSSARY_PATH
    if not target.exists():
        return []
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    try:
        source = str(target.relative_to(REPO_ROOT))
    except ValueError:  # a test fixture outside the repo
        source = str(target)

    nodes: list[MetricNode] = []
    for entry in raw.get("channels", []):
        channel = entry["channel"]
        # Version 2 (2026-09-03): a `node:` qualifier disambiguates entries
        # that share a channel name but mean different things per node (e.g.
        # bus_synaptic vs. vision prediction_error). Fold it into `name` so
        # each qualified entry gets its own URN -- without this, two
        # qualified entries sharing `channel` would build the identical
        # `metric://field_channel/orion-field-digester/<channel>` URN and
        # silently overwrite each other in build_graph()'s dict[urn, node].
        # The bare (unqualified) entry's name/URN is unchanged.
        node_qualifier = entry.get("node")
        name = f"{node_qualifier}.{channel}" if node_qualifier else channel
        # self_state_dimension / evidence_dimension name the dimension this
        # channel FEEDS. They are recorded as feeds_dimensions and are NOT
        # inverted into upstream anywhere -- an earlier comment here claimed
        # build_graph() performed that inversion; it never did.
        feeds = tuple(
            v
            for v in (entry.get("self_state_dimension"), entry.get("evidence_dimension"))
            if v
        )
        sem = MetricSemantics.from_mapping(entry.get("semantics"))
        if sem.polarity is not None:
            # Polarity of a field channel is decided by the pressure merge
            # (HIGHER_IS_BETTER_CHANNELS); a second, declared copy here is
            # exactly the kind of list that drifts.
            raise ValueError(
                f"{source}: {name} declares semantics.polarity; field-channel "
                "polarity is derived from orion.field.pressure."
                "HIGHER_IS_BETTER_CHANNELS, never declared"
            )
        # `producer:` (2026-10-10) names the service that actually computes
        # a node-qualified value when it is not the digester -- e.g. every
        # node:substrate.* prediction_error is computed by
        # orion-substrate-runtime, and two of them never reach the digester.
        producer = entry.get("producer") or FIELD_DIGESTER
        nodes.append(
            MetricNode(
                urn=_urn("field_channel", producer, name),
                surface="field_channel",
                producer_service=producer,
                name=name,
                registry_source=source,
                meaning=entry.get("meaning"),
                notes=f"category={entry.get('category')} level={','.join(entry.get('level', []))}",
                feeds_dimensions=feeds,
                # Declared consumers for a node-qualified entry: the generic
                # readers take prediction_error off a node vector by node id,
                # so no literal "<node>.<channel>" string exists for the AST
                # scan to find. Same `module:callable` form, same existence
                # check, as the inner-state and bus registries.
                declared_consumers=tuple(entry.get("consumers") or ()),
                value_kind=sem.value_kind,
                rest=sem.rest,
                rest_range=sem.rest_range,
                sparsity=sem.sparsity,
                absent_means=sem.absent_means,
                polarity=derived_channel_polarity(channel, sem.value_kind),
                prompt_sites=sem.prompt_sites,
            )
        )
    return nodes


# --------------------------------------------------------------------------
# inner-state signals
# --------------------------------------------------------------------------


def _float_fields(model: Any) -> list[str]:
    """Scalar float fields on a pydantic model -- the addressable metrics.

    dict[str, float] fields (e.g. SelfStateV1-style dimension bags) are not
    statically enumerable and are skipped here; their keys surface through the
    field-channel and organ surfaces instead.
    """
    fields = getattr(model, "model_fields", None)
    if not fields:
        return []

    out: list[str] = []
    for fname, finfo in fields.items():
        ann = getattr(finfo, "annotation", None)
        if _is_float_like(ann):
            out.append(fname)
    return out


def _is_float_like(ann: Any) -> bool:
    """float, Optional[float], or `float | None`.

    The PEP-604 (`float | None`) branch must compare against types.UnionType
    itself -- str(types.UnionType) is "<class 'types.UnionType'>", never
    "types.UnionType", so a string comparison silently never fires. That
    dropped every `X | None` metric from the URN space, including
    FieldStateV1.recent_perturbation_zscore, and orion/schemas/ uses the
    `X | None` style predominantly.
    """
    if ann is float:
        return True
    origin = typing.get_origin(ann)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return len(args) == 1 and args[0] is float
    return False


def _semantic_kwargs(sem: Any) -> dict[str, Any]:
    if sem is None:
        return {}
    return {
        "value_kind": sem.value_kind,
        "rest": sem.rest,
        "rest_range": sem.rest_range,
        "sparsity": sem.sparsity,
        "absent_means": sem.absent_means,
        "polarity": sem.polarity,
        "prompt_sites": tuple(sem.prompt_sites),
    }


def resolve_inner_state() -> list[MetricNode]:
    """Project orion/inner_state_registry.py::REGISTRY."""
    # Import errors deliberately propagate: a registry that no longer imports
    # is rot, and returning [] here would hide it behind a plausible-looking
    # zero. Same reasoning as check_inner_state_registry.py's rot check.
    from orion.inner_state_registry import REGISTRY

    source = "orion/inner_state_registry.py"
    nodes: list[MetricNode] = []
    for sig in REGISTRY:
        producer = sig.producer_service
        schema = sig.schema
        schema_id = schema.__name__ if schema is not None else None
        consumers = tuple(sig.cognition_consumers)
        scalar_overrides = dict(sig.scalar_cognition_consumers)
        semantics = sig.semantics_by_key()

        # The signal itself is addressable even when it has no enumerable
        # float fields (schema=None entries are real registry entries).
        nodes.append(
            MetricNode(
                urn=_urn("inner_state", producer, sig.signal_id),
                surface="inner_state",
                producer_service=producer,
                name=sig.signal_id,
                registry_source=source,
                schema_id=schema_id,
                declared_consumers=consumers,
                notes=f"cadence={sig.cadence.value} composition={sig.composition_status.value}",
                **_semantic_kwargs(semantics.get("")),
            )
        )
        float_fields = _float_fields(schema)
        stray = set(semantics) - set(float_fields) - {""}
        if stray:
            # A semantics key that names no addressable scalar would be
            # recorded nowhere -- a silent no-op, which is worse than an error.
            raise ValueError(
                f"{sig.signal_id}: semantics declared for {sorted(stray)}, which "
                f"are not float fields of {schema_id}"
            )
        for fname in float_fields:
            field_consumers = scalar_overrides.get(fname, consumers)
            nodes.append(
                MetricNode(
                    urn=_urn("inner_state", producer, sig.signal_id, fname),
                    surface="inner_state",
                    producer_service=producer,
                    name=fname,
                    metric_field=fname,
                    registry_source=source,
                    schema_id=schema_id,
                    declared_consumers=field_consumers,
                    upstream=(_urn("inner_state", producer, sig.signal_id),),
                    notes=f"scalar field on {schema_id}",
                    **_semantic_kwargs(semantics.get(fname)),
                )
            )
    return nodes


# --------------------------------------------------------------------------
# organ signals
# --------------------------------------------------------------------------


def resolve_organ_signals() -> list[MetricNode]:
    """Project orion/signals/registry.py::ORGAN_REGISTRY."""
    # Import errors propagate -- see resolve_inner_state().
    from orion.signals.registry import ORGAN_REGISTRY

    source = "orion/signals/registry.py"
    nodes: list[MetricNode] = []
    for organ_id, entry in ORGAN_REGISTRY.items():
        # Organ ids, not synthesised URNs: metric://organ_signal/<p>/<p> could
        # never match a real node (whose form is /<organ>/<kind>#<dim>), so it
        # left 14 permanently-dangling upstream edges across 252 organ nodes.
        parents = tuple(entry.causal_parent_organs)
        for kind in entry.signal_kinds:
            for dim in entry.canonical_dimensions:
                nodes.append(
                    MetricNode(
                        urn=_urn("organ_signal", organ_id, kind, dim),
                        surface="organ_signal",
                        producer_service=entry.service,
                        name=kind,
                        metric_field=dim,
                        registry_source=source,
                        upstream_organs=parents,
                        notes=f"organ={organ_id} class={entry.organ_class.value}",
                    )
                )
    return nodes


# --------------------------------------------------------------------------
# bus channels
# --------------------------------------------------------------------------


def resolve_bus_channels(path: Path | None = None) -> list[MetricNode]:
    """Project orion/bus/channels.yaml."""
    target = path or CHANNELS_PATH
    if not target.exists():
        return []
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    source = str(target.relative_to(REPO_ROOT))

    nodes: list[MetricNode] = []
    for entry in raw.get("channels", []):
        name = entry["name"]
        # 41 channels have multiple producers. Sorted, so the URN -- an
        # addressing identity -- does not silently change when someone
        # reorders a YAML list cosmetically. The full set is kept on
        # all_producers rather than dropped.
        producers = sorted(entry.get("producer_services") or ["unknown"])
        nodes.append(
            MetricNode(
                urn=_urn("bus_channel", producers[0], name),
                surface="bus_channel",
                producer_service=producers[0],
                all_producers=tuple(producers),
                name=name,
                registry_source=source,
                schema_id=entry.get("schema_id"),
                declared_consumers=tuple(entry.get("consumer_services") or ()),
                notes=f"kind={entry.get('kind')} stability={entry.get('stability')}",
            )
        )
    return nodes


# --------------------------------------------------------------------------
# brain regions (Self tab's Self-Observability EKG -- orion/schemas/brain_frame.py)
# --------------------------------------------------------------------------

SUBSTRATE_RUNTIME = "orion-substrate-runtime"

# BrainRegionV1.dimension's full Literal set (orion/schemas/brain_frame.py) --
# a closed, small enumeration, so a static table here is complete, not an
# approximation of something larger. Producer is the service that actually
# COMPUTES the region's value inside assemble_brain_frame()
# (services/orion-substrate-runtime/app/brain_frame_producer.py) -- the same
# service that owns the whole brain-frame tick, for all 4 dimensions.
# `field_anomaly` (orion-field-digester's mood-arc encoder, relayed over
# orion:field_channel:anomaly_score) retired 2026-12-02 (#4310).
_BRAIN_REGION_PRODUCERS: dict[str, str] = {
    "node_kind": SUBSTRATE_RUNTIME,
    "lane": SUBSTRATE_RUNTIME,
    "lattice_layer": SUBSTRATE_RUNTIME,
    "honesty_metrics": SUBSTRATE_RUNTIME,
}


def resolve_brain_regions() -> list[MetricNode]:
    """Project BrainRegionV1.dimension.

    Added 2026-09-04 to close a real gap: this URN space already covered
    field channels, inner-state signals, organ signals, and bus channels,
    but nothing named which service backs an EKG *region* -- the Self tab's
    Self-Observability panel had no way to answer "what produced this bar"
    for any of its dimensions (6 until 2026-10-07, 5 until 2026-12-02, 4 since).

    `declared_consumers` names `orion-hub` (resolves to `services/orion-hub/`
    via the bare-service-name form `_resolve_consumer_path()` already
    supports) rather than a dotted Python callable: the real consumer is
    `static/js/self-brain.js`, and this repo's AST-based consumer scan
    (`orion.metrics.consumers`) covers Python only -- the bare-service form
    is the honest way to say "the Hub renders this" without fabricating a
    module path that doesn't exist.
    """
    source = "orion/schemas/brain_frame.py"
    nodes: list[MetricNode] = []
    for dimension, producer in _BRAIN_REGION_PRODUCERS.items():
        upstream: tuple[str, ...] = ()
        nodes.append(
            MetricNode(
                urn=_urn("brain_region", producer, dimension),
                surface="brain_region",
                producer_service=producer,
                name=dimension,
                registry_source=source,
                declared_consumers=("orion-hub",),
                upstream=upstream,
                notes="Self tab / Self-Observability EKG region dimension",
            )
        )
    return nodes


# --------------------------------------------------------------------------
# whole-body coupling (causal geometry Layer 2, issue #5681)
# --------------------------------------------------------------------------


def resolve_coupling() -> list[MetricNode]:
    """The two hourly numbers on WholeBodyStructureV1. Their text is built from the constants the
    producer computes with, so a changed channel rule changes the lock."""
    from orion.metrics.coupling_rules import coupling_definitions

    return [
        MetricNode(
            urn=_urn("coupling", FIELD_DIGESTER, "whole_body_structure", name),
            surface="coupling",
            producer_service=FIELD_DIGESTER,
            name=name,
            metric_field=name,
            registry_source="orion/metrics/coupling_rules.py",
            schema_id="WholeBodyStructureV1",
            meaning=meaning,
            declared_consumers=("orion-hub",),
            notes="Hub causal geometry page; stored hourly in whole_body_structure_hourly. gate_verdict on a row is a fixed trust "
            "level from the 2026-11-24 replay, scored before any channel was left out; it is not graded per row (issue #4870)",
            value_kind="level",
            rest="z near 0: no more coupling than channels shifted apart in time. observed itself never rests at 0.",
            sparsity="per_tick",
            absent_means="too few usable channels or rows, or one side empty: the row's notes say why. No row: the cycle failed or has not run.",
        )
        for name, meaning in coupling_definitions().items()
    ]


# --------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------


@dataclass
class MetricGraph:
    nodes: dict[str, MetricNode] = field(default_factory=dict)

    def by_surface(self, surface: str) -> list[MetricNode]:
        return [n for n in self.nodes.values() if n.surface == surface]

    def by_token(self, token: str) -> list[MetricNode]:
        return [n for n in self.nodes.values() if n.scan_token == token]

    def scan_tokens(self) -> dict[str, list[MetricNode]]:
        """token -> nodes. The search space for downstream discovery.

        No name-based exclusions: scan_token is structurally the `name` half
        of a URN, never the `#field` half, so dimension names only appear here
        when a registry genuinely declares a metric by that name.
        """
        out: dict[str, list[MetricNode]] = {}
        for node in self.nodes.values():
            out.setdefault(node.scan_token, []).append(node)
        return out

    def registry_sources_for(self, token: str) -> set[str]:
        """Files `token` is declared in -- never counted as its consumers."""
        return {n.registry_source for n in self.nodes.values() if n.scan_token == token}

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node in self.nodes.values():
            counts[node.surface] = counts.get(node.surface, 0) + 1
        return counts


def build_graph() -> MetricGraph:
    """Resolve every registry into one URN space.

    Later resolvers do not overwrite earlier ones; a duplicate URN keeps the
    first-registered node so the join is deterministic regardless of dict
    ordering.
    """
    graph = MetricGraph()
    for resolver in (
        resolve_field_channels,
        resolve_inner_state,
        resolve_organ_signals,
        resolve_bus_channels,
        resolve_brain_regions,
        resolve_coupling,
    ):
        for node in resolver():
            graph.nodes.setdefault(node.urn, node)
    return graph


def to_dict(node: MetricNode) -> dict[str, Any]:
    return {
        "urn": node.urn,
        "surface": node.surface,
        "producer_service": node.producer_service,
        "name": node.name,
        "field": node.metric_field,
        "registry_source": node.registry_source,
        "schema_id": node.schema_id,
        "meaning": node.meaning,
        "upstream": list(node.upstream),
        "upstream_organs": list(node.upstream_organs),
        "declared_consumers": list(node.declared_consumers),
        "feeds_dimensions": list(node.feeds_dimensions),
        "all_producers": list(node.all_producers),
        "notes": node.notes,
        "value_kind": node.value_kind,
        "rest": node.rest,
        "rest_range": list(node.rest_range) if node.rest_range is not None else None,
        "sparsity": node.sparsity,
        "absent_means": node.absent_means,
        "polarity": node.polarity,
        "prompt_sites": list(node.prompt_sites),
    }
