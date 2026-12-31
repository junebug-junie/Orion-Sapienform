"""Unified ``kind:id`` ref registry and canonical resolver (December 2 design, Layer A2 / R21).

Composes ``orion/refs.py`` (``canonical_ref``, ``REF_KIND_ALIASES``, ``resolve``) without
altering Prime's closed ``RefKind`` set (``arc``, ``act``) or breaking ``test_refs_contract.py``.

Every node kind stored in ``experience_edge`` — every ``TemporalSourceKind`` experience row in
``temporal_self_event`` plus existing non-experience nodes (``act``, ``arc``, ``reading_concept``,
``referent``, ``concept``, ``prior``, ``person``, ``prime_concern``, ``memory_crystallization``,
``body_state``, ``pursuit``) — parses and formats through one canonical ``kind:id`` contract and resolves
through one injectable ``RefResolverRegistry``.

Storage honesty: every ``KindSpec`` with ``storage_kind == "postgres"`` declares a real Postgres
table and column verified against repo schema definitions in ``test_refs.py``. Kinds stored inside
JSONB columns (``reading_concept``, ``prior``), Redis (``prime_concern``), or as graph-endpoint
slugs (``concept``) explicitly set ``id_column=None`` (and ``store=None`` when no Postgres table
exists). Unbuilt kinds (e.g., Layer C4 ``thought_episode``) stay out of ``KIND_SPECS`` until a
real store exists.

R21 legacy substrate ids stay valid as aliases:
  * ``fenced|entity|referent-<id>`` -> ``referent:<id>``
  * ``concept|orion|world_pulse|label:<label>`` -> ``reading_concept:<slug>``
  * ``concept|world||label:<label>`` -> ``concept:<slug>``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, get_args

from orion import refs as base_refs
from orion.schemas.temporal_self import TemporalSourceKind

RefResolverFn = Callable[[str], Optional[dict[str, Any]]]
StorageKind = Literal["postgres", "postgres_jsonb", "redis", "graph_node"]

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_FENCED_REFERENT_RE = re.compile(r"^fenced\|entity\|referent-([^\s\[\]|]+)$")
_WORLD_PULSE_CONCEPT_RE = re.compile(r"^concept\|orion\|world_pulse\|label:(.+)$")
_WORLD_CONCEPT_RE = re.compile(r"^concept\|world\|\|label:(.+)$")

# Aliases on top of orion.refs.REF_KIND_ALIASES.
EXTRA_KIND_ALIASES: dict[str, str] = {
    "episode_memory_referent": "referent",
    "curiosity_prior": "prior",
    "entity": "referent",
}


def _slugify_label(label: str) -> str:
    slug = _SLUG_RE.sub("-", str(label or "").strip().lower()).strip("-")
    return slug[:160]


@dataclass(frozen=True)
class ExperienceRef:
    """One canonical ``kind:id`` reference for a node in the experience graph."""

    kind: str
    id: str

    @property
    def canonical(self) -> str:
        return f"{self.kind}:{self.id}"

    def __str__(self) -> str:
        return self.canonical


@dataclass(frozen=True)
class KindSpec:
    """Metadata and honest storage location for one experience-graph node kind."""

    kind: str
    store: Optional[str]
    id_column: Optional[str]
    is_experience: bool
    what: str
    storage_kind: StorageKind = "postgres"


@dataclass(frozen=True)
class RefResolution:
    """Result of resolving one ref through ``RefResolverRegistry``."""

    ref: Optional[ExperienceRef]
    ok: bool
    store: str = ""
    data: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    alias_from: Optional[str] = None


def _build_kind_specs() -> dict[str, KindSpec]:
    specs: dict[str, KindSpec] = {}
    for source_kind in get_args(TemporalSourceKind):
        specs[source_kind] = KindSpec(
            kind=source_kind,
            store="temporal_self_event",
            id_column="event_id",
            is_experience=True,
            what=f"temporal_self_event row of source_kind={source_kind}",
            storage_kind="postgres",
        )
    non_experience = (
        KindSpec(
            "act",
            "grammar_acts",
            "act_id",
            False,
            "act ledger row in grammar_acts",
            storage_kind="postgres",
        ),
        KindSpec(
            "arc",
            "temporal_self_arc",
            "arc_id",
            False,
            "Temporal Self arc in temporal_self_arc",
            storage_kind="postgres",
        ),
        KindSpec(
            "reading_concept",
            "world_pulse_read_seed",
            None,
            False,
            "slugged concept label derived from world_pulse_read_seed.handoff_json->concept_candidates (no dedicated SQL column)",
            storage_kind="postgres_jsonb",
        ),
        KindSpec(
            "referent",
            "referent_alias",
            "node_id",
            False,
            "resolved referent node linked from memories or entities",
            storage_kind="postgres",
        ),
        KindSpec(
            "concept",
            None,
            None,
            False,
            "canonical concept slug node (graph endpoint / R21 concept|world||label:<label> alias; no dedicated Postgres table)",
            storage_kind="graph_node",
        ),
        KindSpec(
            "prior",
            "curiosity_run_outcomes",
            None,
            False,
            "curiosity prior belief id inside curiosity_run_outcomes.per_prior jsonb (no dedicated SQL column)",
            storage_kind="postgres_jsonb",
        ),
        KindSpec(
            "person",
            "person",
            "person_id",
            False,
            "person record in the person model",
            storage_kind="postgres",
        ),
        KindSpec(
            "pursuit",
            "orion_pursuit",
            "pursuit_id",
            False,
            "something Orion took up on purpose; the lasting node its pursuit_moment experiences point at",
            storage_kind="postgres",
        ),
        KindSpec(
            "emergence_unlock",
            "emergence_unlock",
            "unlock_id",
            False,
            "Juniper-approved scoped emergence locked-door unlock (sanitized snapshot; wakes a waiting pursuit via record:emergence_unlock:<id>)",
            storage_kind="postgres",
        ),
        KindSpec(
            "prime_concern",
            None,
            None,
            False,
            "concern held in PrimeStateV1 in Redis (PRIME_STATE_KEY; no Postgres table)",
            storage_kind="redis",
        ),
        KindSpec(
            "memory_crystallization",
            "memory_crystallizations",
            "crystallization_id",
            False,
            "crystallized memory artifact",
            storage_kind="postgres",
        ),
        KindSpec(
            "body_state",
            "physiology_state",
            "tick_id",
            False,
            "physiology state snapshot keyed by tick_id in physiology_state",
            storage_kind="postgres",
        ),
    )
    for spec in non_experience:
        specs[spec.kind] = spec
    return specs


KIND_SPECS: dict[str, KindSpec] = _build_kind_specs()


def known_kinds() -> frozenset[str]:
    """Every registered canonical node kind in the experience graph."""
    return frozenset(KIND_SPECS)


def kind_spec(kind: str) -> Optional[KindSpec]:
    """Lookup the ``KindSpec`` for a kind (applying aliases)."""
    norm = EXTRA_KIND_ALIASES.get(kind, base_refs.REF_KIND_ALIASES.get(kind, kind))
    return KIND_SPECS.get(norm)


def _normalize_legacy_alias(raw: str) -> Optional[str]:
    m = _FENCED_REFERENT_RE.match(raw)
    if m:
        return f"referent:{m.group(1)}"
    m = _WORLD_PULSE_CONCEPT_RE.match(raw)
    if m:
        slug = _slugify_label(m.group(1))
        return f"reading_concept:{slug}" if slug else None
    m = _WORLD_CONCEPT_RE.match(raw)
    if m:
        slug = _slugify_label(m.group(1))
        return f"concept:{slug}" if slug else None
    return None


def canonicalize_ref(raw: Any) -> Optional[str]:
    """Normalize any supported ref or R21 legacy alias into ``kind:id``, or None if invalid.

    Never guesses or matches free text: only exact ``kind:id`` forms (plus ``experience:<kind>:<id>``,
    ``REF_KIND_ALIASES``, ``EXTRA_KIND_ALIASES``, and R21 legacy substrate ids) are accepted.
    """
    if isinstance(raw, ExperienceRef):
        return canonicalize_ref(raw.canonical)
    if isinstance(raw, base_refs.RefV1):
        return base_refs.canonical_ref(f"{raw.kind}:{raw.id}")
    text = str(raw or "").strip()
    if not text:
        return None
    legacy = _normalize_legacy_alias(text)
    if legacy is not None:
        return base_refs.canonical_ref(legacy)
    canon = base_refs.canonical_ref(text)
    if canon is None:
        return None
    kind, _, ident = canon.partition(":")
    mapped = EXTRA_KIND_ALIASES.get(kind, kind)
    if mapped != kind:
        return base_refs.canonical_ref(f"{mapped}:{ident}")
    return canon


def parse_ref(raw: Any, *, require_known_kind: bool = False) -> Optional[ExperienceRef]:
    """Parse ``raw`` into a canonical ``ExperienceRef``, or None when invalid."""
    canon = canonicalize_ref(raw)
    if canon is None:
        return None
    kind, _, ident = canon.partition(":")
    if require_known_kind and kind not in KIND_SPECS:
        return None
    return ExperienceRef(kind=kind, id=ident)


def format_ref(kind: str, ident: str, *, require_known_kind: bool = False) -> str:
    """Build and validate one canonical ``kind:id`` string. Raises ``ValueError`` on invalid input."""
    k = str(kind or "").strip()
    i = str(ident or "").strip()
    if not k or not i:
        raise ValueError(f"both kind and id must be non-empty, got kind={kind!r}, id={ident!r}")
    ref = parse_ref(f"{k}:{i}", require_known_kind=require_known_kind)
    if ref is None:
        raise ValueError(f"invalid experience ref: kind={kind!r}, id={ident!r}")
    return ref.canonical


class RefResolverRegistry:
    """One resolver surface for every kind in the experience graph (Layer A2 / R21).

    Callers register per-kind resolvers (pure dict lookups in tests, Postgres / durable-runs readers
    in services) plus an optional shared ``experience_resolver`` for every ``TemporalSourceKind``
    backed by ``temporal_self_event``. When ``base_url`` or ``get_json`` is provided, ``arc`` and
    ``act`` automatically delegate to ``orion.refs.resolve`` so old and new paths share one contract.
    """

    def __init__(
        self,
        *,
        resolvers: Optional[Mapping[str, RefResolverFn]] = None,
        experience_resolver: Optional[RefResolverFn] = None,
        durable_runs_base_url: Optional[str] = None,
        durable_runs_get_json: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self._resolvers: dict[str, RefResolverFn] = {}
        self._experience_resolver = experience_resolver
        self._durable_runs_base_url = durable_runs_base_url
        self._durable_runs_get_json = durable_runs_get_json
        if resolvers:
            for k, fn in resolvers.items():
                self.register(k, fn)

    def register(self, kind: str, resolver: RefResolverFn) -> None:
        norm = EXTRA_KIND_ALIASES.get(kind, base_refs.REF_KIND_ALIASES.get(kind, kind))
        if norm not in KIND_SPECS:
            raise ValueError(f"unknown experience ref kind {kind!r}")
        self._resolvers[norm] = resolver

    def has_resolver(self, kind: str) -> bool:
        spec = kind_spec(kind)
        if spec is None:
            return False
        if spec.kind in self._resolvers:
            return True
        if spec.is_experience and self._experience_resolver is not None:
            return True
        if spec.kind in base_refs.KINDS and (
            self._durable_runs_base_url is not None or self._durable_runs_get_json is not None
        ):
            return True
        return False

    def _resolve_via_base_refs(self, ref: ExperienceRef, alias_from: Optional[str]) -> RefResolution:
        store_name = KIND_SPECS[ref.kind].store or ""
        try:
            ref_v1 = base_refs.RefV1(kind=ref.kind, id=ref.id)  # type: ignore[arg-type]
        except base_refs.ValidationError as exc:
            return RefResolution(
                ref=ref,
                ok=False,
                store=store_name,
                error=base_refs.error_words(exc),
                alias_from=alias_from,
            )
        kwargs: dict[str, Any] = {"base_url": self._durable_runs_base_url}
        if self._durable_runs_get_json is not None:
            kwargs["get_json"] = self._durable_runs_get_json
        res = base_refs.resolve(ref_v1, **kwargs)
        return RefResolution(
            ref=ref,
            ok=res.ok,
            store=store_name,
            data=res.data,
            error=res.error,
            alias_from=alias_from,
        )

    def resolve(self, raw: Any) -> RefResolution:
        """Resolve one ref (canonical or R21 alias). Never raises on lookup failure."""
        raw_text = raw.canonical if isinstance(raw, ExperienceRef) else str(raw or "").strip()
        ref = parse_ref(raw)
        if ref is None:
            return RefResolution(ref=None, ok=False, error=f"invalid ref format: {raw_text[:80]!r}")
        alias_from = raw_text if raw_text != ref.canonical else None
        spec = KIND_SPECS.get(ref.kind)
        if spec is None:
            return RefResolution(
                ref=ref,
                ok=False,
                error=f"unknown ref kind: {ref.kind!r}",
                alias_from=alias_from,
            )

        store_name = spec.store or spec.storage_kind
        fn = self._resolvers.get(ref.kind)
        if fn is None and spec.is_experience and self._experience_resolver is not None:
            fn = lambda ident: self._experience_resolver(f"{ref.kind}:{ident}")  # type: ignore[misc]
        if fn is None and ref.kind in base_refs.KINDS and (
            self._durable_runs_base_url is not None or self._durable_runs_get_json is not None
        ):
            return self._resolve_via_base_refs(ref, alias_from)
        if fn is None:
            return RefResolution(
                ref=ref,
                ok=False,
                store=store_name,
                error=f"no resolver registered for kind {ref.kind!r}",
                alias_from=alias_from,
            )

        try:
            data = fn(ref.id)
        except Exception as exc:  # noqa: BLE001 -- unreachable is unresolved, never "fine"
            return RefResolution(
                ref=ref,
                ok=False,
                store=store_name,
                error=f"{ref.canonical}: resolver error ({type(exc).__name__})",
                alias_from=alias_from,
            )
        if not isinstance(data, dict) or not data:
            return RefResolution(
                ref=ref,
                ok=False,
                store=store_name,
                error=f"{ref.canonical}: not found",
                alias_from=alias_from,
            )
        return RefResolution(ref=ref, ok=True, store=store_name, data=data, alias_from=alias_from)

    def resolve_pair(self, raw_a: Any, raw_b: Any) -> tuple[RefResolution, RefResolution]:
        """Resolve any two refs through the same registry (A2 acceptance check)."""
        return self.resolve(raw_a), self.resolve(raw_b)


__all__ = [
    "EXTRA_KIND_ALIASES",
    "ExperienceRef",
    "KIND_SPECS",
    "KindSpec",
    "RefResolution",
    "RefResolverFn",
    "RefResolverRegistry",
    "StorageKind",
    "canonicalize_ref",
    "format_ref",
    "kind_spec",
    "known_kinds",
    "parse_ref",
]
