"""Which act actors bet ``output_used`` (act consequence bets, Patch 1b). One helper every act producer calls.

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, Patch 1b (#3953).

``act_signal_for(verb, actor, horizon_sec=..., basis=...)`` returns the three ``ActExpectV1`` fields a producer
passes to ``build_act`` (``**act_signal_for(...)``):

* actor listed in ``config/grammar/output_used_families.yaml``: ``output_used``, Juniper's 24 h horizon
  (``OUTPUT_USED_HORIZON_SEC``), and a basis that says so and keeps the producer's own words. The horizon
  comes with the switch, so an actor cannot switch without it.
* any other actor: ``artifact_produced`` with the producer's own horizon and basis, unchanged.

The decision is per actor, not per verb (#4004 Q7: ``look`` is two actors). The verb is in the call so
every call site names the act it opens, and the log line names both.

A producer's "I made it" close (value 1) of an ``output_used`` act does not close it; the resolver does
(orion/grammar/output_used.py). Its "nothing made" close (value 0) is a graded 0.

The file is read once per process. A missing file logs it (info) and switches nobody: that is the state
of every service image that does not open a listed actor's acts, so this process cannot tell a missed COPY
from an image that never needed the file. Two checks catch a missed one: tests/test_output_used_families.py
(CI) keeps every listed actor's producer image carrying the file, and the rollout gate
(orion/grammar/evals/output_used_rollout_gate.py) fails a listed actor that opens ``artifact_produced`` after
its first ``output_used`` act (``stale_opens``, read from the ledger).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
FAMILIES_PATH = REPO_ROOT / "config" / "grammar" / "output_used_families.yaml"

ARTIFACT_PRODUCED_SIGNAL = "artifact_produced"
OUTPUT_USED_SIGNAL = "output_used"
# Juniper's default (spec "Horizon (Q5)"): all 19 observed world-pulse uses in 14 d landed inside 24 h.
OUTPUT_USED_HORIZON_SEC = 86400.0
# Rollout gate (spec Q9): an actor switches only if its observed cite-lag max is under half the horizon.
ROLLOUT_MAX_LAG_SEC = OUTPUT_USED_HORIZON_SEC / 2
# Never switch (spec Q8, #4008): the review loop must not grade itself.
NEVER_SWITCH = frozenset({"durable.session_roundup"})
# ActExpectV1.basis has no length cap, but the ledger column is read in tables; keep the carried text short.
_PRODUCER_BASIS_KEEP = 300

_CACHE: dict[str, frozenset[str]] = {}


def parse_output_used_actors(doc: Any) -> frozenset[str]:
    """The listed actors, validated. Raises ValueError on a malformed file (a typo must fail loudly in CI)."""
    if doc is None:
        return frozenset()
    if not isinstance(doc, Mapping):
        raise ValueError("output_used_families.yaml: top level must be a mapping with 'actors'")
    extra = set(doc) - {"actors"}
    if extra:
        raise ValueError(f"output_used_families.yaml: unknown keys {sorted(extra)}")
    actors = doc.get("actors") or []
    if not isinstance(actors, list):
        raise ValueError("output_used_families.yaml: 'actors' must be a list of actor names")
    seen: set[str] = set()
    for a in actors:
        if not isinstance(a, str) or not a.strip() or a != a.strip():
            raise ValueError(f"output_used_families.yaml: bad actor entry {a!r}")
        if "." not in a:
            # Actors are dotted ("hub.retro_watch"); a bare word is a verb ("look") or a typo.
            raise ValueError(f"output_used_families.yaml: {a!r} is not an actor name (actors look like 'hub.retro_watch')")
        if a in NEVER_SWITCH:
            raise ValueError(f"output_used_families.yaml: {a!r} must never bet output_used")
        if a in seen:
            raise ValueError(f"output_used_families.yaml: {a!r} listed twice")
        seen.add(a)
    return frozenset(seen)


def load_output_used_actors(path: Optional[Path] = None) -> frozenset[str]:
    """The listed actors from disk (cached per path). A missing file switches nobody (logged once)."""
    p = Path(path) if path is not None else FAMILIES_PATH
    key = str(p)
    if key not in _CACHE:
        if not p.exists():
            # Expected in images that open no listed actor's acts; tests/test_output_used_families.py keeps every
            # listed actor's producer image carrying the file.
            logger.info("output_used_families_missing path=%s no actor bets output_used in this process", p)
            _CACHE[key] = frozenset()
        else:
            import yaml

            _CACHE[key] = parse_output_used_actors(yaml.safe_load(p.read_text(encoding="utf-8")))
    return _CACHE[key]


def output_used_basis(producer_horizon_sec: float, producer_basis: str) -> str:
    kept = producer_basis.strip()
    if len(kept) > _PRODUCER_BASIS_KEEP:
        kept = kept[: _PRODUCER_BASIS_KEEP - 3] + "..."
    return (
        f"output_used by {OUTPUT_USED_HORIZON_SEC:.0f}s: a different organ used this act's output (cited an "
        "experience of the act's own organ on its turn, or its downstream-use row reads used); Juniper's 24 h "
        f"horizon (act consequence bets #3953, Patch 1b). Producer's own deadline {producer_horizon_sec:.0f}s: {kept}"
    )


def act_signal_for(verb: str, actor: str, *, horizon_sec: float, basis: str,
                   actors: Optional[frozenset[str]] = None) -> dict[str, Any]:
    """``signal_id``, ``horizon_sec`` and ``basis`` for an act this producer is about to open.

    ``horizon_sec`` / ``basis`` are the producer's own (its artifact deadline). ``actors`` overrides the
    file (tests)."""
    listed = load_output_used_actors() if actors is None else actors
    if actor in listed and actor not in NEVER_SWITCH:
        logger.debug("act_signal output_used verb=%s actor=%s", verb, actor)
        return {"signal_id": OUTPUT_USED_SIGNAL, "horizon_sec": OUTPUT_USED_HORIZON_SEC,
                "basis": output_used_basis(horizon_sec, basis)}
    return {"signal_id": ARTIFACT_PRODUCED_SIGNAL, "horizon_sec": horizon_sec, "basis": basis}


# The registry side of the output_used join. It lives here and not in output_used.py because that module needs
# sqlalchemy, and orion-mind (orion/act_consequence.py citing_sql_params) has none.
@dataclass(frozen=True)
class ActOutputKinds:
    """Arrays the due query joins on: (actor, organ) and (actor, experience kind) pairs from the registry."""

    actors: tuple[str, ...]
    organs: tuple[str, ...]
    kind_actors: tuple[str, ...]
    kinds: tuple[str, ...]

    def params(self) -> dict[str, list[str]]:
        return {"actors": list(self.actors), "organs": list(self.organs),
                "kind_actors": list(self.kind_actors), "kinds": list(self.kinds)}


def act_output_kinds(organs: Mapping[str, Any], organ_of: Mapping[str, str]) -> ActOutputKinds:
    """From the organ registry (``OrganRegistry.raw``, organ name -> its entry, and ``organ_of``): each act
    actor (an organ's ``families`` entry) -> its organ, and -> each experience kind of that organ. An actor
    no organ lists has no experience link path (downstream only)."""
    actors: list[str] = []
    actor_organs: list[str] = []
    kind_actors: list[str] = []
    kinds: list[str] = []
    for organ, spec in sorted((organs or {}).items()):
        # An act's own grade row (action_outcome, the prediction organ's kind) is never its output.
        organ_kinds = sorted(k for k, o in organ_of.items() if o == organ and k != "action_outcome")
        for actor in (spec or {}).get("families") or []:
            actors.append(str(actor))
            actor_organs.append(str(organ))
            for kind in organ_kinds:
                kind_actors.append(str(actor))
                kinds.append(kind)
    return ActOutputKinds(tuple(actors), tuple(actor_organs), tuple(kind_actors), tuple(kinds))
