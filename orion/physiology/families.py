"""Want families as data: ``config/physiology/families.yaml`` (body economy Patch C1, Organ 3b).

One family per act-ledger actor. Each has a tier (0 never bids, 1 upkeep with a reserved share,
2 discretionary), a prior weight (Juniper's instinct, fading as evidence grows), a deferrable
window, acceptable lanes and how the act is placed on them. Pure parsing plus one file read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA_VERSION = 1
# The regulate signals a family can declare it handles (Orion Prime step 3, orion/physiology/prime_charge.py).
RECEPTORS: tuple[str, ...] = ("slow", "quicken")
FIXED_COST_FIELDS = frozenset({"seconds", "gpu_seconds", "tokens", "watts", "juniper_msgs", "claude_limit_events"})
# Where a family's hunger clock starts (orion/physiology/appetite.py ``hunger``). ``last_close`` (the default, the R2
# drive): the family's last act close resets it. ``want_opened``: each want's own ``opened_at`` -- for a family whose
# wants are debts with their own birth time, not a recurring drive. durable.intention (#3640, Juniper 2026-11-18): a
# take-on's rank is the age of the promise, so its want opens at the promise's time and no other promise's close
# resets it.
HUNGER_FROM: tuple[str, ...] = ("last_close", "want_opened")
# Keys parse_families accepts. `priority` / `bids` are declared for the one-scale gate (PR #4415)
# but not yet stored on FamilyConfig -- the market still uses written `tier` until a later step.
# Refusing anything else stops an unread typo (e.g. `prioirty:`) from sitting inert for months.
KNOWN_FAMILY_KEYS = frozenset({
    "tier", "priority", "bids", "prior_weight", "deferrable_window_s", "lanes",
    "placement", "fixed_cost", "note", "receptors", "weighted", "hunger_from", "event_rank",
})
# What an event want of the family is ranked by. history: its percentile among the family's past event wants (the rule
# since attention patch 1). salience: its own salience, always -- for a family whose events are all already in their
# source's top tenth, where a rank among them is close to a random number (attention winner design, step 3).
EVENT_RANK = ("history", "salience")


@dataclass(frozen=True)
class FamilyConfig:
    family: str
    tier: int
    prior_weight: float = 1.0
    deferrable_window_s: float = 0.0
    lanes: tuple[str, ...] = ()
    placement: str = "one_of"          # one_of | fixed
    fixed_cost: Mapping[str, float] = field(default_factory=dict)
    note: str = ""
    # Prime's regulate signals this family handles (orion/physiology/prime_charge.py DIRECTIONS). Empty:
    # a signal to it is refused by Prime and ignored by the market (design section 4.2).
    receptors: tuple[str, ...] = ()
    # In its tier's weight normalization (orion/physiology/weights.py). false: the family's weight is its
    # prior and it does not move the tier's mean. For a family that never closes acts of its own (dream
    # compaction's consent asks): its target would sit at the prior forever and shift every other family's
    # weight in the tier (review finding, attention patch 3d).
    weighted: bool = True
    # HUNGER_FROM: where this family's hunger clock starts.
    hunger_from: str = "last_close"
    # EVENT_RANK: what an event want of this family is ranked by.
    event_rank: str = "history"

    @property
    def bids(self) -> bool:
        return self.tier in (1, 2)


@dataclass(frozen=True)
class FamiliesConfig:
    families: Mapping[str, FamilyConfig]

    def get(self, family: str) -> Optional[FamilyConfig]:
        return self.families.get(family)

    def in_tier(self, tier: int) -> list[str]:
        return sorted(f for f, c in self.families.items() if c.tier == tier)


def parse_families(doc: Any) -> FamiliesConfig:
    if not isinstance(doc, dict) or doc.get("version") != SCHEMA_VERSION:
        raise ValueError(f"families config must be a mapping with version: {SCHEMA_VERSION}")
    raw = doc.get("families")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("families: must be a non-empty mapping")
    out: dict[str, FamilyConfig] = {}
    for name, body in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"bad family name {name!r}")
        body = body or {}
        if not isinstance(body, dict):
            raise ValueError(f"{name}: must be a mapping")
        unknown = sorted(set(body) - KNOWN_FAMILY_KEYS)
        if unknown:
            raise ValueError(f"{name}: unknown key(s) {unknown}; known keys are {sorted(KNOWN_FAMILY_KEYS)}")
        tier = body.get("tier")
        if tier not in (0, 1, 2):
            raise ValueError(f"{name}: tier must be 0, 1 or 2, got {tier!r}")
        prior = float(body.get("prior_weight", 1.0))
        if not (math.isfinite(prior) and prior > 0):
            raise ValueError(f"{name}: prior_weight must be finite and > 0")
        window = float(body.get("deferrable_window_s", 0.0))
        if not (math.isfinite(window) and window >= 0):
            raise ValueError(f"{name}: deferrable_window_s must be finite and >= 0")
        lanes = body.get("lanes") or []
        if not isinstance(lanes, list) or not all(isinstance(x, str) and x for x in lanes):
            raise ValueError(f"{name}: lanes must be a list of pool roles")
        if any(x.startswith("lane:") for x in lanes):
            raise ValueError(f"{name}: lanes are pool roles, without the 'lane:' prefix")
        placement = body.get("placement", "one_of")
        if placement not in ("one_of", "fixed"):
            raise ValueError(f"{name}: placement must be one_of or fixed")
        fixed = body.get("fixed_cost") or {}
        if not isinstance(fixed, dict) or not set(fixed) <= FIXED_COST_FIELDS:
            raise ValueError(f"{name}: fixed_cost keys must be in {sorted(FIXED_COST_FIELDS)}")
        receptors = body.get("receptors") or []
        if not isinstance(receptors, list) or not set(receptors) <= set(RECEPTORS):
            raise ValueError(f"{name}: receptors must be a list drawn from {list(RECEPTORS)}")
        if receptors and tier == 0:
            raise ValueError(f"{name}: a Tier 0 family never bids, so a charge on its bids cannot reach it")
        weighted = body.get("weighted", True)
        if not isinstance(weighted, bool):
            raise ValueError(f"{name}: weighted must be true or false")
        hunger_from = body.get("hunger_from", "last_close")
        if hunger_from not in HUNGER_FROM:
            raise ValueError(f"{name}: hunger_from must be one of {list(HUNGER_FROM)}")
        event_rank = body.get("event_rank", "history")
        if event_rank not in EVENT_RANK:
            raise ValueError(f"{name}: event_rank must be one of {list(EVENT_RANK)}")
        if tier != 0 and window <= 0:
            raise ValueError(f"{name}: a bidding family needs deferrable_window_s > 0 (its hunger clock)")
        out[name] = FamilyConfig(family=name, tier=int(tier), prior_weight=prior, deferrable_window_s=window,
                                 lanes=tuple(lanes), placement=placement,
                                 fixed_cost={k: float(v) for k, v in fixed.items()}, note=str(body.get("note") or ""),
                                 receptors=tuple(dict.fromkeys(str(r) for r in receptors)), weighted=weighted,
                                 hunger_from=hunger_from, event_rank=event_rank)
    return FamiliesConfig(families=out)


def load_families(path: str | Path) -> tuple[Optional[FamiliesConfig], Optional[str]]:
    """(config, None) or (None, reason). Never raises."""
    import yaml

    p = Path(path)
    try:
        text = p.read_text()
    except FileNotFoundError:
        return None, f"missing:{p.name}"
    except OSError as exc:
        return None, f"read_failed:{p.name}:{type(exc).__name__}"
    try:
        return parse_families(yaml.safe_load(text)), None
    except Exception as exc:  # noqa: BLE001 -- a malformed config is a reason, not a crash
        return None, f"malformed:{p.name}:{str(exc)[:160]}"


def body_lanes(pool: Any) -> frozenset[str]:
    """The lane names the body can read: every role in ``config/gpu_pool.yaml`` (a path or its parsed doc).

    ``orion/physiology/body.py`` builds one ``lane:<role>`` constraint per pool role (leases and pool
    state name roles, never work classes), and Choice prices a family's lane only through that
    constraint. A lane that is not a role (e.g. the ``metacog`` work class, a seat until 2026-11-13)
    is never read, so a want naming only such lanes is deferred ``no_acceptable_lane`` forever.
    """
    if isinstance(pool, (str, Path)):
        import yaml

        pool = yaml.safe_load(Path(pool).read_text(encoding="utf-8")) or {}
    roles = pool.get("roles") if isinstance(pool, dict) else None
    if not isinstance(roles, dict) or not roles:
        raise ValueError("gpu pool config must have a non-empty 'roles' mapping")
    return frozenset(str(r) for r in roles)


__all__ = ["FamiliesConfig", "FamilyConfig", "RECEPTORS", "body_lanes", "load_families", "parse_families"]
