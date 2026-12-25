"""Rule R33: no exploration model call on a lane that is full (issue #5619).

The rule is in docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md. A lane is a pool role of config/gpu_pool.yaml. A queued
request has no role yet, so it waits on every role of its class. A call that may use a set of roles is refused while either holds:

a. a request that waits now, and shares a role with that set, has waited ``lane_full_wait_s`` or longer;
b. in the last 10 minutes such a request gave up in the queue (its caller cancelled it, or its deadline came) after ``lane_gave_up_wait_s`` or longer. Many callers give up near 300 s, so
   (a) alone would never see them.

Both numbers are in config/rhythm/clocks.yaml. The pool's own live table ``gpu_pool_leases`` is read, never the event log. A read that fails is
the caller's to handle: it is not "the lane is free".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping, Optional

import yaml

from orion.gpu_pool.config import PoolConfig, load_pool_config

GAVE_UP_WINDOW_S = 600.0

# At most one row: the longest wait that makes the lane full. The database's own clock, because it wrote the times.
LANE_FULL_SQL = """
SELECT lease_id, work_class, status, wait_s FROM (
  SELECT lease_id, work_class, status, extract(epoch FROM (CASE WHEN status = 'queued' THEN now() ELSE updated_at END)
                                                 - coalesce(queued_since, created_at))::float8 AS wait_s
    FROM gpu_pool_leases
   WHERE work_class = ANY(%(classes)s)
     AND (status = 'queued'
          -- The pool stores a cancelled request as released, with no grant since it last queued.
          OR (status IN ('released', 'unavailable') AND (granted_at IS NULL OR granted_at < queued_since)
              AND updated_at > now() - make_interval(secs => %(window)s)))) w
 WHERE wait_s >= CASE WHEN status = 'queued' THEN %(full)s ELSE %(gave_up)s END
 ORDER BY (status = 'queued') DESC, wait_s DESC LIMIT 1
"""


@dataclass(frozen=True)
class LaneRule:
    """The rule for one gateway route: which classes share a lane with it, and when a lane is full."""

    route: str
    roles: tuple[str, ...]
    classes: tuple[str, ...]
    full_wait_s: float
    gave_up_wait_s: float

    @property
    def params(self) -> dict[str, Any]:
        return {"classes": list(self.classes), "window": GAVE_UP_WINDOW_S, "full": self.full_wait_s, "gave_up": self.gave_up_wait_s}

    def why_full(self, row: Optional[Mapping[str, Any]]) -> Optional[str]:
        """The row of LANE_FULL_SQL in words, or None when the lane is not full. It names the lease, so a no can be checked afterwards (R33)."""
        if row is None:
            return None
        wait = float(row["wait_s"])
        if row["status"] == "queued":
            return f"lane_full: a {row['work_class']} request has waited {wait:.0f} s (lease {row['lease_id']})"
        return f"lane_full: a {row['work_class']} request gave up after {wait:.0f} s (lease {row['lease_id']})"


def sharing(cfg: PoolConfig, roles: Collection[str]) -> tuple[str, ...]:
    """The classes a request of which waits on at least one of these roles."""
    return tuple(sorted(name for name, c in cfg.classes.items() if set(c.roles) & set(roles)))


def lane_rule(route: str, *, root: Optional[Path] = None, cfg: Optional[PoolConfig] = None) -> LaneRule:
    """Raises when the route or one of the two numbers is not there: a rule without its limits would let everything through."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    cfg = cfg or load_pool_config(root / "config/gpu_pool.yaml")
    said = yaml.safe_load((root / "config/rhythm/clocks.yaml").read_text(encoding="utf-8")) or {}
    limits = [said.get(k) for k in ("lane_full_wait_s", "lane_gave_up_wait_s")]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0 for x in limits):
        raise ValueError(f"clocks.yaml: lane_full_wait_s and lane_gave_up_wait_s must be seconds above 0, not {limits}")
    roles = tuple(cfg.classes[cfg.routes[route].work_class].roles)
    return LaneRule(route=route, roles=roles, classes=sharing(cfg, roles), full_wait_s=float(limits[0]), gave_up_wait_s=float(limits[1]))


__all__ = ["GAVE_UP_WINDOW_S", "LANE_FULL_SQL", "LaneRule", "lane_rule", "sharing"]
