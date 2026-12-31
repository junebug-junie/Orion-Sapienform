"""Load and validate ``config/gpu_pool.yaml``.

The YAML names roles and cards, never models. Everything model-dependent (VRAM footprint,
context per slot, vision) is resolved later against the *discovered* ``llm_profiles.yaml``
profile, so replacing a model file never needs an edit here.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator, model_serializer

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "gpu_pool.yaml"
# ``perception`` (2026-10-23, docs/superpowers/specs/2026-10-23-organism-body-economy-design.md,
# Patch A0): Orion's senses -- vision-council scene reads. Below Juniper's turn, above Orion's own
# system/background work, and never shed by heat (``orion/gpu_pool/shed.py`` can only block
# SHEDDABLE). A config file that predates it (no ``perception`` in ``priorities:``) still loads:
# the validator inserts it just below ``interactive``. That is what lets this code ship to every
# loader -- including circe's lane controller, which reads the live checkout's YAML -- before any
# YAML names it.
# ``starved`` (2026-11-03, Orion Prime reliability): Orion's own work whose last try already lost
# its whole seat wait to the queue. Below perception, above system, so it goes ahead of other
# system work by priority instead of by arrival; shed by heat like system (shed.py SHEDDABLE).
# The word is the scheduling one: work that keeps losing to higher-priority work is starved.
# A config file that predates it still loads: the validator inserts it just above ``system``.
# The ordered list and Priority alias live in orion.physiology.scale (one source).
from orion.physiology.scale import PRIORITIES, Priority
from orion.schemas.gpu_pool import EngineBackend
# Pool-side swap preconditions (stage 4 spec, "Guards"). A guard named here must be one the
# scheduler evaluates; the scheduler side lands with the actuation engine (stage 4.3).
SwapGuard = Literal["thermal"]   # visual_baseline deleted in stage 5.4
SWAP_GUARDS = get_args(SwapGuard)


class RetryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_attempts: int = Field(3, ge=1, le=20)
    base_sec: float = Field(5, gt=0)
    max_sec: float = Field(300, gt=0)

    def delay(self, attempt: int) -> float:
        return min(self.max_sec, self.base_sec * (2 ** max(0, attempt - 1)))


class Defaults(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clawback_grace_sec: float = Field(60, ge=0)
    request_lease_ttl_sec: float = Field(30, gt=0)
    hold_lease_ttl_sec: float = Field(90, gt=0)
    swap_cooldown_sec: float = Field(600, ge=0)
    swap_after_wait_sec: float = Field(30, ge=0)
    swap_idle_unload_sec: float = Field(300, ge=0)
    backlog_max_age_sec: float = Field(86400, gt=0)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    # Stage 4 (docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md).
    # Parsed and validated from 4.1; read by the hold/actuation engine from 4.3.
    hold_clawback_grace_sec: float = Field(600, ge=0)   # a recalled hold finishes its current node within this
    # A swap seat drained only because BACKGROUND owner work is waiting (today: every diffusion
    # job) gives a running hold this long instead, so a ~1 min image does not kill a 10-60 min
    # reading/curiosity turn (live 10-28..11-04: 81 turns killed by gpu2 drains). A non-background
    # owner arriving later still gets hold_clawback_grace_sec, counted from the recall.
    background_drain_grace_sec: float = Field(3600, ge=0)
    # #3391: a background-priority hold is taken back once it has been granted this long without a
    # break, whatever its work class and role (reason ``background_max_hold``, then the normal
    # hold_clawback_grace_sec). One trial hold kept the agent lane 25,126 s (7 h) on 2026-11-13
    # while 215 of Orion's acts waited; before this only the gpu2 swap seat had a clock. 9000 s is
    # that seat's own limit (2.5 h, Juniper 2026-09-29) and sits above every hold Orion's own work
    # took 11-05..11-15 (1,650 durable-run holds: p50 337 s, p99 5,761 s, max 8,545 s). A
    # retryable hold (every durable run) is re-queued in its old place, not failed, so it may be
    # granted again at once when nothing of higher priority waits. Operator holds (the Hub button,
    # interactive) are exempt. None = no background cap (rollback for #3391 without touching system).
    background_max_hold_sec: float | None = Field(9000, gt=0)
    # One-scale Q6 / issue #4305 (2026-12-04; Orion r3 on PR #4415): system-priority holds get their
    # own clock, default same 9000 s. Independent of background_max_hold_sec so a bad system deploy
    # can be rolled back without reopening the 25,126 s background hole. None = no system cap.
    system_max_hold_sec: float | None = Field(9000, gt=0)
    # H7 (2026-12-08, Juniper): on a role a durable-run hold BORROWS, the role's owner may run its
    # one-off calls in that hold's gap whatever their priority, and such calls do not recall the
    # hold -- until one of them has waited this long for a slot; then the hold is recalled
    # (owner_waiting) as before. Live 12-07..12-08: 22 session-roundup holds on the lent chat card
    # were recalled within seconds of their grant by ~10 s orion-mind calls the gap could have
    # served. Owner holds, card_unlent and urgent rules are unchanged. 0 or None = rollback: the
    # old rule exactly (any owner demand recalls the borrowing hold; H3 strict priority only).
    owner_gap_wait_sec: float | None = Field(30, ge=0)
    swap_min_residency_sec: float = Field(600, ge=0)    # after a seat unloads, evicted residents stay this long
    actuate_ack_sec: float = Field(10, gt=0)            # no "accepted" within this -> actuator_unreachable
    # Urgent (docs/superpowers/specs/2026-09-28-urgent-curiosity-and-hardware-watch-design.md).
    urgent_preempt_grace_sec: float = Field(5, ge=0)    # a hold paused for urgent work gets this long, then is aborted + re-queued in place
    urgent_max_concurrent: int = Field(3, ge=0)         # active urgent leases at once; 0 = urgent behaves like background (rollback)


class HostSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    address: str


class ExtraHostSpec(BaseModel):
    """A second GPU node (``hosts:``). Its cards say ``host: <name>``; the pool's own ``host`` stays
    the default for every card that names none."""
    model_config = ConfigDict(extra="forbid")
    address: str


class ActuatorSpec(BaseModel):
    """A host-local actuator the pool routes GpuActuateV1 to by name (stage 4: circe's
    orion-gpu-lane-controller)."""
    model_config = ConfigDict(extra="forbid")
    host: str


class CardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vram_gb: float = Field(gt=0)
    lendable: bool = False
    index: int | None = Field(None, ge=0)   # the card's host's CUDA device number for this card
    host: str | None = None                 # a ``hosts:`` name; None = the pool's ``host``


def ready_body_ok(body: Any) -> bool:
    """The one readiness contract for a ``launch.ready`` path, shared by the lane controller (its
    wait after ``up``) and the pool's discovery probe: a JSON object saying ``{"ready": true}``
    (diffusion-host /ready) or ``{"status": "ok"}`` (llama.cpp /health). Anything else is not ready.
    The caller also requires a 2xx: diffusion-host answers 503 when not ready."""
    return isinstance(body, dict) and (body.get("ready") is True or body.get("status") == "ok")


def _http_path(value: str) -> str:
    if not value.startswith("/"):
        raise ValueError(f"{value!r} must be an HTTP path starting with '/'")
    return value


class DrainSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    set_path: str = Field(alias="set")     # POST {"draining": true} here
    status: str                            # poll until in_flight is false

    @field_validator("set_path", "status")
    @classmethod
    def _paths(cls, value: str) -> str:
        return _http_path(value)


class LaunchSpec(BaseModel):
    """How the role's actuator starts and stops it (stage 4 spec, "YAML shape"). The pool never
    sends a container name: the actuator acts only on what its own copy of this file says here."""
    model_config = ConfigDict(extra="forbid")
    actuator: str
    compose: str                           # repo-relative compose file
    env_file: str | None = None            # repo-relative; its committed template is <env_file>_example
    service: str                           # compose service name
    compose_profile: str | None = None
    # Stage 5 meaning: the COMPOSE INTERPOLATION variable the actuator sets from the cards' index.
    # check_launch requires every device entry of the service to be exactly ${cuda_env} or
    # ${cuda_env:-<index>}, never a literal, so the actuator can always move the role.
    cuda_env: str = Field(pattern=r"^[A-Z_][A-Z0-9_]*$")
    # Stage 5: a model choice per role. profile_var is the compose interpolation variable the
    # actuator sets to the chosen config/llm_profiles.yaml profile (the service's LLM_PROFILE_NAME
    # must be ${profile_var} or ${profile_var:-...}); profiles is the allow-list, first = default.
    # No profiles -> the pool sends profile=None and compose's default fills the seat.
    profile_var: str | None = Field(None, pattern=r"^[A-Z_][A-Z0-9_]*$")
    profiles: list[str] = Field(default_factory=list)
    drain: DrainSpec | None = None
    ready: str = "/health"
    timeout_sec: float = Field(600, gt=0)

    @field_validator("compose", "env_file")
    @classmethod
    def _repo_relative(cls, value: str | None) -> str | None:
        if value is not None and (value.startswith("/") or ".." in Path(value).parts):
            raise ValueError(f"{value!r} must be a repo-relative path")
        return value

    @field_validator("ready")
    @classmethod
    def _ready_path(cls, value: str) -> str:
        return _http_path(value)

    @model_validator(mode="after")
    def _profiles_shape(self):
        if self.profiles and self.profile_var is None:
            raise ValueError("launch.profiles needs launch.profile_var (the variable the actuator sets)")
        if len(set(self.profiles)) != len(self.profiles):
            raise ValueError("launch.profiles has duplicates")
        if self.profile_var is not None and self.profile_var == self.cuda_env:
            raise ValueError("launch.profile_var and launch.cuda_env must be different variables")
        return self


class SwapSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evicts: list[str] | Literal["all"]
    # Stage 5.6 deleted the stage-4 bridge verbs (`load`/`unload`); extra="forbid" refuses a YAML
    # that still carries them. A seat is actuated only through the `launch` on itself and every
    # role it evicts.
    after_wait_sec: float | None = Field(None, ge=0)   # per-seat override of defaults.swap_after_wait_sec
    guards: list[SwapGuard] = Field(default_factory=list)
    # Warm standby (Juniper 2026-10-14: "gpu2 should not sit idle while agent work exists"):
    # "warm" keeps the seat LOADED whenever what it evicts is idle -- loaded with no demand once
    # the residents have been idle for standby_after_idle_sec, never unloaded for being idle, and
    # not drained on a max_hold_sec clock. A resident's own demand still drains and unloads it
    # exactly as before. Guards, cooldown, min_residency and any active shed block the warm load.
    # "off" = load on demand only (after_wait_sec), unload after swap_idle_unload_sec.
    standby: Literal["off", "warm"] = "off"
    standby_after_idle_sec: float = Field(900, ge=0)
    # After a load of this seat that did not succeed (warm or demand), no warm load for this long (the generic swap cooldown is
    # 600 s): a seat that cannot start must not drain and restore diffusion every 10 minutes.
    standby_retry_after_fail_sec: float = Field(3600, ge=0)

    @model_validator(mode="after")
    def _unique_guards(self):
        if len(set(self.guards)) != len(self.guards):
            raise ValueError("swap.guards has duplicates")
        return self


class RoleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # strata: an engine that serves llama.cpp's /props shape, so discovery confirms it the same way;
    # the gateway sends it OpenAI/Anthropic calls but never llama.cpp-only endpoints (/completion).
    # lapilli: the same /props shape and rule, but it holds JSON to its schema while it writes, so the
    # gateway leaves its answers alone (services/orion-lapilli-host).
    backend: EngineBackend = "llamacpp"
    kind: Literal["llm", "service"]
    cards: list[str] = Field(min_length=1)
    owner: list[str] = Field(default_factory=list)
    port: int = Field(ge=1, le=65535)
    slots: int | None = Field(None, ge=1)  # services only; llm slots are discovered
    vram_gb: float | None = Field(None, gt=0)  # services only; llm VRAM comes from the profile
    health: str = "/health"
    swap: SwapSpec | None = None
    launch: LaunchSpec | None = None
    operator_only: bool = False
    max_hold_sec: float | None = Field(None, gt=0)
    # Stage 7.3 (docs/superpowers/specs/2026-09-30-gpu-pool-stage7-concurrency.md): how many
    # durable-run holds this role may carry before a non-urgent one waits -- urgent holds count toward
    # it and may stack past it, bounded by slots (each holds one slot; a run never holds
    # two). 1 = the old "one hold per role" rule. The scheduler clamps it to the discovered slots and
    # says so (scheduler.hold_cap; the pool's /health ``holds`` block and a warning log line).
    max_holds: int = Field(1, ge=1)
    # Slots kept for one-off calls (no hold): a hold is granted only while holds < slots - this. It never
    # takes away the role's first hold (a 1-slot role still runs one run). 0 = holds may fill every slot
    # up to max_holds and one-off calls share the runs' gaps (rule H3).
    reserve_one_off_slots: int = Field(0, ge=0)
    # Stage 5: roles that must never compute at the same time as this one (same card). Symmetric:
    # the scheduler places nothing on R while a lease is active on a role R lists or that lists R.
    serialize_with: list[str] = Field(default_factory=list)

    @property
    def discovery_path(self) -> str:
        """The path discovery probes for a ``kind: service`` role. A launch-managed service is
        probed on its ``launch.ready`` path -- the same one the lane controller trusts -- not on
        ``health``. Incident 2026-10-16 -> 10-20: diffusion-host's /health answered 200 for 4 days
        while it could not generate (the gpu2 seat held the card), so the pool saw both sides of the
        card "up" and never cleared the fault. llm roles ignore this (discovery reads /props)."""
        if self.kind == "service" and self.launch is not None:
            return self.launch.ready
        return self.health

    @property
    def discovery_strict(self) -> bool:
        """True = the probe must pass ``ready_body_ok`` on a 2xx, not just answer below 500."""
        return self.kind == "service" and self.launch is not None

    @model_serializer(mode="wrap")
    def _wire(self, handler):
        data = handler(self)
        # Existing pool snapshots and actuator digests must stay byte-compatible.
        if self.backend == "llamacpp":
            data.pop("backend", None)
        return data

    @field_validator("owner", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _service_shape(self):
        if self.kind == "service" and (self.slots is None or self.vram_gb is None):
            raise ValueError("service roles must declare slots and vram_gb (no profile to discover)")
        # A service declares its slots, so an impossible hold limit is refused here. An llm role's
        # slots are discovered: the scheduler clamps to them at run time (scheduler.hold_cap).
        if self.slots is not None and self.max_holds > self.slots:
            raise ValueError(f"max_holds {self.max_holds} > slots {self.slots}")
        return self


class ClassSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    roles: list[str] = Field(min_length=1)
    on_unavailable: Literal["wait", "backlog", "fail"] = "wait"


class RouteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    work_class: str = Field(alias="class")
    priority: Priority = "system"


class PoolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    host: HostSpec
    hosts: dict[str, ExtraHostSpec] = Field(default_factory=dict)   # GPU nodes besides ``host``
    defaults: Defaults = Field(default_factory=Defaults)
    actuators: dict[str, ActuatorSpec] = Field(default_factory=dict)
    priorities: list[str] = Field(default_factory=lambda: list(PRIORITIES))
    cards: dict[str, CardSpec]
    roles: dict[str, RoleSpec]
    classes: dict[str, ClassSpec]
    routes: dict[str, RouteSpec] = Field(default_factory=dict)
    # Durable-run holds on non-LLM roles (diffusion). Read by durable-runs' hold placement
    # only; the gateway serves ``routes`` and never lists these as models.
    hold_routes: dict[str, RouteSpec] = Field(default_factory=dict)
    digest: str = ""
    source_text: str = Field("", exclude=True, repr=False)
    _serial: dict[str, list[str]] = PrivateAttr(default_factory=dict)   # serialize_with, symmetric

    @field_validator("routes", "hold_routes", mode="before")
    @classmethod
    def _route_shorthand(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        return {k: ({"class": v} if isinstance(v, str) else v) for k, v in value.items()}

    @field_validator("priorities", mode="after")
    @classmethod
    def _insert_perception(cls, value: list[str]) -> list[str]:
        """Pre-perception configs list four priorities; slot ``perception`` in below ``interactive``.
        Pre-starved configs lack ``starved``; slot it in just above ``system``."""
        out = list(value)
        if "perception" not in out and "interactive" in out:
            out.insert(out.index("interactive") + 1, "perception")
        if "starved" not in out and "system" in out:
            out.insert(out.index("system"), "starved")
        return out

    @model_validator(mode="after")
    def _cross_refs(self):
        errors: list[str] = []
        if sorted(self.priorities) != sorted(PRIORITIES):
            errors.append(f"priorities must be a permutation of {PRIORITIES}")
        if self.host.name in self.hosts:
            errors.append(f"hosts: {self.host.name} is the pool host; list only the other nodes")
        for card, spec in self.cards.items():
            if spec.host is not None and spec.host != self.host.name and spec.host not in self.hosts:
                errors.append(f"card {card}: unknown host {spec.host}")
        for name, role in self.roles.items():
            for card in role.cards:
                if card not in self.cards:
                    errors.append(f"role {name}: unknown card {card}")
            if len({self.card_host(c) for c in role.cards if c in self.cards}) > 1:
                errors.append(f"role {name}: cards span hosts (one server serves a role)")
            for owner in role.owner:
                if owner not in self.classes:
                    errors.append(f"role {name}: owner {owner} is not a class")
                elif name not in self.classes[owner].roles:
                    errors.append(f"role {name}: owner class {owner} does not list it")
            if role.swap and role.swap.evicts != "all":
                for evicted in role.swap.evicts:
                    other = self.roles.get(evicted)
                    if other is None:
                        errors.append(f"role {name}: evicts unknown role {evicted}")
                    elif not set(other.cards) & set(role.cards):
                        errors.append(f"role {name}: evicts {evicted}, which shares no card with it")
            if len(set(role.serialize_with)) != len(role.serialize_with):
                errors.append(f"role {name}: serialize_with has duplicates")
            for other_name in role.serialize_with:
                other = self.roles.get(other_name)
                if other_name == name:
                    errors.append(f"role {name}: serialize_with names itself")
                elif other is None:
                    errors.append(f"role {name}: serialize_with unknown role {other_name}")
                elif not set(other.cards) & set(role.cards):
                    errors.append(f"role {name}: serialize_with {other_name}, which shares no card with it")
            if role.launch is not None:
                if role.launch.actuator not in self.actuators:
                    errors.append(f"role {name}: launch.actuator {role.launch.actuator} is not in actuators")
                for card in role.cards:
                    if card in self.cards and self.cards[card].index is None:
                        errors.append(f"role {name}: has a launch but card {card} has no index")
        for name, role in self.roles.items():
            if role.swap is None:
                continue
            if role.operator_only and role.launch is None:
                # Operator-only seat nothing can load yet (experiment, stage 5 Decision 3). Stage 5.7:
                # the pool refuses any operator lease on it (``not_actuatable_reason``), and the
                # scheduler never drains its residents for one, so nothing can empty its cards.
                continue
            unlaunched = [r for r in [name, *self.evicted_by(name)] if r in self.roles and self.roles[r].launch is None]
            if unlaunched:
                errors.append(f"role {name}: swap seat and every role it evicts need a launch; "
                              f"missing on {unlaunched}")
        for name, act in self.actuators.items():
            if act.host != self.host.name and act.host not in self.hosts:
                errors.append(f"actuator {name}: host {act.host} is not a known host")
        for name, role in self.roles.items():
            if role.launch is None or role.launch.actuator not in self.actuators:
                continue
            act_host = self.actuators[role.launch.actuator].host
            for card in role.cards:
                if card in self.cards and self.card_host(card) != act_host:
                    errors.append(f"role {name}: card {card} is on {self.card_host(card)}, "
                                  f"its actuator {role.launch.actuator} on {act_host}")
        indices: dict[tuple[str, int], str] = {}
        for card, spec in self.cards.items():
            if spec.index is None:
                continue
            key = (self.card_host(card), spec.index)
            if key in indices:
                errors.append(f"cards {indices[key]} and {card} share index {spec.index}")
            indices[key] = card
        for name, cls in self.classes.items():
            for role in cls.roles:
                if role not in self.roles:
                    errors.append(f"class {name}: unknown role {role}")
            if len(set(cls.roles)) != len(cls.roles):
                errors.append(f"class {name}: duplicate roles")
        for name, route in self.routes.items():
            if route.work_class not in self.classes:
                errors.append(f"route {name}: unknown class {route.work_class}")
        for name, route in self.hold_routes.items():
            if route.work_class not in self.classes:
                errors.append(f"hold route {name}: unknown class {route.work_class}")
            if name in self.routes:
                errors.append(f"hold route {name}: also a gateway route")
        ports: dict[int, str] = {}
        for name, role in self.roles.items():
            if role.port in ports:
                errors.append(f"roles {ports[role.port]} and {name} share port {role.port}")
            ports[role.port] = name
        if errors:
            raise ValueError("; ".join(errors))
        # serialize_with read symmetrically, once: the scheduler asks per placement check.
        self._serial = {r: sorted(set(spec.serialize_with)
                                  | {o for o, other in self.roles.items() if r in other.serialize_with})
                        for r, spec in self.roles.items()}
        return self

    # --- derived views -------------------------------------------------------------
    def priority_rank(self, priority: str) -> int:
        return self.priorities.index(priority)

    def card_host(self, card: str) -> str:
        """The node a card is in: its ``host``, else the pool's own ``host``."""
        return self.cards[card].host or self.host.name

    def role_host(self, role: str) -> str:
        """The node serving ``role`` (the validator keeps a role's cards on one node)."""
        return self.card_host(self.roles[role].cards[0])

    def host_address(self, name: str) -> str:
        return self.host.address if name == self.host.name else self.hosts[name].address

    def url(self, role: str) -> str:
        return f"http://{self.host_address(self.role_host(role))}:{self.roles[role].port}"

    def owns(self, work_class: str, role: str) -> bool:
        return work_class in self.roles[role].owner

    def lendable_cards(self, role: str) -> list[str]:
        return [c for c in self.roles[role].cards if self.cards[c].lendable]

    def evicted_by(self, role: str) -> list[str]:
        swap = self.roles[role].swap
        if swap is None:
            return []
        if swap.evicts == "all":
            cards = set(self.roles[role].cards)
            return sorted(r for r, spec in self.roles.items() if r != role and set(spec.cards) & cards)
        return list(swap.evicts)

    def swap_after_wait_sec(self, role: str) -> float:
        swap = self.roles[role].swap
        if swap is not None and swap.after_wait_sec is not None:
            return swap.after_wait_sec
        return self.defaults.swap_after_wait_sec

    def load_profile(self, role: str) -> str | None:
        """The profile the pool sends with a ``load`` of ``role``: the first ``launch.profiles``
        entry (the allow-list's default). None when the role lists no profiles -> the actuator leaves
        compose's own default. Choosing another entry by vision / per-slot ctx / VRAM is not built
        yet (stage 5 spec, Decision 2 and "Corrections from building 5.2" 6)."""
        launch = self.roles[role].launch
        return launch.profiles[0] if launch is not None and launch.profiles else None

    def actuated_seats(self) -> frozenset[str]:
        """Stage 5.7: the swap seats the pool loads and unloads itself. A seat is actuated if and only
        if it has a ``launch`` block (which names its actuator); there is no second list to drift from
        this YAML (GPU_POOL_ACTUATE_ROLES was deleted). The validator already requires a launch on every
        non-operator swap seat and on every role a launched seat evicts."""
        return frozenset(r for r, spec in self.roles.items() if spec.swap is not None and spec.launch is not None)

    def not_actuatable_reason(self, work_class: str) -> str | None:
        """Why an operator lease on ``work_class`` must be refused, or None. A swap seat without a
        launch block (``experiment``, deferred) can never be loaded, so granting its lease would only
        drain every resident it evicts and leave the cards empty (stage 5 "Corrections from building
        5.1" item 5)."""
        cls = self.classes.get(work_class)
        for role in (cls.roles if cls else []):
            spec = self.roles[role]
            if spec.swap is not None and spec.launch is None:
                return f"not_actuatable:{role}"
        return None

    def serialized_with(self, role: str) -> list[str]:
        """``serialize_with`` read symmetrically: what ``role`` lists plus every role listing it."""
        return self._serial.get(role, [])

    def resident_roles(self) -> list[str]:
        """Roles loaded when no swap is active: everything without its own swap seat."""
        return [r for r, spec in self.roles.items() if spec.swap is None]


def launch_digest(cfg: PoolConfig, role: str) -> str:
    """sha256 over what an actuation of ``role`` would touch: its launch, its swap evictions, and the
    launch of every role it evicts. Pool and actuator each compute it from their own copy of
    config/gpu_pool.yaml; GpuActuateV1.launch_digest carries the pool's, and the actuator refuses on
    a mismatch (a stale checkout on one side must not start the wrong thing). Key order, comments
    and unrelated roles do not move it.

    Taken over the *parsed* model, not the YAML text: a new defaulted LaunchSpec field changes every
    digest even for identical YAML, so pool and actuator must run the same parser version before
    actuation is armed. That is intended -- they must agree on meaning, not just bytes."""
    evicted = cfg.evicted_by(role)

    def one(name: str) -> dict[str, Any]:
        spec = cfg.roles[name]
        launch = spec.launch
        return {
            "kind": spec.kind, "port": spec.port,
            "cards": {c: cfg.cards[c].index for c in spec.cards},
            "launch": launch.model_dump(mode="json", by_alias=True) if launch else None,
            "actuator_host": (cfg.actuators[launch.actuator].host
                              if launch and launch.actuator in cfg.actuators else None),
        }

    spec = cfg.roles[role]
    body = {
        "role": role, **one(role),
        # "load"/"unload" are the stage-4 bridge verbs, deleted in 5.6 and always null since the 5.3
        # cutover. The nulls stay in the hashed body so every digest keeps its deployed value: a pool
        # and an actuator on either side of 5.6 still agree, and 5.6 needs no lockstep deploy
        # (test_stage5_6_digest_is_unchanged_by_the_bridge_removal pins it).
        "swap": ({"load": None, "unload": None, "evicts": sorted(evicted)} if spec.swap else None),
        "evicted": {r: one(r) for r in sorted(evicted)},
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_pool_config(path: str | Path | None = None) -> PoolConfig:
    raw_bytes = Path(path or DEFAULT_PATH).read_bytes()
    data = yaml.safe_load(raw_bytes) or {}
    cfg = PoolConfig.model_validate(data)
    cfg.digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    cfg.source_text = raw_bytes.decode("utf-8", "replace")
    return cfg


def check_vram(cfg: PoolConfig, footprint_gb: dict[str, float]) -> list[str]:
    """Resident roles' VRAM (from discovered profiles or service declarations) must fit
    each card, and every swap seat must fit once its evictions are gone."""
    problems: list[str] = []
    residents = cfg.resident_roles()

    def share(role: str) -> float:
        return footprint_gb.get(role, 0.0) / len(cfg.roles[role].cards)

    for card, spec in cfg.cards.items():
        used = sum(share(r) for r in residents if card in cfg.roles[r].cards)
        if used > spec.vram_gb:
            problems.append(f"{card}: residents need {used:.1f}GB of {spec.vram_gb:.0f}GB")
        for role, rspec in cfg.roles.items():
            if rspec.swap is None or card not in rspec.cards:
                continue
            evicted = set(cfg.evicted_by(role))
            after = sum(share(r) for r in residents if card in cfg.roles[r].cards and r not in evicted)
            need = after + share(role)
            if footprint_gb.get(role) and need > spec.vram_gb:
                problems.append(f"{card}: swap {role} needs {need:.1f}GB of {spec.vram_gb:.0f}GB")
    return problems


_SUBST_HEAD_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(:?-)?")
# Container variables that pick a GPU. A launch role's service must set each one it uses only
# through its launch.cuda_env interpolation (stage 5, "Meaning change: cuda_env, plus a gate").
DEVICE_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES_OVERRIDE", "NVIDIA_VISIBLE_DEVICES")


def _parse_subst(value: str) -> tuple[str, str | None, str | None] | None:
    """``${VAR}``, ``${VAR:-d}`` or ``${VAR-d}`` spanning the WHOLE value -> (VAR, op, d); the
    default may itself be an interpolation (``${A:-${B}}``, which compose accepts). None otherwise
    (a literal, or anything mixing text and interpolations)."""
    match = _SUBST_HEAD_RE.match(value)
    if match is None:
        return None
    depth, i = 1, 2
    while i < len(value) and depth:
        if value.startswith("${", i):
            depth, i = depth + 1, i + 2
            continue
        if value[i] == "}":
            depth -= 1
        i += 1
    if depth or i != len(value):
        return None
    var, op = match.group(1), match.group(2)
    if op is None:
        return (var, None, None) if match.end() == len(value) - 1 else None
    return var, op, value[match.end():-1]


def _env_pairs(environment: Any) -> dict[str, str]:
    if isinstance(environment, dict):
        return {str(k): "" if v is None else str(v) for k, v in environment.items()}
    out: dict[str, str] = {}
    for item in environment or []:
        key, _, value = str(item).partition("=")
        out[key.strip()] = value.strip()
    return out


def _read_env_template(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.split(" #", 1)[0].strip().strip('"').strip("'")
    return out


def _resolve(value: str, template: dict[str, str]) -> str | None:
    """A compose value as Docker Compose would resolve it against the committed ``.env_example``
    (the operator contract): the env value wins; ``${VAR:-d}`` falls back to d when VAR is unset
    OR empty, ``${VAR-d}`` only when unset. A literal is itself. None when unresolvable."""
    value = value.strip().strip('"').strip("'")
    parsed = _parse_subst(value)
    if parsed is None:
        return None if "$" in value else value
    var, op, default = parsed
    current = template.get(var)
    fallback = _resolve(default, template) if default else None
    if op == ":-":
        return current or fallback
    if op == "-":
        return current if var in template else fallback
    return current or None


def _interpolates(value: str, var: str) -> tuple[bool, str | None]:
    """Is ``value`` exactly ``${var}`` or ``${var:-<default>}``? -> (ok, default)."""
    parsed = _parse_subst(value.strip().strip('"').strip("'"))
    if parsed is None or parsed[0] != var or parsed[1] not in (None, ":-"):
        return False, None
    return True, parsed[2]


def _known_profiles(root: Path) -> set[str] | None:
    """The profiles in ``<root>/config/llm_profiles.yaml`` -- the tree being checked, never another."""
    path = root / "config" / "llm_profiles.yaml"
    if not path.is_file():
        return None
    data = yaml.safe_load(path.read_text()) or {}
    return set((data.get("profiles") or {}).keys())


def check_max_holds(cfg: PoolConfig, profiles: dict[str, dict[str, Any]]) -> list[str]:
    """Stage 7.3: a role whose pool-loaded profile is known (``launch.profiles[0]``, the one every load
    sends) must have at least ``max_holds`` llama.cpp slots (``llamacpp.n_parallel``). Roles the pool
    does not load (gpu1's agent) are checked live instead: the scheduler clamps to discovered slots."""
    problems: list[str] = []
    for name, role in cfg.roles.items():
        if role.kind != "llm" or role.max_holds <= 1 or role.launch is None or not role.launch.profiles:
            continue
        first = role.launch.profiles[0]
        prof = profiles.get(first)
        if prof is None:
            continue   # check_launch reports an unknown profile
        n_parallel = int((prof.get("llamacpp") or {}).get("n_parallel") or 1)
        if role.max_holds > n_parallel:
            problems.append(f"role {name}: max_holds {role.max_holds} > n_parallel {n_parallel} of its "
                            f"loaded profile {first} (set max_holds back to {n_parallel} with the profile)")
        if role.reserve_one_off_slots and role.max_holds > max(1, n_parallel - role.reserve_one_off_slots):
            problems.append(f"role {name}: max_holds {role.max_holds} can never be reached: "
                            f"reserve_one_off_slots {role.reserve_one_off_slots} of {n_parallel} slots")
    return problems


def check_launch(cfg: PoolConfig, root: str | Path) -> list[str]:
    """Every ``launch`` block must name something real in its compose file (stage 4 spec,
    "Validation additions"): the service exists (under its profile, if one is named), an llm role's
    service announces that role on that port, a service role publishes that host port, the service
    picks its GPU only through ``${cuda_env}`` / ``${cuda_env:-<index>}`` (never a literal), and --
    when that resolves from the committed templates -- it points at the cards' ``index``. With a
    ``profile_var``, ``LLM_PROFILE_NAME`` must interpolate it, and every ``profiles`` entry must be a
    config/llm_profiles.yaml profile. Static: reads compose + ``.env_example``, never a live ``.env``."""
    root = Path(root)
    problems: list[str] = []
    known_profiles = _known_profiles(root)
    for name, role in cfg.roles.items():
        launch = role.launch
        if launch is None:
            continue
        where = f"role {name}: launch"
        compose_path = root / launch.compose
        if not compose_path.is_file():
            problems.append(f"{where}.compose {launch.compose} does not exist")
            continue
        template: dict[str, str] = {}
        if launch.env_file:
            example = root / (launch.env_file + "_example")
            if not example.is_file():
                problems.append(f"{where}.env_file {launch.env_file} has no committed {example.name}")
            template = _read_env_template(example)
        compose = yaml.safe_load(compose_path.read_text()) or {}
        service = (compose.get("services") or {}).get(launch.service)
        if service is None:
            problems.append(f"{where}.service {launch.service} is not a service in {launch.compose}")
            continue
        profiles = list(service.get("profiles") or [])
        if launch.compose_profile is not None and launch.compose_profile not in profiles:
            problems.append(f"{where}.compose_profile {launch.compose_profile} is not a profile of "
                            f"{launch.service} (has {profiles})")
        env = _env_pairs(service.get("environment"))
        if role.kind == "llm":
            llm_role = _resolve(env.get("LLM_ROLE", ""), template)
            if llm_role != name:
                problems.append(f"{where}: {launch.service} sets LLM_ROLE={llm_role}, not {name}")
            announced = _resolve(env.get("LLM_ANNOUNCE_PORT", ""), template)
            if announced != str(role.port):
                problems.append(f"{where}: {launch.service} announces port {announced}, pool expects {role.port}")
        else:
            host_ports = []
            for mapping in service.get("ports") or []:
                if isinstance(mapping, dict):
                    host_ports.append(_resolve(str(mapping.get("published", "")), template))
                    continue
                # [ip:]host:container, where each part may be ${VAR...} (no ':' inside ours)
                parts = re.findall(r"\$\{[^}]*\}|[^:]+", str(mapping).split("/", 1)[0])
                if len(parts) >= 2:
                    host_ports.append(_resolve(parts[-2], template))
            if str(role.port) not in host_ports:
                problems.append(f"{where}: {launch.service} publishes host ports {host_ports}, pool expects {role.port}")
        want = ",".join(str(cfg.cards[c].index) for c in role.cards if cfg.cards[c].index is not None)
        device_keys = [k for k in DEVICE_KEYS if k in env]
        if not device_keys:
            problems.append(f"{where}: {launch.service} sets none of {list(DEVICE_KEYS)}, so "
                            f"{launch.cuda_env} cannot place it")
        for key in device_keys:
            ok, default = _interpolates(env[key], launch.cuda_env)
            if not ok:
                problems.append(f"{where}: {launch.service} {key}={env[key]} must be ${{{launch.cuda_env}}} or "
                                f"${{{launch.cuda_env}:-{want}}} (the actuator sets it from the card index; "
                                f"a literal device cannot move)")
                continue
            if default is not None and "$" not in default and want and default != want:
                problems.append(f"{where}: {launch.service} {key} defaults to {default}, cards {role.cards} "
                                f"have index {want}")
            device = _resolve(env[key], template)
            if device is not None and want and device != want:
                problems.append(f"{where}: {launch.service} {key}={device} (from templates), cards {role.cards} "
                                f"have index {want}")
        pinned = _pinned_device_ids(service, launch.cuda_env)
        if pinned:
            problems.append(f"{where}: {launch.service} pins device_ids {pinned}; the GPU must come from "
                            f"{launch.cuda_env}")
        if launch.profile_var is not None:
            ok, _ = _interpolates(env.get("LLM_PROFILE_NAME", ""), launch.profile_var)
            if not ok:
                problems.append(f"{where}: {launch.service} LLM_PROFILE_NAME={env.get('LLM_PROFILE_NAME')} must be "
                                f"${{{launch.profile_var}}} or ${{{launch.profile_var}:-...}}")
        if launch.profiles and role.kind != "llm":
            problems.append(f"{where}.profiles: only llm roles load llm_profiles.yaml profiles")
        if launch.profiles and known_profiles is None:
            problems.append(f"{where}.profiles: config/llm_profiles.yaml not found to check them against")
        for profile in launch.profiles if known_profiles is not None else []:
            if profile not in known_profiles:
                problems.append(f"{where}.profiles: {profile} is not a profile in config/llm_profiles.yaml")
                continue
            # Stage 7.2: a profile on the PrismML fork (llamacpp.server_build: prism) only boots in an
            # image that carries it; the wrapper refuses otherwise, so a load would fail on circe.
            build = _profile_server_build(root, profile)
            dockerfile = str((service.get("build") or {}).get("dockerfile") or "") \
                if isinstance(service.get("build"), dict) else ""
            if build == "prism" and not dockerfile.endswith(PRISM_DOCKERFILE):
                problems.append(f"{where}.profiles: {profile} needs llamacpp.server_build=prism but "
                                f"{launch.service} builds from {dockerfile or '(no build section)'}, "
                                f"not {PRISM_DOCKERFILE}")
    return problems


PRISM_DOCKERFILE = "Dockerfile.prism"


def _profile_server_build(root: Path, profile: str) -> str | None:
    data = yaml.safe_load((root / "config" / "llm_profiles.yaml").read_text()) or {}
    llamacpp = ((data.get("profiles") or {}).get(profile) or {}).get("llamacpp") or {}
    return llamacpp.get("server_build")


def _pinned_device_ids(service: dict[str, Any], cuda_env: str) -> list[str]:
    """``device_ids`` under deploy.resources.reservations.devices (or a ``gpus`` list) that are not
    ``${cuda_env}``/``${cuda_env:-...}``: a second, compose-level device pin the actuator cannot move."""
    out: list[str] = []
    devices = (((service.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices") or []
    gpus = service.get("gpus")
    if isinstance(gpus, list):
        devices = [*devices, *gpus]
    for dev in devices:
        if isinstance(dev, dict):
            for d in dev.get("device_ids") or []:
                if not _interpolates(str(d), cuda_env)[0]:
                    out.append(str(d))
    return out
