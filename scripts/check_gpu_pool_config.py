#!/usr/bin/env python3
"""Static gate for config/gpu_pool.yaml (docs/superpowers/specs/2026-09-24-gpu-pool-design.md).

Fails on:
  - schema / cross-reference errors (unknown cards, roles, classes, evictions, duplicate ports)
  - a llama.cpp worker in orion-llamacpp-host's compose files whose LLM_ROLE is not a pool role,
    or whose announce-port default differs from that role's port (the pool would read the
    worker as "silent" and never grant it)
  - any class that may borrow the chat role on a card that is not lendable: the ONLY borrow
    path onto chat's card is the operator lend flag
  - service roles whose declared VRAM does not fit their card, alone or after a swap
  - a big-model class listing an 8B role (nothing spills down to gpu3)
  - stage 4 (docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md):
    a swap seat without a launch on itself and every role it evicts (stage 5.6 removed swap.load/unload);
    a launch naming an unknown actuator; a launch role on a card with no index; and a launch whose
    compose file/service/profile/LLM_ROLE/port/cuda_env does not match what it names
  - stage 5.1 (docs/superpowers/specs/2026-09-29-gpu-pool-stage5-world-diffusion-generic-actuation.md):
    a launch service whose GPU is a literal instead of ${cuda_env} / ${cuda_env:-<index>} (the
    actuator could never move it), a literal device_ids pin, an LLM_PROFILE_NAME that does not
    interpolate launch.profile_var, a launch.profiles entry missing from config/llm_profiles.yaml,
    and a serialize_with naming an unknown role or one sharing no card
  - stage 7.3 (docs/superpowers/specs/2026-09-30-gpu-pool-stage7-concurrency.md): a role whose
    max_holds exceeds the n_parallel of the profile the pool loads on it (launch.profiles[0]), or
    whose reserve_one_off_slots makes its max_holds unreachable

Exit 0 = clean. Model-dependent VRAM for LLM roles is checked live by the pool against the
discovered profile, not here: the YAML deliberately carries no model names.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.gpu_pool.config import check_launch, check_max_holds, check_vram, load_pool_config  # noqa: E402
from orion.gpu_pool.discovery import load_profiles  # noqa: E402

COMPOSE = [
    ROOT / "services/orion-llamacpp-host/docker-compose.atlas-workers.yml",
    ROOT / "services/orion-llamacpp-host/docker-compose.dsv41.yml",
    ROOT / "services/orion-llamacpp-host/docker-compose.hecate.yml",
]
ROLE_RE = re.compile(r"-\s*LLM_ROLE=([\w-]+)")
PORT_RE = re.compile(r"-\s*LLM_ANNOUNCE_PORT=\$\{[A-Z0-9_]+:-(\d+)\}")
SMALL_ROLES = {"metacog", "fast"}
LEND_GATED_ROLES = {"chat", "agent-deep"}   # chat on circe gpu0, agent-deep on hecate
BIG_CLASSES = {"chat", "agent", "judge", "understanding_judge", "wonder"}


def main() -> int:
    problems: list[str] = []
    try:
        cfg = load_pool_config()
    except Exception as exc:  # noqa: BLE001
        print(f"check_gpu_pool_config: config invalid: {exc}")
        return 1

    for path in COMPOSE:
        text = path.read_text()
        roles, ports = ROLE_RE.findall(text), PORT_RE.findall(text)
        if len(roles) != len(ports):
            problems.append(f"{path.name}: {len(roles)} LLM_ROLE vs {len(ports)} LLM_ANNOUNCE_PORT")
        for role, port in zip(roles, ports):
            spec = cfg.roles.get(role)
            if spec is None:
                problems.append(f"{path.name}: LLM_ROLE={role} is not a role in config/gpu_pool.yaml")
            elif spec.port != int(port):
                problems.append(f"{path.name}: {role} announces port {port}, pool expects {spec.port}")

    for cls, spec in cfg.classes.items():
        for role in spec.roles:
            if cfg.owns(cls, role):
                continue
            for card in cfg.roles[role].cards:
                # Lend-gated roles: others may only borrow them while Juniper lends the card.
                if role in LEND_GATED_ROLES and not cfg.cards[card].lendable:
                    problems.append(f"class {cls} can borrow {role} on non-lendable {card}")
        if cls in BIG_CLASSES and SMALL_ROLES & set(spec.roles):
            problems.append(f"class {cls} lists a small-model role {sorted(SMALL_ROLES & set(spec.roles))}")

    services = {r: s.vram_gb for r, s in cfg.roles.items() if s.kind == "service" and s.vram_gb}
    problems += check_vram(cfg, services)
    problems += check_launch(cfg, ROOT)
    problems += check_max_holds(cfg, load_profiles(ROOT / "config/llm_profiles.yaml"))

    for p in problems:
        print(f"check_gpu_pool_config: {p}")
    if not problems:
        print(f"check_gpu_pool_config: ok ({len(cfg.cards)} cards, {len(cfg.roles)} roles, "
              f"{len(cfg.classes)} classes, "
              f"{sum(1 for r in cfg.roles.values() if r.launch)} launch blocks, digest {cfg.digest})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
