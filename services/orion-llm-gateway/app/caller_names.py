"""Names an HTTP caller may not take in ``X-Orion-Caller`` (issue #4641).

Names stay free, except a real service's. One entry here guards every spelling of that service:
``orion-mind``, ``mind``, ``Orion-Mind``, ``orion_mind`` and a dotted part of it (``orion-hub.retro_watch`` is a live
bus holder). ``tests/test_caller_names_cover_services.py`` compares the list with ``services/``, the
``SERVICE_NAME`` templates and ``orion/bus/channels.yaml`` on every pull request, so a new service
that is missing here turns CI red. The image carries no ``services/``, so the list is not read at boot.

No imports: the static-gates job loads this file without the gateway's dependencies.
"""
from __future__ import annotations

# A service's name without ``orion-``.
SERVICE_STEMS = frozenset({
    "actions",
    "affectgpt-worker",
    "agent-council",
    "ai-town",
    "analytics",
    "attention-runtime",
    "biometrics",
    "body-roam",
    "body-runtime",
    "bus",
    "bus-mirror",
    "bus-tap",
    "chat-memory",
    "cocreation-signals",
    "collapse-mirror",
    "cortex-exec",
    "cortex-gateway",
    "cortex-orch",
    "curiosity-peer",
    "diffusion-host",
    "docker-door",
    "dream",
    "durable-runs",
    "embodiment",
    "energy",
    "equilibrium-service",
    "exo-exploration",
    "explorer",
    "falkordb",
    "fcc",
    "field-digester",
    "gpu-cluster-power",
    "gpu-lane-controller",
    "gpu-pool",
    "graph-compression",
    "graphiti-adapter",
    "hardware-watch",
    "harness-governor",
    "heartbeat",
    "hub",
    "juniper-affective-state",
    "kev",
    "lane-door",
    "lapilli-host",
    "llama-cola-host",
    "llamacpp-bonsai-host",
    "llamacpp-host",
    "llamacpp-neural-host",
    "llm-gateway",
    "memory-consolidation",
    "memory-crystallizer",
    "mesh-guardian",
    "meta-tags",
    "mind",
    "notify",
    "office-env",
    "ollama-host",
    "pageindex",
    "percept-store",
    "power-guard",
    "prediction",
    "rag",
    "recall",
    "retro",
    "room-companion",
    "self-experiments",
    "signal-gateway",
    "signals",
    "social-memory",
    "social-room-bridge",
    "spark-concept-induction",
    "sql-db",
    "sql-writer",
    "state-journaler",
    "state-service",
    "substrate-organs",
    "substrate-runtime",
    "substrate-telemetry",
    "thought",
    "topic-foundry",
    "vector-db",
    "vector-host",
    "vector-writer",
    "vision-council",
    "vision-edge",
    "vision-frame-router",
    "vision-host",
    "vision-retina",
    "vision-scribe",
    "vision-window",
    "vllm-host",
    "voip-endpoint",
    "whisper-tts",
    "world-model",
    "world-pulse",
    "zwave",
})

# Bus names that are not a folder under services/.
OTHER_BUS_STEMS = frozenset({
    "autonomy-verifier",
    "biometrics-hub",
    "chatgpt-import",
    "closet-env",
    "grammar",
    "grammar-seed",
    "hub-operator",       # the pool-control actor behind Juniper's Hub buttons
    "hub-retro",
    "hub-retro-watch",
    "llmgateway",
    "llmgatewayservice",
    "neural-host",
    "orion",
    "recall-eval",
    "spark-introspector",
    "vllm",
})

# Two services whose short name is the accepted caller name of the program that calls the door.
# Only this exact spelling: ``orion-fcc``, ``fcc.x`` and ``FCC`` are refused like any other service's.
# The door stores a name as sent and the reports match exact strings, so ``FCC`` would be its own group.
DOOR_CALLERS = frozenset({"ai-town", "fcc"})


def service_stem(name: str) -> str:
    """``Orion-Hub.retro_watch`` -> ``hub``."""
    folded = str(name or "").strip().casefold().replace("_", "-")
    while folded.startswith(("orion-", "orion.")):
        folded = folded[6:]
    return folded.split(".", 1)[0]


def caller_name_collides(name: str) -> bool:
    if str(name or "").strip() in DOOR_CALLERS:
        return False
    stem = service_stem(name)
    return stem in SERVICE_STEMS or stem in OTHER_BUS_STEMS
