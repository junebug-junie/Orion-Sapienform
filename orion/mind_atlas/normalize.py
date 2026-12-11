"""One rule for node names. Doors are rails, not nodes.

`orion-hub` and `hub` are the same service. `http:anthropic`, `http:openai`,
and `llm-gateway` are how a model call arrived. They are never organs on the map.
"""

from __future__ import annotations

DOOR_NODES = frozenset({"http:anthropic", "http:openai", "llm-gateway"})


def normalize_node(name: str | None) -> str:
    text = (name or "").strip().lower()
    if text.startswith("orion-"):
        text = text[len("orion-") :]
    return text


def is_door(name: str | None) -> bool:
    return normalize_node(name) in DOOR_NODES
