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
    """A door, or a path under a door (`http:openai/ai-town`).

    The suffix is which program called. It is still the door, not an organ.
    """
    text = normalize_node(name)
    if text in DOOR_NODES:
        return True
    return any(text.startswith(f"{door}/") for door in DOOR_NODES)
