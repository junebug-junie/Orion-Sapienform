from __future__ import annotations

from typing import Set
from urllib.parse import unquote


def structural_summary(*, scope: str, kind: str, nodes: Set[str]) -> str:
    """One line describing a cluster from its own node ids. No model."""
    sample = sorted(nodes)[:3]
    # Decode after the split: the Falkor federators quote names, so a "/" inside one is %2F.
    labels = [unquote(n.rsplit("/", 1)[-1].rsplit("#", 1)[-1]) for n in sample]
    return (
        f"[structural] {scope} {kind} cluster: {len(nodes)} nodes. "
        f"Sample: {', '.join(labels)}."
    )
