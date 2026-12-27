"""dig wonder: pages, take one back, close a thread. Positions stay closed until test 2."""
from __future__ import annotations

from typing import Any


def render(pages: list[dict[str, Any]], line: dict[str, Any] | None) -> str:
    state = (line or {}).get("state") or "off"
    at = (line or {}).get("at") or ""
    lines = [f"wonder line: {state} {at}".strip()]
    if not pages:
        lines.append("no pages yet")
        return "\n".join(lines)
    for p in pages[:20]:
        withdrawn = " (taken back)" if p.get("withdrawn_at") else ""
        lines.append(f"{p.get('created_at')} {p.get('thread_id')}{withdrawn}")
        lines.append(str(p.get("words") or "")[:400])
    return "\n".join(lines)
