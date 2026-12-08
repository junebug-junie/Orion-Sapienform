"""Persisted command ids. Empty file means we remember nothing.

An Orion command is refused when this store is empty and the bus is down:
we would have no record of what we already sent. Ids are added only after
a command is accepted, and before the bytes are handed back, so a crash
between the two fails closed (the retry looks like a replay).
"""

from __future__ import annotations

import json
from pathlib import Path

# A command older than its ttl is refused as expired before this store is
# consulted. The cap only has to cover ids that are still inside that window.
# Sixty-four is far more than one second of admits. The oldest id drops.
MAX_COMMAND_IDS = 64


class DedupeStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.ids: list[str] = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8") or "[]")
            except json.JSONDecodeError:
                loaded = []
            if isinstance(loaded, list):
                self.ids = [str(item) for item in loaded][-MAX_COMMAND_IDS:]

    def __contains__(self, item: object) -> bool:
        return str(item) in self.ids

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, command_id: str) -> None:
        if command_id in self.ids:
            return
        self.ids.append(command_id)
        if len(self.ids) > MAX_COMMAND_IDS:
            self.ids = self.ids[-MAX_COMMAND_IDS:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.ids), encoding="utf-8")
