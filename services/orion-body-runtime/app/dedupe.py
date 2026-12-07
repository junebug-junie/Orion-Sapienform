"""Persisted command ids. Empty file means we remember nothing.

An Orion command is refused when this store is empty and the bus is down:
we would have no record of what we already sent. Ids are added only after
a command is accepted, and before the bytes are handed back, so a crash
between the two fails closed (the retry looks like a replay).
"""

from __future__ import annotations

import json
from pathlib import Path


class DedupeStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.ids: set[str] = set()
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8") or "[]")
            except json.JSONDecodeError:
                loaded = []
            if isinstance(loaded, list):
                self.ids = {str(item) for item in loaded}

    def __contains__(self, item: object) -> bool:
        return str(item) in self.ids

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, command_id: str) -> None:
        if command_id in self.ids:
            return
        self.ids.add(command_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(sorted(self.ids)), encoding="utf-8")
