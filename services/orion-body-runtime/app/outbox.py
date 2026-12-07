"""Local durable outbox for body state when the bus is down.

A state row is written before any publish attempt. A failed publish leaves
``published`` false so a later flush can retry. Outcome rows stay on disk
only: there is no outcome channel in this phase, and they must not be
retried onto the state channel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable


class Outbox:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _write(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
        )
        self.path.write_text(text, encoding="utf-8")

    def upsert_pending_bus(self, record: dict) -> None:
        """Keep one unpublished state snapshot. A state channel is not an event log."""

        kept: list[dict] = []
        replaced = False
        for row in self.rows():
            if row.get("deliver") == "bus" and not row.get("published"):
                if not replaced:
                    kept.append(record)
                    replaced = True
                continue
            kept.append(row)
        if not replaced:
            kept.append(record)
        self._write(kept)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        out: list[dict] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return out

    def pending_bus(self) -> list[dict]:
        return [
            row
            for row in self.rows()
            if row.get("deliver") == "bus" and not row.get("published")
        ]

    def mark_published(self, event_ids: set[str]) -> None:
        if not event_ids:
            return
        kept: list[dict] = []
        for row in self.rows():
            if row.get("event_id") in event_ids and row.get("deliver") == "bus":
                continue
            kept.append(row)
        self._write(kept)

    def flush_bus(self, publish: Callable[[str, str], bool]) -> int:
        """Publish pending state rows in order. Stop at the first failure."""

        sent: list[str] = []
        for row in self.pending_bus():
            channel = str(row.get("channel") or "")
            payload = row.get("payload")
            if not channel or not isinstance(payload, dict):
                continue
            body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            if not publish(channel, body):
                break
            event_id = str(row.get("event_id") or "")
            if event_id:
                sent.append(event_id)
        if sent:
            self.mark_published(set(sent))
        return len(sent)
