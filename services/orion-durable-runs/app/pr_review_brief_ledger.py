"""The ONE durable-runs module that writes Orion's PR review-brief ledger.

The ledger is partitioned from recall: only ``orion/body_atlas`` and ``orion/dig`` read it
(the repo-wide partition test). This file is the second named exception, next to the
field-note writer. It appends one brief, or returns the brief id already stored for that
``turn_id``.

What it hands back is a brief id and a boolean (created or not). The brief's words go to
the dig line and, through the ``mirror`` callback, to the SQL row. They are not a return
value a caller can drop into recall.

The ledger file is ``pr_review_briefs.jsonl`` under ``$BODY_CHANGE_REVIEW_LEDGER_DIR``
(the same self mount as the field notes). The lock file is its own.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from orion.body_atlas import review_briefs as rb

# The graph and the preview test read this instant from here. They do not import
# the ledger module. The value stays the atlas constant, so the three cannot drift.
REVIEWS_BEGAN_AT = rb.REVIEWS_BEGAN_AT


class ReviewBriefWriteError(ValueError):
    """The brief was refused. The message is the check that failed, not the brief."""


def _as_list(raw: Any) -> list:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else []
    if isinstance(raw, dict):
        return [raw]
    return list(raw)


def _fence(raw: Any) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else None
    return raw if isinstance(raw, dict) else None


class ReviewBriefLedger:
    def __init__(self, self_dir: str | Path):
        self.path = rb.ledger_path(self_dir)

    def readable(self) -> bool:
        """The ledger directory is mounted. The file appears with the first brief."""
        return self.path.parent.is_dir()

    def live_count(self, turn_id: str) -> int:
        """1 when this turn already has a live brief, else 0. Not the brief."""
        if not self.readable():
            raise FileNotFoundError(f"review-brief ledger directory not mounted: {self.path.parent}")
        if not self.path.exists():
            return 0
        records, _skipped = rb.load(self.path)
        return 1 if turn_id in rb.live(records) else 0

    def write(
        self,
        *,
        pr_number: int,
        thread_id: str,
        turn_id: str,
        round_index: int,
        prompt_body_map: Any,
        files: list[str],
        mapped_head_sha: str,
        denylist: set[str] | None,
        fence: Any = None,
        correlation_id: str | None = None,
        roundup_id: str | None = None,
        write_body_map: Any = None,
        no_questions: bool = False,
        atlas_unavailable: bool = False,
        mirror: Callable[[str, dict, str], None] | None = None,
    ) -> tuple[str, bool]:
        """Append, or no-op when this ``turn_id`` is already live. Returns ``(brief_id, created)``.

        ``prompt_body_map`` is the map Hub showed Orion. Fence organs are judged against it.
        ``write_body_map`` is the map built at write time. ``mirror``, when set, receives
        ``(brief_id, payload, written_at)`` after the dig line is durable, so a retry can
        fill SQL without a second line.
        """
        if not self.readable():
            raise FileNotFoundError(f"review-brief ledger directory not mounted: {self.path.parent}")
        try:
            rec = rb.validate_and_build_brief(
                pr_number=int(pr_number),
                thread_id=str(thread_id),
                turn_id=str(turn_id),
                round_index=int(round_index),
                body_map=rb.coerce_body_map(_as_list(prompt_body_map)),
                files=list(files),
                mapped_head_sha=str(mapped_head_sha or ""),
                denylist=denylist,
                fence=_fence(fence),
                correlation_id=correlation_id,
                roundup_id=roundup_id,
                write_body_map=rb.coerce_body_map(_as_list(write_body_map)) if write_body_map is not None else None,
                no_questions=bool(no_questions),
                atlas_unavailable=bool(atlas_unavailable),
            )
        except rb.ReviewBriefError as exc:
            raise ReviewBriefWriteError(str(exc)) from exc
        with rb.ledger_lock(self.path):
            records, _skipped = rb.load(self.path)
            prior = rb.live(records).get(rec.turn_id)
            if prior is not None:
                stored, created = prior, False
            else:
                stored = rb.append(self.path, rec)
                created = True
        if mirror is not None:
            mirror(stored.brief_id, stored.model_dump(mode="json"), stored.written_at)
        return stored.brief_id, created
