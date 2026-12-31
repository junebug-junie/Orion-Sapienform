"""Put refused roam segments back into embodied_roam_segment.

sql-writer refuses a segment it cannot read, for example one with a word that a newer car knows and an older writer does
not. It keeps the whole message in bus_fallback_log and tells the car not to send it again. Once the writer knows the word:

    docker exec orion-athena-sql-writer python -m app.roam_segment_replay            # says what would be stored
    docker exec orion-athena-sql-writer python -m app.roam_segment_replay --apply    # stores it

It stores the way the live path does (the row and its acts). A segment already stored is left alone, so a second run
changes nothing. The log's rows are only read.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from orion.schemas.physical_body_roam import PHYSICAL_BODY_ROAM_SEGMENT_KIND, PhysicalBodyRoamSegmentV1

REFUSED = "roam segment rejected%"


def read_refused() -> list[tuple[int, Any, Optional[datetime]]]:
    from app.db import get_session, remove_session
    from app.models.fallback_log import BusFallbackLog as Row

    sess = get_session()
    try:
        return [(r.id, r.payload, r.created_at_ts) for r in sess.query(Row).filter(
            Row.kind == PHYSICAL_BODY_ROAM_SEGMENT_KIND, Row.error.like(REFUSED)).order_by(Row.id)]
    finally:
        sess.close()
        remove_session()


def replay(rows: Iterable[tuple[int, Any, Optional[datetime]]], *, store: Callable[..., bool], apply: bool,
           say: Callable[[str], None] = print) -> dict[str, int]:
    counts = {"stored": 0, "already_there": 0, "still_refused": 0, "would_store": 0}
    good: dict[str, tuple[int, PhysicalBodyRoamSegmentV1, Optional[datetime]]] = {}
    for row_id, payload, at in rows:
        try:
            seg = PhysicalBodyRoamSegmentV1.model_validate(json.loads(payload) if isinstance(payload, str) else payload)
        except ValueError as exc:  # pydantic's error and a broken JSON text are both ValueErrors
            counts["still_refused"] += 1
            say(f"row {row_id}: still refused ({type(exc).__name__})")
            continue
        good.setdefault(seg.segment_id, (row_id, seg, at))
    # In the order they were driven: the roam's act closes on the last one.
    for row_id, seg, at in sorted(good.values(), key=lambda g: (g[1].started_at, g[1].seq_no)):
        what = "would_store"
        if apply:
            what = "stored" if store(seg, node=None, received_at=at or datetime.now(timezone.utc)) else "already_there"
        counts[what] += 1
        say(f"row {row_id}: {what} segment={seg.segment_id} roam={seg.roam_id} seq={seg.seq_no} ended={seg.roam_ended_reason}")
    say(" ".join(f"{k}={v}" for k, v in counts.items()))
    return counts


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="store them; without it nothing is written")
    args = ap.parse_args(argv)
    from app.body_roam_persist import db_store_segment

    return 1 if replay(read_refused(), store=db_store_segment, apply=args.apply)["still_refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
