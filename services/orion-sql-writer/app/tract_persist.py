"""Fan one thought-path batch out to one `bus_tract` row per segment."""
from __future__ import annotations

from sqlalchemy.exc import IntegrityError

from app.db import get_session, remove_session
from app.models.bus_tract import BusTractSQL, prune_old_tracts
from orion.schemas.bus_traffic import BusTractBatchV1


def write_tract_batch(payload: dict) -> int:
    """Insert each segment. A duplicate key is skipped. Then prune past 180 days.

    Returns how many new rows were inserted. One bad segment does not roll
    back the others. A failure of the whole batch rolls back and raises, so
    the caller can dead-letter it.
    """
    batch = BusTractBatchV1.model_validate(payload)
    sess = get_session()
    written = 0
    try:
        for tract in batch.tracts:
            row = BusTractSQL(
                correlation_id=tract.correlation_id,
                segment_started_at=tract.segment_started_at,
                ended_at=tract.ended_at,
                closed_by=tract.closed_by,
                steps=[step.model_dump(mode="json") for step in tract.steps],
                step_count=tract.step_count,
                organ_count=tract.organ_count,
                truncated=tract.truncated,
            )
            try:
                with sess.begin_nested():
                    sess.add(row)
                    sess.flush()
                written += 1
            except IntegrityError:
                # The savepoint rollback already dropped the row from the session.
                continue
        prune_old_tracts(sess)
        sess.commit()
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()
    return written
