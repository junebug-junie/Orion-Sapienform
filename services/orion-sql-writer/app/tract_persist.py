"""Fan one thought-path batch out to one `bus_tract` row per segment."""
from __future__ import annotations

import logging

from sqlalchemy.exc import IntegrityError

from app.db import get_session, remove_session
from app.models.bus_tract import BusTractSQL, prune_old_tracts
from orion.schemas.bus_traffic import BusTractBatchV1

logger = logging.getLogger("sql-writer.tract")


def write_tract_batch(payload: dict) -> int:
    """Insert each segment. A duplicate key is skipped. Then prune past 180 days.

    Returns how many new rows were inserted. One bad segment does not roll
    back the others. A failure of the whole batch rolls back and raises, so
    the caller can dead-letter it. The prune runs after that commit, in its
    own transaction, so a slow delete cannot roll the new rows back.
    """
    batch = BusTractBatchV1.model_validate(payload)
    sess = get_session()
    written = 0
    skipped = 0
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
                skipped += 1
                continue
        sess.commit()
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()
    if skipped:
        logger.warning("bus tract duplicate skips %s", skipped)
    _prune_after_commit()
    return written


def _prune_after_commit() -> None:
    try:
        sess = get_session()
    except Exception:
        logger.exception("bus tract prune failed")
        return
    try:
        pruned = prune_old_tracts(sess)
        sess.commit()
        if pruned:
            logger.info("bus tract pruned %s", pruned)
    except Exception:
        sess.rollback()
        logger.exception("bus tract prune failed")
    finally:
        sess.close()
        remove_session()
