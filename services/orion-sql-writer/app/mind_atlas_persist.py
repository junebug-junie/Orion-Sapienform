"""Store one mind-atlas batch: a window, a 5-minute contact bucket, or path work."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.db import get_session, remove_session
from app.models.bus_tract import BusTractSQL
from app.models.mind_atlas import MindAtlasConceptSQL, MindAtlasContactSQL, MindAtlasWindowSQL
from orion.schemas.mind_atlas import MindAtlasBatchV1

logger = logging.getLogger("sql-writer.mind-atlas")


def write_mind_atlas_batch(payload: dict) -> int:
    batch = MindAtlasBatchV1.model_validate(payload)
    sess = get_session()
    try:
        if batch.window is not None:
            written = _replace_window(sess, batch.window)
        elif batch.contact_batch is not None:
            written = _replace_contacts(
                sess, batch.contact_batch.contacts, batch.contact_batch.bucket_start, batch.contact_batch.grain,
            )
        else:
            written = _enrich(sess, batch.enrichment)
        sess.commit()
        return written
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


def _replace_window(sess, window) -> int:
    sess.query(MindAtlasWindowSQL).filter(
        MindAtlasWindowSQL.window_start == window.window_start,
        MindAtlasWindowSQL.grain == window.grain,
    ).delete()
    sess.add(MindAtlasWindowSQL(
        window_start=window.window_start,
        window_end=window.window_end,
        grain=window.grain,
        partial=window.partial,
        unattributed_share=window.unattributed_share,
        measures=window.measures,
        rail_share=window.rail_share,
        dark_rails=window.dark_rails,
    ))
    sess.query(MindAtlasConceptSQL).filter(
        MindAtlasConceptSQL.window_start == window.window_start,
        MindAtlasConceptSQL.grain == window.grain,
    ).delete()
    for concept in window.concepts:
        sess.add(MindAtlasConceptSQL(
            window_start=window.window_start,
            grain=window.grain,
            concept_id=concept.concept_id,
            level=concept.level,
            name_terms=concept.name_terms,
            name_from=concept.name_from,
            members=concept.members,
            mass=concept.mass,
            parent_ids=concept.parent_ids,
            event=concept.event,
        ))
    return _replace_contacts(sess, window.contacts, window.window_start, window.grain) + len(window.concepts)


def _replace_contacts(sess, contacts, bucket_start: datetime, grain: str) -> int:
    sess.query(MindAtlasContactSQL).filter(
        MindAtlasContactSQL.bucket_start == bucket_start,
        MindAtlasContactSQL.grain == grain,
    ).delete()
    for contact in contacts:
        sess.add(MindAtlasContactSQL(
            bucket_start=contact.bucket_start,
            grain=contact.grain,
            rail=contact.rail,
            src_kind=contact.src_kind,
            src=contact.src,
            dst_kind=contact.dst_kind,
            dst=contact.dst,
            count=contact.count,
            work_tokens=contact.work_tokens,
            work_gpu_sec=contact.work_gpu_sec,
            latency_mean_sec=contact.latency_mean_sec,
        ))
    return len(contacts)


def _enrich(sess, batch) -> int:
    stamped = datetime.now(timezone.utc)
    written = 0
    for update in batch.updates:
        count = (
            sess.query(BusTractSQL)
            .filter(
                BusTractSQL.correlation_id == update.correlation_id,
                BusTractSQL.segment_started_at == update.segment_started_at,
                BusTractSQL.enriched_at.is_(None),
            )
            .update(
                {"calls": update.calls, "gpu": update.gpu, "enriched_at": stamped},
                synchronize_session=False,
            )
        )
        written += int(count or 0)
    return written
