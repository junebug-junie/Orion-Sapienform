"""Stores what each Prime thought was woken by and what its attention line said (attention winner design, patch 3, first half).

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md, "How an offer is tied to the thought it woke".
orion-mind posts one ``PrimeThoughtAttentionV1`` when a thought ends; this writes one row. The first write wins, so a
repeated post changes nothing.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from orion.prime.attention_line import READS_CAP, PrimeThoughtAttentionV1
from orion.prime.reads import service_reads

logger = logging.getLogger("orion.durable_runs.prime_thought_attention")

INSERT_SQL = """
INSERT INTO prime_thought_attention
    (thought_id, thought_at, woke_ref, event_refs, line_loop_id, line_label, line_absent, did_something,
     prime_reads, wants_listed)
VALUES (%(thought_id)s, %(thought_at)s, %(woke_ref)s, %(event_refs)s, %(line_loop_id)s, %(line_label)s, %(line_absent)s,
        %(did_something)s, %(prime_reads)s, %(wants_listed)s)
ON CONFLICT (thought_id) DO NOTHING
"""


async def store_thought(pool: Any, rec: PrimeThoughtAttentionV1, settings: Optional[Any] = None) -> bool:
    """True when this call wrote the row; False when the thought was already stored. ``settings``: this service's, whose switches also
    change what Prime is given. They join the list orion-mind sent. No list sent: it stays unknown."""
    row = rec.model_dump()
    if settings is not None and row["prime_reads"] is not None:
        row["prime_reads"] = sorted({*row["prime_reads"], *service_reads(lambda attribute, _: getattr(settings, attribute, ""))})
        if len(row["prime_reads"]) > READS_CAP:  # the one check of the whole list: unknown, and the rest of the record is kept
            logger.warning("prime_reads_too_many n=%d cap=%d", len(row["prime_reads"]), READS_CAP)
            row["prime_reads"] = None
    async with pool.connection() as conn:
        cur = await conn.execute(INSERT_SQL, row)
        return cur.rowcount == 1
