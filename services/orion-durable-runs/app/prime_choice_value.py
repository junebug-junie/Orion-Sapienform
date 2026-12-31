"""Stores the value Prime named after a choice, or none, or why there is no answer.

Design: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30, part 4. orion-mind posts one ``PrimeChoiceValueV1`` for
each thought that made a choice; this writes one row. The first write wins, so a repeated post changes nothing. Nothing in this service reads the
table, and its own login may only INSERT, because the same service builds parts of what Prime is shown. So the statement names no conflict column and
returns nothing: either one would need the right to read. Orion reads the rows with ``dig values``, and nothing gives them to a later thought unless
Orion writes about them in a turn.
"""
from __future__ import annotations

from typing import Any

from orion.prime.values import PrimeChoiceValueV1

INSERT_SQL = """
INSERT INTO prime_choice_value
    (thought_id, thought_at, named_at, status, value_id, why, chose, text_version, reason)
VALUES (%(thought_id)s, %(thought_at)s, %(named_at)s, %(status)s, %(value_id)s, %(why)s, %(chose)s, %(text_version)s, %(reason)s)
ON CONFLICT DO NOTHING
"""


async def store_choice_value(pool: Any, rec: PrimeChoiceValueV1) -> bool:
    """True when this call wrote the row; False when the thought already had one."""
    async with pool.connection() as conn:
        return (await conn.execute(INSERT_SQL, rec.model_dump())).rowcount == 1
