"""One answered question card becomes one lived memory (design of 2026-12-29, "How it works" part 5).

Runs in Hub, on its asyncpg pool. Both kinds of card Orion asks Juniper: ``curiosity_question`` and ``wonder_question``.
Nothing is distilled and no model is called: the memory holds the card's question and her words exactly as she typed them.

* The id is made from the card's id, so a second pass writes nothing.
* ``remember_answers`` is the only way in. It looks for every answered card with no memory, so an answer from before this
  existed, and one whose write failed, are picked up the same way.
* A pass, an expired card and one she took back are not ``answered``, so they never make a memory.
* Orion's guess and what they took from the answer never pass through here: they stay in ``juniper_guess``.
* ``forget_answer`` runs inside the caller's transaction. It leaves a row with no words: the nightly page is told that a
  record it cites was taken back, and the id can never be written again.

These rows are outside the supersede pass at write time (they are not a scheduled distiller), and low stakes, so no
"is this memory right?" card is ever made from her own card.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Mapping, Optional

from orion.memory.episode.validate import MEMORY_ID_NAMESPACE, STRENGTH_BY_PURPOSE

logger = logging.getLogger("orion.memory.card_answer")

ACTOR = "hub.juniper_card"
CARD_KINDS = ("curiosity_question", "wonder_question")
CHANNEL = "juniper_card"
EVIDENCE_KIND = "orion_ask"
PURPOSE = "about_juniper"
VOICE = "juniper_said"
WRITER_VERSION = "juniper_card.v1"
FORGOTTEN = "forgotten"
FORGOTTEN_STATEMENT = "Juniper took this answer back."

UNREMEMBERED_SQL = (
    "SELECT a.ask_id FROM orion_ask a WHERE a.source_kind = ANY($1::text[]) AND a.status = 'answered' "
    "AND length(btrim(a.answer)) > 0 AND NOT EXISTS (SELECT 1 FROM episode_memory_evidence e "
    "WHERE e.source_kind = $2 AND e.source_id = a.ask_id) ORDER BY a.answered_at LIMIT 200"
)
# Read again under a lock: she may take the answer back between the two reads.
CARD_SQL = (
    "SELECT ask_id, question, answer, source_kind, coalesce(answered_at, created_at) AS at FROM orion_ask "
    "WHERE ask_id = $1 AND source_kind = ANY($2::text[]) AND status = 'answered' AND length(btrim(answer)) > 0 FOR UPDATE"
)
INSERT_MEMORY_SQL = (
    "INSERT INTO episode_memory (memory_id, episode_id, purpose, voice, channel, statement, occurred_at, stakes, "
    "confirmation_state, strength, half_life_days, last_reinforced_at, status, prompt_version, created_at, updated_at) "
    "VALUES ($1::uuid, NULL, $2, $3, $4, $5, $6, 'low', 'auto', $7, $8, now(), 'active', $9, now(), now()) "
    "ON CONFLICT (memory_id) DO NOTHING RETURNING memory_id"
)
INSERT_EVIDENCE_SQL = (
    "INSERT INTO episode_memory_evidence (memory_id, source_kind, source_id, quote, quote_sha256, verified) "
    "VALUES ($1::uuid, $2, $3, $4, $5, true) ON CONFLICT DO NOTHING"
)
INSERT_EVENT_SQL = (
    "INSERT INTO episode_memory_event (event_id, memory_id, op, actor, evidence, reason, created_at) "
    "VALUES ($1::uuid, $2::uuid, $3, $4, $5::jsonb, $6, now()) ON CONFLICT (event_id) DO NOTHING"
)
FORGET_MEMORY_SQL = (
    "UPDATE episode_memory SET statement = $2, status = 'retired', invalid_at = now(), invalid_reason = $3, "
    "updated_at = now() WHERE memory_id = $1::uuid RETURNING memory_id"
)
FORGET_EVIDENCE_SQL = "DELETE FROM episode_memory_evidence WHERE memory_id = $1::uuid"


def memory_id_for(ask_id: str) -> str:
    return str(uuid.uuid5(MEMORY_ID_NAMESPACE, f"{EVIDENCE_KIND}:{ask_id}"))


def _event_id(ask_id: str, op: str) -> str:
    return str(uuid.uuid5(MEMORY_ID_NAMESPACE, f"{EVIDENCE_KIND}:{ask_id}|event|{op}"))


def statement_for(question: str, answer: str) -> str:
    """Her words as she typed them. The question is there because an answer alone often says nothing."""
    asked = " ".join((question or "").split())
    return f'Juniper answered a question card. It asked: "{asked}" She answered: "{answer}"'


async def _remember_one(conn: Any, card: Mapping[str, Any]) -> bool:
    ask_id, answer = str(card["ask_id"]), str(card["answer"])
    memory_id = memory_id_for(ask_id)
    at: Optional[datetime] = card["at"]
    strength, half_life = STRENGTH_BY_PURPOSE[PURPOSE]
    made = await conn.fetchval(INSERT_MEMORY_SQL, memory_id, PURPOSE, VOICE, CHANNEL,
                               statement_for(card["question"], answer), at, strength, half_life, WRITER_VERSION)
    if made is None:
        return False
    await conn.execute(INSERT_EVIDENCE_SQL, memory_id, EVIDENCE_KIND, ask_id, answer,
                       hashlib.sha256(answer.encode("utf-8")).hexdigest())
    await conn.execute(INSERT_EVENT_SQL, _event_id(ask_id, "created"), memory_id, "created", ACTOR,
                       json.dumps({"ask_id": ask_id, "card_kind": card["source_kind"], "voice": VOICE, "purpose": PURPOSE}), None)
    return True


async def remember_answers(pool: Any) -> int:
    """Write the memory of every answered card that has none. Returns how many were written. Raises on a database error;
    the callers in Hub catch it, because her answer is already stored and the next pass finds the card again."""
    waiting = [str(r["ask_id"]) for r in await pool.fetch(UNREMEMBERED_SQL, list(CARD_KINDS), EVIDENCE_KIND)]
    made = 0
    for ask_id in waiting:
        async with pool.acquire() as conn:
            async with conn.transaction():
                card = await conn.fetchrow(CARD_SQL, ask_id, list(CARD_KINDS))
                if card is not None and await _remember_one(conn, card):
                    made += 1
    if made:
        logger.info("juniper_card_memories_written count=%d", made)      # never the words
    return made


async def forget_answer(conn: Any, ask_id: str) -> bool:
    """Take her words out of the memory of this card, inside the caller's transaction. False when there was no memory."""
    memory_id = memory_id_for(ask_id)
    gone = await conn.fetchval(FORGET_MEMORY_SQL, memory_id, FORGOTTEN_STATEMENT, FORGOTTEN)
    await conn.execute(FORGET_EVIDENCE_SQL, memory_id)
    if gone is not None:
        await conn.execute(INSERT_EVENT_SQL, _event_id(ask_id, FORGOTTEN), memory_id, FORGOTTEN, ACTOR,
                           json.dumps({"ask_id": ask_id}), "juniper_took_it_back")
    return gone is not None
