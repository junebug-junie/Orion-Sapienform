"""Orion's question for Juniper, from the end of a curiosity run to a card and back
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, parts 4 and 5).

* ``open_card``: a finished run that began from a reverie question and filled in ``ask_juniper`` gets one
  ``orion_ask`` row (``source_kind="curiosity_question"``, ``source_ref="curiosity_run:<run id>"``). At most one a
  day and one open. A question that cannot be asked is kept as a ``withdrawn`` row with the reason, so Orion hears
  that Juniper was not asked. One row per run, so a second call for the same run does nothing.
* ``runs_without_a_card``: finished runs whose end Hub missed (a restart), so the next kickoff can still ask.
* ``take_answers``: what came of earlier questions, claimed for the run about to start.
* ``confirm_answers``: that run's turn ended, so Orion saw them: ``applied_at`` is set and they are not shown again.
* ``release_answers``: gives them back when that run ended before Orion saw its prompt. A claim nobody confirmed
  or released is offered again after CLAIM_STALE_HOURS: seeing her words twice is better than never.

The row is read, never the bus event: nothing replays a lost event. No log line here carries the words.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from orion.curiosity.ask_juniper import ASK_KIND, NO_QUESTION, OUTCOME_MISSING, AskForJuniper
from orion.curiosity.wonder import WONDER_ASK_KIND
from orion.reverie.questions import WORD

SHARED_QUESTION_KINDS = (ASK_KIND, WONDER_ASK_KIND)

logger = logging.getLogger("orion-hub.curiosity-ask-juniper")

EXPIRES_AFTER_DAYS = 7
ONE_A_DAY_HOURS = 24
CLAIM_STALE_HOURS = 24
# A question she passed on is never asked again. One she answered, one nobody answered, and a "who is X" card count
# only this long: an unanswered card is not a pass.
EARLIER_DAYS = 30
# The same question, not one like it. The reverie matcher (0.6, or one inside the other) also calls "what did it feel
# like when I sang?" and "... when I slept?" the same (Orion's review of PR #5929): fine for skipping a daydream, too
# loose for refusing to ask.
SAME_QUESTION_JACCARD = 0.85
# Two runs ending together must not both see "none open".
LOCK_KEY = 0x0C0F0C0A

ALREADY_OPEN = "another question of yours was already waiting for her"
ONE_TODAY = "she had already been asked one that day"
ASKED_BEFORE = "she was asked this, or something very close to it, before"
NOT_KEPT = "(question not kept)"
HAS_A_WANT = "it belongs to something you want, and that has its own way to reach her"

# One-card-a-day and one-open-card limits are shared across curiosity_question and wonder_question
# (docs/superpowers/specs/2026-12-25-orion-wonders-design.md, section 3 rule 7).
EARLIER_SQL = (
    "SELECT ask_id, question, source_kind, status, "
    "status = 'open' AND (expires_at IS NULL OR expires_at > now()) AS is_open, "
    "created_at > now() - make_interval(hours => $2) AS is_recent "
    "FROM orion_ask WHERE status <> 'withdrawn' AND ((source_kind = ANY($1::text[]) AND status = 'dismissed') "
    "OR (source_kind = ANY($1::text[] || ARRAY['person_fact']) AND created_at > now() - make_interval(days => $3))) "
    "ORDER BY created_at DESC"
)
TAKE_WONDER_SQL = (
    "UPDATE orion_ask a SET status = CASE WHEN a.status = 'open' THEN 'expired' ELSE a.status END, "
    "answer_detail = coalesce(a.answer_detail, '{}'::jsonb) "
    "|| jsonb_build_object('shown_to_run', $2::text, 'claimed_at', now()) "
    "WHERE a.ask_id IN (SELECT ask_id FROM orion_ask WHERE source_kind = $1 AND applied_at IS NULL "
    "AND (status <> 'open' OR expires_at <= now()) "
    "AND (answer_detail ->> 'claimed_at' IS NULL "
    "OR (answer_detail ->> 'claimed_at')::timestamptz < now() - make_interval(hours => $3) "
    "OR answer_detail ->> 'shown_to_run' = $2::text) "  # its own claim, left by an attempt that died before Orion saw it
    "ORDER BY created_at LIMIT 5 FOR UPDATE SKIP LOCKED) "
    "RETURNING a.ask_id, a.question, a.status, a.answer, a.answer_detail, a.created_at, a.source_ref, "
    "(SELECT s.thread_id FROM wonder_sitting s WHERE s.asked_id = a.ask_id LIMIT 1) AS thread_id"
)
# Read through to_jsonb: ``about`` arrives with PR #5908, and its absence means no want can name a run yet.
# A want's ``about`` holds keys that already exist as a diary event's subject_ref or a memory referent. Of the refs passed
# here only ``curiosity_focus:<focus id>`` is one today; a want about this question names that.
WANT_SQL = "SELECT EXISTS (SELECT 1 FROM orion_want_event e WHERE to_jsonb(e) -> 'about' ?| $1::text[])"
INSERT_SQL = (
    "INSERT INTO orion_ask (ask_id, asked_of, question, evidence_refs, image_refs, status, created_at, expires_at, "
    "source_kind, source_ref, answer_detail) VALUES ($1, 'juniper', $2, $3::jsonb, '[]'::jsonb, $4, now(), "
    "now() + make_interval(days => $5), $6, $7, $8::jsonb) ON CONFLICT (ask_id) DO NOTHING RETURNING ask_id"
)
TAKE_SQL = (
    "UPDATE orion_ask SET status = CASE WHEN status = 'open' THEN 'expired' ELSE status END, "
    "answer_detail = coalesce(answer_detail, '{}'::jsonb) "
    "|| jsonb_build_object('shown_to_run', $2::text, 'claimed_at', now()) "
    "WHERE ask_id IN (SELECT ask_id FROM orion_ask WHERE source_kind = $1 AND applied_at IS NULL "
    "AND (status <> 'open' OR expires_at <= now()) "
    "AND (answer_detail ->> 'claimed_at' IS NULL "
    "OR (answer_detail ->> 'claimed_at')::timestamptz < now() - make_interval(hours => $3)) "
    "ORDER BY created_at LIMIT 5 FOR UPDATE SKIP LOCKED) "
    "RETURNING ask_id, question, status, answer, answer_detail, created_at"
)
CONFIRM_SQL = (
    "UPDATE orion_ask SET applied_at = now() "
    "WHERE source_kind = $1 AND applied_at IS NULL AND answer_detail ->> 'shown_to_run' = $2"
)
RELEASE_SQL = (
    "UPDATE orion_ask SET answer_detail = answer_detail - 'shown_to_run' - 'claimed_at' "
    "WHERE source_kind = $1 AND applied_at IS NULL AND answer_detail ->> 'shown_to_run' = $2"
)
# Ids, days and statuses only. An open card past its week has expired, whether or not a run has marked it yet.
RECENT_CARDS_SQL = (
    "SELECT ask_id, created_at, CASE WHEN status = 'open' AND expires_at <= now() THEN 'expired' ELSE status END AS status "
    "FROM orion_ask WHERE source_kind = $1 AND question <> $2 AND created_at > now() - make_interval(days => $3) "
    "AND ask_id <> ALL($4::text[]) ORDER BY created_at DESC LIMIT 30"
)
# The 10 minutes leave room for the run's own completed event, which normally opens the card.
UNASKED_SQL = (
    "SELECT f.offered_run_id FROM curiosity_focus_request f WHERE f.chat_correlation_id LIKE 'reverie:%' "
    "AND f.status = 'ran' AND f.outcome_stamped_at BETWEEN now() - interval '48 hours' AND now() - interval '10 minutes' "
    "AND NOT EXISTS (SELECT 1 FROM orion_ask a WHERE a.ask_id = 'curiosity-question-' || f.offered_run_id) "
    "ORDER BY f.outcome_stamped_at"
)


def ask_id_for(run_id: str) -> str:
    return f"curiosity-question-{run_id}"


def wonder_ask_id_for(sitting_id: str) -> str:
    return f"wonder-question-{sitting_id}"


def is_same_question(a: str, b: str) -> bool:
    x, y = set(WORD.findall((a or "").lower())), set(WORD.findall((b or "").lower()))
    return bool(x and y) and len(x & y) / len(x | y) >= SAME_QUESTION_JACCARD


def name_the_earlier_one(question: str, earlier: List[Any]) -> str:
    """``ASKED_BEFORE`` with the card that blocked it. Pure. A person card is named by id and kind only: those cards are
    not in Orion's view of their questions."""
    row = next(r for r in earlier if is_same_question(question, str(r["question"] or "")))
    if row["source_kind"] not in SHARED_QUESTION_KINDS:
        return f"{ASKED_BEFORE}: a 'who is this' card ({row['ask_id']})"
    return f'{ASKED_BEFORE}: "{row["question"]}" ({row["ask_id"]})'


def why_not_asked(question: str, earlier: List[Any], *, has_want: bool) -> Optional[str]:
    """The reason this question gets no card, in words Orion will read, or None. Pure."""
    if has_want:
        return HAS_A_WANT
    if any(is_same_question(question, str(r["question"] or "")) for r in earlier):
        return ASKED_BEFORE
    mine = [r for r in earlier if r["source_kind"] in SHARED_QUESTION_KINDS]
    if any(r["is_open"] for r in mine):
        return ALREADY_OPEN
    if any(r["is_recent"] for r in mine):
        return ONE_TODAY
    return None


async def _taken_back_before(conn, question: str) -> bool:
    try:     # here and not above: orion/curiosity's tests load this file by its path, without Hub's other scripts
        from scripts.taken_back import same_question
    except Exception as exc:  # noqa: BLE001 -- as when the check itself fails: the question goes out, and it is logged
        logger.error("taken_back_question_not_checked err=%s", type(exc).__name__)
        return False
    return await same_question(conn, question)


async def open_card(pool: Any, *, run_id: str, ask: AskForJuniper, refs: Sequence[str] = (),
                    with_guess: bool = False) -> Optional[str]:
    """"asked", "not_asked", or None when there is no question or this run already has its row. ``with_guess``: Orion's guess of
    her answer is stored in the same transaction, so no card says there is a guess when there is none."""
    if not ask.question:
        return None
    refs = [f"curiosity_run:{run_id}", *refs]
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_KEY)
            earlier = await conn.fetch(EARLIER_SQL, list(SHARED_QUESTION_KINDS), ONE_A_DAY_HOURS, EARLIER_DAYS)
            has_want = bool(await conn.fetchval(WANT_SQL, refs))
            reason = why_not_asked(ask.question, list(earlier), has_want=has_want)
            told = name_the_earlier_one(ask.question, list(earlier)) if reason == ASKED_BEFORE else reason
            question, detail = ask.question, {"why": ask.why, "found": ask.found, "known_by": ask.known_by}
            if await _taken_back_before(conn, question):     # whatever else holds it back: the row must not keep the words
                # The card is gone, so there is nothing to name; and her erased question must not come back in new words.
                reason = told = ASKED_BEFORE
                question, detail = NOT_KEPT, {"known_by": ask.known_by}
            detail |= {"not_asked": told} if told else {}
            stored = await conn.fetchval(
                INSERT_SQL, ask_id_for(run_id), question, json.dumps(refs), "withdrawn" if reason else "open",
                EXPIRES_AFTER_DAYS, ASK_KIND, f"curiosity_run:{run_id}", json.dumps(detail))
            if stored is not None and reason is None and with_guess and ask.guess:
                try:
                    from scripts.juniper_guess import store_guess

                    async with conn.transaction():   # a savepoint: a guess that cannot be stored must not cost the card
                        await store_guess(conn, ask_id_for(run_id), ask)
                except Exception as exc:  # noqa: BLE001 -- the card goes out without it
                    logger.warning("juniper_guess_not_stored run=%s err=%s", run_id, type(exc).__name__)
    if stored is None:
        return None
    logger.info("curiosity_ask_juniper run=%s asked=%s reason=%s known_by=%s", run_id, reason is None, reason or "-",
                ask.known_by or "unknown")
    return "not_asked" if reason else "asked"


async def note_missing_outcome(pool: Any, *, run_id: str) -> None:
    """A finished daydream run whose outcome note the graph does not hold: one ``withdrawn`` row that says so, instead of
    silence that looks like a choice not to ask. A graph that fails to answer raises before this, and is tried again."""
    stored = await pool.fetchval(
        INSERT_SQL, ask_id_for(run_id), NO_QUESTION, json.dumps([f"curiosity_run:{run_id}"]), "withdrawn",
        EXPIRES_AFTER_DAYS, ASK_KIND, f"curiosity_run:{run_id}", json.dumps({"not_asked": OUTCOME_MISSING}))
    if stored is not None:
        logger.warning("curiosity_ask_juniper_outcome_missing run=%s", run_id)


def _detail(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return dict(value) if isinstance(value, dict) else {}


async def take_answers(pool: Any, *, run_id: str) -> List[Dict[str, Any]]:
    rows = [dict(r) for r in await pool.fetch(TAKE_SQL, ASK_KIND, run_id, CLAIM_STALE_HOURS)]
    for row in rows:
        row["not_asked"] = _detail(row.pop("answer_detail", None)).get("not_asked")
    return sorted(rows, key=lambda r: r["created_at"])


async def remember_card_answers(pool: Any) -> int:
    """Give every answered card of either kind its memory, unless the switch is off. Called when she answers and when a run
    starts. Never raises: her answer is on the card already, and the next call finds it again."""
    from orion.memory.episode.card_answer import remember_answers
    from scripts.settings import settings

    if not settings.HUB_ASK_ANSWER_MEMORY_ENABLED:
        return 0
    try:
        return await remember_answers(pool)
    except Exception as exc:  # noqa: BLE001 -- an error text could quote her: the type only
        logger.warning("juniper_card_memory_failed err=%s", type(exc).__name__)
        return 0


async def recent_cards(pool: Any, *, but: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Orion's own cards of the last EARLIER_DAYS, newest first, without any words. ``but``: shown in full just above."""
    return [dict(r) for r in await pool.fetch(RECENT_CARDS_SQL, ASK_KIND, NO_QUESTION, EARLIER_DAYS, list(but))]


async def runs_without_a_card(pool: Any) -> List[str]:
    return [str(r["offered_run_id"]) for r in await pool.fetch(UNASKED_SQL)]


async def confirm_answers(pool: Any, *, run_id: str) -> None:
    await pool.execute(CONFIRM_SQL, ASK_KIND, run_id)


async def release_answers(pool: Any, *, run_id: str) -> None:
    await pool.execute(RELEASE_SQL, ASK_KIND, run_id)


async def open_wonder_card(
    pool: Any, *, sitting_id: str, question: str
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Open one wonder_question card for Juniper, sharing the 1/day and 1-open cap with curiosity_question.

    Returns ``("asked", ask_id, None)``, ``("not_asked", ask_id, reason)``, or ``(None, None, None)``.
    """
    q = " ".join((question or "").split())[:500]
    if not q:
        return None, None, None
    ask_id = wonder_ask_id_for(sitting_id)
    refs = [f"wonder_sitting:{sitting_id}"]
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK_KEY)
            earlier = await conn.fetch(EARLIER_SQL, list(SHARED_QUESTION_KINDS), ONE_A_DAY_HOURS, EARLIER_DAYS)
            reason = why_not_asked(q, list(earlier), has_want=False)
            told = name_the_earlier_one(q, list(earlier)) if reason == ASKED_BEFORE else reason
            if await _taken_back_before(conn, q):
                reason = told = ASKED_BEFORE
                q = NOT_KEPT
            detail = {"sitting_id": sitting_id, **({"not_asked": told} if told else {})}
            stored = await conn.fetchval(
                INSERT_SQL,
                ask_id,
                q,
                json.dumps(refs),
                "withdrawn" if reason else "open",
                EXPIRES_AFTER_DAYS,
                WONDER_ASK_KIND,
                f"wonder_sitting:{sitting_id}",
                json.dumps(detail),
            )
    if stored is None:
        return None, ask_id, None
    logger.info("wonder_ask_juniper sitting=%s asked=%s reason=%s", sitting_id, reason is None, reason or "-")
    return ("not_asked" if reason else "asked"), str(stored), reason


async def take_wonder_answers(pool: Any, *, sitting_id: str) -> List[Dict[str, Any]]:
    """Claim every ended wonder_question card (answered, dismissed/passed, or expired past 7 days)."""
    rows = [dict(r) for r in await pool.fetch(TAKE_WONDER_SQL, WONDER_ASK_KIND, sitting_id, CLAIM_STALE_HOURS)]
    for row in rows:
        row["not_asked"] = _detail(row.pop("answer_detail", None)).get("not_asked")
    return sorted(rows, key=lambda r: r["created_at"])


async def confirm_wonder_answers(pool: Any, *, sitting_id: str) -> None:
    await pool.execute(CONFIRM_SQL, WONDER_ASK_KIND, sitting_id)


async def release_wonder_answers(pool: Any, *, sitting_id: str) -> None:
    await pool.execute(RELEASE_SQL, WONDER_ASK_KIND, sitting_id)
