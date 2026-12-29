"""Orion's guess of what Juniper will say, the stranger's guess, her tap, and what Orion took from it
(docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md). The one writer of ``juniper_guess``.

* ``store_guess``: in the transaction that opens the card (``curiosity_ask_juniper.open_card``).
* ``ask_the_stranger``: one call, shown the card's words and nothing else. A failure leaves its reason on the row and the card
  works as before. The GPU pool may serve it by another model than the run's: then it is asked again, at most twice, while the
  card is open. Both models are kept, as the run's record and the gateway name them.
* ``open_envelope``: after her answer is stored, both guesses as left and right. Nothing before that call reads a guess for
  her page; ``has_guess`` is all it is told.
* ``pick_closer``: her tap, once. Names come back only here and, later, in ``between_us``. It also looks whether she could have
  read Orion's guess before.
* ``COUNTS_SQL``: which taps count. Same known model on both sides, and no copy of the guess in what she could read.
* ``between_us``, ``correct``, ``forget``: the page of past questions.
* ``add_guesses``, ``take_news``, ``confirm_news``, ``release_news``, ``keep_what_was_taken``: what a later run is shown and writes.

No log line here carries a word of hers or of a guess.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

from orion.cognition.cortex_payload_extract import cortex_payload_truncated, looks_like_error_text
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage
from orion.curiosity.ask_juniper import AskForJuniper, clean_guess, stranger_prompt
from orion.curiosity.guess_seen import guess_was_shown
from orion.curiosity.worldview import LABEL_FINDING, hops_for_run_cypher, outcome_for_run_cypher
from orion.llm.resource_lease import GPU_LEASE_ROUTE
from orion.llm.routes import ACCEPTED_LLM_ROUTES
from orion.memory.episode.card_answer import CARD_KINDS, forget_answer
from orion.memory.mesh_edge import runs_to_mark
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from scripts import taken_back

logger = logging.getLogger("orion-hub.juniper-guess")

STRANGER_VERB = "juniper_card_stranger"
STRANGER_MAX_TOKENS = 200
STRANGER_TIMEOUT_SEC = 600.0
SAME_MODEL_TRIES = 3            # calls in all, to get the stranger's guess from the model that made Orion's
SAME_MODEL_WAIT_SEC = 120.0     # the pool places each call by what is free right then
RUN_RECORD_TRIES, RUN_RECORD_WAIT_SEC = 6, 5.0    # the run's record is written by another service, seconds after it ends
SEEN_TIMEOUT_SEC = 5.0          # she waits for it: her tap is answered after the check
SEEN_AGAIN_TIMEOUT_SEC = 60.0    # nobody waits for the later try
SEEN_MAX_ROWS = 3000       # of one source
GRAPH_ROWS = 200
PICKS = ("left", "right", "both", "neither", "skip")
TOO_LATE = "the card was closed before it was made"
TAKEN_BACK = "taken_back"
QUESTION_TAKEN_BACK = "(taken back)"
COPY_TAKEN_BACK = "it was very close to a question she has since taken back"
MAX_CORRECTION_CHARS = 2000
CLAIM_STALE_HOURS = 24
PAGE_LIMIT = 100
LOOK_AT_PAIRS = 40      # the one look the design allows: 26 or more of 40

STORE_GUESS_SQL = (
    "INSERT INTO juniper_guess (ask_id, guess, because, rests_on, written_at, made_at) "
    "VALUES ($1, $2, nullif($3, ''), nullif($4, ''), to_timestamp($5::float8 / 1000), now()) "
    "ON CONFLICT (ask_id) DO NOTHING"
)
# The run's last turn, and the model its own record says answered. attempts: a turn before the last may have run on another model.
GUESS_RUN_SQL = (
    "SELECT h.run_artifact ->> 'fcc_served_model' AS model, h.run_artifact -> 'step_count' AS steps, "
    "s.detail -> 'harness_elapsed_sec' AS sec, (s.detail ->> 'harness_started_at')::timestamptz AS started_at, "
    "EXISTS (SELECT 1 FROM gpu_pool_events e WHERE e.holder = 'durable-runs:' || s.run_id AND e.event = 'granted' "
    "AND e.generated_at > (s.detail ->> 'harness_started_at')::timestamptz - interval '1 day') AS held "
    "FROM substrate_durable_run_state s LEFT JOIN harness_turn_trace h ON h.correlation_id = s.detail ->> 'turn_correlation_id' "
    "WHERE s.run_id = $1 AND s.status = 'completed' ORDER BY s.created_at DESC LIMIT 1"
)
STORE_GUESS_MODEL_SQL = (
    "UPDATE juniper_guess SET guess_model = coalesce($2, guess_model), guess_route = $3, "
    "guess_run_sec = coalesce($4, guess_run_sec), guess_run_steps = coalesce($5, guess_run_steps) "
    "WHERE ask_id = $1 AND guess IS NOT NULL AND forgotten_at IS NULL"
)
HAS_GUESS_SQL = "SELECT written_at FROM juniper_guess WHERE ask_id = $1 AND guess IS NOT NULL AND stranger_at IS NULL"
WAITING_SQL = (
    "SELECT g.ask_id, a.question, a.answer_detail ->> 'why' AS why, a.answer_detail ->> 'found' AS found FROM juniper_guess g "
    "JOIN orion_ask a USING (ask_id) WHERE a.status = 'open' AND (a.expires_at IS NULL OR a.expires_at > now()) "
    "AND g.guess IS NOT NULL AND g.stranger_at IS NULL AND g.forgotten_at IS NULL ORDER BY g.made_at LIMIT 5"
)
# Only while the card is open: a guess that arrives after her answer is not one she could have been shown.
# The card's row is locked first, so her answer comes before this or after it: what she is shown is what the row says.
_OPEN_CARD = "WITH a AS (SELECT ask_id FROM orion_ask WHERE ask_id = $1 AND status = 'open' FOR SHARE) "
STORE_STRANGER_SQL = (
    f"{_OPEN_CARD}UPDATE juniper_guess g SET stranger_guess = $2, stranger_route = $3, stranger_missing_reason = $4, left_is = $5, "
    "stranger_model = $6, stranger_sec = $7, stranger_at = now() FROM a WHERE a.ask_id = g.ask_id "
    "AND g.guess IS NOT NULL AND g.stranger_at IS NULL AND g.forgotten_at IS NULL RETURNING g.ask_id"
)
# Same pair, now from the same model. Chosen by the model alone, never by what the guess says, and only before she has seen either.
STILL_CLOSED_SQL = (
    "SELECT 1 FROM juniper_guess g JOIN orion_ask a USING (ask_id) WHERE g.ask_id = $1 AND a.status = 'open' "
    "AND g.stranger_guess IS NOT NULL AND g.forgotten_at IS NULL"
)
SWAP_STRANGER_SQL = (
    f"{_OPEN_CARD}UPDATE juniper_guess g SET stranger_guess = $2, stranger_model = $3, stranger_sec = $4, stranger_at = now() FROM a "
    "WHERE a.ask_id = g.ask_id AND g.stranger_guess IS NOT NULL AND g.forgotten_at IS NULL RETURNING g.ask_id"
)
TOO_LATE_SQL = (
    "UPDATE juniper_guess SET stranger_missing_reason = $2, stranger_at = now() WHERE ask_id = $1 AND guess IS NOT NULL "
    "AND stranger_at IS NULL AND forgotten_at IS NULL"
)
ENVELOPE_SQL = (
    "SELECT g.guess, g.stranger_guess, g.left_is FROM juniper_guess g JOIN orion_ask a USING (ask_id) "
    "WHERE g.ask_id = $1 AND a.status = 'answered' AND g.guess IS NOT NULL AND g.forgotten_at IS NULL"
)
PICK_SQL = (
    "UPDATE juniper_guess g SET pick = CASE $2::text WHEN 'left' THEN g.left_is "
    "WHEN 'right' THEN CASE g.left_is WHEN 'orion' THEN 'stranger' ELSE 'orion' END ELSE $2::text END, picked_at = now(), "
    "seen_before_tap = 'not_checked' "
    "FROM orion_ask a WHERE a.ask_id = g.ask_id AND g.ask_id = $1 AND a.status = 'answered' AND g.picked_at IS NULL "
    "AND g.stranger_guess IS NOT NULL AND g.forgotten_at IS NULL RETURNING g.pick, g.left_is, g.guess, g.made_at, g.picked_at, "
    "concat_ws(' ', a.question, a.answer_detail ->> 'why', a.answer_detail ->> 'found') AS card"
)
# The one that has waited longest since its last try goes first, so a few that keep failing never hold up the others: with N waiting,
# each is tried again within N/3 kickoffs, rounded up. After 14 days it stays "not checked", which leaves it out of the count.
CHECK_AGAIN_SQL = (
    "SELECT g.ask_id, g.guess, g.made_at, g.picked_at, concat_ws(' ', a.question, a.answer_detail ->> 'why', a.answer_detail ->> 'found') AS card "
    "FROM juniper_guess g JOIN orion_ask a USING (ask_id) WHERE g.seen_before_tap = 'not_checked' AND g.pick IN ('orion', 'stranger') "
    "AND g.forgotten_at IS NULL AND g.picked_at > now() - interval '14 days' ORDER BY g.seen_tried_at NULLS FIRST, g.picked_at LIMIT 3"
)
# That run's closing text, the start of it kept as its finding, and its journal page.
RUN_TEXT_SQL = (
    "SELECT h.run_artifact ->> 'final_text' AS final_text, s.detail ->> 'finding_text' AS finding_text, j.title, j.body "
    "FROM substrate_durable_run_state s JOIN harness_turn_trace h ON h.correlation_id = s.detail ->> 'turn_correlation_id' "
    "LEFT JOIN journal_entries j ON j.entry_id = s.detail ->> 'journal_entry_id' "
    "WHERE s.run_id = $1 AND s.status = 'completed' ORDER BY s.created_at DESC LIMIT 1"
)
# What else of Orion's Hub could put before her between the card and her tap, by the name it is counted under. chat_history_log and
# notify_requests keep UTC without a zone, the others a zone. The day letter's email is the letter in HTML, so only the letter is read.
_NAIVE, _ZONED = "BETWEEN $1 AND $2", "BETWEEN ($1::timestamp AT TIME ZONE 'UTC') AND ($2::timestamp AT TIME ZONE 'UTC')"
SPAN_SQL = {
    "replies": f"SELECT response AS a FROM chat_history_log WHERE created_at {_NAIVE} AND response <> '' LIMIT $3",
    "messages": "SELECT title AS a, body_text AS b, body_md AS c, message_full_text AS d FROM notify_requests "
                f"WHERE created_at {_NAIVE} AND event_kind IS DISTINCT FROM 'orion_day.letter' LIMIT $3",
    "letters": f"SELECT note_md AS a, carry_forward_md AS b FROM orion_day_letter WHERE created_at {_ZONED} LIMIT $3",
    "journals": f"SELECT title AS a, body AS b FROM journal_entries WHERE created_at {_ZONED} LIMIT $3",
    "pages": f"SELECT content AS a, change_note AS b FROM self_concept_history WHERE created_at {_ZONED} LIMIT $3",
    "sessions": "SELECT body AS a FROM orion_session_turn WHERE speaker = 'orion' "        # most of it goes to GitHub as well
                f"AND created_at {_ZONED} LIMIT $3",
    "consults": f"SELECT text AS a FROM orion_consult_turn WHERE speaker = 'Orion' AND created_at {_ZONED} LIMIT $3",
    "dreams": f"SELECT day_text AS a, note AS b FROM dream_day WHERE created_at {_ZONED} "
              f"UNION ALL SELECT tldr, narrative FROM dreams WHERE created_at {_NAIVE} LIMIT $3",
    "daydreams": f"SELECT question AS a, why AS b FROM reverie_question WHERE created_at {_ZONED} LIMIT $3",
    "wonder_pages": f"SELECT words AS a FROM wonder_page WHERE created_at {_ZONED} LIMIT $3",
}
# Orion's other question cards, and what the page of past questions shows of them: their line, and why they guessed. Not this card:
# its own words are known to both sides, and its lines wait for her tap.
_IN_SPAN = _ZONED.replace("$2", "$3").replace("$1", "$2")
OTHER_CARDS_SQL = (
    f"SELECT CASE WHEN a.created_at {_IN_SPAN} THEN concat_ws(' ', a.question, a.answer_detail ->> 'why', a.answer_detail ->> 'found') END AS a, "
    f"CASE WHEN g.took_at {_IN_SPAN} THEN g.took END AS b, CASE WHEN g.picked_at {_IN_SPAN} THEN g.because END AS c "
    "FROM orion_ask a LEFT JOIN juniper_guess g USING (ask_id) WHERE a.ask_id <> $1 AND a.source_kind = ANY($4::text[]) "
    f"AND (a.created_at {_IN_SPAN} OR g.took_at {_IN_SPAN} OR g.picked_at {_IN_SPAN}) LIMIT {SEEN_MAX_ROWS}"
)
STORE_SEEN_SQL = (
    "UPDATE juniper_guess SET seen_before_tap = $2, seen_sources = $3::jsonb, seen_tried_at = NULL "
    "WHERE ask_id = $1 AND picked_at IS NOT NULL AND forgotten_at IS NULL"
)
SEEN_TRIED_SQL = "UPDATE juniper_guess SET seen_tried_at = clock_timestamp() WHERE ask_id = $1 AND forgotten_at IS NULL"
PAGE_SQL = (
    "SELECT a.ask_id, a.source_kind, a.status, a.question, a.answer, a.created_at, a.answered_at, g.guess, g.because, "
    "g.stranger_guess, g.stranger_missing_reason, g.left_is, g.pick, g.took, g.took_at, g.correction, g.corrected_at, "
    "g.forgotten_at FROM orion_ask a LEFT JOIN juniper_guess g USING (ask_id) WHERE a.source_kind = ANY($1::text[]) "
    "AND a.status IN ('answered', 'taken_back') ORDER BY coalesce(a.answered_at, a.created_at) DESC, a.ask_id LIMIT $2 OFFSET $3"
)
# Why a tap on one of the two does or does not count. One reason each, the first that fits.
_USES = (
    "WITH p AS (SELECT g.guess_model, g.pick, g.guess, g.stranger_guess, g.tap_removed, g.forgotten_at, a.status, CASE "
    "WHEN g.pick IS NULL OR g.pick NOT IN ('orion', 'stranger') THEN 'no_side' "
    "WHEN g.seen_before_tap = 'yes' THEN 'seen' WHEN g.seen_before_tap IS DISTINCT FROM 'no' THEN 'not_checked' "
    "WHEN g.guess_model IS NULL OR g.stranger_model IS NULL THEN 'model_unknown' "
    "WHEN g.guess_model <> g.stranger_model THEN 'other_model' ELSE 'counts' END AS use "
    "FROM juniper_guess g JOIN orion_ask a USING (ask_id)) "
)
COUNTS_SQL = (
    _USES + "SELECT count(*) FILTER (WHERE pick = 'orion' AND use = 'counts') AS orion, "
    "count(*) FILTER (WHERE pick = 'stranger' AND use = 'counts') AS stranger, "
    "count(*) FILTER (WHERE use = 'other_model') AS other_model, count(*) FILTER (WHERE use = 'model_unknown') AS model_unknown, "
    "count(*) FILTER (WHERE use = 'seen') AS seen, count(*) FILTER (WHERE use = 'not_checked') AS not_checked, "
    "count(*) FILTER (WHERE pick = 'both') AS both, count(*) FILTER (WHERE pick = 'neither') AS neither, "
    "count(*) FILTER (WHERE pick = 'skip') AS skipped, "
    "count(*) FILTER (WHERE guess IS NOT NULL AND stranger_guess IS NULL AND status = 'answered') AS no_stranger, "
    "count(*) FILTER (WHERE stranger_guess IS NOT NULL AND pick IS NULL AND status = 'answered') AS not_tapped, "
    "count(*) FILTER (WHERE tap_removed) AS taps_removed FROM p"
)
# The look at 40 says something about the model that made the pairs, so the page says which one, and how many.
MODELS_SQL = _USES + "SELECT guess_model AS model, count(*) AS pairs FROM p WHERE use = 'counts' GROUP BY guess_model ORDER BY 2 DESC, 1"
OWN_CARD_SQL = "SELECT status FROM orion_ask WHERE ask_id = $1 AND source_kind = ANY($2::text[])"
CORRECT_SQL = (
    "INSERT INTO juniper_guess (ask_id, correction, corrected_at) VALUES ($1, $2, now()) ON CONFLICT (ask_id) DO UPDATE "
    "SET earlier_corrections = CASE WHEN juniper_guess.correction <> excluded.correction "
    "THEN array_append(juniper_guess.earlier_corrections, juniper_guess.correction) ELSE juniper_guess.earlier_corrections END, "
    "correction = excluded.correction, corrected_at = excluded.corrected_at, news_run_id = NULL, news_claimed_at = NULL "
    "WHERE juniper_guess.forgotten_at IS NULL RETURNING ask_id"
)
FORGET_ASK_SQL = (
    "UPDATE orion_ask SET status = 'taken_back', question = $2, answer = NULL, answer_detail = '{}'::jsonb, "
    "evidence_refs = '[]'::jsonb, image_ref = NULL, image_refs = '[]'::jsonb, applied_at = coalesce(applied_at, now()) "
    "WHERE ask_id = $1"
)
# A question held back as "the same as one before" quotes the forgotten one, and is close to it word for word: it goes too.
FORGET_COPIES_SQL = (
    "UPDATE orion_ask SET question = $2, evidence_refs = '[]'::jsonb, answer_detail = jsonb_build_object('not_asked', $3::text) "
    "WHERE status = 'withdrawn' AND source_kind = ANY($4::text[]) AND strpos(answer_detail ->> 'not_asked', '(' || $1 || ')') > 0"
)
FORGET_GUESS_SQL = (
    "INSERT INTO juniper_guess (ask_id, forgotten_at) VALUES ($1, now()) ON CONFLICT (ask_id) DO UPDATE SET guess = NULL, "
    "because = NULL, rests_on = NULL, stranger_guess = NULL, stranger_missing_reason = NULL, left_is = NULL, pick = NULL, "
    "guess_model = NULL, guess_route = NULL, stranger_model = NULL, stranger_route = NULL, seen_before_tap = NULL, "
    "guess_run_sec = NULL, guess_run_steps = NULL, stranger_sec = NULL, seen_sources = NULL, seen_tried_at = NULL, "
    "tap_removed = coalesce(juniper_guess.pick IN ('orion', 'stranger'), false), written_at = NULL, news_shown_at = NULL, "
    "picked_at = NULL, took = NULL, took_run_id = NULL, took_at = NULL, correction = NULL, corrected_at = NULL, "
    "earlier_corrections = '{}', news_run_id = NULL, news_claimed_at = NULL, forgotten_at = now()"
)
# The row first, so a correction made at the same moment waits for Forget, or is read by it.
FORGET_ROW_SQL = "INSERT INTO juniper_guess (ask_id) VALUES ($1) ON CONFLICT (ask_id) DO NOTHING"
HER_WORDS_SQL = (
    "SELECT array_remove(ARRAY[a.answer, g.correction] || g.earlier_corrections, NULL) AS words, a.question FROM juniper_guess g "
    "JOIN orion_ask a USING (ask_id) WHERE g.ask_id = $1 FOR UPDATE OF g"
)
# One-way marks of them (orion/memory/mesh_edge.py). The key is drawn and used inside Postgres: neither ever comes back here.
KEEP_KEY_SQL = "INSERT INTO juniper_taken_back_key DEFAULT VALUES ON CONFLICT DO NOTHING"
KEEP_MARKS_SQL = (
    "INSERT INTO juniper_taken_back_mark (mark) SELECT sha256(k.key || decode(d.digest, 'hex')) "
    "FROM unnest($1::text[]) AS d(digest) CROSS JOIN juniper_taken_back_key k ON CONFLICT DO NOTHING"
)
FOR_RUN_SQL = (
    "SELECT ask_id, guess, because, rests_on, pick, took, correction, "
    "(stranger_guess IS NOT NULL AND picked_at IS NULL) AS guess_waits FROM juniper_guess "
    "WHERE ask_id = ANY($1::text[]) AND forgotten_at IS NULL"
)
# A tap or a correction that came after a run was shown her answer. Both kinds of card. A skip counts: until any tap the run was
# shown her answer without Orion's guess (add_guesses).
_SHOWN = "greatest(coalesce((a.answer_detail ->> 'claimed_at')::timestamptz, a.applied_at), g.news_shown_at)"
TAKE_NEWS_SQL = (
    "UPDATE juniper_guess SET news_run_id = $1, news_claimed_at = now() WHERE ask_id IN ("
    "SELECT g.ask_id FROM juniper_guess g JOIN orion_ask a USING (ask_id) WHERE a.status = 'answered' "
    "AND a.applied_at IS NOT NULL AND g.forgotten_at IS NULL "
    f"AND greatest(g.picked_at, g.corrected_at) > {_SHOWN} "
    # A claim that ended (shown = claimed) is no claim: a tap after a correction was told is told at once, not a day later.
    "AND (g.news_claimed_at IS NULL OR g.news_run_id IS NULL OR g.news_shown_at = g.news_claimed_at OR g.news_claimed_at < now() - make_interval(hours => $2)) "
    "ORDER BY g.ask_id LIMIT 5 FOR UPDATE OF g SKIP LOCKED) RETURNING ask_id"
)
NEWS_ROWS_SQL = (
    "SELECT ask_id, question, status, answer, created_at FROM orion_ask WHERE ask_id = ANY($1::text[]) ORDER BY created_at"
)
CONFIRM_NEWS_SQL = "UPDATE juniper_guess SET news_shown_at = news_claimed_at WHERE news_run_id = $1 AND forgotten_at IS NULL"
RELEASE_NEWS_SQL = (
    "UPDATE juniper_guess SET news_run_id = NULL, news_claimed_at = NULL WHERE news_run_id = $1 "
    "AND news_shown_at IS DISTINCT FROM news_claimed_at"
)
# What this run was shown and she has not taken back. took is checked against it: a run writes only about what it saw.
SHOWN_TO_RUN_SQL = (
    "SELECT a.ask_id FROM orion_ask a LEFT JOIN juniper_guess g USING (ask_id) WHERE a.source_kind = ANY($2::text[]) "
    "AND a.status = 'answered' AND (a.answer_detail ->> 'shown_to_run' = $1 OR g.news_run_id = $1)"
)
TOOK_SQL = (
    "INSERT INTO juniper_guess (ask_id, took, took_run_id, took_at) SELECT a.ask_id, $2, $3, now() FROM orion_ask a "
    "WHERE a.ask_id = $1 AND a.status = 'answered' ON CONFLICT (ask_id) DO UPDATE SET took = excluded.took, "
    "took_run_id = excluded.took_run_id, took_at = excluded.took_at WHERE juniper_guess.forgotten_at IS NULL RETURNING ask_id"
)


class StrangerFailed(RuntimeError):
    """Why there is no second guess, in a few plain words. Never holds model text."""


def enabled() -> bool:
    from scripts.settings import settings

    return bool(settings.HUB_JUNIPER_GUESS_ENABLED)


def draw_side() -> str:
    """Who stands on the left. A fresh draw for each card, so a place never means a person."""
    return secrets.choice(("orion", "stranger"))


def _run_id(ask_id: str) -> str:
    return ask_id.removeprefix("curiosity-question-")     # curiosity_ask_juniper.ask_id_for


async def store_guess(conn: Any, ask_id: str, ask: AskForJuniper) -> None:
    await conn.execute(STORE_GUESS_SQL, ask_id, ask.guess, ask.because, ask.rests_on, ask.written_ms)


def model_name(raw: Any) -> Optional[str]:
    """One name for one set of weights: the run's record and the gateway spell it differently. None for what names no weights: a
    route, a placeholder ("Active-GGUF-Model"), or nothing."""
    name = str(raw or "").strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    name = re.sub(r"-\d{5}-of-\d{5}$", "", re.sub(r"\.(gguf|safetensors|bin)$", "", name))
    return None if not name or name.startswith("<") or name == "active-gguf-model" or name in ACCEPTED_LLM_ROUTES else name


def _number(raw: Any) -> Optional[float]:
    """A JSON number out of a run's record. None for anything else."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 <= value < 1e7 else None


async def _keep_guess_model(pool: Any, ask_id: str, written_at: Optional[datetime], route: str) -> Optional[str]:
    """Which model made Orion's guess, onto the row, with how long that run took. None, and left empty, when that is not certain: no record of the run's model, or a guess
    written before the run's last turn began (an earlier try, maybe on another model). Never raises."""
    model = None
    try:
        for tries in range(RUN_RECORD_TRIES):
            if tries:
                await asyncio.sleep(RUN_RECORD_WAIT_SEC)
            run = await pool.fetchrow(GUESS_RUN_SQL, _run_id(ask_id))
            if run is not None and run["model"]:
                break
        if run is not None:
            started = run["started_at"]
            sec = steps = None      # like the model: of the last turn, so only when that turn wrote the guess
            if started is not None and written_at is not None and written_at >= started:
                model, sec, steps = model_name(run["model"]), _number(run["sec"]), _number(run["steps"])
            await pool.execute(STORE_GUESS_MODEL_SQL, ask_id, model, GPU_LEASE_ROUTE if run["held"] else route, sec,
                               None if steps is None else int(steps))
    except Exception as exc:  # noqa: BLE001 -- the pair is then counted as "model unknown"
        logger.warning("juniper_guess_model_not_kept ask_id=%s err=%s", ask_id, type(exc).__name__)
        return None
    return model


async def cards_waiting_for_a_stranger(pool: Any) -> List[Dict[str, Any]]:
    return [dict(r) for r in await pool.fetch(WAITING_SQL)]


def stranger_request(prompt: str, *, route: str, trace_id: str) -> CortexClientRequest:
    """The prompt as the only message: no identity, no recall, no beliefs, nothing about her."""
    return CortexClientRequest(
        mode="brain", route_intent="none", verb=STRANGER_VERB, packs=[],
        options={
            "caller_messages_verbatim": True, "llm_route": route, "llm_lane": "agent", "execution_lane": "background",
            "max_tokens": STRANGER_MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
            "gateway_read_timeout_sec": STRANGER_TIMEOUT_SEC, "skip_brain_reply_context": True, "skip_unified_beliefs": True,
            "skip_autonomy_context": True, "skip_chat_stance_inputs": True, "skip_spark_candidate_publish": True, "no_write": True,
        },
        recall=RecallDirective(enabled=False, required=False),
        context=CortexClientContext(messages=[LLMMessage(role="user", content=prompt)], raw_user_text=prompt,
                                    trace_id=trace_id, metadata={"purpose": STRANGER_VERB}),
    )


async def _call(bus: Any, prompt: str, *, route: str, source: Any, request_channel: str, result_prefix: str) -> tuple[str, Optional[str]]:
    """The guess, and the model the gateway says served it."""
    corr = uuid4()
    reply = f"{result_prefix}:{corr}"
    try:
        raw = await bus.rpc_request(
            request_channel,
            BaseEnvelope(kind="cortex.orch.request", source=source, correlation_id=corr, reply_to=reply,
                         payload=stranger_request(prompt, route=route, trace_id=str(corr)).model_dump(mode="json")),
            reply_channel=reply, timeout_sec=STRANGER_TIMEOUT_SEC, require_listener=True)
    except Exception as exc:  # noqa: BLE001 -- the card goes on without it
        raise StrangerFailed(f"the call failed ({type(exc).__name__})") from exc
    decoded = bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
    payload = decoded.envelope.payload if decoded.ok else None
    if not isinstance(payload, dict) or not payload.get("ok", False):
        raise StrangerFailed("the model gave no usable reply")
    text = str(payload.get("final_text") or "").strip()
    if not text or looks_like_error_text(text):
        raise StrangerFailed("the model gave no usable reply")
    if cortex_payload_truncated(payload):
        raise StrangerFailed("the reply was cut off")
    guess = clean_guess(text)
    if not guess:
        raise StrangerFailed("the reply was not in the agreed form")
    meta = payload.get("metadata")
    return guess, model_name(meta.get("model")) if isinstance(meta, dict) else None


async def ask_the_stranger(pool: Any, bus: Any, card: Dict[str, Any], *, route: str, source: Any, request_channel: str,
                           result_prefix: str) -> Optional[str]:
    """One card. Returns "guessed", the reason there is none, or None when the row had moved on.

    A failed first call is final. A guess by another model than Orion's is kept, and the stranger is asked again while the card is
    open. No route of the pool names the model a run got, so asking again is the simple way to the same one."""
    ask_id = str(card["ask_id"])
    has = await pool.fetchrow(HAS_GUESS_SQL, ask_id)
    if has is None:   # the card went out without its guess: no pair, no call
        return None
    mine = await _keep_guess_model(pool, ask_id, has["written_at"], route)
    prompt = stranger_prompt(str(card["question"]), str(card.get("why") or ""), str(card.get("found") or ""))
    guess = theirs = reason = took = None

    async def ask() -> tuple[str, Optional[str], float]:
        started = time.monotonic()
        said, by = await _call(bus, prompt, route=route, source=source, request_channel=request_channel, result_prefix=result_prefix)
        return said, by, round(time.monotonic() - started, 2)

    try:
        guess, theirs, took = await ask()
    except StrangerFailed as exc:
        reason = str(exc)
    stored = await pool.fetchval(STORE_STRANGER_SQL, ask_id, guess, route, reason, draw_side() if guess else None, theirs, took)
    if stored is None:
        await pool.execute(TOO_LATE_SQL, ask_id, TOO_LATE)
    calls = 1
    while stored is not None and guess and mine and theirs != mine and calls < SAME_MODEL_TRIES:
        await asyncio.sleep(SAME_MODEL_WAIT_SEC)
        if not await pool.fetchval(STILL_CLOSED_SQL, ask_id):
            break
        calls += 1
        try:
            again, by, took = await ask()
        except StrangerFailed:
            continue
        if by == mine and await pool.fetchval(SWAP_STRANGER_SQL, ask_id, again, by, took) is not None:
            theirs = by
    logger.info("juniper_guess_stranger ask_id=%s route=%s outcome=%s calls=%d guess_model=%s stranger_model=%s", ask_id, route,
                "too_late" if stored is None else reason or "guessed", calls, mine, theirs)
    return None if stored is None else reason or "guessed"


def _left_right(row: Any) -> Dict[str, str]:
    a, b = str(row["guess"]), str(row["stranger_guess"])
    return {"left": a, "right": b} if row["left_is"] == "orion" else {"left": b, "right": a}


async def open_envelope(pool: Any, ask_id: str) -> Optional[Dict[str, Any]]:
    """Both guesses without names, now that her answer is stored. With no second guess: Orion's own, and that it is alone."""
    await pool.execute(TOO_LATE_SQL, ask_id, TOO_LATE)
    row = await pool.fetchrow(ENVELOPE_SQL, ask_id)
    if row is None:
        return None
    return {"orion": str(row["guess"]), "alone": True} if row["stranger_guess"] is None else _left_right(row)


async def cards_with_a_guess(conn: Any, ask_ids: Sequence[str]) -> set[str]:
    rows = await conn.fetch("SELECT ask_id FROM juniper_guess WHERE ask_id = ANY($1::text[]) AND guess IS NOT NULL", list(ask_ids))
    return {str(r["ask_id"]) for r in rows}


def _wiki_texts(start: datetime, end: datetime) -> List[str]:
    """Orion's wiki pages and their kept versions, written in that time. A page written over since is read as it is now or not at all."""
    from orion.dig.wiki import guard_files

    return [path.read_text(encoding="utf-8", errors="replace") for _name, path, (_ino, _size, mtime_ns, _ctime) in guard_files(hold_unreadable=True)
            if start.timestamp() <= mtime_ns / 1e9 <= end.timestamp()]


def _words(row: Any) -> List[str]:
    return [str(v) for v in row.values() if v]


async def _what_she_could_read(pool: Any, reader: Any, row: Any, ask_id: str) -> Dict[str, List[List[str]]]:
    """What Hub could show her before her tap: the texts of each row, by source. Raises when any of it cannot be read: no answer is not a clean answer.

    What nothing found means: a run that made a card has a closing text, notes, and the outcome its question was read from. None of one
    of those is a record that is missing, not a clean one. Every other source may well be empty between a card and her tap."""
    run_id = _run_id(ask_id)
    run = await pool.fetchrow(RUN_TEXT_SQL, run_id)
    if run is None or not run["final_text"]:
        raise LookupError("no record of the run's text")
    found = {"run_text": [_words(run)]}
    # An hour early: a reply may be stored under the time its turn began.
    start, end = row["made_at"] - timedelta(hours=1), row["picked_at"]
    span = [t.astimezone(timezone.utc).replace(tzinfo=None) for t in (start, end)]
    for name, sql in SPAN_SQL.items():
        rows = await pool.fetch(sql, *span, SEEN_MAX_ROWS)
        if len(rows) >= SEEN_MAX_ROWS:
            raise LookupError(f"too many {name} to read")
        found[name] = [_words(r) for r in rows]
    found["other_cards"] = [_words(r) for r in await pool.fetch(OTHER_CARDS_SQL, ask_id, *span, list(CARD_KINDS))]
    if reader is None:
        raise LookupError("no graph to read")
    findings = f"MATCH (f:{LABEL_FINDING}) WHERE f.run_id = '{run_id}' RETURN f.text AS text, f.evidence AS evidence LIMIT {GRAPH_ROWS}"

    def graph() -> List[List[Dict[str, Any]]]:
        return [reader.query(q) for q in (hops_for_run_cypher(run_id), findings, outcome_for_run_cypher(run_id))]

    notes = await asyncio.to_thread(graph)
    if any(len(rows) >= GRAPH_ROWS for rows in notes):
        raise LookupError("too many notes to read")
    if not notes[0] or not notes[2]:
        raise LookupError("no notes of the run in the graph")
    found |= {name: [_words(r) for r in rows] for name, rows in zip(("run_notes", "findings", "outcome"), notes)}
    found["wiki"] = [[text] for text in await asyncio.to_thread(_wiki_texts, start, end)]
    return found


async def _keep_seen(pool: Any, reader: Any, row: Any, ask_id: str, timeout_sec: float = SEEN_TIMEOUT_SEC) -> None:
    """Whether Orion's guess was already in something she could read. The row says "not_checked" from her tap until this has an answer,
    and keeps saying so when it fails. Never raises, never logs a word."""
    async def look() -> tuple[bool, Dict[str, int]]:
        found = await _what_she_could_read(pool, reader, row, ask_id)
        texts = [t for rows in found.values() for row_texts in rows for t in row_texts]
        seen = await asyncio.to_thread(guess_was_shown, str(row["guess"]), str(row["card"] or ""), texts)
        return seen, {name: len(rows) for name, rows in found.items()}

    try:
        seen, read = await asyncio.wait_for(look(), timeout_sec)
        await pool.execute(STORE_SEEN_SQL, ask_id, "yes" if seen else "no", json.dumps(read))
        logger.info("juniper_guess_seen_check ask_id=%s seen=%s read=%s", ask_id, seen, " ".join(f"{k}:{n}" for k, n in read.items()))
    except Exception as exc:  # noqa: BLE001 -- her tap stands; the pair is left out of the count
        why = str(exc) if type(exc) is LookupError else ""      # ours, and plain. A driver's text can hold her words
        logger.warning("juniper_guess_seen_not_checked ask_id=%s err=%s why=%s", ask_id, type(exc).__name__, why or "-")
        try:
            await pool.execute(SEEN_TRIED_SQL, ask_id)
        except Exception as again:  # noqa: BLE001
            logger.warning("juniper_guess_seen_try_not_kept ask_id=%s err=%s", ask_id, type(again).__name__)


async def check_again(pool: Any, reader: Any) -> None:
    """The check of a tap that could not be made at the time. Same texts, same time span, so the answer is the same one, later."""
    for row in await pool.fetch(CHECK_AGAIN_SQL):
        await _keep_seen(pool, reader, row, str(row["ask_id"]), SEEN_AGAIN_TIMEOUT_SEC)


async def pick_closer(pool: Any, ask_id: str, pick: str, *, reader: Any = None) -> Optional[Dict[str, str]]:
    """Her tap, once. None when there is nothing to tap: no pair, not answered, taken back, or tapped already."""
    row = await pool.fetchrow(PICK_SQL, ask_id, pick)
    if row is None:
        return None
    logger.info("juniper_guess_tapped ask_id=%s", ask_id)
    if row["pick"] in ("orion", "stranger"):
        await _keep_seen(pool, reader, row, ask_id)
    return {"pick": str(row["pick"]), "left_is": str(row["left_is"])}


def _iso(value: Any) -> Optional[str]:
    return value.astimezone(timezone.utc).isoformat() if isinstance(value, datetime) else None


def _page_row(row: Any, with_guesses: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ask_id": row["ask_id"], "kind": row["source_kind"], "asked_at": _iso(row["created_at"])}
    if row["status"] == TAKEN_BACK:
        return {**out, "forgotten": True, "forgotten_at": _iso(row["forgotten_at"])}
    out |= {"forgotten": False, "question": row["question"], "answer": row["answer"], "answered_at": _iso(row["answered_at"]),
            "took": row["took"], "took_at": _iso(row["took_at"]), "correction": row["correction"],
            "corrected_at": _iso(row["corrected_at"]), "guesses": None, "pick": None}
    if not row["guess"]:
        return out
    if not with_guesses:
        return out if row["pick"] or row["stranger_guess"] is None else out | {"took": None, "took_at": None}
    if row["stranger_guess"] is None:
        return {**out, "guesses": {"orion": row["guess"], "alone": True}}
    out["guesses"] = _left_right(row)      # no names, and nothing that gives them away, until she has tapped
    if row["pick"]:
        return out | {"pick": row["pick"], "left_is": row["left_is"], "because": row["because"]}
    # Orion's line can say which guess was theirs ("I said blue"): it waits for her tap too.
    return out | {"took": None, "took_at": None}


async def between_us(pool: Any, *, offset: int = 0, limit: int = PAGE_LIMIT) -> Dict[str, Any]:
    """One page, newest first. ``more``: there are older ones. Switched off: no guesses and no tally."""
    rows = await pool.fetch(PAGE_SQL, list(CARD_KINDS), limit + 1, offset)
    on = enabled()
    out = {"cards": [_page_row(r, on) for r in rows[:limit]], "more": len(rows) > limit, "counts": None, "models": [], "look_at": LOOK_AT_PAIRS,
           "marks": taken_back.enabled(), "marks_asked": []}
    try:
        out["marks_asked"] = await taken_back.asked_lately(pool)
    except Exception as exc:  # noqa: BLE001 -- a count that cannot be read must not hide her page
        logger.warning("taken_back_count_not_read err=%s", type(exc).__name__)
        out["marks_asked"] = None
    if on:
        counts = {k: int(v or 0) for k, v in dict(await pool.fetchrow(COUNTS_SQL)).items()}
        out["counts"] = {**counts, "pairs": counts["orion"] + counts["stranger"]}
        out["models"] = [{"model": r["model"], "pairs": int(r["pairs"])} for r in await pool.fetch(MODELS_SQL)]
    return out


async def correct(pool: Any, ask_id: str, words: str) -> str:
    """Her correction, kept as typed. "ok", or why not: not_found, not_answered, taken_back."""
    status = await pool.fetchval(OWN_CARD_SQL, ask_id, list(CARD_KINDS))
    if status is None:
        return "not_found"
    if status != "answered":
        return TAKEN_BACK if status == TAKEN_BACK else "not_answered"
    stored = await pool.fetchval(CORRECT_SQL, ask_id, words)
    logger.info("juniper_guess_corrected ask_id=%s chars=%d stored=%s", ask_id, len(words), stored is not None)
    return "ok" if stored is not None else TAKEN_BACK


async def _keep_marks(conn: Any, words: Sequence[str], question: str) -> str:
    """Marks of what she took back, so the privacy filter still knows it, and of the question, so it is not asked again. In a savepoint:
    it can fail, and the words are erased anyway. "kept", "question_only" (no sentence of hers is long enough), "off" or "failed"."""
    if not taken_back.enabled():
        return "off"
    try:
        async with conn.transaction():
            runs = runs_to_mark(words)
            await conn.execute("SET LOCAL lock_timeout = '2s'")
            await conn.execute(KEEP_KEY_SQL)
            await conn.execute(taken_back.KEEP_QUESTION_SQL, taken_back.question_marks(question))
            if not runs:
                return "question_only"
            await conn.execute(KEEP_MARKS_SQL, runs)
            return "kept"
    except Exception as exc:  # noqa: BLE001 -- her words must go whatever happens here
        logger.error("juniper_taken_back_marks_not_kept err=%s", type(exc).__name__)
        return "failed"


async def forget(pool: Any, ask_id: str) -> str:
    """Take the whole exchange back, all of it or none: the card's words, both guesses, Orion's line, her correction and the
    memory. The row stays with its id and dates, and one-way marks of her words and of the question stay with nothing (taken_back.py). "ok" (also the second time), "ok_unmarked" (erased, but the marks could not be kept: the page tells
    her), not_found, or not_answered."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            status = await conn.fetchval(OWN_CARD_SQL + " FOR UPDATE", ask_id, list(CARD_KINDS))
            if status is None:
                return "not_found"
            if status == TAKEN_BACK:
                return "ok"
            if status != "answered":
                return "not_answered"
            await conn.execute(FORGET_ROW_SQL, ask_id)
            words, question = await conn.fetchrow(HER_WORDS_SQL, ask_id)
            await conn.execute(FORGET_ASK_SQL, ask_id, QUESTION_TAKEN_BACK)
            await conn.execute(FORGET_COPIES_SQL, ask_id, QUESTION_TAKEN_BACK, COPY_TAKEN_BACK, list(CARD_KINDS))
            await conn.execute(FORGET_GUESS_SQL, ask_id)
            had_memory = await forget_answer(conn, ask_id)
            marks = await _keep_marks(conn, words, question)
    logger.info("juniper_card_taken_back ask_id=%s had_memory=%s marks=%s", ask_id, had_memory, marks)
    return "ok_unmarked" if marks == "failed" else "ok"


async def add_guesses(pool: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Her answers as a run is shown them, with the guess, the tap, Orion's line and any correction beside each. While she still has
    a pair to tap, the guess and the line that can name it are held back: Hub keeps the prompt and shows it to her."""
    found = {r["ask_id"]: dict(r) for r in await pool.fetch(FOR_RUN_SQL, [r["ask_id"] for r in rows])}
    for r in found.values():
        if r["guess_waits"]:
            r.update(guess=None, because=None, rests_on=None, took=None)
    return [{**found.get(r["ask_id"], {}), **r} for r in rows]


async def take_news(pool: Any, *, run_id: str) -> List[Dict[str, Any]]:
    """Cards a run was already shown, where she has since tapped or corrected. Claimed for this run."""
    ids = [str(r["ask_id"]) for r in await pool.fetch(TAKE_NEWS_SQL, run_id, CLAIM_STALE_HOURS)]
    return [{**dict(r), "news": True} for r in await pool.fetch(NEWS_ROWS_SQL, ids)] if ids else []


async def confirm_news(pool: Any, *, run_id: str) -> None:
    await pool.execute(CONFIRM_NEWS_SQL, run_id)


async def release_news(pool: Any, *, run_id: str) -> None:
    await pool.execute(RELEASE_NEWS_SQL, run_id)


async def shown_to_run(pool: Any, *, run_id: str) -> set[str]:
    return {str(r["ask_id"]) for r in await pool.fetch(SHOWN_TO_RUN_SQL, run_id, list(CARD_KINDS))}


async def keep_what_was_taken(pool: Any, *, run_id: str, ask_id: str, line: str) -> bool:
    """Orion's one line, about an answer this run was shown. The table allows one voice for it: ``orion_thought``."""
    if ask_id not in await shown_to_run(pool, run_id=run_id):
        logger.warning("juniper_guess_took_refused run=%s reason=that_answer_was_not_shown_to_this_run", run_id)
        return False
    stored = await pool.fetchval(TOOK_SQL, ask_id, line, run_id)
    logger.info("juniper_guess_took run=%s ask_id=%s stored=%s", run_id, ask_id, stored is not None)
    return stored is not None
