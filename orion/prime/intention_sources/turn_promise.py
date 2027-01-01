"""The promise adapter: a concern a chat turn opened because Orion promised something (``turn:<correlation_id>``).

Answers, from the concern's ``event_ref``, what the carry turn needs (orion/prime/intention.py):

* **horizon**: the promise's time + 72 h (the intention ledger's horizon, design 2026-11-11 D2; Juniper accepted
  72 h for intentions on 2026-11-13). The promise's time is the ``harness_turn_trace`` row's ``created_at``.
* **prompt**: the exact quotes from ``harness_turn_trace.run_artifact.reflection.promises_made`` (offers left
  out, as the hand-back counts them), plus the one originating exchange from ``chat_history_log`` (Juniper's
  prompt and Orion's reply). Nothing from any other thread.
* **route**: a promise made in a chat with Juniper goes back into that chat thread (``chat_history_log.session_id``).
  One made in a curiosity run, a consult, a daily letter or a game sitting (``LETTER_WHO``) has no thread to answer in:
  its reply waits for the next daily letter (``next_letter``, 2026-12-23). Before that route existed Prime refused them
  (#3772). Such a turn often has no ``chat_history_log`` row, so its reply is read from ``harness_turn_trace``.
* **which kind of turn** (``turn_who``): the hand-back's own rule (``classify_who``), on the turn's ``ingress`` hop as
  ``cockpit_turn_sighting`` stored it. A line spoken in a game runs in Juniper's chat session, so the session alone
  would send its reply into her chat.
* **take-on refusal** (``take_on_refusal``, before any act opens): a promise from a carry turn, or from a kind of turn
  this image does not know.

A durable chat turn has its own id for every attempt (issue #5655). The concern may name the attempt or the message;
either way only the attempt whose text is the saved reply, or the one she was shown, is read. When the save was lost the
exchange comes from what Hub kept (``chat_turn_path``). A promise in a reply Juniper never got finds no row.

Loop guard (design "Dangerous failure"): a promise made in a carry turn (session ``orion_intention``), or in one of
Orion's other own sessions (``orion_*``) that hands nothing back, is refused here, on top of the hand-back opening no
concern for it.

``fetch`` is the only I/O (one read-only query, asyncpg-style ``conn.fetchrow``); ``adapt`` is pure.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Optional, Union

from orion.schemas.carried import noted_reply
from orion.prime.handback import CONSULT_SESSION_PREFIX, WHO_WORDS, classify_who, concern_turn_who
from orion.prime.letter_reply import CHECK_DONE, DIG, REPLY_FOR_LETTER, cut as _cut
from orion.prime.letter_reply import ROUTE as LETTER_ROUTE
from orion.prime.state import PrimeConcernV1
from orion.regulation.chat_asker import JUNIPER, ORION, chat_asker
from orion.schemas.intention import INTENTION_SESSION_ID, IntentionSourceV1, aware
from orion.schemas.promise_horizon import PROMISE_HORIZON_SEC

PREFIX = "turn:"
SOURCE = "turn_promise"
HORIZON_SEC = PROMISE_HORIZON_SEC  # the same clock as the promise act (#3595)
SYSTEM_SESSION_PREFIX = "orion_"
PROMPT_CAP = 3000
REPLY_CAP = 6000
MAX_QUOTES = 5

FETCH_SQL = """
SELECT t.correlation_id AS turn_id, t.created_at AS promised_at,
       t.run_artifact -> 'reflection' -> 'promises_made' AS promises_made,
       coalesce(c.session_id, p.session_id) AS session_id, coalesce(c.prompt, p.message) AS prompt,
       coalesce(p.shown_text, c.response) AS response, c.speaker, c.speaker_basis, c.door, c.client_meta -> 'carried' AS carried, t.workflow, t.run_artifact ->> 'final_text' AS final_text,
       s.raw ->> 'session_id' AS ingress_session_id, s.raw ->> 'source' AS ingress_source,
       s.raw ->> 'chat_history_source' AS ingress_chat_source, s.raw -> 'surface_context' AS surface_context
FROM harness_turn_trace t
LEFT JOIN cockpit_turn_sighting s ON s.correlation_id = t.correlation_id AND s.seq = 0 AND s.stage = 'ingress'
LEFT JOIN chat_history_log c ON c.correlation_id = coalesce(t.chat_correlation_id, t.correlation_id)
LEFT JOIN chat_turn_path p ON p.chat_correlation_id = t.chat_correlation_id AND p.shown_turn_id = t.correlation_id
WHERE (t.correlation_id = $1 OR t.chat_correlation_id = $1)
  AND (t.chat_correlation_id IS NULL OR c.reply_turn_id = t.correlation_id OR p.shown_turn_id IS NOT NULL)
ORDER BY (p.shown_turn_id IS NOT NULL) DESC, c.created_at NULLS LAST
LIMIT 1
"""


def correlation_id(event_ref: str) -> str:
    return event_ref[len(PREFIX):]


# The one kind of turn whose promise has a chat thread to carry the reply back to (orion/prime/handback.py TurnWho).
THREAD_WHO = "chat_juniper"
# The kinds whose reply waits for the next daily letter. Not ``intention``: the loop guard.
LETTER_WHO = frozenset({"curiosity", "consult", "letter", "play"})
CARRY_WHO = "intention"
CARRY_WORKFLOW_PREFIX = "intention_carry"
LOOP_GUARD = ("that promise was made in my own carry turn (one already doing something I took on): a carry turn's promise "
              "opens nothing (loop guard)")


def take_on_refusal(concern: PrimeConcernV1) -> Optional[str]:
    """Why Prime cannot take this promise on, or None. Pure: the concern's ``turn_who`` names the kind of turn that
    made the promise (#3785); a concern saved before that field is read from its text. Neither readable (older
    wording) passes; Hub's ``adapt`` still decides."""
    who = concern_turn_who(concern)
    if who is None or who == THREAD_WHO or who in LETTER_WHO:
        return None
    if who == CARRY_WHO:
        return LOOP_GUARD
    return (f"that promise was made in a {WHO_WORDS.get(who, who)}, a kind of turn I do not know how to carry a promise "
            "from. To act on it, send a curiosity_focus question for this concern; or drop it with your why")


def turn_who(row: dict[str, Any]) -> Optional[str]:
    """The kind of turn a fetched row is, read as the hand-back read it live. None: no kind that hands back."""
    if str(row.get("workflow") or "").startswith(CARRY_WORKFLOW_PREFIX):
        return CARRY_WHO
    surface = row.get("surface_context")
    if isinstance(surface, str):
        try:
            surface = json.loads(surface)
        except ValueError:
            surface = None
    # A turn whose ingress hop was not stored still names itself in ``workflow`` (the same words as the hop's source).
    raw = {"source": row.get("ingress_source") or row.get("workflow"), "surface_context": surface,
           "chat_history_source": row.get("ingress_chat_source")}
    return classify_who(row.get("ingress_session_id") or row.get("session_id"), raw)


def horizon_from(opened_at: datetime) -> datetime:
    """Prime's estimate before Hub answers: the concern opens seconds after the promise."""
    return opened_at + timedelta(seconds=HORIZON_SEC)


async def fetch(conn: Any, event_ref: str) -> Optional[dict[str, Any]]:
    row = await conn.fetchrow(FETCH_SQL, correlation_id(event_ref))
    return dict(row) if row is not None else None


def _promises(raw: Any) -> list[tuple[int, str]]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, list):
        return []
    return [(i, str(p["quote"]).strip()) for i, p in enumerate(raw)
            if isinstance(p, dict) and str(p.get("quote") or "").strip() and p.get("offer") is not True]


def _quote_ref(row: dict[str, Any], corr: str, index: int) -> str:
    return f"harness_turn_trace:{row.get('turn_id') or corr}#promises_made[{index}]"


def _in_a_chat_with_juniper(row: dict[str, Any]) -> bool:
    """A curiosity run's message to her, or a line spoken in a game, is stored in her chat. The reply still waits for the
    letter: the turn is not a chat with her (``classify_who``), and the hand-back called it by its own kind."""
    session = str(row.get("session_id") or "")
    return bool(session) and not session.startswith((SYSTEM_SESSION_PREFIX, CONSULT_SESSION_PREFIX))


def _for_the_letter(row: dict[str, Any], corr: str, who: str, promised_at: datetime,
                    why: str) -> Union[IntentionSourceV1, str]:
    """A promise made outside a chat with Juniper: do it, and leave the reply for the next daily letter."""
    quotes = _promises(row.get("promises_made"))[:MAX_QUOTES]
    if not quotes:
        return f"the turn trace for {corr} records no promise (offers are not promises)"
    said = "\n".join(f'- "{q}"' for _, q in quotes)
    turn = row.get("turn_id") or corr
    prompt = (
        "I am carrying out something I said I would do. Nobody asked me to now: I chose to take it on.\n\n"
        f"What I said, word for word, in a {WHO_WORDS[who]} at {promised_at.strftime('%Y-%m-%d %H:%M UTC')} "
        f"(turn {turn}):\n{said}\n\n"
        f"Why I took it on now: {_cut(why, 600)}\n\n"
        "What I wrote in that turn:\n"
        f"{_cut(row.get('final_text') or row.get('response'), REPLY_CAP) or '(no text)'}\n\n"
        + ("Those words went into a chat Juniper reads. " if _in_a_chat_with_juniper(row) else "") +
        f"First I check whether that turn, or a later one, already did it: `{DIG} sky corr:{turn}` shows what was recorded of that turn, and there is "
        f"{CHECK_DONE}. "
        "If it is already done, I say so and what shows it, and I do not do it "
        "twice. If it is not, I do what I said I would do, now, as well as I honestly can. Times in what I said are "
        "relative to when I said it. " + REPLY_FOR_LETTER
    )
    return IntentionSourceV1(
        source=SOURCE, horizon_at=promised_at + timedelta(seconds=HORIZON_SEC), prompt=prompt, route=LETTER_ROUTE,
        quote_ref=_quote_ref(row, corr, quotes[0][0]), retrieval_query=_cut(quotes[0][1], 1000),
        promised_at=promised_at)


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    """The carry turn's source, or why there is none (a plain sentence Prime is shown). ``now`` is not used: this
    deadline runs from the promise."""
    corr = correlation_id(event_ref)
    if row is None:
        return f"no turn trace for {corr}: the promise cannot be read"
    promised_at = aware(row.get("promised_at"))
    if promised_at is None:
        return f"the turn trace for {corr} has no time"
    who = turn_who(row)
    session = str(row.get("session_id") or "")
    if who == CARRY_WHO or session == INTENTION_SESSION_ID:
        return LOOP_GUARD
    if who in LETTER_WHO:
        return _for_the_letter(row, corr, who, promised_at, why)
    if not session:
        return f"no chat history row for turn {corr}: there is no thread to answer in"
    if session.startswith(SYSTEM_SESSION_PREFIX):
        return f"the promise was made in my own session {session}, which hands no promise back"
    quotes = _promises(row.get("promises_made"))[:MAX_QUOTES]
    if not quotes:
        return f"the turn trace for {corr} records no promise (offers are not promises)"
    said = "\n".join(f'- "{q}"' for _, q in quotes)
    asker = chat_asker(row)
    hers = asker == JUNIPER
    asked = "(I spoke first.)" if asker == ORION else f"{asker}: {_cut(row.get('prompt'), PROMPT_CAP) or '(no text)'}"
    prompt = (
        f"I am carrying out something I {'told Juniper' if hers else 'said'} I would do. Nobody asked me to now: I chose to take it on.\n\n"
        f"What I said, word for word, in {'our' if hers else 'that'} chat at {promised_at.strftime('%Y-%m-%d %H:%M UTC')}:\n{said}\n\n"
        f"Why I took it on now: {_cut(why, 600)}\n\n"
        "The exchange it came from (the only part of that chat I need):\n"
        f"{asked}\n"
        f"Me: {_cut(noted_reply(row), REPLY_CAP) or '(no text)'}\n\n"
        "Do what I said I would do, now, as well as I honestly can. Times in what I said are relative to when I "
        "said it. Then write the reply I will leave in that chat for Juniper: what I did and what I found, "
        "plainly, as myself. If I could not do it, I say so and why. I make no new promise in this reply."
    )
    return IntentionSourceV1(
        source=SOURCE, horizon_at=promised_at + timedelta(seconds=HORIZON_SEC), prompt=prompt, route="chat_thread",
        route_target=session[:200], quote_ref=_quote_ref(row, corr, quotes[0][0]),
        retrieval_query=_cut(quotes[0][1], 1000), promised_at=promised_at)


__all__ = ["FETCH_SQL", "HORIZON_SEC", "LETTER_WHO", "LOOP_GUARD", "PREFIX", "SOURCE", "THREAD_WHO", "adapt", "correlation_id",
           "fetch", "horizon_from", "take_on_refusal", "turn_who"]
