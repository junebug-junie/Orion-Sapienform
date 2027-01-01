"""The dice canary: three real moments, one is Orion's to pick
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, part 2).

Code deals; no model chooses the cards. A hand is one reverie seed of kind ``dice``: three moments, each of a
different kind, each with a nudge from config/reverie/dice.v1.yaml. Orion picks one and leaves a question, or none.

* One turn a day (``dice_due``): no hand while one was dealt or sent in the last 24 h, or while one still waits
  for the focus slot. A hand that leaves no question is that day's turn; the other kinds take turns for the rest.
* It ends by itself: no hand is dealt from CANARY_DAYS after the first one. ORION_REVERIE_DICE_ENABLED=false
  stops it sooner. Nothing else changes with it.
* A moment dealt in the last MOMENT_REST_DAYS is not dealt again.
* Street, news and dreams are left out: nothing good came of them in the practice rolls (2026-12-24).

The moments are private. They live in ``reverie_question.seed_material`` and nowhere else.
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE
from orion.schemas.reverie import ReverieSeedV1
from orion.schemas.said import words_are_junipers_sql

CANARY_DAYS = 14
MOMENT_REST_DAYS = 30
TURN = timedelta(hours=24)
HAND_SIZE = 3
MOMENT_CHARS = 700
MIN_MOMENT_CHARS = 25
# Three hands in four come from the last week when it has a moment of that kind.
RECENT = timedelta(days=7)
RECENT_SHARE = 0.75
# A moment that is mostly counts pulls the question to counts (first practice deck, 2026-12-24).
MAX_NUMBERS = 2
NUDGES_PATH = Path("config/reverie/dice.v1.yaml")

# kind -> what Orion is told the moment is.
KIND_WORDS = {
    "person": "something about a person you know",
    "chat": "something Juniper typed to you",
    "picture": "a picture you made up yourself; nothing in it is a real place or person",
    "game": "something you said while watching a game",
    "letter": "from one of your own daily letters",
}

# Machine talk is left out by the same rough words the practice deck used. It only trims the deck; it judges nothing.
MOMENT_SQL: dict[str, str] = {
    "person": (
        "SELECT 'episode_memory:' || m.memory_id AS ref, m.statement AS words, m.occurred_at AS at "
        "FROM episode_memory m WHERE m.status = 'active' AND EXISTS (SELECT 1 FROM episode_memory_referent r "
        "WHERE r.memory_id = m.memory_id AND r.referent_key LIKE 'person:%' "
        "AND r.referent_key NOT IN ('person:orion', 'person:claude')) "
        "AND m.statement !~* 'gpu|prompt|PR #|commit|deploy|token|database'"
    ),
    "chat": (
        "SELECT 'chat_turn:' || correlation_id AS ref, left(prompt, 700) AS words, created_at AS at "
        "FROM chat_history_log WHERE coalesce(turn_origin, '') = '' AND length(prompt) BETWEEN 25 AND 1500 "
        "AND prompt !~ '^/' AND prompt !~* 'gpu|commit|deploy|PR #|traceback' "
        # Her own rows only: no guest's, no other room's, and nothing said at the car that is not known to be hers.
        f"AND created_at > now() - interval '90 days' AND {JUNIPER_TURN_PREDICATE} AND {words_are_junipers_sql()}"
    ),
    "picture": (
        "SELECT 'reverie_visual_chain:' || chain_id AS ref, left(prior_description, 700) AS words, created_at AS at "
        "FROM reverie_visual_chain WHERE length(prior_description) > 60"
    ),
    "game": (
        "SELECT 'retro_line:' || line_id AS ref, left(text, 700) AS words, created_at AS at "
        "FROM retro_line WHERE text IS NOT NULL"
    ),
    "letter": (
        # One paragraph, not the letter's start: most open with a tally of the day.
        "SELECT 'journal_entries:' || j.entry_id AS ref, left(p.words, 1500) AS words, j.created_at AS at "
        "FROM journal_entries j CROSS JOIN LATERAL regexp_split_to_table(j.body, '\\n\\s*\\n') AS p(words) "
        "WHERE j.mode = 'daily' AND j.source_kind = 'orion_day' AND length(p.words) > 120 AND p.words !~ '^\\s*[#|>-]' "
        "AND p.words !~* 'gpu|prompt|PR #|#[0-9]|commit|deploy|token|database'"
    ),
}

_CITATION = re.compile(r"\s*\[\w+:[^\]]*\]|\bact:act_\w+")  # [act:...], [experience:...], [arc:...], [day:...]
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def _aware(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def dice_due(state: Mapping[str, Any], *, enabled: bool, now: datetime) -> bool:
    """Is it the dice's turn? ``state`` is store.load_dice_state(); an empty one (unread) is never due."""
    if not enabled or "first_at" not in state:
        return False
    first = _aware(state.get("first_at"))
    if first is not None and now - first >= timedelta(days=CANARY_DAYS):
        return False
    if int(state.get("waiting") or 0) > 0:
        return False
    return all(at is None or now - at >= TURN for at in (_aware(state.get("last_at")), _aware(state.get("last_sent_at"))))


def load_nudges(path: Path = NUDGES_PATH) -> list[str]:
    """The nudges, or none when the file is missing or unreadable (then no hand is dealt)."""
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return [str(n).strip() for n in data.get("nudges") or [] if str(n).strip()]
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return []


def usable_moments(rows: Sequence[Mapping[str, Any]], *, used: Collection[str], now: datetime) -> list[dict[str, Any]]:
    """Moments fit for a card: dated, not dealt lately, words enough, not mostly numbers, no words twice."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        at, ref = _aware(r.get("at")), str(r.get("ref") or "")
        words = " ".join(_CITATION.sub("", str(r.get("words") or "")).split())[:MOMENT_CHARS]
        if at is None or at > now or not ref or ref in used or words in seen:
            continue
        if len(words) < MIN_MOMENT_CHARS or len(_NUMBER.findall(words)) > MAX_NUMBERS:
            continue
        seen.add(words)
        out.append({"ref": ref, "words": words, "at": at})
    return out


def deal_hand(rows_by_kind: Mapping[str, Sequence[Mapping[str, Any]]], *, used: Collection[str], nudges: Sequence[str],
              now: datetime, rng: Any = None) -> ReverieSeedV1 | None:
    """Three cards of three kinds as one seed, or None when three kinds have no moment left."""
    rng = rng or secrets.SystemRandom()
    decks = {k: usable_moments(rows_by_kind.get(k) or (), used=used, now=now) for k in KIND_WORDS}
    kinds = [k for k, v in decks.items() if v]
    if len(kinds) < HAND_SIZE or len(nudges) < HAND_SIZE:
        return None
    cards, refs = [], []
    for i, (kind, nudge) in enumerate(zip(rng.sample(kinds, HAND_SIZE), rng.sample(list(nudges), HAND_SIZE)), 1):
        recent = [m for m in decks[kind] if now - m["at"] < RECENT]
        older = [m for m in decks[kind] if now - m["at"] >= RECENT]
        card = rng.choice(recent if recent and (not older or rng.random() < RECENT_SHARE) else older)
        days = (now - card["at"]).days
        when = "today" if days == 0 else "yesterday" if days == 1 else f"{days} days ago"
        cards.append(f"CARD {i} ({KIND_WORDS[kind]}; {when}) [{card['ref']}]\n"
                     f"The moment: {card['words']}\nThe nudge: {nudge}")
        refs.append(card["ref"])
    return ReverieSeedV1(kind="dice", material="\n\n".join(cards), refs=refs, thread_key="dice:" + "|".join(refs)[:290])


__all__ = ["CANARY_DAYS", "HAND_SIZE", "KIND_WORDS", "MOMENT_REST_DAYS", "MOMENT_SQL", "NUDGES_PATH", "deal_hand",
           "dice_due", "load_nudges", "usable_moments"]
