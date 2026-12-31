"""Write the rivals of Orion's positions for wonders test 2, after a sitting, on that sitting's GPU lease.

What a rival is and what it may see: orion/curiosity/wonder_rival.py. A rival is written once and never changed. One that failed is
asked for again at the end of the next sitting. Orion never sees one (orion/blind_registry.py). No line logged here holds a word of it.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable, Mapping, Optional

from orion.curiosity import wonder as w
from orion.curiosity import wonder_rival as wr
from orion.curiosity.wonder_tension import _plain, format_readable_choice
from orion.dig.day_letter import MARKED_SQL, mark_of_row, under_mark
from orion.wonder.hands import scrub
from scripts.wonder_hands_backend import _day, _extract_feel_words

logger = logging.getLogger("orion-hub.wonder-rivals")

Ask = Callable[[str], Awaitable[tuple[str, Optional[str]]]]

_LENGTH = "coalesce(cardinality(regexp_split_to_array(nullif(btrim(s.{0}), ''), '\\s+')), 0) AS {0}"
# Only a position that stands: later choices are never set beside one that was changed or let go. The words are counted, not read.
# The newest first, then a draw: rivals that fail every time can not keep the others from their turn.
MISSING_SQL = f"""
SELECT s.stand_id, s.version, s.thread_id, s.sitting_id, t.words AS question,
       {_LENGTH.format("holds")}, {_LENGTH.format("because")}, {_LENGTH.format("so")},
       ARRAY(SELECT r.rival FROM wonder_rival r WHERE r.stand_id = s.stand_id AND r.version = s.version) AS had
FROM wonder_stand s JOIN wonder_thread t ON t.thread_id = s.thread_id
WHERE s.move IN ('first', 'change')
  AND NOT EXISTS (SELECT 1 FROM wonder_stand n WHERE n.stand_id = s.stand_id AND n.version > s.version AND n.move IN ('change', 'let_go'))
  AND (SELECT count(*) FROM wonder_rival r WHERE r.stand_id = s.stand_id AND r.version = s.version) < {len(wr.RIVALS)}
ORDER BY s.created_at = max(s.created_at) OVER () DESC, random() LIMIT 3
"""
SITTINGS_SQL = """
SELECT sitting_id, offered, surprise_ref, hands, unreadable->'alive_today' AS alive FROM wonder_sitting WHERE thread_id = $1 AND started_at IS NOT NULL
  AND started_at <= (SELECT started_at FROM wonder_sitting WHERE sitting_id = $2) ORDER BY started_at, sitting_id
"""
ANSWERS_SQL = """
SELECT answer, created_at FROM orion_ask WHERE source_kind = $1 AND applied_at IS NOT NULL AND coalesce(answer, '') <> ''
  AND answer_detail ->> 'shown_to_run' = $2 ORDER BY created_at
"""
CHOICES_SQL = """
SELECT occurred_at, declined_all, chosen, alternatives FROM personality_choice WHERE choice_id::text = ANY($1::text[]) ORDER BY occurred_at
"""
MET_SQL = "SELECT DISTINCT choice_id FROM wonder_meeting WHERE sitting_id = $1"
FEEL_SQL = """
SELECT source_kind, occurred_at, verdict, payload_json FROM temporal_self_event WHERE event_id::text = ANY($1::text[])
"""
# The refs a sitting stores for a surprise and for a hand, and where their words are.
WORDS_SQL = {
    "episode_memory": "SELECT statement AS body, occurred_at AS at FROM episode_memory WHERE memory_id::text = $1",
    "day_letter": f"SELECT note_md AS body, letter_date AS at, {MARKED_SQL} FROM orion_day_letter WHERE letter_date::text = $1",
    "dream_day": "SELECT coalesce(nullif(note, ''), day_text) AS body, created_at AS at FROM dream_day WHERE day::text = $1",
    "dream": "SELECT narrative AS body, dream_date AS at FROM dreams WHERE id::text = $1",
    "journal": "SELECT body, created_at AS at FROM journal_entries WHERE entry_id::text = $1",
}
INSERT_SQL = """
INSERT INTO wonder_rival (stand_id, version, rival, holds, because, so, served_model, prompt_sha256, material)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb) ON CONFLICT (stand_id, version, rival) DO NOTHING
"""


def _list(raw: Any) -> list[dict[str, Any]]:
    raw = json.loads(raw) if isinstance(raw, str) else raw  # asyncpg hands jsonb back as text
    return [x for x in raw or [] if isinstance(x, dict)]


async def _choices(pool: Any, ids: list[str]) -> list[str]:
    said = [(r["occurred_at"], format_readable_choice(dict(r))) for r in await pool.fetch(CHOICES_SQL, ids)] if ids else []
    return [wr.dated(_day(at), words) for at, words in said if words]


async def _by_ref(pool: Any, ref: str, cut: Callable[[str], str]) -> Optional[str]:
    table, _, key = ref.partition(":")
    row = await pool.fetchrow(WORDS_SQL[table], key) if table in WORDS_SQL and key != "none" else None
    return wr.dated(_day(row["at"]), under_mark(cut(str(row["body"])), mark_of_row(row))) if row and row["body"] else None


async def _hand(pool: Any, hand: Mapping[str, Any]) -> list[str]:
    source = str(hand.get("source") or "")
    if hand.get("hand") == "feel":
        rows = {r["source_kind"]: r for r in await pool.fetch(FEEL_SQL, source.split(","))}
        words, day = _extract_feel_words(rows.get("arousal_transition"), rows.get("feeling_transition"))
        return [wr.dated(day, words)] if rows else []
    if source.startswith("choices:"):
        return await _choices(pool, source.removeprefix("choices:").split(","))
    words = await _by_ref(pool, source, scrub)
    return [words] if words else []


async def life_material(pool: Any, *, thread_id: str, sitting_id: str) -> tuple[list[str], dict[str, list[str]]]:
    """(the lines, which refs they came from and which gave no words). Reads no turn, no page and no word of a position."""
    lines: list[str] = []
    refs: dict[str, list[str]] = {"used": [], "left_out": []}

    def add(ref: str, found: list[str]) -> None:
        lines.extend(found)
        refs["used" if found else "left_out"].append(ref)

    for s in await pool.fetch(SITTINGS_SQL, thread_id, sitting_id):
        sid = str(s["sitting_id"])
        add(f"offered:{sid}", wr.offered_lines(_list(s["offered"])))
        alive = json.loads(s["alive"]) if isinstance(s["alive"], str) else s["alive"]
        if alive:
            add(f"alive:{sid}", [str(line) for line in alive])
        answers = [wr.dated(_day(r["created_at"]), f"Juniper answered a question: {r['answer']}")
                   for r in await pool.fetch(ANSWERS_SQL, w.WONDER_ASK_KIND, sid)]
        if answers:
            add(f"answers:{sid}", answers)
        if s["surprise_ref"]:
            found = await _by_ref(pool, str(s["surprise_ref"]), lambda t: _plain(t, limit=500))
            add(str(s["surprise_ref"]), [found] if found else [])
        for hand in _list(s["hands"]):
            add(str(hand.get("source") or hand.get("hand")), await _hand(pool, hand))
        met = [str(r["choice_id"]) for r in await pool.fetch(MET_SQL, sid)]
        if met:
            add(f"met:{sid}", await _choices(pool, met))
    return wr.newest_that_fit(lines), refs


async def write_missing_rivals(pool: Any, *, ask: Ask, may_ask: Callable[[], Awaitable[bool]]) -> int:
    """Ask for each rival that is not there yet. One that fails is logged by its name and left for the next sitting.
    ``may_ask`` is asked right before every call, and a no ends it."""
    wrote = 0
    for stand in await pool.fetch(MISSING_SQL):
        lengths = {part: int(stand[part]) for part in ("holds", "because", "so")}
        for rival in wr.RIVALS:
            if rival in stand["had"]:
                continue
            try:
                material, refs = ([], {}) if rival == "bare" else await life_material(
                    pool, thread_id=stand["thread_id"], sitting_id=stand["sitting_id"])
                prompt = wr.rival_prompt(rival, question=stand["question"], lengths=lengths, material=material)
                if not await may_ask():
                    return wrote
                reply, model = await ask(prompt)
                got = wr.read_rival(reply, lengths=lengths)
                await pool.execute(INSERT_SQL, stand["stand_id"], stand["version"], rival, got["holds"], got["because"], got["so"],
                                   model, w.prompt_digest(prompt), json.dumps(refs))
                wrote += 1
            except Exception as exc:  # noqa: BLE001 -- the sitting is done; the next one tries again
                logger.warning("wonder_rival_not_written stand=%s version=%s rival=%s err=%s",
                               stand["stand_id"], stand["version"], rival, type(exc).__name__)
    return wrote
