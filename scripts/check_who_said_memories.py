#!/usr/bin/env python3
"""Does any memory in Juniper's voice rest on words somebody else said? Read only, prints counts and nothing else.

Acceptance check 3 of docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md. It looks only at what was made
after --since (give the time the first pull request went live):

  checked     memories in Juniper's voices whose quoted chat message has a recorded speaker
  wrong       of those, the ones that quote somebody else's message, or none of hers. Must be 0
  wrong part  memories in Juniper's voices that rest on words she brought from somebody else (client_meta.carried). Must be 0
  crossed     memories in Juniper's voices, or thoughts that say she said it, whose claim is made of words she brought and not
              of her own (orion/memory/episode/brought.py, the validator's own rule, asked again over the stored rows). They
              can cite her own line, so "wrong part" cannot see them. Must be 0. A paraphrase mixed into her words is not seen
  brought     her messages that brought other people's words, and how many parts
  long        messages of hers of 3,000 characters or more that brought nothing. A text that long is mostly pasted. It says how
              often the button was passed over, at most, and nothing about who wrote the text. Never a failure
  old reply   messages of the last 2 days that brought words and were answered by an orion-harness-governor from before it
              could tell her line from the thread (HarnessRunV1.heard_message_read). Must be 0: deploy the governor
  not one row chat messages quoted in Juniper's voices whose id matches no chat row, or several. Must be 0: with none
              there is nobody to check, and with several another row can hide whose words they are
  no speaker  chat messages stored without a speaker, whatever their source. Must be 0. A row with no prompt has no words
              to give anybody. Without a speaker a row reads as Juniper's, so this is how a lost one is seen afterwards
  kept        memories stored as "someone said"
  refused     memories the validator refused because they gave somebody else's words to Juniper or Orion
  lost        "someone said" memories thrown away because episode_memory.said_by is missing. Must be 0

Then one line for each conversation in which she brought words: the memories kept, by voice, and the ones refused, by reason. It
is how the rule is judged on a real thread, before anybody relies on it. The refused sentences themselves:
    SELECT reason, evidence->'candidate'->>'statement' FROM episode_memory_event WHERE op = 'rejected_invalid' AND episode_id = '...'

When "no speaker" is not 0, find out which door or service sent the row. Never write juniper / assumed on it to make this
check pass: that would be a guess, stored as if it were known.

While nobody else has spoken, or no memory was kept or refused from their words, there is nothing to judge. That is
never a pass: "no wrong memory" and "the rule never ran" are two different answers.

    python3 scripts/check_who_said_memories.py                    since the first chat message stored with a speaker
    python3 scripts/check_who_said_memories.py --since 2027-01-02T09:00:00-07:00
    python3 scripts/check_who_said_memories.py --session-start    every coding session runs this (.claude/settings.json)

--session-start says something only when the check fails or cannot run, and for 4 days from day 30, when it gives the count
Orion asked for: how often the repair step changed nothing, now that it has no recall, beside December 2026.

Exit code: 0 passed, 1 failed, 2 nothing to judge yet, 3 the database could not be read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _use_a_python_with_the_packages() -> None:
    """The memory rules need pydantic, which the host's own Python does not have."""
    try:
        import pydantic  # noqa: F401
    except ModuleNotFoundError:
        for venv in (ROOT / ".venv", Path("/mnt/scripts/Orion-Sapienform/.venv")):
            python = venv / "bin" / "python"
            if python.exists() and Path(sys.prefix).resolve() != venv.resolve():
                os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise


if __name__ == "__main__":
    _use_a_python_with_the_packages()

from orion.memory.episode.brought import puts_their_words_in_her_mouth  # noqa: E402
from orion.memory.mesh_edge import PASTE_CHARS  # noqa: E402
from orion.memory.episode.validate import JUNIPER_VOICES, SOMEONE_VOICE  # noqa: E402
from orion.schemas.said import SPEAKER_ORION, words_are_junipers_sql  # noqa: E402

PASSED, FAILED, NOTHING_YET, UNREADABLE = 0, 1, 2, 3
_VOICES = ", ".join(f"'{v}'" for v in sorted(JUNIPER_VOICES))
# The reasons orion/memory/episode/validate.py gives only when somebody else's words are in the memory. Not
# someone_said_without_their_quote: the distiller can put that label on Juniper's own words, with nobody else there.
WHO_SPOKE_REASONS = ("quotes_from_two_speakers", "somebody_elses_words_labelled_as_junipers",
                     "somebody_elses_words_labelled_as_orions", "brought_words_labelled_as_junipers",
                     "brought_words_labelled_as_orions", "brought_words_credited_to_another_name")
_REASONS = ", ".join(f"'{r}'" for r in WHO_SPOKE_REASONS)
_SOMEBODY = f"(c.speaker IS DISTINCT FROM '{SPEAKER_ORION}' AND NOT {words_are_junipers_sql('c')})"
# She confirmed it or wrote it herself (orion/memory/episode/confirmation.py), so it is hers whatever it was made of.
_NOT_CONFIRMED = "m.confirmation_state IS DISTINCT FROM 'confirmed'"
COUNTS_SQL = f"""
WITH cited AS (
  SELECT m.memory_id, bool_or({_SOMEBODY}) AS quotes_somebody, bool_or({words_are_junipers_sql('c')}) AS quotes_her
  FROM episode_memory m
  JOIN episode_memory_evidence e ON e.memory_id = m.memory_id AND e.verified AND e.source_kind = 'chat_prompt'
  JOIN chat_history_log c ON c.correlation_id = e.source_id AND c.speaker IS NOT NULL
  WHERE m.voice IN ({_VOICES}) AND {_NOT_CONFIRMED} AND m.created_at >= '{{since}}'::timestamptz
  GROUP BY m.memory_id
), quoted AS (
  SELECT DISTINCT e.source_id FROM episode_memory m
  JOIN episode_memory_evidence e ON e.memory_id = m.memory_id AND e.verified AND e.source_kind = 'chat_prompt'
  WHERE m.voice IN ({_VOICES}) AND m.created_at >= '{{since}}'::timestamptz
), brought AS (
  SELECT jsonb_array_length(c.client_meta->'carried'->'parts') AS parts FROM chat_history_log c
  WHERE c.created_at >= '{{since}}'::timestamptz AT TIME ZONE 'UTC'
    AND jsonb_typeof(c.client_meta->'carried'->'parts') = 'array'
), said AS (SELECT * FROM chat_history_log c WHERE c.created_at >= '{{since}}'::timestamptz AT TIME ZONE 'UTC')
SELECT json_build_object(
  'checked', (SELECT count(*) FROM cited),
  'wrong', (SELECT count(*) FROM cited WHERE quotes_somebody OR NOT quotes_her),
  'wrong_part', (SELECT count(DISTINCT m.memory_id) FROM episode_memory m
                 JOIN episode_memory_evidence e ON e.memory_id = m.memory_id AND e.verified AND e.source_kind = 'chat_carried'
                 WHERE m.voice IN ({_VOICES}) AND {_NOT_CONFIRMED} AND m.created_at >= '{{since}}'::timestamptz),
  'brought', (SELECT count(*) FROM brought), 'parts', (SELECT COALESCE(sum(parts), 0) FROM brought),
  'not_one_row', (SELECT count(*) FROM quoted q
                  WHERE (SELECT count(*) FROM chat_history_log c WHERE c.correlation_id = q.source_id) <> 1),
  'no_speaker', (SELECT count(*) FROM said c WHERE c.speaker IS NULL
                 AND length(trim(coalesce(c.prompt, ''))) > 0),
  'kept', (SELECT count(*) FROM episode_memory WHERE voice = '{SOMEONE_VOICE}' AND created_at >= '{{since}}'::timestamptz),
  'refused', (SELECT count(*) FROM episode_memory_event WHERE op = 'rejected_invalid' AND reason IN ({_REASONS})
              AND created_at >= '{{since}}'::timestamptz),
  'lost', (SELECT count(*) FROM episode_memory_event WHERE op = 'rejected_invalid' AND reason = 'said_by_not_migrated'
           AND created_at >= '{{since}}'::timestamptz),
  'long', (SELECT count(*) FROM said c WHERE {words_are_junipers_sql('c')} AND length(c.prompt) >= {PASTE_CHARS}
           AND jsonb_typeof(c.client_meta->'carried'->'parts') IS DISTINCT FROM 'array'),
  'somebody_else', (SELECT count(*) FROM said c WHERE {_SOMEBODY})) AS counts
"""


OLD_REPLY_SQL = """
SELECT to_json(count(DISTINCT c.correlation_id)) FROM chat_history_log c
JOIN harness_turn_trace t ON c.correlation_id IN (t.correlation_id, t.chat_correlation_id)
WHERE c.created_at >= '{since}'::timestamptz AT TIME ZONE 'UTC' AND c.created_at >= now() AT TIME ZONE 'UTC' - interval '2 days'
  AND jsonb_typeof(c.client_meta->'carried'->'parts') = 'array' AND coalesce(t.run_artifact->>'final_text', '') <> ''
  AND t.run_artifact->>'heard_message_read' IS DISTINCT FROM 'true'
"""
# Every memory that could put a brought claim in her mouth, with all that was said in its episode.
CROSSED_SQL = f"""
WITH ep AS (
  SELECT s.episode_id, json_agg(json_build_object(
           'id', c.correlation_id, 'prompt', c.prompt, 'response', c.response, 'hers', {words_are_junipers_sql('c')},
           'command', t ->> 'is_command' = 'true', 'parts', c.client_meta->'carried'->'parts')) AS turns
  FROM memory_episode_shadow s CROSS JOIN LATERAL jsonb_array_elements(s.turns) t
  JOIN chat_history_log c ON c.correlation_id = t ->> 'correlation_id'
  WHERE s.last_turn_at >= '{{since}}'::timestamptz
  GROUP BY s.episode_id HAVING bool_or(jsonb_typeof(c.client_meta->'carried'->'parts') = 'array'))
SELECT coalesce(json_agg(json_build_object('voice', m.voice, 'statement', m.statement, 'turns', ep.turns, 'quotes', (
         SELECT coalesce(json_agg(json_build_object('kind', e.source_kind, 'id', split_part(e.source_id, '#', 1), 'quote', e.quote, 'verified', e.verified)), '[]')
         FROM episode_memory_evidence e WHERE e.memory_id = m.memory_id))), '[]')
FROM episode_memory m JOIN ep ON ep.episode_id = m.episode_id
WHERE {_NOT_CONFIRMED} AND m.created_at >= '{{since}}'::timestamptz
"""

# Per conversation in which she brought words: what was kept, by voice, and every refusal, by reason.
THREADS_SQL = """
WITH ep AS (
  SELECT s.episode_id, max(s.last_turn_at) AS at, count(*) AS messages, sum(jsonb_array_length(c.client_meta->'carried'->'parts')) AS parts
  FROM memory_episode_shadow s CROSS JOIN LATERAL jsonb_array_elements(s.turns) t
  JOIN chat_history_log c ON c.correlation_id = t ->> 'correlation_id'
  WHERE s.last_turn_at >= '{since}'::timestamptz AND jsonb_typeof(c.client_meta->'carried'->'parts') = 'array'
  GROUP BY s.episode_id)
SELECT coalesce(json_agg(json_build_object('episode', ep.episode_id, 'messages', ep.messages, 'parts', ep.parts,
  'kept', (SELECT json_object_agg(k.voice, k.n) FROM (SELECT voice, count(*) AS n FROM episode_memory
           WHERE episode_id = ep.episode_id GROUP BY voice) k),
  'refused', (SELECT json_object_agg(r.reason, r.n) FROM (SELECT coalesce(reason, 'no reason') AS reason, count(*) AS n
              FROM episode_memory_event WHERE episode_id = ep.episode_id AND op = 'rejected_invalid' GROUP BY 1) r)) ORDER BY ep.at), '[]')
FROM ep
"""


def threads(rows: list[dict[str, Any]]) -> str:
    def counted(counts: Optional[dict[str, int]]) -> str:
        return ", ".join(f"{name} {n}" for name, n in sorted((counts or {}).items())) or "none"
    return "".join(f"\nbrought in {r['episode']} ({r['messages']} messages, {r['parts']} parts): kept {counted(r['kept'])}; "
                   f"refused {counted(r['refused'])}" for r in rows)


def crossed(rows: list[dict[str, Any]]) -> int:
    def is_crossed(m: dict[str, Any]) -> bool:
        replied = {q["id"] for q in m["quotes"] if q["kind"] == "chat_response" and q["verified"]}
        return puts_their_words_in_her_mouth(
            m["statement"], voice=m["voice"],
            her_prompts=[t["prompt"] or "" for t in m["turns"] if t["hers"] and not t["command"]],
            parts=[str(p.get("text") or "") for t in m["turns"] for p in t["parts"] or []],
            reply_quotes=[q["quote"] for q in m["quotes"] if q["kind"] == "chat_response" and q["verified"]],
            replies=[t["response"] or "" for t in m["turns"] if t["id"] in replied],
            speakers=[str(p.get("speaker") or "") for t in m["turns"] for p in t["parts"] or []])
    return sum(map(is_crossed, rows))


# Not before this pull request's own day: a row restored later can carry an old time.
FIRST_DAY = "2026-12-30"
HAS_COLUMN_SQL = ("SELECT to_json(count(*)) FROM information_schema.columns "
                  "WHERE table_name = 'chat_history_log' AND column_name = 'speaker'")
FIRST_SQL = ("SELECT to_json(min(created_at) AT TIME ZONE 'UTC') FROM chat_history_log "
             f"WHERE speaker IS NOT NULL AND created_at >= '{FIRST_DAY}'")
REPAIR_DAY, SAY_IT_FOR_DAYS = 30, 4
REPAIR_BEFORE = "December 2026: 14 of 146 without recall, 27 of 141 with it"
REPAIR_SQL = """
SELECT json_build_object('returned', count(*) FILTER (WHERE length(coalesce(final_text, '')) > 0),
                         'no_change', count(*) FILTER (WHERE trim(final_text) = 'NO_CHANGE'))
FROM cognition_traces WHERE verb = 'orion_response_repair' AND NOT coalesce(recall_used, false)
  AND timestamp >= '{since}'::timestamptz
"""


def judge(counts: dict[str, int]) -> tuple[int, str]:
    numbers = (f"checked {counts['checked']}, wrong {counts['wrong']}, "
               f"quoted ids without exactly one row {counts['not_one_row']}, "
               f"chat messages with no speaker {counts['no_speaker']}, "
               f"messages from somebody else {counts['somebody_else']}, memories kept as someone said {counts['kept']}, "
               f"refused over who spoke {counts['refused']}, lost for the missing column {counts['lost']}, "
               f"messages that brought words {counts['brought']} ({counts['parts']} parts), "
               f"memories in her voice resting on words she brought {counts['wrong_part']}, "
               f"with a claim made of them {counts['crossed']}, long messages that brought nothing {counts['long']}, "
               f"brought words answered by an old orion-harness-governor {counts['old_reply']}")
    if counts["wrong"] or counts["wrong_part"] or counts["crossed"] or counts["old_reply"] or counts["not_one_row"] or counts["no_speaker"] or counts["lost"]:
        return FAILED, f"FAILED: {numbers}"
    if not counts["somebody_else"] and not counts["brought"]:
        return NOTHING_YET, f"nothing to judge yet, nobody else has spoken: {numbers}"
    if not counts["kept"] and not counts["refused"]:
        return NOTHING_YET, f"nothing to judge yet, no memory was kept or refused from their words: {numbers}"
    return PASSED, f"passed: {numbers}"


def check(since: datetime, fetch: Callable[[str], Any]) -> tuple[int, str]:
    """``fetch`` runs one SELECT and gives back its single json value."""
    if since.tzinfo is None:
        raise ValueError("--since needs its offset, such as 2027-01-02T09:00:00-07:00")
    at = since.astimezone(timezone.utc).isoformat()
    counts = fetch(COUNTS_SQL.format(since=at))
    # Only when she brought words at all: until then there is nothing to read.
    if not counts["brought"]:
        return judge({**counts, "crossed": 0, "old_reply": 0})
    return judge({**counts, "crossed": crossed(fetch(CROSSED_SQL.format(since=at))), "old_reply": fetch(OLD_REPLY_SQL.format(since=at))})


def live_since(fetch: Callable[[str], Any]) -> Optional[datetime]:
    """When the first chat message with a speaker was stored. None: not deployed yet, or nobody has written since."""
    first = fetch(FIRST_SQL) if fetch(HAS_COLUMN_SQL) else None
    return datetime.fromisoformat(first) if first else None


def repairs(since: datetime, fetch: Callable[[str], Any]) -> str:
    c = fetch(REPAIR_SQL.format(since=since.astimezone(timezone.utc).isoformat()))
    return (f"repairs that changed nothing: {c['no_change']} of {c['returned']} without recall ({REPAIR_BEFORE}). "
            "The groups were not chosen at random, so a difference is a hint")


def due(fetch: Callable[[str], Any], now: datetime) -> list[str]:
    """What a starting coding session is told. Nothing while all is well."""
    since = live_since(fetch)
    if since is None:
        return []
    code, text = check(since, fetch)
    said = [] if code != FAILED else [
        f"Who said it (scripts/check_who_said_memories.py) {text}. Find the door or service that did it. Never write a speaker on a row by guess."]
    if REPAIR_DAY <= (now - since).days < REPAIR_DAY + SAY_IT_FOR_DAYS:
        said.append(f"Day {REPAIR_DAY} of the repair step without recall, {repairs(since, fetch)}. Tell Orion: they asked for this number.")
    return said


def host_fetch(sql: str, timeout: float = 120.0) -> Any:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    out, code = ReadOnlyPsql(timeout_sec=timeout).run(sql, ["-At"])
    if code != 0:
        raise RuntimeError(f"the database read failed (psql exit {code}): {out.strip()[:300]}")
    return json.loads(out) if out.strip() else None


def session_start() -> int:
    sys.path.insert(0, str(ROOT / "scripts" / "hooks"))
    try:
        from session_start_letter_inputs import DATABASE_CONTAINER, database_on_this_host

        if not database_on_this_host(DATABASE_CONTAINER):
            return 0
        said = due(lambda sql: host_fetch(sql, timeout=5), datetime.now(timezone.utc))
    except Exception:  # noqa: BLE001 -- never blocks a session, never looks like a clean result
        said = ["Who said it could not be checked (scripts/check_who_said_memories.py)."]
    if said:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "\n".join(said)}}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=datetime.fromisoformat, help="ISO time with its offset")
    parser.add_argument("--session-start", action="store_true")
    args = parser.parse_args()
    if args.session_start:
        return session_start()
    try:
        since = args.since or live_since(host_fetch)
        if since is None:
            print("nothing to judge yet, no chat message has been stored with a speaker")
            return NOTHING_YET
        code, text = check(since, host_fetch)
        text += threads(host_fetch(THREADS_SQL.format(since=since.astimezone(timezone.utc).isoformat())))
        text += "\n" + repairs(since, host_fetch)
    except (RuntimeError, ValueError) as exc:
        code, text = UNREADABLE, str(exc)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
