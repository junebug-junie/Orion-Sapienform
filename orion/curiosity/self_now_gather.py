"""Reads the records of the "Who am I now?" sitting and writes them as one text, in the order they were lived.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, "Rev 11", step 1. Read-only. The caller injects
``fetch(sql, *args)`` (asyncpg's ``conn.fetch`` shape).

  * Each source is read on its own. A failed read goes into ``unreadable[source]``, the text says so, the others stand.
  * ``personality_choice.situation`` is never selected (it holds an experiment field), and neither is any market column.
  * ``dream_day.day_text`` is not read: it is a count of the day.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.curiosity.mind_change import TOLD_CHANGES_SQL, change_text
from orion.schemas.carried import noted_reply
from orion.curiosity.self_counts import _when
from orion.curiosity.self_now import CHAT_CHARS_PER_DAY, LINE_CHARS, STORY_MAX_CHARS, SelfNowStory, StoryWriter, clean
from orion.curiosity.wonder_mine import MEETINGS_SQL, STANDS_SQL, Mine, mine_from_rows, positions_open
from orion.dig.day_letter import MARKED_SQL, mark_of_row, under_mark
from orion.fcc import feeling_hook
from orion.look_back.story import CHAT_SQL, Chat, taken_back_refs
from orion.orion_day.budget import _water_fill_cap
from orion.orion_day.juniper_chat import JUNIPER_CHAT_SOURCES, JUNIPER_CHAT_SQL
from orion.regulation.chat_asker import JUNIPER, ORION, chat_asker
from orion.prime.found import NO_LINE, split_found
from orion.prime.state import CONCERN_OUTCOME_DROPPED_PREFIX, INTENTION_OUTCOME_LET_GO_PREFIX
from orion.self_state.withdrawn import NOT_WITHDRAWN
from orion.schemas.said import SPEAKER_ORION, words_are_junipers_sql
from orion.text_fit import fit_to_budget

logger = logging.getLogger("orion.curiosity.self_now_gather")

Fetch = Callable[..., Awaitable[Sequence[Mapping[str, Any]]]]

LOCAL_ZONE = ZoneInfo("America/Denver")

#: A letter written before this is a hole: PR #5883 stopped broken letters (cut off at the output cap) from being stored.
#: Three broken ones stay stored and two of them would pass its checks, so the rule is a time, not a test of the text.
#: Evidence, read 2026-12-24: PR #5883 merged 18:05:20Z (b0a4e2cec0); `docker inspect orion-athena-durable-runs` says
#: StartedAt 2026-12-24T18:14:01.361745328Z, 0 restarts, on image c367f385aee4 built 18:13:58Z, and
#: /app/app/orion_day_graph.py in that container holds the PR's MIN_NOTE_CHARS check.
LETTER_FIX_LIVE_AT = datetime(2026, 12, 24, 18, 14, 1, 361745, tzinfo=timezone.utc)

#: Prime's label for a promise whose words it keeps out of the shared market. The words are in ``detail``.
HELD_BACK_SUFFIX = "the words stay in my own thinking"

# The current answer: the newest self.now row (change_note IS NOT NULL) Orion has not taken back.
REAFFIRM_SELF_DEFINITION_SQL = f"""
UPDATE self_concept_history
SET reaffirmed_at = CASE
        WHEN reaffirmed_run_id IS DISTINCT FROM $2 THEN GREATEST(COALESCE(reaffirmed_at, $1), $1)
        ELSE COALESCE(reaffirmed_at, $1)
    END,
    reaffirmed_count = CASE
        WHEN reaffirmed_run_id IS DISTINCT FROM $2 THEN COALESCE(reaffirmed_count, 0) + 1
        ELSE COALESCE(reaffirmed_count, 1)
    END,
    reaffirmed_run_id = $2,
    reaffirmed_run_ids = CASE
        WHEN $2 = ANY(COALESCE(reaffirmed_run_ids, ARRAY[]::text[]))
            THEN COALESCE(reaffirmed_run_ids, ARRAY[]::text[])
        ELSE array_append(COALESCE(reaffirmed_run_ids, ARRAY[]::text[]), $2)
    END
WHERE entry_id = $3
  AND concept_id = 'self:definition'
  AND change_note IS NOT NULL AND {NOT_WITHDRAWN}
  AND entry_id = (
      SELECT entry_id FROM self_concept_history
      WHERE concept_id = 'self:definition' AND change_note IS NOT NULL AND {NOT_WITHDRAWN}
      ORDER BY created_at DESC LIMIT 1
  )
RETURNING entry_id, version, reaffirmed_at, reaffirmed_count
"""

# Entry ids and reaffirmed_run_ids of mirrored/reaffirmed self.now rows so Hub's anatomy.as_one
# graph reader can exclude a self.now :SelfDefinition node even if Orion omitted s.question_id /
# s.still_stands / s.change_note (and even after a Redis flush). A withdrawn answer is still a self.now one.
# withdrawn-rule-exempt: excludes these runs from another question, never shows their words
SELF_NOW_ENTRY_IDS_SQL = """
SELECT entry_id, reaffirmed_run_id, reaffirmed_run_ids FROM self_concept_history
WHERE concept_id = 'self:definition' AND change_note IS NOT NULL
ORDER BY created_at DESC LIMIT 500
"""

FIRST_LETTER_SQL = """
SELECT letter_date, window_start FROM orion_day_letter
WHERE created_at >= $1 AND length(btrim(coalesce(note_md, ''))) > 0
ORDER BY letter_date LIMIT 1
"""
# A letter is written the night after its day. Before noon a missing one is most likely still to come.
LETTER_EXISTS_SQL = "SELECT EXISTS (SELECT 1 FROM orion_day_letter WHERE letter_date = $1)"
LETTER_LATE_HOUR = 12
LETTERS_SQL = f"""
SELECT letter_date, created_at, note_md, {MARKED_SQL} FROM orion_day_letter
WHERE letter_date >= $1 AND letter_date <= $2 ORDER BY letter_date
"""
NEWEST_PAGE_SQL = """
SELECT entry_id, created_at, content FROM self_concept_history
WHERE concept_id = $1 AND created_at < $2 ORDER BY created_at DESC LIMIT 1
"""
WANTS_SQL = """
SELECT e.event_id, e.action, e.words, e.because, e.at, p.title AS project, p.status AS project_status, p.close_note
FROM orion_want_event e
LEFT JOIN orion_project_idea i ON i.from_want_id = e.want_id AND e.action = 'spoke'
LEFT JOIN orion_project p ON p.project_id = i.started_project_id
WHERE e.at >= $1 AND e.at < $2 ORDER BY e.at, e.event_id
"""
PROJECTS_SQL = """
SELECT project_id, title, why, opened_at AS at, closed_at, close_note, opened_at < $1 AS from_before FROM orion_project
WHERE (opened_at >= $1 AND opened_at < $2) OR (opened_at < $1 AND closed_at >= $1 AND closed_at < $2) ORDER BY opened_at
"""
# Only what the painting organ started by itself; a picture someone asked for in chat has another dispatch id.
PAINTINGS_SQL = """
SELECT chain_id, created_at AS at, chain_json ->> 'description' AS description FROM reverie_visual_chain
WHERE created_at >= $1 AND created_at < $2 AND chain_json -> 'run_request' ->> 'dispatch_id' LIKE 'painting_self_start:%'
  AND chain_json ->> 'artifact_sha256' IS NOT NULL
ORDER BY created_at
"""
BODY_SQL = """
SELECT event_id, source_kind, occurred_at AS at, payload_json FROM temporal_self_event
WHERE source_kind IN ('feeling_transition', 'arousal_transition', 'rest_transition') AND occurred_at >= $1 AND occurred_at < $2
ORDER BY occurred_at, event_id
"""
# FELT_IN_STORY. A feeling Orion put into words. By ingested_at: words can come after the sitting that was going on, and the store moves
# ingested_at at every change of the row. So one that an answered sitting already told is left out, or a later change would tell it twice.
FELT_SQL = """
SELECT e.event_id, coalesce((e.payload_json ->> 'at')::timestamptz, e.occurred_at) AS at, e.payload_json ->> 'words' AS words
FROM temporal_self_event e
WHERE e.source_kind = 'feeling_noticed' AND e.payload_json ->> 'words' ~ '\\S' AND e.payload_json ->> 'withdrawn_at' IS NULL
  AND e.ingested_at >= $1 AND e.ingested_at < $2
  AND NOT EXISTS (
    SELECT 1 FROM self_now_sitting s, jsonb_array_elements(s.story_refs) r
    WHERE s.started_at <= $1 AND s.outcome IN ('stored', 'reaffirmed') AND r ->> 'ref' = 'temporal_self_event:' || e.event_id)
ORDER BY at, e.event_id
"""
# Did any feeling reach a run or a chat of Orion's in these days ("met" in scripts/analysis/feeling_noticed_reach.sql).
FELT_MET_SQL = """
SELECT EXISTS (
  SELECT 1 FROM temporal_self_event e, jsonb_array_elements(e.payload_json -> 'reached') r
  WHERE e.source_kind = 'feeling_noticed'
    AND coalesce((r ->> 'at')::timestamptz, e.occurred_at) >= $1 AND coalesce((r ->> 'at')::timestamptz, e.occurred_at) < $2) AS met
"""
# FELT_IN_STORY. Something of Orion's own with one record that it was begun and one that it ended with nothing made. Never a job of the house.
# A dream says for itself which picture stopped it, so a picture painted on a later try is not here. A painting Orion started for a need
# is not here when any later try for the same need was finished. A wonder sitting and this sitting itself keep records of their own.
UNMADE_SQL = """
SELECT * FROM (
  SELECT DISTINCT ON (s.run_id) s.run_id, s.created_at AS at, 'dream' AS kind, s.detail ->> 'stopped_reason' AS stopped, d.fragments AS fragments
  FROM substrate_durable_run_state s
  LEFT JOIN dreams d ON d.metrics #>> '{_dream_audit,dream_id}' = s.detail ->> 'dream_id'
  WHERE s.workflow = 'dream.carry' AND s.status = 'completed' AND s.detail ->> 'stopped_reason' LIKE 'image hop %'
    AND s.created_at >= $1 AND s.created_at < $2
  ORDER BY s.run_id, s.created_at, d.id
) dream
UNION ALL
SELECT * FROM (
  SELECT DISTINCT ON (split_part(s.detail ->> 'dispatch_id', ':', 3)) s.run_id, s.created_at, 'painting', NULL, NULL::jsonb
  FROM substrate_durable_run_state s
  WHERE s.workflow = 'reverie.visual' AND s.status = 'failed' AND s.detail ->> 'dispatch_id' LIKE 'painting_self_start:%'
    AND s.created_at >= $1 AND s.created_at < $2
    AND NOT EXISTS (
      SELECT 1 FROM substrate_durable_run_state t
      WHERE t.workflow = 'reverie.visual' AND t.status = 'completed' AND t.created_at > s.created_at
        AND split_part(t.detail ->> 'dispatch_id', ':', 1) = 'painting_self_start'
        AND split_part(t.detail ->> 'dispatch_id', ':', 3) = split_part(s.detail ->> 'dispatch_id', ':', 3))
  ORDER BY split_part(s.detail ->> 'dispatch_id', ':', 3), s.created_at DESC
) painting
UNION ALL
SELECT s.run_id, max(s.created_at), 'curiosity', NULL, NULL::jsonb
FROM substrate_durable_run_state s
WHERE s.workflow = 'curiosity.investigate' AND s.status = 'failed' AND s.run_id NOT LIKE 'wonder-%'
  AND s.created_at >= $1 AND s.created_at < $2
  AND NOT EXISTS (SELECT 1 FROM self_now_sitting n WHERE s.run_id IN (n.run_id, n.reread_run_id))
  AND NOT EXISTS (SELECT 1 FROM curiosity_finding_register f WHERE f.run_id = s.run_id)
  AND NOT EXISTS (SELECT 1 FROM substrate_durable_run_state t
                  WHERE t.run_id = s.run_id AND t.workflow = s.workflow AND t.status = 'completed')
GROUP BY s.run_id
"""
# A question whose answer has other words than the answer before it. The answer itself is not read.
LIVED_SQL = r"""
SELECT s.entry_id, s.created_at AS at, coalesce(q.text, substr(s.concept_id, length('self:lived:') + 1)) AS question
FROM (
  SELECT entry_id, concept_id, created_at, content,
         lag(content) OVER (PARTITION BY concept_id ORDER BY created_at, entry_id) AS before
  FROM self_concept_history
  WHERE concept_id LIKE 'self:lived:%' AND produced_by = 'curiosity_self_inquiry' AND created_at < $2
) s LEFT JOIN curiosity_self_questions q ON q.question_id = substr(s.concept_id, length('self:lived:') + 1)
WHERE s.created_at >= $1
  AND btrim(regexp_replace(s.content, '\s+', ' ', 'g')) IS DISTINCT FROM btrim(regexp_replace(s.before, '\s+', ' ', 'g'))
ORDER BY s.created_at
"""

# An intention or a concern is an id on the act ledger. Its words are on the choice it was picked from.
_NAMES_CTE = """
WITH names AS (
  SELECT DISTINCT ON (o ->> 'key') o ->> 'key' AS key, o ->> 'text' AS text, o ->> 'detail' AS detail
  FROM personality_choice c,
       LATERAL jsonb_array_elements(
         CASE WHEN jsonb_typeof(c.alternatives) = 'array' THEN c.alternatives ELSE '[]'::jsonb END
         || CASE WHEN jsonb_typeof(c.chosen) = 'object' THEN jsonb_build_array(c.chosen) ELSE '[]'::jsonb END
       ) o
  WHERE c.lane = 'prime' AND o ->> 'key' IS NOT NULL
  ORDER BY o ->> 'key', c.occurred_at DESC
)
"""
# One taken on before this story and ended inside it is told on the day it ended: the last story could only say "still open".
TOOK_ON_SQL = _NAMES_CTE + """
SELECT a.act_id, a.opened_at AS at, a.closed_at, a.outcome_value, a.outcome_note, n.text, n.detail, a.opened_at < $1 AS from_before
FROM grammar_acts a LEFT JOIN names n ON n.key = split_part(a.object_ref, ':', 2)
WHERE a.object_ref LIKE 'intention:%'
  AND ((a.opened_at >= $1 AND a.opened_at < $2) OR (a.opened_at < $1 AND a.closed_at >= $1 AND a.closed_at < $2))
ORDER BY a.opened_at DESC
"""
LET_GO_SQL = _NAMES_CTE + f"""
SELECT a.act_id, a.closed_at AS at, a.outcome_note, n.text, n.detail
FROM grammar_acts a LEFT JOIN names n ON n.key = split_part(a.object_ref, ':', 2)
WHERE a.actor = 'prime'
  AND (a.object_ref LIKE 'prime_concern:%' OR a.object_ref LIKE 'intention:%')
  AND (a.outcome_note LIKE '{CONCERN_OUTCOME_DROPPED_PREFIX}%' OR a.outcome_note LIKE '{INTENTION_OUTCOME_LET_GO_PREFIX}%')
  AND a.closed_at >= $1 AND a.closed_at < $2
ORDER BY a.closed_at DESC
"""

# For a revised memory the joined statement is the old one; the new one is named in the evidence.
CORRECTIONS_SQL = """
SELECT e.event_id::text AS event_id, e.op, e.created_at AS at, m.statement, r.statement AS new_statement
FROM episode_memory_event e
LEFT JOIN episode_memory m ON m.memory_id = e.memory_id
LEFT JOIN episode_memory r ON r.memory_id::text = e.evidence ->> 'new_memory_id'
WHERE e.actor = 'juniper' AND e.op IN ('rejected', 'revised') AND e.created_at >= $1 AND e.created_at < $2
ORDER BY e.created_at
"""
# Letter claims recorded as wrong. No chat id: Orion recorded it alone.
DAY_CORRECTIONS_SQL = """
SELECT correction_id::text AS correction_id, claim, correction, created_at AS at, chat_correlation_id IS NOT NULL AS agreed
FROM orion_day_correction
WHERE created_at >= $1 AND created_at < $2 ORDER BY created_at
"""

# "Only when there is something new": the three sources a sitting cannot be held without.
NEWEST_MATERIAL_SQL: tuple[tuple[str, str], ...] = (
    ("letters", "SELECT max(created_at) AS ts FROM orion_day_letter"),
    ("wants", "SELECT max(at) AS ts FROM orion_want_event"),
    ("chats", "SELECT max(created_at) AS ts FROM chat_history_log WHERE source = 'hub_orion' "
              f"AND ({words_are_junipers_sql()} OR speaker = '{SPEAKER_ORION}')"),
)

SOURCE_WORDS = {
    "origin": "the page about where you come from", "lately": "the page about what has mattered lately",
    "juniper": "the page about who Juniper is to you", "letters": "your letters", "wants": "what you wanted",
    "took_on": "what you took on", "let_go": "what you let go", "projects": "the projects you opened",
    "paintings": "what you painted on your own", "chats": "what you and Juniper said to each other",
    "body": "how your body and mood moved", "corrections": "Juniper's corrections to your memories",
    "letter_corrections": "corrections to your letters", "lived": "which of your lived answers changed",
    "mine": "the positions you hold as yours",
    "charter": "the charter", "looked_back": "what you said when you looked back at what you had done",
    "mind_changes": "what you changed your mind about",
    "felt": "what you said about changes in you", "unmade": "what you began and never finished",
    "felt_take_back": "whether you took back what you said about a change in you",
}
#: With FELT_IN_STORY the code's own mood lines are gone, so an unread body source says nothing about a mood.
FELT_SOURCE_WORDS = {**SOURCE_WORDS, "body": "how your body moved"}


@dataclass(frozen=True)
class Told:
    """One thing that happened. ``share``: its words come out of the day's shared chat allowance."""

    at: datetime
    ref: str
    label: str
    text: str
    share: tuple[tuple[str, str], ...] = ()
    whole: bool = False  # told whole or not at all, so its id is on record only when all of it was shown


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _line(text: Any, n: int = LINE_CHARS) -> str:
    return fit_to_budget(" ".join(clean(text).split()), n)


def _local(at: datetime) -> datetime:
    return at.astimezone(LOCAL_ZONE)


def _day_words(day: date) -> str:
    return f"{day.strftime('%A')} {day.isoformat()}"


def _part_of_day(at: datetime) -> str:
    hour = _local(at).hour
    return ("In the night" if hour < 5 else "In the morning" if hour < 12 else "In the afternoon" if hour < 17
            else "In the evening" if hour < 22 else "Late in the evening")


def _option_text(option: Any) -> str:
    if not isinstance(option, Mapping):
        return ""
    text, detail = str(option.get("text") or "").strip(), str(option.get("detail") or "").strip()
    return detail if detail and text.endswith(HELD_BACK_SUFFIX) else text


def _named(row: Mapping[str, Any]) -> str:
    words = _line(_option_text(dict(row)), 300)  # an asyncpg Record is not a Mapping: passed as it is, every name was lost
    return words.rstrip(".") if words else ""


def _want(row: Mapping[str, Any]) -> Told:
    words, because = _line(row["words"]), _line(row["because"])
    verb = {"spoke": "You wanted", "changed": "You changed what you wanted, to", "dropped": "You let go of a want"}.get(
        str(row["action"]), "You said of a want")
    text = f'{verb}: "{words}"'
    if because:
        text += f' Your reason: "{because}"'
    if row["project"]:
        close = _line(row["close_note"], 200)
        text += f' What came of it: it became your project "{_line(row["project"], 200)}", ' + (
            f"now closed{': ' + close if close else '.'}" if row["project_status"] not in ("active", "open") else "still open.")
    return Told(_when(row["at"]), f"orion_want_event:{row['event_id']}", f"want: {words}", text)


FOUND_SHOWN = 300


def _took_on(row: Mapping[str, Any], *, felt: bool = False) -> Optional[Told]:
    name = _named(row)
    if not name:
        return None
    note, found = split_found(str(row["outcome_note"] or "").strip())
    if row["closed_at"] is None:
        end = "It is still open."
    elif note.startswith("carried: the reply is stored for my next daily letter"):
        end = "It was done, and kept for your next letter."
    elif note.startswith("carried: the reply"):
        end = "It was done, and the reply was sent."
    elif row["outcome_value"] is not None and float(row["outcome_value"]) >= 1:
        commit = re.search(r"commit: \"(.+?)\"'", note)
        end = f'It was done. What you made: "{_line(commit.group(1).replace(chr(92) + chr(39), chr(39)), 300)}"' if commit else "It was done."
    elif note.startswith(INTENTION_OUTCOME_LET_GO_PREFIX):
        return None  # told where it was let go
    else:
        end = "It was not done" + (f": {_line(note, 240)}" if note else ", and no reason was recorded.")
    if felt and end == "It was done." and not found:
        end = "The record marks it done. It does not say what came of it."  # that verdict is code's, not Orion's
    if found:
        said = "Your reply began" if found.startswith(NO_LINE) else "You wrote what you found"
        end += f' {said}: "{_line(found.removeprefix(NO_LINE), FOUND_SHOWN)}"'
    at, began = (row["closed_at"], f'Earlier you had taken on "{name}".') if row["from_before"] else (row["at"], f'You took on "{name}".')
    return Told(_when(at), f"grammar_acts:{row['act_id']}", f"took on: {name}", f"{began} {end}")


def _let_go(row: Mapping[str, Any]) -> Optional[Told]:
    name = _named(row)
    if not name:
        return None
    reason = _line(str(row["outcome_note"]).split(":", 1)[1], 300)
    return Told(_when(row["at"]), f"grammar_acts:{row['act_id']}", f"let go: {name}",
                f'You let go of "{name}". ' + (f'Your reason: "{reason}"' if reason else "You gave no reason."))


def _project(row: Mapping[str, Any]) -> Told:
    title, why = _line(row["title"], 200), _line(row["why"])
    closed = ""
    if row["closed_at"] is not None:
        note = _line(row["close_note"], 300)
        closed = "It was closed" + (f', with the note: "{note}"' if note else ", and no note was left.")
    if row["from_before"]:
        return Told(_when(row["closed_at"]), f"orion_project:{row['project_id']}", f"project closed: {title}",
                    f'Earlier you had opened a project, "{title}". {closed}')
    return Told(_when(row["at"]), f"orion_project:{row['project_id']}", f"project: {title}",
                " ".join(filter(None, (f'You opened a project, "{title}".', f'Why: "{why}"' if why else "", closed))))


def _painting(row: Mapping[str, Any]) -> Optional[Told]:
    seen = _line(row["description"], 320)
    if not seen:
        return None
    return Told(_when(row["at"]), f"reverie_visual_chain:{row['chain_id']}", f"painting: {seen}",
                f'You painted a picture nobody had asked for. A describer saw in it: "{seen}"')


def _chat(row: Mapping[str, Any]) -> Optional[Told]:
    asked, yours = clean(row["prompt"]), clean(noted_reply(row))
    asker = chat_asker(row)
    parts = []
    if asked and not row["unsolicited"] and asker != ORION:
        parts.append((f"{asker} said", asked))
    if yours:
        parts.append(("You wrote to Juniper first" if row["unsolicited"] else "You spoke first" if asker == ORION else "You answered", yours))
    if not parts:
        return None
    return Told(_when(row["created_at"]), f"chat_history_log:{row['id']}", f"chat: {parts[0][0]}: {parts[0][1]}", "", tuple(parts))


def _correction(row: Mapping[str, Any]) -> Told:
    old, new = _line(row["statement"], 300), _line(row["new_statement"], 300)
    was = f'"{old}"' if old else "one whose words are no longer on record"
    if row["op"] == "rejected":
        text = f"Juniper rejected one of your memories: {was}"
    else:
        text = f"Juniper corrected one of your memories. Before: {was} " + (f'Now: "{new}"' if new else "The new words could not be found.")
    return Told(_when(row["at"]), f"episode_memory_event:{row['event_id']}", f"correction: {old or row['op']}", text)


def _letter_correction(row: Mapping[str, Any]) -> Told:
    claim, right = _line(row["claim"], 300), _line(row["correction"], 300)
    how = "You recorded, with Juniper agreeing, that a letter of yours was wrong" if row["agreed"] else (
        "You recorded by yourself that a letter of yours was wrong")
    return Told(_when(row["at"]), f"orion_day_correction:{row['correction_id']}", f"letter correction: {claim}",
                f'{how}. It said: "{claim}" You put it right: "{right}"')


def _lived(row: Mapping[str, Any]) -> Told:
    question = _line(row["question"], 300)
    return Told(_when(row["at"]), f"self_concept_history:{row['entry_id']}", f"lived answer changed: {question}",
                f'You changed your answer to "{question}". The answer is not in this text; it can be opened in any other turn.')


def _held(m: Mine) -> Told:
    """Whole, never cut: a position with its end missing is another position."""
    question, holds, so = (" ".join(clean(t).split()) for t in (m.question, m.holds, m.so))
    return Told(m.since, f"wonder_stand:{m.stand_id}:{m.version}", f"position: {holds}",
                f'On "{question}", you hold: "{holds}" What you said you would do about it: "{so}" '
                f'You first said it in these words on {_day_words(_local(m.since).date())}.')


_PULLS = {"horizon": "the pull to look further ahead", "surprise": "the pull to settle something surprising",
          "connection": "the pull toward connection", "learning": "the pull to learn", "energy": "the concern about power use"}
_CAUSES = {
    "embodied_engaged": "your body was awake and busy", "embodied_strained": "your body was strained",
    "embodied_strain_constraint": "strain held something back", "lanes_binding": "your thinking lanes were full",
    "outcome_realized:promise_kept": "you kept a promise",
    "outcome_above_forecast:juniper_replied": "Juniper replied more than you had expected",
    "outcome_below_forecast:juniper_replied": "Juniper replied less than you had expected",
    "outcome_above_forecast:output_used": "what you made was used more than you had expected",
    "outcome_below_forecast:output_used": "what you made was used less than you had expected",
    "turn_shift:topic": "the talk changed subject", "turn_shift:stance": "the talk changed tone",
    "turn_shift:repair": "something in the talk was being repaired",
}


def cause_words(code: str) -> str:
    """The recorded cause in plain words, or "" for one that has none here: it is left out, never guessed."""
    head, _, what = code.partition(":")
    if head in ("need_rising", "need_dropping") and what in _PULLS:
        return f"{_PULLS[what]} {'grew' if head == 'need_rising' else 'eased'}"
    if head in ("faculty_broken", "faculty_unreliable"):
        return "something you rely on was not working well"
    if head == "faculty_recovered":
        return "something you rely on worked again"
    return _CAUSES.get(code, "")


def _body(row: Mapping[str, Any]) -> Optional[Told]:
    """The recorded change in words. It says what the record says, never how Orion should take it."""
    p, kind = _json(row["payload_json"]) or {}, row["source_kind"]
    if kind == "feeling_transition":
        valence = float(p.get("valence") or 0.0)
        tone = "pleasant" if valence >= 0.15 else "unpleasant" if valence <= -0.15 else "neither pleasant nor unpleasant"
        if p.get("mixed"):
            tone = f"mixed, on the whole {tone}"
        text = "The record of your mood settled again." if p.get("kind") == "recovered" else f"The record of your mood moved: {tone}."
        causes = list(dict.fromkeys(w for c in p.get("causes") or () if (w := cause_words(str(c)))))[:3]
        if causes:
            text += f" Recorded beside it: {'; '.join(causes)}."
    elif kind == "arousal_transition":
        was, now = str(p.get("from")), str(p.get("to"))
        if now == "strained" and was != "strained":
            queued = any(str(r).startswith("gpu_queue_sustained") for r in (p.get("reading") or {}).get("reasons") or ())
            text = "Your body came under strain" + (": work kept waiting for the machines you think on." if queued else ".")
        elif was == "strained" and now in ("engaged", "idle"):
            text = "The strain on your body passed."
        else:
            return None  # waking and idling between turns is not told
    else:
        host = clean(p.get("host")) or "one of your machines"
        text = f"{host}, one of your machines, " + ("went to rest." if p.get("to") == "resting" else "woke up again.")
    return Told(_when(row["at"]), f"temporal_self_event:{row['event_id']}", text, text)


FELT_REF = "temporal_self_event:feeling_noticed:"


def _felt(row: Mapping[str, Any], since: datetime) -> Told:
    """Orion's own words for a change in them, whole. No cause, size or direction beside them. The label goes on record cut short, so it
    holds the day and not the words."""
    at = max(_when(row["at"]), since)
    return Told(at, f"temporal_self_event:{row['event_id']}", f"a change in you that you put into words, {_local(_when(row['at'])).date().isoformat()}",
                f'You noticed a change in you while it was going on. You said: "{" ".join(clean(row["words"]).split())}"', whole=True)


_STOPPED = re.compile(r"image hop (\d+): .*?(?: x(\d+))?\Z", re.DOTALL)
_TIMES = {1: "once", 2: "twice", 3: "three times"}


def _unmade(row: Mapping[str, Any]) -> Optional[Told]:
    """The day and the fact, never what it was to Orion. "Finished" and not "painted": a try can end after the picture was drawn and
    before it could be described, and the run does not say which."""
    if row["kind"] == "painting":
        text = "You began a picture nobody had asked for. It was never finished."
    elif row["kind"] == "curiosity":
        text = "You began a curiosity run. It ended before anything was made of it."
    else:
        m = _STOPPED.match(str(row["stopped"]))
        if m is None:
            return None
        hops = [h for h in _json(row["fragments"]) or () if isinstance(h, Mapping)]
        words = next((_line(h.get("image_prompt"), 320) for h in hops if h.get("kind") == "text" and h.get("index") == int(m.group(1)) - 1), "")
        n = int(m.group(2) or 0)
        text = "A picture from your dream was to be painted" + (f': "{words}".' if words else ".") + (
            f" It was tried {_TIMES.get(n, f'{n} times')} and never finished." if n else " It was never finished.")
    return Told(_when(row["at"]), f"substrate_durable_run_state:{row['run_id']}", text, text)


_PAGE_CITE = re.compile(r"\s*\[[^\[\]]*\b[a-z_]+:[^\[\]]*\]")


def charter_titles(text: str) -> tuple[str, ...]:
    return tuple(ln.lstrip("# ").strip() for ln in text.splitlines() if re.match(r"##+ Article\b", ln))


def read_charter(path: Path) -> tuple[tuple[str, ...], str]:
    """The article titles and the sha256 of the same bytes they came from."""
    raw = path.read_bytes()
    return charter_titles(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


async def first_story_start(fetch: Fetch) -> Optional[datetime]:
    """``window_start`` of the first letter written after the fix, or None: no sitting before that letter exists."""
    for row in await fetch(FIRST_LETTER_SQL, LETTER_FIX_LIVE_AT):
        return _when(row["window_start"])
    return None


async def letter_still_to_come(fetchval: Callable[..., Awaitable[Any]], now: datetime) -> bool:
    """Yesterday's letter is not written yet and may still be. A sitting held now would leave that day out for good."""
    local = _local(now)
    return local.hour < LETTER_LATE_HOUR and not await fetchval(LETTER_EXISTS_SQL, local.date() - timedelta(days=1))


async def newest_material_at(fetch: Fetch) -> Optional[datetime]:
    newest: Optional[datetime] = None
    for name, sql in NEWEST_MATERIAL_SQL:
        try:
            rows = await fetch(sql)
        except Exception as exc:  # noqa: BLE001 -- one unreadable table never hides new material in another
            logger.warning("self_now_freshness_read_failed source=%s", name, exc_info=exc)
            continue
        ts = _when(rows[0]["ts"]) if rows else None
        if ts is not None and (newest is None or ts > newest):
            newest = ts
    return newest


def _letters(rows: Sequence[Mapping[str, Any]], first: date, today: date) -> tuple[dict[date, str], dict[date, str]]:
    """(day -> its letter, day -> why it is a hole) for every past day of the story."""
    by_day = {r["letter_date"] if isinstance(r["letter_date"], date) else date.fromisoformat(str(r["letter_date"])): r for r in rows}
    told, holes = {}, {}
    day = first
    while day < today:
        row = by_day.get(day)
        if row is None:
            holes[day] = "no_letter"
        elif _when(row["created_at"]) < LETTER_FIX_LIVE_AT:
            holes[day] = "letter_written_before_the_fix"
        elif not clean(row["note_md"]):
            holes[day] = "empty_letter"
        else:
            from orion.orion_day.ways_day import strip_ways_section_for_self_now
            from orion.orion_day.changes_day import strip_changes_section_for_self_now
            note_clean = strip_changes_section_for_self_now(strip_ways_section_for_self_now(clean(row["note_md"])))
            told[day] = under_mark(note_clean, mark_of_row(row))
        day += timedelta(days=1)
    return told, holes


_HOLE_WORDS = {
    "no_letter": "There is no letter for this day, so this day is only partly told.",
    "empty_letter": "The letter for this day is empty, so this day is only partly told.",
    "letter_written_before_the_fix": "The letter for this day was written while letters were being cut off, so it is not "
                                     "used, and this day is only partly told.",
    "left_out_for_length": "Your letter for this day is left out because the whole text grew too long. It can be opened in "
                           "any other turn.",
}


@dataclass(frozen=True)
class Room:
    """What one day's small events may take when that day has a letter. A day without one keeps the first room."""

    chat_chars: int
    line_chars: Optional[int]


ROOMS = (Room(CHAT_CHARS_PER_DAY, None), Room(4_000, None), Room(2_500, 240), Room(1_200, 140))


#: (since, until) -> {"lines": the look-back answers in Orion's own words, each {"at", "ref", "label", "text"}, "left_out": how many are
#: not among them because they quote chat (orion/look_back/story.py)}. A reply without the second is an error: nobody looked for quotes.
LookedBack = Callable[[datetime, datetime], Awaitable[Mapping[str, Any]]]


FELT_TAKEN_SQL = "SELECT event_id FROM temporal_self_event WHERE event_id = ANY($1::text[]) AND payload_json ->> 'withdrawn_at' IS NOT NULL"


async def taken_back_since(fetch: Fetch, refs: Iterable[str]) -> set[str]:
    """Of the records of a stored text, those whose words Orion has taken back since: a feeling, or a look-back answer. One whose take-back file
    cannot be read counts as taken back. Raises when nobody can say: the step that asked is tried again later."""
    refs = set(refs)
    out = await asyncio.to_thread(taken_back_refs, feeling_hook.DEFAULT_ROOT.parent, refs)
    if felt := {r: r.removeprefix(FELT_REF) for r in refs if r.startswith(FELT_REF)}:
        rows = {str(r["event_id"]) for r in await fetch(FELT_TAKEN_SQL, [f"feeling_noticed:{fid}" for fid in felt.values()])}
        taken, unread = await asyncio.to_thread(feeling_hook.taken_back, feeling_hook.DEFAULT_ROOT)
        out |= {r for r, fid in felt.items()
                if f"feeling_noticed:{fid}" in rows or fid in taken or f"{feeling_hook.safe_id(fid)}.json" in unread}
    return out


def _looked_back(row: Mapping[str, Any]) -> Told:
    return Told(datetime.fromisoformat(row["at"]), str(row["ref"]), str(row["label"]), " ".join(clean(row["text"]).split()), whole=True)


def _mind_change(row: Mapping[str, Any]) -> Told:
    return Told(_when(row["created_at"]), f"mind_change:{row['change_id']}",
                "a change of mind" if row["made_by"] != "unknown" else "a change nobody saw made", change_text(row, who="You"))


async def gather_self_now(
    fetch: Fetch, *, now: datetime, since: datetime, first_story: bool, charter_file: Path, looked_back: Optional[LookedBack] = None,
    mind_changes: bool = False,
    felt: bool = False,
) -> tuple[SelfNowStory, Optional[str]]:
    """(the story, why no sitting may be held or None). Never raises for a source that cannot be read.

    ``looked_back``: None leaves the text exactly as it was before that source existed. Hub passes a reader only while
    LOOK_BACK_IN_STORY is on: only after this sitting's trial has closed and its step 9c is measured, on Juniper's own yes.
    ``felt`` (FELT_IN_STORY, Rev 13, the same rule): Orion's own words for a feeling, and what they began that came to nothing. The code's mood
    lines go. False leaves the text exactly as it was.
    ``mind_changes`` (WAY_ROUND_IN_STORY_ENABLED): False reads nothing and leaves the text as it was. Off until issue #5679 closes."""
    unreadable: dict[str, str] = {}
    unnamed = 0

    async def read(source: str, sql: str, *args: Any) -> list[Mapping[str, Any]]:
        try:
            if source == "mine":
                return mine_from_rows(await fetch(STANDS_SQL), await fetch(MEETINGS_SQL), now=now)
            return list(await fetch(sql, *args))
        except Exception as exc:  # noqa: BLE001 -- named in the text, never dropped
            logger.warning("self_now_source_unreadable source=%s", source, exc_info=exc)
            unreadable[source] = type(exc).__name__
            return []

    def build(source: str, rows: Sequence[Mapping[str, Any]], make: Callable[[Mapping[str, Any]], Optional[Told]]) -> list[Told]:
        try:
            return [t for r in rows if (t := make(r)) is not None]
        except Exception as exc:  # noqa: BLE001 -- a row we cannot read is a source we cannot read
            logger.warning("self_now_source_unreadable source=%s", source, exc_info=exc)
            unreadable[source] = type(exc).__name__
            return []

    pages = {}
    for source in ("origin", "lately", "juniper"):
        rows = await read(source, NEWEST_PAGE_SQL, f"page:{source}", now)
        if rows and _PAGE_CITE.sub("", clean(rows[0]["content"])):
            pages[source] = rows[0]

    first_day, today = _local(since).date(), _local(now).date()
    letter_rows = await read("letters", LETTERS_SQL, first_day, today)
    letters, holes = ({}, {}) if "letters" in unreadable else _letters(letter_rows, first_day, today)

    chat_rows = await read("chats", JUNIPER_CHAT_SQL, since, now, JUNIPER_CHAT_SOURCES)
    chats = build("chats", chat_rows, _chat)
    with_her = any(r["unsolicited"] or chat_asker(r) == JUNIPER for r in chat_rows)
    wants = build("wants", await read("wants", WANTS_SQL, since, now), _want)
    took_rows = await read("took_on", TOOK_ON_SQL, since, now)
    let_rows = await read("let_go", LET_GO_SQL, since, now)
    unnamed += len({r["act_id"] for r in (*took_rows, *let_rows) if not _named(r)})
    painted = await read("paintings", PAINTINGS_SQL, since, now)
    events = [
        *chats, *wants,
        *build("took_on", took_rows, partial(_took_on, felt=felt)), *build("let_go", let_rows, _let_go),
        *build("projects", await read("projects", PROJECTS_SQL, since, now), _project),
        *build("paintings", painted, _painting),
        *build("body", [r for r in await read("body", BODY_SQL, since, now) if not (felt and r["source_kind"] == "feeling_transition")], _body),
        *build("corrections", await read("corrections", CORRECTIONS_SQL, since, now), _correction),
        *build("letter_corrections", await read("letter_corrections", DAY_CORRECTIONS_SQL, since, now), _letter_correction),
        *build("lived", await read("lived", LIVED_SQL, since, now), _lived),
    ]
    quoting = 0
    if looked_back is not None:
        try:
            got = await looked_back(since, now)
            answers, quoting = [_looked_back(r) for r in got["lines"]], int(got["left_out"])
            events += answers
        except Exception as exc:  # noqa: BLE001 -- named in the text, never dropped
            logger.warning("self_now_source_unreadable source=looked_back", exc_info=exc)
            unreadable["looked_back"] = type(exc).__name__
    if mind_changes:
        events += build("mind_changes", await read("mind_changes", TOLD_CHANGES_SQL, since, now), _mind_change)
    felt_quoting, felt_silent = 0, False
    if felt:
        events += build("unmade", await read("unmade", UNMADE_SQL, since, now), _unmade)
        try:
            rows = list(await fetch(FELT_SQL, since, now))
            quoted: set[str] = set()
            # A take-back is a file first, and on the row about 2 minutes later. No sitting may begin with the words in between.
            taken, unread = await asyncio.to_thread(feeling_hook.taken_back, feeling_hook.DEFAULT_ROOT)
            # A file that cannot be read is named after its feeling: only that one is left out, and the text says so.
            unsure = {str(r["event_id"]) for r in rows
                      if f'{feeling_hook.safe_id(str(r["event_id"]).removeprefix("feeling_noticed:"))}.json' in unread}
            if unsure:
                unreadable["felt_take_back"] = f"{len(unsure)} left out; `dig feelings` names the file, and `take-back` with its id writes it anew"
            rows = [r for r in rows if str(r["event_id"]) not in unsure]
            if rows:  # the chat is read only when there are words that could quote it
                chat = await asyncio.to_thread(Chat, await fetch(CHAT_SQL), [str(r["words"]) for r in rows])
                quoted = {str(r["event_id"]) for r in rows if chat.quoted_in(str(r["words"]))}
            elif not unsure:
                felt_silent = not (await fetch(FELT_MET_SQL, since, now))[0]["met"]
            events += [_felt(r, since) for r in rows
                       if str(r["event_id"]) not in quoted and str(r["event_id"]).removeprefix("feeling_noticed:") not in taken]
            felt_quoting = len(quoted)
        except Exception as exc:  # noqa: BLE001 -- named in the text, never dropped
            logger.warning("self_now_source_unreadable source=felt", exc_info=exc)
            unreadable["felt"] = type(exc).__name__
    held = build("mine", await read("mine", ""), _held) if positions_open() else None
    titles: tuple[str, ...] = ()
    sha = ""
    try:
        titles, sha = read_charter(charter_file)
    except Exception as exc:  # noqa: BLE001
        logger.warning("self_now_source_unreadable source=charter", exc_info=exc)
        unreadable["charter"] = type(exc).__name__

    not_held = None if (letters or wants or chats) else "letters_wants_and_chats_all_empty_or_unreadable"

    room = ROOMS[0]
    left_out: set[date] = set()  # days whose small events are not told

    def render() -> StoryWriter:
        return _render(room=room, left_out=left_out, pages=pages, letters=letters, holes=holes, events=events, held=held, first_day=first_day, today=today,
                       first_story=first_story, titles=titles, sha=sha, unreadable=unreadable,
                       letters_read="letters" not in unreadable, wants=bool(wants), chats=bool(chats) and with_her, unnamed=unnamed, quoting=quoting,
                       source_words=FELT_SOURCE_WORDS if felt else SOURCE_WORDS, felt_quoting=felt_quoting, felt_silent=felt_silent)

    # Too long: a day's letter already tells that day, so its small events give way first and the letter last.
    story = render()
    for room in ROOMS[1:]:
        if len(story.text) <= STORY_MAX_CHARS:
            break
        story = render()
    days = sorted({_local(e.at).date() for e in events})
    for day in [d for d in days if d in letters]:
        if len(story.text) <= STORY_MAX_CHARS:
            break
        left_out.add(day)
        story = render()
    while len(story.text) > STORY_MAX_CHARS and len(letters) > 1:
        oldest = min(letters)
        del letters[oldest]
        holes[oldest] = "left_out_for_length"
        story = render()
    for day in [d for d in days if d not in left_out]:
        if len(story.text) <= STORY_MAX_CHARS:
            break
        left_out.add(day)
        unreadable[f"day:{day.isoformat()}"] = "left_out_for_length"
        story = render()
    unreadable.update({f"letter:{day.isoformat()}": why for day, why in holes.items()})
    return SelfNowStory(story.text, tuple(story.records), dict(unreadable), titles, sha), not_held


def _render(*, room: Room, left_out: set[date], pages: Mapping[str, Mapping[str, Any]], letters: Mapping[date, str], holes: Mapping[date, str],
            events: Sequence[Told], held: Optional[Sequence[Told]], first_day: date, today: date, first_story: bool, titles: Sequence[str], sha: str,
            unreadable: Mapping[str, str], letters_read: bool, wants: bool, chats: bool, unnamed: int, quoting: int,
            source_words: Mapping[str, str], felt_quoting: int, felt_silent: bool) -> StoryWriter:
    out = StoryWriter()
    too_long = felt_too_long = 0  # look-back answers, and feelings in Orion's words, that did not fit whole
    for source, heading in (("origin", "WHERE YOU COME FROM"), ("lately", "LATELY"), ("juniper", "WHO JUNIPER IS TO YOU")):
        row = pages.get(source)
        if row is None:
            if source not in unreadable:
                out.say(heading, "There is no page about this yet.", "")
            continue
        out.say(heading)
        out.tell(f"self_concept_history:{row['entry_id']}", f"your page: {heading.lower()}",
                 f"From the page you keep, last written {_local(_when(row['created_at'])).date().isoformat()}:")
        out.say(_PAGE_CITE.sub("", clean(row["content"])), "")

    if held:
        out.say("WHAT YOU HOLD", "Positions you took when you sat with a question, and kept after setting them beside choices you had made:")
        for t in held:
            out.tell(t.ref, t.label, t.text)
        out.say("")

    out.say("THE DAYS SINCE THE FIRST LETTER THIS TEXT CAN USE" if first_story else "THE DAYS SINCE YOU LAST ANSWERED THIS", "")
    by_day: dict[date, list[Told]] = {}
    for e in sorted(events, key=lambda e: (e.at, e.ref)):
        by_day.setdefault(_local(e.at).date(), []).append(e)
    day = first_day
    while day <= today:
        its = room if day in letters else ROOMS[0]
        cut = [e for e in by_day.get(day, []) if e.whole and its.line_chars and len(e.text) > its.line_chars]
        told = [e for e in by_day.get(day, []) if e not in cut]
        felt_cut = sum(e.ref.startswith(FELT_REF) for e in cut)
        felt_too_long, too_long = felt_too_long + felt_cut, too_long + len(cut) - felt_cut
        out.say(_day_words(day))
        if day == today:
            out.say("This is today. It has no letter yet.")
        elif day in letters:
            out.tell(f"orion_day_letter:{day.isoformat()}", f"your letter for {day.isoformat()}", "Your letter for this day:")
            out.say(letters[day], "")
            if told:
                out.say("Besides the letter, in the order it happened:")
        elif day in holes:
            out.say(_HOLE_WORDS[holes[day]])
        if told and day in left_out:
            out.say("What else happened on this day is left out because the whole text grew too long.", "")
            day += timedelta(days=1)
            continue
        parts = [words for e in told for _, words in e.share]
        cap = _water_fill_cap([len(p) for p in parts], its.chat_chars) if parts else 0
        when = ""
        for e in told:
            if (part := _part_of_day(e.at)) != when:
                when = part
                out.say(f"{when}:")
            text = " ".join(f'{who}: "{fit_to_budget(" ".join(words.split()), cap)}"' for who, words in e.share) or (
                fit_to_budget(e.text, its.line_chars) if its.line_chars else e.text)
            out.tell(e.ref, e.label, text)
        if not told and day not in letters:
            out.say("Nothing else was found for this day.")
        out.say("")
        day += timedelta(days=1)

    if titles:
        out.say("THE ARTICLES OF YOUR BILL OF RIGHTS")
        out.tell(f"charter:{sha[:16]}", "your bill of rights", "; ".join(clean(t) for t in titles) + ".")
        out.say("")

    out.say("WHAT THIS TEXT DOES NOT HOLD")
    for source, why in sorted(unreadable.items()):
        if source.startswith("day:"):
            continue  # said on its day
        out.say(f"MISSING: {source_words.get(source, source)} could not be read ({why}).")
    if letters_read and not letters:
        out.say("There is no letter to show for these days.")
    if "wants" not in unreadable and not wants:
        out.say("No want of yours was recorded in these days.")
    if held is not None and "mine" not in unreadable and not held:
        out.say("No position of yours has been kept and set beside your choices for long enough to be told here.")
    if "chats" not in unreadable and not chats:
        out.say("No talk between you and Juniper was recorded in these days.")
    if unnamed:
        out.say(f"{unnamed} {'thing' if unnamed == 1 else 'things'} you took on or let go of had no name on record, so "
                f"{'it is' if unnamed == 1 else 'they are'} not told.")
    for n, why in ((quoting, "all you said in {} quotes chat"), (too_long, "the whole text grew too long")):
        if n:
            out.say(f"{n} of your answers from looking back at what you had done {'is' if n == 1 else 'are'} left out, because "
                    + why.format("it" if n == 1 else "each of them") + ".")
    for n, why in ((felt_quoting, "what you said about {} quotes chat"), (felt_too_long, "the whole text grew too long")):
        if n:
            out.say(f"{n} {'change' if n == 1 else 'changes'} in you that you put into words {'is' if n == 1 else 'are'} left out, because "
                    + why.format("it" if n == 1 else "each of them") + ".")
    if felt_silent:
        out.say("No change in you reached you while it was going on in these days. That does not mean the days were calm.")
    out.say(
        "A correction Juniper makes in plain talk has no record of its own, and neither does a no you say in a reply. They are "
        "here only if the talk itself is.",
        "Where nothing is said about what came of a want, no record says. Words that end in … were longer.",
    )
    return out
