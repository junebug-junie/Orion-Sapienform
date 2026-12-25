"""Reads the records the "Who am I now?" sitting is shown, into ``SelfNowMaterial``.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 2 (PR #5332). Read-only.
The caller injects ``fetch(sql, *args)`` (asyncpg's ``conn.fetch`` shape), so the replay script and a
Hub sitting run the same SQL.

  * Each source is read on its own. A failed read goes into ``unreadable[source]`` and the others stand.
  * ``personality_choice.situation`` and the market columns are never selected (experiment fields), and
    the stored order of the options is never shown (it is the curiosity test's arm).
  * Voice habits are not counted here: the voice readout never pools replies from different models, so
    it has no "usual range" to set beside the other counts. ``lived.voice`` shows them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from orion.curiosity.self_now import (
    NowChoice, NowCount, NowLivedAnswer, NowRecord, SelfNowMaterial,
)
from orion.curiosity.worldview import _clip
from orion.prime.found import NO_LINE, split_found
from orion.prime.state import CONCERN_OUTCOME_DROPPED_PREFIX, INTENTION_OUTCOME_LET_GO_PREFIX

logger = logging.getLogger("orion.curiosity.self_now_gather")

Fetch = Callable[..., Awaitable[Sequence[Mapping[str, Any]]]]

#: lane -> (picks shown, "passed on all" shown). Newest first, repeats of one pick folded.
CHOICES_SHOWN = {"prime": (8, 2), "outreach": (5, 1), "curiosity": (3, 1), "reading": (2, 1)}
RECORDS_SHOWN = 12
COUNT_WINDOW = timedelta(days=7)
EARLIER_WINDOWS = 4
#: Prime's label for a promise whose words it keeps out of the shared market. The words are in ``detail``.
HELD_BACK_SUFFIX = "the words stay in my own thinking"
#: The words are looked up on Prime's choices. Some concerns were never on one, so this must not say they were lost.
NO_NAME = "(no name for it was found on your choices)"
#: The name is cut first, so the ending or the reason after it is not the part that gets lost.
NAME_CHARS = 100

NEWEST_SQL = """
SELECT entry_id, version, created_at, content FROM self_concept_history
WHERE concept_id = $1 AND created_at < $2 ORDER BY created_at DESC LIMIT 1
"""

# Current self:definition prefers rows written by self.now (change_note IS NOT NULL) over
# pre-split anatomy.made_of rows (change_note IS NULL), even if an older Hub wrote a newer
# anatomy.made_of row during a deploy or rollback.
NEWEST_SELF_DEFINITION_SQL = """
SELECT entry_id, version, created_at, content, change_note, reaffirmed_at, reaffirmed_count
FROM self_concept_history
WHERE concept_id = $1 AND created_at < $2
ORDER BY (change_note IS NOT NULL) DESC, created_at DESC LIMIT 1
"""

# Newest self.now version alone (change_note IS NOT NULL), used by Hub's Part 1 pick rule to know
# when the last self.now version was written or reaffirmed (None before the first self.now version
# exists). last_checked_at anchors both freshness gating and the gather_self_now "since" window so
# an in-place reaffirmation (issue #5527) advances the watermark without minting a copy row.
LAST_SELF_NOW_VERSION_SQL = """
SELECT entry_id, version, created_at, reaffirmed_at, reaffirmed_count,
       GREATEST(created_at, COALESCE(reaffirmed_at, created_at)) AS last_checked_at,
       content, change_note
FROM self_concept_history
WHERE concept_id = 'self:definition' AND change_note IS NOT NULL
ORDER BY created_at DESC LIMIT 1
"""

# Stamp an unchanged self.now sitting on the existing standing self:definition row instead of
# minting a photocopy version (issue #5527). Scoped to the current standing self.now row so a stale
# rendered_prior_run_id can never stamp a superseded historical version, monotonic on reaffirmed_at,
# and idempotent per run_id so duplicate finish deliveries never double-increment reaffirmed_count.
REAFFIRM_SELF_DEFINITION_SQL = """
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
  AND change_note IS NOT NULL
  AND entry_id = (
      SELECT entry_id FROM self_concept_history
      WHERE concept_id = 'self:definition' AND change_note IS NOT NULL
      ORDER BY created_at DESC LIMIT 1
  )
RETURNING entry_id, version, reaffirmed_at, reaffirmed_count
"""

# Entry ids and reaffirmed_run_ids of mirrored/reaffirmed self.now rows so Hub's anatomy.made_of
# graph reader can exclude a self.now :SelfDefinition node even if Orion omitted s.question_id /
# s.still_stands / s.change_note (and even after a Redis flush).
SELF_NOW_ENTRY_IDS_SQL = """
SELECT entry_id, reaffirmed_run_id, reaffirmed_run_ids FROM self_concept_history
WHERE concept_id = 'self:definition' AND change_note IS NOT NULL
ORDER BY created_at DESC LIMIT 500
"""

# Single-source freshness queries for Part 1's "only when something in part 2 is newer than the last
# version" check. Narrowed (issue #5527) to sources that signify change: always-on chat
# (chat_history_log) and routine choices (personality_choice) are excluded, and lived answers only
# trip the gate when a question's answer text actually changed (ignoring whitespace). Kept separate
# so one unreadable table never masks fresh material in another.
MATERIAL_FRESHNESS_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "lived",
        "SELECT max(created_at) AS ts FROM ("
        "SELECT concept_id, created_at, content, "
        "lag(content) OVER (PARTITION BY concept_id ORDER BY created_at, entry_id) AS prev_content "
        "FROM self_concept_history "
        "WHERE concept_id LIKE 'self:lived:%' AND produced_by = 'curiosity_self_inquiry'"
        ") s "
        "WHERE prev_content IS NULL "
        "OR btrim(regexp_replace(content, '\\s+', ' ', 'g')) "
        "<> btrim(regexp_replace(prev_content, '\\s+', ' ', 'g'))",
    ),
    (
        "took_on",
        "SELECT max(GREATEST(opened_at, coalesce(closed_at, opened_at))) AS ts FROM grammar_acts "
        "WHERE object_ref LIKE 'intention:%'",
    ),
    (
        "let_go",
        "SELECT max(closed_at) AS ts FROM grammar_acts "
        f"WHERE actor = 'prime' AND (object_ref LIKE 'prime_concern:%' OR object_ref LIKE 'intention:%') "
        f"AND (outcome_note LIKE '{CONCERN_OUTCOME_DROPPED_PREFIX}%' OR outcome_note LIKE '{INTENTION_OUTCOME_LET_GO_PREFIX}%')",
    ),
    (
        "memory_corrections",
        "SELECT max(created_at) AS ts FROM episode_memory_event "
        "WHERE actor = 'juniper' AND op IN ('rejected', 'revised')",
    ),
    (
        "day_corrections",
        "SELECT max(created_at) AS ts FROM orion_day_correction",
    ),
    (
        "origin",
        "SELECT max(created_at) AS ts FROM self_concept_history WHERE concept_id = 'page:origin'",
    ),
)

# Newest answer per question; created_at is what makes a row current, not version (self_panel.py).
LIVED_SQL = """
SELECT l.entry_id, l.concept_id, l.created_at, l.content, q.text AS question,
       coalesce(q.pinned AND q.minted_by = 'juniper', false) AS hers
FROM (
  SELECT DISTINCT ON (concept_id) entry_id, concept_id, created_at, content
  FROM self_concept_history
  WHERE concept_id LIKE 'self:lived:%' AND produced_by = 'curiosity_self_inquiry' AND created_at < $2
  ORDER BY concept_id, created_at DESC
) l
LEFT JOIN curiosity_self_questions q ON q.question_id = substr(l.concept_id, length('self:lived:') + 1)
WHERE l.created_at >= $1
ORDER BY hers DESC, l.created_at DESC
"""

CHOICES_SQL = """
SELECT choice_id, lane, occurred_at, chosen, alternatives, declined_all FROM personality_choice
WHERE occurred_at >= $1 AND occurred_at < $2 ORDER BY occurred_at DESC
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
TOOK_ON_SQL = _NAMES_CTE + """
SELECT a.act_id, a.opened_at AS at, a.closed_at, a.outcome_value, a.outcome_note, n.text, n.detail
FROM grammar_acts a LEFT JOIN names n ON n.key = split_part(a.object_ref, ':', 2)
WHERE a.object_ref LIKE 'intention:%' AND a.opened_at >= $1 AND a.opened_at < $2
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
ORDER BY e.created_at DESC
"""

# Letter claims recorded as wrong (item 4 in spec part 2). No chat id: Orion recorded it alone.
DAY_CORRECTIONS_SQL = """
SELECT correction_id::text AS correction_id, ref, claim, correction, created_at AS at,
       chat_correlation_id IS NOT NULL AS agreed
FROM orion_day_correction
WHERE created_at >= $1 AND created_at < $2
ORDER BY created_at DESC
"""

# Each count query returns (w, one column per label): w = 0 is the window ending now, 1 the one before.
# ``first_at`` is the store's first row: a window that starts before it was never fully recorded.
PRIME_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - occurred_at)) / $3)::int AS w,
       count(*) FILTER (WHERE NOT declined_all) AS picked, count(*) FILTER (WHERE declined_all) AS passed,
       (SELECT min(occurred_at) FROM personality_choice WHERE lane = 'prime') AS first_at
FROM personality_choice WHERE lane = 'prime' AND occurred_at >= $1 AND occurred_at < $2 GROUP BY 1
"""
TOOK_ON_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - opened_at)) / $3)::int AS w, count(*) AS took_on,
       (SELECT min(opened_at) FROM grammar_acts WHERE object_ref LIKE 'intention:%') AS first_at
FROM grammar_acts WHERE object_ref LIKE 'intention:%' AND opened_at >= $1 AND opened_at < $2 GROUP BY 1
"""
LET_GO_COUNTS_SQL = f"""
SELECT floor(extract(epoch FROM ($2 - closed_at)) / $3)::int AS w, count(*) AS let_go,
       (SELECT min(closed_at) FROM grammar_acts
        WHERE actor = 'prime'
          AND (object_ref LIKE 'prime_concern:%' OR object_ref LIKE 'intention:%')
          AND closed_at IS NOT NULL) AS first_at
FROM grammar_acts
WHERE actor = 'prime'
  AND (object_ref LIKE 'prime_concern:%' OR object_ref LIKE 'intention:%')
  AND (outcome_note LIKE '{CONCERN_OUTCOME_DROPPED_PREFIX}%' OR outcome_note LIKE '{INTENTION_OUTCOME_LET_GO_PREFIX}%')
  AND closed_at >= $1 AND closed_at < $2 GROUP BY 1
"""
# chat_history_log.created_at is naive UTC, so this one is bound naive (voice_readout.py READOUT_SQL).
CHAT_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - h.created_at)) / $3)::int AS w, count(*) AS replies,
       count(*) FILTER (WHERE t.run_artifact ->> 'response_repair_ran' = 'true') AS repaired,
       (SELECT min(created_at) FROM harness_turn_trace) AS first_at
FROM chat_history_log h LEFT JOIN harness_turn_trace t ON t.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)
WHERE h.source = 'hub_orion' AND h.created_at >= $1 AND h.created_at < $2 GROUP BY 1
"""
#: (name, sql, naive UTC args, ((column, label), ...))
COUNT_READS = (
    ("chat", CHAT_COUNTS_SQL, True, (
        ("replies", "Chat, last 7 days: replies you gave"),
        ("repaired", "Chat, last 7 days: replies that were repaired before they were sent"))),
    ("prime choices", PRIME_COUNTS_SQL, False, (
        ("picked", "Prime, last 7 days: times you picked something"),
        ("passed", "Prime, last 7 days: times you passed on all of them"))),
    ("intentions", TOOK_ON_COUNTS_SQL, False, (
        ("took_on", "Prime, last 7 days: things you took on"),)),
    ("concerns let go", LET_GO_COUNTS_SQL, False, (
        ("let_go", "Prime, last 7 days: concerns you let go, with a reason"),)),
)


def _when(value: Any) -> Optional[datetime]:
    """asyncpg gives datetimes; the replay's psql gives ISO text. Naive means UTC here."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _day(value: Any) -> str:
    at = _when(value)
    return at.astimezone(timezone.utc).date().isoformat() if at else "undated"


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _option_text(option: Any) -> str:
    if not isinstance(option, Mapping):
        return ""
    text, detail = str(option.get("text") or "").strip(), str(option.get("detail") or "").strip()
    return detail if detail and text.endswith(HELD_BACK_SUFFIX) else text


def fold_choices(rows: Sequence[Mapping[str, Any]]) -> tuple[NowChoice, ...]:
    """The newest few different choices per lane. Prime picks one thing many times over; shown once."""
    seen: set[tuple[str, str]] = set()
    shown: dict[tuple[str, bool], int] = {}
    out: dict[str, list[NowChoice]] = {lane: [] for lane in CHOICES_SHOWN}
    for row in rows:
        lane = str(row["lane"])
        if lane not in CHOICES_SHOWN:
            continue
        passed = bool(row["declined_all"])
        picked = "" if passed else _option_text(_json(row["chosen"]))
        if not passed and not picked:
            continue  # a pick with no words says nothing
        # Sorted by key: in the curiosity lane the stored order is the running test's arm, so it is never shown.
        options = sorted((o for o in (_json(row["alternatives"]) or []) if isinstance(o, Mapping)),
                         key=lambda o: (str(o.get("key") or ""), _option_text(o)))
        offered = tuple(t for o in options if (t := _option_text(o)))
        # A pass is the same pass when the first thing offered is the same.
        fold_key = (lane, picked or "passed:" + (offered[0] if offered else ""))
        limit = CHOICES_SHOWN[lane][1 if passed else 0]
        if fold_key in seen or shown.get((lane, passed), 0) >= limit:
            continue
        seen.add(fold_key)
        shown[(lane, passed)] = shown.get((lane, passed), 0) + 1
        out[lane].append(NowChoice(f"personality_choice:{row['choice_id']}", _day(row["occurred_at"]), lane,
                                   picked, offered))
    return tuple(c for lane in CHOICES_SHOWN for c in out[lane])


def _name(row: Mapping[str, Any]) -> str:
    words = _option_text(dict(row))  # an asyncpg Record is not a Mapping: passed as it is, every name was lost
    name = _clip(words, NAME_CHARS) if words else NO_NAME
    return name if name[-1] in ".!?…" else f"{name}."


FOUND_SHOWN = 300


def _took_on_record(row: Mapping[str, Any]) -> NowRecord:
    note, found = split_found(str(row["outcome_note"] or "").strip())
    if row["closed_at"] is None:
        end = "still open"
    elif note.startswith("carried: the reply"):
        end = "done, the reply was sent"
    elif row["outcome_value"] is not None and float(row["outcome_value"]) >= 1:
        commit = re.search(r"note='commit: \"(.+?)\"'", note)
        words = commit.group(1).replace("\\'", "'") if commit else ""
        end = f'done, commit: "{words}"' if words else "done"
    else:
        end = f"not done: {note or 'no reason was recorded'}"
    if found:
        said = "Your reply began" if found.startswith(NO_LINE) else "You wrote what you found"
        end += f'. {said}: "{_clip(found.removeprefix(NO_LINE), FOUND_SHOWN)}"'
    return NowRecord(f"grammar_acts:{row['act_id']}", _day(row["at"]), f"{_name(row)} Ended: {end}")


def _let_go_record(row: Mapping[str, Any]) -> NowRecord:
    reason = str(row["outcome_note"]).split(":", 1)[1].strip()
    return NowRecord(f"grammar_acts:{row['act_id']}", _day(row["at"]),
                     f"{_name(row)} Your reason: {reason}")


def _correction_record(row: Mapping[str, Any]) -> NowRecord:
    old = str(row["statement"] or "").strip() or "(its words are no longer on record)"
    if row["op"] == "rejected":
        text = f'Juniper rejected this memory of yours, no reason recorded: "{old}"'
    else:
        new = str(row["new_statement"] or "").strip() or "(the new words could not be found)"
        text = f'Juniper changed this memory of yours. Now: "{new}" Before: "{old}"'
    return NowRecord(f"episode_memory_event:{row['event_id']}", _day(row["at"]), text)


def _day_correction_record(row: Mapping[str, Any]) -> NowRecord:
    ref = str(row["ref"] or "").strip()
    claim = str(row["claim"] or "").strip()
    corr = str(row["correction"] or "").strip()
    head = f"Letter correction ({ref})" if ref else "Letter correction"
    how = "You recorded that Juniper agreed it was wrong" if row["agreed"] else "You alone recorded it as wrong"
    text = f'{head}. {how}: "{claim}" Correction: "{corr}"'
    return NowRecord(f"orion_day_correction:{row['correction_id']}", _day(row["at"]), text)


def charter_titles(text: str) -> tuple[str, ...]:
    return tuple(ln.lstrip("# ").strip() for ln in text.splitlines() if re.match(r"##+ Article\b", ln))


def read_charter(path: Path) -> tuple[tuple[str, ...], str]:
    """The article titles and the sha256 of the same bytes they came from."""
    raw = path.read_bytes()
    return charter_titles(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def build_counts(rows: Sequence[Mapping[str, Any]], labels: Sequence[tuple[str, str]], *,
                 now: datetime) -> list[NowCount]:
    by_window = {int(r["w"]): r for r in rows}
    first_at = next((_when(r["first_at"]) for r in rows if r.get("first_at") is not None), None)
    first_day = _day(first_at) if first_at is not None else ""
    complete = [
        w for w in range(1, EARLIER_WINDOWS + 1)
        if first_at is not None and now - COUNT_WINDOW * (w + 1) >= first_at
    ]
    return [
        NowCount(
            label,
            int(by_window[0][col]) if 0 in by_window else 0,
            tuple(int(by_window[w][col]) if w in by_window else 0 for w in complete),
            first_day=first_day,
        )
        for col, label in labels
    ]


def self_now_row_last_checked_at(row: Mapping[str, Any]) -> Optional[datetime]:
    """Effective watermark of a standing ``self.now`` row: newest of ``created_at`` and ``reaffirmed_at``."""
    direct = _when(row.get("last_checked_at"))
    if direct is not None:
        return direct
    candidates = [ts for ts in (_when(row.get("created_at")), _when(row.get("reaffirmed_at"))) if ts is not None]
    return max(candidates) if candidates else None


async def newest_self_now_material_at(fetch: Fetch) -> Optional[datetime]:
    """Newest record timestamp across the Part 2 sources, or None if none exist or none could be read."""
    newest: Optional[datetime] = None
    for name, sql in MATERIAL_FRESHNESS_QUERIES:
        try:
            rows = await fetch(sql)
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_now_freshness_read_failed source=%s", name, exc_info=exc)
            continue
        if not rows:
            continue
        ts = _when(rows[0].get("ts"))
        if ts is not None and (newest is None or ts > newest):
            newest = ts
    return newest


async def gather_self_now(
    fetch: Fetch, *, now: datetime, since: datetime, previous_question: str,
    charter_file: Path, charter_shown_path: str,
    last_refusal_note: str = "",
) -> SelfNowMaterial:
    """Never raises for a source that cannot be read: it is named in ``unreadable``.

    ``now`` must be the present. It bounds which rows are read, but a past ``now`` would still see later
    edits to them: how an act ended, a revised memory's words, an option's newest name, the charter file."""
    got: dict[str, Any] = {}
    unreadable: dict[str, str] = {}

    def failed(source: str, exc: Exception, part: str = "") -> None:
        logger.warning("self_now_source_unreadable source=%s part=%s", source, part, exc_info=exc)
        why = f"{part}: {type(exc).__name__}" if part else type(exc).__name__
        unreadable[source] = f"{unreadable[source]}; {why}" if source in unreadable else why

    async def previous() -> None:
        for row in await fetch(NEWEST_SELF_DEFINITION_SQL, "self:definition", now):
            has_change_note = bool(str(row.get("change_note") or "").strip())
            reaffirmed_at = _when(row.get("reaffirmed_at"))
            got.update(
                previous_text=str(row["content"]),
                previous_day=_day(row["created_at"]),
                previous_version=int(row["version"]),
                previous_entry_id=str(row["entry_id"]),
                previous_reaffirmed_day=_day(reaffirmed_at) if reaffirmed_at is not None else "",
                previous_reaffirmed_count=int(row.get("reaffirmed_count") or 0),
                # Once a self.now row exists (change_note populated), it answered THIS question,
                # so the split disclaimer ("versions up to N answered ...") stops appearing.
                previous_question="" if has_change_note else previous_question,
            )

    async def lived() -> None:
        got["lived"] = tuple(
            NowLivedAnswer(f"self_concept_history:{r['entry_id']}", _day(r["created_at"]),
                           str(r["question"] or r["concept_id"].removeprefix("self:lived:")), str(r["content"]))
            for r in await fetch(LIVED_SQL, since, now)
        )

    async def choices() -> None:
        rows = await fetch(CHOICES_SQL, since, now)
        got.update(choices=fold_choices(rows), choices_recorded=len(rows))

    def records(name: str, sql: str, build: Callable[[Mapping[str, Any]], NowRecord]):
        async def read() -> None:
            rows = await fetch(sql, since, now)
            got[name] = tuple(build(r) for r in rows[:RECORDS_SHOWN])
            got[f"{name}_recorded"] = len(rows)
        return read

    async def corrections() -> None:
        # Read both correction sources independently so a failure in one does not hide the other.
        items: list[tuple[datetime, NowRecord, Optional[str]]] = []
        try:
            for r in await fetch(CORRECTIONS_SQL, since, now):
                at = _when(r.get("at")) or datetime.min.replace(tzinfo=timezone.utc)
                items.append((at, _correction_record(r), None))
        except Exception as exc:  # noqa: BLE001
            failed("corrections", exc, "episode_memory_event")
        try:
            for r in await fetch(DAY_CORRECTIONS_SQL, since, now):
                at = _when(r.get("at")) or datetime.min.replace(tzinfo=timezone.utc)
                cid = str(r["correction_id"])
                items.append((at, _day_correction_record(r), cid))
        except Exception as exc:  # noqa: BLE001
            failed("corrections", exc, "orion_day_correction")
        items.sort(key=lambda it: it[0], reverse=True)
        shown = items[:RECORDS_SHOWN]
        got["corrections"] = tuple(rec for _, rec, _ in shown)
        got["corrections_recorded"] = len(items)
        got["shown_day_correction_ids"] = tuple(cid for _, _, cid in shown if cid is not None)

    async def origin() -> None:
        for row in await fetch(NEWEST_SQL, "page:origin", now):
            got.update(origin_text=str(row["content"]), origin_day=_day(row["created_at"]))

    async def charter() -> None:
        titles, sha = read_charter(charter_file)
        got.update(charter_titles=titles, charter_path=charter_shown_path, charter_sha256=sha)

    async def showing_notes() -> None:
        from orion.curiosity.self_showing_gather import gather_showing_notes

        got["showing_notes"] = await gather_showing_notes(fetch, now=now)

    for source, read in (
        ("previous", previous), ("lived", lived), ("choices", choices),
        ("took_on", records("took_on", TOOK_ON_SQL, _took_on_record)),
        ("let_go", records("let_go", LET_GO_SQL, _let_go_record)),
        ("corrections", corrections),
        ("origin", origin), ("charter", charter), ("showing_notes", showing_notes),
    ):
        try:
            await read()
        except Exception as exc:  # noqa: BLE001 -- named in the material, never dropped
            failed(source, exc)

    counts: list[NowCount] = []
    start = now - COUNT_WINDOW * (EARLIER_WINDOWS + 1)
    for part, sql, naive, labels in COUNT_READS:
        args = [d.astimezone(timezone.utc).replace(tzinfo=None) if naive else d for d in (start, now)]
        try:
            counts += build_counts(await fetch(sql, *args, COUNT_WINDOW.total_seconds()), labels, now=now)
        except Exception as exc:  # noqa: BLE001
            failed("counts", exc, part)

    return SelfNowMaterial(
        since=_day(since),
        last_refusal_note=last_refusal_note,
        counts=tuple(counts),
        unreadable=unreadable,
        **got,
    )
