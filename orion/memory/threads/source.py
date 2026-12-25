"""Read Juniper's own chats, one Denver day at a time. Read only, and no model.

``fetch`` runs one SELECT and gives back rows. On the host that is ``ReadOnlyPsql``, in a read-only transaction. Chat text goes from
the database into memory and private files, and is never printed.
"""

from __future__ import annotations

import base64
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.memory.threads.checks import Person, Turn

Fetch = Callable[[str], list[dict[str, Any]]]
TZ = ZoneInfo("America/Denver")
LONG_GAP = timedelta(hours=2)

# --- whose chat it is --------------------------------------------------------------------------

# chat_history_log.source of what Juniper typed or said in the Hub. hub_rest_note is a note she left while Orion rested.
HER_SOURCES = frozenset({"hub_orion", "hub_ws", "hub_http", "hub_rest_note"})
# client_meta.source of a message Orion sent her unasked. Not here: retro_commentary (said to whoever plays) and
# consult_brief (said to Claude). A new sender is a no until it is added.
UNASKED_TO_HER = frozenset({"reading_finding_outreach", "curiosity_outreach", "intention_carry", "office_reach_out", "strain_report", "self_finding_outreach"})
NOT_HERS = ("external_room", "room_claude", "retro_sitting_id", "consult_id")
OTHER_SESSIONS = ("consult", "retro-guest-", "reading")


def is_juniper_chat(row: Mapping[str, Any]) -> bool:
    """One rule for every reader, on the saved row. When it cannot tell, the answer is no.

    An unasked message with no label is Orion's own outreach. Every unasked row in the table that has no
    ``client_meta.source`` carries ``unsolicited`` and was written by the Hub's one outreach door
    (``endogenous_outreach._publish_history``), which leaves the label out when its usual loop is the sender. Every other
    sender sets one. Counted on 2026-12-25; the pull request report has the numbers."""
    meta = row.get("client_meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            return False
    if meta is None:
        meta = {}
    if not isinstance(meta, Mapping) or any(meta.get(k) for k in NOT_HERS):
        return False
    if str(row.get("session_id") or "").startswith(OTHER_SESSIONS):
        return False
    if row.get("turn_origin") or meta.get("audio_origin") == "car":     # a car session: someone else may be speaking
        return False
    unasked = meta.get("unsolicited") is True or str(meta.get("unsolicited")).lower() == "true"
    source = str(row.get("source") or "")
    has_prompt = row["has_prompt"] if "has_prompt" in row else bool(str(row.get("prompt") or "").strip())
    if has_prompt:
        return not unasked and (source in HER_SOURCES or (not source and bool(meta.get("origin"))))     # origin: her browser
    return unasked and not source and (meta.get("source") is None or meta.get("source") in UNASKED_TO_HER)


# --- reading -----------------------------------------------------------------------------------

_META = ("correlation_id, source, session_id, turn_origin, "
         "CASE WHEN jsonb_typeof(client_meta) = 'object' THEN client_meta - 'outreach_provenance' END AS client_meta, created_at")
_DAY_SQL = """
SELECT {meta}, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response
FROM chat_history_log WHERE created_at >= '{start}' AND created_at < '{end}' ORDER BY created_at, correlation_id
"""
_COUNT_SQL = """
SELECT {meta}, coalesce(btrim(prompt), '') <> '' AS has_prompt
FROM chat_history_log WHERE created_at >= '{start}' ORDER BY created_at, correlation_id
"""
PEOPLE_SQL = """
SELECT p.person_id, p.display_name, p.merged_into,
       (SELECT f.value_text FROM person_fact f WHERE f.person_id = p.person_id AND f.category = 'pronouns' AND f.removed_at IS NULL
        ORDER BY f.created_at DESC LIMIT 1) AS pronouns
FROM person p WHERE p.status = 'active' ORDER BY p.person_id
"""


def host_fetch() -> Fetch:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    psql = ReadOnlyPsql()

    def fetch(sql: str) -> list[dict[str, Any]]:
        # As base64: psql's output is split into lines on the way here, and that would change a chat that holds a U+2028.
        out, code = psql.run(f"SELECT encode(convert_to(coalesce(json_agg(q), '[]'::json)::text, 'UTF8'), 'base64') FROM ({sql.strip()}) q", ["-At"])
        if code != 0:
            raise RuntimeError(f"the database read failed (psql exit {code})")     # psql's message can hold a value from a row
        return json.loads(base64.b64decode("".join(out.split())).decode("utf-8"), strict=False)

    return fetch


def _utc(value: Any) -> datetime:
    at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return at.astimezone(timezone.utc) if at.tzinfo else at.replace(tzinfo=timezone.utc)     # the column is UTC with no zone


def day_bounds(day: date) -> tuple[datetime, datetime]:
    """Midnight to midnight in Denver, as UTC. 23 or 25 hours long when the clock changes."""
    def midnight(d: date) -> datetime:
        return datetime(d.year, d.month, d.day, tzinfo=TZ).astimezone(timezone.utc)

    return midnight(day), midnight(day + timedelta(days=1))


def local_day(at: datetime) -> date:
    return at.astimezone(TZ).date()


def turn_from_row(row: Mapping[str, Any]) -> Turn:
    return Turn(str(row["correlation_id"]), str(row.get("prompt") or ""), str(row.get("response") or ""), _utc(row["created_at"]))


def read_day(fetch: Fetch, day: date) -> list[Turn]:
    start, end = day_bounds(day)
    rows = fetch(_DAY_SQL.format(meta=_META, start=start.replace(tzinfo=None).isoformat(), end=end.replace(tzinfo=None).isoformat()))
    turns = [turn_from_row(r) for r in rows if is_juniper_chat(r)]
    return sorted((t for t in turns if (t.juniper + t.orion).strip()), key=lambda t: (t.said_at, t.turn_id))


@dataclass(frozen=True)
class DayCount:
    day: date
    turns: int          # with her words
    unasked: int        # Orion spoke first
    long_gaps: int      # over 2 hours, between two turns with her words


def pick_days(fetch: Fetch, since: datetime) -> list[DayCount]:
    """The days with most turns and most long gaps first, from counts only. No text is read."""
    rows = fetch(_COUNT_SQL.format(meta=_META, start=_utc(since).replace(tzinfo=None).isoformat()))
    hers: dict[date, list[datetime]] = {}
    unasked: Counter[date] = Counter()
    for r in rows:
        if not is_juniper_chat(r):
            continue
        at = _utc(r["created_at"])
        if r["has_prompt"]:
            hers.setdefault(local_day(at), []).append(at)
        else:
            unasked[local_day(at)] += 1
    days = [DayCount(d, len(ats), unasked[d], sum(b - a > LONG_GAP for a, b in zip(sorted(ats), sorted(ats)[1:]))) for d, ats in hers.items()]
    by_turns = {d.day: n for n, d in enumerate(sorted(days, key=lambda d: -d.turns))}
    by_gaps = {d.day: n for n, d in enumerate(sorted(days, key=lambda d: (-d.long_gaps, -d.turns)))}
    return sorted(days, key=lambda d: (by_turns[d.day] + by_gaps[d.day], -d.day.toordinal()))


def people_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[Person]:
    """The People page. A merged name is another name of the person kept."""
    rows = list(rows)
    also: dict[str, list[str]] = {}
    for r in rows:
        if r.get("merged_into"):
            also.setdefault(r["merged_into"], []).append(r["display_name"])
    return [Person(r["display_name"], r.get("pronouns"), tuple(also.get(r["person_id"], ()))) for r in rows if not r.get("merged_into")]


# --- counts for the report ---------------------------------------------------------------------

SOURCES_SQL = f"SELECT {_META}, coalesce(btrim(prompt), '') <> '' AS has_prompt, coalesce(btrim(response), '') <> '' AS has_reply FROM chat_history_log"
# Her message starts a turn in the cockpit log before anything can fail. One that never reached chat_history_log was not saved there.
UNSAVED_SQL = """
WITH started AS (
  SELECT DISTINCT ON (correlation_id) correlation_id, ts, coalesce(raw->>'user_message', '') <> '' AS has_words FROM cockpit_turn_sighting
  WHERE {hers} ORDER BY correlation_id, ts)
SELECT count(*) AS started, min(ts) AS since,
       count(*) FILTER (WHERE NOT saved) AS not_saved, count(*) FILTER (WHERE NOT saved AND has_words) AS words_kept_in_cockpit
FROM (SELECT s.*, EXISTS (SELECT 1 FROM chat_history_log h WHERE h.correlation_id = s.correlation_id OR h.reply_turn_id = s.correlation_id) AS saved
      FROM started s) q
"""
DURABLE_SQL = """
SELECT count(*) AS claimed, count(h.correlation_id) AS saved, count(*) FILTER (WHERE t.message IS NOT NULL) AS message_kept,
       count(*) FILTER (WHERE h.correlation_id IS NOT NULL AND coalesce(h.prompt, '') <> '' AND coalesce(h.response, '') <> '') AS both_halves
FROM chat_turn_path t LEFT JOIN chat_history_log h ON h.correlation_id = t.chat_correlation_id WHERE t.path = 'durable'
"""


def source_counts(fetch: Fetch) -> dict[str, Any]:
    """How the rule falls on every saved row, by kind. Counts only."""
    kinds: Counter[str] = Counter()
    yes: Counter[str] = Counter()
    for r in fetch(SOURCES_SQL):
        meta = r.get("client_meta") or {}
        kind = ("room" if meta.get("external_room") else "game" if meta.get("retro_sitting_id") else f"unasked:{meta.get('source') or 'no label'}" if not r["has_prompt"]
                else f"typed:{r['source'] or 'blank'}{'' if r['has_reply'] else ', no reply'}")
        kinds[kind] += 1
        yes[kind] += is_juniper_chat(r)
    return {k: {"rows": n, "hers": yes[k]} for k, n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))}


def unsaved_counts(fetch: Fetch) -> dict[str, Any]:
    from orion.regulation.juniper_turns import JUNIPER_INGRESS_PREDICATE

    return {"live_and_durable_starts": fetch(UNSAVED_SQL.format(hers=JUNIPER_INGRESS_PREDICATE))[0], "durable": fetch(DURABLE_SQL)[0]}
