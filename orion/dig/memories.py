"""`dig days <start> <end> memories`: what was distilled later from a window of Orion's days, read-only.

Spec: docs/superpowers/specs/2026-12-16-reminiscence-week-memories-design.md (issue #5290).

An ``episode_memory`` row is one statement distilled from a chat or a reverie. Most rows about July to October
2026 were written down months after the day they describe, so every line carries the day it is about AND the
day it was written down, and a page cites it under its own `[memory]` label, never as `[lived_record]`.

One query shape (``rows_sql``) serves the list and the single-id check, and one function each decides when a
memory was written down (``written_day``) and whether it still stands (``standing``). So the list, the stored
citation and the re-check cannot disagree. Every query runs through ReadOnlyPsql, like `days`.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable

from orion.body_atlas.reminiscence import LIVED_RECORDS_FROM, MemoryFact
from orion.dig.days import _DAY, SHOWN_CHARS, _cut

MAX_LINES = 60  # header and footer included
# Under the 12,000 chars at which the turn harness calls one tool result critical (orion/fcc/context_budget.py,
# ORION_FCC_MCP_TOOL_RESULT_MAX_CHARS). Two long ids a line: the kit's own 4,000 would show about 15 memories.
MAX_CHARS = 11_000
# scripts/backfill_episode_memory_jul_sep.py RUN_PREFIX (a test keeps them equal). That backfill set created_at
# to the time of the chat; the true write time of its rows is memory_episode_shadow.created_at.
BACKFILL_RUN_PREFIX = "backfill3537-"
VOICES = ("orion_thought", "orion_self_knowledge", "orion_read", "worked_out_together", "juniper_said", "someone_said")
# the left-out counts, always printed, also when 0
LEFT_OUT = ("rejected", "corrected", "replaced", "taken back")
UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SHOWN_STANDINGS = frozenset({"active", "changed"})


def rows_sql(*, start: date | None = None, end: date | None = None, memory_id: str | None = None) -> str:
    """One row per memory: in a window of Denver days (plus every memory with no day, or a day before the records
    start: both are counted over the whole table), or one memory by id.

    A memory's day is its ``occurred_at``; with none, the day of its first chat. Its chats are the ones its verified
    chat quotes name, earliest first, ties by id. ``source_id`` is a chat's correlation_id; `dig days` prints
    ``chat_history_log.id``, so the join turns one into the other. Days are computed here, in Denver."""
    if memory_id is not None:
        if not UUID_RE.fullmatch(memory_id):
            raise ValueError(f"a memory id is a uuid, got {memory_id[:60]!r}")
        pick, where = f"AND e.memory_id = '{memory_id}'", f"memory_id = '{memory_id}'"
    else:
        pick = ""
        where = ("TRUE" if start is None or end is None else
                 f"(day IS NULL OR day < '{LIVED_RECORDS_FROM}' OR day BETWEEN '{start}' AND '{end}')")
    return f"""
WITH chat AS (
  SELECT DISTINCT e.memory_id, c.id, c.created_at AS at, {_DAY.format(col="c.created_at AT TIME ZONE 'UTC'")} AS day
    FROM episode_memory_evidence e JOIN chat_history_log c ON c.correlation_id = CASE WHEN e.source_kind = 'chat_carried' THEN split_part(e.source_id, '#', 1) ELSE e.source_id END
   WHERE e.verified AND e.source_kind IN ('chat_prompt', 'chat_response', 'chat_carried') {pick}
), chats AS (
  SELECT memory_id, json_agg(json_build_object('id', id, 'day', day) ORDER BY at, id) AS chats,
         (array_agg(day ORDER BY at, id))[1] AS chat_day, min(at) AS chat_at
    FROM chat GROUP BY memory_id
), m AS (
  SELECT m.memory_id, m.voice, m.channel, m.stakes, m.status, m.confirmation_state, m.invalid_reason, m.run_id,
         regexp_replace(m.statement, '[[:space:]]+', ' ', 'g') AS statement,
         CASE WHEN m.status = 'superseded' THEN coalesce(m.invalidated_by::text,
            (SELECT n.memory_id::text FROM episode_memory n WHERE n.supersedes_memory_id = m.memory_id
              ORDER BY n.created_at, n.memory_id LIMIT 1)) END AS replaced_by,
         coalesce({_DAY.format(col="m.occurred_at")}, h.chat_day) AS day,
         (m.occurred_at IS NULL) AS from_chat,
         extract(epoch FROM coalesce(m.occurred_at, h.chat_at AT TIME ZONE 'UTC')) AS at,
         {_DAY.format(col="m.created_at")} AS created_day,
         (SELECT {_DAY.format(col="s.created_at")} FROM memory_episode_shadow s
           WHERE s.episode_id = m.episode_id) AS shadow_day,
         {_DAY.format(col="m.invalid_at")} AS invalid_day,
         CASE WHEN m.expires_at < now() THEN {_DAY.format(col="m.expires_at")} END AS expired_day,
         h.chats
    FROM episode_memory m LEFT JOIN chats h USING (memory_id)
)
SELECT * FROM m WHERE {where}"""


def _day(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


def written_day(run_id: str | None, created: date | None, shadow: date | None, about: date | None) -> date | None:
    """The Denver day a memory was written down; None = not recorded. Only the backfill's run_id prefix makes a
    row backfilled: a live row's shadow time is when its conversation was first tracked, before the memory
    existed. A day before the event it describes is wrong, so it is not recorded either."""
    at = shadow if (run_id or "").startswith(BACKFILL_RUN_PREFIX) else created
    return None if at is None or (about is not None and at < about) else at


def standing(status: str, confirmation_state: str | None, invalid_reason: str | None) -> tuple[str, str]:
    """(standing, the raw value when this code does not know it). Corrected wins over every other reason:
    it was never true (orion/memory/episode/confirmation.py leaves invalid_reason empty on those)."""
    if status in ("active", "rejected"):
        return status, ""
    if status == "retired" and invalid_reason == "forgotten":
        return "taken back", ""      # Juniper's "Forget this" on a question card (orion/memory/episode/card_answer.py)
    if status != "superseded":
        return "unknown", status or "(empty)"
    if confirmation_state == "corrected" or invalid_reason == "correction":
        return "corrected", ""
    if invalid_reason == "update":
        return "changed", ""
    return "replaced", invalid_reason or ""


@dataclass
class Memory:
    ref: str
    day: str | None  # the Denver day it is about
    day_from_chat: bool
    written: str | None  # the Denver day it was written down; None = not recorded
    voice: str
    channel: str
    high_stakes: bool
    statement: str
    standing: str  # active | changed | corrected | replaced | rejected | taken back | unknown
    standing_value: str = ""  # the status or invalid_reason this code does not know
    changed_day: str | None = None
    replaced_by: str | None = None
    expired: str | None = None  # its expires_at, when that has passed
    chats: list[dict[str, Any]] = field(default_factory=list)  # [{id, day}], earliest first
    at: float = 0.0


def parse(rows: Iterable[dict[str, str]]) -> list[Memory]:
    out = []
    for r in rows:
        about = _day(r["day"])
        written = written_day(r["run_id"], _day(r["created_day"]), _day(r["shadow_day"]), about)
        state, value = standing(r["status"], r["confirmation_state"], r["invalid_reason"])
        out.append(Memory(
            ref=f"episode_memory:{r['memory_id']}", day=r["day"] or None, day_from_chat=r["from_chat"] == "t",
            written=written.isoformat() if written else None, voice=r["voice"], channel=r["channel"],
            high_stakes=r["stakes"] == "high", statement=r["statement"].strip(), standing=state, standing_value=value,
            changed_day=r["invalid_day"] or None,
            replaced_by=f"episode_memory:{r['replaced_by']}" if r["replaced_by"] else None,
            expired=r["expired_day"] or None, chats=json.loads(r["chats"]) if r["chats"] else [],
            at=float(r["at"]) if r["at"] else 0.0))
    return out


def fact(m: Memory) -> MemoryFact:
    """What the reminiscence check needs to know about one memory."""
    newer = f"; see {m.replaced_by}" if m.replaced_by else ""
    why = {
        "active": f"its date passed {m.expired}" if m.expired else "",
        "changed": f"changed later{f' ({m.changed_day})' if m.changed_day else ''}"
                   + (f", now {m.replaced_by}" if m.replaced_by else ""),
        "corrected": f"corrected, it was never true{newer}",
        "replaced": (f"replaced, reason not known ({m.standing_value[:40]}){newer}" if m.standing_value
                     else f"replaced, reason not recorded{newer}"),
        "rejected": "rejected, it was judged not true",
        "taken back": "Juniper took it back; the words are gone",
        "unknown": f"status not known ({m.standing_value[:40]})",
    }[m.standing]
    return MemoryFact(day=_day(m.day), written=_day(m.written), stands=m.standing in SHOWN_STANDINGS, why=why,
                      voice=m.voice, channel=m.channel)


@dataclass
class MemoriesRead:
    start: str
    end: str
    memories: list[Memory]  # the ones that show: Orion's own voices first, oldest first inside each
    left_out: dict[str, int]  # LEFT_OUT -> count, in these days
    before_records: int  # in the whole table: about a day before the records start
    no_day: int  # in the whole table: those have no week
    unknown: dict[str, int]  # "status faded" / "reason merged" -> count


def select(all_rows: list[Memory], start: date, end: date) -> MemoriesRead:
    """Every row lands in exactly one place: shown, or one of the left-out counts."""
    shown: list[Memory] = []
    out, unknown, before, no_day = Counter(), Counter(), 0, 0
    for m in all_rows:
        day = _day(m.day)
        if day is None:
            no_day += 1
        elif day < LIVED_RECORDS_FROM:
            before += 1
        elif not start <= day <= end:
            continue
        elif m.standing in SHOWN_STANDINGS:
            shown.append(m)
        elif m.standing == "unknown":
            unknown[f"status {m.standing_value[:40]}"] += 1
        else:
            out[m.standing] += 1
            if m.standing_value:
                unknown[f"reason {m.standing_value[:40]}"] += 1
    rank = {v: i for i, v in enumerate(VOICES)}
    shown.sort(key=lambda m: (rank.get(m.voice, len(VOICES)), m.at, m.ref))
    return MemoriesRead(start=start.isoformat(), end=end.isoformat(), memories=shown,
                        left_out={k: out[k] for k in LEFT_OUT}, before_records=before, no_day=no_day,
                        unknown=dict(sorted(unknown.items())))


def _by_voice(memories: list[Memory]) -> str:
    n = Counter(m.voice for m in memories)
    return ", ".join(f"{v} {n[v]}" for v in (*VOICES, *sorted(set(n) - set(VOICES))))


def line(m: Memory, start: str, end: str) -> str:
    bits = [m.ref, f"about {m.day[5:]}" + (" (dated from its chat)" if m.day_from_chat else ""),
            f"written down {m.written or 'later, date not recorded'}", m.voice]
    if m.channel != "chat":
        bits.append(f"from {m.channel}")
    if m.high_stakes:
        bits.append("HIGH STAKES")
    text = f"  {' | '.join(bits)}: {_cut(m.statement, SHOWN_CHARS)}"
    if m.standing == "changed":
        text += f" [{fact(m).why}]"
    if m.expired:
        text += f" [its date passed {m.expired}]"
    if not m.chats:
        return text + " (no chat found)"
    first = m.chats[0]
    text += f" chat:{first['id']}"
    if not start <= str(first["day"]) <= end:
        text += f" (that chat is from {first['day']}, outside these days)"
    return text + (f" (+{len(m.chats) - 1} more)" if len(m.chats) > 1 else "")


def render(r: MemoriesRead, path: str) -> str:
    """Whole lines until this view's own budget is full; the footer counts the rest, in total and by voice."""
    head = [f"memories {r.start}..{r.end} (Denver): {len(r.memories)} distilled from your days, read-only",
            f"by voice: {_by_voice(r.memories)}",
            "These were written down on the date each line shows, often long after the day. Cite one as "
            "[memory episode_memory:<id>], never as [lived_record]; the chat:<id> on its line is a lived_record."]
    out = r.left_out
    gone = [f"left out: rejected {out['rejected']}, corrected {out['corrected']}, replaced for a reason not recorded or "
            f"not known {out['replaced']}, taken back by Juniper {out['taken back']}. Over every memory: about a day before {LIVED_RECORDS_FROM} {r.before_records}, "
            f"with no day at all {r.no_day}"]
    if r.unknown:
        names = ", ".join(f"{k} {n}" for k, n in list(r.unknown.items())[:5])
        gone.append(f"values this code does not know: {names}" + (f", +{len(r.unknown) - 5} more" if len(r.unknown) > 5 else ""))
    # What survives a cut: every high-stakes memory before any other, own voices first among them. The printed
    # order does not change (Orion's second review of PR #5314).
    keep = sorted(range(len(r.memories)), key=lambda i: (not r.memories[i].high_stakes, i))
    for k in range(len(keep), -1, -1):
        shown = set(keep[:k])
        lines = [line(m, r.start, r.end) for i, m in enumerate(r.memories) if i in shown]
        rest = [m for i, m in enumerate(r.memories) if i not in shown]
        cut = f"not shown: {len(rest)} ({_by_voice(rest)}); high stakes {sum(m.high_stakes for m in rest)}"
        text = "\n".join([*head, *lines, cut, *gone,
                          f"all of them, with whole statements and every chat: {path}"])
        if len(text) <= MAX_CHARS and text.count("\n") < MAX_LINES:
            break
    return text
