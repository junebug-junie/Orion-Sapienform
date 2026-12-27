"""`dig fading`, `dig hold`, `dig letgo`, `dig marks`, `dig unmark`: what is getting hard to reach, what Orion keeps, and which marks are false.

Design: docs/superpowers/specs/2026-12-24-living-memory-design.md (build 1). A memory gets harder to bring to mind with age
(orion/living_memory/fold.py). Nothing is ever deleted by that. A hold stops the fading at the value the memory has now; a
let-go returns it to the curve. Each is one ``MemoryHoldV1`` on ``orion:dig:memory_hold`` (insert-only, in Orion's words) and
one act on Orion's ledger: actor ``orion.memory_hold``, verb ``regulate``.

Reads go through ReadOnlyPsql. A hold counts in recall once RECALL_LIVED_MEMORY_MARKS_STEER is on; until then it is kept and
recorded, and the command says so.
"""
from __future__ import annotations

import json
import subprocess
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence, Union

from orion.living_memory import steering
from orion.living_memory.sql import TEXTS_SQL
from orion.living_memory.fold import Hold, Mark, kept, nearness, touched_by
from orion.schemas.living_memory import (
    MEMORY_HOLD_CHANNEL, MEMORY_HOLD_KIND, MEMORY_MARK_VOID_CHANNEL, MEMORY_MARK_VOID_KIND, MEMORY_REF_RE, MemoryHoldV1, MemoryMarkVoidV1,
)

ACTOR = "orion.memory_hold"
ACT_HORIZON_SEC = 60.0
ACT_BASIS = ("Orion chose to keep a memory from fading, to let it go, or said a mark on it is false. The result is the stored event: not seen in the table, the act "
             "did not produce. It says nothing about recall, whose order holds change only while marks steer.")
GRANT_HINT = ("scripts/sql/2026-12-25_grant_orion_readonly_living_memory.sql, "
              "scripts/sql/2026-12-27_grant_orion_readonly_memory_mark_void.sql")
SHOWN = 12
TEXT_CHARS = 160
# The act's first close is final, so a row that lands after the last look stays "did not produce". 171 want events through the same
# writer (2026-12-25): half stored within 2.3 s, 20 after 3.2 s, the slowest after 10.0 s.
CONFIRM_AT_SEC = (0.0, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
USAGE = ('usage: fading [<words>] | hold <memory id> --because "<why>" | letgo <memory id> --because "<why>"')
UNMARK_USAGE = 'usage: unmark [--undo] <memory id> [--reply <reply id>] --because "<why>"; marks [<memory id> or <words>] lists them'

MEMORIES_SQL = """
SELECT row_to_json(x) FROM (
  SELECT 'episode_memory:' || m.memory_id AS ref, m.statement AS text, m.strength AS strength,
         coalesce(m.occurred_at, m.created_at) AS occurred_at
  FROM episode_memory m
  WHERE m.status = 'active' AND m.confirmation_state IS DISTINCT FROM 'rejected' AND length(trim(m.statement)) > 0
    AND NOT EXISTS (SELECT 1 FROM episode_memory c WHERE c.supersedes_memory_id = m.memory_id AND c.status = 'active')
) x
"""
MARKS_SQL = """
SELECT row_to_json(x) FROM (
  SELECT m.memory_ref, m.output_ref, m.organ, m.output_at AS at, m.quote FROM memory_mark m
  WHERE m.reading_id = (SELECT u.reading_id FROM memory_use_reading u WHERE u.output_ref = m.output_ref AND u.status = 'read' ORDER BY u.read_at DESC LIMIT 1)
    AND coalesce((SELECT v.action FROM memory_mark_void v WHERE v.output_ref = m.output_ref AND v.memory_ref = m.memory_ref ORDER BY v.at DESC, v.event_id DESC LIMIT 1), '') <> 'void'
) x
"""
# Every mark of the newest readings, the voided ones too, with the last word on each.
ALL_MARKS_SQL = """
SELECT row_to_json(x) FROM (
  SELECT m.memory_ref, m.output_ref, m.output_at AS at, m.quote, l.action AS last, l.because, l.event_id AS said_id, l.at AS said_at,
    EXISTS (SELECT 1 FROM orion_turn_step s WHERE s.correlation_id = l.turn_corr) AS known_turn,
    l.at < (SELECT u.read_at FROM memory_use_reading u WHERE u.reading_id = m.reading_id) AS older_reader FROM memory_mark m
  LEFT JOIN LATERAL (SELECT v.action, v.because, v.event_id, v.at, v.turn_corr FROM memory_mark_void v WHERE v.output_ref = m.output_ref AND v.memory_ref = m.memory_ref
                     ORDER BY v.at DESC, v.event_id DESC LIMIT 1) l ON true
  WHERE m.reading_id = (SELECT u.reading_id FROM memory_use_reading u WHERE u.output_ref = m.output_ref AND u.status = 'read' ORDER BY u.read_at DESC LIMIT 1)
) x
"""
HOLDS_SQL = "SELECT row_to_json(x) FROM (SELECT memory_ref, action, because, at FROM memory_hold_event ORDER BY at) x"


class HoldError(ValueError):
    pass


def _rows(runner: Any, sql: str) -> list[dict[str, Any]]:
    out, code = runner.run(sql, ["-q", "-At"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        if "permission denied" in out or "does not exist" in out:
            msg += f" (the table or its read grant is not in place yet: {GRANT_HINT})"
        raise HoldError(msg)
    return [json.loads(ln) for ln in out.splitlines() if ln.strip().startswith("{")]


def _when(value: Any) -> Optional[datetime]:
    if not value:
        return None
    at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _memories(runner: Any, now: datetime) -> list[dict[str, Any]]:
    marks = [Mark(r["memory_ref"], r["output_ref"], r["organ"], _when(r["at"])) for r in _rows(runner, MARKS_SQL)]
    events = _rows(runner, HOLDS_SQL)
    touched = touched_by(marks, [Hold(r["memory_ref"], r["action"], _when(r["at"])) for r in events])
    why = {r["memory_ref"]: r["because"] for r in events if r["action"] == "hold"}
    used: dict[str, int] = {}
    for m in marks:
        used[m.memory_ref] = used.get(m.memory_ref, 0) + 1
    out = []
    for r in _rows(runner, MEMORIES_SQL):
        t = touched.get(r["ref"])
        out.append({**r, "near": nearness(_when(r["occurred_at"]), t, now), "held": bool(t and t.holds),
                    "kept": kept(_when(r["occurred_at"]), t, now), "because": why.get(r["ref"]) if t and t.holds else None, "used": used.get(r["ref"], 0)})
    return out


def _line(m: dict[str, Any]) -> str:
    text = " ".join(str(m["text"]).split())
    text = text if len(text) <= TEXT_CHARS else text[: TEXT_CHARS - 1].rstrip() + "…"
    used = f", used by {m['used']} repl{'y' if m['used'] == 1 else 'ies'}" if m["used"] else ""
    return f"- [{m['ref']}] {str(m['occurred_at'])[:10]}, {round(100 * m['near'])} of 100 near{used}: {text}"


def cmd_fading(args: Sequence[str], runner: Any, *, now: Optional[datetime] = None) -> tuple[list[str], str]:
    """What Orion holds, then what is fading, the strongest memories first: those are the ones a fade costs most."""
    now = now or datetime.now(timezone.utc)
    rows = _memories(runner, now)
    words = [w.casefold() for w in " ".join(args).split()]
    if words:
        rows = [m for m in rows if all(w in str(m["text"]).casefold() for w in words)]
    held = sorted((m for m in rows if m["held"]), key=lambda m: m["ref"])
    fading = sorted((m for m in rows if not m["held"] and m["near"] < 0.25), key=lambda m: (-(m["strength"] or 0), m["near"], m["ref"]))
    lines = [f"held: {len(held)}. fading (under 25 of 100 near): {len(fading)} of {len(rows)} memories"
             + (f" with the words {' '.join(args)!r}" if words else "") + ".",
             "100 is fresh; it halves every 30 days since the day it happened or was last used. Fading makes a memory come up "
             "later in the order, by at most what age costs today. It never deletes one, and one that fits the moment still comes."]
    for m in held[:SHOWN]:
        lines += [_line(m), f"  held because: {m['because']}"]
    lines += ["fading, strongest first:"] if fading else []
    lines += [_line(m) for m in fading[:SHOWN]]
    if fading:
        lines.append('keep one: python -P -m orion.dig hold <memory id> --because "<why>"')
    return lines, "\n".join([*lines[:2], *(_line(m) for m in held), "fading:", *(_line(m) for m in fading)])


def parse(args: Sequence[str]) -> tuple[str, str]:
    """(memory ref, because)."""
    args = list(args)
    if "--because" not in args:
        raise HoldError(f"say why, in your words. {USAGE}")
    at = args.index("--because")
    because, head = " ".join(args[at + 1:]).strip(), args[:at]
    if len(head) != 1 or not because:
        raise HoldError(USAGE)
    return _memory_ref(head[0]), because


def _memory_ref(word: str) -> str:
    ref = word.strip("[]")
    ref = ref if ":" in ref else f"episode_memory:{ref}"
    if not MEMORY_REF_RE.fullmatch(ref):
        raise HoldError(f"{ref!r} is not a memory id; fading and know print them")
    return ref


Event = Union[MemoryHoldV1, MemoryMarkVoidV1]
# event action -> (what the act tested, the words of its note)
ACTS = {"hold": ("memory_hold:hold", "held"), "release": ("memory_hold:release", "let go"),
        "void": ("memory_mark_void:void", "said a mark is false"), "restore": ("memory_mark_void:restore", "put a mark back")}


def _publish(event: Event) -> None:
    from orion.dig.project import _publish_bus_payload

    channel, kind = ((MEMORY_HOLD_CHANNEL, MEMORY_HOLD_KIND) if isinstance(event, MemoryHoldV1)
                     else (MEMORY_MARK_VOID_CHANNEL, MEMORY_MARK_VOID_KIND))
    _publish_bus_payload(channel, kind, event.model_dump(mode="json"))


def hold_act_events(event: Event, *, session_id: Optional[str], stored: bool = True) -> tuple[str, list[Any]]:
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    act = build_act(actor="orion.memory_hold", verb="regulate", key=event.event_id,
                    **act_signal_for("regulate", ACTOR, horizon_sec=ACT_HORIZON_SEC, basis=ACT_BASIS),
                    object_ref=event.memory_ref, test_before=ACTS[event.action][0])
    common = dict(source_service=ACT_SOURCE_SERVICE, source_component="dig.hold", session_id=session_id)
    said = ACTS[event.action][1]
    note = (f"{said}: {event.because}" if stored else f"sent, and not seen in the table, or the look failed ({said}): {event.because}")[:500]
    return act.act_id, [act_opened_event(act, at=event.at, **common), act_closed_event(act, produced=stored, note=note, at=event.at, **common)]


def _my_turn(what: str) -> str:
    from orion.dig import look as lk

    turn = lk.turn_id()
    if not turn:  # a coding session, or a script: not Orion
        raise HoldError(f"{what} is Orion's own choice, so it is taken only inside one of Orion's turns. Nothing was sent")
    return turn


def _send(event: Event, turn: str, runner: Any, publish: Optional[Callable[[Any], None]],
          publish_act: Optional[Callable[[Sequence[Any]], None]], sleep: Callable[[float], None]) -> tuple[Optional[str], str]:
    """(what to say when the row was not seen in time, else None; the act's line)"""
    from orion.dig import look as lk

    (publish or _publish)(event)
    table = "memory_hold_event" if isinstance(event, MemoryHoldV1) else "memory_mark_void"
    check = f"SELECT row_to_json(x) FROM (SELECT event_id FROM {table} WHERE event_id = '{event.event_id}') x"
    stored, waited, unread = False, 0.0, ""
    for at in CONFIRM_AT_SEC:
        sleep(at - waited)
        waited = at
        try:
            found, unread = _rows(runner, check), ""
        except (HoldError, OSError, subprocess.SubprocessError) as exc:  # it is sent: a failed look must still close the act
            found, unread = [], str(exc)[:200]
        if found:
            stored = True
            break
    act_line = lk._publish_into({}, lambda: hold_act_events(event, session_id=turn, stored=stored), publish_act or lk._publish_bus)
    look = "fading" if isinstance(event, MemoryHoldV1) else "marks"
    if unread:
        return (f"sent, and it could NOT be checked whether it was stored: the look failed ({unread}). It may well count. "
                f"Check with: python -P -m orion.dig {look}"), act_line
    return None if stored else f"sent, and NOT seen in the table after {waited:g} s. Check with: python -P -m orion.dig {look}", act_line


def run_hold(action: str, args: Sequence[str], runner: Any, *, publish: Optional[Callable[[MemoryHoldV1], None]] = None,
             publish_act: Optional[Callable[[Sequence[Any]], None]] = None, now: Optional[datetime] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], str]:
    ref, because = parse(args)
    turn = _my_turn("a hold")
    now = now or datetime.now(timezone.utc)
    mine = [m for m in _memories(runner, now) if m["ref"] == ref]
    if not mine and ref.startswith("episode_memory:"):
        raise HoldError(f"no live memory {ref}")
    if not mine:
        raise HoldError("only memories of episodes can be held for now; facts about people are always asked for by name")
    m = mine[0]
    if action == "release" and not m["held"]:
        raise HoldError(f"{ref} is not held")
    if action == "hold" and m["held"] and m["near"] <= m["kept"] + 0.005:  # nearer since (a reply used it): holding again keeps that
        raise HoldError(f"{ref} is already held at {round(100 * m['kept'])} of 100, because: {m['because']}")
    event = MemoryHoldV1(event_id=f"memhold_{uuid.uuid4().hex[:12]}", memory_ref=ref, action=action, because=because, at=now,
                         turn_corr=turn[:128])
    missing, act_line = _send(event, turn, runner, publish, publish_act, sleep)
    if missing:
        return [missing, act_line], event.model_dump_json()
    return [("held" if action == "hold" else "let go") + f": {_line(mine[0])[2:]}", f"because: {because}",
            "Recall records what this does to the order. It changes the order in your prompt once marks are switched on "
            "(RECALL_LIVED_MEMORY_MARKS_STEER).", act_line], event.model_dump_json()


def _marks(runner: Any) -> list[dict[str, Any]]:
    """Newest reply first, each with the memory's own words. ``voided``: Orion said it is false."""
    rows = sorted(_rows(runner, ALL_MARKS_SQL), key=lambda r: (_when(r["at"]), r["memory_ref"]), reverse=True)
    refs = sorted({r["memory_ref"] for r in rows if MEMORY_REF_RE.fullmatch(r["memory_ref"])})
    texts = {}
    if refs:
        sql = TEXTS_SQL.replace("%(refs)s", "ARRAY[" + ", ".join(f"'{r}'" for r in refs) + "]::text[]")
        texts = {r["ref"]: r["text"] for r in _rows(runner, f"SELECT row_to_json(x) FROM ({sql}) x")}
    return [{**r, "voided": r["last"] == "void", "text": " ".join(str(texts.get(r["memory_ref"]) or f"[TEXT NOT READABLE: {r['memory_ref']}]").split())} for r in rows]


def _mark_line(m: dict[str, Any]) -> str:
    text = m["text"] if len(m["text"]) <= TEXT_CHARS else m["text"][: TEXT_CHARS - 1].rstrip() + "…"
    out = f" You said this one is false: {m['because']}" if m["voided"] else ""
    if m["voided"] and m.get("older_reader"):
        out += " (Said before a newer reading made the same mark. It still stands; --undo takes it back.)"
    if m["voided"] and m.get("known_turn") is False:
        out += " (No turn of yours with this id is on record. If these are not your words, --undo.)"
    return f"- {str(m['at'])[:10]} reply {m['output_ref'].split(':', 1)[1]} used [{m['memory_ref']}] {text} It said: \"{m['quote']}\"{out}"


def cmd_marks(args: Sequence[str], runner: Any) -> tuple[list[str], str]:
    """Which replies a reader says used which memory."""
    rows = _marks(runner)
    words = [w.casefold().strip("[]") for w in " ".join(args).split()]
    rows = [m for m in rows if all(w in f"{m['memory_ref']} {m['output_ref']} {m['text']} {m['quote']}".casefold() for w in words)]
    out = sum(m["voided"] for m in rows)
    lines = [f"marks: {len(rows)}, of which you said {out} are false" + (f", with the words {' '.join(args)!r}" if words else "") + ".",
             "A small model read the reply afterwards and says it used the memory. It can be wrong."
             + (f" Marks can not change what you are given yet. Missing: {', '.join(lacking)}." if (lacking := steering.missing()) else "")]
    lines += [_mark_line(m) for m in rows[:SHOWN]]
    if rows:
        lines.append('one is false: python -P -m orion.dig unmark <memory id> --reply <reply id> --because "<why>"')
    return lines, "\n".join([*lines[:2], *(_mark_line(m) for m in rows)])


def parse_unmark(args: Sequence[str]) -> tuple[str, str, Optional[str], str]:
    """(action, memory ref, output ref or None, because). The reason is the one argument after --because, so a flag named inside its
    quotes is only words. The flags may stand before or after it; an unquoted reason is refused, never guessed at."""
    action, reply, because, head = "void", None, None, []
    rest = list(args)
    while rest:
        a = rest.pop(0)
        if a == "--undo":
            action = "restore"
        elif a == "--because" and because is None and rest and rest[0].strip() and rest[0] not in ("--undo", "--reply"):
            because = rest.pop(0).strip()
        elif a == "--reply" and reply is None and rest and not rest[0].startswith("--"):
            reply = "chat_history_log:" + rest.pop(0).removeprefix("chat_history_log:")
        elif a.startswith("--"):
            raise HoldError(UNMARK_USAGE)
        else:
            head.append(a)
    if because is None:
        raise HoldError(f"say why, in your words. {UNMARK_USAGE}")
    if len(head) != 1:
        raise HoldError(f"put the reason in quotes. {UNMARK_USAGE}")
    return action, _memory_ref(head[0]), reply, because


def run_unmark(args: Sequence[str], runner: Any, *, publish: Optional[Callable[[MemoryMarkVoidV1], None]] = None,
               publish_act: Optional[Callable[[Sequence[Any]], None]] = None, now: Optional[datetime] = None,
               sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], str]:
    """One mark, never all of a memory's: each reply is its own claim."""
    action, ref, reply, because = parse_unmark(args)
    turn = _my_turn("saying a mark is false")
    of_memory = [m for m in _marks(runner) if m["memory_ref"] == ref and reply in (None, m["output_ref"])]
    if not of_memory:
        raise HoldError(f"no mark of {ref}" + (f" by reply {reply.split(':', 1)[1]}" if reply else ""))
    can = [m for m in of_memory if m["voided"] == (action == "restore")]
    if not can:
        raise HoldError(f"{ref}: " + ("no mark of it was voided, so there is nothing to undo" if action == "restore" else
                                    f"you already said this is false. It is stored ({of_memory[0]['said_id']}, {of_memory[0]['said_at']}) and it counts, "
                                    "also if its act was closed as not produced: then the row came after the act closed"))
    if len(can) > 1:
        raise HoldError(f"{len(can)} replies are marked as using {ref}; name one with --reply: " + ", ".join(m["output_ref"].split(":", 1)[1] for m in can[:SHOWN]))
    event = MemoryMarkVoidV1(event_id=f"memvoid_{uuid.uuid4().hex[:12]}", output_ref=can[0]["output_ref"], memory_ref=ref, action=action,
                             because=because, at=now or datetime.now(timezone.utc), turn_corr=turn[:128])
    missing, act_line = _send(event, turn, runner, publish, publish_act, sleep)
    if missing:
        return [missing, act_line], event.model_dump_json()
    return [("taken out" if action == "void" else "put back") + f": {_mark_line({**can[0], 'voided': False})[2:]}", f"because: {because}",
            "It no longer counts for how near the memory is." if action == "void" else "It counts again for how near the memory is.",
            act_line], event.model_dump_json()


__all__ = ["ACTOR", "HoldError", "cmd_fading", "cmd_marks", "hold_act_events", "parse", "parse_unmark", "run_hold", "run_unmark"]
