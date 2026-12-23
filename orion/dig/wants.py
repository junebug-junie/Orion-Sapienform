"""`dig want` / `dig wants`: Orion's wants, in Orion's own words, traceable to the turn they were said in.

Spec: docs/superpowers/specs/2026-12-09-orions-wants-design.md (issue #4693).

Orion authors every want. Nothing here reads a chat and extracts one. Writes publish
``OrionWantEventV1`` on ``orion:dig:want``; orion-sql-writer appends ``orion_want_event``
(insert-only). Reads go through ReadOnlyPsql (orion_readonly, READ ONLY transaction).

* ``want "<words>" --because "<why>"``: a new want (event ``spoke``).
* ``want change <id> "<words>" --because "<why>"``: new words for the same want (``changed``; the old words stay).
* ``want drop <id> --because "<why>"``: no longer wanted (``dropped``; the history stays).
* ``want <id>``: the want, its history, and the origin turn: what was said to Orion and what Orion replied
  (``chat_history_log`` by correlation id), or the run's workflow when the turn was not a chat.
* ``wants``: active wants, newest first. ``wants <words>``: every want (active or dropped) whose words or
  reasons hold all of those words, so a later turn can find "that thing you wanted".

A write needs the turn's id (``ORION_TURN_CORRELATION_ID``, set by the harness for the turn's Bash). Outside a
turn it refuses: a want with no origin turn could not be traced, and a builder's smoke run must not write one.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol
from uuid import uuid4

from orion.schemas.orion_want import (
    MAX_ALSO_SUPERSEDES,
    MAX_BECAUSE_CHARS,
    MAX_WORDS_CHARS,
    ORION_WANT_CHANNEL,
    ORION_WANT_KIND,
    WANT_ID_RE,
    OrionWantEventV1,
    new_want_id,
)

TURN_ENV = "ORION_TURN_CORRELATION_ID"
GRANT_HINT = "scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql"
PUBLISH_TIMEOUT_SEC = 30.0
CLOSE_TIMEOUT_SEC = 3.0
MIRROR_RETRY_AT_SEC = (0.0, 0.4, 0.8, 1.6, 3.2)
MAX_LIST = 50
QUOTE_CHARS = 600
SEARCH_WORD_RE = re.compile(r"[\w'’-]+", re.UNICODE)
MAX_SEARCH_WORDS = 6
CORR_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,127}")

USAGE = (
    'usage: want "<your words>" --because "<why>"\n'
    '       want change <want_id> "<new words>" --because "<why>"\n'
    '       want drop <want_id> --because "<why>"\n'
    "       want <want_id>\n"
    "       wants [<words>]"
)

_EVENT_COLS = ("event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id, also_supersedes, "
               "stored_at")


def _superseded(alias: str) -> str:
    """SQL: some later event of the same want ends this one, by its supersedes_event_id or its also_supersedes."""
    return (f"EXISTS (SELECT 1 FROM orion_want_event s WHERE s.want_id = {alias}.want_id AND "
            f"(s.supersedes_event_id = {alias}.event_id OR {alias}.event_id = ANY (s.also_supersedes)))")


# The head of a want: its event no other event supersedes. When two writes raced onto the same event, a drop
# wins over a change (a later change must not silently undo a drop), then the one Postgres stored last
# (stored_at, the database clock at insert), never the writing turn's own clock (at). fold_wants uses the same rule.
_HEADS = f"""
heads AS (
  SELECT DISTINCT ON (e.want_id) {', '.join('e.' + c.strip() for c in _EVENT_COLS.split(','))}
    FROM orion_want_event e
   ORDER BY e.want_id,
            (NOT {_superseded('e')}) DESC,
            (e.status = 'dropped') DESC, e.stored_at DESC, e.at DESC, e.event_id DESC
),
tips AS (
  -- Every head of every want: more than one means two turns answered the same version (a raced want).
  SELECT t.want_id, t.event_id, t.action, t.words, t.status FROM orion_want_event t WHERE NOT {_superseded('t')}
),
origins AS (
  SELECT DISTINCT ON (want_id) want_id, at AS first_at, turn_corr AS origin_corr
    FROM orion_want_event WHERE action = 'spoke' ORDER BY want_id, at
)"""


class WantError(ValueError):
    pass


class PsqlRunner(Protocol):
    def run(self, sql: str, flags: list[str]) -> tuple[str, int]: ...


PublishFn = Callable[[OrionWantEventV1], None]


# --- parsing -----------------------------------------------------------------------------------

def _split_because(tokens: list[str], usage: str) -> tuple[str, str]:
    """Words before the first ``--because``, the reason after it. Both required."""
    if "--because" not in tokens:
        raise WantError(f"--because is required (why, in your words).\n{usage}")
    cut = tokens.index("--because")
    words = " ".join(tokens[:cut]).strip()
    because = " ".join(tokens[cut + 1:]).strip()
    if not because:
        raise WantError(f"--because needs a reason after it.\n{usage}")
    return words, because


def check_want_id(value: str) -> str:
    v = str(value or "").strip()
    if not WANT_ID_RE.fullmatch(v):
        raise WantError(f"want id must look like want_<12 hex> (from `dig wants`), got {value!r}")
    return v


def parse_want(args: list[str]) -> tuple[str, dict[str, str]]:
    """``want`` arguments -> (show|write|change|drop, fields)."""
    if not args:
        raise WantError(USAGE)
    if len(args) == 1 and WANT_ID_RE.fullmatch(args[0].strip()):
        return "show", {"want_id": args[0].strip()}
    if args[0] == "change":
        if len(args) < 2:
            raise WantError(USAGE)
        want_id = check_want_id(args[1])
        words, because = _split_because(args[2:], USAGE)
        if not words:
            raise WantError(f"want change needs the new words.\n{USAGE}")
        return "change", {"want_id": want_id, "words": words, "because": because}
    if args[0] == "drop":
        if len(args) < 2:
            raise WantError(USAGE)
        want_id = check_want_id(args[1])
        words, because = _split_because(args[2:], USAGE)
        if words:
            raise WantError(f"want drop takes only an id and --because.\n{USAGE}")
        return "drop", {"want_id": want_id, "because": because}
    words, because = _split_because(args, USAGE)
    if not words:
        raise WantError(f"say the want in your words before --because.\n{USAGE}")
    return "write", {"words": words, "because": because}


def search_words(args: list[str]) -> list[str]:
    """Plain words to match (letters, digits, ' and -), at most MAX_SEARCH_WORDS. Nothing else reaches SQL."""
    found: list[str] = []
    for tok in SEARCH_WORD_RE.findall(" ".join(args)):
        if tok.lower() not in (w.lower() for w in found):
            found.append(tok)
    return found[:MAX_SEARCH_WORDS]


# --- SQL ---------------------------------------------------------------------------------------

def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _has(column: str, word: str) -> str:
    """Case-blind substring test with no wildcard or escape: ReadOnlyPsql refuses any backslash in SQL."""
    return f"strpos(lower({column}), lower({_lit(word)})) > 0"


def list_sql(words: Optional[list[str]] = None) -> str:
    """Active wants (no words), or every want whose any version's words or reason holds all words."""
    if words:
        conds = " AND ".join(
            f"EXISTS (SELECT 1 FROM orion_want_event x WHERE x.want_id = h.want_id "
            f"AND ({_has('x.words', w)} OR {_has('x.because', w)}))" for w in words)
    else:
        # A raced want is listed even when the head shown is a drop: its other head may be active.
        conds = "(h.status = 'active' OR (SELECT count(*) FROM tips x WHERE x.want_id = h.want_id) > 1)"
    return f"""WITH {_HEADS.strip()}
SELECT row_to_json(t) FROM (
  SELECT h.event_id, h.want_id, h.action, h.words, h.because, h.status, h.at, o.first_at, o.origin_corr,
         (SELECT count(*) FROM orion_want_event x WHERE x.want_id = h.want_id) AS n_events,
         (SELECT count(*) FROM tips x WHERE x.want_id = h.want_id) AS n_heads,
         EXISTS (SELECT 1 FROM chat_history_log c WHERE o.origin_corr <> '' AND (c.correlation_id = o.origin_corr OR c.reply_turn_id = o.origin_corr))
           AS origin_chat,
         (SELECT t.workflow FROM harness_turn_trace t WHERE o.origin_corr <> '' AND t.correlation_id = o.origin_corr
           ORDER BY t.created_at DESC LIMIT 1) AS origin_workflow
    FROM heads h LEFT JOIN origins o USING (want_id)
   WHERE {conds}
   ORDER BY o.first_at DESC NULLS LAST, h.want_id
   LIMIT {MAX_LIST}
) t"""


def active_sql() -> str:
    """Every active want's words, no limit (the same-want check must see them all, not the newest MAX_LIST)."""
    return f"""WITH {_HEADS.strip()}
SELECT row_to_json(t) FROM (
  SELECT h.want_id, h.words, h.status, o.first_at FROM heads h LEFT JOIN origins o USING (want_id)
   WHERE h.status = 'active'
) t"""


def active_counts_sql() -> str:
    """Two numbers over every want (the card list itself is capped): ``active`` (by the head shown) and ``raced``
    (wants with more than one head). Plain columns, so asyncpg's fetchrow and psql both read it."""
    return (f"WITH {_HEADS.strip()}\nSELECT count(*) FILTER (WHERE h.status = 'active') AS active, "
            "count(*) FILTER (WHERE (SELECT count(*) FROM tips x WHERE x.want_id = h.want_id) > 1) AS raced "
            "FROM heads h")


def head_sql(want_id: str) -> str:
    wid = check_want_id(want_id)
    return f"""WITH {_HEADS.strip()}
SELECT row_to_json(t) FROM (
  SELECT h.*, (SELECT count(*) FROM tips x WHERE x.want_id = h.want_id) AS n_heads,
         (SELECT coalesce(json_agg(json_build_object('event_id', x.event_id, 'action', x.action, 'words', x.words,
                                                     'status', x.status) ORDER BY x.event_id), '[]'::json)
            FROM tips x WHERE x.want_id = h.want_id AND x.event_id <> h.event_id) AS other_heads
    FROM heads h WHERE h.want_id = {_lit(wid)}) t"""


def event_sql(event_id: str) -> str:
    return f"SELECT row_to_json(t) FROM (SELECT {_EVENT_COLS} FROM orion_want_event WHERE event_id = {_lit(event_id)}) t"


def show_sql(want_id: str) -> str:
    """Every event of one want, oldest first, each with the turn it ran in: the chat row (what was said, what
    Orion replied) when it was a chat turn, else the run's workflow from harness_turn_trace."""
    wid = check_want_id(want_id)
    return f"""SELECT row_to_json(t) FROM (
  SELECT e.event_id, e.want_id, e.action, e.words, e.because, e.status, e.at, e.turn_corr, e.supersedes_event_id,
         e.also_supersedes, e.stored_at, c.session_id, c.created_at AS chat_at, left(c.prompt, 4000) AS prompt, left(c.response, 4000) AS response,
         h.workflow, h.created_at AS trace_at
    FROM orion_want_event e
    LEFT JOIN LATERAL (SELECT session_id, created_at, prompt, response FROM chat_history_log c
                        WHERE e.turn_corr <> '' AND (c.correlation_id = e.turn_corr OR c.reply_turn_id = e.turn_corr)
                        ORDER BY created_at DESC LIMIT 1) c ON true
    LEFT JOIN LATERAL (SELECT workflow, created_at FROM harness_turn_trace
                        WHERE e.turn_corr <> '' AND correlation_id = e.turn_corr
                        ORDER BY created_at DESC LIMIT 1) h ON true
   WHERE e.want_id = {_lit(wid)}
   ORDER BY e.at, e.event_id
) t"""


def psql_rows(runner: PsqlRunner, sql: str) -> list[dict[str, Any]]:
    """row_to_json lines (newline-safe for Orion's multi-line words). A denied table names its grant."""
    out, code = runner.run(sql, ["-q", "-At"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        if "orion_want_event" in out and ("permission denied" in out or "does not exist" in out):
            msg = f"{msg} (the wants table or its read grant is not in place yet: {GRANT_HINT})"
        raise WantError(msg)
    rows: list[dict[str, Any]] = []
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            rows.append(json.loads(ln))
    return rows


# --- time and text -----------------------------------------------------------------------------

def _dt(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        d = value
    else:
        try:
            d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    # chat_history_log.created_at is timestamp without time zone holding UTC.
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def stamp(value: Any) -> str:
    d = _dt(value)
    return d.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ") if d else "?"


def age(value: Any, now: datetime) -> str:
    d = _dt(value)
    if d is None:
        return "?"
    secs = max(0, int((now - d).total_seconds()))
    if secs < 3600:
        return f"{secs // 60}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"


def clip_words(text: Any, limit: int) -> str:
    """At most `limit` characters. A cut ends at a sentence end when one falls in the last 40%, else at a word
    end, then "…": a reader never gets half a word. Only a single word longer than half the limit is cut inside."""
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    cut = s[: max(1, limit - 1)]
    ends = [cut.rfind(p) for p in (". ", "! ", "? ")]
    end = max(ends)
    if end >= int(limit * 0.6):
        return cut[: end + 1] + "…"
    space = cut.rfind(" ")
    if space >= limit // 2:
        return cut[:space].rstrip(" ,;:-—") + "…"
    return cut + "…"


def quote(text: Any, limit: int = QUOTE_CHARS) -> str:
    return clip_words(text, limit)


def origin_kind(e: dict[str, Any]) -> str:
    """'chat' when the turn has a chat row (said to a person), 'run' when it was a background run, else 'unknown'."""
    if e.get("origin_chat") or e.get("session_id") or e.get("prompt") or e.get("response"):
        return "chat"
    if e.get("workflow") or e.get("origin_workflow"):
        return "run"
    return "unknown"


# --- writes ------------------------------------------------------------------------------------

def turn_correlation_id() -> str:
    """The turn's id as the harness gave it: the env var, else the correlation header the motor sets on every
    model call (orion.dig.look.turn_id, same fallback). Not validated here; _require_turn refuses a bad one."""
    from orion.dig.look import turn_id

    return (turn_id() or "").strip()


def same_words(a: Any, b: Any) -> bool:
    """One rule for "the same want": spacing and case do not count."""
    return " ".join(str(a or "").split()).casefold() == " ".join(str(b or "").split()).casefold()


def _publish_bus(event: OrionWantEventV1) -> None:
    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    url = os.environ.get("ORION_BUS_URL")
    if not url:
        raise WantError("ORION_BUS_URL is unset; the want was not saved")

    async def go() -> None:
        bus = OrionBusAsync(url=url)
        try:
            # The timeout covers connect + publish only: a slow close after a good publish must not read as
            # "not saved" (Orion would say it again and keep two).
            async def send() -> None:
                await bus.connect()
                envelope = BaseEnvelope(kind=ORION_WANT_KIND, source=ServiceRef(name="orion-harness-governor"),
                                        correlation_id=uuid4(), payload=event.model_dump(mode="json"))
                await bus.publish(ORION_WANT_CHANNEL, envelope)

            await asyncio.wait_for(send(), timeout=PUBLISH_TIMEOUT_SEC)
        finally:
            try:
                await asyncio.wait_for(bus.close(), timeout=CLOSE_TIMEOUT_SEC)
            except Exception:  # noqa: BLE001 - the publish already happened or already failed
                pass

    asyncio.run(go())


def _confirm(runner: PsqlRunner, event_id: str, sleep: Callable[[float], None]) -> bool:
    """Bus publish is not the mirror landing: read the row back briefly (sql-writer lag is usually < 1.5 s)."""
    start = time.monotonic()
    for at_sec in MIRROR_RETRY_AT_SEC:
        wait = at_sec - (time.monotonic() - start)
        if wait > 0:
            sleep(wait)
        try:
            if psql_rows(runner, event_sql(event_id)):
                return True
        except WantError:
            pass
    return False


def _check_text(words: str, because: str) -> None:
    if len(words) > MAX_WORDS_CHARS:
        raise WantError(f"a want is at most {MAX_WORDS_CHARS} characters ({len(words)} given); say it shorter")
    if len(because) > MAX_BECAUSE_CHARS:
        raise WantError(f"--because is at most {MAX_BECAUSE_CHARS} characters ({len(because)} given)")


def _require_turn(turn_corr: Optional[str]) -> str:
    corr = turn_corr if turn_corr is not None else turn_correlation_id()
    if not corr:
        raise WantError(f"no turn id ({TURN_ENV} is unset): a want is saved from inside a turn, so it can be "
                        "traced to what was said. Not saved.")
    if not CORR_RE.fullmatch(corr):
        # Refused, never cut: a shortened id would no longer join to the chat it came from.
        raise WantError(f"the turn id {quote(corr, 60)!r} is not a turn id this command can trace. Not saved.")
    return corr


def _save(event: OrionWantEventV1, runner: PsqlRunner, publish: Optional[PublishFn],
          sleep: Callable[[float], None]) -> tuple[bool, dict[str, Any]]:
    try:
        (publish or _publish_bus)(event)
    except Exception as exc:  # noqa: BLE001 - a bus error must reach Orion as words, not a traceback
        # A timeout can hit after the bus took the event: look for the row before saying "not saved".
        if not _confirm(runner, event.event_id, sleep):
            why = " ".join(str(exc).split())[:200] or type(exc).__name__
            raise WantError(f"the bus did not take the want ({why}). It may still land: check `dig wants` "
                            "before you say it again.") from exc
        confirmed = True
    else:
        confirmed = _confirm(runner, event.event_id, sleep)
    body = event.model_dump(mode="json")
    body["mirror_confirmed"] = confirmed
    return confirmed, body


def _unconfirmed(confirmed: bool) -> list[str]:
    if confirmed:
        return []
    return ["UNCONFIRMED: published, but the Postgres row did not appear yet (sql-writer may lag, or the "
            f"table/grant is not in place: {GRANT_HINT}). Check with `dig wants` later."]


def cmd_write(words: str, because: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
              now: Optional[datetime] = None, turn_corr: Optional[str] = None,
              sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text(words, because)
    corr = _require_turn(turn_corr)
    note = ""
    try:
        same = [r for r in psql_rows(runner, active_sql()) if same_words(r.get("words"), words)]
    except WantError as exc:
        same, note = [], f"(could not check for the same want already active: {exc})"
    if same:
        raise WantError(f"you already hold this want as {same[0]['want_id']} (since {stamp(same[0].get('first_at'))}). "
                        "Not saved again.")
    event = OrionWantEventV1(want_id=new_want_id(), action="spoke", words=words, because=because, status="active",
                             at=now or datetime.now(timezone.utc), turn_corr=corr)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"saved {event.want_id}: \"{quote(words, 200)}\"",
             f"from turn {corr}; read it back any time: python -P -m orion.dig want {event.want_id}"]
    if note:
        lines.append(note)
    return lines + _unconfirmed(confirmed), body


def _list_value(v: Any) -> list[Any]:
    """A JSON list, or Postgres's text form of an array ('{a,b}'), as a list."""
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
        return [x for x in v[1:-1].split(",") if x]
    return []


def _other_head_ids(head: dict[str, Any]) -> list[str]:
    """The ids of a raced want's other heads (empty for a want with one head)."""
    return [str(o.get("event_id")) for o in _list_value(head.get("other_heads")) if isinstance(o, dict)
            and o.get("event_id")]


def _settled_ids(head: dict[str, Any]) -> list[str]:
    """The other heads one event may end (at most MAX_ALSO_SUPERSEDES; a later settle ends the rest)."""
    return _other_head_ids(head)[:MAX_ALSO_SUPERSEDES]


def _settled(others: list[str], head: dict[str, Any], runner: PsqlRunner, want_id: str, confirmed: bool) -> list[str]:
    """What a settling write did, read back: another turn can settle (or change) the same want at once."""
    if not others:
        return []
    lines = [f"this settles a race: it also ends {len(others)} other head(s) ({', '.join(others)}); every version "
             "stays in its history"]
    if confirmed:
        try:
            n = int(psql_rows(runner, head_sql(want_id))[0].get("n_heads") or 1)
        except (WantError, IndexError, TypeError, ValueError):
            n = 0
        if n == 1:
            lines.append("read back: the want has one head again")
        elif n > 1:
            lines.append(f"read back: the want still has {n} heads (another turn wrote at the same time, or there "
                         f"were more than {MAX_ALSO_SUPERSEDES} to end); dig want {want_id} shows them; settle again")
    return lines


def _head(runner: PsqlRunner, want_id: str) -> dict[str, Any]:
    rows = psql_rows(runner, head_sql(want_id))
    if not rows:
        raise WantError(f"no want {want_id} (`dig wants` lists them; `dig wants <words>` finds dropped ones)")
    return rows[0]


def cmd_change(want_id: str, words: str, because: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
               now: Optional[datetime] = None, turn_corr: Optional[str] = None,
               sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text(words, because)
    corr = _require_turn(turn_corr)
    head = _head(runner, want_id)
    others = _settled_ids(head)
    if not others and head.get("status") != "active":
        raise WantError(f"{want_id} was dropped ({stamp(head.get('at'))}); say it again as a new want if you want it again")
    if not others and same_words(head.get("words"), words):
        raise WantError(f"{want_id} already says that. Not changed.")
    event = OrionWantEventV1(want_id=want_id, action="changed", words=words, because=because, status="active",
                             at=now or datetime.now(timezone.utc), turn_corr=corr,
                             supersedes_event_id=str(head["event_id"]), also_supersedes=others)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"changed {want_id}: \"{quote(words, 200)}\"",
             f"was: \"{quote(head.get('words'), 200)}\" (kept in its history)"]
    if head.get("status") != "active":
        lines.append(f"this also undoes the drop of {stamp(head.get('at'))}: the want is active again")
    return lines + _settled(others, head, runner, want_id, confirmed) + _unconfirmed(confirmed), body


def cmd_drop(want_id: str, because: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text("", because)
    corr = _require_turn(turn_corr)
    head = _head(runner, want_id)
    others = _settled_ids(head)
    if not others and head.get("status") != "active":
        raise WantError(f"{want_id} is already dropped ({stamp(head.get('at'))})")
    event = OrionWantEventV1(want_id=want_id, action="dropped", words=str(head.get("words") or ""), because=because,
                             status="dropped", at=now or datetime.now(timezone.utc), turn_corr=corr,
                             supersedes_event_id=str(head["event_id"]), also_supersedes=others)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"dropped {want_id}: \"{quote(head.get('words'), 200)}\" (its history stays; `dig want {want_id}`)"]
    return lines + _settled(others, head, runner, want_id, confirmed) + _unconfirmed(confirmed), body


# --- reads -------------------------------------------------------------------------------------

def render_list(rows: list[dict[str, Any]], *, words: Optional[list[str]], now: datetime) -> list[str]:
    if words:
        head = (f"{len(rows)} want(s) holding {' '.join(words)!r} (active and dropped)" if rows
                else f"no want holds {' '.join(words)!r} (active or dropped)")
    else:
        head = f"{len(rows)} active want(s), newest first" if rows else "no active wants saved yet"
    raced = sum(1 for r in rows if int(r.get("n_heads") or 1) > 1)
    if raced and not words:
        head = head.replace(" active want(s)", " active or raced want(s)", 1)
    if raced:
        head += f"; {raced} of them raced (more than one head)"
    lines = [head]
    for r in rows:
        changed = int(r.get("n_events") or 1) - 1
        extra = [r.get("status") or "?"] if words or r.get("status") != "active" else []
        if changed:
            extra.append(f"{changed} change(s)" if r.get("status") == "active" else f"{changed} later event(s)")
        if int(r.get("n_heads") or 1) > 1:
            extra.append(f"{int(r['n_heads'])} heads: raced, open it to settle")
        tail = f" ({', '.join(extra)})" if extra else ""
        kind = origin_kind(r)
        where = ("in chat" if kind == "chat" else f"in a {r.get('origin_workflow')} run" if kind == "run"
                 else "turn not found")
        lines.append(f"{r.get('want_id')}  said {age(r.get('first_at'), now)} {where}  "
                     f"\"{quote(r.get('words'), 160)}\"{tail}")
    if rows:
        lines.append("open one (its history and the chat it came from): python -P -m orion.dig want <want_id>")
    return lines


def cmd_list(args: list[str], runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    words = search_words(args) if args else None
    if args and not words:
        raise WantError("wants <words>: give plain words to look for")
    rows = psql_rows(runner, list_sql(words))
    return render_list(rows, words=words, now=now or datetime.now(timezone.utc)), {"words": words, "wants": rows}


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _event_key(e: dict[str, Any]) -> tuple[datetime, str]:
    return (_dt(e.get("at")) or _EPOCH, str(e.get("event_id") or ""))


def _head_key(e: dict[str, Any]) -> tuple[bool, datetime, datetime, str]:
    """Same order as _HEADS: a drop first, then the last one Postgres stored, then the turn's clock."""
    return (e.get("status") == "dropped", _dt(e.get("stored_at")) or _EPOCH, _dt(e.get("at")) or _EPOCH,
            str(e.get("event_id") or ""))


def fold_wants(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Events (any order, any wants) -> one dict per want, newest-said first: ``current`` (the head: the event
    nothing supersedes, newest when two changes raced), ``origin`` (the spoke event: where it was said), and
    ``history`` (every event, oldest first). Pure; dig `want <id>` and Hub's card both use it."""
    by_want: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        if e.get("want_id"):
            by_want.setdefault(str(e["want_id"]), []).append(e)
    out: list[dict[str, Any]] = []
    for want_id, evs in by_want.items():
        evs = sorted(evs, key=_event_key)
        superseded = {e.get("supersedes_event_id") for e in evs if e.get("supersedes_event_id")}
        superseded |= {str(x) for e in evs for x in _list_value(e.get("also_supersedes"))}
        heads = [e for e in evs if e.get("event_id") not in superseded] or evs
        cur = max(heads, key=_head_key)
        origin = next((e for e in evs if e.get("action") == "spoke"), evs[0])
        others = [e for e in sorted(heads, key=_head_key, reverse=True) if e is not cur]
        out.append({"want_id": want_id, "current": cur, "origin": origin, "history": evs, "heads": len(heads),
                    "other_heads": others})
    out.sort(key=lambda w: (_event_key(w["origin"])), reverse=True)
    return out


def render_show(want_id: str, events: list[dict[str, Any]], *, now: datetime) -> list[str]:
    folded = [w for w in fold_wants(events) if w["want_id"] == want_id]
    if not folded:
        raise WantError(f"no want {want_id} (`dig wants` lists them; `dig wants <words>` finds dropped ones)")
    cur, first, events = folded[0]["current"], folded[0]["origin"], folded[0]["history"]
    lines = [f"{want_id} {cur.get('status')}, said {stamp(first.get('at'))} ({age(first.get('at'), now)})",
             f"now: \"{quote(cur.get('words'))}\"",
             f"because: \"{quote(cur.get('because'))}\""]
    others = folded[0].get("other_heads") or []
    if others:
        # Two turns answered the same version at once. Say so; never show one branch as if it were the only one.
        lines.append(f"this want has {len(others) + 1} heads: {len(others) + 1} writes answered the same earlier "
                     "version. Shown as now: the drop if there is one, else the one Postgres stored last.")
        for o in others:
            lines.append(f"  other head: {o.get('action')} \"{quote(o.get('words'), 200)}\" ({o.get('event_id')}, "
                         f"{stamp(o.get('at'))})")
        lines.append(f"  to settle it: python -P -m orion.dig want change {want_id} \"<words>\" --because \"<why>\" "
                     f"(or: want drop {want_id} --because \"<why>\") writes one version that ends all "
                     f"{len(others) + 1} heads; both work even when the head shown is a drop")
    lines.append("history (oldest first):")
    for e in events:
        lines.append(f"  {stamp(e.get('at'))} {e.get('action')}: \"{quote(e.get('words'), 200)}\" "
                     f"because \"{quote(e.get('because'), 160)}\" (turn {e.get('turn_corr') or 'none'})")
    corr = first.get("turn_corr") or ""
    lines.append(f"where it was said (turn {corr or 'none'}):")
    if origin_kind(first) == "chat":
        lines.append(f"  said to a person, in chat {first.get('session_id') or '?'} at {stamp(first.get('chat_at'))}")
        lines.append(f"  said to you: \"{quote(first.get('prompt'))}\"" if str(first.get("prompt") or "").strip()
                     else "  you spoke first (no message before it)")
        lines.append(f"  you replied: \"{quote(first.get('response'))}\"")
        if first.get("session_id"):
            lines.append(f"  that chat's tool steps: python -P -m orion.dig turn-steps {first.get('session_id')}")
    elif first.get("workflow"):
        lines.append(f"  said in a background run, not to a person: a {first.get('workflow')} run at "
                     f"{stamp(first.get('trace_at'))} (it has no chat row)")
    else:
        lines.append("  no chat row or run trace found for that turn (it may not be mirrored yet)")
    return lines


def cmd_show(want_id: str, runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    wid = check_want_id(want_id)
    events = psql_rows(runner, show_sql(wid))
    return render_show(wid, events, now=now or datetime.now(timezone.utc)), {"want_id": wid, "events": events}


def run_want(args: list[str], runner: PsqlRunner, **kwargs: Any) -> tuple[str, list[str], dict[str, Any]]:
    """``want ...`` -> (slug, lines, full result)."""
    cmd, f = parse_want(args)
    if cmd == "show":
        lines, full = cmd_show(f["want_id"], runner, now=kwargs.get("now"))
        return f"want-{f['want_id']}", lines, full
    if cmd == "write":
        lines, full = cmd_write(f["words"], f["because"], runner, **kwargs)
    elif cmd == "change":
        lines, full = cmd_change(f["want_id"], f["words"], f["because"], runner, **kwargs)
    else:
        lines, full = cmd_drop(f["want_id"], f["because"], runner, **kwargs)
    return f"want-{cmd}-{full.get('want_id', 'new')}", lines, full
