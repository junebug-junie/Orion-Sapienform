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
* ``wants``: active wants, newest first. ``wants <words>``: every want (active, met or dropped) whose words or
  reasons hold all of those words, so a later turn can find "that thing you wanted".

The life of a want (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md): Orion holds at most MAX_HELD wants.

* ``want hold <id> --about <ref>... --because "<why>"``: hold it, and say what it is about (refs already on record).
  With no --about it is held too, and says that nothing can touch it.
* ``want rest <id>``, ``want met <id>``, ``want wait <id> --until <what>`` (each with --because).
* ``want refs <words>``: refs on record that hold those words. ``wants held``: the wants held now.
* ``want try <id> --expect "<what you expect>"`` before an act for the want, and ``want still-open <id>`` after it when it is
  not met, changed or dropped (each with --because).
* ``want about|not-about <touch_id>``: Orion's own word on one touch. The newest one counts. ``want about <want_id>
  <record_ref>`` links a record nothing had linked.

A need reaches for a want (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md):

* ``--for <need>[,<need>]`` on a new want or a hold: the needs Orion says it is for (WANT_NEEDS). ``--from-need <reach_id>``: the
  open need it answers, checked against orion_need_reach.
* ``wants --for <need>``: the active wants named for that need. ``want <id>`` starts with what the want began as when a need is part of
  its story.

None of these is sent until the live tables can take it (life_ready_sql), so nothing Orion says is lost to a missing column.
* ``want <id>`` prints the story of a want that was ever held, touched or tried (orion/wants/story.py). Each offer says in how many of
  Prime's thoughts it was shown (orion/wants/shown.py), and the needs the want is named for list the rises that made no offer
  (orion/wants/refusals.py).

A write needs the turn's id (``ORION_TURN_CORRELATION_ID``, set by the harness for the turn's Bash). Outside a
turn it refuses: a want with no origin turn could not be traced, and a builder's smoke run must not write one.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol
from uuid import uuid4

from orion.schemas.orion_someone import SOMEONE_REF, person_of_ref
from orion.schemas.orion_want import (
    ABOUT_REF_RE,
    HUB_REFS,
    MAX_ABOUT,
    MAX_ALSO_SUPERSEDES,
    MAX_BECAUSE_CHARS,
    MAX_HELD,
    MAX_WORDS_CHARS,
    REACH_ID_RE,
    ORION_WANT_CHANNEL,
    ORION_WANT_KIND,
    ORION_WANT_TOUCH_MARK_CHANNEL,
    ORION_WANT_TOUCH_MARK_KIND,
    TOUCH_ID_RE,
    UNKNOWN_PERSON_REF,
    WAIT_AT_PREFIX,
    WAIT_JUNIPER_CHAT,
    WAIT_NEXT_TOUCH,
    WANT_ID_RE,
    WANT_NEEDS,
    OrionWantEventV1,
    OrionWantTouchMarkV1,
    new_want_id,
)
from orion.wants.offers import same_fact, touch_id_for
from orion.wants.refusals import REFUSALS_SHOWN, refusal_text
from orion.wants.shown import offer_rows, shown_by_id, shown_sql
from orion.wants.story import (
    NOTHING_CAN_TOUCH,
    HeldWant,
    as_list as _list_value,
    as_time as _dt,
    StoryLine,
    began_as,
    fold_story,
    fold_wants,
    held_wants,
    last_moved,
    line_text,
    open_try,
    serves_in_force,
    stamp,
    unmarked_touches,
    wait_words,
)

TURN_ENV = "ORION_TURN_CORRELATION_ID"
WITH_YOU_HUB_ENV = "ORION_DIG_HUB_URL"
WITH_YOU_HUB_DEFAULT = "http://host.docker.internal:8080"


class _LiveWithYouHub:
    """GET Hub for a waiting with-you ask. Tests replace this object."""

    def get(self, url: str) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8"))
            except Exception:  # noqa: BLE001
                detail = {}
            return exc.code, detail if isinstance(detail, dict) else {}


_with_you_hub = _LiveWithYouHub()


WITH_YOU_UNCHECKED = (
    "Hub could not check whether a with-you ask is waiting. The want write went through."
)


def _with_you_waiting(want_id: str) -> Optional[dict[str, Any]]:
    """The waiting ask for this want, False when Hub says none, None when Hub or the table cannot be read."""
    hub = os.environ.get(WITH_YOU_HUB_ENV, WITH_YOU_HUB_DEFAULT).rstrip("/")
    try:
        status, payload = _with_you_hub.get(f"{hub}/api/with-you/for-want/{want_id}")
    except Exception:  # noqa: BLE001 -- Hub down: the want write goes through
        return None
    if status != 200 or not isinstance(payload, dict):
        return None
    # Switch off hides the pin. A waiting ask still blocks met/drop/change until withdraw.
    ask = payload.get("ask")
    if not ask:
        return False
    if str(ask.get("status") or "") != "waiting":
        return False
    return ask


def _refuse_waiting_with_you(want_id: str, verb: str) -> Optional[str]:
    ask = _with_you_waiting(want_id)
    if ask is None:
        return WITH_YOU_UNCHECKED
    if not isinstance(ask, dict):
        return None
    raise WantError(
        f"{want_id} has a with-you ask waiting ({ask.get('ask_id')}). "
        f"dig with-you withdraw {ask.get('ask_id')} first, then {verb}."
    )
GRANT_HINT = "scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql"
LIFE_HINT = ("services/orion-sql-db/manual_migration_orion_want_life_v1.sql, then "
             "scripts/sql/2026-12-24_grant_orion_readonly_orion_want_life.sql")
NEED_HINT = ("services/orion-sql-db/manual_migration_orion_need_reach_v1.sql, then "
             "scripts/sql/2026-12-25_grant_orion_readonly_orion_need_reach.sql")
SEAT_HINT = "services/orion-sql-db/manual_migration_way_round_seats_v1.sql"
REFUSAL_HINT = ("services/orion-sql-db/manual_migration_orion_need_refusal_v1.sql, then "
                "scripts/sql/2026-12-30_grant_orion_readonly_orion_need_refusal.sql")
PUBLISH_TIMEOUT_SEC = 30.0
CLOSE_TIMEOUT_SEC = 3.0
MIRROR_RETRY_AT_SEC = (0.0, 0.4, 0.8, 1.6, 3.2)
MAX_LIST = 50
MAX_REFS = 20
QUOTE_CHARS = 600
SEARCH_WORD_RE = re.compile(r"[\w'’-]+", re.UNICODE)
MAX_SEARCH_WORDS = 6
CORR_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]{0,127}")

USAGE = (
    'usage: want "<your words>" --because "<why>"\n'
    '       want change <want_id> "<new words>" --because "<why>"\n'
    '       want drop <want_id> --because "<why>"\n'
    "       want <want_id>\n"
    '       want hold <want_id> --about <ref> [<ref>...] --because "<why>"   (what it is about; find refs: want refs <words>)\n'
    '       want rest <want_id> --because "<why>"    want met <want_id> --because "<why>"\n'
    '       want wait <want_id> --until next-touch|juniper-chat|someone:<person id>|<time with a zone> --because "<why>"\n'
    '       want try <want_id> --expect "<what you expect>" --because "<why>"   (before you act on it)\n'
    '       want still-open <want_id> --because "<how what came compares>"      (after it, when it is not met)\n'
    "       want about <touch_id>    want not-about <touch_id>    want about <want_id> <record_ref>\n"
    "       want not-about <prior:|want:|pursuit:|understanding_claim:><id> <record_ref>   (a row your now said is about it, and is not; about: take it back)\n"
    "       want refs <words>\n"
    '       --for <need>[,<need>] on a new want or a hold: which of your needs it is for (connection, surprise, learning)\n'
    "       --from-need <reach_id> beside it: the open need this answers\n"
    "       wants [<words>|held|--for <need>]"
)

_EVENT_COLS = ("event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id, also_supersedes, "
               "stored_at")


def _superseded(alias: str) -> str:
    """SQL: some later event of the same want ends this one, by its supersedes_event_id or its also_supersedes."""
    return (f"EXISTS (SELECT 1 FROM orion_want_event s WHERE s.want_id = {alias}.want_id AND "
            f"(s.supersedes_event_id = {alias}.event_id OR {alias}.event_id = ANY (s.also_supersedes)))")


# The head of a want: its event no other event supersedes. When two writes raced onto the same event, a drop
# wins over a change (a later change must not silently undo a drop), and so does met, then the one Postgres stored last
# (stored_at, the database clock at insert), never the writing turn's own clock (at). fold_wants uses the same rule.
_HEADS = f"""
heads AS (
  SELECT DISTINCT ON (e.want_id) {', '.join('e.' + c.strip() for c in _EVENT_COLS.split(','))}
    FROM orion_want_event e
   ORDER BY e.want_id,
            (NOT {_superseded('e')}) DESC,
            (e.status = 'dropped') DESC, (e.status = 'met') DESC, e.stored_at DESC, e.at DESC, e.event_id DESC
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


PublishFn = Callable[[Any], None]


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


def check_need(value: str) -> str:
    v = str(value or "").strip()
    if v not in WANT_NEEDS:
        raise WantError(f"--for takes a need: {', '.join(WANT_NEEDS)} (commas between), got {quote(value, 80)!r}. If it was a word of your "
                        "reason, put the reason in quotes.")
    return v


def split_needs(tokens: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Take ``--for <need>[,<need>]`` and ``--from-need <reach_id>`` out of the words, wherever they stand. A flag with a wrong value is
    refused, never left in the reason: the want would be kept without the need Orion named."""
    rest: list[str] = []
    found: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok == "--for":
            value = tokens[i] if i < len(tokens) else ""
            i += 1
            while value.rstrip().endswith(",") and i < len(tokens) and not tokens[i].startswith("--"):  # "connection, learning"
                value += tokens[i]
                i += 1
            named = [check_need(x) for x in (value.strip().rstrip(",") or "").split(",")]
            found["serves"] = list(dict.fromkeys([*found.get("serves", []), *named]))
        elif tok == "--from-need":
            value = tokens[i].strip() if i < len(tokens) else ""
            i += 1
            if not REACH_ID_RE.fullmatch(value):
                raise WantError(f"--from-need takes the id of an open need (needreach_<12 hex>), got {quote(value, 80)!r}")
            found["from_need"] = value
        else:
            rest.append(tok)
    return rest, found


_LIFE_VERBS = ("hold", "rest", "met", "wait", "try", "still-open", "about", "not-about", "refs")
_RECORD_WRAP = "[]`,."


def _parse_life(verb: str, args: list[str]) -> tuple[str, dict[str, Any]]:
    """hold | rest | met | wait | try | still-open <want_id> ..., about | not-about <touch_id>, about <want_id> <record_ref>,
    refs <words>."""
    if verb == "refs":
        words = search_words(args)
        if not words:
            raise WantError("want refs <words>: give plain words to look for, such as a name or a thing")
        return "refs", {"words": words}
    if verb in ("about", "not-about") and len(args) == 2:
        # A record as the now or a story prints it: [experience:<kind>:<id>] or <kind>:<id>.
        ref = args[1].strip().strip(_RECORD_WRAP).removeprefix("experience:")
        if not REF_RE.fullmatch(ref):
            raise WantError(f"{quote(args[1], 80)!r} is not a record (<kind>:<id>, such as act:<id> or episode:<id>)")
        thing = args[0].strip().strip(_RECORD_WRAP)
        if ABOUT_REF_RE.fullmatch(thing):  # a seat in the now: "about prior:<id>"
            return "seat", {"about_ref": thing, "record_ref": ref, "about_this": verb == "about"}
        if verb == "not-about":
            raise WantError(f"{quote(thing, 80)!r} is not a thing a seat is about (prior:<id>, want:<id>, understanding_claim:<id> or pursuit:<id>)")
        return "link", {"want_id": check_want_id(args[0]), "record_ref": ref}
    if verb in ("about", "not-about"):
        touch_id = args[0].strip() if len(args) == 1 else ""
        if not TOUCH_ID_RE.fullmatch(touch_id):
            raise WantError(f"want {verb} takes one touch id (wanttouch_<12 hex>, from `dig want <want_id>`)"
                            + (", or a want id and a record: want about <want_id> <record_ref>" if verb == "about" else ""))
        return "mark", {"touch_id": touch_id, "about_this": verb == "about"}
    if not args:
        raise WantError(USAGE)
    want_id = check_want_id(args[0])
    given, because = _split_because(args[1:], USAGE)
    toks = given.split()
    if verb == "try":
        expect = given.removeprefix("--expect").strip() if toks[:1] == ["--expect"] else ""
        if not expect:
            raise WantError(f"want try needs --expect <what you expect to come of it> before --because.\n{USAGE}")
        return "try", {"want_id": want_id, "because": because, "expect": expect}
    if verb in ("rest", "met", "still-open"):
        if toks:
            raise WantError(f"want {verb} takes only an id and --because.\n{USAGE}")
        return verb, {"want_id": want_id, "because": because}
    flag = "--about" if verb == "hold" else "--until"
    if toks and toks[0] != flag or toks == [flag]:
        raise WantError(f"want {verb} takes {flag} <...> before --because.\n{USAGE}")
    if verb == "hold":
        about = list(dict.fromkeys(r for t in toks[1:] if t != "--about" for r in t.split(",") if r))
        return "hold", {"want_id": want_id, "because": because, "about": check_refs(about)}
    if not toks:
        raise WantError(f"want wait needs --until next-touch|juniper-chat|someone:<person id>|<time with a zone>.\n{USAGE}")
    return "wait", {"want_id": want_id, "because": because, "wait_for": parse_until(" ".join(toks[1:]))}


# No quote, space or backslash: a ref goes into read-only SQL as a literal.
REF_RE = re.compile(r"[a-z][a-z0-9_]*:[^\s\\'\"]{1,200}")


def check_refs(refs: list[str]) -> list[str]:
    for r in refs:
        if not REF_RE.fullmatch(r):
            raise WantError(f"{quote(r, 80)!r} is not a ref (<kind>:<id>). `dig want refs <words>` finds the ones on record.")
        if r in HUB_REFS:
            raise WantError(f"{r} can not be what a want is about here: Juniper and Orion are in most memories, so a "
                            "link to either says nothing. Name the person, place or thing beside them.")
    if len(refs) > MAX_ABOUT:
        raise WantError(f"a want is about at most {MAX_ABOUT} refs ({len(refs)} given)")
    return refs


def parse_until(text: str) -> str:
    """What a waiting want waits for, in the event's own form."""
    named = {"next-touch": WAIT_NEXT_TOUCH, "juniper-chat": WAIT_JUNIPER_CHAT}
    if text in named:
        return named[text]
    if text.startswith(SOMEONE_REF):
        if person_of_ref(text) is None:
            raise WantError(f"{quote(text, 80)!r} is not somebody on record: someone:<person id>, from `dig someone`")
        return text
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise WantError(f"--until is next-touch, juniper-chat, someone:<person id>, or a time such as 2026-12-26T09:00-07:00, got {text!r}") from None
    if when.tzinfo is None:
        raise WantError(f"that time has no zone ({text}): add one, such as -07:00 or Z, so it can not be read as another hour")
    return WAIT_AT_PREFIX + when.isoformat()


def parse_want(args: list[str]) -> tuple[str, dict[str, Any]]:
    """``want`` arguments -> (show|write|change|drop|hold|rest|met|wait|refs|mark, fields). ``serves`` and ``from_need`` are among the
    fields only when Orion gave them."""
    args, needs = split_needs(args)
    cmd, fields = _parse_want(args)
    if needs and cmd not in ("write", "hold"):
        raise WantError("only a new want or a hold says which need it is for: want hold <want_id> --for <need> --because \"<why>\"")
    return cmd, {**fields, **needs}


def _parse_want(args: list[str]) -> tuple[str, dict[str, Any]]:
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
    # A want may itself be one of these words (`want "rest" --because ...`): then the next token is --because.
    if args[0] in _LIFE_VERBS and args[1:2] != ["--because"]:
        return _parse_life(args[0], args[1:])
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
         e.also_supersedes, e.stored_at, to_jsonb(e) -> 'about' AS about, to_jsonb(e) ->> 'wait_for' AS wait_for,
         to_jsonb(e) ->> 'expect' AS expect, to_jsonb(e) -> 'serves' AS serves, to_jsonb(e) ->> 'from_need' AS from_need,
         c.session_id, c.created_at AS chat_at, left(c.prompt, 4000) AS prompt, left(c.response, 4000) AS response,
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


def held_events_sql() -> str:
    """Every event of every want that was ever held (held_wants decides which still are)."""
    return ("SELECT row_to_json(e) FROM orion_want_event e WHERE e.want_id IN "
            "(SELECT x.want_id FROM orion_want_event x WHERE x.action = 'held') ORDER BY e.stored_at, e.event_id")


def served_events_sql(need: str) -> str:
    """Every event of every want that ever named this need (serves_in_force decides which still do)."""
    return ("SELECT row_to_json(e) FROM orion_want_event e WHERE e.want_id IN "
            f"(SELECT x.want_id FROM orion_want_event x WHERE {_lit(check_need(need))} = ANY (x.serves)) ORDER BY e.stored_at, e.event_id")


# The columns a mark had before seats. about_ref is left out: Orion's read of it is granted by hand after the pull, and a read of the whole row
# would be refused until then. No line here shows it.
_MARKS = ("(SELECT mark_id, touch_id, about_this, want_id, record_ref, at, turn_corr, stored_at FROM orion_want_touch_mark)")


def reach_sql(reach_id: str) -> str:
    return f"SELECT row_to_json(r) FROM orion_need_reach r WHERE r.reach_id = {_lit(reach_id)}"


def life_sql(want_id: str) -> dict[str, str]:
    """What happened to one want, one read per table: touches, Orion's marks on them, offers, acts, projects, and the needs
    that reached for it or that it answers."""
    wid = _lit(check_want_id(want_id))
    return {
        "touches": f"SELECT row_to_json(t) FROM orion_want_touch t WHERE t.want_id = {wid} ORDER BY t.touched_at",
        # A link Orion made (want_id on the mark) counts before its touch row exists.
        "marks": (f"SELECT row_to_json(m) FROM {_MARKS} m WHERE m.want_id = {wid} OR m.touch_id IN "
                  f"(SELECT t.touch_id FROM orion_want_touch t WHERE t.want_id = {wid}) OR m.touch_id IN "
                  f"(SELECT x.touch_id FROM orion_want_touch_mark x WHERE x.want_id = {wid}) ORDER BY m.stored_at"),
        "offers": f"SELECT row_to_json(o) FROM orion_want_offer o WHERE o.want_id = {wid} ORDER BY o.offered_at",
        "acts": ("SELECT row_to_json(t) FROM (SELECT act_id, actor, verb, object_ref, opened_at, closed_at, outcome_value, "
                 f"outcome_note FROM grammar_acts WHERE goal_ref = {_lit('want:' + check_want_id(want_id))} ORDER BY opened_at) t"),
        "projects": ("SELECT row_to_json(t) FROM (SELECT project_id, title, status, opened_at FROM orion_project "
                     f"WHERE from_want_id = {wid} ORDER BY opened_at) t"),
        "reaches": (f"SELECT row_to_json(r) FROM orion_need_reach r WHERE r.want_id = {wid} OR r.reach_id IN "
                    f"(SELECT to_jsonb(x) ->> 'from_need' FROM orion_want_event x WHERE x.want_id = {wid}) ORDER BY r.reached_at"),
        "pursuits": ("SELECT row_to_json(t) FROM (SELECT pursuit_id, state, opened_at, ended_at FROM orion_pursuit "
                     f"WHERE want_id = {wid} ORDER BY opened_at) t"),
    }


def shown_rows_sql(rows: list[tuple[str, str, str]]) -> str:
    """How many of Prime's thoughts showed each offer. ``rows``: orion.wants.shown.offer_rows."""
    values = ", ".join(f"({_lit(row_id)}, {_lit(ref)}, {_lit(at)}::timestamptz)" for row_id, ref, at in rows)
    return f"SELECT row_to_json(s) FROM ({shown_sql('VALUES ' + values)}) s"


def listed_sql(want_id: str) -> str:
    """How many of Prime's thoughts had the want on the list of wants to take up. ``lists``: how many had a list at all."""
    return (f"SELECT row_to_json(t) FROM (SELECT count(*) FILTER (WHERE {_lit(check_want_id(want_id))} = ANY (wants_listed)) AS listed, "
            "count(wants_listed) AS lists FROM prime_thought_attention) t")


def _listed_lines(want: dict[str, Any], life: dict[str, Any]) -> list[str]:
    """Shown and left alone is not the same as never shown. Taking one up is an act, which the story has."""
    if why := (life.get("unread") or {}).get("listed"):
        return [f"NOT READ: how often Prime was shown it as a want to take up ({quote(why, 200)})"]
    row = next(iter(life.get("listed") or []), None)
    if row is None or not (int(row["lists"]) and (int(row["listed"]) or want.get("status") == "active")):
        return []
    n, lists = int(row["listed"]), int(row["lists"])
    return [f"on Prime's list of wants to take up in {n} of the {lists} thought{'' if lists == 1 else 's'} on record that had one"]


def refusals_sql(needs: list[str]) -> str:
    """The newest rises of these needs that made no offer. A rise that had its offer comes after the others: every offered need gets such a row."""
    named = ", ".join(_lit(check_need(n)) for n in needs)
    return ("SELECT row_to_json(t) FROM (SELECT need, need_ref, reason, first_at, last_at, passes, count(*) OVER () AS of_all "
            f"FROM orion_need_refusal WHERE need IN ({named}) ORDER BY (reason = 'already_offered'), last_at DESC LIMIT {REFUSALS_SHOWN}) t")


# A ref a want can be about: a referent of a memory (the resolved ones, as the links loop reads them) or the subject of a
# diary row. A subject without a kind (a bare run or session id) is not one.
_REF_ROWS = """
  SELECT r.referent_key AS ref, 'memories' AS source, count(DISTINCT m.episode_id) AS n,
         max(coalesce(m.occurred_at, m.created_at)) AS last_at
    FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
   WHERE r.node_id IS NOT NULL AND {referent} GROUP BY 1
  UNION ALL
  SELECT s.subject_ref, 'diary', count(*), max(s.occurred_at) FROM temporal_self_event s
   WHERE strpos(s.subject_ref, ':') > 0 AND {subject} GROUP BY 1"""


def known_refs_sql(refs: list[str]) -> str:
    listed = ", ".join(_lit(r) for r in check_refs(refs))
    rows = _REF_ROWS.format(referent=f"r.referent_key IN ({listed})", subject=f"s.subject_ref IN ({listed})")
    return f"SELECT row_to_json(t) FROM ({rows}) t"


def refs_sql(words: list[str]) -> str:
    """Refs on record that hold any of the words, the ones holding most words first."""
    def any_of(column: str) -> str:
        return "(" + " OR ".join(_has(column, w) for w in words) + ")"

    hits = " + ".join(f"({_has('c.ref', w)})::int" for w in words)
    hubs = ", ".join(_lit(r) for r in sorted(HUB_REFS))
    rows = _REF_ROWS.format(referent=any_of("r.referent_key"), subject=any_of("s.subject_ref"))
    return (f"SELECT row_to_json(t) FROM (SELECT c.*, {hits} AS hits FROM ({rows}) c WHERE c.ref NOT IN ({hubs}) "
            f"ORDER BY hits DESC, c.n DESC, c.ref LIMIT {MAX_REFS}) t")


def touch_sql(touch_id: str) -> str:
    return f"SELECT row_to_json(t) FROM orion_want_touch t WHERE t.touch_id = {_lit(touch_id)}"


def linked_sql(touch_id: str) -> str:
    """The link Orion made that this touch id comes from, while the touch has no row of its own yet."""
    return (f"SELECT row_to_json(m) FROM {_MARKS} m WHERE m.touch_id = {_lit(touch_id)} "
            "AND m.record_ref IS NOT NULL ORDER BY m.stored_at DESC LIMIT 1")


def record_sql(ref: str) -> str:
    """One row when the record is stored: an act, a conversation or dream of a memory, or a diary row."""
    kind, _, rid = ref.partition(":")
    where = {"act": f"grammar_acts x WHERE x.act_id = {_lit(rid)}",
             "episode": f"episode_memory x WHERE x.episode_id = {_lit(rid)}"}.get(
                 kind, f"temporal_self_event x WHERE x.event_id IN ({_lit(ref)}, {_lit(same_fact(ref))})")
    return f"SELECT row_to_json(t) FROM (SELECT 1 AS stored FROM {where} LIMIT 1) t"


# What the live tables can store. A want event of a new kind, sent before the migration, would be refused by the table after
# dig had already published it. So each life command asks first, and says no while Orion can still say it later.
LIFE_COLUMNS = {"events": {"about", "wait_for", "expect"}, "marks": {"touch_id", "want_id", "record_ref"}, "seats": {"about_ref"}, "projects": {"from_want_id"},
                "needs": {"serves", "from_need"}, "reaches": {"reach_id", "want_id"}}
LIFE_ACTIONS = ("held", "rested", "waiting", "trying", "still_open", "met")


def life_ready_sql() -> str:
    def cols(table: str) -> str:
        return (f"ARRAY(SELECT a.attname::text FROM pg_attribute a WHERE a.attrelid = to_regclass('{table}') "
                "AND a.attnum > 0 AND NOT a.attisdropped)")

    return (f"SELECT row_to_json(t) FROM (SELECT {cols('orion_want_event')} AS events, {cols('orion_want_touch_mark')} AS marks, "
            f"{cols('orion_want_touch_mark')} AS seats, {cols('orion_project')} AS projects, {cols('orion_want_event')} AS needs, {cols('orion_need_reach')} AS reaches, (SELECT string_agg(pg_get_constraintdef(c.oid), ' ') FROM pg_constraint c "
            "WHERE c.conrelid = to_regclass('orion_want_event') AND c.contype = 'c') AS checks) t")


def require_life(runner: PsqlRunner, *parts: str) -> None:
    """Refuse, in plain words, while the live tables cannot store this. Nothing has been sent at that point."""
    try:
        (row,) = psql_rows(runner, life_ready_sql())
    except ValueError as exc:
        raise WantError(f"could not check that this can be stored yet ({quote(exc, 160)}). Nothing was sent; try again later.") from exc
    missing = [f"{p}.{c}" for p in parts for c in sorted(LIFE_COLUMNS[p] - set(_list_value(row.get(p))))]
    if "events" in parts:
        missing += [a for a in LIFE_ACTIONS if f"'{a}'" not in str(row.get("checks") or "")]
    if missing:
        hint = (NEED_HINT if all(m.startswith(("needs.", "reaches.")) for m in missing)
                else SEAT_HINT if all(m.startswith("seats.") for m in missing) else LIFE_HINT)
        raise WantError("the tables for this are not in place yet, so it could not be kept. Nothing was sent and nothing is lost: "
                        f"say it again once they are. Still missing: {', '.join(missing)} ({hint.split(',')[0]})")


def mark_sql(mark_id: str) -> str:
    return f"SELECT row_to_json(m) FROM {_MARKS} m WHERE m.mark_id = {_lit(mark_id)}"


def psql_rows(runner: PsqlRunner, sql: str) -> list[dict[str, Any]]:
    """row_to_json lines (newline-safe for Orion's multi-line words). A denied table names its grant."""
    out, code = runner.run(sql, ["-q", "-At"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        absent = "permission denied" in out or "does not exist" in out
        if absent and "orion_need_refusal" in out:
            msg = f"{msg} (the record of refused rises or its read grant is not in place yet: {REFUSAL_HINT})"
        elif absent and re.search(r"orion_need_reach|\bserves\b", out):
            msg = f"{msg} (the needs of a want or their read grant are not in place yet: {NEED_HINT})"
        elif absent and re.search(r"orion_want_(?:touch|offer)|from_want_id", out):
            msg = f"{msg} (the tables of a want's life or their read grant are not in place yet: {LIFE_HINT})"
        elif absent and "orion_want_event" in out:
            msg = f"{msg} (the wants table or its read grant is not in place yet: {GRANT_HINT})"
        raise WantError(msg)
    rows: list[dict[str, Any]] = []
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            rows.append(json.loads(ln))
    return rows


# --- time and text -----------------------------------------------------------------------------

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


def wire_payload(event: Any) -> dict[str, Any]:
    """What goes on the bus. A field nobody set is left out: a writer from before that field refuses the whole event, and during a
    deploy an ordinary want would be lost."""
    out = event.model_dump(mode="json")
    return {k: v for k, v in out.items() if not (k in ("about", "wait_for", "expect", "want_id", "record_ref", "serves", "from_need") and v in (None, []))}


def _publish_bus(event: Any, channel: str = ORION_WANT_CHANNEL, kind: str = ORION_WANT_KIND) -> None:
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
                envelope = BaseEnvelope(kind=kind, source=ServiceRef(name="orion-harness-governor"),
                                        correlation_id=uuid4(), payload=wire_payload(event))
                await bus.publish(channel, envelope)

            await asyncio.wait_for(send(), timeout=PUBLISH_TIMEOUT_SEC)
        finally:
            try:
                await asyncio.wait_for(bus.close(), timeout=CLOSE_TIMEOUT_SEC)
            except Exception:  # noqa: BLE001 - the publish already happened or already failed
                pass

    asyncio.run(go())


def _confirm(runner: PsqlRunner, sql: str, sleep: Callable[[float], None]) -> bool:
    """Bus publish is not the mirror landing: read the row back briefly (sql-writer lag is usually < 1.5 s)."""
    start = time.monotonic()
    for at_sec in MIRROR_RETRY_AT_SEC:
        wait = at_sec - (time.monotonic() - start)
        if wait > 0:
            sleep(wait)
        try:
            if psql_rows(runner, sql):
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
        if not _confirm(runner, event_sql(event.event_id), sleep):
            why = " ".join(str(exc).split())[:200] or type(exc).__name__
            raise WantError(f"the bus did not take the want ({why}). It may still land: check `dig wants` "
                            "before you say it again.") from exc
        confirmed = True
    else:
        confirmed = _confirm(runner, event_sql(event.event_id), sleep)
    body = event.model_dump(mode="json")
    body["mirror_confirmed"] = confirmed
    return confirmed, body


def _unconfirmed(confirmed: bool) -> list[str]:
    if confirmed:
        return []
    return ["UNCONFIRMED: published, but the Postgres row did not appear yet (sql-writer may lag, or the "
            f"table/grant is not in place: {GRANT_HINT}). Check with `dig wants` later."]


def _open_need(runner: PsqlRunner, reach_id: str) -> dict[str, Any]:
    """The open need Orion answers. One that brought a want with it is not open: that want is its answer."""
    rows = psql_rows(runner, reach_sql(reach_id))
    if not rows:
        raise WantError(f"no need {reach_id} on record. Nothing was sent. The id is the needreach_<12 hex> of the open need you were shown.")
    if rows[0].get("want_id"):
        raise WantError(f"{reach_id} was not an open need: it brought {rows[0]['want_id']} with it. Nothing was sent. "
                        f"dig want {rows[0]['want_id']} has its story.")
    return rows[0]


def _need_lines(runner: PsqlRunner, serves: list[str], from_need: Optional[str]) -> list[str]:
    """Checks that both can be stored, before anything is sent, and says them back."""
    if not serves and not from_need:
        return []
    require_life(runner, *(("needs", "reaches") if from_need else ("needs",)))
    lines = [f"for: {', '.join(serves)}, in your word. When needs may bring wants to you, that need can bring this one while you hold it."] \
        if serves else []
    if from_need:
        r = _open_need(runner, from_need)
        lines.append(f"it answers the need {r.get('need')} ({stamp(r.get('reached_at'))}): \"{quote(r.get('line'), 200)}\"")
    return lines


def cmd_write(words: str, because: str, runner: PsqlRunner, *, serves: Optional[list[str]] = None, from_need: Optional[str] = None,
              publish: Optional[PublishFn] = None, now: Optional[datetime] = None, turn_corr: Optional[str] = None,
              sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text(words, because)
    corr = _require_turn(turn_corr)
    need_lines = _need_lines(runner, serves or [], from_need)
    note = ""
    try:
        same = [r for r in psql_rows(runner, active_sql()) if same_words(r.get("words"), words)]
    except WantError as exc:
        same, note = [], f"(could not check for the same want already active: {exc})"
    if same:
        raise WantError(f"you already hold this want as {same[0]['want_id']} (since {stamp(same[0].get('first_at'))}). "
                        "Not saved again.")
    event = OrionWantEventV1(want_id=new_want_id(), action="spoke", words=words, because=because, status="active",
                             at=now or datetime.now(timezone.utc), turn_corr=corr, serves=serves or [], from_need=from_need)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"saved {event.want_id}: \"{quote(words, 200)}\"",
             f"from turn {corr}; read it back any time: python -P -m orion.dig want {event.want_id}", *need_lines]
    if serves:
        lines.append(f'it is not held yet: python -P -m orion.dig want hold {event.want_id} --about <ref> --because "<why>"')
    if note:
        lines.append(note)
    return lines + _unconfirmed(confirmed), body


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


def _ended(head: dict[str, Any]) -> str:
    return "met" if head.get("status") == "met" else "dropped"


def _expected_lines(runner: PsqlRunner, want_id: str) -> list[str]:
    """What Orion expected of the try this answers. Read before the answer is written."""
    try:
        tried = open_try(psql_rows(runner, show_sql(want_id)))
    except WantError as exc:
        return [f"(could not read what you expected of the try: {exc})"]
    return [f'you expected ({stamp(tried.get("at"))}): "{quote(tried.get("expect"), 300)}"'] if tried else []


def cmd_change(want_id: str, words: str, because: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
               now: Optional[datetime] = None, turn_corr: Optional[str] = None,
               sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text(words, because)
    corr = _require_turn(turn_corr)
    unchecked = _refuse_waiting_with_you(want_id, "change")
    head = _head(runner, want_id)
    others = _settled_ids(head)
    if not others and head.get("status") != "active":
        raise WantError(f"{want_id} was {_ended(head)} ({stamp(head.get('at'))}); say it again as a new want if you want it again")
    if not others and same_words(head.get("words"), words):
        raise WantError(f"{want_id} already says that. Not changed.")
    expected = _expected_lines(runner, want_id)
    event = OrionWantEventV1(want_id=want_id, action="changed", words=words, because=because, status="active",
                             at=now or datetime.now(timezone.utc), turn_corr=corr,
                             supersedes_event_id=str(head["event_id"]), also_supersedes=others)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"changed {want_id}: \"{quote(words, 200)}\"",
             f"was: \"{quote(head.get('words'), 200)}\" (kept in its history)"]
    if head.get("status") != "active":
        what = "drop" if head.get("status") == "dropped" else "met mark"
        lines.append(f"this also undoes the {what} of {stamp(head.get('at'))}: the want is active again")
    out = lines + expected + _settled(others, head, runner, want_id, confirmed) + _unconfirmed(confirmed)
    return ([unchecked] if unchecked else []) + out, body


def cmd_drop(want_id: str, because: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    _check_text("", because)
    corr = _require_turn(turn_corr)
    unchecked = _refuse_waiting_with_you(want_id, "drop")
    head = _head(runner, want_id)
    others = _settled_ids(head)
    if not others and head.get("status") != "active":
        raise WantError(f"{want_id} is already {_ended(head)} ({stamp(head.get('at'))})")
    expected = _expected_lines(runner, want_id)
    event = OrionWantEventV1(want_id=want_id, action="dropped", words=str(head.get("words") or ""), because=because,
                             status="dropped", at=now or datetime.now(timezone.utc), turn_corr=corr,
                             supersedes_event_id=str(head["event_id"]), also_supersedes=others)
    confirmed, body = _save(event, runner, publish, sleep)
    lines = [f"dropped {want_id}: \"{quote(head.get('words'), 200)}\" (its history stays; `dig want {want_id}`)"]
    out = lines + expected + _settled(others, head, runner, want_id, confirmed) + _unconfirmed(confirmed)
    return ([unchecked] if unchecked else []) + out, body


# --- the life of a want: hold, rest, wait, met, and Orion's word on a touch ----------------------

def _read_held(runner: PsqlRunner) -> list[HeldWant]:
    return held_wants(psql_rows(runner, held_events_sql()))


def _live_head(runner: PsqlRunner, want_id: str, verb: str) -> dict[str, Any]:
    """The head of an active want with one version. An ended or raced want is refused, with what to do."""
    head = _head(runner, want_id)
    if _other_head_ids(head):
        raise WantError(f"{want_id} has more than one version (two turns changed it at once), so it is not clear which "
                        f"one to {verb}. Settle it first: dig want change {want_id} \"<words>\" --because \"<why>\"")
    if head.get("status") != "active":
        raise WantError(f"{want_id} was {_ended(head)} ({stamp(head.get('at'))}); say it again as a new want if you want it again")
    return head


def _held_line(h: HeldWant) -> str:
    return f"{h.want_id} \"{quote(h.words, 80)}\""


def _somebody_who_matters(runner: PsqlRunner, refs: list[str]) -> None:
    """A want can be about somebody, and wait for them, once Orion said that they matter (design 2026-12-30-someone-else-is-here, section 5)."""
    if not refs:
        return
    from orion.dig import someone
    from orion.someone.someone import fold

    try:
        someone.require_ready(runner)
        people = someone.read_people(runner)
        known = fold(someone.read_events(runner), people)
    except someone.SomeoneError as exc:
        raise WantError(str(exc)) from exc
    for ref in refs:
        pid = people.kept(person_of_ref(ref))
        if pid is None:
            raise WantError(f"nobody on record is {quote(ref, 80)}. dig someone lists them. Nothing was sent.")
        if people.role(pid) in ("interlocutor", "self"):
            raise WantError("a want can wait for Juniper with juniper-chat, and it can not be about her or you by this. Nothing was sent.")
        if pid not in known or not known[pid].matters:
            raise WantError(f"you have not said that {ref} matters to you, and a want can be about somebody, or wait for them, when they do: "
                            f"dig someone matters {pid} --cite <cite> --because \"<why>\". Nothing was sent.")


def cmd_life(verb: str, f: dict[str, Any], runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    """hold | rest | wait | try | still-open | met: one new event on the want's one head, which repeats its words."""
    want_id, because = f["want_id"], f["because"]
    _check_text("", because)
    corr, at = _require_turn(turn_corr), now or datetime.now(timezone.utc)
    if len(f.get("expect") or "") > MAX_BECAUSE_CHARS:
        raise WantError(f"--expect is at most {MAX_BECAUSE_CHARS} characters ({len(f['expect'])} given)")
    require_life(runner, "events")
    unchecked = None
    if verb == "met":
        unchecked = _refuse_waiting_with_you(want_id, "met")
    if verb == "try":
        waiting = _with_you_waiting(want_id)
        if waiting is None:
            unchecked = WITH_YOU_UNCHECKED
        elif isinstance(waiting, dict):
            try:
                tried = open_try(psql_rows(runner, show_sql(want_id)))
            except WantError:
                tried = None
            if tried:
                raise WantError(
                    f"a try of {want_id} is still open ({tried.get('event_id')}), and with-you ask "
                    f"{waiting.get('ask_id')} is waiting. Answer that try, or dig with-you withdraw {waiting.get('ask_id')}."
                )
    need_lines = _need_lines(runner, f.get("serves") or [], f.get("from_need"))
    head = _live_head(runner, want_id, verb)
    held = {h.want_id: h for h in _read_held(runner)}
    mine = held.get(want_id)
    extra: dict[str, Any] = {}
    if verb == "hold":
        if mine is None and len(held) >= MAX_HELD:
            raise WantError(f"you already hold {len(held)} wants, and {MAX_HELD} is the most for now. Not held. "
                            "Held now: " + "; ".join(_held_line(h) for h in held.values())
                            + '. To make room: dig want rest <want_id> --because "<why>"')
        about = f["about"]
        _somebody_who_matters(runner, [r for r in about if r.startswith(SOMEONE_REF)])
        ask = [r for r in about if r != UNKNOWN_PERSON_REF and not r.startswith(SOMEONE_REF)]
        known = {r.get("ref") for r in psql_rows(runner, known_refs_sql(ask))} if ask else set()
        missing = [r for r in ask if r not in known]
        if missing:
            raise WantError(f"no record names {', '.join(missing)}, so nothing could ever touch the want by it. Not held. "
                            "Find the exact ref with: dig want refs <words>. Or hold it with no --about.")
        extra.update(about=about, serves=f.get("serves") or [], from_need=f.get("from_need"))
    elif verb in ("rest", "wait") and mine is None:
        raise WantError(f"{want_id} is not held" + (f", so there is nothing to rest" if verb == "rest" else
                        f"; hold it first: dig want hold {want_id} --about <ref> --because \"<why>\""))
    if verb == "wait":
        wait_for = f["wait_for"]
        if wait_for == WAIT_NEXT_TOUCH and not mine.touchable:
            raise WantError(f"{want_id} names nothing on record, so nothing that happens can be its next touch. Hold it "
                            "again with --about <ref>, or wait for juniper-chat or a time.")
        if wait_for.startswith(WAIT_AT_PREFIX) and _dt(wait_for[len(WAIT_AT_PREFIX):]) <= at:
            raise WantError(f"that time is already past ({wait_words(wait_for)})")
        _somebody_who_matters(runner, [wait_for] if wait_for.startswith(SOMEONE_REF) else [])
        extra["wait_for"] = wait_for
    if verb == "try":
        extra["expect"] = f["expect"]
    expected = _expected_lines(runner, want_id) if verb in ("met", "still-open", "try") else []
    action = {"hold": "held", "rest": "rested", "wait": "waiting", "try": "trying", "still-open": "still_open", "met": "met"}[verb]
    event = OrionWantEventV1(want_id=want_id, action=action, words=str(head.get("words") or ""), because=because,
                             status="met" if verb == "met" else "active", at=at, turn_corr=corr,
                             supersedes_event_id=str(head["event_id"]), **extra)
    confirmed, body = _save(event, runner, publish, sleep)
    said = f"{want_id}: \"{quote(event.words, 200)}\""
    if verb == "hold":
        n = len(held) + (mine is None)
        lines = [f"held {said} ({n} of {MAX_HELD} held)"]
        lines.append(f"about: {', '.join(event.about)}. A new record that names one of these touches the want."
                     if event.about else f"about: nothing. {NOTHING_CAN_TOUCH}")
        if mine is not None:
            before = ", ".join(mine.about) or "nothing"
            lines.append(f"it was already held, about: {before}. This replaces that"
                         + (f", and ends its plan to wait for {wait_words(mine.wait_for)}." if mine.wait_for else "."))
        lines += need_lines
        if mine is not None and mine.serves and not event.serves:
            lines.append(f"it was held for: {', '.join(mine.serves)}. This hold names no need, so only what you named when you first said "
                         "it still counts. To name it again, hold it with --for.")
    elif verb == "rest":
        lines = [f"rested {said}. It is still wanted; it is not held."]
    elif verb == "wait":
        lines = [f"waiting {said}", f"it comes back to you with: {wait_words(event.wait_for)}. It stays held until then."]
        if mine.wait_for:
            lines.append(f"this replaces its plan to wait for {wait_words(mine.wait_for)}")
    elif verb == "try":
        lines = [f"trying {said}", f'you expect: "{quote(event.expect, 300)}"',
                 f"when it is over, dig want {want_id} shows that beside what came, and how to answer."]
        if expected:
            lines.append(f"an earlier try was never answered; this one takes its place. {expected[0]}")
    elif verb == "still-open":
        lines = [f"still open: {said}", *(expected or ["no expectation was stored before this, so there was none to compare with"])]
    else:
        lines = [f"met {said} (its history stays; `dig want {want_id}`)", *expected]
    out = lines + _unconfirmed(confirmed)
    return ([unchecked] if unchecked else []) + out, body


def _send_mark(mark: OrionWantTouchMarkV1, lines: list[str], want_id: Any, runner: PsqlRunner, publish: Optional[PublishFn],
               sleep: Callable[[float], None]) -> tuple[list[str], dict[str, Any]]:
    landed = mark_sql(mark.mark_id)
    try:
        if publish is not None:
            publish(mark)
        else:
            _publish_bus(mark, ORION_WANT_TOUCH_MARK_CHANNEL, ORION_WANT_TOUCH_MARK_KIND)
    except Exception as exc:  # noqa: BLE001 - as in _save: words, not a traceback
        if not _confirm(runner, landed, sleep):
            why = " ".join(str(exc).split())[:200] or type(exc).__name__
            raise WantError(f"the bus did not take the mark ({why}). Not marked, as far as this can tell.") from exc
        confirmed = True
    else:
        confirmed = _confirm(runner, landed, sleep)
    if not confirmed:
        lines.append("UNCONFIRMED: published, but the row did not appear yet. If it never does, the table or its grant is "
                     f"not in place: {LIFE_HINT}")
    return lines, {**mark.model_dump(mode="json"), "want_id": want_id, "mirror_confirmed": confirmed}


def cmd_mark(touch_id: str, about_this: bool, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    """Orion's word on one touch. The touch stays in the story either way."""
    corr = _require_turn(turn_corr)
    require_life(runner, "marks")
    rows = psql_rows(runner, touch_sql(touch_id)) or psql_rows(runner, linked_sql(touch_id))
    if not rows:
        raise WantError(f"no touch {touch_id} (`dig want <want_id>` lists the touches of a want with their ids)")
    mark = OrionWantTouchMarkV1(touch_id=touch_id, about_this=about_this, at=now or datetime.now(timezone.utc), turn_corr=corr)
    what = quote(rows[0].get("label"), 120) or rows[0].get("record_ref")
    want_id = rows[0].get("want_id")
    lines = [f"marked {touch_id} ({what}) as " + (f"about {want_id}" if about_this else f"NOT about {want_id}. It stays in "
             "the story with that mark, and it brings the want to nobody.")]
    return _send_mark(mark, lines, want_id, runner, publish, sleep)


def cmd_link(want_id: str, record_ref: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    """Orion links a record nothing had linked. The mark carries the id its touch row will have, so the two agree."""
    corr = _require_turn(turn_corr)
    require_life(runner, "marks")
    _head(runner, want_id)
    if not psql_rows(runner, record_sql(record_ref)):
        raise WantError(f"no stored record {record_ref}. Not linked. An act, a conversation or dream (episode:<id>), or a row of "
                        "your now can be linked, by its exact id.")
    ref = same_fact(record_ref)
    mark = OrionWantTouchMarkV1(touch_id=touch_id_for(want_id, ref), about_this=True, want_id=want_id, record_ref=ref,
                                at=now or datetime.now(timezone.utc), turn_corr=corr)
    lines = [f"linked {ref} to {want_id} ({mark.touch_id}). It is in the want's story from now on.",
             f"to take it back: dig want not-about {mark.touch_id}"]
    return _send_mark(mark, lines, want_id, runner, publish, sleep)


def cmd_seat(about_ref: str, record_ref: str, about_this: bool, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
             now: Optional[datetime] = None, turn_corr: Optional[str] = None,
             sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    """Orion's word on one seat of the now (orion/way_round/seats.py): this record is, or is not, about that thing."""
    from orion.way_round.seats import pair_touch_id

    corr = _require_turn(turn_corr)
    require_life(runner, "marks", "seats")
    if not psql_rows(runner, record_sql(record_ref)):
        raise WantError(f"no stored record {record_ref}. Not marked. Use the exact id your now printed.")
    mark = OrionWantTouchMarkV1(touch_id=pair_touch_id(about_ref, record_ref), about_this=about_this, about_ref=about_ref,
                                record_ref=record_ref, at=now or datetime.now(timezone.utc), turn_corr=corr)
    lines = ([f"marked {record_ref} as about {about_ref}. It can have a seat for it again."] if about_this else
             [f"marked {record_ref} as NOT about {about_ref}. It gets no seat in your now for it any more. The record itself stays.",
              f"to take it back: dig want about {about_ref} {record_ref}"])
    return _send_mark(mark, lines, None, runner, publish, sleep)


def cmd_refs(words: list[str], runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    rows = psql_rows(runner, refs_sql(words))
    if not rows:
        return [f"no ref on record holds any of: {' '.join(words)}. A want can be held with no --about; then nothing can "
                "touch it."], {"words": words, "refs": []}
    lines = [f"{len(rows)} ref(s) on record that hold any of: {' '.join(words)} (most words first"
             + (f"; only the first {MAX_REFS})" if len(rows) == MAX_REFS else ")")]
    for r in rows:
        kind = "conversations and dreams in memory" if r.get("source") == "memories" else "diary rows"
        lines.append(f"{r.get('ref')}  {r.get('n')} {kind}, newest {stamp(r.get('last_at'))}")
    lines.append(f'use the exact ref: dig want hold <want_id> --about <ref> [<ref>...] --because "<why>" (at most {MAX_ABOUT})')
    return lines, {"words": words, "refs": rows}


NONE_HELD = ("no want is held now. None ever is unless you hold it. To hold one (at most "
             f'{MAX_HELD}): python -P -m orion.dig want hold <want_id> --about <ref> [<ref>...] --because "<why>"; find what it can be '
             "about with want refs <words>")


def _held_note(runner: PsqlRunner) -> list[str]:
    """How many of the active wants are held, under the plain list."""
    try:
        held = _read_held(runner)
    except WantError as exc:
        return [f"(could not read which are held: {exc})"]
    return [f"held now: {', '.join(h.want_id for h in held)} (python -P -m orion.dig wants held)" if held else NONE_HELD]


def cmd_held(runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    held, now = _read_held(runner), now or datetime.now(timezone.utc)
    if not held:
        return [NONE_HELD], {"held": []}
    lines = [f"{len(held)} want(s) held of at most {MAX_HELD}, longest held first"]
    for h in held:
        lines.append(f"{h.want_id}  held {age(h.held_at, now)}  \"{quote(h.words, 160)}\"")
        lines.append("  about: " + (", ".join(h.about) if h.about else f"nothing. {NOTHING_CAN_TOUCH}"))
        if h.serves:
            lines.append(f"  for: {', '.join(h.serves)}")
        if h.wait_for:
            lines.append(f"  last plan (made {age(h.plan_at, now)}): wait for {wait_words(h.wait_for)}")
    return lines, {"held": [{"want_id": h.want_id, "node_ref": h.node_ref, "words": h.words, "about": list(h.about),
                             "serves": list(h.serves), "from_need": h.from_need, "held_at": h.held_at, "wait_for": h.wait_for, "plan_at": h.plan_at} for h in held]}


def cmd_for(need: str, runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    """The active wants Orion named for one need, the held ones first."""
    events, now = psql_rows(runner, served_events_sql(need)), now or datetime.now(timezone.utc)
    held = {h.want_id for h in held_wants(events)}
    rows = [{"want_id": w["want_id"], "words": w["current"].get("words"), "said_at": w["origin"].get("at"), "held": w["want_id"] in held,
             "serves": list(serves_in_force(w["history"]))}
            for w in fold_wants(events) if w["current"].get("status") == "active" and need in serves_in_force(w["history"])]
    rows.sort(key=lambda r: not r["held"])  # stable: newest said first within each half
    if not rows:
        return [f"no active want is named for {need}. Only you name one: {_DIG} want hold <want_id> --for {need} --because \"<why>\", or say a "
                f"new one: {_DIG} want \"<words>\" --because \"<why>\" --for {need}. {_DIG} wants lists them all."], {"need": need, "wants": []}
    lines = [f"{len(rows)} active want(s) you named for {need}, held ones first" + (f"; the first {MAX_LIST}" if len(rows) > MAX_LIST else "")]
    lines += [f"{r['want_id']}  {'held' if r['held'] else 'not held'}, said {age(r['said_at'], now)}  \"{quote(r['words'], 160)}\""
              for r in rows[:MAX_LIST]]
    return lines, {"need": need, "wants": rows}


# --- reads -------------------------------------------------------------------------------------

def render_list(rows: list[dict[str, Any]], *, words: Optional[list[str]], now: datetime) -> list[str]:
    if words:
        head = (f"{len(rows)} want(s) holding {' '.join(words)!r} (active, met and dropped)" if rows
                else f"no want holds {' '.join(words)!r} (active, met or dropped)")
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
    if args == ["held"]:
        return cmd_held(runner, now=now)
    if args and args[0] == "--for":
        rest, needs = split_needs(args)
        if rest or len(needs["serves"]) != 1:
            raise WantError("wants --for takes one need: " + ", ".join(WANT_NEEDS))
        return cmd_for(needs["serves"][0], runner, now=now)
    words = search_words(args) if args else None
    if args and not words:
        raise WantError("wants <words>: give plain words to look for")
    rows = psql_rows(runner, list_sql(words))
    lines = render_list(rows, words=words, now=now or datetime.now(timezone.utc))
    if not words:
        lines[1:1] = _held_note(runner)  # under the header: a long list is cut at its end
    return lines, {"words": words, "wants": rows}


MAX_STORY_LINES = 16
MAX_UNMARKED = 5
_DIG = "python -P -m orion.dig"


def _try_lines(want_id: str, events: list[dict[str, Any]], story: list[StoryLine]) -> list[str]:
    """An open try: what Orion expected, beside what has come since, and the four answers. Orion's word is the only end."""
    tried = open_try(events)
    if tried is None:
        return []
    since = _dt(tried.get("stored_at")) or _dt(tried.get("at"))
    came = [x for x in story if x.what in ("touched", "came back") and x.at and since and x.at >= since]
    lines = [f'OPEN TRY. You expected ({stamp(tried.get("at"))}): "{quote(tried.get("expect"), 300)}"']
    lines += [f"  came since: {clip_words(line_text(x), 260)}" for x in came[-3:]] or ["  came since: nothing on record yet"]
    lines.append(f'  what is true now? {_DIG} want met | still-open | drop {want_id} --because "<how it compares>", or '
                 f'want change {want_id} "<new words>" --because "<how it compares>"')
    return lines


def _unmarked_lines(rows: dict[str, list[dict[str, Any]]], unread: dict[str, str]) -> list[str]:
    left = unmarked_touches(rows["touches"], rows["marks"])
    if not left or "marks" in unread:
        return []
    lines = [f"{len(left)} touch(es) you have not marked" + (f", the newest {MAX_UNMARKED}:" if len(left) > MAX_UNMARKED else ":")]
    lines += [f"  {t.get('touch_id')}  {quote(t.get('label') or t.get('record_ref'), 120)}" for t in left[:MAX_UNMARKED]]
    lines.append(f"  is it about this want? {_DIG} want about <touch_id>   or   {_DIG} want not-about <touch_id>")
    return lines


def _life_lines(want_id: str, events: list[dict[str, Any]], life: dict[str, Any], now: datetime) -> list[str]:
    """Held or not, what it is about, its plan, how long it has been quiet, and the story. Empty when the want was never
    held and nothing reached it, so an ordinary want reads as it always did."""
    unread = life.get("unread") or {}
    rows = {k: life.get(k) or [] for k in ("touches", "marks", "offers", "acts", "projects", "reaches", "pursuits")}
    was_held = any(e.get("action") == "held" for e in events)
    tried = any(e.get("action") in ("trying", "still_open") for e in events)
    if not was_held and not tried and not any(rows.values()):
        return []
    held = next(iter(held_wants(events, rows["offers"])), None)
    story = fold_story(events, rows["touches"], rows["marks"], rows["offers"], rows["acts"], rows["reaches"], rows["projects"], rows["pursuits"],
                       life.get("shown") or {})
    lines = []
    if held is not None:
        lines.append(f"held since {stamp(held.held_at)}, about: {', '.join(held.about) or 'nothing. ' + NOTHING_CAN_TOUCH}")
        if held.wait_for:
            lines.append(f"waiting for: {wait_words(held.wait_for)} (plan made {age(held.plan_at, now)}, has not come due)")
    elif was_held:
        lines.append("not held now")
    moved = last_moved(story, rows["marks"])
    if "touches" in unread or "acts" in unread:
        pass  # said below: an unread table is not quiet
    elif moved is not None:
        lines.append(f"quiet since {stamp(moved)} ({age(moved, now)})")
    elif held is not None and held.touchable:
        lines.append("nothing has touched it yet")
    lines += _try_lines(want_id, events, story)
    for p in rows["projects"]:
        lines.append(f"the goal it became, a project opened from it: {p.get('project_id')} \"{quote(p.get('title'), 120)}\" ({p.get('status')})")
    lines += _unmarked_lines(rows, unread)  # before the story: a long answer is cut at its end
    lines.append("story (oldest first):")
    shown = story if len(story) <= MAX_STORY_LINES else [story[0], *story[-(MAX_STORY_LINES - 1):]]
    for i, x in enumerate(shown):
        if i == 1 and len(shown) < len(story):
            lines.append(f"  ({len(story) - len(shown)} line(s) left out; the file has them)")
        lines.append("  " + clip_words(line_text(x), 420))
    for name, why in unread.items():
        if name not in ("refusals", "listed"):  # not a part of the story: _refusal_lines and _listed_lines say it
            lines.append(f"NOT READ: {name} ({quote(why, 200)}), so the story may be missing them")
    return lines


def _refusal_lines(events: list[dict[str, Any]], life: dict[str, Any]) -> list[str]:
    """The rises of the needs this want is for that made no offer. A rise belongs to the need, not to this want."""
    needs, why = ", ".join(serves_in_force(events)), (life.get("unread") or {}).get("refusals")
    if why:
        return [f"NOT READ: refused rises of {needs} ({quote(why, 200)}). That does not mean there were none"]
    rows = life.get("refusals") or []
    if not rows:
        return []
    more = int(rows[0].get("of_all") or 0) - len(rows)
    return [f"rises of {needs} that made no offer" + (f" (newest {len(rows)}, {more} more on record):" if more > 0 else ":"),
            *(f"  {clip_words(refusal_text(r), 420)}" for r in rows)]


def render_show(want_id: str, events: list[dict[str, Any]], *, now: datetime,
                life: Optional[dict[str, Any]] = None) -> list[str]:
    folded = [w for w in fold_wants(events) if w["want_id"] == want_id]
    if not folded:
        raise WantError(f"no want {want_id} (`dig wants` lists them; `dig wants <words>` finds dropped ones)")
    cur, first, events = folded[0]["current"], folded[0]["origin"], folded[0]["history"]
    began = began_as(events, (life or {}).get("reaches") or [])
    lines = [f"It began as: {clip_words(began, 400)}"] if began else []
    lines += [f"{want_id} {cur.get('status')}, said {stamp(first.get('at'))} ({age(first.get('at'), now)})",
             f"now: \"{quote(cur.get('words'))}\"",
             f"because: \"{quote(cur.get('because'))}\""]
    if serves_in_force(events):
        lines.append(f"for: {', '.join(serves_in_force(events))}, in your word")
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
    story = _life_lines(want_id, events, life or {}, now)
    if story:
        lines += story
    else:
        lines.append("history (oldest first):")
    for e in [] if story else events:
        lines.append(f"  {stamp(e.get('at'))} {e.get('action')}: \"{quote(e.get('words'), 200)}\" "
                     f"because \"{quote(e.get('because'), 160)}\" (turn {e.get('turn_corr') or 'none'})")
    lines += _refusal_lines(events, life or {}) + _listed_lines(cur, life or {})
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


def read_life(want_id: str, runner: PsqlRunner, needs: Optional[list[str]] = None) -> dict[str, Any]:
    """The rows of life_sql, how often each offer was shown (``shown``), and the refused rises of ``needs``, which the want is named for.
    A table that could not be read is named in ``unread``, never shown as empty."""
    out: dict[str, Any] = {"unread": {}}
    for name, sql in life_sql(want_id).items():
        try:
            out[name] = psql_rows(runner, sql)
        except WantError as exc:
            out[name], out["unread"][name] = [], str(exc)
    asked = offer_rows(out["offers"], out["reaches"])
    try:
        out["shown"] = shown_by_id(psql_rows(runner, shown_rows_sql(asked))) if asked else {}
    except WantError as exc:
        out["shown"], out["unread"]["shown"] = {}, str(exc)
    try:
        out["refusals"] = psql_rows(runner, refusals_sql(needs)) if needs else []
    except WantError as exc:
        out["refusals"], out["unread"]["refusals"] = [], str(exc)
    try:
        out["listed"] = psql_rows(runner, listed_sql(want_id))
    except WantError as exc:
        out["listed"], out["unread"]["listed"] = [], str(exc)
    return out


def with_you_for_want_sql(want_id: str) -> str:
    safe = check_want_id(want_id)
    return (
        "SELECT row_to_json(t) FROM (SELECT ask_id, words, want_id, status, try_event_id "
        f"FROM orion_with_you WHERE want_id = '{safe}' ORDER BY opened_at, ask_id) t"
    )


def _with_you_show_lines(want_id: str, runner: PsqlRunner) -> list[str]:
    try:
        rows = psql_rows(runner, with_you_for_want_sql(want_id))
    except WantError:
        return ["the with-you ask could not be read (scripts/sql/2026-12-31_grant_orion_readonly_with_you.sql)"]
    lines = []
    for row in rows:
        ask_id = row.get("ask_id") or ""
        status = row.get("status") or ""
        lines.append(f"with-you {ask_id} {status}: dig with-you {ask_id}")
    return lines


def cmd_show(want_id: str, runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    wid = check_want_id(want_id)
    events = psql_rows(runner, show_sql(wid))
    life = read_life(wid, runner, list(serves_in_force(events))) if events else {}
    lines = render_show(wid, events, now=now or datetime.now(timezone.utc), life=life)
    lines += _with_you_show_lines(wid, runner)
    return lines, {"want_id": wid, "events": events, **life}


def run_want(args: list[str], runner: PsqlRunner, **kwargs: Any) -> tuple[str, list[str], dict[str, Any]]:
    """``want ...`` -> (slug, lines, full result)."""
    if args == ["help"]:
        return "want-help", USAGE.splitlines(), {"usage": USAGE}
    cmd, f = parse_want(args)
    if cmd == "show":
        lines, full = cmd_show(f["want_id"], runner, now=kwargs.get("now"))
        return f"want-{f['want_id']}", lines, full
    if cmd == "refs":
        lines, full = cmd_refs(f["words"], runner)
        return "want-refs", lines, full
    if cmd == "mark":
        lines, full = cmd_mark(f["touch_id"], f["about_this"], runner, **kwargs)
        return f"want-mark-{f['touch_id']}", lines, full
    if cmd == "link":
        lines, full = cmd_link(f["want_id"], f["record_ref"], runner, **kwargs)
        return f"want-link-{f['want_id']}", lines, full
    if cmd == "seat":
        lines, full = cmd_seat(f["about_ref"], f["record_ref"], f["about_this"], runner, **kwargs)
        return f"want-mark-{full['touch_id']}", lines, full
    if cmd in ("hold", "rest", "wait", "try", "still-open", "met"):
        lines, full = cmd_life(cmd, f, runner, **kwargs)
        return f"want-{cmd}-{f['want_id']}", lines, full
    if cmd == "write":
        lines, full = cmd_write(f["words"], f["because"], runner, serves=f.get("serves"), from_need=f.get("from_need"), **kwargs)
    elif cmd == "change":
        lines, full = cmd_change(f["want_id"], f["words"], f["because"], runner, **kwargs)
    else:
        lines, full = cmd_drop(f["want_id"], f["because"], runner, **kwargs)
    return f"want-{cmd}-{full.get('want_id', 'new')}", lines, full
