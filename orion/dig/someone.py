"""`dig someone`: the people and other minds Orion opened, what Orion said about them, and what is between them.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, sections 2, 3 and 5.

Orion authors every act. Nothing here suggests who should matter, counts anything into a rank, or opens anybody by itself. Each write is one
``OrionSomeoneEventV1`` on ``orion:dig:someone``; orion-sql-writer appends it and keeps person and person_link in step. Reads go through
ReadOnlyPsql (orion_readonly).

* Every cite is checked against a stored row before anything is sent, and keeps what kind of knowing it is: ``exchange`` (their own words
  to Orion), ``carried`` (their own words, brought by somebody), ``told_about`` (another person's description), ``sighting`` (a camera).
  Juniper's words about somebody are never an exchange with them.
* A sighting's state is looked up at each read (orion/someone/sightings.py) and never stored.
* The tie is worked out at each read (orion/someone/someone.py). A part that could not be read says so.
* Each write is also one act on Orion's ledger of acts, filed like `dig hold`: actor ``orion.someone``, the object is the person, and the turn
  is on the act. The ledger is read in many places, so it never gets a name or a reason: those stay in ``orion_someone_event``.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Optional

from orion.dig.wants import PsqlRunner, WantError, _confirm, _lit, _publish_bus, _require_turn, psql_rows, quote, stamp
from orion.someone import carried
from orion.someone.joins import JUNIPER, THEMSELF, refuse_same, said_by, standing_apart
from orion.person_model.record import minted_person_id
from orion.person_model.resolve import PERSONS_SQL, ROADS_SQL, People
from orion.privacy.public_text import public_handles
from orion.someone.sightings import Sighting, beliefs_sql, judge
from orion.someone.someone import THEIR_ROWS_SQL, Exchange, Someone, TieLine, as_time, cite_words, exchanges, fold, not_theirs, roads_left, tie
from orion.schemas.orion_someone import (
    HANDLE_RE, LOOK_AGAIN, MAX_CITES, MAX_TEXT_CHARS, NO_ROAD, ORION_SOMEONE_CHANNEL, ORION_SOMEONE_KIND, SOMEONE_ACTOR, SOMEONE_EVENT_REF, OrionSomeoneEventV1, new_event_id, someone_ref,
)
from orion.schemas.said import SPEAKER_JUNIPER, SPEAKER_ORION, SPEAKER_UNKNOWN

DIG = "dig someone"
HINT = ("services/orion-sql-db/manual_migration_orion_someone_v1.sql, then scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql")
MAX_ROWS = 20
USAGE = """usage: someone                                  everybody you opened or said something about
       someone <who>                            one of them: what you said, and what is between you. <who>: an id, a handle, or juniper
       someone exchanges                        what others than Juniper said to you lately, with the ids to cite
       someone open --kind human|ai|not-known [--name "<name>"] [--handle <platform>:<handle>|--login <login>] --cite <cite> --because "<why>"
       someone matters <who> --because "<why>" --cite <cite> [--look-again YYYY-MM-DD]
       someone changed|still <who> --because "<why>" [--cite <cite>] [--look-again YYYY-MM-DD]
       someone let-go|did-not-survive <who> --because "<why>" [--cite <cite>]
       someone same <who> <other>|--handle <h>|--login <l>|--memory-name <referent id>|--name "<name>" --cite <cite> --because "<why>" [--said-by juniper|themself]
       someone apart <who> <other>|--handle <h>|--login <l>|--memory-name <referent id>|--name "<name>" --cite <cite> --because "<why>"
       someone asked <who> --owes them|me --what question|promise|correction --words "<the words>" --cite <cite>
       someone answered <someoneev_id> --cite <cite>
       <cite>: exchange:<turn id> (their own words to you) | carried:<id> (their own words, brought by somebody) |
               told_about:chat:<turn id> or told_about:memory:<id> (another person's words) | sighting:<belief id> or sighting:visit:<id> (a camera)"""
FLAGS = {"--kind", "--name", "--handle", "--login", "--memory-name", "--cite", "--because", "--look-again", "--said-by", "--owes", "--what", "--words"}
ROAD_FLAGS = {"--handle": "handle", "--login": "login", "--memory-name": "referent"}
TAKES = {"open": {"--kind", "--name", "--handle", "--login", "--memory-name"}, "matters": {"--look-again"}, "changed": {"--look-again"},
         "still": {"--look-again"}, "let-go": set(), "did-not-survive": set(), "same": {*ROAD_FLAGS, "--name", "--said-by"},
         "apart": {*ROAD_FLAGS, "--name", "--said-by"}, "asked": {"--owes", "--what", "--words"}, "answered": set()}
ACTIONS = {"let-go": "let_go", "did-not-survive": "did_not_survive"}
NO_NAME = "somebody with no name"
ACTOR = SOMEONE_ACTOR
ACT_VERB = "infer"      # each is a decision about somebody, as a choice in a pursuit is
ACT_HORIZON_SEC = 60.0
ACT_BASIS = ("artifact_produced = what Orion said about somebody was seen in orion_someone_event. Only a receipt for the act: it says nothing about "
             "whether it was right, or what came of it")


class SomeoneError(ValueError):
    pass


# --- reading -----------------------------------------------------------------------------------

def _rows(runner: PsqlRunner, sql: str) -> list[dict[str, Any]]:
    try:
        return psql_rows(runner, f"SELECT row_to_json(t) FROM ({sql}) t")
    except WantError as exc:
        raise SomeoneError(str(exc)) from exc


def _array(values: Iterable[str]) -> str:
    return "ARRAY[" + ", ".join(_lit(str(v)) for v in values) + "]::text[]"


READY_SQL = """SELECT to_regclass('orion_someone_event') IS NOT NULL AS events,
  (SELECT count(*) = 4 FROM pg_attribute WHERE attrelid = to_regclass('person') AND NOT attisdropped
    AND attname IN ('kind', 'opened_by', 'opened_from', 'said_name')) AS person,
  coalesce(has_table_privilege(to_regclass('orion_someone_event')::oid, 'SELECT'), false)
    OR coalesce(has_any_column_privilege(to_regclass('orion_someone_event')::oid, 'SELECT'), false) AS granted"""


def require_ready(runner: PsqlRunner) -> None:
    """Refuse, in plain words, while the tables cannot take it. Nothing has been sent at that point."""
    (row,) = _rows(runner, READY_SQL)
    if not (row["events"] and row["person"] and row["granted"]):
        raise SomeoneError(f"the tables for this are not in place yet. Nothing was sent and nothing is lost: say it again once they are ({HINT})")


def read_people(runner: PsqlRunner) -> People:
    return People(_rows(runner, PERSONS_SQL), _rows(runner, ROADS_SQL))


def read_events(runner: PsqlRunner) -> list[dict[str, Any]]:
    return _rows(runner, "SELECT * FROM orion_someone_event ORDER BY stored_at, event_id")


def _states(runner: PsqlRunner, cites: Iterable[Mapping[str, Any]]) -> dict[str, Sighting]:
    """Empty when it can not be read, and then each sighting says so (cite_words)."""
    seen = [c for c in cites if c["kind"] == "sighting"]
    if not seen:
        return {}
    try:
        return judge(seen, _rows(runner, beliefs_sql(_array(c["ref"].split(":", 1)[1] for c in seen), views=True)))
    except SomeoneError:
        return {}


def _their_rows(runner: PsqlRunner, where: str) -> list[dict[str, Any]]:
    rows = _rows(runner, THEIR_ROWS_SQL.format(where=where) + " ORDER BY at")
    rows += _rows(runner, carried.own_words_sql(where=where))
    return sorted(rows, key=lambda r: (as_time(r["at"]), str(r["ref"])))


def _who(people: People, text: str) -> str:
    pid = people.who(text.strip().removeprefix("someone:"))
    if pid is None:
        raise SomeoneError(f"nobody on record is {quote(text, 80)!r}. {DIG} lists the ones you opened, and {DIG} exchanges shows who spoke to you.")
    if people.role(pid) == "self":
        raise SomeoneError("that is you")
    return pid


def _named(people: People, text: str, pid: str) -> str:
    return people.named(text.strip().removeprefix("someone:")) or pid


def called(people: People, pid: str) -> str:
    return people.name(pid) or NO_NAME


# --- cites -------------------------------------------------------------------------------------

def _chat_row(runner: PsqlRunner, turn: str) -> dict[str, Any]:
    found = _rows(runner, "SELECT id, correlation_id, speaker, speaker_basis, door, btrim(coalesce(prompt, '')) <> '' AS said FROM chat_history_log "
                          f"WHERE id = {_lit(turn)} OR correlation_id = {_lit(turn)} OR reply_turn_id = {_lit(turn)} ORDER BY created_at DESC LIMIT 1")
    if not found:
        raise SomeoneError(f"no stored exchange {quote(turn, 80)!r}. The turn you are in now is stored when it ends, so it can be cited from the next one. Nothing was sent.")
    return found[0]


def _cite(runner: PsqlRunner, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the cite as it is stored, the row it points at). A cite with no row behind it is refused."""
    kind, _, rest = text.strip().strip("[]`,").partition(":")
    kind = kind.replace("-", "_")
    if not rest:
        raise SomeoneError(f"{quote(text, 80)!r} is not a cite.\n{USAGE}")
    if kind == "exchange":
        row = _chat_row(runner, rest)
        if row["speaker"] in (None, SPEAKER_ORION) or not row["said"]:
            raise SomeoneError(f"{rest} has no speaker on record, or nobody but you spoke in it, so it is no exchange with somebody. Nothing was sent.")
        return {"kind": kind, "ref": f"chat_history_log:{row['id']}", "speaker": row["speaker"]}, row
    if kind == "carried" or (kind == "told_about" and rest.startswith("carried:")):
        found = _rows(runner, carried.all_parts_sql(where=f"id = {_lit(rest.removeprefix('carried:'))}"))
        if not found:
            raise SomeoneError(f"no carried words {quote(rest, 80)!r} are stored. The id is <turn id>#<number>, from {DIG} exchanges. Nothing was sent.")
        part = found[0]
        if kind == "told_about":
            return {"kind": kind, "ref": part["ref"]}, {"through": SPEAKER_JUNIPER}
        if part["how"] != carried.OWN:
            raise SomeoneError(f"{rest}: {carried.how_words(part['how'])}, so it can not be cited as what they said. Cite it as {carried.cite_of(part['id'], part['how'])}. Nothing was sent.")
        return {"kind": kind, "ref": part["ref"], "speaker": part["s"]}, {**part, "speaker": part["s"]}
    if kind == "told_about":
        table, _, row_id = rest.partition(":")
        if table == "chat" and row_id:
            row = _chat_row(runner, row_id)
            return {"kind": kind, "ref": f"chat_history_log:{row['id']}"}, {**row, "through": row["speaker"] or SPEAKER_JUNIPER}
        if table == "memory" and row_id:
            found = _rows(runner, f"SELECT memory_id::text AS id, voice FROM episode_memory WHERE memory_id::text = {_lit(row_id)}")
            if found:
                through = SPEAKER_JUNIPER if str(found[0]["voice"]) == "juniper_said" else "a memory"
                return {"kind": kind, "ref": f"episode_memory:{found[0]['id']}"}, {"through": through}
        raise SomeoneError(f"nothing stored is {quote(text, 80)!r}. Use told_about:chat:<turn id> or told_about:memory:<id>. Nothing was sent.")
    if kind == "sighting":
        visit = rest.startswith("visit:")
        ref = f"vision_office_session:{rest.removeprefix('visit:')}" if visit else f"vision_visit_belief:{rest}"
        row_id = ref.split(":", 1)[1]
        there = _rows(runner, f"SELECT 1 AS y FROM vision_office_session WHERE session_id = {_lit(row_id)}" if visit else
                              f"SELECT 1 AS y FROM orion_scope.vision_visit_belief WHERE belief_id = {_lit(row_id)}")
        if not there:
            raise SomeoneError(f"no camera record {quote(row_id, 80)!r}. Nothing was sent.")
        beliefs = _rows(runner, beliefs_sql(_array([row_id]), views=True))
        names = {b["said_label"] or b["person_label"] for b in beliefs} - {None}
        said = next(iter(names)) if len(names) == 1 else None
        return {"kind": kind, "ref": ref, **({"camera_said": said} if said else {})}, {}
    raise SomeoneError(f"{quote(kind, 40)!r} is not a kind of cite.\n{USAGE}")


def _check_theirs(cite: Mapping[str, Any], row: Mapping[str, Any], people: People, pid: Optional[str], roads: Iterable[str]) -> None:
    """Their own words have to be theirs. ``unknown`` is Orion's to judge; somebody else's name is not."""
    if cite["kind"] not in ("exchange", "carried"):
        return
    speaker = str(row["speaker"] or "")
    who = people.who(speaker)
    if speaker == SPEAKER_JUNIPER and (pid is None or people.role(pid) != "interlocutor"):
        raise SomeoneError(f"Juniper said that, so it is no exchange with them. If she told you about them, cite it as told_about:chat:<turn id>. Words of theirs that she brought have an id of their own, in {DIG} exchanges. Nothing was sent.")
    if speaker == SPEAKER_UNKNOWN or (who is not None and who == pid) or speaker in roads:
        return
    if speaker in NO_ROAD:  # one turn answered several people of a room at once
        raise SomeoneError("several people spoke in that turn, so it is nobody's own words. Cite it as told_about:chat:<turn id>. Nothing was sent.")
    if who is not None:
        raise SomeoneError(f"{called(people, who)} ({who}) said that" + (", and they are on record already: use that id. Nothing was sent." if pid is None else
                                                                          ", and not the one you named. Nothing was sent."))
    raise SomeoneError(f"{speaker} said that, and no road leads from there to them yet: " + (
        f"add --handle {speaker}" if pid is None else f"{DIG} same {pid} --handle {speaker} --cite <the words that say so> --because \"<why>\"") + ". Nothing was sent.")


# --- parsing -----------------------------------------------------------------------------------

def parse(args: list[str]) -> tuple[str, list[str], dict[str, str]]:
    """(the act, the plain words after it, flag -> value). --cite may stand more than once."""
    act, plain, flags, at = args[0], [], {}, None
    for tok in args[1:]:
        if tok.startswith("--"):
            if tok not in FLAGS:
                raise SomeoneError(f"{quote(tok, 40)} is not known here.\n{USAGE}")
            at = tok
            if at in flags and at != "--cite":
                raise SomeoneError(f"{at} stands twice.\n{USAGE}")
            flags.setdefault(at, "")
        elif at is None:
            plain.append(tok)
        else:
            flags[at] = f"{flags[at]} {tok}".strip()
    empty = [f for f, v in flags.items() if not v]
    if empty:
        raise SomeoneError(f"{empty[0]} needs something after it.\n{USAGE}")
    wrong = set(flags) - TAKES[act] - {"--because", "--cite"}
    if wrong:
        raise SomeoneError(f"{act} takes no {sorted(wrong)[0]}.\n{USAGE}")
    return act, plain, flags


def _look_on(text: Optional[str], at: datetime) -> datetime:
    if text is None:
        return at + LOOK_AGAIN
    try:
        day = datetime.strptime(text, "%Y-%m-%d").replace(hour=15, tzinfo=timezone.utc)  # the morning in Denver
    except ValueError:
        raise SomeoneError(f"--look-again takes a day such as 2027-02-14, got {quote(text, 40)!r}") from None
    if day <= at:
        raise SomeoneError(f"{text} is not after today")
    return day


def _road(flags: Mapping[str, str]) -> dict[str, str]:
    given = [(kind, flags[f].strip()) for f, kind in ROAD_FLAGS.items() if f in flags]
    if not given:
        return {}
    if len(given) > 1:
        raise SomeoneError("one road at a time")
    kind, ref = given[0]
    if kind == "handle" and not HANDLE_RE.fullmatch(ref):
        raise SomeoneError(f"a handle is <platform>:<handle>, such as reddit:name, got {quote(ref, 80)!r}")
    if ref.lower() in NO_ROAD:
        raise SomeoneError(f"{quote(ref, 40)!r} is no road to one person: it stands for everybody nobody named, or for Juniper or you. Nothing was sent.")
    return {"road_kind": kind, "road_ref": ref}


# --- the acts ----------------------------------------------------------------------------------

PublishFn = Callable[[Any], None]


def act_events(event: OrionSomeoneEventV1, *, stored: bool, refused: bool = False) -> tuple[str, list[Any]]:
    """The two events of the act on the ledger. No ``correlation_id``: the ledger would charge the whole turn's GPU time to each act that carries
    it, and one turn can hold several. The turn is the act's session, as for a hold, and it is in the note.
    Not seen in the table yet: no close is sent. A slow writer is no failure of Orion's, and the first close of an act is final. The act stays open,
    and after its horizon the ledger looks for the row itself (orion/grammar/act_ledger.py ``_someone_outcome``)."""
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    filed = build_act(actor=ACTOR, verb=ACT_VERB, key=event.event_id, **act_signal_for(ACT_VERB, ACTOR, horizon_sec=ACT_HORIZON_SEC, basis=ACT_BASIS),
                      object_ref=someone_ref(event.person_id), test_before=f"{SOMEONE_EVENT_REF}{event.event_id}")
    common = {"source_service": ACT_SOURCE_SERVICE, "source_component": "dig.someone", "session_id": event.turn_corr, "at": event.at}
    opened = act_opened_event(filed, **common)
    if not stored:
        return filed.act_id, [opened]
    how = "stored, and could not be done" if refused else "stored"
    return filed.act_id, [opened, act_closed_event(
        filed, produced=not refused, ran=False if refused else None, note=f"{how}: {event.action.replace('_', ' ')}, in turn {event.turn_corr}", **common)]


def act(args: list[str], runner: PsqlRunner, *, publish: Optional[PublishFn] = None, publish_act: Optional[Callable[[Sequence[Any]], None]] = None,
        now: Optional[datetime] = None, turn_corr: Optional[str] = None, sleep: Callable[[float], None] = time.sleep) -> tuple[list[str], dict[str, Any]]:
    verb, plain, flags = parse(args)
    at = now or datetime.now(timezone.utc)
    try:
        corr = _require_turn(turn_corr)
    except WantError as exc:
        raise SomeoneError(str(exc).replace("a want is", "an act is")) from exc
    because = flags.get("--because", "")
    for text in (because, flags.get("--words", "")):
        if len(text) > MAX_TEXT_CHARS:
            raise SomeoneError(f"at most {MAX_TEXT_CHARS} characters ({len(text)} given); say it shorter")
    if not because and verb not in ("asked", "answered"):
        raise SomeoneError(f"--because is required (why, in your words).\n{USAGE}")
    asked_for = flags.get("--cite", "").split()
    if not asked_for and verb in ("open", "same", "apart", "matters", "asked", "answered"):
        raise SomeoneError(f"{verb} needs --cite: the stored words or record it rests on. {DIG} exchanges lists what others said to you.\n{USAGE}")
    if len(asked_for) > MAX_CITES:
        raise SomeoneError(f"at most {MAX_CITES} cites")
    require_ready(runner)
    people, events = read_people(runner), read_events(runner)
    f: dict[str, Any] = {"event_id": new_event_id(), "action": ACTIONS.get(verb, verb), "because": because, "at": at, "turn_corr": corr}
    if verb == "answered":
        f.update(_answered(plain, events, people))
        pid = people.kept(f["person_id"])
    elif verb == "open":
        if plain:
            raise SomeoneError(f"open takes no id: it makes one.\n{USAGE}")
        pid = None
    else:
        if len(plain) != (2 if verb in ("same", "apart") and not ({*ROAD_FLAGS, "--name"} & set(flags)) else 1):
            raise SomeoneError(USAGE)
        # On the one Orion named, not the one they are kept as: when two turn out to be two, each has their own acts, roads and names back.
        pid = _who(people, plain[0])
        f["person_id"] = _named(people, plain[0], pid)
    road = _road(flags)
    pairs = [_cite(runner, c) for c in dict.fromkeys(asked_for)]
    # A handle Orion names in this very act counts as theirs: the act is what joins it.
    for cite, row in pairs if verb not in ("same", "apart") else ():
        _check_theirs(cite, row, people, pid, {road["road_ref"]} if verb == "open" and road else ())
    f["cites"] = list({c["ref"] + c["kind"]: c for c, _ in pairs}.values())
    f.update(road)
    someone = fold(events, people).get(pid) if pid else None
    say = {"open": _open, "same": _same, "apart": _same, "asked": _asked, "answered": lambda *a: None}.get(verb, _hold)
    say(f, flags, pairs, people, events, someone, plain, at)
    try:
        event = OrionSomeoneEventV1(**f)
    except ValueError as exc:
        raise SomeoneError("; ".join(str(e["msg"]) for e in getattr(exc, "errors", lambda: [{"msg": exc}])())) from exc
    before = _meanwhile(event, events, people)
    lines, body = _save(event, runner, publish, sleep, people)
    if publish_act is None and publish is None:  # a caller that takes the event itself takes the act too, or there is none
        from orion.dig.look import _publish_bus as publish_act
    if publish_act is not None:
        from orion.dig.look import _publish_into

        lines.append(_publish_into(body, lambda: act_events(event, stored=body["mirror_confirmed"], refused="refused" in body), publish_act))
    if "refused" in body:
        return lines, body
    return lines + before + (_somebody_elses(runner, event, events, people) if event.action == "apart" and body["mirror_confirmed"] else []), body


def _open(f: dict, flags: Mapping[str, str], pairs: list, people: People, events: list, someone: Any, plain: list, at: datetime) -> None:
    kind = flags.get("--kind", "").replace("-", "_")
    if kind not in ("human", "ai", "not_known"):
        raise SomeoneError("open needs --kind human, ai or not-known. not-known is a full answer.")
    if all(c["kind"] == "sighting" for c, _ in pairs):
        raise SomeoneError("nobody is opened from a camera alone. Cite the words: an exchange, or what somebody told you. Nothing was sent.")
    if f.get("road_ref") and (owner := people.who(f["road_ref"])) is not None:
        raise SomeoneError(f"{f['road_ref']} leads to somebody on record already: {owner} ({called(people, owner)}). Nothing was sent.")
    f.update(person_id=minted_person_id(f"opened:{f['event_id']}"), person_kind=kind, said_name=flags.get("--name"))
    if f.get("road_ref"):
        f["said_by"] = "orion"
    told = [r["through"] for c, r in pairs if c["kind"] == "told_about"]
    if told and not any(c["kind"] in ("exchange", "carried") for c, _ in pairs):
        f["known_through"] = told[0] if len(set(told)) == 1 else ", ".join(sorted(set(told)))[:128]


def _hold(f: dict, flags: Mapping[str, str], pairs: list, people: People, events: list, someone: Optional[Someone], plain: list, at: datetime) -> None:
    holds = someone is not None and someone.matters
    if f["action"] == "matters" and holds:
        raise SomeoneError(f"you said they matter, on {stamp(someone.since)}: \"{quote(someone.because, 200)}\". If the reason moved: {DIG} changed. If it holds: {DIG} still.")
    if f["action"] != "matters" and not holds:
        raise SomeoneError(f"you have not said that they matter, so there is nothing to {plain and f['action'].replace('_', ' ')}. Nothing was sent.")
    if f["action"] in ("matters", "changed", "still"):
        f["look_on"] = _look_on(flags.get("--look-again"), at)


def _same(f: dict, flags: Mapping[str, str], pairs: list, people: People, events: list, someone: Any, plain: list, at: datetime) -> None:
    by = flags.get("--said-by", "orion")
    if by not in ("orion", JUNIPER, THEMSELF):
        raise SomeoneError("--said-by is juniper or themself. Leave it out when it is your own reading of the words.")
    f["said_by"] = by
    ids = people.ids(f["person_id"])
    if "--name" in flags:
        f["said_name"] = flags["--name"]
        if f["action"] == "same" and people.rows[people.kept(f["person_id"])]["status"] != "met":
            raise SomeoneError("their name is on record already, and it is not yours to change. Nothing was sent.")
        if f["action"] == "apart" and people.rows[f["person_id"]]["said_name"] != f["said_name"]:
            raise SomeoneError("that is not the name you were told for them. Nothing was sent.")
    if not {*ROAD_FLAGS, "--name"} & set(flags):
        other = _who(people, plain[1])
        f["other_person_id"] = _named(people, plain[1], other)
        ids = ids | people.ids(other)
    spoke = said_by([r for c, r in pairs if "speaker_basis" in r], people, ids | ({f["road_ref"]} if f.get("road_ref") else set())) & {by}
    if by != "orion" and not spoke:
        brought = " Words that Juniper brought are theirs on her word, and that does not join anybody in their name. It can be your own reading: leave --said-by out." if any(
            c["kind"] == "carried" for c, _ in pairs) else ""
        raise SomeoneError(f"no row you cited was said by {'Juniper' if by == JUNIPER else 'them'} to you.{brought} Nothing was sent.")
    if f["action"] == "same" and f.get("road_ref"):
        owner = people.who(f["road_ref"])
        if owner is not None:
            raise SomeoneError(f"that road leads to {'them already' if owner in ids else f'{called(people, owner)} ({owner})'}. Nothing was sent.")
        if two := standing_apart(events, ids, road=f["road_ref"]):
            raise SomeoneError(f"you said that road is not theirs, in {two}, and that always wins. Nothing was sent.")
    if f["action"] == "same" and f.get("other_person_id"):
        # What this login can not read (camera groups, Juniper's "different people") the writer checks before it changes anything.
        why = refuse_same(f["person_id"], f["other_person_id"], people=people, events=events, cameras=(), different=False, spoke_a=spoke, spoke_b=spoke)
        if why:
            raise SomeoneError(f"{why}. Nothing was sent.")
    if f["action"] == "apart" and f.get("road_ref") and (owner := people.who(f["road_ref"])) is not None and owner not in ids:
        raise SomeoneError(f"that road leads to {called(people, owner)} ({owner}) already, and not to them. Nothing was sent.")


def _meanwhile(event: OrionSomeoneEventV1, events: list[dict], people: People) -> list[str]:
    """What Orion said of the one the two were kept as, while they were one. It stays there: whose it is, only Orion can say."""
    if event.action != "apart" or not event.other_person_id or (kept := people.kept(event.person_id)) != people.kept(event.other_person_id):
        return []
    ids = people.ids(kept)
    since = next((n for n, e in enumerate(events) if e["action"] == "same" and not e.get("refused") and {e["person_id"], e.get("other_person_id")} <= ids), 0)
    lines = []
    for e in events[since:]:
        if e["person_id"] != kept or e.get("refused") or e["action"] in ("open", "looked") or e.get("other_person_id"):
            continue
        what = (f"{e['road_kind']} {e['road_ref']}" if e.get("road_ref") else f"the name {quote(e['said_name'], 80)}" if e.get("said_name") else
                f"\"{quote(e.get('words') or e.get('because'), 160)}\"")
        lines.append(f"  {e['action'].replace('_', ' ')}: {what} [{e['event_id']}]")
    others = sorted(ids - {kept, event.person_id, event.other_person_id})
    out = [f"while they were one you said this of {kept}, and it stays with {kept}:", *lines,
           "if some of it is about the other one, say so: matters or asked with their id. A road or a name goes over with apart from the one, then same with the other."] if lines else []
    if others:
        out.append(f"{', '.join(others)}: joined to them until now. Whoever you did not join to one of the two by a word that still stands is alone again. Look with {DIG}.")
    return out


def _wrong_words(events: Iterable[Mapping[str, Any]], people: People, among: set[str]) -> dict[tuple[str, str], tuple[Mapping[str, Any], str]]:
    """(the act, the row) -> (the act, who said that row): what Orion said about one of ``among`` that rests on another person's words."""
    events, out = list(events), {}
    for e in events:
        if e["person_id"] not in among or e.get("refused") or e["action"] in ("same", "apart", "looked"):
            continue
        pid = people.kept(e["person_id"])
        left = roads_left(x for x in events if people.kept(x["person_id"]) == pid)
        for c in e.get("cites") or ():
            if not_theirs(c, people, pid, left):
                out[(e["event_id"], c["ref"])] = (e, str(c["speaker"]))
    return out


def _somebody_elses(runner: PsqlRunner, event: OrionSomeoneEventV1, before: list[dict], was: People) -> list[str]:
    """After "these are two": what Orion said of either on words that are somebody else's now. The act stays where Orion put it."""
    among = was.ids(event.person_id) | (was.ids(event.other_person_id) if event.other_person_id else set())
    people, events = read_people(runner), read_events(runner)
    known, old = fold(events, people), _wrong_words(before, was, among)
    lines = []
    for key, (e, speaker) in _wrong_words(events, people, among).items():
        if key in old:
            continue
        who, pid = people.who(speaker), people.kept(e["person_id"])
        again = [a.words for a in known[pid].open if a.event_id == e.get("closes_event_id")]
        said = e.get("words") or e.get("because")
        lines.append(f"  {e['action'].replace('_', ' ')} of {pid}" + (f": \"{quote(said, 160)}\"" if said else "")
                     + f" [{e['event_id']}] rests on {key[1]}, which {called(people, who) + ' (' + who + ')' if who else speaker} said"
                     + (f". So \"{quote(again[0], 160)}\" is open again" if again else ""))
    return ["these rest on words that are somebody else's now. They stay as you said them: look whether they still hold.", *lines] if lines else []


def _asked(f: dict, flags: Mapping[str, str], pairs: list, people: People, events: list, someone: Any, plain: list, at: datetime) -> None:
    owes, what = {"them": "them", "me": "orion"}.get(flags.get("--owes", "")), flags.get("--what")
    if owes is None or what not in ("question", "promise", "correction") or "--words" not in flags:
        raise SomeoneError(f"asked needs --owes them or me, --what question, promise or correction, and --words.\n{USAGE}")
    f.update(owes=owes, open_kind=what, words=flags["--words"])


def _answered(plain: list[str], events: list[dict], people: People) -> dict[str, Any]:
    if len(plain) != 1:
        raise SomeoneError(f"answered takes the id of what was open (someoneev_<12 hex>, from {DIG} <who>).\n{USAGE}")
    for s in fold(events, people).values():
        for a in s.asked:
            if a.event_id == plain[0].strip():
                if a.closed_by:
                    raise SomeoneError(f"that was settled {stamp(a.closed_at)}, in {a.closed_by}. Nothing was sent.")
                return {"person_id": next(e["person_id"] for e in s.events if e["event_id"] == a.event_id), "closes_event_id": a.event_id}
    raise SomeoneError(f"nothing {quote(plain[0], 60)!r} is open with anybody. Nothing was sent.")


def _save(event: OrionSomeoneEventV1, runner: PsqlRunner, publish: Optional[PublishFn], sleep: Callable[[float], None],
          people: People) -> tuple[list[str], dict[str, Any]]:
    back = f"SELECT row_to_json(t) FROM (SELECT event_id, refused FROM orion_someone_event WHERE event_id = {_lit(event.event_id)}) t"
    lost = None
    try:
        (publish or (lambda e: _publish_bus(e, ORION_SOMEONE_CHANNEL, ORION_SOMEONE_KIND)))(event)
    except Exception as exc:  # noqa: BLE001 - a timeout can hit after the bus took it: look for the row before saying "not kept"
        lost = " ".join(str(exc).split())[:200] or type(exc).__name__
    stored = _confirm(runner, back, sleep)
    if lost and not stored:
        raise SomeoneError(f"the bus did not take it ({lost}). It may still land: look with {DIG} before you say it again.")
    body = {**event.model_dump(mode="json", exclude_none=True), "mirror_confirmed": stored}
    if stored and (why := psql_rows(runner, back)[0].get("refused")):
        return [f"NOT DONE: {why}. That you said it is kept ({event.event_id}), and nothing changed."], {**body, "refused": why}
    who = (event.said_name if event.action != "apart" else None) or (called(people, event.person_id) if event.person_id in people.rows else NO_NAME)
    lines = [{"open": f"opened {event.person_id}: {who}, {(event.person_kind or '').replace('_', ' ')}",
              "matters": f"kept: {who} ({event.person_id}) matters to you", "changed": f"kept: the reason moved for {who}",
              "still": f"kept: you looked again at {who}, and the reason holds", "let_go": f"kept: you let {who} go",
              "did_not_survive": f"kept: you said {who} mattered, and it turned out not to",
              "same": f"kept: {event.other_person_id or event.road_ref or event.said_name} is {who} ({event.person_id})",
              "apart": f"kept: {event.other_person_id or event.road_ref or 'the name ' + str(event.said_name)} is not {who} ({event.person_id})",
              "asked": f"kept as open with {who}: {event.event_id}", "answered": f"kept: {event.closes_event_id} is settled"}[event.action]]
    if event.known_through:
        lines.append(f"known through: {event.known_through}. That is only how you know of them. It is no lower rank.")
    if event.look_on:
        lines.append(f"you are shown this again on {stamp(event.look_on)}. Any answer then is a full one, and so is none.")
    if event.action == "matters" and people.role(event.person_id) != "interlocutor":  # a want waits for Juniper with juniper-chat
        lines.append(f"a want can be about them or wait for them now: {someone_ref(event.person_id)}")
    if event.action in ("let_go", "did_not_survive"):
        lines.append("their answers do not come to your attention by this any more. A want that waits for them is shown to you once, and you decide.")
    if not stored:
        lines.append(f"UNCONFIRMED: sent, but the row did not appear yet. Look with {DIG} before you say it again.")
    return lines, body


# --- showing -----------------------------------------------------------------------------------

def where_read(name: Optional[str], kind: Optional[str], handles: Sequence[str]) -> list[str]:
    """Where their name is read, and what is done to it there, so Orion knows before writing it. The rule: what code writes on GitHub
    is checked for names (orion/privacy/public_text.py). What goes to somebody in particular is not, and what Juniper carries she reads first. A
    CallSyne room is outside the rule: code posts there after Orion's own second look and a check for copied text (services/orion-hub/scripts/
    room_outgoing.py), and neither knows the names."""
    if not name:
        return []
    github = ("an AI's name is not held back there" if kind == "ai" else "a write with their name in it is refused, and in what Hub copies there the name is left out"
              + (f". Their handle may stand there, whole: {', '.join(handles)}" if handles else ""))
    return ["WHERE THEIR NAME IS READ:", f"  GitHub, which anybody can read: {github}",
            "  Hub chat, cards and email: the name is not taken out, also not from an email to somebody other than Juniper, and nothing checks who else is looking",
            "  Reddit, or wherever Juniper carries your words: the name is not taken out. She reads them first, and then everybody can",
            "  A CallSyne room, which anybody there can read: the name is not taken out. You look at your reply once more before it is posted, and that look is what there is"]


def _all(runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    require_ready(runner)
    people, events = read_people(runner), read_events(runner)
    known = fold(events, people)
    order = sorted(known.values(), key=lambda s: (s.matters, s.last_said), reverse=True)
    if not order:
        return [f"you have opened nobody yet. {DIG} exchanges shows what others said to you. Opening nobody is a full answer."], {"someone": []}
    states = _states(runner, [c for s in order for c in s.cites])
    lines = []
    for s in order:
        head = f"{s.person_id} {s.name or NO_NAME}" + (f", {s.kind.replace('_', ' ')}" if s.kind else "") + (f", {len(s.open)} open between you" if s.open else "")
        if s.matters:
            lines.append(f"{head}\n  matters since {stamp(s.since)}: \"{quote(s.because, 240)}\"\n  " + "; ".join(cite_words(c, states) for c in s.cites)
                         + f"\n  look again: {stamp(s.look_on)}")
        else:
            lines.append(head + (f"\n  you {'let them go' if s.ended['action'] == 'let_go' else 'said it did not survive'} {stamp(s.ended['at'])}: "
                                 f"\"{quote(s.ended['because'], 160)}\"" if s.ended else ""))
    return lines, {"someone": [{"person_id": s.person_id, "name": s.name, "matters": s.matters, "cites": list(s.cites)} for s in order]}


def _exchanges(runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    people = read_people(runner)
    lately = f"s <> {_lit(SPEAKER_JUNIPER)} AND at > now() - interval '60 days'"
    rows = _rows(runner, THEIR_ROWS_SQL.format(where=lately)) + _rows(runner, carried.all_parts_sql(where=lately))
    rows = sorted(rows, key=lambda r: (as_time(r["at"]), str(r["ref"])))[-MAX_ROWS:]
    lines = []
    for r in reversed(rows):
        who = people.who(r["s"])
        name = called(people, who) + " (" + who + ")" if who else r["s"]
        if r["kind"] == "carried":
            lines.append(f"{stamp(r['at'])} Juniper brought words of {name}, {carried.how_words(r['how'])}: \"{quote(r['words'], 200)}\"\n  cite: {carried.cite_of(r['id'], r['how'])}")
        else:
            lines.append(f"{stamp(r['at'])} {name}: \"{quote(r['words'], 200)}\"\n  cite: {r['kind']}:{r['corr'] or r['id']}")
    if not rows:
        lines = ["nobody but Juniper has a stored exchange with you in the last 60 days, and she brought nobody's words"]
    return lines, {"rows": rows}


def _read(unread: dict[str, str], what: str, get: Callable[[], Any]) -> Any:
    try:
        return get()
    except SomeoneError as exc:
        unread[what] = str(exc)[:200]
        return None


def _did(runner: PsqlRunner, ids: set[str], corrs: list[str]) -> list[TieLine]:
    """Records of Orion's that rest on them: wants about them, and anything Orion made that cites a turn with them."""
    refs = _array(someone_ref(i) for i in sorted(ids))
    out = [TieLine(f"a want about them: \"{quote(r['words'], 200)}\"", (f"want:{r['want_id']}",)) for r in _rows(
        runner, f"SELECT DISTINCT ON (want_id) want_id, words FROM orion_want_event WHERE want_id IN (SELECT want_id FROM orion_want_event WHERE about && {refs}) "
                "ORDER BY want_id, stored_at DESC")]
    if corrs:
        out += [TieLine(f"{r['from_ref'].split(':', 1)[0].replace('_', ' ')} that cites what you two said", (r["from_ref"], r["to_ref"])) for r in _rows(
            runner, f"SELECT from_ref, min(to_ref) AS to_ref, max(observed_at) AS at FROM experience_edge WHERE kind = 'cites' AND to_ref = ANY ({_array('chat_turn:' + c for c in corrs)}) "
                    f"GROUP BY from_ref ORDER BY at DESC LIMIT {MAX_ROWS}")]
    return out


def _promised(runner: PsqlRunner, corrs: list[str]) -> list[TieLine]:
    """The promises the turn's own reflection found in Orion's replies to them, each with what the act ledger says of it now."""
    if not corrs:
        return []
    rows = _rows(runner, "SELECT t.correlation_id AS corr, p.i, p.made ->> 'text' AS text, p.made ->> 'quote' AS quote, a.closed_at, a.outcome_value, a.outcome_note, "
                         "a.act_id FROM harness_turn_trace t CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(t.run_artifact -> 'reflection' -> 'promises_made') = 'array' "
                         "THEN t.run_artifact -> 'reflection' -> 'promises_made' ELSE '[]'::jsonb END) WITH ORDINALITY p(made, i) "
                         "LEFT JOIN grammar_acts a ON a.test_before = 'harness_turn_trace:' || t.correlation_id || '#promises_made[' || (p.i - 1) || ']' "
                         f"WHERE t.correlation_id = ANY ({_array(corrs)}) ORDER BY t.correlation_id, p.i")
    out = []
    for r in rows:
        state = ("nobody follows it" if r["act_id"] is None else "open" if r["closed_at"] is None else
                 "no answer either way" if r["outcome_value"] is None else "kept" if float(r["outcome_value"]) > 0 else "not kept")
        out.append(TieLine(f"\"{quote(r['text'] or r['quote'], 200)}\": {state}", (f"harness_turn_trace:{r['corr']}#promises_made[{int(r['i']) - 1}]",)))
    return out


def _shared(runner: PsqlRunner, row_ids: list[str]) -> list[TieLine]:
    if not row_ids:
        return []
    return [TieLine(quote(r["statement"], 200), (f"episode_memory:{r['id']}", f"chat_history_log:{r['source_id']}")) for r in _rows(
        runner, "SELECT m.memory_id::text AS id, min(m.statement) AS statement, min(v.source_id) AS source_id FROM episode_memory m JOIN episode_memory_evidence v "
                f"ON v.memory_id = m.memory_id WHERE v.source_kind IN ('chat_prompt', 'chat_response') AND v.source_id = ANY ({_array(row_ids)}) AND m.invalid_at IS NULL "
                f"GROUP BY m.memory_id ORDER BY max(coalesce(m.occurred_at, m.created_at)) DESC LIMIT {MAX_ROWS}")]


def _brought(runner: PsqlRunner, speakers: Sequence[str]) -> list[TieLine]:
    """What Juniper brought from them, newest first, with what she said the words are."""
    parts = sorted(_rows(runner, carried.all_parts_sql(where=f"s = ANY ({_array(speakers)})")), key=lambda r: (as_time(r["at"]), str(r["ref"])), reverse=True)
    lines = [TieLine(f"{stamp(p['at'])}: \"{quote(p['words'], 200)}\" ({carried.how_words(p['how'])}; cite {carried.cite_of(p['id'], p['how'])})", (p["ref"],)) for p in parts[:MAX_ROWS]]
    return lines + ([TieLine(f"and {len(parts) - MAX_ROWS} older", (parts[MAX_ROWS]["ref"],))] if len(parts) > MAX_ROWS else [])


def _one(runner: PsqlRunner, who: str, now: datetime) -> tuple[list[str], dict[str, Any]]:
    require_ready(runner)
    people, events = read_people(runner), read_events(runner)
    pid = _who(people, who)
    s = fold(events, people).get(pid) or Someone(pid, people.name(pid), people.rows[pid].get("kind"), None, None)
    row, unread = people.rows[pid], {}
    rows = _read(unread, "exchanges", lambda: _their_rows(runner, f"s = ANY ({_array(people.speakers(pid))})"))
    got: Optional[list[Exchange]] = None if rows is None else exchanges(rows)
    chat = [r for r in rows or [] if r["kind"] == "exchange"][-50:]
    corrs = list(dict.fromkeys(str(r["corr"]) for r in chat if r["corr"]))
    states = _states(runner, [c for e in s.events for c in e.get("cites") or ()])
    sections = tie(s, got=got, did=_read(unread, "did", lambda: _did(runner, people.ids(pid), corrs)), promised=_read(unread, "promised", lambda: _promised(runner, corrs)),
                   shared=_read(unread, "shared", lambda: _shared(runner, [str(r["id"]) for r in chat])), now=now, brought=_read(unread, "brought", lambda: _brought(runner, people.speakers(pid))), states=states)
    lines = [f"{pid}: {s.name or NO_NAME}" + (f", {s.kind.replace('_', ' ')}" if s.kind else "")
             + (f". You opened them on {stamp(s.opened['at'])}: \"{quote(s.opened['because'], 300)}\"" if s.opened else ". They were on record before you opened anybody")]
    if s.known_through:
        lines.append(f"known through: {s.known_through}")
    for r in people.roads:
        if r["person_id"] in people.ids(pid):
            lines.append(f"road: {r['source_kind']} {r['source_ref']}, said by {r['decided_by']} [{r['evidence_ref'] or 'no record of the words'}]")
    if people.role(pid) != "interlocutor":
        lines += where_read(s.name, s.kind, public_handles(r["source_ref"] for r in people.roads if r["person_id"] in people.ids(pid) and r["source_kind"] == "handle"))
    if s.matters:
        lines.append(f"MATTERS since {stamp(s.since)}: \"{quote(s.because)}\". Look again: {stamp(s.look_on)}")
        left = roads_left(s.events)
        lines += [f"  rests on {cite_words(c, states)}" + (f", and somebody else said that: {c['speaker']}" if not_theirs(c, people, pid, left) else "") for c in s.cites]
    elif s.ended:
        lines.append(f"{'you let them go' if s.ended['action'] == 'let_go' else 'it did not survive'}, {stamp(s.ended['at'])}: \"{quote(s.ended['because'])}\"")
    lines.append("BETWEEN YOU (worked out now from stored rows, and no score):")
    for sec in sections:
        lines.append(f"- {sec.question}" + ("" if sec.lines or sec.note else " nothing on record") + (f" ({sec.note})" if sec.note else ""))
        lines += [f"    {ln.text} [{', '.join(ln.refs)}]" for ln in sec.lines]
    lines += [f"NOT READ: {k} ({v})" for k, v in unread.items()]
    lines.append("WHAT YOU SAID:" if s.events else "you have said nothing about them yet")
    lines += [f"  {stamp(e['stored_at'])} {'the day to look again came and you said nothing' if e['action'] == 'looked' else e['action'].replace('_', ' ')}"
              + (f": \"{quote(e['because'], 200)}\"" if e.get("because") else "") + f" [{e['event_id']}]" for e in s.events]
    refused = [e for e in events if e.get("refused") and people.kept(e["person_id"]) == pid]
    lines += [f"  {stamp(e['stored_at'])} {e['action']}, NOT DONE: {e['refused']} [{e['event_id']}]" for e in refused]
    return lines, {"person": {k: row.get(k) for k in ("person_id", "status", "kind", "opened_by", "opened_from")}, "events": list(s.events), "unread": unread}


def run_someone(args: list[str], runner: PsqlRunner, *, now: Optional[datetime] = None, **kw: Any) -> tuple[str, list[str], str]:
    """(the name of the saved page, the lines for the turn, the page)."""
    if args in (["help"], ["--help"]):
        return "someone-help", [USAGE], USAGE
    if not args:
        (lines, body), slug = _all(runner), "someone"
    elif args == ["exchanges"]:
        (lines, body), slug = _exchanges(runner), "someone-exchanges"
    elif args[0] in TAKES:
        (lines, body), slug = act(args, runner, now=now, **kw), f"someone-{args[0]}"
    elif len(args) == 1:
        (lines, body), slug = _one(runner, args[0], now or datetime.now(timezone.utc)), "someone-one"
    else:
        raise SomeoneError(USAGE)
    return slug, lines, "\n".join(lines) + "\n\n" + json.dumps(body, indent=1, default=str)


__all__ = ["SomeoneError", "USAGE", "read_events", "read_people", "run_someone"]
