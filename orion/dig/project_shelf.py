"""The `dig project` commands Orion types, and the shelf of ideas behind them (project choice part 2, issue #5273).

An idea is a title and a why, in Orion's words. It has no folder and no slot. It is on the shelf until a project
names it. Before an idea can start it needs a scope card: what is first, when it is done, when to quit, and whether it
needs hecate. Code checks that the card is filled in. It never judges it, and nothing here turns a want or a chat into
an idea: Orion writes every one.

Writes go on the bus and sql-writer stores them. Reads go through ``orion_readonly``. Folders, git and the project row
itself stay in ``orion/dig/project.py``.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from orion.dig import project as pr
from orion.dig.project import ProjectError, PsqlRunner, PublishFn
from orion.dig.wants import age, quote, same_words
from orion.schemas.orion_project import (
    CARD_FIELDS,
    CARD_MAX_CHARS,
    ORION_PROJECT_IDEA_CHANNEL,
    ORION_PROJECT_IDEA_KIND,
    TITLE_MAX_CHARS,
    WHY_MAX_CHARS,
    OrionProjectIdeaV1,
)
from orion.schemas.orion_want import WANT_ID_RE

IDEA_ID_RE = re.compile(r"idea_[0-9a-f]{12}")
GRANT_HINT = "scripts/sql/2026-12-16_grant_orion_readonly_orion_project_idea.sql"
CARD_FLAGS = {"--" + name.replace("_", "-"): name for name in CARD_FIELDS}
CARD_USAGE = ('--first-step "<what I do first>" --done-when "<how I will know>" '
              '--stop-when "<what would make me quit>" --needs-hecate "<no, or why the big model>"')
USAGE = (
    'usage: project idea "<title>" --why "<why>" [--from <want_id>]\n'
    "       project ideas\n"
    f"       project scope <idea_id> {CARD_USAGE}\n"
    "       project open --idea <idea_id>\n"
    f'       project open "<title>" --why "<why>" [--from <want_id>] {CARD_USAGE}\n'
    '       project pause <project_id> --note "<why>"\n'
    "       project resume <project_id>\n"
    '       project close <project_id> --as done|dropped --note "<how it ended>"\n'
    "       project list\n"
    "       project steps"
)
# Every idea, oldest first, with the project it became. uq_orion_project_idea allows one project per idea.
IDEAS_SQL = (
    "SELECT row_to_json(t) FROM (SELECT i.idea_id, i.title, i.why, i.from_want_id, i.written_corr, i.written_at, "
    "i.first_step, i.done_when, i.stop_when, i.needs_hecate, i.card_at, p.project_id, p.status AS project_status, "
    "p.close_note FROM orion_project_idea i LEFT JOIN orion_project p ON p.idea_id = i.idea_id "
    "ORDER BY i.written_at, i.idea_id) t"
)
IdeaPublishFn = Callable[[OrionProjectIdeaV1], None]


# --- parsing -----------------------------------------------------------------------------------

def split_flags(args: list[str], flags: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Words before the first flag, then each flag's words. An unknown, repeated or empty flag is refused."""
    known = set(flags)
    lead: list[str] = []
    found: dict[str, list[str]] = {}
    bucket = lead
    for token in args:
        m = re.fullmatch(r"(--[a-z][a-z-]*)(?:=(.*))?", token, re.S)
        if m:
            flag, value = m.groups()
            if flag not in known:
                raise ProjectError(f"unknown option {flag}.\n{USAGE}")
            if flag in found:
                raise ProjectError(f"{flag} is given twice.\n{USAGE}")
            bucket = found[flag] = [value] if value else []
        else:
            bucket.append(token)
    out = {flag: " ".join(words).strip() for flag, words in found.items()}
    for flag, text in out.items():
        if not text:
            raise ProjectError(f"{flag} needs words after it.\n{USAGE}")
    return " ".join(lead).strip(), out


def _need(found: dict[str, str], flags: Iterable[str]) -> None:
    missing = [f for f in flags if f not in found]
    if missing:
        raise ProjectError(f"missing {', '.join(missing)}.\n{USAGE}")


def _cap(name: str, text: str, cap: int) -> None:
    if len(text) > cap:
        raise ProjectError(f"refused: {name} is {len(text)} characters, the most is {cap}. "
                           "Every step's prompt repeats it; put the detail in PLAN.md")


def _title_and_why(title: str, found: dict[str, str]) -> tuple[str, str]:
    title = " ".join(title.split())
    if not title:
        raise ProjectError(f"a title is required.\n{USAGE}")
    _need(found, ["--why"])
    _cap("title", title, TITLE_MAX_CHARS)
    _cap("--why", found["--why"], WHY_MAX_CHARS)
    return title, found["--why"]


def _card(found: dict[str, str]) -> dict[str, str]:
    _need(found, CARD_FLAGS)
    for flag in CARD_FLAGS:
        _cap(flag, found[flag], CARD_MAX_CHARS)
    return {name: found[flag] for flag, name in CARD_FLAGS.items()}


def check_idea_id(value: str) -> str:
    v = str(value or "").strip()
    if not IDEA_ID_RE.fullmatch(v):
        raise ProjectError(f"idea id must look like idea_<12 hex> (from `project ideas`), got {value!r}")
    return v


# --- reads -------------------------------------------------------------------------------------

def _rows(runner: PsqlRunner, sql: str) -> list[dict[str, str]]:
    try:
        return pr._psql_rows(runner, sql)
    except RuntimeError as exc:
        hint = f" (apply {GRANT_HINT})" if "orion_project_idea" in str(exc) else ""
        raise ProjectError(f"{exc}{hint}") from exc


def read_ideas(runner: PsqlRunner) -> list[dict[str, str]]:
    return _rows(runner, IDEAS_SQL)


def on_shelf(idea: dict[str, str]) -> bool:
    return not idea.get("project_id")


def has_card(idea: dict[str, str]) -> bool:
    return all((idea.get(name) or "").strip() for name in CARD_FIELDS)


def _find(runner: PsqlRunner, idea_id: str) -> dict[str, str]:
    iid = check_idea_id(idea_id)
    idea = next((i for i in read_ideas(runner) if i.get("idea_id") == iid), None)
    if idea is None:
        raise ProjectError(f"no idea {iid} (`project ideas` lists them)")
    if not on_shelf(idea):
        raise ProjectError(f"{iid} is off the shelf: it became {idea['project_id']} ({idea.get('project_status')})")
    return idea


def _refuse_a_second(runner: PsqlRunner, title: str, from_want_id: Optional[str]) -> None:
    """The same title or the same want is the same idea, unless the first one's project is over."""
    if from_want_id and not _rows(runner, "SELECT row_to_json(t) FROM (SELECT want_id FROM orion_want_event "
                                          f"WHERE want_id = '{from_want_id}' LIMIT 1) t"):
        raise ProjectError(f"no want {from_want_id} (`dig wants` lists them). Not saved")
    for idea in read_ideas(runner):
        if idea.get("project_status") == "closed":
            continue
        same = ("title" if same_words(idea.get("title"), title)
                else "want" if from_want_id and idea.get("from_want_id") == from_want_id else "")
        if same:
            where = f"now {idea['project_id']}, {idea.get('project_status')}" if idea.get("project_id") else "on the shelf"
            raise ProjectError(f"refused: {idea['idea_id']} already has that {same} ({where}): "
                               f"\"{quote(idea.get('title'), 200)}\"")
    # A project opened before the shelf existed has no idea row.
    for row in _rows(runner, pr.list_sql()):
        if row.get("status") != "closed" and same_words(row.get("title"), title):
            raise ProjectError(f"refused: project {row['project_id']} ({row.get('status')}) already has that title")


# --- writes ------------------------------------------------------------------------------------

def _publish_idea_bus(idea: OrionProjectIdeaV1) -> None:
    pr.send_on_bus(ORION_PROJECT_IDEA_KIND, ORION_PROJECT_IDEA_CHANNEL, idea.model_dump(mode="json"))


def _save(idea: OrionProjectIdeaV1, runner: PsqlRunner, publish: Optional[IdeaPublishFn]) -> bool:
    """Publish, then read the row back. True when it landed as written."""
    def landed(row: dict[str, str]) -> bool:
        return all((row.get(k) or "") == (getattr(idea, k) or "") for k in ("title", "why", *CARD_FIELDS))

    sql = f"SELECT row_to_json(t) FROM (SELECT * FROM orion_project_idea WHERE idea_id = '{idea.idea_id}') t"
    try:
        (publish or _publish_idea_bus)(idea)
    except Exception as exc:  # noqa: BLE001 - a bus error must reach Orion as words, not a traceback
        # A timeout can hit after the bus took it: look for the row before saying it was not saved.
        if not pr.wait_for_row(runner, sql, landed):
            why = " ".join(str(exc).split())[:200] or type(exc).__name__
            raise ProjectError(f"the bus did not take it ({why}). It may still land: check `project ideas` "
                               "before you write it again") from exc
        return True
    return pr.wait_for_row(runner, sql, landed)


def _unconfirmed(confirmed: bool) -> list[str]:
    return [] if confirmed else [f"UNCONFIRMED: no stored row after {pr.MIRROR_RETRY_AT_SEC[-1]:.1f}s; sql-writer may "
                                 "lag. Check `project ideas` before you write it again"]


def _check_write(command: str) -> str:
    """The turn's id. An idea is Orion's own words, so a shell outside a turn cannot put one on the shelf."""
    if not pr.enabled():
        raise ProjectError(f"project {command} is disabled ({pr.ENABLED_ENV}=false)")
    corr = pr.turn_correlation_id()
    if not corr:
        raise ProjectError(f"no turn id (ORION_TURN_CORRELATION_ID is unset): project {command} runs inside one of "
                           "Orion's turns. Not saved")
    return corr


def cmd_idea(title: str, why: str, from_want_id: Optional[str], runner: PsqlRunner, *,
             publish: Optional[IdeaPublishFn] = None, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    corr = _check_write("idea")
    _refuse_a_second(runner, title, from_want_id)
    idea = OrionProjectIdeaV1(title=title, why=why, from_want_id=from_want_id, written_corr=corr,
                              written_at=now or datetime.now(timezone.utc))
    confirmed = _save(idea, runner, publish)
    lines = [f"on the shelf {idea.idea_id}: {title}",
             f"it needs a scope card before it can start: project scope {idea.idea_id} {CARD_USAGE}"]
    return lines + _unconfirmed(confirmed), {**idea.model_dump(mode="json"), "mirror_confirmed": confirmed}


def cmd_scope(idea_id: str, card: dict[str, str], runner: PsqlRunner, *, publish: Optional[IdeaPublishFn] = None,
              now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    """Write or replace the card. Only while the idea is on the shelf: a running project changes its PLAN.md."""
    _check_write("scope")
    row = _find(runner, idea_id)
    idea = OrionProjectIdeaV1(
        idea_id=row["idea_id"], title=row["title"], why=row["why"], from_want_id=row.get("from_want_id") or None,
        written_corr=row.get("written_corr") or "",
        written_at=datetime.fromisoformat(row["written_at"].replace("Z", "+00:00")),
        card_at=now or datetime.now(timezone.utc), **card)
    confirmed = _save(idea, runner, publish)
    lines = [f"scope card {'replaced' if has_card(row) else 'written'} for {idea.idea_id}: {idea.title}",
             f"it can start when a project slot is free: project open --idea {idea.idea_id}"]
    return lines + _unconfirmed(confirmed), {**idea.model_dump(mode="json"), "mirror_confirmed": confirmed}


def cmd_ideas(runner: PsqlRunner, *, now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    ideas = read_ideas(runner)
    shelf = [i for i in ideas if on_shelf(i)]
    at = now or datetime.now(timezone.utc)
    lines = [f"{len(shelf)} idea(s) on the shelf, oldest first; {len(ideas) - len(shelf)} already became a project"]
    for idea in shelf:
        lines.append(f"{idea['idea_id']}  {age(idea.get('written_at'), at)}  "
                     f"{'card written' if has_card(idea) else 'no card yet'}  {quote(idea.get('title'), TITLE_MAX_CHARS)}")
        lines.append(f"  why: {quote(idea.get('why'), 200)}")
    return lines, {"ideas": ideas}


def cmd_open_idea(idea_id: str, runner: PsqlRunner, dig_home: Path, *, publish: Optional[PublishFn] = None,
                  now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    pr.check_can_open(runner, dig_home, publish=publish)
    idea = _find(runner, idea_id)
    if not has_card(idea):
        missing = [f for f in CARD_FIELDS if not (idea.get(f) or "").strip()]
        raise ProjectError(f"{idea['idea_id']} has no complete scope card (missing {', '.join(missing)}): "
                           f"project scope {idea['idea_id']} {CARD_USAGE}")
    return pr.cmd_open(idea["title"], idea["why"], runner, dig_home, idea_id=idea["idea_id"], publish=publish, now=now)


def cmd_open_new(title: str, why: str, from_want_id: Optional[str], card: dict[str, str], runner: PsqlRunner,
                 dig_home: Path, *, publish: Optional[PublishFn] = None, publish_idea: Optional[IdeaPublishFn] = None,
                 now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    """An idea and its project in one command. The idea row lands first, so every project names a stored idea."""
    pr.check_can_open(runner, dig_home, publish=publish)
    corr = _check_write("open")
    _refuse_a_second(runner, title, from_want_id)
    at = now or datetime.now(timezone.utc)
    idea = OrionProjectIdeaV1(title=title, why=why, from_want_id=from_want_id, written_corr=corr,
                              written_at=at, card_at=at, **card)
    if not _save(idea, runner, publish_idea):
        raise ProjectError(f"no project opened: the idea {idea.idea_id} was sent but is not stored yet. "
                           f"When `project ideas` shows it: project open --idea {idea.idea_id}")
    return pr.cmd_open(title, why, runner, dig_home, idea_id=idea.idea_id, publish=publish, now=now)


# --- the command line --------------------------------------------------------------------------

def _want_id(found: dict[str, str]) -> Optional[str]:
    value = found.get("--from")
    if value is not None and not WANT_ID_RE.fullmatch(value):
        raise ProjectError(f"--from takes a want id, want_<12 hex> (from `dig wants`), got {value!r}")
    return value


def run(args: list[str], runner: PsqlRunner, dig_home: Path) -> tuple[str, list[str], dict[str, Any]]:
    """``project ...`` -> (result file slug, lines, full result)."""
    if not args:
        raise ProjectError(USAGE)
    cmd, tail = args[0], args[1:]
    if cmd in ("list", "steps", "ideas"):
        if tail:
            raise ProjectError(f"project {cmd} takes no arguments")
        lines, full = (pr.cmd_list(runner, dig_home) if cmd == "list" else pr.cmd_steps(runner) if cmd == "steps"
                       else cmd_ideas(runner))
        return cmd, lines, full
    if cmd == "idea":
        lead, found = split_flags(tail, ["--why", "--from"])
        lines, full = cmd_idea(*_title_and_why(lead, found), _want_id(found), runner)
        return f"idea-{full['idea_id']}", lines, full
    if cmd == "scope":
        lead, found = split_flags(tail, CARD_FLAGS)
        lines, full = cmd_scope(check_idea_id(lead), _card(found), runner)
        return f"scope-{full['idea_id']}", lines, full
    if cmd == "open":
        lead, found = split_flags(tail, ["--idea", "--why", "--from", *CARD_FLAGS])
        if "--idea" in found:
            if lead or len(found) > 1:
                raise ProjectError(f"project open --idea takes only the idea id: its title, why and card are stored.\n{USAGE}")
            lines, full = cmd_open_idea(found["--idea"], runner, dig_home)
        else:
            lines, full = cmd_open_new(*_title_and_why(lead, found), _want_id(found), _card(found), runner, dig_home)
    elif cmd == "close":
        lead, found = split_flags(tail, ["--as", "--note"])
        _need(found, ["--as", "--note"])
        if found["--as"] not in ("done", "dropped"):
            raise ProjectError(f"--as is done or dropped, got {found['--as']!r}. Dropping is allowed and is not a failure")
        lines, full = pr.cmd_move("close", lead, f"{found['--as']}: {found['--note']}", runner, dig_home)
    elif cmd == "pause":
        lead, found = split_flags(tail, ["--note"])
        _need(found, ["--note"])
        lines, full = pr.cmd_move("pause", lead, f"paused: {found['--note']}", runner, dig_home)
    elif cmd == "resume":
        lead, _ = split_flags(tail, [])
        lines, full = pr.cmd_move("resume", lead, None, runner, dig_home)
    else:
        raise ProjectError(f"unknown project command {cmd!r}.\n{USAGE}")
    return f"{cmd}-{full['project_id']}", lines, full
