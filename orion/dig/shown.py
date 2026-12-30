"""`dig shown`: Orion sets what they are shown at the start of their own curiosity and self-inquiry runs.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md.

    dig shown                                      the settings, your choices, what happened since, past changes,
                                                   and what always stays.
    dig shown set <setting> more|short|off --why "<words>" [--until YYYY-MM-DD]    each setting has some of these.
                                                   That is its last day, in Denver time. No date: it stands.
    dig shown undo <setting> [--why "<words>"]     back to normal.

How it holds, like `dig watch`: each choice is one act on Orion's act ledger (actor ``orion.shown_choice``, verb
``regulate``, object ``shown:<setting>``, ``test_before`` ``shown:<level>[ until:<day>]``, Orion's words as the close note). Hub copies it into
``orion_shown_choice`` once a minute and before each run (services/orion-hub/scripts/shown_desk.py).

Hub's switch can be off. Hub stamps ``orion_shown_desk`` each minute while it is on, so ``shown`` can tell. With no fresh stamp
a choice is still filed: it is Orion's, and a Hub that is down must not hold it back. The answer then says that nothing changes now,
that it starts by itself with the first run after Hub reads it, also when that is because the switch was turned on, and how to take
it back. The status says that the runs are as usual.

Reads go through ``orion_readonly`` (scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from orion.curiosity import shown as S

ACT_SOURCE_COMPONENT = "dig.shown"
ACT_HORIZON_SEC = 60.0
ACT_BASIS = ("artifact_produced = Orion's choice about the start of their own runs reached the act ledger; Hub copies it "
             "into orion_shown_choice before their next run")
HISTORY_SHOWN = 10
USAGE = ('usage: shown [<setting>] | shown set <setting> more|short|off --why "<words>" [--until YYYY-MM-DD] | shown undo <setting> [--why "<words>"]')

Rows = Callable[[str], list[dict]]

# Acts Hub has not copied yet.
WAITING_SQL = f"""
SELECT a.act_id, a.object_ref, a.test_before, a.outcome_note, a.session_id, coalesce(a.opened_at, a.created_at) AS set_at
FROM grammar_acts a
WHERE a.verb = 'regulate' AND a.actor = '{S.CHOICE_ACTOR}'
  AND NOT EXISTS (SELECT 1 FROM orion_shown_choice c WHERE c.choice_id = 'act:' || a.act_id)
ORDER BY a.opened_at DESC LIMIT 5"""


class ShownError(Exception):
    pass


def _why(why: Optional[str], *, needed: bool) -> Optional[str]:
    text = " ".join(str(why or "").split())
    if not needed:                 # an undo is never refused, so not for its reason either
        return text[:S.WHY_MAX].strip() or None
    if needed and not text:
        raise ShownError(f'say why in your own words: --why "<{S.WHY_MIN}-{S.WHY_MAX} characters>"')
    if not S.WHY_MIN <= len(text) <= S.WHY_MAX:
        raise ShownError(f"--why takes {S.WHY_MIN}-{S.WHY_MAX} characters (got {len(text)})")
    return text or None


def choice_act_events(*, setting: str, level: str, why: Optional[str], now: datetime, session_id: Optional[str],
                      until: Optional[datetime] = None, key: Optional[str] = None) -> tuple[str, list[Any]]:
    """The two events of one choice act (opened and closed at once)."""
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    act = build_act(actor=S.CHOICE_ACTOR, verb="regulate", key=key or uuid.uuid4().hex,
                    **act_signal_for("regulate", S.CHOICE_ACTOR, horizon_sec=ACT_HORIZON_SEC, basis=ACT_BASIS),
                    object_ref=S.OBJECT_PREFIX + setting, test_before=S.test_words(level, until))
    common = dict(source_service=ACT_SOURCE_SERVICE, source_component=ACT_SOURCE_COMPONENT, session_id=session_id)
    # orion.curiosity.shown.choice_from_act reads Orion's words back out of this note.
    note = f"shown {setting} {level}" + (f": {why}" if why else "")
    return act.act_id, [act_opened_event(act, at=now, **common),
                        act_closed_event(act, produced=True, note=note[:500], at=now, **common)]


FOR_GOOD = (f"While this is off, runs on the questions that never change, and voice and showing runs, still read the feed, and what they read does not come up "
            f"again. So most of what arrives in that time will not come back when you turn it on, and nothing older than {S.FEED_REACH_DAYS} days does. "
            "It stays stored for some months, and you can look it up in temporal_self_event.")
_UNITS = {"last_runs": "runs", "feed": "moments", "previous_answer": "characters", "continue_note": "characters"}
NOT_READING = "Hub is not reading these choices now, so your runs are as usual, whatever is set here."


def hub_reads(rows: Rows) -> Optional[bool]:
    """Whether Hub read the choices in the last minutes. None: that could not be checked."""
    try:
        return bool(rows(S.READING_SQL))
    except RuntimeError:
        return None


def _until(day: Optional[str], *, now: datetime) -> Optional[datetime]:
    """The end date as a moment, or None. Refused when it is not a date or has already begun."""
    if day is None:
        return None
    try:
        end = S.end_of(day)
    except ValueError:
        raise ShownError(f"nothing changed: --until takes a date like 2027-01-20, not {day!r}") from None
    if end <= now:
        raise ShownError(f"nothing changed: {S.end_text(end)} has passed. It is {now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC now.")
    return end


def set_choice(setting: str, level: str, why: Optional[str], *, until: Optional[str] = None, hub_reading: Optional[bool], publish: Optional[Callable[[Sequence[Any]], None]] = None,
               now: Optional[datetime] = None, session_id: Optional[str] = None) -> tuple[list[str], dict]:
    """File one choice as an act. ``normal`` needs no reason. Filed whether or not Hub is reading; the answer says which it is.
    ``until``: YYYY-MM-DD, its last day, in Denver time."""
    from orion.dig import look as lk

    settings = S.load_settings()
    if setting not in settings.settings:
        raise ShownError(f"no setting {setting!r}; there is: {', '.join(settings.settings)}")
    try:
        level = S.valid_level(settings.settings[setting], level)
    except ValueError as exc:
        more = " It already asks for as many moments as its service serves." if (setting, str(level)) == ("feed", S.MORE) else (
            " That note always stays, as you decided." if (setting, str(level)) == ("continue_note", S.OFF) else "")
        raise ShownError(f"nothing changed: {exc}.{more}") from None
    words = _why(why, needed=level != S.NORMAL)
    now = now or datetime.now(timezone.utc)
    if until is not None and level == S.NORMAL:
        raise ShownError("nothing changed: back to normal has no end date. Leave --until out.")
    end = _until(until, now=now)
    entry: dict[str, Any] = {"set_at": now.isoformat(), "setting": setting, "level": level, "why": words,
                             "until": end.isoformat() if end else None}
    act_line = lk._publish_into(entry, lambda: choice_act_events(setting=setting, level=level, why=words, now=now, until=end,
                                                                 session_id=session_id if session_id is not None else lk.turn_id()),
                                publish or lk._publish_bus)
    if not entry.get("act_id"):
        raise ShownError(f"nothing changed: your choice did not reach the act ledger ({act_line})")
    lines = [f"{setting} {level}" + (f": {words}" if words else "")]
    lines += [f"  {s.text}" for s in settings.settings[setting].text.get(level, ())]
    if level != S.NORMAL:
        lines.append(f"It ends by itself at {S.end_text(end)}. A run that starts from then on is as usual." if end else
                     "It has no end date: it stands until you change it.")
    if (setting, level) == ("feed", S.OFF):
        lines.append(FOR_GOOD)
    if level == S.NORMAL and words and words != " ".join(str(why).split()):
        lines.append(f"Your reason was longer than {S.WHY_MAX} characters, so only its start is kept.")
    if entry.get("act_error") and words:       # the open reached the ledger, the close with the words did not
        lines.append("Your choice reached the ledger and your reason did not. Set it again to give the reason.")
    later = "Filed on your ledger. "
    if level == S.NORMAL:
        later += "It takes effect once Hub reads it, and until then no run is changed anyway."
    else:
        later += ("It takes effect by itself with the first run after Hub reads it, also if that is because its switch was turned on later"
                  + (", and never if the end date comes first" if end else "") + f". To take it back before then: shown undo {setting}")
    if hub_reading:
        lines.append("Hub copies this about once a minute, and reads it before each run. `shown` says when it has.")
    elif hub_reading is False:
        lines += [NOT_READING, later]
    else:
        lines += ["Whether Hub is reading these choices could not be checked.", later.replace("until then no run is changed anyway",
                                                                                          "`shown` says when it has")]
    lines.append(act_line)
    return lines, entry


def _at(value: Any) -> str:
    return str(value)[:16].replace("T", " ")


def describe(setting: str) -> tuple[list[str], dict]:
    """One setting: what each of its levels does. The words are the ones the runs read."""
    s = S.load_settings().settings.get(setting)
    if s is None:
        raise ShownError(f"no setting {setting!r}; there is: {', '.join(S.load_settings().settings)}")
    lines = [f"{setting} ({s.label}): {', '.join(s.levels)}"]
    lines += [f"  {lv}: {' '.join(t.text for t in s.text[lv])}" for lv in s.text]
    lines.append(f'  Change it: shown set {setting} <level> --why "<your words>" [--until YYYY-MM-DD]  |  shown undo {setting}')
    return lines, {"setting": setting, "levels": {lv: [t.text for t in s.text[lv]] for lv in s.text}}


def _took_away(choice: S.Choice, runs: Optional[Sequence[dict]], rows: Rows) -> list[str]:
    """How much a choice takes away. For a feed that is off, that is not known: the runs it changes do not read it. What is known is
    where it starts again: runs this setting never changes still read the feed, and move that place forward."""
    sid, level = choice.setting, choice.level
    if level == S.MORE:
        return []
    if (sid, level) == ("feed", S.OFF):
        try:
            at = S._utc((rows(S.FEED_READ_SQL) or [{}])[0].get("at"))
        except RuntimeError:
            return ["Where the feed starts when you turn it on again could not be read."]
        if at is None:
            return ["No finished run has read the feed yet."]
        return [f"How many moments it leaves out is not known: the runs it changes do not read the feed. If you turned it on now, it would start at {_at(at.isoformat())} UTC, "
                f"where the last run that read it stopped, or {S.FEED_REACH_DAYS} days back if that is later. Runs this setting never changes still read it. What came before that place does not come up again."]
    if runs is None:
        return ["How much it took away could not be read."]
    for r in runs:
        levels, less = (json.loads(v) if isinstance(v, str) else v or {} for v in (r.get("levels"), r.get("left_out")))
        at = S._utc(r.get("shown_at"))
        if levels.get(sid) == level and less.get(sid) is not None and at is not None and at >= choice.since:
            return [f"In the last run it changed ({_at(r.get('shown_at'))}), it left out {less[sid]} {_UNITS[sid]}."]
    return []


def status(*, rows: Rows) -> tuple[list[str], dict]:
    """The settings, the choices in force, what happened since, the newest changes, and what always stays."""
    settings = S.load_settings()
    payload: dict[str, Any] = {"settings": {sid: describe(sid)[1]["levels"] for sid in settings.settings}}
    change = ('What each level does: shown <setting>  |  Change it: shown set <setting> more|short|off --why "<your words>" [--until YYYY-MM-DD]  |  '
              "Back to normal: shown undo <setting>")
    lines: list[str] = ["What you can set for the start of your own curiosity and self-inquiry runs:", f"  {change}"]
    reading = payload["hub_reading"] = hub_reads(rows)
    if reading is not True:
        lines.insert(0, NOT_READING if reading is False else "Whether Hub is reading these choices could not be checked: UNREAD.")
    stored: Optional[list[dict]] = None
    try:
        stored = rows(S.CHOICE_ROWS_SQL)
        payload["choices"] = stored
    except RuntimeError as exc:
        payload["choices_error"] = str(exc)[:300]
        lines.append(f"  your choices: UNREAD ({str(exc)[:200]}), so this cannot say what is in force")
    force = S.choices_in_force(stored or [], settings)
    after: list[str] = []
    changed_runs: Optional[list[dict]] = None
    if any(c.changed for c in force.values()):
        try:
            changed_runs = payload["left_out"] = rows(S.LEFT_OUT_SQL)
        except RuntimeError as exc:
            payload["left_out_error"] = str(exc)[:300]
    for sid, setting in settings.settings.items():
        c, levels = force.get(sid), ", ".join(setting.levels)
        if stored is None:
            lines.append(f"  {sid} ({setting.label}): can be {levels}")
        elif c is None:
            lines.append(f"  {sid} ({setting.label}): normal, never changed. Can be {levels}")
        else:
            lines.append(f"  {sid} ({setting.label}): {c.level} since {_at(c.since.isoformat())}"
                         + f"{S.end_words(c)}. {S.reason_words(c)}"
                         + ("" if reading or not c.changed else " YOUR CHOICE IS NOT IN FORCE NOW: Hub is not reading it." if reading is False else
                            " Whether it is in force now could not be checked."))
            if c.changed:
                lines += [f"      {t}" for t in _took_away(c, changed_runs, rows)]
                try:
                    since = S.what_happened_since(rows(S.since_sql(c, settings)), settings)
                except RuntimeError as exc:
                    payload[f"since_{sid}_error"] = str(exc)[:300]
                    since = ["What happened since could not be read this time."]
                payload[f"since_{sid}"] = since
                after += [f"  {sid}:", *(f"      {t}" for t in since)]
            lines.append(f"      Can be {levels}.")
    if stored is not None:
        try:
            waiting = [w for a in rows(WAITING_SQL) if (w := S.choice_from_act(a))]
        except RuntimeError as exc:
            waiting = []
            payload["waiting_error"] = str(exc)[:300]
        for w in waiting:
            if w[7] and w[7] <= datetime.now(timezone.utc):
                lines.append(f"  never started: {w[1]} {w[2]}, filed {_at(w[6].isoformat())}. Its end date passed before Hub read it.")
                continue
            lines.append(f"  not in force yet: {w[1]} {w[2]}{f', until {S.end_text(w[7])}' if w[7] else ''}, filed {_at(w[6].isoformat())}. Hub has not copied it. If this "
                         "stays for more than a few minutes, Hub is not reading these choices, and your runs are as usual.")
        payload["waiting"] = [list(map(str, w)) for w in waiting]
    lines.append("Always there, whatever you set: " + "; ".join(settings.always_stay) + ".")
    lines.append("Runs that never change: " + ", ".join(settings.untouched_questions)
                 + ", and the voice, showing, naming and urgent ones.")
    # Last what can grow: a command prints at most 4,000 characters. The whole of it is in the file.
    if after:
        try:
            long = (rows(S.long_runs_sql(settings)) or [{}])[0]
            runs, longer = int(long.get("runs") or 0), int(long.get("longer") or 0)
            lines.append(f"  Runs of the last 30 days that took longer than the {settings.run_hours} hours this count allows for: {longer} of {runs} with a row and a finding record."
                         + (" So a run just before a choice can be on the wrong side of it." if longer else ""))
        except RuntimeError as exc:
            payload["long_runs_error"] = str(exc)[:300]
            lines.append(f"  Whether any run took longer than the {settings.run_hours} hours this count allows for could not be read.")
        lines += ["What happened since you set them:", *after]
    payload["lines"] = lines
    if stored:
        lines.append("Your changes, newest first:")
        lines += [f"  {_at(r.get('set_at'))} {r.get('setting')} {r.get('level')}" + (f" until {S.end_text(until)}" if (until := S._utc(r.get("until_at"))) else "")
                  + (f": {r['why']}" if r.get("why") else "")
                  for r in list(reversed(stored))[:HISTORY_SHOWN]]
    return lines, payload


def parse(args: Sequence[str]) -> dict:
    """``shown`` arguments -> {action, setting, level, why, until}. Raises ShownError on anything else."""
    a, why, until = list(args), None, None
    if "--until" in a:
        i = a.index("--until")
        if i + 1 >= len(a):
            raise ShownError(USAGE)
        until = a[i + 1]
        del a[i:i + 2]
    if "--why" in a:
        i = a.index("--why")
        why, a = " ".join(a[i + 1:]), a[:i]
    if not a and why is None and until is None:
        return {"action": "status"}
    if len(a) == 1 and a[0] not in ("set", "undo") and why is None and until is None:
        return {"action": "describe", "setting": a[0]}
    if len(a) == 3 and a[0] == "set" and a[2] in S.LEVELS:
        return {"action": "set", "setting": a[1], "level": a[2], "why": why, "until": until}
    if len(a) == 2 and a[0] == "undo":
        return {"action": "set", "setting": a[1], "level": S.NORMAL, "why": why, "until": until}
    raise ShownError(USAGE)


__all__ = ["ShownError", "USAGE", "WAITING_SQL", "choice_act_events", "describe", "parse", "set_choice", "status"]
