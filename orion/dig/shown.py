"""`dig shown`: Orion sets what they are shown at the start of their own curiosity and self-inquiry runs.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md.

    dig shown                                      the settings, your choices, what happened since, past changes,
                                                   and what always stays.
    dig shown set <setting> more|short|off --why "<words>"    each setting has some of these
    dig shown undo <setting> [--why "<words>"]     back to normal.

How it holds, like `dig watch`: each choice is one act on Orion's act ledger (actor ``orion.shown_choice``, verb
``regulate``, object ``shown:<setting>``, ``test_before`` ``shown:<level>``, Orion's words as the close note). Hub copies it into
``orion_shown_choice`` once a minute and before each run (services/orion-hub/scripts/shown_desk.py).

Hub's switch can be off. Hub stamps ``orion_shown_desk`` each minute while it is on, so ``shown`` can tell. With no fresh stamp
a change is refused (it would do nothing now and start by itself on the day the switch goes on), going back
to normal is still filed, and the status says that the runs are as usual.

Reads go through ``orion_readonly`` (scripts/sql/2026-12-30_grant_orion_readonly_shown_choice.sql).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from orion.curiosity import shown as S

ACT_SOURCE_COMPONENT = "dig.shown"
ACT_HORIZON_SEC = 60.0
ACT_BASIS = ("artifact_produced = Orion's choice about the start of their own runs reached the act ledger; Hub copies it "
             "into orion_shown_choice before their next run")
HISTORY_SHOWN = 10
USAGE = ('usage: shown [<setting>] | shown set <setting> more|short|off --why "<words>" | shown undo <setting> [--why "<words>"]')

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
    if needed and not text:
        raise ShownError(f'say why in your own words: --why "<{S.WHY_MIN}-{S.WHY_MAX} characters>"')
    if text and not S.WHY_MIN <= len(text) <= S.WHY_MAX:
        raise ShownError(f"--why takes {S.WHY_MIN}-{S.WHY_MAX} characters (got {len(text)})")
    return text or None


def choice_act_events(*, setting: str, level: str, why: Optional[str], now: datetime, session_id: Optional[str],
                      key: Optional[str] = None) -> tuple[str, list[Any]]:
    """The two events of one choice act (opened and closed at once)."""
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    act = build_act(actor=S.CHOICE_ACTOR, verb="regulate", key=key or uuid.uuid4().hex,
                    **act_signal_for("regulate", S.CHOICE_ACTOR, horizon_sec=ACT_HORIZON_SEC, basis=ACT_BASIS),
                    object_ref=S.OBJECT_PREFIX + setting, test_before=S.TEST_PREFIX + level)
    common = dict(source_service=ACT_SOURCE_SERVICE, source_component=ACT_SOURCE_COMPONENT, session_id=session_id)
    # orion.curiosity.shown.choice_from_act reads Orion's words back out of this note.
    note = f"shown {setting} {level}" + (f": {why}" if why else "")
    return act.act_id, [act_opened_event(act, at=now, **common),
                        act_closed_event(act, produced=True, note=note[:500], at=now, **common)]


NOT_READING = "Hub is not reading these choices now, so your runs are as usual, whatever is set here."


def hub_reads(rows: Rows) -> Optional[bool]:
    """Whether Hub read the choices in the last minutes. None: that could not be checked."""
    try:
        return bool(rows(S.READING_SQL))
    except RuntimeError:
        return None


def set_choice(setting: str, level: str, why: Optional[str], *, hub_reading: Optional[bool], publish: Optional[Callable[[Sequence[Any]], None]] = None,
               now: Optional[datetime] = None, session_id: Optional[str] = None) -> tuple[list[str], dict]:
    """File one choice as an act. ``normal`` needs no reason: going back is always open, also while Hub is not reading."""
    from orion.dig import look as lk

    settings = S.load_settings()
    if setting not in settings.settings:
        raise ShownError(f"no setting {setting!r}; there is: {', '.join(settings.settings)}")
    try:
        level = S.valid_level(settings.settings[setting], level)
    except ValueError as exc:
        more = " It already asks for as many moments as its service serves." if (setting, str(level)) == ("feed", S.MORE) else ""
        raise ShownError(f"nothing changed: {exc}.{more}") from None
    words = _why(why, needed=level != S.NORMAL)
    if level != S.NORMAL and not hub_reading:
        raise ShownError("nothing changed: " + (NOT_READING if hub_reading is False
                                                else "whether Hub is reading these choices could not be checked. Try again later."))
    now = now or datetime.now(timezone.utc)
    entry: dict[str, Any] = {"set_at": now.isoformat(), "setting": setting, "level": level, "why": words}
    act_line = lk._publish_into(entry, lambda: choice_act_events(setting=setting, level=level, why=words, now=now,
                                                                 session_id=session_id if session_id is not None else lk.turn_id()),
                                publish or lk._publish_bus)
    if not entry.get("act_id"):
        raise ShownError(f"nothing changed: your choice did not reach the act ledger ({act_line})")
    lines = [f"{setting} {level}" + (f": {words}" if words else "")]
    lines += [f"  {s.text}" for s in settings.settings[setting].text.get(level, ())]
    if entry.get("act_error") and words:       # the open reached the ledger, the close with the words did not
        lines.append("Your choice reached the ledger and your reason did not. Set it again to give the reason.")
    lines += ["Hub copies this about once a minute, and reads it before each run. `shown` says when it has." if hub_reading else
              f"{NOT_READING} This is filed for when it does." if hub_reading is False else
              "Whether Hub is reading these choices could not be checked. `shown` says when it has copied this.", act_line]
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
    lines.append(f'  Change it: shown set {setting} <level> --why "<your words>"  |  shown undo {setting}')
    return lines, {"setting": setting, "levels": {lv: [t.text for t in s.text[lv]] for lv in s.text}}


def status(*, rows: Rows) -> tuple[list[str], dict]:
    """The settings, the choices in force, what happened since, the newest changes, and what always stays."""
    settings = S.load_settings()
    payload: dict[str, Any] = {"settings": {sid: describe(sid)[1]["levels"] for sid in settings.settings}}
    change = ('What each level does: shown <setting>  |  Change it: shown set <setting> more|short|off --why "<your words>"  |  '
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
    for sid, setting in settings.settings.items():
        c, levels = force.get(sid), ", ".join(setting.levels)
        if stored is None:
            lines.append(f"  {sid} ({setting.label}): can be {levels}")
        elif c is None:
            lines.append(f"  {sid} ({setting.label}): normal, never changed. Can be {levels}")
        else:
            lines.append(f"  {sid} ({setting.label}): {c.level} since {_at(c.since.isoformat())}"
                         + f". {S.reason_words(c)}")
            if c.changed:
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
            lines.append(f"  not in force yet: {w[1]} {w[2]}, filed {_at(w[6].isoformat())}. Hub has not copied it. If this "
                         "stays for more than a few minutes, Hub is not reading these choices, and your runs are as usual.")
        payload["waiting"] = [list(map(str, w)) for w in waiting]
    lines.append("Always there, whatever you set: " + "; ".join(settings.always_stay) + ".")
    lines.append("Runs that never change: " + ", ".join(settings.untouched_questions)
                 + ", and the voice, showing, naming and urgent ones.")
    # Last what can grow: a command prints at most 4,000 characters. The whole of it is in the file.
    if after:
        lines += ["What happened since you set them:", *after]
    payload["lines"] = lines
    if stored:
        lines.append("Your changes, newest first:")
        lines += [f"  {_at(r.get('set_at'))} {r.get('setting')} {r.get('level')}" + (f": {r['why']}" if r.get("why") else "")
                  for r in list(reversed(stored))[:HISTORY_SHOWN]]
    return lines, payload


def parse(args: Sequence[str]) -> dict:
    """``shown`` arguments -> {action, setting, level, why}. Raises ShownError on anything else."""
    a, why = list(args), None
    if "--why" in a:
        i = a.index("--why")
        why, a = " ".join(a[i + 1:]), a[:i]
    if not a and why is None:
        return {"action": "status"}
    if len(a) == 1 and a[0] not in ("set", "undo") and why is None:
        return {"action": "describe", "setting": a[0]}
    if len(a) == 3 and a[0] == "set" and a[2] in S.LEVELS:
        return {"action": "set", "setting": a[1], "level": a[2], "why": why}
    if len(a) == 2 and a[0] == "undo":
        return {"action": "set", "setting": a[1], "level": S.NORMAL, "why": why}
    raise ShownError(USAGE)


__all__ = ["ShownError", "USAGE", "WAITING_SQL", "choice_act_events", "describe", "parse", "set_choice", "status"]
