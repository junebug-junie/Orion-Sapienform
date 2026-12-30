"""What Orion set for the start of their own curiosity and self-inquiry runs. Pure, no I/O but the settings file.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md. The settings are data
(``config/curiosity/shown_settings.yaml``). A choice is an act on Orion's ledger (``dig shown``, orion/dig/shown.py),
copied by Hub into ``orion_shown_choice`` (services/orion-hub/scripts/shown_desk.py) and read before each run.

The two prompt builders take a ``RunShown``, or None for a normal run. None gives the prompt of before this existed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.orion_day.window import orion_day_window
from orion.schemas.orion_day import ORION_DAY_TIMEZONE

SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "curiosity" / "shown_settings.yaml"

CHOICE_ACTOR = "orion.shown_choice"
OBJECT_PREFIX = "shown:"
TEST_PREFIX = "shown:"
NORMAL, MORE, SHORT, OFF = "normal", "more", "short", "off"
CHANGES = (MORE, SHORT, OFF)
UNTIL_MARK = " until:"
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LEVELS = (NORMAL, *CHANGES)
WHY_MIN, WHY_MAX = 3, 200
_SETTING_ID = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
LINE_NAMES = {"investigate": "curiosity runs", "self_inquiry": "self-inquiry runs"}

HEADER = "WHAT YOU SET FOR THE START OF THESE RUNS"


@dataclass(frozen=True)
class Say:
    """One sentence. ``only``: said only in that kind of run, or only where Orion's graph can be written ("graph")."""

    text: str
    only: str = ""

    def fits(self, line: str, graph: bool) -> bool:
        return not self.only or (graph if self.only == "graph" else self.only == line)


@dataclass(frozen=True)
class Setting:
    """``text`` holds the levels this setting has besides normal: level -> what the prompt says to Orion about it.
    ``card``: what Hub's card says to Juniper about the same level."""

    setting_id: str
    label: str
    card_label: str
    sections: tuple[str, ...]
    limits: Mapping[str, int]
    text: Mapping[str, tuple["Say", ...]]
    card: Mapping[str, str]

    @property
    def levels(self) -> tuple[str, ...]:
        return (NORMAL, *(lv for lv in CHANGES if lv in self.text))


@dataclass(frozen=True)
class Section:
    at: str                                 # file:function
    runs: tuple[str, ...]                   # the kinds of run whose prompt has it


@dataclass(frozen=True)
class Settings:
    sections: Mapping[str, Section]
    settings: Mapping[str, Setting]
    always_stay: tuple[str, ...]
    untouched_questions: Mapping[str, str]
    run_hours: int
    before_days: int
    own_days: int

    def in_run(self, setting_id: str, line: str) -> bool:
        """Whether that kind of run has anything this setting changes."""
        setting = self.settings.get(setting_id)
        return setting is not None and any(line in self.sections[s].runs for s in setting.sections)

    def of_section(self, section: str) -> Optional[Setting]:
        return next((s for s in self.settings.values() if section in s.sections), None)


def _say(raw: Any, limits: Mapping[str, int]) -> Say:
    text, only = (raw["say"], raw["only"]) if isinstance(raw, Mapping) else (raw, "")
    if only and only != "graph" and only not in LINE_NAMES:
        raise ValueError(f"not a kind of run: {only!r}")
    return Say(str(text).format(**limits), str(only))


def _always_stay(raw: Any) -> tuple[tuple[str, ...], dict[str, frozenset[str]]]:
    """What always stays, as told, and what holds it: each function that writes one of these -> the levels it may still have."""
    says, kept = [], {}
    for item in raw or ():
        says.append(str(item["say"]))
        for at in item["at"]:
            kept[str(at)] = frozenset(str(lv) for lv in item.get("may_be") or ())
    if any(OFF in may for may in kept.values()):
        raise ValueError("something that always stays may never be off")
    return tuple(says), kept


def parse_settings(raw: Mapping[str, Any]) -> Settings:
    """The settings file, checked. A section in two settings, one that no function writes, or one that always stays is refused."""
    always_stay, kept = _always_stay(raw.get("always_stay"))
    sections = {str(k): Section(str(v["at"]), tuple(str(r) for r in v["runs"])) for k, v in (raw.get("sections") or {}).items()}
    if any(r not in LINE_NAMES for s in sections.values() for r in s.runs):
        raise ValueError("a section names a kind of run that does not exist")
    settings: dict[str, Setting] = {}
    taken: set[str] = set()
    for sid, body in (raw.get("settings") or {}).items():
        if not _SETTING_ID.match(str(sid)):
            raise ValueError(f"not a setting id: {sid!r}")
        mine = tuple(str(s) for s in body.get("sections") or ())
        unknown = [s for s in mine if s not in sections]
        if unknown or taken & set(mine):
            raise ValueError(f"setting {sid}: unknown or shared sections {unknown or sorted(taken & set(mine))}")
        taken |= set(mine)
        limits = {str(k): int(v) for k, v in (body.get("limits") or {}).items()}
        if any(v < 1 for v in limits.values()):
            raise ValueError(f"setting {sid}: a limit below 1")
        levels = [lv for lv in CHANGES if lv in body]
        if not levels or set(levels) != set(body["card"]):
            raise ValueError(f"setting {sid}: its levels {levels} and its card do not match")
        for at in (sections[s].at for s in mine):
            if at in kept and not set(levels) <= kept[at]:
                raise ValueError(f"setting {sid}: {at} always stays, so it cannot be {', '.join(sorted(set(levels) - kept[at]))}")
        text = {lv: tuple(_say(t, limits) for t in body[lv]) for lv in levels}
        card = {lv: str(body["card"][lv]).format(**limits) for lv in levels}
        settings[str(sid)] = Setting(str(sid), str(body["label"]), str(body.get("card_label") or body["label"]), mine, limits, text, card)
    since = {k: int((raw.get("since") or {})[k]) for k in ("run_hours", "before_days", "own_days")}
    if min(since.values()) < 1:
        raise ValueError(f"since: a number below 1 in {since}")
    return Settings(sections=sections, settings=settings,
                    always_stay=always_stay,
                    untouched_questions={str(k): str(v) for k, v in (raw.get("untouched_questions") or {}).items()},
                    **since)


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    import yaml

    return parse_settings(yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8")))


def untouched_question(question_id: Optional[str], settings: Optional[Settings] = None) -> bool:
    """True for a self-inquiry question whose run is never changed: the trial's, voice and showing."""
    from orion.curiosity.self_question_pool import is_voice_question
    from orion.curiosity.self_showing import is_showing_question

    qid = str(question_id or "").strip()
    if not qid:
        return False
    settings = settings or load_settings()
    return qid in settings.untouched_questions or is_voice_question(qid) or is_showing_question(qid)


# --- choices ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Choice:
    """The choice in force for one setting. ``since``: when this level began. ``why``: the newest reason given for it.
    ``until``: when it ends by itself, None when it stands. ``ended``: this is normal because that level reached its end."""

    setting: str
    level: str
    since: datetime
    why: Optional[str] = None
    until: Optional[datetime] = None
    ended: Optional[str] = None

    @property
    def changed(self) -> bool:
        return self.level != NORMAL


def _utc(value: Any) -> Optional[datetime]:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def valid_level(setting: Setting, level: str) -> str:
    word = str(level or "").strip().lower()
    if word not in setting.levels:
        raise ValueError(f"{setting.setting_id} can be {', '.join(setting.levels)}, not {level!r}")
    return word


def end_of(day: str) -> datetime:
    """An end date (YYYY-MM-DD) as the moment the choice ends: when that day is over where Orion's days are counted, the same day
    as the letter's (orion_day_window). ValueError on anything else."""
    if not _DAY.match(str(day or "")):
        raise ValueError(f"not a date: {day!r}")
    try:
        return orion_day_window(date.fromisoformat(day)).window_end
    except OverflowError:                              # 9999-12-31: no day comes after it
        raise ValueError(f"not a date this can use: {day!r}") from None


def _last_day(until: datetime) -> date:
    return (until - timedelta(microseconds=1)).astimezone(ZoneInfo(ORION_DAY_TIMEZONE)).date()


def end_text(until: datetime) -> str:
    """That moment in words, the same in the command, the runs, the stance line and the card: local first, UTC beside it."""
    local, utc = until.astimezone(ZoneInfo(ORION_DAY_TIMEZONE)), until.astimezone(timezone.utc)
    return f"the end of {_last_day(until)} in Denver ({local:%Y-%m-%d %H:%M} there, {utc:%Y-%m-%d %H:%M} UTC)"


def test_words(level: str, until: Optional[datetime] = None) -> str:
    """What the act says in ``test_before``: the level, and the end date when there is one. ``choice_from_act`` reads it."""
    return TEST_PREFIX + level + (f"{UNTIL_MARK}{_last_day(until)}" if until else "")


def choice_from_act(act: Mapping[str, Any]) -> Optional[tuple]:
    """An ``orion_shown_choice`` row (choice_id, setting, level, why, act_id, correlation_id, set_at, until_at) from one
    ``orion.shown_choice`` act row, or None. The note is ``shown <setting> <level>[: <Orion's words>]``."""
    ref, test = str(act.get("object_ref") or ""), str(act.get("test_before") or "")
    setting = ref[len(OBJECT_PREFIX):] if ref.startswith(OBJECT_PREFIX) else ""
    level, dated, day = (test[len(TEST_PREFIX):] if test.startswith(TEST_PREFIX) else "").partition(UNTIL_MARK)
    at = _utc(act.get("set_at"))
    if not _SETTING_ID.match(setting) or level not in LEVELS or at is None or not act.get("act_id"):
        return None
    try:
        until = end_of(day) if dated else None
    except ValueError:                                 # never taken as a choice with no end
        return None
    note, prefix = str(act.get("outcome_note") or "").strip(), f"shown {setting} {level}"
    why = note[len(prefix):].lstrip(": ").strip() if note.startswith(prefix) else ""
    return (f"act:{act['act_id']}", setting, level, why[:WHY_MAX] or None, act["act_id"], act.get("session_id"), at, until)


def _as_of(choice: Choice, at: datetime) -> Choice:
    """The choice at that moment: one that has reached its end is normal again, since then."""
    if choice.until is None or not choice.changed or choice.until > at:
        return choice
    return Choice(choice.setting, NORMAL, choice.until, choice.why, None, choice.level)


def choices_in_force(rows: Iterable[Mapping[str, Any]], settings: Optional[Settings] = None, *,
                     now: Optional[datetime] = None) -> dict[str, Choice]:
    """``orion_shown_choice`` rows -> the choice in force for each setting ever changed, in the file's order, at ``now``.
    A row for a setting the file no longer has, or for a level it never had, counts for nothing. A choice past its end date is
    normal here, so the runs, the stance line, the card and ``dig shown`` all see the same thing and nobody has to undo it."""
    settings, now = settings or load_settings(), now or datetime.now(timezone.utc)
    good = [(at, str(r.get("choice_id") or ""), str(r["setting"]), str(r["level"]), r.get("why"), _utc(r.get("until_at"))) for r in rows
            if (at := _utc(r.get("set_at"))) is not None and r.get("setting") in settings.settings
            and r.get("level") in settings.settings[r["setting"]].levels]
    out: dict[str, Choice] = {}
    for at, _id, setting, level, why, until in sorted(good, key=lambda g: g[:2]):
        words = " ".join(str(why or "").split()) or None
        prev = _as_of(out[setting], at) if setting in out else None
        if level == NORMAL and (prev is None or prev.ended):
            continue                                   # normal to normal: nothing changed
        if prev is not None and prev.level == level:   # the same again: the newest end date holds, also when it is none
            out[setting] = replace(prev, why=words or prev.why, until=until)
        else:
            out[setting] = Choice(setting, level, at, words, until)
    return {sid: _as_of(out[sid], now) for sid in settings.settings if sid in out}


# --- what happened since ------------------------------------------------------------------------

def since_sql(choice: Choice, settings: Optional[Settings] = None) -> str:
    """One read for ``what_happened_since``: side, line, held, recorded, question_ref, novelty, nearest. "after" is every run since the
    choice began. "before" is the runs with a finding record in the days before it, with the setting at normal.

    ``held``, after: changed (the choice changed this run), unchanged (Hub knew the choice, and it had nothing to change), earlier (an
    earlier choice for this setting was in the run), late (Hub had read the choices and this one was not there yet), unread (Hub could
    not read them), no_record (a finished run with no row, so nobody knows). Before: at_normal, or no_record. A finding record is
    written when the run ends, so a run with no row can have begun up to ``run_hours`` before it: it is a no_record when a choice was in
    force at any time in those hours. None of these words is printed.

    ``nearest``: own_recent when the run's nearest earlier writing (curiosity_finding_register.nearest_ref, "<kind>:<key>") is a finding
    or answer of Orion's from the ``own_days`` before this run, else other. Its date is when it was first stored in
    curiosity_novelty_corpus, which is within hours of its run. (Its written_at is empty for all but letters.)"""
    settings = settings or load_settings()
    if not _SETTING_ID.match(choice.setting) or choice.level not in LEVELS:
        raise ValueError(f"not a choice: {choice!r}")
    at = f"'{choice.since.astimezone(timezone.utc).isoformat()}'::timestamptz"
    lines = ", ".join(f"'{ln}'" for ln in LINE_NAMES if settings.in_run(choice.setting, ln)) or "NULL"
    return f"""
WITH held AS (
  SELECT c.level, c.set_at, c.until_at, lead(c.set_at) OVER (ORDER BY c.set_at, c.choice_id) AS next_at
  FROM orion_shown_choice c WHERE c.setting = '{choice.setting}'),
runs AS (
  SELECT 'after' AS side, r.line, r.run_id,
    CASE WHEN r.levels ->> '{choice.setting}' = '{choice.level}' THEN 'changed' WHEN r.in_force IS NULL THEN 'unread'
         WHEN r.levels ->> '{choice.setting}' IS NOT NULL THEN 'earlier'
         WHEN r.in_force ->> '{choice.setting}' = '{choice.level}' THEN 'unchanged' ELSE 'late' END AS held
  FROM orion_shown_run r WHERE r.shown_at >= {at} AND r.line IN ({lines})
  UNION ALL
  SELECT 'after', f.line, f.run_id, 'no_record' FROM curiosity_finding_register f
  WHERE f.created_at >= {at} AND f.line IN ({lines}) AND NOT EXISTS (SELECT 1 FROM orion_shown_run r WHERE r.run_id = f.run_id)
  UNION ALL
  SELECT 'before', f.line, f.run_id,
    CASE WHEN r.run_id IS NULL AND EXISTS (
      SELECT 1 FROM held c WHERE c.level <> 'normal' AND c.set_at <= f.created_at
        AND least(c.until_at, c.next_at, 'infinity') > f.created_at - interval '{settings.run_hours} hours')
    THEN 'no_record' ELSE 'at_normal' END
  FROM curiosity_finding_register f LEFT JOIN orion_shown_run r ON r.run_id = f.run_id
  WHERE f.created_at < {at} AND f.created_at >= {at} - interval '{settings.before_days} days'
    AND r.levels ->> '{choice.setting}' IS NULL AND r.in_force ->> '{choice.setting}' IS NULL)
SELECT runs.side, runs.line, runs.held, (f.run_id IS NOT NULL)::int AS recorded, f.question_ref, f.novelty,
  CASE WHEN own.at IS NULL THEN NULL
       WHEN split_part(f.nearest_ref, ':', 1) IN ('finding', 'lived_answer', 'self_definition')
            AND own.at >= f.created_at - interval '{settings.own_days} days' THEN 'own_recent'
       ELSE 'other' END AS nearest
FROM runs LEFT JOIN curiosity_finding_register f ON f.run_id = runs.run_id
LEFT JOIN LATERAL (SELECT min(c.created_at) AS at FROM curiosity_novelty_corpus c WHERE c.ref = f.nearest_ref) own ON true"""


def _count(n: int, noun: str) -> str:
    return f"{n} {noun if n != 1 else noun[:-1]}"


_NOT_COUNTED = {
    "earlier": "still had an earlier choice for this, not this one",
    "late": "started before Hub had it, so they were as usual",
    "unread": "started while Hub could not read the choices, so they were as usual",
    "no_record": "finished with no record either way: this was switched off in Hub, the record could not be written, the run started before the choice, or it was an urgent run, which no choice changes",
}
COUNTED = ("changed", "unchanged", "at_normal")     # the run began with the choice in force, or before it at normal
SETTLES_NOTHING = "a rise or a fall settles nothing either way."


def _spread(values: Sequence[float], side: str) -> str:
    if len(values) < 2:
        return f"{_count(len(values), 'scores')} {side}" + (f" ({values[0]:.3f})" if values else "")
    return f"average {mean(values):.3f}, spread {stdev(values):.3f}, over {len(values)} runs {side}"


def what_happened_since(rows: Iterable[Mapping[str, Any]], settings: Optional[Settings] = None) -> list[str]:
    """What a choice's section says happened since it was made, from ``since_sql`` rows. One function on purpose: it reads the same to
    Orion and to Juniper. Counts with what they are out of, and an average with its spread. It draws no conclusion, and says beside
    each number that neither direction settles anything (Orion, 2026-12-30).

    Both sides follow one rule: runs of that kind with a finding record, whose question a choice can change. After: they began with
    the choice in force, whether or not it changed anything in them. Before: at normal. A run that is not known to have had the
    choice is in no count, and is said with the reason."""
    settings = settings or load_settings()
    began: dict[str, int] = {}
    changed: dict[str, int] = {}
    ran: dict[tuple[str, str], int] = {}
    fixed: dict[tuple[str, str], int] = {}
    nearest: dict[tuple[str, str], list[str]] = {}
    scores: dict[tuple[str, str], list[float]] = {}
    gaps: dict[tuple[str, str], dict[str, int]] = {}
    for r in rows:
        line, side = str(r.get("line") or ""), str(r.get("side") or "")
        if line not in LINE_NAMES:
            continue
        key, ref, held = (line, side), str(r.get("question_ref") or ""), str(r.get("held") or "")
        recorded = str(r.get("recorded")) == "1"       # else not finished, or none was written
        known = line != "self_inquiry" or ref.startswith("self_question:")
        if recorded and line == "self_inquiry" and (untouched_question(ref.partition(":")[2], settings) if known else held in COUNTED):
            fixed[key] = fixed.get(key, 0) + 1         # a choice cannot change it, or nobody can say whether it could
            continue
        if held not in COUNTED:
            gaps.setdefault(key, {})[held] = gaps.get(key, {}).get(held, 0) + 1
            continue
        if side == "after":
            began[line] = began.get(line, 0) + 1
            changed[line] = changed.get(line, 0) + (held == "changed")
        if not recorded:
            continue
        ran[key] = ran.get(key, 0) + 1
        if r.get("nearest"):
            nearest.setdefault(key, []).append(str(r["nearest"]))
        if r.get("novelty") not in (None, ""):         # psql (dig shown) gives "" for a run that has no score
            scores.setdefault(key, []).append(float(r["novelty"]))
    out = []
    for line, name in LINE_NAMES.items():
        after, before = (line, "after"), (line, "before")
        apart = "; ".join(f"{gaps[after][k]} {why}" for k, why in _NOT_COUNTED.items() if gaps.get(after, {}).get(k))
        apart = [f"Other {name} since then, in no count here: {apart}."] if apart else []
        if not began.get(line):
            if apart:
                out += [f"Since then: no {name[:-1]} is known to have had it in force.", *apart]
            continue
        a, b = ran.get(after, 0), ran.get(before, 0)
        near_a, near_b = nearest.get(after, []), nearest.get(before, [])
        out += [f"Since then: {_count(began[line], name)} began with it in force. It changed something in {changed[line]} of them.",
                f"Runs with a finding record: {a} since, and {b} in the {settings.before_days} days before, with this at normal.",
                f"Nearest earlier writing was an own finding or answer from the {settings.own_days} days before the run: "
                f"{near_a.count('own_recent')} of {len(near_a)} since, {near_b.count('own_recent')} of {len(near_b)} before. Going on with a "
                f"question on purpose counts here the same as repeating it, so {SETTLES_NOTHING}",
                "Novelty, 0 to 1 (how far a finding is from all earlier writing that is stored): "
                f"{_spread(scores.get(after, []), 'since')}; {_spread(scores.get(before, []), 'before')}. Here too, {SETTLES_NOTHING}"]
        left = []
        if began[line] > a:
            left.append(f"{began[line] - a} since with no finding record (not finished, or none was written)")
        if a > len(near_a) or b > len(near_b):
            left.append(f"{a - len(near_a)} since and {b - len(near_b)} before with no nearest writing stored")
        if fixed.get(after) or fixed.get(before):
            left.append(f"{fixed.get(after, 0)} since and {fixed.get(before, 0)} before whose question is never changed or not stored")
        if gaps.get(before):
            left.append(f"{sum(gaps[before].values())} before that can have started while an earlier choice was in force, with no record of it")
        if left:
            out.append("Left out: " + "; ".join(left) + ".")
        out += apart
    if not out:
        return ["Since then: no run has started with it yet."]
    return [*out, "Before and after does not show the cause: other things changed too."]


# --- what came of earlier runs -------------------------------------------------------------------

# Exact links only: every row is found by the run's id. The outcomes come from the view that hides what is covered while Orion
# looks back at an act (scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql).
OUTCOMES_SQL = """
SELECT ids.run_id, f.question AS focus_question, f.disposition AS focus_end, g.question_ref, q.text AS self_question, g.register,
       o.turn_ok, o.unknown_reason, o.n_tested, o.n_moved, o.n_formed, o.n_moved_untested, b.status AS bet, s.status AS bet_result
FROM unnest($1::text[]) AS ids(run_id)
LEFT JOIN LATERAL (SELECT r.question, r.disposition FROM curiosity_focus_request r WHERE r.offered_run_id = ids.run_id
                   ORDER BY r.offered_at DESC NULLS LAST LIMIT 1) f ON true
LEFT JOIN curiosity_finding_register g ON g.run_id = ids.run_id
LEFT JOIN curiosity_self_questions q ON 'self_question:' || q.question_id = g.question_ref
LEFT JOIN orion_scope.curiosity_run_outcomes o ON o.run_id = ids.run_id
LEFT JOIN curiosity_finding_bet b ON b.run_id = ids.run_id
LEFT JOIN prediction_turn_self_bet s ON s.bet_id = 'curiosity.finding:' || ids.run_id
"""
NO_QUESTION, NO_OUTCOME = "no question stored", "no outcome stored"
_BET = {"happened": "its bet held", "not_happened": "its bet missed", "void": "its bet could not be graded"}


def run_outcome(row: Mapping[str, Any]) -> tuple[str, str]:
    """(question, what came of it) of one earlier run, from an ``OUTCOMES_SQL`` row. Only what is stored; nothing is inferred."""
    ref = str(row.get("question_ref") or "")
    focus, end = " ".join(str(row.get("focus_question") or "").split()), str(row.get("focus_end") or "")
    question = focus if end == "explored" else " ".join(str(row.get("self_question") or "").split())
    if not question and ref.startswith("prior:"):      # picked after the run, from the belief it tested, moved or formed
        question = f"none stored; it was about the belief {ref.partition(':')[2]}"
    if focus and end != "explored":                    # Orion was offered it, which is not the same as looking into it
        offered = f"offered{' and set aside' if end.startswith('set_aside') else ''}: {focus}"
        question = f"{question} ({offered})" if question else offered
    parts = []
    if row.get("turn_ok") is False:
        parts.append("the run failed")
    elif row.get("turn_ok"):
        tested, moved, formed = (int(row.get(k) or 0) for k in ("n_tested", "n_moved", "n_formed"))
        loose, unknown = int(row.get("n_moved_untested") or 0), str(row.get("unknown_reason") or "")
        if tested or moved or formed or loose:
            parts.append(f"{_count(tested, 'beliefs')} tested, {moved} moved, {formed} new"
                         + (f", {loose} changed without a test" if loose else ""))
        elif unknown:                                  # never told as zero (orion/curiosity/value.py)
            parts.append("what it changed in your beliefs is not known")
        else:
            parts.append("no belief tested or changed")
    if row.get("register") == "no_finding":
        parts.append("no finding")
    if row.get("bet") == "placed":
        parts.append(_BET.get(str(row.get("bet_result") or ""), "its bet is not settled"))
    return question or NO_QUESTION, "; ".join(parts) or NO_OUTCOME


# --- one run ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RunShown:
    """What one run is shown differently. ``levels``: setting -> more, short or off, only what applies in this run.
    ``choices`` and ``since``: what part A tells. ``as_usual``: settings this run could not shorten."""

    levels: Mapping[str, str] = field(default_factory=dict)
    choices: Mapping[str, Choice] = field(default_factory=dict)
    since: Mapping[str, Sequence[str]] = field(default_factory=dict)
    settings: Optional[Settings] = None
    as_usual: tuple[str, ...] = ()
    # Why none of it is in force in this run, when Hub knows that. The run is then a usual one with a section that says so.
    not_in_force: str = ""
    # What this run really got of each changed setting (really_changed): runs listed, moments, or characters.
    delivered: Mapping[str, int] = field(default_factory=dict)
    # How much of each changed setting this run went without, in the same units (really_changed). None: not known.
    left_out: Mapping[str, Optional[int]] = field(default_factory=dict)
    # Read only for "more". runs: the longer list (orion.curiosity.worldview.RecentRun). outcomes: run id -> (question, outcome).
    # None: not read.
    # not_here: settings this run's question has nothing for.
    runs: Optional[tuple[Any, ...]] = None
    outcomes: Optional[Mapping[str, tuple[str, str]]] = None
    not_here: tuple[str, ...] = ()

    def _setting(self, section: str) -> Optional[Setting]:
        return (self.settings or load_settings()).of_section(section)

    def level(self, section: str) -> str:
        setting = self._setting(section)
        return self.levels.get(setting.setting_id, NORMAL) if setting else NORMAL

    def limit(self, section: str, name: str) -> Optional[int]:
        """The length for a section that is short, or the longer one ("more_...") for one set to more. None otherwise."""
        setting = self._setting(section)
        level = self.level(section)
        return setting.limits.get(name) if setting and level == (MORE if name.startswith("more_") else SHORT) else None

    def without_answer(self) -> "RunShown":
        """For a self-inquiry question that is not a lived one: its prompt has no section with the last answer."""
        setting = self._setting("previous_lived")
        if setting is None or setting.setting_id not in self.levels:
            return self
        return replace(self, levels={k: v for k, v in self.levels.items() if k != setting.setting_id},
                       not_here=(*self.not_here, setting.setting_id))

    def outcome(self, section: str, run_id: str) -> Optional[tuple[str, str]]:
        """(question, what came of it) for a section set to more. None when it is not, or when nothing could be read."""
        if self.level(section) != MORE or self.outcomes is None:
            return None
        return self.outcomes.get(run_id, (NO_QUESTION, NO_OUTCOME))

    def really_changed(self, *, view: Any, now: Any, feed_on: bool, graph_enabled: bool, previous: Any = None) -> "RunShown":
        """This run once its prompt is written: ``levels`` keeps only the settings that changed something in it. The rest were in
        force and not applied (a note short enough already, an answer that does not exist, a feed nobody could read). ``view``: the
        worldview as read. ``previous``: the last answer. A feed that is off counts as applied: nobody asked what was in it.
        ``delivered`` is what the run got, also when that is not what the setting asks for (a longer list that could not be read).
        ``left_out`` is how much less that is than a usual run gets: taking away much and taking away nothing must not look the same
        (Orion, 2026-12-30). None when the thing itself was not read (a feed that is off, a graph that did not answer): nobody knows then."""
        from orion.curiosity.self_inquiry import SELF_DEFINITION_TEXT_CAP
        from orion.schemas.temporal_self import NOW_MAX_ITEMS
        from orion.text_fit import fit_to_budget

        read = graph_enabled and view is not None and not view.is_unavailable
        seen = shown_view(view, self)
        answer = " ".join(str(getattr(previous, "content", "") or "").split()) if graph_enabled else ""
        cap = self.limit("previous_lived", "answer_chars")
        whole = len(fit_to_budget(str(previous.content).strip(), SELF_DEFINITION_TEXT_CAP)) if answer else 0
        changed = {
            "continuation": read and view.continuation is not None and view.continuation.continue_line and seen.continuation != view.continuation,
            "thread": read and max(len(view.recent_runs), len(seen.recent_runs)) >= 2 and (
                seen.recent_runs != view.recent_runs or (self.level("thread") == MORE and self.outcomes is not None)),
            "now": feed_on if self.level("now") == OFF else bool(now is not None and now.dropped_by_total_cap),
            "previous_lived": bool(answer) and (len(answer) > cap if cap is not None else self.level("previous_lived") == OFF
                                                or self.outcomes is not None),
        }
        note = seen.continuation if read else None
        got = {
            "continuation": len(note.continue_note or "") if note is not None and note.continue_line else 0,
            "thread": len(seen.recent_runs) if read and len(seen.recent_runs) >= 2 else 0,
            "now": len(now.items) if now is not None else 0,
            "previous_lived": 0 if self.level("previous_lived") == OFF else cap if cap is not None and len(answer) > cap else whole,
        }
        usual = {
            "continuation": len(view.continuation.continue_note or "") if read and view.continuation is not None and view.continuation.continue_line else 0,
            "thread": len(view.recent_runs) if read and len(view.recent_runs) >= 2 else 0,
            "now": max(got["now"], min(NOW_MAX_ITEMS, got["now"] + now.dropped_by_total_cap)) if now is not None else 0,
            "previous_lived": whole,
        }
        less = {s: max(0, usual[s] - got[s]) for s in got}
        settings = self.settings or load_settings()
        sections = {sid: settings.settings[sid].sections for sid in (*self.levels, *self.as_usual)}
        unknown = {"now": feed_on and now is None, "thread": not read, "continuation": not read, "previous_lived": not graph_enabled}
        return replace(self, levels={sid: lv for sid, lv in self.levels.items() if any(changed[s] for s in sections[sid])},
                       delivered={sid: sum(got[s] for s in mine) for sid, mine in sections.items()},
                       left_out={sid: None if any(unknown[s] for s in mine) else sum(less[s] for s in mine) for sid, mine in sections.items()})

    def fell_back(self, section: str) -> "RunShown":
        """This run could not shorten a section: it is a normal one there, and part A says that and nothing else about it."""
        setting = self._setting(section)
        if setting is None or setting.setting_id not in self.levels:
            return self
        return replace(self, levels={k: v for k, v in self.levels.items() if k != setting.setting_id},
                       as_usual=(*self.as_usual, setting.setting_id))

    def section(self, line: str, *, graph: bool, missing: Optional[Mapping[str, Sequence[str]]] = None) -> list[str]:
        """Part A for one run. ``line``: investigate or self_inquiry. ``graph``: Orion's own graph can be written in it.
        ``missing``: ``what_is_missing``."""
        if self.not_in_force:
            return not_in_force_lines(self.choices, self.not_in_force, self.settings)
        return section_lines(self.choices, self.since, self.settings, line=line, graph=graph, as_usual=self.as_usual, missing=missing,
                             not_here=self.not_here)

    def what_is_missing(self, line: str, *, view: Any, now: Any, graph_enabled: bool) -> dict[str, list[str]]:
        """For each setting this run should show something of, and has nothing or not all of: which it is, nothing stored or not
        read. ``view``: the worldview as read, before ``shown_view``. The section of the last answer says its own."""
        settings, out = self.settings or load_settings(), {}
        unread = "" if graph_enabled and not view.is_unavailable else (
            "Your graph could not be read for this run, so this is not here." if graph_enabled else
            "This run has no graph, so this is not here.")
        for sid, level in self.levels.items():
            if level == OFF or not settings.in_run(sid, line):
                continue
            sections, says = settings.settings[sid].sections, []
            if "now" in sections:
                if now is None:
                    says.append("The feed was not read for this run: it is switched off in Hub, or it did not answer.")
                elif not now.items:
                    says.append("Nothing is stored in the feed since the last run that read it.")
            elif "previous_lived" in sections:
                if not graph_enabled:              # else the section is there, and says itself when it has nothing
                    says.append(unread)
            elif unread:
                says.append(unread)
            elif "continuation" in sections:
                note = view.continuation
                if note is None or not note.continue_line or not note.continue_note:
                    says.append("Nothing is stored: there is no note for this run to open on.")
            elif "thread" in sections:
                if level == MORE and self.runs is None:
                    says.append("The longer list could not be read, so it has its usual length.")
                if len(view.recent_runs if self.runs is None else self.runs) < 2:
                    says.append("Nothing to list: fewer than two earlier runs are stored.")
                elif level == MORE and self.outcomes is None:
                    says.append("What came of these runs could not be read.")
            if says:
                out[sid] = says
        return out


def _when(at: datetime) -> str:
    return f"{at.astimezone(timezone.utc):%Y-%m-%d %H:%MZ}"


def end_words(choice: Choice) -> str:
    """When the choice ends by itself, "" when it stands."""
    return f", until {end_text(choice.until)}" if choice.until else ""


def reason_words(choice: Choice) -> str:
    """Orion's reason. Short and off cannot be set without one, so a missing one there was lost or is still on its way."""
    if choice.ended:
        return f"{choice.ended} reached the end date you gave: {end_text(choice.since)}." + (f' Your reason for it: "{choice.why}"' if choice.why else "")
    if choice.why:
        return f'Your reason: "{choice.why}"'
    return "Your reason has not reached the table." if choice.changed else "You gave no reason."


def section_lines(choices: Mapping[str, Choice], since: Mapping[str, Sequence[str]], settings: Optional[Settings] = None, *,
                  line: str, graph: bool, as_usual: Sequence[str] = (),
                  missing: Optional[Mapping[str, Sequence[str]]] = None, not_here: Sequence[str] = ()) -> list[str]:
    """Part A: each choice, since when, Orion's reason, what it hides and what happened since. [] when nothing was ever
    changed. A section that is empty is said to be empty, with which it is: nothing stored, or not read."""
    settings = settings or load_settings()
    if not choices:
        return []
    lines = [f"{HEADER}. You chose these, and only you change them. One with no end date stands until you do.", ""]
    for sid, c in choices.items():
        lines.append(f"  - {settings.settings[sid].label} ({sid}): {c.level} since {_when(c.since)}{end_words(c)}. {reason_words(c)}")
        if sid in as_usual:
            lines.append("      In this run it could not be made shorter, so it is as usual.")
        elif sid in not_here:
            lines.append("      It is for lived questions. This run's question is not one, so it changes nothing here.")
        elif c.changed:
            lines += [f"      {s.text}" for s in settings.settings[sid].text[c.level] if s.fits(line, graph)]
        if c.changed:
            lines += [f"      {t}" for t in (missing or {}).get(sid, ())]
            lines += [f"      {t}" for t in since.get(sid, ())]
    return [*lines, "", "  To see or change them: python -P -m orion.dig shown", ""]


def not_in_force_lines(choices: Mapping[str, Choice], why: str, settings: Optional[Settings] = None) -> list[str]:
    """The section of a run in which Orion's choices do not hold, and Hub knows it. Never written on a guess."""
    settings = settings or load_settings()
    lines = [f"{HEADER}. Your choice is not in force in this run: {why}. This run is as usual.", ""]
    lines += [f"  - {settings.settings[sid].label} ({sid}): you set it to {c.level} on {_when(c.since)}{end_words(c)}. {reason_words(c)}"
              for sid, c in choices.items() if c.changed]
    return [*lines, "", "  To see or change them: python -P -m orion.dig shown", ""]


def run_shown(choices: Mapping[str, Choice], since: Mapping[str, Sequence[str]],
              settings: Optional[Settings] = None) -> Optional[RunShown]:
    """The choices in force -> what one run is shown differently. None when nothing was ever changed."""
    settings = settings or load_settings()
    if not choices:
        return None
    return RunShown(levels={sid: c.level for sid, c in choices.items() if c.changed},
                    choices=dict(choices), since=dict(since), settings=settings)


# A label like "Next:" or "Next run:", and what may stand before one that opens a sentence (a list mark, a bracket, a quote).
# "Next to that, ..." and "Next at 14:30" are no labels: they name no follow-up.
_NEXT = re.compile(r"\bnext(?: \w+){0,2}[*_\"]* ?:(?=[\s*_\"')\]]|$)", re.IGNORECASE)
_OPENS = re.compile(r"(?:^|[.!?;]\s+|\n)\s*((?:(?:[-*]|\(?\d+[.)])\s+)?[(\[\"'*_]*)$")


def follow_up(note: str) -> str:
    """A note from its first label like "Next:" or "Next run:" to the end. A note with no such label comes back whole: which
    part of it is the follow-up is then not something code can tell, and a cut would drop it (Orion, 2026-12-30). The same for a
    first label in the middle of a sentence: what stands before it there can be part of it."""
    label = _NEXT.search(note)
    opens = _OPENS.search(note[:label.start()]) if label else None
    return note[opens.start(1):].strip() if opens else note


def shown_view(view: Any, shown: Optional[RunShown]) -> Any:
    """The worldview with the note and the list of last runs as this run is shown them. Everything else is untouched.
    Hub uses the same view for the search text of recall."""
    if shown is None or view is None:
        return view

    changes: dict[str, Any] = {}
    runs = shown.level("thread")
    if shown.level("continuation") == SHORT and view.continuation is not None and view.continuation.continue_note:
        changes["continuation"] = replace(view.continuation, continue_note=follow_up(view.continuation.continue_note))
    if runs == MORE and shown.runs is not None:
        changes["recent_runs"] = list(shown.runs)
    elif runs in (SHORT, OFF):
        changes["recent_runs"] = [] if runs == OFF else list(view.recent_runs)[: shown.limit("thread", "runs")]
    return replace(view, **changes) if changes else view


# --- the stance line ----------------------------------------------------------------------------

def stance_line(choices: Mapping[str, Choice], settings: Optional[Settings] = None) -> str:
    """Part C: the changed settings as one line of record, "" when nothing is changed. It asks for nothing."""
    settings = settings or load_settings()
    parts = []
    for sid, c in choices.items():
        if c.changed:
            parts.append(f"{settings.settings[sid].card_label}: {c.level} since {c.since.astimezone(timezone.utc):%Y-%m-%d}{end_words(c)}"
                         + (f' (their reason: "{c.why}")' if c.why else ""))
    return "; ".join(parts)


# Hub stamps orion_shown_desk each minute while its switch is on. No fresh stamp: Hub is not reading the choices, so no run
# is changed by them, and nothing may say that they hold now.
READING_MINUTES = 5
READING_SQL = f"SELECT 1 AS reading FROM orion_shown_desk WHERE read_at >= now() - interval '{READING_MINUTES} minutes'"
# How far back the feed is read at most (orion-durable-runs): a moment older than this never comes back.
FEED_REACH_DAYS = 30
# What the newest runs went without. Newest first.
LEFT_OUT_SQL = "SELECT run_id, levels, left_out, shown_at FROM orion_shown_run WHERE levels <> '{}'::jsonb ORDER BY shown_at DESC LIMIT 40"
# The last feed read that a finished run used up: the next read starts there.
FEED_READ_SQL = "SELECT max(shown_at) AS at FROM experience_shown WHERE reader_organ = 'curiosity' AND advances_cursor AND closed_at IS NOT NULL"


def long_runs_sql(settings: Optional[Settings] = None) -> str:
    """How many runs took longer than ``run_hours`` from their start to their finding record. That number decides on which side of a
    choice a run without a row falls, so Orion can see when it no longer fits."""
    hours = int((settings or load_settings()).run_hours)
    return (f"SELECT count(*) AS runs, count(*) FILTER (WHERE f.created_at - r.shown_at > interval '{hours} hours') AS longer "
            "FROM orion_shown_run r JOIN curiosity_finding_register f ON f.run_id = r.run_id WHERE r.shown_at >= now() - interval '30 days'")


CHOICE_ROWS_SQL = "SELECT choice_id, setting, level, why, set_at, until_at FROM orion_shown_choice ORDER BY set_at, choice_id"
CHOICE_ROWS_IN_USE_SQL = CHOICE_ROWS_SQL.replace(" ORDER BY", f" WHERE EXISTS ({READING_SQL}) ORDER BY")

__all__ = ["FEED_REACH_DAYS", "FEED_READ_SQL", "LEFT_OUT_SQL", "long_runs_sql", "CHOICE_ACTOR", "CHOICE_ROWS_IN_USE_SQL", "CHOICE_ROWS_SQL", "READING_SQL", "Say", "reason_words", "Choice", "HEADER", "LEVELS", "MORE", "NORMAL", "OUTCOMES_SQL", "run_outcome", "Section", "OBJECT_PREFIX", "OFF", "RunShown", "SHORT",
           "Setting", "Settings", "TEST_PREFIX", "WHY_MAX", "WHY_MIN", "choice_from_act", "choices_in_force", "end_of", "end_text", "end_words", "follow_up", "load_settings", "not_in_force_lines",
           "parse_settings", "run_shown", "section_lines", "shown_view", "since_sql", "stance_line", "test_words", "untouched_question",
           "valid_level", "what_happened_since"]
