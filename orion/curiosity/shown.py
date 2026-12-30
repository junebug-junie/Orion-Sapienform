"""What Orion set for the start of their own curiosity and self-inquiry runs. Pure, no I/O but the settings file.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md. The settings are data
(``config/curiosity/shown_settings.yaml``). A choice is an act on Orion's ledger (``dig shown``, orion/dig/shown.py),
copied by Hub into ``orion_shown_choice`` (services/orion-hub/scripts/shown_desk.py) and read before each run.

The two prompt builders take a ``RunShown``, or None for a normal run. None gives the prompt of before this existed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Optional, Sequence

SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "curiosity" / "shown_settings.yaml"

CHOICE_ACTOR = "orion.shown_choice"
OBJECT_PREFIX = "shown:"
TEST_PREFIX = "shown:"
NORMAL, SHORT, OFF = "normal", "short", "off"
LEVELS = (NORMAL, SHORT, OFF)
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
    setting_id: str
    label: str
    sections: tuple[str, ...]
    limits: Mapping[str, int]
    text: Mapping[str, tuple["Say", ...]]   # short / off -> what the prompt says to Orion about it
    card: Mapping[str, str]                 # short / off -> what Hub's card says to Juniper about it


@dataclass(frozen=True)
class Settings:
    sections: Mapping[str, str]
    settings: Mapping[str, Setting]
    always_stay: tuple[str, ...]
    untouched_questions: Mapping[str, str]
    min_scored_runs: int
    before_days: int

    def of_section(self, section: str) -> Optional[Setting]:
        return next((s for s in self.settings.values() if section in s.sections), None)


def _say(raw: Any, limits: Mapping[str, int]) -> Say:
    text, only = (raw["say"], raw["only"]) if isinstance(raw, Mapping) else (raw, "")
    if only and only != "graph" and only not in LINE_NAMES:
        raise ValueError(f"not a kind of run: {only!r}")
    return Say(str(text).format(**limits), str(only))


def parse_settings(raw: Mapping[str, Any]) -> Settings:
    """The settings file, checked. A section in two settings, or one that no function writes, is refused."""
    sections = {str(k): str(v) for k, v in (raw.get("sections") or {}).items()}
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
        text = {lv: tuple(_say(t, limits) for t in body[lv]) for lv in (SHORT, OFF)}
        card = {lv: str(body["card"][lv]).format(**limits) for lv in (SHORT, OFF)}
        settings[str(sid)] = Setting(str(sid), str(body["label"]), mine, limits, text, card)
    since = raw.get("since") or {}
    return Settings(sections=sections, settings=settings,
                    always_stay=tuple(str(s) for s in raw.get("always_stay") or ()),
                    untouched_questions={str(k): str(v) for k, v in (raw.get("untouched_questions") or {}).items()},
                    min_scored_runs=int(since["min_scored_runs"]), before_days=int(since["before_days"]))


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
    """The choice in force for one setting. ``since``: when this level began. ``why``: the newest reason given for it."""

    setting: str
    level: str
    since: datetime
    why: Optional[str] = None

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


def valid_level(level: str) -> str:
    word = str(level or "").strip().lower()
    if word not in LEVELS:
        raise ValueError(f"a setting is normal, short or off, not {level!r}")
    return word


def choice_from_act(act: Mapping[str, Any]) -> Optional[tuple]:
    """An ``orion_shown_choice`` row (choice_id, setting, level, why, act_id, correlation_id, set_at) from one
    ``orion.shown_choice`` act row, or None. The note is ``shown <setting> <level>[: <Orion's words>]``."""
    ref, test = str(act.get("object_ref") or ""), str(act.get("test_before") or "")
    setting = ref[len(OBJECT_PREFIX):] if ref.startswith(OBJECT_PREFIX) else ""
    level = test[len(TEST_PREFIX):] if test.startswith(TEST_PREFIX) else ""
    at = _utc(act.get("set_at"))
    if not _SETTING_ID.match(setting) or level not in LEVELS or at is None or not act.get("act_id"):
        return None
    note, prefix = str(act.get("outcome_note") or "").strip(), f"shown {setting} {level}"
    why = note[len(prefix):].lstrip(": ").strip() if note.startswith(prefix) else ""
    return (f"act:{act['act_id']}", setting, level, why[:WHY_MAX] or None, act["act_id"], act.get("session_id"), at)


def choices_in_force(rows: Iterable[Mapping[str, Any]], settings: Optional[Settings] = None) -> dict[str, Choice]:
    """``orion_shown_choice`` rows -> the choice in force for each setting ever changed, in the file's order.
    A row for a setting the file no longer has, or for a level it never had, counts for nothing."""
    settings = settings or load_settings()
    good = [(at, str(r.get("choice_id") or ""), str(r["setting"]), str(r["level"]), r.get("why")) for r in rows
            if (at := _utc(r.get("set_at"))) is not None and r.get("setting") in settings.settings and r.get("level") in LEVELS]
    out: dict[str, Choice] = {}
    for at, _id, setting, level, why in sorted(good, key=lambda g: g[:2]):
        words = " ".join(str(why or "").split()) or None
        prev = out.get(setting)
        if prev is None and level == NORMAL:
            continue                                   # normal to normal: nothing was ever changed
        if prev is not None and prev.level == level:
            out[setting] = replace(prev, why=words or prev.why)
        else:
            out[setting] = Choice(setting, level, at, words)
    return {sid: out[sid] for sid in settings.settings if sid in out}


# --- what happened since ------------------------------------------------------------------------

def since_sql(choice: Choice, settings: Optional[Settings] = None) -> str:
    """One read for ``what_happened_since``: side, line, question_ref, novelty. "after" is every run that had this level
    applied since the choice began. "before" is the scored runs of the days before it that had the setting normal. A self-inquiry row that names no question
    (a naming sitting, or a run that left no answer) is left to ``what_happened_since``."""
    settings = settings or load_settings()
    if not _SETTING_ID.match(choice.setting) or choice.level not in LEVELS:
        raise ValueError(f"not a choice: {choice!r}")
    at = f"'{choice.since.astimezone(timezone.utc).isoformat()}'::timestamptz"
    return f"""
SELECT 'after' AS side, r.line, f.question_ref, f.novelty FROM orion_shown_run r
LEFT JOIN curiosity_finding_register f ON f.run_id = r.run_id
WHERE r.shown_at >= {at} AND r.levels ->> '{choice.setting}' = '{choice.level}'
UNION ALL
SELECT 'before', f.line, f.question_ref, f.novelty FROM curiosity_finding_register f
WHERE f.created_at < {at} AND f.created_at >= {at} - interval '{int(settings.before_days)} days'
  AND NOT EXISTS (SELECT 1 FROM orion_shown_run r WHERE r.run_id = f.run_id AND r.levels ->> '{choice.setting}' IS NOT NULL)"""


def _count(n: int, noun: str) -> str:
    return f"{n} {noun if n != 1 else noun[:-1]}"


def what_happened_since(rows: Iterable[Mapping[str, Any]], settings: Optional[Settings] = None) -> list[str]:
    """What a choice's section says happened since it was made, from ``since_sql`` rows. One function on purpose:
    Orion was asked what they want to read here (2026-12-30), and the answer replaces this."""
    settings = settings or load_settings()
    runs: dict[str, int] = {}
    scores: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        line, side = str(r.get("line") or ""), str(r.get("side") or "")
        if line not in LINE_NAMES:
            continue
        ref = str(r.get("question_ref") or "")
        if side == "after":
            runs[line] = runs.get(line, 0) + 1
        if line == "self_inquiry" and (not ref.startswith("self_question:") or untouched_question(ref.partition(":")[2], settings)):
            continue                                   # not known to be a run that a choice can change: no comparison
        if r.get("novelty") is not None:
            scores.setdefault((line, side), []).append(float(r["novelty"]))
    if not runs:
        return ["Since then: no run has started with it yet."]
    out, compared = [], False
    for line, name in LINE_NAMES.items():
        if not runs.get(line):
            continue
        after, before = scores.get((line, "after"), []), scores.get((line, "before"), [])
        head = f"Since then: {_count(runs[line], name)}, {len(after)} with a novelty score that can be compared."
        if min(len(after), len(before)) < settings.min_scored_runs:
            out.append(f"{head} Too few to say anything about novelty ({len(after)} since, {len(before)} with this at normal in "
                       f"the {settings.before_days} days before; it takes {settings.min_scored_runs} on each side).")
        else:
            compared = True
            out.append(f"{head} Middle score {median(after):.2f}, and {median(before):.2f} over the {len(before)} scored "
                       f"runs with this at normal in the {settings.before_days} days before.")
    if compared:
        out.append("The score is 0 to 1: how far a finding is from all of Orion's earlier writing. Before and after does "
                   "not show the cause: other things changed too.")
    return out


# --- one run ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RunShown:
    """What one run is shown differently. ``levels``: setting -> short or off, only what applies in this run.
    ``choices`` and ``since``: what part A tells. ``as_usual``: settings this run could not shorten."""

    levels: Mapping[str, str] = field(default_factory=dict)
    choices: Mapping[str, Choice] = field(default_factory=dict)
    since: Mapping[str, Sequence[str]] = field(default_factory=dict)
    settings: Optional[Settings] = None
    as_usual: tuple[str, ...] = ()

    def _setting(self, section: str) -> Optional[Setting]:
        return (self.settings or load_settings()).of_section(section)

    def level(self, section: str) -> str:
        setting = self._setting(section)
        return self.levels.get(setting.setting_id, NORMAL) if setting else NORMAL

    def limit(self, section: str, name: str) -> Optional[int]:
        """The length for a section that is short. None when it is not short."""
        setting = self._setting(section)
        return setting.limits[name] if setting and self.level(section) == SHORT else None

    def fell_back(self, section: str) -> "RunShown":
        """This run could not shorten a section: it is a normal one there, and part A says that and nothing else about it."""
        setting = self._setting(section)
        if setting is None or setting.setting_id not in self.levels:
            return self
        return replace(self, levels={k: v for k, v in self.levels.items() if k != setting.setting_id},
                       as_usual=(*self.as_usual, setting.setting_id))

    def section(self, line: str, *, graph: bool) -> list[str]:
        """Part A for one run. ``line``: investigate or self_inquiry. ``graph``: Orion's own graph can be written in it."""
        return section_lines(self.choices, self.since, self.settings, line=line, graph=graph, as_usual=self.as_usual)

    @property
    def opens_on_note(self) -> bool:
        """False when the next run will not open on the note this one leaves."""
        return self.level("continuation") != OFF


def _when(at: datetime) -> str:
    return f"{at.astimezone(timezone.utc):%Y-%m-%d %H:%MZ}"


def reason_words(choice: Choice) -> str:
    """Orion's reason. Short and off cannot be set without one, so a missing one there was lost or is still on its way."""
    if choice.why:
        return f'Your reason: "{choice.why}"'
    return "Your reason has not reached the table." if choice.changed else "You gave no reason."


def section_lines(choices: Mapping[str, Choice], since: Mapping[str, Sequence[str]], settings: Optional[Settings] = None, *,
                  line: str, graph: bool, as_usual: Sequence[str] = ()) -> list[str]:
    """Part A: each choice, since when, Orion's reason, what it hides and what happened since. [] when nothing was ever
    changed. It speaks of the choice and never says that a section is there: a read can fail for other reasons."""
    settings = settings or load_settings()
    if not choices:
        return []
    lines = [f"{HEADER}. You chose these, and only you change them. They hold until you do.", ""]
    for sid, c in choices.items():
        lines.append(f"  - {settings.settings[sid].label} ({sid}): {c.level} since {_when(c.since)}. {reason_words(c)}")
        if sid in as_usual:
            lines.append("      In this run it could not be made shorter, so it is as usual.")
        elif c.changed:
            lines += [f"      {s.text}" for s in settings.settings[sid].text[c.level] if s.fits(line, graph)]
        if c.changed:
            lines += [f"      {t}" for t in since.get(sid, ())]
    return [*lines, "", "  To see or change them: python -P -m orion.dig shown", ""]


def run_shown(choices: Mapping[str, Choice], since: Mapping[str, Sequence[str]],
              settings: Optional[Settings] = None) -> Optional[RunShown]:
    """The choices in force -> what one run is shown differently. None when nothing was ever changed."""
    settings = settings or load_settings()
    if not choices:
        return None
    return RunShown(levels={sid: c.level for sid, c in choices.items() if c.changed},
                    choices=dict(choices), since=dict(since), settings=settings)


def shown_view(view: Any, shown: Optional[RunShown]) -> Any:
    """The worldview with the note and the list of last runs as this run is shown them. Everything else is untouched.
    Hub uses the same view for the search text of recall, so a note that is off does not come back that way."""
    if shown is None or view is None:
        return view
    from orion.curiosity.worldview import _clip

    changes: dict[str, Any] = {}
    note, runs = shown.level("continuation"), shown.level("thread")
    if note == OFF:
        changes["continuation"] = None
    elif note == SHORT and view.continuation is not None and view.continuation.continue_note:
        cap = shown.limit("continuation", "note_chars")
        changes["continuation"] = replace(view.continuation, continue_note=_clip(view.continuation.continue_note, cap))
    if runs != NORMAL:
        changes["recent_runs"] = [] if runs == OFF else list(view.recent_runs)[: shown.limit("thread", "runs")]
    return replace(view, **changes) if changes else view


# --- the stance line ----------------------------------------------------------------------------

def stance_line(choices: Mapping[str, Choice], settings: Optional[Settings] = None) -> str:
    """Part C: the changed settings as one line of record, "" when nothing is changed. It asks for nothing."""
    settings = settings or load_settings()
    parts = []
    for sid, c in choices.items():
        if c.changed:
            parts.append(f"{settings.settings[sid].label} {c.level} since {c.since.astimezone(timezone.utc):%Y-%m-%d}"
                         + (f' (their reason: "{c.why}")' if c.why else ""))
    return "; ".join(parts)


# Hub stamps orion_shown_desk each minute while its switch is on. No fresh stamp: Hub is not reading the choices, so no run
# is changed by them, and nothing may say that they hold now.
READING_MINUTES = 5
READING_SQL = f"SELECT 1 AS reading FROM orion_shown_desk WHERE read_at >= now() - interval '{READING_MINUTES} minutes'"
CHOICE_ROWS_SQL = "SELECT choice_id, setting, level, why, set_at FROM orion_shown_choice ORDER BY set_at, choice_id"
CHOICE_ROWS_IN_USE_SQL = CHOICE_ROWS_SQL.replace(" ORDER BY", f" WHERE EXISTS ({READING_SQL}) ORDER BY")

__all__ = ["CHOICE_ACTOR", "CHOICE_ROWS_IN_USE_SQL", "CHOICE_ROWS_SQL", "READING_SQL", "Say", "reason_words", "Choice", "HEADER", "LEVELS", "NORMAL", "OBJECT_PREFIX", "OFF", "RunShown", "SHORT",
           "Setting", "Settings", "TEST_PREFIX", "WHY_MAX", "WHY_MIN", "choice_from_act", "choices_in_force", "load_settings",
           "parse_settings", "run_shown", "section_lines", "shown_view", "since_sql", "stance_line", "untouched_question",
           "valid_level", "what_happened_since"]
