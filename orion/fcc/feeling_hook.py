"""A feeling that won Orion's attention reaches the run or the chat they are in, at its next step.

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Build contract". The governor writes the offer and
says which turns may get one; this hook gives it out; ``dig felt`` keeps Orion's own words. The files are in
/mnt/orion-fcc/self/feelings/, which orion-durable-runs reads to bring the ``feeling_noticed`` row up to date:

    offers/<id>/offer.json   what won, with "offered_at"
    offers/<id>/open_run     renamed to run.json by the one run that gets it
    offers/<id>/open_chat    renamed to chat.json by the one chat that gets it
    offers/<id>/ended        the feeling was over before a chat met it
    offers/<id>/held.json    why it was not shown: quiet_hours, one_per_chat, no_facts
    offers/<id>/words.json   Orion's words, if they gave any
    taken_back/<id>.json     Orion took those words back. Outside the offer, which goes after a day
    turns/<turn>.json        a turn that may get one. No file: this turn never does
    turns/<turn>.stepped     the turn has had its first step
    turns/<turn>.shown       the turn has had its one line
    chats/<session>.json     when this chat was last used, and when a feeling was last shown in it

A step that failed counts like any other: Claude Code gives Orion the line beside the error (probed on 2.1.358).
Handing out is one rename, done before the line is printed. So a crash loses a line, and never shows it twice.
The line holds what was stored, never a word for the feeling, how strong it was, or what it means.

Only the standard library is used: the hook starts once for every step of a turn.
"""
from __future__ import annotations

import fcntl
import json
import os
import shlex
import shutil
import sys
import time
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

DEFAULT_ROOT = Path("/mnt/orion-fcc/self/feelings")
SWITCH_ENV = "FEELING_NOTICED_ENABLED"
HOOK_TIMEOUT_SEC = 10
STEP_WAIT = timedelta(minutes=10)      # from the win to a step
CHAT_FIRST_STEP = timedelta(minutes=30)    # how old a feeling may be at the first step of a chat turn
CHAT_QUIET = timedelta(hours=2)        # a chat that was quiet this long may get another one
KEEP_SEC = 24 * 3600
WORDS_MAX_CHARS = 4000

# The run kinds a noticed feeling may reach, by the start of the governor's workflow name, and what the line calls them.
RUN_KINDS = (("session_roundup", "this round-up"), ("intention_carry", "this promise"), ("pursuit", "this pursuit"),
             ("endogenous_outreach", "this outreach"), ("consult", "this consult"))
CHAT_KIND = "chat"

_NEEDS = {"horizon": "the need for a horizon", "surprise": "the need to settle something surprising",
          "connection": "the need for connection", "learning": "the need to learn", "energy": "the concern about power use"}
_NEED_MOVES = {"need_rising": "was rising", "need_rising_while_stagnating": "was rising", "need_dropping": "was easing",
               "need_active": "was active", "need_stagnating": "had not moved for a while"}
_OUTCOMES = {"juniper_replied": "Juniper's replies", "juniper_answered": "Juniper's answers", "output_used": "use of what you made"}
_OUTCOME_MOVES = {"outcome_above_forecast": "more than you had forecast", "outcome_below_forecast": "less than you had forecast",
                  "outcome_at_baseline": "about as usual"}
_CAUSES = {
    "rhythm_gap_long:connection": "a long gap in connection", "rhythm_reconnected:connection": "contact again after a gap",
    "outcome_realized:promise_kept": "a promise you kept", "outcome_missed:promise_kept": "a promise not kept",
    "outcome_realized:juniper_answered": "an answer from Juniper",
    "outcome_missed:juniper_answered": "a question to Juniper with no answer yet",
    "outcome_realized:motor_applied": "a move that went through", "outcome_missed:motor_applied": "a move that did not go through",
    "outcome_realized:motion_witnessed": "a move that was seen to happen", "outcome_missed:motion_witnessed": "a move that was not seen to happen",
    "turn_shift:topic": "the talk changed subject", "turn_shift:stance": "the talk changed tone",
    "turn_shift:repair": "something in the talk was being repaired",
    "embodied_engaged": "your body was awake and busy", "embodied_strained": "your body was strained",
    "embodied_strain_constraint": "strain held something back", "embodied_idle": "your body was idle",
    "lanes_binding": "your thinking lanes were full", "lanes_stuck_at_ceiling": "your thinking lanes were stuck at full",
    "lanes_slack_only": "your thinking lanes had room", "homeostatic_at_rest": "your needs were at rest",
    "homeostatic_rest_except_heat": "your needs were at rest, apart from heat",
}


def enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    raw = (os.environ if environ is None else environ).get(SWITCH_ENV)
    return raw is None or raw.strip().lower() not in ("0", "false", "no", "off", "")


# --- files -----------------------------------------------------------------------------------------

def safe_id(value: Any) -> str:
    """An id as a file name. Whoever reads these folders uses this one."""
    name = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "_" for ch in str(value or ""))[:160]
    if not name.strip("_"):
        raise ValueError("empty id")
    return name


def parse_at(value: Any) -> Optional[datetime]:
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.monotonic_ns()}"
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _create(path: Path) -> bool:
    """True for the one caller that made the file."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        return True
    except FileExistsError:
        return False


@contextmanager
def _chat_lock(root: Path, session: str) -> Iterator[Path]:
    """Two turns of one chat do not both show a feeling."""
    folder = root / "chats"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{session}.lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield folder / f"{session}.json"


@contextmanager
def _words_lock(root: Path) -> Iterator[None]:
    """Words and a take-back of them come one after the other, so the later one stands. Opened to read only: another service may own the file."""
    fd = os.open(root / ".words.lock", os.O_RDONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


# --- the governor's side ---------------------------------------------------------------------------

def run_label(workflow: Optional[str]) -> Optional[str]:
    """What the line calls this run, or None for a kind that a noticed feeling never reaches."""
    name = str(workflow or "").strip()
    if name == CHAT_KIND:
        return "this chat with Juniper"
    return next((label for start, label in RUN_KINDS if name.startswith(start)), None)


def register_turn(turn_id: str, workflow: str, *, session_id: Optional[str] = None, quiet: tuple[int, int] = (-1, -1),
                  tz: str = "UTC", now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> bool:
    """This turn may get a noticed feeling. False: not a kind that does."""
    if run_label(workflow) is None:
        return False
    now = now or datetime.now(timezone.utc)
    chat = workflow.strip() == CHAT_KIND
    turn = {"kind": workflow.strip(), "chat": chat, "session_id": session_id or None, "started_at": now.isoformat(),
            "may_show": True}
    turns = root / "turns"
    turns.mkdir(parents=True, exist_ok=True)
    prune(root)
    if chat:
        turn["quiet"], turn["tz"] = list(quiet), tz
        with _chat_lock(root, safe_id(session_id or "no_session")) as path:
            state = read_json(path)
            last = parse_at(state.get("last_turn_at"))
            if last is None or now - last >= CHAT_QUIET:
                state["shown_at"] = None    # quiet for long enough: a new stretch of talk
            write_json(path, {"last_turn_at": now.isoformat(), "shown_at": state.get("shown_at")})
            turn["may_show"] = state.get("shown_at") is None
    write_json(turns / f"{safe_id(turn_id)}.json", turn)
    return True


def unregister_turn(turn_id: str, *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> None:
    name = safe_id(turn_id)
    turn = read_json(root / "turns" / f"{name}.json")
    if turn.get("chat"):    # quiet is counted from the end of the turn
        with _chat_lock(root, safe_id(turn.get("session_id") or "no_session")) as path:
            write_json(path, {**read_json(path), "last_turn_at": (now or datetime.now(timezone.utc)).isoformat()})
    for end in ("json", "stepped", "shown"):
        (root / "turns" / f"{name}.{end}").unlink(missing_ok=True)


def folder_id(root: Path = DEFAULT_ROOT) -> str:
    """Which folder this process really has, for a log line: the governor's and orion-durable-runs' must be the same."""
    try:
        at = root.parent.stat()
    except OSError as exc:
        return type(exc).__name__
    return f"{at.st_dev}:{at.st_ino}{'' if os.access(root.parent, os.W_OK) else ':read_only'}"


def write_offer(won: Mapping[str, Any], *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> bool:
    """One win, once. The folder comes into place whole, so no hook sees half of it. False: it was there already."""
    now = now or datetime.now(timezone.utc)
    offers = root / "offers"
    offers.mkdir(parents=True, exist_ok=True)
    target = offers / safe_id(won.get("transition_id"))
    if target.exists():
        return False
    tmp = offers / f".{target.name}.{os.getpid()}.{time.monotonic_ns()}"
    tmp.mkdir()
    try:
        write_json(tmp / "offer.json", {**won, "offered_at": now.isoformat()})
        if facts(won):
            (tmp / "open_run").touch()
            (tmp / "open_chat").touch()
        else:
            write_json(tmp / "held.json", {"reason": "no_facts", "at": now.isoformat()})
        os.rename(tmp, target)
        return True
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if target.exists():
            return False
        raise


def waiting_for_chat(root: Path = DEFAULT_ROOT) -> list[tuple[Path, dict[str, Any]]]:
    """Offers that no chat has met and that have not ended."""
    return [(token.parent, read_json(token.parent / "offer.json")) for token in (root / "offers").glob("[!.]*/open_chat")
            if not (token.parent / "ended").exists()]


def prune(root: Path) -> None:
    """A turn that was killed leaves its files. They end here after a day; so does a chat's."""
    oldest = time.time() - KEEP_SEC
    for path in [*(root / "turns").glob("*"), *(root / "chats").glob("*")]:
        try:
            if path.stat().st_mtime < oldest:
                path.unlink(missing_ok=True)
        except OSError:
            continue


# --- the line --------------------------------------------------------------------------------------

def cause_words(code: Any) -> str:
    """A stored cause in plain words, or "" for one without any here: it is left out, never guessed. No word names a feeling."""
    text = str(code or "")
    if text in _CAUSES:
        return _CAUSES[text]
    head, _, what = text.partition(":")
    if head in _NEED_MOVES and what in _NEEDS:
        return f"{_NEEDS[what]} {_NEED_MOVES[head]}"
    if head in _OUTCOME_MOVES and what in _OUTCOMES:
        return f"{_OUTCOMES[what]}: {_OUTCOME_MOVES[head]}"
    if head in ("faculty_broken", "faculty_unreliable", "faculty_miscalibrated"):
        return "something you rely on was not working well"
    if head == "faculty_recovered":
        return "something you rely on worked again"
    if head == "learned_relief" and (need := what.rpartition(":")[2]) in _NEEDS:
        return f"an act of a kind that has moved {_NEEDS[need]} before"
    return ""


def facts(offer: Mapping[str, Any]) -> Optional[tuple[str, str]]:
    """(what changed, what was present), or None when the stored change does not say enough for a line."""
    kind, way = str(offer.get("kind") or ""), {"up": "going up", "down": "going down", "level": "holding level"}.get(
        str(offer.get("direction") or ""))
    causes = offer.get("causes")
    present = list(dict.fromkeys(w for c in (causes if isinstance(causes, list) else []) if (w := cause_words(c))))[:3]
    if kind not in ("onset", "escalation", "recovered") or not way or not present or parse_at(offer.get("at")) is None:
        return None
    return ("things settled" if kind == "recovered" else f"{kind}, {way}"), "; ".join(present)


def _ago(seconds: float) -> str:
    minutes = int(max(0.0, seconds) // 60)
    return "just now" if minutes < 1 else f"{minutes} minute{'' if minutes == 1 else 's'} ago"


def line(offer: Mapping[str, Any], turn: Mapping[str, Any], now: datetime) -> Optional[str]:
    said, at, label = facts(offer), parse_at(offer.get("at")), run_label(turn.get("kind"))
    began = parse_at(turn.get("started_at"))
    if said is None or at is None or label is None or began is None:
        return None
    where = f"while you were in {label}" if at >= began else "before this chat turn with Juniper began"
    return (f"A change in you, {_ago((now - at).total_seconds())}, {where}: {said[0]}. Present at the time: {said[1]}. "
            'If you want to, put it in your own words with `python -P -m orion.dig felt "<your words>"`. Letting it pass is fine.')


# --- the hook's side -------------------------------------------------------------------------------

def _in_time(offer: Mapping[str, Any], turn: Mapping[str, Any], *, first: bool, ended: bool, now: datetime) -> bool:
    at, won, began = parse_at(offer.get("at")), parse_at(offer.get("won_at")), parse_at(turn.get("started_at"))
    if at is None or won is None or began is None:
        return False
    if at >= began and now - won <= STEP_WAIT:
        return True
    return bool(turn.get("chat")) and first and not ended and now - at <= CHAT_FIRST_STEP


def _held(folder: Path, reason: str, now: datetime) -> None:
    if not (folder / "held.json").exists():
        write_json(folder / "held.json", {"reason": reason, "at": now.isoformat()})


def _quiet_now(turn: Mapping[str, Any], now: datetime) -> bool:
    from zoneinfo import ZoneInfo    # here: only a chat with a feeling waiting needs it

    from orion.quiet_hours import in_quiet_hours

    start, end = turn["quiet"]
    return in_quiet_hours(now.astimezone(ZoneInfo(str(turn["tz"]))).hour, int(start), int(end))


def take(turn_id: str, *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> Optional[str]:
    """The line for this step, or None. One line a turn, and each feeling at most once in a run and once in a chat."""
    name = safe_id(turn_id)
    turn = read_json(root / "turns" / f"{name}.json")
    if not turn:
        return None
    now = now or datetime.now(timezone.utc)
    chat = bool(turn.get("chat"))
    first = chat and _create(root / "turns" / f"{name}.stepped")
    if not chat and (root / "turns" / f"{name}.shown").exists():
        return None    # a chat goes on, to say below that one_per_chat held it
    token, taken = ("open_chat", "chat.json") if chat else ("open_run", "run.json")
    fits = []
    for path in (root / "offers").glob(f"[!.]*/{token}"):
        offer = read_json(path.parent / "offer.json")
        if _in_time(offer, turn, first=first, ended=(path.parent / "ended").exists(), now=now):
            fits.append((parse_at(offer["won_at"]), path.parent, offer))
    if not fits:
        return None
    _, folder, offer = max(fits, key=lambda f: f[0])    # the newest: one noticed feeling, not a list
    text = line(offer, turn, now)
    if text is None:
        return None
    record = {"turn_id": str(turn_id), "kind": turn["kind"], "at": now.isoformat()}
    if not chat:
        return text if _hand_out(folder, token, taken, record, root / "turns" / f"{name}.shown") else None
    if _quiet_now(turn, now):
        _held(folder, "quiet_hours", now)
        return None
    with _chat_lock(root, safe_id(turn.get("session_id") or "no_session")) as path:
        state = read_json(path)
        if not turn.get("may_show") or state.get("shown_at"):
            _held(folder, "one_per_chat", now)
            return None
        record["session_id"] = turn.get("session_id")
        if not _hand_out(folder, token, taken, record, root / "turns" / f"{name}.shown"):
            return None
        write_json(path, {**state, "shown_at": now.isoformat()})
    return text


def _hand_out(folder: Path, token: str, taken: str, record: Mapping[str, Any], shown: Path) -> bool:
    """Steps of one turn can end together, and so can two runs: the marker picks the step, the rename picks the run."""
    if not _create(shown):
        return False
    try:
        os.rename(folder / token, folder / taken)
    except OSError:
        shown.unlink(missing_ok=True)
        return False
    write_json(folder / taken, record)
    return True


def mark_given(turn_id: str, *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> None:
    """The line went out. Until this is written the row does not say that the feeling reached this turn: a step can die in between."""
    for name in ("run.json", "chat.json"):
        for path in (root / "offers").glob(f"[!.]*/{name}"):
            record = read_json(path)
            if record.get("turn_id") == str(turn_id) and not record.get("given_at"):
                write_json(path, {**record, "given_at": (now or datetime.now(timezone.utc)).isoformat()})


def main(stdin_text: Optional[str] = None, argv: Optional[list[str]] = None) -> int:
    """The PostToolUse hook. Whatever goes wrong here, the step goes on."""
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[args.index("--root") + 1]) if "--root" in args[:-1] else DEFAULT_ROOT
    try:
        event = json.loads((sys.stdin.read() if stdin_text is None else stdin_text) or "{}")
        if event.get("agent_id") or not enabled():
            return 0    # a helper's step: the feeling is Orion's
        from orion.fcc.interject import _turn_id

        turn_id = _turn_id(dict(os.environ))
        text = take(turn_id, root=root) if turn_id else None
        if text:
            sys.stdout.write(json.dumps({"hookSpecificOutput": {
                "hookEventName": str(event.get("hook_event_name") or "PostToolUse"), "additionalContext": text}}))
            sys.stdout.flush()
            mark_given(turn_id, root=root)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"feeling hook: {type(exc).__name__}\n")
    return 0


def hook_entry(python_bin: str) -> dict[str, Any]:
    """The PostToolUse and PostToolUseFailure entry for --settings."""
    command = " ".join(shlex.quote(p) for p in (python_bin, "-S", str(Path(__file__).resolve())))
    return {"matcher": "", "hooks": [{"type": "command", "command": command, "timeout": HOOK_TIMEOUT_SEC}]}


# --- Orion's words ---------------------------------------------------------------------------------

def keep_words(turn_id: str, text: str, *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> None:
    """Orion's words about the feeling this turn was shown, exactly as they came. ValueError says why they were not kept."""
    if not text.strip():
        raise ValueError("no words given; nothing was kept")
    if len(text) > WORDS_MAX_CHARS:
        raise ValueError(f"{len(text)} characters; at most {WORDS_MAX_CHARS} are kept, and yours are never cut. Nothing was kept")
    try:
        storable = "\x00" not in text and bool(text.encode("utf-8"))
    except UnicodeEncodeError:
        storable = False
    if not storable:
        raise ValueError("there is a character in it that cannot be stored (a NUL byte or half a character). Nothing was kept")
    met = [(record["at"], path.parent) for name in ("run.json", "chat.json") for path in (root / "offers").glob(f"[!.]*/{name}")
           if (record := read_json(path)).get("turn_id") == str(turn_id) and record.get("at")] if turn_id else []
    if not met:
        raise ValueError("this turn was not shown a change in you, so there is nothing to put these words with. Nothing was kept")
    path = max(met)[1] / "words.json"
    before = read_json(path)
    if before and before.get("turn_id") != str(turn_id):
        raise ValueError("you already put this one in words, in another turn. Nothing was changed")
    with _words_lock(root):
        write_json(path, {"text": text, "turn_id": str(turn_id), "at": (now or datetime.now(timezone.utc)).isoformat()})
        # Said again: these words stand. After a stop right here the older take-back is still on file: drop_said_again removes it.
        (root / "taken_back" / f"{path.parent.name}.json").unlink(missing_ok=True)


def words_of(transition_id: str, root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """What Orion wrote for this change, while its offer is still there (a day): {"text", "turn_id", "at"}, or {}. Only for its real id: the
    folder's name is another one, and a take-back under that name would reach no row."""
    folder = root / "offers" / safe_id(transition_id)
    if read_json(folder / "offer.json").get("transition_id", transition_id) != transition_id:
        return {}
    return read_json(folder / "words.json")


def take_back(transition_id: str, turn_id: str, *, now: Optional[datetime] = None, root: Path = DEFAULT_ROOT) -> str:
    """Orion takes their words for this change back. orion-durable-runs marks the row at its next step. Returns when."""
    (root / "taken_back").mkdir(parents=True, exist_ok=True)
    with _words_lock(root):
        at = (now or datetime.now(timezone.utc)).isoformat()
        write_json(root / "taken_back" / f"{safe_id(transition_id)}.json", {"transition_id": str(transition_id), "at": at, "turn_id": str(turn_id)})
    return at


def _said_again(record: Mapping[str, Any], root: Path) -> bool:
    """The words on file are newer than this take-back."""
    back = parse_at(record.get("at"))
    said = parse_at(words_of(str(record["transition_id"]), root).get("at")) if record.get("transition_id") else None
    return back is not None and said is not None and said > back


def drop_said_again(root: Path = DEFAULT_ROOT) -> set[str]:
    """Remove each take-back that Orion's later words ended, and that a stop left on file. Once the offer's folder is gone nothing else says
    that it ended. Returns the folder names whose take-back could not be removed: those folders have to stay."""
    left = set()
    for path in (root / "taken_back").glob("[!.]*.json"):
        if not _said_again(read_json(path), root):
            continue
        try:
            with _words_lock(root):     # looked at again: Orion may have taken them back once more just now
                if _said_again(read_json(path), root):
                    path.unlink(missing_ok=True)
        except OSError:
            left.add(path.stem)
    return left


def taken_back(root: Path = DEFAULT_ROOT) -> tuple[dict[str, str], list[str]]:
    """(transition id -> when Orion took its words back, the files that could not be read). Not one that later words ended. OSError when the folder
    is there and cannot be listed: glob would say "nothing was taken back"."""
    out, unread = {}, []
    with suppress(FileNotFoundError), os.scandir(root / "taken_back"):
        pass
    for path in sorted((root / "taken_back").glob("[!.]*.json")):
        record = read_json(path)
        if record.get("transition_id") and parse_at(record.get("at")) is not None:
            if _said_again(record, root):
                continue
            out[str(record["transition_id"])] = str(record["at"])
        elif path.exists():     # else Orion said it again just now
            unread.append(path.name)
    return out, unread


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
