"""A message Juniper sends while Orion's turn runs reaches that turn at its next step.

Design: docs/superpowers/specs/2026-12-29-quick-ack-design.md, part 4.

The motor (a ``claude`` process) has no bus. The governor and the hooks inside the motor share one folder per chat
message, the mailbox, under <state>/interjections/chats/<chat id>/:

    open/<id>.json    she said this, and the turn has not read it
    taken/<id>.json   the turn has read it

* The governor opens the mailbox when the turn starts, and puts her message in.
* A PostToolUse hook gives what is open to the running turn, beside the result of the step that just ended.
* The Stop hook (turn_end_review_hook.py) does it once more when Orion wants to end, and closes the mailbox when there
  is nothing left. So a message that comes too late is refused, and Hub runs it as its own turn.

Every step is one rename, so nothing is read twice and nothing is lost between two processes: moving a message from open/
to taken/ succeeds once, and closing renames open/ itself, after which a put fails.

Only the standard library is used: the hook starts once for every step of a turn.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

DEFAULT_STATE_DIR = Path("/mnt/orion-fcc/state")
SUBDIR = "interjections"
CORRELATION_ENV = "ORION_TURN_CORRELATION_ID"    # = fcc_motor.TURN_CORRELATION_ENV
HOOK_TIMEOUT_SEC = 10
KEEP_SEC = 24 * 3600
TEXT_MAX_CHARS = 8000
# The Stop hook's push starts with this. The motor then keeps the answer Orion had, and adds the one to this message.
LATE_MARKER = "Juniper spoke while you were finishing:"


def _safe(value: Any) -> str:
    name = "".join(ch for ch in str(value or "") if ch.isalnum() or ch in "-_")[:128]
    if not name:
        raise ValueError("empty id")
    return name


def _chat_dir(chat_id: str, root: Optional[Path]) -> Path:
    return (root or DEFAULT_STATE_DIR) / SUBDIR / "chats" / _safe(chat_id)


def _turn_file(turn_id: str, root: Optional[Path]) -> Path:
    return (root or DEFAULT_STATE_DIR) / SUBDIR / "turns" / _safe(turn_id)


def _write(path: Path, text: str) -> None:
    tmp = path.parent.parent / f".{path.name}.{os.getpid()}.{time.monotonic_ns()}"
    tmp.write_text(text, encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


# --- the governor's side ---------------------------------------------------------------------------

def open_mailbox(turn_id: str, chat_id: str, *, root: Optional[Path] = None) -> None:
    """The turn starts. An earlier attempt at the same chat message may have been killed after it read something: that is
    offered again."""
    box = _chat_dir(chat_id, root)
    offered, taken, closed = box / "open", box / "taken", box / "closed"
    taken.mkdir(parents=True, exist_ok=True)
    if closed.is_dir() and not offered.exists():
        os.rename(closed, offered)
    offered.mkdir(exist_ok=True)
    for message in taken.glob("*.json"):
        os.replace(message, offered / message.name)
    turn = _turn_file(turn_id, root)
    turn.parent.mkdir(parents=True, exist_ok=True)
    _write(turn, _safe(chat_id))
    _prune(root)


def put(chat_id: str, message: dict[str, Any], *, root: Optional[Path] = None) -> bool:
    """Offer one message ({"id", "text", "said_at", "ack"}). False: this turn reads nothing any more."""
    box, name = _chat_dir(chat_id, root), f"{_safe(message['id'])}.json"
    if (box / "taken" / name).exists():
        return True
    try:
        _write(box / "open" / name, json.dumps(message))
    except OSError:
        return False
    return True


def withdraw(chat_id: str, message_id: str, *, root: Optional[Path] = None) -> bool:
    """She took it back. False: the turn has read it already, or never had it."""
    try:
        (_chat_dir(chat_id, root) / "open" / f"{_safe(message_id)}.json").unlink()
        return True
    except OSError:
        return False


def status(chat_id: str, message_id: Optional[str] = None, *, root: Optional[Path] = None) -> str:
    """"taken" (the turn has read that message), "open", "closed", or "absent": no turn has a mailbox under this id."""
    box = _chat_dir(chat_id, root)
    if message_id and (box / "taken" / f"{_safe(message_id)}.json").exists():
        return "taken"
    return "open" if (box / "open").is_dir() else "closed" if (box / "closed").is_dir() else "absent"


def close(chat_id: str, *, root: Optional[Path] = None) -> None:
    box = _chat_dir(chat_id, root)
    try:
        os.rename(box / "open", box / "closed")
    except OSError:
        pass    # closed already, or never opened


def taken_messages(chat_id: str, *, root: Optional[Path] = None) -> list[dict[str, Any]]:
    """What the turn has read, in the order she said it."""
    return _read_all(_chat_dir(chat_id, root) / "taken")


def forget(turn_id: str, chat_id: str, *, root: Optional[Path] = None) -> None:
    """The turn is over and answered."""
    try:
        _turn_file(turn_id, root).unlink(missing_ok=True)
        shutil.rmtree(_chat_dir(chat_id, root), ignore_errors=True)
    except (OSError, ValueError):
        pass


def _read_all(folder: Path) -> list[dict[str, Any]]:
    out = []
    for path in folder.glob("*.json"):
        try:
            message = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(message, dict) and str(message.get("text") or "").strip():
            out.append(message)
    return sorted(out, key=lambda m: str(m.get("said_at") or ""))


def _prune(root: Optional[Path]) -> None:
    """A turn that was killed and never tried again leaves its folder. Her words do not stay there."""
    oldest = time.time() - KEEP_SEC
    root = root or DEFAULT_STATE_DIR
    for path in [*(root / SUBDIR / "chats").glob("*"), *(root / SUBDIR / "turns").glob("*")]:
        try:
            if path.stat().st_mtime < oldest:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
        except OSError:
            continue


# --- the motor's side ------------------------------------------------------------------------------

def _env_file_value(path: Optional[str], key: str) -> Optional[str]:
    """KEY in a warm slot's per-turn env file; the last line about it counts (as turn_end_review_hook reads it)."""
    if not path:
        return None
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    value = None
    for line in lines:
        line = line.strip()
        if line.startswith(f"unset {key}"):
            value = None
            continue
        line = line[len("export "):] if line.startswith("export ") else line
        if line.startswith(f"{key}="):
            try:
                value = next(iter(shlex.split(line[len(key) + 1:])), None)
            except ValueError:
                continue
    return value


def chat_of_turn(env: Optional[dict] = None, *, root: Optional[Path] = None) -> Optional[str]:
    """The chat message this motor answers, or None when its turn has no mailbox."""
    env = dict(os.environ) if env is None else env
    turn_id = str(env.get(CORRELATION_ENV) or "").strip() or _env_file_value(env.get("CLAUDE_ENV_FILE"), CORRELATION_ENV)
    if not turn_id:
        return None
    try:
        return _turn_file(turn_id, root).read_text(encoding="utf-8").strip() or None
    except (OSError, ValueError):
        return None


def take(chat_id: str, *, root: Optional[Path] = None, late: bool = False) -> list[dict[str, Any]]:
    """What she said since the last step. Each message is given out once."""
    box = _chat_dir(chat_id, root)
    out = []
    for message in _read_all(box / "open"):
        name = f"{_safe(message.get('id'))}.json"
        try:
            os.rename(box / "open" / name, box / "taken" / name)
        except OSError:
            continue    # another hook was first, or she took it back
        out.append(message)
        if late:
            try:
                (box / "late").touch()
            except OSError:
                pass
    return out


def was_late(chat_id: str, *, root: Optional[Path] = None) -> bool:
    """The Stop hook has already held this turn for a message of hers, so its next stop is still the first one to review."""
    try:
        return (_chat_dir(chat_id, root) / "late").exists()
    except ValueError:
        return False


def join_answers(first: Optional[str], second: Optional[str]) -> str:
    """The answer Orion had when the Stop hook held the turn, and what they wrote to her late message."""
    return "\n\n".join(part.strip() for part in (first, second) if part and part.strip())


def is_late_feedback(event: Any) -> bool:
    """The stream event that carries the Stop hook's push back into the session."""
    if not isinstance(event, dict) or event.get("type") != "user":
        return False
    content = (event.get("message") or {}).get("content")
    texts = [content] if isinstance(content, str) else [
        b.get("text") for b in (content or []) if isinstance(b, dict) and b.get("type") == "text"]
    return any(isinstance(t, str) and t.lstrip().startswith("Stop hook feedback:") and LATE_MARKER in t for t in texts)


def _said(messages: list[dict[str, Any]]) -> str:
    parts = []
    for message in messages:
        parts.append(f"<juniper_said>\n{str(message['text']).strip()[:TEXT_MAX_CHARS]}\n</juniper_said>")
        ack = str(message.get("ack") or "").strip()
        if ack:
            parts.append(f'(On autopilot you already said to that: "{ack}")')
    return "\n".join(parts)


def step_words(messages: list[dict[str, Any]]) -> str:
    return ("Juniper just said this to you, while you work on her earlier message:\n" + _said(messages) + "\n"
            "It is hers, and it is new. Take it into account from here on: she may be adding something, changing her mind, or "
            "asking you to stop. Your reply at the end answers both messages.")


def late_words(messages: list[dict[str, Any]]) -> str:
    return (f"{LATE_MARKER}\n" + _said(messages) + "\n"
            "She gets the answer you just wrote as it is. Now write only what you want to say to this new message; it is put "
            "under that answer. Use your tools first if you need them.")


def main(stdin_text: Optional[str] = None, argv: Optional[list[str]] = None) -> int:
    """The PostToolUse hook. Whatever goes wrong here, the step goes on."""
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[args.index("--state-dir") + 1]) if "--state-dir" in args[:-1] else DEFAULT_STATE_DIR
    try:
        event = json.loads((sys.stdin.read() if stdin_text is None else stdin_text) or "{}")
        if event.get("agent_id"):
            return 0    # a helper's step: her words are for Orion
        chat_id = chat_of_turn(root=root)
        messages = take(chat_id, root=root) if chat_id else []
        if messages:
            sys.stdout.write(json.dumps({"hookSpecificOutput": {
                "hookEventName": str(event.get("hook_event_name") or "PostToolUse"), "additionalContext": step_words(messages)}}))
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"interject hook: {type(exc).__name__}\n")
    return 0


def hook_entry(python_bin: str) -> dict[str, Any]:
    """The PostToolUse and PostToolUseFailure entry for --settings."""
    command = " ".join(shlex.quote(p) for p in (python_bin, "-S", str(Path(__file__).resolve())))
    return {"matcher": "", "hooks": [{"type": "command", "command": command, "timeout": HOOK_TIMEOUT_SEC}]}


if __name__ == "__main__":
    raise SystemExit(main())
