"""Turn-end review Stop hook: push back once when Orion tries to end a Juniper chat turn.

Spec: docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md. Issue #4769:
a turn can end on "Now I'll do X" with no tool call, so X never happens. Kev replay gate (PR #4823):
Kev failed (28% of pairs flipped, floor 80%), so the default mode is "agent".

Run by file path from the claude subprocess (python /app/orion/fcc/turn_end_review_hook.py); it puts
the repo root on sys.path itself. Installed under hooks.Stop in the one --settings JSON that
orion/harness/fcc_motor.py builds, so spawned turns and warm chat slots both get it.

How one stop goes:
 1. Find this turn's record. The governor writes
    <state>/turn_end_review/<correlation_id>.json before the turn (write_turn_record). The hook finds
    the correlation id in ORION_TURN_CORRELATION_ID (spawned turns), else in the slot's per-turn env
    file named by CLAUDE_ENV_FILE (warm slots), read from disk. Missing or stale record:
    skipped:no_turn_record, never "assume chat". (Spec deviation, see the PR: the governor cannot know
    Claude's session id before a chat turn, because warm slots /clear before every turn.)
 2. Second stop of a turn passes (stop_hook_active, or the record already holds a block). That line
    carries the measured outcome: tool calls after the block, a Task call, dirty files after.
 3. Skip kinds other than "chat" (skipped:kind), and turns with < 20% budget left (skipped:budget).
 4. Arm: canary = sha256(correlation_id) parity (even -> A, Kev; odd -> B, agent); kev = A; agent = B.
 5. agent mode (shipped) asks Kev nothing: kev_error "not_asked", and the Kev module is not imported.
    canary/kev modes ask Kev (state layout): shadow only on Arm B; on Arm A a timeout or off-contract
    answer lets the stop through, judged false.
 6. One JSON line per stop to <state>/turn_end_review.jsonl. The governor joins it by correlation id
    into run_artifact.turn_end_review (collect_turn_review), then deletes the record.

Any error inside the hook lets the stop through: a broken hook must never hold a turn.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

if __name__ == "__main__":  # run by file path: make "orion" importable
    _repo = str(Path(__file__).resolve().parents[2])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from orion.fcc import interject  # noqa: E402
from orion.harness.stop_reason import is_outside_stop  # noqa: E402

DEFAULT_STATE_DIR = Path("/mnt/orion-fcc/state")
RECORD_SUBDIR = "turn_end_review"
DECISIONS_FILE = "turn_end_review.jsonl"
MODE_ENV = "ORION_TURN_END_REVIEW"
KEV_URL_ENV = "ORION_TURN_END_REVIEW_KEV_URL"
KEV_TIMEOUT_ENV = "ORION_TURN_END_REVIEW_KEV_TIMEOUT_MS"
CORRELATION_ENV = "ORION_TURN_CORRELATION_ID"  # = fcc_motor.TURN_CORRELATION_ENV
MODES = ("off", "canary", "kev", "agent")
DEFAULT_MODE = "agent"
REVIEWED_KINDS = frozenset({"chat"})
KEV_LAYOUT = "state"  # picked by the replay gate (docs/reports/2026-12-09-turn-end-review-kev-replay.md)
MIN_BUDGET_LEFT_FRAC = 0.2
REVIEW_CEILING_SEC = 120.0
# The hook text asks the model to finish inside REVIEW_CEILING_SEC. The motor
# cuts a review that is still running this long after that. Live reviews that
# called the helper ran 155 s, 425 s and 1034 s (issue #4968). A review that
# finishes inside the ceiling plus this grace is left alone.
REVIEW_CEILING_GRACE_SEC = 15.0
# Not a cut-short code (orion/harness/cut_short.py). A cut-short draft is built
# from tool findings and would replace the answer from before the review.
REVIEW_CEILING_ERROR_CODE = "fcc_turn_end_review_ceiling"
STALE_GRACE_SEC = 120.0
HOOK_TIMEOUT_SEC = 15
# Every push starts with this, so the motor can tell our block from any other Stop hook's in the stream.
REVIEW_MARKER = "Turn-end review:"
# The CLI's final result is only the last assistant message, so after a push that message replaces the
# answer. A turn with nothing to check replies with exactly this token and the motor keeps the earlier
# answer (keep_answer). A protocol token, not a reading of Orion's prose.
KEEP_ANSWER_TOKEN = "KEEP_ANSWER"
# A new answer that starts with this line always replaces the earlier one, even a short correction.
REPLACE_ANSWER_TOKEN = "REPLACE_ANSWER"
STOP_FEEDBACK_PREFIX = "Stop hook feedback:"
DECISIONS_ROTATE_BYTES = 8_000_000
# keep_answer floor: a post-push reply under a third of an earlier answer of 200+ chars keeps the earlier.
ANSWER_FLOOR_MIN_CHARS = 200
ANSWER_FLOOR_FRAC = 1 / 3
RECORD_MAX_AGE_SEC = 24 * 3600
EDIT_TOOLS = frozenset({"Edit", "Write", "NotebookEdit", "MultiEdit"})
AGENT_TOOLS = frozenset({"Task", "Agent"})
GIT_TIMEOUT_SEC = 5.0


class TurnRecordV1(BaseModel):
    """What the governor knows about the turn, written before it starts."""

    model_config = ConfigDict(extra="forbid")

    correlation_id: str
    turn_kind: str | None = None
    juniper_text: str = Field(default="", max_length=1500)
    # Her whole message. The check on Orion's GitHub writes reads it (``heard_this_turn``): the chat log gets it only
    # after the turn, too late for a write made during it.
    heard: str = ""
    budget_sec: float | None = None
    deadline_epoch: float | None = None
    cwd: str | None = None
    dirty_at_start: list[str] | None = None
    # The folder is the shared checkout, so a concurrent session's edit during the turn can leak
    # into the dirty-file delta (spec item 4, delta_concurrent_risk).
    shared_checkout: bool = False
    # False when the turn cannot call Task (self-report scope, reading-only): the push asks Orion to
    # check the work itself instead of starting a review agent.
    agent_tool_available: bool = True
    written_at: float
    # Set by the hook when it blocks; makes a later stop the second one even across a resume.
    block: dict[str, Any] | None = None


def state_dir() -> Path:
    return DEFAULT_STATE_DIR


def _record_path(correlation_id: str, root: Path) -> Path:
    safe = "".join(ch for ch in str(correlation_id) if ch.isalnum() or ch in "-_.")[:128]
    if not safe:
        raise ValueError("empty correlation id")
    return root / RECORD_SUBDIR / f"{safe}.json"


def review_mode(env: Optional[dict] = None) -> str:
    raw = str((env if env is not None else os.environ).get(MODE_ENV, "") or "").strip().lower()
    if not raw:
        return DEFAULT_MODE
    return raw if raw in MODES else "off"  # an unknown value never blocks anything


# --- governor side ---------------------------------------------------------------------------------

def git_dirty_paths(cwd: str | None) -> list[str] | None:
    """Paths dirty in cwd's checkout, or None when git cannot say (never raises)."""
    if not cwd:
        return None
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "-c", "core.fsmonitor=false", "status", "--porcelain=v1", "-z",
             "--untracked-files=normal"],
            capture_output=True, timeout=GIT_TIMEOUT_SEC, env=env, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    paths: list[str] = []
    entries = out.stdout.decode("utf-8", "replace").split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        paths.append(path)
        if "R" in status or "C" in status:
            i += 1  # the rename source follows as its own entry
    return sorted(set(paths))


def prune_old_records(root: Path, *, now: float | None = None) -> int:
    """Delete records older than a day: a turn the governor never collected (a cancel at shutdown)."""
    t = time.time() if now is None else now
    removed = 0
    try:
        for p in (root / RECORD_SUBDIR).glob("*.json"):
            try:
                if t - p.stat().st_mtime > RECORD_MAX_AGE_SEC:
                    p.unlink()
                    removed += 1
            except OSError:
                continue
    except OSError:
        return removed
    return removed


def write_turn_record(record: TurnRecordV1, *, root: Path | None = None) -> Path:
    root = root or state_dir()
    path = _record_path(record.correlation_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(record.model_dump_json(), encoding="utf-8")
    os.replace(tmp, path)
    prune_old_records(root)
    return path


def build_turn_record(
    *,
    correlation_id: str,
    turn_kind: str | None,
    juniper_text: str | None,   # what she typed, whole
    budget_sec: float | None,
    cwd: str | None,
    shared_checkout: bool,
    now: float | None = None,
    dirty: Optional[list[str]] = None,
    agent_tool_available: bool = True,
) -> TurnRecordV1:
    t = time.time() if now is None else now
    return TurnRecordV1(
        correlation_id=str(correlation_id),
        turn_kind=turn_kind,
        juniper_text=str(juniper_text or "")[:1500],
        heard=str(juniper_text or ""),
        budget_sec=budget_sec,
        deadline_epoch=(t + budget_sec) if budget_sec else None,
        cwd=cwd,
        dirty_at_start=dirty,
        shared_checkout=shared_checkout,
        agent_tool_available=agent_tool_available,
        written_at=t,
    )


def read_decisions(correlation_id: str, *, root: Path | None = None, max_bytes: int = 4_000_000) -> list[dict]:
    """This turn's decision lines: the tail of the rotated file, then the tail of the live one, in order.

    Both files, so a rotation between a turn's block line and its collect cannot drop the block and
    relabel a pushed turn as passed.
    """
    live = (root or state_dir()) / DECISIONS_FILE
    data = ""
    for path in (live.with_suffix(".jsonl.1"), live):
        try:
            with path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - max_bytes))
                data += fh.read().decode("utf-8", "replace") + "\n"
        except OSError:
            continue
    out = []
    for line in data.splitlines():
        if correlation_id not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("correlation_id") == correlation_id:
            out.append(row)
    return out


def collect_turn_review(
    correlation_id: str, *, stop_reason: str | None = None, root: Path | None = None,
) -> dict | None:
    """After the turn: the decision lines joined for run_artifact.turn_end_review; deletes the record.

    None when the hook never ran for this turn (mode off, or a turn the hook did not reach).
    """
    root = root or state_dir()
    written_at = None
    try:
        path = _record_path(correlation_id, root)
        try:
            written_at = TurnRecordV1.model_validate_json(path.read_text(encoding="utf-8")).written_at
        except (OSError, ValueError):
            written_at = None
        path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass
    lines = read_decisions(correlation_id, root=root)
    if written_at is not None:
        # A retry or duplicate delivery reuses the correlation id: keep only this attempt's lines.
        lines = [row for row in lines if float(row.get("ts") or 0.0) >= written_at - 1.0]
    # The motor's answer line (record_answer) is not a stop.
    answer = [row for row in lines if row.get("line") == "answer"]
    lines = [row for row in lines if row.get("line") != "answer"]
    if not lines:
        return None
    first = lines[0]
    blocked = any(row.get("action") == "block" for row in lines)
    second = [row for row in lines if row.get("stop_index") == 2]
    if not blocked:
        outcome = "passed"
    elif second:
        outcome = "continued_after_block"
    elif is_outside_stop(stop_reason):
        # Stopped from outside after the block (Juniper's stop, a GPU recall, a deploy): not the arm's cost.
        outcome = "cut_from_outside"
    elif stop_reason:
        # The motor cut the turn after the block: a cost of the arm, never a catch (spec item 6).
        outcome = "cut_after_block"
    else:
        outcome = "no_second_stop"
    summary = {k: first.get(k) for k in (
        "arm", "mode", "turn_kind", "judged", "kev_choice", "kev_probs", "kev_ms", "kev_error", "action",
        "reason_kind", "skipped", "budget_left_frac", "budget_source", "clock_budget_sec", "record_budget_sec",
        "files_changed_this_turn", "files_edited_by_turn", "new_dirty_not_edited", "agent_tool_available",
        "review_ceiling_sec")}
    if answer:
        summary.update({k: answer[-1].get(k) for k in ("earlier_chars", "after_push_chars", "kept_earlier",
                                                       "answer_rule")})
    elif blocked:
        # Blocked but the motor never saw the push (or was killed before writing): the reply may be
        # the post-push text. A live check treats this as the replacement bug, not a coverage gap.
        summary["answer_rule"] = "missing"
    if second:
        last = second[-1]
        summary.update({k: last.get(k) for k in (
            "tools_after_block", "task_called", "dirty_files_before", "dirty_files_after", "added_sec")})
    return {"correlation_id": correlation_id, "outcome": outcome, "stops": len(lines),
            "stop_reason": stop_reason, **summary}


# --- hook side -------------------------------------------------------------------------------------

def _env_file_value(path: str | None, key: str) -> str | None:
    """KEY's value in a warm slot's per-turn env file (lines 'export KEY=<shell-quoted>')."""
    if not path:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    value = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if line.startswith(f"unset {key}"):
            value = None
            continue
        if not line.startswith(f"{key}="):
            continue
        raw = line[len(key) + 1:]
        try:
            parts = shlex.split(raw)
        except ValueError:
            continue
        value = parts[0] if parts else ""
    return value or None


def turn_clock(env: dict) -> tuple[float | None, float | None]:
    """(budget_sec, deadline_epoch) from the motor's own turn clock: ORION_TURN_BUDGET_SEC /
    ORION_TURN_DEADLINE_EPOCH in the env (spawned turns) or the warm slot's env file. The same clock
    the repeat-failure breaker reads; None when absent or unparseable."""
    out = []
    for key in ("ORION_TURN_BUDGET_SEC", "ORION_TURN_DEADLINE_EPOCH"):
        raw = env.get(key) or _env_file_value(env.get("CLAUDE_ENV_FILE"), key)
        try:
            v = float(raw) if raw else None
        except ValueError:
            v = None
        out.append(v if v and v > 0 else None)
    return out[0], out[1]


def turn_correlation_id(env: Optional[dict] = None) -> str | None:
    env = env if env is not None else dict(os.environ)
    direct = str(env.get(CORRELATION_ENV) or "").strip()
    if direct:
        return direct
    return _env_file_value(env.get("CLAUDE_ENV_FILE"), CORRELATION_ENV)


def heard_this_turn(env: Optional[dict] = None, *, root: Path | None = None) -> str | None:
    """What Juniper typed to start this turn, and what she said while it ran (orion/fcc/interject.py). "" outside a turn, or
    in one she did not start; None when any of it cannot be read, so nobody can say."""
    corr = turn_correlation_id(env)
    if not corr:
        return ""
    root = root or state_dir()
    try:
        first = TurnRecordV1.model_validate_json(_record_path(corr, root).read_text(encoding="utf-8")).heard
        return "\n\n".join(part for part in (first, *interject.said_during_turn(corr, root=root)) if part)
    except (OSError, ValueError):
        return None


def _load_record(correlation_id: str | None, root: Path, now: float) -> TurnRecordV1 | None:
    if not correlation_id:
        return None
    try:
        record = TurnRecordV1.model_validate_json(_record_path(correlation_id, root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if record.correlation_id != correlation_id:
        return None
    max_age = (record.budget_sec or 0.0) + STALE_GRACE_SEC
    if now - record.written_at > max(max_age, STALE_GRACE_SEC):
        return None
    return record


def read_transcript(path: str | None) -> list[dict]:
    if not path:
        return []
    out: list[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("type") in ("user", "assistant"):
                    out.append(row)
    except OSError:
        return []
    return out


def _blocks(entry: dict) -> list[dict]:
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _is_tool_result(entry: dict) -> bool:
    return entry.get("type") == "user" and any(b.get("type") == "tool_result" for b in _blocks(entry))


def last_assistant_text(entries: list[dict]) -> str:
    """Text of the final assistant message: the text blocks after the last user/tool-result entry."""
    tail: list[str] = []
    last_seen = ""
    for e in entries:
        if e.get("type") == "user":
            tail = []
            continue
        texts = [b.get("text") or "" for b in _blocks(e) if b.get("type") == "text"]
        if texts:
            tail.extend(texts)
            last_seen = "\n".join(texts)
    text = "\n".join(t for t in tail if t).strip()
    return text or last_seen.strip()


def tool_uses(entries: Iterable[dict]) -> list[dict]:
    return [b for e in entries if e.get("type") == "assistant" for b in _blocks(e) if b.get("type") == "tool_use"]


def edited_paths(entries: list[dict]) -> set[str]:
    out = set()
    for b in tool_uses(entries):
        if b.get("name") in EDIT_TOOLS:
            inp = b.get("input") or {}
            p = inp.get("file_path") or inp.get("notebook_path")
            if p:
                out.add(str(p))
    return out


def arm_for(correlation_id: str, mode: str) -> str:
    if mode == "kev":
        return "A"
    if mode == "agent":
        return "B"
    return "A" if int(hashlib.sha256(correlation_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "B"


def _last_sentence(text: str) -> str:
    flat = " ".join(text.split())
    if not flat:
        return ""
    cut = max(flat.rstrip(".!? ").rfind(s) for s in (". ", "! ", "? "))
    return flat[cut + 2:] if cut >= 0 else flat


_FINAL_ANSWER = (
    f"then write your complete final answer to Juniper again, starting with the line {REPLACE_ANSWER_TOKEN}: "
    "it replaces your earlier message. "
    f"If this was a plain chat answer with nothing to check, reply with exactly {KEEP_ANSWER_TOKEN} and "
    "nothing else, and your earlier answer is kept."
)


def agent_reason(ceiling_sec: float, *, agent_tool: bool = True) -> str:
    if agent_tool:
        how = ("start one review agent (Task). Give it Juniper's request and what you changed. It checks each "
               "thing she asked for: done with proof, or missing. Fix what it finds, ")
    else:
        how = ("check each thing Juniper asked for yourself: done with proof, or missing. Fix what is "
               "missing, ")
    return (f"{REVIEW_MARKER} before you finish, {how}{_FINAL_ANSWER} "
            f"Keep the review under {int(ceiling_sec)} seconds.")


def unfinished_reason(last_message: str) -> str:
    quote = _last_sentence(last_message)[:300]
    return (f"{REVIEW_MARKER} you wrote: '{quote}'. Do it now, or say plainly why you can't. "
            f"Then write your complete final answer to Juniper again, starting with the line {REPLACE_ANSWER_TOKEN}: "
            "it replaces your earlier message.")


# --- motor side: keep the answer a push would otherwise replace -----------------------------------

def answer_rule(final_text: str | None, pre_block_answer: str, resolved: str | None, *, completed: bool) -> str:
    """Which keep_answer rule decided: replace_token, keep_token, empty, floor, cut, or rewrite."""
    if not completed:
        return "cut"
    head = (final_text or "").lstrip().partition("\n")[0].strip().strip("`'\".*_: ")
    if head == REPLACE_ANSWER_TOKEN:
        return "replace_token"
    bare = (final_text or "").strip().strip("`'\".*_ ").strip()
    if bare == KEEP_ANSWER_TOKEN:
        return "keep_token"
    if not bare:
        return "empty"
    return "floor" if resolved == pre_block_answer else "rewrite"


def record_answer(correlation_id: str | None, *, earlier: str, after_push: str | None, resolved: str | None,
                  completed: bool, rule: str | None = None, root: Path | None = None) -> dict | None:
    """The motor's answer line in the decisions file, so the governor joins it onto
    run_artifact.turn_end_review (motor metadata never reaches the artifact). Never raises.

    rule overrides the computed name. The review ceiling passes "ceiling". A Stop or a
    timeout stays "cut", so the two are countable apart in this file.
    """
    if not correlation_id:
        return None
    row = {"line": "answer", "correlation_id": correlation_id, "ts": time.time(),
           "earlier_chars": len(earlier), "after_push_chars": len(after_push or ""),
           "kept_earlier": resolved == earlier and (after_push or "") != earlier,
           "answer_rule": rule or answer_rule(after_push, earlier, resolved, completed=completed)}
    try:
        _append_line(row, root or state_dir())
    except OSError:
        return None
    return row

def is_review_feedback(event: dict) -> bool:
    """A stream-json event carrying this hook's block back into the session (a synthetic user message
    'Stop hook feedback:\n<reason>', probed on Claude Code 2.1.340)."""
    if not isinstance(event, dict) or event.get("type") != "user":
        return False
    content = (event.get("message") or {}).get("content")
    texts = [content] if isinstance(content, str) else [
        b.get("text") for b in (content or []) if isinstance(b, dict) and b.get("type") == "text"]
    return any(isinstance(t, str) and t.lstrip().startswith(STOP_FEEDBACK_PREFIX) and REVIEW_MARKER in t
               for t in texts)


def keep_answer(final_text: str | None, pre_block_answer: str | None, *, completed: bool) -> str | None:
    """The reply Juniper should get after a push.

    No push seen: the final text as is. A cut turn (timeout, stall, cancel, or the review
    ceiling) after a push: the answer from before the push, since the review did not finish. A finished turn: the earlier answer when the
    text after the push is empty or exactly KEEP_ANSWER, else the new full answer.
    """
    if pre_block_answer is None or not pre_block_answer.strip():
        return final_text
    if not completed:
        return pre_block_answer
    head, _, rest = (final_text or "").lstrip().partition("\n")
    if head.strip().strip("`'\".*_: ") == REPLACE_ANSWER_TOKEN:
        return rest.strip() or pre_block_answer   # an explicit rewrite, however short
    bare = (final_text or "").strip().strip("`'\".*_ ").strip()
    if not bare or bare == KEEP_ANSWER_TOKEN:
        return pre_block_answer
    # Floor: a reply far shorter than the answer it replaces is a status line ("Nothing to review."),
    # a review summary, or a lost answer, never a rewrite of the answer. Keep the earlier one.
    if len(pre_block_answer.strip()) >= ANSWER_FLOOR_MIN_CHARS and len(bare) < ANSWER_FLOOR_FRAC * len(pre_block_answer.strip()):
        return pre_block_answer
    return final_text


def _append_line(row: dict, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / DECISIONS_FILE
    try:
        if path.stat().st_size > DECISIONS_ROTATE_BYTES:
            os.replace(path, path.with_suffix(".jsonl.1"))   # one old generation kept
    except OSError:
        pass
    # One short write per line in append mode: lines from parallel turns do not interleave.
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def decide(
    hook_input: dict,
    *,
    env: Optional[dict] = None,
    root: Path | None = None,
    now: float | None = None,
    ask: Any = None,
    dirty: Any = git_dirty_paths,
) -> tuple[dict | None, dict]:
    """(stdout JSON for Claude Code or None to let the stop through, the decision line)."""
    env = env if env is not None else dict(os.environ)
    root = root or state_dir()
    t = time.time() if now is None else now
    mode = review_mode(env)
    session_id = hook_input.get("session_id")
    corr = turn_correlation_id(env)
    line: dict[str, Any] = {"ts": t, "correlation_id": corr, "session_id": session_id, "mode": mode,
                            "action": "pass", "judged": False, "stop_index": 1}
    if mode == "off":
        return None, {**line, "skipped": "mode_off"}
    record = _load_record(corr, root, t)
    if record is None:
        return None, {**line, "skipped": "no_turn_record"}
    line["turn_kind"] = record.turn_kind
    # A stop held only for a message of Juniper's (hold_for_juniper) was no review: this is still the first one.
    second_stop = bool(record.block or (hook_input.get("stop_hook_active") and not held_for_juniper(env, root)))
    if not second_stop and record.turn_kind not in REVIEWED_KINDS:
        return None, {**line, "skipped": "kind"}   # before the transcript read: other kinds can be large
    if not second_stop and held_for_juniper(env, root) and not came_to_an_end(hook_input, env, root):
        # A review would keep the answer from before the hold, and the late message would count as answered by it.
        return None, {**line, "skipped": "late_message_unanswered"}
    entries = read_transcript(hook_input.get("transcript_path"))

    if second_stop:
        block = record.block or {}
        after = entries[int(block.get("at_entries") or 0):]
        names = [b.get("name") for b in tool_uses(after)]
        dirty_after = dirty(record.cwd)
        return None, {**line, "stop_index": 2, "arm": block.get("arm"),
                      "reason_kind": "second_stop",
                      "tools_after_block": len(names),
                      "task_called": any(n in AGENT_TOOLS for n in names),
                      "dirty_files_before": block.get("dirty_files"),
                      "dirty_files_after": None if dirty_after is None else len(dirty_after),
                      "added_sec": round(t - float(block.get("at") or t), 1)}

    # The motor's turn clock wins; the governor's record is the fallback. Both are stamped.
    clock_budget, clock_deadline = turn_clock(env)
    budget_sec = clock_budget or record.budget_sec
    deadline_epoch = clock_deadline or record.deadline_epoch
    line.update({"clock_budget_sec": clock_budget, "record_budget_sec": record.budget_sec,
                 "budget_source": "turn_clock" if clock_budget and clock_deadline else "record"})
    if not (clock_budget and clock_deadline):
        budget_sec, deadline_epoch = record.budget_sec, record.deadline_epoch
    budget_left = None
    if budget_sec and deadline_epoch:
        budget_left = max(0.0, (deadline_epoch - t) / budget_sec)
        line["budget_left_frac"] = round(budget_left, 3)
        if budget_left < MIN_BUDGET_LEFT_FRAC:
            return None, {**line, "skipped": "budget"}

    arm = arm_for(record.correlation_id, mode)
    # Claude Code 2.1.340 hands the final message to Stop hooks directly (probed 2026-12-09, plain and
    # stream-json -p); the transcript walk is the fallback for a CLI that does not.
    last = str(hook_input.get("last_assistant_message") or "").strip() or last_assistant_text(entries)
    edits = edited_paths(entries)
    now_dirty = dirty(record.cwd)
    delta = set(now_dirty or []) - set(record.dirty_at_start or [])
    if record.dirty_at_start is None:
        delta = set()
    files_changed = len(edits | delta)
    base = str(record.cwd or "").rstrip("/") + "/"
    own = {p[len(base):] if record.cwd and p.startswith(base) else p for p in edits}
    # Dirty paths that appeared during the turn but that this turn never edited: another session's
    # churn in the same checkout (or a tool that writes without Edit/Write).
    line["files_edited_by_turn"] = len(own)
    line["new_dirty_not_edited"] = len(delta - own)
    verdict = None
    kev_error = None
    if mode == "agent":
        # Kev failed the replay gate (PR #4823): no shadow call, so Juniper's words do not go to Kev and
        # Kev's one slot stays with substrate appraisal. Nothing from the Kev module is imported here.
        kev_error = "not_asked"
    else:
        from orion.fcc.turn_end_review_kev import TurnEndReviewInputV1, ask_kev

        review = TurnEndReviewInputV1.from_texts(
            record.juniper_text, last,
            tool_call_after_juniper=bool(tool_uses(entries)),
            files_changed_this_turn=files_changed,
        )
        url = str(env.get(KEV_URL_ENV) or "").strip()
        try:
            timeout_ms = float(env.get(KEV_TIMEOUT_ENV) or 2000)
        except ValueError:
            timeout_ms = 2000.0
        if ask is not None:
            verdict = ask(review)
        elif url:
            verdict = ask_kev(review, base_url=url, layout=KEV_LAYOUT, timeout_sec=timeout_ms / 1000.0)
        else:
            kev_error = "no_url"
    if verdict is not None:
        kev_error = verdict.kev_error
    line.update({
        "arm": arm, "files_changed_this_turn": files_changed,
        "judged": bool(verdict and verdict.judged),
        "kev_choice": verdict.choice if verdict else None,
        "kev_probs": verdict.probabilities if verdict else None,
        "kev_ms": verdict.kev_ms if verdict else None,
        "kev_error": kev_error,
    })

    remaining = (deadline_epoch - t) if deadline_epoch else None
    ceiling = REVIEW_CEILING_SEC if remaining is None else max(10.0, min(REVIEW_CEILING_SEC, remaining / 2.0))
    line["agent_tool_available"] = record.agent_tool_available
    if arm == "B":
        reason, reason_kind = agent_reason(ceiling, agent_tool=record.agent_tool_available), "agent_review"
    else:
        choice = verdict.choice if verdict else None
        if choice is None:
            return None, {**line, "reason_kind": "kev_error"}
        if choice == "done":
            return None, {**line, "reason_kind": "kev_done"}
        if choice == "unfinished":
            reason, reason_kind = unfinished_reason(last), "kev_unfinished"
        else:
            reason, reason_kind = agent_reason(ceiling, agent_tool=record.agent_tool_available), "kev_needs_review"
    # Remember the block in the record, so a later stop (even after a resume) is the second one.
    try:
        blocked = record.model_copy(update={"block": {
            "at": t, "at_entries": len(entries), "arm": arm,
            "dirty_files": None if now_dirty is None else len(now_dirty)}})
        write_turn_record(blocked, root=root)
    except (OSError, ValueError):
        pass
    line.update({"action": "block", "reason_kind": reason_kind, "review_ceiling_sec": round(ceiling, 1)})
    return {"decision": "block", "reason": reason}, line


# Her late message is answered in this turn only when the turn has this long left. Otherwise it gets a turn of its own.
MIN_SEC_FOR_A_LATE_MESSAGE = 120.0


def held_for_juniper(env: dict, root: Path) -> bool:
    chat_id = interject.chat_of_turn(env, root=root)
    return bool(chat_id) and interject.was_late(chat_id, root=root)


def came_to_an_end(hook_input: dict, env: dict, root: Path) -> bool:
    """False when what Orion wrote last is no answer: nothing at all, or a tool call that came out as text and never ran.
    Claude Code (probed on 2.1.358) says "nothing" in two ways: it leaves the field out, or, after a hold, it hands over the
    text from before the hold once more."""
    last = str(hook_input.get("last_assistant_message") or "").strip()
    if not last or last.endswith("</tool_call>"):
        return False
    chat_id = interject.chat_of_turn(env, root=root)
    return not (chat_id and interject.said_at_the_hold(chat_id, last, root=root))


def hold_for_juniper(hook_input: dict, env: dict, root: Path, *, now: float) -> dict | None:
    """She spoke since the last step: Orion reads it before the turn ends. With nothing to read the mailbox closes, so
    what she says from here on runs as its own turn (orion/fcc/interject.py). So it does when the message before has no
    answer yet (``came_to_an_end``): the motor deals with that, and an answer to the late one would hide it."""
    chat_id = interject.chat_of_turn(env, root=root)
    if not chat_id:
        return None
    _budget, deadline = turn_clock(env)
    if came_to_an_end(hook_input, env, root) and (deadline is None or deadline - now >= MIN_SEC_FOR_A_LATE_MESSAGE):
        messages = interject.take(chat_id, root=root, late=True, said=str(hook_input["last_assistant_message"]))
        if messages:
            return {"decision": "block", "reason": interject.late_words(messages)}
    interject.close(chat_id, root=root)
    return None


def main(stdin_text: str | None = None, argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # --state-dir only for tests that run the hook by file path; live turns use DEFAULT_STATE_DIR.
    root = Path(args[args.index("--state-dir") + 1]) if "--state-dir" in args[:-1] else state_dir()
    raw = sys.stdin.read() if stdin_text is None else stdin_text
    try:
        event = json.loads(raw or "{}")
        held = hold_for_juniper(event if isinstance(event, dict) else {}, dict(os.environ), root, now=time.time())
    except Exception as exc:  # noqa: BLE001 -- as below
        sys.stderr.write(f"interject at stop: {type(exc).__name__}\n")
        held = None
    if held is not None:
        sys.stdout.write(json.dumps(held))
        return 0
    try:
        hook_input = json.loads(raw or "{}")
        if not isinstance(hook_input, dict):
            hook_input = {}
        out, line = decide(hook_input, root=root)
    except Exception as exc:  # noqa: BLE001 - a broken hook never holds a turn
        try:
            corr = turn_correlation_id(dict(os.environ))
        except Exception:  # noqa: BLE001
            corr = None
        # The correlation id joins the error line onto the turn, so a crashed hook reads as
        # hook_error on the artifact, not as "the hook never ran".
        out, line = None, {"ts": time.time(), "correlation_id": corr, "action": "pass", "judged": False,
                           "skipped": "hook_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        _append_line(line, root)
    except OSError:
        pass
    if out is not None:
        sys.stdout.write(json.dumps(out))
    return 0


def hook_entry(python_bin: str) -> dict:
    """The Stop entry for --settings."""
    cmd = " ".join(shlex.quote(p) for p in (python_bin, str(Path(__file__).resolve())))
    return {"hooks": [{"type": "command", "command": cmd, "timeout": HOOK_TIMEOUT_SEC}]}


if __name__ == "__main__":
    raise SystemExit(main())
