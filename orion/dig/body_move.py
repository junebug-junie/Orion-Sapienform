"""`python -P -m orion.dig body move <motion> <effort> <ms> --why "<why>"`: ask your car body for ONE move.

Issue #4932; spec docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md.

Run it in a chat turn with Juniper, only while she has armed a session at the car (`body car` shows
it). The command sends the turn's id (`ORION_TURN_CORRELATION_ID`) and the four words to the Hub
(`POST /api/body/move`). The Hub checks that the id is a turn running now from her Hub chat, then
asks Cortex for `skills.body.traverse.v1`. The verb, the Pi's lease and its admission decide; this
command only prints their answer. It never retries: a second move is a new choice.

"completed" means the Uno ran the motor command, not that the wheels moved.

Every ask appends to ``$ORION_DIG_HOME/body/moves.jsonl`` before the Hub call, and again with the
outcome, including when the call is lost and no result file is written. The line says chooser
orion. It does not carry why (issue #4948).
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from orion.dig.look import turn_id

#: Orion's turn runs in the harness governor, which reaches the Hub on the host as host.docker.internal.
HUB_URL_ENV = "ORION_DIG_HUB_URL"
DEFAULT_HUB_URL = "http://host.docker.internal:8080"
MOVE_PATH = "/api/body/move"
# The Hub waits up to 30 s for Cortex; a little more here so the Hub's own answer arrives.
HTTP_TIMEOUT_SEC = 40.0
MOTIONS = ("forward", "back", "spin_left", "spin_right")
EFFORTS = ("low", "medium")
MIN_MS, MAX_MS = 200, 1000
WHY_MAX_CHARS = 280
# Orion's own notebook of asks. Not a Hub log, and not the Pi's row (issue #4956).
TRACE_REL = "body/moves.jsonl"
CHOOSER = "orion"
TRACE_NOTE = "recorded in body/moves.jsonl as your ask (chooser orion)"
# Must equal orion/embodiment/body_traverse.ACTION_ID_PREFIX (test_body_move_cmd pins it).
ACTION_ID_PREFIX = "orion-"
# Copied fields are upstream words, not Orion's why. Keep only short code-shaped text (issue #4948).
COPIED_MAX_CHARS = 160
_CODE = re.compile(r"^[a-z0-9_:.-]{1,40}$")
NO_OUTCOME = "no outcome line (the turn ended during the wait)"
MOVES_DEFAULT_N, MOVES_MAX_N = 10, 50

USAGE = ('usage: body move forward|back|spin_left|spin_right low|medium <200-1000 ms> --why "<your reason>"\n'
         "  one move of your car body; only in a chat turn with Juniper, only in a session she armed at the car\n"
         "  (body car shows it). medium waits for the camera witness to be calibrated.")

Post = Callable[[str, dict, float], Any]


class BodyMoveError(Exception):
    pass


def hub_url(environ: Optional[dict] = None) -> str:
    env = os.environ if environ is None else environ
    return (env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")


def parse(args: list[str]) -> dict[str, Any]:
    """The four words from `body move`'s arguments (after "move"). Raises BodyMoveError with the usage."""
    if "--why" not in args:
        raise BodyMoveError(f"say why with --why\n{USAGE}")
    cut = args.index("--why")
    head, why = args[:cut], " ".join(args[cut + 1:]).strip()
    if len(head) != 3:
        raise BodyMoveError(USAGE)
    motion, effort, ms = head
    if motion not in MOTIONS:
        raise BodyMoveError(f"motion must be one of {', '.join(MOTIONS)}\n{USAGE}")
    if effort not in EFFORTS:
        raise BodyMoveError(f"effort must be one of {', '.join(EFFORTS)}\n{USAGE}")
    try:
        duration_ms = int(ms)
    except ValueError:
        raise BodyMoveError(f"duration must be whole milliseconds, {MIN_MS} to {MAX_MS}\n{USAGE}") from None
    if not MIN_MS <= duration_ms <= MAX_MS:
        raise BodyMoveError(f"duration must be {MIN_MS} to {MAX_MS} ms\n{USAGE}")
    if not why:
        raise BodyMoveError(f"say why with --why\n{USAGE}")
    if len(why) > WHY_MAX_CHARS:
        raise BodyMoveError(f"why is at most {WHY_MAX_CHARS} characters")
    return {"motion": motion, "effort": effort, "duration_ms": duration_ms, "why": why}


def trace_path(home: Path) -> Path:
    return Path(home) / TRACE_REL


def append_trace(home: Optional[Path], record: dict[str, Any]) -> bool:
    """Append one ask line. A disk error never hides the Hub's answer. why is not a field."""
    if home is None:
        return False
    record.pop("why", None)
    try:
        path = trace_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
        return True
    except OSError:
        return False


def _trace(home: Optional[Path], *, asked_at: str, turn_id_value: str, words: dict[str, Any],
           outcome: str, reason: str = "", sent: Optional[bool] = None,
           action_id: Optional[str] = None, move_corr: Optional[str] = None,
           why_code: Optional[str] = None, action_id_dropped: bool = False,
           motion_observed: Any = None, witness_reason: Optional[str] = None,
           record_motion: bool = False) -> bool:
    record = {
        "asked_at": asked_at,
        "turn_id": turn_id_value,
        "chooser": CHOOSER,
        "motion": words["motion"],
        "effort": words["effort"],
        "duration_ms": words["duration_ms"],
        "outcome": outcome,
        # The verb's reason, cut to 160 characters. Not a code: unknown-path reasons are prose.
        # The free-text why is a different field and is not copied here (issue #4948).
        "reason": reason[:COPIED_MAX_CHARS],
        # Hub refusal code, or "absent" when a gate refusal omitted the key and never left
        # (no move_corr). A verb refusal carries move_corr and keeps why_code null.
        "why_code": why_code if isinstance(why_code, str) and _CODE.match(why_code) else None,
        "sent": sent,
        "action_id": action_id if isinstance(action_id, str) and action_id.startswith(ACTION_ID_PREFIX)
        and len(action_id) <= 80 else None,
        "move_corr": move_corr,
        # A receipt, not a verdict: no camera judged this move. Stays null until the witness is
        # calibrated (issue #4945) and its verdict is joined here by action_id.
        "witness": None,
    }
    if action_id_dropped:
        record["action_id_dropped"] = True
    if record_motion:
        # The verb's own bool, or null when it sent none. Not a camera verdict (issue #4945).
        record["motion_observed"] = motion_observed if isinstance(motion_observed, bool) else None
        record["witness_reason"] = (witness_reason if isinstance(witness_reason, str)
                                    and _CODE.match(witness_reason) else None)
    return append_trace(home, record)


def _post_json(url: str, payload: dict, timeout: float) -> Any:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def _with_trace(message: str, recorded: bool) -> str:
    return f"{message}\n{TRACE_NOTE}" if recorded else message


def move(args: list[str], *, post: Optional[Post] = None, environ: Optional[dict] = None,
         home: Optional[Path] = None) -> tuple[list[str], dict]:
    """Ask once. Returns (lines to print, the full answer). Raises BodyMoveError when it could not ask.

    When ``home`` is set, the ask is appended to ``body/moves.jsonl`` before the Hub call, and again
    with the outcome. A lost connection still leaves the first line: the result file is not written
    on this raise, and issue #4956 stores no row.
    """
    words = parse(args)
    tid = turn_id(environ)
    asked_at = datetime.now(timezone.utc).isoformat()
    if not tid:
        recorded = _trace(home, asked_at=asked_at, turn_id_value="", words=words, outcome="not_sent",
                          reason="no_turn", sent=False)
        raise BodyMoveError(_with_trace(
            "only inside a chat turn (no ORION_TURN_CORRELATION_ID here); nothing was sent", recorded))
    # Written before the post. A kill during the wait still leaves this line.
    recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="asked")
    payload = {"turn_id": tid, **words}
    url = hub_url(environ) + MOVE_PATH
    try:
        answer = (post or _post_json)(url, payload, HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="refused",
                              reason=f"http_{exc.code}", sent=False) or recorded
            raise BodyMoveError(_with_trace(
                f"the Hub refused the request (HTTP {exc.code}); nothing was sent", recorded)) from exc
        recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="unknown",
                          reason=f"http_{exc.code}", sent=None) or recorded
        raise BodyMoveError(_with_trace(
            f"the Hub failed (HTTP {exc.code}): whether the car moved is unknown; "
            "body car lists only moves the Pi answered, so ask Juniper what the car did", recorded)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # The Hub may have sent the request before the connection broke.
        recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="unknown",
                          reason=type(exc).__name__, sent=None) or recorded
        raise BodyMoveError(_with_trace(
            f"could not hear the Hub ({type(exc).__name__}): whether the car moved is unknown; "
            "body car lists only moves the Pi answered, so ask Juniper what the car did", recorded)) from exc
    except ValueError as exc:
        recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="unknown",
                          reason="unreadable", sent=None) or recorded
        raise BodyMoveError(_with_trace(
            "the Hub answered with something unreadable: whether the car moved is unknown", recorded)) from exc
    if not isinstance(answer, dict):
        recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words, outcome="unknown",
                          reason="unreadable", sent=None) or recorded
        raise BodyMoveError(_with_trace(
            "the Hub answered with something unreadable: whether the car moved is unknown", recorded))
    action_id = answer.get("action_id")
    move_corr = answer.get("move_corr")
    raw_status = str(answer.get("status") or "unknown")
    raw_id = action_id if isinstance(action_id, str) else None
    kept = bool(raw_id and raw_id.startswith(ACTION_ID_PREFIX) and len(raw_id) <= 80)
    # A refusal before send has no id. A timeout has none either. A finished status, or a bad id
    # on any non-refusal, must not be stored as a joinable completed ask.
    finished_without_id = raw_status not in ("refused", "outcome_unknown", "unknown") and not kept
    bad_id = raw_id is not None and not kept and raw_status != "refused"
    # absent is only a Hub gate that omitted the key (no move_corr: the call never left).
    # A verb refusal has no why_code either, but the route adds move_corr. Stamping absent
    # there hides no_session, because body moves prints why_code before reason.
    left_hub = isinstance(move_corr, str) and bool(move_corr)
    if "why_code" not in answer and raw_status == "refused" and not left_hub:
        code: Optional[str] = "absent"
    else:
        code = answer.get("why_code") if isinstance(answer.get("why_code"), str) else None
    seen = answer.get("motion_observed")
    witness_reason = answer.get("witness_reason")
    recorded = _trace(home, asked_at=asked_at, turn_id_value=tid, words=words,
                      outcome="outcome_unknown" if finished_without_id else raw_status,
                      reason=str(answer.get("reason") or ""),
                      sent=answer.get("sent") if isinstance(answer.get("sent"), bool) else None,
                      action_id=raw_id,
                      move_corr=move_corr if isinstance(move_corr, str) else None,
                      why_code=code,
                      action_id_dropped=finished_without_id or bad_id,
                      motion_observed=seen, witness_reason=witness_reason if isinstance(witness_reason, str) else None,
                      record_motion=True) or recorded
    return render(answer, words, traced=recorded), answer


def render(answer: dict, words: dict, *, traced: bool = False) -> list[str]:
    status = str(answer.get("status") or "unknown")
    reason = str(answer.get("reason") or "")
    summary = str(answer.get("summary") or "").strip()
    lines = [f"body move {words['motion']} {words['effort']} {words['duration_ms']} ms: {status}"
             + (f" ({reason})" if reason else "")]
    if summary:
        lines.append(summary)
    elif answer.get("detail"):
        lines.append(str(answer["detail"]))
    if answer.get("retry_after_s") is not None:
        lines.append(f"wait {answer['retry_after_s']} s before another move")
    if answer.get("guidance"):
        lines.append(str(answer["guidance"]))
    if status == "completed":
        seen = answer.get("motion_observed")
        if seen is True:
            lines.append("completed, and the camera saw motion")
        elif seen is False:
            lines.append("completed, and the camera saw no motion")
        else:
            lines.append("completed = the motor command ran; no camera verdict, so it does not prove the wheels moved")
    if answer.get("action_id"):
        lines.append(f"action {answer['action_id']} (body car lists it once the Pi's record lands)")
    if traced:
        lines.append(TRACE_NOTE)
    return lines


def read_asks(home: Optional[Path]) -> tuple[list[dict[str, Any]], int]:
    """One entry per ask in body/moves.jsonl, oldest first, and the count of unreadable lines.

    An ask is its lines with the same (turn_id, asked_at): the "asked" line and its outcome line. An ask
    with no outcome line (a turn killed during the wait) keeps outcome NO_OUTCOME. Counting entries,
    not lines, so a finished ask counts once.
    """
    if home is None or not trace_path(home).is_file():
        return [], 0
    asks: dict[tuple[str, str], dict[str, Any]] = {}
    bad = 0
    for line in trace_path(home).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(row, dict) or not row.get("asked_at"):
            bad += 1
            continue
        key = (str(row.get("turn_id") or ""), str(row["asked_at"]))
        ask = asks.setdefault(key, {**row, "outcome": NO_OUTCOME})
        if row.get("outcome") != "asked":
            ask.update(row)
    return list(asks.values()), bad


def parse_moves_n(args: list[str]) -> int:
    if not args:
        return MOVES_DEFAULT_N
    if len(args) == 1 and args[0].isdigit() and 1 <= int(args[0]) <= MOVES_MAX_N:
        return int(args[0])
    raise BodyMoveError(f"usage: body moves [<n>]   (last <n> asks, 1-{MOVES_MAX_N}, default {MOVES_DEFAULT_N})")


def render_asks(asks: list[dict[str, Any]], bad: int, n: int, *, today: Optional[str] = None) -> list[str]:
    today = today or datetime.now(timezone.utc).date().isoformat()
    todays = [a for a in asks if str(a.get("asked_at", "")).startswith(today)]
    lines = [f"your asks to move the car (body/moves.jsonl): {len(asks)} in all, {len(todays)} today (UTC {today}), "
             f"{sum(1 for a in todays if a.get('sent') is True)} of today's sent; one ask = its asked line + its outcome line"]
    for a in asks[-n:]:
        why = a.get("why_code") or a.get("reason") or ""
        lines.append(f"  {a.get('asked_at')}  turn {a.get('turn_id') or '-'}  {a.get('motion')} {a.get('effort')} "
                     f"{a.get('duration_ms')} ms -> {a.get('outcome')}" + (f" ({why})" if why else "")
                     + f"  sent={a.get('sent')}" + (f"  {a['action_id']}" if a.get("action_id") else "")
                     + ("  id dropped" if a.get("action_id_dropped") else "")
                     + ("  camera saw motion" if a.get("motion_observed") is True else "")
                     + ("  camera saw no motion" if a.get("motion_observed") is False else ""))
    if not asks:
        lines.append("  no asks yet")
    lines.append("completed = the motor command ran. motion_observed is the verb's bool, or null when the "
                 "verb sent none. witness stays null until the camera is calibrated (issue #4945). "
                 "body car shows what the Pi stored, by action id.")
    if bad:
        lines.append(f"{bad} unreadable line(s) skipped")
    return lines


__all__ = ["ACTION_ID_PREFIX", "BodyMoveError", "NO_OUTCOME", "TRACE_NOTE", "USAGE", "append_trace", "hub_url",
           "move", "parse", "parse_moves_n", "read_asks", "render", "render_asks"]
