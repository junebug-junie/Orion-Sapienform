"""`python -P -m orion.dig body move <motion> <effort> <ms> --why "<why>"`: ask your car body for ONE move.

Issue #4932; spec docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md.

Run it in a chat turn with Juniper, only while she has armed a session at the car (`body car` shows
it). The command sends the turn's id (`ORION_TURN_CORRELATION_ID`) and the four words to the Hub
(`POST /api/body/move`). The Hub checks that the id is a turn running now that Juniper typed in a Hub
browser, then asks Cortex for `skills.body.traverse.v1`. The verb, the Pi's lease and its admission
decide; this command only prints their answer. It never retries: a second move is a new choice.

"completed" means the Uno ran the motor command, not that the wheels moved.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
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


def _post_json(url: str, payload: dict, timeout: float) -> Any:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def move(args: list[str], *, post: Optional[Post] = None, environ: Optional[dict] = None) -> tuple[list[str], dict]:
    """Ask once. Returns (lines to print, the full answer). Raises BodyMoveError when it could not ask."""
    words = parse(args)
    tid = turn_id(environ)
    if not tid:
        raise BodyMoveError("only inside a chat turn (no ORION_TURN_CORRELATION_ID here); nothing was sent")
    payload = {"turn_id": tid, **words}
    url = hub_url(environ) + MOVE_PATH
    try:
        answer = (post or _post_json)(url, payload, HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            raise BodyMoveError(f"the Hub refused the request (HTTP {exc.code}); nothing was sent") from exc
        raise BodyMoveError(f"the Hub failed (HTTP {exc.code}): whether the car moved is unknown; "
                            "body car lists only moves the Pi answered, so ask Juniper what the car did") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # The Hub may have sent the request before the connection broke.
        raise BodyMoveError(f"could not hear the Hub ({type(exc).__name__}): whether the car moved is unknown; "
                            "body car lists only moves the Pi answered, so ask Juniper what the car did") from exc
    except ValueError as exc:
        raise BodyMoveError("the Hub answered with something unreadable: whether the car moved is unknown") from exc
    if not isinstance(answer, dict):
        raise BodyMoveError("the Hub answered with something unreadable: whether the car moved is unknown")
    return render(answer, words), answer


def render(answer: dict, words: dict) -> list[str]:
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
        if answer.get("motion_observed") is True:
            lines.append("completed, and the camera saw motion")
        else:
            lines.append("completed = the motor command ran; no camera verdict, so it does not prove the wheels moved")
    if answer.get("action_id"):
        lines.append(f"action {answer['action_id']} (body car lists it once the Pi's record lands)")
    return lines


__all__ = ["BodyMoveError", "USAGE", "hub_url", "move", "parse", "render"]
