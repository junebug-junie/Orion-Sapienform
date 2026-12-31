"""`python -P -m orion.dig body roam start|stop|intent ...`: start, stop or re-aim a free roam of your car body.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md.

    body roam start "<intent>" --why "<why>" [--max-seconds N]
    body roam stop [--why "<why>"]
    body roam intent "<intent>"

Run it in a turn: a chat turn with Juniper, or your own run. It works only while a roam window
Juniper opened from the Hub panel is live. The command sends the turn's id
(`ORION_TURN_CORRELATION_ID`) and the words to the Hub (`POST /api/body/roam`). The Hub checks that
the id is a turn running now, then asks Cortex for `skills.body.roam.v1`. The verb, the window and
the Pi decide; this command only prints their answer. It never retries: a second ask is a new choice.

"accepted" means the Pi took the request, not that the car covered ground.

The intent and the why are yours. This command writes them nowhere but the request.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from orion.dig.body_move import hub_url
from orion.dig.look import turn_id

ROAM_PATH = "/api/body/roam"
# The verb reads the Hub (5 s), may look for the roam id (3 s) and waits 8 s for the Pi. The Hub gives
# Cortex 30 s; a little more here so the Hub's own answer arrives.
HTTP_TIMEOUT_SEC = 40.0
TEXT_MAX_CHARS = 280
MIN_SECONDS, MAX_SECONDS = 10, 3600
# Must equal orion/embodiment/body_roam_verb.REQUEST_ID_PREFIX (test_body_roam_cmd pins it).
REQUEST_ID_PREFIX = "orion-roam-"
# dig word -> the verb's op.
OPS = {"start": "start", "stop": "stop", "intent": "set_intent"}

USAGE = ('usage: body roam start "<intent>" --why "<your reason>" [--max-seconds <10-3600>]\n'
         '       body roam stop [--why "<your reason>"]\n'
         '       body roam intent "<new intent>"\n'
         "  a free roam of your car body; only in a turn, only while a roam window Juniper opened is live.")

Post = Callable[[str, dict, float], Any]


class BodyRoamError(Exception):
    pass


def _flags(args: list[str], allowed: tuple[str, ...]) -> tuple[list[str], dict[str, str]]:
    """Split the words before the first flag from the flag values. A flag's value runs to the next flag."""
    head: list[str] = []
    flags: dict[str, str] = {}
    name: Optional[str] = None
    for word in args:
        if word.startswith("--"):
            if word not in allowed or word in flags:
                raise BodyRoamError(f"{word} is not taken here\n{USAGE}")
            name = word
            flags[name] = ""
        elif name is None:
            head.append(word)
        else:
            flags[name] = f"{flags[name]} {word}".strip()
    return head, flags


def _words(text: str, name: str) -> str:
    text = text.strip()
    if not text:
        raise BodyRoamError(f"say the {name} in words\n{USAGE}")
    if len(text) > TEXT_MAX_CHARS:
        raise BodyRoamError(f"{name} is at most {TEXT_MAX_CHARS} characters")
    return text


def parse(args: list[str]) -> dict[str, Any]:
    """The verb's words from `body roam`'s arguments (after "roam"). Raises BodyRoamError with the usage."""
    if not args or args[0] not in OPS:
        raise BodyRoamError(USAGE)
    word, rest = args[0], args[1:]
    out: dict[str, Any] = {"op": OPS[word]}
    if word == "start":
        head, flags = _flags(rest, ("--why", "--max-seconds"))
        if "--why" not in flags:
            raise BodyRoamError(f"say why with --why\n{USAGE}")
        out["intent"] = _words(" ".join(head), "intent")
        out["why"] = _words(flags["--why"], "why")
        if "--max-seconds" in flags:
            try:
                secs = int(flags["--max-seconds"])
            except ValueError:
                raise BodyRoamError(f"--max-seconds must be whole seconds, {MIN_SECONDS} to {MAX_SECONDS}\n{USAGE}") from None
            if not MIN_SECONDS <= secs <= MAX_SECONDS:
                raise BodyRoamError(f"--max-seconds must be {MIN_SECONDS} to {MAX_SECONDS}\n{USAGE}")
            out["max_seconds"] = secs
    elif word == "stop":
        head, flags = _flags(rest, ("--why",))
        if head:
            raise BodyRoamError(USAGE)
        if "--why" in flags:
            out["why"] = _words(flags["--why"], "why")
    else:
        head, flags = _flags(rest, ())
        out["intent"] = _words(" ".join(head), "intent")
    return out


def _post_json(url: str, payload: dict, timeout: float) -> Any:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def roam(args: list[str], *, post: Optional[Post] = None, environ: Optional[dict] = None) -> tuple[list[str], dict]:
    """Ask once. Returns (lines to print, the full answer). Raises BodyRoamError when it could not ask."""
    words = parse(args)
    tid = turn_id(environ)
    if not tid:
        raise BodyRoamError("only inside a turn (no ORION_TURN_CORRELATION_ID here); nothing was sent")
    url = hub_url(environ) + ROAM_PATH
    try:
        answer = (post or _post_json)(url, {"turn_id": tid, **words}, HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            raise BodyRoamError(f"the Hub refused the request (HTTP {exc.code}); nothing was sent") from exc
        raise BodyRoamError(f"the Hub failed (HTTP {exc.code}); whether the car took the request is unknown") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise BodyRoamError(f"no answer from the Hub ({type(exc).__name__}); whether the car took the request "
                            "is unknown") from exc
    if not isinstance(answer, dict):
        raise BodyRoamError("the Hub's answer was not an object; whether the car took the request is unknown")
    return render(answer, words), answer


def render(answer: dict, words: dict) -> list[str]:
    status = str(answer.get("status") or "unknown")
    code = str(answer.get("why_code") or "")
    lines = [f"body roam {words['op']}: {status}" + (f" ({code})" if code else "")]
    if answer.get("detail"):
        lines.append(str(answer["detail"]))
    if answer.get("guidance"):
        lines.append(str(answer["guidance"]))
    if status == "accepted":
        lines.append("accepted = the Pi took the request; it does not prove the car covered ground")
    request_id = answer.get("request_id")
    ids = []
    if answer.get("roam_id"):
        ids.append(f"roam {answer['roam_id']}")
    if isinstance(request_id, str) and request_id.startswith(REQUEST_ID_PREFIX):
        ids.append(f"request {request_id}")
    if ids:
        lines.append(", ".join(ids))
    return lines


__all__ = ["BodyRoamError", "REQUEST_ID_PREFIX", "ROAM_PATH", "USAGE", "parse", "render", "roam"]
