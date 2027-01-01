"""`paint`: queue a picture from this turn, or copy the newest one into the dig home.

The dig does not call diffusion. Hub queues the run and later sends the picture
in chat and by email. `paint last` only reads. An ask costs a GPU run and two
messages, so an argument list that reads as a command flag is answered with the
usage line instead of queued.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from orion.dig.body_move import hub_url
from orion.dig.look import turn_id
from orion.schemas.reverie_visual_run import PAINT_PROMPT_MAX_CHARS

#: This file is the only client of the ask. Hub's `accept_paint` queues any prompt that is not empty, so a new
#: client must refuse stray options itself, or the check has to move to Hub.
ASK_PATH = "/api/paint"
LAST_PATH = "/api/paint/last"
FILE_PATH = "/api/paint/file"
HTTP_TIMEOUT_SEC = 20.0
DENVER = ZoneInfo("America/Denver")
#: The two forms this command takes. Printed when the args are a request for help, or a stray flag.
USAGE = ('usage: python -P -m orion.dig paint "<words of the picture>"   or   paint last\n'
         "Quote the whole picture as one argument. Options such as --dig go before `paint`.")
#: One option on its own: `--name`, `--name=value`, or `-x`. An argument with a space in it is words.
_OPTION_RE = re.compile(r"--[A-Za-z][\w-]*(=\S*)?|-[A-Za-z]")

Post = Callable[[str, dict, float], Any]
Get = Callable[[str, float], Any]


class PaintError(Exception):
    pass


def _post_json(url: str, payload: dict, timeout: float) -> Any:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal Hub
        return json.loads(resp.read() or b"{}")


def _get(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        raw = resp.read()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "json" in ctype or raw[:1] in (b"{", b"["):
            return json.loads(raw or b"{}")
        return raw


def _not_queued(reason: str) -> str:
    return f"not queued: {reason}"


def _too_long(length: Any, limit: Any) -> str:
    """The painter reads about this much. Orion shortens it; nothing cuts it for them."""
    return _not_queued(f"the words are {length} characters and the painter reads {limit}. "
                       "Nothing was cut or spent: ask again with fewer words")


def _stray_flag(args: list[str]) -> str:
    """The first argument that is an option by itself (`--help`, `-h`, `--dig=x`), wherever it stands.

    Live 2026-12-24: `paint --help` asked for a picture prompted `--help`, and it went out in chat
    and by email. Every argument is checked because an option typed after the words lands in the
    prompt too: `paint "a cat" --dig 2026-12-25` arrives as `a cat`, `--dig`, `2026-12-25`
    (`argparse.REMAINDER`). `-5`, `-`, `--`, `---`, `-ish` and `-élan` are words, not options.
    A sentence quoted as one argument is never refused, whatever it starts with. That is the way to
    paint such words; `--` is not, because the dig's parser drops a leading one.
    """
    return next((word for word in args if _OPTION_RE.fullmatch(word)), "")


def render_ask(body: dict[str, Any]) -> str:
    status = body.get("status")
    turn = body.get("turn_correlation_id") or ""
    run_id = body.get("run_id") or ""
    prompt = body.get("prompt") or ""
    if status == "queued":
        return "\n".join([
            "queued",
            f"correlation id: {turn}",
            f"run: {run_id}",
            f"prompt: {prompt}",
            "The picture is not ready. It will come back in this chat and by email.",
        ])
    if status == "already_queued":
        return "\n".join([
            "already queued this turn",
            f"correlation id: {turn}",
            f"run: {run_id}",
        ])
    reason = body.get("reason") or "not_accepted"
    if reason == "no_turn":
        return _not_queued("this only works inside a turn")
    if reason == "empty_prompt":
        return _not_queued("paint needs the words of the picture")
    if reason == "prompt_too_long":
        return _too_long(body.get("length"), body.get("max_chars"))
    if reason == "day_cap":
        count = body.get("count")
        count_line = f"\ncount: {count}" if count is not None else ""
        return _not_queued("6 pictures already asked for today") + count_line
    detail = body.get("detail")
    extra = f" ({detail})" if detail else ""
    return _not_queued(f"{reason}{extra}")


def render_last(body: dict[str, Any], *, saved: str | None = None) -> str:
    status = body.get("status")
    if status in (None, "none"):
        return "no picture yet"
    if status == "refused":
        return _not_queued(body.get("reason") or "not_accepted")
    lines = [
        f"correlation id: {body.get('turn_correlation_id') or ''}",
        f"run: {body.get('run_id') or ''}",
        f"prompt: {body.get('prompt') or ''}",
    ]
    if status == "waiting":
        lines.append("still waiting")
        lines.append("The picture is not ready.")
        return "\n".join(lines)
    if status == "failed":
        lines.append(f"failed: {body.get('failure_reason') or 'no picture'}")
        return "\n".join(lines)
    if saved:
        lines.append(f"saved: {saved}")
        lines.append("To see it, open that path with your Read tool.")
    else:
        lines.append("file: the file was missing")
    caption = (body.get("caption") or "").strip()
    if caption:
        lines.append(f"seen: {caption}")
    return "\n".join(lines)


def _save(home: Path, sha: str, data: bytes) -> Path:
    day = datetime.now(DENVER).date().isoformat()
    dest_dir = home / "paint" / day
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = "png" if data.startswith(b"\x89PNG") else "img"
    dest = dest_dir / f"{sha}.{ext}"
    dest.write_bytes(data)
    return dest


def cmd_paint(
    args: list[str],
    *,
    post: Post | None = None,
    get: Get | None = None,
    environ: dict[str, str] | None = None,
    home: Path | None = None,
) -> str:
    """Print the receipt. Raises PaintError only when `paint last` cannot hear the Hub."""
    env = os.environ if environ is None else environ
    base = hub_url(env)
    getter = get or _get
    if args == ["last"]:
        return _last(base, getter, home or Path(env.get("ORION_DIG_HOME") or "/mnt/orion-fcc"))
    flag = _stray_flag(args)
    if flag:
        return "\n".join([
            _not_queued(f"{flag} reads as a command flag, not the words of a picture"),
            USAGE,
        ])
    if args[:1] == ["help"]:
        return USAGE
    tid = turn_id(env)
    if not tid:
        return _not_queued("this only works inside a turn")
    prompt = " ".join(" ".join(args).split())
    if not prompt:
        return _not_queued("paint needs the words of the picture")
    if len(prompt) > PAINT_PROMPT_MAX_CHARS:
        return _too_long(len(prompt), PAINT_PROMPT_MAX_CHARS)
    url = base + ASK_PATH
    try:
        body = (post or _post_json)(url, {"turn_id": tid, "prompt": prompt}, HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        return _not_queued(f"the Hub refused the request (HTTP {exc.code})")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return _not_queued(f"could not reach the Hub ({type(exc).__name__})")
    except (ValueError, TypeError):
        return _not_queued("the Hub answered with something unreadable")
    if not isinstance(body, dict):
        return _not_queued("the Hub answered with something unreadable")
    return render_ask(body)


def _last(base: str, get: Get, home: Path) -> str:
    try:
        body = get(base + LAST_PATH, HTTP_TIMEOUT_SEC)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise PaintError(f"paint last: could not reach the Hub ({type(exc).__name__})") from exc
    except (ValueError, TypeError) as exc:
        raise PaintError("paint last: the Hub answered with something unreadable") from exc
    if not isinstance(body, dict):
        raise PaintError("paint last: the Hub answered with something unreadable")
    if body.get("status") != "ready":
        return render_last(body)
    run_id = body.get("run_id") or ""
    sha = body.get("file_sha256") or ""
    try:
        data = get(f"{base}{FILE_PATH}/{run_id}", HTTP_TIMEOUT_SEC)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return render_last(body, saved=None)
        raise PaintError(f"paint last: the Hub refused the file (HTTP {exc.code})") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PaintError(f"paint last: could not reach the Hub ({type(exc).__name__})") from exc
    if not isinstance(data, (bytes, bytearray)) or not data:
        return render_last(body, saved=None)
    dest = _save(home, sha or "picture", bytes(data))
    kb = max(1, len(data) // 1024)
    saved = f"{dest} ({kb} KB, sha256 {(sha or '')[:12]})"
    return render_last(body, saved=saved)
