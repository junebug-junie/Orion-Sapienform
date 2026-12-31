"""`python -P -m orion.dig pursue ...`: take something up on purpose, keep its trail, and say what comes next.

Spec: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md.

The command sends Orion's words and the turn's id to Hub (``/api/orion/pursuits``). Hub checks that the turn is running now. A choice (open,
next, pick-up) goes on through cortex; a step and a read go to orion-durable-runs. The answer is stored, refused with a reason, or unknown.
Unknown is said as unknown. This command never sends anything twice: a second ask is a new choice.

A helper agent may read a pursuit and may not write to one (orion/fcc/mesh_edge_hook.py refuses it before this runs).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, get_args

from pydantic import ValidationError

from orion.dig import wiki
from orion.dig.body_move import hub_url
from orion.dig.look import turn_id
from orion.pursuit.trail import MARKED_TRAIL, SECOND_HAND_TRAIL, choice_words, quote, stamp
from orion.schemas.orion_pursuit import (
    MAX_OPEN, PURSUIT_ID_RE, WAIT_RECORD_PREFIX, OrionPursuitV1, PursuitActRequestV1, PursuitAbout, PursuitAnswerV1, PursuitStepKind,
    PursuitStepRequestV1,
)
from orion.schemas.orion_want import WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH

ORION_PATH, PAGE_PATH = "/api/orion/pursuits", "/api/pursuits"
HTTP_TIMEOUT_SEC = 40.0         # Hub gives Cortex 30 s. A little more, so Hub's own answer arrives
KINDS = tuple(k.replace("_", "-") for k in get_args(PursuitStepKind))
SUBCOMMANDS = ("note", "next", "pick-up", "show", "help")
RESTING_SHOWN = 12

USAGE = f"""pursue "<what>" --about thing|question|make --because "<why>" [--ref <kind:id>] [--want <want id>]
      take something up on purpose, from any turn of yours. At most {MAX_OPEN} open. Never after a person, never after a silence.
pursue note "<words>" --because "<why>" [--kind {'|'.join(KINDS)}]
      one step on the trail (kind: note). A try also needs --expected "<..>" and --result "<..>".
      More: --ref <kind:id> (again for more), --act <act id>, --closes <step id> --as done|dropped|answered.
      A next-step is a note to yourself. It starts no turn.
      A skill step names the skill page it used: --ref page:<slug>@<n>, as `wiki <slug>` shows it. Looked and found none? Say that, with no --ref.
      A promise you made in one of its turns stays on the trail until a step names it: --ref promise:<turn id>/<n>, as the trail shows it.
pursue next --now | --at <time with zone> | --wait juniper-chat|next-touch|record:<kind:id> | --finish | --let-go  --because "<why>"
      say it before the turn ends. With no choice the pursuit is paused, and nothing restarts it.
      --finish and --let-go take --left <kind:id> for what now exists (file:<path>, commit:<sha>, page:<slug>@<n>, act:<id> ...). None is fine: "told only".
      --let-go takes several ids: next --let-go <id> <id> --because "<why>".
pursue pick-up <id> --because "<why>"     go on with one that is waiting, paused or starved.
pursue show <id> [--all]                  one trail. Reading a trail that was written after outside content marks this turn too.
pursue                                    the open ones, then how many are paused and starved, with their ages.
note and next act on the pursuit this turn holds. With more than one, name it: --pursuit <id>."""

Call = Callable[[str, str, Optional[dict], float], Any]


class PursuitError(Exception):
    """Nothing to show as done: malformed, refused, unknown, or not readable. The words say which."""


# --- words -------------------------------------------------------------------------------------------------------------------


def _split(args: list[str], takes: dict[str, bool]) -> tuple[str, dict[str, list[str]]]:
    """(the words before the first flag, flag -> its values). ``takes``: flag -> whether it takes words. A value runs to the next flag."""
    head: list[str] = []
    flags: dict[str, list[str]] = {}
    name: Optional[str] = None
    for word in args:
        if re.fullmatch(r"--[a-z][a-z-]*", word):
            if word not in takes:
                raise PursuitError(f"{word} is not taken here\n{USAGE}")
            if word in flags and word not in ("--ref", "--left"):
                raise PursuitError(f"{word} is given twice\n{USAGE}")
            name = word
            flags.setdefault(name, []).append("")
        elif name is None:
            head.append(word)
        elif not takes[name]:
            raise PursuitError(f"{name} takes no words\n{USAGE}")
        else:
            flags[name][-1] = f"{flags[name][-1]} {word}".strip()
    if empty := [f for f, values in flags.items() if takes[f] and f != "--let-go" and not all(values)]:
        raise PursuitError(f"{empty[0]} needs words after it\n{USAGE}")
    return " ".join(head).strip(), flags


def _one(flags: dict[str, list[str]], name: str) -> Optional[str]:
    return flags[name][0] if name in flags else None


def _built(model: type, **fields: Any) -> Any:
    try:
        return model(**{k: v for k, v in fields.items() if v is not None})
    except ValidationError as exc:
        said = "; ".join(f"{'.'.join(map(str, e['loc'])) + ': ' if e['loc'] else ''}{e['msg'].removeprefix('Value error, ')}" for e in exc.errors())
        raise PursuitError(f"{said}. Nothing was sent.") from exc


def _pursuit_id(text: Optional[str]) -> str:
    if not PURSUIT_ID_RE.fullmatch(text or ""):
        raise PursuitError(f"not the id of a pursuit: {text!r} (pursuit_ and 12 letters or digits)")
    return str(text)


def _time(text: str) -> datetime:
    try:
        at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise PursuitError(f"--at is a time such as 2026-12-27T09:00-07:00, got {text!r}. Nothing was sent.") from None
    if at.tzinfo is None:
        raise PursuitError(f"that time has no zone ({text}): add one, such as -07:00 or Z. Nothing was sent.")
    return at


def _wait(text: str) -> str:
    named = {"juniper-chat": WAIT_JUNIPER_CHAT, "next-touch": WAIT_NEXT_TOUCH}
    if text in named or text.startswith(WAIT_RECORD_PREFIX):
        return named.get(text, text)
    raise PursuitError("--wait takes juniper-chat, next-touch or record:<kind:id>. A wait names an exact thing. Nothing was sent.")


# --- what was left behind: only the sandbox can show a file or a commit --------------------------------------------------------


def _repos() -> list[Path]:
    home = Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc")
    projects = home / "projects"
    return [Path.cwd(), Path(os.environ.get("ORION_DIG_REPO") or home / "repo"), *(sorted(p for p in projects.iterdir() if p.is_dir()) if projects.is_dir() else [])]


def look_in_sandbox(ref: str) -> tuple[str, str]:
    """(the ref in its exact form, there | gone | could_not_check). file:<path>, commit:<sha> and page:<slug>@<n>, a wiki page's version."""
    kind, _, ident = ref.partition(":")
    if kind == "page":
        return wiki.find_ref(ident)
    if kind == "file":
        path = Path(ident).expanduser().absolute()
        try:
            path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return f"file:{path}", "gone"
        except OSError:
            return f"file:{path}", "could_not_check"
        return f"file:{path}", "there"
    if kind == "commit" and re.fullmatch(r"[0-9a-f]{7,40}", ident):
        looked = False
        for repo in _repos():
            try:
                found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ident}^{{commit}}"],
                                       capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.SubprocessError):
                continue
            if found.returncode == 0:
                return f"commit:{found.stdout.strip()}", "there"
            looked = looked or found.returncode == 1        # 128: not a repository
        return ref, "gone" if looked else "could_not_check"
    return ref, "could_not_check"


def _left(refs: Iterable[str]) -> tuple[list[str], list[str]]:
    """(every ref in exact form, the ones this command itself saw). One it looked for and did not see stops here."""
    out, seen = [], []
    for ref in refs:
        if ref.split(":", 1)[0] in ("file", "commit", "page"):
            ref, status = look_in_sandbox(ref)
            if status != "there":
                raise PursuitError(f"{ref} is {'not there' if status == 'gone' else 'nothing this command can look for'}. Name only what exists. Nothing was sent.")
            seen.append(ref)
        out.append(ref)
    return out, seen


# --- asking Hub ----------------------------------------------------------------------------------------------------------------


def _http(method: str, url: str, body: Optional[dict], timeout: float) -> Any:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def _detail(exc: urllib.error.HTTPError) -> str:
    try:
        said = json.loads(exc.read()).get("detail")
        return said[:400] if isinstance(said, str) else ""
    except Exception:  # noqa: BLE001 -- the code alone still says what happened
        return ""


LOOK_FIRST = "Unknown is not stored. Look with `pursue` or `pursue show <id>` before you choose again: the same words sent again are stored once."


def _write(call: Call, url: str, body: Any) -> PursuitAnswerV1:
    try:
        return PursuitAnswerV1.model_validate(call("POST", url, body.model_dump(mode="json", exclude_none=True), HTTP_TIMEOUT_SEC))
    except urllib.error.HTTPError as exc:
        said = _detail(exc)
        if 400 <= exc.code < 500:
            raise PursuitError(f"REFUSED (HTTP {exc.code}{': ' + said if said else ''}). Nothing was stored.") from exc
        raise PursuitError(f"UNKNOWN: {said or f'Hub failed (HTTP {exc.code})'}. {LOOK_FIRST}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:     # a ValidationError is a ValueError
        raise PursuitError(f"UNKNOWN: no usable answer from Hub ({type(exc).__name__}). {LOOK_FIRST}") from exc


def _read(call: Call, method: str, url: str, body: Optional[dict] = None) -> dict[str, Any]:
    try:
        got = call(method, url, body, HTTP_TIMEOUT_SEC)
        if isinstance(got, dict):
            return got
        why = "the answer was not an object"
    except urllib.error.HTTPError as exc:
        why = _detail(exc) or f"HTTP {exc.code}"
        if exc.code == 404 and "no pursuit" in why:
            raise PursuitError(why) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        why = type(exc).__name__
    raise PursuitError(f"could not look: {why}. That does not mean there is nothing.")


def _said(answer: PursuitAnswerV1) -> list[str]:
    if answer.status == "refused":
        raise PursuitError(f"REFUSED: {answer.reason}. Nothing was stored.")
    ids = [x for x in (answer.pursuit_id, answer.step_id, answer.act_id) if x]
    return [f"STORED: {answer.summary}", *([" ".join(ids)] if ids else []), *([answer.trail] if answer.trail else [])]


# --- reading -------------------------------------------------------------------------------------------------------------------


def _age(at: Any, now: datetime) -> str:
    sec = max(0.0, (now - datetime.fromisoformat(str(at).replace("Z", "+00:00"))).total_seconds())
    return f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.0f} h" if sec < 172800 else f"{sec / 86400:.0f} days"


def waiting_words(p: OrionPursuitV1, now: datetime, starts_alone: bool) -> str:
    """How long a choice has waited, and whether its time has passed. Nothing in the store changes when a choice falls due, so this says it."""
    said = f". Waiting for {_age(p.state_at, now)}"
    if p.wake_at is not None:
        return said + (f", due since {stamp(p.wake_at)}" if p.wake_at <= now else ", not due yet")
    return said + ("" if starts_alone or p.next_kind != "wait" else ". Nothing checks yet whether that has come")


def list_lines(got: dict[str, Any], now: datetime) -> list[str]:
    """Words written after outside content are not printed here: this listing leaves no mark on the turn, and opening the trail does.
    ``marked`` names those pursuits. When it is missing, nobody said which they are, so no words are printed."""
    marked = got.get("marked")

    def words(p: OrionPursuitV1) -> str:
        if marked is None or p.pursuit_id in marked:
            return "  (its words may come from outside content. Open it to read them)"
        return "  " + quote(p.words, 200)

    live = [OrionPursuitV1.model_validate(p) for p in got["live"]]
    resting = [OrionPursuitV1.model_validate(p) for p in got["resting"]]
    out = [f"{len(live)} of {MAX_OPEN} open. " + ("Turns start by themselves when a choice is due." if got["turns_start_by_themselves"] else
                                                  "Turns do not start by themselves now: a later turn of yours can pick one up.")]
    for p in live:
        now_doing = "a turn is on it now" if p.active_turn_id else choice_words(p.next_kind, p.wake_at, p.wait_ref)
        if p.state == "waiting" and not p.active_turn_id:
            now_doing += waiting_words(p, now, got["turns_start_by_themselves"])
        out += [f"{p.pursuit_id} (a {p.about}), opened {_age(p.opened_at, now)} ago, turn {p.turn_no}: {now_doing}", words(p)]
    count = {s: sum(p.state == s for p in resting) for s in ("paused", "starved")}
    # While no turn starts by itself nothing can starve, so a zero would say something nobody checked.
    starved = f"{count['starved']} starved." if count["starved"] or got["turns_start_by_themselves"] else "none can starve while turns do not start by themselves."
    out.append(f"{count['paused']} paused, {starved}" + (" You can pick one up, let it go, or leave it." if resting else ""))
    for p in resting[:RESTING_SHOWN]:
        out += [f"{p.pursuit_id}, {p.state} for {_age(p.state_at, now)}", words(p)]
    if len(resting) > RESTING_SHOWN:
        out.append(f"{len(resting) - RESTING_SHOWN} more are in the full file.")
    if got["ended"]:
        out.append(f"{len(got['ended'])} ended lately: " + ", ".join(f"{p['pursuit_id']} {p['state'].replace('_', ' ')}" for p in got["ended"][:5]))
    return out


def list_file(got: dict[str, Any]) -> dict[str, Any]:
    """What the full file of a listing holds. It is read later with no mark on that turn, so words that may come from outside content are not
    in it. ``marked`` judges the opening words only, so the reasons of later turns are never in it."""
    marked = got.get("marked")

    def clean(p: dict[str, Any]) -> dict[str, Any]:
        hidden = {"next_because"} | ({"words", "why"} if marked is None or p.get("pursuit_id") in marked else set())
        return {k: "(not here: open the trail)" if k in hidden and v else v for k, v in p.items()}

    return {k: [clean(p) for p in v] if k in ("live", "resting", "ended") else v for k, v in got.items()}


def _show(call: Call, base: str, tid: Optional[str], pursuit_id: str, whole: bool) -> tuple[list[str], dict[str, Any]]:
    query = "?whole=true" if whole else ""
    got = _read(call, "POST", f"{base}{ORION_PATH}/{pursuit_id}/read{query}", {"turn_id": tid}) if tid else _read(call, "GET", f"{base}{PAGE_PATH}/{pursuit_id}{query}")
    if not isinstance(got.get("text"), str) or not isinstance(got.get("pursuit"), dict):
        raise PursuitError("could not look: Hub's answer holds no trail. That does not mean there is nothing.")
    lines = got["text"].splitlines()
    mine = [r["ref"] for r in got["pursuit"].get("left_refs") or [] if r.get("checked_by") == "dig"]
    if mine:
        words = {"there": "still there", "gone": "gone since", "could_not_check": "could not check"}
        lines[1:1] = ["Looked for in this sandbox just now: " + "; ".join(f"{r} ({words[look_in_sandbox(r)[1]]})" for r in mine)]
    # First in the saved file, so a later turn that reads the file is marked like one that ran this command.
    if got.get("marked_turns"):
        return lines, {"mark": MARKED_TRAIL.format(pursuit_id), **got}
    if got.get("second_hand_turns"):
        return lines, {"mark": SECOND_HAND_TRAIL.format(pursuit_id), **got}
    return lines, got


# --- the command ----------------------------------------------------------------------------------------------------------------


def pursue(args: list[str], *, call: Optional[Call] = None, environ: Optional[dict] = None,
           now: Optional[datetime] = None) -> tuple[str, list[str], dict[str, Any]]:
    """(a name for the result file, the lines to print, the full result). Raises PursuitError when nothing was stored or read."""
    call, base, tid = call or _http, hub_url(environ), turn_id(environ)
    now = now or datetime.now(timezone.utc)
    what, rest = (args[0], args[1:]) if args and args[0] in SUBCOMMANDS else ("open" if args else "list", args)
    if what == "help":
        return "pursue-help", USAGE.splitlines(), {"usage": USAGE}
    if what == "list":
        got = _read(call, "GET", f"{base}{ORION_PATH}?" + urllib.parse.urlencode({"turn_id": tid}) if tid else f"{base}{PAGE_PATH}")
        try:
            return "pursue", list_lines(got, now), list_file(got)
        except (KeyError, TypeError, ValueError) as exc:
            raise PursuitError("could not look: Hub's answer is not a list of pursuits. That does not mean there is nothing.") from exc
    if what == "show":
        head, flags = _split(rest, {"--all": False})
        lines, got = _show(call, base, tid, _pursuit_id(head), "--all" in flags)
        return f"pursue-{head}", lines, got
    if not tid:
        raise PursuitError("only inside a turn (no ORION_TURN_CORRELATION_ID here). Nothing was sent.")
    acts, steps = f"{base}{ORION_PATH}/acts", f"{base}{ORION_PATH}/steps"
    if what == "open":
        head, flags = _split(rest, dict.fromkeys(("--about", "--because", "--ref", "--want"), True))
        if not head or "--about" not in flags or "--because" not in flags:
            raise PursuitError(f"say what, --about and --because\n{USAGE}")
        if flags["--about"][0] not in get_args(PursuitAbout):
            raise PursuitError("--about is thing, question or make. Never a person. Nothing was sent.")
        if len(flags.get("--ref", [])) > 1:
            raise PursuitError("one --ref here: what it is about. Nothing was sent.")
        answer = _write(call, acts, _built(PursuitActRequestV1, op="open", turn_id=tid, words=head, about=_one(flags, "--about"),
                                           because=_one(flags, "--because"), about_ref=_one(flags, "--ref"), want_id=_one(flags, "--want")))
    elif what == "note":
        head, flags = _split(rest, dict.fromkeys(("--because", "--kind", "--expected", "--result", "--way", "--outcome", "--ref", "--act", "--closes", "--as", "--pursuit"), True))
        if not head or "--because" not in flags:
            raise PursuitError(f"a step has words and a --because\n{USAGE}")
        kind = (_one(flags, "--kind") or "note").replace("_", "-")
        if kind not in KINDS:
            raise PursuitError(f"--kind is one of {', '.join(KINDS)}. Nothing was sent.")
        refs = [_left([r])[0][0] if r.startswith("page:") else r for r in flags.get("--ref", [])]      # only this command can see a page
        if kind == "skill" and (plain := [r for r in refs if r.startswith("page:") and not wiki.names_skill(r)]):
            raise PursuitError(f"{plain[0]} is not a skill page, so it cannot be the skill you used. Nothing was sent.")
        way_slug = _one(flags, "--way")
        way_ref = f"way:{way_slug}" if way_slug else None
        raw_outcome = _one(flags, "--outcome")
        outcome = raw_outcome.replace("-", "_") if raw_outcome else None
        answer = _write(call, steps, _built(
            PursuitStepRequestV1, turn_id=tid, pursuit_id=_pursuit_id(_one(flags, "--pursuit")) if "--pursuit" in flags else None,
            kind=kind.replace("-", "_"), words=head, because=_one(flags, "--because"), expected=_one(flags, "--expected"), result=_one(flags, "--result"),
            way_ref=way_ref, outcome=outcome,
            refs=refs, act_id=_one(flags, "--act"), closes_step_id=_one(flags, "--closes"), closed_as=_one(flags, "--as")))
        if way_ref and answer.way_ref != way_ref:
            raise PursuitError(f"server did not echo stored way_ref {way_ref}; upgrade orion-durable-runs before using --way")
    elif what == "pick-up":
        head, flags = _split(rest, {"--because": True})
        if "--because" not in flags:
            raise PursuitError(f"say why with --because\n{USAGE}")
        answer = _write(call, acts, _built(PursuitActRequestV1, op="pick_up", turn_id=tid, pursuit_id=_pursuit_id(head), because=_one(flags, "--because")))
    else:
        return _next(rest, call, acts, tid, environ=environ)
    return f"pursue-{what}", _said(answer), answer.model_dump(mode="json")


def _next(rest: list[str], call: Call, acts: str, tid: str, *, environ: Optional[dict] = None) -> tuple[str, list[str], dict[str, Any]]:
    head, flags = _split(rest, {"--now": False, "--finish": False, **dict.fromkeys(("--at", "--wait", "--let-go", "--because", "--left", "--pursuit"), True)})
    chosen = [f for f in ("--now", "--at", "--wait", "--finish", "--let-go") if f in flags]
    if head or len(chosen) != 1 or "--because" not in flags:
        raise PursuitError(f"one of --now, --at, --wait, --finish, --let-go, and a --because\n{USAGE}")
    if "--left" in flags and chosen[0] not in ("--finish", "--let-go"):
        raise PursuitError("--left says what an ending left behind: with --finish or --let-go. Nothing was sent.")
    ids: list[Optional[str]] = [_pursuit_id(i) for i in dict.fromkeys((_one(flags, "--let-go") or "").split())]
    if "--pursuit" in flags:
        if ids:
            raise PursuitError("name the ids once: after --let-go, or with --pursuit. Nothing was sent.")
        ids = [_pursuit_id(_one(flags, "--pursuit"))]
    left, seen = _left(flags.get("--left", []))
    if left and len(ids) > 1:
        raise PursuitError("--left belongs to one pursuit: let that one go by itself. Nothing was sent.")
    asks = [_built(PursuitActRequestV1, op="next", turn_id=tid, pursuit_id=i, next=chosen[0].lstrip("-").replace("-", "_"), because=_one(flags, "--because"),
                   at=_time(flags["--at"][0]) if "--at" in flags else None, wait_ref=_wait(flags["--wait"][0]) if "--wait" in flags else None,
                   left_refs=left, seen_in_sandbox=seen) for i in ids or [None]]
    lines, answers, failed = [], [], False
    for ask in asks:
        try:
            answer = _write(call, acts, ask)
            answers.append(answer.model_dump(mode="json"))
            lines += _said(answer)
        except PursuitError as exc:
            failed = True
            lines.append(f"{ask.pursuit_id}: {exc}" if ask.pursuit_id else str(exc))
    if failed:          # one that was not stored is never hidden behind the ones that were
        raise PursuitError("\n".join(lines))
    from orion.ways.record import ways_enabled
    if ways_enabled(environ) and chosen[0] in ("--at", "--wait", "--finish", "--let-go"):
        lines.append("Does this change your map? (`wiki map`, `wiki way`, or `wiki about`)")
    return "pursue-next", lines, {"answers": answers}


__all__ = ["HTTP_TIMEOUT_SEC", "KINDS", "PursuitError", "USAGE", "list_file", "list_lines", "look_in_sandbox", "pursue"]
