"""universe: what a session runs to talk to the Claude universe control plane.

    scripts/universe <command>     (runs python3 -m orion.dev_universe.control.cli; see the README)

    handoff new                           write a prefilled handoff page and print its path
    handoff submit <path>                 check the page, log it, start the successor
    handoff stop                          kill this session's stuck successor and turn the note back on
    tangent resolve <id> --built <PR> | --filed <issue> | --killed "<reason>"
    blocked "<reason>"                    tell Prime this session is blocked
    scope "<new scope>"                   tell Prime this session changed scope
    log message --to <session> "<text>"   record a message you sent with SendMessage
    find "<PR number or words>"            which live session owns that work now (no model call)
    tell "<PR number or words>" "<text>"  type a line to that one session; "prime" is the Prime seat
    digest [--since N] [--mark-read]      print Prime's digest (Prime's own read moves its cursor)
    prime start                           start the one Prime seat
    touched [--days 5] [--orphans]        open terminals by when Juniper last typed in them (no control plane)
    close-old [--days 5] [--yes <code> [--only <name>...]]   old terminals that are safe to close; closes them only with --yes (no control plane)
    on-screen [save|restore] [--all]      the terminals that had a window, by when she last typed (no control plane)

Who is acting: the Prime seat (ORION_DEV_UNIVERSE_SEAT=prime) acts as prime with prime.token.
Otherwise a Claude session acts as session:<id> (CLAUDE_CODE_SESSION_ID, or --session), and
Juniper in a plain shell passes --actor juniper. Every write gets a fresh command_id, except
handoff submit: its id comes from the page path and text, so a retry repeats, never doubles.

When the control plane is not running (no token file, connection refused, or 503), every
command that needs it prints one plain line and exits 2:
"control plane not running: install with orion/dev_universe/systemd/install.sh", plus where
the handoff page is saved for handoff submit. No traceback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from orion.dev_universe import close_old as close_mod
from orion.dev_universe import live as live_mod
from orion.dev_universe import on_screen as on_screen_mod
from orion.dev_universe import touched as touched_mod
from orion.dev_universe.control import find as find_mod
from orion.dev_universe.control import flags as flags_mod
from orion.dev_universe.control import handoff as handoff_mod
from orion.dev_universe.control import tangents as tangents_mod
from orion.dev_universe.control.log import EventLog, iso, state_dir

DEFAULT_URL = "http://127.0.0.1:8791"


class CliError(Exception):
    def __init__(self, message: str, body: dict | None = None):
        super().__init__(message)
        self.body = body if isinstance(body, dict) else {}


class ControlDown(Exception):
    """The control plane is not running: no token, nothing listening, or 503."""


INSTALL_HINT = "control plane not running: install with orion/dev_universe/systemd/install.sh"


def who(args: argparse.Namespace, env: dict[str, str] | None = None) -> tuple[str, str | None, str]:
    """(actor, session id or None, token file name)."""
    env = os.environ if env is None else env
    sid = args.session or env.get("CLAUDE_CODE_SESSION_ID") or env.get("CLAUDE_SESSION_ID") or None
    if env.get("ORION_DEV_UNIVERSE_SEAT") == "prime":
        return "prime", sid, "prime.token"
    if args.actor == "juniper":
        return "juniper", sid, "control.token"
    if not sid:
        raise CliError("no session id: run this inside Claude Code, or pass --session <id> or --actor juniper")
    return f"session:{sid}", sid, "control.token"


class Client:
    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 60) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"X-DU-Token": self.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except TimeoutError:
            raise CliError(f"{method} {path}: no answer from the control plane within 60 s. It may still be "
                           "working; run the same command again (a handoff retry is safe).") from None
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                raise ControlDown(f"{method} {path}: 503") from None
            payload: dict | None = None
            try:
                parsed = json.loads(exc.read() or b"{}")
                if isinstance(parsed, dict):
                    payload = parsed
            except (ValueError, OSError):
                payload = None
            why = payload.get("error") if payload else None
            raise CliError(f"{method} {path} refused ({exc.code}): {why or exc.reason}", body=payload) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise CliError(f"{method} {path}: no answer from the control plane within 60 s. "
                               "Run the same command again (a handoff retry is safe).") from None
            raise ControlDown(f"{self.url}: {exc.reason}") from None
        except OSError as exc:  # connection reset or refused mid-request
            raise ControlDown(f"{self.url}: {exc}") from None


def _token(state: Path, name: str) -> str:
    try:
        return (state / name).read_text().strip()
    except OSError:
        raise ControlDown(f"no token at {state / name}") from None


def _post(client: Client, path: str, actor: str, cls: str, *, command_id: str | None = None, **body: Any) -> dict:
    return client.call("POST", path, {**body, "command_id": command_id or uuid.uuid4().hex, "actor": actor,
                                      "authority_class": cls})


def handoff_command_id(path: Path) -> str:
    """One command_id per page path and content, so a retry after a timeout cannot start a
    second successor: the control plane answers a repeated id with the first result."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise CliError(f"cannot read the page: {exc}") from None
    return "hof-" + hashlib.sha256(str(path).encode() + b"\0" + content).hexdigest()[:40]


def handoff_new(state: Path, session_id: str, cwd: str) -> Path:
    from orion.dev_universe.snapshot import worktree_of

    events = EventLog(state).all()
    lineage = handoff_mod.lineage_of(events, session_id)
    open_t = tangents_mod.open_tangents(tangents_mod.reduce(events), lineage)
    wt = worktree_of(cwd)
    prs: list[int] = []
    try:
        snap = json.loads((state / "snapshot.json").read_text())
        for s in snap.get("sessions") or []:
            if s.get("id") == session_id:
                prs = [p for p in s.get("prs") or [] if isinstance(p, int)]
    except (OSError, ValueError, AttributeError):
        pass
    text = handoff_mod.render_template(lineage=lineage, from_session=session_id, written_at=iso(),
                                       worktree=wt[2] if wt else cwd, prs=prs, open_tangents=open_t)
    path = handoff_mod.next_page_path(state, lineage)
    for folder in (state, state / "handoff", path.parent):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(folder, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return path


# The map server rebuilds when a session starts or ends, which can be an hour apart. Older than this, a new
# map is asked for. A rebuild took 35 s in the middle and 77 s at most (288 of them, 2026-12-24).
MAP_FRESH_SECONDS, MAP_WAIT_SECONDS = 120.0, 90.0
# Claude Code folds a longer text into "[Pasted text #1]", and then nobody can see that all of it arrived.
MAX_TELL_CHARS = 700


def refresh_map(state: Path, *, sleep=time.sleep) -> bool:
    """Have the map server rebuild an old map, through the poke file it watches, and wait for the new one.
    False when the map stayed old: a newer owner may be missing from it."""
    path = state / "snapshot.json"
    try:
        before = path.stat().st_mtime
        if time.time() - before < MAP_FRESH_SECONDS:
            return True
        (state / "poke").touch()
        for _ in range(int(MAP_WAIT_SECONDS)):
            sleep(1)
            if path.stat().st_mtime != before:
                return True
    except OSError:
        pass
    return False


def find_session(client: Client, state: Path, query: str, own: str | None = None) -> dict[str, Any]:
    # An exact address means that session, whatever the map says, so it does not wait for a new map.
    known = client.call("GET", "/sessions").get("sessions") or []
    fresh = any(query.strip() in (s["session_id"], s.get("tmux")) for s in known) or refresh_map(state)
    titles: dict[int, str] = {}
    try:
        for b in json.loads((state / "snapshot.json").read_text()).get("bodies") or []:
            if b.get("kind") == "pr" and isinstance(b.get("number"), int):
                titles[b["number"]] = b.get("title") or ""
    except (OSError, ValueError, AttributeError):
        pass  # PR titles only help a search by words
    view = client.call("GET", "/sessions")
    if view.get("live_status") != "ok":
        raise CliError("the list of running sessions is unavailable right now, so nobody can be found safely")
    sessions = view.get("sessions") or []
    seat = client.call("GET", "/prime")  # Prime is told by name only; its pane counts, because /clear renames it
    skip = {s["session_id"] for s in sessions if seat.get("running") and s.get("tmux") == seat.get("tmux")}
    got = find_mod.find(sessions, query, titles, frozenset(skip | {seat.get("session_id") or ""}), own)
    if not got["exact"] and not got["unsure"] and view.get("map_links_ok") is not True:  # a control plane with old code sends no answer
        got["unsure"] = ("who did the work last cannot be trusted: Claude Code may write PR links in a new way, or the "
                         "map or control plane runs old code (orion/dev_universe/systemd/install.sh --check)")
    if not fresh and not got["unsure"]:
        got["unsure"] = (f"the map was built at {view.get('map_built_at') or 'an unknown time'} and no new one came, "
                         "so a newer owner may be missing (is orion-dev-universe running?)")
    return got


def _shown(sessions: list[dict[str, Any]]) -> str:
    more = len(sessions) - find_mod.MAX_SHOWN
    return "\n".join([find_mod.render(s) for s in sessions[:find_mod.MAX_SHOWN]]
                     + ([f"... and {more} more; use more words"] if more > 0 else []))


def _ended(sessions: list[dict[str, Any]]) -> str:
    return ("Ended; to reopen one, run claude --resume <id> in its folder:\n"
            + "\n".join(f"{s['session_id']} | {s.get('cwd')}" for s in sessions[:find_mod.MAX_SHOWN]))


def pick_one(client: Client, state: Path, query: str, own: str | None = None) -> tuple[str, str]:
    """(session id, name to show) of the one session to tell. Anything but one is an error that lists them."""
    if query.strip().lower() == "prime":
        seat = client.call("GET", "/prime")
        if not seat.get("running") or not seat.get("session_id"):
            raise CliError("the Prime seat is not running")
        return seat["session_id"], str(seat.get("tmux"))
    got = find_session(client, state, query, own)
    live, exact = got["live"], query.strip() in {x for s in got["live"] for x in (s["session_id"], s.get("tmux"))}
    if len(live) == 1 and (exact or not got["unsure"]):
        return live[0]["session_id"], f"{live[0].get('tmux')} ({live[0].get('workstream') or live[0].get('title')})"
    lines = [f"nothing sent: {got['unsure']}." if got["unsure"] else f"nothing sent: {len(live)} live sessions match "
             f"{query!r}." if live else f"nothing sent: no live session matches {query!r}."]
    if live:
        lines += ["Ask Juniper which one it is. Then repeat with the first name on that line:", _shown(live)]
    if got["ended"]:
        lines.append(_ended(got["ended"]))
    raise CliError("\n".join(lines), body={"asked": {"query": query, "why": lines[0],
                                                     "named": [s["session_id"] for s in live]}})


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="universe", description="Claude universe control plane CLI")
    ap.add_argument("--session", help="your Claude session id (default: CLAUDE_CODE_SESSION_ID)")
    ap.add_argument("--actor", choices=["juniper"], help="act as juniper (a plain shell, no session)")
    ap.add_argument("--url", default=os.environ.get("DU_CONTROL_URL") or DEFAULT_URL)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("handoff").add_subparsers(dest="sub", required=True)
    h.add_parser("new")
    h.add_parser("stop")
    hs = h.add_parser("submit")
    hs.add_argument("path")
    t = sub.add_parser("tangent").add_subparsers(dest="sub", required=True)
    tr = t.add_parser("resolve")
    tr.add_argument("id")
    g = tr.add_mutually_exclusive_group(required=True)
    g.add_argument("--built", metavar="PR")
    g.add_argument("--filed", metavar="ISSUE")
    g.add_argument("--killed", metavar="REASON")
    sub.add_parser("blocked").add_argument("reason")
    sub.add_parser("scope").add_argument("scope")
    lm = sub.add_parser("log").add_subparsers(dest="sub", required=True).add_parser("message")
    lm.add_argument("--to", required=True)
    lm.add_argument("text")
    sub.add_parser("find").add_argument("who", nargs="+")
    tl = sub.add_parser("tell")
    tl.add_argument("who")
    tl.add_argument("text")
    d = sub.add_parser("digest")
    d.add_argument("--since", type=int)
    d.add_argument("--mark-read", action="store_true", help="move Prime's cursor even when you are not Prime")
    d.add_argument("--json", action="store_true")
    sub.add_parser("prime").add_subparsers(dest="sub", required=True).add_parser("start")
    tc = sub.add_parser("touched", help="open terminals by when Juniper last typed in them")
    tc.add_argument("--days", type=float, default=touched_mod.DEFAULT_DAYS)
    tc.add_argument("--orphans", action="store_true", help="the ones not typed in for that long, or never")
    tc.add_argument("--json", action="store_true")
    co = sub.add_parser("close-old", help="list old terminals that are safe to close; --yes closes that list")
    co.add_argument("--days", type=float, default=touched_mod.DEFAULT_DAYS)
    co.add_argument("--yes", metavar="CODE", help="the code the list printed. Only with Juniper's yes to that list")
    co.add_argument("--only", metavar="NAME", nargs="+", help="with --yes: close just these terminals from that list")
    oc = sub.add_parser("on-screen", help="the terminals that had a window, saved across a dropped connection")
    oc.add_argument("action", nargs="?", choices=["save", "restore"], help="save now, or restore the saved set")
    oc.add_argument("--all", action="store_true", help="with restore: open a laptop window for every saved session still running")
    oc.add_argument("--json", action="store_true")
    return ap


def _stop_report(r: dict, *, partial: bool) -> str:
    """What handoff stop prints. A partial stop names what died and what is still up."""
    stopped = [s for s in (r.get("stopped") or []) if isinstance(s, dict)]
    failed = [s for s in (r.get("failed") or []) if isinstance(s, dict)]
    names = ", ".join(str(s.get("tmux") or "?") for s in stopped) or ("(none)" if partial else "(already gone)")
    if partial:
        note = "The handoff note stays off: a successor is still up."
    elif r.get("nudge"):
        note = "The handoff note will show again in this session."
    else:
        note = "The handoff note stays off: the marker could not be removed."
    resumes = [str(s["resume"]) for s in stopped if s.get("resume")]
    extra = ("\nTo open that session again:\n" + "\n".join(resumes)) if resumes else ""
    unnamed = [str(s.get("tmux") or "?") for s in stopped if not s.get("session_id")]
    if unnamed:
        extra += ("\nNo session id yet for " + ", ".join(unnamed)
                  + ". It never finished starting, so there is nothing to resume.")
    if not partial:
        return f"stopped successor tmux {names}. {note}{extra}"
    bits = [f"{s.get('tmux') or '?'} ({s.get('error') or 'still up'})" for s in failed]
    return (f"stopped successor tmux {names}. Could not stop: {', '.join(bits) or '(none named)'}. "
            f"{note}{extra}")


def _on_screen(state: Path, args: argparse.Namespace, out) -> int:
    if args.all and args.action != "restore":
        raise CliError("--all only works with on-screen restore")
    if args.action == "save":
        panes = live_mod.tmux_panes()
        if not on_screen_mod.attached_now(panes):
            saved = on_screen_mod.load(state)
            if args.json:
                print(json.dumps(saved or {"sessions": []}, indent=2), file=out)
            else:
                print("No window is attached, so the last saved set was left as it was.", file=out)
            return 0
        saved = on_screen_mod.tick(state)
        if not saved:
            if args.json:
                print(json.dumps({"sessions": []}, indent=2), file=out)
            else:
                print("No window is attached, so the last saved set was left as it was.", file=out)
            return 0
        if args.json:
            print(json.dumps(saved, indent=2), file=out)
        else:
            print(f"saved {len(saved['sessions'])} terminals that had a window.", file=out)
        return 0
    report = on_screen_mod.restore_rows(state)
    if args.action != "restore":
        print(json.dumps(report, indent=2) if args.json else on_screen_mod.render(report), file=out)
        return 0
    living = [r["tmux"] for r in report["sessions"] if r.get("alive")]
    if args.all:
        if not living:
            print("None of the saved terminals is still running.", file=out)
            return 1
        errors = on_screen_mod.open_laptop_windows(living)
        print(f"opening {len(living)} laptop windows.", file=out)
        for err in errors:
            print(err, file=out)
        return 1 if errors else 0
    if args.json or not sys.stdin.isatty():
        print(json.dumps(report, indent=2) if args.json else on_screen_mod.render(report), file=out)
        return 0
    while True:
        print(on_screen_mod.render(report), file=out)
        try:
            pick = input("Open which one? ")
        except EOFError:
            return 0
        if not pick.strip():
            return 0
        if not pick.isdigit() or not (1 <= int(pick) <= len(report["sessions"])):
            print("Pick a number from the list, or Enter to stop.", file=out)
            continue
        row = report["sessions"][int(pick) - 1]
        if not row.get("alive"):
            print(f"{row['tmux']} is no longer running.", file=out)
            continue
        on_screen_mod.attach(row["tmux"])
        report = on_screen_mod.restore_rows(state)


def run(argv: list[str] | None = None, *, env: dict[str, str] | None = None, client: Client | None = None,
        out=None) -> int:
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    state = state_dir()
    page: Path | None = None
    try:
        if args.cmd == "touched":  # a local read: no actor, no control plane
            if not args.days > 0:
                raise CliError("--days must be more than 0")
            print(touched_mod.report(state, args.days, orphans=args.orphans, as_json=args.json), file=out)
            return 0
        if args.cmd == "close-old":  # also local
            if not args.days > 0:
                raise CliError("--days must be more than 0")
            if args.only and not args.yes:
                raise CliError("--only goes with --yes <code>. Nothing was closed")
            me = args.session or (os.environ if env is None else env).get("CLAUDE_CODE_SESSION_ID") or None
            try:
                if not args.yes:
                    print(close_mod.plan(state, args.days, me=me), file=out)
                    return 0
                text, all_closed = close_mod.close(state, args.yes, me=me, only=args.only)
            except (RuntimeError, ValueError, OSError) as exc:
                raise CliError(f"{exc}. Nothing was closed") from None
            print(text, file=out)
            return 0 if all_closed else 1
        if args.cmd == "on-screen":  # a local read/write of the saved window set: no control plane
            return _on_screen(state, args, out)
        actor, sid, token_name = who(args, env)
        if args.cmd == "handoff" and args.sub == "new":
            if not sid:
                raise CliError("handoff new needs your session id (--session)")
            print(handoff_new(state, sid, os.getcwd()), file=out)
            return 0
        if args.cmd == "handoff" and args.sub == "stop":
            if not sid:
                raise CliError("handoff stop needs the predecessor session id (--session)")
            client = client or Client(args.url, _token(state, token_name))
            try:
                r = _post(client, "/handoffs/stop", actor, "execute", session_id=sid)
            except CliError as exc:
                # A 502 keeps stopped and failed on the body. Print them. The log line is not what
                # the person who ran the command sees.
                if exc.body.get("stopped") or exc.body.get("failed"):
                    print("universe: " + _stop_report(exc.body, partial=True), file=sys.stderr)
                    return 1
                raise
            print(_stop_report(r, partial=False), file=out)
            return 0
        if args.cmd == "handoff":
            page = Path(args.path).expanduser().resolve()
        client = client or Client(args.url, _token(state, token_name))
        if args.cmd == "handoff":
            r = _post(client, "/handoffs", actor, "coordinate", command_id=handoff_command_id(page),
                      page_path=str(page))
            print(f"handed off: successor in tmux {r.get('tmux')} (spawn {r.get('spawn_id')}); "
                  f"parked {r.get('parked')}, seconded {r.get('seconded')}. This session stays open; "
                  "Juniper closes it.", file=out)
        elif args.cmd == "tangent":
            how, ref = (("built", args.built) if args.built is not None else ("filed", args.filed)
                        if args.filed is not None else ("killed", args.killed))
            tangents_mod.check_resolution(how, ref)
            cls = "execute" if how == "killed" else "coordinate"
            r = _post(client, f"/tangents/{urllib.parse.quote(args.id)}/resolve", actor, cls, how=how, ref=ref)
            print(f"resolved {r.get('tangent_id')}: {r.get('how')} {r.get('ref')}", file=out)
        elif args.cmd == "blocked":
            _post(client, "/events", actor, "propose", kind="blocked", reason=args.reason, session_id=sid)
            print("logged: blocked", file=out)
        elif args.cmd == "scope":
            _post(client, "/events", actor, "propose", kind="scope_change", scope=args.scope, session_id=sid)
            print("logged: scope change", file=out)
        elif args.cmd == "log":
            _post(client, "/events", actor, "coordinate", kind="message_sent", to_session=args.to, text=args.text,
                  session_id=sid)
            print("logged: message", file=out)
        elif args.cmd == "find":
            got = find_session(client, state, " ".join(args.who), sid)
            print("\n".join(x for x in (f"Unsure: {got['unsure']}." if got["unsure"] else "", _shown(got["live"]),
                                        _ended(got["ended"]) if got["ended"] else "") if x) or "no session matches",
                  file=out)
        elif args.cmd == "tell":
            if len(args.text) > MAX_TELL_CHARS:
                raise CliError(f"nothing sent: the text has {len(args.text)} characters and the limit is "
                               f"{MAX_TELL_CHARS}. Put the rest in a file and name the file.")
            try:
                to, name = pick_one(client, state, args.who, sid)
            except CliError as exc:
                if exc.body.get("asked"):
                    # Counted only, so nothing that goes wrong here may hide or hold back the answer. The seat sends
                    # no session id: after /clear it has a new one, and the control plane refuses an id it does not know.
                    body = {"kind": "tell_asked", "session_id": None if actor == "prime" else sid, "actor": actor,
                            "authority_class": "observe", "command_id": uuid.uuid4().hex, **exc.body["asked"]}
                    try:
                        client.call("POST", "/events", body, timeout=5)
                    except Exception:
                        pass
                raise
            r = _post(client, f"/sessions/{urllib.parse.quote(to)}/message", actor, "coordinate", text=args.text)
            print(f"already typed into {name} in the last ten minutes; not repeated" if r.get("repeat") else
                  f"typed into {name}. Delivered does not mean read." if r.get("delivered") else
                  f"UNCLEAR for {name}: {r.get('note')}. Look at that window before you send it again.", file=out)
        elif args.cmd == "digest":
            q = f"?since={args.since}" if args.since is not None else ""
            d = client.call("GET", "/digest" + q)
            print(json.dumps(d, indent=2, sort_keys=True) if args.json else flags_mod.render_digest(d), file=out)
            if actor == "prime" or args.mark_read:
                _post(client, "/events", actor, "observe", kind="prime_read", cursor=int(d["cursor"]))
        elif args.cmd == "prime":
            r = _post(client, "/prime/start", actor, "execute")
            print(f"Prime seat started in tmux {r.get('tmux')}", file=out)
        return 0
    except ControlDown:
        print(INSTALL_HINT + (f"; your page is saved at {page}" if page is not None else ""), file=sys.stderr)
        return 2
    except (CliError, ValueError, handoff_mod.HandoffError) as exc:
        print(f"universe: {exc}", file=sys.stderr)
        return 1
    except TimeoutError:
        print("universe: no answer from the control plane in time. Run the same command again.", file=sys.stderr)
        return 1
    except Exception as exc:  # never a traceback: say what broke in one line
        print(f"universe: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
