"""Live smoke for the Claude universe handoff path (spec "Patch 2 + 3", acceptance check
"Live smoke"). It starts real things, so it refuses to run without --yes.

What it does, in order:

1. Makes a scratch state folder and a scratch git worktree of this repo under /mnt/scripts
   (named /mnt/scripts/Orion-Sapienform-handoff-smoke-<hex>, so its transcript lands in a
   ~/.claude/projects folder the snapshot reads).
2. Starts its own control plane on a free loopback port with that state folder.
3. A fake predecessor session writes a handoff page with one "- new:" tangent and submits
   it through scripts/universe. The control plane really spawns the successor: a real
   interactive claude in a new cc-* tmux server, in the scratch worktree. The page tells
   it to do nothing.
4. Waits up to 60 s for session_bound (the successor's SessionStart hook).
5. Builds a snapshot with the scratch state folder and checks: the successor sits in the
   predecessor's galaxy (galaxy:<predecessor>, since the fake predecessor has no
   transcript), its handoff_from names the predecessor, and the tangent body shows with a
   thread to that galaxy. It times how long the successor took to appear (spec: 10 s).
6. Resolves the tangent with --killed "smoke" and checks it left the snapshot.
7. Cleans up: kills only the tmux server it started (by name), stops its control plane,
   and removes the scratch worktree with git worktree remove. The scratch state folder
   stays in /tmp for reading; its path is in the report.

It prints one JSON report and exits 0 only when every check passed.

    PYTHONPATH=. python orion/dev_universe/evals/handoff_live_smoke.py --yes

A new folder can make claude ask "Do you trust the files in this folder?" before its hooks
run. The smoke then times out on session_bound and puts the pane text in the report.
--accept-trust-prompt presses Enter on that prompt (it trusts only the scratch worktree).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.dev_universe import snapshot as snapshot_mod  # noqa: E402
from orion.dev_universe.control.log import EventLog  # noqa: E402

UNIVERSE = REPO / "scripts" / "universe"
TMUX_RE = re.compile(r"^cc-[A-Za-z0-9_.-]{1,60}$")
BOUND_SECONDS = 60.0
APPEAR_SECONDS = 60.0
APPEAR_SPEC_SECONDS = 10.0
TRUST_WORDS = ("trust the files", "Do you trust", "trust this folder")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def cli(args: list[str], *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(UNIVERSE), *args], env=env, cwd=str(cwd), capture_output=True, text=True, timeout=120)


def capture_pane(name: str) -> str:
    if not TMUX_RE.match(name or ""):
        return ""
    proc = subprocess.run(["tmux", "-L", name, "capture-pane", "-p", "-t", name], capture_output=True, text=True,
                          timeout=10)
    return (proc.stdout or proc.stderr or "")[-3000:]


def fill_page(text: str, title: str) -> str:
    """The template from 'handoff new', with every section filled and one new tangent."""
    fills = {
        "## Doing": "## Doing\nThis is an automated smoke test of the Claude universe handoff path. Do nothing: "
                    "do not edit, run, commit or push anything. Reply with the one word ok and stop.\n",
        "## Done (with evidence: commit, test, PR)": "## Done (with evidence: commit, test, PR)\nNothing: smoke test.\n",
        "## Open": "## Open\nNothing.\n",
        "## Read first": "## Read first\nNothing.\n",
    }
    out = []
    for line in text.split("\n"):
        if line.strip() in fills:
            out.append(fills[line.strip()].rstrip("\n"))
        elif line.strip() == "## Suggested but not done":
            out.append(line)
            out.append(f"- new: {title}")
        else:
            out.append(line)
    return "\n".join(out)


def build(state: Path, days: float) -> dict:
    return snapshot_mod.run(state_dir=state, github=False, window_days=days)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--yes", action="store_true", help="really start a control plane, tmux and claude")
    ap.add_argument("--accept-trust-prompt", action="store_true",
                    help="press Enter if claude asks to trust the scratch worktree")
    ap.add_argument("--days", type=float, default=0.1, help="snapshot window; short keeps the parse fast")
    args = ap.parse_args(argv)
    if not args.yes:
        print("refusing: this starts a control plane, a tmux server and a real claude session. Pass --yes.",
              file=sys.stderr)
        return 2

    tag = secrets.token_hex(3)
    state = Path(tempfile.mkdtemp(prefix=f"du-handoff-smoke-{tag}-"))
    wt = Path(f"/mnt/scripts/Orion-Sapienform-handoff-smoke-{tag}")
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    pred = f"smoke-pred-{tag}"
    title = f"Smoke tangent {tag}"
    report: dict = {"tag": tag, "state_dir": str(state), "worktree": str(wt), "control_url": url,
                    "predecessor": pred, "checks": {}, "timings": {}, "cleanup": {}}
    checks, timings = report["checks"], report["timings"]
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "ORION_DEV_UNIVERSE_SEAT")}
    env.update({"ORION_DEV_UNIVERSE_STATE": str(state), "PYTHONPATH": str(REPO), "DU_CONTROL_URL": url})
    server = None
    tmux_name = None
    try:
        proc = subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), "HEAD"],
                              capture_output=True, text=True, timeout=120)
        checks["worktree_added"] = proc.returncode == 0
        if proc.returncode != 0:
            report["error"] = proc.stderr.strip()[:500]
            return 1

        server = subprocess.Popen([sys.executable, "-m", "orion.dev_universe.control.server", "--host", "127.0.0.1",
                                   "--port", str(port), "--state-dir", str(state)],
                                  env=env, cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        up = False
        for _ in range(50):
            try:
                up = bool(get_json(url + "/health").get("ok"))
                break
            except OSError:
                time.sleep(0.2)
        checks["control_plane_up"] = up
        if not up:
            return 1

        new = cli(["--session", pred, "handoff", "new"], env=env, cwd=wt)
        page = Path(new.stdout.strip().splitlines()[-1]) if new.returncode == 0 and new.stdout.strip() else None
        checks["handoff_new"] = bool(page and page.is_file())
        if not checks["handoff_new"]:
            report["error"] = (new.stderr or new.stdout).strip()[:500]
            return 1
        page.write_text(fill_page(page.read_text(), title))

        t_submit = time.time()
        sub = cli(["--session", pred, "handoff", "submit", str(page)], env=env, cwd=wt)
        report["submit_output"] = (sub.stdout + sub.stderr).strip()[:800]
        handoffs = [e for e in EventLog(state).all() if e.get("kind") == "handoff" and e.get("from_session") == pred]
        checks["handoff_submitted"] = sub.returncode == 0 and len(handoffs) == 1
        if not checks["handoff_submitted"]:
            return 1
        spawn_id = handoffs[0]["spawn_id"]
        parked = handoffs[0].get("parked") or []
        spawned = [e for e in EventLog(state).all() if e.get("kind") == "spawned" and e.get("spawn_id") == spawn_id]
        tmux_name = spawned[0].get("tmux") if spawned else None
        report.update({"spawn_id": spawn_id, "tmux": tmux_name, "parked": parked})
        checks["one_tangent_parked"] = len(parked) == 1
        checks["successor_in_cc_tmux"] = bool(tmux_name and TMUX_RE.match(tmux_name))
        if not (checks["one_tangent_parked"] and checks["successor_in_cc_tmux"]):
            return 1
        tid = parked[0]

        successor = None
        trust_seen = False
        deadline = time.time() + BOUND_SECONDS
        while time.time() < deadline and successor is None:
            for e in EventLog(state).all(contains=spawn_id):
                if e.get("kind") == "session_bound" and e.get("spawn_id") == spawn_id:
                    successor = e.get("session_id")
            if successor is None:
                pane = capture_pane(tmux_name)
                if any(w in pane for w in TRUST_WORDS):
                    trust_seen = True
                    if args.accept_trust_prompt:
                        subprocess.run(["tmux", "-L", tmux_name, "send-keys", "-t", tmux_name, "Enter"],
                                       capture_output=True, timeout=10)
                time.sleep(1.0)
        report["trust_prompt_seen"] = trust_seen
        timings["submit_to_session_bound_s"] = round(time.time() - t_submit, 1) if successor else None
        checks["session_bound_within_60s"] = successor is not None
        report["successor"] = successor
        if successor is None:
            report["pane"] = capture_pane(tmux_name)
            if trust_seen and not args.accept_trust_prompt:
                report["hint"] = "claude asked to trust the scratch folder; rerun with --accept-trust-prompt"
            return 1

        t_bound = time.time()
        snap = None
        galaxy = None
        while time.time() < t_bound + APPEAR_SECONDS:
            snap = build(state, args.days)
            galaxy = next((g for g in snap["galaxies"] if successor in g["sessions"]), None)
            if galaxy:
                break
            time.sleep(1.0)
        timings["bound_to_on_map_s"] = round(time.time() - t_bound, 1) if galaxy else None
        checks["successor_on_map"] = galaxy is not None
        checks["successor_on_map_within_10s"] = bool(galaxy) and timings["bound_to_on_map_s"] <= APPEAR_SPEC_SECONDS
        if not galaxy:
            return 1
        sess = next((s for s in snap["sessions"] if s["id"] == successor), {})
        checks["same_galaxy_as_predecessor"] = galaxy["id"] == f"galaxy:{pred}" or pred in galaxy["sessions"]
        checks["handoff_from_on_session"] = sess.get("handoff_from") == pred
        body = next((b for b in snap["bodies"] if b["id"] == f"tangent:{tid}"), None)
        checks["tangent_body_shows"] = bool(body) and body.get("title") == title
        checks["tangent_threads_to_the_galaxy"] = bool(body) and galaxy["id"] in (body.get("galaxies") or [])
        report["galaxy"] = galaxy["id"]
        report["snapshot_sources"] = snap.get("sources")

        res = cli(["--session", pred, "tangent", "resolve", tid, "--killed", "smoke"], env=env, cwd=wt)
        report["resolve_output"] = (res.stdout + res.stderr).strip()[:500]
        after = build(state, args.days)
        checks["tangent_resolved"] = res.returncode == 0
        checks["tangent_left_the_map"] = not any(b["id"] == f"tangent:{tid}" for b in after["bodies"])
        open_now = get_json(url + "/tangents?status=open").get("tangents") or []
        checks["tangent_not_open_in_control_plane"] = all(t.get("id") != tid for t in open_now)
        return 0 if all(checks.values()) else 1
    except Exception as exc:  # the report must still print, and cleanup must still run
        report["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return 1
    finally:
        cleanup = report["cleanup"]
        if tmux_name and TMUX_RE.match(tmux_name):
            k = subprocess.run(["tmux", "-L", tmux_name, "kill-server"], capture_output=True, text=True, timeout=10)
            cleanup["tmux_killed"] = k.returncode == 0
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
            cleanup["control_plane_stopped"] = True
        if wt.exists() and wt.name.startswith("Orion-Sapienform-handoff-smoke-"):
            rm = subprocess.run(["git", "-C", str(REPO), "worktree", "remove", str(wt)], capture_output=True,
                                text=True, timeout=60)
            if rm.returncode != 0:  # the successor may have left untracked files in its own scratch worktree
                rm = subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt)],
                                    capture_output=True, text=True, timeout=60)
            cleanup["worktree_removed"] = rm.returncode == 0
            if rm.returncode != 0:
                cleanup["worktree_error"] = rm.stderr.strip()[:300]
        report["ok"] = bool(checks) and all(checks.values())
        print(json.dumps(report, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
