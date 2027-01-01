#!/usr/bin/env python3
"""Comment on issue #5679 when the 14-day ``self.now`` trial gets a problem, loses one, or passes (issue #5704).

Juniper approved this on 2026-12-23. Cron runs it once a day (scripts/install_self_now_gate_cron.sh). It runs
scripts/check_self_now_gate.py and compares the kinds of problem with the ones its own last comment names. The same
kinds: no comment. So a problem that lasts is said once, and day counts and dates in its text do not repeat it.
A trial that cannot be read is a problem too, after three tries ten minutes apart.

Its first run always comments, also with no problem, so that posting is proven before a problem depends on it.

The last comment is the only memory: there is no state file, and a failed post is tried again the next day. When the
issue is closed as completed, the verdict is written and this does nothing, except to say once that curiosity's hold is
still there when it is. The stale-ticket sweep closes as not planned;
that does not stop it.

    python3 scripts/post_self_now_gate_changes.py --dry-run
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ISSUE = "repos/junebug-junie/Orion-Sapienform/issues/5679"
#: Anyone can comment on a public repo. Only this account's comments count as the memory.
BOT = "orion-claude-bot[bot]"
#: Named on purpose: a mention is what makes GitHub tell her.
TELL = "@junebug-junie"
#: The whole comment, from its first word to the mark: a coding session posts as the same account and may quote one.
MARK = re.compile(re.escape(TELL) + r" .*<!-- self-now-gate:(\S*) -->\s*", re.DOTALL)
CHECK = Path(__file__).resolve().with_name("check_self_now_gate.py")
TRIES, WAIT_S = 3, 600
NOW_FILE = Path(__file__).resolve().parents[1] / "orion" / "temporal_self" / "now.py"
HOLDS_FILE = Path(__file__).resolve().parents[1] / "orion" / "way_round" / "holds.py"


def held_from_curiosity() -> list[str]:
    """The kinds of experience curiosity is not shown while the trial runs. Read from the source: cron's python has none of
    the packages that module needs. Raises when the list cannot be found, so a renamed one is not "nothing is held"."""
    for node in ast.parse(NOW_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "HELD_FROM_READERS" and isinstance(node.value, ast.Dict):
            for key, kinds in zip(node.value.keys, node.value.values):
                if ast.literal_eval(key) == "curiosity":
                    return sorted(ast.literal_eval(kinds.args[0])) if kinds.args else []
            return []
    raise RuntimeError("HELD_FROM_READERS was not found in orion/temporal_self/now.py")


def way_round_holds() -> list[str]:
    """The sets in orion/way_round/holds.py that still name curiosity: its now has no words and no linked seats while the trial runs
    (The way round, part 6). Read from the source, and it raises when none is found, as above."""
    found, holding = 0, []
    for node in ast.parse(HOLDS_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call) and getattr(node.target, "id", "").endswith("_HELD_FROM"):
            found += 1
            if node.value.args and "curiosity" in ast.literal_eval(node.value.args[0]):
                holding.append(node.target.id)
    if not found:
        raise RuntimeError("no *_HELD_FROM set was found in orion/way_round/holds.py")
    return holding


def lift_the_hold(held: list[str]) -> str:
    lines = []
    if held:
        lines.append(f"Take {', '.join(f'`{kind}`' for kind in held)} off `curiosity` in `HELD_FROM_READERS` "
                     "(`orion/temporal_self/now.py`), or curiosity keeps seeing only what it saw during the trial.")
    if holds := way_round_holds():
        lines.append(f"Take `curiosity` out of {', '.join(f'`{name}`' for name in holds)} (`orion/way_round/holds.py`), so that its now "
                     "gets the stored sentences and the linked seats that the other readers get.")
    return " ".join(lines)


def gh(args: list[str], stdin: Optional[str] = None) -> str:
    # Outside a coding session the gh shim acts as Juniper's own login. Then the comment would carry her name, and
    # GitHub tells nobody about their own comment. With this set it is the bot, and it refuses to write without a token.
    env = {**os.environ, "CLAUDECODE": "1"}
    # The bot finds its repo from the git remote of the working directory, and cron starts in the home directory
    # (2026-12-24 15:53Z: "no GitHub origin remote here", nothing posted).
    done = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True, timeout=60, env=env, cwd=CHECK.parent)
    if done.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:2])}: {done.stderr.strip()[-300:]}")
    return done.stdout


def read_trial() -> dict[str, Any]:
    """The check's JSON. One that cannot run becomes a problem of its own, so a broken check is not silence."""
    error = ""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(WAIT_S)  # a deploy restarts things for some minutes
        try:
            done = subprocess.run([sys.executable, str(CHECK), "--json"], capture_output=True, text=True, timeout=300)
            if done.returncode in (0, 1) and done.stdout.strip():
                return json.loads(done.stdout)
            error = done.stderr.strip()[-300:] or f"exit {done.returncode}"
        except (subprocess.TimeoutExpired, ValueError) as exc:
            error = type(exc).__name__
        print(f"try {attempt + 1}: {error}")
    # The error text stays in the cron log: the issue is public.
    return {"met": False, "problem_kinds": ["cannot_check"], "waiting_for": [],
            "problems": ["the trial could not be read, so nothing is known about it today. The reason is in "
                         "logs/orion-self-now-gate.log on the host"]}


def last_said() -> Optional[set[str]]:
    """The kinds in this script's newest comment. None before its first one."""
    found: Optional[set[str]] = None
    pages = json.loads(gh(["api", "--paginate", "--slurp", f"{ISSUE}/comments?per_page=100"]))  # oldest first
    for comment in (c for page in pages for c in page):
        mark = MARK.fullmatch(comment["body"] or "") if (comment["user"] or {}).get("login") == BOT else None
        if mark:
            found = set(filter(None, mark.group(1).split(",")))
    return found


def kinds_of(trial: dict[str, Any], before: set[str]) -> set[str]:
    if "cannot_check" in trial["problem_kinds"]:
        return before | {"cannot_check"}  # nothing is known today, so nothing said before is taken back
    return set(trial["problem_kinds"]) | ({"passed"} if trial["met"] else set())


def comment_text(trial: dict[str, Any], said: Optional[set[str]], today: str) -> str:
    before = said or set()
    now = kinds_of(trial, before)
    if trial["met"]:
        head = ("the 14-day `self.now` trial has met its counts. It passes when Juniper and Orion also say these answers "
                "are Orion. Then the verdict can be written here. "
                + lift_the_hold(held_from_curiosity()))
    elif trial["problems"]:
        head = "the 14-day `self.now` trial has a problem."
    elif said is None:
        head = "the daily check of the 14-day `self.now` trial has started. The trial has no problem today."
    else:
        head = "the 14-day `self.now` trial has no problem any more."
    lines = [f"{TELL} {today}: {head}"] + ([""] if trial["problems"] or before - now else [])
    lines += [f"- {'New' if kind not in before else 'Still there'}: {text}"
              for kind, text in zip(trial["problem_kinds"], trial["problems"])]
    lines += [f"- Gone: `{kind}`" for kind in sorted(before - now)]
    if trial["waiting_for"]:
        lines += ["", f"The trial is waiting for: {'; '.join(trial['waiting_for'])}."]
    lines += ["", "Checked once a day with `scripts/check_self_now_gate.py`. The next comment comes when the problems "
              "change, not while they stay the same.", "", f"<!-- self-now-gate:{','.join(sorted(now))} -->"]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the comment and post nothing")
    dry_run = parser.parse_args(argv).dry_run
    stamp = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    try:
        if json.loads(gh(["api", ISSUE]))["state_reason"] == "completed":
            held = held_from_curiosity()
            if (held or way_round_holds()) and "hold_left" not in (last_said() or set()):
                text = (f"{TELL} {stamp[:10]}: the trial is over and its hold on curiosity is still there. {lift_the_hold(held)}\n\n"
                        "This is said once.\n\n<!-- self-now-gate:hold_left -->")
                if dry_run:
                    print(f"{stamp} would post:\n{text}")
                    return 0
                gh(["api", "-X", "POST", f"{ISSUE}/comments", "--input", "-"], json.dumps({"body": text}))
                print(f"{stamp} posted (the hold is still there)")
                return 0
            print(f"{stamp} issue #5679 is completed: nothing to do. Remove the cron line: "
                  "scripts/install_self_now_gate_cron.sh --remove")
            return 0
        trial = read_trial()
        said = last_said()
        now = kinds_of(trial, said or set())
        named = ",".join(sorted(now)) or "none"
        if now == said:
            print(f"{stamp} no change (problems: {named}), nothing posted")
            return 0
        text = comment_text(trial, said, stamp[:10])
        if dry_run:
            print(f"{stamp} would post:\n{text}")
            return 0
        gh(["api", "-X", "POST", f"{ISSUE}/comments", "--input", "-"], json.dumps({"body": text}))
    except Exception as exc:  # noqa: BLE001 -- the cron log is the only reader, so say it in one line
        print(f"{stamp} failed: {exc}. Tried again tomorrow.")
        return 1
    print(f"{stamp} posted (problems: {named})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
