#!/usr/bin/env python3
"""Close tickets nobody has touched for 14 days, so the open list stays short enough to read.

Juniper approved this on 2026-12-22. Cron runs it once a day (scripts/install_park_stale_tickets_cron.sh).
"Parked" means: closed as not planned, labelled `parked`, with a comment saying why. The text stays
searchable, and reopening one gives it 14 more days.

Never parked: a `bug`, a `needs-juniper`, a `keep-open`, a ticket an open pull request will close, and a
ticket made from Juniper's yes to one of Orion's proposals (orion/consult/ticket.py).

    python3 scripts/park_stale_tickets.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

OWNER, NAME = "junebug-junie", "Orion-Sapienform"
STALE_DAYS = 14
SPARED_LABELS = ("bug", "needs-juniper", "keep-open")
PARKED = "parked"
# orion/consult/ticket.py answer_marker(): only a ticket Juniper answered carries it. Its labels are plain
# `follow-up`, so without this her yes would be closed in silence two weeks later.
JUNIPER_SAID_YES = "<!-- orion-consult-answer:"
MAX_PER_RUN = 50  # a mistake here stays small enough to undo by hand; the rest wait for tomorrow
COMMENT = (
    "Parked, not finished. Nobody has touched this for {days} days, it is not marked as a bug, and it is not "
    "waiting on Juniper. Juniper approved closing tickets like this on 2026-12-22 so the open list stays usable.\n\n"
    "The text stays searchable (label: `parked`). Reopen it if it matters again, and add `keep-open` if it "
    "should never be parked."
)
_FIELDS = (
    "number title body state updatedAt labels(first:50){nodes{name}} "
    "closedByPullRequestsReferences(first:20){nodes{state}}"
)


def gh(args: list[str], stdin: str | None = None) -> str:
    done = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])}: {done.stderr.strip()[-300:]}")
    return done.stdout


def _repository(fields: str, **variables: str) -> dict:
    head = "query($after:String)" if "$after" in fields else "query"  # GitHub refuses an unused variable
    query = head + "{repository(owner:\"%s\",name:\"%s\"){%s}}" % (OWNER, NAME, fields)
    args = ["api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        args += ["-f", f"{key}={value}"]
    return json.loads(gh(args))["data"]["repository"]


def label_names(issue: dict) -> set[str]:
    return {label["name"].lower() for label in issue["labels"]["nodes"]}


def should_park(issue: dict, now: datetime) -> bool:
    touched = datetime.fromisoformat(issue["updatedAt"].replace("Z", "+00:00"))
    return (
        issue["state"] == "OPEN"
        and touched <= now - timedelta(days=STALE_DAYS)
        and not label_names(issue) & set(SPARED_LABELS)
        and JUNIPER_SAID_YES not in (issue.get("body") or "")
        and not any(pr["state"] == "OPEN" for pr in issue["closedByPullRequestsReferences"]["nodes"])
    )


def missing_labels() -> list[str]:
    """A renamed or deleted label would spare nothing, without a word. So look before closing anything."""
    wanted = (*SPARED_LABELS, PARKED)
    found = _repository(" ".join(f'l{i}:label(name:"{name}"){{name}}' for i, name in enumerate(wanted)))
    return [name for i, name in enumerate(wanted) if not found.get(f"l{i}")]


def stale_issues(now: datetime) -> list[dict]:
    """Every ticket to park, longest untouched first. Stops at the first page that ends inside the 14 days."""
    found: list[dict] = []
    cursor: dict[str, str] = {}
    while True:
        page = _repository(
            "issues(states:OPEN,first:50,after:$after,orderBy:{field:UPDATED_AT,direction:ASC})"
            "{pageInfo{hasNextPage endCursor} nodes{%s}}" % _FIELDS, **cursor)["issues"]
        found += [issue for issue in page["nodes"] if should_park(issue, now)]
        last = page["nodes"][-1]["updatedAt"] if page["nodes"] else ""
        fresh = not last or datetime.fromisoformat(last.replace("Z", "+00:00")) > now - timedelta(days=STALE_DAYS)
        if fresh or not page["pageInfo"]["hasNextPage"]:
            return found
        cursor = {"after": page["pageInfo"]["endCursor"]}


def park(number: int, now: datetime) -> bool:
    """False when someone touched it since the list was read."""
    issue = _repository("issue(number:%d){%s}" % (number, _FIELDS))["issue"]
    if not should_park(issue, now):
        return False
    labels = [label["name"] for label in issue["labels"]["nodes"]]
    # Close and label in one call: two calls could leave a ticket closed with no mark of why.
    gh(["api", "-X", "PATCH", f"repos/{OWNER}/{NAME}/issues/{number}", "--input", "-"], json.dumps(
        {"state": "closed", "state_reason": "not_planned", "labels": sorted({*labels, PARKED})}))
    gh(["api", "-X", "POST", f"repos/{OWNER}/{NAME}/issues/{number}/comments", "--input", "-"],
       json.dumps({"body": COMMENT.format(days=STALE_DAYS)}))
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print what it would park and change nothing")
    dry_run = parser.parse_args(argv).dry_run
    now = datetime.now(timezone.utc)
    stamp = f"{now:%Y-%m-%dT%H:%M:%SZ}"
    try:
        gone = missing_labels()
        if gone:
            print(f"{stamp} failed: label missing on GitHub: {', '.join(gone)}. Parked nothing.")
            return 1
        stale = stale_issues(now)
    except Exception as exc:  # noqa: BLE001 -- the cron log is the only reader, so say it in one line
        print(f"{stamp} failed: could not read the tickets: {exc}. Parked nothing.")
        return 1
    parked = failed = 0
    for issue in stale[:MAX_PER_RUN]:
        if dry_run:
            print(f"would park issue #{issue['number']} {issue['title']}")
            continue
        try:
            if park(issue["number"], now):
                parked += 1
                print(f"parked issue #{issue['number']} {issue['title']}")
        except Exception as exc:  # noqa: BLE001 -- one bad ticket must not stop the rest
            failed += 1
            print(f"could not finish issue #{issue['number']}: {exc}")
        time.sleep(1)  # GitHub's limit on writes in a burst
    print(f"{stamp} {'dry run' if dry_run else 'done'}: stale={len(stale)} parked={parked} failed={failed} "
          f"left_for_tomorrow={max(0, len(stale) - MAX_PER_RUN)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
