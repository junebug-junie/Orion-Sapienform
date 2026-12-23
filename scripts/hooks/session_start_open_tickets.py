#!/usr/bin/env python3
"""SessionStart hook: a short summary of open GitHub issues (the ticket board)
as additionalContext, so what waits on Juniper is seen every session instead of
living in one agent's memory file.

Names five `needs-juniper` issues (the three oldest, so none is forgotten, and the
two newest, so a fresh one is seen) and counts the rest by kind label. GitHub does the counting, so a long board is still counted in full
(issue #4249: the old list stopped at 300). Fails silently on any error (no gh,
no network, no auth) -- never blocks session start.
"""
from __future__ import annotations

import json
import subprocess
import sys

REPO = "junebug-junie/Orion-Sapienform"  # explicit: hooks may start outside the repo dir
KIND_LABELS = ("follow-up", "verify-live", "design", "bug")
OLDEST, NEWEST = 3, 2  # Juniper sees at most five questions at a time (.agents/wiki/juniper.md)


def _query() -> str:
    def search(alias: str, extra: str, fields: str = "issueCount", first: str = "") -> str:
        return f'{alias}:search(type:ISSUE,query:"repo:{REPO} is:issue is:open{extra}"{first}){{{fields}}}'

    kinds = " ".join(search(f"k{i}", f" label:{kind}") for i, kind in enumerate(KIND_LABELS))
    nodes = "issueCount nodes{...on Issue{number title}}"
    oldest = search("waiting", " label:needs-juniper sort:created-asc", nodes, f",first:{OLDEST}")
    newest = search("newest", " label:needs-juniper sort:created-desc", nodes, f",first:{NEWEST}")
    return "{" + f"{search('total', '')} {kinds} {oldest} {newest}" + "}"


def summarize(data: dict) -> str:
    total = data["total"]["issueCount"]
    if not total:
        return ""
    counts = {kind: data[f"k{i}"]["issueCount"] for i, kind in enumerate(KIND_LABELS)}
    kinds = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    lines = [
        f"Open tickets: {total}" + (f" ({kinds})" if kinds else "")
        + ". File one only when something is broken live or Juniper asked (.agents/wiki/tickets.md)."
    ]
    waiting = data["waiting"]["issueCount"]
    if waiting:
        listed = list({i["number"]: i for i in data["waiting"]["nodes"] + data["newest"]["nodes"][::-1]}.values())
        lines.append(f"Waiting on Juniper ({waiting}), the oldest three and the newest two:")
        lines += [f"  #{i['number']} {i['title']}" for i in listed]
        if waiting > len(listed):
            lines.append(f"  ...and {waiting - len(listed)} more (gh issue list -l needs-juniper -L 1000)")
        lines.append("Raise at most five with Juniper at a time, each with your recommendation.")
    return "\n".join(lines)


def main() -> None:
    try:
        out = subprocess.run(
            ["gh", "api", "graphql", "-f", f"query={_query()}"],
            capture_output=True, text=True, timeout=8, check=True,
        ).stdout
        summary = summarize(json.loads(out)["data"])
    except Exception:
        return
    if not summary:
        return
    sys.stdout.write(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": summary}
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
