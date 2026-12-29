#!/usr/bin/env python3
"""Does FalkorDB still know orion-explorer's read-only login, with the rights config/falkordb/orion_explorer.acl.md names?

FalkorDB reads its logins from users.acl on its data disk at every start (issue #5267). This asks with ACL DRYRUN: nothing is run, and no password is needed.

Run it on athena after the login is made or changed:
  python3 scripts/check_orion_explorer_graph_live.py
Exit 0: the login exists and can only read orion_substrate. Exit 1: it does not, or could not be asked.
"""
from __future__ import annotations

import subprocess
import sys
from typing import Callable

USER = "orion_explorer"
REDIS = ["docker", "exec", "orion-athena-falkordb", "redis-cli"]
ASKED = ((("GRAPH.RO_QUERY", "orion_substrate", "RETURN 1"), True), (("GRAPH.QUERY", "orion_substrate", "RETURN 1"), False),
         (("GRAPH.DELETE", "orion_substrate"), False), (("GRAPH.RO_QUERY", "graphiti_temporal", "RETURN 1"), False),
         (("ACL", "LIST"), False))


def _ask(command: tuple[str, ...]) -> str:
    got = subprocess.run([*REDIS, "ACL", "DRYRUN", USER, *command], capture_output=True, text=True, timeout=30)
    return (got.stdout.strip() or got.stderr.strip() or "no answer").splitlines()[0]


def verdict(answer: str) -> bool | None:
    """True: allowed. False: refused for lack of rights. None: neither, so it proves nothing."""
    return True if answer == "OK" else False if "has no permissions" in answer else None


def main(ask: Callable[[tuple[str, ...]], str] = _ask) -> int:
    bad = []
    for command, allowed in ASKED:
        try:
            answer = ask(command)
        except Exception as exc:  # noqa: BLE001 -- not asked is not a pass
            answer = f"{type(exc).__name__}: {exc}"
        if verdict(answer) is not allowed:
            bad.append(f"{' '.join(command[:2])}: wanted {'allowed' if allowed else 'refused'}, got: {answer}")
    for line in bad:
        print(f"check_orion_explorer_graph_live: {line}")
    print("check_orion_explorer_graph_live: " + ("failed" if bad else f"ok: {USER} reads orion_substrate and nothing else"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
