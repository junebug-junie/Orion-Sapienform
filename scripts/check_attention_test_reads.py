#!/usr/bin/env python3
"""A change to what Prime reads, while the attention winner test is open, must be made on purpose (issue #5334).

The test compares how often Prime acts. If a pull request adds or removes a section of Prime's frame, or flips one of its switches,
the running test stops itself on deploy (services/orion-durable-runs/app/attention_win_offers.py) and the days so far are spent.
This is the early warning. config/attention_win_test.json holds the open test's id and what Prime reads. It fails when:

1. the code and the .env_example of orion-mind and orion-durable-runs give another list than that file;
2. that file, orion-durable-runs' .env_example and evals/attention_win_report.py name different test ids;
3. the file's list differs from --base (default origin/main) under the same test id, while the test is open there.

4. a pull request closes the test ("open": false) and changes the list at once.

A new test id starts the test again, so it needs Juniper's yes. After the test has ended, set "open" to false in a pull request of its
own: from then on only 2 is checked.
--write puts the list the code gives now into the file. Static: no database. Exit 0 clean, 1 problem, 2 could not check.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FILE = "config/attention_win_test.json"


def env_example(path: Path) -> dict[str, str]:
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if re.match(r"[A-Z][A-Z0-9_]*=", line))
    return {k: v.strip().strip("\"'") for k, v in pairs}


def reads_now(repo: Path = REPO_ROOT) -> list[str]:
    """What Prime can read with this code and the example settings (which are the live ones by rule)."""
    from orion.prime.reads import prime_reads, service_reads
    from orion.prime.state import PrimeStateV1

    flags = {"true": True, "1": True, "yes": True, "on": True, "false": False, "0": False, "no": False, "off": False}
    env = env_example(repo / "services/orion-mind/.env_example")
    service = env_example(repo / "services/orion-durable-runs/.env_example")
    return sorted({*prime_reads(SimpleNamespace(**{k: flags.get(v.lower(), v) for k, v in env.items()}), PrimeStateV1()),
                   *service_reads(lambda _, key: service.get(key, ""))})


def ids_now(repo: Path = REPO_ROOT) -> dict[str, str]:
    report = (repo / "services/orion-durable-runs/evals/attention_win_report.py").read_text()
    found = re.search(r'^TEST_ID = "([^"]+)"', report, re.M)
    return {"services/orion-durable-runs/.env_example ATTENTION_WIN_TEST_ID":
            env_example(repo / "services/orion-durable-runs/.env_example").get("ATTENTION_WIN_TEST_ID", ""),
            "services/orion-durable-runs/evals/attention_win_report.py TEST_ID": found.group(1) if found else ""}


def _diff(old: list[str], new: list[str]) -> str:
    return f"added {sorted(set(new) - set(old)) or 'nothing'}, removed {sorted(set(old) - set(new)) or 'nothing'}"


def problems(here: dict[str, Any], base: Optional[dict[str, Any]], reads: list[str], ids: dict[str, str]) -> list[str]:
    from orion.prime.attention_line import READS_CAP

    out = [f"{where} is {got!r}, but {FILE} says {here['test_id']!r}" for where, got in ids.items() if got != here["test_id"]]
    if len(reads) > READS_CAP - 10:  # room for a section the list does not foresee
        out.append(f"Prime reads {len(reads)} named things. Past {READS_CAP} a thought's list is not recorded, so the guard goes blind. "
                   "Raise READS_CAP in orion/prime/attention_line.py, and deploy orion-durable-runs before orion-mind.")
    if here["open"] and reads != here["prime_reads"]:
        out.append(f"what Prime reads is not what {FILE} says ({_diff(here['prime_reads'], reads)}). Deploying this stops the running "
                   "attention winner test. If that is meant: run this script with --write, and set a new test id in the file, "
                   "orion-durable-runs' .env_example and settings.py, and the report's TEST_ID. That restarts the test, so ask Juniper.")
    same_test = base is not None and base["open"] and here["test_id"] == base["test_id"]
    if same_test and not here["open"] and reads != base["prime_reads"]:
        out.append(f"this closes test {base['test_id']!r} and changes what Prime reads ({_diff(base['prime_reads'], reads)}) at once. Close "
                   "the test in its own pull request, after it has ended. Closing it here does not stop the running test from seeing the change.")
    elif same_test and here["prime_reads"] != base["prime_reads"]:
        out.append(f"{FILE} changes what Prime reads ({_diff(base['prime_reads'], here['prime_reads'])}) under the same test id "
                   f"{base['test_id']!r}. The result would mix two versions of Prime. Set a new test id; that restarts the test, so ask Juniper.")
    return out


def base_file(repo: Path, base: str) -> Optional[dict[str, Any]]:
    """The file at the merge base; None when it did not exist there. Raises when the base can not be read."""
    def git(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)

    mb = git("merge-base", "HEAD", base)
    if mb.returncode:
        raise RuntimeError(f"no merge base with {base}: {mb.stderr.strip()}")
    if not git("ls-tree", "--name-only", mb.stdout.strip(), "--", FILE).stdout.strip():
        return None
    got = git("show", f"{mb.stdout.strip()}:{FILE}")
    if got.returncode:
        raise RuntimeError(got.stderr.strip())
    return json.loads(got.stdout)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="origin/main")
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    path = REPO_ROOT / FILE
    here = json.loads(path.read_text())
    reads = reads_now()
    if a.write:
        path.write_text(json.dumps({**here, "prime_reads": reads}, indent=2) + "\n")
        print(f"wrote {FILE}: {len(reads)} names")
        return 0
    try:
        base = base_file(REPO_ROOT, a.base)
    except RuntimeError as exc:
        print(f"could not check: {exc}", file=sys.stderr)
        return 2
    found = problems(here, base, reads, ids_now())
    for line in found:
        print(f"FAIL {line}")
    if not found:
        print(f"ok: test {here['test_id']}, open={here['open']}, Prime reads {len(reads)} named things")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
