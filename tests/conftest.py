"""Repo-level test defaults.

The self-monitor act gate (orion/self_monitor/gate.py) is ON by default and reads the live organ
state from Redis ORION_BUS_URL. A unit test must never let live state decide what a worker admits,
so it is off here; gate tests build ActGate directly with an injected view.
"""
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

os.environ["SELF_MONITOR_ACT_GATE_ENABLED"] = "false"
# Issue #4546: recall's production default reads the live self ledgers. A unit test
# must not open that directory. Tests that need a ledger set their own tmp path.
os.environ["RECALL_SELF_LEDGER_DIR"] = "/nonexistent/orion-recall-self-ledgers"
# The deploy scripts refuse inside a Claude session that did not ask Juniper
# (scripts/hooks/deploy_permission_gate.py). Tests run them against fake repos, so a test run
# started by Claude must look the same as one in CI. The gate's own tests set it back.
os.environ.pop("CLAUDECODE", None)
os.environ.pop("ORION_DEPLOY_ASK", None)
os.environ.pop("CLAUDE_CONFIG_DIR", None)                # the tests give the scripts their own HOME
os.environ["ORION_POST_PULL_PERMISSION_HOOK"] = "0"      # a test deploy run must not write the real ~/.claude

# The two tests that run Prime's whole loop over several services take minutes to run again and may fail once in many runs. Each failure
# leaves its full text in a file, whatever --tb or --show-capture say, so that it can be read later (Orion's review of PR #5927).
KEEPS_ITS_FAILURES = {"test_prime_investigation_loop_postgres.py", "test_prime_closed_loop_postgres.py"}


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.failed and item.path.name in KEEPS_ITS_FAILURES:
        try:
            keep_failure(item, call, report)
        except Exception as exc:  # noqa: BLE001 -- keeping the text never hides the failure itself
            report.sections.append(("failure not kept", f"{type(exc).__name__}: {exc}"))
    return report


def keep_failure(item, call, report) -> Path:
    """The traceback with every local, the log and the output, and how loaded the machine was."""
    folder = Path(os.environ.get("ORION_TEST_FAILURES_DIR") or Path(tempfile.gettempdir()) / f"orion-test-failures-{os.getuid()}")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    at = datetime.now(timezone.utc)
    kept = folder / f"{item.path.stem}-{report.when}-{at:%Y%m%dT%H%M%S}-{os.getpid()}-{uuid4().hex[:6]}.txt"
    said = str(call.excinfo.getrepr(style="long", showlocals=True, truncate_locals=False))
    kept.write_text("\n".join([f"{item.nodeid} ({report.when}) failed at {at.isoformat()} after {call.duration:.1f} s", f"command: {' '.join(sys.argv)}",
                               f"load: {os.getloadavg()} on {os.cpu_count()} CPUs", said, *(f"--- {name}\n{text}" for name, text in report.sections)]),
                    encoding="utf-8", errors="backslashreplace")
    report.sections.append(("failure kept", str(kept)))
    return kept
