"""Repo-level test defaults.

The self-monitor act gate (orion/self_monitor/gate.py) is ON by default and reads the live organ
state from Redis ORION_BUS_URL. A unit test must never let live state decide what a worker admits,
so it is off here; gate tests build ActGate directly with an injected view.
"""
import os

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
