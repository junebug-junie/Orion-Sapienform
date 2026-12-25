"""A new push to a pull request cancels that pull request's older runs, and nothing cancels a run on main.

The account may run a fixed number of CI jobs at once. On 2026-12-25 there were 281 runs waiting, some for commits
that had already been replaced, because 104 workflows had no such rule.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parents[1] / ".github" / "workflows").glob("*.y*ml"))
GROUP = "${{ github.workflow }}-${{ github.event.pull_request.number || github.run_id }}"
CANCEL = "${{ github.event_name == 'pull_request' }}"


def _problem(doc: dict) -> str | None:
    events = doc.get("on", doc.get(True))  # YAML reads a bare `on` as true
    events = {events} if isinstance(events, str) else set(events or ())
    if "pull_request" not in events:
        return None
    rule = doc.get("concurrency")
    if not isinstance(rule, dict):
        return "has no concurrency rule"
    if "github.event.pull_request.number" not in str(rule.get("group")):
        return "does not group its runs by pull request"
    if events == {"pull_request"}:
        return None if rule.get("cancel-in-progress") in (True, CANCEL) else "does not cancel the older run"
    # It also runs on main (or by hand): each run needs its own group, because GitHub
    # drops a waiting run when another joins its group, even with cancel-in-progress off.
    if rule.get("group") != GROUP or rule.get("cancel-in-progress") != CANCEL:
        return f"needs group {GROUP} and cancel-in-progress {CANCEL}, so a run on main is never cancelled"
    return None


def test_every_pull_request_workflow_cancels_only_its_own_older_runs() -> None:
    docs = {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in WORKFLOWS}
    assert len(docs) > 100
    assert {name: why for name, doc in docs.items() if (why := _problem(doc))} == {}


@pytest.mark.parametrize(("doc", "why"), [
    ({True: {"pull_request": None}}, "has no concurrency rule"),
    ({True: ["pull_request"], "concurrency": {"group": "all", "cancel-in-progress": True}}, "by pull request"),
    ({True: {"pull_request": None, "push": None}, "concurrency": {"group": GROUP, "cancel-in-progress": True}},
     "never cancelled"),
    ({True: {"pull_request": None}, "concurrency": {"group": GROUP, "cancel-in-progress": False}}, "does not cancel"),
])
def test_a_broken_rule_is_named(doc: dict, why: str) -> None:
    assert why in (_problem(doc) or "")
