"""In-repo HTTP callers of the model gateway must send X-Orion-Caller (issue #4260).

Leased evals get the header from orion.evals.leased_llm. Direct gateway callers are the
files scripts/check_leased_lane_callers.py already classifies as GATEWAY_CALLERS, plus
analysis scripts that post to the door. A new leased-lane gateway caller fails this
check until it names the header, or is listed as making no HTTP model call.

Request-level proof lives next to the callers: leased_llm and model-replay mock the
transport and read the header off the request; memory_supersede_pass does the same.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_leased_lane_callers as leased_gate  # noqa: E402

sys.path.insert(0, str(REPO))
from orion.evals.leased_llm import caller_name_from_holder  # noqa: E402

_caller_names_spec = importlib.util.spec_from_file_location(
    "gateway_caller_names", REPO / "services/orion-llm-gateway/app/caller_names.py")
caller_names = importlib.util.module_from_spec(_caller_names_spec)
_caller_names_spec.loader.exec_module(caller_names)

# These GATEWAY_CALLERS entries do not POST a model call to the gateway door.
NO_GATEWAY_HTTP = frozenset({
    "scripts/probe_fcc_spawn_timing.py",
    "scripts/probe_fcc_warm_pool.py",
    "services/orion-lapilli-host/evals/claude_requests.py",
    "services/orion-lapilli-host/evals/lane_requests.py",
    "services/orion-vllm-host/evals/check_deep_protocol.py",
})

# The HTTP client lives here; the header is stamped by the helper the runner passes in.
HEADER_FROM = {
    "orion/evals/model_replay/agent_loop.py": "orion/evals/model_replay/pool_hold.py",
}

# Helpers that must put the header on the request they build.
HELPERS = (
    "orion/evals/leased_llm.py",
    "orion/evals/model_replay/pool_hold.py",
)

# Analysis scripts that already named themselves before this slice. They sit under
# scripts/, which the leased-lane gate covers, but some never matched its model-call
# regex. Keep them on the scan so a rename cannot drop the header in silence.
ANALYSIS_CALLERS = (
    "scripts/analysis/answer_first_test.py",
    "scripts/analysis/benchmark_understanding_prompt.py",
    "scripts/analysis/compare_understanding_with_self.py",
    "scripts/analysis/eval_personality_naming_grounding.py",
    "scripts/analysis/replay_expecting.py",
    "scripts/analysis/replay_self_predicts_choices.py",
    "scripts/analysis/replay_was_that_me.py",
    "scripts/analysis/wonder_practice.py",
)

# These POST through scripts/core_page_dry_run.call_gateway. The leased-lane
# classifier misses them because the inference path lives in the helper.
HELPER_GATEWAY_CALLERS = (
    "orion/memory/pages/evals/juniper_facts.py",
    "orion/memory/pages/evals/origin_qa.py",
)


def _has_caller_header(rel: str) -> bool:
    text = (REPO / rel).read_text(encoding="utf-8")
    return "X-Orion-Caller" in text or "CALLER_HEADER" in text


def _direct_gateway_files() -> list[str]:
    files = []
    for rel in sorted(leased_gate.GATEWAY_CALLERS):
        if rel in NO_GATEWAY_HTTP:
            continue
        files.append(HEADER_FROM.get(rel, rel))
    files.extend(HELPERS)
    files.extend(ANALYSIS_CALLERS)
    files.extend(HELPER_GATEWAY_CALLERS)
    # Unique, stable order.
    seen: set[str] = set()
    out: list[str] = []
    for rel in files:
        if rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def test_direct_http_gateway_callers_send_x_orion_caller():
    missing = [rel for rel in _direct_gateway_files() if not _has_caller_header(rel)]
    assert missing == [], f"these gateway callers omit X-Orion-Caller: {missing}"


def test_leased_lane_gateway_inventory_is_the_scan():
    """A new GATEWAY_CALLERS file must either send the header or be listed as no HTTP."""
    unclassified = []
    for rel, reason in leased_gate.GATEWAY_CALLERS.items():
        if rel in NO_GATEWAY_HTTP or rel in HEADER_FROM:
            continue
        if not _has_caller_header(rel):
            unclassified.append(f"{rel} ({reason})")
    assert unclassified == [], (
        "GATEWAY_CALLERS files that POST to the door must send X-Orion-Caller, "
        f"or be listed in NO_GATEWAY_HTTP / HEADER_FROM: {unclassified}"
    )


def test_repo_operator_holders_do_not_collide_with_service_caller_names():
    """A holder like operator:orion-hub would clean to a refused caller name.

    Current in-repo operator:<eval> holders survive the cleaner. Live pool holders
    were checked the same way on 2026-12-31 and also survived; this test locks the
    repo list so a new colliding holder fails CI.
    """
    import os
    import re

    holder_re = re.compile(r"(?<![\w-])operator:([A-Za-z0-9][A-Za-z0-9_.:-]{0,63})")
    skip_parts = {"tests", "docs", "graphify-out", ".git", "node_modules", "__pycache__"}
    holders: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in skip_parts and not d.startswith(".")]
        for name in filenames:
            if not name.endswith((".py", ".sh")):
                continue
            path = Path(dirpath) / name
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            holders.update(f"operator:{m}" for m in holder_re.findall(text))

    collisions = []
    for holder in sorted(holders):
        cleaned = caller_name_from_holder(holder)
        if caller_names.caller_name_collides(cleaned):
            collisions.append(f"{holder} -> {cleaned}")
    assert holders, "expected to find operator:<eval> holders in the repo"
    assert collisions == [], f"operator holders clean to refused caller names: {collisions}"


def test_repo_caller_name_literals_do_not_collide_with_service_names():
    import os
    import re

    header_re = re.compile(
        r"""X-Orion-Caller["']?\s*[:=]\s*["']([A-Za-z0-9][A-Za-z0-9._-]{0,63})["']"""
    )
    caller_const_re = re.compile(r"""^CALLER\s*=\s*["']([A-Za-z0-9][A-Za-z0-9._-]{0,63})["']""", re.M)
    skip_parts = {"tests", "docs", "graphify-out", ".git", "node_modules", "__pycache__"}
    names: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in skip_parts and not d.startswith(".")]
        for name in filenames:
            if not name.endswith((".py", ".sh")):
                continue
            path = Path(dirpath) / name
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            names.update(header_re.findall(text))
            if "X-Orion-Caller" in text:
                names.update(caller_const_re.findall(text))
    collisions = [n for n in sorted(names) if caller_names.caller_name_collides(n)]
    assert names, "expected to find X-Orion-Caller literals in the repo"
    assert collisions == [], f"caller names match a service: {collisions}"


def test_core_page_call_gateway_puts_the_caller_on_the_request(monkeypatch):
    import importlib.util

    import httpx

    spec = importlib.util.spec_from_file_location(
        "core_page_dry_run", REPO / "scripts" / "core_page_dry_run.py")
    dry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dry)

    seen = {}

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen["headers"] = kwargs.get("headers") or {}

        class _Resp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "ok"}}], "model": "m"}

        return _Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    dry.call_gateway("http://gw", "memory_distill", "hi", max_tokens=8, timeout=5)
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["headers"]["X-Orion-Caller"] == "core-page-dry-run"
    dry.call_gateway("http://gw", "memory_distill", "hi", max_tokens=8, timeout=5,
                     headers={"X-Orion-Caller": "juniper-facts-eval"})
    assert seen["headers"]["X-Orion-Caller"] == "juniper-facts-eval"
