"""Tests for scripts/check_cortex_routing.py (the cortex routing gate)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_cortex_routing as gate  # noqa: E402


# --- detectors -------------------------------------------------------------------------------

def test_bus_gateway_kind_and_reply_fstring_are_detected():
    src = (
        "def call(bus, corr):\n"
        "    reply = f'orion:exec:result:LLMGatewayService:{corr}'\n"
        "    return BaseEnvelope(kind='llm.chat.request', reply_to=reply)\n"
    )
    scan = gate.scan_source("x.py", src)
    assert sorted(scan.rails) == ["bus_gateway"]
    assert len(scan.rails["bus_gateway"]) == 2


def test_legacy_chat_request_kind_counts():
    scan = gate.scan_source("x.py", "env = Env(kind='chat.request.v1')\n")
    assert "bus_gateway" in scan.rails


def test_docstrings_comments_and_catalog_names_are_not_calls():
    src = (
        '"""We used to send kind "llm.chat.request" and POST /v1/chat/completions."""\n'
        "# kind='llm.chat.request'\n"
        "CHANNELS = ['orion:exec:result:LLMGatewayService', 'orion:exec:request:LLMGatewayService']\n"
        "def f():\n"
        '    """llm.chat.request"""\n'
        "    return Field('', description='native llama.cpp /completion path')\n"
    )
    assert gate.scan_source("x.py", src).rails == {}


def test_http_model_paths_and_clients():
    assert "http_model" in gate.scan_source("x.py", "url = base + '/v1/chat/completions'\n").rails
    assert "http_model" in gate.scan_source("x.py", "url = f'{base}/completion'\n").rails
    assert "http_model" in gate.scan_source("x.py", "c = AsyncOpenAI(base_url=u)\n").rails
    # a longer path that merely starts with an inference path is not one
    assert gate.scan_source("x.py", "u = '/v1/messages/count_tokens'\n").rails == {}


def test_claude_spawn_and_sdk():
    spawn = "import asyncio\nasync def go():\n    await asyncio.create_subprocess_exec('claude', '-p')\n"
    assert "claude" in gate.scan_source("x.py", spawn).rails
    by_setting = "import subprocess\ndef go(s):\n    subprocess.run([s.claude_bin, '-p'])\n"
    assert "claude" in gate.scan_source("x.py", by_setting).rails
    assert "claude" in gate.scan_source("x.py", "import anthropic\n").rails
    # naming claude without starting a process is not a call
    assert gate.scan_source("x.py", "NAME = 'claude'\n").rails == {}


def test_cortex_use_is_recorded():
    src = "from orion.schemas.cortex.contracts import CortexClientRequest\nCH = 'orion:cortex:request'\n"
    scan = gate.scan_source("x.py", src)
    assert scan.rails == {}
    assert scan.cortex


# --- the gate on a planted tree --------------------------------------------------------------

DIRECT = "def f():\n    return Env(kind='llm.chat.request')\n"


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def _run(root: Path, registry: dict, base=gate.SEEDING) -> gate.Result:
    scans = gate.scan_repo(root, registry.get("zones") or {})
    return gate.evaluate(registry, scans, base_registry=base, root=root)


def _entry(status="unreviewed", rails=("bus_gateway",), reason="why"):
    return {"rails": list(rails), "status": status, "reason": reason}


def test_unregistered_direct_call_fails(tmp_path):
    root = _tree(tmp_path, {"services/orion-new/app/thinker.py": DIRECT})
    res = _run(root, {"zones": {}, "bypass": {}})
    assert len(res.failures) == 1
    assert "services/orion-new/app/thinker.py" in res.failures[0]
    assert "no bypass entry" in res.failures[0]


def test_registered_direct_call_passes(tmp_path):
    root = _tree(tmp_path, {"services/orion-old/app/thinker.py": DIRECT})
    res = _run(root, {"zones": {}, "bypass": {"services/orion-old/app/thinker.py": _entry()}})
    assert res.failures == []


def test_tests_and_evals_are_not_scanned(tmp_path):
    root = _tree(tmp_path, {
        "services/orion-x/tests/test_a.py": DIRECT,
        "services/orion-x/evals/run_a.py": DIRECT,
        "services/orion-x/app/test_b.py": DIRECT,
    })
    assert _run(root, {"zones": {}, "bypass": {}}).failures == []


def test_zone_is_not_scanned_and_entry_inside_zone_fails(tmp_path):
    root = _tree(tmp_path, {"services/orion-cortex-exec/app/clients.py": DIRECT})
    zones = {"services/orion-cortex-exec": "the rail"}
    assert _run(root, {"zones": zones, "bypass": {}}).failures == []
    res = _run(root, {"zones": zones, "bypass": {"services/orion-cortex-exec/app/clients.py": _entry()}})
    assert any("inside zone" in f for f in res.failures)


def test_stale_zone_fails(tmp_path):
    root = _tree(tmp_path, {"orion/a.py": "x = 1\n"})
    res = _run(root, {"zones": {"services/orion-gone": "was a server"}, "bypass": {}})
    assert any("stale zone" in f for f in res.failures)


def test_stale_entry_fails_when_file_gone_or_moved_to_cortex(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/now_cortex.py": "CH = 'orion:cortex:request'\n"})
    res = _run(root, {"zones": {}, "bypass": {
        "services/orion-a/app/now_cortex.py": _entry(),
        "services/orion-a/app/deleted.py": _entry(),
    }})
    text = "\n".join(res.failures)
    assert "no longer calls a model directly" in text
    assert "file is gone" in text


def test_rail_mismatch_fails(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT + "U = '/v1/chat/completions'\n"})
    res = _run(root, {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry()}})
    assert any("a new rail is a new decision" in f for f in res.failures)


def test_entry_needs_status_reason_and_known_rails(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    res = _run(root, {"zones": {}, "bypass": {"services/orion-a/app/t.py": {"rails": ["bus_gateway"], "status": "maybe"}}})
    text = "\n".join(res.failures)
    assert "status must be one of" in text
    assert "no reason" in text


def test_new_unreviewed_entry_fails_against_base(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    res = _run(root, {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed")}},
               base={"zones": {}, "bypass": {}})
    assert any("NEW bypass entry" in f for f in res.failures)


def test_new_decided_entry_passes_and_is_listed_for_review(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    res = _run(root, {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("decided", reason="latency")}},
               base={"zones": {}, "bypass": {}})
    assert res.failures == []
    assert res.new_decided and "latency" in res.new_decided[0]


def test_existing_unreviewed_entry_passes_against_base(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    reg = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed")}}
    assert _run(root, reg, base=reg).failures == []


def test_decided_cannot_go_back_to_unreviewed(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    base = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("decided")}}
    now = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed")}}
    assert any("cannot go back" in f for f in _run(root, now, base=base).failures)


# --- the real repo ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    registry = gate.load_registry_text((REPO / gate.REGISTRY).read_text(encoding="utf-8"))
    return registry, gate.scan_repo(REPO, registry["zones"])


def test_real_registry_is_green_on_this_tree(real):
    registry, scans = real
    res = gate.evaluate(registry, scans, base_registry=gate.SEEDING, root=REPO)
    assert res.failures == []


def test_real_tree_still_sees_a_known_direct_caller(real):
    """Guards against a scanner that silently stops seeing anything (an all-green gate)."""
    _, scans = real
    assert "bus_gateway" in scans["services/orion-recall/app/lived_rewrite.py"].rails
    assert "claude" in scans["orion/harness/fcc_motor.py"].rails
