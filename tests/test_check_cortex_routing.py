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


@pytest.mark.parametrize("src", [
    "import asyncio\nasync def go():\n    await asyncio.create_subprocess_exec('claude', '-p')\n",
    "import subprocess\ndef go(s):\n    subprocess.run([s.claude_bin, '-p'])\n",
    "import subprocess as sp\ndef go():\n    sp.run(['claude', '-p'])\n",
    "from subprocess import Popen\ndef go():\n    Popen(['/usr/local/bin/claude', '-p'])\n",
    "import asyncio\nasync def go():\n    await asyncio.create_subprocess_shell('claude -p hi')\n",
    "import asyncio\nasync def go(m):\n    argv = m.build_claude_argv(x=1)\n    await asyncio.create_subprocess_exec(*argv)\n",
    "import anthropic\n",
])
def test_claude_rail_shapes(src):
    assert "claude" in gate.scan_source("x.py", src).rails


@pytest.mark.parametrize("src", [
    "NAME = 'claude'\n",  # naming claude without starting a process
    "import subprocess\nPROVIDER = 'claude'\ndef go():\n    subprocess.run(['git', 'status'])\n",  # a label next to an unrelated spawn
    "ROUTE = '/goals/completion'\n",  # a route that merely ends in /completion
    "import subprocess\ndef go(a):\n    subprocess.run(['git'])\n    cmd_claude_grants_set(a)\n",  # a claude-named helper that builds no argv
    "if env.kind == 'legacy.message':\n    pass\n",  # the bus's generic kind
])
def test_not_a_model_call(src):
    assert gate.scan_source("x.py", src).rails == {}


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


def _entry(status="unreviewed", rails=("bus_gateway",), reason="why", ref="#1"):
    entry = {"rails": list(rails), "status": status, "reason": reason}
    if status == "decided" and ref is not None:
        entry["ref"] = ref
    return entry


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


def test_existing_entry_gaining_a_rail_must_be_decided(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT + "U = '/v1/chat/completions'\n"})
    base = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed")}}
    still = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed", rails=("bus_gateway", "http_model"))}}
    assert any("adds rail(s) ['http_model']" in f for f in _run(root, still, base=base).failures)
    decided = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("decided", rails=("bus_gateway", "http_model"))}}
    res = _run(root, decided, base=base)
    assert res.failures == [] and "new rail http_model" in res.new_decided[0]


def test_turning_decided_is_shown_to_the_reviewer(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT})
    base = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("unreviewed")}}
    now = {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("decided", reason="latency")}}
    res = _run(root, now, base=base)
    assert res.failures == [] and "now decided" in res.new_decided[0]


def test_unparsable_file_fails(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": "def broken(:\n    kind='llm.chat.request'\n"})
    assert any("cannot be parsed" in f for f in _run(root, {"zones": {}, "bypass": {}}).failures)


def _git(root, *args):
    import subprocess
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin", "HOME": str(root)})


def test_load_base_registry_seeding_then_real_base(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "base")
    # registry absent at the merge base: seeding
    base, note = gate.load_base_registry(tmp_path, "main")
    assert base == gate.SEEDING and "seeding" in note
    # registry present at the merge base: a real mapping
    reg = tmp_path / gate.REGISTRY
    reg.parent.mkdir(parents=True)
    reg.write_text("zones: {}\nbypass:\n  x.py: {rails: [claude], status: decided, reason: r}\n")
    _git(tmp_path, "add", gate.REGISTRY)
    _git(tmp_path, "commit", "-q", "-m", "registry")
    base, _ = gate.load_base_registry(tmp_path, "main")
    assert isinstance(base, dict) and "x.py" in base["bypass"]
    # no such ref: no base at all (the caller decides whether that fails)
    base, note = gate.load_base_registry(tmp_path, "nope/missing")
    assert base is None and "no merge base" in note


def test_decided_entry_needs_a_ref_that_resolves(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT, "docs/why.md": "decided"})
    def failures(ref):
        return _run(root, {"zones": {}, "bypass": {"services/orion-a/app/t.py": _entry("decided", ref=ref)}}).failures
    assert any("needs a ref" in f for f in failures(None))
    assert any("neither '#N' nor a path" in f for f in failures("docs/missing.md"))
    assert any("neither '#N' nor a path" in f for f in failures("issue 12"))
    assert failures("#4140") == []
    assert failures("docs/why.md#section") == []


def _cli_repo(tmp_path: Path) -> Path:
    """A git repo whose main branch already has the registry (the state after this PR merges)."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _tree(tmp_path, {"services/orion-old/app/t.py": DIRECT,
                     gate.REGISTRY: "zones: {}\nbypass:\n  services/orion-old/app/t.py: "
                                    "{rails: [bus_gateway], status: unreviewed, reason: old}\n"})
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "feat/new-caller")
    return tmp_path


def test_cli_goes_red_on_a_new_unreviewed_bypass_against_a_real_base(tmp_path, capsys):
    """End to end, as CI runs it: main(--require-base) with a real merge base, not the seeding path."""
    root = _cli_repo(tmp_path)
    assert gate.main(["--root", str(root), "--base", "main", "--require-base"]) == 0
    assert "seeding" not in capsys.readouterr().out
    _tree(root, {"services/orion-new/app/thinker.py": DIRECT})
    reg = root / gate.REGISTRY
    reg.write_text(reg.read_text() + "  services/orion-new/app/thinker.py: "
                   "{rails: [bus_gateway], status: unreviewed, reason: new}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "new caller")
    assert gate.main(["--root", str(root), "--base", "main", "--require-base"]) == 1
    out = capsys.readouterr().out
    assert "NEW bypass entry" in out and "seeding" not in out
    # the same entry, decided with a ref, passes and is printed for the reviewer
    reg.write_text(reg.read_text().replace("status: unreviewed, reason: new}",
                                           "status: decided, reason: new, ref: '#9'}"))
    assert gate.main(["--root", str(root), "--base", "main", "--require-base"]) == 0
    assert "services/orion-new/app/thinker.py [bus_gateway, ref #9]" in capsys.readouterr().out


def test_cli_without_a_merge_base_fails_under_require_base(tmp_path, capsys):
    root = _cli_repo(tmp_path)
    assert gate.main(["--root", str(root), "--base", "nope/missing", "--require-base"]) == 1
    assert "cannot check new entries" in capsys.readouterr().out


def test_new_or_widened_zone_needs_a_ref_and_is_printed(tmp_path):
    root = _tree(tmp_path, {"services/orion-a/app/t.py": DIRECT, "services/orion-b/app/u.py": DIRECT})
    base = {"zones": {"services/orion-b": "the rail"}, "bypass": {"services/orion-a/app/t.py": _entry()}}
    # widening: a whole service directory added as a zone with no ref fails, though it hides the call
    wide = {"zones": {"services/orion-b": "the rail", "services/orion-a": "trust me"}, "bypass": {}}
    assert any("NEW zone" in f and "services/orion-a" in f for f in _run(root, wide, base=base).failures)
    ok = {"zones": {"services/orion-b": "the rail", "services/orion-a": {"reason": "model server", "ref": "#7"}},
          "bypass": {}}
    res = _run(root, ok, base=base)
    assert res.failures == []
    assert any(d.startswith("zone services/orion-a [new zone, ref #7]") for d in res.new_decided)
    # a zone already at the merge base needs nothing new
    assert _run(root, base, base=base).failures == []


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
