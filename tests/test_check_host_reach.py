"""Tests for scripts/check_host_reach.py (safe-sandbox spec D2): the gate runs the door's own rule."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import check_host_reach as gate  # noqa: E402

DECIDED = {"status": "decided", "why": "kept on purpose", "ref": "#4360", "decided_by": "Juniper",
           "decided_on": "2026-12-03"}
UNREVIEWED = {"status": "unreviewed", "why": "found by the seed"}
KEY = "services/orion-fixture/docker-compose.yml:app"


def _repo(tmp_path: Path, services: dict, env_example: str = "", registry: dict | None = None) -> Path:
    """A tiny repo: the real door + converter, one compose file, a registry."""
    app = tmp_path / gate.DOOR_APP
    app.mkdir(parents=True)
    for name in ("door.py", "compose_reach.py"):
        shutil.copy(REPO / gate.DOOR_APP / name, app / name)
    svc = tmp_path / "services" / "orion-fixture"
    svc.mkdir(parents=True)
    (svc / "docker-compose.yml").write_text(yaml.safe_dump({"services": services}), encoding="utf-8")
    (svc / ".env_example").write_text(env_example, encoding="utf-8")
    (tmp_path / gate.REGISTRY).parent.mkdir(parents=True, exist_ok=True)
    reg = registry if registry is not None else {"services": {}}
    (tmp_path / gate.REGISTRY).write_text(yaml.safe_dump(reg), encoding="utf-8")
    return tmp_path


def _run(root: Path, *, registry: dict | None = None, spawns: dict | None = None, dsn_files=None,
         base_registry=gate.SEEDING, base_dsn=None, ceiling: int = 0):
    raw = registry if registry is not None else yaml.safe_load((root / gate.REGISTRY).read_text())
    reg = gate.load_registry_text(yaml.safe_dump(raw))
    if not isinstance((reg.get("unreviewed_ceiling") or {}).get("count"), int):
        reg["unreviewed_ceiling"] = {"count": gate.count_unreviewed(reg)}
    if not reg["superuser_dsn_ceiling"]:
        reg["superuser_dsn_ceiling"] = {"count": ceiling, **{k: v for k, v in DECIDED.items() if k != "status"}}
    found = gate.census(root)
    return gate.evaluate(reg, found, spawns or {}, list(dsn_files or []), base_registry=base_registry,
                         base_dsn_files=base_dsn, root=root), found


def test_the_real_repo_passes_the_gate() -> None:
    assert gate.main(["--root", str(REPO)]) == 0


def test_a_new_privileged_service_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "privileged": True}})
    res, _ = _run(root)
    assert any(KEY in f and "(privileged)" in f and "no entry" in f for f in res.failures), res.failures


def test_a_writable_code_bind_fails_and_ro_passes(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["/mnt/scripts/Orion-Sapienform/orion:/app/orion"]}})
    res, _ = _run(root)
    assert any("writable:/mnt/scripts/Orion-Sapienform/orion" in f for f in res.failures), res.failures
    root2 = _repo(tmp_path / "ro", {"app": {"image": "x",
                                            "volumes": ["/mnt/scripts/Orion-Sapienform/orion:/app/orion:ro"]}})
    res2, found = _run(root2)
    assert res2.failures == [] and found[0].reasons == []


def test_relative_binds_resolve_against_the_host_repo_path(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["./app:/app/app"]}})
    _, found = _run(root)
    assert found[0].reasons == ["writable:/mnt/scripts/Orion-Sapienform/services/orion-fixture/app"]


def test_every_reason_is_listed_not_only_the_first(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "privileged": True, "network_mode": "host",
                                    "volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}})
    _, found = _run(root)
    assert found[0].reasons == ["privileged", "network_host", "socket:/var/run/docker.sock"]


def test_a_registered_reason_passes_and_a_different_reason_fails(tmp_path: Path) -> None:
    reg = {"services": {KEY: {"network_host": UNREVIEWED}}}
    root = _repo(tmp_path, {"app": {"image": "x", "network_mode": "host"}}, registry=reg)
    assert _run(root)[0].failures == []
    root2 = _repo(tmp_path / "b", {"app": {"image": "x", "pid": "host"}}, registry=reg)
    fails = _run(root2)[0].failures
    assert any("(pid_host)" in f for f in fails) and any("[network_host]: stale entry" in f for f in fails), fails


def test_a_stale_entry_fails_when_the_service_is_gone(tmp_path: Path) -> None:
    reg = {"services": {"services/orion-fixture/docker-compose.yml:gone": {"privileged": UNREVIEWED}}}
    root = _repo(tmp_path, {"app": {"image": "x"}}, registry=reg)
    assert any("service is gone" in f for f in _run(root)[0].failures)


def test_a_variable_with_no_default_fails_and_env_example_fills_it(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["${DATA_DIR}:/data"]}})
    assert any("no value and no default" in f for f in _run(root)[0].failures)
    root2 = _repo(tmp_path / "b", {"app": {"image": "x", "volumes": ["${DATA_DIR}:/data:ro"]}},
                  env_example="DATA_DIR=/var/lib/orion-fixture\n")
    assert _run(root2)[0].failures == []


def test_an_unparsed_bind_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["data/x:/data"]}})
    assert any("volume not parsed" in f for f in _run(root)[0].failures)


def test_extends_inherits_the_base_service(tmp_path: Path) -> None:
    services = {"base": {"image": "x", "volumes": ["/var/run/docker.sock:/var/run/docker.sock"]},
                "lane": {"extends": {"service": "base"}, "environment": {"LANE": "chat"}}}
    root = _repo(tmp_path, services)
    found = {s.key.rsplit(":", 1)[1]: s.reasons for s in _run(root)[1]}
    assert found["lane"] == ["socket:/var/run/docker.sock"]


def test_override_and_reset_tags_are_read(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x"}})
    compose = root / "services/orion-fixture/docker-compose.yml"
    compose.write_text("services:\n  base:\n    image: x\n    privileged: true\n    ports: ['1:1']\n"
                       "  lane:\n    extends: {service: base}\n    ports: !override []\n    privileged: !reset null\n",
                       encoding="utf-8")
    found = {s.key.rsplit(":", 1)[1]: s for s in _run(root)[1]}
    assert found["base"].reasons == ["privileged"] and found["lane"].reasons == [] and not found["lane"].error


def test_rule3_socket_plus_claude_spawn_fails_without_an_entry(tmp_path: Path) -> None:
    reg = {"services": {KEY: {"socket:/var/run/docker.sock": UNREVIEWED}}}
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}},
                 registry=reg)
    spawns = {KEY: ["services/orion-fixture/app/run.py L3 starts a process whose command is claude"]}
    assert any("starts claude" in f for f in _run(root, spawns=spawns)[0].failures)
    reg_ok = {**reg, "claude_with_socket": {KEY: DECIDED}}
    assert _run(root, registry=reg_ok, spawns=spawns)[0].failures == []
    # The spawn goes away: the exception is stale.
    fails = _run(root, registry=reg_ok, spawns={})[0].failures
    assert any("claude_with_socket" in f and "stale" in f for f in fails), fails


def test_spawn_finder_follows_orion_imports(tmp_path: Path) -> None:
    (tmp_path / "orion" / "harness").mkdir(parents=True)
    (tmp_path / "orion" / "__init__.py").write_text("")
    (tmp_path / "orion" / "harness" / "__init__.py").write_text("")
    (tmp_path / "orion" / "harness" / "motor.py").write_text(
        "import subprocess\n\ndef go():\n    subprocess.run(['claude', '-p', 'hi'])\n")
    app = tmp_path / "services" / "orion-x" / "app"
    app.mkdir(parents=True)
    (app / "main.py").write_text("from orion.harness import motor\n")
    found = gate.SpawnFinder(tmp_path).service("services/orion-x")
    assert found and found[0].startswith("orion/harness/motor.py")
    (app / "main.py").write_text("import json\n")
    assert gate.SpawnFinder(tmp_path).service("services/orion-x") == []


def test_rule4_superuser_dsn_ceiling(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x"}})
    base = {"services/a/.env_example", "services/b/.env_example"}
    over = _run(root, dsn_files=sorted(base | {"services/c/.env_example"}), base_dsn=base, ceiling=2)[0].failures
    assert any("services/c/.env_example" in f and "own role (D1)" in f for f in over), over
    assert _run(root, dsn_files=sorted(base), base_dsn=base, ceiling=2)[0].failures == []
    under = _run(root, dsn_files=["services/a/.env_example"], base_dsn=base, ceiling=2)[0]
    assert under.failures == [] and any("Lower the count to 1" in n for n in under.notes), under


def test_rule4_counts_real_files(tmp_path: Path) -> None:
    (tmp_path / "services" / "a").mkdir(parents=True)
    (tmp_path / "services" / "a" / ".env_example").write_text("DSN=postgresql://postgres:pw@db/x\n")
    (tmp_path / "services" / "b").mkdir(parents=True)
    (tmp_path / "services" / "b" / ".env_example").write_text("DSN=postgresql://orion_readonly:pw@db/x\n")
    assert gate.superuser_dsn_files(tmp_path) == ["services/a/.env_example"]


def test_rule5_new_entries_must_be_decided(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "privileged": True}})
    base = {"services": {}, "claude_with_socket": {}, "superuser_dsn_ceiling": {"count": 0}}
    res = _run(root, registry={"services": {KEY: {"privileged": UNREVIEWED}}}, base_registry=base)[0]
    assert any("NEW entry" in f for f in res.failures), res.failures
    res = _run(root, registry={"services": {KEY: {"privileged": DECIDED}}}, base_registry=base)[0]
    assert res.failures == [] and any("[privileged] [new" in d for d in res.new_decided), res
    was = {"services": {KEY: {"privileged": DECIDED}}, "superuser_dsn_ceiling": {"count": 0}}
    res = _run(root, registry={"services": {KEY: {"privileged": UNREVIEWED}}}, base_registry=was)[0]
    assert any("cannot go back" in f for f in res.failures)


def test_a_decided_entry_needs_ref_who_and_when(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "privileged": True}})
    fails = _run(root, registry={"services": {KEY: {"privileged": {"status": "decided", "why": "x"}}}})[0].failures
    assert any("needs a ref" in f for f in fails) and any("decided_by" in f for f in fails), fails
    self_ref = {**DECIDED, "ref": gate.REGISTRY}
    fails = _run(root, registry={"services": {KEY: {"privileged": self_ref}}})[0].failures
    assert any("is this registry" in f for f in fails), fails


def test_seed_shows_d4_fixed() -> None:
    """D4 is built with D2: no privileged and no /root mount anywhere in the seed, and every service reads."""
    found = gate.census(REPO)
    reasons = [r for s in found for r in s.reasons]
    assert "privileged" not in reasons
    assert not [r for r in reasons if r.startswith("mount:/root")]
    assert [s.error for s in found if s.error] == []


def test_dropping_ro_on_a_host_path_is_a_new_reason(tmp_path: Path) -> None:
    """Review finding: host_reach says mount:/sys for :ro and writable alike; the gate must not."""
    reg = {"services": {KEY: {"mount:/sys": UNREVIEWED}}}
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["/sys:/host_sys:ro"]}}, registry=reg)
    assert _run(root)[0].failures == []
    root2 = _repo(tmp_path / "rw", {"app": {"image": "x", "volumes": ["/sys:/host_sys"]}}, registry=reg)
    fails = _run(root2)[0].failures
    assert any("(mount:/sys:rw)" in f for f in fails), fails


def test_adding_a_device_is_a_new_reason(tmp_path: Path) -> None:
    """Review finding: host_reach says only "devices"; the gate names each host path."""
    reg = {"services": {KEY: {"devices:/dev/ttyUSB0": UNREVIEWED}}}
    root = _repo(tmp_path, {"app": {"image": "x", "devices": ["/dev/ttyUSB0:/dev/ttyUSB0"]}}, registry=reg)
    assert _run(root)[0].failures == []
    root2 = _repo(tmp_path / "b", {"app": {"image": "x", "devices": ["/dev/ttyUSB0:/dev/ttyUSB0", "/dev/mem:/dev/mem"]}},
                  registry=reg)
    fails = _run(root2)[0].failures
    assert any("devices:/dev/mem,/dev/ttyUSB0" in f for f in fails), fails


def test_device_paths_resolve_from_env_example(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "devices": ["${SERIAL}:/dev/ttyACM0"]}},
                 env_example="SERIAL=/dev/serial/by-id/usb-x\n")
    assert _run(root)[1][0].reasons == ["devices:/dev/serial/by-id/usb-x"]


def test_a_string_false_privileged_is_false(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "privileged": "${PRIV:-false}"}})
    assert _run(root)[1][0].reasons == []


def test_unmodelled_compose_features_fail_loudly(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "secrets": ["token"]}})
    assert any("secrets: is not modelled" in f for f in _run(root)[0].failures)
    root2 = _repo(tmp_path / "b", {"app": {"image": "x", "network_mode": "service:other"}})
    assert any("not modelled" in f for f in _run(root2)[0].failures)


def test_raising_the_dsn_ceiling_needs_a_new_decision(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x"}})
    old = {"count": 1, "ref": "#1", "decided_by": "Juniper", "decided_on": "2026-12-01", "why": "seed"}
    base = {"services": {}, "superuser_dsn_ceiling": old}
    files = ["services/a/.env_example", "services/b/.env_example"]
    same = {"services": {}, "superuser_dsn_ceiling": {**old, "count": 2}}
    fails = _run(root, registry=same, base_registry=base, dsn_files=files, base_dsn=set(files[:1]))[0].failures
    assert any("without a new decision" in f for f in fails), fails
    new = {"services": {}, "superuser_dsn_ceiling": {**old, "count": 2, "ref": "#2", "decided_on": "2026-12-02"}}
    res = _run(root, registry=new, base_registry=base, dsn_files=files, base_dsn=set(files[:1]))[0]
    assert res.failures == [] and any("raised 1 -> 2" in d for d in res.new_decided)


def test_dsn_regex_catches_driver_and_short_forms(tmp_path: Path) -> None:
    for i, dsn in enumerate(("postgres://postgres:pw@db/x", "postgresql+asyncpg://postgres:pw@db/x")):
        d = tmp_path / "services" / f"s{i}"
        d.mkdir(parents=True)
        (d / ".env_example").write_text(f"DSN={dsn}\n")
    assert len(gate.superuser_dsn_files(tmp_path)) == 2


def test_a_read_only_memory_bind_is_a_reason(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"app": {"image": "x", "volumes": ["/mnt/postgres:/data:ro"]}})
    assert _run(root)[1][0].reasons == ["data:/mnt/postgres"]


def test_unreviewed_over_the_ceiling_fails(tmp_path: Path) -> None:
    reg = {"services": {KEY: {"network_host": UNREVIEWED}}, "unreviewed_ceiling": {"count": 0}}
    root = _repo(tmp_path, {"app": {"image": "x", "network_mode": "host"}}, registry=reg)
    fails = _run(root)[0].failures
    assert any("unreviewed" in f and "ceiling" in f for f in fails), fails


def test_raising_the_unreviewed_ceiling_fails(tmp_path: Path) -> None:
    reg = {"services": {KEY: {"network_host": UNREVIEWED}}, "unreviewed_ceiling": {"count": 2}}
    base = {"services": {KEY: {"network_host": UNREVIEWED}}, "unreviewed_ceiling": {"count": 1}}
    root = _repo(tmp_path, {"app": {"image": "x", "network_mode": "host"}}, registry=reg)
    fails = _run(root, base_registry=base)[0].failures
    assert any("raised" in f for f in fails), fails


def test_pinned_vectors_match_the_door() -> None:
    text = (REPO / gate.VECTORS).read_text(encoding="utf-8")
    assert gate.vector_problems(REPO, gate.load_vectors_text(text), None) == []


def test_a_weakened_vector_fails() -> None:
    text = "vectors:\n- {name: privileged, expect: privileged, inspect: {HostConfig: {Privileged: false}, Mounts: []}}\n"
    assert any("no longer reads" in p for p in gate.vector_problems(REPO, gate.load_vectors_text(text), None))
    kept = "vectors:\n- {name: other, expect: privileged, inspect: {HostConfig: {Privileged: true}, Mounts: []}}\n"
    assert any("was removed" in p for p in gate.vector_problems(REPO, gate.load_vectors_text(kept), {"privileged"}))


def test_seeding_stops_once_the_base_ref_has_the_registry(tmp_path: Path, monkeypatch) -> None:
    def fake_git(root, *args):
        if args[:2] == ("cat-file", "-e") and str(args[2]).startswith("BASE:"):
            return None
        if args[:2] == ("cat-file", "-e") and "commit" in str(args[2]):
            return ""
        if args[0] == "show" and str(args[1]).startswith("origin/main:"):
            return "services: {}\nunreviewed_ceiling: {count: 0}\n"
        return None

    monkeypatch.setattr(gate, "_git", fake_git)
    registry, note = gate.load_base_registry(tmp_path, "BASE", "origin/main")
    assert registry != gate.SEEDING and "compared with origin/main" in note
    assert registry["unreviewed_ceiling"]["count"] == 0


def test_hand_started_registry_key_is_not_stale():
    """External-compose / hand-started keys are not compose-stale; normal keys still are."""
    from pathlib import Path
    import check_host_reach as gate

    decided = {
        "status": "decided",
        "why": "home stick",
        "ref": "#4436",
        "decided_by": "Juniper",
        "decided_on": "2026-12-05",
    }
    hand_reg = {
        "unreviewed_ceiling": {"count": 0},
        "superuser_dsn_ceiling": {
            "count": 0, "why": "x", "ref": "#1",
            "decided_by": "Juniper", "decided_on": "2026-12-03",
        },
        "claude_with_socket": {},
        "services": {
            "hand_started:athena-zwave-js-ui": {"devices": dict(decided)},
        },
    }
    hand_res = gate.evaluate(
        hand_reg, found=[], spawns={}, dsn_files=[],
        base_registry=None, base_dsn_files=None, root=Path("."),
    )
    assert hand_res.failures == [], hand_res.failures

    stale_reg = {
        "unreviewed_ceiling": {"count": 0},
        "superuser_dsn_ceiling": hand_reg["superuser_dsn_ceiling"],
        "claude_with_socket": {},
        "services": {
            "services/gone/docker-compose.yml:gone": {"devices": dict(decided)},
        },
    }
    stale_res = gate.evaluate(
        stale_reg, found=[], spawns={}, dsn_files=[],
        base_registry=None, base_dsn_files=None, root=Path("."),
    )
    assert any("stale" in f for f in stale_res.failures), stale_res.failures
