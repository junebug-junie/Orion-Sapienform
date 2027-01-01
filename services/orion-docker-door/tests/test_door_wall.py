"""Patch A1+A3 of the safe-sandbox spec (2026-12-03): the door's new rules and its compose wiring.

- DOCKER_DOOR_NO_EXEC: no exec (create or run) and no copy-out into a named container.
- The record's day files get the kernel append-only flag.
- The door is dual-homed (app-net + orion-door-net) and holds CAP_LINUX_IMMUTABLE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.door import Record, parse_names  # noqa: E402
from test_door import INSPECT, call, records, run_door  # noqa: E402

SERVICE = Path(__file__).resolve().parents[1]

SQL_DB = "orion-athena-sql-db"


@pytest.fixture(autouse=True)
def _sql_db_inspect():
    # Clean by host_reach on purpose: only the new rule can refuse it.
    INSPECT[SQL_DB] = {"Name": "/" + SQL_DB, "HostConfig": {}, "Mounts": []}
    yield
    INSPECT.pop(SQL_DB, None)


def _exec_create(container: str, cmd: list[str]) -> bytes:
    body = json.dumps({"Cmd": cmd, "User": ""}).encode()
    return (f"POST /v1.43/containers/{container}/exec HTTP/1.1\r\nHost: d\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body


def test_exec_into_sql_db_is_refused_and_recorded(tmp_path: Path) -> None:
    async def script(port, fake, _door, _sock):
        return await call(port, _exec_create(SQL_DB, ["psql", "-U", "postgres", "-c", "select 1"])), fake
    out, fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    assert out.startswith(b"HTTP/1.1 403") and b"DOCKER_DOOR_NO_EXEC" in out
    assert fake.seen == []
    row = records(tmp_path)[-1]
    assert row["decision"] == "refuse" and row["reason"] == "no_exec" and row["container"] == SQL_DB
    assert row["exec_cmd"][:3] == ["psql", "-U", "postgres"]


def test_exec_start_of_an_sql_db_exec_is_refused(tmp_path: Path) -> None:
    # An exec id made some other way still cannot be started through the door.
    raw = (f"POST /exec/exec-of-{SQL_DB}/start HTTP/1.1\r\nHost: d\r\nContent-Type: application/json\r\n"
           "Content-Length: 15\r\n\r\n{\"Detach\":true}").encode()

    async def script(port, fake, _door, _sock):
        return await call(port, raw), fake
    out, fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    assert out.startswith(b"HTTP/1.1 403") and fake.seen == []
    assert records(tmp_path)[-1]["reason"] == "no_exec"


def test_copy_out_of_sql_db_is_refused(tmp_path: Path) -> None:
    async def script(port, fake, _door, _sock):
        return await call(port, f"GET /containers/{SQL_DB}/archive?path=/ HTTP/1.1\r\nHost: d\r\n\r\n".encode()), fake
    out, fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    assert out.startswith(b"HTTP/1.1 403") and fake.seen == []


def test_exec_into_other_organs_still_passes(tmp_path: Path) -> None:
    async def script(port, fake, _door, _sock):
        return await call(port, _exec_create("orion-athena-thought", ["python", "-c", "print(1)"])), fake
    out, fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    assert out.startswith(b"HTTP/1.1 200") and len(fake.seen) == 1


def test_looking_at_sql_db_still_passes(tmp_path: Path) -> None:
    async def script(port, fake, _door, _sock):
        return await call(port, f"GET /containers/{SQL_DB}/logs?tail=5 HTTP/1.1\r\nHost: d\r\n\r\n".encode()), fake
    out, _fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    assert out.startswith(b"HTTP/1.1 200")


def test_exec_into_a_container_sharing_sql_db_namespace_is_refused(tmp_path: Path) -> None:
    INSPECT["orion-athena-sidecar"] = {"Name": "/orion-athena-sidecar",
                                       "HostConfig": {"NetworkMode": f"container:{SQL_DB}"}, "Mounts": []}
    try:
        async def script(port, fake, _door, _sock):
            return await call(port, _exec_create("orion-athena-sidecar", ["psql", "-h", "127.0.0.1"])), fake
        out, fake = run_door(tmp_path, script, no_exec=(SQL_DB,))
    finally:
        INSPECT.pop("orion-athena-sidecar", None)
    assert out.startswith(b"HTTP/1.1 403") and fake.seen == []
    assert records(tmp_path)[-1]["reason"] == "shares_NetworkMode:no_exec"


def test_parse_names() -> None:
    assert parse_names(" orion-athena-sql-db, /x ,,") == ("orion-athena-sql-db", "x")
    assert parse_names("") == ()


# ---- append-only record -------------------------------------------------------------------

def test_each_day_file_is_sealed_once(tmp_path: Path) -> None:
    sealed: list[int] = []

    def seal(fd: int) -> bool:
        sealed.append(fd)
        return True

    rec = Record(tmp_path, seal=seal)
    rec.write({"decision": "allow"})
    rec.write({"decision": "refuse"})
    assert len(sealed) == 1
    assert len(next(tmp_path.glob("docker-*.jsonl")).read_text().splitlines()) == 2


def test_a_failed_seal_is_tried_once_per_file_and_never_blocks_the_write(tmp_path: Path) -> None:
    calls: list[int] = []
    rec = Record(tmp_path, seal=lambda fd: calls.append(fd) or False)
    rec.write({"a": 1})
    rec.write({"a": 2})
    assert len(calls) == 1  # one error line per file, not one per request
    assert len(next(tmp_path.glob("docker-*.jsonl")).read_text().splitlines()) == 2


def test_seal_existing_covers_older_days(tmp_path: Path) -> None:
    for day in ("2026-12-01", "2026-12-02"):
        (tmp_path / f"docker-{day}.jsonl").write_text("{}\n")
    (tmp_path / "other.txt").write_text("x")
    names: list[str] = []
    rec = Record(tmp_path, seal=lambda fd: names.append(fd) or True)
    assert rec.seal_existing() == 2 and len(names) == 2


def test_default_seal_uses_the_append_flag_ioctl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl
    import struct

    from app import door as door_mod

    state = {"flags": 0x1000}
    seen: list[int] = []

    def fake_ioctl(_fd, req, arg):
        seen.append(req)
        if req == door_mod.FS_IOC_GETFLAGS:
            return struct.pack("i", state["flags"])
        state["flags"] = struct.unpack("i", arg)[0]
        return arg

    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
    with (tmp_path / "f").open("a") as fh:
        assert door_mod.set_append_only(fh.fileno()) is True
    assert state["flags"] == 0x1000 | door_mod.FS_APPEND_FL
    assert seen == [door_mod.FS_IOC_GETFLAGS, door_mod.FS_IOC_SETFLAGS, door_mod.FS_IOC_GETFLAGS]


def test_seal_fails_when_the_filesystem_drops_the_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A filesystem without the append-only flag can accept SETFLAGS and keep nothing.
    import fcntl
    import struct

    from app import door as door_mod

    monkeypatch.setattr(fcntl, "ioctl", lambda _fd, req, arg: struct.pack("i", 0) if req == door_mod.FS_IOC_GETFLAGS else arg)
    with (tmp_path / "f").open("a") as fh:
        assert door_mod.set_append_only(fh.fileno()) is False


def test_default_seal_reports_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl

    from app import door as door_mod

    def boom(*_a):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(fcntl, "ioctl", boom)
    with (tmp_path / "f").open("a") as fh:
        assert door_mod.set_append_only(fh.fileno()) is False


# ---- compose wiring -----------------------------------------------------------------------

def _compose() -> dict:
    return yaml.safe_load((SERVICE / "docker-compose.yml").read_text())


def test_door_is_dual_homed_for_bus_and_governor() -> None:
    # Spec round 3: door stays on app-net (bus) and joins orion-door-net (governor Docker API).
    compose = _compose()
    svc = compose["services"]["docker-door"]
    assert set(svc["networks"]) == {"app-net", "orion-door-net"}
    assert compose["networks"]["app-net"].get("external") is True
    net = compose["networks"]["orion-door-net"]
    assert net.get("external") in (None, False) and net["name"] == "orion-door-net"


def test_door_has_only_the_append_only_capability() -> None:
    svc = _compose()["services"]["docker-door"]
    assert svc["cap_add"] == ["LINUX_IMMUTABLE"]
    assert not svc.get("privileged")


def test_door_refuses_exec_into_sql_db_by_default() -> None:
    env = _compose()["services"]["docker-door"]["environment"]
    assert "orion-athena-sql-db" in env["DOCKER_DOOR_NO_EXEC"]
    example = (SERVICE / ".env_example").read_text()
    assert "DOCKER_DOOR_NO_EXEC=orion-athena-sql-db" in example


def test_door_lets_durable_runs_look_and_not_exec() -> None:
    env = _compose()["services"]["docker-door"]["environment"]
    callers = env["DOCKER_DOOR_ALLOWED_CALLERS"]
    look_only = env["DOCKER_DOOR_LOOK_ONLY_CALLERS"]
    assert "durable-runs" in callers and "harness-governor" in callers
    assert "durable-runs" in look_only and "harness-governor" not in look_only
    example = (SERVICE / ".env_example").read_text()
    assert "orion-athena-durable-runs" in example
    assert "DOCKER_DOOR_LOOK_ONLY_CALLERS=orion-athena-durable-runs" in example


def test_durable_runs_reads_docker_through_the_door_not_the_socket() -> None:
    path = SERVICE.parents[0] / "orion-durable-runs" / "docker-compose.yml"
    compose = yaml.safe_load(path.read_text())
    svc = compose["services"]["durable-runs"]
    dumped = yaml.safe_dump(svc)
    assert "docker.sock" not in dumped
    assert svc["environment"]
    env = {e.split("=", 1)[0]: e.split("=", 1)[1] if "=" in e else "" for e in svc["environment"]}
    assert env["DOCKER_HOST"] == "${DOCKER_HOST:-tcp://orion-athena-docker-door:2375}"
    assert "orion-door-net" in svc["networks"]
    dockerfile = (SERVICE.parents[0] / "orion-durable-runs" / "Dockerfile").read_text()
    assert "docker.sock" not in dockerfile
    assert "docker-ce" not in dockerfile and "docker.io" not in dockerfile


# ---- the governor side of the wall (Orion's review of PR #4360, Q2 and Q5) ----------------

def _governor() -> dict:
    path = SERVICE.parents[0] / "orion-harness-governor" / "docker-compose.yml"
    return next(iter(yaml.safe_load(path.read_text())["services"].values()))


def test_governor_cannot_win_back_a_capability() -> None:
    # The append-only flag and the read-only record mount hold only while the governor has no
    # CAP_LINUX_IMMUTABLE and no CAP_SYS_ADMIN. Docker grants capabilities from compose, not from
    # the image, so pinning compose pins the bounding set.
    svc = _governor()
    for key in ("cap_add", "privileged", "security_opt", "devices", "device_cgroup_rules", "pid", "ipc", "userns_mode"):
        assert not svc.get(key), f"governor compose sets {key}"
    assert svc.get("network_mode") in (None, "")


def test_governor_keeps_orions_github() -> None:
    svc = _governor()
    vols = " ".join(str(v) for v in svc.get("volumes", []))
    assert ":/usr/local/bin/gh:ro" in vols and ":/usr/local/bin/gh.real:ro" in vols
    env = " ".join(str(e) for e in svc.get("environment", []))
    assert "GH_TOKEN=" in env and "ORION_GITHUB_TOKEN=" in env
