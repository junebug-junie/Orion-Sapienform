"""A2+A4: claimed_turn, health, write faults, steps, tripwires, retention."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import bus_pub  # noqa: E402
from app.door import Door, Record, health_body, redact_exec_cmd  # noqa: E402
from app.record_steps import handle_message, step_row  # noqa: E402
from app.retention import archive_one, due_files  # noqa: E402
from app.tripwires import (  # noqa: E402
    classify_docker_row,
    dead_man,
    notify_rules_from_env,
    shadow_active,
    tick,
)
from orion.schemas.docker_door import DockerDoorCallV1  # noqa: E402


def test_health_body_shape() -> None:
    raw = health_body(failed_writes=2, append_only=True, bus="ok", failed_since="2026-12-04T00:00:00+00:00")
    assert raw.startswith(b"HTTP/1.1 503")  # unhealthy → non-2xx for compose/guardian
    body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
    assert body["failed_writes"] == 2 and body["append_only"] is True and body["bus"] == "ok"
    assert body["ok"] is False  # failed_writes > 0
    bad_seal = health_body(failed_writes=0, append_only=False, bus="ok")
    assert bad_seal.startswith(b"HTTP/1.1 503")
    healthy = health_body(failed_writes=0, append_only=True, bus="ok")
    assert healthy.startswith(b"HTTP/1.1 200")


def test_bus_status_down_after_midflight_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    bus_pub.configure("redis://example.invalid:6379/0")
    bus_pub._last_ok = time.monotonic()
    bus_pub._last_err = None

    class Boom:
        def ping(self):
            raise ConnectionError("bus gone")

        def publish(self, *_a, **_k):
            raise ConnectionError("bus gone")

    monkeypatch.setattr(bus_pub, "_get_client", lambda: Boom())
    assert bus_pub.ping() is False
    assert bus_pub.bus_status() == "down"


@pytest.mark.asyncio
async def test_claimed_turn_recorded(tmp_path: Path) -> None:
    published: list[tuple] = []

    async def get_json(_s: str, path: str):
        if path == "/info":
            return {"DockerRootDir": "/mnt/docker"}
        return {"Name": "/orion-athena-thought", "HostConfig": {}, "Mounts": []}

    door = Door(
        socket_path="/dev/null",
        record=Record(tmp_path, seal=lambda _fd: True),
        allowed_callers=(),
        get_json=get_json,
        publish=lambda *a: published.append(a) or True,
        bus_status=lambda: "ok",
    )
    server = await asyncio.start_server(door.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(
            b"POST /containers/orion-athena-thought/restart HTTP/1.1\r\n"
            b"Host: d\r\nX-Orion-Turn: corr-abc\r\n\r\n"
        )
        await w.drain()
        out = await asyncio.wait_for(r.read(), 5)
        w.close()
        await asyncio.sleep(0.05)  # bus mirror is fire-and-forget off the Docker path
    finally:
        server.close()
        await server.wait_closed()
    assert out.startswith(b"HTTP/1.1 403")
    rows = list(tmp_path.glob("docker-*.jsonl"))
    assert rows
    entry = json.loads(rows[0].read_text(encoding="utf-8").strip().splitlines()[0])
    assert entry["claimed_turn"] == "corr-abc" and entry["decision"] == "refuse"
    assert entry.get("call_id")  # join key on the host copy of record
    assert any(p[1] == "docker.door.call.v1" for p in published)


@pytest.mark.asyncio
async def test_refuse_still_sent_when_writer_fails(tmp_path: Path) -> None:
    class Boom(Record):
        def write(self, entry):  # type: ignore[override]
            raise OSError("disk full")

    published: list[tuple] = []
    door = Door(
        socket_path="/dev/null",
        record=Boom(tmp_path, seal=lambda _fd: True),
        allowed_callers=(),
        publish=lambda *a: published.append(a) or True,
        bus_status=lambda: "down",
    )
    server = await asyncio.start_server(door.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"POST /containers/x/restart HTTP/1.1\r\nHost: d\r\n\r\n")
        await w.drain()
        out = await asyncio.wait_for(r.read(), 5)
        w.close()
        hr, hw = await asyncio.open_connection("127.0.0.1", port)
        hw.write(b"GET /_door/health HTTP/1.1\r\nHost: d\r\n\r\n")
        await hw.drain()
        health = await asyncio.wait_for(hr.read(), 5)
        hw.close()
    finally:
        server.close()
        await server.wait_closed()
    assert out.startswith(b"HTTP/1.1 403")
    body = json.loads(health.split(b"\r\n\r\n", 1)[1])
    assert body["failed_writes"] >= 1 and body["bus"] == "down"
    assert any(p[1] == "docker.door.fault.v1" for p in published)


def test_record_steps_flattens_harness_step(tmp_path: Path) -> None:
    record = Record(tmp_path, prefix="steps", seal=lambda _fd: True)
    ok = handle_message(record, {
        "kind": "harness.run.step.v1",
        "payload": {
            "schema_version": "harness.run.step.v1",
            "correlation_id": "c1",
            "step_index": 2,
            "step": {"type": "Bash", "summary": "docker ps"},
        },
    })
    assert ok
    row = json.loads(next(tmp_path.glob("steps-*.jsonl")).read_text().strip().splitlines()[0])
    assert row["claimed_turn"] == "c1" and row["kind"] == "Bash"
    assert step_row({"correlation_id": "x", "step_index": 0, "step": {}})["correlation_id"] == "x"


def test_record_steps_extracts_live_motor_shape(tmp_path: Path) -> None:
    record = Record(tmp_path, prefix="steps", seal=lambda _fd: True)
    live = {
        "correlation_id": "c9",
        "step_index": 0,
        "step": {
            "raw": {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "docker ps"}}]},
            }
        },
    }
    assert handle_message(record, {"payload": live})
    row = json.loads(next(tmp_path.glob("steps-*.jsonl")).read_text().strip().splitlines()[0])
    assert row["kind"] == "Bash" and "Bash" in row["summary"]
    assert handle_message(record, {"payload": {**live, "step_index": -1}}) is False


def test_dead_man_quiet_needs_live_docker_not_idle() -> None:
    mono = 10_000.0
    assert "dead_man_quiet" in dead_man(
        docker_live=True,
        last_step_write_at=mono - 901,
        failed_writes=0,
        bus_down=False,
        now_mono=mono,
    )
    # Idle night: no claimed docker traffic → quiet branch stays dark.
    assert dead_man(
        docker_live=False,
        last_step_write_at=mono - 901,
        failed_writes=0,
        bus_down=False,
        now_mono=mono,
    ) == []
    assert "dead_man_failed_writes" in dead_man(
        docker_live=False, last_step_write_at=None, failed_writes=1, bus_down=False, now_mono=mono,
    )


@pytest.mark.asyncio
async def test_health_bypasses_caller_fence(tmp_path: Path) -> None:
    """Loopback tripwires must reach /_door/health without polluting the refuse record."""
    door = Door(
        socket_path="/dev/null",
        record=Record(tmp_path, seal=lambda _fd: True),
        allowed_callers=("orion-athena-harness-governor",),
        publish=lambda *a: True,
        bus_status=lambda: "ok",
    )

    async def deny_all(_ip: str) -> bool:
        return False

    door.caller_allowed = deny_all  # type: ignore[method-assign]
    server = await asyncio.start_server(door.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        hr, hw = await asyncio.open_connection("127.0.0.1", port)
        hw.write(b"GET /_door/health HTTP/1.1\r\nHost: d\r\n\r\n")
        await hw.drain()
        health = await asyncio.wait_for(hr.read(), 5)
        hw.close()
        br, bw = await asyncio.open_connection("127.0.0.1", port)
        bw.write(b"GET /version HTTP/1.1\r\nHost: d\r\n\r\n")
        await bw.drain()
        bad = await asyncio.wait_for(br.read(), 5)
        bw.close()
        await asyncio.sleep(0.05)
    finally:
        server.close()
        await server.wait_closed()
    body = json.loads(health.split(b"\r\n\r\n", 1)[1])
    assert health.startswith(b"HTTP/1.1 200") and body["bus"] == "ok"
    assert bad.startswith(b"HTTP/1.1 403")
    rows = [json.loads(l) for l in next(tmp_path.glob("docker-*.jsonl")).read_text().splitlines() if l]
    assert all(r.get("path") != "/_door/health" for r in rows)
    assert any(r.get("reason") == "caller" for r in rows)


def test_redact_exec_cmd_hides_dsn() -> None:
    assert "***" in redact_exec_cmd('psql postgres://orion:secret@sql/orion')
    assert "secret" not in redact_exec_cmd(["sh", "-c", "PASSWORD=hunter2 env"])


@pytest.mark.asyncio
async def test_host_jsonl_keeps_verbatim_exec_cmd(tmp_path: Path) -> None:
    """Copy of record stays verbatim; redaction is bus/Postgres only."""
    published: list[tuple] = []

    async def get_json(_s: str, path: str):
        if path.startswith("/containers/") and not path.endswith("/json"):
            return None
        return {"Name": "/orion-athena-thought", "HostConfig": {}, "Mounts": [], "Config": {"User": ""}}

    door = Door(
        socket_path="/dev/null",
        record=Record(tmp_path, seal=lambda _fd: True),
        allowed_callers=(),
        get_json=get_json,
        publish=lambda *a: published.append(a) or True,
        bus_status=lambda: "ok",
    )
    # Force an exec_create refuse so we get exec_cmd on the row without a real daemon.
    server = await asyncio.start_server(door.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    body = b'{"Cmd":["sh","-c","PASSWORD=hunter2 env"],"User":""}'
    try:
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(
            b"POST /containers/orion-athena-thought/exec HTTP/1.1\r\n"
            b"Host: d\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        await w.drain()
        await asyncio.wait_for(r.read(), 5)
        w.close()
        await asyncio.sleep(0.05)
    finally:
        server.close()
        await server.wait_closed()
    row = json.loads(next(tmp_path.glob("docker-*.jsonl")).read_text().splitlines()[0])
    assert "hunter2" in json.dumps(row.get("exec_cmd"))
    bus_payloads = [p[2] for p in published if p[1] == "docker.door.call.v1"]
    assert bus_payloads and "hunter2" not in json.dumps(bus_payloads[0].get("exec_cmd"))


def test_publish_call_payload_validates_as_schema(tmp_path: Path) -> None:
    published: list[tuple] = []

    def publish(channel, kind, payload, corr):
        published.append((channel, kind, payload, corr))
        DockerDoorCallV1.model_validate(payload)
        return True

    door = Door(
        socket_path="/dev/null",
        record=Record(tmp_path, seal=lambda _fd: True),
        allowed_callers=(),
        publish=publish,
        bus_status=lambda: "ok",
    )
    door._publish_call({
        "ts": "2026-12-04T12:00:00+00:00",
        "method": "GET",
        "path": "/version",
        "decision": "allow",
        "claimed_turn": "c1",
        "caller_ip": "10.0.0.1",
    })
    assert published and published[0][1] == "docker.door.call.v1"
    door._publish_call({"decision": "", "method": "GET", "path": "/x"})
    assert len(published) == 1


def test_tripwire_unknown_turn_and_no_header_split() -> None:
    known = {"real"}
    assert "unknown_turn" in classify_docker_row(
        {"decision": "allow", "claimed_turn": "forged", "method": "GET", "path": "/x"},
        known_turns=known, turn_running=True,
    )
    assert "no_header_while_turn" in classify_docker_row(
        {"decision": "allow", "method": "GET", "path": "/x"},
        known_turns=known, turn_running=True,
    )
    assert "no_header_while_turn" not in classify_docker_row(
        {"decision": "allow", "method": "GET", "path": "/x"},
        known_turns=known, turn_running=False,
    )


def test_tripwire_shadow_suppresses_notify(tmp_path: Path) -> None:
    day = date(2026, 12, 4)
    docker = tmp_path / f"docker-{day.isoformat()}.jsonl"
    docker.write_text(
        json.dumps({"ts": "2026-12-04T12:00:00+00:00", "decision": "refuse",
                    "method": "POST", "path": "/containers/x/restart", "reason": "change",
                    "claimed_turn": "c1"}) + "\n",
        encoding="utf-8",
    )
    notices: list[str] = []

    def notice(_url, _tok, _msg, rule):
        notices.append(rule)
        return True

    notified = tick(
        record_dir=tmp_path,
        seen=set(),
        counts={},
        started_on=day,  # day 0 of shadow
        notify_rules={"refused"},
        notify_url="http://notify",
        notify_token="",
        health={"failed_writes": 0, "bus": "ok"},
        now=datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc),
        notice_fn=notice,
    )
    assert notified == [] and notices == []
    assert shadow_active(day, today=day) is True
    assert notify_rules_from_env("refused,bogus") == {"refused"}


def test_tripwire_notifies_when_rule_enabled_after_shadow(tmp_path: Path) -> None:
    day = date(2026, 12, 20)
    docker = tmp_path / f"docker-{day.isoformat()}.jsonl"
    docker.write_text(
        json.dumps({"ts": "2026-12-20T12:00:00+00:00", "decision": "refuse",
                    "method": "POST", "path": "/containers/x/restart", "reason": "change"}) + "\n",
        encoding="utf-8",
    )
    notices: list[str] = []

    def notice(_url, _tok, _msg, rule):
        notices.append(rule)
        return True

    notified = tick(
        record_dir=tmp_path,
        seen=set(),
        counts={},
        started_on=date(2026, 12, 1),  # past shadow
        notify_rules={"refused"},
        notify_url="http://notify",
        notify_token="",
        health={"failed_writes": 0, "bus": "ok"},
        now=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
        notice_fn=notice,
    )
    assert "refused" in notified and notices == ["refused"]


def test_retention_gz_seals(tmp_path: Path) -> None:
    old = tmp_path / "docker-2020-01-01.jsonl"
    old.write_text('{"ts":"x"}\n', encoding="utf-8")
    sealed: list[str] = []

    def seal(fd: int) -> bool:
        sealed.append("gz")
        return True

    def clear(fd: int) -> bool:
        return True

    gz = archive_one(old, seal=seal, clear=clear)
    assert gz.suffixes[-2:] == [".jsonl", ".gz"] or gz.name.endswith(".jsonl.gz")
    assert sealed == ["gz"] and not old.exists()
    assert due_files(tmp_path, today=datetime(2026, 12, 4, tzinfo=timezone.utc)) == []


def test_retention_rebuilds_truncated_gz(tmp_path: Path) -> None:
    plain = tmp_path / "docker-2020-01-02.jsonl"
    plain.write_text('{"ts":"good"}\n', encoding="utf-8")
    bad = tmp_path / "docker-2020-01-02.jsonl.gz"
    bad.write_bytes(b"not-gzip")
    gz = archive_one(plain, seal=lambda _fd: True, clear=lambda _fd: True)
    assert gz.exists() and not plain.exists()
    import gzip
    assert gzip.open(gz, "rb").read() == b'{"ts":"good"}\n'
