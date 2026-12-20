"""A2+A4: claimed_turn, health, write faults, steps, tripwires, retention."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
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


def test_fault_is_published_on_a_freshly_booted_host(tmp_path: Path, monkeypatch) -> None:
    # time.monotonic() counts from boot. Starting the limit at 0 hid every fault in the first minute.
    monkeypatch.setattr("app.door.time.monotonic", lambda: 5.0)
    published: list[tuple] = []
    door = Door(socket_path="/dev/null", record=Record(tmp_path, seal=lambda _fd: True),
                allowed_callers=(), publish=lambda *a: published.append(a) or True)
    door._note_write_failure()
    door._note_write_failure()
    assert [p[1] for p in published] == ["docker.door.fault.v1"]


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


def test_all_turns_on_every_rule_and_each_has_plain_words() -> None:
    from app.tripwires import PLAIN, RULES

    assert notify_rules_from_env("all") == set(RULES)
    assert set(PLAIN) == set(RULES)


def test_cards_send_the_first_hit_at_once_and_group_the_rest() -> None:
    from app.tripwires import Cards

    sent: list[str] = []
    cards = Cards(send=lambda _u, _t, msg, _rule, _id: sent.append(msg) or True)
    cards("u", "t", "first", "dangerous_exec")
    assert cards.flush("u", "t", now=0.0) == ["dangerous_exec"]
    for i in range(92):
        cards("u", "t", f"hit {i}", "dangerous_exec")
    assert cards.flush("u", "t", now=60.0) == []
    assert cards.flush("u", "t", now=3600.0) == ["dangerous_exec"]
    assert len(sent) == 2
    assert "92 times" in sent[1] and "hit 4" in sent[1] and "hit 5" not in sent[1]


def test_a_failed_card_survives_a_restart_and_keeps_its_id(tmp_path: Path) -> None:
    from app.tripwires import Cards

    ids: list[str] = []
    path = tmp_path / ".tripwire_cards.json"
    cards = Cards(path, send=lambda *a: ids.append(a[4]) or False)
    cards("u", "t", "x", "dangerous_exec")
    assert cards.flush("u", "t", now=0.0) == []
    after = Cards(path, send=lambda *a: ids.append(a[4]) or True)
    assert after.flush("u", "t", now=60.0) == ["dangerous_exec"]
    assert ids[0] == ids[1] and ids[0]
    # The send time is kept too, so a restart does not start the hour again.
    again = Cards(path, send=lambda *_a: True)
    again("u", "t", "y", "dangerous_exec")
    assert again.flush("u", "t", now=120.0) == []


@pytest.mark.parametrize("cmd", [
    ["psql", "-U", "postgres", "-c", "ALTER ROLE a PASSWORD 'hunter2'"],
    ["sh", "-c", "PGPASSWORD=\"hunter2\" psql -U postgres"],
    ["psql", "-U", "postgres", "--password", "hunter2"],
    ["sh", "-c", "env; curl -H 'Authorization: Bearer hunter2' postgresql+asyncpg://u:hunter2@h"],
])
def test_a_card_never_carries_the_command(tmp_path: Path, cmd: list[str]) -> None:
    from app.tripwires import Cards, hit_line

    row = {"decision": "allow", "method": "POST", "path": "/build?buildargs=hunter2", "exec_cmd": cmd,
           "call_id": "c1", "claimed_turn": "t1"}
    path = tmp_path / "cards.json"
    cards = Cards(path)
    cards("u", "t", hit_line(row), "dangerous_exec")
    cards.save()
    assert "hunter2" not in path.read_text(encoding="utf-8") and "call=c1" in hit_line(row)


def test_rows_written_while_down_are_read_after_a_restart(tmp_path: Path) -> None:
    from app.tripwires import resume_seen, save_cursor, scan

    day = date(2026, 12, 14)
    path = tmp_path / f"docker-{day}.jsonl"
    old = {"ts": "2026-12-14T01:00:00Z", "decision": "refuse"}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    seen: set[str] = set()
    scan(record_dir=tmp_path, day=day, seen=seen, known_turns=set(), turn_running=False)
    save_cursor(tmp_path, day, seen)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(old) + "\n")
    resumed = resume_seen(tmp_path, day)
    assert resumed == seen and resume_seen(tmp_path, date(2026, 12, 15)) is None
    hits = scan(record_dir=tmp_path, day=day, seen=resumed, known_turns=set(), turn_running=True)
    # The late row is refused, and is not blamed on the turn that happens to run now.
    assert [r for r, _ in hits] == ["refused", "late_no_turn_id"]


def test_rows_written_while_down_across_midnight_are_read(tmp_path: Path) -> None:
    from app.tripwires import Cards, catch_up, resume_seen, save_cursor, scan

    def rows(day: str, n: int) -> None:
        (tmp_path / f"docker-{day}.jsonl").write_text(
            (json.dumps({"ts": f"{day}T05:00:00Z", "decision": "refuse"}) + "\n") * n, encoding="utf-8")

    today, cards = date(2026, 12, 14), Cards()
    args = (tmp_path, today, date(2026, 12, 1), {"refused"}, "u", "t", cards)
    rows("2026-12-14", 2)
    assert catch_up(*args) == (set(), True)  # first run ever: today is read from its first line
    # Stopped on the 12th after one of two lines; the 13th was missed whole.
    rows("2026-12-12", 2)
    rows("2026-12-13", 3)
    save_cursor(tmp_path, date(2026, 12, 12), {"docker-2026-12-12.jsonl:0"})
    seen, skipped = catch_up(*args)
    assert (seen, skipped) == (set(), False) and cards.queue["refused"]["count"] == 1 + 3
    assert len(scan(record_dir=tmp_path, day=today, seen=seen, known_turns=set(), turn_running=False)) == 4
    # A second start does not read the finished days again.
    assert resume_seen(tmp_path, today) == set()
    catch_up(*args)
    assert cards.queue["refused"]["count"] == 4


def test_the_last_minute_before_midnight_is_not_judged_as_late(tmp_path: Path) -> None:
    from app.tripwires import Cards, _tick_day

    turn = "8c0c1a20-9a9f-45b1-9aa0-1af6d1f7a6f3"
    (tmp_path / "docker-2026-12-14.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"ts": "2026-12-14T23:59:40Z", "decision": "allow", "claimed_turn": turn},
        {"ts": "2026-12-14T23:59:50Z", "decision": "allow"})), encoding="utf-8")
    counts: dict = {}
    _tick_day(tmp_path, date(2026, 12, 14), set(), counts, date(2026, 12, 1), set(), "u", "t", Cards(),
              now=datetime(2026, 12, 15, 0, 0, 30, tzinfo=timezone.utc))
    assert counts == {"no_header_while_turn": 1}


def test_a_crash_while_catching_up_does_not_double_anything(tmp_path: Path) -> None:
    from app.tripwires import Cards, catch_up, load_counts, save_cursor

    class Dies(Cards):
        def __call__(self, *a):
            super().__call__(*a)
            if self.queue["refused"]["count"] == 3:  # in the middle of the second day
                raise KeyboardInterrupt
            return True

    for day in ("2026-12-12", "2026-12-13"):
        (tmp_path / f"docker-{day}.jsonl").write_text(
            (json.dumps({"ts": f"{day}T05:00:00Z", "decision": "refuse"}) + "\n") * 2, encoding="utf-8")
    save_cursor(tmp_path, date(2026, 12, 12), set())
    path = tmp_path / ".tripwire_cards.json"
    args = (tmp_path, date(2026, 12, 14), date(2026, 12, 1), {"refused"}, "u", "t")
    with pytest.raises(KeyboardInterrupt):
        catch_up(*args, Dies(path))
    after = Cards(path)
    catch_up(*args, after)
    assert after.queue["refused"]["count"] == 4
    for day in ("2026-12-12", "2026-12-13"):
        assert load_counts(tmp_path / f"tripwire-counts-{day}.json")["refused"] == 2


def test_a_card_says_when_and_the_log_has_its_id(caplog) -> None:
    from app.tripwires import Cards, hit_line

    sent: list[tuple] = []
    cards = Cards(send=lambda _u, _t, msg, _rule, card_id: sent.append((msg, card_id)) or True)
    for ts in ("2026-12-14T09:30:00Z", "2026-12-12T05:00:00Z"):
        cards("u", "t", hit_line({"ts": ts, "decision": "refuse", "method": "POST", "path": "/x"}), "refused")
    with caplog.at_level("INFO"):
        cards.flush("u", "t", now=0.0)
    text, card_id = sent[0]
    assert "2 times, 2026-12-12 05:00 UTC to 2026-12-14 09:30 UTC." in text
    assert f"attention_id={card_id}" in caplog.text


def test_text_the_caller_writes_cannot_carry_a_token_into_a_card() -> None:
    from app.tripwires import hit_line

    fake = "abcd" * 9
    for row in ({"path": f"/containers/{fake}/restart"}, {"container": fake}, {"claimed_turn": fake},
                {"path": f"/x?t={fake}"}, {"reason": f"mount:/mnt/{fake}"}):
        assert fake not in hit_line({"decision": "refuse", "method": "POST", **row})
    line = hit_line({"decision": "refuse", "method": "POST", "path": "/containers/orion-athena-hub/restart",
                     "claimed_turn": "8c0c1a20-9a9f-45b1-9aa0-1af6d1f7a6f3"})
    assert "/containers/orion-athena-hub/restart" in line and "turn=8c0c1a20-" in line


def test_the_last_rows_of_a_day_are_read_after_midnight(tmp_path: Path) -> None:
    from app.tripwires import Cards, _tick_day

    day = date(2026, 12, 14)
    (tmp_path / f"docker-{day}.jsonl").write_text(
        json.dumps({"ts": "2026-12-14T23:59:50Z", "decision": "refuse"}) + "\n", encoding="utf-8")
    cards, counts = Cards(), {"refused": 2}
    _tick_day(tmp_path, day, set(), counts, date(2026, 12, 1), {"refused"}, "u", "t", cards,
              now=datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc))
    assert counts["refused"] == 3 and cards.queue["refused"]["count"] == 1
    assert counts["late_no_turn_id"] == 1 and "late_no_turn_id" not in cards.queue
    saved = json.loads((tmp_path / f"tripwire-counts-{day}.json").read_text(encoding="utf-8"))
    assert saved["counts"]["refused"] == 3


def test_notice_is_a_valid_pending_attention_request(monkeypatch) -> None:
    """The old notice went to /notify on a port nothing listened on, in a shape with no card."""
    from app import tripwires
    from orion.schemas.notify import ChatAttentionRequest

    seen: dict = {}

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data))
        return _Resp()

    monkeypatch.setattr(tripwires.urllib.request, "urlopen", fake_urlopen)
    assert tripwires.send_notice("http://orion-athena-notify:7140", "", "hello", "refused", "7f1d4ac2-9f52-4c65-bf0b-0f1f6a0f7a11")
    assert seen["url"] == "http://orion-athena-notify:7140/attention/request"
    card = ChatAttentionRequest.model_validate(seen["body"])
    assert card.require_ack and card.severity == "warning" and card.message == "hello"
    assert str(card.attention_id) == "7f1d4ac2-9f52-4c65-bf0b-0f1f6a0f7a11"


def test_shipped_config_points_at_the_port_notify_listens_on() -> None:
    root = Path(__file__).resolve().parents[2]
    door = (root / "orion-docker-door/.env_example").read_text(encoding="utf-8")
    compose = (root / "orion-docker-door/docker-compose.yml").read_text(encoding="utf-8")
    port = next(line.split("=")[1] for line in
                (root / "orion-notify/.env_example").read_text(encoding="utf-8").splitlines()
                if line.startswith("PORT="))
    assert f"ORION_NOTIFY_URL=http://orion-athena-notify:{port}\n" in door
    assert f"http://orion-athena-notify:{port}}}" in compose
    assert "DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES=all\n" in door


def test_census_audit_row_does_not_trigger_no_header_while_turn(tmp_path: Path) -> None:
    from app.census import write_census_socket_audit
    from app.tripwires import Cards, _tick_day, read_jsonl, scan

    write_census_socket_audit(
        folder=tmp_path,
        run_id="run-1",
        inspect_ok=15,
        inspect_fail=0,
        reaching=15,
        publish=lambda *_a, **_kw: True,
    )
    files = list(tmp_path.glob("docker-*.jsonl"))
    assert len(files) == 1
    day = date.fromisoformat(files[0].stem.removeprefix("docker-"))
    rows = read_jsonl(files[0])
    assert len(rows) == 1

    # Internal CENSUS audit row must not fire no_header_while_turn during a live turn.
    assert classify_docker_row(rows[0], known_turns={"real"}, turn_running=True) == []

    # Daily tick counts census_rows_skipped without queuing a card, even with notify_rules=all.
    cards, counts = Cards(), {}
    _tick_day(tmp_path, day, set(), counts, date(2026, 12, 1),
              notify_rules_from_env("all"), "u", "t", cards)
    assert counts.get("census_rows_skipped") == 1
    assert "no_header_while_turn" not in counts
    assert cards.queue == {}

    # A network caller cannot bypass no_header_while_turn by sending method=CENSUS.
    spoofed = {**rows[0], "caller_ip": "172.18.0.5"}
    assert "no_header_while_turn" in classify_docker_row(spoofed, known_turns={"real"}, turn_running=True)

    # Reading the census audit row late (after a restart) counts census_rows_skipped, not late_no_turn_id,
    # while a spoofed network row with method=CENSUS still counts as late_no_turn_id.
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    assert [r for r, _ in scan(record_dir=tmp_path, day=day, seen=set(), known_turns={"real"},
                               turn_running=True, now=later)] == ["census_rows_skipped"]
    with files[0].open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(spoofed) + "\n")
    late_hits = scan(record_dir=tmp_path, day=day, seen=set(), known_turns={"real"},
                     turn_running=True, now=later)
    assert [rule for rule, _ in late_hits] == ["census_rows_skipped", "late_no_turn_id"]
