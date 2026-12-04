"""`dig record` (spec 2026-12-03, A3): Orion reads the Docker door's record."""
from __future__ import annotations

import json
import socket
from datetime import date
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import record

DAY = date(2026, 12, 4)
ROWS = [
    {"ts": "2026-12-04T10:00:01+00:00", "decision": "allow", "method": "GET", "path": "/containers/json",
     "reason": "look", "caller_ip": "172.24.0.3"},
    {"ts": "2026-12-04T10:00:02+00:00", "decision": "refuse", "method": "POST", "path": "/containers/x/restart",
     "reason": "change", "claimed_turn": "corr-1"},
    {"ts": "2026-12-04T10:00:03+00:00", "decision": "refuse", "method": "POST",
     "container": "orion-athena-sql-db", "exec_cmd": ["psql", "-U", "postgres"], "reason": "no_exec",
     "claimed_turn": "corr-2"},
]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    f = tmp_path / "orion-record"
    f.mkdir()
    (f / f"docker-{DAY}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return f


def test_wall_line_is_off_when_a_socket_exists(tmp_path: Path) -> None:
    sock_path = tmp_path / "docker.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock_path))
    try:
        assert record.wall_line([str(sock_path)]).startswith("wall=off")
    finally:
        s.close()
    assert record.wall_line([str(tmp_path / "missing.sock")]).startswith("wall=on")


def test_a_plain_file_named_docker_sock_is_not_a_socket(tmp_path: Path) -> None:
    fake = tmp_path / "docker.sock"
    fake.write_text("")
    assert record.wall_line([str(fake)]).startswith("wall=on")


def test_lists_every_row_of_the_day(folder: Path) -> None:
    lines, full = record.run(record.Query(day=DAY), folder, socket_paths=[])
    assert lines[0].startswith("wall=on")
    assert lines[1].startswith("3 calls on 2026-12-04 (UTC), 2 refused")
    assert lines[4] == ("10:00:03 refuse POST orion-athena-sql-db cmd=psql -U postgres reason=no_exec "
                        "turn=corr-2")
    assert len(full["rows"]) == 3


def test_refused_and_turn_filters(folder: Path) -> None:
    lines, _ = record.run(record.Query(day=DAY, refused=True), folder, socket_paths=[])
    assert len(lines) == 4 and all(" refuse " in ln for ln in lines[2:])
    lines, _ = record.run(record.Query(day=DAY, turn="corr-1"), folder, socket_paths=[])
    assert len(lines) == 3 and "turn=corr-1" in lines[2]


def test_turn_filter_says_when_no_row_is_stamped(tmp_path: Path) -> None:
    day_dir = tmp_path / "orion-record"
    day_dir.mkdir()
    row = {"ts": "2026-12-04T10:00:01+00:00", "decision": "allow", "method": "GET", "path": "/containers/json",
           "reason": "look"}
    (day_dir / f"docker-{DAY}.jsonl").write_text(json.dumps(row) + "\n")
    lines, _ = record.run(record.Query(day=DAY, turn="corr-1"), day_dir, socket_paths=[])
    assert "not recorded" in lines[1]
    assert "0 calls" not in lines[1]


def test_steps_say_none_until_patch_a2(folder: Path) -> None:
    lines, _ = record.run(record.Query(day=DAY, steps=True), folder, socket_paths=[])
    assert "no turn steps recorded" in lines[1]


def test_missing_folder_is_said_plainly(tmp_path: Path) -> None:
    lines, _ = record.run(record.Query(day=DAY), tmp_path / "nope", socket_paths=[])
    assert "no record folder" in lines[1]


def test_parse_args() -> None:
    q = record.parse_args(["--day", "2026-12-04", "--turn", "c1", "--refused", "--steps"])
    assert q == record.Query(day=DAY, turn="c1", refused=True, steps=True)
    with pytest.raises(record.RecordError):
        record.parse_args(["--day", "yesterday"])
    with pytest.raises(record.RecordError):
        record.parse_args(["--bogus"])


def test_cli_prints_wall_line_first_and_writes_the_file(folder: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ORION_RECORD_DIR", str(folder))
    monkeypatch.setattr(record, "SOCKET_PATHS", (str(tmp_path / "none.sock"),))
    assert dig.main(["record", "--day", "2026-12-04", "--refused"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("wall=on")
    assert out[-1].startswith("full: ")
    assert json.loads(Path(out[-1].split("full: ", 1)[1]).read_text())["rows"][0]["reason"] == "change"


def test_help_lists_record() -> None:
    assert "record [--day D]" in dig.HELP
