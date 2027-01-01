"""Save the cc-* terminals that have a window, and list them by when Juniper last typed."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from orion.dev_universe import on_screen
from orion.dev_universe.control import cli

NOW = 1_800_000_000.0


def _world(tmp_path, panes):
    socks = tmp_path / "socks"
    socks.mkdir(parents=True)
    for name in panes:
        (socks / name).touch()

    def run(cmd):
        if cmd[0] == "claude":
            agents = []
            for name, (pid, attached) in panes.items():
                agents.append({"sessionId": f"sid-{name}", "pid": pid, "kind": "interactive",
                               "status": "idle", "name": f"title {name}", "cwd": "/r",
                               "startedAt": NOW * 1000})
            return json.dumps(agents)
        name = cmd[2]
        pid, attached = panes[name]
        if cmd[3] == "list-panes":
            return f"{pid}\t{attached}\n"
        return ""

    return run, socks


def test_an_empty_attached_set_does_not_overwrite_the_last_save(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 0)})
    saved = on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    assert [s["tmux"] for s in saved["sessions"]] == ["cc-a"]
    run2, socks2 = _world(tmp_path / "drop", {"cc-a": (1, 0), "cc-b": (2, 0)})
    kept = on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 10)
    assert [s["tmux"] for s in kept["sessions"]] == ["cc-a"]
    assert kept["frozen"] is True


def test_a_partial_reattach_keeps_the_other_saved_names_that_still_run(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 1)})
    saved = on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    assert [s["tmux"] for s in saved["sessions"]] == ["cc-a", "cc-b"]
    run2, socks2 = _world(tmp_path / "drop", {"cc-a": (1, 0), "cc-b": (2, 0)})
    on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 10)
    run3, socks3 = _world(tmp_path / "one-back", {"cc-a": (1, 1), "cc-b": (2, 0)})
    kept = on_screen.tick(tmp_path, run=run3, socket_dir=socks3, now=NOW + 20)
    assert [s["tmux"] for s in kept["sessions"]] == ["cc-a", "cc-b"]


def test_closing_one_window_on_purpose_drops_that_name(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    run2, socks2 = _world(tmp_path / "closed-one", {"cc-a": (1, 1), "cc-b": (2, 0)})
    kept = on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 10)
    assert [s["tmux"] for s in kept["sessions"]] == ["cc-a"]
    assert kept.get("frozen") is False


def test_a_second_empty_tick_leaves_saved_at_unchanged(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    run2, socks2 = _world(tmp_path / "drop", {"cc-a": (1, 0)})
    first = on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 10)
    second = on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 25)
    assert first["saved_at"] == second["saved_at"]
    assert second["sessions"] == [{"tmux": "cc-a", "attached": 0}]
    assert on_screen.load(tmp_path)["sessions"][0]["attached"] == 0


def test_closing_one_window_after_a_partial_restore_drops_that_name(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 1), "cc-c": (3, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    run2, socks2 = _world(tmp_path / "drop", {"cc-a": (1, 0), "cc-b": (2, 0), "cc-c": (3, 0)})
    on_screen.tick(tmp_path, run=run2, socket_dir=socks2, now=NOW + 10)
    run3, socks3 = _world(tmp_path / "two-back", {"cc-a": (1, 1), "cc-b": (2, 1), "cc-c": (3, 0)})
    on_screen.tick(tmp_path, run=run3, socket_dir=socks3, now=NOW + 20)
    run4, socks4 = _world(tmp_path / "close-a", {"cc-a": (1, 0), "cc-b": (2, 1), "cc-c": (3, 0)})
    kept = on_screen.tick(tmp_path, run=run4, socket_dir=socks4, now=NOW + 30)
    assert [s["tmux"] for s in kept["sessions"]] == ["cc-b", "cc-c"]
    assert kept.get("frozen") is True


def test_restore_list_uses_last_typed_not_window_activity(tmp_path):
    run, socks = _world(tmp_path, {"cc-old": (1, 1), "cc-new": (2, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    hist = tmp_path / "h"
    hist.write_text(
        json.dumps({"display": "older", "timestamp": (NOW - 3600) * 1000, "sessionId": "sid-cc-old"}) + "\n"
        + json.dumps({"display": "just now", "timestamp": (NOW - 30) * 1000, "sessionId": "sid-cc-new"}) + "\n"
    )
    report = on_screen.restore_rows(tmp_path, history=hist, run=run, socket_dir=socks,
                                    sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    assert [r["tmux"] for r in report["sessions"]] == ["cc-new", "cc-old"]
    assert report["sessions"][0]["last_text"] == "just now"
    text = on_screen.render(report, now=NOW)
    assert "just now" in text and "cc-new" in text
    assert "Last typed" in text


def test_restore_list_says_unread_when_the_ledger_cannot_be_read(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    missing = tmp_path / "no-history.jsonl"
    report = on_screen.restore_rows(tmp_path, history=missing, run=run, socket_dir=socks,
                                    sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    assert report["typed_ledger"] == "UNREAD"
    text = on_screen.render(report, now=NOW)
    assert "unread" in text
    assert "could not be read" in text
    for line in text.splitlines():
        if line.strip().startswith(("1)", "2)")):
            assert "unread" in line
            assert "never typed" not in line


def test_restore_list_says_unread_when_the_ledger_has_no_readable_line(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    hist = tmp_path / "h"
    hist.write_text("not a prompt line\n")
    report = on_screen.restore_rows(tmp_path, history=hist, run=run, socket_dir=socks,
                                    sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    assert report["typed_ledger"] == "UNREAD"
    text = on_screen.render(report, now=NOW)
    assert "unread" in text
    for line in text.splitlines():
        if line.strip().startswith("1)"):
            assert "unread" in line
            assert "never typed" not in line


def test_a_timed_out_saved_server_is_not_listed_as_gone(tmp_path):
    run, socks = _world(tmp_path, {"cc-a": (1, 1), "cc-b": (2, 1)})
    on_screen.tick(tmp_path, run=run, socket_dir=socks, now=NOW)
    hist = tmp_path / "h"
    hist.write_text(json.dumps({"display": "hello", "timestamp": (NOW - 30) * 1000, "sessionId": "sid-cc-a"}) + "\n")

    def run_timeout(cmd):
        if cmd[0] != "claude" and cmd[2] == "cc-b" and cmd[3] == "list-panes":
            raise subprocess.TimeoutExpired(cmd, 1)
        return run(cmd)

    report = on_screen.restore_rows(tmp_path, history=hist, run=run_timeout, socket_dir=socks,
                                    sessions_dir=tmp_path / "sessions", args_of=lambda pid: (), now=NOW)
    by = {r["tmux"]: r for r in report["sessions"]}
    assert by["cc-b"]["alive"] is True
    assert by["cc-b"]["failed"]
    text = on_screen.render(report, now=NOW)
    assert "did not answer" in text
    line = next(ln for ln in text.splitlines() if "cc-b" in ln and ")" in ln.split("cc-b")[0])
    assert "gone" not in line
    assert "not answering" in line


def test_restore_all_opens_one_laptop_window_per_living_session(tmp_path):
    seen = []

    def run(cmd):
        seen.append(cmd)
        return 0

    errors = on_screen.open_laptop_windows(["cc-a", "cc-b"], hostname="athena", run=run)
    assert errors == []
    assert len(seen) == 2
    assert seen[0][:4] == ["ssh", "-o", "BatchMode=yes", "-o"]
    assert "gnome-terminal" in seen[0][-1] and "cc-a" in seen[0][-1]
    assert "WAYLAND_DISPLAY" in seen[0][-1]
    local = []
    on_screen.open_laptop_windows(["cc-a"], hostname="carbon-x1", run=lambda cmd: local.append(cmd) or 0)
    assert local[0][0] == "bash" and "gnome-terminal" in local[0][-1]


def test_cli_save_and_list_need_no_control_plane(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    monkeypatch.setattr(cli.live_mod, "tmux_panes", lambda *a, **k: {1: {"tmux": "cc-a", "attached": 1}})
    monkeypatch.setattr(on_screen.live_mod, "tmux_panes",
                        lambda run_fn=None, socket_dir=None, failed=None: {1: {"tmux": "cc-a", "attached": 1}})
    monkeypatch.setattr(on_screen, "restore_rows", lambda state: {
        "saved_at": "t",
        "sessions": [{"tmux": "cc-a", "alive": True, "attached": 1, "title": "Sky",
                      "last_typed_epoch": NOW - 30, "last_text": "just now"}],
    })
    out = io.StringIO()
    assert cli.run(["on-screen", "save"], env={}, out=out) == 0
    assert "saved 1 terminals" in out.getvalue()
    assert [s["tmux"] for s in on_screen.load(tmp_path)["sessions"]] == ["cc-a"]
    out = io.StringIO()
    assert cli.run(["on-screen"], env={}, out=out) == 0
    assert "cc-a" in out.getvalue() and "just now" in out.getvalue()


def test_cli_save_survives_every_window_detaching_between_the_two_scans(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    scans = [
        {1: {"tmux": "cc-a", "attached": 1}},
        {1: {"tmux": "cc-a", "attached": 0}},
    ]
    monkeypatch.setattr(cli.live_mod, "tmux_panes", lambda *a, **k: scans.pop(0) if scans else {1: {"tmux": "cc-a", "attached": 0}})
    monkeypatch.setattr(on_screen, "tick", lambda state: None)
    out = io.StringIO()
    assert cli.run(["on-screen", "save"], env={}, out=out) == 0
    assert "left as it was" in out.getvalue()


def test_cli_save_says_when_no_window_is_attached(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    on_screen.write(tmp_path, [{"tmux": "cc-a", "attached": 1}], now=NOW)
    monkeypatch.setattr(cli.live_mod, "tmux_panes", lambda *a, **k: {1: {"tmux": "cc-a", "attached": 0}})
    out = io.StringIO()
    assert cli.run(["on-screen", "save"], env={}, out=out) == 0
    assert "left as it was" in out.getvalue()
    assert [s["tmux"] for s in on_screen.load(tmp_path)["sessions"]] == ["cc-a"]


def test_cli_restore_all_opens_only_living_saved_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DEV_UNIVERSE_STATE", str(tmp_path))
    monkeypatch.setattr(on_screen, "restore_rows", lambda state: {
        "saved_at": "t",
        "sessions": [
            {"tmux": "cc-a", "alive": True},
            {"tmux": "cc-b", "alive": False},
        ],
    })
    seen = []
    monkeypatch.setattr(on_screen, "open_laptop_windows", lambda names: seen.append(list(names)) or [])
    out = io.StringIO()
    assert cli.run(["on-screen", "restore", "--all"], env={}, out=out) == 0
    assert seen == [["cc-a"]]
    out = io.StringIO()
    assert cli.run(["on-screen", "--all"], env={}, out=out) == 1
