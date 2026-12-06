"""scripts/ops/gpu_driver_apt_hold.py: blacklist content, hold filtering, check CRITICAL logic.

No live apt. Paths are redirected under a temp root; nvidia-smi is faked on PATH when needed.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_PATH = _REPO / "scripts" / "ops" / "gpu_driver_apt_hold.py"
_spec = importlib.util.spec_from_file_location("gpu_driver_apt_hold", _PATH)
mod = importlib.util.module_from_spec(_spec)
sys.modules["gpu_driver_apt_hold"] = mod
_spec.loader.exec_module(mod)

FAKE_SMI_OK = """#!/usr/bin/env python3
import sys
if "--query-gpu=driver_version" in sys.argv:
    print("580.178.04")
else:
    print("ok")
"""

FAKE_SMI_FAIL = """#!/usr/bin/env python3
import sys
sys.exit(1)
"""

FAKE_SMI_EMPTY = """#!/usr/bin/env python3
import sys
if "--query-gpu=driver_version" in sys.argv:
    sys.exit(0)
else:
    print("ok")
"""

FAKE_SMI_GARBAGE = """#!/usr/bin/env python3
import sys
if "--query-gpu=driver_version" in sys.argv:
    print("not-a-version")
else:
    print("ok")
"""

FAKE_SMI_MISMATCH = """#!/usr/bin/env python3
import sys
if "--query-gpu=driver_version" in sys.argv:
    print("580.200.00")
else:
    print("ok")
"""


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """Isolated filesystem tree + env overrides so install/check never touch the host."""
    monkeypatch.setenv("ORION_GPU_DRIVER_APT_HOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DRY_RUN", raising=False)
    (tmp_path / "etc" / "apt" / "apt.conf.d").mkdir(parents=True)
    (tmp_path / "etc" / "systemd" / "system").mkdir(parents=True)
    (tmp_path / "usr" / "local" / "sbin").mkdir(parents=True)
    (tmp_path / "var" / "lib" / "orion-gpu-driver-apt-hold").mkdir(parents=True)
    (tmp_path / "var" / "run").mkdir(parents=True)
    (tmp_path / "proc" / "driver" / "nvidia").mkdir(parents=True)
    return tmp_path


def _main(*argv: str) -> int:
    return mod.main(list(argv))


def _fake_smi(tmp_path, monkeypatch, body: str) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    smi = bindir / "nvidia-smi"
    smi.write_text(body)
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    return smi


def test_checked_in_blacklist_covers_required_prefixes():
    text = (_REPO / "scripts" / "ops" / "51orion-gpu-driver-hold").read_text()
    regexes = mod.parse_blacklist_regexes(text)
    for needed in (
        "nvidia-",
        "libnvidia-",
        "linux-modules-nvidia-",
        "linux-objects-nvidia-",
        "linux-signatures-nvidia-",
        "linux-image-",
        "linux-headers-",
        "linux-modules-",
    ):
        assert needed in regexes, f"missing {needed!r} in {regexes}"
    assert "Unattended-Upgrade::Package-Blacklist" in text
    assert "Automatic-Reboot" not in text


def test_filter_hold_candidates_keeps_matching_only():
    pkgs = [
        "nvidia-driver-580-server",
        "libnvidia-compute-580",
        "linux-modules-nvidia-6.8.0-101-generic",
        "linux-objects-nvidia-6.8.0-101-generic",
        "linux-signatures-nvidia-6.8.0-101-generic",
        "linux-image-6.8.0-101-generic",
        "linux-headers-6.8.0-101-generic",
        "linux-modules-6.8.0-101-generic",
        "curl",
        "python3",
        "unattended-upgrades",
    ]
    got = mod.filter_hold_candidates(pkgs)
    assert "curl" not in got
    assert "python3" not in got
    assert "nvidia-driver-580-server" in got
    assert "linux-image-6.8.0-101-generic" in got
    assert len(got) == len(set(got))


def test_reboot_pkgs_gpu_related_true_and_false():
    assert mod.reboot_pkgs_gpu_related("linux-image-6.8.0-101-generic\ncurl\n")
    assert mod.reboot_pkgs_gpu_related("nvidia-driver-580-server\n")
    assert mod.reboot_pkgs_gpu_related("linux-modules-6.8.0-101-generic\n")
    assert not mod.reboot_pkgs_gpu_related("curl\nopenssh-server\n")
    assert not mod.reboot_pkgs_gpu_related("")


def test_parse_nvrm_and_smi_versions():
    nvrm = (
        "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.178.04  Release Build\n"
        "GCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)\n"
    )
    assert mod.parse_nvrm_version(nvrm) == "580.178.04"
    assert mod.parse_smi_driver_version("580.178.04\n580.178.04\n") == "580.178.04"
    assert mod.parse_smi_driver_version("driver_version\n580.178.04\n") == "580.178.04"


def test_check_passes_when_healthy_without_reboot_required(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["nvidia_version"].write_text(
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Release Build\n"
    )
    assert _main("check") == 0
    assert capsys.readouterr().out == ""
    last = json.loads(paths["last_check"].read_text())
    assert last["ok"] is True
    assert last["reason"] is None
    assert "checked_at" in last


def test_nvidia_smi_ok_rejects_empty_stdout(root, monkeypatch):
    _fake_smi(root, monkeypatch, FAKE_SMI_EMPTY)
    ok, ver = mod.nvidia_smi_ok()
    assert ok is False
    assert ver is None


def test_nvidia_smi_ok_rejects_garbage_stdout(root, monkeypatch):
    _fake_smi(root, monkeypatch, FAKE_SMI_GARBAGE)
    ok, ver = mod.nvidia_smi_ok()
    assert ok is False
    assert ver is None


def test_nvidia_smi_ok_false_on_timeout(monkeypatch):
    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")

    def boom(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd=["nvidia-smi"], timeout=mod.SMI_TIMEOUT_S)

    monkeypatch.setattr(mod.subprocess, "run", boom)
    ok, ver = mod.nvidia_smi_ok()
    assert ok is False
    assert ver is None
    assert mod.SMI_TIMEOUT_S == 30


def test_check_critical_when_smi_fails_without_reboot_flag(root, monkeypatch, capsys):
    """2026-12-04-style: userspace broke under a live module; reboot-required may be absent."""
    _fake_smi(root, monkeypatch, FAKE_SMI_FAIL)
    assert _main("check") == 1
    assert "nvidia-smi failed" in capsys.readouterr().out
    last = json.loads(mod._paths()["last_check"].read_text())
    assert last["ok"] is False
    assert "CRITICAL" in (last["reason"] or "")


def test_check_critical_when_smi_empty_stdout(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_EMPTY)
    assert _main("check") == 1
    assert "nvidia-smi failed" in capsys.readouterr().out


def test_check_critical_on_mismatch_without_reboot_flag(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_MISMATCH)
    paths = mod._paths()
    paths["nvidia_version"].write_text(
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Release Build\n"
    )
    assert _main("check") == 1
    assert "mismatch" in capsys.readouterr().out.lower()


def test_check_passes_when_reboot_pkgs_unrelated(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["reboot_required"].write_text("*** System restart required ***\n")
    paths["reboot_pkgs"].write_text("curl\nopenssh-server\n")
    (paths["nvidia_version"]).write_text(
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Release Build\n"
    )
    assert _main("check") == 0
    assert "CRITICAL" not in capsys.readouterr().out


def test_check_critical_when_reboot_pkgs_mention_nvidia(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["reboot_required"].write_text("*** System restart required ***\n")
    paths["reboot_pkgs"].write_text("linux-image-6.8.0-101-generic\nnvidia-driver-580-server\n")
    (paths["nvidia_version"]).write_text(
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Release Build\n"
    )
    assert _main("check") == 1
    out = capsys.readouterr()
    assert "CRITICAL" in out.out
    assert "CRITICAL" in out.err
    assert "do NOT auto-reboot" in out.out


def test_check_critical_when_smi_fails_with_reboot_flag(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_FAIL)
    paths = mod._paths()
    paths["reboot_required"].write_text("*** System restart required ***\n")
    paths["reboot_pkgs"].write_text("curl\n")  # unrelated pkgs; smi failure still trips
    assert _main("check") == 1
    assert "nvidia-smi failed" in capsys.readouterr().out


def test_check_critical_on_nvrm_userspace_mismatch(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_MISMATCH)
    paths = mod._paths()
    paths["reboot_required"].write_text("*** System restart required ***\n")
    paths["reboot_pkgs"].write_text("tzdata\n")
    paths["nvidia_version"].write_text(
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  Release Build\n"
    )
    assert _main("check") == 1
    assert "mismatch" in capsys.readouterr().out.lower()


def test_status_json_shape(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["blacklist"].write_text('Unattended-Upgrade::Package-Blacklist { "nvidia-"; };\n')
    paths["held_file"].write_text("nvidia-driver-580-server\nlinux-image-6.8.0-101-generic\n")
    paths["held_meta"].write_text(
        '{"held_at":"2026-12-06T00:00:00+00:00","last_install_at":"2026-12-06T01:00:00+00:00",'
        '"packages":[],"tool":"gpu_driver_apt_hold"}\n'
    )
    paths["last_check"].write_text(
        '{"checked_at":"2026-12-06T02:00:00+00:00","ok":true,"reason":null}\n'
    )
    paths["reboot_required"].write_text("need reboot\n")
    paths["reboot_pkgs"].write_text("linux-image-6.8.0-101-generic\n")
    # Avoid calling real apt-mark: stub showhold empty so status falls back to held.txt
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["blacklist_path_present"] is True
    assert row["reboot_required"] is True
    assert "linux-image" in row["reboot_pkgs_snippet"]
    assert row["nvidia_smi_ok"] is True
    assert "nvidia-driver-580-server" in row["holds"]
    assert row["held_at"] == "2026-12-06T00:00:00+00:00"
    assert row["held_at_reseeded"] is False
    assert row["last_install_at"] == "2026-12-06T01:00:00+00:00"
    assert row["last_check_at"] == "2026-12-06T02:00:00+00:00"
    assert row["last_check_ok"] is True
    assert row["last_check_reason"] is None
    assert isinstance(row["last_check_age_s"], int)
    assert row["last_check_age_s"] > 0
    assert row["check_stale"] is True  # stamp is far in the past vs now
    assert row["hold_suspended"] is False
    assert row["suspended_at"] is None
    assert row["held_file_vs_live"]["only_in_file"] == [
        "linux-image-6.8.0-101-generic",
        "nvidia-driver-580-server",
    ]
    assert row["held_file_vs_live"]["only_live"] == []


def test_status_reports_live_vs_file_drift(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["held_file"].write_text("nvidia-driver-580-server\n")
    monkeypatch.setattr(
        mod, "apt_mark_showhold",
        lambda: ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic", "curl"],
    )
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["held_file_vs_live"]["only_live"] == ["linux-image-6.8.0-101-generic"]
    assert row["held_file_vs_live"]["only_in_file"] == []
    assert "curl" not in row["holds"]


def test_install_dry_run_prints_commands(root, monkeypatch, capsys):
    monkeypatch.setenv("DRY_RUN", "1")
    assert _main("install") == 0
    out = capsys.readouterr().out
    assert "51orion-gpu-driver-hold" in out
    assert "orion-gpu-driver-apt-hold-check.timer" in out
    assert "apt-mark hold" in out


def test_install_writes_blacklist_and_held_file(root, monkeypatch, capsys):
    monkeypatch.setattr(
        mod,
        "list_installed_packages",
        lambda: [
            "nvidia-driver-580-server",
            "libnvidia-compute-580",
            "curl",
            "linux-image-6.8.0-101-generic",
        ],
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    held: list[str] = []

    def fake_hold(pkgs: list[str]) -> None:
        held.extend(pkgs)

    monkeypatch.setattr(mod, "apt_mark_hold", fake_hold)
    assert _main("install") == 0
    paths = mod._paths()
    assert paths["blacklist"].is_file()
    text = paths["blacklist"].read_text()
    assert "nvidia-" in text
    assert "linux-image-" in text
    tracked = paths["held_file"].read_text().splitlines()
    assert "nvidia-driver-580-server" in tracked
    assert "linux-image-6.8.0-101-generic" in tracked
    assert "curl" not in tracked
    assert set(held) == {
        "nvidia-driver-580-server",
        "libnvidia-compute-580",
        "linux-image-6.8.0-101-generic",
    }
    meta = json.loads(paths["held_meta"].read_text())
    assert "held_at" in meta
    assert "last_install_at" in meta
    assert set(meta["packages"]) == set(tracked)
    assert paths["sbin"].is_file()
    assert (paths["unit_dir"] / "orion-gpu-driver-apt-hold-check.timer").is_file()
    assert (paths["unit_dir"] / "orion-gpu-driver-apt-hold-check.service").is_file()
    assert (paths["state_dir"] / mod.BLACKLIST_NAME).is_file()


def test_install_preserves_held_at_across_reinstall(root, monkeypatch):
    monkeypatch.setattr(
        mod,
        "list_installed_packages",
        lambda: ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic"],
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    monkeypatch.setattr(mod, "apt_mark_hold", lambda _pkgs: None)
    paths = mod._paths()
    paths["held_file"].write_text("nvidia-driver-580-server\nlinux-image-6.8.0-101-generic\n")
    paths["held_meta"].write_text(
        json.dumps(
            {
                "held_at": "2026-11-01T00:00:00+00:00",
                "last_install_at": "2026-11-01T00:00:00+00:00",
                "packages": ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic"],
                "tool": "gpu_driver_apt_hold",
            }
        )
        + "\n"
    )
    assert _main("install") == 0
    meta = json.loads(paths["held_meta"].read_text())
    assert meta["held_at"] == "2026-11-01T00:00:00+00:00"
    assert meta["last_install_at"] != "2026-11-01T00:00:00+00:00"
    assert meta["last_install_at"]


def test_install_fails_clearly_when_template_missing(root, monkeypatch, capsys, tmp_path):
    """sbin-style layout: script alone, no sibling 51orion-gpu-driver-hold."""
    orphan = tmp_path / "orphan_ops"
    orphan.mkdir()
    script = orphan / "gpu_driver_apt_hold.py"
    script.write_text(_PATH.read_text())
    monkeypatch.setattr(mod, "template_path", lambda: orphan / mod.BLACKLIST_NAME)
    # Also force __file__-relative path used inside install via template_path mock above.
    assert _main("install") == 1
    err = capsys.readouterr().err
    assert "blacklist template not found" in err
    assert mod.REPO_INSTALL_PATH in err


def test_uninstall_removes_dropin_and_unholds(root, monkeypatch):
    paths = mod._paths()
    paths["blacklist"].write_text("x\n")
    paths["sbin"].write_text("#!/bin/sh\n")
    for unit in mod.UNITS:
        (paths["unit_dir"] / unit).write_text("[Unit]\n")
    paths["held_file"].write_text("nvidia-driver-580-server\nlinux-image-6.8.0-101-generic\n")
    paths["held_meta"].write_text(
        '{"held_at":"2026-11-01T00:00:00+00:00","last_install_at":"2026-11-01T00:00:00+00:00",'
        '"packages":["nvidia-driver-580-server"],"tool":"gpu_driver_apt_hold"}\n'
    )
    paths["last_check"].write_text(
        '{"checked_at":"2026-12-06T02:00:00+00:00","ok":true,"reason":null}\n'
    )
    (paths["state_dir"] / mod.BLACKLIST_NAME).write_text("x\n")
    unheld: list[str] = []

    def fake_unhold(pkgs: list[str]) -> None:
        unheld.extend(pkgs)

    monkeypatch.setattr(mod, "apt_mark_unhold", fake_unhold)
    assert _main("uninstall") == 0
    assert not paths["blacklist"].exists()
    # sbin kept so status can still report the suspend marker
    assert paths["sbin"].is_file()
    assert not paths["held_file"].exists()
    assert not paths["held_meta"].exists()
    # last_check kept as proof-of-life through the planned-upgrade window
    assert paths["last_check"].is_file()
    assert not (paths["state_dir"] / mod.BLACKLIST_NAME).exists()
    assert unheld == ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic"]
    suspended = json.loads(paths["hold_suspended"].read_text())
    assert suspended["reason"] == "planned_upgrade"
    assert suspended["held_at"] == "2026-11-01T00:00:00+00:00"
    assert "nvidia-driver-580-server" in suspended["packages"]
    assert "suspended_at" in suspended
    assert "reboot pending" in suspended["note"]


def test_uninstall_falls_back_to_live_holds_when_held_file_missing(root, monkeypatch):
    paths = mod._paths()
    paths["blacklist"].write_text("x\n")
    paths["sbin"].write_text("#!/bin/sh\n")
    unheld: list[str] = []

    def fake_unhold(pkgs: list[str]) -> None:
        unheld.extend(pkgs)

    monkeypatch.setattr(mod, "apt_mark_unhold", fake_unhold)
    monkeypatch.setattr(
        mod, "apt_mark_showhold",
        lambda: ["nvidia-driver-580-server", "curl", "linux-image-6.8.0-101-generic"],
    )
    assert not paths["held_file"].exists()
    assert _main("uninstall") == 0
    assert set(unheld) == {"nvidia-driver-580-server", "linux-image-6.8.0-101-generic"}
    assert paths["hold_suspended"].is_file()


def test_install_clears_hold_suspended_marker(root, monkeypatch):
    monkeypatch.setattr(
        mod,
        "list_installed_packages",
        lambda: ["nvidia-driver-580-server"],
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    monkeypatch.setattr(mod, "apt_mark_hold", lambda _pkgs: None)
    paths = mod._paths()
    paths["hold_suspended"].write_text(
        json.dumps(
            {
                "reason": "planned_upgrade",
                "suspended_at": "2026-12-06T00:00:00+00:00",
                "packages": ["nvidia-driver-580-server"],
                "held_at": "2026-11-01T00:00:00+00:00",
                "note": "hold off since 2026-12-06T00:00:00+00:00, reboot pending",
                "tool": "gpu_driver_apt_hold",
            }
        )
        + "\n"
    )
    assert _main("install") == 0
    assert not paths["hold_suspended"].exists()


def test_install_seeds_tracked_from_live_holds_when_held_file_empty(root, monkeypatch):
    """Wiped /var/lib state + remaining apt-mark holds → seed tracked, mark reseeded."""
    monkeypatch.setattr(
        mod,
        "list_installed_packages",
        lambda: ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic", "curl"],
    )
    # Live holds already present → to_hold empty; without seeding tracked would be [].
    monkeypatch.setattr(
        mod,
        "apt_mark_showhold",
        lambda: ["nvidia-driver-580-server", "linux-image-6.8.0-101-generic"],
    )
    held_calls: list[list[str]] = []

    def fake_hold(pkgs: list[str]) -> None:
        held_calls.append(list(pkgs))

    monkeypatch.setattr(mod, "apt_mark_hold", fake_hold)
    paths = mod._paths()
    assert not paths["held_file"].exists()
    assert not paths["held_meta"].exists()
    assert _main("install") == 0
    tracked = paths["held_file"].read_text().splitlines()
    assert set(tracked) == {
        "nvidia-driver-580-server",
        "linux-image-6.8.0-101-generic",
    }
    assert held_calls == []  # already held live; nothing new to hold
    meta = json.loads(paths["held_meta"].read_text())
    assert meta["held_at_reseeded"] is True
    assert meta["held_at"] == meta["last_install_at"]


def test_status_check_stale_when_last_check_missing(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["last_check_at"] is None
    assert row["last_check_age_s"] is None
    assert row["check_stale"] is True


def test_status_check_stale_when_last_check_old(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["last_check"].write_text(
        '{"checked_at":"2020-01-01T00:00:00+00:00","ok":true,"reason":null}\n'
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["last_check_age_s"] > mod.CHECK_STALE_AFTER_S
    assert row["check_stale"] is True


def test_status_check_not_stale_when_last_check_fresh(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    fresh = mod._utc_now_iso()
    paths["last_check"].write_text(
        json.dumps({"checked_at": fresh, "ok": True, "reason": None}) + "\n"
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["last_check_age_s"] is not None
    assert row["last_check_age_s"] <= mod.CHECK_STALE_AFTER_S
    assert row["check_stale"] is False


def test_status_reports_hold_suspended(root, monkeypatch, capsys):
    _fake_smi(root, monkeypatch, FAKE_SMI_OK)
    paths = mod._paths()
    paths["hold_suspended"].write_text(
        json.dumps(
            {
                "reason": "planned_upgrade",
                "suspended_at": "2026-12-06T03:00:00+00:00",
                "packages": ["nvidia-driver-580-server"],
                "held_at": "2026-11-01T00:00:00+00:00",
                "note": "hold off since 2026-12-06T03:00:00+00:00, reboot pending",
                "tool": "gpu_driver_apt_hold",
            }
        )
        + "\n"
    )
    monkeypatch.setattr(mod, "apt_mark_showhold", lambda: [])
    assert _main("status") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["hold_suspended"] is True
    assert row["suspended_at"] == "2026-12-06T03:00:00+00:00"
    assert row["suspend_reason"] == "planned_upgrade"


def test_usage_unknown_verb():
    assert _main("wat") == 2
