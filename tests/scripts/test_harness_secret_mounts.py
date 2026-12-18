"""Checkout mounts stay, and secret files on them read as empty.

scripts/harness_secret_mounts.py writes the compose override. scripts/safe_docker_build.sh
passes that override for the governor, mind, durable-runs, and cocreation-signals.
File contents never enter the override.
"""
from __future__ import annotations

import errno
import importlib.util
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "harness_secret_mounts.py"
WRAPPER = ROOT / "scripts" / "safe_docker_build.sh"

_spec = importlib.util.spec_from_file_location("harness_secret_mounts", SCRIPT)
assert _spec and _spec.loader
mounts = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mounts
_spec.loader.exec_module(mounts)


def test_secret_names_skip_the_committed_example() -> None:
    assert mounts.is_secret_env_name(".env")
    assert mounts.is_secret_env_name(".env.local")
    assert mounts.is_secret_env_name(".env.bak")
    assert not mounts.is_secret_env_name(".env_example")
    assert not mounts.is_secret_env_name("config.env")
    assert not mounts.is_secret_env_name("readme.md")


def test_walk_finds_secret_files_and_skips_examples_and_git(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "services" / "hub").mkdir(parents=True)
    (checkout / ".git").mkdir()
    (checkout / "services" / "hub" / ".env").write_text("CANARY_SECRET_VALUE_XYZ\n", encoding="utf-8")
    (checkout / "services" / "hub" / ".env_example").write_text("example\n", encoding="utf-8")
    (checkout / "services" / "hub" / ".env.local").write_text("also-secret\n", encoding="utf-8")
    (checkout / ".git" / ".env").write_text("git-secret\n", encoding="utf-8")
    (checkout / ".env").symlink_to(checkout / "services" / "hub" / ".env")

    found = mounts.secret_env_files(checkout)
    assert found == [".env", "services/hub/.env", "services/hub/.env.local"]


def test_override_covers_both_mounts_and_never_contains_the_secret(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "services" / "hub").mkdir(parents=True)
    secret = checkout / "services" / "hub" / ".env"
    secret.write_text("CANARY_SECRET_VALUE_XYZ\n", encoding="utf-8")
    (checkout / "services" / "hub" / ".env_example").write_text("keep me\n", encoding="utf-8")
    blank = tmp_path / "blank-dir" / "blank"
    out = tmp_path / "docker-compose.secret-mounts.yml"

    count = mounts.write_override(checkout=checkout, blank=blank, out=out)
    text = out.read_text(encoding="utf-8")

    assert count == 1
    assert blank.read_bytes() == b""
    assert stat.S_IMODE(blank.stat().st_mode) == 0o644
    assert "CANARY_SECRET_VALUE_XYZ" not in text
    assert ".env_example" not in text
    assert f'"{blank.resolve().as_posix()}:/repo/services/hub/.env:ro"' in text
    assert f'"{blank.resolve().as_posix()}:/mnt/scripts/Orion-Sapienform/services/hub/.env:ro"' in text
    assert "harness-governor:" in text


def test_empty_tree_writes_a_merge_that_adds_nothing(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env_example").write_text("only an example\n", encoding="utf-8")
    text = mounts.render_override([], tmp_path / "blank")
    assert text == (
        "# orion-secret-cover-roots: /repo /mnt/scripts/Orion-Sapienform\n"
        "services:\n  harness-governor: {}\n"
    )


def test_repo_mount_is_the_last_assignment_and_nothing_else(tmp_path: Path) -> None:
    root = tmp_path / ".env"
    service = tmp_path / "service.env"
    root.write_text("OTHER=nope\nHARNESS_REPO_MOUNT=/first\n", encoding="utf-8")
    service.write_text('export HARNESS_REPO_MOUNT="/second"\nTOKEN=should-not-matter\n', encoding="utf-8")
    assert mounts.read_repo_mount([root, service]) == "/second"
    assert mounts.read_repo_mount([]) is None


def test_blank_inside_the_checkout_is_refused(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(SystemExit):
        mounts.write_override(checkout=checkout, blank=checkout / "blank", out=tmp_path / "out.yml")


def test_unreadable_pycache_is_skipped_and_other_dirs_refuse(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can list a mode 000 directory")
    checkout = tmp_path / "checkout"
    pyc = checkout / "pkg" / "__pycache__"
    pyc.mkdir(parents=True)
    (checkout / ".env").write_text("x\n", encoding="utf-8")
    os.chmod(pyc, 0)
    try:
        assert mounts.secret_env_files(checkout) == [".env"]
    finally:
        os.chmod(pyc, 0o755)
    hidden = checkout / "private"
    hidden.mkdir()
    os.chmod(hidden, 0)
    try:
        with pytest.raises(SystemExit, match="cannot list"):
            mounts.secret_env_files(checkout)
    finally:
        os.chmod(hidden, 0o755)


def test_a_directory_that_vanishes_mid_walk_is_skipped(tmp_path: Path, monkeypatch) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "services").mkdir(parents=True)
    (checkout / ".env").write_text("x\n", encoding="utf-8")
    real_walk = os.walk

    def walk(root, followlinks=False, onerror=None):
        if onerror is not None:
            onerror(FileNotFoundError(errno.ENOENT, "No such file or directory", str(checkout / "gone")))
        yield from real_walk(root, followlinks=followlinks, onerror=onerror)

    monkeypatch.setattr(mounts.os, "walk", walk)
    assert mounts.secret_env_files(checkout) == [".env"]


def test_missing_checkout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        mounts.secret_env_files(tmp_path / "missing")


def _git_repo(path: Path, service: str) -> None:
    service_dir = path / "services" / service
    service_dir.mkdir(parents=True)
    (service_dir / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (path / ".env").write_text("", encoding="utf-8")
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    remote = path.parent / f"{path.name}.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=path, check=True)
    subprocess.run(["git", "push", "-qu", "origin", "main"], cwd=path, check=True)


def _fake_docker(bin_dir: Path) -> None:
    fake = bin_dir / "docker"
    fake.write_text("#!/bin/sh\necho fake-docker \"$@\"\nexit 0\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)


def test_wrapper_covers_the_governor_checkout_and_hides_values(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    primary.mkdir()
    _git_repo(primary, "orion-harness-governor")
    checkout = tmp_path / "checkout"
    (checkout / "services" / "hub").mkdir(parents=True)
    (checkout / "services" / "hub" / ".env").write_text("CANARY_SECRET_VALUE_XYZ\n", encoding="utf-8")
    (checkout / "services" / "hub" / ".env_example").write_text("example\n", encoding="utf-8")
    (primary / "services" / "orion-harness-governor" / ".env").write_text(
        f"HARNESS_REPO_MOUNT={checkout}\n", encoding="utf-8"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_docker(fake_bin)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
    }
    env.pop("CLAUDECODE", None)
    env.pop("ORION_DEPLOY_ASK", None)
    proc = subprocess.run(
        ["sh", str(WRAPPER), "orion-harness-governor", "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fake-docker" in proc.stdout
    assert "docker-compose.secret-mounts.yml" in proc.stdout
    written = (primary / "services" / "orion-harness-governor" / "docker-compose.secret-mounts.yml").read_text(
        encoding="utf-8"
    )
    assert "CANARY_SECRET_VALUE_XYZ" not in written
    assert "/repo/services/hub/.env:ro" in written
    assert ".env_example" not in written
    assert (home / ".orion" / "harness-secret-blank").read_bytes() == b""


def test_wrapper_refuses_to_start_when_the_checkout_is_missing(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    primary.mkdir()
    _git_repo(primary, "orion-harness-governor")
    missing = tmp_path / "no-such-checkout"
    (primary / "services" / "orion-harness-governor" / ".env").write_text(
        f"HARNESS_REPO_MOUNT={missing}\n", encoding="utf-8"
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_docker(fake_bin)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path / "home"),
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
    }
    env.pop("CLAUDECODE", None)
    proc = subprocess.run(
        ["sh", str(WRAPPER), "orion-harness-governor", "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "fake-docker" not in proc.stdout
    assert "not a directory" in proc.stderr


def test_other_services_do_not_get_the_cover(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    primary.mkdir()
    _git_repo(primary, "orion-fake-service")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_docker(fake_bin)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path / "home"),
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
    }
    env.pop("CLAUDECODE", None)
    proc = subprocess.run(
        ["sh", str(WRAPPER), "orion-fake-service", "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "docker-compose.secret-mounts.yml" not in proc.stdout


def _compose_service_key(text: str) -> str:
    in_services = False
    for line in text.splitlines():
        if line.startswith("services:"):
            in_services = True
            continue
        if not in_services or not line.startswith("  ") or line.startswith("    "):
            continue
        if line.rstrip().endswith(":"):
            key = line.strip()[:-1]
            if key != "app-net":
                return key
    raise AssertionError("compose file has no service key")


def test_cover_spec_matches_the_compose_binds() -> None:
    """The hand list has to match the service key and the bind destinations."""
    expected = {
        "orion-harness-governor": ("harness-governor", ("/repo", "/mnt/scripts/Orion-Sapienform")),
        "orion-mind": ("mind", ("/repo", "/mnt/scripts/Orion-Sapienform")),
        "orion-durable-runs": ("durable-runs", ("/mnt/scripts/Orion-Sapienform",)),
        "orion-cocreation-signals": ("cocreation-signals", ("/repo",)),
    }
    assert set(expected) == set(mounts.COVERS)
    for service, (key, roots) in expected.items():
        text = (ROOT / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert _compose_service_key(text) == key
        assert mounts.COVERS[service].compose_key == key
        assert mounts.container_roots(service, []) == roots
        for root in roots:
            # Literal dest (:/repo:ro) or a default inside ${VAR:-/repo}:ro.
            assert f":{root}:ro" in text or f":-{root}}}:ro" in text


def test_wrapper_case_is_exactly_the_cover_map() -> None:
    wrapper = WRAPPER.read_text(encoding="utf-8")
    block = wrapper.split('case "$SERVICE" in', 1)[1].split("esac", 1)[0]
    names = set(re.findall(r"orion-[a-z0-9-]+", block))
    assert names == set(mounts.COVERS)


def test_compose_and_wrapper_name_the_cover() -> None:
    compose = (ROOT / "services" / "orion-harness-governor" / "docker-compose.yml").read_text(encoding="utf-8")
    wrapper = WRAPPER.read_text(encoding="utf-8")
    assert "harness_secret_mounts.py" in compose
    assert "harness_secret_mounts.py" in wrapper
    for service in ("orion-mind", "orion-durable-runs", "orion-cocreation-signals"):
        assert service in wrapper
        other = (ROOT / "services" / service / "docker-compose.yml").read_text(encoding="utf-8")
        assert "harness_secret_mounts.py" in other
    assert "orion-mesh-guardian" not in wrapper.split("case \"$SERVICE\" in", 1)[1].split("esac", 1)[0]
    assert "docker-compose.secret-mounts.yml" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    readme = (ROOT / "services" / "orion-harness-governor" / "README.md").read_text(encoding="utf-8")
    assert "scripts/safe_docker_build.sh orion-harness-governor config" in readme
    assert "scripts/safe_docker_build.sh orion-harness-governor up -d --build" in readme
    for root in mounts.CONTAINER_ROOTS:
        assert f":{root}:ro" in compose
    assert ":/root/.fcc:ro" in compose


def test_check_covered_cli_refuses_a_missing_mount(tmp_path: Path) -> None:
    override = tmp_path / "override.yml"
    override.write_text('      - "/tmp/blank:/repo/.env:ro"\n', encoding="utf-8")
    missing = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-covered", "--out", str(override)],
        input="/repo\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert missing.returncode == 1
    present = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-covered", "--out", str(override)],
        input="/repo\n/mnt/scripts/Orion-Sapienform\n/repo/.env\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert present.returncode == 0, present.stderr
    empty = tmp_path / "empty.yml"
    empty.write_text("services:\n  harness-governor: {}\n", encoding="utf-8")
    zero = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-covered", "--out", str(empty)],
        input="/repo\n/mnt/scripts/Orion-Sapienform\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert zero.returncode == 1
    assert "covers=0" in zero.stderr


def test_missing_cover_mount_is_reported() -> None:
    text = 'services:\n  harness-governor:\n    volumes:\n      - "/tmp/blank:/repo/.env:ro"\n'
    assert mounts.missing_cover_targets(text, ["/repo/.env"]) == []
    missing = mounts.missing_cover_targets(text, ["/repo"])
    assert missing == ["/repo/.env"]


def test_compose_merge_keeps_the_checkout_mounts(tmp_path: Path) -> None:
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0:
        pytest.skip("docker compose is not available")
    base = tmp_path / "docker-compose.yml"
    override = tmp_path / "override.yml"
    base.write_text(
        "services:\n"
        "  harness-governor:\n"
        "    image: busybox\n"
        "    volumes:\n"
        "      - /tmp/checkout:/repo:ro\n"
        "      - /tmp/checkout:/mnt/scripts/Orion-Sapienform:ro\n"
        "      - /tmp/fcc:/root/.fcc:ro\n",
        encoding="utf-8",
    )
    override.write_text(
        "services:\n"
        "  harness-governor:\n"
        "    volumes:\n"
        '      - "/tmp/blank:/repo/.env:ro"\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["docker", "compose", "-f", str(base), "-f", str(override), "config"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    targets = re.findall(r"target: (\S+)", proc.stdout)
    sources = re.findall(r"source: (\S+)", proc.stdout)
    assert targets.count("/repo") == 1
    assert "/mnt/scripts/Orion-Sapienform" in targets
    assert "/root/.fcc" in targets
    assert "/repo/.env" in targets
    assert sources.count("/tmp/checkout") == 2
    assert "/tmp/fcc" in sources
    assert "/tmp/blank" in sources
    assert proc.stdout.count("read_only: true") >= 4


def _cover_via_wrapper(tmp_path: Path, service: str, env_line: str) -> tuple[subprocess.CompletedProcess[str], str]:
    primary = tmp_path / "primary"
    primary.mkdir()
    _git_repo(primary, service)
    checkout = tmp_path / "checkout"
    (checkout / "services" / "hub").mkdir(parents=True)
    (checkout / "services" / "hub" / ".env").write_text("CANARY_SECRET_VALUE_XYZ\n", encoding="utf-8")
    (primary / "services" / service / ".env").write_text(env_line, encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_docker(fake_bin)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
    }
    env.pop("CLAUDECODE", None)
    env.pop("ORION_DEPLOY_ASK", None)
    proc = subprocess.run(
        ["sh", str(WRAPPER), service, "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    written = ""
    override = primary / "services" / service / "docker-compose.secret-mounts.yml"
    if override.is_file():
        written = override.read_text(encoding="utf-8")
    return proc, written


def test_wrapper_covers_mind_on_both_checkout_paths(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    proc, written = _cover_via_wrapper(
        tmp_path, "orion-mind", f"ORION_HOST_REPO_ROOT={checkout}\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert "CANARY_SECRET_VALUE_XYZ" not in written
    assert "mind:" in written
    assert "/repo/services/hub/.env:ro" in written
    assert "/mnt/scripts/Orion-Sapienform/services/hub/.env:ro" in written


def test_wrapper_covers_durable_runs_on_its_one_checkout_path(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    proc, written = _cover_via_wrapper(
        tmp_path,
        "orion-durable-runs",
        f"ORION_DIG_NOW_ROOT_HOST={checkout}\nORION_DIG_NOW_ROOT=/dig-root\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "durable-runs:" in written
    assert "/dig-root/services/hub/.env:ro" in written
    assert "/repo/services/hub/.env:ro" not in written
    assert "/mnt/scripts/Orion-Sapienform/services/hub/.env:ro" not in written


def test_wrapper_covers_cocreation_on_repo_only(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    proc, written = _cover_via_wrapper(
        tmp_path,
        "orion-cocreation-signals",
        f"COCREATION_SIGNALS_REPO_HOST_PATH={checkout}\nCOCREATION_SIGNALS_REPO_PATH=/repo\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "cocreation-signals:" in written
    assert "/repo/services/hub/.env:ro" in written
    assert "/mnt/scripts/Orion-Sapienform/" not in written


def test_cocreation_without_a_host_path_refuses(tmp_path: Path) -> None:
    proc, written = _cover_via_wrapper(tmp_path, "orion-cocreation-signals", "OTHER=1\n")
    assert proc.returncode != 0
    assert "fake-docker" not in proc.stdout
    assert "COCREATION_SIGNALS_REPO_HOST_PATH is unset" in proc.stderr
    assert written == ""


def test_one_declared_root_is_enough_for_the_post_up_check(tmp_path: Path) -> None:
    override = tmp_path / "override.yml"
    override.write_text(
        "# orion-secret-cover-roots: /dig-root\n"
        "services:\n  durable-runs:\n    volumes:\n"
        '      - "/tmp/blank:/dig-root/.env:ro"\n',
        encoding="utf-8",
    )
    present = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-covered", "--out", str(override)],
        input="/dig-root\n/dig-root/.env\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert present.returncode == 0, present.stderr
    missing_root = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-covered", "--out", str(override)],
        input="/dig-root/.env\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert missing_root.returncode == 1
    assert "checkout_mounts_absent=/dig-root" in missing_root.stderr


def test_readme_names_the_check_that_shows_the_blank_file() -> None:
    """A search for the blank name in /proc/mounts is empty on a covered container."""
    readme = (ROOT / "services" / "orion-harness-governor" / "README.md").read_text(encoding="utf-8")
    assert "/proc/mounts` inside the container lists the blank file" not in readme
    assert "/proc/1/mountinfo" in readme
    assert "Mounts.Source" in readme
    assert "wc -c` failing is an error, not a zero" in readme
    assert "ORION_DIG_NOW_ROOT" in readme
    assert "COCREATION_SIGNALS_REPO_PATH" in readme
