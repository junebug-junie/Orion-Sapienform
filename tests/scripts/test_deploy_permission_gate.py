"""No Claude session deploys without Juniper's yes: the hook, its installer, and the two deploy scripts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts" / "hooks" / "deploy_permission_gate.py"
INSTALLER = ROOT / "scripts" / "install_deploy_permission_gate.py"
ASK = 'ORION_DEPLOY_ASK="Restarts Hub, chat is down about a minute."'

# docker inspect: orion-* containers are compose services, scratch-* exist but are not, others do not exist.
FAKE_DOCKER = """#!/bin/sh
for last; do :; done
case "$last" in
  orion-*) echo orion-project ;;
  scratch-*) echo "<no value>" ;;
  *) echo "Error: No such object: $last" >&2; exit 1 ;;
esac
"""


@pytest.fixture
def live(tmp_path: Path) -> dict[str, Path]:
    """A primary checkout whose pull deploys, a linked worktree of it, and docker."""
    primary, worktree, bin_dir = tmp_path / "primary", tmp_path / "wt", tmp_path / "bin"
    primary.mkdir()
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    (bin_dir / "docker").chmod(0o755)

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args],
                       cwd=primary, check=True, capture_output=True)
    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "init")
    git("worktree", "add", "-q", str(worktree), "-b", "feat/x")
    (primary / ".orion").mkdir()
    (primary / ".orion" / "post-merge-rebuild-enabled").touch()
    return {"primary": primary, "wt": worktree, "bin": bin_dir, "tmp": tmp_path}


def _hook(live: dict[str, Path], command: str, cwd: str = "primary") -> tuple[str | None, str]:
    env = {**os.environ, "PATH": f"{live['bin']}:{os.environ['PATH']}", "HOME": str(live["tmp"])}
    env.pop("ORION_POST_MERGE_REBUILD", None)
    proc = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(
        {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(live[cwd])}),
        env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    if not proc.stdout:
        return None, ""
    out = json.loads(proc.stdout)["hookSpecificOutput"]
    return out["permissionDecision"], out["permissionDecisionReason"]


DEPLOYS = [
    "git pull",
    "git pull --ff-only origin main",
    "git fetch && git merge --ff-only origin/main",
    "rtk git pull",
    "cd {wt} && git status; cd {primary} && git pull",
    "git -C {primary} pull",
    "D={primary}; git -C $D pull",
    'git -C "$SOMEWHERE" pull',
    "(cd {wt} && git status); git pull",
    "if true; then git pull; fi",
    "echo $(git pull)",
    'out="$(git pull 2>&1)"',
    "timeout 600 git pull > /tmp/log 2>&1 &",
    "bash -c 'cd {primary} && git pull'",
    "bash <<'EOF'\ngit pull\nEOF",
    "echo 'git pull' | bash",
    "scripts/safe_docker_build.sh orion-hub up -d --build",
    "cd {primary} && ./scripts/safe_docker_build.sh orion-hub restart",
    "scripts/rebuild_services_from_git_diff.sh",
    "bash scripts/rebuild_services_from_git_diff.sh --services 'orion-hub'",
    "docker compose -f services/orion-hub/docker-compose.yml up -d",
    "docker compose --env-file .env -f a.yml down",
    'DC="docker compose"; $DC up -d',
    "docker-compose up -d",
    "docker restart orion-athena-hub",
    "docker container stop orion-athena-hub",
    "sudo docker kill orion-athena-hub",
    "docker rm -f orion-athena-hub",
    "docker ps -q | xargs docker restart",
    "docker run -d --restart unless-stopped --name x img",
    "docker run -d --name orion-athena-hub img",
    "docker restart $(docker ps -q)",
    "ssh circe@circe 'cd /mnt/scripts/Orion-Sapienform && git pull'",
    "ssh -o BatchMode=yes circe@circe docker restart vllm",
    "ssh circe@circe <<'EOF'\ncd /x\ndocker compose up -d\nEOF",
    "ssh circe@circe 'bash -s' <<'EOF'\ngit pull\nEOF",
    "make -C services/orion-hub up",
    "sudo systemctl restart orion-x.service",
    "systemctl --user stop orion-x",
    "curl -X POST localhost:8080/api/debug/container-bringup -d '{{}}'",
    "tmux send-keys -t main 'git pull' Enter",
    "tmux send-keys -t main git pull Enter",
    "python3 -c \"import subprocess; subprocess.run(['docker', 'restart', 'x'])\"",
    "python3 - <<'EOF'\nimport subprocess\nsubprocess.run(['git', 'pull'])\nEOF",
    "python3 scripts/install_deploy_permission_gate.py --remove",
]

HARMLESS = [
    "git status && git fetch origin main",
    "git -C {wt} pull",
    "cd {wt} && git merge origin/main",
    "git merge --abort",
    "git log --grep 'git pull'",
    "git commit -m 'docs: git pull deploys; docker compose up -d too'",
    "git commit -F - <<'EOF'\ndocker compose up -d\ngit pull\nEOF",
    "cat > notes.md <<'EOF'\ngit pull\ndocker restart orion-athena-hub\nEOF",
    "rg 'docker compose up' scripts | head",
    "echo hi # then git pull",
    "# don't git pull\nls",
    "gh pr list; gh pr view 12",
    "docker ps; docker logs orion-athena-hub; docker exec orion-athena-hub ls",
    "docker compose -f a.yml ps",
    "docker compose -f a.yml up --dry-run",
    "docker rm -f scratch-pg",
    "docker stop -t 5 never-existed",
    "docker run -d --rm --name orion-pg-test postgres:15",
    "bash -n scripts/rebuild_services_from_git_diff.sh",
    "ORION_SAFE_BUILD_PREFLIGHT_ONLY=1 scripts/safe_docker_build.sh orion-hub up -d",
    "scripts/safe_docker_build.sh orion-hub build",
    "scripts/safe_docker_build.sh orion-hub logs --tail 50",
    "scripts/rebuild_services_from_git_diff.sh --dry-run",
    "ssh circe@circe 'docker ps; nvidia-smi'",
    "make check-single-consumer; make worktree-status; make prune-merged-worktrees",
    "systemctl status docker",
    "python3 -m pytest tests -q",
    "python3 - <<'EOF'\nprint('docker restart x; git pull')\nEOF",
    "echo 'unterminated",
]


def _fill(command: str, live: dict[str, Path]) -> str:
    return command.replace("{primary}", str(live["primary"])).replace("{wt}", str(live["wt"])).replace("{{}}", "{}")


@pytest.mark.parametrize("command", DEPLOYS)
def test_a_deploy_without_the_reason_is_refused(live, command):
    decision, reason = _hook(live, _fill(command, live))
    assert decision == "deny", command
    assert "Only Juniper can approve" in reason


@pytest.mark.parametrize("command", HARMLESS)
def test_ordinary_work_is_left_alone(live, command):
    assert _hook(live, _fill(command, live)) == (None, "")


@pytest.mark.parametrize("command", [
    f"{ASK} git pull",
    f"cd /tmp; {ASK} docker restart orion-athena-hub",
    f"export {ASK}; git pull && docker restart orion-athena-hub",
    f"{ASK} ssh circe@circe 'docker restart vllm'",
    f"{ASK} bash -c 'git pull'",
    f"env {ASK} scripts/safe_docker_build.sh orion-hub up -d",
])
def test_with_the_reason_juniper_is_asked_and_never_auto_allowed(live, command):
    decision, reason = _hook(live, command)
    assert decision == "ask"
    assert "Restarts Hub, chat is down about a minute." in reason


@pytest.mark.parametrize("command", [
    "ORION_DEPLOY_ASK=1 git pull",                       # says nothing
    f"{ASK}; git pull",                                  # set, not exported: the scripts would not see it
    f"{ASK} echo hi && git pull",                        # on another command
    f"{ASK} docker restart orion-a && docker restart orion-b",   # only one of two covered
])
def test_a_reason_that_does_not_cover_the_deploy_is_refused(live, command):
    assert _hook(live, command)[0] == "deny"


def test_a_deploy_inside_a_script_file_is_found(live):
    script = live["tmp"] / "go.sh"
    script.write_text("#!/bin/bash\nset -e\nCMD=up\ndocker compose -f x.yml $CMD -d\n")
    script.chmod(0o755)
    for command in (f"bash {script}", str(script), f"source {script}"):
        decision, reason = _hook(live, command)
        assert decision == "deny" and "inside go.sh" in reason


def test_the_pull_prompt_names_the_services_from_the_real_diff(live):
    """The service list comes from the planner, so Claude cannot understate it."""
    primary, tmp = live["primary"], live["tmp"]

    def git(*args: str, cwd: Path = primary) -> None:
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args],
                       cwd=cwd, check=True, capture_output=True)
    (primary / "scripts").mkdir()
    (primary / "scripts" / "rebuild_affected_services.py").write_text(
        "import sys\nprint('\\n'.join(p.split('/')[1] for p in sys.argv if p.startswith('services/')))\n")
    git("init", "--bare", "-q", str(tmp / "remote.git"))
    git("remote", "add", "origin", str(tmp / "remote.git"))
    git("push", "-q", "origin", "main")
    git("clone", "-q", "-b", "main", str(tmp / "remote.git"), str(tmp / "other"))
    (tmp / "other" / "services" / "orion-durable-runs").mkdir(parents=True)
    (tmp / "other" / "services" / "orion-durable-runs" / "a.py").write_text("x = 1\n")
    git("add", "-A", cwd=tmp / "other")
    git("commit", "-qm", "change", cwd=tmp / "other")
    git("push", "-q", "origin", "main", cwd=tmp / "other")
    (tmp / ".orion").mkdir()
    (tmp / ".orion" / "post_pull_deployed_head").write_text("abc\npending=orion-mind\n")

    decision, reason = _hook(live, f"{ASK} git pull")
    assert decision == "ask"
    assert "1 new commits. Services it would rebuild: orion-durable-runs, orion-mind." in reason


# --- second layer: the deploy scripts --------------------------------------------------------------

def _script(tmp_path: Path, name: str, args: list[str], **env: str) -> subprocess.CompletedProcess:
    """Run a copy of a deploy script in an empty repo: past the gate it stops for other reasons."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "other", str(repo)], check=True)
    target = repo / "scripts" / name
    target.write_bytes((ROOT / "scripts" / name).read_bytes())
    (repo / "scripts" / "rebuild_affected_services.py").write_text("")
    return subprocess.run(["bash", str(target), *args], cwd=repo, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "HOME": str(tmp_path), "ORION_REBUILD_LOG": str(tmp_path / "log"), **env})


@pytest.mark.parametrize("name,args", [
    ("safe_docker_build.sh", ["orion-hub", "up", "-d"]),
    ("safe_docker_build.sh", ["orion-hub", "restart"]),
    ("rebuild_services_from_git_diff.sh", []),
])
def test_deploy_scripts_refuse_an_unasked_claude_session_only(tmp_path, name, args):
    refused = _script(tmp_path, name, args, CLAUDECODE="1")
    assert refused.returncode == 1 and "Juniper was not asked" in refused.stderr
    for env in ({}, {"CLAUDECODE": "1", "ORION_DEPLOY_ASK": "Restarts Hub."}):
        assert "Juniper was not asked" not in _script(tmp_path, name, args, **env).stderr


def test_claude_may_still_build_and_dry_run(tmp_path):
    for name, args in (("safe_docker_build.sh", ["orion-hub", "build"]),
                       ("rebuild_services_from_git_diff.sh", ["--dry-run"])):
        assert "Juniper was not asked" not in _script(tmp_path, name, args, CLAUDECODE="1").stderr


# --- installer ---------------------------------------------------------------------------------------

def _install(home: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(INSTALLER), *args], capture_output=True, text=True,
                          env={**os.environ, "CLAUDE_CONFIG_DIR": str(home)})


def test_installer_keeps_other_settings_repeats_safely_and_reverses(tmp_path):
    other = {"matcher": "Bash", "hooks": [{"type": "command", "command": "bash rtk.sh"}]}
    original = {"model": "opus", "hooks": {"PreToolUse": [other], "SessionStart": []}}
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(original))
    assert _install(tmp_path, "--check").returncode == 1
    for _ in range(2):
        assert _install(tmp_path).returncode == 0
    data = json.loads(settings.read_text())
    assert data["model"] == "opus" and data["hooks"]["PreToolUse"][1:] == [other]
    assert len(list(tmp_path.glob("settings.json.bak-*"))) == 1
    assert _install(tmp_path, "--check").returncode == 0

    # The registered command works, and a missing hook file does not block every command.
    command = data["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    payload = json.dumps({"tool_input": {"command": "docker compose up -d"}, "cwd": "/"})
    run = lambda: subprocess.run(["sh", "-c", command], input=payload, capture_output=True, text=True)
    assert '"deny"' in run().stdout
    (tmp_path / "hooks" / "deploy_permission_gate.py").unlink()
    assert (run().returncode, run().stdout) == (0, "")

    assert _install(tmp_path, "--remove").returncode == 0
    assert json.loads(settings.read_text()) == original
