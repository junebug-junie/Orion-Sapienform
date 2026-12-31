"""No Claude session deploys without Juniper's yes: the hook, its installer, and the two deploy scripts."""
from __future__ import annotations

import importlib.util
import json
import os
import pty
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts" / "hooks" / "deploy_permission_gate.py"
INSTALLER = ROOT / "scripts" / "install_deploy_permission_gate.py"
ASK = 'ORION_DEPLOY_ASK="Restarts Hub, chat is down about a minute."'

# docker inspect: orion-* containers are compose services, scratch-* exist but are not, others do not exist.
FAKE_DOCKER = """#!/bin/sh
[ -n "$FAKE_DOCKER_HANGS" ] && sleep 60
if [ "$1" = ps ]; then
  printf 'orion-athena-hub\\tUp 3 hours\\t/live/services/orion-hub/docker-compose.yml\\n'
  printf 'orion-athena-mind\\tUp 2 days\\t/live/services/orion-mind/docker-compose.yml\\n'
  exit 0
fi
shift 3
rc=0
for name; do
  case "$name" in
    orion-*) echo "/$name orion-project" ;;
    scratch-*) echo "/$name <no value>" ;;
    *) echo "Error: No such object: $name" >&2; rc=1 ;;
  esac
done
exit $rc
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
    (tmp_path / "remote.sh").write_text("docker restart orion-athena-hub\n")
    (tmp_path / "wrapper.sh").write_text('exec scripts/safe_docker_build.sh orion-hub "$@"\n')
    (tmp_path / "installer.sh").write_text("#!/bin/sh\nsystemctl restart orion-x\n")
    (tmp_path / "installer.sh").chmod(0o755)
    return {"primary": primary, "wt": worktree, "bin": bin_dir, "tmp": tmp_path}


def test_a_hung_docker_still_gets_an_answer_before_the_hook_times_out(live):
    """A hook that times out lets the command run, so many names must not mean many waits."""
    start = time.monotonic()
    names = " ".join(f"orion-{i}" for i in range(20))
    assert _hook(live, f"docker restart {names}", FAKE_DOCKER_HANGS="1")[0] == "deny"
    assert time.monotonic() - start < 20


def test_a_script_that_calls_itself_is_read_once(live):
    script = live["tmp"] / "loop.sh"
    script.write_text(f"bash {script} a\nbash {script} b\n" * 25 + "docker restart orion-athena-hub\n")
    start = time.monotonic()
    assert _hook(live, f"bash {script}")[0] == "deny"
    assert time.monotonic() - start < 10


def _hook(live: dict[str, Path], command: str, cwd: str = "primary", **extra: str) -> tuple[str | None, str]:
    env = {**os.environ, **extra, "PATH": f"{live['bin']}:{os.environ['PATH']}", "HOME": str(live["tmp"])}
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
    "python3 -c \"import subprocess; subprocess.run(['docker', 'restart', 'orion-athena-hub'])\"",
    "python3 - <<'EOF'\nimport subprocess\nsubprocess.run(['git', 'pull'])\nEOF",
    "python3 scripts/install_deploy_permission_gate.py --remove",
    # Found by the review of this change, each one a form sessions really write:
    "ssh hecate 'cd /mnt/scripts/Orion-Sapienform && services/orion-vllm-host/scripts/not-here.sh up -d'",
    "ssh circe bash -s < {tmp}/remote.sh",
    "bash < {tmp}/remote.sh",
    "git commit -m \"$(cat <<'EOF'\nfix: don't wait\nEOF\n)\" && docker restart orion-athena-hub",
    "gh pr comment 1 --body \"$(cat <<'EOF'\nOrion's point holds\nEOF\n)\"\ndocker restart orion-athena-hub",
    "echo $'it\\'s'; docker restart orion-athena-hub",
    "echo \"oops; docker restart orion-athena-hub",
    "cat > {tmp}/new.sh <<'EOF'\ndocker restart orion-athena-hub\nEOF\nbash {tmp}/new.sh",
    "bash {tmp}/wrapper.sh up -d",
    "docker ps -q | xargs -I{} sh -c 'docker restart {}'",
    "DOCKER_HOST=ssh://circe docker restart only-there",
    "export DOCKER_HOST=ssh://circe; docker restart only-there",
    "function r { docker restart orion-athena-hub; }; r",
    "r() { docker restart orion-athena-hub; }; r",
    "trap 'docker restart orion-athena-hub' EXIT",
    "${DOCKER:-docker} restart orion-athena-hub",
    "$(which docker) restart orion-athena-hub",
    "docker compose -f a.yml run -d hub",
    "docker exec orion-athena-hub kill 1",
    "systemctl --user enable --now orion-x",
    "ssh circe sudo reboot",
    "ssh circe ./only-there/restart_lanes.sh",
    "cd {wt}; pushd {primary} && git pull",
    "git --git-dir={primary}/.git --work-tree={primary} pull",
    "cd {wt}; env -C {primary} git pull",
    "ORION_DEPLOY_ASK=\"Restarts Hub, one minute.\" tmux new-session -d 'git pull'",
    # Help or a dry run that is only a flag's value (Orion's review of PR #5762, question 8):
    "git merge -m -h origin/main",
    "git merge -m --abort origin/main",
    "git merge --file --dry-run origin/main",
    "scripts/rebuild_services_from_git_diff.sh --base -h",
    "scripts/rebuild_services_from_git_diff.sh --base --dry-run",
    "docker compose --profile --dry-run up -d",
    "git merge -nm -h origin/main",
    "docker compose run -d hub cmd --dry-run",
    "docker compose run -d hub cmd --help",
    "docker compose run -d --name --dry-run hub",
    "docker compose run -d -e --dry-run hub",
    "docker compose up -d --no-attach --help",
    "docker compose down --rmi --dry-run",
    "docker compose --workdir /srv/x up -d",
]

HARMLESS = [
    "git status && git fetch origin main",
    "git -C {wt} pull",
    "cd {wt} && git merge origin/main",
    "git merge --abort",
    "git pull --help",
    "git merge origin/main -h",
    "git pull --dry-run --no-rebase",
    "scripts/rebuild_services_from_git_diff.sh -h",
    "scripts/rebuild_services_from_git_diff.sh --base HEAD~1 --dry-run",
    "docker compose --dry-run up -d",
    "docker compose up -d --dry-run",
    "docker compose run -d --dry-run hub",
    "docker compose run --help",
    "docker compose down -v --dry-run",
    "git pull --ff-only --dry-run",
    "git pull --rebase --help",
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
    "scripts/rebuild_services_from_git_diff.sh --list-only --dry-run",
    "ssh circe@circe 'docker ps; nvidia-smi'",
    "make check-single-consumer; make worktree-status; make prune-merged-worktrees",
    "systemctl status docker",
    "python3 -m pytest tests -q",
    "python3 - <<'EOF'\nprint('docker restart x; git pull')\nEOF",
    "echo 'unterminated",
    "{tmp}/installer.sh --check",
    "docker run -d --name d1-pg-$$ postgres:15; docker stop d1-pg-$$",
    "docker rm -f $(docker ps -aq --filter name=pgtest)",
    "N=pgtest-$(date +%s); docker rm -f $N",
    "docker compose -p testproj -f /tmp/t.yml down",
    "scripts/safe_docker_build.sh orion-hub logs --tail 50 up",
    "curl -s localhost:8080/api/debug/container-bringup/status",
    "python3 - <<'EOF'\nimport subprocess\nprint(subprocess.run(['docker', 'ps'])); print('then git pull')\nEOF",
    "python3 - <<'EOF'\nimport subprocess\nsubprocess.run(['git', 'log', '--grep', 'pull'])\nEOF",
    "python3 - <<'EOF'\nimport subprocess\nsubprocess.run(['docker', 'rm', '-f', 'pgtest-1'])\nEOF",
]


def _fill(command: str, live: dict[str, Path]) -> str:
    return command.replace("{primary}", str(live["primary"])).replace("{wt}", str(live["wt"])) \
        .replace("{tmp}", str(live["tmp"])).replace("{{}}", "{}")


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


def test_her_yes_passed_on_by_the_claude_prime_seat_still_asks_her(live):
    """The value .agents/wiki/juniper.md asks for: the command id and her quoted words. It opens the question, no more."""
    ask = """ORION_DEPLOY_ASK='command 3f9a1c0b7d: Juniper says: "yes, deploy orion-hub"'"""
    decision, reason = _hook(live, f"{ask} docker restart orion-athena-hub")
    assert decision == "ask" and 'Juniper says: "yes, deploy orion-hub"' in reason


def test_a_read_grant_beyond_the_standing_yes_is_put_to_her(live):
    """PR #5864: the flag used to take any words a session typed as hers."""
    run = "python3 scripts/apply_orion_readonly_grant.py scripts/sql/x.sql"
    assert _hook(live, run) == (None, "")
    for command in (f"{run} --ask-juniper", "scripts/apply_orion_readonly_grant.py --ask-juniper x.sql", f"rtk {run} --ask-juniper --help",
                    "python3 -m scripts.apply_orion_readonly_grant x.sql --ask-juniper", "python3 -u -m scripts.apply_orion_readonly_grant x.sql --ask-juniper", f"uv run {run} --ask-juniper",
                    "scripts/apply_orion_readonly_grant.py x.sql --dry-run --ask-juniper"):
        assert _hook(live, command)[0] == "deny", command
        decision, reason = _hook(live, f'ORION_DEPLOY_ASK="Lets Orion read the letters table whole." {command}')
        assert decision == "ask" and "beyond your standing yes" in reason and "x.sql" in reason


def test_the_dev_universe_installer_is_read_as_a_restart(live):
    script = ROOT / "orion" / "dev_universe" / "systemd" / "install.sh"
    decision, reason = _hook(live, str(script))
    assert decision == "deny" and "orion-dev-universe-control.service" in reason
    assert _hook(live, f"{script} --check") == (None, "")


@pytest.mark.parametrize("command", [
    "ORION_DEPLOY_ASK=1 git pull",                       # says nothing
    'ORION_DEPLOY_ASK="please approve thisdeploy" git pull',     # three words answer nothing
    f"{ASK}; git pull",                                  # set, not exported: the scripts would not see it
    f"{ASK} echo hi && git pull",                        # on another command
    f"{ASK} docker restart orion-a && docker restart orion-b",   # only one of two covered
])
def test_a_reason_that_does_not_cover_the_deploy_is_refused(live, command):
    assert _hook(live, command)[0] == "deny"


CTX = "mcp__plugin_context-mode_context-mode__ctx_"


@pytest.mark.parametrize("tool,given,expected", [
    ("batch_execute", {"commands": [{"label": "a", "command": "ls"}, {"label": "b", "command": "git pull"}]}, "deny"),
    ("batch_execute", {"commands": json.dumps([{"label": "a", "command": "git pull"}])}, "deny"),
    ("batch_execute", {"commands": [{"label": "a", "command": f"{ASK} git pull"}]}, "ask"),
    ("batch_execute", {"commands": [{"label": "a", "command": "cd {wt}"}, {"label": "b", "command": "git pull"}]}, "deny"),
    ("batch_execute", {"commands": [{"label": "a", "command": "cd {wt} && git pull"}, {"label": "b", "command": "git log"}]}, None),
    ("execute", {"language": "shell", "code": "docker restart orion-athena-hub"}, "deny"),
    ("execute", {"language": "python", "code": "import subprocess\nsubprocess.run(['git', 'pull'])"}, "deny"),
    ("execute", {"language": "python", "code": "print('git pull')"}, None),
    ("execute_file", {"path": "x", "language": "python", "code": "import os\nos.system('docker restart orion-athena-hub')"}, "deny"),
    ("execute_file", {"path": "x", "language": "shell", "code": "git pull"}, "deny"),
    ("execute", {"language": "ruby", "code": "system('git pull')"}, "deny"),
    ("batch", {"commands": ["ls", "git pull"], "queries": ["x"]}, "deny"),
    ("search", {"queries": ["git pull"]}, None),
])
def test_commands_run_through_the_context_mode_tools_are_read_too(live, tool, given, expected):
    given = json.loads(json.dumps(given).replace("{wt}", str(live["wt"])))
    out = _event(live, "PreToolUse", "", "call-1", tool_name=CTX + tool, tool_input=given)
    assert (json.loads(out)["hookSpecificOutput"]["permissionDecision"] if out else None) == expected


def test_the_registered_matcher_covers_the_tools_that_run_commands():
    spec = importlib.util.spec_from_file_location("installer", INSTALLER)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    covered = ["Bash", "Monitor", CTX + "execute", CTX + "batch_execute", CTX + "batch", CTX + "execute_file", "mcp__context-mode__ctx_execute"]
    assert all(re.search(installer.MATCHER, name) for name in covered)
    assert not any(re.search(installer.MATCHER, name) for name in ["BashOutput", "Read", CTX + "search", "mcp__x__execute"])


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
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=primary, capture_output=True, text=True).stdout.strip()
    (tmp / ".orion" / "post_pull_deployed_head").write_text(f"{head}\npending=orion-mind\n")
    # A commit already pulled whose rebuild was refused: the next run includes it, so the prompt must too.
    git("pull", "-q", "origin", "main")
    (tmp / "other" / "services" / "orion-hub").mkdir(parents=True)
    (tmp / "other" / "services" / "orion-hub" / "a.py").write_text("x = 1\n")
    git("add", "-A", cwd=tmp / "other")
    git("commit", "-qm", "hub", cwd=tmp / "other")
    git("push", "-q", "origin", "main", cwd=tmp / "other")

    decision, reason = _hook(live, f"{ASK} git pull")
    assert decision == "ask"
    assert "2 commits not deployed yet. Services it would rebuild: orion-durable-runs, orion-hub, orion-mind." in reason

    # Main is behind: the script would refuse after a yes, so Juniper is not asked.
    (primary / "scripts" / "rebuild_services_from_git_diff.sh").write_text("")
    rebuild = f"{ASK} scripts/rebuild_services_from_git_diff.sh"
    decision, reason = _hook(live, rebuild)
    assert decision == "deny" and "Ask for a git pull instead" in reason
    git("pull", "-q", "origin", "main")
    decision, reason = _hook(live, rebuild)
    assert decision == "ask" and "orion-durable-runs, orion-hub, orion-mind" in reason


# --- what the prompt adds, and what is written down ------------------------------------------------

@pytest.mark.parametrize("command", [
    "scripts/safe_docker_build.sh orion-hub up -d",
    "docker compose -f /live/services/orion-hub/docker-compose.yml up -d",
])
def test_a_one_service_prompt_names_the_running_containers(live, command):
    decision, reason = _hook(live, f"{ASK} {command}")
    assert decision == "ask"
    assert "Running containers this can stop or replace: orion-athena-hub (Up 3 hours)." in reason


def test_a_pull_in_a_checkout_that_deploys_nothing_is_left_alone(live):
    """No marker file, no rebuild: Orion's sandbox checkout is one of these."""
    (live["primary"] / ".orion" / "post-merge-rebuild-enabled").unlink()
    assert _hook(live, "git pull") == (None, "")


def test_the_check_moves_only_the_remote_tracking_ref(live):
    primary, remote = live["primary"], live["tmp"] / "r.git"

    def git(*args: str, cwd: Path = primary) -> str:
        return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args], cwd=cwd,
                              check=True, capture_output=True, text=True).stdout.strip()
    git("init", "--bare", "-q", str(remote))
    git("remote", "add", "origin", str(remote))
    git("push", "-q", "origin", "main")
    git("clone", "-q", "-b", "main", str(remote), str(live["tmp"] / "o"))
    git("commit", "-q", "--allow-empty", "-m", "new", cwd=live["tmp"] / "o")
    git("push", "-q", "origin", "main", cwd=live["tmp"] / "o")
    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    assert _hook(live, "git pull")[0] == "deny"
    assert git("rev-parse", "origin/main") == head                 # a refusal does not fetch
    assert _hook(live, f"{ASK} git pull")[0] == "ask"
    assert git("rev-parse", "origin/main") == git("rev-parse", "main", cwd=live["tmp"] / "o")
    assert (git("rev-parse", "HEAD"), git("status", "--porcelain")) == (head, status)


def _log(live) -> list[dict]:
    return [json.loads(line) for line in (live["tmp"] / ".orion" / "deploy_permission.jsonl").read_text().splitlines()]


def test_every_decision_is_written_down_and_a_run_command_is_her_yes(live):
    _hook(live, "git status")
    _hook(live, "TOKEN=hunter2 docker restart orion-athena-hub")
    asked = f"{ASK} docker restart orion-athena-hub"
    _hook(live, asked)
    log = live["tmp"] / ".orion" / "deploy_permission.jsonl"
    assert [r["event"] for r in _log(live)] == ["refused", "asked"]
    assert "hunter2" not in log.read_text() and log.stat().st_mode & 0o777 == 0o600
    assert _log(live)[1]["claude_says"] == ["Restarts Hub, chat is down about a minute."]

    env = {**os.environ, "HOME": str(live["tmp"])}
    for event, command in (("PostToolUse", "git status"), ("PostToolUse", f"rtk {asked}"), ("PostToolUse", asked)):
        proc = subprocess.run([sys.executable, str(HOOK)], env=env, capture_output=True, text=True, input=json.dumps(
            {"hook_event_name": event, "tool_input": {"command": command}, "cwd": str(live["primary"])}))
        assert (proc.returncode, proc.stdout) == (0, "")
    rows = _log(live)
    assert [r["event"] for r in rows] == ["refused", "asked", "ran"]       # once, not once per event
    assert rows[2]["asked_at"] == rows[1]["at"] and rows[2]["what"] == rows[1]["what"]


def _event(live, event: str, command: str, call: str | None, **extra: str) -> str:
    """One hook call with a session and a call id, as Claude Code sends it."""
    proc = subprocess.run([sys.executable, str(HOOK)], capture_output=True, text=True,
                          env={**os.environ, "PATH": f"{live['bin']}:{os.environ['PATH']}", "HOME": str(live["tmp"])},
                          input=json.dumps({"hook_event_name": event, "session_id": "s1", "tool_use_id": call,
                                            "tool_input": {"command": command}, "cwd": str(live["primary"]), **extra}))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_a_yes_is_never_credited_to_an_earlier_no(live):
    """asked (no), asked again with the same words, ran: only the second question gets the yes."""
    command = f"{ASK} docker restart orion-athena-hub"
    _event(live, "PreToolUse", command, "call-1")            # she says no, so no PostToolUse follows
    _event(live, "PreToolUse", command, "call-2")
    _event(live, "PostToolUse", command, "call-2")
    rows = _log(live)
    assert [(r["event"], r["tool_use_id"]) for r in rows] == [("asked", "call-1"), ("asked", "call-2"), ("ran", "call-2")]
    assert rows[2]["matched_by"] == "tool_use_id"
    # The same sentence under a call that was never asked about is nobody's yes.
    _event(live, "PostToolUse", command, "call-3")
    assert len(_log(live)) == 3


def test_a_mode_that_skips_prompts_is_refused_instead(live):
    command = f"{ASK} docker restart orion-athena-hub"
    for mode, expected in (("bypassPermissions", "deny"), ("auto", "ask"), ("default", "ask"), ("dontAsk", "ask")):
        out = json.loads(_event(live, "PreToolUse", command, mode, permission_mode=mode))["hookSpecificOutput"]
        assert out["permissionDecision"] == expected, mode
    assert [(r["event"], r["permission_mode"]) for r in _log(live)][0] == ("refused", "bypassPermissions")


def test_a_git_that_hangs_does_not_hide_a_pull(live):
    (live["bin"] / "git").write_text("#!/bin/sh\nsleep 60\n")
    (live["bin"] / "git").chmod(0o755)
    (live["primary"] / "services").mkdir()
    start = time.monotonic()
    for command in ("git pull", "cd services && git pull", "git merge origin/main"):
        assert _hook(live, command)[0] == "deny", command
    assert _hook(live, "git pull", cwd="wt") == (None, "")
    assert time.monotonic() - start < 5


def test_an_empty_git_folder_does_not_hide_a_pull(live):
    (live["primary"] / "sub" / ".git").mkdir(parents=True)
    assert _hook(live, "cd sub && git pull")[0] == "deny"


def test_a_log_that_cannot_be_written_does_not_change_the_answer(live):
    (live["tmp"] / ".orion").write_text("a file, not a folder")
    assert _hook(live, "docker restart orion-athena-hub")[0] == "deny"


def test_all_outside_calls_share_one_limit(monkeypatch):
    spec = importlib.util.spec_from_file_location("gate", HOOK)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert gate.DECIDE_SECONDS < 90 - 10       # the installer registers the hook with 90
    gate._give_up_at[0] = time.monotonic() + 0.5
    start = time.monotonic()
    assert [gate._run(["sleep", "5"], 10) for _ in range(5)] == [None] * 5
    assert time.monotonic() - start < 2


def test_the_replay_counts_a_deploy_the_hook_missed(tmp_path):
    now = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    folder = tmp_path / "projects" / "-mnt-scripts-Orion-x"
    folder.mkdir(parents=True)

    def said(session: str, command: str) -> str:
        return json.dumps({"sessionId": session, "timestamp": now, "cwd": "/", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}})
    (folder / "a.jsonl").write_text("\n".join([
        said("seen", "scripts/safe_docker_build.sh orion-hub up -d"), said("hidden", "./mystery")]))
    board = tmp_path / "board.jsonl"
    board.write_text("\n".join(json.dumps({"at": now, "payload": {"session_id": s,
        "thread_summary": "docker compose up -d for services/orion-hub/docker-compose.yml"}}) for s in ("seen", "hidden", "person")))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "replay_deploy_permission_gate.py"),
                          "--projects", str(tmp_path / "projects"), "--board", str(board)], capture_output=True, text=True)
    assert "caught 1, missed 1, no transcript to check 1" in out.stdout, out.stderr


# --- second layer: the deploy scripts --------------------------------------------------------------

def _script(tmp_path: Path, name: str, args: list[str], **env: str) -> subprocess.CompletedProcess:
    """Run a copy of a deploy script in an empty repo: past the gate it stops for other reasons."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "other", str(repo)], check=True)
    target = repo / "scripts" / name
    target.write_bytes((ROOT / "scripts" / name).read_bytes())
    (repo / "scripts" / "rebuild_affected_services.py").write_text("")
    (repo / "scripts" / "hooks").mkdir(exist_ok=True)
    (repo / "scripts" / "hooks" / HOOK.name).write_bytes(HOOK.read_bytes())
    (repo / "scripts" / INSTALLER.name).write_bytes(INSTALLER.read_bytes())
    return subprocess.run(["bash", str(target), *args], cwd=repo, capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL,
                          env={**os.environ, "HOME": str(tmp_path), "ORION_REBUILD_LOG": str(tmp_path / "log"), **env})


@pytest.mark.parametrize("name,args", [
    ("safe_docker_build.sh", ["orion-hub", "up", "-d"]),
    ("safe_docker_build.sh", ["orion-hub", "restart"]),
    ("rebuild_services_from_git_diff.sh", []),
])
def test_deploy_scripts_refuse_an_unasked_claude_session_only(tmp_path, name, args):
    refused = _script(tmp_path, name, args, CLAUDECODE="1")
    assert refused.returncode == 1 and "Juniper was not asked" in refused.stderr
    row = json.loads((tmp_path / ".orion" / "deploy_permission.jsonl").read_text())
    assert row["event"] == "refused" and name in row["what"][0]
    asked = {"CLAUDECODE": "1", "ORION_DEPLOY_ASK": "Restarts Hub."}
    # The variable alone is no yes: with no hook on this account, nobody turned it into a question.
    no_hook = _script(tmp_path, name, args, **asked)
    assert no_hook.returncode == 1 and "nobody was asked" in no_hook.stderr
    assert _install(tmp_path / ".claude").returncode == 0
    for env in ({}, asked):
        stderr = _script(tmp_path, name, args, **env).stderr
        assert "Juniper was not asked" not in stderr and "nobody was asked" not in stderr
    assert "Juniper was not asked" in _script(tmp_path, name, args, CLAUDECODE="1").stderr


def test_a_person_at_a_terminal_is_not_refused(tmp_path):
    """A tmux that a Claude session started passes CLAUDECODE on to Juniper's own shell."""
    main, side = pty.openpty()
    repo_run = _script(tmp_path, "rebuild_services_from_git_diff.sh", ["--dry-run"])   # builds the repo copy
    assert repo_run is not None
    proc = subprocess.run(["bash", str(tmp_path / "repo" / "scripts" / "rebuild_services_from_git_diff.sh")],
                          cwd=tmp_path / "repo", stdin=side, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "HOME": str(tmp_path), "ORION_REBUILD_LOG": str(tmp_path / "log"), "CLAUDECODE": "1"})
    os.close(main)
    os.close(side)
    assert "Juniper was not asked" not in proc.stderr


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
    mine = {"type": "command", "command": "bash mine.sh"}
    original = {"model": "opus", "hooks": {"PreToolUse": [other], "Notification": []}}
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(original))
    settings.chmod(0o600)
    assert _install(tmp_path, "--check").returncode == 1
    for _ in range(2):
        assert _install(tmp_path).returncode == 0
    data = json.loads(settings.read_text())
    assert data["model"] == "opus" and data["hooks"]["PreToolUse"][2:] == [other]      # ours are the first two
    assert len(list(tmp_path.glob("settings.json.bak-*"))) == 1
    assert _install(tmp_path, "--check").returncode == 0 and _install(tmp_path, "--registered").returncode == 0
    (tmp_path / "hooks" / "deploy_permission_gate.py").write_text("an older version")      # old: still asks
    assert _install(tmp_path, "--check").returncode == 1 and _install(tmp_path, "--registered").returncode == 0
    assert _install(tmp_path).returncode == 0

    assert settings.stat().st_mode & 0o777 == 0o600

    # The registered command works, and a missing hook file does not block every command.
    command = data["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    payload = json.dumps({"tool_input": {"command": "docker compose up -d"}, "cwd": "/"})
    run = lambda: subprocess.run(["sh", "-c", command], input=payload, capture_output=True, text=True,
                                 env={**os.environ, "HOME": str(tmp_path)})       # not the real decision log
    assert '"deny"' in run().stdout
    (tmp_path / "hooks" / "deploy_permission_gate.py").unlink()
    assert (run().returncode, run().stdout) == (0, "")

    data["hooks"]["PreToolUse"][0]["hooks"].append(mine)      # someone adds a hook to our group
    settings.write_text(json.dumps(data))
    assert _install(tmp_path, "--remove").returncode == 0
    hooks = json.loads(settings.read_text())["hooks"]
    assert set(hooks) == {"PreToolUse", "Notification"}
    left = hooks["PreToolUse"]
    assert [g["hooks"] for g in left] == [[mine], other["hooks"]]


# --- the lists of flags that take a value (Orion's second review of PR #5762, question 7) ---------------

def _load(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(path.parent))


def test_every_compose_flag_that_takes_a_value_is_listed():
    """A flag missing here lets `--that-flag --dry-run` pass as a dry run, so docker's own help is the source.
    Help does not show hidden flags (--workdir is one; DEPLOYS has it)."""
    gate = _load("gate_flags", HOOK)

    def value_flags(*verb: str) -> set[str]:
        try:
            proc = subprocess.run(["docker", "compose", *verb, "--help"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pytest.skip("no docker compose here")
        if proc.returncode or "--dry-run" not in proc.stdout:
            pytest.skip("no docker compose here")
        found = re.findall(r"^ +(?:(-\w), )?(--[\w-]+) [^\s-]\S*(?: {2,}|$)", proc.stdout, re.M)
        return {flag for pair in found for flag in pair if flag}

    top = value_flags()
    assert {"-f", "--file", "--profile"} <= top   # the help was really parsed
    assert top - gate.COMPOSE_VALUE_FLAGS == set()
    assert "--name" in value_flags("run")
    assert value_flags("run") - gate.COMPOSE_RUN_VALUE_FLAGS == set()
    for verb in sorted(gate.COMPOSE_VERBS):
        assert value_flags(verb) - gate.COMPOSE_VERB_VALUE_FLAGS == set(), verb


def test_the_rebuild_scripts_flags_are_the_ones_the_gate_knows():
    gate = _load("gate_flags", HOOK)
    script = (ROOT / "scripts" / "rebuild_services_from_git_diff.sh").read_text()
    body = script.split('while [ $# -gt 0 ]; do', 1)[1].split("\ndone\n", 1)[0]
    arms = re.findall(r"^        (-[^\s)]*)\)\n(.*?)^            ;;$", body, re.M | re.S)
    plain = {f for flags, code in arms if "shift" not in code for f in flags.split("|")}
    assert plain == gate.REBUILD_PLAIN_FLAGS | {"-h", "--help"}
    assert {f for flags, _ in arms for f in flags.split("|")} - plain == {"--base", "--services", "--recreate"}


@pytest.mark.parametrize("args, is_help", [
    (["pr", "merge", "--help"], True), (["pr", "merge", "5", "-h"], True), (["pr", "merge", "5", "--subject=x", "-h"], True),
    (["pr", "merge", "5", "--subject", "-h"], False), (["pr", "merge", "5", "--squash", "--help"], False), (["pr", "merge", "5"], False),
])
def test_the_three_copies_of_the_help_rule_agree(tmp_path, args, is_help):
    """gh_shim.sh (shell), pr_draft_gate.py and deploy_permission_gate.py each carry the rule from issue #4247."""
    assert _load("gate_flags", HOOK)._says(args, {"-h", "--help"}) is is_help
    assert _load("draft_gate_flags", HOOK.with_name("pr_draft_gate.py"))._is_help(args) is is_help
    real = tmp_path / "gh"
    real.write_text("#!/bin/sh\necho ran\n")
    real.chmod(0o755)
    (tmp_path / "bot.py").write_text("raise SystemExit(1)\n")   # no bot token: the shim refuses a write, not help
    proc = subprocess.run(["sh", str(ROOT / "scripts" / "gh_shim.sh"), *args], capture_output=True, text=True,
                          env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CLAUDECODE": "1", "ORION_REAL_GH": str(real),
                               "ORION_GH_BOT_SCRIPT": str(tmp_path / "bot.py")})
    assert ("ran" in proc.stdout) is is_help, proc.stderr
