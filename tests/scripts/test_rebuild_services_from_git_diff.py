"""Behavioral coverage for service-specific post-merge rebuild commands."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "rebuild_services_from_git_diff.sh"

# Fake classifier: answers --plan from $FAKE_PLAN and
# --running-profile-services from $FAKE_PROFILES (both "\t"-separated lines).
_FAKE_CLASSIFIER = """\
import os, sys
args = sys.argv[1:]
if "--plan" in args and os.environ.get("FAKE_TESTS_ONLY"):
    open(os.environ["ORION_PLAN_TESTS_ONLY_FILE"], "w").write(os.environ["FAKE_TESTS_ONLY"])
if "--predecessor-block" in args:
    rc = os.environ.get("FAKE_BLOCK_RC", "")
    if rc:
        raise SystemExit(int(rc))
    svc = args[args.index("--predecessor-block") + 1]
    failed = args[args.index("--failed") + 1:] if "--failed" in args else []
    planned = args[args.index("--planned") + 1:args.index("--predecessor-block")] if "--planned" in args else None
    mapping = {}
    for part in os.environ.get("FAKE_BLOCK", "").split(";"):
        if ":" not in part:
            continue
        first, rest = part.split(":", 1)
        mapping[first] = [x for x in rest.split(",") if x]
    down = {s for s in failed if s}
    blocked = {}
    changed = True
    while changed:
        changed = False
        for first, laters in mapping.items():
            if first not in down and first not in blocked:
                continue
            if first not in down and planned is not None and first not in planned:
                continue
            why = first if first in down else blocked[first]
            for later in laters:
                if later not in down and later not in blocked:
                    blocked[later] = why
                    changed = True
    if svc in blocked:
        print("start_before predecessor %s failed" % blocked[svc])
    raise SystemExit(0)
if "--running-profile-services" in args:
    svc = args[args.index("--running-profile-services") + 1]
    skip = {args[i + 1] for i, a in enumerate(args) if a == "--skip-profile"}
    for line in os.environ.get("FAKE_PROFILES", "").split(";"):
        if not line:
            continue
        owner, profile, name = line.split(",")
        if owner == svc and profile not in skip:
            print(profile + "\\t" + name)
    raise SystemExit(0)
if "--running-extra-compose" in args:
    svc = args[args.index("--running-extra-compose") + 1]
    for line in os.environ.get("FAKE_EXTRA", "").split(";"):
        if line and line.split(",")[0] == svc:
            print(line.split(",")[1] + "\\t" + line.split(",")[2])
    raise SystemExit(0)
if "--pool-held-services" in args:
    svc = args[args.index("--pool-held-services") + 1]
    # FAKE_POOL answers the first call, FAKE_POOL_AFTER (when set) every later one:
    # the script re-reads ownership after the build.
    marker = os.environ["FAKE_POOL_CALLS"]
    later = os.path.exists(marker)
    open(marker, "a").close()
    if os.environ.get("FAKE_POOL_RC"):
        raise SystemExit(int(os.environ["FAKE_POOL_RC"]))
    plan = os.environ.get("FAKE_POOL_AFTER") if later and "FAKE_POOL_AFTER" in os.environ else os.environ.get("FAKE_POOL", "")
    for line in plan.split(";"):
        if not line:
            continue
        owner, kind, name = line.split(",")
        if owner == svc:
            print(kind + "\\t" + name)
    raise SystemExit(0)
if "--start-order" in args:
    print("\\n".join(sorted(args[args.index("--start-order") + 1:], reverse=True)) + os.environ.get("FAKE_ORDER_EXTRA", ""))
    raise SystemExit(0)
if "--migrations" in args:
    for line in os.environ.get("FAKE_MIGRATIONS", "").split(";"):
        if line:
            print(line.replace(",", "\t", 1))
    raise SystemExit(0)
for line in os.environ.get("FAKE_PLAN", "").split(";"):
    if line:
        print(line.replace(",", "\\t"))
"""

# Every fake applier answers --unapplied-for from $FAKE_UNAPPLIED ("service,path;..."), like the real one, read-only.
_UNAPPLIED_FOR = """\
import os, sys
if "--unapplied-for" in sys.argv:
    asked = sys.argv[sys.argv.index("--unapplied-for") + 1:]
    for line in os.environ.get("FAKE_UNAPPLIED", "").split(";"):
        if line and line.split(",")[0] in asked and not os.path.exists(os.environ["REBUILD_TEST_CAPTURE"] + ".applied"):
            print(line.split(",")[1])
    raise SystemExit(0)
"""


def _run(
    tmp_path: Path,
    *,
    plan: str,
    profiles: str = "",
    extra: str = "",
    pool: str = "",
    pool_after: str | None = None,
    pool_rc: int | None = None,
    build_rc: int = 0,
    extra_args: list[str] | None = None,
    safe_build_reads_stdin: bool = False,
    safe_build_rc: int = 0,
    migrations: str = "",
    checker: str | None = None,
    applier: str | None = None,
    grants_helper: str | None = None,
    role_checker: str | None = None,
    safe_build_body: str | None = None,
    init_git: bool | str = False,
    log_checker: bool = False,
    services: tuple[str, ...] = (),
    sandbox_helper: str | None = None,
    readonly_view_helper: str | None = None,
    census_view_helper: str | None = None,
    env_extra: dict[str, str] | None = None,
    gh_shim: bool = False,
    permission_hook: bool = False,
    stray_file: str = "",
    more_stray_files: tuple[str, ...] = (),
):
    fake_root = tmp_path / "repo"
    fake_scripts = fake_root / "scripts"
    fake_scripts.mkdir(parents=True)
    # Tracked, as in the real repo: git shows a folder with no tracked file as one line.
    (fake_root / "docs/superpowers/evidence").mkdir(parents=True)
    (fake_root / "docs/superpowers/evidence/kept.json").write_text("{}")

    script = fake_scripts / SCRIPT.name
    shutil.copy2(SCRIPT, script)
    (fake_scripts / "rebuild_affected_services.py").write_text(_FAKE_CLASSIFIER)
    if log_checker:
        shutil.copy2(ROOT / "scripts" / "check_rebuild_log.py", fake_scripts / "check_rebuild_log.py")
    for name in services:
        (fake_root / "services" / name).mkdir(parents=True, exist_ok=True)
    if checker is not None:
        (fake_scripts / "check_sql_migrations_applied.py").write_text(checker)
    if applier is not None:
        (fake_scripts / "apply_post_pull_migrations.py").write_text(_UNAPPLIED_FOR + applier)
    if grants_helper is not None:
        (fake_scripts / "apply_service_grants.py").write_text(grants_helper)
    if role_checker is not None:
        (fake_scripts / "check_service_role_ready.py").write_text(role_checker)
    if sandbox_helper is not None:
        helper = fake_scripts / "sync_fcc_sandbox_after_deploy.sh"
        helper.write_text(sandbox_helper)
        helper.chmod(0o755)
    if readonly_view_helper is not None:
        (fake_scripts / "check_orion_readonly_view_live.py").write_text(readonly_view_helper)
    if census_view_helper is not None:
        (fake_scripts / "check_cortex_census_view_live.py").write_text(census_view_helper)
    if gh_shim:
        for name in ("install_gh_shim.sh", "gh_shim.sh", "github_app_bot.py"):
            shutil.copy2(ROOT / "scripts" / name, fake_scripts / name)

    if permission_hook:
        (fake_scripts / "hooks").mkdir()
        for name in ("install_deploy_permission_gate.py", "hooks/deploy_permission_gate.py", "hooks/ready_to_pull.py"):
            shutil.copy2(ROOT / "scripts" / name, fake_scripts / name)

    capture = tmp_path / "safe-build-args.txt"
    safe_build = fake_scripts / "safe_docker_build.sh"
    safe_build.write_text(
        "#!/bin/sh\n"
        + ("cat >/dev/null\n" if safe_build_reads_stdin else "")
        + "printf '%s\\n' \"$*\" >> \"$REBUILD_TEST_CAPTURE\"\n"
        + 'for s in ${FAKE_FAIL_SERVICES:-}; do\n'
        + '  case " $* " in *" $s "*) exit 1;; esac\n'
        + 'done\n'
        + 'case "$*" in *" build") exit "${FAKE_BUILD_RC:-0}";; esac\n'
        + (safe_build_body or "")
        + f"exit {safe_build_rc}\n"
    )
    safe_build.chmod(0o755)

    if init_git:
        def g(*cmd, cwd=fake_root):
            subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *cmd],
                           cwd=cwd, check=True, capture_output=True)
        g("init", "-q", "-b", "main")
        g("add", "-A")
        g("commit", "-qm", "init")
        remote = tmp_path / "remote.git"
        g("init", "--bare", "-q", str(remote), cwd=tmp_path)
        g("remote", "add", "origin", str(remote))
        g("push", "-qu", "origin", "main")
        if init_git == "stale":  # origin/main already ahead when the run starts
            other = tmp_path / "other"
            g("clone", "-q", "-b", "main", str(remote), str(other), cwd=tmp_path)
            (other / "ahead.txt").write_text("ahead\n")
            g("add", "ahead.txt", cwd=other)
            g("commit", "-qm", "ahead", cwd=other)
            g("push", "-q", "origin", "main", cwd=other)

    else:  # a clean repository with no remote: the run refuses when git status fails
        for args in (("init", "-q", "-b", "main"), ("add", "-A"),
                     ("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")):
            subprocess.run(["git", *args], cwd=fake_root, check=True, capture_output=True)

    if stray_file:
        (fake_root / stray_file).parent.mkdir(parents=True, exist_ok=True)
        (fake_root / stray_file).write_text("")
    for name in more_stray_files:
        (fake_root / name).write_text("")
    env = os.environ.copy()
    env.pop("ORION_DEPLOY_PINNED_HEAD", None)
    env["REBUILD_TEST_CAPTURE"] = str(capture)
    env["FAKE_PLAN"] = plan
    env["FAKE_PROFILES"] = profiles
    env["FAKE_EXTRA"] = extra
    env["FAKE_POOL"] = pool
    env["FAKE_POOL_CALLS"] = str(tmp_path / "pool-calls")
    env.pop("FAKE_POOL_AFTER", None)
    env.pop("FAKE_POOL_RC", None)
    if pool_after is not None:
        env["FAKE_POOL_AFTER"] = pool_after
    if pool_rc is not None:
        env["FAKE_POOL_RC"] = str(pool_rc)
    env["FAKE_BUILD_RC"] = str(build_rc)
    env["FAKE_MIGRATIONS"] = migrations
    env.pop("FAKE_BLOCK_RC", None)
    env.pop("FAKE_BLOCK", None)
    # Never append to the operator's real ~/.orion/post_pull_rebuild.log.
    env["ORION_REBUILD_LOG"] = str(tmp_path / "post_pull_rebuild.log")
    env["ORION_DEPLOY_PERMISSION_LOG"] = str(tmp_path / "deploy_permission.jsonl")
    env.pop("ORION_POST_MERGE_REBUILD", None)
    env.pop("ORION_POST_PULL_SANDBOX_SYNC", None)
    env.pop("ORION_POST_PULL_READONLY_VIEW", None)
    env.pop("ORION_POST_PULL_CENSUS_VIEW", None)
    # The GH_SHIM step installs into ~/.local/bin by default: off unless a test points it at tmp paths.
    env["ORION_POST_PULL_GH_SHIM"] = "0"
    env.update(env_extra or {})
    completed = subprocess.run(
        [str(script), *(extra_args or [])],
        cwd=fake_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    calls = capture.read_text().splitlines() if capture.exists() else []
    return completed, calls


def test_a_failed_door_does_not_hold_hub_when_the_governor_is_not_deployed(tmp_path: Path) -> None:
    """Door before governor, governor before Hub. The script tells the checker what this run deploys,
    so the block stops at a governor that is not part of it."""
    block = "orion-docker-door:orion-harness-governor;orion-harness-governor:orion-hub"
    completed, calls = _run(
        tmp_path,
        plan="orion-docker-door,build;orion-hub,build",
        env_extra={"FAKE_FAIL_SERVICES": "orion-docker-door", "FAKE_BLOCK": block},
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert any(call.startswith("orion-hub ") for call in calls), completed.stdout + completed.stderr
    assert "SKIP orion-hub" not in completed.stderr

    completed, calls = _run(
        tmp_path / "with-governor",
        plan="orion-docker-door,build;orion-harness-governor,build;orion-hub,build",
        env_extra={"FAKE_FAIL_SERVICES": "orion-docker-door", "FAKE_BLOCK": block},
    )
    assert not any(call.startswith("orion-hub ") for call in calls), completed.stdout + completed.stderr
    assert "SKIP orion-hub" in completed.stderr


def test_a_failed_writer_does_not_start_its_dependents(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-sql-writer,build;orion-hub,build;orion-pageindex,build",
        env_extra={
            "FAKE_FAIL_SERVICES": "orion-sql-writer",
            "FAKE_BLOCK": "orion-sql-writer:orion-hub",
        },
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    joined = "\n".join(calls)
    assert "orion-sql-writer" in joined
    assert "orion-pageindex" in joined
    assert "orion-hub" not in joined
    assert "SKIP orion-hub" in completed.stderr


_WRITER_GATE = (
    'case "$*" in orion-sql-writer*up*) '
    '[ -f "$REBUILD_TEST_CAPTURE.applied" ] || '
    '{ echo "refused: migration not applied" >&2; exit 1; } ;; esac\n'
)


def test_a_skipped_dependent_rebuilds_after_the_predecessor_retry_succeeds(
        tmp_path: Path, monkeypatch) -> None:
    """The writer fails the deploy gate, Hub and mind are skipped, the deferred
    migration lands, the writer retry succeeds. They must come up after it, mind
    after Hub, or the run would exit 0 and sync the sandbox onto old images."""
    monkeypatch.setenv("FAKE_REQUIRED_BY", "orion-sql-writer")
    completed, calls = _run(
        tmp_path,
        plan="orion-sql-writer,build;orion-hub,build;orion-mind,build",
        migrations=_MIG,
        checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER,
        safe_build_body=_WRITER_GATE,
        env_extra={"FAKE_BLOCK": "orion-sql-writer:orion-hub;orion-hub:orion-mind"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        f"APPLY --defer-if-backup {_MIG}",
        "orion-sql-writer up -d --build",
        f"APPLY {_MIG}",
        "orion-sql-writer up -d --build",
        "orion-hub up -d --build",
        "orion-mind up -d --build",
    ], completed.stdout + completed.stderr
    assert "rebuilding services skipped until a predecessor came back: orion-hub orion-mind" in completed.stdout
    assert any("RETRY-AFTER-PREDECESSOR services=orion-hub orion-mind" in ln for ln in _log_lines(tmp_path))


def test_a_skipped_dependent_stays_down_when_the_predecessor_retry_fails(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_REQUIRED_BY", "orion-sql-writer")
    completed, calls = _run(
        tmp_path,
        plan="orion-sql-writer,build;orion-hub,build",
        migrations=_MIG,
        checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER,
        safe_build_body='case "$*" in orion-sql-writer*up*) exit 1;; esac\n',
        env_extra={"FAKE_BLOCK": "orion-sql-writer:orion-hub"},
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert calls == [
        f"APPLY --defer-if-backup {_MIG}",
        "orion-sql-writer up -d --build",
        f"APPLY {_MIG}",
        "orion-sql-writer up -d --build",
    ], completed.stdout + completed.stderr
    assert "orion-hub" not in "\n".join(calls)
    assert "still skipped: orion-hub" in completed.stderr


def test_a_predecessor_check_that_crashes_does_not_start_the_service(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-hub,build",
        env_extra={"FAKE_BLOCK_RC": "1"},
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert calls == []
    assert "FAILED orion-hub -- predecessor check exit 1" in completed.stderr


def test_analytics_rebuild_selects_analytics_compose_profile(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-analytics,build",
        # Running analytics-profile services are already covered by the
        # whole-profile `up`; they must not get a second per-service pass.
        profiles="orion-analytics,analytics,lightdash",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-analytics --profile analytics up -d --build"]


def test_running_profile_service_is_rebuilt_with_its_profile(tmp_path: Path) -> None:
    """orion-vision-retina-walkway (profile walkway) was never rebuilt on pull."""
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-retina,build",
        profiles="orion-vision-retina,walkway,orion-vision-retina-walkway",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-vision-retina up -d --build",
        "orion-vision-retina --profile walkway up -d --build orion-vision-retina-walkway",
    ]


def test_no_running_profile_service_means_plain_up_only(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-vision-retina,build", profiles="")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-vision-retina up -d --build"]


def test_recreate_plan_adds_force_recreate_to_every_pass(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-frame-router,recreate;orion-sql-writer,build",
        profiles="orion-vision-frame-router,extra,router-b",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-vision-frame-router up -d --build --force-recreate",
        "orion-vision-frame-router --profile extra up -d --build --force-recreate router-b",
        "orion-sql-writer up -d --build",
    ]


def test_dry_run_reports_profile_services_without_building(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-retina,recreate",
        profiles="orion-vision-retina,walkway,orion-vision-retina-walkway",
        extra_args=["--dry-run"],
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == []
    assert "would rebuild: orion-vision-retina (--force-recreate)" in completed.stdout
    assert "--profile walkway orion-vision-retina-walkway" in completed.stdout


def test_build_step_reading_stdin_cannot_swallow_later_profile_services(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-retina,build",
        profiles="orion-vision-retina,walkway,svc-a;orion-vision-retina,walkway,svc-b",
        safe_build_reads_stdin=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-vision-retina up -d --build",
        "orion-vision-retina --profile walkway up -d --build svc-a",
        "orion-vision-retina --profile walkway up -d --build svc-b",
    ]


# 2026-10-16 04:02 UTC: a circe pull ran `up -d --build` on orion-diffusion-host while the GPU
# pool had it stopped (agent-gpu2 held gpu2). Both ended up running, the lane controller refused
# every load/unload (seat_and_evicted_both_running) and no picture rendered for 15 hours.
def test_pool_evicted_service_is_built_but_never_started(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-diffusion-host,build",
        pool="orion-diffusion-host,hold,diffusion-host",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-diffusion-host build"]
    assert "GPU pool holds stopped: diffusion-host" in completed.stdout


def test_pool_hold_still_brings_up_the_stacks_other_services(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-diffusion-host,recreate",
        pool="orion-diffusion-host,hold,diffusion-host;orion-diffusion-host,start,sidecar",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-diffusion-host build",
        "orion-diffusion-host up -d --no-build --no-deps --force-recreate sidecar",
    ]


def test_running_pool_target_is_recreated_after_the_build(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path, plan="orion-diffusion-host,build", pool="orion-diffusion-host,running,diffusion-host"
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-diffusion-host build",
        "orion-diffusion-host up -d --no-build --no-deps diffusion-host",
    ]


def test_target_evicted_during_the_build_is_not_restarted(tmp_path: Path) -> None:
    # Running at the first look; the pool stopped it while the image built.
    completed, calls = _run(
        tmp_path,
        plan="orion-diffusion-host,build",
        pool="orion-diffusion-host,running,diffusion-host",
        pool_after="orion-diffusion-host,hold,diffusion-host",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-diffusion-host build"]


def test_failed_build_starts_nothing_and_reports_failed(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-diffusion-host,build",
        pool="orion-diffusion-host,running,diffusion-host;orion-diffusion-host,start,sidecar",
        build_rc=1,
    )
    assert completed.returncode == 1
    assert calls == ["orion-diffusion-host build"]
    assert "FAILED orion-diffusion-host" in completed.stderr


def test_unreadable_pool_ownership_skips_the_stack(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-diffusion-host,build;orion-sql-writer,build", pool_rc=3)
    assert completed.returncode == 1
    # Every stack is skipped, never plain-up'd: the helper failing is not "the pool owns nothing".
    assert calls == []
    assert "cannot read GPU pool ownership" in completed.stderr


def test_stack_without_pool_targets_keeps_the_plain_up(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-sql-writer,build", pool="")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-sql-writer up -d --build"]


def test_dry_run_reports_pool_hold(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-diffusion-host,build",
        pool="orion-diffusion-host,hold,diffusion-host",
        extra_args=["--dry-run"],
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == []
    assert "would hold stopped (GPU pool evicted it): orion-diffusion-host diffusion-host" in completed.stdout


# 2026-10-15: a migration-only pull (PR #2698) recreated orion-athena-sql-db.
# The classifier now rebuilds nothing for it; the script must instead name the
# migration, its live state and the apply command, and still build nothing.
_MIG = "services/orion-sql-db/manual_migration_vision_confirm_asks_v1.sql"

_CHECKER_REPORT = """\\
import sys
args = sys.argv[1:]
assert "--post-pull-report" in args, args
for rel in args[args.index("--post-pull-report") + 1:]:
    print("  - " + rel + " (required by: orion-sql-writer, orion-hub)")
    print("      live state: NOT APPLIED -- the services above stay refused by safe_docker_build.sh until it is")
    print("      apply: docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney "
          "-v ON_ERROR_STOP=1 < " + rel)
"""

_CHECKER_CRASH = """\\
raise SystemExit(3)
"""

_ROLLBACK = "services/orion-sql-db/manual_migration_vision_confirm_asks_v1_rollback.sql"


def test_migration_only_pull_builds_nothing_and_names_the_apply_command(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="", migrations=_MIG, checker=_CHECKER_REPORT)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == []
    out = completed.stdout
    assert f"  - {_MIG} (required by: orion-sql-writer, orion-hub)" in out
    assert "live state: NOT APPLIED" in out
    assert "apply: docker exec -u postgres -i orion-athena-sql-db psql" in out
    assert "no affected services to rebuild" in out


def test_failed_checker_reports_unknown_and_never_offers_a_rollback(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-hub,build",
        migrations=f"{_MIG};{_ROLLBACK}",
        checker=_CHECKER_CRASH,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-hub up -d --build"]
    out = completed.stdout
    assert "live state: UNKNOWN" in out
    assert f"orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < {_MIG}" in out
    assert f"< {_ROLLBACK}" not in out
    assert "rollback file: never applied on deploy" in out


def test_no_migrations_prints_no_migration_block(tmp_path: Path) -> None:
    completed, _calls = _run(tmp_path, plan="orion-hub,build")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "hand-applied SQL migration" not in completed.stdout


# 2026-10-15 (Juniper): apply safe migrations inside the pull, BEFORE the rebuilds, so the deploy
# gate does not refuse their consumers. The applier writes to the same capture file as the fake
# safe_docker_build.sh, so the order of the two is visible.
_APPLIER = """\
import os, sys
with open(os.environ["REBUILD_TEST_CAPTURE"], "a") as fh:
    fh.write("APPLY " + " ".join(sys.argv[1:]) + "\\n")
print("post-pull migrations: fake applier ran")
raise SystemExit(1)  # a refusal/failure must never stop the rebuilds
"""


def test_migrations_are_applied_before_any_rebuild(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path, plan="orion-hub,build;orion-sql-writer,build", migrations=_MIG,
        checker=_CHECKER_REPORT, applier=_APPLIER,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [f"APPLY --defer-if-backup {_MIG}", "orion-hub up -d --build",
                     "orion-sql-writer up -d --build"]
    out = completed.stdout
    # applier output, then the read-only report of what is live afterwards
    assert out.index("fake applier ran") < out.index("live state:")


def test_dry_run_passes_dry_run_to_the_applier(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path, plan="orion-hub,build", migrations=_MIG, checker=_CHECKER_REPORT,
        applier=_APPLIER, extra_args=["--dry-run"],
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [f"APPLY --dry-run {_MIG}"]


# 2026-10-17 ~03:56 UTC: the nightly pg_dump held locks, the first pass hit lock_timeout, and hub +
# sql-writer stayed refused until the file was applied by hand. Now the first pass defers (exit 3),
# every rebuild runs, then the second pass waits for the backup and applies, and only the consumers
# the deploy gate refused are rebuilt again. The fake gate refuses orion-hub until the fake applier
# has "applied" (marker file).
_DEFERRING_APPLIER = """\
import os, sys
args = sys.argv[1:]
cap = os.environ["REBUILD_TEST_CAPTURE"]
if "--required-by" in args:
    print(os.environ.get("FAKE_REQUIRED_BY", "orion-hub"))
    raise SystemExit(0)
with open(cap, "a") as fh:
    fh.write("APPLY " + " ".join(args) + "\\n")
if "--defer-if-backup" in args:
    print("post-pull migrations: a backup is running; DEFERRED")
    raise SystemExit(3)
if os.environ.get("FAKE_TERM_DURING_WAIT"):
    # Ctrl-C/TERM during the backup wait: signal the rebuild script (our parent is its subshell).
    import signal
    script = int(open(f"/proc/{os.getppid()}/stat").read().rsplit(")", 1)[1].split()[1])
    os.kill(script, signal.SIGTERM)
    raise SystemExit(130)
rc = int(os.environ.get("FAKE_SECOND_APPLY_RC", "0"))
if rc == 0:
    open(cap + ".applied", "w").close()
raise SystemExit(rc)
"""

_GATE = ('case "$*" in orion-hub*up*) [ -f "$REBUILD_TEST_CAPTURE.applied" ] || '
         '{ echo "refused: migration not applied" >&2; exit 1; } ;; esac\n')


def test_backup_defers_the_apply_until_after_the_other_rebuilds_then_retries_the_refused(
        tmp_path: Path, monkeypatch) -> None:
    completed, calls = _run(
        tmp_path, plan="orion-hub,build;orion-planner,build", migrations=_MIG,
        checker=_CHECKER_REPORT, applier=_DEFERRING_APPLIER, safe_build_body=_GATE,
    )
    assert calls == [
        f"APPLY --defer-if-backup {_MIG}",
        "orion-hub up -d --build",          # refused by the gate: migration deferred
        "orion-planner up -d --build",      # not a consumer: deploys without waiting
        f"APPLY {_MIG}",                    # the wait-and-apply pass, after every rebuild
        "orion-hub up -d --build",          # the refused consumer, again
    ], completed.stdout + completed.stderr
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "rebuilding the services the deploy gate refused: orion-hub" in completed.stdout
    events = [ln.split(" ", 4)[3] for ln in _log_lines(tmp_path)]
    assert "DEFERRED-APPLY" in events and "RETRY-AFTER-MIGRATION" in events
    assert any(ln.endswith(" MIGRATION_APPLY deferred") for ln in _log_lines(tmp_path))
    assert _log_lines(tmp_path)[-1].endswith("DONE rebuilt=2 failed=")


def test_abort_during_the_backup_wait_names_the_refused_consumer_and_the_migration(
        tmp_path: Path, monkeypatch) -> None:
    """Review finding: the abort used to say unfinished=none while orion-hub sat refused."""
    monkeypatch.setenv("FAKE_TERM_DURING_WAIT", "1")
    completed, calls = _run(
        tmp_path, plan="orion-hub,build;orion-planner,build", migrations=_MIG,
        checker=_CHECKER_REPORT, applier=_DEFERRING_APPLIER, safe_build_body=_GATE,
    )
    assert completed.returncode == 143, completed.stdout + completed.stderr
    lines = _log_lines(tmp_path)
    assert any(" ABORT reason=SIGTERM in_flight=none unfinished=orion-hub " in ln for ln in lines), lines
    assert any(f"ABORT-MIGRATIONS run first (deferred behind a backup, not applied): "
               f"python3 scripts/apply_post_pull_migrations.py {_MIG}" in ln for ln in lines), lines
    assert lines[-1].endswith("ABORT-FINISH scripts/rebuild_services_from_git_diff.sh --services 'orion-hub'")


def test_deferred_apply_that_cannot_run_leaves_the_consumer_refused(tmp_path: Path, monkeypatch) -> None:
    """Exit 2 = not allowed here / live state UNKNOWN: nothing was applied, nothing is retried."""
    monkeypatch.setenv("FAKE_SECOND_APPLY_RC", "2")
    completed, calls = _run(
        tmp_path, plan="orion-hub,build", migrations=_MIG, checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER, safe_build_body=_GATE,
    )
    assert calls == [f"APPLY --defer-if-backup {_MIG}", "orion-hub up -d --build", f"APPLY {_MIG}"]
    assert completed.returncode != 0
    assert "deferred migration apply did not finish (exit 2)" in completed.stderr
    assert "git pull will not return until the backup finishes" in completed.stderr


def test_partly_failed_second_pass_still_retries_the_consumers(tmp_path: Path, monkeypatch) -> None:
    """Exit 1: some file applied, another did not. Retry the refused consumers anyway; the deploy
    gate refuses again any whose file is still missing (here the gate marker exists: it landed)."""
    monkeypatch.setenv("FAKE_SECOND_APPLY_RC", "1")
    (tmp_path / "safe-build-args.txt.applied").write_text("")  # hub's own file did land
    completed, calls = _run(
        tmp_path, plan="orion-hub,build", migrations=_MIG, checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER,
        safe_build_body='case "$*" in orion-hub*up*) [ -f "$REBUILD_TEST_CAPTURE.phase2" ] || '
                        '{ touch "$REBUILD_TEST_CAPTURE.phase2"; exit 1; } ;; esac\n',
    )
    assert calls == [f"APPLY --defer-if-backup {_MIG}", "orion-hub up -d --build", f"APPLY {_MIG}",
                     "orion-hub up -d --build"], completed.stdout + completed.stderr
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_only_consumers_of_the_deferred_file_are_retried(tmp_path: Path, monkeypatch) -> None:
    """A service that failed for another reason is not rebuilt a second time."""
    monkeypatch.setenv("FAKE_REQUIRED_BY", "orion-sql-writer")
    completed, calls = _run(
        tmp_path, plan="orion-hub,build", migrations=_MIG, checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER, safe_build_body=_GATE,
    )
    assert calls == [f"APPLY --defer-if-backup {_MIG}", "orion-hub up -d --build", f"APPLY {_MIG}"]


def test_migration_only_pull_still_runs_the_deferred_apply(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="", migrations=_MIG, checker=_CHECKER_REPORT,
                            applier=_DEFERRING_APPLIER)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [f"APPLY --defer-if-backup {_MIG}", f"APPLY {_MIG}"]


def test_dry_run_never_runs_the_deferred_pass(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-hub,build", migrations=_MIG, checker=_CHECKER_REPORT,
                            applier=_DEFERRING_APPLIER, extra_args=["--dry-run"])
    assert calls == [f"APPLY --dry-run {_MIG}"]


def test_no_migrations_never_calls_the_applier(tmp_path: Path) -> None:
    """The classifier lists no migration on a host without orion-sql-db (circe), so the applier
    is never reached there; see test_migrations_are_not_reported_on_a_host_without_the_database."""
    completed, calls = _run(tmp_path, plan="orion-hub,build", applier=_APPLIER)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-hub up -d --build"]


def _log_lines(tmp_path: Path) -> list[str]:
    log = tmp_path / "post_pull_rebuild.log"
    return log.read_text().splitlines() if log.exists() else []


def test_pr2728_retina_app_change_rebuilds_walkway_and_logs_each_step(tmp_path: Path) -> None:
    """2026-10-16, PR #2728: retina app/*.py changed, walkway profile running.

    The pull's rebuild did run both passes; the walkway one was still inside
    the old container's 30 s stop grace when someone looked, and nothing on
    disk said so. Every step must now leave a start and an end line.
    """
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-retina,build",
        profiles="orion-vision-retina,walkway,orion-vision-retina-walkway",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-vision-retina up -d --build",
        "orion-vision-retina --profile walkway up -d --build orion-vision-retina-walkway",
    ]
    lines = _log_lines(tmp_path)
    events = [line.split(" ", 4)[3] for line in lines]
    assert events == ["RUN", "START", "END", "START", "END", "DONE"], lines
    assert "services=orion-vision-retina " in lines[0]
    assert lines[4].split(" ", 5)[4] == "rc=0"
    pids = {line.split(" ", 2)[1] for line in lines}
    assert len(pids) == 1 and next(iter(pids)).startswith("pid="), lines
    assert lines[4].endswith(
        "orion-vision-retina --profile walkway up -d --build orion-vision-retina-walkway"
    )
    assert lines[-1].endswith("DONE rebuilt=1 failed=")
    assert str(tmp_path / "post_pull_rebuild.log") in completed.stdout


def test_failed_step_exit_code_is_logged(tmp_path: Path) -> None:
    completed, _ = _run(
        tmp_path,
        plan="orion-vision-retina,build",
        profiles="orion-vision-retina,walkway,orion-vision-retina-walkway",
        safe_build_rc=3,
    )
    assert completed.returncode == 1
    lines = _log_lines(tmp_path)
    ends = [line for line in lines if " END " in line]
    assert len(ends) == 2 and all(" rc=3 " in line for line in ends), lines
    assert lines[-1].endswith("DONE rebuilt=0 failed=orion-vision-retina")


def test_dry_run_writes_no_run_log(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-retina,build",
        profiles="orion-vision-retina,walkway,orion-vision-retina-walkway",
        extra_args=["--dry-run"],
    )
    assert completed.returncode == 0
    assert calls == []
    assert _log_lines(tmp_path) == []


def test_unwritable_run_log_never_fails_the_rebuild(tmp_path: Path) -> None:
    blocker = tmp_path / "post_pull_rebuild.log"
    blocker.mkdir()  # a directory where the log file should be
    completed, calls = _run(tmp_path, plan="orion-vision-retina,build")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-vision-retina up -d --build"]


def test_nothing_to_rebuild_still_leaves_a_log_line(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="")
    assert completed.returncode == 0
    assert calls == []
    lines = _log_lines(tmp_path)
    assert len(lines) == 1 and " NOTHING " in lines[0], lines


# --- Second compose files (2026-10-20: Qwen caption lane ran stale for days) ---


def test_running_extra_compose_file_is_rebuilt_from_that_file(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-host,build",
        extra="orion-vision-host,docker-compose.circe-qwen.yml,vision-host-circe-qwen",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-vision-host up -d --build",
        "orion-vision-host --compose-file docker-compose.circe-qwen.yml up -d --build --no-deps vision-host-circe-qwen",
    ]


def test_extra_compose_file_gets_force_recreate_with_its_stack(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-host,recreate",
        extra="orion-vision-host,docker-compose.circe-qwen.yml,vision-host-circe-qwen",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls[-1] == "orion-vision-host --compose-file docker-compose.circe-qwen.yml up -d --build --no-deps --force-recreate vision-host-circe-qwen"


def test_failed_extra_compose_file_fails_its_stack(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-host,build",
        extra="orion-vision-host,docker-compose.circe-qwen.yml,vision-host-circe-qwen",
        safe_build_body='case "$*" in *circe-qwen*) exit 9;; esac\n',
    )
    assert "FAILED orion-vision-host/docker-compose.circe-qwen.yml (exit 9)" in completed.stderr
    assert completed.returncode != 0


def test_dry_run_reports_extra_compose_files_without_building(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-vision-host,build",
        extra="orion-vision-host,docker-compose.circe-qwen.yml,vision-host-circe-qwen",
        extra_args=["--dry-run"],
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == []
    assert "would rebuild running extra compose file: orion-vision-host --compose-file docker-compose.circe-qwen.yml vision-host-circe-qwen" in completed.stdout


def test_no_extra_compose_means_plain_up_only(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-vision-host,build")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-vision-host up -d --build"]


def test_every_safe_build_call_is_pinned_to_the_run_start_head(tmp_path: Path) -> None:
    """2026-10-20: a PR merge mid-run refused every remaining service. The run
    hands the wrapper the commit it started on so it judges against that."""
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build;orion-b,build",
        init_git=True,
        safe_build_body='echo "PIN=$ORION_DEPLOY_PINNED_HEAD" >> "$REBUILD_TEST_CAPTURE"\n',
    )
    assert completed.returncode == 0, completed.stderr
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path / "repo",
                          capture_output=True, text=True, check=True).stdout.strip()
    pins = [c for c in calls if c.startswith("PIN=")]
    assert pins and set(pins) == {f"PIN={head}"}


def test_run_started_on_stale_main_is_not_pinned(tmp_path: Path) -> None:
    """A run that starts behind origin/main must not get a pin, or the wrapper
    would accept the stale main it used to refuse."""
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git="stale",
        safe_build_body='echo "PIN=$ORION_DEPLOY_PINNED_HEAD" >> "$REBUILD_TEST_CAPTURE"\n',
    )
    assert completed.returncode == 0, completed.stderr
    pins = [c for c in calls if c.startswith("PIN=")]
    assert pins == ["PIN="]



def _write_hook(tmp_path: Path, svc: str, name: str, rc: int) -> None:
    hook = tmp_path / "repo" / "services" / svc / "scripts" / name
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f"#!/bin/sh\nprintf '{name} {svc}\\n' >> \"$REBUILD_TEST_CAPTURE\"\nexit {rc}\n")
    hook.chmod(0o755)


def test_pre_and_post_rebuild_wrap_the_build(tmp_path: Path) -> None:
    _write_hook(tmp_path, "orion-ai-town", "pre_rebuild.sh", 0)
    _write_hook(tmp_path, "orion-ai-town", "post_rebuild.sh", 0)
    completed, calls = _run(tmp_path, plan="orion-ai-town,build")
    assert completed.returncode == 0, completed.stderr
    assert calls[0] == "pre_rebuild.sh orion-ai-town"
    assert calls[1].startswith("orion-ai-town up -d --build")
    assert calls[-1] == "post_rebuild.sh orion-ai-town"


def test_failing_pre_rebuild_skips_build_and_post(tmp_path: Path) -> None:
    _write_hook(tmp_path, "orion-ai-town", "pre_rebuild.sh", 3)
    _write_hook(tmp_path, "orion-ai-town", "post_rebuild.sh", 0)
    completed, calls = _run(tmp_path, plan="orion-ai-town,build")
    assert calls == ["pre_rebuild.sh orion-ai-town"]
    assert "pre_rebuild.sh exit 3; not building" in completed.stderr
    assert completed.returncode != 0


def test_failed_build_never_runs_post_rebuild(tmp_path: Path) -> None:
    _write_hook(tmp_path, "orion-ai-town", "post_rebuild.sh", 0)
    completed, calls = _run(tmp_path, plan="orion-ai-town,build", safe_build_rc=1)
    assert "post_rebuild.sh orion-ai-town" not in calls
    assert completed.returncode != 0


def test_failing_post_rebuild_marks_the_stack_failed(tmp_path: Path) -> None:
    _write_hook(tmp_path, "orion-ai-town", "post_rebuild.sh", 4)
    completed, calls = _run(tmp_path, plan="orion-ai-town,build")
    assert calls[-1] == "post_rebuild.sh orion-ai-town"
    assert "post_rebuild.sh exit 4" in completed.stderr
    assert completed.returncode != 0


def test_dry_run_names_the_hooks_without_running_them(tmp_path: Path) -> None:
    _write_hook(tmp_path, "orion-ai-town", "pre_rebuild.sh", 0)
    _write_hook(tmp_path, "orion-ai-town", "post_rebuild.sh", 0)
    completed, calls = _run(tmp_path, plan="orion-ai-town,build", extra_args=["--dry-run"])
    assert calls == []
    assert "would run first: services/orion-ai-town/scripts/pre_rebuild.sh" in completed.stdout
    assert "would run after a good build: services/orion-ai-town/scripts/post_rebuild.sh" in completed.stdout


# --- Interrupted runs (2026-10-29: killed inside the harness-governor step, no END line) ---

INCIDENT_PLAN = "orion-biometrics,build;orion-harness-governor,build;orion-hub,recreate;orion-thought,build"
INCIDENT_SERVICES = ("orion-biometrics", "orion-harness-governor", "orion-hub", "orion-thought")


def _kill_parent_during_governor(sig: str) -> str:
    # The fake safe_docker_build.sh is a direct child of the rebuild script.
    return f'case "$*" in orion-harness-governor*) kill -{sig} $PPID; sleep 0.3; exit 1;; esac\n'


def test_sigterm_mid_step_logs_abort_with_the_unfinished_services_and_finish_command(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path, plan=INCIDENT_PLAN, safe_build_body=_kill_parent_during_governor("TERM"), services=INCIDENT_SERVICES
    )
    assert completed.returncode == 143, completed.stdout + completed.stderr
    assert calls == ["orion-biometrics up -d --build", "orion-harness-governor up -d --build --timeout 30"]
    lines = _log_lines(tmp_path)
    abort = [line for line in lines if " ABORT " in line]
    assert len(abort) == 1, lines
    assert "reason=SIGTERM in_flight=orion-harness-governor up -d --build --timeout 30" in abort[0]
    assert "unfinished=orion-harness-governor orion-hub orion-thought " in abort[0]
    finish = "scripts/rebuild_services_from_git_diff.sh --services 'orion-harness-governor orion-hub orion-thought' --recreate 'orion-hub'"
    assert lines[-1].endswith("ABORT-FINISH " + finish), lines
    assert finish in completed.stderr
    assert not any(" DONE " in line for line in lines)


def test_the_printed_finish_command_rebuilds_exactly_what_was_left(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-unrelated,build",  # --services must not ask the planner
        services=INCIDENT_SERVICES,
        extra_args=["--services", "orion-harness-governor orion-hub orion-thought", "--recreate", "orion-hub"],
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == [
        "orion-harness-governor up -d --build --timeout 30",
        "orion-hub up -d --build --force-recreate",
        "orion-thought up -d --build",
    ]


def test_services_rejects_an_unknown_service(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="", extra_args=["--services", "orion-nope"])
    assert completed.returncode == 2
    assert "unknown service: orion-nope" in completed.stderr
    assert calls == []


def test_recreate_outside_services_is_refused(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path, plan="", services=("orion-hub", "orion-thought"),
        extra_args=["--services", "orion-hub", "--recreate", "orion-thought"],
    )
    assert completed.returncode == 2
    assert "--recreate orion-thought is not in --services" in completed.stderr
    assert calls == []


def test_clean_failure_is_not_an_abort(tmp_path: Path) -> None:
    completed, _ = _run(tmp_path, plan="orion-hub,build", safe_build_rc=3)
    assert completed.returncode == 1
    assert not any(" ABORT" in line for line in _log_lines(tmp_path))


def test_sigkill_leaves_no_end_and_the_next_run_reports_it_once(tmp_path: Path) -> None:
    """SIGKILL runs no trap -- exactly the 2026-10-29 log. The next run names what was left."""
    completed, _ = _run(
        tmp_path, plan=INCIDENT_PLAN, safe_build_body=_kill_parent_during_governor("KILL"),
        services=INCIDENT_SERVICES, log_checker=True,
    )
    assert completed.returncode == -9
    assert _log_lines(tmp_path)[-1].split(" ", 3)[3].startswith("START orion-harness-governor")

    shutil.rmtree(tmp_path / "repo")
    (tmp_path / "safe-build-args.txt").unlink()
    second, _ = _run(tmp_path, plan="", log_checker=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "died with no END line, during `orion-harness-governor up -d --build --timeout 30`" in second.stderr
    assert "--services 'orion-harness-governor orion-hub orion-thought' --recreate 'orion-hub'" in second.stderr
    assert any(" DIED run=" in line for line in _log_lines(tmp_path))

    shutil.rmtree(tmp_path / "repo")
    third, _ = _run(tmp_path, plan="", log_checker=True)
    assert "died with no END line" not in third.stderr


# --- FCC sandbox refresh after a deploy (2026-11-04) -------------------------
# Orion's turns import the sandbox's orion/ first; only a Hub browser connect
# refreshed it, so chat in an open tab after a pull ran old code.

def _sandbox_helper(stdout: str, rc: int = 0) -> str:
    return (
        "#!/bin/sh\n"
        "printf 'sandbox-helper\\n' >> \"$REBUILD_TEST_CAPTURE\"\n"
        + (f"printf '%s\\n' '{stdout}'\n" if stdout else "")
        + "echo 'diagnostic on stderr' >&2\n"
        + f"exit {rc}\n"
    )


def _sandbox_lines(tmp_path: Path) -> list[str]:
    return [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path) if " SANDBOX_SYNC " in ln]


def test_sandbox_sync_runs_after_a_successful_deploy_run(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        sandbox_helper=_sandbox_helper("ok result=synced head=abc123 deploy_head=abc123"),
    )
    assert completed.returncode == 0, completed.stderr
    assert calls == ["orion-a up -d --build", "sandbox-helper"]
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC ok result=synced head=abc123 deploy_head=abc123"]
    assert "SANDBOX_SYNC ok result=synced" in completed.stdout


def test_sandbox_sync_runs_when_nothing_needed_a_rebuild(tmp_path: Path) -> None:
    """A docs- or dig-only pull still changes what Orion's turns read."""
    completed, calls = _run(
        tmp_path,
        plan="",
        init_git=True,
        sandbox_helper=_sandbox_helper("ok result=synced head=abc123"),
    )
    assert completed.returncode == 0, completed.stderr
    assert calls == ["sandbox-helper"]
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC ok result=synced head=abc123"]


def test_failing_sandbox_sync_never_changes_the_rebuild_exit_code(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        sandbox_helper=_sandbox_helper("failed reason=sync_declined rc=1 result=error_fetch", rc=1),
    )
    assert completed.returncode == 0, completed.stderr
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC failed reason=sync_declined rc=1 result=error_fetch"]


def test_silent_crashing_sandbox_helper_is_logged_and_ignored(tmp_path: Path) -> None:
    completed, _ = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        sandbox_helper=_sandbox_helper("", rc=2),
    )
    assert completed.returncode == 0, completed.stderr
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC failed reason=helper_printed_nothing"]


def test_sandbox_sync_kill_switch_skips_the_helper(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        sandbox_helper=_sandbox_helper("ok result=synced"),
        env_extra={"ORION_POST_PULL_SANDBOX_SYNC": "0"},
    )
    assert completed.returncode == 0, completed.stderr
    assert "sandbox-helper" not in calls
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC skipped reason=disabled (ORION_POST_PULL_SANDBOX_SYNC=0)"]


def test_sandbox_sync_skipped_when_a_stack_failed(tmp_path: Path) -> None:
    """The --services rerun that finishes the deploy refreshes the sandbox."""
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        safe_build_rc=1,
        sandbox_helper=_sandbox_helper("ok result=synced"),
    )
    assert completed.returncode == 1
    assert "sandbox-helper" not in calls
    assert _sandbox_lines(tmp_path) == ["SANDBOX_SYNC skipped reason=rebuild_failures"]


def test_sandbox_sync_not_attempted_on_a_run_that_started_on_stale_main(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git="stale",
        sandbox_helper=_sandbox_helper("ok result=synced"),
    )
    assert "sandbox-helper" not in calls
    assert _sandbox_lines(tmp_path) == []


def test_sandbox_sync_not_attempted_on_dry_run(tmp_path: Path) -> None:
    completed, calls = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        extra_args=["--dry-run"],
        sandbox_helper=_sandbox_helper("ok result=synced"),
    )
    assert completed.returncode == 0, completed.stderr
    assert "sandbox-helper" not in calls


def test_turn_in_flight_starts_a_detached_retry_that_logs_itself(tmp_path: Path) -> None:
    """2026-11-04: two agent turns held the sandbox lock 40+ min. The run must
    not wait for them; a detached retry waits and writes its own line."""
    helper = (
        "#!/bin/sh\n"
        "printf 'sandbox-helper %s\\n' \"$*\" >> \"$REBUILD_TEST_CAPTURE\"\n"
        "case \"$*\" in\n"
        "  *--log-to*) printf 'retry-line\\n' >> \"$4\"; echo 'ok result=synced' ;;\n"
        "  *) echo 'skipped reason=turn_in_flight result=skipped_turn_in_flight_external' ;;\n"
        "esac\n"
    )
    completed, _ = _run(
        tmp_path,
        plan="orion-a,build",
        init_git=True,
        sandbox_helper=helper,
        env_extra={"ORION_SANDBOX_SYNC_WAIT_S": "7", "ORION_SANDBOX_SYNC_RETRY_WAIT_S": "9"},
    )
    assert completed.returncode == 0, completed.stderr
    first = _sandbox_lines(tmp_path)
    assert len(first) == 1
    assert first[0].startswith(
        "SANDBOX_SYNC skipped reason=turn_in_flight result=skipped_turn_in_flight_external retry=detached_pid_"
    )
    import time

    capture = tmp_path / "safe-build-args.txt"
    for _ in range(200):
        if "retry-line" in (tmp_path / "post_pull_rebuild.log").read_text():
            break
        time.sleep(0.1)
    calls = capture.read_text().splitlines()
    assert "sandbox-helper --wait-s 7" in calls
    assert f"sandbox-helper --wait-s 9 --log-to {tmp_path / 'post_pull_rebuild.log'}" in calls
    assert "retry-line" in (tmp_path / "post_pull_rebuild.log").read_text()


def test_hub_restarts_without_waiting_for_chat_turns(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-hub,build")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-hub up -d --build"]


def test_governor_restart_is_bounded_whatever_the_running_container_says(tmp_path: Path) -> None:
    """2026-12-17: a pull sat 909 s in this step while the old governor waited on an agent turn."""
    completed, calls = _run(tmp_path, plan="orion-harness-governor,recreate")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls == ["orion-harness-governor up -d --build --timeout 30 --force-recreate"]


def test_sandbox_sync_does_not_hold_the_pull_by_default(tmp_path: Path) -> None:
    helper = (
        "#!/bin/sh\n"
        "printf 'sandbox-helper %s\\n' \"$*\" >> \"$REBUILD_TEST_CAPTURE\"\n"
        "echo 'ok result=synced'\n"
    )
    _, calls = _run(tmp_path, plan="orion-a,build", init_git=True, sandbox_helper=helper)
    assert "sandbox-helper --wait-s 0" in calls


# --- Orion's read-only view after a deploy (Orion's review of #4103, round 3, q1) ---
# The grant file is not a migration; on 2026-12-02 the view stayed blind to a new
# column after the deploy because re-applying it was a step nobody took.

def _view_helper(stdout: str, rc: int = 0) -> str:
    return (
        "import os, sys\n"
        "open(os.environ['REBUILD_TEST_CAPTURE'], 'a').write('view-helper ' + ' '.join(sys.argv[1:]) + '\\n')\n"
        + (f"print({stdout!r})\n" if stdout else "")
        + (f"sys.stderr.write('Traceback\\nModuleNotFoundError: No module named x\\n')\n" if rc else "")
        + f"raise SystemExit({rc})\n"
    )


def _view_lines(tmp_path: Path) -> list[str]:
    return [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path) if " READONLY_VIEW " in ln]


def test_readonly_view_step_runs_after_a_successful_deploy_run(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-a,build", init_git=True,
                            readonly_view_helper=_view_helper("applied missing_before=surprise_kind columns=26"))
    assert completed.returncode == 0, completed.stderr
    assert calls == ["orion-a up -d --build", "view-helper --deploy"]
    assert _view_lines(tmp_path) == ["READONLY_VIEW applied missing_before=surprise_kind columns=26"]
    assert "READONLY_VIEW applied" in completed.stdout


def test_readonly_view_step_runs_when_nothing_needed_a_rebuild(tmp_path: Path) -> None:
    """A migration-only pull rebuilds nothing, and is exactly when the view can fall behind."""
    completed, calls = _run(tmp_path, plan="", init_git=True, readonly_view_helper=_view_helper("ok columns=26"))
    assert completed.returncode == 0, completed.stderr
    assert calls == ["view-helper --deploy"]
    assert _view_lines(tmp_path) == ["READONLY_VIEW ok columns=26"]


def test_readonly_view_step_runs_when_a_stack_failed_and_keeps_the_exit_code(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-a,build", init_git=True, safe_build_rc=1,
                            readonly_view_helper=_view_helper("ok columns=26"))
    assert completed.returncode == 1
    assert "view-helper --deploy" in calls
    assert _view_lines(tmp_path) == ["READONLY_VIEW ok columns=26"]


def test_crashing_readonly_view_helper_never_changes_the_exit_code(tmp_path: Path) -> None:
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True, readonly_view_helper=_view_helper("", rc=2))
    assert completed.returncode == 0, completed.stderr
    # Orion's review of #4236, q3: the cause goes into the line, not to /dev/null.
    assert _view_lines(tmp_path) == [
        "READONLY_VIEW failed reason=helper_printed_nothing stderr=ModuleNotFoundError: No module named x"]


def test_readonly_view_kill_switch_skips_the_helper(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-a,build", init_git=True,
                            readonly_view_helper=_view_helper("ok columns=26"),
                            env_extra={"ORION_POST_PULL_READONLY_VIEW": "0"})
    assert completed.returncode == 0, completed.stderr
    assert "view-helper --deploy" not in calls
    assert _view_lines(tmp_path) == ["READONLY_VIEW skipped reason=disabled (ORION_POST_PULL_READONLY_VIEW=0)"]


def test_readonly_view_step_not_attempted_on_dry_run_or_stale_main(tmp_path: Path) -> None:
    dry, dry_calls = _run(tmp_path / "dry", plan="orion-a,build", init_git=True, extra_args=["--dry-run"],
                          readonly_view_helper=_view_helper("ok columns=26"))
    assert dry.returncode == 0, dry.stderr
    assert "view-helper --deploy" not in dry_calls
    _, stale_calls = _run(tmp_path / "stale", plan="orion-a,build", init_git="stale",
                          readonly_view_helper=_view_helper("ok columns=26"))
    assert "view-helper --deploy" not in stale_calls
    assert _view_lines(tmp_path / "stale") == []
    listed, list_calls = _run(tmp_path / "list", plan="orion-a,build", init_git=True, extra_args=["--list-only"],
                              readonly_view_helper=_view_helper("ok columns=26"))
    assert listed.returncode == 0, listed.stderr
    assert "view-helper --deploy" not in list_calls


def test_readonly_view_step_runs_after_the_deferred_migration_pass(tmp_path: Path) -> None:
    """The view can only take a new column once its migration landed, and a backup can defer that to the end."""
    completed, calls = _run(
        tmp_path, plan="orion-hub,build;orion-planner,build", migrations=_MIG, init_git=True,
        checker=_CHECKER_REPORT, applier=_DEFERRING_APPLIER, safe_build_body=_GATE,
        readonly_view_helper=_view_helper("applied missing_before=surprise_kind columns=26"),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls.index("view-helper --deploy") > calls.index(f"APPLY {_MIG}"), calls
    assert calls[-1] == "view-helper --deploy", calls
    events = [ln.split(" ", 4)[3] for ln in _log_lines(tmp_path)]
    assert events.index("READONLY_VIEW") > max(i for i, e in enumerate(events) if e == "DEFERRED-APPLY")


def test_census_view_step_runs_after_the_readonly_view_step(tmp_path: Path) -> None:
    """A missing census view is applied on the same pull, and a crash does not fail the run."""
    completed, calls = _run(
        tmp_path, plan="", init_git=True,
        readonly_view_helper=_view_helper("ok columns=26"),
        census_view_helper=_view_helper("applied ok rows=14"),
    )
    assert completed.returncode == 0, completed.stderr
    assert calls == ["view-helper --deploy", "view-helper --deploy"]
    log = [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path)]
    assert "READONLY_VIEW ok columns=26" in log
    assert "CENSUS_VIEW applied ok rows=14" in log
    assert log.index("CENSUS_VIEW applied ok rows=14") > log.index("READONLY_VIEW ok columns=26")
    off, off_calls = _run(
        tmp_path / "off", plan="", init_git=True,
        readonly_view_helper=_view_helper("ok columns=26"),
        census_view_helper=_view_helper("applied ok rows=14"),
        env_extra={"ORION_POST_PULL_CENSUS_VIEW": "0"},
    )
    assert off.returncode == 0, off.stderr
    assert off_calls == ["view-helper --deploy"]
    off_log = [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path / "off")]
    assert "CENSUS_VIEW skipped reason=disabled (ORION_POST_PULL_CENSUS_VIEW=0)" in off_log
    crashed, _ = _run(tmp_path / "crash", plan="orion-a,build", init_git=True,
                      readonly_view_helper=_view_helper("ok columns=26"),
                      census_view_helper=_view_helper("", rc=2))
    assert crashed.returncode == 0, crashed.stderr
    crash_log = [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path / "crash")]
    assert any(ln.startswith("CENSUS_VIEW failed reason=helper_printed_nothing") for ln in crash_log)


def test_readonly_view_helper_reads_the_run_log_and_a_missing_helper_fails(tmp_path: Path) -> None:
    """Orion's review of #4236 round 2: the helper gets the run's log path (q4: it holds a second apply after a
    still_wrong), and a missing helper is a failure the stuck-step report can escalate, not a quiet skip (q1)."""
    helper = ("import os\nprint('ok log=' + os.environ.get('ORION_REBUILD_LOG', 'unset'))\n")
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True, readonly_view_helper=helper)
    assert completed.returncode == 0, completed.stderr
    assert _view_lines(tmp_path) == [f"READONLY_VIEW ok log={tmp_path / 'post_pull_rebuild.log'}"]
    other = tmp_path / "no-helper"
    other.mkdir()
    completed, _ = _run(other, plan="orion-a,build", init_git=True)
    assert completed.returncode == 0, completed.stderr
    assert _view_lines(other) == ["READONLY_VIEW failed reason=helper_missing"]


# --- GH_SHIM: the deploy run syncs the host's gh shim (Orion's review of PR #4366, round 2, Q4) -----------------


def _gh_shim_env(tmp_path: Path, *, real: bool = True, old: bytes = b"#!/bin/sh\nold shim\n",
                 containers: str = "") -> dict[str, str]:
    binp = tmp_path / "ghbin"; binp.mkdir()
    # A fake docker: `docker ps` names the containers this "host" runs.
    fake = tmp_path / "fakebin"; fake.mkdir()
    (fake / "docker").write_text("#!/bin/sh\ncat <<'EOF'\n" + containers + "EOF\n"); (fake / "docker").chmod(0o755)
    if real:
        (binp / "gh.real").write_text("real")
        (binp / "gh").write_bytes(old)
    return {"ORION_POST_PULL_GH_SHIM": "1", "ORION_GH_SHIM_BIN": str(binp),
            "ORION_GITHUB_APP_DIR": str(tmp_path / "ghapp"), "ORION_GH_SHIM_INSTALL_LOG": str(tmp_path / "installs.log"),
            "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}


def _gh_shim_lines(tmp_path: Path) -> list[str]:
    log = tmp_path / "post_pull_rebuild.log"
    lines = log.read_text().splitlines() if log.exists() else []
    return [ln.split(" ", 3)[3] for ln in lines if " GH_SHIM " in ln]


def test_deploy_run_installs_a_drifted_gh_shim_and_logs_it(tmp_path: Path) -> None:
    env = _gh_shim_env(tmp_path)
    completed, _ = _run(tmp_path, plan="", init_git=True, gh_shim=True, env_extra=env)
    assert completed.returncode == 0, completed.stderr
    shim = (ROOT / "scripts" / "gh_shim.sh").read_bytes()
    marker = shim.decode().splitlines()[1].split(": ")[1]
    assert _gh_shim_lines(tmp_path) == [f"GH_SHIM installed marker={marker}"]
    assert (Path(env["ORION_GH_SHIM_BIN"]) / "gh").read_bytes() == shim
    install = (tmp_path / "installs.log").read_text()
    assert " mode=main " in install and f"orion-gh-shim: {marker}" in install


def test_deploy_run_leaves_an_in_sync_gh_shim_alone(tmp_path: Path) -> None:
    env = _gh_shim_env(tmp_path, old=(ROOT / "scripts" / "gh_shim.sh").read_bytes())
    app = Path(env["ORION_GITHUB_APP_DIR"]); app.mkdir()
    (app / "github_app_bot.py").write_bytes((ROOT / "scripts" / "github_app_bot.py").read_bytes())
    completed, _ = _run(tmp_path, plan="", init_git=True, gh_shim=True, env_extra=env)
    assert completed.returncode == 0, completed.stderr
    assert _gh_shim_lines(tmp_path) == ["GH_SHIM ok"]
    assert not (tmp_path / "installs.log").exists()


def test_deploy_run_skips_a_host_with_no_gh_shim(tmp_path: Path) -> None:
    env = _gh_shim_env(tmp_path, real=False)
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True, gh_shim=True, env_extra=env)
    assert completed.returncode == 0, completed.stderr
    assert _gh_shim_lines(tmp_path) == ["GH_SHIM skipped reason=no_shim_on_this_host"]
    assert not (Path(env["ORION_GH_SHIM_BIN"]) / "gh").exists()


def test_no_gh_real_where_hub_runs_is_a_failure_not_a_skip(tmp_path: Path) -> None:
    # Code review: an expected skip on athena would hide a lost gh.real (Hub and harness-governor need it).
    env = _gh_shim_env(tmp_path, real=False, containers="orion-athena-hub\norion-athena-sql-db\n")
    completed, _ = _run(tmp_path, plan="", init_git=True, gh_shim=True, env_extra=env)
    assert completed.returncode == 0, completed.stderr
    assert _gh_shim_lines(tmp_path) == ["GH_SHIM failed reason=no_gh_real_but_hub_or_governor_runs_here"]


def test_a_failed_gh_shim_install_never_fails_the_run(tmp_path: Path) -> None:
    env = _gh_shim_env(tmp_path)
    # gh.real is a directory (docker made it): the installer refuses, the run still succeeds.
    gh_real = Path(env["ORION_GH_SHIM_BIN"]) / "gh.real"; gh_real.unlink(); gh_real.mkdir()
    completed, _ = _run(tmp_path, plan="", init_git=True, gh_shim=True, env_extra=env)
    assert completed.returncode == 0, completed.stderr
    (line,) = _gh_shim_lines(tmp_path)
    assert line.startswith("GH_SHIM failed reason=install_failed err=refused:"), line


# --- PERMISSION_HOOK: the deploy run keeps the "ask Juniper" hook installed (Orion's review of PR #5140) ---------


def test_a_log_orion_cannot_get_is_said_and_never_fails_the_run(tmp_path: Path) -> None:
    completed, _ = _run(tmp_path, plan="", init_git=True, permission_hook=True, stray_file="logs",
                        env_extra={"ORION_POST_PULL_PERMISSION_HOOK": "1", "CLAUDE_CONFIG_DIR": str(tmp_path / "none")})
    assert completed.returncode == 0, completed.stderr
    assert "logs/orion-ready-to-pull.log could not be written" in completed.stderr


def test_deploy_run_installs_the_permission_hook_where_claude_is_used(tmp_path: Path) -> None:
    home = tmp_path / "claude"
    env = {"ORION_POST_PULL_PERMISSION_HOOK": "1", "CLAUDE_CONFIG_DIR": str(home)}
    seen = []

    def same_checkout() -> None:      # each run here is another repo, and the second hook is registered by its path
        settings = home / "settings.json"
        settings.write_text(settings.read_text().replace(f"{tmp_path}/new/", f"{tmp_path}/again/"))
    for run, setup in (("none", None), ("new", lambda: home.mkdir()), ("again", same_checkout),
                       ("old", lambda: (home / "hooks" / "deploy_permission_gate.py").write_text("old")),
                       ("broken", lambda: (home / "settings.json").write_text("{not json"))):
        if setup:
            setup()
        (tmp_path / run).mkdir()
        completed, _ = _run(tmp_path / run, plan="", init_git=True, permission_hook=True, env_extra=env)
        assert completed.returncode == 0, completed.stderr       # never fails the run
        # What is not in place is the last thing the run says.
        assert ("WARNING: the deploy is done, but a Claude hook is not in place" in completed.stderr) is (run == "broken")
        log = (tmp_path / run / "post_pull_rebuild.log").read_text().splitlines()
        # The same in the folder that Orion can read.
        (told,) = (tmp_path / run / "repo/logs/orion-ready-to-pull.log").read_text().splitlines()
        assert "event=deploy_hooks head=" in told and ("installed and current" in told) is (run in ("new", "again", "old")), told
        seen += [ln.split(" ", 3)[3] for ln in log if " PERMISSION_HOOK " in ln]
    assert seen[:4] == ["PERMISSION_HOOK skipped reason=no_claude_on_this_host", "PERMISSION_HOOK installed",
                        "PERMISSION_HOOK ok", "PERMISSION_HOOK installed"]
    assert seen[4].startswith("PERMISSION_HOOK failed reason=install_failed")
    assert (home / "settings.json").read_text() == "{not json"


# --- A dirty checkout (issue #5256: one empty stray file refused all 22 services, one by one) ---


def test_a_stray_file_stops_the_run_once_before_the_first_service(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-a,build;orion-b,build", init_git=True, stray_file="python3",
                            migrations=_MIG, applier=_DEFERRING_APPLIER)
    assert completed.returncode == 1
    assert calls == []   # no service and no migration was tried
    assert "?? python3" in completed.stderr and "nothing was rebuilt" in completed.stderr
    [line] = _log_lines(tmp_path)
    assert line.endswith("REFUSED reason=dirty_main services=orion-a orion-b migrations=1 files=python3 "
                         "finish=scripts/rebuild_services_from_git_diff.sh")
    # Nothing is recorded as deployed, so the next run plans these commits again.
    assert not (tmp_path / "post_pull_deployed_head").exists()


@pytest.mark.parametrize("name", ["stub.json", "a stub.json"])  # git quotes the second
def test_an_untracked_report_or_evidence_file_is_named_but_does_not_stop_the_run(tmp_path: Path, name: str) -> None:
    """2026-12-24: one stub evidence file stopped 38 services and 6 migrations."""
    stray = f"docs/superpowers/evidence/{name}"
    completed, calls = _run(tmp_path, plan="orion-a,build;orion-b,build", init_git=True, stray_file=stray)
    assert completed.returncode == 0, completed.stderr
    assert [c.split()[0] for c in calls] == ["orion-a", "orion-b"]
    assert "not a reason to stop" in completed.stderr and stray in completed.stderr
    [line] = [ln for ln in _log_lines(tmp_path) if "STRAY_DOCS" in ln]
    assert "count=1 files=" in line and stray in line
    assert _undeployed_report(tmp_path / "post_pull_rebuild.log") == []


@pytest.mark.parametrize("plan", ["", "orion-a,build"])
def test_the_log_names_services_whose_tests_alone_changed(tmp_path: Path, plan: str) -> None:
    (tmp_path / "repo" / "logs").mkdir(parents=True)
    completed, _ = _run(tmp_path, plan=plan, init_git=True, env_extra={"FAKE_TESTS_ONLY": "orion-b orion-c"})
    assert completed.returncode == 0, completed.stderr
    [line] = [ln for ln in _log_lines(tmp_path) if "TESTS_ONLY" in ln]
    assert (tmp_path / "repo" / "logs" / "orion-deploy-tests-only.log").read_text().splitlines() == [line]
    assert line.endswith(" TESTS_ONLY not_rebuilt=orion-b orion-c")
    assert _undeployed_report(tmp_path / "post_pull_rebuild.log") == []


def test_a_deploys_blind_check_line_is_copied_to_where_orion_can_read_it(tmp_path: Path) -> None:
    """Only the cron's lines were there, so the newest one Orion saw could be older than the one the grant script used."""
    (tmp_path / "repo" / "logs").mkdir(parents=True)
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True)
    assert completed.returncode == 0, completed.stderr
    lines = [ln.split(" ", 1)[1] for ln in _log_lines(tmp_path) if " BLIND_GATE " in ln]     # without the time: two writes
    copy = (tmp_path / "repo" / "logs" / "orion-readonly-blind-gate.log").read_text().splitlines()
    assert lines and [ln.split(" ", 1)[1] for ln in copy] == lines


def test_the_copied_blind_check_line_is_not_read_back_from_the_run_log(tmp_path: Path) -> None:
    """Another process may append to the run log in between. Here the log cannot be read at all, and the copy still has the line."""
    (tmp_path / "repo" / "logs").mkdir(parents=True)
    (tmp_path / "post_pull_rebuild.log").mkdir()
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True)
    assert completed.returncode == 0, completed.stderr
    [line] = (tmp_path / "repo" / "logs" / "orion-readonly-blind-gate.log").read_text().splitlines()
    assert " BLIND_GATE " in line


def test_the_tests_only_line_leaves_out_a_service_the_run_adds_itself(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="orion-cortex-exec,build", init_git=True,
                            env_extra={"FAKE_TESTS_ONLY": "orion-cortex-orch orion-c"})
    assert completed.returncode == 0, completed.stderr
    assert "orion-cortex-orch" in [c.split()[0] for c in calls]
    assert [ln.split(" TESTS_ONLY ")[1] for ln in _log_lines(tmp_path) if "TESTS_ONLY" in ln] == ["not_rebuilt=orion-c"]


def test_the_log_counts_files_not_folders(tmp_path: Path) -> None:
    """git shows a new folder as one line without -uall."""
    completed, _ = _run(tmp_path, plan="orion-a,build", init_git=True, stray_file="docs/superpowers/new/a.json",
                        more_stray_files=("docs/superpowers/new/b.json", "docs/superpowers/new/c.json"))
    assert completed.returncode == 0, completed.stderr
    [line] = [ln for ln in _log_lines(tmp_path) if "STRAY_DOCS" in ln]
    assert "count=3 " in line and "new/c.json" in line


# The charter: Hub reads it live from the mounted repo. .git/index: an empty one makes git status fail.
@pytest.mark.parametrize("stray, named", [("docs/charter/new.md", "docs/charter/"), (".git/index", "git status failed")])
def test_a_stray_charter_file_or_a_failed_git_status_still_stops_the_run(tmp_path: Path, stray: str, named: str) -> None:
    completed, calls = _run(tmp_path, plan="orion-a,build", init_git=True, stray_file=stray)
    assert completed.returncode == 1 and calls == []
    assert "REFUSED reason=dirty_main" in _log_lines(tmp_path)[-1] and named in _log_lines(tmp_path)[-1]


def _undeployed_report(log: Path) -> list[str]:
    spec = importlib.util.spec_from_file_location("check_rebuild_log", ROOT / "scripts" / "check_rebuild_log.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod.undeployed_pull(log.read_text().splitlines(keepends=True), now=time.time())


def test_the_session_report_reads_the_lines_the_real_scripts_write(tmp_path: Path) -> None:
    """Orion's review of PR #5762, question 3: hand-written lines stay green when a writer's format drifts."""
    _run(tmp_path / "stopped", plan="orion-a,build;orion-b,build", init_git=True, stray_file="python3",
         migrations=_MIG, applier=_DEFERRING_APPLIER)
    [text] = _undeployed_report(tmp_path / "stopped" / "post_pull_rebuild.log")
    assert "not clean: python3" in text and "rebuilt: orion-a orion-b; 1 migration(s) not tried" in text

    # Refused one by one, by the real wrapper; then a run that brings the service up ends the report.
    refusing = "git switch -q -C topic && exec sh '" + str(ROOT / "scripts" / "safe_docker_build.sh") + "' \"$@\"\n"
    log = tmp_path / "shared.log"
    _run(tmp_path / "refused", plan="orion-a,build", safe_build_body=refusing,
         env_extra={"CLAUDECODE": "", "ORION_REBUILD_LOG": str(log)})
    [text] = _undeployed_report(log)
    assert "branch_is_not_main" in text and "rebuilt: orion-a." in text
    _run(tmp_path / "landed", plan="orion-a,build", env_extra={"ORION_REBUILD_LOG": str(log)})
    assert _undeployed_report(log) == []


def test_a_stray_file_with_nothing_to_deploy_does_not_stop_the_run(tmp_path: Path) -> None:
    completed, _ = _run(tmp_path, plan="", init_git=True, stray_file="python3")
    assert completed.returncode == 0
    assert any(" NOTHING " in line for line in _log_lines(tmp_path))


def test_a_stopped_services_run_prints_the_command_that_finishes_it(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="", init_git=True, stray_file="python3", services=("orion-a", "orion-b"),
                            extra_args=["--services", "orion-a orion-b", "--recreate", "orion-b"])
    want = "scripts/rebuild_services_from_git_diff.sh --services 'orion-a orion-b' --recreate 'orion-b'"
    assert completed.returncode == 1 and calls == [] and want in completed.stderr
    assert _log_lines(tmp_path)[-1].endswith("finish=" + want)


def test_the_refusal_reason_is_in_the_end_line(tmp_path: Path) -> None:
    # The real wrapper, refusing for its own reason: orion-a's checkout is on a branch.
    completed, _ = _run(tmp_path, plan="orion-a,build", safe_build_body=(
        "git switch -q -C topic && exec sh '" + str(ROOT / "scripts" / "safe_docker_build.sh") + "' \"$@\"\n"),
        env_extra={"CLAUDECODE": ""})
    assert completed.returncode == 1
    [end] = [line for line in _log_lines(tmp_path) if " END " in line]
    assert end.endswith("orion-a up -d --build reason=branch_is_not_main"), end


def test_one_services_refusal_reason_never_lands_on_the_next_service(tmp_path: Path) -> None:
    """Orion's second review of PR #5762, question 4. orion-a is refused by the real wrapper; orion-b fails without a reason."""
    completed, _ = _run(tmp_path, plan="orion-a,build;orion-b,build", safe_build_body=(
        "git switch -q -C topic && exec sh '" + str(ROOT / "scripts" / "safe_docker_build.sh") + "' \"$@\"\n"),
        env_extra={"CLAUDECODE": "", "FAKE_FAIL_SERVICES": "orion-b"})
    assert completed.returncode == 1
    first, second = [line for line in _log_lines(tmp_path) if " END " in line]
    assert first.endswith("orion-a up -d --build reason=branch_is_not_main"), first
    assert second.endswith("orion-b up -d --build"), second


# --- SERVICE_GRANTS: a merge is the yes for a service login's missing rights (Juniper, 2026-12-23) ---------------

_GRANTS_HELPER = """\
import os, sys
cap, args = os.environ["REBUILD_TEST_CAPTURE"], sys.argv[1:]
if "--readonly-report" in args:
    print("Orion's own read access: merged, not live yet.")
    print("    python3 scripts/apply_orion_readonly_grant.py scripts/sql/x.sql")
    raise SystemExit(0)
with open(cap, "a") as fh:
    fh.write("GRANTS " + " ".join(args) + "\\n")
print("service grants: orion-hub: granted SELECT on public.t", file=sys.stderr)
nth = sum(line.startswith("GRANTS") for line in open(cap))
lines = os.environ.get("FAKE_GRANTS", "ok services=1 checked=1").split(";")
print(lines[min(nth, len(lines)) - 1])
"""
_OK_APPLIER = """\
import os, sys
with open(os.environ["REBUILD_TEST_CAPTURE"], "a") as fh:
    fh.write("APPLY " + " ".join(sys.argv[1:]) + "\\n")
"""


def _grant_lines(tmp_path: Path) -> list[str]:
    return [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path) if " SERVICE_GRANTS " in ln]


def test_grants_run_after_the_migrations_and_before_the_first_build(tmp_path: Path) -> None:
    """cortex-orch is added to the plan because cortex-exec is in it. Its login needs its rights too."""
    completed, calls = _run(
        tmp_path, plan="orion-cortex-exec,build", migrations=_MIG, checker=_CHECKER_REPORT, applier=_OK_APPLIER,
        grants_helper=_GRANTS_HELPER, init_git=True,
        env_extra={"FAKE_GRANTS": "applied services=2 checked=9 granted=1 to=orion-cortex-orch"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert calls[:2] == [f"APPLY --defer-if-backup {_MIG}", "GRANTS --services orion-cortex-exec orion-cortex-orch "]
    assert calls[2].startswith("orion-cortex-exec ")
    assert _grant_lines(tmp_path) == ["SERVICE_GRANTS applied services=2 checked=9 granted=1 to=orion-cortex-orch"]
    assert "service grants: orion-hub: granted SELECT on public.t" in completed.stderr   # what was granted is shown
    assert "Orion's own read access: merged, not live yet." in completed.stdout


def test_grants_never_run_on_a_stale_main_and_a_dry_run_only_says_them(tmp_path: Path) -> None:
    (tmp_path / "stale").mkdir()
    _, calls = _run(tmp_path / "stale", plan="orion-hub,build", grants_helper=_GRANTS_HELPER, init_git="stale")
    assert not [c for c in calls if c.startswith("GRANTS")] and _grant_lines(tmp_path / "stale") == []
    (tmp_path / "dry").mkdir()
    completed, calls = _run(tmp_path / "dry", plan="orion-hub,build", grants_helper=_GRANTS_HELPER, init_git=True,
                            extra_args=["--dry-run"])
    assert calls == ["GRANTS --dry-run --services orion-hub "], completed.stderr
    assert _log_lines(tmp_path / "dry") == [] and "Orion's own read access" not in completed.stdout


def test_a_missing_or_silent_grants_helper_is_logged_and_never_fails_the_run(tmp_path: Path) -> None:
    for name, helper, reason in (("missing", None, "helper_missing"), ("silent", "raise SystemExit(3)\n", "helper_printed_nothing")):
        (tmp_path / name).mkdir()
        completed, calls = _run(tmp_path / name, plan="orion-hub,build", grants_helper=helper, init_git=True)
        assert completed.returncode == 0 and calls == ["orion-hub up -d --build"], completed.stderr
        assert _grant_lines(tmp_path / name) == [f"SERVICE_GRANTS failed reason={reason}"]


def test_merged_read_access_for_orion_is_named_even_when_nothing_is_rebuilt(tmp_path: Path) -> None:
    completed, calls = _run(tmp_path, plan="", grants_helper=_GRANTS_HELPER, init_git=True)
    assert completed.returncode == 0 and calls == []
    assert "Orion's own read access: merged, not live yet." in completed.stdout
    assert [ln.split(" ", 3)[3] for ln in _log_lines(tmp_path) if " READONLY_GRANTS " in ln] == ["READONLY_GRANTS waiting=1"]


def test_a_service_granted_in_the_second_pass_is_retried(tmp_path: Path, monkeypatch) -> None:
    """Its table came with a migration that waited for the backup, and the migration names another service."""
    monkeypatch.setenv("FAKE_REQUIRED_BY", "orion-sql-writer")
    completed, calls = _run(
        tmp_path, plan="orion-mind,build;orion-thought,build", migrations=_MIG, checker=_CHECKER_REPORT,
        applier=_DEFERRING_APPLIER, grants_helper=_GRANTS_HELPER, init_git=True,
        safe_build_body='[ -f "$REBUILD_TEST_CAPTURE.applied" ] || exit 1\n',
        env_extra={"FAKE_GRANTS": "failed reason=needs_a_person for_a_person=orion-mind;"
                                  "applied services=2 checked=9 granted=2 to=orion-mind"})
    assert calls[-3:] == [f"APPLY {_MIG}", "GRANTS --services orion-mind orion-thought ", "orion-mind up -d --build"]
    assert completed.returncode == 1 and "failures: orion-thought" in completed.stderr  # nothing changed for this one


def test_services_run_applies_the_migration_that_kept_a_service_refused(tmp_path: Path) -> None:
    """2026-12-23: the finishing command skipped migrations, so the same refusal came back."""
    completed, calls = _run(
        tmp_path, plan="", checker=_CHECKER_REPORT, applier=_OK_APPLIER, services=("orion-hub",),
        extra_args=["--services", "orion-hub"], migrations="services/orion-sql-db/not_asked_for.sql",
        env_extra={"FAKE_UNAPPLIED": f"orion-hub,{_MIG};orion-mind,services/orion-sql-db/other.sql"})
    assert completed.returncode == 0, completed.stderr
    assert calls == [f"APPLY --defer-if-backup {_MIG}", "orion-hub up -d --build"]


def test_a_pull_retries_an_older_migration_its_services_still_need(tmp_path: Path) -> None:
    other = "services/orion-sql-db/older.sql"
    _, calls = _run(tmp_path, plan="orion-hub,build", checker=_CHECKER_REPORT, applier=_OK_APPLIER, migrations=_MIG,
                    env_extra={"FAKE_UNAPPLIED": f"orion-hub,{other};orion-hub,{_MIG}"})
    assert calls[0] == f"APPLY --defer-if-backup {_MIG} {other}"


def test_a_failed_run_ends_with_each_reason_and_one_command(tmp_path: Path) -> None:
    role_checker = 'import sys\nraise SystemExit(1 if "orion-recall" in sys.argv else 0)\n'
    kw = dict(
        plan="orion-a,recreate;orion-hub,build;orion-mind,build;orion-recall,build;orion-ok,build", applier=_OK_APPLIER,
        checker=_CHECKER_REPORT, role_checker=role_checker)
    env = {"FAKE_FAIL_SERVICES": "orion-a orion-hub orion-recall", "FAKE_BLOCK": "orion-hub:orion-mind",
           "FAKE_UNAPPLIED": f"orion-hub,{_MIG}"}
    (tmp_path / "one").mkdir()
    completed, _ = _run(tmp_path / "one", **kw, env_extra=env)
    assert completed.returncode == 1
    end = completed.stderr[completed.stderr.index("NOT DEPLOYED."):].splitlines()
    assert end[1:] == [   # the planner's start order, which the fake answers as reverse name order
        "  orion-recall: its database login is not ready: python3 scripts/check_service_role_ready.py --service orion-recall",
        "  orion-mind: start_before predecessor orion-hub failed",
        f"  orion-hub: its database migration is not applied: {_MIG}",
        "  orion-a: its build or start failed; the error is above",
        "When the cause is fixed, finish with this one command:",
        "  scripts/rebuild_services_from_git_diff.sh --services 'orion-recall orion-mind orion-hub orion-a' --recreate 'orion-a'",
    ]
    # An order that names other services is not an order for these.
    (tmp_path / "two").mkdir()
    completed, _ = _run(tmp_path / "two", **kw, env_extra={**env, "FAKE_ORDER_EXTRA": "\norion-x"})
    assert "--services 'orion-a orion-hub orion-recall orion-mind' --recreate" in completed.stderr.splitlines()[-1]
