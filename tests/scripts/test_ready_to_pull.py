"""A pull request is ready only when a merge and a git pull are all that is left (Juniper, 2026-12-25).

Each test builds a small repo with a remote, live .env files and a real Postgres, and runs the real checker, hook, planner,
migration step and deploy gates. gh is a file with the answer in it.
"""
from __future__ import annotations

import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse
from uuid import uuid4

import pytest
import yaml

psycopg2 = pytest.importorskip("psycopg2")

ROOT = Path(__file__).resolve().parents[2]
COPIED = """scripts/check_ready_to_pull.py scripts/hooks/ready_to_pull.py scripts/hooks/pr_draft_gate.py
scripts/orion_session_thread_lib.py scripts/agent_board_lib.py scripts/worktree_lib.py scripts/sync_local_env_from_example.py
scripts/rebuild_affected_services.py scripts/apply_post_pull_migrations.py scripts/apply_service_grants.py
scripts/apply_orion_readonly_grant.py scripts/check_service_role_ready.py scripts/check_sql_migrations_applied.py
scripts/check_env_template_parity.py scripts/check_service_hostname_refs.py scripts/install_deploy_permission_gate.py
scripts/hooks/deploy_permission_gate.py orion/sql_migration_drift.py orion/session_threads/pr_message.py""".split()
VIEW = "orion_scope.asks"
MIGRATION = "services/orion-sql-db/manual_migration_marks_v1.sql"
ADDITIVE = "-- ORION-MIGRATION-REQUIRED-BY: orion-hub\nCREATE TABLE IF NOT EXISTS marks (id bigint, note text);\n"


def sh(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    uri = os.environ.get("POST_PULL_MIGRATIONS_TEST_POSTGRES_URI", "").strip()
    if uri:
        u = urlparse(uri)
        yield dict(host=u.hostname, port=u.port or 5432, user=unquote(u.username or "postgres"), password=unquote(u.password or ""))
        return
    bins = sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb"))
    if not bins:
        if os.environ.get("CI"):
            pytest.fail("CI must provide POST_PULL_MIGRATIONS_TEST_POSTGRES_URI")
        pytest.skip("no Postgres to test against")
    tmp = tmp_path_factory.mktemp("pg")
    ctl = [str(Path(bins[-1]).parent / "pg_ctl"), "-D", str(tmp / "data")]
    subprocess.run([bins[-1], "-D", str(tmp / "data"), "-U", "postgres", "-A", "trust"], check=True, capture_output=True)
    subprocess.run([*ctl, "-w", "-l", str(tmp / "log"), "-o", f"-k {tmp} -p 54329 -c listen_addresses=''", "start"], check=True, capture_output=True)
    yield dict(host=str(tmp), port=54329, user="postgres", password="")
    subprocess.run([*ctl, "-m", "immediate", "stop"], capture_output=True)


class World:
    def __init__(self, tmp: Path, server: dict, db: str):
        self.tmp, self.server, self.db = tmp, server, db
        self.primary, self.remote, self.dev = tmp / "primary", tmp / "remote.git", tmp / "dev"
        self.state = tmp / ".orion"
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith(("ORION_", "CLAUDE"))},
                    "HOME": str(tmp), "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1",
                    "ORION_MESH_HOST": "athena", "ORION_PG_HOST": str(server["host"]), "ORION_PG_PORT": str(server["port"]),
                    "ORION_PG_USER": server["user"], "ORION_PG_PASSWORD": server["password"], "ORION_PG_DB": db,
                    "ORION_MIGRATION_APPLY_PSQL": "false", "ORION_READY_POLL_S": "0.2", "ORION_READY_WATCH_S": "3"}

    def sql(self, text: str, db: str = "") -> None:
        conn = psycopg2.connect(dbname=db or self.db, **self.server)
        conn.autocommit = True
        try:
            conn.cursor().execute(text)
        finally:
            conn.close()

    def write(self, where: Path, files: dict[str, str]) -> None:
        for rel, text in files.items():
            (where / rel).parent.mkdir(parents=True, exist_ok=True)
            (where / rel).write_text(text)

    def push(self, branch: str, files: dict[str, str], number: int = 0) -> str:
        """Commit these files on the branch, push it, and let gh know it as an open, ready pull request."""
        sh(self.dev, "fetch", "-q", "origin")
        if branch == "main":
            sh(self.dev, "checkout", "-q", "-B", "main", "origin/main")
        elif subprocess.run(["git", "checkout", "-q", branch], cwd=self.dev, capture_output=True).returncode:
            sh(self.dev, "checkout", "-q", "-b", branch, "origin/main")
        self.write(self.dev, files)
        sh(self.dev, "add", "-A")
        sh(self.dev, "commit", "-qm", f"change {uuid4().hex[:6]}")
        sh(self.dev, "push", "-q", "origin", branch)
        head = sh(self.dev, "rev-parse", "HEAD")
        if number:
            sh(self.dev, "push", "-q", "-f", "origin", f"HEAD:refs/pull/{number}/head")
            self.gh(number, branch, head)
        return head

    def gh(self, number: int, branch: str, head: str, **more) -> None:
        (self.tmp / "gh.json").write_text(json.dumps({"number": number, "headRefName": branch, "headRefOid": head, "isDraft": False,
                                                      "state": "OPEN", "files": [], "changedFiles": 0, **more}))

    def merge(self, branch: str) -> None:
        sh(self.dev, "fetch", "-q", "origin")
        sh(self.dev, "checkout", "-q", "-B", "main", "origin/main")
        sh(self.dev, "merge", "-q", "--no-ff", "-m", f"merge {branch}", branch)
        sh(self.dev, "push", "-q", "origin", "main")

    def check(self, *args: str, **env: str) -> tuple[int, dict]:
        r = subprocess.run([sys.executable, str(self.primary / "scripts/check_ready_to_pull.py"), "--json", *args],
                           env={**self.env, **env}, capture_output=True, text=True, timeout=120)
        assert r.stdout, r.stderr
        return r.returncode, json.loads(r.stdout)

    def hook(self, event: str, command: str = "", session: str = "s1", payload: dict | None = None, **env: str):
        """(exit code, stdout as JSON or None, stderr)"""
        r = subprocess.run([sys.executable, str(self.primary / "scripts/hooks/ready_to_pull.py")], env={**self.env, **env}, text=True,
                           cwd=self.primary, capture_output=True, timeout=120, input=json.dumps(
                               {"hook_event_name": event, "session_id": session, "cwd": str(self.primary), "tool_name": "Bash",
                                "tool_input": {"command": command} if command else {}, **(payload or {})}))
        return r.returncode, json.loads(r.stdout) if r.stdout.strip() else None, r.stderr

    def ready(self, number: int = 7, prefix: str = "", **env: str) -> str:
        """What the hook says to gh pr ready: "" when it lets it through, else the refusal."""
        _rc, out, _err = self.hook("PreToolUse", f"{prefix}gh pr ready {number}", **env)
        said = (out or {}).get("hookSpecificOutput", {})
        assert said.get("permissionDecision") != "ask"
        return said.get("permissionDecisionReason", "") if said.get("permissionDecision") == "deny" else ""

    def trees(self) -> int:
        return len(sh(self.primary, "worktree", "list").splitlines())


def registry(**services: dict) -> str:
    return yaml.safe_dump({"services": {n: {"writer": True, "dsn_env_keys": ["PG_DSN"], **s} for n, s in services.items()}})


HUB = {"current_role": "orion_hub", "reads": ["public.base"]}
REG = "config/integration/postgres_table_writers.yaml"


def reads(*more: str) -> dict[str, str]:
    return {REG: registry(**{"orion-hub": {**HUB, "reads": ["public.base", *more]}}), "services/orion-hub/app.py": f"x = {len(more)}\n"}


def view_file(column: str = "id") -> dict[str, str]:
    return {"scripts/sql/2026-12-25_asks.sql": f"BEGIN;\nCREATE SCHEMA IF NOT EXISTS orion_scope;\nCREATE OR REPLACE VIEW {VIEW} AS "
                                               f"SELECT {column} FROM public.base;\nGRANT SELECT ON {VIEW} TO orion_readonly;\nCOMMIT;\n"}


@pytest.fixture
def world(tmp_path: Path, server: dict):
    db = f"rtp_{uuid4().hex[:10]}"
    w = World(tmp_path, server, db)
    w.sql(f"CREATE DATABASE {db}", "postgres")
    try:
        w.sql("CREATE TABLE base (id bigint, note text); CREATE ROLE orion_hub LOGIN PASSWORD 'p';"
              "GRANT USAGE ON SCHEMA public TO orion_hub; GRANT SELECT ON base TO orion_hub")
        (tmp_path / "bin").mkdir()
        gh = tmp_path / "bin" / "gh"
        gh.write_text(f'#!/bin/sh\n[ "$1 $2" = "pr view" ] && cat "{tmp_path}/gh.json"\n')
        gh.chmod(0o755)
        w.dev.mkdir()
        sh(w.dev, "init", "-q", "-b", "main")
        for rel in [*COPIED, *(str(p.relative_to(ROOT)) for p in (ROOT / "orion/postgres").glob("*.py"))]:
            (w.dev / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, w.dev / rel)
        start = {".gitignore": ".env\n__pycache__/\nlogs/\n.venv/\n", "orion/__init__.py": "", "orion/session_threads/__init__.py": "",
                 "scripts/service_rebuild_paths.yaml": yaml.safe_dump({
                     "start_before": {"orion-hub": ["orion-mind"]}, "hand_applied_migration_globs":
                     yaml.safe_load((ROOT / "scripts/service_rebuild_paths.yaml").read_text())["hand_applied_migration_globs"]}),
                 "scripts/sql/1_create_role_orion_hub.sql": "-- the login\n", "services/orion-sql-db/docker-compose.yml": "services: {}\n", **reads()}
        for name in ("orion-hub", "orion-mind", "orion-body-roam"):
            start |= {f"services/{name}/docker-compose.yml": f"services:\n  {name[6:]}:\n    build: .\n", f"services/{name}/app.py": "x = 0\n",
                      f"services/{name}/.env_example": 'PG_DSN=\nLIST=["a"]\n'}
        w.write(w.dev, start)
        sh(w.dev, "add", "-A")
        sh(w.dev, "commit", "-qm", "init")
        sh(tmp_path, "clone", "-q", "--bare", str(w.dev), str(w.remote))
        sh(w.dev, "remote", "add", "origin", str(w.remote))
        sh(tmp_path, "clone", "-q", str(w.remote), str(w.primary))
        w.write(w.primary, {f"services/{n}/.env": f'PG_DSN=postgresql://{n.replace("-", "_")}:p@db/x\nLIST=["a"]\n'
                            for n in ("orion-hub", "orion-mind", "orion-body-roam")})
        w.write(tmp_path, {".orion/post_pull_deployed_head": sh(w.primary, "rev-parse", "HEAD") + "\npending=\n"})
        w.sql("CREATE ROLE orion_readonly")
        yield w
    finally:
        w.sql(f"DROP DATABASE {db} WITH (FORCE)", "postgres")
        for role in ("orion_hub", "orion_body_roam", "orion_readonly"):
            w.sql(f"DROP ROLE IF EXISTS {role}", "postgres")


# ---- gh pr ready

def test_a_missing_view_is_refused_until_it_is_live(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    said = world.ready()
    assert "PR #7 stays a draft" in said and f"orion-hub: the view {VIEW} is not in the database" in said
    assert "python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_asks.sql --ask-juniper --pr 7" in said
    assert "orion_hub lacks" not in said                                  # the pull grants the right on it
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base; GRANT SELECT ON {VIEW} TO orion_readonly")
    assert world.ready() == ""
    assert world.trees() == 1                                             # no temporary checkout is left behind


def test_a_service_on_orions_own_read_login_is_refused_too_and_does_not_come_up_without_its_view(world):
    """The harness governor (PR #6038): no login file of its own, so nothing looked at the views it reads. It starts before Hub, so
    the pull would have replaced it, and its privacy filter would have held every GitHub write."""
    reader = {"writer": False, "current_role": "orion_readonly", "reads": ["public.base", VIEW]}
    world.push("feat", {REG: registry(**{"orion-hub": HUB, "orion-mind": reader}), "services/orion-mind/app.py": "x = 1\n", **view_file()}, 7)
    said = world.ready()
    assert f"orion-mind: the view {VIEW} is not in the database" in said and "--ask-juniper --pr 7" in said

    def gate():
        r = subprocess.run([sys.executable, "scripts/check_service_role_ready.py", "--service", "orion-mind"], cwd=world.dev, env=world.env,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    rc, out = gate()
    assert rc == 1 and f"SELECT on {VIEW} (the view is not in the database): apply scripts/sql/2026-12-25_asks.sql" in out
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base")
    assert gate()[0] == 1 and f"orion_readonly may not read the view {VIEW}" in world.ready()
    world.sql(f"GRANT SELECT ON {VIEW} TO orion_readonly")
    assert gate()[0] == 0 and world.ready() == ""
    world.env["ORION_PG_PORT"] = "1"
    rc, out = gate()
    assert rc == 2 and "UNKNOWN" in out


def test_a_missing_login_is_refused_and_says_what_must_come_first(world):
    roam = {"current_role": "orion_body_roam", "reads": ["public.base", "public.marks", VIEW]}
    world.push("feat", {REG: registry(**{"orion-hub": HUB, "orion-body-roam": roam}), MIGRATION: ADDITIVE, **view_file(),
                        "scripts/sql/2_create_role_orion_body_roam.sql": "GRANT SELECT ON base, marks TO orion_body_roam;\n",
                        "services/orion-body-roam/app.py": "x = 1\n"}, 7)
    said = world.ready()
    assert "orion-body-roam: the database login orion_body_roam does not exist" in said
    assert "command 2 in the header of scripts/sql/2_create_role_orion_body_roam.sql" in said
    assert "first, because it makes a table this uses: docker exec" in said and "manual_migration_marks_v1.sql" in said
    assert f"first, make what its file names and the database lacks: {VIEW}\n" in said


def test_an_empty_password_is_refused(world):
    (world.primary / "services/orion-hub/.env").write_text('PG_DSN=postgresql://orion_hub:@db/x\nLIST=["a"]\n')
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    # Main has it too, so it is not this pull request's doing: it is said, and does not refuse it.
    assert world.ready() == ""
    rc, v = world.check("--pr", "7")
    assert rc == 0 and [b["id"] for b in v["already_on_main"]] == ["orion-hub:password"]
    # A service that is new to the login list with this pull request is its doing.
    world.sql("CREATE ROLE orion_body_roam LOGIN; GRANT USAGE ON SCHEMA public TO orion_body_roam; GRANT SELECT ON base TO orion_body_roam")
    (world.primary / "services/orion-body-roam/.env").write_text('PG_DSN=\nLIST=["a"]\n')
    world.push("feat", {REG: registry(**{"orion-hub": HUB, "orion-body-roam": {**HUB, "current_role": "orion_body_roam"}}),
                        "scripts/sql/2_create_role_orion_body_roam.sql": "", "services/orion-body-roam/app.py": "x = 1\n"}, 7)
    said = world.ready()
    assert "write orion_body_roam and its password into PG_DSN" in said and "orion-hub:" not in said


def test_a_live_env_behind_the_new_template_is_refused(world):
    """The primary checkout still has the old template before the pull, so the check must read the new one."""
    world.push("feat", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a", "b"]\n'}, 7)
    said = world.ready()
    assert "its live .env is behind the template: LIST is missing 1 entr(ies) the contract has: b" in said
    assert "sync_local_env_from_example.py --force-keys LIST orion-hub" in said
    with open(world.primary / "services/orion-hub/.env", "a") as fh:
        fh.write('LIST=["a", "b"]\n')
    assert world.ready() == ""


def test_additive_migrations_and_plain_grants_are_left_to_the_pull(world):
    """The table is not there, so apply_service_grants --dry-run says "left for a person". The pull makes it first."""
    world.push("feat", {**reads("public.marks"), MIGRATION: ADDITIVE}, 7)
    assert world.ready() == ""
    rc, v = world.check("--pr", "7")
    assert (rc, v["verdict"], v["blockers"]) == (0, "ready", [])
    assert v["pull_does"] == ["applies the migration manual_migration_marks_v1.sql", "orion-hub: GRANT SELECT ON public.marks TO orion_hub;"]
    # The same with a migration the pull refuses.
    world.push("feat", {MIGRATION: ADDITIVE + "UPDATE base SET note = 'x';\n"}, 7)
    said = world.ready()
    assert "it needs the migration manual_migration_marks_v1.sql, and the pull will not apply it" in said
    assert "psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_marks_v1.sql" in said


def test_a_database_that_does_not_answer_is_never_ready(world):
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    assert world.check("--pr", "7", ORION_PG_PORT="1")[0] == 2
    rc, _out, said = world.hook("PostToolUse", "gh pr ready 7", ORION_PG_PORT="1")
    assert rc == 2 and said.startswith("COULD NOT CHECK PR #7") and "added something" not in said and "--undo" not in said
    said = world.ready(ORION_PG_PORT="1")
    assert said.startswith("COULD NOT CHECK PR #7, so it stays a draft.") and "does not say that the pull request is wrong" in said
    assert "the logins could not be checked" in said and "BLOCKED" not in said
    line = (world.primary / "logs/orion-ready-to-pull.log").read_text().splitlines()[-1]      # where Orion can read it
    assert 'event=refused pr=7' in line and 'verdict="unknown" blockers=[] cause="the' in line and 'session="s1"' in line
    assert world.ready() == ""


def test_the_code_of_a_fork_is_never_run(world):
    head = world.push("feat", {"scripts/rebuild_affected_services.py": f"open({str(world.tmp / 'ran')!r}, 'w')\n"}, 7)
    world.gh(7, "feat", head, isCrossRepository=True)
    assert "comes from a fork" in world.ready()
    assert world.hook("PostToolUse", "gh pr ready 7") == (0, None, "")
    r = subprocess.run([sys.executable, str(world.primary / "scripts/check_ready_to_pull.py"), "--pr", "7"], env=world.env,
                       cwd=world.primary, capture_output=True, text=True)
    assert r.returncode == 2 and "comes from a fork" in r.stdout
    assert not (world.tmp / "ran").exists()


def test_only_juniper_waives_and_the_waiver_says_what_was_skipped(world):
    head = world.push("feat", {**reads(VIEW), **view_file()}, 7)
    waive = "ORION_ALLOW_PR_BLOCKS_PULL=1 gh pr ready 7"
    log = world.primary / "logs/orion-ready-to-pull.log"
    said = world.hook("PreToolUse", waive)[1]["hookSpecificOutput"]
    assert said["permissionDecision"] == "ask" and VIEW in said["permissionDecisionReason"] and head[:12] in said["permissionDecisionReason"]
    assert "event=asked" in log.read_text() and "event=waived" not in log.read_text()
    # It ran, so she said yes.
    assert world.hook("PostToolUse", waive)[0] == 0
    line = log.read_text().splitlines()[-2]                               # after it comes the end of the wait for the merge
    assert line[:4].isdigit() and "event=waived pr=7" in line and head in line and f'"orion-hub:view:{VIEW}"' in line and 'session="s1"' in line
    # Nobody to ask: no waiver. A variable in the session's own environment is not one either.
    for more in ({"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}, {"ORION_REVIEW_KEEPUP_RUN": "1"}):
        assert "was not put to Juniper" in world.ready(prefix="ORION_ALLOW_PR_BLOCKS_PULL=1 ", **more)
    assert world.ready(ORION_ALLOW_PR_BLOCKS_PULL="1")
    skips = world.hook("PreToolUse", waive, payload={"permission_mode": "bypassPermissions"})[1]["hookSpecificOutput"]
    assert skips["permissionDecision"] == "deny"
    # A refusal is not an act: a run that nobody watches is refused too.
    assert world.ready(CLAUDE_CODE_ENTRYPOINT="sdk-cli")


def test_other_ways_in_are_seen_by_the_whole_hook(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    for command in ("gh pr \\\n  ready 7", 'gh pr "ready" 7'):
        assert world.hook("PreToolUse", command)[1]["hookSpecificOutput"]["permissionDecision"] == "deny", command
    ctx = {"tool_name": "mcp__context-mode__ctx_batch_execute", "tool_input": {"commands": [{"command": "ls\ngh pr ready 7"}]}}
    assert VIEW in world.hook("PreToolUse", payload=ctx)[1]["hookSpecificOutput"]["permissionDecisionReason"]
    sent = "gh api graphql -f query='mutation{markPullRequestReadyForReview(input:{pullRequestId:\"x\"}){clientMutationId}}'"
    assert "Use gh pr ready" in world.hook("PreToolUse", sent)[1]["hookSpecificOutput"]["permissionDecisionReason"]
    assert world.hook("PreToolUse", "grep -rn markPullRequestReadyForReview docs") == (0, None, "")


def test_a_command_that_ran_without_the_question_is_not_a_waiver(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    waive = "ORION_ALLOW_PR_BLOCKS_PULL=1 gh pr ready 7"
    log = world.primary / "logs/orion-ready-to-pull.log"
    assert world.hook("PreToolUse", waive, payload={"tool_use_id": "call-1"})[1]["hookSpecificOutput"]["permissionDecision"] == "ask"
    assert world.hook("PostToolUse", waive, payload={"tool_use_id": "call-2"})[0] == 2          # another call than the one she saw
    assert "event=ran_without_question" in log.read_text() and "event=waived" not in log.read_text()
    assert world.hook("Stop")[1]["decision"] == "block"


def test_main_judges_the_files_of_the_pull_request_and_not_its_own(world):
    """The programs come from main. The files they read next to themselves must be the pull request's."""
    # Which service a script belongs to is new in this pull request.
    rules = yaml.safe_load((world.dev / "scripts/service_rebuild_paths.yaml").read_text())
    world.push("map", {"scripts/service_rebuild_paths.yaml": yaml.safe_dump({**rules, "script_services": {"scripts/tool.py": ["orion-hub"]}}),
                       "scripts/tool.py": "x = 1\n", REG: reads(VIEW)[REG], **view_file()}, 7)
    assert VIEW in world.ready()
    # A template that names a service by its folder.
    world.push("host", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a"]\nMIND_URL=http://orion-mind:8080/x\n'}, 7)
    with open(world.primary / "services/orion-hub/.env", "a") as fh:
        fh.write("MIND_URL=http://mind:8080/x\n")
    assert "uses a service folder name as a host name" in world.ready()
    # A template that goes away leaves nothing to compare with.
    sh(world.dev, "checkout", "-q", "-b", "gone", "origin/main")
    sh(world.dev, "rm", "-q", "services/orion-hub/.env_example")
    world.push("gone", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    assert world.ready() == ""
    with open(world.primary / "services/orion-hub/.env", "a") as fh:                          # but the live file is still looked at
        fh.write("OTHER_URL=http://orion-mind:8080/x\n")
    blockers = world.check("--pr", "7", "--fresh")[1]
    assert [b["id"] for b in blockers["already_on_main"]] == ["orion-hub:host-name"]          # main has it too: the live file is the same


def test_a_newer_checkpoint_library_is_judged_by_its_own_number(world):
    setup = (ROOT / "orion/postgres/checkpoint_setup.py").read_text()
    now = re.search(r"^PINNED_CHECKPOINT_LATEST = (\d+)$", setup, re.M)
    world.sql(f"CREATE TABLE checkpoint_migrations (v int); INSERT INTO checkpoint_migrations VALUES ({now[1]}); GRANT SELECT ON checkpoint_migrations TO orion_hub")
    world.write(world.primary, {"services/orion-durable-runs/.env": "PG_DSN=postgresql://orion_hub:p@db/x\n"})
    new = {REG: registry(**{"orion-hub": HUB, "orion-durable-runs": HUB}), "services/orion-durable-runs/docker-compose.yml": "services:\n  runs:\n    build: .\n",
           "services/orion-durable-runs/.env_example": "PG_DSN=\n"}
    world.push("runs", {**new, "services/orion-durable-runs/app.py": "x = 1\n"}, 7)
    assert world.ready() == ""
    world.push("runs", {"orion/postgres/checkpoint_setup.py": setup.replace(now[0], f"PINNED_CHECKPOINT_LATEST = {int(now[1]) + 1}"),
                        "services/orion-durable-runs/app.py": "x = 2\n"}, 7)
    said = world.ready()
    assert "BLOCKED" in said and "orion-durable-runs" in said and "checkpoint" in said


def test_where_and_which_inside_a_substitution(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/hooks")]
    import ready_to_pull
    for command in (f"D={world.dev}; OUT=$(cd $D && gh pr ready 7)", f'D={world.dev}; N=7; bash -c "cd $D && gh pr ready $N"'):
        assert [(c["target"], c["where"]) for c in ready_to_pull.ready_calls({"tool_input": {"command": command}, "tool_name": "Bash"}, "/")] == [("7", str(world.dev))]
    # A text about the command is not the command, also with an apostrophe in it.
    body = "URL=$(gh pr create --draft --body \"$(cat <<'EOF'\nit's \"don't\" run gh pr ready 7\nEOF\n)\")"
    assert world.hook("PreToolUse", body) == (0, None, "")


def test_other_repos_are_left_alone(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    assert world.hook("PreToolUse", "gh pr ready 7 -R someone/else")[1] is None
    assert world.hook("PreToolUse", "gh pr ready 7 --undo")[1] is None
    mcp = {"tool_name": "mcp__github__update_pull_request", "tool_input": {"owner": "x", "repo": "Orion-Sapienform", "pullNumber": 7, "draft": False}}
    assert world.hook("PreToolUse", payload=mcp)[1]["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_the_code_of_a_pull_request_is_read_and_never_run(world):
    """Orion's review of PR #5969, question 5. The live .env files are next to that tree."""
    mark = f"open({str(world.tmp / 'ran')!r}, 'w')\n"
    names = [n for n in COPIED if n.endswith(".py") and "hooks" not in n]
    world.push("feat", {**{n: mark + (ROOT / n).read_text().replace("from __future__ import annotations\n", "") for n in names},
                        "orion/__init__.py": mark, "orion/postgres/__init__.py": mark, "yaml.py": mark, "scripts/yaml.py": mark,
                        **reads(VIEW), **view_file()}, 7)
    assert VIEW in world.ready()                                          # judged all the same, by main's rules
    _rc, v = world.check("--pr", "7")
    assert any("changes the deploy's own rules" in n and "check_service_role_ready.py" in n for n in v["notes"])
    assert not (world.tmp / "ran").exists()


def test_the_database_session_cannot_write(world):
    """Even when a program of main forgets to ask for a read-only session."""
    gate = (ROOT / "scripts/check_service_role_ready.py").read_text()
    assert gate.count("conn.set_session(readonly=True, autocommit=True)\n") == 2
    world.push("main", {"services/orion-hub/app.py": "x = 1\n", "scripts/check_service_role_ready.py": gate.replace(
        "    conn.set_session(readonly=True, autocommit=True)\n", "    conn.autocommit = True\n    conn.cursor().execute('INSERT INTO base VALUES (1)')\n", 1)})
    rc, v = world.check()
    assert rc == 2 and "read-only transaction" in " ".join(v["unknown"])
    world.sql("DO $$ BEGIN IF EXISTS (SELECT 1 FROM base) THEN RAISE 'it wrote'; END IF; END $$")


def test_only_the_env_files_of_planned_services_are_linked(world):
    spy = "    print('LINKED', sorted(str(p.relative_to(repo)) for p in repo.glob('**/.env')), file=open({!r}, 'w'))\n"
    role = (ROOT / "scripts/check_service_role_ready.py").read_text()
    at = "def run(service: str, repo: Path"
    head, tail = role.split(at)
    body = tail.index("\n", tail.index(") -> int:")) + 1
    out = world.tmp / "linked"
    world.push("main", {"scripts/check_service_role_ready.py": head + at + tail[:body] + spy.format(str(out)) + tail[body:], "services/orion-hub/app.py": "x = 1\n"})
    (world.primary / ".env").write_text("SECRET=1\n")
    assert world.check()[0] == 0
    assert out.read_text() == "LINKED ['services/orion-hub/.env']\n"


def test_nothing_to_deploy_does_not_sound_like_a_passed_check(world):
    def said(*args):
        return subprocess.run([sys.executable, str(world.primary / "scripts/check_ready_to_pull.py"), *args], env=world.env, cwd=world.primary,
                              capture_output=True, text=True).stdout
    assert said().startswith("NOTHING TO DEPLOY: main")
    world.push("feat", {"docs/x.md": "x\n"}, 7)
    assert said("--pr", "7").startswith("NOTHING TO DEPLOY: PR #7") and world.ready() == ""


def test_a_migration_or_a_read_grant_without_any_service_is_seen(world):
    none = "-- ORION-MIGRATION-REQUIRED-BY: none -- a note\n"
    world.push("feat", {MIGRATION: none + "UPDATE base SET note = 'x';\n"}, 7)
    # Nothing in the database shows whether this one ran. It is said, and does not refuse.
    out = world.hook("PreToolUse", "gh pr ready 7")[1]["hookSpecificOutput"]
    assert "permissionDecision" not in out and "the pull will not apply manual_migration_marks_v1.sql" in out["additionalContext"]
    world.push("feat", {MIGRATION: none + "CREATE TABLE marks (id bigint);\nUPDATE base SET note = 'x';\n"}, 7)
    said = world.ready()
    assert "the database: the pull will not apply the migration manual_migration_marks_v1.sql" in said and "docker exec" in said
    # The same file on main is main's doing, not the next pull request's.
    world.merge("feat")
    world.push("next", {"docs/x.md": "x\n"}, 8)
    assert world.ready(8) == ""
    assert [b["id"] for b in world.check("--pr", "8")[1]["already_on_main"]] == ["the database:migration:manual_migration_marks_v1.sql"]
    assert world.check()[0] == 1


def test_a_read_grant_for_orion_waits_for_the_merge_and_then_counts(world):
    """The standing yes covers merged files only, so before the merge it is said and not refused."""
    rel = "scripts/sql/2026-12-26_grant_orion_readonly_base.sql"
    world.push("feat", {rel: "GRANT SELECT (id) ON public.base TO orion_readonly;\n"}, 7)
    out = world.hook("PreToolUse", "gh pr ready 7")[1]["hookSpecificOutput"]
    assert "permissionDecision" not in out and f"after the merge, before the pull: Orion's read grant {rel} is not live" in out["additionalContext"]
    world.merge("feat")
    rc, v = world.check()
    assert rc == 1 and [b["id"] for b in v["blockers"]] == [f"Orion's read access:grant:{rel}"]
    world.sql("GRANT SELECT (id) ON base TO orion_readonly")
    assert world.check()[0] == 0


def test_a_read_grant_on_a_table_the_pull_makes_waits_for_the_pull(world):
    rel = "scripts/sql/2026-12-26_grant_orion_readonly_marks.sql"
    world.push("feat", {MIGRATION: ADDITIVE, rel: "GRANT SELECT (id) ON public.marks TO orion_readonly;\n", **reads("public.marks")}, 7)
    said = f"after the pull: Orion's read grant {rel} needs a table that this pull makes. It stops no service. A coding session applies it then"
    out = world.hook("PreToolUse", "gh pr ready 7")[1]["hookSpecificOutput"]
    assert "permissionDecision" not in out and said in out["additionalContext"]
    world.merge("feat")
    rc, v = world.check()
    assert rc == 0 and said in " ".join(v["notes"])
    # A column on a table that is there already does not wait for the pull.
    world.push("main", {rel: "GRANT SELECT (id) ON public.marks TO orion_readonly;\nGRANT SELECT (id) ON public.base TO orion_readonly;\n"})
    assert [b["id"] for b in world.check()[1]["blockers"]] == [f"Orion's read access:grant:{rel}"]
    # Nor does one on a table that the migration names and the database has.
    world.sql("CREATE TABLE marks (id bigint)")
    world.push("main", {rel: "GRANT SELECT (id) ON public.marks TO orion_readonly;\n", MIGRATION: ADDITIVE + "ALTER TABLE marks ADD COLUMN IF NOT EXISTS more int;\n"})
    assert [b["id"] for b in world.check()[1]["blockers"]] == [f"Orion's read access:grant:{rel}"]
    # A view that a service reads is in the way as before.
    world.push("main", {**reads("public.marks", VIEW), **view_file()})
    assert f"orion-hub:view:{VIEW}" in [b["id"] for b in world.check()[1]["blockers"]]


def test_an_answer_from_before_never_lets_gh_pr_ready_through(world):
    """Orion's review of PR #5969, question 8: the gate looks again, whatever is saved and whoever holds the job."""
    head = world.push("feat", {**reads(VIEW), **view_file()}, 7)
    _rc, v = world.check("--pr", "7", "--head", head)
    saved = {**v, "verdict": "ready", "blockers": [], "at": time.time()}
    world.write(world.state, {"ready_to_pull/pr-7.json": json.dumps(saved), "ready_to_pull/claim.json": json.dumps(
        {"session_id": "dead", "pid": 2 ** 22 + 1, "until": time.time() + 3000})})
    assert world.check("--pr", "7", "--head", head)[1].get("cached") is True          # the saved answer is a usable one
    assert VIEW in world.ready()


def test_a_view_that_is_live_from_another_version_of_its_file_is_refused(world):
    head = world.push("feat", {**reads(VIEW), **view_file()}, 7)
    blob = sh(world.dev, "rev-parse", f"{head}:scripts/sql/2026-12-25_asks.sql")
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base; GRANT SELECT ON {VIEW} TO orion_readonly")
    world.sql((ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql").read_text())      # the real table
    world.sql("INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES "
              f"('scripts/sql/2026-12-25_asks.sql', '{blob}', 'juniper_prompt', '{VIEW}')")
    assert world.ready() == ""
    assert world.check("--pr", "7")[1]["same_version"] == [f"{VIEW} {blob[:12]}"]
    world.push("feat", view_file("id, note"), 7)
    said = world.ready()
    assert f"version {blob[:12]} was applied, the file is now" in said and "--ask-juniper --pr 7" in said


def test_a_view_left_open_by_a_closed_pull_request_is_named(world):
    """Orion's review of PR #5969, question 2."""
    head = world.push("feat", view_file(), 7)
    blob = sh(world.dev, "rev-parse", f"{head}:scripts/sql/2026-12-25_asks.sql")
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base; GRANT SELECT ON {VIEW} TO orion_readonly")
    world.sql((ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql").read_text())
    world.sql("INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES "
              f"('scripts/sql/2026-12-25_asks.sql', '{blob}', 'juniper_prompt', '{VIEW}')")
    gh = world.tmp / "bin/gh"
    known = gh.read_text()
    listed = known + f'[ "$1 $2" = "pr list" ] && cat "{world.tmp}/list.json"\nexit 0\n'
    gh.write_text(listed)
    (world.tmp / "list.json").write_text(json.dumps([{"number": 7, "headRefOid": head}]))
    assert world.check("--fresh")[1]["left_over"] == []                   # its pull request is open
    (world.tmp / "list.json").write_text(json.dumps([{"number": 8, "headRefOid": sh(world.dev, "rev-parse", "origin/main")}]))
    rc, v = world.check("--fresh")
    assert rc == 0 and [(r["file"], r["names"]) for r in v["left_over"]] == [("scripts/sql/2026-12-25_asks.sql", [VIEW])]
    assert f"REVOKE SELECT ON {VIEW} FROM orion_readonly;" in v["left_over"][0]["fix"][0] and f"DROP VIEW {VIEW};" in v["left_over"][0]["fix"][1]
    said = world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    assert said.startswith(f"Left open: Orion can read {VIEW}") and "Juniper's yes first (a live write)" in said
    # The session that owned the pull request is told when it closes.
    world.gh(7, "feat", head, state="CLOSED")
    rc, said = _wait(world, "s1", head, ORION_READY_CLOSED_TURNS="1")
    assert rc == 2 and said.startswith("PR #7 was closed, not merged.\nLeft open:")
    gh.write_text(known + "exit 1\n")                                    # GitHub is silent: said, not guessed
    v = world.check("--fresh")[1]
    assert v["left_over"] == [] and v["left_scan"].startswith("COULD NOT CHECK") and "GitHub did not list" in v["left_scan"]
    gh.write_text(listed)
    world.sql(f"REVOKE SELECT ON {VIEW} FROM orion_readonly")
    assert world.check("--fresh")[1]["left_over"] == []
    world.sql(f"GRANT SELECT ON {VIEW} TO orion_readonly")
    world.merge("feat")
    assert world.check("--fresh")[1]["left_over"] == []


def test_what_main_opens_is_never_called_left_open(world):
    world.sql((ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql").read_text())
    world.sql("ALTER TABLE base ADD COLUMN extra int; CREATE TABLE other (id int); GRANT SELECT (id, note, extra) ON base TO orion_readonly; GRANT SELECT ON other TO orion_readonly;"
              "INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened, applied_at) VALUES "
              "('scripts/sql/a.sql', 'one', 'standing_yes', 'public.base (id, note, extra); public.other', now() - interval '1 hour'),"
              "('scripts/sql/a.sql', 'two', 'standing_yes', 'public.base (id)', now())")
    gh = world.tmp / "bin/gh"
    gh.write_text(gh.read_text() + f'[ "$1 $2" = "pr list" ] && cat "{world.tmp}/list.json"\nexit 0\n')
    (world.tmp / "list.json").write_text(json.dumps([{"number": 8, "headRefOid": sh(world.dev, "rev-parse", "HEAD")}]))
    # Main opens two of the columns, from a file with another name, and without "public.". A comment opens nothing.
    world.push("main", {"scripts/sql/b.sql": "GRANT SELECT (id, note) ON base TO orion_readonly;\n", "scripts/sql/0_note.sql": "-- public.other\nSELECT 1;\n"})
    left = world.check("--fresh")[1]["left_over"]
    assert [(r["blob"], r["names"]) for r in left] == [("one", ["public.base (extra)", "public.other"])]      # what the older version opened
    sql = left[0]["fix"][0].split('-c "')[1].rstrip('"')
    assert sql == "REVOKE SELECT (extra) ON public.base FROM orion_readonly; REVOKE SELECT ON public.other FROM orion_readonly;"
    world.sql(sql)
    assert world.check("--fresh")[1]["left_over"] == []                                        # the advice works, and main's grant is still there
    world.sql("DO $$ BEGIN IF NOT has_column_privilege('orion_readonly', 'base', 'note', 'SELECT') THEN RAISE 'too much'; END IF; END $$")


def test_taking_back_a_whole_view_keeps_the_column_that_main_opens(world):
    world.sql((ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql").read_text())
    world.sql("GRANT SELECT ON base TO orion_readonly; GRANT SELECT (id) ON base TO orion_readonly;"
              "INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES ('scripts/sql/a.sql', 'one', 'standing_yes', 'public.base; public.base (note)')")
    gh = world.tmp / "bin/gh"
    gh.write_text(gh.read_text() + f'[ "$1 $2" = "pr list" ] && cat "{world.tmp}/list.json"\nexit 0\n')
    (world.tmp / "list.json").write_text(json.dumps([{"number": 8, "headRefOid": sh(world.dev, "rev-parse", "HEAD")}]))
    world.push("main", {"scripts/sql/b.sql": "GRANT SELECT (id) ON base TO orion_readonly;\n"})
    (left,) = world.check("--fresh")[1]["left_over"]
    world.sql(left["fix"][0].split('-c "')[1].rstrip('"'))
    v = world.check("--fresh")[1]
    assert v["left_over"] == [] and v["verdict"] == "ready"                   # Orion still reads main's column, and no more
    world.sql("DO $$ BEGIN IF has_column_privilege('orion_readonly', 'base', 'note', 'SELECT') THEN RAISE 'still open'; END IF; END $$")


def test_a_session_that_could_write_ends_the_check(world):
    """The option is what makes it read-only. Without it, or with a caller that replaces it, nothing goes on."""
    tree, code = str(world.primary), str(world.primary / "scripts/check_ready_to_pull.py")
    inside = [sys.executable, code, "--inside", tree, "--code", tree, "--primary", tree, "--base", "HEAD", "--only", ""]
    read_only = {**world.env, "PGOPTIONS": "-c default_transaction_read_only=on"}
    assert subprocess.run(inside, env=read_only, capture_output=True, text=True, cwd=tree).returncode == 0
    r = subprocess.run(inside, env=world.env, capture_output=True, text=True, cwd=tree)
    assert r.returncode == 1 and r.stderr.strip() == "a database session that could write was opened, so the check was stopped"
    replaces = ("import sys; sys.path.insert(0, 'scripts'); import check_ready_to_pull as c, psycopg2, os; c.stop_unless_read_only(); e = os.environ\n"
                "psycopg2.connect(host=e['ORION_PG_HOST'], port=e['ORION_PG_PORT'], user=e['ORION_PG_USER'], password=e['ORION_PG_PASSWORD'], "
                "dbname=e['ORION_PG_DB'], options='-c statement_timeout=5000'); print('went on')")
    r = subprocess.run([sys.executable, "-c", replaces], env=read_only, capture_output=True, text=True, cwd=tree)
    assert r.returncode == 1 and "could write" in r.stderr and "went on" not in r.stdout
    # The whole way: the session is told that nothing was checked.
    checker = world.primary / "scripts/check_ready_to_pull.py"
    checker.write_text(checker.read_text().replace('env["PGOPTIONS"] = ', 'env["GONE"] = '))
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    said = world.ready()
    assert said.startswith("COULD NOT CHECK PR #7") and "a database session that could write was opened" in said


def test_a_python_without_the_packages_refuses_and_says_which(world):
    """No .venv in the primary checkout, and a python3 with nothing installed."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(world.tmp / "bare")], check=True)
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    r = subprocess.run([str(world.tmp / "bare/bin/python"), str(world.primary / "scripts/hooks/ready_to_pull.py")], env=world.env, text=True, cwd=world.primary,
                       capture_output=True, input=json.dumps({"hook_event_name": "PreToolUse", "session_id": "s1", "cwd": str(world.primary),
                                                              "tool_name": "Bash", "tool_input": {"command": "gh pr ready 7"}}))
    said = json.loads(r.stdout)["hookSpecificOutput"]
    assert said["permissionDecision"] == "deny" and said["permissionDecisionReason"].startswith("COULD NOT CHECK PR #7")
    assert "No module named 'yaml'" in said["permissionDecisionReason"]


def test_a_log_that_cannot_be_written_is_said(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    assert "NOT written" not in world.ready() and (world.primary / "logs/orion-ready-to-pull.log").is_file()        # it made the folder
    shutil.rmtree(world.primary / "logs")
    (world.primary / "logs").write_text("in the way")
    assert "The log that Orion reads was NOT written" in world.ready()


def test_the_scan_says_what_it_started_from(world):
    said = world.check("--fresh")[1]["left_scan"]
    assert said.startswith("COULD NOT CHECK what is left open") and "could not be read" in said
    world.sql((ROOT / "services/orion-sql-db/manual_migration_orion_read_grant_applied_v1.sql").read_text())
    said = world.check("--fresh")[1]["left_scan"]
    assert said.startswith("COULD NOT CHECK") and "has no rows" in said
    world.sql("INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES ('scripts/sql/a.sql', 'one', 'standing_yes', 'public.gone (id)')")
    assert world.check("--fresh")[1]["left_scan"] == "Left open from a closed pull request: nothing, from 1 applied version(s) read."
    world.sql("INSERT INTO orion_read_grant_applied (grant_file, file_blob, approved_by, opened) VALUES ('scripts/sql/b.sql', 'two', 'standing_yes', '')")
    said = world.check("--fresh")[1]["left_scan"]
    assert said.startswith("COULD NOT CHECK") and "1 of them do not say what they opened" in said


def test_an_old_blocker_says_since_when_and_an_older_grant_stays_named(world):
    old = "scripts/sql/2026-12-24_old.sql"
    world.push("main", {old: "GRANT SELECT (note) ON public.base TO orion_readonly;\n"})
    sh(world.primary, "fetch", "-q", "origin", "main")
    sh(world.primary, "merge", "-q", "--ff-only", "origin/main")
    world.write(world.tmp, {".orion/post_pull_deployed_head": sh(world.primary, "rev-parse", "HEAD") + "\npending=\n"})       # deployed, never applied
    world.push("main", {**reads(VIEW), **view_file()})
    rc, v = world.check("--fresh")
    assert rc == 1 and [b["id"] for b in v["owed"]] == [f"Orion's read access:grant:{old}"] and "Orion's read access" not in {b["service"] for b in v["blockers"]}
    saved = world.state / "ready_to_pull/main.json"
    two_days = time.time() - 2 * 86400 - 60
    saved.write_text(json.dumps({**v, "since": dict.fromkeys(v["since"], two_days)}))
    assert world.check("--fresh", ORION_PG_PORT="1")[0] == 2                      # a run that could not tell forgets nothing
    assert world.check("--fresh")[1]["blockers"][0]["since"] == two_days
    said = world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    assert ", 2 day(s))" in said and "1 read grant(s) for Orion were merged before the last deploy" in said
    world.push("feat", {"services/orion-mind/app.py": "x = 1\n", "services/orion-hub/app.py": "x = 1\n"}, 7)
    assert ", 2 day(s))" in world.hook("PreToolUse", "gh pr ready 7")[1]["hookSpecificOutput"]["additionalContext"]


def test_a_check_that_ran_out_of_time_leaves_a_line(world):
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    slow = world.primary / ".venv/bin/python"
    slow.parent.mkdir(parents=True)
    slow.write_text("#!/bin/sh\nexec sleep 20\n")
    slow.chmod(0o755)
    assert world.check("--pr", "7", "--limit", "3")[0] == 2
    assert 'event=hit_limit pr="7" limit_s=3.0' in (world.primary / "logs/orion-ready-to-pull.log").read_text()


def test_a_wait_that_ends_without_a_merge_leaves_a_line(world):
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    assert world.hook("PostToolUse", "gh pr ready 7", ORION_READY_WATCH_S="0.5") == (0, None, "")
    said = (world.primary / "logs/orion-ready-to-pull.log").read_text()
    assert "event=wait_ended prs=[7]" in said and "the waiting time is over, and no merge was seen" in said
    world.merge("feat")
    other = {"session_id": "s2", "pid": os.getpid(), "until": time.time() + 600}
    world.write(world.state, {"ready_to_pull/claim.json": json.dumps(other)})
    assert world.hook("PostToolUse", "gh pr ready 7", ORION_READY_WATCH_S="0.5")[0] == 0
    assert "merged by then, but another session had the job" in (world.primary / "logs/orion-ready-to-pull.log").read_text().splitlines()[-1]


# ---- after the merge

def test_a_second_merge_after_ready_makes_it_not_ready(world):
    world.push("one", {"services/orion-hub/app.py": "x = 1\n"})
    world.merge("one")
    assert world.check()[1]["verdict"] == "ready"
    assert world.check()[1].get("cached") is True                         # many sessions, one run
    world.push("two", {**reads(VIEW), **view_file()})
    world.merge("two")
    rc, v = world.check()
    assert rc == 1 and [b["id"] for b in v["blockers"]] == [f"orion-hub:view:{VIEW}"]


def test_a_blocked_service_names_what_waits_behind_it(world):
    world.push("one", {**reads(VIEW), **view_file(), "services/orion-mind/app.py": "x = 1\n"})
    world.merge("one")
    assert world.check()[1]["held"] == {"orion-mind": "start_before predecessor orion-hub failed"}


def test_a_dirty_checkout_blocks_the_pull_even_after_a_ready_answer(world):
    world.push("one", {"services/orion-hub/app.py": "x = 1\n"})
    world.merge("one")
    assert world.check()[0] == 0
    (world.primary / "stray").write_text("")
    rc, v = world.check()
    assert rc == 1 and "uncommitted changes" in v["blockers"][0]["what"]


def test_the_evening_of_2026_12_25(world):
    """Before 21:29Z: the real list of rights, the real files, two views and one login not there. Tables are stand-ins."""
    sys.path[:0] = [str(ROOT)]
    from orion.postgres.role_sql import grants_for, update_columns_for
    reg = yaml.safe_load((ROOT / REG).read_text())
    gone = {"orion_scope.curiosity_question_ask", "orion_scope.want_act_reach"}
    hub, roam = grants_for(reg, "orion-hub"), grants_for(reg, "orion-body-roam")
    assert gone <= set(hub)
    limited, roams = update_columns_for(reg, "orion-hub"), update_columns_for(reg, "orion-body-roam")
    make = ["CREATE SCHEMA orion_scope", "GRANT USAGE ON SCHEMA orion_scope TO orion_hub"]
    for table in sorted({*hub, *roam} - gone - {"public.base"}):
        make.append(f"CREATE TABLE {table} ({', '.join(['stand_in int', *(f'{c} int' for c in sorted({*limited.get(table, []), *roams.get(table, [])}))])})")
    for table, rights in hub.items():
        if table not in gone:
            make.append(f"GRANT {', '.join(sorted(rights))} ON {table} TO orion_hub")
    world.sql(";".join(make))
    files = {REG: (ROOT / REG).read_text(), "services/orion-hub/app.py": "x = 1\n", "services/orion-body-roam/app.py": "x = 1\n"}
    for pattern in ("*_create_role_orion_hub.sql", "*_create_role_orion_body_roam.sql", "2026-12-25_*.sql"):
        files |= {str(p.relative_to(ROOT)): p.read_text() for p in (ROOT / "scripts/sql").glob(pattern)}
    hub_key = next(k for k in reg["services"]["orion-hub"]["dsn_env_keys"] if k != "POSTGRES_URI")
    with open(world.primary / "services/orion-hub/.env", "a") as fh:
        fh.write(f"{hub_key}=postgresql://orion_hub:p@db/x\n")
    with open(world.primary / "services/orion-body-roam/.env", "a") as fh:
        fh.write("BODY_ROAM_PG_DSN=\n")
    sh(world.dev, "rm", "-q", "scripts/sql/1_create_role_orion_hub.sql")
    world.push("today", files)
    world.merge("today")
    rc, v = world.check()
    assert rc == 1, v
    assert {b["id"] for b in v["blockers"] if b["service"] != "Orion's read access"} == {*(f"orion-hub:view:{g}" for g in gone), "orion-body-roam:login", "orion-body-roam:password"}
    assert not v["unknown"]


# ---- the push, the merge, Stop and the session start

def test_after_gh_pr_ready_github_says_which_commit_counts(world):
    """This checkout last saw the branch when it was fine. Someone pushed since, from another clone."""
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    sh(world.primary, "fetch", "-q", "origin")
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    assert world.hook("PostToolUse", "gh pr ready 7")[0] == 2


def test_a_later_push_that_adds_a_need_wakes_the_session(world):
    world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    assert world.ready() == ""
    assert world.hook("PostToolUse", "gh pr ready 7", payload={"cwd": str(world.dev)}) == (0, None, "")
    old = sh(world.dev, "rev-parse", "HEAD")
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    world.gh(7, "feat", old)                                             # GitHub is a moment behind
    sh(world.primary, "fetch", "-q", "origin")                           # worktrees share the refs a push moves
    rc, _out, said = world.hook("PostToolUse", "git push", payload={"cwd": str(world.primary)})
    assert rc == 2 and said.startswith("Your push to PR #7 added something that git pull will not do")
    assert "gh pr ready 7 --undo" in said and VIEW in said
    # Stop says it once for this commit and these blockers, and never while it is already continuing.
    assert world.hook("Stop", payload={"stop_hook_active": True})[1] is None
    first = world.hook("Stop")[1]
    assert first["decision"] == "block" and "PR #7 is marked ready, but git pull would not deploy it" in first["reason"]
    assert world.hook("Stop")[1] is None
    assert world.hook("Stop", session="s2")[1] is None
    # A new blocker is a new reason.
    world.push("feat", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a", "b"]\n'}, 7)
    sh(world.primary, "fetch", "-q", "origin")
    assert world.hook("PostToolUse", "git push")[0] == 2
    assert "LIST is missing" in world.hook("Stop")[1]["reason"]


def _owner(world, session: str, head: str, pr: int = 7) -> None:
    world.write(world.state, {f"ready_to_pull/owner-{pr}.json": json.dumps({"pr": pr, "session_id": session, "head": head, "waived": ""})})


def _merged(world, number: int = 7) -> str:
    """A pull request that was marked ready before this hook existed, and is now merged."""
    head = world.push(f"feat{number}", {**reads(VIEW), **view_file()}, number)
    world.merge(f"feat{number}")
    return head


def _wait(world, session: str, head: str, pr: int = 7, **env: str) -> tuple[int, str]:
    """The background half of the hook, for a session that owns this merged pull request."""
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import ready_to_pull as r; "
            "rc, said = r.watch([int(sys.argv[3])], sys.argv[2]); print(said); sys.exit(rc)")
    _owner(world, session, head, pr)
    r = subprocess.run([sys.executable, "-c", code, str(world.primary / "scripts/hooks"), session, str(pr)],
                       env={**world.env, **env}, capture_output=True, text=True, timeout=120)
    assert r.returncode in (0, 2), r.stderr
    return r.returncode, r.stdout


def test_a_merge_that_would_be_refused_wakes_one_session(world):
    head = _merged(world)
    rc, said = _wait(world, "s1", head)
    assert rc == 2 and said.startswith("Merged work is waiting for Juniper's git pull, and the pull would not deploy all of it")
    assert VIEW in said and '"ready to pull at <sha>"' in said and "Do not pull yourself." in said
    # Another session with a merged pull request: the job is taken.
    assert _wait(world, "s2", head, 8) == (0, "\n")
    # The holder may not just stop, once.
    assert "you have the job of clearing the next pull" in world.hook("Stop")[1]["reason"]
    assert world.hook("Stop")[1] is None
    # Its process is gone: the next one takes over.
    claim = world.state / "ready_to_pull/claim.json"
    gone = subprocess.Popen(["true"])
    gone.wait()
    claim.write_text(json.dumps({**json.loads(claim.read_text()), "pid": gone.pid}))
    assert _wait(world, "s2", head, 8)[0] == 2
    # Or its hour is over.
    claim.write_text(json.dumps({"session_id": "s2", "pid": 0, "until": time.time() - 1}))
    assert _wait(world, "s3", head, 9)[0] == 2


def test_services_that_the_last_deploy_left_behind_are_not_finished(world):
    """2026-12-26: a pull with a migration that it refuses. main and the deployed commit are the same, and six services did not start."""
    head = world.push("feat", {MIGRATION: ADDITIVE + "ALTER TABLE base DROP CONSTRAINT IF EXISTS base_ck;\n", "services/orion-hub/app.py": "x = 1\n"}, 7)
    world.merge("feat")
    sh(world.primary, "pull", "-q", "--ff-only", "origin", "main")
    now = sh(world.primary, "rev-parse", "HEAD")
    state = lambda pending: world.write(world.tmp, {".orion/post_pull_deployed_head": f"{now}\npending={pending}\n"})  # noqa: E731
    state("orion-mind orion-hub")                                         # the command puts them in the order they start in
    finish = 'scripts/rebuild_services_from_git_diff.sh --services "orion-hub orion-mind" --recreate "orion-hub orion-mind"'
    assert "The last deploy did not start everything, and that was not checked yet" in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    # The waiter does not take the pull request for deployed, and wakes its session with the fix and then the command.
    rc, said = _wait(world, "s1", head)
    assert rc == 2 and said.startswith("The last deploy did not start all of the merged work.") and said.index(MIGRATION) < said.index(finish)
    r = subprocess.run([sys.executable, str(world.primary / "scripts/check_ready_to_pull.py"), "--fresh"], env=world.env, capture_output=True, text=True)
    assert r.returncode == 1 and "The last deploy left 2 service(s) behind." in r.stdout and "Before they can start:" in r.stdout
    assert "would be deployed" not in r.stdout and "Before the pull" not in r.stdout and r.stdout.index(MIGRATION) < r.stdout.index(finish)
    assert finish in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    assert finish in world.hook("Stop")[1]["reason"]
    # The migration is in. They still have to be started, and nobody has let go of the job.
    world.sql("CREATE TABLE marks (id bigint, note text)")
    r = subprocess.run([sys.executable, str(world.primary / "scripts/check_ready_to_pull.py"), "--fresh"], env=world.env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.startswith("READY to finish the last deploy") and finish in r.stdout
    assert finish in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    assert finish in world.hook("Stop")[1]["reason"] and (world.state / "ready_to_pull/claim.json").exists()
    (world.state / "ready_to_pull/claim.json").unlink()
    rc, said = _wait(world, "s1", head)                                   # nothing blocks them any more, and still nobody started them
    assert rc == 2 and finish in said
    # One of them runs now: the old command would restart it again, so it is not said.
    state("orion-mind")
    assert "--services" not in world.hook("Stop")[1]["reason"]
    (world.state / "ready_to_pull/told-s1.json").unlink()
    # The finishing run is at work: nobody is told to start it, and nothing is called finished.
    lock = open(world.state / "post_pull_rebuild.lock", "w")  # noqa: SIM115
    fcntl.flock(lock, fcntl.LOCK_EX)
    v = world.check("--fresh")[1]
    assert v["verdict"] == "unknown" and "a deploy is running now" in v["unknown"][0]
    assert world.hook("SessionStart")[1] is None and world.hook("Stop")[1] is None
    lock.close()
    # It was killed. What was said during it is not repeated as the truth.
    assert "was not checked yet" in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    # Started: silence, and the job is over.
    state("")
    assert world.hook("SessionStart")[1] is None and world.hook("Stop")[1] is None
    assert not (world.state / "ready_to_pull/claim.json").exists() and _wait(world, "s1", head) == (0, "\n")


def test_a_pull_whose_deploy_never_finished_is_not_ready(world):
    head = world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    world.merge("feat")
    sh(world.primary, "fetch", "-q", "origin")
    assert world.check()[1]["left_behind"] == []                          # a pull will do it
    sh(world.primary, "merge", "-q", "--ff-only", "origin/main")          # pulled, and the deploy was killed or refused
    v = world.check()[1]                                                  # the READY from before the pull is not used
    assert v["left_behind"] == ["orion-hub"]
    rc, said = _wait(world, "s1", head)
    assert rc == 2 and said.rstrip().splitlines()[-2].endswith("scripts/rebuild_services_from_git_diff.sh")      # it plans from the deployed commit itself


def test_an_unfinished_pull_with_only_a_migration_is_not_nothing(world):
    head = world.push("feat", {MIGRATION: ADDITIVE.replace("orion-hub", "none -- a note")}, 7)
    world.merge("feat")
    sh(world.primary, "pull", "-q", "--ff-only", "origin", "main")
    rc, said = _wait(world, "s1", head)
    assert rc == 2 and "The last deploy did not finish" in said and "scripts/rebuild_services_from_git_diff.sh" in said
    assert "The last deploy did not finish" in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]


def test_a_merge_that_would_deploy_wakes_nobody_and_ends_the_job(world):
    head = world.push("feat", {"services/orion-hub/app.py": "x = 1\n"}, 7)
    world.merge("feat")
    assert _wait(world, "s1", head) == (0, "\n")
    left = {p.name for p in (world.state / "ready_to_pull").iterdir()}
    assert not {"claim.json", "owner-7.json"} & left


def test_a_new_session_hears_what_blocks_the_pull_and_can_take_it(world):
    assert world.hook("SessionStart")[1] is None                          # nothing merged, nothing to say
    _merged(world)
    sh(world.primary, "fetch", "-q", "origin")
    world.check()
    said = world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    assert said.startswith("Juniper's next git pull would not deploy everything") and VIEW in said and "No live session is on it" in said
    r = subprocess.run([sys.executable, str(world.primary / "scripts/hooks/ready_to_pull.py"), "--claim"],
                       env={**world.env, "CLAUDE_CODE_SESSION_ID": "s9"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert "Session s9 is on it." in world.hook("SessionStart")[1]["hookSpecificOutput"]["additionalContext"]
    # Once it is live, the job ends without a word.
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base; GRANT SELECT ON {VIEW} TO orion_readonly")
    assert world.check()[0] == 0
    assert world.hook("Stop", session="s9")[1] is None
    assert not (world.state / "ready_to_pull/claim.json").exists()


@pytest.mark.parametrize("env", [{"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"}, {"ORION_REVIEW_KEEPUP_RUN": "1"}, {"ORION_FCC_SUBPROCESS": "1"},
                                 {"ORION_READY_TO_PULL_HOOK": "0"}])
def test_a_run_nobody_watches_is_never_woken_stopped_or_told(world, env):
    head = _merged(world)
    sh(world.primary, "fetch", "-q", "origin")
    world.check()
    _owner(world, "s1", head)
    world.write(world.state, {"ready_to_pull/claim.json": json.dumps({"session_id": "s1", "pid": 0, "until": time.time() + 900})})
    before = sorted(p.name for p in (world.state / "ready_to_pull").iterdir())
    for event, command in (("Stop", ""), ("SessionStart", ""), ("PostToolUse", "git push"), ("PostToolUse", "gh pr ready 7")):
        assert world.hook(event, command, **env) == (0, None, ""), event
    assert sorted(p.name for p in (world.state / "ready_to_pull").iterdir()) == before
    assert world.hook("Stop")[1]["decision"] == "block"                   # the same state does stop a watched session


def test_its_own_failure_at_stop_is_one_plain_line(world):
    world.write(world.state, {"ready_to_pull/claim.json": json.dumps({"session_id": "s1", "until": "soon"})})
    rc, out, _err = world.hook("Stop")
    assert rc == 0 and list(out) == ["systemMessage"] and out["systemMessage"].startswith("the ready-to-pull hook failed: ValueError")


# ---- installed for every session of the account, not in the repo's own settings

def test_the_installer_registers_it_for_sessions_in_old_worktrees_too(world):
    home = world.tmp / "claude"
    home.mkdir()
    sh(world.primary, "worktree", "add", "-q", "-b", "old", str(world.tmp / "wt"))
    env = {**world.env, "CLAUDE_CONFIG_DIR": str(home)}

    def install(where: Path, *args: str) -> int:
        return subprocess.run([sys.executable, str(where / "scripts/install_deploy_permission_gate.py"), *args], env=env, capture_output=True).returncode
    assert install(world.primary, "--check-all") == 1
    assert install(world.tmp / "wt") == 0                                 # run from a worktree, it still names the primary checkout
    assert install(world.primary, "--check-all") == 0
    hooks = json.loads((home / "settings.json").read_text())["hooks"]
    mine = {e: h for e, groups in hooks.items() for g in groups for h in g["hooks"] if "ready_to_pull.py" in h["command"]}
    assert set(mine) == {"PreToolUse", "PostToolUse", "Stop", "SessionStart"}
    assert mine["PostToolUse"]["asyncRewake"] is True and mine["PreToolUse"]["timeout"] == 300
    # The registered command, as Claude Code runs it, from a session in that old worktree. The python3 of the host has no
    # psycopg2, so the check runs with the primary checkout's own.
    venv = world.primary / ".venv/bin/python"
    venv.parent.mkdir(parents=True)
    venv.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    venv.chmod(0o755)
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    r = subprocess.run(mine["PreToolUse"]["command"], shell=True, env=env, capture_output=True, text=True, input=json.dumps(
        {"hook_event_name": "PreToolUse", "session_id": "s", "cwd": str(world.tmp / "wt"), "tool_name": "Bash", "tool_input": {"command": "gh pr ready 7"}}))
    assert "PR #7 stays a draft" in r.stdout, r.stdout + r.stderr
    assert "ready_to_pull" not in (ROOT / ".claude" / "settings.json").read_text()    # once, not twice
    # An old branch in the primary checkout has no such file. Then nothing can be marked ready, and other commands go on.
    gate_file = world.primary / "scripts/hooks/ready_to_pull.py"
    kept = gate_file.read_text()
    gate_file.unlink()
    for command, code in (("gh pr ready 7", 2), ("ls", 0)):
        r = subprocess.run(mine["PreToolUse"]["command"], shell=True, env=env, capture_output=True, text=True, input=json.dumps({"tool_input": {"command": command}}))
        assert r.returncode == code and ("COULD NOT CHECK" in r.stderr) is bool(code)
    assert install(world.primary, "--check-all") == 1 and install(world.primary) == 1      # the deploy line says failed
    gate_file.write_text(kept)
    # The permission hook's own check does not depend on this one: her yes to a read grant uses it.
    settings = json.loads((home / "settings.json").read_text())
    del settings["hooks"]["Stop"]
    (home / "settings.json").write_text(json.dumps(settings))
    assert (install(world.primary, "--check"), install(world.primary, "--check-all")) == (0, 1)
    assert install(world.primary) == 0 and install(world.primary, "--remove") == 0
    assert not json.loads((home / "settings.json").read_text())["hooks"]


@pytest.mark.parametrize("command", [
    'W=PRIMARY; cd "$W" && gh pr ready 7', "cd $(git rev-parse --show-toplevel) && gh pr ready 7", "cd - && gh pr ready 7",
    "timeout -k 5 60 gh pr ready 7", "for n in 7; do gh pr ready $n; done", "if true; then gh pr ready 7; fi", 'bash -c "gh pr ready 7"',
    "env A=1 rtk gh pr ready 7", "gh pr ready 7 2>&1 | tail -3", "gh pr \\\n  ready 7", 'gh pr "ready" 7', 'eval "gh pr ready 7"', "echo `gh pr ready 7`",
                                     'echo "$(gh pr ready 7 2>&1)"', 'echo "`gh pr ready 7`"', "bash <<'EOF'\ngh pr ready 7\nEOF"])
def test_the_usual_ways_to_write_the_command_are_all_seen(monkeypatch, tmp_path, command):
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/hooks")]
    import ready_to_pull
    monkeypatch.setattr(ready_to_pull, "ours", lambda where: Path(where).is_dir())
    found = ready_to_pull.ready_calls({"tool_name": "Bash", "tool_input": {"command": command.replace("PRIMARY", str(tmp_path))}}, str(ROOT))
    assert len(found) == 1 and ready_to_pull.is_this_repo(found[0]) and not found[0]["undo"]
    if "$n" not in command:
        assert found[0]["target"] == "7"


@pytest.mark.parametrize("command", ["echo through already", "git commit -m 'then gh pr ready 7'", "echo gh pr ready 7", "gh pr ready --help"])
def test_other_commands_are_left_alone(world, command):
    (world.primary / "scripts/orion_session_thread_lib.py").write_text("broken(")       # as in the middle of a pull
    if "pr ready" not in command:
        assert world.hook("PreToolUse", command) == (0, None, "")
    world.write(world.primary, {"scripts/orion_session_thread_lib.py": (ROOT / "scripts/orion_session_thread_lib.py").read_text()})
    assert world.hook("PreToolUse", command) == (0, None, "")


def test_what_a_pull_request_adds_is_its_own_even_when_main_has_a_like_problem(world):
    # A new service without a live .env: main does not have the service at all.
    world.push("new", {"services/orion-new/docker-compose.yml": "services:\n  new:\n    build: .\n", "services/orion-new/.env_example": "A=1\n",
                       "services/orion-new/app.py": "x = 1\n"}, 7)
    assert "orion-new: it has no live .env" in world.ready()
    # Main asks for one entry the live list lacks; this one asks for a second.
    world.push("main", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a", "b"]\n'})
    world.push("list", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a", "b", "c"]\n'}, 7)
    assert "LIST is missing 2 entr(ies)" in world.ready()
    world.push("other", {"services/orion-hub/app.py": "x = 5\n"}, 7)
    assert world.ready() == ""


def test_a_new_key_the_live_env_lacks_is_refused(world):
    world.push("feat", {"services/orion-hub/.env_example": 'PG_DSN=\nLIST=["a"]\nNEW_TOKEN=\n'}, 7)
    said = world.ready()
    assert "does not have the new key(s) NEW_TOKEN" in said and "--all-keys orion-hub" in said


def test_a_check_that_main_cannot_pass_either_does_not_stop_every_pull_request(world):
    bad = {"scripts/check_service_hostname_refs.py": "def main(argv):\n    raise RuntimeError('odd')\n"}
    world.push("main", {**bad, "services/orion-hub/app.py": "x = 1\n"})
    world.push("feat", {"docs/x.md": "x\n"}, 7)
    assert world.check()[1]["verdict"] == "unknown"
    rc, v = world.check("--pr", "7")
    assert rc == 0 and "could not be checked, on main too: orion-hub: the host-name check stopped" in " ".join(v["notes"])


def test_a_draft_again_is_forgotten(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    assert world.hook("PostToolUse", "gh pr ready 7")[0] == 2
    assert world.hook("PostToolUse", "gh pr ready 7 --undo") == (0, None, "")
    assert world.hook("Stop")[1] is None


def test_one_session_is_woken_once_for_one_state_of_main(world):
    head = _merged(world)
    assert _wait(world, "s1", head)[0] == 2
    assert _wait(world, "s1", head, 8) == (0, "\n")


def test_a_waiter_takes_over_from_a_session_that_was_replaced(world):
    head = world.push("feat7", {**reads(VIEW), **view_file()}, 7)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ready_to_pull as r; rc, said = r.watch([7], sys.argv[2]); sys.exit(rc)")
    start = lambda s: subprocess.Popen([sys.executable, "-c", code, str(world.primary / "scripts/hooks"), s],  # noqa: E731
                                       env={**world.env, "ORION_READY_WATCH_S": "60", "ORION_READY_POLL_S": "1"}, stdout=subprocess.DEVNULL)
    _owner(world, "s1", head)
    a = start("s1")
    time.sleep(2)
    _owner(world, "s2", head)
    b = start("s2")
    assert a.wait(20) == 0
    world.merge("feat7")
    assert b.wait(40) == 2


def test_a_waiter_whose_session_ended_takes_no_job(world, monkeypatch):
    head = _merged(world)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import ready_to_pull as r; r.claude_pid = lambda: 2 ** 22 + 1; "
            "rc, said = r.watch([7], 's1'); sys.exit(rc)")
    _owner(world, "s1", head)
    assert subprocess.run([sys.executable, "-c", code, str(world.primary / "scripts/hooks")], env=world.env).returncode == 0
    assert not (world.state / "ready_to_pull/claim.json").exists()


def test_the_checker_ends_before_the_hook_and_the_hook_before_claude_code_lets_the_command_run(monkeypatch):
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/hooks")]
    import check_ready_to_pull
    import install_deploy_permission_gate as installer
    import ready_to_pull
    limit = installer.ready_entries()["PreToolUse"]["hooks"][0]["timeout"]
    assert check_ready_to_pull.LIMIT_S < ready_to_pull.HOOK_S < limit
    given = []
    monkeypatch.setattr(ready_to_pull.subprocess, "run", lambda cmd, **k: given.append((float(cmd[cmd.index("--limit") + 1]), k["timeout"])) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ready_to_pull.run_check(seconds=100)
    assert given == [(100 - ready_to_pull.SPARE_S, 100)]
    assert ready_to_pull.run_check(seconds=5)["verdict"] == "unknown" and len(given) == 1      # no time left is not ready


def test_the_runtime_pair_the_rebuild_script_adds_is_the_one_the_checker_adds():
    script = (ROOT / "scripts/rebuild_services_from_git_diff.sh").read_text()
    assert 'CORTEX_EXEC_SVC="orion-cortex-exec"' in script and 'CORTEX_ORCH_SVC="orion-cortex-orch"' in script
