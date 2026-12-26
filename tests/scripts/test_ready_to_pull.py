"""A pull request is ready only when a merge and a git pull are all that is left (Juniper, 2026-12-25).

Each test builds a small repo with a remote, live .env files and a real Postgres, and runs the real checker, hook, planner,
migration step and deploy gates. gh is a file with the answer in it.
"""
from __future__ import annotations

import glob
import json
import os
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
        start = {".gitignore": ".env\n__pycache__/\n", "orion/__init__.py": "", "orion/session_threads/__init__.py": "",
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
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base")
    assert world.ready() == ""
    assert world.trees() == 1                                             # no temporary checkout is left behind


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
    said = world.ready(ORION_PG_PORT="1")
    assert said.startswith("PR #7 stays a draft: could not check whether") and "the logins could not be checked" in said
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


def test_juniper_can_waive_one_command_and_other_repos_are_left_alone(world):
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    assert world.ready(prefix="ORION_ALLOW_PR_BLOCKS_PULL=1 ") == ""
    assert world.hook("PreToolUse", "gh pr ready 7 -R someone/else")[1] is None
    assert world.hook("PreToolUse", "gh pr ready 7 --undo")[1] is None
    mcp = {"tool_name": "mcp__github__update_pull_request", "tool_input": {"owner": "x", "repo": "Orion-Sapienform", "pullNumber": 7, "draft": False}}
    assert world.hook("PreToolUse", payload=mcp)[1]["hookSpecificOutput"]["permissionDecision"] == "deny"
    # A refusal is not an act: a run that nobody watches is refused too.
    assert world.ready(CLAUDE_CODE_ENTRYPOINT="sdk-cli")


def test_a_view_that_is_live_from_another_version_of_its_file_is_refused(world):
    head = world.push("feat", {**reads(VIEW), **view_file()}, 7)
    blob = sh(world.dev, "rev-parse", f"{head}:scripts/sql/2026-12-25_asks.sql")
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base; CREATE TABLE orion_read_grant_applied "
              "(grant_file text, file_blob text, applied_at timestamptz DEFAULT now());"
              f"INSERT INTO orion_read_grant_applied VALUES ('scripts/sql/2026-12-25_asks.sql', '{blob}')")
    assert world.ready() == ""
    world.push("feat", view_file("id, note"), 7)
    said = world.ready()
    assert f"version {blob[:12]} was applied, the file is now" in said and "--ask-juniper --pr 7" in said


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
    limited = update_columns_for(reg, "orion-hub")
    make = ["CREATE SCHEMA orion_scope", "GRANT USAGE ON SCHEMA orion_scope TO orion_hub"]
    for table in sorted({*hub, *roam} - gone - {"public.base"}):
        make.append(f"CREATE TABLE {table} ({', '.join(['stand_in int', *(f'{c} int' for c in limited.get(table, []))])})")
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
    assert {b["id"] for b in v["blockers"]} == {*(f"orion-hub:view:{g}" for g in gone), "orion-body-roam:login", "orion-body-roam:password"}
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
    world.sql(f"CREATE SCHEMA orion_scope; CREATE VIEW {VIEW} AS SELECT id FROM base")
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
    # The registered command, as Claude Code runs it, from a session in that old worktree.
    world.push("feat", {**reads(VIEW), **view_file()}, 7)
    r = subprocess.run(mine["PreToolUse"]["command"], shell=True, env=env, capture_output=True, text=True, input=json.dumps(
        {"hook_event_name": "PreToolUse", "session_id": "s", "cwd": str(world.tmp / "wt"), "tool_name": "Bash", "tool_input": {"command": "gh pr ready 7"}}))
    assert "PR #7 stays a draft" in r.stdout
    assert "ready_to_pull" not in (ROOT / ".claude" / "settings.json").read_text()    # once, not twice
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
    "env A=1 rtk gh pr ready 7", "gh pr ready 7 2>&1 | tail -3"])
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
