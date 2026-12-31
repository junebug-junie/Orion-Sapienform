#!/usr/bin/env python3
"""If Juniper pulls now, does every service deploy? Read-only: it changes nothing in the database or in any .env.

  python3 scripts/check_ready_to_pull.py             # everything merged and not deployed yet
  python3 scripts/check_ready_to_pull.py --pr 5950   # that pull request, merged into the newest main
  ... --json                                         # the same answer for a program

Why: git pull on the primary checkout deploys. It applies additive migrations and plain service grants by itself. It
cannot create a login, set a password in a live .env, or apply a view for Orion's read login. A service that needs one
of those is refused, and so are the services that start after it.

How: it makes a temporary tree of what the pull would check out and asks the repo's own planner and deploy gates about it
(rebuild_affected_services, apply_post_pull_migrations, apply_service_grants, check_service_role_ready,
check_env_template_parity, check_service_hostname_refs). No rule is copied here. Those programs always come from the
newest main, which Juniper merged. A pull request's tree is only read, never run (Orion's review of PR #5969): so a pull
request that changes the deploy's own rules is judged by the rules of main. The database session is read-only, and only
the live .env files of the services in the plan are linked in.

Two answers of its own:
  - a right on a table that an unapplied migration makes is not a blocker when the pull applies that migration;
  - a view that is live from another version of its file is a blocker (orion_read_grant_applied holds the version).

It also names a grant for Orion's read login that is live from a file version that is neither on main nor in an open pull
request, for example because its pull request was closed. That stops no service, so it does not count against anything.

With --pr, a blocker that the newest main has too is listed under "already on main" and does not count against the PR.

Exit 0 ready, 1 blocked, 2 could not tell. "Could not tell" is never "ready". Only a READY answer is reused, for
10 minutes and only for the same main, PR head and deployed commit (~/.orion/ready_to_pull/).
Not seen: a Python package that is missing from an image.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
CACHE_S = 600
LIMIT_S = 235          # one whole run, the wait for another run included. The hook waits longer than this.
READY, BLOCKED, UNKNOWN = "ready", "blocked", "unknown"
EXIT = {READY: 0, BLOCKED: 1, UNKNOWN: 2}
GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=ready-check", "-c", "user.email=ready-check@localhost"]


# The deploy's own programs. What a pull request does to them is not used until it is merged.
RULES = re.compile(r"scripts/(rebuild_affected_services|apply_post_pull_migrations|apply_service_grants|check_service_role_ready|"
                   r"check_env_template_parity|check_service_hostname_refs|check_sql_migrations_applied|sync_local_env_from_example|"
                   r"apply_orion_readonly_grant)\.py|scripts/(rebuild_services_from_git_diff|safe_docker_build)\.sh"
                   r"|orion/(postgres/.*|sql_migration_drift)\.py")


def stop_unless_read_only() -> None:
    """Each connection this process opens is asked whether it can write, before anything uses it. One that can ends the
    process, whatever options its caller gave (options= in connect() replaces PGOPTIONS)."""
    try:
        import psycopg2
    except ImportError:
        return                                             # then nothing can connect, and each caller says so
    connect = psycopg2.connect

    def checked(*args, **kwargs):
        conn = connect(*args, **kwargs)
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_read_only")
            answer = cur.fetchone()[0]
        conn.rollback()
        if answer != "on":
            conn.close()
            raise SystemExit("a database session that could write was opened, so the check was stopped")
        return conn
    psycopg2.connect = checked


# ---- in its own process: the imports come from code (the newest main), and tree is only read

def look(code: Path, tree: Path, primary: Path, base: str, pending: list[str], only: list[str] | None, pr: str) -> dict:
    """What stands in the way of deploying this tree. {services, blockers, unknown, pull_does, notes, applied}"""
    sys.path[:0] = [str(code), str(code / "scripts")]
    import apply_post_pull_migrations as migrate
    import apply_service_grants as grants
    import check_env_template_parity as parity
    import check_service_hostname_refs as hosts
    import check_service_role_ready as gate
    import rebuild_affected_services as planner
    import yaml

    stop_unless_read_only()
    drift = migrate.drift
    migrate.psql_prefix = lambda *_a, **_k: ["false"]      # the deploy writes with psql. Here that command does nothing
    blockers: list[dict] = []
    unknown: list[str] = []
    pull_does: list[str] = []
    same: list[str] = []            # views that are live from exactly this version of their file
    notes: list[str] = []

    def block(service: str, name: str, what: str, *fix: str) -> None:
        blockers.append({"id": f"{service}:{name}", "service": service, "what": what, "fix": [f for f in fix if f]})

    planner._MAPPING_PATH = tree / "scripts" / "service_rebuild_paths.yaml"       # data, though it lives next to the program
    root_env = primary / ".env"
    if "ORION_MESH_HOST" not in os.environ and root_env.is_file():       # the planner reads this one name from the root .env
        os.environ["ORION_MESH_HOST"] = planner.detect_mesh_host(primary)
    # One number the ledger check has as a constant. Read it from the tree, as text.
    pinned = re.search(r"^PINNED_CHECKPOINT_LATEST = (\d+)\s*$", (tree / "orion/postgres/checkpoint_setup.py").read_text(encoding="utf-8"), re.M)
    if pinned:
        gate.PINNED_CHECKPOINT_LATEST = int(pinned[1])
    changed = planner.changed_files(tree, base)
    if pr and code != tree and (rules := sorted(c for c in changed if RULES.fullmatch(c) and (
            (code / c).read_bytes() if (code / c).is_file() else b"") != ((tree / c).read_bytes() if (tree / c).is_file() else b""))):
        notes.append("this pull request changes the deploy's own rules. They were checked by main's version: " + ", ".join(rules))
    migrations: list[str] = []
    if only is None:
        plan = planner.resolve_affected_services(changed, tree)
        services = list(dict.fromkeys([*plan.services, *(p for p in pending if (tree / "services" / p).is_dir())]))
        # rebuild_services_from_git_diff.sh adds orch whenever exec is rebuilt.
        if "orion-cortex-exec" in services and "orion-cortex-orch" not in services:
            services.append("orion-cortex-orch")
        migrations = [m for m in plan.migrations if (tree / m).is_file()]
    else:
        services = only

    # 1. The live .env against this tree's templates. The two checks run as safe_docker_build.sh runs them, except that
    # the templates are the new ones: the primary checkout still has the old ones until the pull.
    parity.main_worktree_root = lambda *a, **k: tree
    hosts._REPO_ROOT, hosts._SERVICES_DIR, hosts._live_env_root = tree, tree / "services", lambda: tree
    for service in services:
        live, link = primary / "services" / service / ".env", tree / "services" / service / ".env"
        if live.is_file() and link.parent.is_dir() and not link.is_symlink() and not link.exists():
            link.symlink_to(live)
    for service in services:
        template = (tree / "services" / service / ".env_example").is_file()
        for name, check, argv in (("env", parity, [service]), ("host-name", hosts, ["--include-live-env", "--service", service])):
            if check is parity and not template:
                continue                                   # nothing to compare with
            said, old = io.StringIO(), sys.argv
            sys.argv = [name, *argv]
            try:
                with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                    rc = check.main() if check is parity else check.main(argv)
            except Exception as exc:  # noqa: BLE001 -- not checked is not passed
                unknown.append(f"{service}: the {name} check stopped: {type(exc).__name__}: {exc}")
                continue
            finally:
                sys.argv = old
            if not rc:
                continue
            live, folder = primary / "services" / service / ".env", tree / "services" / service
            if name == "host-name":
                block(service, name, "its live .env uses a service folder name as a host name", f"edit {live}",
                      *[ln.strip() for ln in said.getvalue().splitlines() if "real compose" in ln])
            elif not parity._has_env_bytes(folder / ".env"):
                block(service, "no-env", "it has no live .env", f"make {live} from services/{service}/.env_example and fill in its secrets")
            else:
                short = parity.check_service(folder)[0]
                keys = ",".join(dict.fromkeys(s.split()[0] for s in short))
                block(service, f"env:{keys}", "its live .env is behind the template: " + "; ".join(short),
                      f"python3 scripts/sync_local_env_from_example.py --force-keys {keys} {service}   (run it in the branch "
                      "that changes the template; add --allow-untouched on main; it drops entries only the live file has)")
        # A key this deploy adds. The parity check above lets it pass, because compose may have a default. It goes in first.
        example, live = tree / "services" / service / ".env_example", tree / "services" / service / ".env"
        if example.is_file() and parity._has_env_bytes(live):
            was = subprocess.run(["git", "-C", str(tree), "show", f"{base}:services/{service}/.env_example"], capture_output=True, text=True).stdout
            old_keys = set(re.findall(r"^\s*(?:export\s+)?(\w+)\s*=", was, re.M))
            if new := sorted(set(parity.parse_kv(example)) - set(parity.parse_kv(live)) - old_keys):
                keys = ",".join(new)
                block(service, f"new-env:{keys}", f"its live .env does not have the new key(s) {keys}",
                      f"python3 scripts/sync_local_env_from_example.py --all-keys {service}   (then fill in what is secret)")

    # 2. Migrations. "would" is what the dry run says the pull applies.
    would: set[str] = set()
    makes: dict[str, str] = {}      # what those migrations make -> which one
    refused: dict[str, str] = {}    # the same for an unapplied migration that the pull leaves alone
    by_name: dict = {}
    try:
        seen = migrate.read_report(tree, "HEAD", migrate.open_connection, migrate.log_path())
        migrate.read_report = lambda *a, **k: seen       # one read of the database serves all three users of it
        files, report, _live = seen
        by_name, texts = {r.name: r for r in report.files}, {f.name: f.text for f in files}
        todo = list(dict.fromkeys([*migrations, *migrate.unapplied_for(tree, services)]))
        lines: list[str] = []
        rc = migrate.run(todo, repo=tree, dry_run=True, out=lambda text: lines.extend(str(text).splitlines()))
        if rc == 2:
            raise RuntimeError(" ".join(lines[-1:]) or "the dry run could not tell")
        rel, said_of = "", {}
        for line in lines:
            if m := re.match(r"  - (\S+\.sql): (.*)", line):
                rel = Path(m[1]).name
                said_of[rel] = m[2]
            elif rel and line.strip().startswith("would apply"):
                would.add(rel)
        for name in sorted(would):
            pull_does.append(f"applies the migration {name}")
            makes.update({(e.name if e.kind == "column" else e.name.split(".")[-1]): name
                          for e in drift.parse_migration(texts[name]).effects if e.op == "create"})
        refused = {e.name.split(".")[-1]: r.name for r in report.files if r.broken and r.name not in would
                   for e in drift.parse_migration(texts.get(r.name, "")).effects if e.op == "create"}
        stuck: set[str] = set()
        for service in services:
            for r in drift.deploy_gate(report, drift.required_for(files, service), service).blocking:
                names = {n for n in {r.name, *(p.file for p in r.problems)} if n in by_name and by_name[n].broken} or {r.name}
                for name in sorted(names - would):
                    stuck.add(name)
                    block(service, f"migration:{name}", f"it needs the migration {name}, and the pull will not apply it: "
                          + said_of.get(name, r.summary()), (by_name.get(name) or r).apply_command() + "   (a write: Juniper's yes first)")
        for name, said in said_of.items():
            if name in would or name in stuck or not re.match(r"NOT auto-applied|HELD|-- DESTRUCTIVE file: operator|UNVERIFIABLE", said):
                continue
            # A DROP waits for a person on purpose, often until after the deploy. An UNVERIFIABLE file cannot be asked about.
            if re.search(r"DESTRUCTIVE|UNVERIFIABLE|rollback", said) or name not in by_name:
                notes.append(f"the pull will not apply {name}, and no planned service is refused for it: {said}")
            else:
                block("the database", f"migration:{name}", f"the pull will not apply the migration {name}: {said}",
                      by_name[name].apply_command() + "   (a write: Juniper's yes first)")
                blockers[-1]["path"] = next(m for m in todo if Path(m).name == name)
    except Exception as exc:  # noqa: BLE001
        unknown.append(f"the migrations could not be checked: {' '.join(str(exc).split()) or type(exc).__name__}")

    # 3. Logins, their rights, and the views they read.
    reg = yaml.safe_load((tree / grants.REGISTRY).read_text(encoding="utf-8")) or {}
    sql_texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in sorted((tree / "scripts" / "sql").glob("*.sql"))}
    view_file: dict[str, Path] = {}
    for path, text in sql_texts.items():
        for m in re.finditer(r"\bCREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?((?:\w+\.)?\w+)", grants._sql_body(text), re.I):
            view_file[(m[1] if "." in m[1] else f"public.{m[1]}").lower()] = path     # the newest file wins

    def migration_first(text: str) -> list[str]:
        """The files whose tables this SQL uses and the database does not have yet."""
        words = set(re.findall(r"\w+", grants._sql_body(text).lower()))
        need = dict.fromkeys(name for thing, name in makes.items() if thing.split(".")[0] in words and "." not in thing)
        return [f"first, because it makes a table this uses: {by_name[n].apply_command()}   (Juniper's yes first)" for n in need]

    def view_fix(path: Path) -> list[str]:
        rel, text = str(path.relative_to(tree)), sql_texts[path]
        if not grants._bare_in_grants(text) and not re.search(r"\bTO\b[^;]*\borion_readonly\b", grants._sql_body(text), re.I):
            how = f"docker exec -u postgres -i {drift.SQL_DB_CONTAINER} psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < {rel}   (Juniper's yes first)"
        elif pr:
            how = (f'ORION_DEPLOY_ASK="<what Orion could read>" python3 scripts/apply_orion_readonly_grant.py {rel} --ask-juniper --pr {pr}'
                   "   (Juniper gets the yes/no prompt)")
        else:
            how = (f"python3 scripts/apply_orion_readonly_grant.py {rel}   (in a worktree on the newest main; if it refuses, put "
                   'ORION_DEPLOY_ASK="<what Orion could read>" in front and --ask-juniper at the end)')
        return [*migration_first(text), how]

    try:
        conn = gate.open_connection()
    except Exception as exc:  # noqa: BLE001
        unknown.append(f"the logins could not be checked: {' '.join(str(exc).split())}")
        conn = None
    if grants.run([], repo=tree, dry_run=True).startswith("skipped"):
        notes.append("the pull's own grants are switched off")
    pull_grants = not any("switched off" in n for n in notes)
    opened: list[list] = []
    owed: list[dict] = []           # read grants merged before the last deploy that are still not live
    rows_read: int | None = None    # how many applied versions the left-over scan read, once it has read them all
    nameless = 0                    # how many of them do not say what they opened (a GRANT inside DO)
    waiting: dict[str, list[str]] = {}
    try:
        applied: dict[str, str] | None = None
        if conn is not None:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.orion_read_grant_applied') IS NOT NULL")
                if cur.fetchone()[0]:
                    cur.execute("SELECT grant_file, file_blob, opened FROM orion_read_grant_applied ORDER BY applied_at")
                    rows = cur.fetchall()
                    applied = {f: blob for f, blob, _ in rows}               # the newest row of a file wins
                    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
                    if cur.fetchone() and not pr:
                        # What main's own files let Orion read. Anything else that an applied version opened, and that is
                        # still open, belongs to nobody but that version.
                        sql_files = sorted((tree / "scripts" / "sql").glob("*.sql"))
                        texts_now = [(p.name, p.read_text(encoding="utf-8", errors="replace")) for p in sql_files]
                        main_opens = set(grants.readonly_expected(texts_now))
                        bare = {t for _, text in texts_now for t in grants._bare_in_grants(text)}
                        main_opens |= {(f"orion_scope.{t.split('.', 1)[1]}", c) for t, c in main_opens if t in bare}
                        nameless = sum(not names.strip() for _f, _b, names in rows)
                        for f, blob, names in dict.fromkeys(rows):
                            left: dict[str, list] = {}
                            for part in filter(None, (p.strip() for p in names.split(";"))):
                                table, _, cols = part.partition(" (")
                                for col in [c.strip() for c in cols.rstrip(")").split(",")] if cols else [""]:
                                    if (table, col) in main_opens or (table, "") in main_opens:
                                        continue
                                    cur.execute("SELECT c.relkind IN ('v', 'm') FROM pg_class c WHERE c.oid = to_regclass(%s) AND CASE WHEN %s = '' "
                                                "THEN has_table_privilege('orion_readonly', c.oid, 'SELECT') ELSE EXISTS (SELECT 1 FROM pg_attribute a "
                                                "WHERE a.attrelid = c.oid AND a.attname = %s AND NOT a.attisdropped "
                                                "AND has_column_privilege('orion_readonly', c.oid, a.attnum, 'SELECT')) END", (table, col, col))
                                    if hit := cur.fetchone():
                                        left.setdefault(table, [hit[0], []])[1].append(col)
                            if left:
                                opened.append([f, blob, [[t, view, cols] for t, (view, cols) in left.items()],
                                               {t: sorted(c for rel, c in main_opens if rel == t) for t in left if any(rel == t for rel, _c in main_opens)}])
                        rows_read = len(rows)
            # Files that only let Orion read. The pull leaves them to a coding session.
            if not pr or any(re.fullmatch(r"scripts/sql/[^/]+\.sql", c) for c in changed):
                for rel, lacks in sorted(grants.readonly_waiting(tree, conn).items()):
                    if rel in changed and only is None and not (
                            pr and (code / rel).is_file() and (code / rel).read_bytes() == (tree / rel).read_bytes()):
                        waiting[rel] = lacks               # with --pr: not a file that main has as it is here
                    elif not pr and rel not in changed:
                        owed.append({"id": f"Orion's read access:grant:{rel}", "service": "Orion's read access", "what": f"{rel} was merged before the last "
                                     f"deploy and is still not live: Orion cannot read {', '.join(lacks[:3])}", "fix": view_fix(tree / rel)[-1:]})
        for service in services:
            entry = (reg.get("services") or {}).get(service) or {}
            role = str(entry.get("current_role") or "")
            role_files = gate.role_sql_files(tree, role)
            env_file = tree / "services" / service / ".env"
            env_text = env_file.read_text(encoding="utf-8", errors="replace") if env_file.is_file() else None
            live_env, clean = primary / "services" / service / ".env", True
            early = gate.password_verdict(service, entry, role_files, env_text)
            if early is not None and early.code == 0:      # no role file: the gate asks only for the views of Orion's own read login
                asks = getattr(gate, "missing_read_views", None)     # the gate is main's, and an older main has no such question
                try:
                    gone = asks(conn, reg, service) if asks and conn is not None else []
                except Exception as exc:  # noqa: BLE001 -- the other services are still checked
                    unknown.append(f"{service}: the views it reads could not be checked: {' '.join(str(exc).split()) or type(exc).__name__}")
                    continue
                for item in gone:
                    path = view_file.get(item.name)
                    block(service, f"view:{item.name}", (f"{role} may not read the view {item.name}" if item.present
                                                         else f"the view {item.name} is not in the database, and this service reads it"),
                          *(view_fix(path) if path else ["no file in scripts/sql makes it: find what should"]))
                continue
            names = " ".join(f"scripts/sql/{p.name}" for p in role_files)
            if early is not None:
                clean = False
                block(service, "password", early.line.split("Compose has not run")[0].strip(),
                      f"write {role} and its password into {gate.dedicated_dsn_key(entry) or 'its DSN key'} in {live_env} "
                      f"(never print it; the header of {names} says how to make one)")
            if conn is None:
                continue
            try:
                can_login = gate.role_can_login(conn, role)
                # Postgres raises when asked what a missing login holds. postgres holds everything, so what is
                # then still missing is what is not in the database.
                items, _n = gate.missing_items(conn, reg, service, role if can_login is not None else "postgres")
                if can_login is None:
                    items = [i for i in items if not i.present]
                    problem = ""
                else:
                    problem = grants.role_problem(conn, role) if items else ""
                absent: dict[str, list[str]] = {}
                for item in items:
                    bare = item.name.split(".")[-1]
                    pending_in = makes.get(bare) or (makes.get(f"{bare}.{item.column}") if item.column else None)
                    # A migration that the pull applies makes a table, never a view, so orion_scope is not covered by it.
                    comes = not item.present and pending_in and item.name not in view_file
                    sql, why = grants.grant_statement(replace(item, present=True) if comes else item, role)
                    if can_login is None and comes:
                        continue                           # the login's own file grants it
                    if item.kind == "schema" and not item.present and any(i.name.startswith(f"{item.name}.") and not i.present for i in items):
                        continue                           # it comes with the view that is missing in it
                    if sql and not problem and pull_grants:
                        pull_does.append(f"{service}: {sql}")
                    elif not item.present and item.kind in ("table", "column"):
                        absent.setdefault(item.name, []).append(str(item))
                    else:
                        clean = False
                        block(service, str(item), f"{role} lacks {item}, and the pull will not grant it: {problem or why or 'grants are switched off'}",
                              *[gate.grants_verdict(service, role, [p], [str(item)], 1).line.split("changes none:\n")[1].split("\n")[0].strip()
                                + "   (Juniper's yes first)" for p in role_files])
                for name, said in absent.items():
                    clean = False
                    path = view_file.get(name)
                    if path:
                        block(service, f"view:{name}", f"the view {name} is not in the database (it reads it: {', '.join(said)})", *view_fix(path))
                    else:
                        maker = refused.get(name.split(".")[-1])
                        if any(b["id"] == f"{service}:migration:{maker}" for b in blockers):
                            continue                       # said already, with its command
                        block(service, f"missing:{name}", f"{name} is not in the database, and no migration this pull applies makes it",
                              f"{by_name[maker].apply_command()}   (Juniper's yes first)" if maker else "no unapplied migration makes it either: find what should")
                if can_login is None:
                    clean = False
                    # Its file runs in one transaction, and grants on every table and view it names.
                    block(service, "login", f"the database login {role} does not exist",
                          *[f for p in role_files for f in migration_first(sql_texts[p])],
                          *([f"first, make what its file names and the database lacks: {', '.join(absent)}"] if absent else []),
                          f"command 2 in the header of {names}   (a write: Juniper's yes first)")
                elif not can_login:
                    clean = False
                    block(service, "login", f"the database login {role} is switched off (NOLOGIN)",
                          f"find out who switched it off and why; command 2 in the header of {names} switches it on")
                for name in sorted(n for n in gate.grants_for(reg, service) if n in view_file and n not in absent):
                    path = view_file[name]
                    rel = str(path.relative_to(tree))
                    if applied is None or (rel not in applied and rel not in changed):
                        continue                           # applied before anyone wrote versions down
                    blob = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True).stdout.strip()
                    if applied.get(rel) == blob:
                        same.append(f"{name} {blob[:12]}")
                    else:
                        clean = False
                        block(service, f"view-version:{name}", f"the live view {name} is not this version of {rel}: "
                              + (f"version {applied[rel][:12]} was applied, the file is now {blob[:12]}" if rel in applied
                                 else "the file is new or changed, and nothing records that it was applied"), *view_fix(path))
                if service in gate.CHECKPOINT_SCHEMA:
                    present, version = gate.ledger_state(conn, gate.CHECKPOINT_SCHEMA[service])
                    led = gate.ledger_verdict(service, present=present, version=version, latest=gate.PINNED_CHECKPOINT_LATEST)
                    if led is not None and led.code:
                        clean = False
                        block(service, "ledger", led.line.split("Compose has not run")[0], "apply LangGraph's checkpoint migrations as postgres")
                if clean and not items:
                    # Nothing found: the gate itself has the last word, so a check it gains later is not missed here.
                    said = io.StringIO()
                    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                        rc = gate.run(service, tree)
                    if rc == 1:
                        block(service, "role-gate", " ".join(said.getvalue().split())[:600], "see scripts/check_service_role_ready.py")
                    elif rc:
                        unknown.append(" ".join(said.getvalue().split())[:300])
            except Exception as exc:  # noqa: BLE001 -- the other services are still checked
                unknown.append(f"{service}: its login could not be checked: {' '.join(str(exc).split()) or type(exc).__name__}")
        for rel, lacks in waiting.items():
            if any(rel in f for b in blockers for f in b["fix"]):
                continue                                   # a service that needs the same file said it already
            made = conn is not None
            for item in lacks:                             # is every one of them made by this pull, and not there yet?
                schema, table, *col = item.split(".")
                cur = conn.cursor()
                cur.execute("SELECT NOT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass(%s) AND NOT attisdropped AND (%s = '' OR attname = %s))",
                            (f"{schema}.{table}", "".join(col), "".join(col)))
                made = made and schema == "public" and (table in makes or ".".join([table, *col]) in makes) and cur.fetchone()[0]
            if made:                                       # nothing to grant on until then
                notes.append(f"after the pull: Orion's read grant {rel} needs a table that this pull makes. It stops no service. A coding session "
                             f"applies it then, under Juniper's standing yes: python3 scripts/apply_orion_readonly_grant.py {rel}")
            elif pr:    # the standing yes is for merged files, so this is owed after the merge and refuses nothing now
                notes.append(f"after the merge, before the pull: Orion's read grant {rel} is not live ({', '.join(lacks[:3])}). "
                             f"python3 scripts/apply_orion_readonly_grant.py {rel}")
            else:
                block("Orion's read access", f"grant:{rel}", f"{rel} is merged and not live: Orion cannot read {', '.join(lacks[:3])}"
                      + (f" and {len(lacks) - 3} more" if len(lacks) > 3 else ""), *view_fix(tree / rel))
    except Exception as exc:  # noqa: BLE001
        unknown.append(f"the logins and read grants could not be checked: {' '.join(str(exc).split()) or type(exc).__name__}")
    finally:
        if conn is not None:
            conn.close()

    order = (yaml.safe_load((tree / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8")) or {}).get("start_before") or {}
    down = sorted({b["service"] for b in blockers})
    held = {s: why for s in services if s not in down for why in [planner.blocked_by_predecessor(s, down, order, services)] if why}
    return {"services": services, "ordered": planner.apply_start_before(services, order), "blockers": blockers, "unknown": unknown, "pull_does": pull_does, "notes": notes, "held": held,
            "applied": opened, "rows_read": rows_read, "nameless": nameless, "owed": owed, "same_version": sorted(set(same))}


# ---- outside: the tree, the cache and the words

def git(root: Path, *args: str, timeout: float = 60) -> str | None:
    try:
        r = subprocess.run([*GIT, "-C", str(root), *args], capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def primary_root(start: Path = ROOT) -> Path:
    sys.path.insert(0, str(ROOT / "scripts"))
    from sync_local_env_from_example import main_worktree_root
    return main_worktree_root(start)


def deployed_file() -> Path:
    """Where rebuild_services_from_git_diff.sh keeps the commit it last deployed (same two overrides)."""
    log = Path(os.environ.get("ORION_REBUILD_LOG") or Path.home() / ".orion" / "post_pull_rebuild.log")
    return Path(os.environ.get("ORION_REBUILD_STATE") or log.parent / "post_pull_deployed_head")


def state_dir() -> Path:
    return deployed_file().parent / "ready_to_pull"


def deployed(primary: Path) -> tuple[str, list[str]]:
    """(the commit the next pull plans from, the services that failed last time)."""
    head = git(primary, "rev-parse", "HEAD") or ""
    try:
        lines = deployed_file().read_text(encoding="utf-8").splitlines()
    except OSError:
        return head, []
    said = git(primary, "rev-parse", "-q", "--verify", f"{lines[0].strip()}^{{commit}}") if lines else None
    if not said:
        return head, []
    failed = [s for ln in lines if ln.startswith("pending=") for s in ln[len("pending="):].split()]
    return (said if git(primary, "merge-base", "--is-ancestor", said, head) is not None else head), failed


def deploying() -> bool:
    """Is rebuild_services_from_git_diff.sh at work? It holds this lock. Looked up, not tried: a try could make it wait."""
    log = Path(os.environ.get("ORION_REBUILD_LOG") or Path.home() / ".orion" / "post_pull_rebuild.log")
    try:
        st = Path(os.environ.get("ORION_REBUILD_LOCK") or log.parent / "post_pull_rebuild.lock").stat()
        return any(f" {os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} " in line for line in Path("/proc/locks").read_text().splitlines())
    except OSError:
        return False


def key_of(primary: Path, head: str = "") -> list:
    """What an answer depends on. An answer with another key is old."""
    main_sha = git(primary, "rev-parse", "origin/main", timeout=5) or ""
    base, pending = deployed(primary)
    return [main_sha, head, base, git(primary, "rev-parse", "HEAD", timeout=5) == main_sha, pending]


def verdict_file(pr: str = "") -> Path:
    return state_dir() / (f"pr-{int(pr)}.json" if pr else "main.json")


def read_verdict(pr: str = "") -> dict:
    try:
        found = json.loads(verdict_file(pr).read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def tree_of(primary: Path, commit: str, deadline: float):
    """A temporary checkout of commit."""
    for old in Path(tempfile.gettempdir()).glob("orion-ready-*"):          # left by a run that was killed
        with contextlib.suppress(OSError):
            if time.time() - old.stat().st_mtime > 3600:
                git(primary, "worktree", "remove", "--force", str(old / "tree"), timeout=10)
                shutil.rmtree(old, ignore_errors=True)
    folder = Path(tempfile.mkdtemp(prefix="orion-ready-"))
    tree = folder / "tree"
    try:
        if git(primary, "worktree", "add", "--detach", str(tree), commit, timeout=max(1, deadline - time.monotonic())) is None:
            raise RuntimeError("could not make a temporary checkout")
        yield tree
    finally:
        git(primary, "worktree", "remove", "--force", str(tree), timeout=10)
        shutil.rmtree(folder, ignore_errors=True)            # it does not follow the .env links


def ask(primary: Path, code: Path, tree: Path, args: list[str], deadline: float) -> dict:
    """look() in its own process, with the programs of code. Its database sessions cannot write, whatever a program does."""
    venv = primary / ".venv" / "bin" / "python"             # it has psycopg2, the system python has not
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("ORION_ALLOW_")
           and (k in ("ORION_PG_PASSWORD", "PGPASSWORD") or not re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|_DSN$|_URI$", k))}
    env["PGOPTIONS"] = f"{env.get('PGOPTIONS', '')} -c default_transaction_read_only=on".strip()
    r = subprocess.run([str(venv) if venv.exists() else sys.executable, "-B", str(HERE), "--inside", str(tree), "--code", str(code),
                        "--primary", str(primary), *args], cwd=code, env=env, capture_output=True, text=True,
                       timeout=max(1, deadline - time.monotonic()))
    last = (r.stdout.strip().splitlines() or [""])[-1]
    if r.returncode or not last.startswith("{"):
        raise RuntimeError(" ".join((r.stderr.strip().splitlines() or ["the check printed nothing"])[-1].split())[:300])
    return json.loads(last)


def left_over(primary: Path, applied: list[list], deadline: float) -> tuple[list[dict], list[str]]:
    """(what Orion can read only because of an applied file version that no open pull request holds, what could not be asked).
    applied: [file, version, [[name, is a view, columns]], {name: columns main opens}], with what main's files open left out."""
    if not applied:
        return [], []

    def ask_git(*args: str) -> str | None:
        return git(primary, *args, timeout=max(1.0, min(20.0, deadline - time.monotonic())))
    try:
        r = subprocess.run(["gh", "pr", "list", "--state", "open", "--limit", "500", "--json", "number,headRefOid"], cwd=primary,
                           capture_output=True, text=True, timeout=max(1.0, min(30.0, deadline - time.monotonic())))
        heads = {int(p["number"]): p["headRefOid"] for p in json.loads(r.stdout)} if r.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        heads = {}
    if not heads:
        return [], ["GitHub did not list the open pull requests, so a read grant that nothing holds any more could not be told"]
    in_prs: set[str] = set()
    for number, head in heads.items():
        if ask_git("cat-file", "-e", f"{head}^{{commit}}") is None:
            ask_git("fetch", "-q", "--no-write-fetch-head", "origin", f"refs/pull/{number}/head")
            if ask_git("cat-file", "-e", f"{head}^{{commit}}") is None:
                return [], [f"PR #{number} could not be fetched, so a read grant that nothing holds any more could not be told"]
        listing = ask_git("ls-tree", "-r", head, "--", "scripts")            # one call for each pull request, however many rows
        if listing is None:
            return [], [f"the files of PR #{number} could not be listed, so a read grant that nothing holds any more could not be told"]
        in_prs |= set(listing.splitlines())
    held = {(ln.split("\t", 1)[1], ln.split()[2]) for ln in in_prs}
    found = []
    for rel, blob, left, shared in applied:
        if (rel, blob) in held:
            continue
        sql = " ".join(f"REVOKE SELECT{' (' + ', '.join(cols) + ')' if all(cols) else ''} ON {name} FROM orion_readonly;"
                       # Taking back the whole relation takes main's columns with it, so they are given again in the same command.
                       + (f" GRANT SELECT ({', '.join(shared[name])}) ON {name} TO orion_readonly;" if name in shared and not all(cols) else "")
                       for name, _v, cols in left)
        found.append({"file": rel, "blob": blob, "names": [name + (f" ({', '.join(cols)})" if all(cols) else "") for name, _v, cols in left],
                      "fix": [f'docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 -c "{sql}"',
                              *[f"then, if nothing else reads it: DROP VIEW {name};" for name, view, _c in left
                                if view and name.startswith("orion_scope.") and name not in shared]]})
    return found, []


def checkout_blocker(primary: Path) -> list[dict]:
    """The checkout she pulls in. The rule is the deploy's own (checkout_problem), asked before the pull."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import apply_post_pull_migrations as migrate
    except ImportError as exc:
        raise RuntimeError(f"the deploy's checkout rule could not be loaded: {exc}") from exc
    why = migrate.checkout_problem(primary, {"ORION_DEPLOY_PINNED_HEAD": git(primary, "rev-parse", "HEAD") or "?"})
    return [{"id": "checkout", "service": "every service", "what": f"the primary checkout cannot deploy: {why}",
             "fix": [f"git -C {primary} status   (commit, move or remove what it shows; ask whose it is first)"]}] if why else []


def check(pr: str = "", head: str = "", *, fresh: bool = False, limit: float = LIMIT_S) -> dict:
    primary = primary_root()
    deadline = time.monotonic() + limit

    def left() -> float:
        return max(1.0, min(60.0, deadline - time.monotonic()))
    out = {"verdict": UNKNOWN, "pr": pr, "main": "", "head": head, "deployed": "", "at": time.time(), "services": [],
           "blockers": [], "already_on_main": [], "unknown": [], "left_over": [], "left_scan": "", "unfinished": False, "left_behind": [], "owed": [], "since": {}, "pull_does": [], "notes": [], "held": {}, "seconds": 0.0}

    waited = False

    def done() -> dict:
        if out["unfinished"] and deploying():                # also one that began during this check. No key: the next one looks again
            out.update(unfinished=False, left_behind=[], key=None)
            out["unknown"].append("a deploy is running now. Ask again when it is over")
        out["seconds"] = round(limit - (deadline - time.monotonic()), 1)
        out["verdict"] = BLOCKED if out["blockers"] else UNKNOWN if out["unknown"] else READY
        # Since when main has each of these. A run that could not tell forgets nothing.
        old, now = read_verdict().get("since") or {}, time.time()
        for b in out["already_on_main"] if pr else [*out["blockers"], *out["owed"]]:
            b["since"] = old.get(b["id"]) or (None if pr else now)
        if not pr:
            out["since"] = {**(old if out["unknown"] else {}), **{b["id"]: b["since"] for b in [*out["blockers"], *out["owed"]]}}
        if out["unknown"] and (waited or time.monotonic() > deadline - 1):
            record(primary, "hit_limit", pr=pr, limit_s=limit, seconds=out["seconds"], cause=" ".join(out["unknown"])[:300])
        save(verdict_file(pr), out)
        return out

    if git(primary, "fetch", "-q", "--no-write-fetch-head", "origin", "main", timeout=left()) is None:
        out["unknown"].append("origin/main could not be fetched")
        return done()
    key = key_of(primary, head)
    main_sha, _head, base, pulled, pending = key
    out["main"], out["deployed"] = main_sha, base
    behind = out["unfinished"] = bool(pulled and not pr and (pending or base != main_sha))     # pulled already, and not all of it is done
    if behind and deploying():
        return done()
    out["key"] = key
    state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(state_dir() / "check.lock", "w", encoding="utf-8") as lock:
        while True:                                          # one run at a time; the next one reads its answer
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline - 60:
                    waited = True
                    out["unknown"].append("another check is still running")
                    return done()
                time.sleep(1)
        old = read_verdict(pr)
        try:
            dirty = [] if pr else checkout_blocker(primary)
        except RuntimeError as exc:
            out["unknown"].append(str(exc))
            return done()
        if not fresh and not dirty and old.get("verdict") == READY and old.get("key") == key and time.time() - float(old.get("at") or 0) < CACHE_S:
            return {**old, "cached": True}
        out["blockers"] += dirty
        target = main_sha
        if head:
            if git(primary, "cat-file", "-e", f"{head}^{{commit}}") is None and pr:
                git(primary, "fetch", "-q", "--no-write-fetch-head", "origin", f"refs/pull/{int(pr)}/head", timeout=left())
            merged = git(primary, "merge-tree", "--write-tree", main_sha, head, timeout=left())
            made = merged and git(primary, "commit-tree", merged.splitlines()[0], "-p", main_sha, "-p", head, "-m", "ready check", timeout=left())
            if not made:
                out["unknown"].append(f"{head[:12]} does not merge cleanly into the newest main {main_sha[:12]} (or could not be fetched)")
                return done()
            target = made
        out["left_behind"] = pending if behind else []
        idle = target == base and not pending                # nothing waits for a deploy; what Orion can read is still asked
        args = ["--base", base, "--pending", " ".join(pending), *(["--pr", pr] if pr else [])]
        try:
            with tree_of(primary, main_sha, deadline) as code, (
                    tree_of(primary, target, deadline) if target != main_sha else contextlib.nullcontext(None)) as other:
                tree = other or code
                found = ask(primary, code, tree, [*args, *(["--only", ""] if idle else [])], deadline)
                for k in ("services", "unknown", "pull_does", "notes", "held", "same_version", "owed"):
                    out[k] = found[k]
                out["left_behind"] = found["ordered"] if behind else []
                blockers = found["blockers"]
                # "orion-x: ..." could not be checked for one service. The others (no database) hold for every service.
                unsure = {u: u.split(":")[0] for u in out["unknown"] if u.split(":")[0] in found["services"]}
                # The same services on main without this PR. What is wrong there in the same words is not this PR's doing. The
                # words count, not only the id: a list can miss one entry on main and two with this PR. A service that main
                # does not have is always this PR's. A migration file that is on main as it is here is main's.
                both = [s for s in sorted({*(b["service"] for b in blockers), *unsure.values()})
                        if git(primary, "cat-file", "-e", f"{main_sha}:services/{s}", timeout=left()) is not None]
                known: set[tuple] = set()
                if head:
                    known = {(b["id"], b["what"]) for b in blockers if "path" in b and (code / b["path"]).is_file()
                             and (code / b["path"]).read_bytes() == (tree / b["path"]).read_bytes()}
                if head and both:
                    on_main = ask(primary, code, code, [*args, "--only", " ".join(both)], deadline)
                    known |= {(b["id"], b["what"]) for b in on_main["blockers"]}
                    same = [u for u in unsure if u in on_main["unknown"]]
                    out["unknown"] = [u for u in out["unknown"] if u not in same]
                    out["notes"] += [f"could not be checked, on main too: {u}" for u in same]
                out["already_on_main"] = [b for b in blockers if (b["id"], b["what"]) in known]
                out["blockers"] += [b for b in blockers if (b["id"], b["what"]) not in known]
            if not pr:
                out["left_over"], more = left_over(primary, found["applied"], deadline)
                n = found["rows_read"]
                if not n:                                    # an empty table proves nothing about what is open
                    more = ["orion_read_grant_applied has no rows" if n == 0 else "orion_read_grant_applied or Orion's login could not be read"]
                elif found["nameless"] and not more:
                    more = [f"{found['nameless']} of them do not say what they opened"]
                out["left_scan"] = (f"COULD NOT CHECK what is left open from a closed pull request ({n or 0} applied version(s) read): {more[0]}" if more
                                    else f"Left open from a closed pull request: {len(out['left_over']) or 'nothing'}, from {n} applied version(s) read.")
        except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError, KeyError) as exc:
            out["unknown"].append(f"the check did not finish: {' '.join(str(exc).split())[:300]}")
        return done()


def listed(blockers: list[dict]) -> str:
    who: dict[tuple, list[str]] = {}
    for b in blockers:                                       # one migration can stop four services: say it once
        who.setdefault((b["what"], tuple(b["fix"])), []).append(b["service"])
    since = {b["what"]: b["since"] for b in blockers if b.get("since")}

    def age(what: str) -> str:
        if what not in since:
            return ""
        days = int((time.time() - since[what]) // 86400)
        return f" (seen since {time.strftime('%Y-%m-%d %H:%MZ', time.gmtime(since[what]))}{f', {days} day(s)' if days else ''})"
    return "\n".join(line for (what, fix), names in who.items()
                     for line in [f"- {', '.join(dict.fromkeys(names))}: {what}{age(what)}", *[f"    fix: {f}" for f in fix]])


def finish_text(v: dict) -> str:
    """The newest main is pulled, and not all of it runs. A git pull with nothing new deploys nothing."""
    if not v.get("unfinished"):
        return ""
    names = " ".join(v["left_behind"])
    # After a run that failed for some: those. After a run that never finished: the script works out the rest from the deployed commit.
    # --recreate, because a container whose image did not change would keep its old mounted files.
    which = f' --services "{names}" --recreate "{names}"' if v["deployed"] == v["main"] else ""
    if not names:
        return ('The last deploy did not finish, and what it had to do besides services (a migration, say) is not done. A git pull with nothing new does not '
                'do it. With Juniper\'s yes:\n    ORION_DEPLOY_ASK="<what it does>" scripts/rebuild_services_from_git_diff.sh')
    return (f"The last deploy left these behind: {', '.join(v['left_behind'])}. A git pull with nothing new does not start them. "
            + ("Once that is cleared" if v["blockers"] or v["unknown"] else "Start them")
            + ", with Juniper's yes:\n"
            '    ORION_DEPLOY_ASK="<these services, what stops, how long>" scripts/rebuild_services_from_git_diff.sh' + which)


def left_text(rows: list[dict]) -> str:
    """Orion can read these from a file version that nothing holds. Said to a person: taking it back is a live write."""
    return "\n".join(line for r in rows for line in [
        f"Left open: Orion can read {', '.join(r['names']) or 'something'} from {r['file']} version {r['blob'][:12]}. Nothing on "
        "main opens that, and no open pull request holds that version. Any coding session can take it back, with Juniper's yes first (a live write):",
        *[f"    {f}" for f in r["fix"]]])


def record(primary: Path, event: str, **fields) -> str:
    """"" or, when the line could not be written, a sentence for whoever is there to read it. One line where Orion can read it: Hub mounts this folder. No command, no question to Juniper, no value of a setting."""
    line = " ".join([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "READY_TO_PULL", f"event={event}",
                     *(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in fields.items())])
    path = primary / "logs" / "orion-ready-to-pull.log"
    try:
        path.parent.mkdir(exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        return f"The log that Orion reads was NOT written ({path}: {exc.strerror}). Tell Juniper."
    return ""


def text(v: dict) -> str:
    what = f"PR #{v['pr']} at {v['head'][:12]}, merged into main {v['main'][:12]}" if v["pr"] else f"main {v['main'][:12]}"
    head = {READY: "READY to pull", BLOCKED: "BLOCKED", UNKNOWN: "COULD NOT CHECK"}[v["verdict"]]
    if v["verdict"] == READY and v["already_on_main"]:
        head = "ADDS NO BLOCKER, but main has one"
    elif v["verdict"] == READY and not v["services"]:        # no service gate ran, so do not sound as if one passed
        head = "NOTHING TO DEPLOY"
    behind = finish_text(v)
    if behind and v["verdict"] == READY:
        head = "READY to finish the last deploy"
    out = [f"{head}: {what}, deployed {v['deployed'][:12]}. " + (f"The last deploy left {len(v['services'])} service(s) behind." if behind
                                                                 else f"{len(v['services'])} service(s) would be deployed.")]
    if v["blockers"]:
        out += ["Before they can start:" if behind else "Before the pull:", listed(v["blockers"])]
    if behind:
        out.append(behind)
    if v["held"]:
        out.append("Skipped because of these: " + ", ".join(sorted(v["held"])))
    out += [f"Not checked: {u}" for u in v["unknown"]]
    if v["already_on_main"]:
        out += ["Already on main, not from this pull request (it still stops the pull):", listed(v["already_on_main"])]
    if v.get("same_version"):
        out.append("Live from this version of their file: " + ", ".join(v["same_version"]))
    if v.get("owed"):
        out += ["Owed since before the last deploy (it stops no service):", listed(v["owed"])]
    if v.get("left_scan"):
        out.append(v["left_scan"])
    if v.get("left_over"):
        out.append(left_text(v["left_over"]))
    if v["pull_does"]:
        out += ["That run does these by itself:" if behind else "The pull does these by itself:", *[f"  {p}" for p in v["pull_does"]]]
    out += [f"Note: {n}" for n in v["notes"]]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", default="", help="a pull request number: check it merged into the newest main")
    ap.add_argument("--head", default="", help="the commit to merge (default: what GitHub says the PR's head is)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="do not reuse a READY answer")
    ap.add_argument("--limit", type=float, default=LIMIT_S, help=argparse.SUPPRESS)
    for hidden in ("--inside", "--code", "--primary", "--base", "--pending", "--only"):
        ap.add_argument(hidden, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.inside:
        found = look(Path(args.code), Path(args.inside), Path(args.primary), args.base, (args.pending or "").split(),
                     args.only.split() if args.only is not None else None, args.pr)
        print("\n" + json.dumps(found))
        return 0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(2))      # so the temporary checkout is removed
    head = args.head
    if args.pr and not head:
        sys.path.insert(0, str(ROOT / "scripts"))
        import orion_session_thread_lib as lib
        pr = lib.pr_info(args.pr, cwd=ROOT) or {}
        head = str(pr.get("headRefOid") or "")
        if pr.get("isCrossRepository"):
            print(f"COULD NOT CHECK: PR #{args.pr} comes from a fork. It is checked by hand: a stranger's files are not read next to the live settings.")
            return 2
        if not head:
            print(f"COULD NOT CHECK: GitHub did not give the head of PR #{args.pr}")
            return 2
    v = check(args.pr, head, fresh=args.fresh, limit=args.limit)
    print(json.dumps(v, indent=1) if args.json else text(v))
    return EXIT[v["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
