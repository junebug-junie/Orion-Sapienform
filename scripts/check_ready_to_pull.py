#!/usr/bin/env python3
"""If Juniper pulls now, does every service deploy? Read-only: it changes nothing in the database or in any .env.

  python3 scripts/check_ready_to_pull.py             # everything merged and not deployed yet
  python3 scripts/check_ready_to_pull.py --pr 5950   # that pull request, merged into the newest main
  ... --json                                         # the same answer for a program

Why: git pull on the primary checkout deploys. It applies additive migrations and plain service grants by itself. It
cannot create a login, set a password in a live .env, or apply a view for Orion's read login. A service that needs one
of those is refused, and so are the services that start after it.

How: it makes a temporary tree of what the pull would check out, links the live .env files in, and asks the repo's own
planner and deploy gates of THAT tree (rebuild_affected_services, apply_post_pull_migrations, apply_service_grants,
check_service_role_ready, check_env_template_parity, check_service_hostname_refs). No rule is copied here.

Two answers of its own:
  - a right on a table that an unapplied migration makes is not a blocker when the pull applies that migration;
  - a view that is live from another version of its file is a blocker (orion_read_grant_applied holds the version).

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


# ---- inside the temporary tree: every import below is that tree's own code

def look(tree: Path, primary: Path, base: str, pending: list[str], only: list[str] | None, pr: str) -> dict:
    """What stands in the way of deploying this tree. {services, blockers, unknown, pull_does, notes}"""
    sys.path[:0] = [str(tree), str(tree / "scripts")]
    import apply_post_pull_migrations as migrate
    import apply_service_grants as grants
    import check_env_template_parity as parity
    import check_service_hostname_refs as hosts
    import check_service_role_ready as gate
    import rebuild_affected_services as planner
    import yaml

    drift = migrate.drift
    blockers: list[dict] = []
    unknown: list[str] = []
    pull_does: list[str] = []
    notes: list[str] = []

    def block(service: str, name: str, what: str, *fix: str) -> None:
        blockers.append({"id": f"{service}:{name}", "service": service, "what": what, "fix": [f for f in fix if f]})

    changed = planner.changed_files(tree, base)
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
    for service in services:
        for name, check, argv in (("env", parity, [service]), ("host-name", hosts, ["--include-live-env", "--service", service])):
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
            if name not in would and name not in stuck and re.match(r"NOT auto-applied|HELD|-- DESTRUCTIVE file: operator|UNVERIFIABLE", said):
                notes.append(f"the pull will not apply {name}, and no planned service is refused for it: {said}")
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
    try:
        applied: dict[str, str] | None = None
        if conn is not None:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.orion_read_grant_applied') IS NOT NULL")
                if cur.fetchone()[0]:
                    cur.execute("SELECT DISTINCT ON (grant_file) grant_file, file_blob FROM orion_read_grant_applied "
                                "ORDER BY grant_file, applied_at DESC")
                    applied = dict(cur.fetchall())
        for service in services:
            entry = (reg.get("services") or {}).get(service) or {}
            role = str(entry.get("current_role") or "")
            role_files = gate.role_sql_files(tree, role)
            env_file = tree / "services" / service / ".env"
            env_text = env_file.read_text(encoding="utf-8", errors="replace") if env_file.is_file() else None
            live_env, clean = primary / "services" / service / ".env", True
            early = gate.password_verdict(service, entry, role_files, env_text)
            if early is not None and early.code == 0:
                continue                                   # no role file: the gate does not check it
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
                    if applied.get(rel) != blob:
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
    finally:
        if conn is not None:
            conn.close()

    order = (yaml.safe_load((tree / "scripts" / "service_rebuild_paths.yaml").read_text(encoding="utf-8")) or {}).get("start_before") or {}
    down = sorted({b["service"] for b in blockers})
    held = {s: why for s in services if s not in down for why in [planner.blocked_by_predecessor(s, down, order, services)] if why}
    return {"services": services, "blockers": blockers, "unknown": unknown, "pull_does": pull_does, "notes": notes, "held": held}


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


def in_tree(primary: Path, commit: str, args: list[str], deadline: float) -> dict:
    """look() on a temporary checkout of commit, in its own process so that it imports that tree's code."""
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
        for env in [primary / ".env", *(primary / "services").glob("*/.env")]:
            link = tree / env.relative_to(primary)
            if link.parent.is_dir() and not link.exists():
                link.symlink_to(env)
        venv = primary / ".venv" / "bin" / "python"         # it has psycopg2, the system python has not
        env = {k: v for k, v in os.environ.items() if not k.startswith("ORION_ALLOW_") and k != "PYTHONPATH"}
        r = subprocess.run([str(venv) if venv.exists() else sys.executable, "-B", str(HERE), "--inside", str(tree),
                            "--primary", str(primary), *args], cwd=tree, env=env, capture_output=True, text=True,
                           timeout=max(1, deadline - time.monotonic()))
        last = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode or not last.startswith("{"):
            raise RuntimeError(" ".join((r.stderr.strip().splitlines() or ["the check printed nothing"])[-1].split())[:300])
        return json.loads(last)
    finally:
        git(primary, "worktree", "remove", "--force", str(tree), timeout=10)
        shutil.rmtree(folder, ignore_errors=True)            # it does not follow the .env links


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
           "blockers": [], "already_on_main": [], "unknown": [], "pull_does": [], "notes": [], "held": {}, "seconds": 0.0}

    def done() -> dict:
        out["seconds"] = round(limit - (deadline - time.monotonic()), 1)
        out["verdict"] = BLOCKED if out["blockers"] else UNKNOWN if out["unknown"] else READY
        save(verdict_file(pr), out)
        return out

    if git(primary, "fetch", "-q", "--no-write-fetch-head", "origin", "main", timeout=left()) is None:
        out["unknown"].append("origin/main could not be fetched")
        return done()
    main_sha = out["main"] = git(primary, "rev-parse", "origin/main") or ""
    base, pending = deployed(primary)
    out["deployed"] = base
    key = [main_sha, head, base, pending]
    out["key"] = key
    state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(state_dir() / "check.lock", "w", encoding="utf-8") as lock:
        while True:                                          # one run at a time; the next one reads its answer
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline - 60:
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
        if target == base and not pending:
            return done()                                    # nothing waits for a deploy
        args = ["--base", base, "--pending", " ".join(pending), *(["--pr", pr] if pr else [])]
        try:
            found = in_tree(primary, target, args, deadline)
            for k in ("services", "unknown", "pull_does", "notes", "held"):
                out[k] = found[k]
            blockers = found["blockers"]
            # "orion-x: ..." could not be checked for one service. The others (no database) hold for every service.
            unsure = {u: u.split(":")[0] for u in out["unknown"] if u.split(":")[0] in found["services"]}
            # The same services on main without this PR. What is wrong there in the same words is not this PR's doing. The
            # words count, not only the id: a list can miss one entry on main and two with this PR. A service that main
            # does not have is always this PR's.
            both = [s for s in sorted({*(b["service"] for b in blockers), *unsure.values()})
                    if git(primary, "cat-file", "-e", f"{main_sha}:services/{s}", timeout=left()) is not None]
            if head and both:
                on_main = in_tree(primary, main_sha, [*args, "--only", " ".join(both)], deadline)
                known = {(b["id"], b["what"]) for b in on_main["blockers"]}
                out["already_on_main"] = [b for b in blockers if (b["id"], b["what"]) in known]
                blockers = [b for b in blockers if (b["id"], b["what"]) not in known]
                same = [u for u in unsure if u in on_main["unknown"]]
                out["unknown"] = [u for u in out["unknown"] if u not in same]
                out["notes"] += [f"could not be checked, on main too: {u}" for u in same]
            out["blockers"] += blockers
        except (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError, KeyError) as exc:
            out["unknown"].append(f"the check did not finish: {' '.join(str(exc).split())[:300]}")
        return done()


def listed(blockers: list[dict]) -> str:
    who: dict[tuple, list[str]] = {}
    for b in blockers:                                       # one migration can stop four services: say it once
        who.setdefault((b["what"], tuple(b["fix"])), []).append(b["service"])
    return "\n".join(line for (what, fix), names in who.items()
                     for line in [f"- {', '.join(dict.fromkeys(names))}: {what}", *[f"    fix: {f}" for f in fix]])


def text(v: dict) -> str:
    what = f"PR #{v['pr']} at {v['head'][:12]}, merged into main {v['main'][:12]}" if v["pr"] else f"main {v['main'][:12]}"
    head = {READY: "READY to pull", BLOCKED: "BLOCKED", UNKNOWN: "COULD NOT CHECK"}[v["verdict"]]
    if v["verdict"] == READY and v["already_on_main"]:
        head = "ADDS NO BLOCKER, but main has one"
    out = [f"{head}: {what}, deployed {v['deployed'][:12]}. {len(v['services'])} service(s) would be deployed."]
    if v["blockers"]:
        out += ["Before the pull:", listed(v["blockers"])]
    if v["held"]:
        out.append("Skipped because of these: " + ", ".join(sorted(v["held"])))
    out += [f"Not checked: {u}" for u in v["unknown"]]
    if v["already_on_main"]:
        out += ["Already on main, not from this pull request (it still stops the pull):", listed(v["already_on_main"])]
    if v["pull_does"]:
        out += ["The pull does these by itself:", *[f"  {p}" for p in v["pull_does"]]]
    out += [f"Note: {n}" for n in v["notes"]]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", default="", help="a pull request number: check it merged into the newest main")
    ap.add_argument("--head", default="", help="the commit to merge (default: what GitHub says the PR's head is)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="do not reuse a READY answer")
    ap.add_argument("--limit", type=float, default=LIMIT_S, help=argparse.SUPPRESS)
    for hidden in ("--inside", "--primary", "--base", "--pending", "--only"):
        ap.add_argument(hidden, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.inside:
        found = look(Path(args.inside), Path(args.primary), args.base, (args.pending or "").split(),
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
            print(f"COULD NOT CHECK: PR #{args.pr} comes from a fork. The check runs the branch's own code, so it does not run a stranger's.")
            return 2
        if not head:
            print(f"COULD NOT CHECK: GitHub did not give the head of PR #{args.pr}")
            return 2
    v = check(args.pr, head, fresh=args.fresh, limit=args.limit)
    print(json.dumps(v, indent=1) if args.json else text(v))
    return EXIT[v["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
