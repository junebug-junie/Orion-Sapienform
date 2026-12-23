"""Decide whether a deploy may bring a service up on its limited Postgres role.

scripts/safe_docker_build.sh runs this before compose. A refusal leaves the
running container up, because compose has not started.

The migration gate cannot do this job. It only reads services/orion-sql-db/*.sql,
and CREATE ROLE is not a table, column, index, or sequence it can see. A
REQUIRED-BY header on scripts/sql/*_create_role_*.sql would not hold ``up``.
The role file is a hand-applied production write, so post-pull auto-apply must not run it. A pull does
grant single missing rights to a service login that exists: scripts/apply_service_grants.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from orion.postgres.dsn import require_nonempty
from orion.postgres.role_sql import grants_only_command


@dataclass(frozen=True)
class Verdict:
    code: int
    line: str


def role_sql_files(repo: Path, role: str) -> list[Path]:
    folder = repo / "scripts" / "sql"
    if not folder.is_dir() or not role:
        return []
    return sorted(folder.glob(f"*_create_role_{role}.sql"))


def env_value(text: str | None, key: str) -> str | None:
    if not text:
        return None
    prefix = f"{key}="
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if not line.startswith(prefix):
            continue
        value = line[len(prefix):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        return value
    return None


def dedicated_dsn_key(entry: dict) -> str | None:
    for key in entry.get("dsn_env_keys") or []:
        if key != "POSTGRES_URI":
            return str(key)
    return None


def _stay_up(service: str) -> str:
    return (
        f"Compose has not run, so a running {service} container stays up. "
        "Override for one command: ORION_ALLOW_ROLE_NOT_READY=1."
    )


def password_verdict(service: str, entry: dict | None, role_files: list[Path],
                     env_text: str | None) -> Verdict | None:
    """Skip, refuse, or None when the DSN names the role with a password and pg_roles still has to be read.

    The line never contains the URL, the password, or the user name it found.
    """
    tag = f"role gate [{service}]"
    if not entry or not role_files:
        return Verdict(0, f"{tag}: no hand-applied role file; nothing to check")
    role = str(entry.get("current_role") or "")
    key = dedicated_dsn_key(entry)
    if not key:
        return Verdict(1, f"{tag}: no DSN key besides POSTGRES_URI. {_stay_up(service)}")
    try:
        require_nonempty(env_value(env_text, key) or "", key, role or entry.get("role") or "role")
    except ValueError as exc:
        names = ", ".join(f"scripts/sql/{path.name}" for path in role_files)
        return Verdict(
            1,
            f"{tag}: {exc}. Write the password into services/{service}/.env, apply {names}, "
            f"then deploy. {_stay_up(service)}",
        )
    # Every later check reads the role from the database. They say nothing about a service that logs in as another.
    user = unquote(urlsplit(env_value(env_text, key) or "").username or "")
    if user != role:
        return Verdict(
            1,
            f"{tag}: {key} in services/{service}/.env does not log in as {role}. "
            f"Put {role} and its password in it, then deploy. {_stay_up(service)}",
        )
    return None


def role_present_verdict(service: str, role: str, role_files: list[Path], can_login: bool | None) -> Verdict:
    """can_login is pg_roles.rolcanlogin, or None when there is no such role."""
    tag = f"role gate [{service}]"
    names = ", ".join(f"scripts/sql/{path.name}" for path in role_files)
    if can_login:
        return Verdict(0, f"{tag}: {role} can log in and the DSN has a password")
    if can_login is False:
        return Verdict(
            1,
            f"{tag}: {role} exists and its login is switched off (NOLOGIN). Find out who switched it off and why. "
            f"Command 2 in the header of {names} switches it on again. {_stay_up(service)}",
        )
    return Verdict(
        1,
        f"{tag}: {role} is not in pg_roles. Apply {names} with a password (command 2 in its header). {_stay_up(service)}",
    )


def grants_verdict(service: str, role: str, role_files: list[Path], missing: list[str], checked: int) -> Verdict:
    """Refuse `up` when the live role lacks a privilege the registry lists for this service (issue #5057)."""
    tag = f"role gate [{service}]"
    if not missing:
        return Verdict(0, f"{tag}: {role} holds all {checked} privileges the registry lists")
    commands = "\n".join(f"  {grants_only_command(f'scripts/sql/{path.name}')}" for path in role_files)
    return Verdict(
        1,
        f"{tag}: {role} is missing {len(missing)} of {checked} privileges:\n"
        + "\n".join(f"  {line}" for line in missing)
        + "\nA pull grants these by itself (scripts/apply_service_grants.py); its SERVICE_GRANTS line says why it did not. "
        "By hand, after Juniper's yes, on the database host, from the primary checkout root "
        "(Orion's own container may not exec into the database). This sends no password "
        f"and changes none:\n{commands}\n{_stay_up(service)}",
    )


# Services whose boot trusts checkpoint_migrations max(v) against PINNED_CHECKPOINT_LATEST.
CHECKPOINT_SCHEMA = {
    "orion-durable-runs": "public",
    "orion-gpu-pool": "gpu_pool",
}


def ledger_verdict(service: str, *, present: bool, version: int | None, latest: int) -> Verdict | None:
    """Refuse `up` when the live ledger is not the pin this checkout will boot with.

    None when this service has no checkpoint ledger. The comparison is the same
    decide() boot uses, so a bump refuses before compose instead of after the
    old container is gone.
    """
    schema = CHECKPOINT_SCHEMA.get(service)
    if schema is None:
        return None
    from orion.postgres.checkpoint_setup import decide

    decision = decide(present, version, latest)
    tag = f"role gate [{service}]"
    if decision == "skip":
        return Verdict(0, f"{tag}: {schema}.checkpoint_migrations is {version}, pin is {latest}")
    return Verdict(
        1,
        f"{tag}: checkpoint ledger {schema} is {decision} "
        f"(version {version}, this checkout's pin is {latest}). "
        f"Apply LangGraph's checkpoint migrations as postgres, then deploy. {_stay_up(service)}",
    )


def read_probe_verdict(service: str, role: str, failures: list[str], probed: int) -> Verdict:
    """Refuse when the service role itself cannot SELECT from a registry relation (issue #5573)."""
    tag = f"role gate [{service}]"
    if not failures:
        return Verdict(0, f"{tag}: {role} read probe passed on all {probed} SELECT relations")
    return Verdict(
        1,
        f"{tag}: {role} read probe failed on {len(failures)} of {probed} SELECT relations:\n"
        + "\n".join(f"  {line}" for line in failures)
        + f"\n{_stay_up(service)}",
    )


def unknown_verdict(service: str, reason: str) -> Verdict:
    return Verdict(
        2,
        f"role gate [{service}]: UNKNOWN -- cannot read the live role ({reason}). "
        f"No answer is not ready. {_stay_up(service)}",
    )
