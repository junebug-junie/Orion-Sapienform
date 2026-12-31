# Env and config

Env parity is non-negotiable.

If you add, remove, rename, or change the meaning of any env key, update every relevant config surface in the same changeset.

Usually check:

```text
services/<service_name>/.env_example
services/<service_name>/.env
services/<service_name>/settings.py
services/<service_name>/docker-compose.yml
services/<service_name>/requirements.txt
services/<service_name>/README.md
```

The checked-in `.env_example` is the operator contract.

The local `.env` is gitignored but must be kept in sync for Juniper’s machine.

Rules:

1. Never commit `.env`.
2. Never put secrets in `.env_example`.
3. Use empty or safe placeholders for secrets.
4. Keep comments in sync when they document behavior.
5. If `.env_example` changes, local `.env` must receive the same key change before the task is called ready.

After changing any `.env_example`, run from repo root:

```bash
python3 scripts/sync_local_env_from_example.py --all-keys <service>   # adds missing keys (backup first)
python3 scripts/sync_local_env_from_example.py --check                # must exit 0 (or: make env-check)
python3 scripts/sync_local_env_from_example.py --force-keys KEY <service>   # only to replace a live value
```

Known skip-list keys that may require manual operator handling:

```text
PUBLISH_CORTEX_EXEC_GRAMMAR
```

If a key is skipped, report it explicitly.

Before commit, verify `.env` is ignored:

```bash
git check-ignore services/*/.env
git status --short
```

If `git status` shows `.env` staged or unstaged as a tracked file, stop and fix that before proceeding.

## What the sync script does and does not do

- It writes the **primary checkout's** `.env`, even when you run it from a worktree.
- `--all-keys <service>` adds missing keys. `--check` must exit 0 before `gh pr create` or `gh pr ready`.
- To change a live value, name it: `--force-keys KEY <service>`, from a branch that contains `origin/main`. A key your branch did not change also needs `--allow-untouched`, which is logged.
- It never writes `ORION_BUS_URL`. Set that by hand to `redis://<tailscale-node-ip>:6379/0`, never `bus-core`, `redis` or the compose default. If you are not sure of the IP, ask.
- It does not reach another host. A service on circe reads circe's `.env`.

## Traps

- **A key can pass every check and never reach the container.** If compose lists its environment by name, add the key there. Then look inside the container.
- **Never copy a whole `.env` between hosts.** It carries the host's identity.
- **`.env_example` holds the value we really run,** not a commented-out option.
- **`x or DEFAULT` turns a configured 0 into the default.**
