## Why this exists

The shelf command is on main, and a live dig still answers `unavailable` because the flag is off. The harness example is the contract for the process that runs the command, and it did not name the flag.

## The broader arc

The reference shelf in `docs/superpowers/specs/2026-11-29-reference-rag-for-research-organs-design.md`. Juniper and Orion search documents she puts in one directory, from a dig, a curiosity run, or a chat turn. A hit is a document, not a memory.

## What came before

PR #4027 put the design and the dig command on main. PR #4710 added the Postgres copy and the read receipts. This turns the harness example on and points it at a directory the chat container can already read.

## Related tickets

The live shelf still has no tables, no grant, and no writer role, so the copy cannot land yet. That is issue #4732.

Four receipt bugs were left until the turn-on decision. The decision is now on. The bugs are still open. That is issue #4733.

The store is Postgres, not a second Chroma. That is issue #4251, closed.

The caller is the one dig command. That is issue #4252, closed.

## What this changes

After the harness container reloads its env, `python -P -m orion.dig library` reads `/mnt/orion-fcc/reference-library` instead of returning `unavailable`. An empty directory lists zero documents.

## What this does not do

It does not add books. It does not set a database password. Search works without one. The copy and the receipts stay "not stored" until a writer role exists that is not `orion_readonly` and not the database superuser. The directory sits on the writable FCC mount, so a turn can also place a file there.

## Summary

- `REFERENCE_LIBRARY_ENABLED=1` in the harness example.
- `REFERENCE_LIBRARY_ROOT=/mnt/orion-fcc/reference-library`.
- `REFERENCE_LIBRARY_DSN` is present and empty.
- The spec's off-switch section matches that.
- A test fails if the example goes back to off.

## Outcome moved

A chat turn that runs the library command can see the shelf directory. Before this, the same command stopped at the off switch.

## Current architecture

The shelf code reads `REFERENCE_LIBRARY_ENABLED` from the process environment. Unset means off. Chat and curiosity run dig inside `orion-harness-governor`, whose env file is `services/orion-harness-governor/.env`. That container already mounts `/mnt/orion-fcc`.

## Architecture touched

Harness governor env contract. The shelf spec. No bus channel, no schema, no new service.

## Files changed

- `services/orion-harness-governor/.env_example`: the three shelf keys, flag on.
- `services/orion-harness-governor/tests/test_reference_library_env.py`: locks those values.
- `docs/superpowers/specs/2026-11-29-reference-rag-for-research-organs-design.md`: the directory is chosen, and the example ships the flag on.
- `docs/superpowers/pr-reports/2026-12-08-reference-library-live.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the example value of the shelf flag, from absent to on. The code default when the key is absent stays off.
- Compatibility notes: a container that does not reload env still sees the old off state.

## Env/config changes

- Added keys: `REFERENCE_LIBRARY_ENABLED`, `REFERENCE_LIBRARY_ROOT`, `REFERENCE_LIBRARY_DSN` on `orion-harness-governor`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-harness-governor`, after this commit
- skipped keys requiring operator action: `REFERENCE_LIBRARY_DSN` stays empty on purpose

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-reference-library-live \
  /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-harness-governor/tests/test_reference_library_env.py -q
1 passed
```

## Evals run

```text
No eval harness for an env-example value. The shelf command tests already live on main (PR #4027, PR #4710).
```

## Docker/build/smoke checks

```text
No image change. The live flip recreates orion-harness-governor so it reloads .env. Recorded in Restart required.
```

## Review findings fixed

- Finding: none in this diff. The author read the example, the spec, and the shelf gate. A second reviewer was not run. The patch is the three keys, the spec sentences, and one assertion.
- Fix: none
- Evidence: `test_reference_library_example_is_on` passed.

## Restart required

```bash
cd /mnt/scripts/Orion-Sapienform
scripts/safe_docker_build.sh orion-harness-governor up -d --force-recreate
```

## Keep-up changes after Orion's review

- The receipt word no longer says `stored` when nothing was written. A list, a miss, or the off switch now saves `nothing_to_store`. A hit with an empty `REFERENCE_LIBRARY_DSN` saves `not_connected`. Only committed rows say `stored`. This is item 1 of issue #4733.
- A search with no hits now prints the shelf size: `no hits in N document(s)`, or `The shelf is empty: 0 document(s)`. The payload carries `shelf_documents`.
- The root guard now also blocks the repo mounts the harness uses (`/repo`, `/mnt/scripts/Orion-Sapienform`, the sandbox clone `/mnt/orion-fcc/repo`). In the container the code is a copy at `/app`, so the old guard blocked only `/app`. The guard lives in `orion/reference_library/shelf.py` (`shelf_forbidden`), so the dig command and the ingest command use the same list.

## Review findings fixed

- Finding (review subagent on the keep-up commit): the ingest command `python -m orion.reference_library` still used the old guard.
  - Fix: both callers use `shelf_forbidden`.
  - Evidence: 56 passed (`orion/dig/tests/test_library_cmd.py`, `orion/reference_library/tests`, `orion/dig/tests/test_dig.py`, the env test).
- Minor, not changed: on the host the guard list holds every sibling worktree under `/mnt/scripts` (about 280 paths), so each shelf file is checked about 280 times. The container does not mount `/mnt/scripts`, so live dig is unaffected.
- Tests: `orion/dig/tests/test_library_cmd.py` checks the saved result file in the live state (flag on, empty shelf, empty DSN), the `not_connected` path, and the guard list. 31 passed with `orion/reference_library/tests`.

## Risks / concerns

- Severity: low
- Concern: recreating the harness drains an in-flight chat turn. The shelf directory is writable by that same container (issue #4756, waits on Juniper). One refused file takes the whole shelf offline, and files carry no owner (issue #4761, opened). Receipt items 2-4 of issue #4733 stay open. The Postgres copy is not live until a writer DSN exists (issue #4732, waits on Juniper).
- Mitigation: the off switch remains `REFERENCE_LIBRARY_ENABLED=0`. No superuser DSN was written into the harness env.

## PR link

Draft pull request opened with this change.
