## Why this exists

Orion's turns run as root on a read-only checkout, so a file mode does not hide `.env`. The governor bind-mounts that checkout at `/repo` and at `/mnt/scripts/Orion-Sapienform`, and a turn read Hub's `.env` from there.

## The broader arc

This follows the safe-sandbox design, `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`. Swing A took the Docker socket off the governor and sent every docker call through the door. This patch covers the checkout secret files that the read-only mounts still exposed inside the governor. Swing C and D1 in that spec are still open. Searched that spec and the open issue list. No public ticket exists for this hole, on purpose, because the repo is public.

## What came before

PR #4411 took the real Docker socket off the governor, so a turn's docker calls go through the door. This patch covers the files the turn can still open directly.

PR #4406 taught the door that a read-only checkout is an ordinary mount. Exec into a container that only bind-mounts the tree stays allowed. This patch does not change that rule.

PR #4495 kept durable-runs' whole checkout. That compose file says the `.env` files in the tree stay readable, including database URLs. This patch does not cover that container.

## Related tickets

No public ticket. Filing one would put the hole in the public repo. This pull request does not close an issue.

## What this changes

After the governor is recreated through `scripts/safe_docker_build.sh`, a read of a checkout `.env` or `.env.*` inside that container returns an empty file. `.env_example` stays readable. `~/.fcc/.env` stays readable. The documented restart command uses the same wrapper, so following the README applies the cover.

## What this does not do

It does not hide those files from `orion-mind`, `orion-athena-durable-runs`, or `orion-athena-cocreation-signals`. The door still allows the governor to `docker exec` into all three, and each bind-mounts the checkout read-only. `orion-analytics-lightdash` can still see one secret file on its dbt mount. The governor process still has `ORION_GITHUB_TOKEN`. A secret file added after the container is created stays visible until the next create. This is not deployed. The live governor was not recreated.

## Summary

- The deploy wrapper writes a gitignored compose override that bind-mounts one empty file over every checkout `.env` and `.env.*`, on both governor mount points.
- Root cannot drop those mounts. The override adds no capability.
- `.env_example` and `~/.fcc/.env` are left alone.
- The governor README restart and config snippets now call `scripts/safe_docker_build.sh`, because raw `docker compose` recreates the container without the cover.

## Outcome moved

A turn that opens a checkout secret file inside the governor gets an empty file instead of the bytes. The same turn can still read those bytes through the door, in the three containers named above.

## Current architecture

The governor mounts the primary checkout read-only at two paths. Turns are root, with full Bash, and `DOCKER_HOST` points at the door. Compose injects the governor's own environment from the host file. Curiosity credentials come from `~/.fcc/.env`, which is a separate mount. Other organs mount the same checkout and are not covered.

## Architecture touched

`scripts/safe_docker_build.sh` for `orion-harness-governor` only. A generated `services/orion-harness-governor/docker-compose.secret-mounts.yml` (gitignored) is passed as a second compose file at create time. No bus channel, schema, or model call changes.

## Files changed

- `scripts/harness_secret_mounts.py`: walks the checkout and writes the override.
- `scripts/safe_docker_build.sh`: runs that walk for the governor and adds the override.
- `services/orion-harness-governor/docker-compose.yml`: says the cover exists.
- `services/orion-harness-governor/README.md`: restart and config go through the wrapper.
- `.gitignore`: ignores the generated override.
- `tests/scripts/test_harness_secret_mounts.py`: name rules, the walk, the wrapper, and the README commands.
- `docs/superpowers/pr-reports/2026-12-18-harness-secret-mounts-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a read of a covered path inside the recreated governor returns empty bytes, not the file contents and not a missing file.
- Compatibility notes: `load_dotenv` on a covered path succeeds and sets nothing. Process environment still wins when a key is already set.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: skipped, no key change
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONDONTWRITEBYTECODE=1 /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/scripts/test_harness_secret_mounts.py -q --tb=line -p no:cacheprovider
12 passed in 1.75s
```

## Evals run

```text
No eval harness for this cover.
```

## Docker/build/smoke checks

```text
A throwaway container from orion-harness-governor-harness-governor, with 213 files and 426 mounts, read the covered paths as empty on both checkout mounts. .env_example and /root/.fcc/.env still returned bytes. A write returned EROFS. umount failed. CapEff did not include CAP_SYS_ADMIN. The live governor was not recreated.
```

## Review findings fixed

- Finding: the README restart block and the local config block used raw `docker compose`, which recreates the governor without the cover.
  - Fix: both snippets now call `scripts/safe_docker_build.sh orion-harness-governor`.
  - Evidence: `test_compose_and_wrapper_name_the_cover` asserts both command lines.

Left unfixed, none of them true of the 213 live paths: a `$` in a relative path is still interpolated by Compose; a secret path that is a symlink to `~/.fcc/.env` would hide that file; the agent-board line can be written before a cover refusal; a crash can leave `docker-compose.secret-mounts.yml.tmp` untracked. The door bypass through mind, durable-runs, and cocreation-signals is outside this patch.

## Restart required

```text
Not in this pull request. After merge, a pull on the primary checkout restarts orion-harness-governor through the post-pull rebuild. That cuts in-flight turns. The governor is down for about 30 seconds plus startup. That pull needs its own yes.
```

## Risks / concerns

- Severity: high
- Concern: the cover is the governor only. A turn can still `docker exec` into mind, durable-runs, and cocreation-signals and read every checkout secret file. The door allows it. durable-runs documents the readable files on purpose (PR #4495).
- Mitigation: this pull request says so. Covering those containers is a separate decision.

- Severity: low
- Concern: the next governor recreate, even for an unrelated commit, applies this cover and stops turns.
- Mitigation: the restart note above. Do not pull until Juniper says yes to that deploy.

## PR link

<link>
