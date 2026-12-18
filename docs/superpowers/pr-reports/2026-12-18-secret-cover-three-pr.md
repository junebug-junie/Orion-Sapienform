## Why this exists

A turn can still read checkout secret files. The governor cover is live, and the door still allows exec into mind, durable-runs, and cocreation-signals, which bind that same checkout.

## The broader arc

This follows the safe-sandbox design, `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`. Swing A took the Docker socket off the governor. PR #5394 covered the secret files inside the governor. This patch covers the same files on the three other containers a turn can exec into. Swing C and D1 in that spec are still open.

## What came before

PR #5394 lays an empty file over every checkout `.env` and `.env.*` inside the governor. This patch uses that same generator for the three containers the door can still exec into.

PR #4495 kept durable-runs' whole checkout so the atlas can read the tree. This patch keeps that mount and covers only the secret files on it.

PR #4406 taught the door that a read-only checkout is an ordinary mount. Exec stays allowed. This patch does not change that rule.

## Related tickets

A turn stops reading checkout secrets through mind, durable-runs, and cocreation-signals by the same empty-file cover, once those containers are recreated. issue #5403.

Voice and tone measurements inside a turn no longer see `ORION_READONLY_PG_DSN`, because that URL lived in the checkout `.env`. That call is separate. issue #5436.

The governor cover was confirmed on the running container and that check is closed. issue #5404.

## What this changes

After each of those three containers is recreated through `scripts/safe_docker_build.sh`, a read of a checkout `.env` or `.env.*` inside that container returns empty. `.env_example` stays readable. Mind covers both checkout paths. Durable-runs covers only its checkout path. Cocreation-signals covers only `/repo`.

## What this does not do

It does not recreate the containers. Until that recreate, the running containers still show the files. It does not cover mesh-guardian or the gpu lane, because they read `services/*/.env` to run compose. It does not hide process environment, so `printenv` still shows a service's own secrets. It does not hide `~/.fcc/.env`. It does not cover durable-runs' `/mnt/orion-fcc/repo` mount. A secret file added after create stays visible until the next create. This is not verified on the running system.

## Summary

- The secret-file generator takes a service and covers only the checkout paths that service mounts.
- `scripts/safe_docker_build.sh` passes the override for the governor, mind, durable-runs, and cocreation-signals, and checks the cover after `up`.
- Cocreation-signals refuses to start through the wrapper when its host checkout path is unset.
- Compose comments record the cover. The governor README names the three extra services.

## Outcome moved

A turn's exec into mind, durable-runs, or cocreation-signals no longer returns checkout secret files, after those containers are recreated.

## Current architecture

The governor already bind-mounts an empty file over each checkout secret path. Mind bind-mounts the checkout at `/repo` and at `/mnt/scripts/Orion-Sapienform`. Durable-runs bind-mounts it at `ORION_DIG_NOW_ROOT` (default `/mnt/scripts/Orion-Sapienform`). Cocreation-signals bind-mounts it at `COCREATION_SIGNALS_REPO_PATH` (default `/repo`). The door allows exec into all three. Their own settings come from process env and `/app`, not from those checkout files.

## Architecture touched

`scripts/harness_secret_mounts.py`, `scripts/safe_docker_build.sh`, and the compose files for mind, durable-runs, and cocreation-signals. No bus channel, schema, or new env key.

## Files changed

- `scripts/harness_secret_mounts.py`: per-service checkout paths, and a header the post-up check reads.
- `scripts/safe_docker_build.sh`: generate and check the cover for the four services.
- `services/orion-mind/docker-compose.yml`: comment that the cover is applied at create.
- `services/orion-durable-runs/docker-compose.yml`: the old sentence that said the `.env` files stay readable is replaced by the cover.
- `services/orion-cocreation-signals/docker-compose.yml`: comment that the cover is applied at create.
- `services/orion-harness-governor/README.md`: names the three extra services, and the two that stay uncovered.
- `tests/scripts/test_harness_secret_mounts.py`: the three services, the one-root check, and the missing host path.
- `docs/superpowers/pr-reports/2026-12-18-secret-cover-three-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: checkout `.env` reads inside the three containers return empty after recreate
- Compatibility notes: raw `docker compose up` still skips the cover

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not required, no example key changed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/scripts/test_harness_secret_mounts.py -q --tb=short -p no:cacheprovider
24 passed in 4.36s
```

## Evals run

```text
No eval. This changes compose mounts, not a model or a scorer.
```

## Review findings fixed

The code review found no material findings. Accepted leftover: each service's own secrets stay in its process environment, so `printenv` inside the container still shows them.

Orion's third round: the README said `/proc/mounts` lists the blank file. On the live governor that search is empty; the disk name is on that line, and `/proc/1/mountinfo` plus `docker inspect` `Mounts.Source` are what name the blank file. The README now says that, and names one mount per service so a missing path is not read as a zero.

## Deploy note

Do not recreate from this branch. Live `up` runs from primary main after merge. The recreate cuts mind, durable-runs, and cocreation-signals for about 30 seconds plus startup, and needs its own yes.
