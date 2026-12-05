## Summary

- Cut vision-retina and Hub code/template mounts to `:ro` so live writable code binds leave the census.
- Marked the intentional keepers in `host_reach.yaml` as decided (cages, sockets, data dirs, camera/pulse, zwave stick).
- Added `hand_started:` registry keys for host containers outside Orion compose; CI no longer treats them as compose-stale.
- Lowered `unreviewed_ceiling` to 23 (matches remaining unreviewed, none of which are on the live red panel after cut+decide).

## Outcome moved

Host-reach red queue for vision/hub writable code and known keepers clears once vision-retina + hub redeploy; registry + gate match the live census shape instead of an unbounded decide backlog.

## Current architecture

D3 (PR #4432) censuses Docker host reach hourly into SQL + Hub. Hub paints red for missing/unreviewed registry rows. Writable code binds on vision/hub were still live `:rw`. Keepers were still `unreviewed`. Non-compose containers (zwave) had no registry shape that CI accepted.

## Architecture touched

- Compose least-privilege (vision-retina, hub)
- `config/integration/host_reach.yaml` decide/cut queue
- `scripts/check_host_reach.py` hand_started exemption
- Gate unit test for hand_started

## Files changed

- `services/orion-vision-retina/docker-compose.yml`: app + orion package mounts `:ro` (issue #4200 for retina)
- `services/orion-hub/docker-compose.yml`: templates/static `:ro`
- `config/integration/host_reach.yaml`: drop cut rows; decide keepers; hand_started zwave; ceiling 23
- `scripts/check_host_reach.py`: skip compose-stale for `hand_started:` keys
- `tests/test_check_host_reach.py`: hand_started not-stale regression
- `docs/pr-reports/2026-12-05-host-reach-clear-queue.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none at bus/schema; registry status only
- Compatibility notes: live census still needs vision+hub redeploy for `:ro` to clear writable rows

## Env/config changes

- Added keys: none
- Removed keys: none
- Changed keys: none
- `.env_example` sync: not required

## Tests run

```text
python3 scripts/check_host_reach.py
# check_host_reach: ok (136 compose services, 32 reach the host, all registered; ...)

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_check_host_reach.py -q
# 32 passed
```

## Evals run

```text
No eval harness for host_reach gate; gate tests cover the seam.
```

## Docker/build/smoke checks

```text
Compose YAML edited only; full image rebuild deferred to deploy from primary main after merge.
```

## Review findings fixed

- Finding: n/a pre-PR (local gate + unit green)
  - Fix: n/a
  - Evidence: check_host_reach ok; 32 pytest passed

## Restart required

After merge, from primary `main` synced with `origin/main`:

```bash
# rebuild + up vision-retina and hub so :ro mounts take effect
scripts/safe_docker_build.sh orion-vision-retina up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
# door remounts registry via host bind; next hourly census (or restart door) refreshes Hub panel
```

Do not run these from a worktree. Print-only until Juniper deploys.

## Risks / concerns

- Severity: low
- Concern: Until vision+hub redeploy, live census still shows old writable rows; Hub may stay red for those until compose remount.
- Mitigation: redeploy commands above; then wait one census tick or restart door.
- Issues: comments issue #4200 (retina `:ro`); remaining 23 unreviewed are off the live red panel (analytics/lanes/etc.) — Swing B later.
- Opened: none this PR
- Closed: none yet (issue #4200 closes after live verify of `:ro`)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4436
