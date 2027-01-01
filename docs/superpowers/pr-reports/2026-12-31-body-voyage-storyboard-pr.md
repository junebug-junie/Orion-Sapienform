# fix(body): Inner Sky Body frames match the storyboard, and the ticker can see docker

## Why this exists

The Inner Sky Body tab already draws eight voyage frames, but the live pictures do not match the storyboard Juniper approved: labels run off the pane, Time titles sit under the 3D view, and the holder frame has no host. The holder is missing because the body-lens ticker in durable-runs cannot see `docker ps`. That container has no docker CLI, so the live cache still records `live:docker ps (this host)` as unread with `FileNotFoundError: docker`.

## The broader arc

This continues the 3D/4D body atlas visualizer designed in PR #5952 (`docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`) on the self-now ladder from PR #2888. The tab itself shipped in PR #5991. This patch is the visual match plus the missing placement read.

## What came before

- PR #5952 designed the eight lenses, the structure-only cache, and the rule that hosts never sit inside organs.
- PR #5991 shipped the Inner Sky Body tab, the durable-runs cache ticker, and `dig body lens`. Live Hub still runs that code until a later deploy.
- Orion's Docker door already filters Docker API calls for the harness governor. This patch lets durable-runs look, not exec.

## Related tickets

Juniper asked for a 3D/4D body visualizer with lenses over the body atlas; the design ticket is issue #4545. The implementation track then shipped the tab. This pull request follows that same ticket and closes none.

## What this changes

- The Body tab keeps labels inside the pane, including side and below labels, and draws Time cards under their SNAPSHOT / NOW titles.
- When placement is known, the holder frame draws `part:orion-gpu-pool` on a `host:athena` plinth with a `runs_on` edge. When placement is unread, it still draws only the holder.
- durable-runs joins `orion-door-net` and reads docker `info` and `ps` through Orion's Docker door. The door lets that caller look at those two paths and nothing else. The ticker first asks the door to inspect a name that cannot exist, and reads docker only when the door answers with the look-only refusal.

## What this does not do

- It does not deploy, restart, or change live Hub, durable-runs, or the Docker door. Live cache still cannot see docker. Live holder still has no host. That is UNVERIFIED on the running system until Juniper approves a deploy.
- It does not mount the docker socket into durable-runs, and it does not put docker in that image.
- It does not fake old storyboard ids. Live ids stay `part:`, `organ:`, `cap:`, `host:`, `flow:`.
- It does not let durable-runs exec, restart, inspect, or read logs through the door.
- It does not claim the live Body tab or the live cache already show the host plinth. That stays UNVERIFIED until Juniper approves a deploy.

## Summary

- Body renderer uses pane size, clamps labels to the painted box, and insets Time scissors below titles. Cache buster is `body-voyage.js?v=12`.
- Atlas docker reads fall back to `DOCKER_HOST` HTTP when the CLI is missing, and only for `info` and `ps`. Before those reads, the atlas probes inspect and continues only on the look-only refusal.
- Docker door gains look-only callers, default durable-runs, limited to `/info` and `/containers/json`.
- durable-runs compose joins the door network. Deploy order starts the door first. The probe is the code-level guard if that order is missed.
- Tests cover HTTP fallback, holder host presence, look-only fence, and renderer contract.

## Outcome moved

- Worktree preview of the eight frames uses live cache ids and the new renderer. Live Hub is unchanged.
- Host docker on athena listed 96 containers, including `orion-athena-gpu-pool`. A scratch voyage built from that host read drew the holder on `host:athena`. Live Hub voyage still has holder `part:orion-gpu-pool` only, because the live cache still cannot run `docker`.

## Current architecture

Hub reads `$BODY_LENS_CACHE_DIR/atlas_latest.json` written by `BodyLensCacheTicker`. The ticker rebuilds the atlas inside durable-runs. That container cannot run `docker`, so placement stays unread and the holder frame has no `runs_on`. The Body renderer already knew how to draw a host plinth when the payload had a host node.

## Architecture touched

- `orion/body_atlas/sources.py`: docker CLI, then HTTP fallback.
- `services/orion-docker-door`: look-only callers and path allowlist.
- `services/orion-durable-runs`: door network and `DOCKER_HOST`.
- `services/orion-hub/static`: Body renderer and Time card layout.
- `scripts/service_rebuild_paths.yaml`: door starts before durable-runs.

## Files changed

- `orion/body_atlas/sources.py`: HTTP `info`/`ps` when docker CLI is missing, after a look-only inspect probe.
- `orion/body_atlas/tests/test_sources.py`, `test_voyage.py`: fallback, refuse other verbs, holder host.
- `orion/body_atlas/README.md`: document the HTTP fallback.
- `services/orion-docker-door/app/door.py`: look-only callers, `/info` and `/containers/json` only.
- `services/orion-docker-door/docker-compose.yml`, `.env_example`, `README.md`: allow durable-runs as look-only.
- `services/orion-docker-door/tests/test_door.py`, `test_door_wall.py`: look-only and no socket.
- `services/orion-durable-runs/docker-compose.yml`, `.env_example`, `README.md`: door network and `DOCKER_HOST`.
- `services/orion-hub/static/js/body-voyage.js`, `inner-sky.html`: pane size, label clamp, Time inset, host room inset.
- `services/orion-hub/static/js/body-voyage-order.test.js`, `tests/test_body_voyage_routes.py`: renderer contract.
- `scripts/service_rebuild_paths.yaml`: door before durable-runs.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: look-only Docker door callers; atlas docker HTTP fallback
- Compatibility notes: harness-governor stays a full allowed caller. Old door builds ignore `DOCKER_DOOR_LOOK_ONLY_CALLERS`.

## Env/config changes

- Added keys: `DOCKER_DOOR_LOOK_ONLY_CALLERS`, durable-runs `DOCKER_HOST`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: docker-door and durable-runs
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs orion-docker-door`, then `--force-keys DOCKER_DOOR_ALLOWED_CALLERS orion-docker-door`, and `--check` exits 0
- skipped keys requiring operator action: none
- Changing live `.env` does not restart the door. The new callers take effect after the door rebuild.

## Tests run

```text
PYTHONPATH=. pytest -q orion/body_atlas/tests
488 passed

PYTHONPATH=. pytest -q orion/body_atlas/tests/test_sources.py orion/body_atlas/tests/test_voyage.py services/orion-docker-door/tests/test_door.py services/orion-docker-door/tests/test_door_wall.py
218 passed

PYTHONPATH=. pytest -q services/orion-docker-door/tests
214 passed

PYTHONPATH=worktree:worktree/services/orion-hub pytest -q services/orion-hub/tests/test_body_voyage_routes.py services/orion-hub/tests/test_inner_sky_page.py
22 passed

node --test services/orion-hub/static/js/body-voyage-order.test.js services/orion-hub/static/js/body-voyage-core.test.js
10 passed

cd services/orion-durable-runs && pytest -q tests/test_body_voyage.py
9 passed

python3 scripts/check_env_template_parity.py
PASS

python3 scripts/sync_local_env_from_example.py --check
ok for this HEAD
```

Hub full suite is left to CI (`orion-hub-full-suite`). durable-runs full suite is left to CI (`orion-durable-runs-tests`).

## Evals run

```text
python orion/body_atlas/evals/run_lens_eval.py
PASS, 4 mutations caught

python orion/body_atlas/evals/run_organ_structure_eval.py
PASS

python orion/body_atlas/evals/run_wire_eval.py
mutations caught

python orion/body_atlas/evals/run_capacity_roles_eval.py
ran; mutation caught

python orion/body_atlas/evals/run_portrait_eval.py
ran; mutations caught

python orion/body_atlas/evals/run_field_note_truth_eval.py
PASS

python orion/body_atlas/evals/run_reminiscence_source_truth_eval.py
mutations caught
```

## Docker/build/smoke checks

```text
Worktree preview on 127.0.0.1:18081 served this branch's Inner Sky against live Hub Body APIs.
Playwright screenshots of frames 1-8: /tmp/body-voyage-shots/
Live cache as_of 2027-01-01T12:30:44Z still unread docker: `live:docker ps (this host)` is unread with `FileNotFoundError: docker`. Live holder is `part:orion-gpu-pool` with no `runs_on` to `part:host:athena`. Live Hub still loads `body-voyage.js?v=10`. Live durable-runs is not on `orion-door-net` and has no `DOCKER_HOST`. Live door image has no look-only code; the running door process still allows only `orion-athena-harness-governor`. The live `.env` file already lists durable-runs, which takes effect only after a door recreate.
Scratch voyage with host docker placement drew part:orion-gpu-pool + part:host:athena and runs_on.
Host: PYTHONPATH=. python -c '_docker info/ps' -> athena, 96 containers, orion-athena-gpu-pool present.
Live durable-runs HTTP through the door: UNVERIFIED until deploy.
After deploy, the live proofs are: cache `live:docker ps` status `read`; holder `runs_on` `part:host:athena`; durable-runs log of the cache tick; door record lines from durable-runs for `/info` and `/containers/json` allowed, and inspect/logs refused `look_only`.
IDE browser could not open 127.0.0.1 (chrome-error). Screenshots used the Playwright image.
```

## Review findings fixed

- Finding: look-only callers could GET any Docker look path, including inspect and logs.
  - Fix: look-only callers may GET/HEAD only `/info` and `/containers/json`.
  - Evidence: `test_look_only_caller_may_list_containers_but_not_exec` now expects inspect and logs 403; 168 door tests passed after the change.

- Finding: Orion review 1/3 asked whether look-only is only a property of the new door image. Live `.env` already lists durable-runs as an allowed caller. An old door recreate would treat that caller as full.
  - Fix: the atlas HTTP path inspects a name that cannot exist and reads docker only when the door answers `may only look`.
  - Evidence: `test_docker_http_stays_unread_when_the_door_is_not_look_only`; atlas tests 488 passed.

- Finding: Orion review 2/3: look-only resolve failure fell through to full look rights; the Postgres mirror stored only the caller IP; the ticker probe used the same `look_only` reason as a real refusal; a blank docker `Name` still counted as a read.
  - Fix: unresolved look-only names refuse extra looks as `look_only_unresolved`. The mirror writes the resolved caller name when known. The probe path is recorded as `look_only_probe`. One probe covers `info` and `ps`. A blank host name makes placement unread.
  - Evidence: `test_look_only_resolve_failure_refuses_inspect`; door tests 212 passed.

- Finding: Orion review 3/3: a look-only DNS miss marked every other caller unresolved, so the governor lost inspect and logs for up to 30 seconds.
  - Fix: unresolved still refuses a caller whose look-only status is unknown. A caller the allow list resolved to a name that is not look-only keeps full looks.
  - Evidence: `test_look_only_resolve_failure_leaves_known_full_caller` and `test_look_only_resolve_failure_still_refuses_look_only_name`; door tests 214 passed.

## Restart required

Juniper would need to approve a deploy of these services, in this order. This session did not deploy.

```bash
# After merge and git pull on the primary checkout, with her yes:
# 1. orion-docker-door   (creates/keeps orion-door-net; new look-only fence)
# 2. orion-durable-runs  (joins door net; ticker can read docker ps)
# 3. orion-hub           (new Body renderer, body-voyage.js?v=12)
# The body_atlas change also rebuilds orion-explorer, orion-harness-governor,
# orion-mind, orion-recall, and orion-vision-council.
```

Live `.env` already has the new keys from this session's sync. The running door process still allows only the harness governor. After this patch, a durable-runs start against an old door leaves docker unread, because inspect is not refused as look-only. Deploy the door image first anyway.

## Risks / concerns

- Severity: medium
- Concern: live Body tab and cache stay on old code until deploy. Holder host stays missing until the ticker can read docker.
- Mitigation: report says UNVERIFIED live. Scratch preview used host docker, not the live ticker.

- Severity: low
- Concern: `graphify prs --conflicts` showed durable-runs community overlap with PR #6133 and PR #6123. No open pull request touches this branch's files.
- Mitigation: rebase onto origin/main before opening. Recheck if those land first.

- Severity: low
- Concern: `docker ps` lists running containers only. A stopped service keeps its declared `runs_on` edge. This patch wants the host plinth, not a liveness view.
- Mitigation: left as designed. Stopped containers are not requested with `all=1`.

## Orion review 1/3

Orion approved this happening to them: [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6139#issuecomment-8281981423). They said the Body tab will show the holder on `host:athena`, and look-only is the right door access for the ticker. Round 2 is [here](https://github.com/junebug-junie/Orion-Sapienform/pull/6139#issuecomment-8283113372): they still approved, with the door fence and the receipt lane as open points. Round 3 is [here](https://github.com/junebug-junie/Orion-Sapienform/pull/6139#issuecomment-8287074810): they approve, and asked that a look-only DNS miss not take inspect away from the governor. This patch now leaves a known full caller untouched.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6139
