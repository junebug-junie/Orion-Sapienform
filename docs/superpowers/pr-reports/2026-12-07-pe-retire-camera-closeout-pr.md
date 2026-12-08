## Summary

- Fixed the camera scene-change 7-day calm eval (issue #3850): skip retired PE nodes, measure camera-attributable displacement vs a camera-free control, and fall back to the known Patch-3 deploy when signal-history retention ages out the first `v2` rows.
- Ran the dawn/dusk/lights-on hour-of-day check (issue #3806): mild concentration on the room camera at dawn and ~18:00 local, not dominant; walkway not light-led.
- Deleted the cameras' legacy clipped-z path and `SUBSTRATE_PERCEPTION_SCENE_CHANGE_SCORER` (issue #3851). Live path is rank_v2 only; rollback is a git revert.


## Known leftover (not fixed here)

This PR freezes the in-memory `surprise` EWMA and still writes that frozen constant into every `substrate_perception_embedding_baseline` row (`surprise=baseline.surprise` in `orion/substrate/prediction_error.py`). No reader of that sub-object is treated as a live measurement today after the clipped-z path delete. **Issue #4568** is what stops or marks that write so the baseline table does not keep looking like a live surprise stream.

## Outcome moved

Camera PE retirement close-out: calm eval exits 0 on live data, light-dominance check written, legacy scorer removed so the new scene-change path is the only writer.

## Current architecture

Cameras wrote scene-change nats via `orion/substrate/scene_change.py` under `SUBSTRATE_PERCEPTION_SCENE_CHANGE_SCORER=rank_v2`, with a `legacy_z` rollback that still computed a clipped EWMA z and wrote `scale=v1`. The calm eval's displacement gate false-failed on killed `node:substrate.execution` and later on independent PE-seed declines.

## Architecture touched

- `orion/substrate/prediction_error.py`: raw `1 - cos` only; clipped-z stage and constants removed.
- `services/orion-substrate-runtime`: worker publish path, settings, `.env_example`, compose, README.
- Calm eval + regression tests.

## Files changed

- `services/orion-substrate-runtime/evals/run_scene_change_calm_eval.py`: retired-node skip, camera-attributable displacement, known cutover fallback.
- `services/orion-substrate-runtime/evals/test_scene_change_calm_eval.py`: regression fixtures.
- `orion/substrate/prediction_error.py`: delete z-score stage.
- `orion/substrate/tests/test_perception_prediction_error.py`: raw-surprise tests only.
- `services/orion-substrate-runtime/app/worker.py`: rank_v2-only publish; no score cache / legacy branch.
- `services/orion-substrate-runtime/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: remove scorer key.
- Worker perception tests rewritten for rank_v2.

## Schema / bus / API changes

- Added: none
- Removed: none (runtime scorer env key only)
- Renamed: none
- Behavior changed: cameras no longer can write `scale=v1` clipped-z rows; `perception_prediction_error().score` is always `None`.
- Compatibility notes: existing `v1` history rows stay unread by contests; snapshot table unchanged.

## Env/config changes

- Added keys: none
- Removed keys: `SUBSTRATE_PERCEPTION_SCENE_CHANGE_SCORER` (orion-substrate-runtime)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: key removed from primary checkout `.env` (backup `.env.env.bak-pe-retire-closeout`)
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/substrate/tests/test_perception_prediction_error.py \
  services/orion-substrate-runtime/evals/test_scene_change_calm_eval.py \
  services/orion-substrate-runtime/tests/test_worker_scene_change.py \
  services/orion-substrate-runtime/tests/test_worker_perception_prediction_error.py \
  services/orion-substrate-runtime/tests/test_worker_perception_honest_input.py \
  services/orion-substrate-runtime/tests/test_worker_perception_walkway_split.py \
  services/orion-substrate-runtime/tests/test_worker_signal_history_dual_write.py -q
→ 69 passed
```

## Evals run

```text
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. POSTGRES_URI=...@localhost:55432 \
  python services/orion-substrate-runtime/evals/run_scene_change_calm_eval.py --days 7
→ exit 0 (all PASS; see issue #3850 comment)
```

### Gate tables (issue #3850)

Failed run (2026-12-03, before retired-node skip + attributable drop):

```text
FAIL  displacement worst drop: 1.0000  (node:substrate.execution source:attention_open_loop)
```

Pass run (2026-12-07, tip of this PR):

```text
INFO  earliest history row 2026-11-29T23:41Z after known deploy; using KNOWN_CUTOVER 2026-11-26T03:27:22Z
window 2026-11-30T00:32Z .. 2026-12-07T00:32Z; first retained v2 row 2026-11-29T23:41:26Z
PASS  perception exact-zero 0.6301 (n=1887); >2 nats 0.0519; max 4.6490
PASS  walkway exact-zero 0.6489 (n=1880); >2 nats 0.0479; max 4.6490
PASS  perception seed share 0.0416; walkway 0.0408; camera seeds 196 (<=250)
PASS  displacement worst camera-attributable: 0.1069
      (node:prediction.room source:prediction_error, raw_drop=0.263)
INFO  control: 7/7 eligible before-sources had n_before_nc>=10 (185 camera-free full sets)
```

Dawn/dusk (issue #3806): reproducible via
`evals/run_camera_light_dominance_check.py` (committed in Orion round-1 reply).

## Docker/build/smoke checks

```text
Not rebuilt here. After Juniper merges: rebuild orion-substrate-runtime from primary main.
```

## Review findings fixed

- Finding: none yet (draft PR; Orion review pending)
  - Fix: n/a
  - Evidence: n/a

## Restart required

```bash
# From clean primary main after merge:
scripts/safe_docker_build.sh orion-substrate-runtime up
# Then (operator):
# sudo systemctl restart <substrate-runtime unit if applicable>
```

## Risks / concerns

- Severity: low
- Concern: room camera still shows mild dawn / ~18:00 local elevation (issue #3806); not enough to block deletion.
- Mitigation: calm bands still pass; win share for walkway is tiny (noise). street_rhythm shadow (issue #3950 / issue #4165) stays Juniper's call.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4554
