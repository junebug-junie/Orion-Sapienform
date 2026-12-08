# AI Town scenes: fix undefined intent refs for forecast open

## Summary

- `sim/scenes` start opened a forecast with bare `legal` / `choice` names that do not exist in that handler.
- Those names should be `intent.legal` and `intent.purpose` from `freezeSceneIntent`.
- Without the fix, `tsc` refused both the frontend image build and `npx convex dev --once` on circe.

## Outcome moved

Convex push and frontend image typecheck can succeed for living-world PR3–PR5 scene forecast open.

## Current architecture

`freezeSceneIntent` returns `{ purpose, state, legal, remappedToBreeze }`. Scene start already used `intent.legal` when inserting `simScenes`, then incorrectly referenced undeclared `legal` / `choice` when calling `openPredictionRow`.

## Architecture touched

- AI Town overlay Convex scene writer.
- Embodiment compose pass-through for living-world sim keys (still default off).

## Files changed

- `services/orion-ai-town/overlay/convex/sim/scenes.ts`: bind forecast open to `intent.*`; carry `remappedToBreeze` on the prediction request
- `services/orion-ai-town/tests/test_predict_join.py`: regression asserts for `intent.legal` / `intent.purpose` / remap field
- `services/orion-embodiment/docker-compose.yml`: pass `EMBODIMENT_TOWN_SIM_*` from host `.env` (defaults false / empty)

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: scene start can open a prediction row without a ReferenceError; embodiment container can read town-sim env later without another compose patch
- Compatibility notes: additive bugfix; no wipe; `EMBODIMENT_TOWN_SIM_ENABLED` stays false

## Env/config changes

- Added keys: none (keys already in `.env_example` / settings; compose now forwards them)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not required
- skipped keys: none
- Compose defaults: `EMBODIMENT_TOWN_SIM_ENABLED=false`, `EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED=false`

## Tests run

```text
# Keep-up run (Orion r2): real compiler gate for undeclared names (issue #4702).
AITOWN_TEST_TSC=<tsc 5.6.3> AITOWN_REQUIRE_TOOLS=1 pytest -q services/orion-ai-town/tests/test_overlay_convex_names.py services/orion-ai-town/tests/test_predict_join.py
-> 6 passed (with AITOWN_TEST_NODE=node 22.22.3)
# Same gate with origin/main's scenes.ts swapped in -> FAILED, naming exactly:
#   scenes.ts(130,22) TS2304 'legal'; (136,18) TS2304 'choice'; (139,11) TS2304 'legal'
# CI: aitown-patch-chain now installs typescript@5.6.3 and runs test_predict_join.py + test_overlay_convex_names.py.
```

## Evals run

```text
None. Unit gates above; live acceptance is the post-rebuild scene row (see Risks).
```

## Docker/build/smoke checks

```text
circe: bash services/orion-ai-town/scripts/post_rebuild.sh
→ Convex functions ready (with this file applied)
Frontend image `up --build` still needs this merge before clean rebuild from main.
```

## Review findings fixed

- Finding: prediction request omitted `remappedToBreeze` (only `simScenes.error` had it)
  - Fix: add `remappedToBreeze: intent.remappedToBreeze` on open; strengthen `test_predict_join` substring regression
  - Evidence: commit on this PR; issues #4702 (CI typecheck), #4703 (enablement gaps)

- Finding (keep-up review of the new gate): including the browser lib declared `name`, `status`, `self` and similar, which would hide a real undeclared name in Convex code
  - Fix: no `dom` lib; declare only `fetch`/`setTimeout`/`clearTimeout`/`AbortController`/`process`/`require`; self-test plants `name`/`status`; TS18004 counted; config-error check ignores TS2307 noise; `.tsx` included
  - Evidence: `test_overlay_convex_names.py` 3 passed; origin/main `scenes.ts` fails on `legal`/`choice`

## Restart required

```bash
# After merge, on circe as user circe from clean primary main:
cd /mnt/scripts/Orion-Sapienform
bash services/orion-ai-town/scripts/pre_rebuild.sh
scripts/safe_docker_build.sh orion-ai-town up -d --build
bash services/orion-ai-town/scripts/post_rebuild.sh
```

## Risks / concerns

- Severity: low
- Concern: circe currently has this file applied as a dirty overlay so Convex could push before merge
- Mitigation: merge this PR, then re-run pre_rebuild/post_rebuild so git and live match
- Circe root disk hit 100% from a leftover agent `/tmp` Convex copy (deleted; ~19G free / 78% afterward). Watch space before rebuild. Telemetry volume still holds multi-GB `db.sqlite3.pre-compact-*` backups.
- Issues: issue #4702 (overlay/convex typecheck) is fixed by this PR's undeclared-name gate. Issue #4700 was a duplicate of it; issue #4701 was a duplicate of issue #4703 (open-quests cap unenforced, in-memory day caps), which stays open and needs Juniper before any sim enable.
- Live acceptance after the rebuild (UNVERIFIED until run): one `simPredictions` row with `request.kind: "scene"` created after the rebuild, and its `request` holds the `remappedToBreeze` key. The exit-0 gates alone are not acceptance.
- Before `git pull` on circe after merge: `git checkout -- services/orion-ai-town/overlay/convex/sim/scenes.ts` first. The dirty copy differs from the merged file (it lacks `remappedToBreeze`), so `git pull` refuses until it is discarded.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4688
