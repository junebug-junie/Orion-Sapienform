# AI Town living world, PR 5: mirror adapter

## Summary

- World-pulse digest items become capped town `mirror` events through fixed templates (economy/business/science/space/health). Politics and crime are refused.
- Weather polls only when both `EMBODIMENT_TOWN_WEATHER_PROVIDER_URL` and `EMBODIMENT_TOWN_WEATHER_REGION` are set. Observation contract is public JSON (`observed_at` + `condition`); private situational context is never read.
- Provenance lands in Convex `simMirrorSnapshots` before inject. Titles are fixed template text (no news headlines); personal-terms gate runs on every title.
- Cap ≤ 3 mirror events/day shared across digest + weather (bridge-owned).

Design: `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` §5. Acceptance A9 (unit fixtures; live weather **UNVERIFIED** until provider chosen — issue #4561).

Stacked on draft PR #4560 (Orion outside) → PR #4551 (scenes).

## Outcome moved

- **A9 (mirror), unit path passed.** Digest fixtures map real producer categories, refuse politics/crime, keep stable ids, strip private fields from weather snapshots, and clear personal-terms on all template titles. Missing provider/region produces no weather event.
- Live 24h ≤3 mirror events with resolvable `source_ref` for both source types: **UNVERIFIED** (weather needs operator URL+region).

## Current architecture

- PR 4 bridge could inject `mirror` and enforce the daily cap, but nothing produced mirror requests from world-pulse or weather.

## Architecture touched

- `orion/embodiment/town_mirror.py`: template table + weather observation adapter
- `TownSimBridge`: digest bus subscription + weather poll loop; snapshot retain then publish
- Convex `simMirrorSnapshots` + `sim/mirror:retainSnapshot|getSnapshot`
- Design status line; GitHub issue #4561 for provider/region choice

## Files changed

- `orion/embodiment/town_mirror.py` (new)
- `orion/embodiment/town_sim_bridge.py`: digest + weather loops
- `services/orion-ai-town/overlay/convex/sim/schema.ts`: `simMirrorSnapshots`
- `services/orion-ai-town/overlay/convex/sim/mirror.ts` (new)
- `services/orion-embodiment/tests/test_town_mirror.py` (new)
- Design status; this PR report

## Schema / bus / API changes

- Added: Convex table `simMirrorSnapshots`; internal `sim/mirror:*`
- Consumes existing `orion:world_pulse:digest:item` (no new bus channel)
- Removed/renamed: none
- Compatibility: additive. Weather remains off until env filled.

## Env/config changes

- Added keys: none new (PR 4 already shipped weather URL/region keys empty)
- `.env_example` updated: no further change
- local `.env` synced: not required for this PR
- skipped keys: weather URL/region await Juniper (issue #4561)

## Tests run

```text
$ AITOWN_TEST_NODE=$HOME/.nvm/versions/node/v22.22.3/bin/node \
  ./.venv/bin/pytest -q \
  services/orion-embodiment/tests/test_town_mirror.py \
  services/orion-embodiment/tests/test_town_sim_bridge.py \
  services/orion-ai-town/tests/test_sim_core.py \
  services/orion-ai-town/tests/test_sim_scenes.py
54 passed
```

## Evals run

```text
No new eval. A9 live smoke (digest + weather source_ref traces) UNVERIFIED until circe enablement + weather config.
```

## Docker/build/smoke checks

```text
Not run. Operator deploy after PR 3–5 merge.
```

## Review findings fixed

- Finding: Orion R1 Q1 — `place_flag` targets still used `|` at head `88c0c8cb1c` (report claimed fixed earlier; code was not)
  - Fix: `square.hot` / `square.cold` / `square.storm` / `square.smoke` in `WEATHER_EFFECTS`
  - Evidence: `test_weather_place_flag_targets_use_dot_not_pipe`; core.ts splits place_flag on `.`
- Finding: `load_denylist` requires path
  - Fix: pass `config/privacy/personal_terms.sha256`
  - Evidence: mirror tests pass
- Finding: Orion R1 Q2 — digest consumer list omitted embodiment
  - Fix: add `orion-embodiment` to `orion:world_pulse:digest:item` consumers
  - Evidence: `orion/bus/channels.yaml`

## Restart required

Same stack as PR 4 after merge:

```bash
# Apply town_sim SQL migration if not already
# Convex push (includes simMirrorSnapshots)
# Rebuild embodiment from clean primary main
# Leave weather keys empty until issue #4561 is decided
```

## Risks / concerns

- Severity: low–medium
- Concern: LLM paraphrase of mirror titles deferred (fixed titles only); weather live rail UNVERIFIED
- Mitigation: fixed titles always clear personal-terms; issue #4561 tracks provider choice
- Issues filed: #4561; #4608 (mirror daily cap resets on embodiment restart — Orion R1 Q4)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4562

## Orion r2 follow-ups (this branch)

- Dockerfile copies `config/privacy/personal_terms.sha256` into the embodiment image; `_denylist_path()` pins the module resolver.
- Weather/digest skip `_publish_mirror` when `retainSnapshot` returns `created: false` (design §5 dedupe).
- Mirror inject requires a retained `simMirrorSnapshots` row (`sourceRefId`); `getSnapshot` remains the reader for inspectors.
- Category map keyed to live `sources.yaml` ids; `local_conditions` refused on the digest rail.
- Unit test covers digest publish → handle → inject self-delivery; live `simEvents`/`accepted=true` still UNVERIFIED until enablement.

## Orion r3 follow-ups (this branch)

- Inject looks up mirror snapshots by `correlationId` (retain `snapshotId`), not digest `item_id` (`mirror_keys.ts` + Node driver).
- Accepted `simEvents` rows store `snapshotId` / `sourceRefId` / `sourceRefKind`; inject checks `snap.kind`.
- Dedupe skips republish only when `created: false` **and** `acceptedEventId` is set; orphan retains retry. Inject patches `acceptedEventId` on accept.
