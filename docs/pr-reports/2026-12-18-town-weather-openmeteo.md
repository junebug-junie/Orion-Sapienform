## Why this exists

The town can post a weather spell, and it never does. The two weather keys on the town service are empty, so the poll returns before it fetches anything. Chat already calls a public forecast. The town was not reading it.

## The broader arc

The living-world design in `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` wants the town to mirror a public weather observation into one spell: hot, cold, storm, or smoke. The design left the provider and the region unchosen. This is that choice, for the three spells the public forecast can name.

## What came before

PR #4562 shipped the spell templates and left the weather URL and region empty, so weather posting stayed off. PR #4551 and PR #4560 are the earlier living-world slices. This does not change scenes or Orion walking outside.

## Related tickets

Issue #4561 asked for a public weather source and a town region. The source is the same Open-Meteo forecast chat already calls. The region stored on the snapshot is the coordinate pair, not a place name. This does not close issue #4561. A live weather event is not traced yet.

## What this changes

When the town has no custom weather URL, and the two coordinate keys are set, a hot, cold, or storm hour becomes a town spell. A mild hour posts nothing. A custom URL plus a region still wins, and that path is unchanged.

## What this does not do

It does not turn the path on by itself. The new keys were added empty. Empty keeps the poll off. It does not read the house situation brief. It does not emit smoke. It does not prove a live spell. That stays unverified until the restart after merge.

## Summary

- A public forecast hour maps to `hot`, `cold`, or `storm`, or to nothing.
- Storm wins over the temperature. The cuts are 55 F and 80 F, the same cuts chat uses for a jacket and a hot car.
- The daily mirror cap is checked before the fetch.
- A failed fetch posts nothing. A mild hour posts nothing.
- The region label is the coordinates to four decimals when no region is set, so a place name is not stored.

## Outcome moved

The failure mode where the town has no way to read the public forecast is closed in code. The live spell is still off, because the embodiment coordinate keys are empty.

## Current architecture

The town mirror accepts one public observation: a time with a timezone, and a condition of hot, cold, storm, or smoke. The worker only fetches when both a custom URL and a region are set. Those two are empty in the live service, so `weather_once` returns immediately. Chat calls Open-Meteo on its own, with the coordinates in the chat service env. Pointing the town URL at the raw forecast would fetch a payload the town then drops, because that payload is not the four-word observation.

## Architecture touched

- `orion-embodiment` weather poll.
- A new mapper from the Open-Meteo current hour to the town observation.
- Two env keys passed into the embodiment container. No bus channel and no schema change.

## Files changed

- `orion/embodiment/town_weather.py`: the spell rules.
- `orion/embodiment/town_sim_bridge.py`: use the forecast when no custom URL is set. Keep the URL path.
- `orion/embodiment/tests/test_town_weather.py`: storm beats heat, mild is nothing, a naive time is UTC.
- `services/orion-embodiment/tests/test_town_sim_bridge.py`: the forecast path retains and publishes a hot hour, a mild hour publishes nothing, the daily cap skips the fetch, and a custom URL still wins.
- `services/orion-embodiment/app/settings.py`: the two coordinate keys, as strings so an empty env still loads.
- `services/orion-embodiment/docker-compose.yml`: pass the two keys in.
- `services/orion-embodiment/.env_example`: the keys, empty, with a comment.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: with coordinates set and no custom URL, a forecast hour can become a weather spell. Mild hours and failed fetches still produce no event.
- Compatibility notes: a custom URL plus a region is unchanged. Smoke is still a legal spell, and this path never sends it.

## Env/config changes

- Added keys: `ORION_SITUATION_WEATHER_LAT`, `ORION_SITUATION_WEATHER_LON` on `orion-embodiment`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes, both keys empty
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-embodiment`, and `--check` exits 0: yes, the two keys were added empty
- skipped keys requiring operator action: copy the two coordinate values from `services/orion-cortex-exec/.env` into `services/orion-embodiment/.env` before the restart. Leaving them empty keeps this path off. Do not put the values in `.env_example`.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/embodiment/tests/test_town_weather.py services/orion-embodiment/tests/test_town_sim_bridge.py services/orion-embodiment/tests/test_town_mirror.py -q -p no:cacheprovider
44 passed
```

## Evals run

```text
No separate eval. The mapping is deterministic. The tests above are the check.
```

## Docker/build/smoke checks

```text
Not run. No image was built. The live spell is UNVERIFIED.
```

## Review findings fixed

- Finding: none in this pass. The daily cap still runs before the fetch. A custom URL still wins over the coordinates.
  - Fix: none
  - Evidence: `test_weather_daily_cap_skips_the_fetch` and `test_weather_custom_url_wins_over_coordinates`

## Restart required

```bash
scripts/safe_docker_build.sh orion-embodiment up
```

Run that from the primary checkout after merge, and only after the two coordinate keys in `services/orion-embodiment/.env` are copied from the chat service. Empty keys leave the poll off. No other service needs a restart.

## Risks / concerns

- Severity: low
- Concern: issue #4561 stays open. The live container does not have the coordinates yet, and smoke still has no producer on this feed.
- Mitigation: the tests pin hot, cold, storm, mild, a failed fetch, the daily cap, and the custom URL. Copy the two keys before the restart, then trace one retained weather snapshot before closing issue #4561.

## PR link

Opened as a draft in this turn.
