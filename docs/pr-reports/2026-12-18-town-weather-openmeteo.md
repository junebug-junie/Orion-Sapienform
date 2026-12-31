## Why this exists

The town can post a weather spell, and it never does. The two weather keys on the town service are empty, so the poll returns before it fetches anything. Chat already calls a public forecast. The town was not reading it.

## The broader arc

The living-world design in `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` wants the town to mirror a public weather observation into one spell: hot, cold, storm, or smoke. The design left the provider and the region unchosen. This is that choice, for the three spells the public forecast can name.

## What came before

PR #4562 shipped the spell templates and left the weather URL and region empty, so weather posting stayed off. PR #4551 and PR #4560 are the earlier living-world slices. This does not change scenes or Orion walking outside.

## Related tickets

Issue #4561 asked for a public weather source and a town region. The source is the same Open-Meteo forecast chat already calls. The region stored on the snapshot is the coordinate pair, not a place name. This does not close issue #4561. A live weather event is not traced yet.

## What this changes

When the town has no custom weather URL, and the two coordinate keys are set, a hot, cold, or storm hour becomes a town spell. A mild hour posts nothing. A custom URL plus a region still wins. A URL with no region stays off.

## What this does not do

It does not turn the path on by itself. The new keys were added empty, and the live town sim switch is off. A restart with both of those still off changes nothing you can see. It does not read the house situation brief. It does not emit smoke. It does not prove a live spell.

## Summary

- A public forecast hour maps to `hot`, `cold`, or `storm`, or to nothing.
- Storm wins over the temperature. The cuts are 55 F and 80 F, the same cuts chat uses for a jacket and a hot car.
- The daily mirror cap is checked before the fetch.
- A failed fetch posts nothing. A mild hour posts nothing.
- The region label is the coordinates to four decimals when no region is set. The spoken title stays "The town has cold weather." The snapshot stores the public forecast URL, not the word openmeteo.
- Each skip has its own log line: no coordinates, no spell, fetch failed, observation rejected.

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
52 passed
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

- Finding: Orion's first review. A restart alone cannot post a spell while the sim switch is false.
  - Fix: the restart section says so. The switch stays off.
  - Evidence: live `EMBODIMENT_TOWN_SIM_ENABLED=false`. `start()` returns before `weather_loop`.
- Finding: a rejected observation was silent, including a future timestamp.
  - Fix: each skip logs its own reason.
  - Evidence: `test_weather_future_observation_logs_future` and `test_weather_openmeteo_mild_logs_its_own_reason`.
- Finding: `providerUrl` stored the word openmeteo, and the fetch asked for two forecast days.
  - Fix: the snapshot stores the public forecast URL. The fetch asks for one day.
  - Evidence: `test_weather_openmeteo_hot_is_retained_and_published`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-embodiment up
```

A restart alone changes nothing observable. Live `EMBODIMENT_TOWN_SIM_ENABLED` is false, so the weather loop is never started. The two coordinate keys in `services/orion-embodiment/.env` are empty. Copy them from `services/orion-cortex-exec/.env` first. Turning the sim switch on also starts the digest and the proposal loop, not only weather. That switch stays off until Juniper says to turn it on. Run the restart from the primary checkout after merge. No other service needs a restart.

## Risks / concerns

- Severity: low
- Concern: issue #4561 stays open. The sim switch is off and the coordinates are not in the embodiment env. A lasting cold hour can use all 3 shared mirror slots. Smoke has no producer on this feed. Moderate snow stays cold, not storm.
- Mitigation: the tests pin hot, cold, storm, mild, a failed fetch, a future observation, the daily cap, and the custom URL. Close issue #4561 only after a retained snapshot whose provider URL is the public forecast and whose accepted event id is set.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5400
