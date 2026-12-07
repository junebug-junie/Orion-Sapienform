## Summary

- Adds `count_silent_tracker_hours` in orion-prediction: counts hour origins where Juniper had a Hub `chat_message` in `[h-15m, h)` but no `hub_attention_minute` in that window (issue #3926).
- Exposes the counter on `GET /reachable` as `silent_tracker` (integrity only; not a forecast input).
- Healthy live target: `silent_hours` near 0. `status` is `ok` or `silent_tracker` (or `no_sensor` / `no_hours`).
- Tests cover silent vs healthy vs no-sensor vs pre-sensor hours; live payload includes the field.
- README and `/reachable` docstring note how to read it.

## Outcome moved

Failure mode: Hub stays up, attention tracker/writer dies, reachable reads those hours as "not looking" with no flag. Now there is a readable counter of message-without-minute hours.

## Current architecture

Hub browser JS posts heartbeats → `POST /api/hub-attention/heartbeat` → `hub_attention_minute`. Reachable reads those minutes as `hub_lt15m` / `hub_15_60m`. A dead writer looked identical to "not looking."

## Architecture touched

- Service: `orion-prediction` only (read path).
- No hub write changes, no bus, no schema registry, no env keys.
- Consumer: `GET /reachable` JSON field `silent_tracker`.

## Files changed

- `services/orion-prediction/app/reachable.py`: counter + `live()` field
- `services/orion-prediction/app/main.py`: endpoint docstring
- `services/orion-prediction/tests/test_reachable.py`: regression tests
- `services/orion-prediction/README.md`: how to read the counter
- `docs/superpowers/pr-reports/2026-12-06-hub-attention-silent-tracker-pr.md`: this report

## Schema / bus / API changes

- Added: `GET /reachable` response key `silent_tracker` (`silent_hours`, `checked_hours`, `message_hours`, `window`, `lookback_days`, `hub_since`, `status`)
- Removed: none
- Renamed: none
- Behavior changed: none of the forecast / settle path
- Compatibility notes: additive JSON field only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Metric quality gate (section 0A)

1. **Provenance.** `silent_hours` = count of hour floors `h` where `store.juniper_messages` has a row in `[h-15m, h)` (`JUNIPER_MESSAGE_SQL` on `chat_message`) and `store.juniper_hub_minutes` has none in that window (`hub_attention_minute`). Producer of minutes: `hub_attention_routes.write_heartbeat`.
2. **Independence.** Not fed into the logit. Separate from `hub_lt15m` / `hub_15_60m` (those use `[h-20m,h-5m)` / `[h-65m,h-20m)` for prediction). This check answers "did the writer run while she was clearly on the Hub?"
3. **Theory.** A Hub user message in the 15 min before the hour means she was interacting with the Hub page; the tracker only beats when visible, focused, and recent input — messaging implies that — so a missing minute is a silent tracker/writer, not "not looking."
4. **Live-data sanity.** UNVERIFIED until deploy: after restart, `curl` `GET /reachable` and confirm `silent_tracker.silent_hours` is near 0 while `message_hours` > 0. Rest/calm state is exactly 0 silent hours.
5. **Existing mechanism.** None; issue #3926 was opened from the hub-attention PR for this gap.
6. **Reversibility.** Drop the field and function; nothing else depends on it.

## Tests run

```text
PYTHONPATH=services/orion-prediction:$(pwd) \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-prediction/tests/test_reachable.py -q
# 36 passed in ~140s
```

## Evals run

```text
No new eval harness. Existing reachable replay eval unchanged (counter is not a forecast input).
Eval gap: none required for this integrity field; live ~0 check is the acceptance after deploy.
```

## Docker/build/smoke checks

```text
Not run. Do not deploy from this worktree. Restart of orion-prediction needed after merge to serve the new field.
```

## Review findings fixed

- Finding: (self-review) risk of baking integrity into the model as a feature.
  - Fix: counter only on `live()` / `GET /reachable`; not in `FEATURES` / `forecast()`.
  - Evidence: `FEATURES` unchanged; tests assert `silent_tracker` on live payload only.
- Finding: (self-review) window must match issue #3926 `[h-15m, h)`, not the post-#3945 looking windows.
  - Fix: `SILENT_TRACKER_WINDOW = "v1:[h-15m,h)"` documented separately from `HUB_WINDOW`.
  - Evidence: unit test places messages at −8m / −4m / −20m relative to hour.

## Restart required

```bash
# After merge, from clean primary main synced with origin/main (not a worktree):
scripts/safe_docker_build.sh orion-prediction up -d --build
# Then read: GET <prediction>/reachable → silent_tracker.silent_hours (want ~0)
```

## Risks / concerns

- Severity: low. Concern: live `silent_hours` UNVERIFIED until deploy. Mitigation: field is additive; forecast path unchanged.
- Severity: low. Concern: hours with Hub messages but no browser tracker path (if any) would inflate the counter. Mitigation: `chat_message` user rows outside `orion_*` sessions are the Hub's own table; same definition as reachable settle.
- Issues closed: Fixes #3926 (counter exists; live ~0 still needs post-deploy verify — leave a verify-live comment if non-zero).
- Issues opened: none.
- Did not touch #3944 / #3979 / #4124.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4542
