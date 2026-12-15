## Summary

- Adds `count_silent_tracker_hours` in orion-prediction: counts hour origins where Juniper had a Hub `chat_message` in `[h-15m, h-5m)` but no `hub_attention_minute` in that window (issue #3926).
- Exposes the counter on `GET /reachable` as `silent_tracker` (integrity only; not a forecast input).
- `status=silent_tracker` only when `message_hours` >= 20 and `silent_rate` >= 0.15. One structural miss stays `ok`. Fewer than 20 message hours is `thin_sample`. The reachable loop refreshes the count once an hour (`/health` → `reachable.last_pass`).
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

- Added: `GET /reachable` response key `silent_tracker` (`silent_hours`, `checked_hours`, `message_hours`, `attention_minutes`, `silent_rate`, `min_message_hours`, `rate_floor`, `silent_origins`, `window`, `lookback_days`, `hub_since`, `status`). The same object is on `/health` → `reachable.last_pass.silent_tracker`, refreshed once an hour by the reachable loop.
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

1. **Provenance.** `silent_hours` = count of hour floors `h` where `store.juniper_messages` has a row in `[h-15m, h-5m)` (`JUNIPER_MESSAGE_SQL` on `chat_message`) and `store.juniper_hub_minutes` has none in that window (`hub_attention_minute`). Producer of minutes: `hub_attention_routes.write_heartbeat`.
2. **Independence.** Not fed into the logit. Separate from `hub_lt15m` / `hub_15_60m` (those use `[h-20m,h-5m)` / `[h-65m,h-20m)` for prediction). This check answers "did the writer run while she was clearly on the Hub?"
3. **Theory.** A Hub user message in the 15 min before the hour means she was interacting with the Hub page; the tracker only beats when visible, focused, and recent input — messaging implies that — so a missing minute is a silent tracker/writer, not "not looking."
4. **Live-data sanity.** A read on 2026-12-07 (round 1) found `message_hours=21`, `silent_hours=1`, rate ≈ 0.048. That one hour is a structural miss (message inside the window, nearest attention minutes just outside), and it stays in the 14-day window until about Dec 15. Exactly-0 therefore cannot be the calm state: a healthy tracker would alarm for a week and a half. Calm is now `status=ok` when the rate is under 0.15 and the sample has at least 20 message hours. The deployed service still lacks this field until rebuild (UNVERIFIED on the live payload).
5. **Existing mechanism.** None; issue #3926 was opened from the hub-attention PR for this gap.
6. **Reversibility.** Drop the field and function; nothing else depends on it.

## Tests run

```text
PYTHONPATH=services/orion-prediction:$(pwd) \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-prediction/tests/test_reachable.py -q
# 37 passed in ~116s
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
- Finding: (self-review) window must match issue #3926 `[h-15m, h-5m)`, not the post-#3945 looking windows.
  - Fix: `SILENT_TRACKER_WINDOW = "v2:[h-15m,h-5m)"` documented separately from `HUB_WINDOW`.
  - Evidence: unit test uses message offsets −8m (silent/checked) / −2m (compose spill, not a message hour) / −20m (outside window) relative to hour.

## Restart required

```bash
# After merge, from clean primary main synced with origin/main (not a worktree):
scripts/safe_docker_build.sh orion-prediction up -d --build
# Then read: GET <prediction>/reachable → silent_tracker
# Want status=ok once message_hours >= 20 and silent_rate < 0.15.
# The 2026-12-01 miss can keep silent_hours at 1 until that hour rolls out (~Dec 15).
```

## Risks / concerns

- Severity: low. Concern: live `silent_hours` UNVERIFIED until deploy. Mitigation: field is additive; forecast path unchanged.
- Severity: low. Concern: hours with Hub messages but no browser tracker path (if any) would inflate the counter. Mitigation: `chat_message` user rows outside `orion_*` sessions are the Hub's own table; same definition as reachable settle.
- Issues closed: Fixes #3926 (counter exists; live status still needs a post-deploy read).
- Issues opened: issue #4590 — Hub write failures stay in the Hub log, so this payload cannot tell a db_error from a skipped heartbeat.
- Did not touch #3944 / #3979 / #4124.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4542
