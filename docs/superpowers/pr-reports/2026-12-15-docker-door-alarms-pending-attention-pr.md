## Why this exists

The alarms on Orion's Docker calls have counted since December 4 and told nobody. Juniper asked for all of them in Hub's Pending Attention panel.

## The broader arc

This is part of the safe sandbox and least privilege design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`, patch A4). The design gave the alarms seven days of counting, then Juniper picks which ones notify. It aims to let Orion work freely while every risky path is walled, recorded and noticed.

## What came before

- PR #4360 is the approved design. This carries out its last open alarm step.
- PR #4436 recorded which services may reach the host machine. This records Juniper's answers on the entries that were still open.

## Related tickets

- The alarms notify nobody: issue #5162. This answers it; it closes after a real card is seen.
- One alarm can never go off: issue #5165. Not fixed here.
- The panel loads only the newest 50 cards and does not say more exist: issue #5166. Not fixed here.
- The door's password filter misses common forms in the copy it sends to the bus: issue #5167. Not fixed here; cards avoid it by never carrying the command.
- The analytics service can write inside the live code folder: issue #5173. Juniper deferred it on 2026-12-15.

## What this changes

Juniper sees a card when an alarm goes off: what happened, which container, which turn, and the call id to look up. The first one arrives within about a minute. Repeats share one card.

## What this does not do

- It blocks nothing. The alarms only report.
- It does not email. Cards are `warning`, and only `error` and `critical` go to email.
- It is not live until the Docker door is redeployed. A test card with the same shape and severity, sent by hand from another source, did show in Hub's pending list on 2026-12-15. A card from the door itself is UNVERIFIED.

## Summary

- Alarms go to `/attention/request` on the port notify listens on. Before, they went to `/notify` on port 8080, where nothing listens.
- Every rule is on (`all`).
- Repeats are grouped: 1 hour by default, 6 hours for refused calls and printed settings, 24 hours for the two turn-id rules.
- The queue and the last line read are kept in files, so a restart, midnight or a notify outage delays an alarm and does not drop it.
- A card never holds the command text.
- 21 entries in `config/integration/host_reach.yaml` are now `decided`, by Juniper on 2026-12-15. One stays `unreviewed`.

## Outcome moved

Alarm kinds that can reach Juniper: 0 before, 10 of 11 after. Unreviewed host-reach entries: 22 to 1.

## Current architecture

`services/orion-docker-door/app/tripwires.py` reads the door's record once a minute and counts hits per rule in a daily file. Its notify list was empty.

## Architecture touched

The door's tripwire process, its notify settings, and the host-reach registry. Notify and Hub are unchanged.

## Files changed

- `services/orion-docker-door/app/tripwires.py`: cards, grouping, saved queue, saved position, finish the old day at midnight.
- `services/orion-docker-door/docker-compose.yml`, `.env_example`, `README.md`: rules on, right address.
- `services/orion-docker-door/tests/test_a2_a4.py`: tests for each of these.
- `config/integration/host_reach.yaml`: Juniper's decisions; ceiling 22 to 1.

- `services/orion-docker-door/app/door.py`: two bugs the new CI job found (see review findings).
- `services/orion-docker-door/tests/test_door.py`: the stale caller test, and the piped exec test.
- `.github/workflows/docker-door-tests.yml`: runs the door's tests in CI.

## Schema / bus / API changes

- Added: none. It uses the existing `ChatAttentionRequest`.
- Removed: none.
- Renamed: none.
- Behavior changed: alarms use `/attention/request` instead of `/notify`.
- Compatibility notes: none.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `DOCKER_DOOR_TRIPWIRE_NOTIFY_RULES` from empty to `all`; `ORION_NOTIFY_URL` to `http://orion-athena-notify:7140`.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, both with `--force-keys`; backup in `~/.orion/env-backups/`.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest services/orion-docker-door/tests tests/test_check_host_reach.py -q    239 passed
scripts/check_host_reach.py    ok (138 services, 34 reach the host, all registered)
```

## Evals run

```text
None. The door has no eval harness; these are fixed rules covered by tests.
```

## Docker/build/smoke checks

```text
From the running door container: http://orion-athena-notify:7140/health answers 200; http://notify:8080 is refused.
The image was not built for this pull request.
```

## Review findings fixed

- Finding: a card would have carried the raw command, which can hold a password.
  - Fix: cards name the container, the matched word, the turn and the call id.
  - Evidence: `test_a_card_never_carries_the_command`
- Finding: athena's live `.env` would have overridden the new address.
  - Fix: both values synced.
  - Evidence: `sync_local_env_from_example.py --check` ok
- Finding: rows written during a restart or around midnight were never checked.
  - Fix: the position is saved, and the old day is finished first.
  - Evidence: `test_rows_written_while_down_are_read_after_a_restart`, `test_the_last_rows_of_a_day_are_read_after_midnight`
- Finding: queued cards were lost on a restart, and a retry could make a second card.
  - Fix: the queue is saved, and each card keeps one id.
  - Evidence: `test_a_failed_card_survives_a_restart_and_keeps_its_id`

- Finding (Orion, round 1): a caller-fence test failed and nobody had a ticket for it.
  - Fix: the test was stale. It expected a refusal before the request is read; the door has read the request line first since the health check was added. The test now sends a request. The door's tests also run in CI now; they did not before.
  - Evidence: `test_unknown_caller_is_refused_and_nothing_is_forwarded`; a live call to the running door from a caller that is not allowed got 403.
- Finding (Orion, round 1): rows read late could not be judged by the turn-id rule, and nothing counted them.
  - Fix: they are counted as `late_no_turn_id` in the daily file. No card.
  - Evidence: `test_rows_written_while_down_are_read_after_a_restart`
- Finding (the new CI job, first run): a piped `docker exec -i` through the door could be dropped while the command was still running. After the caller closed its input, nothing in the door kept the connection alive, and Python's memory cleanup could destroy it.
  - Fix: the door keeps a reference to each open connection until it ends.
  - Evidence: `test_a_piped_exec_survives_garbage_collection` failed before the fix and passes after.
- Finding (the new CI job, first run): the door's "record write failed" alarm was skipped in the first minute after a host boots.
  - Fix: the once-a-minute limit no longer starts at zero.
  - Evidence: `test_fault_is_published_on_a_freshly_booted_host` failed before the fix and passes after.
- Finding (Orion, round 2): after a stop that ran over midnight, the unread rows of the old day and the early rows of the new day never became cards.
  - Fix: at start the checker finishes every day since it last ran, then reads today from the first line. On the first run ever it also reads today from the first line (round 3).
  - Evidence: `test_rows_written_while_down_across_midnight_are_read`
- Finding (Orion, round 2): a path, a container name or a turn header is written by the caller, so it could carry a token into a card.
  - Fix: runs of 20 or more letters and digits are hidden, and a turn id that is not a UUID is not shown.
  - Evidence: `test_text_the_caller_writes_cannot_carry_a_token_into_a_card`
- Finding (Orion, round 2): no test showed what happens when the same card is sent twice.
  - Fix: a test on the database side. The second copy is skipped and the first stays.
  - Evidence: `services/orion-sql-writer/tests/test_notify_attention_retry.py`
- Finding (Orion, round 3): the first run skipped today's earlier rows; a crash during catch-up could count a day twice; a card did not say when its hits happened; the last minute before midnight was judged as late; the log did not name the card it sent.
  - Fix: all five, in `app/tripwires.py`.
  - Evidence: `test_a_crash_while_catching_up_does_not_double_anything`, `test_a_card_says_when_and_the_log_has_its_id`, `test_the_last_minute_before_midnight_is_not_judged_as_late`. A dry run on a copy of the 2026-12-15 record gave the same counts as the live checker: 15 refused, 4 settings prints, 6 risky commands.
- Finding (Orion, round 3): old door cards stay in the panel until someone dismisses them.
  - Not fixed: Juniper's decision, issue #5202.

## Restart required

Ask Juniper first. Orion's Docker calls fail while the door restarts.

```bash
scripts/safe_docker_build.sh orion-docker-door up -d --build
```

## Risks / concerns

- Severity: low
- Concern: cards could crowd the panel, which shows only the newest 50 (issue #5166).
- Mitigation: the daily alarms are grouped for 6 or 24 hours, and one setting turns any rule off.
- If the door is down across midnight, the rows of the old day since its last read are not checked.
- Issues opened: #5165, #5166, #5167, #5173, #5183, #5202. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5175
