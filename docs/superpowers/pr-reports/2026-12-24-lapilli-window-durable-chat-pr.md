## Why this exists

The runbook for the Lapilli test on hecate says a Deep Thinker message sent during the test fails after 5 minutes. That stopped being true today: Juniper's chat messages now keep trying for about an hour. The page is `docs/runbooks/hecate-deep-thinking.md`.

## The broader arc

Trying Tinfield-1 (served by Lapilli) as a challenger to the current Deep Thinker model on hecate. The design is `docs/superpowers/specs/2026-12-23-lapilli-tinfield-hecate-2x-3x-v100-design.md`.

## What came before

PR #5854 added the Lapilli service, its model pack and the test steps. PR #5857 turned on durable chat turns in Hub, which changed what a waiting message does. This corrects the first for the second.

## Related tickets

No ticket. PR #5854's runbook asked for this correction if durable chat went on before the test.

## What this changes

Someone running the test can now tell people the right thing: a Deep Thinker message waits, asks again by itself for about an hour, then shows an error. Later messages in the same Hub lane wait behind it, and Stop ends it. A turn that loses its model halfway uses one of its 3 attempts.

## What this does not do

It changes no code and no setting. One 15-second wait was seen live on 2026-12-24. The hour-long wait and the error at its end are read from the code only.

## Summary

- Rewrote the two Deep Thinker bullets in "Lapilli challenger".
- Replaced the "if durable chat is switched on" note with a one-line check of `HUB_CHAT_DURABLE_ENABLED`.

- Added the results of the first test window (2026-12-24) under `docs/bench/2026-12-24-lapilli-tinfield-hecate/`: it runs and is fast, 36 of 36 context cases, 11 of 12 quality tasks (the line was 12). vLLM is back as the default.

## Evidence

- `HUB_CHAT_DURABLE_ENABLED=true` in `orion-athena-hub`, read 2026-12-24.
- `services/orion-durable-runs/app/admitted_graph.py`: `listener_wait` (case `no_gpu`: 15 s doubling to 300 s, no attempt spent) and `retry_cannot_finish` (a whole attempt must fit before the deadline).
- `services/orion-hub/scripts/durable_chat_delivery.py`: deadline is send time + 3600 s + one attempt (at most 7200 s).

- `durable_resource_events`, run `chat-0fa6846f-a656-4eb8-86ac-99eda302767c`: one `run.listener_wait` at 2026-12-24 09:04:01Z, `case` `no_gpu`, retry 15 s later, `attempts_spent` 0. `chat_turn_path` shows it answered at 09:13:10Z on attempt 1.

## Review findings fixed

- Orion, first review: the 15 s wait was not explained, the lanes were unclear, and no rows were named to check it. All three are now on the page.

## Risks

- A tool call inside a lost attempt can run twice (for example a picture). The "done for this message" keys cover the chat record, reply act, promises and voice, not tools. This is how PR #5857 works; nothing here changes it.

## Tests

None run: docs only.

## Restart required

None.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
