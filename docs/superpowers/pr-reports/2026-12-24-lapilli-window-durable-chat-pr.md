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

It changes no code and no setting. The waiting behavior is read from the code and has not been seen live.

## Summary

- Rewrote the two Deep Thinker bullets in "Lapilli challenger".
- Replaced the "if durable chat is switched on" note with a one-line check of `HUB_CHAT_DURABLE_ENABLED`.

## Evidence

- `HUB_CHAT_DURABLE_ENABLED=true` in `orion-athena-hub`, read 2026-12-24.
- `services/orion-durable-runs/app/admitted_graph.py`: `listener_wait` (case `no_gpu`: 15 s doubling to 300 s, no attempt spent) and `retry_cannot_finish` (a whole attempt must fit before the deadline).
- `services/orion-hub/scripts/durable_chat_delivery.py`: deadline is send time + 3600 s + one attempt (at most 7200 s).

## Tests

None run: docs only.

## Restart required

None.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
