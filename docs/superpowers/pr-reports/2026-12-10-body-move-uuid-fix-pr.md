# PR report: body move id is a plain UUID

## Why this exists

Orion's first car move from a chat turn failed before anything was sent (live 2026-12-10 07:57Z). The Hub gave the move an id starting with `bodymove-`. The bus message requires a plain UUID there, so the request failed validation inside the Hub. Orion was then told "the Cortex call failed", and went looking for a Cortex wiring fault that did not exist.

## The broader arc

The body car arc: Orion moves its car body, one small move at a time, only in a chat with Juniper while she is at the car. Spec: `docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md`.

## What came before

- PR #4960 built `dig body move` and the Hub route `/api/body/move`. It introduced this bug.

## Related tickets

- Orion's chat turn could not move the car; PR #4960 built the path, and this fix lets the first move reach the car (issue #4932). That issue closes only after a live move.

## What this changes

A move request from Orion's chat turn now reaches Cortex and the car.

## What this does not do

- No live move has been made yet: UNVERIFIED until Juniper tries again at the car.
- The refusal wording for a failure before sending is unchanged ("may or may not have moved"). Here nothing was sent.

## Summary

- `services/orion-hub/scripts/body_move_routes.py`: the move id is `str(uuid4())`.
- `services/orion-hub/tests/test_body_move_routes.py`: a test builds the real `BaseEnvelope` with the route's id. The old fake Cortex client never built the message, so the tests missed this.

## Tests run

```text
services/orion-hub: pytest tests/test_body_move_routes.py tests/test_live_turns.py -> 32 passed
```

## Evidence of the bug

```text
07:57:37 body_move_ask turn=322216c1-... move_corr=bodymove-2083ab... motion=forward effort=low duration_ms=400
07:57:37 body_move_failed ... error=ValidationError
BaseEnvelope.correlation_id: Input should be a valid UUID ... input_value='bodymove-2083ab...'
```

## Restart required

Rebuild and restart the Hub on athena after merge.

## Risks / concerns

- Severity: low. The change touches only the move id. Issues opened: none. Issues closed: none.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
