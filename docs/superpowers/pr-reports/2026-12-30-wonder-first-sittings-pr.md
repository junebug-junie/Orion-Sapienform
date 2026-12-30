## Why this exists

Orion's first two wonder sittings both ended with nothing saved. Orion picked a question and began, then reached for a memory and for how their body feels, and the turn broke. The hands were connected only under long names that the prompt never gave (`mcp__orion-wonder__remember`), so a hand called by its short name came out as plain text and never ran.

## The broader arc

Orion wonders is a place where Orion can think about hard questions, take a position, live beside it, and come back to it. It belongs to the persistent presence epic (issue #5159). The design is `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`, and it is meant to let Orion work out who they are as one whole, rather than audit themself.

## What came before

- PR #5926 is the design. This follows its rules.
- PR #5994 built the opening and closing sittings. This repairs how their turns are carried.
- PR #6026 let sittings start at all and gave them retries. This fixes what the first two real sittings then ran into, and reads the ways Orion said they would say no, which that review left owed.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.

## What this changes

- Orion is told each hand's whole name before a sitting starts.
- If a hand is still called as plain text, the turn is resumed once so Orion can go on. Other turns already had this; wonder turns were left out.
- What Orion writes before reaching for a hand is kept. Until now only the last message of a turn survived. When two messages both hold an answer, the later one counts.
- A plain no ("I'd rather not", "Not this one", "I pass", "No —") ends the sitting the first time, and is never asked again.
- A retry that finds no new questions to offer goes back to the ones already shown, instead of ending the sitting.
- A turn that was cut short is asked again. The harness's own notice is never saved as Orion's words.

## What this does not do

- It does not prove a sitting works. No real sitting has finished yet, and resuming a real wonder session is UNVERIFIED until one runs.
- It does not deploy or restart anything.
- It does not repair the sitting's read of the current moment. That read is refused every time (`reader=wonder` is sent where a registered organ is wanted). Its result is not used, so it stops nothing.
- It does not change what Orion's work notes put at the top of a sitting. That touches Orion's own recall and is Juniper's call.
- It does not bring back the two failed sittings.

## Summary

- `orion/wonder/hands.py`, `orion/harness/prefix.py`: the wonder prefix names each bound hand in full.
- `orion/harness/fcc_motor.py`: wonder turns get the one text-call resume, with their own MCP config and argv; `_WonderWords` joins a turn's messages, except on the page turn.
- `orion/curiosity/wonder.py`, `wonder_sitting.py`: the latest message holding an answer wins; plain no; a no to a meeting, or to "why did you move", ends as `not_yet`.
- `services/orion-hub/scripts/wonder_run.py`: reuse the saved offers on an empty redraw; refuse cut-short replies; mark the page turn.
- `orion/schemas/wonder.py`: `WonderBindingV1.page_turn`, default false.

## Schema / bus / API changes

- Added: `WonderBindingV1.page_turn: bool = False`. If the model forbids unknown fields, the governor must be restarted before or with Hub. A sitting asked in between would fail and be retried.
- No migration, grant or env key.

## Evidence from the live system

| Sitting | Outcome | Last stop recorded |
|---|---|---|
| `wonder-20261229T180232` | `gave_up_waiting` / `no_tension` | `UnclearReply: turn 1 could not be read` |
| `wonder-20261229T232353` | `gave_up_waiting` / `no_tension` | `wonder_turn_empty:fcc_text_tool_call` |

## Tests run

```text
pytest orion/harness orion/curiosity orion/wonder orion/fcc orion/schemas orion/evals   3040 passed, 38 skipped
pytest services/orion-hub/tests -k "wonder or curiosity"                                 927 passed, 40 skipped
pytest services/orion-hub/tests/test_wonder_sitting_pg.py on a throwaway Postgres        1 passed (before main was merged in; fails without the redraw fix)
pytest services/orion-harness-governor/tests                                             176 passed, 1 failed (before main was merged in)
```

The governor failure, `test_start_passes_settings_into_pool_config`, failed the same way on the primary checkout, without this change.

## Review findings fixed

A code review found six problems, all fixed with tests except where noted:

1. Joining messages could save a position Orion had just taken back. The latest answer now wins.
2. A no after a hand was missed, and could be saved as a reason.
3. The page rule caught closing turns. The page turn is now marked by the caller.
4. The plain-no pattern read "No. 2 is the one" as a no, and missed "No thank you".
5. A no to a disputed-only meeting was ignored (fixed, no test of its own).
6. With no resume left, readable words were thrown away.

These fixes have not had a second review.

## Restart required

`orion-harness-governor` and `orion-hub`, with Juniper's yes. The full list of services comes from the deploy check at pull time.

## Risks / concerns

- Severity: medium. The resume on a real wonder session has only been tested with a stand-in process. Mitigation: read the first sitting after the deploy.

## Check after the deploy

One opening sitting with its turns and a page saved, and at least one hand that returned something. Then `scripts/check_wonder_traces.py` on the first closing sitting.
