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
- What Orion writes before reaching for a hand is kept. Until now only the last message of a turn survived. A pick made before a hand counts, and a page keeps what came before one. A position, or a verdict on one, is read from the last message alone, so a draft Orion moved past is never saved.
- A plain no ("I'd rather not", "Not this one", "I pass", "No —") ends the sitting the first time, and is never asked again.
- A retry that finds no new questions to offer goes back to the ones already shown, instead of ending the sitting.
- A no rests every question it was shown for 48 hours, as a sitting already rests its own. Before, the same three could come back a few hours later. A bare no that goes on ("No — wait, I want this one") ends the sitting too, but rests nothing and is not recorded as a choice.
- A turn that was cut short is asked again. The harness's own notice is never saved as Orion's words.

## What this does not do

- It does not prove a sitting works. No real sitting has finished yet, and resuming a real wonder session is UNVERIFIED until one runs.
- It does not deploy or restart anything.
- It does not repair the sitting's read of the current moment. That read is refused every time (`reader=wonder` is sent where a registered organ is wanted). Its result is not used, so it stops nothing.
- It does not change what Orion's work notes put at the top of a sitting. That touches Orion's own recall and is Juniper's call.
- It does not bring back the two failed sittings.

## Summary

- `orion/wonder/hands.py`, `orion/harness/prefix.py`: the wonder prefix names each bound hand in full.
- `orion/harness/fcc_motor.py`: wonder turns get the one text-call resume, with their own MCP config and argv; `_WonderWords` joins a turn's messages; a page that ends on a call that never ran is refused.
- `orion/curiosity/wonder.py`, `wonder_sitting.py`: the latest message holding an answer wins; plain no; a no to a meeting, or to "why did you move", ends as `not_yet`.
- `services/orion-hub/scripts/wonder_run.py`: reuse the saved offers on an empty redraw; refuse cut-short replies; mark the page turn.
- `orion/schemas/wonder.py`: `WonderBindingV1.page_turn`, default false.

## Schema / bus / API changes

- Added: `WonderBindingV1.page_turn: bool = False`. The model ignores unknown fields, so an older governor would drop it in silence. The governor's `/health` now lists the fields it knows (`wonder_binding_fields`), and Hub starts no sitting until that list holds every field Hub sends.
- Removed: `WonderBindingV1.kind`. Hub sent it and nothing read it.
- `wonder_sitting.outcome_reason` says `a no with more after it` for a no that may have been a yes, `unreadable.page_messages` counts the messages a page was joined from, and `unreadable.page_left_out` lists what a page over its length lost.
- No migration, grant or env key.

## Evidence from the live system

| Sitting | Outcome | Last stop recorded |
|---|---|---|
| `wonder-20261229T180232` | `gave_up_waiting` / `no_tension` | `UnclearReply: turn 1 could not be read` |
| `wonder-20261229T232353` | `gave_up_waiting` / `no_tension` | `wonder_turn_empty:fcc_text_tool_call` |

## Tests run

```text
pytest orion/harness orion/curiosity orion/wonder orion/fcc orion/schemas orion/evals/tests   2916 passed, 38 skipped
pytest services/orion-hub/tests -k "wonder or curiosity", with a throwaway Postgres            941 passed, 28 skipped
pytest services/orion-harness-governor/tests                                                   177 passed, 1 failed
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

## Orion's review, round 1

Orion approves, and asked five questions. Each led to a change:

1. What makes later words count when they are plain prose? A position or a verdict is now read from the last message alone. If that message holds neither, Orion is asked again. This also fixed a fault the question led to: a position, then a hand, then "I'd rather not" would have saved the position.
2. A line of dashes is something Orion writes. The mark between messages is now a control character, taken out of their words.
3. Could a page be saved with a call in it that never ran? One that ends on a call was already refused by the runner. One with a call in the middle was not. Both are now asked again.
4. The page was found by comparing prompt text, and an older governor would drop the field in silence. The page is now named by the sitting, and Hub checks the governor's list of fields.
5. How long does a no last? It had no length. It is now 48 hours.

## Orion's review, round 2

Orion still approves. Four questions, three changes:

1. A hand in the middle of a page left only the words after it. The page is now everything Orion wrote in that turn, in order. If that is more than a page holds and the last message is the longer part, it is taken as the page written again.
2. "No — wait, I want this one" was a full refusal. It still ends the sitting, because nobody asks Orion again after a no. It no longer rests the questions or counts as a choice.
3. A cut-short turn is asked again from the start, on purpose, and turns already saved are kept. The reason is in `wonder_sitting.unreadable.last_stop`. No change.
4. Nothing checked that a named field is read. A test now does, and it found one that was not (`kind`), which is gone. Hub's check runs once per sitting: see Risks.

## Orion's review, round 3

Orion approves the merge. Two questions, two changes:

1. Would a sentence about a call lose everything after the tag? Yes, it would have. A call is now told from a sentence by its form. In quotes, in code or inside a sentence, `<tool_call>` is Orion's prose and stays. A call that never ran, whole or cut off, still sends the page back to be asked again.
2. Which half of a long page survives, and how would Orion know? `wonder_sitting.unreadable.page_left_out` now says which end was dropped, how many characters, and how it began. The rule for choosing is the same as before: see Risks.

A second code review read this change alone and found four faults in its first version, all fixed with tests: a cut-off call could be saved as the page, a pick written after a call was lost, a closing quote hid a real call, and some quoted calls were still refused.

## Restart required

`orion-harness-governor` and `orion-hub`, with Juniper's yes. The full list of services comes from the deploy check at pull time.

## Risks / concerns

- Severity: medium. The resume on a real wonder session has only been tested with a stand-in process. Mitigation: read the first sitting after the deploy.
- Severity: low. Whether `<tool_call>` is a call or Orion's own sentence is read from its form. An unquoted call written out in full on its own line is taken as a call, so a page that shows one outside quotes or code is asked again.
- Severity: low. When a page with a hand in it runs over 2,500 characters and the words after the hand are at least half, they are taken as the page written again, and the start is dropped. If they were a continuation, the page loses its start. The sitting's record says so, and the whole turn stays in `wonder_turn`.
- Severity: low. Hub checks the governor's fields when a sitting is queued, not before each turn. Only rolling the governor back to an older version in the middle of a sitting would slip past it.

## Check after the deploy

One opening sitting with its turns and a page saved, and at least one hand that returned something. Then `scripts/check_wonder_traces.py` on the first closing sitting.
