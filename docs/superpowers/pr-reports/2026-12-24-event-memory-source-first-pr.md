# Event memory: mark events in the original chat first

## Why this exists

Orion remembers true sentences that have lost their story. The merged design fixed that backwards: it cut each chat into one-sentence memories, then asked a model to sort the sentences back into events. Juniper pointed out that we still have the original chat, so the events should be marked there first.

## The broader arc

Event graph memory: `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`. It aims to let Orion remember whole events, ask about them once, and recall a detail together with what it was part of.

## What came before

- PR #5735 merged the first design. This changes its order of work.
- PR #5764 made memory cards show the Denver date. It is live and unchanged.
- PR #5777 built the story test, and PR #5834 put Juniper's five choices into it. The test asks her to sort ready-made memories, so part of it must be redone. Her choices are carried over.

## Related tickets

No open ticket is closed by this. The live memory writer never sends its JSON option to the model, and the design still relies on fixing that: issue #5809.

## What this changes

Nothing on the running system. The design now says: mark events in the original chat, join them across chats with a judge, then write the account and the memories from each event's own messages. It also lists what we already have for splitting chats, and tries those parts first.

## What this does not do

It builds nothing, and it approves no build. It does not change when a conversation ends. It does not change the story test's code yet, so Juniper should not start the story page.

## Summary

- Events are marked on whole original chats. Their messages need not be next to each other.
- Joining across chats copies the correction check: code picks candidates, a model answers up to three times, and only a unanimous yes acts.
- Code, not a model, decides which event a memory belongs to.
- During the shadow period today's memory writer is unchanged. Memories are placed by the quote they already store.
- Writing memories from events is now its own patch, with its own gate. Cards and recall move to Patches 4 and 5.
- The existing judges are scored first. If one is good enough, it is used instead of the new marking step.

## Outcome moved

None yet. This is a design.

## Current architecture

Measured read-only on 2026-12-24:

| Finding | Number |
|---|---|
| Usable tracked conversations, and their messages, all still stored | 257 and 1,663 |
| Active memories that rest on chat messages | 2,029 of 2,118 |
| Of those, memories that quote a message of their own conversation | 2,029 |
| Messages the live judge scored at 0.92 or more that split nothing, since 2026-10-07 | 22, in 19 of 149 conversations |
| Stored answers from Topic Foundry's judge | 0 |

## Architecture touched

None. Documents only.

## Files changed

- `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: the revision.
- `docs/superpowers/pr-reports/2026-12-24-event-memory-source-first-pr.md`: this report.

## Schema / bus / API changes

- None now. The proposal adds a fifth table, `memory_event_message`, and account sentences name messages instead of memories.

## Env/config changes

- None.

## Tests run

```text
None. Documents only.
```

## Evals run

```text
None. The first eval this proposes is the comparison of the existing judges.
```

## Docker/build/smoke checks

```text
None. Documents only.
```

## Review findings fixed

A subagent checked the document against the code. It found twelve faults, all fixed in the document. The fixes had no second review. The main ones:

- Finding: the three-vote rule could join two events that share one message.
  - Fix: only messages shared by all three answers form an event, and events are never connected through a shared message.
  - Evidence: section 3, step 1, and a new acceptance check.
- Finding: the shadow period would have run a different model call from the tested one.
  - Fix: it makes the tested call and throws its memories away.
  - Evidence: "Shadow period".
- Finding: joining needed people and places that are stored only with memories, which come later.
  - Fix: the marking step names them.
  - Evidence: section 3, step 1.
- Finding: an existing judge could never have met the design's own checks.
  - Fix: the rule for choosing one is rewritten, and each splitter is also scored with the join step.
  - Evidence: "First: try the judges we have".
- Finding: a failed build could not have been retried.
  - Fix: repairs get their own run id.
  - Evidence: section 3.
- Finding: her "That's right" could have confirmed a sentence resting only on Orion's words.
  - Fix: each citation says whose half it rests on, and such sentences are not on the card.
  - Evidence: sections 5 and 6.
- Finding: the correction check was described as fully in use. It only proposes.
  - Fix: corrected.
  - Evidence: `MEMORY_SUPERSEDE_APPLY=false` in the running orion-durable-runs.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Marking could be wrong, and then every memory written from that event is written in the wrong story.
  - Mitigation: the shadow period keeps today's writer, and Patch 3 has its own gate.
- Severity: medium. It uses more model calls for each conversation than today.
  - Mitigation: the test and the shadow period report GPU time before memories depend on it.
