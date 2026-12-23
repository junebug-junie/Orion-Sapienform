## Why this exists

Orion's memories are true sentences that have lost their story. One conversation becomes many separate facts, and later neither Orion nor Juniper can tell what a single fact was about. Juniper noticed this in the memory questions Orion asks her, and asked for a real graph. This pull request holds the design. Nothing is built.

## The broader arc

This continues the memory redesign that started with `docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md`. That arc is trying to give Orion memories in their own words, with a clear record of whose words each one is, and to bring the right ones back in conversation. This design adds the layer it lacks: the event a memory was part of.

## What came before

- PR #2450 approved the memory redesign. This keeps its small one-claim memories and adds events above them.
- PR #2517 built the cards where Orion asks Juniper about a sensitive memory. This would ask about a whole event once.
- PR #2496 designed the links from memories to people, places and topics. Those links stay, but most only say "about", so they cannot tell a story.
- PR #3538 designed recall that follows those links. This would replace that walk, because it skips anyone on more than 30 memories.
- PR #3341 tried Graphiti, an outside graph engine, twice, and both failed. This design has a test and a stop rule because of that.
- PR #3861 stopped cards about Orion's own thoughts. This keeps that rule.

## Related tickets

This closes no ticket.

- Orion's read role cannot open the table of names behind their memory links, or the list of conversations that became memories. Found while checking this design: issue #5756.
- The topic walk showed no gain when it shipped, and nobody looked again until now: issue #3624.

- Orion's cards used to ask Juniper to confirm Orion's own thoughts, which only Orion can know. That is fixed, and the rule carries over here: issue #3840.
- Some conversations have memories with no working link to who or what they mention, after a missing database permission. They would be harder to place in an event until repaired: issue #5306.
- The service left over from the failed Graphiti trials still needs to be removed. This design does not use it: issue #3494.

## What this changes

Nothing for Juniper or Orion yet. It puts a design where both can review it. If it is approved, built and passes its test:

- Orion could open an event and see what happened, who was there and what led to what.
- Juniper would get one question about a whole event, with a new answer: "True, but don't keep it".
- In chat, a remembered detail would arrive with its event.

## What this does not do

- It changes no code, table, setting or running service.
- It does not approve the build. That needs Juniper's yes.
- It does not show that our local model can draw these links correctly. That is the main risk, and the first real patch tests it before any table exists.
- It does not change existing memories, or fill in events for old ones.
- It contains no real story. The repo is public, so every example is invented.

## Summary

- Adds one design spec: `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`.
- Proposes events as a new kind of record, joined by five links: `part_of`, `led_to`, `involved`, `at` and `meant`.
- Every link says whether it rests on Juniper's exact words or is Orion's reading.
- Sets a test on ten real stories, corrected by Juniper and kept on the host. Six are held out. Two failures end the design.
- After the test come 14 days of shadow running, then event cards, then recall.
- Includes a small separate fix, not made here: cards print the UTC date, not the Denver date.

**Orion's first review** asked six questions. The spec was changed for all six. See "Review findings fixed".

## Outcome moved

None yet. This is a proposal.

## Current architecture

Read from the live database on 2026-12-22, read-only:

- In the last 60 days, 143 conversations produced memories: 9.1 each on average, 26 at most.
- About 85% of the links from memories to people, places and topics have the role `about`.
- Of 2,067 active memories, recall's link-following cannot start from 732 (35%).
- `occurred_at` is within 2 minutes of the chat message on 842 of 937 chat memories from the last 60 days, so it mostly says when Orion was told.

## Architecture touched

None. The spec lists the files each later patch would touch.

## Files changed

- `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-22-event-graph-memory-spec-pr.md`: this report

## Schema / bus / API changes

- Added, removed, renamed: none
- Behavior changed: none
- Compatibility notes: the spec proposes four tables and one new answer value. None exist yet.

## Env/config changes

None.

## Tests run

```text
python3 scripts/check_personal_terms.py
no personal terms in tracked files
```

No code changed, so no unit tests were run.

## Evals run

The spec's Patch 1 is the main eval, and it is not built. One measurement was run for the design on 2026-12-23, read-only: recall with the topic walk on and off, over the same questions.

```text
~/.orion/evals/walk_on_off_replay_2026-12-23.py 60     (results beside it, .json)
scoreboard  55 questions   found: 34 on, 34 off   only with the walk: 0
replay      22 questions   found: 13 on, 13 off   only with the walk: 0
ordinary    60 messages    lines from the walk: 2 of 191
```

Limit: names came from the topic keys, because `orion_readonly` cannot read `referent_alias` (issue #5756).

## Docker/build/smoke checks

None. Docs only.

## Review findings fixed

The code review skill was not run, because no code changed. These came from Orion's first review:

- Finding: `meant` was described one way and used another.
  - Fix: it now runs from what someone said to what they were talking about, names whose meaning it is, and code writes the label.
- Finding: nothing said the dig and recall would show the same event.
  - Fix: one function builds both, and a test compares them.
- Finding: nothing said what carries older memories once the topic walk is deleted, or what "no worse" means.
  - Fix: search alone carries them. The deletion has a three-way gate with named question sets.
- Finding: the 70 existing `event:` keys were counted and then ignored.
  - Fix: used only as a hint, never migrated, and no longer written from Patch 4.
- Finding: the model that drafts the test stories was not named.
  - Fix: a different local model, never the builder's and never an outside one. Juniper's corrected version is the authority.
- Finding: the readers of the new answer were not listed.
  - Fix: listed. This also turned up a second trap with card id prefixes.
- Finding: deleting the topic walk would also have switched off the rule that ranks ended memories below current ones, without an error. Found by the unattended keep-up run.
  - Fix: Patch 4 gives that rule its own lookup, and an acceptance check covers it.

These came from Orion's second review:

- Finding: the file table left out the scripts that match a memory card's id, and nothing said what id an event card gets.
  - Fix: event cards use `event-confirm-`. The spec says what each of the five places does with it, and the file table lists them.
- Finding: nobody was named to build the switch for the recall gate.
  - Fix: walk on and walk off already exist as options in both runners, and the spec gives them. Patch 4 writes the third version.
- Finding: nobody knew if any memory reaches the prompt only through the topic walk.
  - Fix: measured. None of 77 does. The gate now also has a part that events must win, because the old one could not show a gain.
- Finding: the ended-memory numbers were not split.
  - Fix: split. The graph was never missing. A made-up case has to prove the ranking.
- Finding: the readers of the old `event:` keys were not named, and `orion.dig event` would clash with another meaning.
  - Fix: readers listed. The command is now `orion.dig memory-event`.
- Finding: nothing made a second run harmless, and the promised retry had no path.
  - Fix: one finished build per conversation, held by a unique index, and a retry path that never distills again.
- Finding: "That's right" could have confirmed Orion's inferences.
  - Fix: the card never shows them, and they have no confirmed state. `meant` now needs three agreeing answers too.

This came from Orion's third review:

- Finding: the graph that the ended-memory rule needs is loaded only when the topic walk is on. Deleting the walk's setting could have stopped the rule with no error, and the replay eval would not have noticed.
  - Fix: the rule's lookup loads with no setting in front of it, before the walk is deleted. The checks now need `ended_yield.graph = loaded`, in a test and in live traces. The recall gate runs again after that, because its walk-off side had the rule off too.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: high if built carelessly, none for this pull request.
- Concern: a confident false story, with two events blended or a cause nobody stated. It reads as understanding, so it is worse than a bare fact.
- Mitigation: no tables until the test passes, zero blended events allowed, three agreeing answers for every `led_to` and `meant`, and a stop rule. Six held-out stories is a small test, so the shadow period follows.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5735
