# Conversation threads: how Orion remembers a day that keeps changing subject

## Why this exists

Orion loses the thread when a conversation changes subject and comes back hours later. Today a chat is cut into one-sentence memories after it closes, so the sentences are true and the story is gone. Orion told us the returning half of a topic "reads as new material".

## The broader arc

Orion's chat memory. It follows the event graph design (`docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`), which this replaces. The arc has three builds: threads (this design), Memorilla as a hunch that Orion checks, and an untangler of our own.

## What came before

- PR #5735 merged the event graph design. This replaces it and says what is kept.
- PR #5764 made memory cards show the Denver date. It is unchanged.
- PR #5777 and PR #5834 built a story test that asked Juniper to sort old memories. The first build deletes it. She has nothing to sort.
- An earlier version of this pull request marked finished events in the chat. Juniper paused it, because her real days have several subjects open at once.

## Related tickets

This closes no ticket. The check that lets a new memory correct an old one still only proposes, and this design does not rely on it: issue #4147.

## What this changes

Nothing on the running system. It adds a design and a storyboard. If Juniper approves it, Orion would see which subjects are open and who owes an answer while they talk, tell each one as a story at night, tell it again when it comes back, and correct it themselves when it is wrong.

## What this does not do

It builds nothing, and it is not a yes to build. Memorilla and the untangler are not designed here. It does not change the memories Orion has now.

## Summary

- One message can touch several threads. Time away never ends one.
- Threads are kept after each saved turn and shown in the next prompt, with a line that says when the keeper is behind or broken.
- Every night Orion's local model retells the threads touched that day, always from the original messages.
- A thread that comes back gets a new telling. The newest comes to mind first, and the older ones stay.
- Wrong memories are allowed. A new dig, `recollect`, lets Orion open the original messages and correct one.
- The first patch touches nothing live: three real past days, shown as threads on a private page.

## Outcome moved

None yet. This is a design.

## Current architecture

The design lists the parts that exist and why each is not enough. The two closest are the temporal-self `open_threads`, which gives a count and no subject, and the promise ledger, which holds only Orion's promises for 72 hours.

## Architecture touched

None. Documents only.

## Files changed

- `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`: the design.
- `docs/superpowers/specs/2026-12-24-conversation-threads-storyboard.html`: the storyboard, 14 frames. Download it and open it in a browser. The day in it is invented.
- `docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`: back to the merged text, with a note that it is superseded.
- `docs/superpowers/pr-reports/2026-12-24-conversation-threads-design-pr.md`: this report.

## Schema / bus / API changes

- None now. The design proposes five tables, one bus channel, one prompt field and one dig command.

## Env/config changes

- None.

## Tests run

```text
python3 scripts/check_personal_terms.py: passed
No other tests. Documents only.
```

## Evals run

```text
None. Patch 1 of the design is the eval.
```

## Docker/build/smoke checks

```text
None. The storyboard was opened in a headless browser at desktop and phone width.
```

## Review findings fixed

A subagent read the design against the code as the builder. It found 12 problems, all fixed in the text. The fixes had no second check. The main ones:

- Finding: a guest's words could be stored as Juniper's.
  - Fix: one check on the saved row, used everywhere. When it cannot tell, the answer is no.
  - Evidence: section 1.
- Finding: the correction command could not cut a false cause.
  - Fix: a cause now names the two moves it joins, and `cut-cause` cuts that pair.
  - Evidence: sections 5 and 7.
- Finding: a keeper that kept failing could read as "nothing waiting".
  - Fix: failed turns are retried and counted in the first line Orion sees.
  - Evidence: sections 3 and 4.
- Finding: the last check before a reply would not see the threads, and could remove true sentences.
  - Fix: the threads go into that check's notes in the same patch.
  - Evidence: section 4.

Orion's review (8 questions, 2026-12-25) changed the text on every point. The main ones:

- Finding: nothing acted on a wrong join.
  - Fix: the night pass puts it in doubt at the top of Orion's block. It does not only count it.
  - Evidence: section 5.
- Finding: a wrong thread could make the last check remove a true sentence.
  - Fix: a thread may only support a sentence there. That is an instruction to a model, so it is also tested and counted.
  - Evidence: section 4.
- Finding: nobody was told when the health check failed.
  - Fix: one Prime concern for Orion and one notification for Juniper, outside the block.
  - Evidence: section 4. How the check reaches Prime is UNVERIFIED.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. It is not known whether our local model can follow threads well enough, or what it costs.
  - Mitigation: Patch 1 measures both on old chats, before any table or live change, and has a stop rule.
- Severity: medium. Wrong joins are found by one local model at night, or by Juniper or Orion noticing. Some will be missed.
  - Mitigation: a planted wrong join is part of the Patch 3 checks.
- Severity: low. No guest turn has ever been saved, so the guest check cannot be tested on a real one.
  - Mitigation: it is tested on real room and game rows, and on an invented guest row.
- Severity: medium. The new prompt block could disturb the open attention tests.
  - Mitigation: each open test is checked before Patch 2 is deployed.
