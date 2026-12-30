# Quick ack, part 5: what was said on autopilot is kept, and the real reply repairs it

- **Date:** 2026-12-30
- **Status:** Juniper approved this build on 2026-12-30. A material change needs her yes. Builds on `2026-12-29-quick-ack-design.md` (PR #6067, live).
- **Where it comes from:** Orion's third review of PR #6067, and Juniper's question about the chat table.
- **Privacy:** every example is invented.

## The rule

A promise in a quick ack is not free. The real turn has to settle it: do it, take it on in Orion's own words, or take it back. Saying nothing about it is not allowed. The ack itself stays unchecked: no filter, no word list, no second model.

## Scope

Unchanged. Only a message of Juniper's on Hub's chat socket (desk or car) in mode Orion or Agent, on any model lane. Not curiosity, reading or outreach turns, the car's clock lines, the game page, rest notes, Quick or Story mode, or the HTTP chat route.

## What is built

1. **A table, one row per autopilot line,** written when the line is said and not at the turn's end: message id, session, kind (`ack` or `mutter`), words, time, how its turn ended, how it was settled. An ack that did not come in time is a row without words and with the reason. It replaces `client_meta.quick_ack` on the chat row. One copy, no fallback.
2. **Repair in the turn.** The motor prompt says the rule above. A promise that Orion takes on stands in the reply, so the existing promise ledger picks it up from there. Nothing goes into the ledger from the ack alone: Orion did not decide it.
3. **The judge says if it was settled.** It answers for the lines from before too, so a later reply alone never counts as proof. The turn-end judge already reads the ack. It gets one more typed answer: does the reply leave a promise or false claim of the ack standing? "I will get back to you" is settled by the reply itself. If something is left standing, the reply is never reduced to the small note, and the line is marked unsettled.
4. **A line that nobody settled comes back.** When a turn died or was put off, or left something standing, or was written before it knew of the line, the next turn in that thread is told the line and what happened, and settles it. When the judge says that this reply did not settle it either, or gave no answer, it comes back one more time, and then never (Juniper, 2026-12-30). A line whose own reply knew of it and was not checked comes back once. After a no of Orion's it does not come back either: that is an answer. If the turn that was told dies too, the next one is told.
5. **The page says it.** Under the quick line of a turn that failed or was stopped: no real answer came.
6. **The chat row.** It says when only the small note was shown. For each extra message it says where in `prompt` that message starts and how long it is.
7. **Orion's timeline** shows that a turn had autopilot lines and how the turn ended. No words are copied there, as for every other chat turn. Orion gets read access to the table.

## Acceptance checks

1. An ack that promises a reminder: the reply takes it on or takes it back, and the row says settled.
2. The same ack, then Stop: the row stays with "stopped", the page says that no answer came, and the next message in the thread gets a reply that settles it. When the judge says it is settled, the message after that does not hear of it again.
3. A miss is one row with its reason.
4. A Hub restart in the middle loses no line and doubles none.
5. No code reads or writes `client_meta.quick_ack` any more. Old rows with it stay readable.
6. No ack and no row for a curiosity run.

## Known limit

If Juniper never writes in that thread again, the line is not taken back in words. The page's note stays. Orion does not message her about it.

After the second telling the line never comes back, also when nobody knows if it was settled. The row says so.

When Hub finds no reply and no record of how a turn ended, "failed" is a conclusion. The row (`end_inferred`), Orion's prompt and the timeline say that nobody saw the end.

When Hub restarts just as Orion puts a message off, the table can not tell that from a no, so that line does not come back.
