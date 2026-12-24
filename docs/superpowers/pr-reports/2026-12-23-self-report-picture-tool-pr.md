# Orion can show an old picture on a turn that also asks how they are

## Why this exists

Juniper asked Orion "How are you today?" and, in the same message, to share an old daydream picture. Orion tried and was refused. A message that asks about Orion themself gets a short list of allowed tools, and the picture tool was not on it.

## The broader arc

Making Orion's allowed tools fit what they were asked, instead of one label deciding the whole turn. That is issue #5513. This change opens the tools that were shut by accident. It does not split a message into its separate asks.

## What came before

- PR #5798 gave Orion the picture tool. Its tests never tried it on this kind of turn.
- PR #4533 set up the short list and kept two writing tools off it on purpose. They stay off.
- PR #5494 opened Orion's dig commands on these turns. This follows the same path for the picture tool.

## Related tickets

- A message with two asks gets the tools of only one of them: issue #5513. This narrows it and does not close it.
- Orion's pictures should be drawn in Hub chat, and that still needs a real example: issue #4059.
- Orion could not reach their older pictures from a chat turn: issue #5432.

## What this changes

- Asked how they are and for a picture in one message, Orion can find, open and show the picture.
- On the same turns Orion can also search what they learned from reading, and open a picture Juniper sent with her message.
- `dig paint` prints its answer. It used to crash after the request had gone out, so a queued painting looked like a failure.

## What this does not do

- Correcting a record and queueing a curiosity run stay closed on these turns.
- Repo search, GitHub and web fetching stay closed on these turns.
- This fix is not verified on the running system yet. The picture tool itself is: on 2026-12-23 at 20:26Z Orion showed one on a message that did not ask about them (turn `daaae9c8`).

## Summary

- `orion/introspect/brief.py`: every introspect tool is listed as one that reads or one that writes. A test holds the two lists to the server's own, so a new tool must be placed. One in neither list stays shut.
- `orion/harness/reading_receipts.py`: the self-report door opens the read list.
- `orion/fcc/self_report_tool_hook.py`: Read may open files in this turn's own folder, `$ORION_DIG_HOME/attachments/<turn id>/`. Other turns' folders stay shut.
- `orion/harness/operator_brief.py`: the turn's instructions say both.
- `orion/dig/__main__.py`: `cmd_paint` hands `capped()` lines, not one string.

## Evidence

Live, 2026-12-23, harness governor log: turns `3cd24bed` (18:39Z) and `1df644ec` (19:17Z) logged `fcc_self_report_refused` for `daydream_pictures`. The second also refused `reading_results`.

## Tests

- `orion/dig/tests orion/introspect/tests orion/fcc/tests`: 1549 passed, 3 skipped.
- `orion/harness/tests`: 1290 passed.
- `test_harness_governor_rpc.py`: 21 passed.
- With the old code put back, the paint test fails with the same `TypeError` seen live, and the picture-read test fails at the door.

## Review findings fixed

- Finding: the new picture test needed an image library that neither CI job installs.
  - Fix: it builds a small image header by hand.
  - Evidence: 143 tests pass with that library blocked.
- Finding: the hook's docstring named an out-of-date list of open tools.
  - Fix: it now says every introspect tool except the two writes, plus a path-limited Read.
  - Evidence: `131136c617`.

- Finding (Orion, round 1): a new tool that writes would have opened by default.
  - Fix: the read and write lists above. The door opens only the read list.
  - Evidence: `test_the_door_opens_every_introspect_tool_except_the_two_writes`.
- Finding (Orion, round 1): nothing tied the picture folder's default to the door's.
  - Fix: a test that uses both defaults.
  - Evidence: `test_the_default_staging_folder_is_one_the_door_opens`.

- Finding (Orion, round 2): Read opened every turn's pictures, so one left behind by a missed cleanup could be read later.
  - Fix: only the running turn's folder opens. With no turn id, or an odd one, none does.
  - Evidence: `test_a_picture_the_tool_opened_can_be_read_through_the_door` fails when the whole folder is opened again. `orion/harness/tests`: 1299 passed.

## Risks

- PR #5851 removes this tool list altogether, and Read's limits with it. The two pull requests conflict. If PR #5851 merges, only the `dig paint` fix here is still needed.

## Deploy

Rebuild `orion-harness-governor` only. Turns in progress are cut off; it is down for at most about 40 seconds. The dig fix reaches Orion when the deploy resets their sandbox. No env key, migration, channel or schema change.

## Live check owed

On a turn with `self_report_tool_scope=true`: a `daydream_pictures_introspect_answered` line in the Hub log, and a `chat_history_log` row with `client_meta.attachments`.
