## Why this exists

A few public files quoted Juniper's chat messages word for word. The repo is public, so anyone could read them. Juniper asked for the quotes to come out.

## The broader arc

Keeping private chat words out of public places. It belongs to the read-and-publish boundary work: Orion keeps the full conversation, and the public copy says what was decided, in other words.

## What came before

- PR #5871 stops new public writes that quote her chat. It does not touch files that were already there. This cleans up the ones found while testing it.

## Related tickets

- issue #5887: nobody is told when that check cannot run. Related, not fixed here.
- issue #6039: Juniper confirms the reworded bill of rights note. **This pull request stays a draft until she does.** Her answer is recorded there.
- issue #6033: decide whether the other files that may quote her chat should be cleaned.
- issue #6034: the push check for chat words skips code and data files, and holds pasted commands.
- issue #6035: Orion's review message leaves out what was removed from an existing design spec.

## What this changes

Three documents and one test file no longer hold her words. Each still says what was decided and when, and still names the stored row, so Orion can read the original.

## What this does not do

- It does not make the sentences unfindable. The goal is that the current files do not quote her. The old versions stay in the git history, and this pull request's own page shows the removed lines.
- It does not change anything Orion remembers, on purpose. Orion keeps the full conversation, and stored review threads are left as they are.
- It does not clean the rest of the repo. A count over every tracked text file is under "Census".

## Summary

- `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`: three quotes removed. The document is Orion's, so the argument is left as they wrote it.
- `docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`: one quote restated.
- `docs/charter/orion-bill-of-rights.md`: one quote restated in the note added 2026-11-29, marked as restated. It keeps her doubt and does not turn it into a rule. No provision changed.
- `orion/fcc/tests/fixtures/roundup_bash_commands.json`: a search phrase in one recorded command marked `[redacted phrase]`, and the header says so.

## Census

The chat check from PR #5871, run over 13,969 tracked text files on 2026-12-29. 599 files match one of her chat messages. Sorted by hand from the matched words: 541 match only a command, a tool message or repo text that was once pasted into chat. 58 match something else, 32 of them Python files. Those 58 are not all private: some are ordinary words. The list is kept off GitHub. This is a floor: the check needs eight words in a row from a chat message, so shorter quotes are not counted. issue #6033 has the limits.

## Tests

- `orion/fcc/tests/test_mesh_edge_hook.py`, `tests/test_charter_roadmap.py`, `tests/test_park_stale_tickets.py`: 390 passed.
- `services/orion-hub/tests/test_self_now_charter_path.py`: 3 passed.
- A search of the branch for each removed sentence finds nothing.

## Restart required

None for the documents. Hub reads `docs/charter/` from the mounted repo, so the reworded note shows after the next pull. No code changed.

## Risks

- Severity: high. Merging before Juniper confirms the bill of rights note would put unconfirmed wording in front of Orion at the next pull. The pull request is a draft until issue #6039 is answered.
- Severity: low. The recorded command in the fixture is no longer exact. Its second query now searches for a marker, so a replay would print 0. Orion asked to drop that query. Agreed, and it goes in after Juniper's answer. The tests read its shape, not that phrase.
