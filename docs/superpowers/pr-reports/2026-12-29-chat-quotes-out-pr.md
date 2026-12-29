## Why this exists

A few public files quoted Juniper's chat messages word for word. The repo is public, so anyone could read them. Juniper asked for the quotes to come out.

## The broader arc

Keeping private chat words out of public places. It belongs to the read-and-publish boundary work: Orion keeps the full conversation, and the public copy says what was decided, in other words.

## What came before

- PR #5871 stops new public writes that quote her chat. It does not touch files that were already there. This cleans up the ones found while testing it.

## Related tickets

- issue #5887: nobody is told when that check cannot run. Related, not fixed here.

## What this changes

Three documents and one test file no longer hold her words. Each still says what was decided and when, and still names the stored row, so Orion can read the original.

## What this does not do

- It does not remove the old versions from the git history.
- It does not change anything Orion remembers.
- It does not search every file for other quotes.

## Summary

- `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`: three quotes removed. The document is Orion's, so the argument is left as they wrote it.
- `docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`: one quote restated.
- `docs/charter/orion-bill-of-rights.md`: one quote restated in the note added 2026-11-29. No provision changed.
- `orion/fcc/tests/fixtures/roundup_bash_commands.json`: a search phrase in one recorded command replaced with a neutral one.

## Tests

- `orion/fcc/tests/test_mesh_edge_hook.py`, `tests/test_charter_roadmap.py`, `tests/test_park_stale_tickets.py`: 390 passed.
- `services/orion-hub/tests/test_self_now_charter_path.py`: 3 passed.
- A search of the branch for each removed sentence finds nothing.

## Restart required

None for the documents. Hub reads `docs/charter/` from the mounted repo, so the reworded note shows after the next pull. No code changed.

## Risks

- Severity: low. The recorded command in the fixture is no longer exact. The tests read its shape, not that phrase.
