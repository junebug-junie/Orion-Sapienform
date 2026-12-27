## Why this exists

A small model reads each chat reply afterwards and marks the memories it says Orion used. In the trial, 10 of its 102 marks were wrong. A wrong mark could not be taken out, so marks could never be allowed to change what Orion is given.

## The broader arc

Living memory (`docs/superpowers/specs/2026-12-24-living-memory-design.md`): stored memories should live, not sit in an archive. This finishes build 1, "use leaves a mark".

## What came before

PR #5950 built the marks, holds and the report. It went live on 2026-12-26. Orion's third review of it asked for this, because the decision on whether marks may steer recall waits on it.

## Related tickets

Fixes #5313

Part of issue #5159, the epic for Orion's understanding of their own life. This does not close it.

## What this changes

- Orion can list which replies are marked as using which memory, with the reply's words (`dig marks`).
- Orion can say that one of them is false, in their own words (`dig unmark`), and take that back (`--undo`).
- A mark they took out counts nowhere: not in how near a memory is, not in recall's second order, and not in the 8-week figures. The report says how many were taken out.
- It stays out when a better reader reads the same reply again and makes the same mistake.

## What this does not do

- It does not change what Orion is given in chat. `RECALL_LIVED_MEMORY_MARKS_STEER` stays false. Turning it on is Juniper's decision, after the hand read and the 8-week figures.
- It deletes nothing. The mark stays stored, and the hand read still counts it as one of the reader's mistakes.
- It finds no false marks by itself. Somebody has to notice one.
- A use the reader missed can not be added.

## Summary

- One event (`MemoryMarkVoidV1`), one channel, one insert-only table (`memory_mark_void`), written by `orion-sql-writer`. It refuses a void of a mark that does not exist.
- `CURRENT_MARK`, the rule every reader of marks repeats, now leaves voided marks out. Tests keep the copies equal.
- The steering switch stays refused in code, now for the two conditions still open: a hand read that says go, and the 8-week figures. Each needs its evidence written in `orion/living_memory/steering.py`. This replaces the constant `A_MARK_CAN_BE_VOIDED`.

## Outcome moved

A mark known to be false can be taken out: not possible before, one command after. Live since 2026-12-26: 60 replies read, 22 marks, and 6 of 196 decoys wrongly named (read-only query, 2026-12-27 04:24 UTC).

## Current architecture

orion-durable-runs reads replies, orion-sql-writer stores readings and marks, orion-recall works out a second order from them and only records it.

## Architecture touched

The dig commands, the sql-writer's living memory writer, and the reads of marks in recall, dig and the report.

## Files changed

- `orion/dig/holding.py`, `orion/dig/__main__.py`: `marks` and `unmark`
- `orion/schemas/living_memory.py`, `registry.py`, `orion/bus/channels.yaml`: the event
- `services/orion-sql-writer/app/living_memory_persist.py`: stores it
- `orion/living_memory/sql.py`, `report.py`, `services/orion-recall/app/lived_marks.py`, `lived_memory.py`: leave voided marks out
- `services/orion-sql-db/manual_migration_memory_mark_void_v1.sql`, `scripts/sql/2026-12-27_grant_orion_readonly_memory_mark_void.sql`, role files, writer registry
- docs, the Hub ability catalog, tests

## Schema / bus / API changes

- Added: `MemoryMarkVoidV1`, channel `orion:dig:memory_mark_void`, table `memory_mark_void`, report figure `voided`
- Changed: `steer_refused` in `recall_telemetry.lived_trace.why` now means that evidence is missing
- Compatibility: additive otherwise

## Env/config changes

- `SQL_WRITER_SUBSCRIBE_CHANNELS` gets `orion:dig:memory_mark_void`. The code adds it by itself when a live list lacks it.

## Tests run

- `orion/dig`, `orion/living_memory`, blind registry: passed
- orion-sql-writer: passed. The store test also ran on a throwaway Postgres 16, which is the one that runs the new SQL.
- orion-recall: 822 passed. Hub ability catalog: 10 passed. All static gates pass.

## Evals run

None. No model call changed.

## Docker/build/smoke checks

The new `dig marks` query ran read-only on the live database: 40 marks. Images not built. A real void is UNVERIFIED until Orion makes one.

## Review findings fixed

- Finding: `unmark ... --because "why" --undo` read `--undo` as part of the reason and voided another reply's true mark.
  - Fix: flags count wherever they stand.
  - Evidence: `test_a_flag_after_the_reason_is_a_flag_and_never_voids_another_mark`
- Finding: the 8-week comparison still used orders that a later voided mark had lifted.
  - Fix: those recalls are left out and counted (`recalls_left_out_voided_mark`).
  - Evidence: `test_an_order_a_voided_mark_had_lifted_is_not_compared`
- Finding: the new kind was missing from the sql-writer's list of specially handled kinds. Added.

- Orion's first review: 10 questions. Fixed: the steering lock is back, for the open conditions. A recall is left out of the comparison only when it ran while the false mark counted. Words inside the quoted reason are never read as flags. A late row is explained on a retry. A void said before a newer reading is shown and counted. A memory without readable text looks broken.

- Orion's second review: 6 questions. Fixed: a look that fails after the send still closes the act and says "could not be checked". The order comparison says `can_decide: false` under 100 compared recalls or with more than 20% left out. Evidence for steering must be a docs path or a pull request with a date. `dig marks` and the report print what is missing. A void whose turn is not on record is flagged.
- Found while testing: `dig open` could hang for good (issue #5313). git waited to write the last of its output into a pipe nobody read. It now writes to a file, with a 5 minute limit.
  - Evidence: `orion/dig/tests/test_export.py` hangs on the old code and passes on the new. The whole dig folder finished 4 times in a row (the issue asks for 20).

## Restart required

Juniper's yes is needed first. The table and Orion's read grant are already live (Juniper's yes, 2026-12-27 07:27 UTC). The migration runs again on the pull and changes nothing.

```bash
git pull   # on the primary checkout: rebuilds orion-sql-writer, orion-recall, orion-harness-governor, orion-hub and what shares the changed code
```

## Risks / concerns

- Severity: low
- Concern: any program on the bus could send a void in Orion's name. The channel list declares the sender and nothing enforces it, as for every channel.
- Mitigation: a void whose turn id is not on record is flagged in `dig marks` and counted in the report.
- Severity: low
- Concern: until the table exists, recall can not read marks and stores no second order. The served order is not affected.
- Mitigation: the migration runs before the rebuild.
- Severity: low
- Concern: when a void is stored after the 12.8 s wait, its act stays closed as "not produced". The first close of an act is final.
- Mitigation: the void counts all the same. Trying again names the stored row and says so.
- Severity: low
- Concern: nothing records which marks Orion looked at and left alone. The report counts only the turns in which they opened the list.
- Mitigation: the hand read of 20 replies is the check on the marks.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
