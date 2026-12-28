## Why this exists

Issue #5450 asked someone to verify the first live chore turn by hand, because "no automated
canary exists today." Verified live on 2026-12-28 (results below). The canary now exists too:
`scripts/check_chore_turn_live.py`, the same three checks the issue listed, in one script.

## The broader arc

The Orion chores arc (`docs/superpowers/specs/2026-12-18-orion-chores-design.md`): Prime is
offered one open GitHub issue a day, may say no, and a yes gets up to two hours and a draft
pull request. PR #5425 built the offer, PR #5603 fixed the `requests` import that blocked every
offer live, and #5450 was the standing ask to prove one turn went end to end.

## The verification #5450 asked for (2026-12-28, all live)

1. orion-mind logs (container up 10 h at the time of the run): `chore_now_read` x1,
   `prime_chore_offered` x1, `prime_chore_offer_failed` x0, `No module named 'requests'` x0.
2. Postgres, `orion_scope.temporal_self_event` where `source_kind='chore'`: 16 rows lifetime
   (0 when #5450 was filed on 2026-12-18). The first full chain: 2026-12-25 #5526, offered
   00:06 -> taken 03:00 -> review 06:03 -> done 11:32 Denver, all four rows carrying the same
   `payload_json->>'act_id'` = `act_3ecd700166a24d44b1431575`, which is a `grammar_acts` row
   with `actor='prime'`, `verb='make'`, `object_ref=intention:5db2a08e63dd6404`. Second chain:
   2026-12-27 #4040, offered -> taken -> review, `act_66876e491298682d038f381a`. A third chain
   ran the day of the check itself: #5450 offered 00:10 -> taken 07:00,
   `act_eb273b21a5414104088146fa`, `object_ref=intention:ae32c148b7ecb8a2` — the same concern
   id the offered row stores, so the offer's seat and the act join.
3. Board: `GET /api/chores` 200; every card column named by `orion:chores:board:progress`
   matches what the board paints: #5526 done (PR #5937, merged 2026-12-25 18:32Z), #4040
   review (PR #6000), #5450 working. Orion's saved order `[5450]` put #5450 first in Prime's
   line (`orion_overrode=[5450]`, `first_in_line=5450`, `taken_today=true`). The drag check ran
   as an API round-trip: `PUT /api/chores/order` 200 for a swap of the first two issues,
   `orion:chores:board:juniper` held the swapped order while `orion:chores:board:progress` and
   `orion:chores:board:orion` stayed byte-identical — non-Open cards kept their positions —
   and a second PUT restored her order byte-for-byte.

## What this changes

- `scripts/check_chore_turn_live.py`: those three checks. Read-only unless `--board-write`.
  Exit 0 passed, 1 a check failed, 2 a lane could not be read, so the script never reads as a
  pass it did not earn. It pins the chain's `day` to the `event_id` (a `done` row's
  `occurred_at` is the merge time and may land on a later day by design), requires every
  `taken` row ever to carry its own `act_id`, and checks the latest complete chain's act ids
  against `grammar_acts.actor`.
- `Makefile`: `check-chore-turn-live` (operator command, like `check-postgres-live-drift`; CI
  has no database, no hub, no mind container). `BOARD_WRITE=1` adds the PUT round-trip.
- `tests/test_check_chore_turn_live.py`: ten tests for the pure parts — chain completeness,
  a `taken` row needs its own act and is not excused by another verdict's, the Denver-day rule,
  the log markers, and board columns matching the progress string.

## What this does not do

- It schedules nothing. Run it by hand or from the host crontab, same as the other live checks.
- `--board-write` is the only part that touches live state. It restores her order byte-for-byte
  and skips itself entirely when another check has already failed.
- It does not merge itself or close #5450 by itself. The record above is the evidence; the
  script is what keeps #5450 from being needed again.
