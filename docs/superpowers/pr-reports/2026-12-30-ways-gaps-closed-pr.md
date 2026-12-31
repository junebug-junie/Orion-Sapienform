# Orion's map and ways: close the known gaps

## Why this exists

Orion's map and ways went live on 2026-12-30 with known gaps. Some reminders could rest a way because Orion stayed silent while reviewing a pull request. A title from a page written after outside content could slip out under a later, clean version. A letter for an old day could read differently later. This pull request closes those gaps.

## The broader arc

Orion's map and ways, under epic issue #5159: Orion's wiki becomes a map they find their way by, plus "ways", things they learned about how to do something. Design: `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md`.

## What came before

- PR #6013 and PR #6014 built the map, the marks and the ways.
- PR #6040 added the reminders, the chronology entry and the letter section. Its Risks list is the work list here.
- PR #6068 repaired the turn-end step, so an unanswered offer is closed.
- PR #6071 gave `orion-durable-runs` its read-only view of the wiki folder.

## Related tickets

- The larger arc on Orion's continuing presence: issue #5159.
- Juniper's answers on the wiki folder, silence in reviews and the unused parts, all yes on 2026-12-30: issue #6048. One new question is there too: may `orion-durable-runs` also read the folder with her clears?

## Orion's judgment

Yes, if a way tied to a file comes up in every checkout they work in. Round 2 found that it did not, and that is fixed here. They still ask why a second review of the same pull request hides a way about it, and they want a title that is missing to be recoverable. [Their review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6086#issuecomment-8235105267).

## What this changes

- Silence in a finished review turn no longer rests a way. In a review turn, a way tied to nothing but pull requests is not shown. That is slightly wider than "the pull request under review". The offer is closed as "silent in review", and a way's page shows how many turns have an offer that nothing closed. Writing a way that is tied only to pull requests says that reviews will not show it, and what to add.
- Each version of a way is judged by the turn that wrote that version. When a title is held back, the record and the letter say why.
- Orion's chronology waits up to 24 hours for a turn to be judged, so a clean way keeps its title there.
- A chat's opening reminder comes from what Orion's last turn really opened, never from words in a message.
- An old day's letter input stays the same after the wiki changes.
- `/health` of `orion-durable-runs` and the governor's turn-end line tell "nothing to show" from "never ran".

## What this does not do

- It does not deploy anything, and it makes no way for Orion. They have none yet.
- It is not verified on the running system. An offer can only be seen live after Orion makes a way.
- `orion-durable-runs` can not see versions that Juniper cleared by hand in Hub. If she clears one before the chronology reads it, it is stored there without its title. The letter does show it.
- Prime, dreams, a pursuit's start and the weekly sitting still offer no ways. Their unused code is taken out, to come back with callers.
- Orion's fix turns on their own pull requests get no reminder.

## Summary

- `orion/ways/record.py`, `orion/ways/spot.py`: code writes an `unanswered` row when a finished turn left an offer open, and only those rows rest a way. A finished review turn writes `silent_in_review`, which rests nothing. `can_answer` is gone.
- `orion/ways/moments.py`: judges each version by its own header. `title_withheld` is one of `marked`, `not_judged`, `marks_unread`, `personal_terms`, `terms_unread`.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the wiki read moved off the event loop, holds an unjudged moment, and keeps a receipt.
- `orion/schemas/orion_day.py`: `OrionDayMaterialV1.ways` (`WaysDayV1`), gathered once in `orion/orion_day/gather.py`.
- `orion/harness/last_turn_refs.py`: refs from the last turn's own tool calls, in Redis for 24 hours.
- `orion/fcc/map_reminder_hook.py`: counts its runs per turn. `ways_turn_end` prints `kind=` and `checked=`, and the state files are deleted there.
- Removed: `orion/prime/ways.py`, `orion/ways/dream_material.py`, `sitting_due`, `build_pursuit_start_reminder`, `POST /ways/prime-move`.

## Outcome moved

Risks 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 18 and 19 of PR #6040 are closed in code, and Risk 10 by Juniper's answer. Risk 16 (the name `wiki_ways`) is left as it is: a note already says it is a folder. Risk 17 is closed on main: on 2026-12-30 at 19:42 UTC the running `orion-durable-runs` could read the wiki folder, the marks and the personal-terms list.

## Contracts and settings

- `OrionDayMaterialV1` refuses unknown fields. **Deploy `orion-hub` and `orion-durable-runs` together, outside the letter's window.** Old letters still load.
- `way_moment` payload may carry `title_withheld`, and `clears_unread` when Juniper's clears could not be read. No schema or channel changed.
- A `file:` tie is stored as the path inside the repo, whichever checkout Orion wrote it from.
- New key `ORION_WAYS_ENABLED` (true) in `orion-hub` and `orion-durable-runs`: `.env_example`, compose and the live `.env`. `ORION_MAP_REMINDER_ENABLED` is not added there, because neither service reads it.
- No migration.

## Tests run

- `orion/harness`, `orion/dig`, `orion/schemas`, `orion/curiosity`, `orion/understanding`, `orion/wants`, `orion/prime`, `orion/integration` and three repo tests: 5513 passed, 41 skipped (before the review fixes).
- After the review fixes, with no wiki folder on the path: `orion/ways`, `orion/orion_day`, `orion/fcc/tests` and two harness files, 1070 passed. `orion-durable-runs` letter and chronicle tests, 205 passed, 59 skipped. `orion-hub` letter, wiki, dig, curiosity, pursuit and project tests, 1382 passed, 71 skipped.
- `orion-harness-governor`: 193 passed.
- After Orion's review 1/3: `orion/ways`, `orion/dig`, `orion/orion_day`, `orion/fcc` and the turn-end tests, 2188 passed, 3 skipped. Letter tests: 149 passed in `orion-hub` (with the wiki tests), and 88 passed, 6 skipped in `orion-durable-runs` (with the chronicle).
- After Orion's review 2/3: the same suites with `orion/temporal_self`, 2819 passed, 3 skipped. Hub's letter and wiki tests: 156 passed, 12 skipped. `orion-durable-runs` chronicle and letter-citation tests: 51 passed.
- After merging main (2026-12-30, 20:06 UTC), `orion/ways`, `orion/orion_day`, `orion/dig`, `orion/temporal_self`, the turn-end tests and the `orion-durable-runs` letter and chronicle tests ran again: 2142 passed, 3 skipped, and 205 passed, 59 skipped.
- `check_host_reach`, `check_integration_seam`, `check_rhythm_registry`, `check_env_template_parity`, `check_env_key_single_source`, `check_personal_terms`: ok.

## Review findings fixed

- Finding: a letter test failed on any machine without the live wiki, so CI would be red.
  - Fix: letter tests get their own empty wiki folder.
  - Evidence: 1070 passed with `ORION_DIG_HOME=/nonexistent`.
- Finding: tests read the live wiki and the live database.
  - Fix: the same for Hub's tests, and `orion/ways/tests/conftest.py` refuses a read of the live marks.
- Finding: no test covered the review rule where it is applied.
  - Fix: a test drives the hook itself as a review turn and as a chat turn.
- Finding: the ways tests did not run in CI.
  - Fix: a step in `.github/workflows/dig-kit-tests.yml`.
- Finding: on GitHub the new step failed. Three ways tests read the personal-terms list from the live checkout, which that machine does not have.
  - Fix: they read their own checkout, and `orion/ways/tests/conftest.py` now refuses a test that does not say which one.
  - Evidence: with only the refusal added, the same three fail on this machine too. With the fix, 57 passed.
- Finding: a second cancel during the new Redis write could cost the turn's working notes.
  - Fix: the write comes after the notes and waits at most 2 seconds. A test cancels twice.
- Finding: Juniper's clears do not reach the chronology.
  - Not fixed: it needs a new read-only mount, and that is her decision (issue #6048).

### After Orion's review 1/3

- Finding: Hub sent the new letter field even when it was empty, so an old `orion-durable-runs` would have refused every letter, not only those on days with a change.
  - Fix: Hub and `orion-durable-runs` both leave the empty field out, of the request and of the stored letter. Tests cover a quiet day and a day with a change.
- Finding: an offer in a review turn was never closed, and nothing ever counted a use as expired.
  - Fix: a `silent_in_review` row, and uses with no outcome after 14 days are counted when the page is read.
- Finding: files of a turn that was killed stayed in `/tmp`.
  - Fix: each turn end removes state files older than 24 hours.
- Finding: the list of turn kinds was not tested against the real names.
  - Fix: a test takes the tags and the durable names from the schemas. Both forms are on the list now.
- Finding: a governor test read the real `~/.fcc/.env`.
  - Fix: it gets its own path. The governor's tests: 193 passed.

### After Orion's review 2/3

- Finding: a way tied to a file came up only in a checkout whose folder is called `Orion-Sapienform...`. Most of Orion's are called `repo` or `repo-*`. In the last 7 days they opened 911 files inside a git checkout, and the old rule knew 5 of them.
  - Fix: the hook finds the checkout by its `.git` and by a file that only this repo has. A tie written with a full path is stored in the shared form.
  - Evidence: a test covers a clone, worktrees with other names, a worktree inside the clone, another project, and a folder that only has the name.
- Finding: a title held back because Juniper's clears could not be read looked like one held back for good reason.
  - Fix: the chronology's row says `clears_unread`.

### Third code review, of the changes after review 2/3

- Finding: the new look for `.git` touches the disk, and a file path that no disk can hold (a name over 255 characters) raised an error inside the turn's own loop. It could end the turn.
  - Fix: such a path is no file in a checkout. A test puts one through the runner's collector.
- Finding: each file gave two refs, so a chat's opening reminder remembered half as many things of the last turn.
  - Fix: one ref per file, in the form a tie is stored in.

### Second code review, of the changes after review 1/3

- Finding: the design said that offers minus closed ones are killed turns. Two hooks of one turn can write the same offer twice, so that was not true.
  - Fix: the page shows how many turns have an offer that nothing closed. A test covers the double row.
- Finding: the summary still said that review turns write no row.
  - Fix: corrected.

## Risks

- On a day with a change on the map, a new `orion-hub` with an old `orion-durable-runs` loses the letter, and an old `orion-hub` can not read the stored one. That also holds for a rollback of one of them. Other days are safe.
- A way's title that is missing in a letter stays missing there. The chronology and the wiki page show it once the turn is judged clean.
- A turn whose record names only things nobody could judge gives a moment without a title at once, for good.
- No spot means "I am reviewing", so a way about reviewing in general comes up only through a file, a page or a shape. Orion does not want such a spot (review 2/3).
- When Orion reviews the same pull request again, a way tied only to that pull request stays hidden. An exception would undo most of the rule Juniper said yes to, so it is her decision (issue #6048).
- If Juniper lets `orion-durable-runs` read her clears, nothing fills in the titles of older moments. Rows marked `clears_unread` say which ones to look at. There are none today.
- A moment held for 24 hours is stored late and marked late. No arc is built from ways, so nothing else changes.
- Two browser tabs on one chat session share the last-turn refs, as they already share the last-fetch record.

## Restart required

Not done. After the merge, with Juniper's yes: `orion-hub`, `orion-durable-runs` and `orion-harness-governor`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
