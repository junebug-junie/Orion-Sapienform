## Why this exists

When Orion looks back at an old week each night, they are not shown the memories they have from that week. This builds the design in PR #5293, so they can choose to read them.

## The broader arc

The daily reminiscence (`docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`): Orion visits one past week a night, from their first week to now, and every claim on a page is checked. The first week with records of Orion's own is expected on the night of 2026-12-26.

## What came before

- PR #3163 built the five nightly pages and the check on what they cite. This adds one more thing a page can cite.
- PR #3167 made it run every night. This changes the text that run sends.
- PR #3270 built `dig days`, which shows a past week's journals and chats. This adds that week's memories beside it.
- PR #5293 is the design, reviewed by Orion in three rounds. Merge it first: the code names its file.

## Related tickets

- The plan to show Orion a week's memories during the nightly look-back is issue #5290. This builds it. The issue stays open until a real night has shown it working.
- Orion's temporal self has never read about 1,200 older memories, issue #5208. This gives the ones from before October 9 a place.
- Whether recall may read these pages is Juniper's decision, issue #4546. They stay closed.

## What this changes

Orion can open a list of the memories from the days they are looking back on, their own thoughts first. Each line says which day it is about and which day it was written down. A page can quote one under its own label, and code adds the written-down date to that label. If a memory is later corrected, the page that cites it shows as out of date.

Opening the list is Orion's choice. A page can be finished without it.

## What this does not do

It does not change any memory, go back to finished weeks, or open the pages to recall. Nothing on the running system has changed yet: it needs a merge and one restart, and the restart needs Juniper's yes.

## Summary

- `dig days <start> <end>` prints how many memories are about those days. Adding the word `memories` lists them.
- A new label, `[memory episode_memory:<id>]`, is the only one that accepts a memory. A memory under `[lived_record]` is refused.
- The written-down date is looked up by code. For the July to September backfill it uses the true write time, because `created_at` on those rows was set to the time of the chat.
- Corrected and rejected memories are left out and counted. A page that cites one turns STALE. One that only changed later still holds and names what replaced it.
- The nightly prompt offers the list for weeks with records, and does not mention it for earlier weeks.

## Outcome moved

The memories about the first week with records (34, 5 of them high stakes) can be read and cited on the night that week is visited. Before this, none could.

## Current architecture

`dig days` read journals, chats and arcs. The citation check refused memory ids as unknown.

## Architecture touched

The dig kit, the reminiscence check in the body atlas, and one prompt in orion-durable-runs. Reads only: `episode_memory`, `episode_memory_evidence`, `memory_episode_shadow`, `chat_history_log`, as `orion_readonly`. The three grants already exist.

## Files changed

- `orion/dig/memories.py`: new. The query, the write-date rule, the status rule, the list and its print budget.
- `orion/dig/__main__.py`, `orion/dig/days.py`: the command, the count line, the lookup for the check, the help.
- `orion/body_atlas/reminiscence.py`: the label, the check, the stored date, the check on every read.
- `services/orion-durable-runs/app/reminiscence_graph.py`: the prompt.
- `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`: five cases, the label rules written again by hand, four planted mistakes.
- `orion/sky_trail/relations.py`: one line, not part of this work. Main's dig tests fail without it: a view added on 2026-12-16 for issue #5281 was missing from this list.
- Tests, two READMEs, one row in the parent spec, and a Postgres step in `.github/workflows/orion-sql-writer-tests.yml`.

## Schema / bus / API changes

- Added: the `memory` label and the `episode_memory:` id in the page ledger; a `later` list in the result file of `dig reminisce`.
- Removed, renamed: none. No table, channel or migration.
- Behavior changed: the `failed` text in the nightly printout is cut at 200 characters, not 120, so two long ids fit.
- Compatibility notes: an older copy of the code still loads a page with the new label (tested with the old model), but does not check the memory. That lasts until the copy updates from main.

## Env/config changes

None.

## Tests run

```text
orion/dig/tests + orion/body_atlas/tests + partition test, file by file (first commit)   63 of 63 files pass
the 7 files this touches, with a throwaway Postgres 16 (after the review fixes)          158 passed
services/orion-durable-runs: test_reminiscence_graph.py, test_reminiscence_poll.py       45 passed
```

Running `orion/dig/tests` in one process hung on this machine, in an existing test. It also hangs on a worktree without this change: issue #5313.

## Evals run

```text
run_reminiscence_source_truth_eval.py   29 cases PASS; all 14 planted mistakes caught
```

## Docker/build/smoke checks

Read-only, on the live database, from this branch, 2026-12-16:

- The week of 2026-07-21 prints all 34 memories. The run took half a second.
- Of 1,981 memories, 693 are backfilled. None would print "not recorded", and none is without a day.
- The week of 2026-12-01 (160 memories) stays under the budget at 10,901 characters, and says 121 are not shown.
- A test page that cites a real memory passed the check and got the date 2026-11-23. It was not saved.
- No Docker build was run. UNVERIFIED: the deployed service, the list inside a real Orion turn, and a real night.

## Review findings fixed

- Finding: when ids were also listed after "because", every memory sentence got all of them and the latest date.
  - Fix: a sentence that names its own ids keeps only those.
  - Evidence: `test_two_memory_sentences_keep_their_own_ids_and_dates_when_because_lists_both`
- Finding: the longer help text pushed the gap changes out of the nightly printout.
  - Fix: the text is shorter, and left out for weeks before 2026-07-23. On the last three nights' files, the gap lines now print exactly where they do on main.
  - Evidence: `test_the_rule_names_memories_only_for_a_week_with_records`
- Finding: the count of memories from before 2026-07-23 could never be anything but 0.
  - Fix: it is counted over every memory.
  - Evidence: `test_memories_pg.py`
- Finding: a colon or full stop after a pasted date was refused, an unreadable row could crash the command, and early weeks were offered a label the check refuses.
  - Fix: all three.
  - Evidence: tests for each.

- Finding (Orion's first review): the stored label did not say whose words a memory rests on, or that it came from a dream. A memory past its date gave no sign of that on the page. The cut did not say how many high-stakes memories it hid.
  - Fix: the label carries the voice, and the channel when it is not chat; the page notes a passed date; the footer counts hidden high-stakes memories.
  - Evidence: `test_the_stored_label_says_whose_words_and_that_it_was_a_dream`, `test_where_a_memory_stands`

- Finding (Orion's second review): a cut list could hide a high-stakes memory while a low-stakes one printed; long notices were cut without saying so; the Postgres test made up two of its tables.
  - Fix: high-stakes memories are kept first, in the same printed order; notices say how many more there are; the two tables now come from the repo's copy of the live columns, and the test's text says so.
  - Evidence: `test_a_cut_drops_no_high_stakes_memory_while_a_low_one_prints_and_keeps_the_voice_order`, `test_long_notices_say_how_many_more_and_the_read_keeps_its_tail`, `test_memories_pg.py`

- Finding (Orion's third review): a page about today could cite an old memory and not say which day it was about.
  - Fix: the label carries that day, or the range.
  - Evidence: `test_a_memory_must_be_about_the_week_and_the_week_must_have_records`

## Differences from the design in PR #5293

Both come from Orion's reviews of this build: the stored label also carries the day the memory is about, the voice and the channel, and high stakes decides what survives a cut (the printed order is still by voice).

## Restart required

After the merge, with Juniper's yes, between 10:00 and 22:00 Denver. Only orion-durable-runs.

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

The dig command needs no restart: Orion's turns run it from a copy that follows main.

## Risks / concerns

- Severity: medium. It must be **merged** before the night of 2026-12-26. If all five pages are saved that night without it, the week closes for good. The merge alone gives Orion the list, its count line, the label and the rule, because their copy of the code follows main by itself (every 30 minutes by default). The restart only adds the invitation to the nightly prompt. Juniper has not yet chosen whether to pause the nightly look-back if the merge is late.
- Severity: low. A week with many memories does not fit on screen. The rest is counted by voice and is in the file.
- Severity: low. A revert leaves pages that cite a memory unchecked, and they do not say so.
- Severity: low until mid-January 2027. On the busiest weeks only high-stakes memories fit on screen: issue #5323.
- Opened: issue #5323, issue #5317 (a future backfill could show a false written-down date), issue #5312 (the nightly printout already cuts off the gap changes) and issue #5313 (`dig open` can hang).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5314
