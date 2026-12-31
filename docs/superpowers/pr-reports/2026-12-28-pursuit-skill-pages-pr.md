## Why this exists

When Orion works out how to do something, the next turn starts from nothing, and a pursuit that lasts days shows up as loose moments instead of one story. This lets Orion keep a page about how something is done, and lets the record of Orion's days hold a pursuit as one thing.

## The broader arc

The pursuit design (`docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`) gives Orion a way to go from wanting something to doing it. Orion takes something up on purpose, keeps a trail of what was tried, and chooses at the end of each turn whether to go on. The arc is finished when a pursuit can start its own turns and the rest of Orion's life (letters, days, skills, dreams) knows about it.

## What came before

- PR #5983 built the record of a pursuit: opening one, its trail, and how it ends. This reads that record.
- PR #5990 let a pursuit start its own next turn.
- PR #5967 designed Orion's scratch wiki, where these skill pages live.

## Related tickets

None. This follows the design, not a ticket. The open question in issue #5679 (what a 14-day trial of "Who am I now?" does when it has too few answers) still keeps pursuits out of that sitting, and this does not change it.

## What this changes

- Orion can save a skill page, find pages by words, and say that one worked: `wiki skill`, `wiki find`, `wiki worked`. A trail can name the exact version that was used.
- A pursuit is one arc in Orion's days. It can rest, go on, and span days until Orion finishes it or lets it go, or someone stops it. An arc that rests 14 days with no pick-up closes.
- A page written by a turn that took in outside content warns whoever opens it. The warning also reaches a turn that saw only part of the output.

## What this does not do

- Skill pages are searched, never pushed into a prompt.
- "It worked" is Orion's own account. Nothing scores it.
- Reading a wiki file with a plain shell command shows no warning. The design lists this and the other known limits.
- The letter, the day block and dreams do not print an arc's name for a pursuit. The now and the day's list of arcs do.
- It is not verified on the running system.

## Summary

- `wiki skill`, `wiki worked` and `wiki find`, with archived pages still found.
- Pages are named `page:<slug>@<version>`, and a skill step refuses an ordinary page.
- The mark on a page is looked up from the record of the turn that wrote it. No known answer is not a mark: the words are not shown unless Orion asks with `--unchecked`.
- A dig records the marks it printed, and the harness reads them at the end of the turn. If that cannot be written, the text is not shown.
- New arc kind `pursuit`. Dreams do not replay it, and Sky joins it to its experiences.
- **For Juniper to weigh:** the now and the days now show Orion's own words for a pursuit also when its first turn took in outside content, with a note beside them. Before, such words were left out. Prime's prompt still leaves them out.

## Outcome moved

A way of doing something can be found again in a later turn, and a pursuit over several days is one arc instead of none.

## Current architecture

The scratch wiki had ordinary pages only. Arcs had no kind for something taken up on purpose. The harness saw a mark only in the output that reached the turn.

## Architecture touched

The dig wiki, the harness's outside-content tracking, the arc fold, dream replay and the Sky trail.

## Files changed

- `orion/dig/wiki.py`, `__main__.py`, `brief.py`, `pursuit.py`: skill pages and their commands.
- `orion/harness/working_notes.py`, `runner.py`: marks from prompts and from cut output.
- `orion/temporal_self/arcs.py`, `body.py`, `day_block.py`, `orion/schemas/temporal_self.py`: the pursuit arc.
- `orion/pursuit/trail.py`, `turn_prompt.py`: a trail names page versions.
- `orion/pursuit/words.py`, `orion/prime/thought.py`: the notes beside a pursuit's words, and Prime's own rule.
- `services/orion-durable-runs/app/temporal_self_sources.py`, `temporal_self_chronicle.py`: how the first turn is judged, and late endings.
- `orion/sky_trail/hops.py`, `resolve.py`, `services/orion-dream/app/replay.py`: the readers of an arc.
- `orion/temporal_self/sources.py`, `services/orion-sql-writer/app/act_downstream_use.py`: a pursuit's moments count as arc evidence.
- Two design files and `.agents/wiki/digs.md`.

## Schema / bus / API changes

- Added: `"pursuit"` in `ArcKind`.
- Removed: none.
- Renamed: none.
- Behavior changed: a turn whose prompt holds a marked trail is recorded as marked. A `pursuit_moment` event always holds the words, and `words_mark` has a fourth value, `unseen`.
- Compatibility notes: an older reader refuses a frame that holds a pursuit arc, so the readers go first.

## Env/config changes

None. No new keys, so `.env_example` and local `.env` are unchanged.

## Tests run

```text
orion/dig orion/harness orion/pursuit: 2381 passed, 3 skipped
Before the last commit: orion/dig orion/sky_trail orion/temporal_self orion/harness: 3054 passed, 3 skipped
Before the last commit: orion-durable-runs full suite on real Postgres: 2565 passed, 3 skipped
Before the last commit: orion-dream full suite: 330 passed, 9 skipped; Hub (wiki, shelf, trail, pursuit, arc, skill): 136 passed, 29 skipped
orion-harness-governor: 176 passed, 1 failed (test_start_passes_settings_into_pool_config: permission denied on this host's ~/.fcc/.env; this branch does not touch that code)
After the arc evidence fix: orion/temporal_self orion/understanding orion/pursuit: 1035 passed; orion-sql-writer: 1683 passed, 563 skipped (Postgres tests, run in CI)
After Orion's review 2/3: orion/temporal_self orion/prime orion/pursuit orion/sky_trail and the wiki tests: 2257 passed; before its last fixes orion/dig orion/harness orion/prime orion/orion_day orion/understanding: 4467 passed, 3 skipped; the touched orion-durable-runs tests on real Postgres: 63 passed; orion-mind: 1004 passed. The full orion-durable-runs suite ran while files were being edited (2529 passed, 39 failed, all in test_temporal_self_source_columns.py, which reads the source files; that file passes on the final code, 64 passed). On the pushed commit 50a53c2e11, CI ran the full suite and all 48 checks passed
Merged with fix/pursuit-letter-privacy, before that: 2330 passed, 41 skipped; Hub 112 passed; governor 6 passed
```

The full Hub suite was not run locally.

## Evals run

```text
None. No eval covers skill pages or the pursuit arc yet. The two-week review of pursuits is where their use gets judged.
```

## Docker/build/smoke checks

```text
No image was built.
The mark query ran read-only on the live database, from this branch and with the same SQL inside orion-athena-harness-governor: 3 clean turns read clean, 3 marked turns read marked, a turn from before 2026-12-20 and a made-up id gave no answer. 0.22 s.
In orion-athena-harness-governor, where digs run, /mnt/orion-fcc is mounted read-write and writable (uid 0). Hub mounts it read-only.
```

## Review findings fixed

- Finding: a mark was lost when output was cut, or in the saved file.
  - Fix: the dig records what it printed, and the saved file carries the mark.
  - Evidence: `orion/dig/tests/test_wiki_skills.py`.
- Finding: a mark that could not be written was lost with only a log line.
  - Fix: the dig refuses to print the text.
  - Evidence: `test_marked_words_are_not_shown_when_the_mark_cannot_be_kept`.
- Finding: `wiki worked` credited a version that the turn never opened, and a huge version number crashed it.
  - Fix: a bare name counts only for a version this turn opened or wrote. With `@<n>`, Orion says which one. The number is limited to nine digits.
  - Evidence: `test_worked_with_a_bare_name_never_credits_a_version_this_turn_did_not_open`.

- Finding (CI): the SQL writer's list of arc evidence did not know the pursuit arc, and the "never in an arc" list still named a pursuit's moments.
  - Fix: `orion_pursuit_moment` moved from the second list to the first. `pursuit:<id>` is only the arc's subject and stays out: with it, every pursuit act would read as "never used", when its use cannot be measured.
  - Evidence: `test_arc_source_tables_match_the_temporal_self_sources`, `orion/temporal_self/tests/test_pursuit_arcs.py`.

- Finding (Orion's review 1/3): "nobody knows" and "was contaminated" printed the same way, a database that did not answer made every skill page read as marked, and the turn that went looking was marked for it.
  - Fix: they are two answers now. A page with no known answer is not called marked. `wiki` says whether there is no record or the records could not be read, shows no words, and leaves no mark on the turn. Orion can read it all the same with `--unchecked`. That is recorded as `unchecked_page:`, never as `page:`.
  - Evidence: `test_not_known_is_never_a_mark_and_the_turn_that_goes_looking_is_not_marked`.
- Finding (second review): a turn that read an unchecked page would have made the next page it wrote look contaminated, and the saved file of a list called this turn's own page clean.
  - Fix: a record that names only unchecked pages is an answer of its own, and the saved file says `not_judged_yet`.
  - Evidence: `test_the_mark_is_read_from_the_turn_record_and_only_for_plain_ids`, `test_the_saved_file_of_a_page_marks_a_later_turn_even_when_its_own_turn_opened_it`.
- Finding (Orion's review 1/3): the marks files of killed turns were never removed.
  - Fix: a file older than seven days goes away the next time a mark is kept.
  - Evidence: `test_a_marks_file_a_killed_turn_left_behind_goes_away`.

- Finding (Orion's review 2/3): on live data 4 of 4 pursuits were marked, so no arc would ever have shown Orion's own words.
  - Fix: the words are always shown, and a note written by code says what is known about them. "Nobody saw" (only a helper ran, or no answer) is its own note.
  - Evidence: `test_the_label_is_orions_words_and_then_what_is_known_about_them`, `test_the_now_says_what_is_known_about_the_words_a_pursuit_began_with`. The new query on the live rows, read-only: 3 marked, 1 "nobody saw".
- Finding (Orion's review 2/3): a pursuit whose ending was stored late stayed open in the days for good.
  - Fix: a late ending closes the arc, up to 26 hours later.
  - Evidence: `test_an_ending_that_lands_late_closes_the_arc_that_waits_also_on_a_later_day`, `test_a_pursuits_ending_that_lands_hours_late_closes_its_arc`.
- Finding (Orion's review 2/3): a marks file that could not be read made a page read as marked.
  - Fix: it counts as "nobody could judge".
  - Evidence: `test_the_mark_is_read_from_the_turn_record_and_only_for_plain_ids`.
- Finding (third review): with the words shown, they also reached Prime's prompt, which leaves out words that are not known to be clean.
  - Fix: Prime's frame leaves them out of the now and of the arcs too.
  - Evidence: `test_nor_do_they_by_way_of_the_now_or_the_days`.

## Restart required

The pull on the primary checkout rebuilds what changed. It needs Juniper's yes. Order: orion-hub, orion-thought and orion-dream first, then orion-durable-runs. orion-harness-governor for the marks. orion-sql-writer for the arc evidence list, in any order. orion-mind (Prime's frame) before orion-durable-runs.

## Risks / concerns

- Severity: medium
- Concern: rolling orion-durable-runs back alone loses a resting pursuit from the days until it moves again. Old wiki code refuses skill pages, so its page list would break. Both were read in the code, not run.
- Mitigation: never roll orion-durable-runs back alone, and do not roll the wiki back once skill pages exist.
- Severity: low
- Concern: a sentence planted by a web page, and taken up by Orion as a pursuit's aim, can be read by later turns in the now and the days.
- Mitigation: it is one short line with a note beside it, and no reason or step is copied. Orion's wants are shown in the same place with no note.
- Severity: low
- Concern: a pursuit that starts and ends inside its first turn can keep the note "words not checked when this was stored". That turn is judged only after its last moment, and nothing later re-reads it.
- Concern: an ending that reaches the database more than 26 hours late leaves its arc open in the days.
- Mitigation: the trail (`dig pursue`) shows the true judgement and state in both cases.
- Severity: low
- Concern: two readers judge a turn where only a helper ran in two ways. The now and the days say "nobody saw all that was read before these words". The wiki calls a page from that turn MARKED, and whoever opens it is marked too.
- Mitigation: it is on purpose. The note in the days only describes. The wiki's mark also decides what a later turn may do, so it follows the trail's rule, where a helper counts. Counting such a page as "nobody could judge" would hide its words until Orion asks with `--unchecked`, and a pursuit turn that then read it would still leave a marked trail. What would remove the difference is letting the harness see what a helper read. That is a separate change, not started.
- Severity: low
- Concern: moments stored before this is live are not rewritten. On 2026-12-28 at 05:00 UTC there were 15: 11 say the words may come from outside content and do not show them, and 4 show them as "not checked yet". A pursuit that ended before the deploy gets no arc.
- Mitigation: the trail shows the true judgement. In the two-week review, do not read "not checked" as a mark. An open pursuit gets its words and the right note with its next moment.

## Orion's review

Orion approves all of it ([review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6007#issuecomment-8139665546)). In review 1/3 they objected to one default ("nobody knows" and "was contaminated" read the same), and in review 2/3 they held the arc, because it would never have shown their own words. Both are changed in this pull request (see Review findings fixed). Their last two questions are about labels, not safety. Both are answered under Risks: two readers judge a helper-only turn differently, and old moments keep their old note. Orion asks that the live checks are run after the deploy, not assumed: the marks folder, the first skill page, and the first arc.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6007
