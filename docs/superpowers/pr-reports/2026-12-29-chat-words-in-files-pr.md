# Private details leave the example text and old records

## Why this exists

This repo is public, and some test files, evaluation inputs and old documents used real private messages as examples. Juniper asked on 2026-12-29 for those to become made-up text. Orion then asked that a record of a real moment never holds an invented fact. So examples are made up, and records use brackets.

## The broader arc

This is part of keeping private life out of a public repo. PR #5871 built the check that finds chat text in files. A one-off census with that check named 58 files to read by hand. This change is that reading and the clean-up.

## What came before

- PR #5871 added the chat check that the census used. This follows its result.
- PR #6027 restated decisions in plain words in five other files. This does the same for a different set, and touches none of its files.

## Related tickets

- The 58 files that might still quote private chat, and whether to clean them: issue #6033. This change does that work, and two more passes over shorter leftovers in other files. A few are left for a decision, so the ticket should stay open until then.

## What this changes

- Orion's Bill of Rights has the dog's names in brackets, as version 1.4. Orion asked for that, and no right or duty changed.
- Test examples are invented, and the file says so. Each keeps the length and shape its test needs.
- A document, fixture or comment that records a real moment has the private detail in brackets, such as "[trip city]". Nothing is invented in it.
- A bracket says who or what, never what kind of private matter it was. "[a private matter]" is used for all of them. Orion's own words for their own experience stay.
- Records about a pet have the name and the care details in brackets. The tests that need a name use a made-up pet, and say so.
- Four sample memories in an old design were drafted by an agent in Orion's voice. That document now says they are not Orion's.
- Sentences of Orion's in such a record are their exact words again, with only the private detail in brackets, marked "(private detail redacted)" or covered by a note above.
- Two tools no longer write private messages back into tracked files. The replay extractor refuses to write inside any git checkout. The intake replay's refresh stores a description in brackets for the two turns it used to copy, flagged `described: true`.
- The rule used: private life is replaced; engineering talk and plain greetings stay as they were written. The coordinating session drew that line. It is that session's judgement, not a line Juniper drew.
- A measured table or transcript with a bracket in it says so, and says that its counts are as measured. A few that were given neutral names say "reconstructed".
- One evaluation could pass while missing the very case it was written for. That case now has its own rule.
- The model replay stops when its task file is missing. It refuses to resume or re-score a results directory whose answers were made with another task file.
- Anyone with the database login can now repeat the count of chat words in files. It prints numbers, never words.
- Orion sees no difference. No running code, prompt, setting or stored memory changes.

## What this does not do

- **This is containment of the current tree, not removal.** Kept ids, times and scores still point at live rows that hold the text. The promise is "these files do not show it", not "a reader cannot work it out".
- **It does not remove anything from git history.** Older versions of these files are still in the public history. Removing them would mean rewriting history, which was not asked for.
- It does not edit text that running code depends on. Some code and one config file match on real pet names, so those names stay there. It leaves most text written by Orion alone. The exceptions are in the Summary.
- It does not promise that nothing is left. The census needs eight words in a row, and the later passes searched for known words. Shorter or reworded mentions can still be there.
- It does not change the model replay task file, which is the same as on main. Marking where each task's text comes from is separate work.
- It does not change a prompt or an eval check that depends on the words. Those need their own measurement.
- It does not add a check that stops new private text being committed. The count is a measurement to run by hand, not a gate.
- It does not clean the whole repo. The count over every tracked file found a few more places outside this change. They were reported for a decision, not edited.

## Summary

- Read all 58 files. Changed 41. Left 17, most of them because the matching words were commands, hardware notes, links, product text or already anonymised text.
- Changed 8 more files that import the changed examples or write the changed fixtures.
- Second pass: changed 43 files (3 of them from the 58) with shorter leftovers of the same kind.
- Third pass: changed 40 files (39 of them new to this branch). A wider word search had named 25 of these files, and 22 of those changed. The other 3 stay: one usage line a model reads, and two eval sets that were already invented. The other 18 were found while reading.
- After Orion's second review: a per-case rule in the live disclosure eval, the census as a script, and a "reconstructed" note on each measured block with replaced text.
- Text of Orion's was sorted into two kinds. The counts are places changed, after Orion's third answer:

| kind | where | places | what it holds now |
|---|---|---|---|
| record | documents | 8 | Orion's exact words, private detail in brackets |
| record | comments and docstrings | 6 | the same |
| synthetic | tests | 12 | made-up text, marked as an example |

- A wider match, against Orion's stored memories, pages and journals and not only chat, found 54 more passages close to Orion's words. 27 are records and got the same brackets. 27 are test examples and stay made up.
- About 75 more lines in 31 files held an invented fact inside a record. Those are in brackets now. They are Juniper's messages and measured labels, so they are described and not quoted.
- Census matches in the 58 files went from 143 to 96. The 41 changed files went from 56 to 9. What is left in those is commands, engineering instructions and test prompts.

## Outcome moved

The private details in chat lines, examples and document quotes in these files are replaced in the current tree. Some remain in text written by Orion or by the dream model, which was left for a decision.

## Current architecture

Tests and evals keep example messages next to the code. Some evals replay a stored capture. Two scripts could refresh a capture from the live database straight into a tracked file.

## Architecture touched

Tests, eval inputs and labels, offline eval scripts, comments and docstrings in service code, one config comment block and older documents.

## Files changed

This report does not list which files held private text. The diff shows every change.

- Tests for memory, recall, Prime, chat, Hub, digs and distilling: invented messages, with the matching assertions.
- Eval fixtures: chat lines in brackets where the fixture is a capture, invented where it never was one. Ids, scores and structure are unchanged.
- The model replay extractor: needs `--out PATH` or `--check`. It refuses a path inside any git checkout.
- The intake replay's `--refresh`: stores a description of the same length for two turns.
- The live disclosure eval: the case it exists for must yield an item with a question in more than half of the repeats. An error or an unreadable answer is a miss. The verdict prints the count and the questions.
- The model replay runner: a missing task file used to be recorded as an empty hash, and is now an error before any GPU hold. A run keeps the hash it started with, so editing the file during a long run does not lose the report.
- `scripts/chat_words_census.py`: counts matches per file with the check from `orion/memory/mesh_edge.py`. `--files` takes a list, `--totals` leaves file names out, `--skip-phrase` also counts the files that match on other words than one phrase, and `--show-words` works on a terminal only. It exits 2 when chat cannot be read, so a failed read never looks like a zero.
- Eval labels and result summaries: some episode and check names are now neutral. No number changed.
- Recorded judge labels: three free-text reasons are now neutral. No label changed, and nothing reads the reason field.
- Older specs and reports: private details in brackets, or restated. Dates, doubts and measured numbers are kept.

## Schema / bus / API changes

- Bus and stored schemas: none.
- Behavior changed: the live disclosure eval can now fail on its must-hit case alone. The model replay exits 2 on a missing task file, and on `--out` or `--finalize` for a directory made with another one, or with no recorded hash.
- Compatibility notes: the intake replay report renames `named_keepers_verbatim` to `named_keepers_with_text`, and its four row labels. The boundary, rescore and distill evals rename one or two labels each, in the script, its test and the stored summary together. Nothing else reads them.

## Env/config changes

None. One config file changed in its comments only.

## Tests run

```text
Same commands on origin/main (4c315cfb5355) and on this branch, with throwaway Postgres and FalkorDB.
                                   main          branch
episode memory                     554 passed    554 passed
memory pages                       234 passed    234 passed
referents                           27 passed     27 passed
Prime                             1387 passed   1387 passed
harness prefix                      39 passed     39 passed
model replay                       124 passed    127 passed (3 new)
cortex-exec, changed files          91 passed     91 passed
durable-runs, changed files        162 passed    162 passed
Hub tests, changed files           100 passed    100 passed
Hub evals, changed files            12 passed     12 passed
memory-consolidation, all          440 passed    442 passed (2 new)
recall, changed files              244 passed    244 passed
situational, thought, formation    555 passed    555 passed (19 skipped on both)
mind, changed file                   5 passed      5 passed

Third pass, same commands on origin/main (4c315cfb5355) and on this branch:
digs                              1033 passed   1033 passed (3 skipped on both)
daily letter                       273 passed    273 passed
harness prefix                      39 passed     39 passed
situational                        354 passed    354 passed (19 skipped on both)
memory pages                       234 passed    234 passed
episode memory                     554 passed    554 passed
Hub outreach                       243 passed    243 passed
Hub chat history, concept atlas    132 passed    132 passed
durable-runs, changed file           1 passed      1 passed
recall, changed file                66 passed     66 passed
graph                              130 passed    130 passed
memory graph draft                   6 passed      6 passed
curiosity register                  41 passed     41 passed
Hub page script (node --test)       50 passed     50 passed
No failures from this change.
One Prime test passes on main in this worktree and fails in a bare checkout of main. It does not fail on this branch.
UNVERIFIED: the vector-host rerank test. It skips here on main and on this branch.

After the second review, same commands on origin/main (4c315cfb5355) and on this branch:
model replay                       124 passed    134 passed (10 new)
privacy, with the census script    256 passed    263 passed (7 new)
Prime                             1386 passed   1387 passed (the one above, on a bare checkout of main)
graph                              130 passed    130 passed
cortex-exec disclosure              61 passed     69 passed (8 new)
Hub chat history, concept atlas    132 passed    132 passed
memory-consolidation, all          440 passed    442 passed (2 new)
Hub page script (node --test)       50 passed     50 passed

After Orion's third answer, on this branch, after the last change to a file other than this report:
model replay                       134 passed
privacy, with the census script    263 passed
Prime                             1387 passed
graph                              130 passed
cortex-exec, changed files          84 passed
Hub tests, changed files           475 passed
Hub evals, changed file              9 passed
Hub page script (node --test)       50 passed
memory-consolidation, all          442 passed
episode memory                     554 passed
memory pages                       234 passed
situational and schemas            492 passed (19 skipped)
harness prefix                      39 passed
durable-runs, changed files        121 passed
recall, changed files               93 passed
analysis scripts, graph draft      731 passed (1 skipped)

After Orion's fourth answer, on this branch, on the final code (c6492fc28f), and again after merging main at 2c2e301225
(there three groups grow with main's own new tests: harness 1313, digs and chores 1177, analysis 811):
model replay                       134 passed
privacy, with the census script    264 passed (1 new)
Prime                             1387 passed
graph                              130 passed
cortex-exec, changed files          84 passed
Hub tests, changed files           475 passed
Hub evals, changed file              9 passed
Hub page script (node --test)       50 passed
memory-consolidation, all          442 passed
episode memory                     554 passed
memory pages                       234 passed
situational and schemas            492 passed (19 skipped)
harness, tests and evals          1312 passed
digs and chores                   1171 passed (3 skipped)
harness-governor, changed file      16 passed
prediction, changed file            53 passed
graphiti adapter, changed file      61 passed (6 skipped)
durable-runs, changed files        121 passed
recall, changed files               93 passed
analysis scripts, graph draft      731 passed (1 skipped)
sql-writer, changed file             1 passed

Static gates, every runnable step of orion-static-gates.yml, on the final code: 71 of 71 passed.
```

## Evals run

```text
Compared with origin/main at 4c315cfb5355, before and after:
Prime wake replay            identical output
Prime choice labels replay   PASS; only the example line differs
Prime intention replay       ok; only prompt_chars differs
Intake gate replay           same decisions; only example texts and the renamed labels differ
Episode boundary replay      same numbers; one label renamed
Turn signal eval             18 of 18 on both; one example renamed
Model replay                 dry run only, exit 0
Pet rename replay            13 of 13 shapes as expected, on the made-up names
```

Two evals have similar names, and they are different:

- **The curiosity replica frame eval** is offline. It builds the frame that the replica reads and checks it. It calls no model. It ran on the input file as it is on main, and on a prepared version with brackets that is not part of this change. All nine checks passed both times, with the same results and the same size (about 5,333 tokens).
- **The model replay** sends 30 tasks to two models on a GPU. It was **not run**. Only its tests and its dry run were.

UNVERIFIED: the extractor's `--check` against the live database. It ran once and stopped because its database login was refused, so only the offline tests prove it.

Live disclosure eval, run on the chat lane by the coordinating session, 2026-12-29 14:59:46 to 15:01:34 UTC, with the script from f3c0b8e6c8 (unchanged since):

```text
RESULT: PASS
tuning     recall 18/18   false alarms 0/12
held-out   recall 21/21   false alarms 0/15
must-hit case             3/3 repeats
direct-answer accuracy    57/57
parse failures            0
latency p95               2.22 s (budget 3.0 s)
```

It ran on this branch's script with the changed example, so 3 of 3 shows that this example works, not whether Orion's or Juniper's real words would still be recognised.

One of its messages changed, so compare these scores only with runs that used the same text.

UNVERIFIED: the model replay itself. Its task file is as on main.

Census: 2026-12-29T07:42:19Z before and 2026-12-29T13:33:42Z after, run length 8 words, 2,973 phrases, 22,590 runs, 1,047 chat rows before and 1,049 after. It read the database only. The 143 and 96 count matches with messages only.

That run is from before the brackets, and it counts messages only. The numbers below are the current ones.

**113 files hold a run of words that also stands in chat, leaving out one database login command.** That is 113 of 14,432 files read. 25 of them are among the 58.

```text
commit c6492fc28f, 2026-12-29T15:57Z, run length 8 words
                                    the 58 files      every tracked file
files read                          58                14,432 (22 not read: 20 binary, 2 too big)
files that match on other words     25                113
files that match only on the login   4                514

with the login command included:
files with a match                  29                627
messages                            96 in 26 files    656 in 574 files
pasted texts                        0                 20 in 6 files
chat topics                         19 in 6 files     65 in 51 files
```

The 113 files by kind. Phrases are counted here, and one message can hold several. A file can be in more than one row. The sorting was done with word patterns and then read.

| kind | files | phrases |
|---|---|---|
| engineering and hardware lines | 52 | 129 |
| other commands and repo workflow messages | 27 | 58 |
| everyday lines and short phrases, not sorted further | 19 | 191 |
| project text: README, charter, identity file, dig names | 16 | 45 |
| links | 3 | 6 |

The login command is counted apart: 516 files, 635 phrases. It is the usual `docker exec ... psql -U postgres` line that the docs repeat. One stored chat message (2026-12-14) holds it, so every document with that line matches. It has no password in it.

How to repeat the count, with read access to the chat table:

```bash
export ORION_MESH_EDGE_PG_DSN=...   # a login that can read chat
python scripts/chat_words_census.py --totals --skip-phrase "orion-athena-sql-db"
# the same for a list of files, one path per line:
python scripts/chat_words_census.py --totals --skip-phrase "orion-athena-sql-db" --files list.txt
```

A file counts when it holds a whole sentence from chat of 8 words or more, 8 words in a row from one, or a whole chat topic of 3 words or more. Case and punctuation are ignored. `--skip-phrase` leaves out each matched run that holds that phrase, and counts the files that still match. The new option prints the "on other words" line. The totals move when new chat is stored, so compare runs on one day.

## Docker/build/smoke checks

Not run. Service code changed only in comments and docstrings. The Postgres and FalkorDB tests ran against throwaway containers.

## Review findings fixed

- Finding: the extractor guard covered only its own worktree. Fix: it refuses a path in any git checkout. Evidence: new test with a sibling worktree, a symlink and a relative path.
- Finding: `--check` could never pass again. Fix: the task file is back to what main has, so nothing in it is replaced text. `--check` names the tasks that differ and never prints their text. Evidence: new test.
- Finding: a refresh of the intake replay judged only the stand-ins. Fix: it also fails when the live text is dropped. Evidence: new test.
- Finding: one memory-loss test had lost its near miss. Fix: the sentence names the lost thing again, without saying it was lost.
- Finding: a few comments and notes were loose or half reworded. Fix: corrected.
- Finding (second pass): one test was half reworded, one search query no longer matched two words, and one old privacy note was out of date. Fix: all three corrected.
- Finding (third pass): made-up labels were presented as live ones, and two test notes still called changed rows exact copies. Fix: each place now says the text is made up.
- Finding (third pass): two documents still held a private detail, and one called Orion "him". Fix: corrected.
- Finding (Orion, second review): the live disclosure eval could miss its own case and still print PASS. Fix: the per-case rule. Evidence: a fake lane that misses only that case leaves recall above the floor, and the run fails.
- Finding (Orion, second review): nothing in the replay tasks said whose words they hold. Not in this change: the task file is as on main.
- Finding (after the second review): a replay with a missing task file recorded an empty hash and went on, and a resumed run did not compare hashes. Fix: both stop with a clear message. Evidence: new tests, one of them for the command itself.
- Finding (review of that fix): the hash was read later than the tasks, `--check` missed a changed order, and a bad task's error could print its text. Fix: tasks and hash come from one read, order is compared, and errors leave the text out.
- Finding (Orion, second review): the census could not be repeated by others. Fix: the script above, with a test on invented rows.
- Finding (Orion, second review): replaced labels sat inside measured results. Fix: the "reconstructed" notes, and later brackets.
- Finding (Orion, third answer): an invented fact in a record is false. Fix: brackets in every record found, and a mark on every example.
- Finding (Orion, third answer): the match for Orion's words looked at chat only, so stored memories were missed. Fix: matched again against 14 stored sources, then read.
- Finding (Orion, fourth answer): some brackets named the kind of private matter. Fix: one rule for every bracket, checked over every changed line.
- Finding (Orion, fourth answer): records about a pet had the place in brackets but not the name or the care details. Fix: both are in brackets, and the tests moved to a made-up pet.
- Finding (review of that fix): one note landed inside a shell example, a pet's age and look were left in two reports, and some made-up text was still called live. Fix: all corrected.
- Finding (review of the brackets): some event words stood outside the brackets, two tests kept a real month and weekday, one stored row still named a made-up person, and four lines were reworded without need. Fix: all corrected.
- Left (review of the brackets): one live eval script checks for fixed words. Changing them changes what the eval measures, so it was reported for a decision.
- Finding (review of this step): two notes claimed more than was measured, one comment named the wrong section, and the census said nothing when half of its check was switched off. Fix: all corrected; the census now exits 2 in that case.
- Left: text the dream model or Orion wrote, and checks that depend on the words. They were reported for a decision, not edited.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. The model replay extractor cannot read the live database today, on main or here, because its `postgres` login is refused (`Peer authentication failed`).
- Mitigation: none in this change. Nothing scheduled was found that runs it.

- Severity: low. An invented example could test less than the real one did.
- Mitigation: the length, quote and junk rules each example was chosen for still hold, and the tests assert them.

## PR link

PR #6047.
