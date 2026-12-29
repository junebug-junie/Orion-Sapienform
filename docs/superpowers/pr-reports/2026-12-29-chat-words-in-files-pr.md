# Example text in tests, fixtures and old docs is made up

## Why this exists

This repo is public, and some test files, evaluation inputs and old documents used real private messages as examples. Juniper asked on 2026-12-29 for those to become made-up text.

## The broader arc

This is part of keeping private life out of a public repo. PR #5871 built the check that finds chat text in files. A one-off census with that check named 58 files to read by hand. This change is that reading and the clean-up.

## What came before

- PR #5871 added the chat check that the census used. This follows its result.
- PR #6027 restated decisions in plain words in five other files. This does the same for a different set, and touches none of its files.

## Related tickets

- The 58 files that might still quote private chat, and whether to clean them: issue #6033. This change does that work, and two more passes over shorter leftovers in other files. A few are left for a decision, so the ticket should stay open until then.

## What this changes

- Examples in tests, evaluation inputs and old documents are invented. Each keeps the length and shape its test needs.
- Two tools no longer write private messages back into tracked files. The replay extractor refuses to write inside any git checkout. The intake replay's refresh stores invented text for the two turns it used to copy.
- Orion sees no difference. No running code, prompt, setting or stored memory changes.

## What this does not do

- **It does not remove anything from git history.** Older versions of these files are still in the public history. Removing them would mean rewriting history, which was not asked for.
- It does not edit text written by Orion, or text that running code depends on.
- It does not promise that nothing is left. The census needs eight words in a row, and the later passes searched for known words. Shorter or reworded mentions can still be there.
- It does not change a prompt or an eval check that depends on the words. Those need their own measurement.
- It does not add a check that stops new private text being committed.

## Summary

- Read all 58 files. Changed 41. Left 17, where the matching words were commands, hardware notes, links, product text or already anonymised text.
- Changed 8 more files that import the changed examples or write the changed fixtures.
- Second pass: changed 43 files (3 of them from the 58) with shorter leftovers of the same kind.
- Third pass: changed 40 files (39 of them new to this branch). A wider word search had named 25 of these files, and 22 of those changed. The other 3 stay: one usage line a model reads, and two eval sets that were already invented. The other 18 were found while reading.
- Four quotes of Orion's words in old documents are now plain descriptions, marked "(described, not quoted)". Nothing Orion wrote was reworded.
- Census matches in the 58 files went from 143 to 64. The 41 changed files went from 126 to 47. What is left there is commands, engineering instructions and test prompts.

## Outcome moved

The private details in chat lines, examples and document quotes in these files are replaced in the current tree. Some remain in text written by Orion or by the dream model, which was left for a decision.

## Current architecture

Tests and evals keep example messages next to the code. Some evals replay a stored capture. Two scripts could refresh a capture from the live database straight into a tracked file.

## Architecture touched

Tests, eval inputs and labels, offline eval scripts, comments and docstrings in service code, one config comment block and older documents.

## Files changed

This report does not list which files held private text. The diff shows every change.

- Tests for memory, recall, Prime, chat, Hub, digs and distilling: invented messages, with the matching assertions.
- Eval fixtures: invented chat lines. Ids, scores and structure are unchanged.
- The model replay extractor: needs `--out PATH` or `--check`. It refuses a path inside any git checkout.
- The intake replay's `--refresh`: stores a stand-in of the same length for two turns.
- Eval labels and result summaries: some episode and check names are now neutral. No number changed.
- Recorded judge labels: three free-text reasons are now neutral. No label changed, and nothing reads the reason field.
- Older specs and reports: messages reworded or restated. Dates, doubts and measured numbers are kept.

## Schema / bus / API changes

- Added, removed, renamed: none.
- Behavior changed: none.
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

Static gates, every runnable step of orion-static-gates.yml, on the final code: 71 of 71 passed.
```

## Evals run

```text
Compared with origin/main at 4c315cfb5355, before and after:
Prime wake replay            identical output
Prime choice labels replay   PASS; only the example line differs
Prime intention replay       ok; only prompt_chars differs, 991 to 987
Intake gate replay           same decisions; only example texts and the renamed labels differ
Episode boundary replay      same numbers; one label renamed
Turn signal eval             18 of 18 on both; one example renamed
Model replay                 dry run only, exit 0
```

UNVERIFIED: the extractor's `--check` against the live database. It ran once and stopped because its database login was refused, so only the offline tests prove it.

UNVERIFIED: the live disclosure eval needs the GPU and was not run. One of its messages changed, so compare its scores only with runs that used the same text. The full model replay was not run either. It compares two models on the same text, so it stays fair, but scores recorded before this change used other text.

Census: 2026-12-29T07:42:19Z before and 2026-12-29T10:07:09Z after, shingle length 8, 2,973 phrases, 22,590 shingles, 1,047 chat rows before and 1,049 after. It read the database only.

## Docker/build/smoke checks

Not run. Service code changed only in comments and docstrings. The Postgres and FalkorDB tests ran against throwaway containers.

## Review findings fixed

- Finding: the extractor guard covered only its own worktree. Fix: it refuses a path in any git checkout. Evidence: new test with a sibling worktree, a symlink and a relative path.
- Finding: `--check` could never pass again. Fix: it skips the message text of the eight tasks that hold example text and compares everything else. Evidence: new test.
- Finding: a refresh of the intake replay judged only the stand-ins. Fix: it also fails when the live text is dropped. Evidence: new test.
- Finding: one memory-loss test had lost its near miss. Fix: the sentence names the lost thing again, without saying it was lost.
- Finding: a few comments and notes were loose or half reworded. Fix: corrected.
- Finding (second pass): one test was half reworded, one search query no longer matched two words, and one old privacy note was out of date. Fix: all three corrected.
- Finding (third pass): made-up labels were presented as live ones, and two test notes still called changed rows exact copies. Fix: each place now says the text is made up.
- Finding (third pass): two documents still held a private detail, and one called Orion "him". Fix: corrected.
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
