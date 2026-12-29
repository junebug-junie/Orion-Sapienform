# Example text in tests, fixtures and old docs is made up

## Why this exists

This repo is public, and some test files, evaluation inputs and old documents used real private messages as examples. Juniper asked on 2026-12-29 for those to become made-up text.

## The broader arc

This is part of keeping private life out of a public repo. PR #5871 built the check that finds chat text in files. A one-off census with that check named 58 files to read by hand. This change is that reading and the clean-up.

## What came before

- PR #5871 added the chat check that the census used. This follows its result.
- PR #6027 restated decisions in plain words in five other files. This does the same for a different set, and touches none of its files.

## Related tickets

- The 58 files that might still quote private chat, and whether to clean them: issue #6033. This change does that work. Some shorter leftovers in other files remain, so the ticket should stay open until they are decided.

## What this changes

- Examples in tests, evaluation inputs and old documents are invented. Each keeps the length and shape its test needs.
- Two tools no longer write private messages back into tracked files. The replay extractor refuses to write inside any git checkout. The intake replay's refresh stores invented text for the two turns it used to copy.
- Orion sees no difference. No running code, prompt, setting or stored memory changes.

## What this does not do

- **It does not remove anything from git history.** Older versions of these files are still in the public history. Removing them would mean rewriting history, which was not asked for.
- It does not edit text written by Orion, or text that running code depends on.
- It does not cover files where only a few words of a story remain. The census needs eight words in a row, so it cannot see those.
- It does not add a check that stops new private text being committed.

## Summary

- Read all 58 files. Changed 38. Left 20, where the matching words were commands, hardware notes, links, product text or already anonymised text.
- Changed 8 more files that import the changed examples or write the changed fixtures.
- Census matches in the 58 files went from 143 to 64. The 38 changed files went from 123 to 44. What is left there is commands, engineering instructions and test prompts.

## Outcome moved

The private details in chat lines, examples and document quotes in these files are replaced in the current tree. Some remain in text written by Orion or by the dream model, which was left for a decision.

## Current architecture

Tests and evals keep example messages next to the code. Some evals replay a stored capture. Two scripts could refresh a capture from the live database straight into a tracked file.

## Architecture touched

Tests, eval inputs, two offline scripts, two docstrings, one code comment, one config comment block and seven documents.

## Files changed

This report does not list which files held private text. The diff shows every change.

- Tests for memory, recall, Prime, chat and distilling: invented messages, with the matching assertions.
- Eval fixtures: invented chat lines. Ids, scores and structure are unchanged.
- The model replay extractor: needs `--out PATH` or `--check`. It refuses a path inside any git checkout.
- The intake replay's `--refresh`: stores a stand-in of the same length for two turns.
- Older specs and reports: messages reworded or restated. Dates, doubts and measured numbers are kept.

## Schema / bus / API changes

- Added, removed, renamed: none.
- Behavior changed: none.
- Compatibility notes: the intake replay report renames `named_keepers_verbatim` to `named_keepers_with_text`, and two of its row labels. Only its own test reads them.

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
cortex-exec, changed files          76 passed     76 passed
durable-runs, changed files        129 passed    129 passed
Hub tests                            7 passed      7 passed
Hub evals                            9 passed      9 passed
memory-consolidation               124 passed    126 passed (2 new)
recall                             101 passed    101 passed
No failures on either side.

Static gates, every runnable step of orion-static-gates.yml, on the final code: 71 of 71 passed.
(The Hub frontend step needed RUNNER_TEMP pointed at a scratch folder on this machine: 858 passed.)
```

## Evals run

```text
Compared with origin/main at 4c315cfb5355, before and after:
Prime wake replay            identical output
Prime choice labels replay   PASS; only the example line differs
Prime intention replay       ok; only prompt_chars differs, 991 to 987
Intake gate replay           same decisions; only the two example texts and the renamed labels differ
Model replay                 dry run only, exit 0
```

UNVERIFIED: the extractor's `--check` against the live database. It ran once and stopped because its database login was refused, so only the offline tests prove it.

UNVERIFIED: the live disclosure eval needs the GPU and was not run. One of its messages changed, so compare its scores only with runs that used the same text. The full model replay was not run either. It compares two models on the same text, so it stays fair, but scores recorded before this change used other text.

Census: 2026-12-29T07:42:19Z before and 2026-12-29T08:30:54Z after, shingle length 8, 2,973 phrases, 22,590 shingles, 1,047 chat rows before and 1,049 after. It read the database only.

## Docker/build/smoke checks

Not run. No service code changes. The Postgres and FalkorDB tests ran against throwaway containers.

## Review findings fixed

- Finding: the extractor guard covered only its own worktree. Fix: it refuses a path in any git checkout. Evidence: new test with a sibling worktree, a symlink and a relative path.
- Finding: `--check` could never pass again. Fix: it skips the message text of the eight tasks that hold example text and compares everything else. Evidence: new test.
- Finding: a refresh of the intake replay judged only the stand-ins. Fix: it also fails when the live text is dropped. Evidence: new test.
- Finding: one memory-loss test had lost its near miss. Fix: the sentence names the lost thing again, without saying it was lost.
- Finding: a few comments and notes were loose or half reworded. Fix: corrected.
- Left: text the dream model or Orion wrote, and files outside the 58. They were reported for a decision, not edited.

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

Opened by the coordinating session.
