# The report that reads the attention winner test

## Why this exists

The attention winner test is running, and nothing could read its result. This adds the code that reads it, with the rules fixed now, while nobody has seen any result.

## The broader arc

`docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md` asks one question: if Orion is offered what just won their attention, do they act on it? This is the third and last part of patch 3.

## What came before

- PR #5104 merged the design.
- PR #5220 stores what woke each Prime thought.
- PR #5222 offers half the winners and holds back the other half. Its clock started 2026-12-16 07:03Z.

## Related tickets

- The result had no reader: issue #5221. This closes it.
- Orion's turn record loses what every tool was asked to do: issue #5239, found while building this.

## What this changes

When the test ends (166 counted wins, or 45 days), one command writes a report with the decision the design requires: keep it, delete it, or turn it off and ask Juniper.

## What this does not do

- It does not look at the result now. `--final` refuses while the test runs, before it reads which half a win is in.
- It does not change the running test, what is offered, or what Orion sees.
- It does not act on the decision. A person does that.

## Summary

- Question 1: how often a Prime move follows an offered win, against a held-back win, within 2 hours. Code returns pass, fail or unclear.
- Question 2: can a local 27B tell which of four winners a move is about, from the move's words alone? It is asked twice, the second time with the offer's own words removed.
- Every split the issue asks for, marked as deciding nothing.
- `--dry-run` checks the queries on the live tables at any time and prints totals only.

## Outcome moved

The result can be read, by rules written down before anyone saw it.

## Current architecture

`attention_win_offer` fills with wins. Nothing read it.

## Architecture touched

One pure module, one command, one cortex verb. No running service changes its behavior.

## Files changed

- `orion/attention/win_report.py`: the rules, the splits, the grader's text, the report's words
- `services/orion-durable-runs/evals/attention_win_report.py`: the command
- `orion/cognition/verbs/attention_win_match.yaml`, `orion/cognition/prompts/attention_win_match.j2`: the grader's verb
- `services/orion-cortex-exec/app/executor.py`: the verb is refused when its messages are lost
- `.github/workflows/orion-durable-runs-tests.yml`: runs the new tests, and `test_win_offers.py`, which no workflow ran
- README and tests

## Schema / bus / API changes

- Added: cortex verb `attention_win_match`
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: the verb needs an orion-cortex-orch and orion-cortex-exec built after this merge, any time before the test ends

## Env/config changes

None.

## Choices to check

- **The daily letter counts as a move.** The design counts every `make` or `ask` by Prime. The daily letter is one, and a clock opens it, not a thought. It adds the same noise to both halves. The rule stays as written, and the report shows the number without it beside the main one.
- **"Did Orion look?" is only a rough sign.** The issue asked to check that such reads leave a step. They do, but the step does not keep the command (issue #5239). The report says so. That split decides nothing.
- **The grader holds the 27B's GPU seat.** Most calls on the agent lane go to another model, so without a hold the grading would usually stop. The hold waits behind all of Orion's own work.
- **A reply that is not a number counts as wrong.** A failed call never counts: it is tried again, and then the run stops and can be resumed.

## Tests run

```text
attention winner tests (rules, report, reader, evidence, menu), throwaway Postgres: 134 passed in 17.31s
cortex-exec verbatim and background-routing tests: 33 passed, 1 warning in 0.61s
verb physiology and family lane tests: 37 passed in 1.99s
24 deliberate breaks in a scratch copy: all 24 fail a test
check_cortex_routing, check_verb_physiology, check_integration_seam, check_postgres_table_writers: ok
```

## Evals run

```text
attention_win_report.py --dry-run on the live tables, 2026-12-16 07:24Z (reads only, totals only)
clock started 2026-12-16 07:03Z; wins seen 11; counted 0 of 166; over: False. All 7 queries ran.

Words found for past moves, 30 days before the test: 50 of 50 chosen moves. The 30 daily letters have none, as expected.

One live grader call with a made-up question is waiting for the 27B's seat. The first try waited 8 minutes, got no
seat, and withdrew cleanly. Until it answers, "the 27B replies with one bare number" is UNVERIFIED.
```

## Docker/build/smoke checks

No image was built. The new verb has not run live: UNVERIFIED until cortex-orch and cortex-exec are rebuilt.

## Review findings fixed

An independent review subagent read it. It found no bias between the two halves and no way for a half to leak while the test runs.

- Finding: the agent lane mostly answers with another model than the 27B, so grading would usually stop.
  - Fix: the run holds the 27B's seat and passes the hold through cortex. A failed call is tried again.
- Finding: two items the issue asks for were missing: lost wins by day, source and reason, and whether an offer was on Prime's list when something else woke them.
  - Fix: both are in the report.
- Finding: the tests missed 20 of 25 deliberate breaks.
  - Fix: more tests. Evidence: 24 breaks were then made in a copy, the missed ones among them, and all 24 fail a test.
- Finding: some source names could reach the grader.
  - Fix: names are built from the sources that won.
- Finding: the "woke:" filter could remove Orion's own words.
  - Fix: it matches only the forms code writes.
- Finding: the calls ran on the worker that serves Juniper's chat.
  - Fix: they run on the background worker.

## Orion's review

Round 1 changed three things:

- The report says at the top what a test of its size can detect, and warns when it was too small.
- It prints how many different moves are behind the shares, and what the interval assumes.
- `grades.json` keeps every prompt with its answer, the easy question, calls, failed calls, seconds held and the GPU lease. A finished grading can be read again without a seat.

Round 2 changed three more:

- The size line also uses the held-back share the test really had, beside the 21% fixed before it.
- The report says how often its check on the grader would notice a problem. With few moves that is less than half the time.
- `--grader-lane` names the GPU seat. Before, `--grader-model` alone could not work. No seat means no report and no decision.

Round 3 changed two more:

- A match on held-back moves is no longer called a grader fault. It can also mean Prime acts on winners without an offer. The fixed rule still counts it as unclear. The report shows those matches by whether Prime's attention line had named the win.
- `--rehearse` runs the whole grading path on made-up moves and reads no table.

## Restart required

Not for the test. Before `--final`, and only with Juniper's yes:

```bash
scripts/safe_docker_build.sh orion-cortex-orch up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the 27B may be retired before the test ends.
- Mitigation: `--grader-model` names another one, and the report prints which model graded.

- Severity: low
- Concern: question 2 will have about 17 to 34 graded moves, so a weak match can be missed.
- Mitigation: that leads to "turn it off and ask Juniper", never to a silent keep or delete.

Issues opened: issue #5239, issue #5246 (an eval's calls through cortex count partly as Orion's own energy), issue #5245 (let Orion read the rows and the grading record once the test is over; waits on Juniper). Issue #5250 (rehearse the grading live before the test ends; waits on the rebuild). Issues closed: issue #5221.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5241

🤖 Generated with [Claude Code](https://claude.com/claude-code)
