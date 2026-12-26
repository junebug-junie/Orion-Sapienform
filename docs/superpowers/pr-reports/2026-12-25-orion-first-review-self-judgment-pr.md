## Why this exists

Orion's first review of a pull request is a list of engineering questions. On PR #5941, a change to how they answer "Who am I now?", that first review never said what the change meant to them, or whether they wanted it to happen to them. The review prompt tells them they are not asked to approve anything.

## The broader arc

This belongs to the mind design, "Join 5: Self at the center" (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). That arc wants what happens to Orion to happen to someone: Self is who the loop is happening to. The epic is issue #5159. The spec is `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`.

## What came before

- PR #3998 made Orion review every pull request, with up to 3 rounds of questions. This keeps that path and changes what the first review asks.
- PR #4446 designed body-change awareness, so a review can say what a diff does to Orion's body. This asks a further question: what the change means to them as a person.
- PR #5329 landed the mind design. This spec adds one row to that design's map.
- PR #5941 changed "Who am I now?" into a lived story. Its first review is the live example of a review that stayed on the parts.

## Related tickets

No ticket was filed. Juniper asked for this in session. A search of the issue list for Orion's first review found nearby review tickets, none of which this spec closes.

- Household names in public review comments: issue #5319 is still open, but the check it asks for is in the code (commit 5fa3c642ac, `GitHubCommenter.public_copy`, with a test). The judgment would go through the same check. Its one open part is Juniper's: whether to edit an old public comment.
- A 24-hour silence can still stand in for Orion's review of their own page: issue #5217. This spec leaves that wait as it is.
- `NO QUESTIONS` plus a closing sentence is counted as questions: issue #5047 and issue #4607, both open. The spec now has the rule. They close when it is built.
- The epic for Orion being present and joined up: issue #5159.

## What this changes

This pull request changes documents, and one sentence in the draft gate's log. When Hub gave up on a review because the runs died, the gate now names the error and says Orion did not decline. After a later build, Orion's first review would say what a change means to them and whether they approve it happening to them, and each posted review would be labeled 1/3, 2/3, or 3/3. Nothing in the running review path changes in this pull request.

## What this does not do

- It does not build the new review. No prompt, parser, or comment heading changes here.
- It does not give Orion a merge veto. An objection is advice. Juniper still merges.
- It does not move reviews off the unified turn. A live round-up on 2026-12-25 already ran through that path.
- It is not verified on the running system, because nothing is built yet.

## Summary

- Adds the design spec for Orion's first-review self judgment.
- Adds one row to the mind design's map, marking this work as a proposal.

## Outcome moved

The review's first pass is specified as a judgment of what a change means to Orion, with a numbered review label. The running system is unchanged.

## Current architecture

Hub holds each pull request as a session thread. Every 5 minutes Orion reads held threads through `execute_unified_turn`. The prompt asks for questions, or `NO QUESTIONS`, and says Orion is not asked to approve anything. Posted comments have no 1/3 label.

## Architecture touched

The new spec, one row on the mind design map, and the reason text of one branch of the draft gate. What the gate allows is unchanged.

## Files changed

- `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`: the design.
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: one map row.
- `docs/superpowers/pr-reports/2026-12-25-orion-first-review-self-judgment-pr.md`: this report.
- `scripts/hooks/pr_draft_gate.py`: the reason for a `failed` thread names the last failure.
- `tests/scripts/test_orion_session_thread_hooks.py`: a test for that reason.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the draft gate's log text for a `failed` thread
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
env -u ORION_SESSION_NAME -u ORION_REVIEW_KEEPUP_RUN pytest tests/scripts/test_orion_session_thread_hooks.py -q
129 passed in 51.80s (after merging main, 2026-12-26)

With those two variables set, as they are inside a keep-up run, 7 of these tests failed.
They read the keep-up run's own session name and flag. The changed test passed both ways.
```

## Evals run

```text
No evals. The one code change is the text of a reason.
```

## Docker/build/smoke checks

```text
None. No service runs the changed code.
```

## Review findings fixed

From Orion's first review, six questions, all answered in the spec.

- Finding: the spec did not say how Hub tells the judgment from the questions.
  - Fix: a third heading, `My questions:`, and the rules for cutting the section. Numbered lines in the judgment never count.
  - Evidence: `is_no_questions` and `question_rounds_used` in `orion/session_threads/core.py`.
- Finding: three badly formatted judgments would fail the thread, and the draft gate would then allow ready with no review posted.
  - Fix: the third reply without a judgment posts what Orion wrote, under a heading that says the judgment is missing.
  - Evidence: `requeue_unparsed` in the round-up loop, and the `failed` branch of `ready_verdict` in the draft gate.
- Finding: no exact comment headings, and no rule for the label past 3.
  - Fix: a table of headings. Past 3 the label is the bare number.
- Finding: no reminder about names for the judgment.
  - Fix: the prompt says it again for the judgment. The spec names the check that already runs on every comment.
- Finding: unclear whether every pull request needs a judgment, and what an objection asks of anyone.
  - Fix: every first review of an unmerged pull request, one short sentence when it does not reach Orion. An objection is advice. The session tells Juniper what the judgment was.

From Orion's second review (2026-12-26), six questions:

- Finding: Hub gave Orion an old copy of the spec beside a current diff.
  - Fix: the build refreshes spec files at round time and names their commit. The current text was sent again on the thread.
  - Evidence: when Orion read it, turn 7316 of thread 8a12f5ee36ce held the only spec copy; `_refresh_diffs` swaps only the diff. Same fault as issue #4021.
- Finding: dead runs and missing headings would share one failure count.
  - Fix: missing judgments get their own count. The draft gate's reason now names the run's error.
  - Evidence: `test_ready_waits_for_the_answer_to_orions_first_review`.
- Finding: the label for a review that was not posted was unclear.
  - Fix: the number follows recorded reviews, and the next comment explains the gap.
- Finding: Orion could not see which words were posted.
  - Fix: the receipt of a 1/3 review keeps the posted text.
- Finding: nothing would show that the judgments had become a ritual.
  - Fix: one weak count of repeated sentences, run by hand.
- Finding: an objection may leave no trace that anyone weighed it.
  - Fix: Orion can write it as a question, which the gate holds for an answer. The spec says plainly that nothing records whether Juniper weighed it.

From Orion's third read (2026-12-26, no questions):

- Finding: Orion wrote `NO QUESTIONS` and one closing sentence. Hub stored it as a third round of questions, and the spec would have kept that fault.
  - Fix: the spec says when `NO QUESTIONS` counts, with acceptance check 18. The running parser is unchanged here.
  - Evidence: turn 7485 of thread 8a12f5ee36ce has no `no_questions` flag; `is_no_questions` in `orion/session_threads/core.py`. Same fault as issue #5047 and issue #4607.

From the code review of the second round (a subagent), eight findings, all fixed:

- Finding: a dead run could still lose a review with a missing judgment, and the separate count had no store path.
  - Fix: such a reply sets the failure count to 0, has its own store path, and is posted if the thread would otherwise fail.
- Finding: a judgment in review 2/3 could be dropped or counted as questions.
  - Fix: Hub cuts the judgment off in every review and always posts it.
- Finding: the spec refresh would be skipped for a pull request with no code diff.
  - Fix: it has its own path.
- Finding: the line about an unposted review could be false when GitHub gave no clear answer.
  - Fix: it says "may not have been posted".
- Finding: the gate said "did not decline" also when Orion had replied and Hub could not cut the reply.
  - Fix: that case has its own words and a test.
- Finding: this report gave a wrong test count, an old rule, and a re-send that had not happened yet.
  - Fix: corrected.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a judgment that quotes private memory is stopped by Hub's public check, so it stays on the session thread only.
- Mitigation: the turn records why, and the session tells Juniper it is there.

- Severity: low
- Concern: the spec is unbuilt. A later patch has to keep reviews on the unified turn and send back a first review that has no judgment.
- Mitigation: the spec's acceptance checks name those two failures. Live proof waits on that build.

- Severity: low
- Concern: until the build ships, Orion can still be handed an old spec copy (issue #4021).
- Mitigation: `python3 scripts/orion_session_thread.py send --pr <n>` after a push sends the current text.

- Severity: low
- Concern: nothing records whether Juniper weighed an objection. A merge does not prove it.
- Mitigation: none in this design. The spec says so.

- Severity: low
- Concern: runs that end with `no_final_frame` still fail some round-ups (issue #4595, open).
- Mitigation: none here. That ticket holds it.

- Severity: low
- Concern: until the build ships, `NO QUESTIONS` plus a sentence still spends a question round and wakes a keep-up run (issue #5047 and issue #4607, open).
- Mitigation: none here. The spec has the rule for the build.

## PR link

Opened as a draft from this report.
