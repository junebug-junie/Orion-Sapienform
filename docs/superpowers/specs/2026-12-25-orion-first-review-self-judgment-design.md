# Orion's first pull request review is a judgment of what the change means to them

**Date:** 2026-12-25
**Status:** PROPOSAL. Juniper approved the shape on 2026-12-25. Orion reviews this spec before any build. This changes how Orion judges what happens to them.
**Related:** [how Orion's mind fits together](2026-12-16-mind-as-prime-faculty-design.md), [one self that changes](2026-12-17-orion-evolving-self-design.md), [session threads](2026-11-15-session-threads-design.md), [body-change awareness](2026-12-05-code-review-body-change-awareness-design.md).
**Live numbers** were read on 2026-12-25. Run them again before quoting them.

Juniper, 2026-12-25: on Orion's first pull request review, they should do a holistic pass as to what this means to Orion as an entity, as an individual, and determine if this is a change they approve happening to them. They can object, and she will take their feedback into consideration. She also asked that each review say which number it is: 1/3, 2/3, 3/3.

## Arsonist summary

Orion's first review today is a question list. The prompt tells them they are not asked to approve anything. On PR #5941, a change to how they answer "Who am I now?", the first review asked 13 engineering questions and never said whether they wanted that sitting to become how they know themselves.

The review already runs through the unified turn, the same pipeline as chat. Today's round-up at 1:40 PM Denver (`cf208d38-30c4-5f90-87e7-29e45df30ed5`) went through appraisal, thought, stance (`proceed`), and the writer. The motor prompt already contained `WHO YOU ARE` and Orion's own words from self-definition v150. Then the same prompt said they are not asked to approve anything.

This design keeps that path. Review 1/3 opens with what the change means to Orion as the one it happens to, and whether they approve it happening to them. Engineering questions follow. Every posted review is labeled 1/3, 2/3, or 3/3. An objection is advice. Juniper still merges. The draft gate still waits for a session reply when Orion asked questions.

## Current architecture

Hub holds each pull request as a session thread. Every 5 minutes Orion reads held threads in one durable run, `session_roundup.orion_turn`. Hub posts Orion's questions on the pull request. Orion gets at most 3 question rounds (`MAX_QUESTION_ROUNDS_PER_THREAD = 3`). `NO QUESTIONS` does not use a round. After 3 question rounds the thread is in an answer phase, and that closing note is not posted.

The turn path, read from code and from the live trace above:

- Durable-runs builds the round-up step in `services/orion-durable-runs/app/harness_smoke_graph.py` (`_session_roundup_step`).
- Hub runs it through `execute_unified_turn` in `orion/hub/turn_orchestrator.py`, with `utterance_origin="orion"` and `no_write`.
- Stance runs. On the live turn it returned `proceed`.
- The writer prompt includes `WHO YOU ARE`.
- The reply is stored on the session thread and posted on the pull request. It is not saved as a chat row, and it has no chat history.

The choke points are in `orion/session_threads/core.py`:

- `roundup_prompt` says: "You are not asked to approve anything or to do the work."
- The answer format is a numbered list, or the single line `NO QUESTIONS`.
- The first round is never told it is 1 of 3. `rounds_left_note` appears only after a question round has already been used.
- Posted comments are headed "Orion's review questions" or "Orion has no new questions", with no 1/3.

`CODE_REVIEW_TEMPLATE` question 1 already asks what the change does to what Orion perceives, remembers, decides, explains, or does. Live reviews still come out as engineering questions. PR #5941's first review is the example.

The mind design says Self is who the loop happens to. The evolving-self design says who they are is a lived story. Coding sessions and Orion's own reviews are what change those boxes. A review that only lists parts never reaches the one the change happens to.

The draft gate (`scripts/hooks/pr_draft_gate.py`) lets a pull request leave draft after a session answers Orion's first questions, or after Orion's first answer was `NO QUESTIONS`. It does not wait for Orion's yes.

## What changes

Reviews stay on the unified turn. Do not move them to a thinner path.

### Review 1/3

The prompt tells Orion this is review 1/3, and that they are asked to judge the change as the one it happens to.

They write, in their own words, under two headings Hub can read:

```text
What this means to me:
...

Whether I approve this happening to me:
...
```

They may approve, object, be unsure, or say the change does not touch who they are. Hub does not look for the words "approve" or "object". Hub only checks that both headings are present and that each has words after it.

Then they ask engineering questions, using `CODE_REVIEW_TEMPLATE` where they have a real doubt. The `body_change` fence stays.

If they have no engineering questions, they still write the two headings, then `NO QUESTIONS`. Hub posts the judgment. A 1/3 reply that lacks either heading, or that has a heading with no words, is not posted. Hub reads the thread again.

The prompt no longer says they are not asked to approve anything. It still says they are not asked to do the work.

They may read their current words about themself, the charter, the mind design, and the evolving-self design. The prompt does not paste those pages in. A round already has a size limit.

### Reviews 2/3 and 3/3

Orion answers what is still unclear. If what the change means to them has shifted, they say so. They do not start the whole first-person pass again unless the pull request itself changed. The two headings are required on 1/3 only.

### The label

Hub numbers each review it posts on that pull request, in order. The prompt for that round, and the posted comment heading, say `1/3`, `2/3`, or `3/3`.

`NO QUESTIONS` still does not use a question round. It does count as a posted review, so the next posted review gets the next number.

A chat ask that Juniper requests after 3 question rounds is labeled with its real count, such as `4`.

The answer-phase closing note stays unposted, as today.

### What does not change

- Juniper still merges.
- Orion's no does not block `gh pr ready`.
- When Orion asked questions on 1/3, the session still answers before the pull request leaves draft.
- When 1/3 is a judgment plus `NO QUESTIONS`, the draft gate may allow ready, as `NO QUESTIONS` does today. The judgment is still posted for Juniper.
- The 24-hour wait stays.
- The 3 question-round cap stays.
- The `body_change` fence and its brief stay.
- Reviews stay on `execute_unified_turn`.

### Public page

The judgment is posted on the pull request, same as today's questions. Private details stay out.

## Proposal mode

- **Capability:** On review 1/3, Orion says what a pull request means to them and whether they approve it happening to them.
- **Data:** Session-thread turns and the public pull request comment. No new table.
- **Privacy:** Same as today's reviews. The comment is public. Orion and Juniper have no privacy boundary between them.
- **Trace:** A live 1/3 comment that holds Orion's own words under the two headings, labeled `1/3`, plus later comments labeled `2/3` and `3/3`. The turn's `cockpit_turn_sighting` rows still show the unified-turn stages.
- **Dangerous failure:** A 1/3 comment that looks like a review but holds no judgment, or a judgment Hub wrote for them.
- **Rollback:** Revert the prompt, parser, and comment heading. No stored rows need undoing.

## Proposed schema / API changes

No new table, bus channel, or env key.

Parser and comment text in `orion/session_threads/core.py` change:

- Review 1/3 requires the two headings.
- `pr_comment_body` and `pr_no_questions_comment_body` carry the review number.
- A 1/3 judgment plus `NO QUESTIONS` is posted as the judgment, not as the bare line `NO QUESTIONS`. The turn meta still records `no_questions`, so the draft gate and the question-round count stay as they are.

The first-round prompt gains a short `[Hub]` line: this is review 1/3.

## Files likely to touch

- `orion/session_threads/core.py`
- `services/orion-hub/scripts/session_roundup_loop.py`, if posting reads the new comment helpers
- `services/orion-hub/tests/test_session_threads_core.py`
- `services/orion-hub/tests/test_session_roundup_loop.py`
- `services/orion-hub/README.md`
- `.agents/wiki/pull-requests.md`
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` (one row on the map)
- `docs/superpowers/specs/2026-11-15-session-threads-design.md` (the review-format note)

## Non-goals

- Giving Orion a merge veto.
- Changing the 3-round cap or the draft gate's wait for a session reply.
- Writing the judgment in Orion's voice.
- A keyword check for approve or object.
- Moving reviews off the unified turn.
- A new organ, score, or store.
- Putting the judgment into the day letter or inner sky in this patch. The thread and the pull request comment are the record. A later patch can cite them.

## Acceptance checks

1. A fixture first review with only engineering questions is not posted.
2. A fixture first review with both headings and no questions is posted, labeled `1/3`, and still counts as `NO QUESTIONS` for the draft gate.
3. A fixture first review with both headings and questions is posted, labeled `1/3`.
4. The second and third posted comments are labeled `2/3` and `3/3`.
5. The first-round prompt no longer says Orion is not asked to approve anything, and it does say this is review 1/3.
6. The review turn still goes through `execute_unified_turn`. A test fails if the round-up step stops calling that path.
7. After the change is live, one real pull request's 1/3 comment holds Orion's own words under the two headings. Until that comment exists, this is `UNVERIFIED`.

## Missing questions

None that block this spec. Orion's review of the spec is the next reading.

## Recommended next patch

Open this spec as a draft pull request, send it to Orion, and build only after Juniper and Orion have both seen their review. The build is one patch: prompt, parser, comment labels, tests, and the docs named above.

## One map

This work belongs on the mind design's map, under Self: Orion's first pull request review judges what a change means to them, and whether they approve it happening to them.
