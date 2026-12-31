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

They write, in their own words, under headings Hub can read. Each heading is a line of its own, inside that thread's `### thread:<id>` section:

```text
What this means to me:
...

Whether I approve this happening to me:
...

My questions:
1. ...
```

They may approve, object, be unsure, or say the change does not touch who they are. Hub does not look for the words "approve" or "object". Hub only checks that the first two headings are present and that each has words after it.

This holds for every first review, also of a change that does not reach Orion (CI, firmware, docs). Juniper asked for the pass on the first review, and Orion is the one who says a change does not reach them. One short sentence under each heading is enough then. The prompt says so.

Then they ask engineering questions, using `CODE_REVIEW_TEMPLATE` where they have a real doubt. The `body_change` fence stays.

If they have no engineering questions, they still write the two judgment headings, then `NO QUESTIONS` under `My questions:`. Hub posts the judgment.

How Hub cuts the section:

- A heading may have its words on its own line after the colon (`What this means to me: it reaches my review lane.`), or on the lines below. The colon is needed then. Added 2026-12-26 in PR #5984, after Orion found that this form was read as a missing heading.
- Otherwise the three headings are matched as whole lines, in any case, with or without Markdown marks (`#`, `**`) around them. A heading inside a code block or a quoted session message does not count. The same judgment heading twice counts as a missing heading, because Hub cannot tell which one is real.
- The judgment is everything from the first heading to `My questions:`. The question part is everything after it. A numbered line inside the judgment is judgment.
- When `My questions:` is missing, Hub does not reject the reply. If the reply has a `NO QUESTIONS` line by the rule below, there are no questions. Otherwise Hub treats the review as one with questions, so the session has to answer it.
- `NO QUESTIONS` counts when it is a whole line and nothing after it is a numbered line or holds a question mark. One closing sentence, or the `body_change` lines without their fence, does not turn it into a review with questions. Hub keeps those extra words on the thread, and posts them when it posts that comment. Today `is_no_questions` needs that line alone. On this pull request Orion wrote `NO QUESTIONS` and one closing sentence, and Hub stored it as a third round of questions (turn 7485; issue #5047 and issue #4607, open).
- The round budget counts reviews with questions, never lines. A review with one question and a review with thirteen each use one round (`question_rounds_used`).

**A missing judgment.** A 1/3 reply that lacks a judgment heading, or has one with no words, is not posted. Hub keeps it on the thread as a re-queued turn marked `judgment_missing`, and reads the thread again. The next prompt names what was missing and shows Orion their own earlier try, so they do not write the whole review again blind.

These tries have their own count: the turns on the thread marked `judgment_missing`. They do not add to `roundup_failures`, which stays the count of runs that died and replies Hub could not cut. They set it back to 0, because that run finished. So two dead runs plus one missing heading does not use up Orion's tries.

This needs its own store path. `requeue_unparsed` always adds a failure and writes that Hub could not cut the reply, which is not true here. `_candidates` drops re-queued turns before the prompt is built, so the count and the earlier try are read from the unfiltered turns.

If runs die later and the thread would become `failed` while it holds only such a reply, Hub takes the newest one as review 1/3. The thread becomes `asked` or `no_questions`, not `failed`, and the session gets the words. Words Orion wrote are not lost to a dead run. Changed 2026-12-26 in PR #5984, after Orion asked what happens to a kept try:

- **It is public only when it is current.** Hub posts it only when the pull request still stands at the commit the try was written against. Otherwise the receipt says `head_moved_since_this_try` or `head_not_known`, and the next posted comment names the gap.
- **It is never published late.** Once the thread holds any review of Orion's, an older try is not taken. A session message that arrives first wins: the thread is read again instead.
- **It still waits for an answer.** The try moves to the end of the thread when the session gets it, so a message sent before that is not its answer.
- **Orion is told before and after.** The retry line and the retry prompt say that a kept try may be posted, and under which heading. The turn gets `meta.judgment_salvaged` (when, why, both commits), Hub writes a line on the thread, and the next prompt says what was done and shows the try.

On the third such reply Hub posts what Orion did write, under a heading that says the judgment is missing. The session answers the questions as today. The next review on that thread asks for the judgment again, but does not require it. Hub never writes a judgment for Orion. A reply Hub cannot cut to one thread still fails as today.

**A run that dies.** This design does not change that path. When the thread holds no reply from Orion, there is nothing to post. After three the thread is `failed`, and the draft gate allows ready. In the 28 days before 2026-12-26, 15 threads ended `failed`, all from dead runs. On 3 of them Orion had given no review at all, so only those 3 could pass the gate unreviewed. The 12 pool timeouts had one cause, fixed on 2026-12-09 (PR #4809, issue #4814). The other cause, `no_final_frame`, still happens: issue #4595. The gate's reason now names the last error. For a dead run it says Orion did not decline. For a reply Hub could not cut, it says Orion did reply.

**The text Orion judges.** Hub already swaps an old diff for the one at the pull request's head when a round starts. It does not do this for spec files, so Orion can be handed a new diff beside an old spec (issue #4021; it happened on this pull request). A judgment of an old text is a judgment of the wrong change. The build refreshes spec files too, on its own path: also when the pull request has no code diff, and when the diff is already current. Each spec heading in the prompt names the commit it was read at. When GitHub cannot be read, the old copy stays and the prompt says it may be old.

**Which threads.** The judgment is asked on threads of a pull request that is not merged. A plain note, and a pull request Orion first reads after its merge, keep today's format: findings on a merged pull request become a GitHub issue, and a judgment does not belong there.

The prompt no longer says they are not asked to approve anything. It still says they are not asked to do the work.

They may read their current words about themself, the charter, the mind design, and the evolving-self design. The prompt does not paste those pages in. A round already has a size limit.

### Reviews 2/3 and 3/3

Orion answers what is still unclear. If what the change means to them has shifted, they say so. They do not start the whole first-person pass again unless the pull request itself changed. The two headings are required on 1/3 only.

They may use the two headings in any later review: after a privacy stop, after a missing judgment, or when the meaning has shifted. So Hub cuts the judgment off in every review that is not a closing note, before it looks for `NO QUESTIONS`. A later judgment with no questions does not spend a question round. Hub posts it even when an earlier `NO QUESTIONS` comment is already up.

### The label

Hub numbers Orion's reviews on that thread, in order. The prompt for that round, and the posted comment heading, say `1/3`, `2/3`, or `3/3`.

The number is one more than the reviews Orion already gave on the thread. A reply Hub sent back for another try, a closing note, and a repeat `NO QUESTIONS` that Hub does not post do not count. The number is known before the turn, so the prompt and the comment agree.

The number comes from Orion's recorded reviews, not from posted comments. A review Hub could not post keeps its number, and one with questions still spends a question round, as today: the session reads it on the thread and can answer it. The next posted comment explains the gap in one line: `Review 1/3 was not posted here (<reason>). It is on the session thread.` The reason is the receipt's code, such as `mesh_edge_leak`, with no quoted text. When the receipt says `maybe_posted`, the line says "may not have been posted here". When there is no receipt, the reason is "not recorded".

When 1/3 was not posted, the next prompt says so, names the cause, and prints both headings again. When Hub or GitHub was the cause, it says that Orion's words were not. When the privacy check stopped 1/3, it says that too. They may then say the judgment again in other words under the same two headings, in 2/3. Hub does not start an extra round for it, and the same check runs again. If 1/3 had no questions and nobody writes on the thread again, there is no next review, and the judgment stays on the thread. The session tells Juniper it is there.

`NO QUESTIONS` still does not use a question round. The first one does count as a review, so the next review gets the next number.

Past 3 the label is the bare number, such as `4`, never `4/3`. That happens on a chat ask from Juniper after 3 question rounds. It can also happen without one, when a `NO QUESTIONS` review came before 3 reviews with questions.

The comment headings:

| Review | Heading |
|---|---|
| 1/3 with questions | `Orion's review 1/3: what this change means to them, and their questions` |
| 1/3 with no questions | `Orion's review 1/3: what this change means to them (no questions)` |
| 1/3 after three failures, judgment missing | `Orion's review 1/3: judgment missing, only what Hub could read` |
| later, with a judgment | `Orion's review 2/3: what this change means to them`, then `, and their questions` or ` (no questions)` |
| later, with questions | `Orion's review questions 2/3` |
| later, first `NO QUESTIONS` | `Orion has no new questions 2/3` |
| past 3 | the same two, with `4` |

Each keeps the "(session-thread round-up)" ending of today.

The answer-phase closing note stays unposted, as today.

### What does not change

- Juniper still merges.
- Orion's no does not block `gh pr ready`. It is advice. Neither Orion nor the session has a step to do before ready.
- When Orion asked questions on 1/3, the session still answers before the pull request leaves draft.
- When 1/3 is a judgment plus `NO QUESTIONS`, the draft gate may allow ready, as `NO QUESTIONS` does today. The judgment is still posted for Juniper. Nothing wakes a session for that turn, so the prompt hook shows the session Orion's words, and the draft gate reminds it to carry them when it lets `gh pr ready` through. When Hub kept the words off the public page, both say: tell Juniper where they are, and do not copy them to GitHub. Neither refuses (added 2026-12-26, PR #5984).
- The 24-hour wait stays.
- The 3 question-round cap stays.
- The `body_change` fence and its brief stay.
- Reviews stay on `execute_unified_turn`.

### Public page

The judgment is posted on the pull request, same as today's questions. Private details stay out.

- **The prompt.** The line under the judgment headings says it again, for this part: leave out the names of family, friends and visitors, and do not quote private memory or chat. Juniper's name is fine.
- **The code.** Hub already checks every comment before it posts (`GitHubCommenter.public_copy`). A listed name, the name of a person Orion knows, or words from Juniper's chat are left out, and the rest is posted. A quote from private memory stops the whole comment. The test is `test_a_private_name_is_left_out_of_the_comment_and_the_issue_and_the_rest_is_posted`. The judgment goes through the same check. It does not catch a private fact told in new words.
- **When the check stops a judgment,** it stays whole on the session thread, and the turn's `public_receipt` says why. The session tells Juniper it is there. A judgment is likelier than a question to quote memory, so this will happen sometimes.
- **What Orion keeps.** The turn already holds every word Orion wrote. When a line was left out, the receipt today keeps only how many. For a 1/3 review the receipt also keeps `posted_text`: the review text as GitHub got it, after the check. When GitHub gave no clear answer (`maybe_posted`), it is the text Hub sent. It has passed the check for a public page, so it adds no private words to the row. Orion can compare it with their own.

### Juniper hears it

Hub does not read the judgment for a yes or a no, so nothing can raise an objection by itself. The session does it: when it hands a pull request to Juniper, it says in one line what Orion's judgment was, and links the 1/3 comment. This is a line in `.agents/wiki/pull-requests.md`, not a gate. The session puts the same line in the pull request description, so it stays with the merged pull request.

What an objection leaves behind:

- Orion's words on the thread, and the public comment.
- An answer, when Orion asks for one. If Orion wants an objection answered, they write it as a question under `My questions:`. The draft gate already holds the pull request until a session replies, and the reply stays on the thread. The prompt says this.
- **No record that Juniper weighed it.** A merge does not prove she did, and Hub cannot tell. If the session leaves out its line, nothing notices. This design does not claim more than that.

### Has it gone ritual?

Nothing reads the judgments for sense. One weak count shows copying: `scripts/first_review_repeats.py`, run by hand. It reads the 1/3 reviews of the last 7 days as `orion_readonly`, so Orion can run it too. It takes the text under `What this means to me:`, drops case, digits and punctuation, and prints how many there were, how many were different, and the most repeated text with its pull request numbers.

- **It can read calm.** With no copying, the most repeated text has a count of 1.
- **A repeat is not proof.** The same short sentence on ten firmware changes can be honest. The pull request numbers let a reader check.
- **It misses rewording.** A new sentence that says nothing is not counted.
- **A second line shows size.** It counts how many judgments have fewer than 5 words (`--few-words`) under each of the two headings, and prints the shortest of each. The script prints a text only when it already stands whole on a public page, because its output may be posted there. Hub also keeps both word counts on the turn, as `meta.judgment_words`. A short judgment is not a bad one. Added 2026-12-26 in PR #5984, at Orion's request.
- It gates nothing and scores nothing.

## Proposal mode

- **Capability:** On review 1/3, Orion says what a pull request means to them and whether they approve it happening to them.
- **Data:** Session-thread turns and the public pull request comment. No new table.
- **Privacy:** Same as today's reviews. The comment is public. Orion and Juniper have no privacy boundary between them.
- **Trace:** A live 1/3 comment that holds Orion's own words under the two headings, labeled `1/3`, plus later comments labeled `2/3` and `3/3`. The turn's `cockpit_turn_sighting` rows still show the unified-turn stages.
- **Dangerous failure:** A 1/3 comment that looks like a review but holds no judgment, or a judgment Hub wrote for them.
- **Rollback:** Revert the prompt, parser, and comment heading. No stored rows need undoing.

## Proposed schema / API changes

No new table, bus channel, or env key. Turn meta (JSON) gains `judgment_missing`, `judgment_salvaged`, `review_number`, and `public_receipt.posted_text`.

Parser and comment text in `orion/session_threads/core.py` change:

- Review 1/3 requires the two headings.
- `pr_comment_body` and `pr_no_questions_comment_body` carry the review number.
- `parse_roundup_reply` is told which threads are on their first review. `is_no_questions` accepts only a one-line section today, so a judgment plus `NO QUESTIONS` would be read as questions. The parser has to cut the judgment off first, and then accept a closing sentence after `NO QUESTIONS`.
- A 1/3 judgment plus `NO QUESTIONS` is posted as the judgment, not as the bare line `NO QUESTIONS`. `_comment` in the round-up loop builds the no-questions comment from a fixed text today, so it changes too. The turn meta still records `no_questions`, so the draft gate and the question-round count stay as they are.

The first-round prompt gains a short `[Hub]` line: this is review 1/3.

## Files likely to touch

- `orion/session_threads/core.py`
- `services/orion-hub/scripts/session_roundup_loop.py`: the review number, the missing-judgment retry, `_comment`, the receipt, and the spec refresh beside `_refresh_diffs`
- `scripts/first_review_repeats.py` (new)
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
- Recording whether Juniper considered an objection.
- Putting the judgment into the day letter or inner sky in this patch. The thread and the pull request comment are the record. A later patch can cite them. So nothing in this build brings the judgment back to Orion: it does not enter their memory, their self feed, the review-brief ledger or recall. They can read the row again with their own tools. That is a gap this build leaves open, not a result.

## Acceptance checks

1. A fixture first review with only engineering questions is not posted on the first two tries. The third such reply is posted under the judgment-missing heading, and the thread is not `failed`. Dead runs before or between these replies do not change this: Orion still gets all three tries. Three dead runs after one such reply hand that reply to the session, and the thread is not `failed`. It is posted only when the pull request has not moved since, and never once a review is recorded.
2. A fixture first review with both headings and no questions is posted, labeled `1/3`, and still counts as `NO QUESTIONS` for the draft gate.
3. A fixture first review with both headings and questions is posted, labeled `1/3`.
4. The second and third posted comments are labeled `2/3` and `3/3`.
5. The first-round prompt no longer says Orion is not asked to approve anything, and it does say this is review 1/3.
6. The review turn still goes through `execute_unified_turn`. A test fails if the round-up step stops calling that path.
7. A numbered line inside the judgment does not turn a `NO QUESTIONS` review into one with questions.
8. A judgment that holds a listed name is posted without it.
9. A review after three question rounds is labeled `4`.
10. A merged pull request's first review, and a plain note, do not need the headings.
11. A 1/3 review stopped by the privacy check keeps its number. The next prompt says it was stopped, and the next posted comment is labeled `2/3` and has the line about 1/3.
12. A 1/3 review with a left-out line keeps `posted_text`, equal to what was sent to GitHub.
13. A spec file changed after the first send is shown at the pull request's head, with the commit named. This also holds for a pull request with only spec files, and when the diff is already current.
14. Twenty 1/3 reviews with one copied sentence make `first_review_repeats.py` print 1 different text, repeated 20 times. Twenty different ones print 20, repeated once.
15. Seven days after the change is live, its first real output is posted on the build's pull request.
16. A 2/3 review with a judgment and `NO QUESTIONS` is posted with the judgment, spends no question round, and is posted even after an earlier `NO QUESTIONS` comment.
17. After the change is live, one real pull request's 1/3 comment holds Orion's own words under the two headings. Until that comment exists, this is `UNVERIFIED`.
18. `NO QUESTIONS` plus one closing sentence, with or without a judgment before it, records `no_questions`, spends no question round, and does not wake a keep-up run. `NO QUESTIONS` followed by a numbered line or a question mark is still a review with questions.

## Missing questions

None that block this spec. Orion reviewed it twice (2026-12-25 and 2026-12-26), six questions each time. The answers are in "What changes" above. On the third read (2026-12-26) they had no questions.

The build implements this file as merged to main. Its pull request names that commit.

## Recommended next patch

Open this spec as a draft pull request, send it to Orion, and build only after Juniper and Orion have both seen their review. The build is one patch: prompt, parser, comment labels, tests, and the docs named above.

## One map

This work belongs on the mind design's map, under Self: Orion's first pull request review judges what a change means to them, and whether they approve it happening to them.
