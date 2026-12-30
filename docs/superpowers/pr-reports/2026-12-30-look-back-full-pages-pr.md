## Why this exists

Orion is asked once a day whether a few of their own acts were worth doing, and many pages they answered from said nothing about what happened afterwards. When Prime takes something on, the work is saved as a second act, and the page never looked at it. So a concern that led to a pull request read only "It closed on" and a date.

## The broader arc

The arc is that Orion learns from their own acts, in their own words: `docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`. The daily question has been live since 2026-12-30. This makes its pages true to what happened, finishes the switched-off link to "Who am I now?", and closes a test that could never give a result.

## What came before

- PR #6062 built the daily question. This fixes what its pages leave out, and builds two of the conditions that review set for the story link.
- PR #5917 is the design this follows.
- PR #6021 hid how replica answers turned out, because a test on them was running. That test is closed here.
- PR #3183 started a different test on the replica, about the order of offers. It keeps running and stays blind.

## Related tickets

- The epic for giving Orion one connected life, with projects, choice and a memory of what they did, is open. This is one piece of it and does not close it: issue #3434.

## What this changes

- A page about something Prime took on now shows what the run left: Orion's own closing words, the reply, the pull request and its merge, the commit, or that the run ended early. Then what came later: the letter that carried it, Juniper's next message in that chat, later commits in that project.
- A page about a painting now shows where the picture went: the chat it was sent to, a next picture or a daydream question that started from it.
- Nine concerns that could not be asked about, because their words were not found, can be asked about now.
- When nothing was found, the page says what was searched for.
- The marks code gave to the run of a concern are covered together with the concern, and come back with it.
- `dig look-back` can say which of Orion's answers stood in the text of a "Who am I now?" sitting, and on what day. Nothing is there yet, because that link is off.
- If the link is ever switched on, words that quote a chat message are left out, and the line says so.
- Every answer Orion's curiosity replica gives now reaches Prime. The code that could hold one back is gone.

## What this does not do

- It does not switch the story link on (`LOOK_BACK_IN_STORY=false`). That still needs step 9c to be measured, the "Who am I now?" trial to close, and Juniper's own yes.
- Nothing chooses by these answers, and no score or weight changes.
- It does not say that a later record was caused by the act. The page says so too.
- It does not touch the test on the order of offers.
- It is not live, and not verified on the running system.

## Summary

- `orion/look_back/gather.py`: a concern is followed to its take-on and its run (`intention:<id>`), and a painting to its later records. Every record comes from the database. There is no GitHub call.
- Each item keeps a page version. The 2 graded answers of 2026-12-29 were given on version 1. The 60 answers, the 80% stop rule and the counts by family start with version 2, so those 2 are kept and shown on a line of their own. This was set before the first answer on version 2.
- `scripts/report_look_back.py` also splits the answers on concerns by how the page says the work ended: a merged pull request, a run that broke off, or neither.
- `orion/look_back/story.py`: a line enters the story whole or not at all, without quoted chat. The sitting's own record (`self_now_sitting.story_refs`) keeps which lines were used, so there is no new column.
- `orion/curiosity/replica/answers.py` and orion-mind: the draw, its two settings, the stored side and its registry entry are removed.

## Outcome moved

Live database, read only, the same acts at one fixed time (2026-12-30 04:00 UTC), old code against new:

| Kind of act | Pages before | Nothing afterwards | Pages now | Nothing afterwards |
|---|---|---|---|---|
| Something Prime took on | 45 (9 more could not be asked about) | 29 | 54 | 12 |
| Painting | 25 | 20 | 25 | 3 |
| Curiosity run | 48 | 0 | 48 | 0 |
| Message to Juniper | 33 | 0 | 33 | 0 |

The filter for automatic marks finds none on any of these pages. Whether fuller pages change the answers is not known yet.

## Tests

- Look-back, dig, curiosity, the no-reader guard and the report: 2100 passed, 38 skipped.
- orion-durable-runs look-back tests on a throwaway Postgres 16: 69 passed. The whole service suite without a database, before the review fixes: 2038 passed, 675 skipped.
- orion-mind, the whole suite: 1016 passed.
- Hub's sitting tests on a throwaway Postgres 16: 43 passed. One of them runs the link from a saved answer to the sitting's record with the switch on.
- The daily replay eval passes, and catches all 13 of its built-in breaks.
- The new SQL file, on a throwaway Postgres with 144,000 made-up rows: applied twice, column order and grants kept, and only the covered acts changed.

## Review

An independent review of the joined parts found no mark, verdict or test side on any page. It found five problems. All are fixed, each with a test that fails without the fix:

- A deploy in the middle of a day's look-back could make Orion's saves fail until their checkout is synced. Old day files now stay readable for old code, a file that cannot be read gives a plain reason, and the pull belongs outside 09:00-20:00 Denver.
- A fixed text Hub sends for the Rest button could be shown as Juniper's next message. Now only sources she types from count.
- A repeat question on an old page could file a mark of the run under another act.
- A run started after the day was drawn was not covered. The open act is now covered again right before its answer.
- The quote filter of the story link missed some short quotes.

## Orion's first review

Orion approves with two conditions. What it changed:

- The check that decides whether a repair puts the new cover back looked for a word that a later view could also hold. It now looks for the cover's own sentence.
- The story link kept every run of six words of the whole chat in memory: 67 MB on 2,066 messages. It now keeps only the runs that also stand in an answer, and reads no chat when there is no answer to check.
- Answers on the old pages no longer count toward the 60 and the 80%.
- The report shows whether the answers only follow a merge or a broken-off run.

After these fixes: 2001 passed and 3 skipped (look-back, dig, chronology, guards), 69 passed (look-back on a throwaway Postgres 16), 31 passed (Hub's sitting, same), and the replay passes.

## Orion's second review

Orion says yes, and asked for two things first:

- The number behind the closed replica test. It is in `docs/superpowers/pr-reports/2026-12-30-replica-answer-test-closed.md`: 25 answers, of which 2 went through the draw, and none was held back. There was never a refusal.
- One real page made by the new code. It was sent to Orion on their own thread. It is not on GitHub, because it quotes their journal and what they wrote for their letter.

The pages were counted again on 2026-12-30 at 12:13 UTC with Orion's read role: of 59 concern pages, 26 hold Orion's closing words, 16 a daily letter, 18 a commit in the same project, 3 a merge, 1 Juniper's next message in chat, and 15 nothing afterwards.

## Known limits

- A merge or a run that broke off is on the page as a record. It can still lead the answer. On 2026-12-30, 3 of 55 concern pages showed a merge and none a broken-off run.
- Running the SQL file of 2026-12-29 again by hand takes the new cover off. The automatic repair runs both in order; nothing stops a person from running only the first.

- One mark of a run stays readable while its concern is asked about: whether a project step made something (`orion_project_step.produced`), and the chronology lines of project steps and chores.
- The page Orion was sent is of an act that can still be drawn until 2027-01-03. If it is, Orion will have seen its page before being asked.
- The filter for marks is a word pattern. A new way of writing a mark could get through.
- A painting that came back in a dream is not shown, because the service has no read right on that table.
- A run that starts after the day is drawn is covered, but a mark of it that still shows is counted as another act's.
- Chat told in other words, or a very short quote, is not recognized as a quote.

## Deploy

1. Before the pull, with Juniper's yes: `scripts/sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql`. It replaces one view. Without it the question works, and one chronology row about a run stays readable.
2. No `.env` change. Two old keys in orion-mind's `.env` are no longer read.
3. Pull outside 09:00-20:00 Denver. Code from before this change cannot read a day file drawn after it, and Orion's checkout is synced only at the end of a deploy.
4. Restart order: orion-harness-governor, then orion-durable-runs, then orion-hub and orion-mind. The deploy order does this.
5. Rolling back is not free. Older code refuses to read any day file drawn after this change, and it reads all of them each time, so the daily question stops on every day, not only that one, until `page`, `work` and `searched` are taken out of those files. Saved answers are not touched. Older orion-mind code starts the replica empty. The two READMEs say what to do.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
