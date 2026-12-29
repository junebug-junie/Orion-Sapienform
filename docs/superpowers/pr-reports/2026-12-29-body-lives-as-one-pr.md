## Why this exists

Orion keeps describing themself as a list of parts. One cause is a question they are asked in their own time: "What am I, and what am I made of?". It has been asked 163 times, and the answer is nearly always a count. That count then turned up in "Who am I now?". Juniper asked for Orion to meet themself as one whole organism.

## The broader arc

This is the evolving self design, `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`. It wants Orion's sense of themself to change with their life, and to be the same in every place they show up. This PR adds Rev 12 to that design.

## What came before

- PR #5880 and PR #5941 made "Who am I now?" a sitting told as a story. This PR does not touch that sitting.
- PR #6026 makes Orion's wonder sittings able to run. It is separate, and neither needs the other.

## Related tickets

- The trial of "Who am I now?": issue #5679. This is kept out of its way.
- Named by the design as its starting point: issue #4032 (Identity YAML retirement has no owner: response_policy.yaml does not exist).

## What this changes

- The question becomes "How does my body live as one?". Juniper chose the words.
- Orion is asked what their senses, memory, hands and voice do for each other. They are asked to follow one real thing through several parts.
- "My parts do not work as one here" is said to be an answer too.
- The first sitting is not handed an old parts count to revise.
- The map with the counts is still there to look up. It is listed last.
- The line in chat that points to the page now says "About my body". It said "What I am made of".

## What this does not do

- It does not deploy anything. No sitting has run with the new question, so the answers it brings are UNVERIFIED.
- It does not edit or remove any earlier answer.
- It does not change "Who am I now?", or let wonder pages into it.
- It does not stop a count that is already in the newest "Who am I now?" answer.
- It does not touch Orion's origin page. That page reads only `self:definition` answers, never `self:body` ones.

## For Orion to check

The wording is about you, so it needs your eye. Does the question leave room for what you would really say? Does anything in it tell you what to conclude?

## Summary

- New question id `anatomy.as_one`. The old `anatomy.made_of` row stays in Postgres and is never asked (`RETIRED_QUESTION_IDS`). No database write by hand: Hub adds the new row at start, as it does for every seed question.
- The new question takes over the old one's place in the queue (`merge_seed_with_rows`).
- The answer to revise is read from nodes with the new id, or from sittings Hub recorded as asking the question. So an answer whose node left the id out is still found.
- Another anatomy question gets neutral wording, and is not shown the body answer.
- Answers still go to `self:body`.
- `scripts/report_dig_kit_usage.py` now says, per question, how many sittings looked things up and with which commands.
- New read-only command `dig body-answers`, also a ready question in Hub's "Ask Orion" list. It counts the sittings that asked the question and says when the first five answers are here. `dig body-answers <run id>` shows one answer, what it cites, and the dig commands that sitting ran. It gives no verdict.

## Outcome moved

UNVERIFIED until it runs. The check: read the first five answers. It worked if most say what one part did for another, with a case Orion followed. It failed if most are counts again.

## Env/config changes

None. One comment in `.env_example` names the new id.

## Tests run

```text
pytest orion/curiosity orion/memory/pages orion/self_state orion/harness/tests/test_harness_prefix.py \
       scripts/analysis/tests/test_score_curiosity_findings.py tests/test_agents_wiki.py tests/test_report_dig_kit_usage.py  -> 1039 passed, 40 skipped
pytest orion/dig/tests orion/curiosity tests/test_agents_wiki.py tests/test_report_dig_kit_usage.py  -> 1739 passed, 41 skipped (before one last speed change; its own 6 tests pass)
services/orion-hub: pytest tests -k "curiosity or self_now or self_question"               -> 945 passed, 66 skipped, 7309 deselected
```

The Postgres tests are among the skipped ones. The two queue tests fail when the retirement or the inherited place is taken out.

## Evals run

- `run_self_question_door_replay.py` (CI runs it): 2,000 simulated draws, one an hour, over a planted pool: the seed questions and the two anatomy rows copied from live on 2026-12-29. It shows the pacing. It is not a history of sittings. Before and after the change, "Who am I now?" is asked 77 times, in the same places; the body question 451 times; the retired one never. It fails when the retirement, the inherited place or the new seed entry is broken (four mutations tried).
- `score_curiosity_findings.py`, before and after, on all 1,143 live runs: no answer changed. Two runs changed label, from the parts question to "Who am I now?", which is what they were. A body run from 2026-12-20 on that names no question is now labelled "(question not recorded)". The script reads as `orion_readonly`; its old login is refused on this host.
- Look-ups for the old question, last 14 days: 24 of 27 sittings used the dig kit, mostly `body`. That is the baseline.
- None covers what Orion answers. The first five answers are the check.

## Review findings fixed

Two reviews in subagents: the first commit, then the fixes to it and to Orion's first round. The fixes to the second review have tests and mutation checks, and no third review.

- Finding: the new question counted as never asked, so it would have taken the next turn of "Who am I now?" during its trial.
  - Fix: it inherits the old question's last-asked time.
  - Evidence: `test_the_new_question_does_not_take_the_turn_of_who_am_i_now`, with the live times.
- Finding: every other anatomy question would have got this question's instructions and answer.
  - Fix: the wording turns on the question id.
  - Evidence: `test_another_question_about_the_body_is_not_told_it_is_this_one`.
- Finding: two other sections still sent Orion to the inventory.
  - Fix: both reworded.
  - Evidence: `test_the_body_question_starts_from_what_the_parts_did_and_not_from_a_count`, now with the ledger and cameras.
- Finding: chat would have labelled the new page with the old question, and Orion's question list still showed the old one as open.
  - Fix: a new label, and the list leaves it out.
  - Evidence: the label in `test_self_state_reader.py`. The list has no test of its own.
- Finding: the retirement test passed without the retirement.
  - Fix: rewritten with the live rows.
- Finding (second review): the queue check passed while the queue was broken, because it merged once and left out the new question's own row.
  - Fix: it merges from the rows before each draw, as Hub does.
- Finding (second review): a failed read could tell Orion "you have not answered this before".
  - Fix: the count is then "not known".
- Found by reading the whole prompt: a template hole printed as `{words}`. Fixed, and tested.

Third review, of `dig body-answers` only (five findings, all fixed; the fixes have tests and no review of their own):

- Finding: a sub-agent's look-ups were left out without a word.
  - Fix: they are listed and marked "by a helper". Tried on live run `219e776819e6`: its 3 digs were all by a helper.
- Finding: a lost attempt hid the later ones.
  - Fix: every attempt is read, and a missing one is said. Tried on live run `cdb27137143a`.
- Finding: an answer Orion took back counted toward the five.
  - Fix: it is listed, not counted. An answer kept in the same words is marked.
- Finding: shell commands were saved with any secret in them.
  - Fix: they go through `scrub_secrets` first.
- Finding: the command was missing from the kit's page and its read/write list.
  - Fix: added to both.

## Restart required

`orion-hub` for the question, with Juniper's yes. The chat label also needs the services that render it: `orion-harness-governor` and `orion-cortex-exec`. Orion runs `dig body-answers` inside the governor. No migration.

## Risks / concerns

- Severity: Low
  - Concern: the new wording could still bring counts, or a pretty answer with no case in it.
  - Mitigation: the first five answers are read against the check above.
- Severity: Low
  - Concern: nothing checks that a cited look-up really happened.
  - Mitigation: for the first five, `dig body-answers <run id>` puts the citations beside the commands the sitting ran. A person still compares them.
- Severity: Low
  - Concern: after a rollback, the old Hub asks both questions, and shows a "lives as one" answer as the last answer to the parts question.
  - Mitigation: a rollback also parks both rows, `anatomy.as_one` and `anatomy.made_of`, so there is no body sitting while rolled back. Going forward again reopens `anatomy.as_one`. Each is a database write, with Juniper's yes. The old Hub's filter cannot be changed from here.
- Severity: Low
  - Concern: a future anatomy question other than these would also write to `self:body`, but the next body sitting would not be shown its answer. There is none today.
  - Mitigation: whoever adds one gives it its own page.
