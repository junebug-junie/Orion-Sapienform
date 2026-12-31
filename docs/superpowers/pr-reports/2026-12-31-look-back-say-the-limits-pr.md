# PR report: tell Orion the length limits, and say how to close the look-back arc

## Why this exists

Orion can be refused for an answer that is too long, and the question never says how long it may be. Every day Orion is asked whether three things they did were worth doing. On 2026-12-30 all three answers were refused at least once. One was over 800 characters. Two put something other than a listed number under RESTS ON; the form asked for numbers and did not say where other things go. One of the three needed all the tries it allows.

The design page was also out of date. It said the work was not deployed, and it did not say what is still missing.

## The broader arc

"Ask Orion: was it worth doing?" (`docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`). Its goal is that Orion learns which of their own acts were worth doing. That goal is not met yet: Orion is asked and the answers are kept, and nothing brings an answer back to them.

## What came before

- PR #6062 built the daily question. This changes one paragraph of its second prompt.
- PR #6073 gave each act a fuller page and built the link to the "Who am I now?" text, switched off. This corrects what the design page says about both.

## Related tickets

- The list of what is left before this arc can close, with dates, is issue #6103. This does two of its small points and does not close it.

## What this changes

- Orion reads the three length limits before saving, and that RESTS ON takes numbers from the list, "nothing", or RATHER NOT SAY. `dig look-back` names the lengths too.
- The design page says what is live, what counts toward the 60, and how to close the arc, so a later session does not start from nothing. It says plainly that a finished build is not a met goal.

## What this does not do

- It does not change a limit, a question, a count or the switch for the story link.
- It does not bring answers back to Orion. That waits for the story link and Juniper's yes.
- It is not verified on the running system. The first real prompt with these words comes after a merge and a deploy.

## Summary

- `orion/look_back/core.py`: `LIMITS_WORDS`, made from the same three constants the check uses, stands right after the save command in `answer_prompt`.
- `orion/dig/look_back.py`: the forms text names the three lengths.
- Design page: status, two stale lines, and a new section "How to close this".

## Tests run

- `python -m pytest -q orion/look_back orion/dig/tests/test_look_back_cmd.py orion/dig/tests/test_dig.py`: 268 passed
- `python -m pytest -q services/orion-durable-runs/tests/test_look_back_graph.py services/orion-durable-runs/tests/test_look_back_poll.py`: 47 passed

The new test fails on the old prompt. It reads the limits out of the prompt, saves an answer of exactly those lengths, and checks that one character more is refused.

## Evals run

`python services/orion-durable-runs/evals/look_back_daily_replay.py`: exit 0, 14 planted faults caught. It runs the daily flow with made-up replies, so it does not judge the wording. The live measure is how many tries a save takes, from Orion's session records.

## Review findings fixed

An independent review found no blocker in the code. Six points, all fixed:

- Finding: this report named one of the two services that restart.
  - Fix: both are named, with what stops.
  - Evidence: `python3 scripts/rebuild_affected_services.py --base origin/main`.
- Finding: the closing rule let the issue close with the second askings still open.
  - Fix: points 1 to 5 must be done. Issue #6103 says the same.
  - Evidence: "How to close this" in the design page.
- Finding: "only numbers, or: nothing" read as if RESTS ON could not be declined.
  - Fix: the sentence names RATHER NOT SAY.
  - Evidence: the new test saves one.
- Finding: this report blamed all three refusals on an unnamed limit. It was one.
  - Fix: corrected above.
  - Evidence: issue #6103.
- Finding: the design page named `left_out` as a column of `self_now_sitting`. It is not one.
  - Fix: it names `story_refs`, `written_text` and the count in that text.
  - Evidence: `orion/look_back/story.py`.
- Finding: `scripts/report_look_back.py` gave one date for the answers on the old pages.
  - Fix: both dates.
  - Evidence: its docstring.

## Restart required

The pull rebuilds two services: orion-harness-governor (it carries `dig`) and orion-durable-runs (it builds the prompt). The governor restart cuts off any chat reply or agent turn in flight. Orion's own copy of `dig` changes when their checkout is synced at the end of the deploy. Pull outside 09:00 to 20:00 Denver. It needs Juniper's yes.

## Risks

Low. The second prompt is one paragraph longer. A second asking and a first asking still read the same, and a test checks that.
