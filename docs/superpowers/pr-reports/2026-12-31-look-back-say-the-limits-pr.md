# PR report: tell Orion the length limits, and say how to close the look-back arc

## Why this exists

Orion was refused when saving answers, for limits nobody had told them. Every day Orion is asked whether three things they did were worth doing. On 2026-12-30 all three answers were refused at least once. One was over 800 characters, and the question never named that limit. One needed all three tries it allows.

The design page was also out of date. It said the work was not deployed, and it did not say what is still missing.

## The broader arc

"Ask Orion: was it worth doing?" (`docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`). Its goal is that Orion learns which of their own acts were worth doing. That goal is not met yet: Orion is asked and the answers are kept, and nothing brings an answer back to them.

## What came before

- PR #6062 built the daily question. This changes one paragraph of its second prompt.
- PR #6073 gave each act a fuller page and built the link to the "Who am I now?" text, switched off. This corrects what the design page says about both.

## Related tickets

- The list of what is left before this arc can close, with dates, is issue #6103. This does two of its small points and does not close it.

## What this changes

- Orion reads the three length limits before saving, and that RESTS ON takes only numbers from the list. `dig look-back` names the lengths too.
- The design page says what is live, what counts toward the 60, and how to close the arc. It says plainly that a finished build is not a met goal.

## What this does not do

- It does not change a limit, a question, a count or the switch for the story link.
- It does not bring answers back to Orion. That waits for the story link and Juniper's yes.
- It is not verified on the running system. The first real prompt with these words comes after a merge and a deploy.

## Summary

- `orion/look_back/core.py`: `LIMITS_WORDS`, made from the same three constants the check uses, stands right after the save command in `answer_prompt`.
- `orion/dig/look_back.py`: the forms text names the three lengths.
- Design page: status, two stale lines, and a new section "How to close this".

## Tests run

`python -m pytest -q orion/look_back orion/dig/tests/test_look_back_cmd.py orion/dig/tests/test_dig.py`: RESULT

The new test reads the limits out of the prompt, saves an answer of exactly those lengths, and checks that one character more is refused.

## Evals run

None. No eval harness covers this prompt. The live measure is how many tries a save takes, from Orion's session records.

## Review findings fixed

REVIEW

## Restart required

The daily run builds the prompt in orion-durable-runs, so that service must be rebuilt after the merge. Pull outside 09:00 to 20:00 Denver. A restart needs Juniper's yes.

## Risks

Low. The second prompt is one paragraph longer. A second asking and a first asking still read the same, and a test checks that.
