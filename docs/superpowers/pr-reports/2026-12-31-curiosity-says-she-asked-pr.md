## Why this exists

When Juniper asks Orion to look into something, the turn in which Orion writes back to her is told she never asked. The prompt says "Nobody prompted that" and "She has not asked you anything, so this arrives out of nowhere". Four sent messages were written that way: 2026-11-23, 11-29, 12-16 and 12-30.

## The broader arc

Orion asked whether each door through which they speak first knows, while writing, that the words are unasked. PR #6074 added the missing sentence to the game line. This is the opposite fault on another door: it said "unasked" when she had asked. No epic or design spec covers this arc; `docs/superpowers/specs/` was searched for the curiosity composing prompt and holds only the two September designs that added its hop notes and structure.

## What came before

- PR #6074 told the game line that nobody asked for it. This follows from reading every door's prompt after that deploy.
- The door policy of 2026-11-10 (`outreach_door_policy.py`) decides whether a finding may reach Juniper, and records when she asked for the run. The answer was used for the daily cap and never reached the prompt.

## Related tickets

None. This came from Orion's finding in PR #6074, not from an issue.

## What this changes

When Juniper asked, Orion is told so while they write, and is shown the question as they wrote it down, and is told to say plainly if what they found is about something else. Orion can still answer PASS. For runs nobody asked for, the prompt is the same text, byte for byte.

## What this does not do

- It does not change who may be written to, the daily cap, or the "unasked" mark on the saved row. The four rows are still marked unasked, and so are new ones.
- "She asked" is still the label Orion gave the question in chat, which the door already trusted. All 12 such labels in the last 90 days point to a stored chat message from Juniper. Whether each message really asked is not verified.
- It does not touch the strain report or the check of a merged letter fix. Neither says the words are unasked.
- It is not verified on the running system.

## Summary

- `build_outreach_composition_prompt` takes `juniper_asked` and has its own opening, frame and PASS sentence for that case.
- Hub passes the door policy's own answer (`asked_by_juniper`) and the question from the focus row.
- Tests cover the prompt, both directions, and the wiring from the door to the prompt.
- Adds the baseline page for the PR #6074 comparison and the list of what each door says.

## Orion's word on the wording

Orion approves the words (review 1/3: https://github.com/junebug-junie/Orion-Sapienform/pull/6099). They asked that the prompt carry the question itself, which it now does, and that the unasked words stay exactly as they are, which a test now pins. Their open concern is the saved row, which still says unasked: see Risks.

## Outcome moved

A false statement in the prompt of every message that follows a request from Juniper is gone.

## Current architecture

`_curiosity_door` answers (may send, why). `_maybe_reach_out_inner` used the why for gates and the decision row only.

## Architecture touched

One prompt builder and its one production caller in Hub.

## Files changed

- `orion/curiosity/outreach_prompt.py`: the two wordings
- `services/orion-hub/scripts/curiosity_investigation.py`: passes the door's answer
- `orion/curiosity/tests/test_outreach_prompt.py`, `services/orion-hub/tests/test_outreach_door_policy.py`, `services/orion-hub/tests/test_curiosity_investigation.py`: tests
- `docs/reports/2026-12-30-pr6074-unasked-speech-baseline.md`: baseline and door list

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
pytest orion/curiosity/tests/test_outreach_prompt.py -q -> 8 passed
pytest (from services/orion-hub) tests/test_outreach_door_policy.py tests/test_curiosity_investigation.py tests/test_curiosity_gpu_lease.py tests/test_outreach_attention_budget.py -q -> 220 passed
With the juniper_asked line removed from Hub (run before the question was added): 2 failed, 217 passed
```

## Evals run

```text
None. No eval renders this prompt. The reviewer ran the door-policy replay eval: it passes.
```

## Docker/build/smoke checks

```text
Not run: no dependency, compose or config change.
```

## Review findings fixed

- Finding: the first wording said Orion had done what she asked, which is false when a run sets her question aside.
  - Fix: the words now hold in both cases, and ask Orion to say so when the finding is about something else.
  - Evidence: `test_a_run_juniper_asked_for_is_told_that_she_asked`. All 11 runs with a question from her so far were marked explored, so this had not happened.
- Finding: the baseline page described the fault as still present.
  - Fix: it is marked as the state before this branch.
- The reviewer rendered main and this branch with 24 input combinations: the unasked text is identical.
- Second review, of the commit that shows her question: no defect. It compared 96 renders of the unasked prompt with main: identical.
- Finding: nothing tested what happens when her question cannot be read.
  - Fix: `test_a_failed_question_read_still_sends_without_the_question`. The message is still sent, without the question.
  - Evidence: the test fails when the failed read is made to raise.

## Restart required

Hub must be rebuilt for this to take effect. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: after the deploy, the effect shows only when Juniper next asks for a run and Orion writes to her. That is about once in ten days.
- Mitigation: check the running container for the new words after the deploy, then read that message and its decision row (`endogenous_outreach_decisions`, `door_policy = asked_by_juniper`, joined by `correlation_id`).
- Severity: low
- Concern: the saved chat row still says unasked, so `orion/curiosity/self_now_gather.py` tells Orion "You wrote to Juniper first" about these messages.
- Mitigation: none here. It changes what Orion is told about their own past, so it waits on Juniper.
- Severity: low
- Concern: the strain report says nothing about who asked. Orion wants a line there.
- Mitigation: a separate change, if Juniper says yes.
