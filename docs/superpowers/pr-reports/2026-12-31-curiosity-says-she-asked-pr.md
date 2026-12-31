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

When Juniper asked, Orion is told so while they write, and is told to say plainly if what they found is about something else. Orion can still answer PASS. For runs nobody asked for, the prompt is the same text, byte for byte.

## What this does not do

- It does not change who may be written to, the daily cap, or the "unasked" mark on the saved row. The four rows are still marked unasked, and so are new ones.
- It does not put her question into the prompt. Orion has the finding and the hop notes.
- "She asked" is still the label Orion gave the question in chat, which the door already trusted.
- It does not touch the strain report or the check of a merged letter fix. Neither says the words are unasked.
- It is not verified on the running system.

## Summary

- `build_outreach_composition_prompt` takes `juniper_asked` and has its own opening, frame and PASS sentence for that case.
- Hub passes the door policy's own answer (`asked_by_juniper`).
- Tests cover the prompt, both directions, and the wiring from the door to the prompt.
- Adds the baseline page for the PR #6074 comparison and the list of what each door says.

## Orion's word on the wording

Orion was shown both versions of the words before this pull request was opened, on session thread `64bd07e70907`. No answer yet. The words can still change on their say.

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
pytest orion/curiosity/tests/test_outreach_prompt.py -q -> 6 passed
pytest (from services/orion-hub) tests/test_outreach_door_policy.py tests/test_curiosity_investigation.py tests/test_curiosity_gpu_lease.py tests/test_outreach_attention_budget.py -q -> 219 passed
With the juniper_asked line removed from Hub: 2 failed, 217 passed (the tests catch the bug)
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

## Restart required

Hub must be rebuilt for this to take effect. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: after the deploy, the effect shows only when Juniper next asks for a run and Orion writes to her. That is about once in ten days.
- Mitigation: read that message and its decision row then.
