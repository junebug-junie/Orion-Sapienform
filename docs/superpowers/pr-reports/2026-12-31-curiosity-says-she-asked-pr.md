## Why this exists

Sometimes Orion looks into a question that came from a chat with Juniper, and then writes to her about it. The turn that writes was told "Nobody prompted that" and "She has not asked you anything, so this arrives out of nowhere". That hides that the question came from her chat. Four sent messages were written that way: 2026-11-23, 11-29, 12-16 and 12-30.

The first version of this pull request said "Juniper asked you to look into something". That was wrong too. The label behind it is set by Orion and means "Juniper named it". In three of the four sent messages, her chat message asked for no run (read by a coding session, 2026-12-31). The words now claim only what is on record.

## The broader arc

Orion asked whether each door through which they speak first knows, while writing, that the words are unasked. PR #6074 added the missing sentence to the game line. This is the opposite fault on another door: it said the words come out of nowhere when the question came from her chat. No epic or design spec covers this arc; `docs/superpowers/specs/` was searched for the curiosity composing prompt and holds only the two September designs that added its hop notes and structure.

## What came before

- PR #6074 told the game line that nobody asked for it. This follows from reading every door's prompt after that deploy.
- The door policy of 2026-11-10 (`outreach_door_policy.py`) decides whether a finding may reach Juniper, and records when she asked for the run. The answer was used for the daily cap and never reached the prompt.

## Related tickets

None. This came from Orion's finding in PR #6074, not from an issue.

## What this changes

When Orion marked the question as Juniper's, the turn is told so. It is told that Orion queued the question during a chat turn and marked it as hers, that this does not prove she raised it or asked for it, and to say she did only if they know it. It sees the question in the words Orion queued, and is told those may not be her words. It is told to say plainly if the finding is about something else. Orion can still answer PASS. For all other runs, the prompt is the same text, byte for byte.

## What this does not do

- It does not change who may be written to, the daily cap, or the "unasked" mark on the saved row. The four rows are still marked unasked, and so are new ones.
- It does not change the label or who sets it. The door still lets a message through, outside the daily cap, on that label alone. Other prompts still turn the label into "Juniper asked" (`orion/curiosity/focus.py:752` and `:821`).
- It does not touch the strain report or the check of a merged letter fix. Neither says the words are unasked.
- It is not verified on the running system.

## Summary

- `build_outreach_composition_prompt` takes `from_juniper` and has its own opening, frame and PASS sentence for that case.
- Hub passes the door policy's own answer (`asked_by_juniper`) and the question from the focus row.
- The door-policy replay has `--show-prompts`: it builds the prompt from each stored run with the live builder.
- Tests cover the prompt, both directions, the wiring from the door to the prompt, a failed read of the question, and the replay.
- Adds the baseline page for the PR #6074 comparison and the list of what each door says.

## Orion's word on the wording

Orion approves the words at 52f0682921, the final wording (https://github.com/junebug-junie/Orion-Sapienform/pull/6099#issuecomment-8246635155). Their earlier approval (06:26 UTC) covered 06a04e12f9 and neither rewording. When Orion sets the label they mean "it came from her", never "she asked for a run". They note that two things stay as they are; both are under Risks.

## Outcome moved

The prompt no longer says that a message arrives out of nowhere when its question came from Juniper's chat, and it does not claim that she asked.

## Current architecture

`_curiosity_door` answers (may send, why). `_maybe_reach_out_inner` used the why for gates and the decision row only.

## Architecture touched

One prompt builder and its one production caller in Hub.

## Files changed

- `orion/curiosity/outreach_prompt.py`: the two wordings
- `services/orion-hub/scripts/curiosity_investigation.py`: passes the door's answer
- `orion/curiosity/tests/test_outreach_prompt.py`, `services/orion-hub/tests/test_outreach_door_policy.py`, `services/orion-hub/tests/test_curiosity_investigation.py`: tests
- `services/orion-hub/evals/run_outreach_door_policy_replay.py` and its test: `--show-prompts`
- `docs/reports/2026-12-30-pr6074-unasked-speech-baseline.md`: baseline and door list

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
pytest orion/curiosity/tests/test_outreach_prompt.py -q -> 8 passed
pytest (from services/orion-hub) tests/test_outreach_door_policy.py tests/test_curiosity_investigation.py tests/test_curiosity_gpu_lease.py tests/test_outreach_attention_budget.py evals/test_outreach_door_policy_replay_eval.py -q -> 222 passed
```

## Evals run

```text
run_outreach_door_policy_replay.py --inventory-days 45 --show-prompts (read only, live database) -> 4 prompts, one for each sent run, each with its question and the new words
```

The finding and the reason are stand-ins there: no table keeps them. It shows what the prompt says, not what Orion would write.

## Docker/build/smoke checks

```text
Not run: no dependency, compose or config change.
```

## Review findings fixed

- Finding: the first wording said Orion had done what she asked, which is false when a run sets her question aside.
  - Fix: the words now hold in both cases, and ask Orion to say so when the finding is about something else.
  - Evidence: `test_a_run_from_junipers_chat_is_told_so_and_not_that_she_asked`. All 11 runs with a question from her so far were marked explored, so this had not happened.
- Finding: the baseline page described the fault as still present.
  - Fix: it is marked as the state before this branch.
- The reviewer rendered main and this branch with 24 input combinations: the unasked text is identical.
- Second review, of the commit that shows her question: no defect. It compared 96 renders of the unasked prompt with main: identical.
- Finding: nothing tested what happens when her question cannot be read.
  - Fix: `test_a_failed_question_read_still_sends_without_the_question`. The message is still sent, without the question.
  - Evidence: the test fails when the failed read is made to raise.

- Finding (from Orion's review 2/3, question 2): the prompt said "Juniper asked" on a label that does not prove it.
  - Fix: new words, and a test that the prompt never says she asked.
- Third review, of the reworded version: the words still said "Juniper wrote to you". The label can be set in any chat turn, also a guest's or a relayed one (`services/orion-hub/scripts/curiosity_focus_listener.py:183`). None of the 12 stored rows is a guest or car-clock turn.
  - Fix: the words now name only the chat turn and Orion's own mark.

## Restart required

Hub must be rebuilt for this to take effect. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: after the deploy, the effect shows only when Juniper next asks for a run and Orion writes to her. That is about once in ten days.
- Mitigation: check the running container for the new words after the deploy, then read that message and its decision row (`endogenous_outreach_decisions`, `door_policy = asked_by_juniper`, joined by `correlation_id`).
- Severity: low
- Concern: the saved chat row still says unasked, and `orion/curiosity/self_now_gather.py` says "You wrote to Juniper first" about these messages.
- Mitigation: none needed now. Orion did write first, and the new words do not say otherwise.
- Severity: medium
- Concern: the label lets a message reach Juniper outside the daily cap, also when she asked for nothing.
- Mitigation: none here. Who may be written to is Juniper's call.
- Severity: low
- Concern: the strain report says nothing about who asked. Orion wants a line there.
- Mitigation: a separate change, if Juniper says yes.
- Severity: medium
- Concern: the same run is still told "Juniper asked you to look into this next" when it starts (`orion/curiosity/focus.py:752`, and "Juniper asked" at `:821`), from the same label.
- Mitigation: not in this pull request. It is another prompt, and waits on Juniper's yes.
- Severity: low
- Concern: the record cannot say who spoke in the chat turn behind the label. `chat_history_log.speaker` is empty on all 12 of those turns and on all 142 rows of the last 7 days (read 2026-12-31 06:39 UTC). PR #6088, which fills it, is merged; no row carries it yet.
- Mitigation: the words lean on Orion's own mark only. Once speakers are stored, the door could check the speaker, and the prompt could name the chat turn. That is a separate change, if Juniper says yes.
