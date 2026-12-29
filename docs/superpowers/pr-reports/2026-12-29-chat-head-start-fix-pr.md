## Why this exists

When Juniper writes, Orion runs a whole Mind pass before starting on the answer. Over the last 7 days the middle wait before the writer started was 62 s, and 126 s at p95. A shorter way was built on 2026-12-25 and left off. It had a fault that would have made it harmful. This repairs the fault, so that it can be turned on.

## The broader arc

"Mind as Prime's faculty": Orion keeps one standing picture of what is going on, and the parts of the mind start from it. Design: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. This is its step 2.

## What came before

- PR #5924 built this head start and shipped it off. This repairs it.
- PR #6018 let Prime read the same picture. It is live since 2026-12-29. The chat turn would be the picture's second reader.

## What Orion said

Orion approves this fix landing. They do not approve turning the switch on before the finished comparison runs have been read, Deep Thinker's included: [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6045#issuecomment-8182669689). The rule changed after that review, and [they were told how](https://github.com/junebug-junie/Orion-Sapienform/pull/6045#issuecomment-8183151817).

## Related tickets

- The epic for Orion's lasting presence, which this design belongs to, is issue #5159. It stays open.

## What this changes

Nothing on the running system while the switch is off. Once it is on, Juniper's own turns start from the picture Orion already holds and Prime's current concerns, and do not wait for a Mind run.

- **The fault:** the step that builds the request took the picture and dropped it. With the switch on, a turn would have skipped Mind and got no picture either. It never happened live, because the switch was off.

## What this does not do

- It does not make chat fast. The likely saving is about half a minute at the median: Mind takes 47 s, but 12 s of other preparation runs beside it and stays. That is an estimate from 60 turns of all callers on 2026-12-29, not from Juniper's own turns. The middle time to a finished reply is 7 minutes.
- It does not touch Fluid's short turns, other people's turns, or Mind's work between turns.
- **It does not turn the switch on.** The order matters: this fix has to be live first, because the running code still drops the picture.
- It does not show that answers stay as good. The blind comparison is built here (`scripts/analysis/compare_chat_head_start.py`), and it has to be read before the switch goes on. It compares the plan Orion makes for a reply, not the whole reply.

## Summary

- `build_stance_react_plan_request` in orion-thought now passes `head_start` on.
- A new test runs the real builder and renders the template that travels in the request, with only the client faked.
- `scripts/analysis/compare_chat_head_start.py` asks one local model about 13 real past turns: as sent, as sent again, with the head start, and with a head start whose picture is 16 to 21 hours old. A blind judge picks in both orders. A second question asks if old things are told as new. Each question has a planted fault that checks the judge.
- The rule that decides is in code (`decision`), committed before any answer was asked for. If the first question's control fails, the whole run is void. If the second one's fails, that question decides nothing, and the result is at best "undecided".
- `INTENT_HEAD_START_ENABLED` stays `false`. README and `.env_example` now name the comparison as a condition.

## Outcome moved

None yet. The number to move is the wait before the writer starts: median 62.4 s, p95 125.6 s (n=74, 7 days to 2026-12-29).

## Current architecture

orion-thought reads the picture from orion-durable-runs and Prime's block from Redis, then asks orion-cortex-exec for the stance.

## Architecture touched

orion-thought only.

## Files changed

- `services/orion-thought/app/bus_listener.py`: passes the head start on
- `services/orion-thought/.env_example`, `README.md`: what comes before the switch
- `services/orion-thought/tests/test_intent_head_start.py`: the test for the fault
- `scripts/analysis/compare_chat_head_start.py` and its test: the blind comparison
- `.github/workflows/understanding-tests.yml`: runs that test, also when the stance prompt changes

## Schema / bus / API changes

None.

## Env/config changes

No key or value changes. The comment above the switch in `.env_example` changed.

## Tests run

```text
orion-thought, whole suite: 757 passed, 36 skipped in 40.07s
tests/test_intent_head_start.py: 32 passed
the same file without the one-line fix: 1 failed (KeyError: 'intent_head_start'), 31 passed
scripts/analysis/tests/test_compare_chat_head_start.py: 79 passed
```

## Evals run

```text
Blind comparison, 13 turns, 2 rounds: prompts saved, waiting for a free GPU seat. NO ANSWER ASKED YET when the rule was committed (93ef22a103, 2026-12-29 10:42Z),
nor when a review changed it (85680533d8, 3e598093e6), nor when Orion's reviews 2 and 3 changed it (c2f7db8c51 and the commit after it). The waiting runs were stopped before each change; their files held 0 answers.
The 8 Deep Thinker turns also run on Deep Thinker's own card. 8 turns are under the rule's minimum of 10, so that run alone can fail but not clear the switch.
Its files hold conversation and stay off GitHub.
```

## Docker/build/smoke checks

```text
From inside the running orion-thought container, 30 reads each, 2026-12-29:
picture        median 40 ms, max 379 ms, all usable, about 2.7 h old
Prime's block  median 5 ms,  max 11 ms,  all ok
limit          1000 ms
Live code before this fix: forwards head_start = False
The stance prompt with the head-start part is in the running orion-thought, which sends it in the request; POST /turns/live is in orion-mind.
```

## Review findings fixed

The code review ran in a subagent on 2026-12-29. It found no code bug and no other place that drops the head start.

- Finding: `.env_example`, the README and this report said that the stance prompt is in orion-cortex-exec's image. orion-thought reads it from its own image and sends it in the request.
  - Fix: corrected in all three. orion-cortex-exec needs no rebuild for it.
  - Evidence: `orion/cognition/plan_loader.py` `build_plan_for_verb`; `services/orion-cortex-exec/app/executor.py` renders `step.prompt_template`.
- Finding: the new test rendered the repo's file, not the template in the request.
  - Fix: it renders the request's own template, with the environment production uses.
  - Evidence: `tests/test_intent_head_start.py`, 32 passed.
- Finding: "about a minute" was too much for the time saved.
  - Fix: about half a minute, with how that was estimated.
  - Evidence: `stance_prepare_overlap` log lines, n=60: Mind 47.0 s, preparation 11.6 s, difference 31.1 s (medians).

A second review read the comparison script, before it had asked the model anything.

- Finding: the picture's claims were in a scrambled order.
  - Fix: stored order, as the live code has it, with a test.
  - Evidence: the script's picture and the live `GET /understanding/picture` are now the same text.
- Finding: 8 of the 13 turns went to Deep Thinker's model, and the run asks the chat card's model.
  - Fix: the result is counted apart by route, and the script can ask Deep Thinker's card. That second run is not done.
- Finding: one rule in the judge's instructions leaned against a plan that uses something Orion remembers.
  - Fix: removed.
- Finding: on a new chat, Prime's block could have taken the live stance with it.
  - Fix: only the block's own lines are read, with a test. It had not happened in the 13 turns.
- Smaller ones, fixed: split picks are not counted as ties, a failed answer is asked once more, two rounds of one turn count as one turn, the private file is replaced in one step and never overwritten by a new capture, and no model text or gateway error reaches the terminal.

A third review read the decision rule, again before the model had been asked anything. It found the arms, the blind page and going on after a stop to be right. The rule itself had holes. **So the rule changed after its first commit, and before any answer.** No question to the model about a plan changed.

- Finding: a judge that says "old told as new" to everything passed the control, and the switch could be cleared.
  - Fix: Mind's plan never saw the list, so it must mostly pass. If it is flagged on more than a fifth of the turns, the question decides nothing.
- Finding: with the old picture, the two plans were held against different lists.
  - Fix: Mind's plan is also judged beside the old list, and the old picture is compared with that.
- Finding: one odd answer in one round failed the whole run, and at this temperature that can be chance.
  - Fix: it fails when no round of a turn takes up her message while Mind's plans all do, or when single slips are on 3 more turns than the same prompt asked twice. **This part is softer than before.**
- Finding: noise between two answers to the same prompt could hide a real loss.
  - Fix: if those two are more than 1 turn apart, the result is "undecided".
- Finding: a run that was stopped half way still printed a decision, and the Deep Thinker run could only say "void".
  - Fix: a stopped run says `not_finished`. The one decision counts only the turns that run asks.
- Finding: the check for an unknown part of the prompt refused a normal text of Mind's with several lines.
  - Fix: it looks for headers only. All saved prompts are checked before the wait for a GPU seat; the 13 pass.
- Finding: a file with answers could be run again on another model, and the old answers were reported as new.
  - Fix: refused.
- Finding: the asking itself had no test.
  - Fix: tests with a stand-in for the model cover which picture each arm gets, which list the judge sees, a stop and going on, and one route.
- Two things were settled before the first answer. After "undecided": new turns are captured once and counted together with the old ones by the same rule, and the same turns are not asked again until they pass. A `fail` in any of the three results keeps the switch off: the run on the chat card, the run on Deep Thinker's card, and Deep Thinker's model as a second judge of the chat card's plans.
- Known: the rule leans to the safe side. In a rough simulation of a harmless head start, "undecided" was the most common result (more than half), and it was cleared in 15 to 34 of 100 runs. A strong real loss was never cleared in 6,000 tries.
- Not fixed: the planted old claim is easy to see. Passing it does not show that the judge catches a subtle case.

Orion's review 2 found four more gaps, again before any answer.

- Finding: a reply that was not a plan at all could count as a worse plan and fail the run.
  - Fix: such a round is not judged. It is counted by itself: more than 1 turn more than Mind's makes the result "undecided". The file keeps the first bad reply when a question was asked twice. A failed call was never saved as a reply: it stops the run.
- Finding: one model wrote the plans and judged them, and nothing kept what Juniper picks.
  - Fix: `rejudge` lets a second model judge the same plans. `picks` saves her choices once, and the report sets them beside the judge's.
- Finding: on 2 of 13 turns the "older" picture is the same version as the fresh one, but it was counted as a test of an older one.
  - Fix: both version ids are kept, and those turns do not count for the older picture. It is tested on 11 turns.
- Finding: Deep Thinker's run has 8 turns and could never reach 10, and nothing could add turns.
  - Fix: `add` puts new turns in. After answers exist it works once, and only when the finished run is "undecided", so a failed run cannot be topped up.
- A code review of these changes then closed two more gaps in the rule. A head start that never gives a plan for a message where Mind always does makes the result "undecided". One bad reply and one slip on the same turn no longer fail the run.
- Settled: the switch stays off unless the chat card's run says `no_loss_seen` and no other result is a `fail`.

Orion's review 3 found three more, again before any answer.

- Finding: the condition over three results was written down, but no command computed it, and it did not say what Juniper's picks do.
  - Fix: `gate` reads the three files and prints one yes or no with reasons. Her picks count: not saved for every pair, or Mind's plan preferred on 3 or more turns net, means no. A yes only allows the question to her. README and `.env_example` name it.
- Finding: a missing answer of the judge counted as "nothing wrong", so two arms could differ only by what was missing.
  - Fix: two arms are compared only on rounds where both have an answer. If that is under four fifths of the turns, nothing is cleared. A code review then showed that this could hide a loss that was seen, so clearing also needs the counts without the pairing to be small. Turns on which the judge only changed its mind with the order are counted apart.
- Finding: a lost day of saving turns looked like a quiet day.
  - Fix: each capture leaves one line, counts only, in `~/.orion/head-start-captures.jsonl`, with the hours missed before it.

## Restart required

After the merge, with Juniper's yes: rebuild orion-thought. The switch stays off.

## Risks / concerns

- Severity: low, only when the switch is on. Turns that used the head start leave no `mind_runs` row, so Hub's Mind panel, the Mind atlas and the `mind_run_phase` view show nothing for them. What stays is one `intent_head_start` row, with the picture's version and age.

- Severity: medium, only when the switch is on. An old claim in the picture could be given as news in a reply.
  - Mitigation: the prompt gives its age and says the message wins. The blind comparison comes first.

## PR link

This one.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
