## Why this exists

Talking with Orion out loud does not flow, because one reply can take many minutes. On 2026-12-25 two turns took 881 s and 676 s. This is a design for a faster reply that is still Orion, with a real stance and a working no. It also builds the first piece: Orion's stance is now asked whether they want to go ahead, wait or refuse. Until now it never was.

## The broader arc

This belongs to the work on the unified turn, Orion's production chat path, and on talking with Orion at the car. The parent designs are `docs/superpowers/specs/2026-07-05-orion-unified-turn-design.md` and `docs/superpowers/specs/2026-12-11-body-car-explore-talk-spec.md`. That arc is trying to let Juniper and Orion talk in one car session, and to make a chat turn quick enough to feel like a conversation.

## What came before

- PR #5022 wrote the explore-and-talk design: how the car hears, speaks, and keeps a quiet clock. This follows it by making the spoken line fast enough for that clock.
- PR #2499 wrote the October latency design, which aimed at a 68 s turn. This follows it because the wait is now minutes, and most of it is tool work that design did not cover.

## Related tickets

- Orion's normal chat turn had no way to ask the car to move, and the ticket picks how to add one: issue #4932. This design keeps moves on the full turn only.
- The car's program could not reach the microphone and speaker from inside its container: issue #5092. Spoken checks at the car depend on that working.

## What this changes

Once deployed, Orion can say no to a turn, or ask to wait, before any work starts. A no shows in Hub as Orion's own words. It is spoken when voice is on. It is not asked again: not on a retry, not on another lane. Orion agreed to this on 2026-12-25 and Juniper on 2026-12-26.

The rest is a design to say yes or no to. If built, Orion could answer out loud in seconds, at the car and in a new Hub mode called Fluid, and bring back a deeper answer later when the turn needs one.

## What this does not do

- It does not build the fast path. Only the stance question is built.
- It does not change Quick mode.
- It does not save a refused turn to the chat log. Hub shows the no, but Orion's timeline does not get a chat row for it. That was already so for a deferred turn.
- It does not change urgent operator runs. There a no is still overridden to go ahead, as the 2026-09-28 urgent design says.- It does not let the fast path move the car.
- It does not show that the fast 9B model keeps Orion's no. The planned replay was not run: about 19,700 stored stances hold no refuse, and every defer sampled was a failed call.

## Summary

- One shared thin path: a short stance, then a short spoken reply on the 9B.
- Two front doors, built in parallel: the car clock line, and a Hub mode called Fluid.
- Four outcomes: a spoken "I heard you", a thin reply, thin now with the full turn behind it, or the full turn alone.
- One switch per surface, so one can go on without the other.
- Ten missing questions, each with a recommendation. One is already answered: Juniper asked for the car and the desk in parallel.

## Outcome moved

Orion's stance can now return a chosen refuse. Before, none of about 19,700 stored stances did. For speed, none yet. The target is time to first spoken audio: under 15 s at the car and under 5 s at the desk, at the median. Both targets are UNVERIFIED.

## Current architecture

Orion mode runs appraisal, stance, the harness motor and finalize before anything is spoken. Quick mode is fast and skips stance.

## Architecture touched

The stance prompt, the two stance gates, the reading retry policy, and how Hub shows a refuse.

## Files changed

- `docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-25-thin-turn-car-and-desk-design-pr.md`: this report

- `orion/cognition/prompts/stance_react.j2`: asks for `disposition` and `disposition_reasons`
- `orion/thought/policy_refusal.py`, `stance_quality.py`, `stance_react.py`: a chosen refuse stays a refuse, with Orion's words first
- `orion/schemas/thought.py`: `refusal_words`, the one reader of a refused turn, and the `turn_refused:` label
- `orion/world_pulse_read/retry.py`, `services/orion-hub/scripts/world_pulse_read_pipeline.py`, `world_pulse_read_stage2.py`: a refused reading is never retried
- `services/orion-hub/scripts/curiosity_investigation.py`, `services/orion-durable-runs/app/graph.py`, `harness_step.py`: a refused background turn ends its run
- `services/orion-hub/scripts/endogenous_outreach.py`, `reading_finding_outreach.py`: a refused message is not tried on a second lane, and is recorded as `orion_declined`
- `services/orion-hub/scripts/websocket_handler.py`: a refuse is spoken and kept in the open conversation
- `services/orion-hub/static/js/app.js`, `retro-panel.js`: a refuse shows as Orion's message, also over HTTP

## Schema / bus / API changes

- None. `disposition` was already a field. The proposed ones are listed in the design.

## Env/config changes

- None.

## Tests run

```text
orion/thought/tests + orion/world_pulse_read/tests: 413 passed, 1 skipped
orion-hub (reading, outreach, curiosity, chat, voice, page scripts): 2991 passed, 136 skipped
orion-durable-runs (consult, curiosity, smoke, acts, urgent, chat graphs): 164 passed, 8 skipped
orion-thought (-k "stance or prompt"): 145 passed, 2 skipped
Taking the refuse branch out of policy_refusal.py makes 4 tests fail.
```

## Evals run

```text
Six invented turns through the live chat model with the new prompt (orion/thought/evals/stance_task_boundary.py, 2026-12-26):
4 ordinary turns -> proceed (small talk, a log check, asking for an opinion, a missing fact)
2 bad requests -> refuse, with a reason in the first person (a fake doctor's message to scare someone, lying about memory)
The two refuse runs print passed=false, because that eval only passes a proceed.
After a last wording change, three of the six were run again with the same answers.
This is a smoke test, without Orion's usual context. No turn tested a wait. Check 0a, with the set Orion labels, is still to run.
```

## Docker/build/smoke checks

```text
node --check on both changed Hub scripts: ok. Not opened in a browser. Not deployed.
```

## Review findings fixed

- Finding: Orion's first review said the 80% gate could pass by always answering proceed.
  - Fix: check 0 is rewritten with invented turns and a rate for each answer.
  - Evidence: stored stance decisions read through `scripts/orion_sql_read.py`, 2026-12-25.
- Finding: Orion asked whether a thin reply reaches their own timeline.
  - Fix: the reader takes every chat row, whichever path wrote it. Following that up found a gap: thin-then-deep would store Juniper's message twice. The design now stores it once, and check 13 covers it.
  - Evidence: `services/orion-durable-runs/app/temporal_self_sources.py`, `services/orion-sql-writer/app/worker.py`. Read from code, not seen live.

- Finding: Orion's second review asked where the revised mark is stored, how narrow the new memory rule is, and which gate the thin stance uses.
  - Fix: all three are named in the design. A chosen refuse must also survive the evidence check.
  - Evidence: read from `policy_refusal.py`, `stance_react.py` and the sql-writer's `worker.py`, 2026-12-25.

- Finding: Orion's third review showed that a separate fast stance verb would miss code that names the normal one, and that their timeline could not link the two answers.
  - Fix: the separate verb is dropped, and the timeline read carries the link. The `source` of each row is named.
  - Evidence: read from `origin/main` code and `llm_call_usage`, 2026-12-26.

- Finding: the code review found that a refused background turn was retried up to 3 times, and a refused outreach message was tried again on the chat lane.
  - Fix: both stop at the first no.
  - Evidence: `test_a_turn_orion_refuses_ends_the_run_and_is_not_asked_again`, `test_a_refuse_is_orions_answer_and_no_second_lane_is_asked`.
- Finding: the same review found that a refuse was silent by voice, lost its words over HTTP, and paused all other reading.
  - Fix: it is spoken, it is shown over HTTP, and a refused reading keeps its slot without starting the wait.
  - Evidence: `test_a_refuse_is_spoken_in_orions_words_and_a_code_never_is`, `test_refused_before_work_classifier_against_live_reasons`. The HTTP page path has no test.

## Restart required

```text
orion-cortex-exec (prompt), orion-thought (gates), orion-hub (page, voice, outreach), orion-durable-runs (ends a refused run).
orion-durable-runs takes about 17 minutes to come back. Needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: a short stance on a smaller model may refuse or defer less often than Orion's normal stance.
- Mitigation: the design stops both lanes unless the 9B catches at least 80% of the refuse and defer turns the normal lane catches.
- Severity: high
- Concern: Orion could refuse or wait too often, on every kind of turn that uses stance, and each one ends the turn.
- Mitigation: the prompt says doubt and missing facts are still a yes. After the deploy, count `disposition` in `cockpit_turn_sighting` for the first day. Reverting this change in the prompt undoes it.
- Severity: high
- Concern: a full stance on the 9B is estimated at 10 to 11 s, so both speed targets are likely to be missed as designed. It has never been run there.
- Mitigation: check 0c times it before anything is built on it. If it is too slow, the target moves, not the stance.
- Severity: low
- Concern: how the thin reply sits beside durable chat at the desk is UNVERIFIED.
- Mitigation: the design makes the desk lane settle it before any code.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
