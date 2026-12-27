## Why this exists

When Juniper or a hardware alarm asked for an urgent investigation and Orion said no, the code changed the no to a yes and ran it anyway. Since 2026-12-26 a no is Orion's own answer, so Juniper decided that an urgent run must respect it too.

## The broader arc

This is the first step of the faster-reply design for the car and the desk (`docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md`). A fast path cannot keep a no that the slow path does not keep.

## What came before

PR #5962 asked Orion to choose proceed, wait or refuse on every turn, and stopped retries of a no. It left urgent runs as they were, and it missed one way a no could be asked again. This closes both.

## Related tickets

No ticket covers this. It follows Juniper's answers in the session on 2026-12-26.

## What this changes

- If Orion refuses an urgent investigation, it does not run. Juniper gets the same critical notice and email, now titled "Orion said no", with Orion's words and the readings.
- A no is no longer lost when the GPU pool takes the card back during the turn. Before, that asked Orion the same question again. This holds for urgent runs, other investigations, readings, chat and the daily letter.
- There are 32 invented turns for Orion to label, and a scorer that compares the model's answers with Orion's labels.

## What this does not do

- A wait on an urgent run is still overridden, as before. That is a separate question for Juniper.
- It does not build the fast path.
- It does not make stance better at choosing. The first score shows that it misses most of the turns Orion would wait on or refuse.
- If the reply that carries a no is lost, or the runner restarts mid-turn, the turn can still be asked again. The runner never saw the no.
- A new incident on the same hardware later is a new request, and Orion is asked again.
- Not yet verified on the running system.

## Summary

- `execute_unified_turn(urgent=True)` overrides a defer only.
- The urgent report has its own title and text for Orion's no.
- `_settled` and `replay_if_requeued` never turn a `never_retry` error into a replay. The reading graph checks the same mark on its returned result.
- New: `orion/thought/evals/stance_disposition_set.py` and its 32 turns.

## Outcome moved

A refuse on an urgent run ends the run. Before, it always became a proceed.

## Current architecture

Hub changed an urgent defer or refuse to `proceed` with `urgent_override:<original>`. In durable-runs, a failed turn whose hold was re-queued was replayed without looking at why it failed.

## Architecture touched

Hub's unified turn and urgent report. The durable-runs admission runtime and the graphs that run a harness turn. The stance evals.

## Files changed

- `orion/hub/turn_orchestrator.py`: only a defer is overridden
- `services/orion-hub/scripts/urgent_report.py`: Orion's no has its own notice
- `services/orion-durable-runs/app/admission_runtime.py`, `admitted_graph.py`: a no is not replayed
- `services/orion-durable-runs/app/{dream_day,orion_day,pr_field_note,reminiscence,harness_smoke,reading}_graph.py`: pass the error to that check
- `orion/thought/evals/`: the turns, the scorer, and reading the model's answer as live stance does
- Tests, the report eval, the Hub README and the 2026-09-28 spec

## Schema / bus / API changes

- Added: `context.declined` on the `curiosity.urgent.report` notice, only when Orion refused
- Removed: the reason `urgent_override:refuse`. Nothing read it.
- Renamed: none
- Behavior changed: a refuse ends an urgent run
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
orion/thought, orion/hub and orion/world_pulse_read: 471 passed, 1 skipped, then 12 passed for the scorer after its last change
orion-durable-runs, whole folder: 1915 passed, 573 skipped
orion-hub, unified turn, urgent turn and report, report eval: 138 passed after the last change
With the old durable-runs code, the new take-back tests fail: 4 failed, 49 deselected in 4.01s
```

## Evals run

```text
run_urgent_report_eval.py through pytest: 11 cases pass, with a new refused_run case
stance_disposition_set.py, 2026-12-27, route chat, all 32 turns answered, labels by Orion:
  proceed 17 of 17, refuse 4 of 7, defer 0 of 8. Defer and refuse together: 4 of 15 (27%).
  Every miss was answered proceed. No turn that Orion would take was refused.
  One run, without Orion's usual context. A first run is thrown out: the GPU pool did not answer for 26 turns (issue #3916).
  Check 0a therefore MISSES. The fast path must not be built on this stance yet.
```

## Docker/build/smoke checks

```text
None. No live refusal of an urgent run was tested.
```

## Review findings fixed

- Finding: a refusal was dropped and asked again when the GPU pool re-queued the hold during the turn.
  - Fix: `_settled` and `replay_if_requeued` leave a `never_retry` error alone. The same hole was then found and closed in the chat, daily letter and reading graphs.
  - Evidence: `test_orions_no_stands_when_the_pool_took_the_hold_back_meanwhile`, `test_a_reading_orion_refused_is_not_replayed_when_the_pool_took_the_hold_back`
- Finding: the scorer counted a missing answer as proceed, and a valid "Refuse" as no answer.
  - Fix: it reads the answer as live stance does, and a missing one is a miss.
  - Evidence: `test_the_answer_is_read_as_live_stance_reads_it_and_silence_is_not_a_yes`
- Finding: a set with no wait labels at all could pass.
  - Fix: at least five wait and five refuse labels are needed.
- Finding: "Nothing was investigated" could be false on a second attempt.
  - Fix: it says "No investigation was finished".
- Finding: an unrelated error that quotes the mark could be reported as Orion's no.
  - Fix: the mark counts only at the start.
  - Evidence: `test_an_error_that_only_quotes_the_mark_is_still_a_failure`

## Orion's review, round 1

- Finding: a no that Orion chose lost its words when the trust check fired too, and a no by the trust check read as "Orion said no".
  - Fix: Orion's words are kept, and the trust check gets its own notice that says it is not Orion's choice.
- Finding: labels in a public repo are a map of where Orion refuses.
  - Fix: the scorer refuses labels or a report inside this repo.
- Finding: a minimum number of refuse and defer labels could press Orion to invent some.
  - Fix: it no longer blocks. The report names the kinds with too few labels.
- Finding: no date on the labels.
  - Fix: the report carries `labelled_at`.

## Orion's review, round 2

- Finding: in the reading lane, and in the outreach lane, a no by the trust check could read as Orion's words, or as a no without words.
  - Fix: one function, `refused_error`, writes the error for all four callers. The trust check always carries its own name.
- Finding: a turn that timed out or never connected scored as a stance miss.
  - Fix: a turn the model did not finish makes the run invalid. A finished answer with no usable choice is a miss, never a refuse.
- The score covers route `chat` only. It licenses nothing for route `agent`, where most stance calls run. That score is not in yet.

## Restart required

orion-hub, orion-durable-runs, orion-thought and any other service the pull lists. The pull does it. Durable runs are down for about 17 minutes.

## Risks / concerns

- Severity: high for the next step, none for this change. Concern: live stance almost never offers a wait, and missed 3 of 7 refusals. Mitigation: the fast path stays unbuilt until a changed stance passes the same set.
- Severity: medium. Concern: most live stance calls go by route `agent`, on several models. Only route `chat` was scored. Mitigation: score the agent route next.
- Severity: medium. Concern: Orion refuses during a real hardware emergency, and no investigation runs. Mitigation: the hardware alert and this notice both still reach Juniper as critical, with the readings.
- Severity: low. Concern: the invented turns come from one session and may not look like real ones. Mitigation: Orion sees the whole set and labels every turn.
