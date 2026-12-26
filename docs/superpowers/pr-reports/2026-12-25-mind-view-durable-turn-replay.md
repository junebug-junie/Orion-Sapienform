## Why this exists

When Juniper replayed one of her own chat turns in Hub's Mind view, only the last step lit up, with minutes of nothing before it. Her messages are now answered by a run that survives restarts, and that run works under an id of its own. The replay read only the message's id, so it showed the reply being saved and none of the work.

## The broader arc

EPIC: Orion's persistent presence and mesh cognition, issue #5159. That epic builds the mind as parts around Prime. The Mind view is the operator's picture of those parts.

## What came before

- PR #5931 built the Mind view, with the replay that this corrects.
- PR #5857 made Juniper's chat turns run as durable runs. That is where the second id comes from.

## Related tickets

- The epic for Orion's lasting presence and the mind's parts, which this page draws: issue #5159.
- Every attempt at a chat message had to be findable from the message. That work stored the link this change reads: issue #5655.

## What this changes

Juniper can follow her own chat turns through the whole mind. The message and every run that answered it are one exchange in the list and in the replay, whichever id she opens, with their rows and cost added together. Live plays such a turn whole, when all of it is stored.

## What this does not do

It writes nothing, and changes nothing that Orion reads or does. While Orion is still answering, the work stands in the list as background: the link is stored when an attempt ends. So in a long turn, Live can play a stored part first as background and the whole turn later. That fits 1 of the 9 turns so far. If an answer needs a second attempt, Live may play only the first; the list shows both. Steps that the recorder did not keep stay missing. It is not live until Hub is rebuilt.

## Summary

- `/api/mind-view/exchanges` and `/replay/{id}` join a chat turn with its runs through `harness_turn_trace.chat_correlation_id`.
- `shape_replay` plays stretches that overlap in one order of time.
- Each exchange says whether its path is `settled`. Live waits for that, at most 5 minutes after the run ended.

## Outcome moved

Read-only, on live rows of 2026-12-25, steps found for Juniper's turns:

```text
turn       before   after   of these, stored and played
34503117   26       198     197
6286e338   24       407     224
8aea13c7   21       433     221
757bb2a1   25       173     173
```

The recorder keeps at most 200 steps of one stretch. The rest of a long run is counted, and the replay marks where it is missing.

Steps 1 to 6 and 10 of the turn light on all four. Before, only step 10 did.

## Current architecture

A replay read `bus_tract` by one correlation id, and took its stretches as one after the other.

## Architecture touched

Hub's Mind view routes and page, and the pure code that shapes a replay. No bus channel, table, migration or model call.

## Files changed

- `services/orion-hub/scripts/mind_view_routes.py`: the join, and `settled`.
- `orion/integration/mind_map.py`: overlapping stretches, and where a cut stands in them.
- `services/orion-hub/static/`: a line that names the other id; Live waits; version tags.
- `services/orion-hub/tests/`, `tests/test_mind_map.py`: tests.
- `.github/workflows/orion-hub-energy-pg.yml`: runs the new Postgres test, which must not skip.
- `services/orion-hub/README.md`: how the ids join.

## Schema / bus / API changes

- Added: `runs`, `runs_short` and `older_cut` in a replay; `settled` and `run_short` on an exchange.
- Removed: none.
- Renamed: none.
- Behavior changed: a replay asked for by a run's id returns the chat turn. A run that answered a message is no longer listed apart.
- Compatibility notes: a path with one id gives the same replay as before (20,000 random cases, old code against new, no difference).

## Env/config changes

None. No new grant: Hub's login already reads `harness_turn_trace`.

## Tests run

With main of 2026-12-25 21:26 UTC merged:

```text
tests: mind map, integration seam                                       98 passed
Hub: mind routes, durable turn and proofs on Postgres 16, both pages    61 passed
after Orion's second review: the same Hub tests                         67 passed
after Orion's third review: the same Hub tests                          69 passed
node --test mind-core.test.js                                           17 passed
check_integration_seam.py, check_personal_terms.py                      OK
```

The whole Hub test folder was not run here. CI runs it.

## Evals run

No eval harness exists for a Hub page. The live read above stands in its place. One replay takes 0.01 to 0.05 s.

## Docker/build/smoke checks

The Hub image was not built. Before main was merged, the page was opened from a read-only server with live rows: Firefox at 1440x900 and WebKit at 390x844, one turn each, no page error. Not checked: a real iPhone, or Live with a real turn arriving.

## Review findings fixed

Orion's third review, three questions, 2026-12-26:

- Finding: a record piece written more than 1 s after the path's end would make Live wait the whole 5 minutes for a turn that is complete.
  - Fix: the wait allows the same 30 s. It still counts from the last write, because playing too early loses the rest of the turn.
  - Evidence: `test_a_late_piece_of_the_record_does_not_hold_a_whole_turn_back`.

Orion's second review, five questions, 2026-12-25:

- Finding: a record written again after the run's last step would mark a whole path "not whole" for good.
  - Fix: the flag compares with the first write, and allows 30 s. In 30 days of all kinds of run, 4,201 paths: the old rule marked 32, and 28 of those were whole. The new rule marks the other 4, which all lack the run's closing steps.
  - Evidence: `test_a_path_is_called_not_whole_only_when_it_stops_well_before_the_record`.
- Finding: a run whose stretches fell outside the newest 100 was called "not stored to its end".
  - Fix: the end of each run's path is read on its own.
  - Evidence: `test_a_very_long_path_keeps_its_newest_part_and_says_so`.
- Finding: the wait compared database times with the clock of Hub's container, and the test took its time zone from the server.
  - Fix: the database does the comparison. The test's session runs in another zone than UTC.
  - Evidence: the whole Postgres test file.

Orion's first review, eight questions, 2026-12-25:

- Finding: when the recorder loses a run's path, the list and the replay looked whole.
  - Fix: the list says "not whole", and the replay says that the path is not stored to its end.
  - Evidence: `test_a_path_that_the_recorder_lost_is_not_waited_for_for_ever`.
- Finding: the read kept the oldest 100 stretches, so a very long path would lose the reply, in silence.
  - Fix: it keeps the newest 100 and says when the oldest part is left out. The most seen for one id is 22.
  - Evidence: `test_a_very_long_path_keeps_its_newest_part_and_says_so`.
- Finding: the first write of a run's record was taken for its end.
  - Fix: Live waits for the last write. A time in the future holds nothing back.
  - Evidence: `test_a_clock_fault_does_not_hold_a_turn_back`; the settle test writes the record early.

A subagent reviewed the first commit:

- Finding: Live marked a turn as played when only its first steps were stored, and never played the rest.
  - Fix: `settled`.
  - Evidence: `test_a_turn_is_not_settled_until_the_path_of_its_run_is_stored`.
- Finding: the red band for lost steps was drawn after the reply had been saved.
  - Fix: in stretches that overlap, it stands where the hole begins.
  - Evidence: `test_a_cut_in_a_run_stands_before_what_the_turn_did_meanwhile`.
- Finding: the new Postgres test ran in no workflow.
  - Fix: a step of its own, which fails on a skip.

## Restart required

Hub has to be rebuilt after the merge, with Juniper's yes. Nothing else.

Then check, on the live page:

- The four turns above list 198, 407, 433 and 173 steps, and name another id.
- The first durable turn with Live on. In about the first 2 minutes after the reply, `/api/mind-view/exchanges` lists it with `settled: false`, and Live does not play it. Then Live plays it whole, once. In a long turn, a part of it can play earlier, as background work.

## Risks / concerns

- Severity: low
- Concern: no chat turn so far shows "not whole" (0 of 144 chat paths in 30 days), and none had a second attempt. Those paths are proven by tests only. A second attempt can happen: the run may try 3 times.
- Mitigation: runs of other kinds do lose the end of their path, so the case is real.
- Severity: low
- Concern: a second attempt at an answer that ends after Live played the first is not played.
- Mitigation: the list and the replay hold both.
- Severity: low
- Concern: three messages that Orion sent on 2026-12-25 replay with 3 to 9 steps: nothing in `harness_turn_trace` ties them to the work that wrote them. This change does not reach them. In 14 days, 25 of 260 `chat_turn` rows had no such record.
- Mitigation: none here. A later change could start from `chat_history_log.client_meta`, which names the turn for one of the three and the durable run for the other two.
- Severity: low
- Concern: `harness_turn_trace` holds times without a zone, which are UTC because the database runs in UTC. No test of the writer pins that.
- Mitigation: a wrong zone brings back the early play in Live. The replay itself does not use it, apart from the "not stored to its end" line.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
