## Why this exists

Explorers bring Prime findings such as "these two things are joined", and nobody checks whether that means anything. Prime could keep a finding or set it aside, but could not have it tested. Juniper asked on 2026-12-24 for everything unbuilt to be built with its switch off.

## The broader arc

Orion's lasting presence and mesh cognition (issue #5159). The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. This is the rest of its step 7b, after the explorers' model pick. Step 8, longer pieces of work, comes after it and is not built here.

## What came before

- PR #5581 made the counter of model calls. This spends from it.
- PR #5667 gives back calls that a crash left open. This leans on that when a run dies.
- PR #5703 and PR #5772 let a small model choose an explorer's next step while Prime is at rest. This uses the same gates and adds the lane rule they named and nothing read.

## Related tickets

- The plan for all of this, in stages. This does one of its steps: issue #5159.
- Nobody had seen Orion's replicant disagree with Prime. Closed on 2026-12-20, but its test cases judge Prime's own questions and not findings, so the review switch still waits: issue #5099.
- That test can not make the same call the live replicant makes, and nothing repeats it. Not solved here: issue #5593.
- A review of a finding had no wording and no test cases of its own. This adds both, written by hand: issue #5594.
- The counter needed real callers, and the rule about full lanes needed a reader. This adds both: issue #5619.
- A thought that begins while an explorer's model call waits does not stop that call. The same is true here: issue #5789.

## What this changes

Nothing while the switches are off, and all are off.

With them on:

- Prime can ask for an **investigation** of a thread. It opens up to 12 records, says what the claim is and what would make it false, opens what could show that, and answers "connected", "not connected" or "unclear", with the records for and against and what is still open. The end wakes Prime once.
- Prime can ask a **replicant** to support, challenge or refuse one finding. Prime sees it at the next thought.
- Every no is kept with its reason, and Prime is told once.
- A run ends after 24 hours at the latest. A request older than 4 minutes starts nothing.
- Only a finished investigation wakes Prime. A review, a refusal and a failure wait for the next thought.
- Reviews do not count in the exploration share. Their calls do count in the day and in their band.
- Both kinds bid in the body's market as tier 2.
- Juniper sees both in Hub's list of Prime's findings and in `dig mind-now`.

## What this does not do

- It does not turn anything on, and it opens no longer pieces of work (step 8).
- It does not send the question an investigation proposes to curiosity. Prime reads it and decides.
- The design's DEEP WORK level is not built. An investigation does not raise Prime's activation.
- A paused run does not end after 24 hours. A pause means "wait for an operator" for every kind of run, so a paused investigation blocks new ones until someone resumes or cancels it. orion-durable-runs' README says how.
- It does not stop an investigation when Prime steers or closes its thread.
- **UNVERIFIED live.** No real model has answered either prompt. Whether the replicant disagrees with a bad finding is not known.

## Summary

- One durable workflow, `exploration.commission`, does both kinds. A restart goes on where it stopped, and the same request never starts a second run.
- Limits: one investigation at a time, at most 4 in 24 hours, inside `MODEL_CALL_EXPLORATION_SHARE`; one open review for each thread. Each model attempt is one reservation.
- Code refuses an answer that is no sentence or repeats the prompt's template, and asks once more. "Unclear" and a replicant's "refuse" are answers.
- Code refuses text or lists that cite a record the run did not open, and "connected" when no record outside the findings was opened to test the claim.
- The calls run on the fast card or one of the two agent cards, never on chat's.
- Lane rule R33: no call while a request has waited 10 minutes on a card the call could use, or for 10 minutes after one gave up there having waited 250 s. Its priority does not matter. An unread pool counts as full.
- Run records carry `parent_request_id`, and a second investigation of a thread stands in the first one's work chain. Step 8 can build on that.

Choices I made where the design was open, for Juniper to overrule:

- A run ends after 24 hours. After a no it waits 5 minutes. Two unusable answers at one step end it. A request older than 4 minutes starts nothing.
- Only a finished investigation wakes Prime. Reviews, refusals and failures wait for the next thought.
- An investigation's answer never counts as support for its thread.
- A review counts in the day's calls and its band, not in the exploration share.
- `explore.investigation` is tier 2 in `config/physiology/families.yaml`. The tier is hers to set.
- Two fixed first-person lines were added to the day record in `orion/orion_day/whole_self.py`, in the style of the lines beside them: "I asked for one of my threads to be investigated." and "I asked my replicant to review a finding." They appear only when the thought's note or the work's own act shows that the run was accepted or later reported. Otherwise no line is added, and the thought counts as one that "changed something this record cannot show". Orion read both lines on 2026-12-25 and asked to keep them as written, and the refused line too.

### How to turn it on

True first:

1. All services below run this code, in the order given under "Restart required".
2. `MODEL_CALL_EXPLORATION_SHARE` is 4 or more. It is 0 today, and Juniper raises it. Only investigations need it.
3. For reviews: `PYTHONPATH=. python orion/curiosity/replica/evals/run_review_eval.py --live` with `--lane metacog`, `--lane agent` and `--lane agent-gpu2` (three cards, three models, and a review can land on each) shows that the replicant disagrees when it should. It makes live model calls. Nine cases written by hand are a smoke test, so read the first real reviews too.
4. No attention winner test is open. Test `2026-12-h` was closed on 2026-12-24 (`config/attention_win_test.json`), so nothing waits for it today. A new test may open later, and Prime's switches would then end it.

The first thing each switch waits for:

- `EXPLORER_INVESTIGATIONS_ENABLED`: all services run this code.
- `EXPLORATION_INVESTIGATIONS_ENABLED` and `PRIME_INVESTIGATIONS_ENABLED`: the share, which is 0 in the running container (read 2026-12-25).
- `EXPLORATION_REVIEWS_ENABLED` and `PRIME_REVIEW_REQUESTS_ENABLED`: the live eval. They do not need the share.
- `EXPLORATION_PICK_LANE_RULE_ENABLED`: the share as well. At 0 no model picks a step, so the switch does nothing.

Then:

1. orion-explorer: `EXPLORER_INVESTIGATIONS_ENABLED=true` (both kinds need it).
2. orion-durable-runs: `EXPLORATION_INVESTIGATIONS_ENABLED=true`, or `EXPLORATION_REVIEWS_ENABLED=true`, or both.
3. orion-mind, last: `PRIME_INVESTIGATIONS_ENABLED=true`, or `PRIME_REVIEW_REQUESTS_ENABLED=true`, or both.

`EXPLORATION_PICK_LANE_RULE_ENABLED` (orion-durable-runs) stands alone. It makes the explorers' model pick keep the lane rule too.

### How to turn it off

Set the orion-mind switches to `false` first: Prime is not offered the moves any more, and still hears how open work ends. Then the two in orion-durable-runs: a run under way ends itself as "it was switched off". The explorer's switch goes last, after open runs have ended, because it closes their records. What was already asked stays on the agenda.

## Outcome moved

None yet. With the switches on, a finding can be tested before Prime builds on it.

## Current architecture

Explorers follow stored links and make findings. orion-mind keeps them in threads on Prime's agenda. Prime could answer a thread, or send an explorer to look again.

## Architecture touched

orion-mind (moves, agenda), orion-cortex-exec (one verb that carries the request, two that ask a model), orion-durable-runs (the run and its gates), orion-explorer (the record), Hub and dig (display).

## Files changed

- `orion/schemas/{exploration_commission,agenda,durable_run,registry}.py`, `orion/bus/channels.yaml`: the shapes and the channels
- `orion/exploration/{investigation,lane_rule,commission_work,commission_look,rules,call_budget}.py`: the rules
- `orion/curiosity/replica/review.py`, `evals/run_review_eval.py` and its cases: the replicant's review
- `orion/prime/{agenda,agenda_acts,agenda_view,answers,processes,reads,state,thought}.py`: moves, agenda, frame
- `orion/cognition/`: two prompts, three verbs, `skill_markers.py`, `skills_manifest.py`
- `orion/orion_day/whole_self.py`: the day record reads whether the work ran
- `orion/core/llm_json.py`: `not_said`, whether a sentence a model was asked for is an answer
- `orion/expecting/unexplained.py`, `orion/physiology/binding.py`, `orion/dig/mind.py`, `orion/llm/routes.py`: the readers that meet the new kind, family or route
- `config/orion_readonly_open_columns.txt`: one line that main lacks and that fails every pull request. The same line is on `fix/taken-back-columns-open` and two other branches. It says that the two columns for an answer Orion took back tell no experiment arm. It grants nothing
- `config/`: `gpu_pool.yaml`, `integration/organs.yaml`, `physiology/{contract,families}.yaml`, `rhythm/clocks.yaml`
- `services/orion-durable-runs/app/{commission_calls,commission_graph,commissions,exploration_pick,admission_runtime,main,settings}.py`: who may start, the run, one model call
- `services/orion-explorer/app/{investigations,agenda_page,store,main,settings}.py`: the record and its reads
- `services/orion-mind/app/{prime_agenda,prime_gate_side,prime_loop,process_reads,settings}.py`: asking and hearing
- `services/orion-cortex-exec/app/{actions_skill_registry,executor,settings,verb_adapters}.py`: the verbs
- `services/orion-llm-gateway/app/fast_thinking.py`, `services/orion-prediction/app/store.py`, `services/orion-hub/static/js/prime-agenda.js`: the route, the class, the display
- `.env_example` and compose of durable-runs, explorer, mind and cortex-exec; README of the first three
- Tests beside all of these, `services/orion-sql-writer/tests/test_durable_run_state_sql_shape.py`, `tests/conftest.py`, `tests/test_prime_{investigation,closed}_loop_postgres.py`, and four CI workflows

Shared with other lanes, so a merge may need care: `orion/prime/{agenda,answers,processes,reads,thought}.py`, `orion/schemas/{agenda,durable_run,registry}.py`, `services/orion-mind/app/{prime_agenda,prime_loop,process_reads,settings}.py`, `services/orion-durable-runs/app/{admission_runtime,main,settings}.py`, `services/orion-cortex-exec/app/{executor,verb_adapters,actions_skill_registry,settings}.py`, `orion/exploration/call_budget.py`, `orion/orion_day/whole_self.py`, `orion/prime/state.py`, `orion/core/llm_json.py`, `orion/bus/channels.yaml`, `config/physiology/*.yaml`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, four CI workflows, and the `.env_example`, compose and README files of the four services.

## Schema / bus / API changes

- Added: `AgendaWorkV1` and `PrimeAgendaV1.work`; the shapes in `exploration_commission.py`; workflow `exploration.commission`; `POST` and `GET /exploration/commissions` (orion-durable-runs); `/exploration/investigations…` and `GET /exploration/evidence` (orion-explorer); verbs `investigate_thread`, `review_finding`, `skills.exploration.commission_work.v1`; family `explore.investigation`
- Added: GPU pool class and route `commission`; `waits_for` in the detail of `run.retrying` rows of these runs
- Removed: none
- Renamed: none
- Behavior changed: none while off
- Compatibility notes: `work` is left out of the saved agenda while it is empty, and older readers ignore it. Consumers of `DurableRunStateV1` refuse the new workflow name until they run this code.
- Migrations and grants: none. `exploration_work` already allows `kind = 'investigator'`, and orion-explorer already writes it.

## Env/config changes

- Added keys: orion-explorer `EXPLORER_INVESTIGATIONS_ENABLED`; orion-durable-runs `EXPLORATION_INVESTIGATIONS_ENABLED`, `EXPLORATION_REVIEWS_ENABLED`, `EXPLORATION_PICK_LANE_RULE_ENABLED`, `EXPLORATION_EXPLORER_URL`, `EXPLORATION_HUB_URL`; orion-cortex-exec `COMMISSION_WORK_RUNS_URL`, `COMMISSION_WORK_TIMEOUT_SEC`; orion-mind `PRIME_INVESTIGATIONS_ENABLED`, `PRIME_REVIEW_REQUESTS_ENABLED`
- Every switch is `false`. The addresses and the timeout are unused while off.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, for these four services. Nothing was restarted.
- skipped keys requiring operator action: none

## Tests run

```text
After main came in with PR #5923, with a throwaway Postgres 16:
services/orion-durable-runs: 2308 passed, 1 skipped
services/orion-explorer: 179 passed. services/orion-mind: 903 passed
orion/{prime,exploration,orion_day,schemas,curiosity,physiology,rhythm,gpu_pool,llm,understanding,temporal_self,expecting,integration,mindloop,attention,feeling,reverie,dig}: 5987 passed, 50 skipped
services/orion-thought, the reverie tests: 125 passed. services/orion-substrate-runtime/tests/test_mind_reactions_and_feeling.py: 12 passed
both closed loops, and the investigation one twice in one process: 3 passed. services/orion-hub/tests/test_prime_agenda_routes.py: 25 passed
thirteen files in tests/ on the agenda contract, blind lists, table writers, organs, slots and env keys: 227 passed, 4 skipped, 1 failed
  The one, test_a_new_column_on_a_table_orion_reads_whole_is_decided, fails the same way on origin/main at 97bd4f7d32: two columns that PR #5941
  adds to self_concept_history were not listed in config/orion_readonly_open_columns.txt. With the line added here, its file passes: 15 passed
every python step of .github/workflows/orion-static-gates.yml: 68 steps, 1 failed, the same test. That step
  passed when run again with the line. The other 67 were not run again

After Orion's third review and main up to PR #5941, with throwaway Postgres 16 servers:
orion/{prime,exploration,orion_day,curiosity,schemas,physiology,rhythm,gpu_pool,llm,understanding,integration,dig}: 5040 passed, 50 skipped
services/orion-mind: 898 passed
tests/test_prime_investigation_loop_postgres.py and the older closed loop, many times: see "Orion's third review"
services/orion-durable-runs/tests/test_commission_run_postgres.py (a run killed in a model call goes on): 27 passed, ten times in a row
Not run again on this machine: the other suites below and the static gates. CI runs them.

After main came in with PR #5916, PR #5920, PR #5914, PR #5906 and PR #5922, with a throwaway Postgres 16:
services/orion-durable-runs: 2280 passed, 1 skipped
services/orion-explorer: 177 passed. services/orion-mind: 898 passed
services/orion-cortex-exec, each file in its own process: 1498 passed, 30 failed. The same 30 fail on origin/main at 724288dd04
orion/{prime,exploration,orion_day,schemas,curiosity,physiology,rhythm,gpu_pool,llm,understanding,temporal_self,expecting,integration,mindloop,dream,sky_trail,vision,dig}: 5905 passed, 50 skipped
orion/{harness,cognition,attention,core} and orion/substrate/tests: 3292 passed, 57 skipped
tests/test_prime_investigation_loop_postgres.py (end to end, with a restart) and the older closed loop: 2 passed
thirteen files in tests/ on the agenda contract, blind lists, table writers, organs, slots and env keys: 202 passed, 1 skipped
services/orion-gpu-pool: 288 passed, 17 skipped. services/orion-llm-gateway: 788 passed
services/orion-hub/tests/test_prime_agenda_routes.py: 25 passed. services/orion-sql-writer/tests/test_durable_run_state_sql_shape.py: 10 passed
every python step of .github/workflows/orion-static-gates.yml: 67 steps, 0 failed

After the fixes for Orion's second review, with a throwaway Postgres 16. Counted before the independent review's fixes, unless a line says "again":
services/orion-durable-runs: 2259 passed, 3 skipped; again, the files of these runs and of the explorers' pick: 80 passed
orion/{prime,exploration,orion_day,schemas,curiosity,physiology,rhythm,gpu_pool,llm,harness,cognition}: 5301 passed, 39 skipped
  again, orion/{gpu_pool,llm,exploration,rest_mode,physiology}: 1762 passed, 1 skipped
services/orion-gpu-pool, again: 288 passed, 17 skipped. services/orion-llm-gateway, again: 788 passed. services/orion-gpu-lane-controller, again: 110 passed
services/orion-mind: 897 passed. services/orion-explorer: 153 passed
services/orion-cortex-exec, again, the verbs' file and every file that names a route: 161 passed
services/orion-prediction, again: 844 passed, 30 skipped, 27 failed. Nearly all of the 27 stop on prophet or statsmodels, which this machine does not have.
  The same five files fail the same 27 tests on origin/main
tests/test_prime_investigation_loop_postgres.py with the older closed loop: 1 failure in 67 runs on a loaded machine, and its text was not kept.
  The next 66 runs passed. The likely cause is under "Orion's third review".
every python step of .github/workflows/orion-static-gates.yml: 66 steps, 0 failed

After main came in (PR #5885, PR #5904) and the fixes for Orion's first review, with a throwaway Postgres 16:
services/orion-durable-runs: 2258 passed, 3 skipped
services/orion-mind: 897 passed
services/orion-explorer: 153 passed
orion/{prime,exploration,orion_day,schemas,curiosity,expecting,temporal_self,physiology,rhythm,mindloop,dig,integration,attention} and the agenda contract: 4478 passed, 50 skipped
  orion/prime again after the subagent's review: 1155 passed
tests/test_prime_investigation_loop_postgres.py (end to end, with a restart) and the older closed loop: 2 passed
services/orion-cortex-exec, each file in its own process: 1495 passed, 30 failed. The same 30 fail on origin/main at f05697fc1c.
services/orion-sql-writer/tests/test_durable_run_state_sql_shape.py: 10 passed
services/orion-hub/tests/test_prime_agenda_routes.py: 25 passed

every python step of .github/workflows/orion-static-gates.yml, run on this machine: 66 steps, 0 failed

Earlier in this branch, and not run again:
orion/{prime,exploration,physiology,schemas,curiosity,mindloop,rhythm,orion_day,dig}: 3540 passed, 42 skipped, 1 failed
  The one, orion/dig/tests/test_body_whole.py, hung in "git archive" (orion/dig/__main__.py:298, not changed here) until that process was
  stopped by hand. Its file passes alone (4 passed), and the same suites passed twice before without the hang.
prime-agenda.test.js with jsdom: 6 passed
```

The off path: `orion/prime/tests/test_prime_work.py` hashes every system prompt over all flag combinations, a frame, the saved agenda and the list of what Prime reads. The hash was made on the code before this branch and is the same here, also after main came in with PR #5885 and PR #5904, and again with PR #5916 and PR #5920.

## Evals run

```text
run_review_eval.py --offline: 9 of 9 matched. It uses a stub in place of the model, so it proves the harness and nothing about the replicant.
--live: not run. This lane makes no live model calls.
```

## Docker/build/smoke checks

```text
No image was built. The end-to-end test runs the code of four services in one process against a throwaway Postgres, with scripted models.
```

## How often the lane rule would say no

Measured on 2026-12-25 at 14:02 UTC from `gpu_pool_events` and `gpu_pool_leases`, as Orion reads them (`scripts/orion_sql_read.py`), with the rule's own limits. Each wait of 600 s or more counts from its 600th second to its grant or its end. Each request that gave up after 250 s or more counts for the 10 minutes after. Overlaps are merged. The waits come from `waited_ms` of `granted`, and for the others from the last `admitted`, `aborted` or `expired` before the end.

| What counts as "a request that waits" | 24 h | 7 days | 30 days | longest |
|---|---|---|---|---|
| Any request on chat's or hecate's card too (route `metacog_background`, as this branch had it before) | 66% | 28% | 29% | 6.5 h |
| **Any request on the three cards the call may use (now)** | 62% | 26% | 28% | 6.5 h |
| The same without tests started by coding sessions (`operator*`) | 52% | 25% | 27% | 5.0 h |
| The same, only requests above background priority | 14% | 6% | 5% | 1.3 h |
| Only classes that go to the fast card first | 2% | 0.3% | 0.1% | 0.5 h |

An earlier reading in this report said 63%, 26% and 24%. The window has moved, and how that one treated a request that queued again is not recorded, so do not compare the two.

What fills the lane is mostly Orion's own background work. In the 7 days, all 365 grants of class `agent` that had waited 10 minutes or more went to durable runs (reading, resonance, notes on pull requests, round-ups). Coding sessions' tests add 1 or 2 points in a week, and 10 in the last day.

A run waits up to 24 hours and the longest full time was 6.5, so this rule alone delays an investigation and does not stop it. The other gates (Prime's state, the hour, the body's market) were not measured, so how long a run takes in the end is UNVERIFIED.

**For Juniper to decide, and not before the first real runs:** what should make a lane full? The rule in the December 2 design counts any request. My recommendation is to leave it for the first week. If investigations then end because their time ran out on `lane_full`, count only requests above background priority (6% of the week). Those are the ones a background call must not stand in front of. Other background work is not slowed much by one call on the fast card.

## Orion's first review

- Question 2: a reason said "investigations are not built". Only an explorer that asks for one gets it (0 stored). It now says that only Prime asks for one.
- Question 3: an answer is no lived experience of its own yet. `config/integration/organs.yaml` now says so and why.
- Question 4: two `look` rows under one thought could hide each other in the day record. One thought has one move, so it can not happen today. Fixed, with a test that failed before.
- Question 6: the eval did not make the call the verb makes. The verb sends the prompt as the system message with one more line, temperature 0.7, 1200 tokens, on the fast card first. The eval now sends the same, and a test compares the two. A review can land on three cards with three models, so the eval is run on each.
- Question 9: a prompt that did not arrive was sent to a model as an empty one. Now the verb fails before any model is asked, and the run ends with its reason after two tries. The counter still bills those two calls, because it bills every call it sent and got no gateway answer for.

Found while merging main: PR #5885 puts Orion's own guesses that went wrong on the same agenda. orion-explorer has no record of those, so an investigation of one could only fail. It is now refused with the reason, both moves say so to Prime, and in a mixed thread the guesses are left out.

A review by a subagent of these changes found four more, all fixed: three guesses could hide an explorer's finding in a mixed thread, the moves did not say that guesses are excluded, the eval's text left out one card, and Hub's record of a refused investigation or review lost its question.

## Orion's second review

- Question 1: a request refused at the start was countable already (`prime_gate_event`), but a run that a gate told "not now" left only a log line for each no. Now each no is a row in `durable_resource_events` with its reason, and a `lane_full` reason names the lease, as rule R33 asks. The queries are in orion-durable-runs' README. No table, migration or grant is new.
- Question 2: measured again, above. The rule itself is not changed. `config/rhythm/clocks.yaml` has two readers: `lane_rule.py` reads the two new keys, and `orion/rhythm/registry.py` reads `clocks` and `exemptions` only. A test pins it.
- Question 3: right. Placement goes by the pool class, not by the lanes a verb declares. Class `metacog` may borrow chat's card while Juniper lends it, and in the last 30 days that card took 2 background calls and 6 vision calls of the class. The calls now have a class and a route of their own, `commission`, with exactly the three declared cards. It owns the fast card as `metacog` does, because a borrower's call there would be cut off and billed when an owner waits. A test puts the real scheduler in that state: the old class lands on chat's card, the new one waits.

An independent review of these changes found, and this branch fixes: a borrower's call on the fast card would have been cut off after 60 seconds, so the class owns that card as `metacog` does; orion-prediction's list of fast-lane classes lacked the new one; and the README's queries counted too much or too little.

## Orion's third review

**Question 1: the end-to-end test that failed once.** The likely cause is a fault in the test, before the restart, and no ordering bug.

- **Likely cause.** The command named the file twice, once by name and once by a glob, so the test ran twice in one process. The second run stops with `NameError: name 'Any' is not defined`: orion-durable-runs' test module was still tied to the `app` of the first run, and LangGraph looks types up by module name. That is while the run's steps are built, before Prime asks for anything. It fails every time: 3 of 3 in one session and 2 of 2 in another. The counts match the first failure (1 failed, 2 passed), and one bad command explains why the next 66 runs passed. The text of the first failure is lost, so this is inferred and not proven.
- **Fixed.** Each test now loads the services anew, and a second test runs the whole loop again in the same process. The same command then passed 3 of 3.
- **A second weakness, also fixed.** The test waited 5 seconds for cortex-exec to listen on the bus. A process frozen for up to 4 seconds at a time missed that ("nobody listens on the bus"), also before Prime asks for anything. The limit is now 30 seconds. What never comes still fails.
- **The text is kept from now on.** Any failure of the two closed-loop tests writes its full text, every local value and the machine's load to a file in `/tmp/orion-test-failures-<uid>` (or `ORION_TEST_FAILURES_DIR`), and names the file.

| The restart test, once in each process | Passed | Failed |
|---|---|---|
| A new process each time, 12 at once on 6 cores (up to 4 times slower) | 248 | 0 |
| A forked process each time, no freezes, or freezes of up to 0.4 s or 1.5 s | 591 | 0 |
| The same, freezes of up to 4 s, limit 5 s (before) | 23 | 4 |
| The same, freezes of up to 4 s, limit 30 s (now) | 83 | 0 |
| The same, freezes of up to 1.5 s, limit 30 s (now) | 53 | 0 |

No run failed at the restart or after it. These runs were made before the services were loaded anew for each test. The table leaves out the failures of one batch after 18:18:20 UTC: that batch filled this machine's root disk (see "Risks"), and those failures are the full disk's.

Another session slowed the database instead, after the fix: 7 of 7 passed with delays of up to 0.6 s, and 0 of 3 with delays of up to 2.5 s. Those three stop before the restart, because the explorers' findings were not read. That limit of the test stays.

It is also not the only test of a restart. This one restarts orion-mind. `test_killed_in_a_call_it_goes_on_and_does_not_start_again` in orion-durable-runs kills a run inside a model call and goes on with it; its file passed ten times in a row.

**Question 2.** This branch did edit `orion/sentience_striving_program/instruments.yaml` (bf51bca59f). The same edit reached main through PR #5898 (bcc7075ffe), so it is not in the diff any more and not in the list above. The list missed other files that are in the diff. It is complete now.

**Question 3.** Both day-letter lines and the refused line stay as they are.

## Meeting PR #5916 and PR #5920

Both are in main now and are merged into this branch. Their switches are `EXPLORER_WORDS_ENABLED`, `UNDERSTANDING_FINDINGS_ENABLED` and `UNDERSTANDING_REPLY_OUTCOMES_ENABLED`, all `false`. No function reads one of them together with a switch of this branch. An investigation still reads its records in the short labels Prime's own page uses, also when `EXPLORER_WORDS_ENABLED` is on. The fuller words of PR #5916 are not used for it.

## Meeting PR #5923

Main now also has the reactions and the joined feeling, behind their own switches, all `false`. One import list in `orion/prime/agenda.py` conflicted, and both sides' names are kept. A finding that comes from a reverie about the same thread is no second source for that thread ("own echo"). An investigation's or a review's answer never counts as support either, so the two rules do not touch. Neither side reads the other's switches.

## Review findings fixed

There were two reviews by subagents. The first found nine problems. All are fixed, each with a test. The second review found that four of those tests passed without one of the lines they were for. They now fail when that line is removed:

- Finding: "what would make it false" and the question for curiosity could cite a record that was not opened.
  - Fix: all text goes through the same check, also in lower case, and an option that was only offered is refused.
- Finding: the step that should break the claim was mostly offered the findings' own records.
  - Fix: each finding gets its turn, every second option lies outside the findings, and only those count as a test of the claim.
- Finding: with more than 20 open requests orion-mind would never hear any end.
  - Fix: it asks in parts of 20.
- Finding: the explorer's record could stay "running" for ever after a lost reply.
  - Fix: it is closed by the request's id, and the end is not told until it is closed or 25 hours have passed.
- Finding: a share of 1 to 3 calls accepted a run that could never start.
  - Fix: refused with the reason.
- Finding: a counter that broke in the middle was no wait, and could lose a good reply.
  - Fix: before the call it is a wait; after it the reply is kept and the sweeper settles the bill.
- Finding: one end could wake Prime twice when older ends filled the list.
  - Fix: the thread that woke Prime is shown first.
- Finding: a late request started a run nobody heard.
  - Fix: a request older than 4 minutes is refused.
- Finding: a finished review made investigations look recently done to the body.
  - Fix: each kind looks at its own last end.

The second review found seven more. The six about code or text are fixed, and the seventh is documented. The line that carries each fix was taken out once, and a test failed:

- Finding: the day record said "I asked for one of my threads to be investigated" for work that never started.
  - Fix: the line needs a stored row. A thought's note now says when no answer came that the run started, and the act of the work says later whether it ran. When no worker listens, that is a plain refusal.
- Finding: an explorer that hangs kept every end in the same read from Prime, also after 25 hours.
  - Fix: the row is closed in a task of its own. A read waits 1 s for it at most, and after 25 hours not at all.
- Finding: "...", "N/A" and the prompt's own template were accepted as answers.
  - Fix: a claim, what would make it false, and a reason must be a sentence that is not in the template. Such lines among "still open" and the question for curiosity are left out. No list of words is used.
- Finding: a record whose own words hold "R33" made a good answer unusable.
  - Fix: one pass over what the model wrote. A quote that code made earlier is left alone.
- Finding: this report and the README described the lane rule wrongly.
  - Fix: both texts now say what the code does.
- Finding: a refusal was told twice in the next frame.
  - Fix: it counts as seen when the thought that asked is told.
- Finding: a paused run never ends.
  - Not changed: a pause has no end for any kind of run, and no result can be stored while it lasts. The README tells operators what to do, and the report of the run says "an operator paused it".

Known limits: an answer of one word is not taken as a sentence. A model that writes a name such as "DeepSeek R1" in its own words still has it read as record 1.

Not changed: a text that says "record 9" in place of "R9" is not caught. A pattern for it would also catch "a record 3 days older".

## Restart required

```bash
git pull   # in the primary checkout on athena, after Juniper's yes. Consumers of the new workflow name first: orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch; then orion-gpu-pool, orion-llm-gateway, orion-explorer, orion-cortex-exec, orion-prediction, orion-durable-runs; orion-mind last. orion-gpu-pool and orion-llm-gateway carry every model call, also Juniper's chat: they are new on this list and are needed only before a switch goes on
```

If orion-durable-runs restarts before orion-sql-writer, nothing breaks while the switches are off: no run of the new kind can be made. With a switch on, the old sql-writer refuses the state events of such a run and puts them in `bus_fallback_log`. It does not try them again. The run itself goes on and Prime hears its end, because that comes from orion-durable-runs' own table. Only the row in `substrate_durable_run_state` is missing. No check stops a wrong order. The switches are the guard, so turn them on after all restarts.

## Risks / concerns

- Severity: medium
  - Concern: nobody has seen a local model do either job. It may defend every claim, or give no usable answer.
  - Mitigation: both kinds are off. An unusable answer ends the run with its reason. Run the live eval first.
- Severity: low
  - Concern: a thought that begins while a call runs does not stop that call (issue #5789).
  - Mitigation: the call never runs on chat's card, where Orion's thoughts and Juniper's turns run. Prime's state is asked before every call.
- Severity: low
  - Concern: with a switch on and an old orion-llm-gateway, the calls would go to route `quick` at system priority. No check stops that.
  - Mitigation: the switches are the guard. Turn them on after all restarts.
- Severity: low, and over
  - Concern: repeating the end-to-end test filled the root disk of athena on 2026-12-25 from about 18:18:50 UTC, for some minutes at most. Throwaway Postgres servers kept too much write-ahead log. `/var/log/syslog` lost lines. No other loss was found in the journal, and live Postgres is on another disk.
  - Mitigation: the servers and their data are gone, and the disk has as much room as before. The later repeats capped the log and stopped below 12 GB free.
- Severity: low
  - Concern: the hand-written review cases may be easier than real findings (issue #5594).
  - Mitigation: none here.

## PR link

PR #5927. Opened as a draft with Juniper's yes of 2026-12-25 to one draft for each finished part. She merges, deploys and switches on.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
