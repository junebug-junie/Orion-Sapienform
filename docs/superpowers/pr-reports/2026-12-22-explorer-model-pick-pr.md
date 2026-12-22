## Why this exists

Between Prime's thoughts, explorers follow links in Orion's records. When several next steps are equally good, code takes the first one in alphabetical order, which says nothing about which one is worth reading. The design lets a small model choose there, inside a fixed number of model calls a day. The counter for those calls has been live since PR #5667, but no program used it, and it had one hole: a call held for more than 24 hours stopped counting. This pull request fixes the hole and builds the first caller (`services/orion-durable-runs/app/exploration_pick.py`).

## The broader arc

This is part of step 7b of Orion's persistent presence and mesh cognition epic (issue #5159). The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. It wants Orion to look into things between Prime's thoughts, without slowing Juniper's chat. In its build table, row 7b starts with explorer model picks: 80 a day, counted in band 2. Investigators and replicant review come after.

## What came before

- PR #5254 built the explorers, with code choosing every step. This adds a model at the ties only.
- PR #5316 let what explorers find reach Prime. This does not change that path.
- PR #5552 built the shared counter of 600 model calls a day. This is its first caller.
- PR #5581 added the guard a caller must use, and the cleanup as a library. The pick uses that guard.
- PR #5667 scheduled the cleanup and stored refusals per piece of work. This adds a maximum hold to that cleanup.

## Related tickets

- The model-call counter needs real callers, a scheduled cleanup and a live proof. This adds the first caller. The live proof is still open, so the ticket stays open: part of issue #5619.
- A model call held longer than 24 hours stopped counting against the daily limits. The code for all three parts is here. The ticket stays open until the migration and the view are applied live: part of issue #5676.
- Orion should be able to read which model calls were refused. That view is already applied live. This adds it to the check that proves Orion can still read it: part of issue #5620.
- A model may be asked only while Prime is `gathering`, which almost never lasts, so picks would hardly ever run. Juniper decides: issue #5707.
- Anyone on the network can call the write endpoints of `orion-durable-runs`, and this adds one more: issue #5708.
- Nobody has said how to tell whether the model picks better than code: issue #5709.
- Three of four ties cannot be shown to a model, because the records have no words: issue #5717.
- The parent epic: issue #5159.

## What this changes

- **Nothing visible at first.** `MODEL_CALL_EXPLORATION_SHARE` stays 0. At 0 no model is asked, and code picks as it does today.
- Once Juniper raises the share, and only while Prime's activation is `gathering`, a small model may choose between tied next steps, or stop the look. It sees at most 8 options that code lists, and it answers with a number. It cannot name anything else.
- Each asked step stores what the model was shown, what code would have taken, what the model took, and why there was no answer. So anyone can later compare the two.
- A model call that is held counts against the day however long it is held. One that was never sent goes back after 24 hours.
- A program that reserves a call must say which piece of work it is for, or the call is refused.

## What this does not do

- It does not turn the picks on. Raising the share is Juniper's call.
- It does not show that a model picks better than code. The stored steps make that comparison possible later.
- **Raising the share alone would change almost nothing.** `gathering` was on for 84 seconds in all between 2026-12-16 and 2026-12-22 (issue #5707).
- It does not build investigators or replicant review.
- **The pick has never met the real cortex or the GPU pool.** Tests use a stand-in for that call. That it runs on the background worker, and that its 30 s wait for a seat reaches the gateway, is read from code and settings: UNVERIFIED on the running system.
- Nothing here is applied or deployed.

**For Juniper:**

1. **May picks also run while Prime is at rest?** The design says no model calls then. I recommend yes, with a strained body still refused by name. A replay of 6 days of looks gives about 19 picks a day with it, and 0.2 without it (issue #5707). The check on a strained body does not exist yet and must come with it.
2. **Is tier 2 right for these picks?** The tier says how the body ranks this want against others. Tier 2 is the design's proposal, and a new family's tier is hers to set. I recommend keeping it.
3. **Is one pull request of 42 files fine?** The house rule asks past about 20. I recommend one, because she asked for both parts in one, and 8 of the files are tests or test setup.

## Summary

- New `POST /exploration/pick` on `orion-durable-runs`. In order: the pace, the counter, a bid in the body's market, a second read of Prime's activation, one cortex call. A no at any step carries its reason, and code's step stands.
- `orion-explorer` asks only on a tie, only while Prime is `gathering`, only with 150 s of the look left, and not for 5 minutes after a refusal.
- Picks are spread over the day: at a share of 80, one at most every 18 minutes. A restart starts that wait again, so it cannot release a burst.
- New verb `explore_next_step` and new body family `explore.step` (tier 2, background, binding).
- "Counts today" changes in the code, in Orion's view and in an index together (migration v4). The sweeper gives back an unsent planned call after 24 hours, with the reason `held_too_long`.
- The live read check now covers `orion_scope.model_call_budget_refusal`.

Two choices to check:

- **Route `quick_background`, not `agent`.** The agent route runs at system priority. The design wants exploration at background priority.
- **`hunger_from: want_opened`.** A pick closes no act. With the default clock every bid could rank 0. That happened to `hub.retro_commentary`: `want_ledger` holds 370 bids in a row deferred as `capacity_reserved`, from 11-22 23:42 to 11-24 05:03 UTC. Here the clock starts at the last pick that ran.

## Outcome moved

- Failure mode closed: a call held past 24 hours can no longer slip out of the 600-a-day limit, the band limits or the exploration share.
- The counter has its first caller. No live number has moved, because the share is 0.

## Current architecture

`orion-explorer` called no model. Ties fell to alphabetical order (`orion/exploration/trail.py`). `orion-durable-runs` ran the counter's cleanup, but nothing reserved a call. "Used today" was counted from the reservation time only.

## Architecture touched

`orion-durable-runs` (new endpoint, sweeper rule), `orion-explorer` (asks at a tie), the counter library, `orion-cortex-exec` (new verb, no chat stance for it), the body economy config, and one of Orion's read views. `orion-mind` only imports a query that moved to a shared file.

## Files changed

- `services/orion-durable-runs/app/exploration_pick.py`: the pick, from pace to settlement
- `orion/exploration/rules.py`: the one activation in which a model may be asked, used by both services
- `services/orion-durable-runs/app/prime_presence.py`: reads Prime's activation for the pick
- `services/orion-durable-runs/app/main.py`, `app/runner.py`: the endpoint, `/health`, and a cortex call that returns the whole reply
- `services/orion-durable-runs/app/call_budget_sweeper.py`: reports calls held too long
- `services/orion-durable-runs/.env_example`, `README.md`: comment and description
- `services/orion-explorer/app/coordinator.py`: asks at a tie, stores the answer, handles later directions
- `services/orion-explorer/app/main.py`, `app/readers.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: the client, the labels, the address
- `orion/exploration/trail.py`, `direction.py`: list all equally good next steps
- `orion/exploration/labels.py`, `services/orion-mind/app/process_reads.py`: one shared query for a record's words
- `orion/exploration/call_budget.py`: the new counting rule, the maximum hold, the check on `caller_ref`
- `orion/schemas/exploration.py`, `orion/schemas/registry.py`: the request, the answer and the stored pick
- `orion/cognition/verbs/explore_next_step.yaml`, `orion/cognition/prompts/explore_next_step.j2`: the verb and its prompt
- `services/orion-cortex-exec/app/executor.py`: the verb builds no chat stance
- `config/physiology/families.yaml`, `contract.yaml`, `orion/physiology/binding.py`: the family and its binding bidder
- `config/integration/organs.yaml`, `postgres_table_writers.yaml`: the registries
- `services/orion-sql-db/manual_migration_model_call_budget_v4.sql`: the index
- `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`: the same counting rule in Orion's view
- `scripts/check_orion_readonly_blind_live.py`: also checks the refusal view
- Tests: `test_model_pick.py` and `test_exploration_pick.py` are new; `test_call_budget.py`, `test_call_budget_sweeper.py`, `test_verb_text.py`, `test_turn_latency_l1_l3.py`, `test_want_opened_hunger.py` and the explorer's `conftest.py` changed

## Schema / bus / API changes

- Added: `POST /exploration/pick`; `ExplorationPickRequestV1` and `ExplorationPickAnswerV1` (HTTP only); an optional `pick` on `ExplorationStepV1`; index `idx_model_call_budget_event_consumed_at`
- Removed: none
- Renamed: none
- Behavior changed: a held call always counts; a sent call counts for 24 hours from the later of its reservation and its settlement; `refunded_24h` in the view counts by the time the call went back; reserving without a `<kind>:<id>` name raises
- Compatibility notes: no bus channel changes. An `orion-explorer` that is newer than `orion-durable-runs` gets a 404, stores a refusal and keeps code's step.

## Env/config changes

- Added keys: `EXPLORER_PICK_URL` (`orion-explorer`)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, and `python3 scripts/sync_local_env_from_example.py --check` exits 0
- skipped keys requiring operator action: none

## Tests run

On 2026-12-22, against a throwaway Postgres:

```text
Before Orion's second round, at 30109ec222:
services/orion-explorer/tests (whole folder)          123 passed
services/orion-durable-runs/tests (whole folder)      1834 passed, 3 skipped
orion/physiology/tests, orion/exploration, no Postgres 588 passed, 1 skipped
After Orion's second round and a merge of main, without Postgres:
test_exploration_pick.py, test_verb_text.py            37 passed, 1 skipped
orion/physiology/tests, orion/exploration             588 passed, 1 skipped
services/orion-explorer/tests                          13 passed, 111 skipped (they need Postgres; CI runs them)
After Orion's third round (refusals by reason in the explorer's /health) and a second merge of main: see CI on this pull request
Earlier in this branch:
orion/exploration and orion/schemas, no Postgres      297 passed, 1 skipped
orion-cortex-exec tests/test_turn_latency_l1_l3.py    26 passed
Before the review fixes: orion-mind 659 passed, orion/self_monitor 207 passed, call budget with Postgres 101 passed
```

- No other `orion-cortex-exec` test was run.
- With the old sources and the new tests, 12 cases fail. With the fixes they pass.

```text
check_cortex_routing, check_verb_physiology, check_body_economy_contract,
check_integration_seam, check_chat_route_poachers     green on the final code
all 58 steps of orion-static-gates.yml, before the review fixes:
  56 green
  1 red, fixed in ebbc87b3dd (table-writer registry)
  1 not runnable on this machine (Hub frontend tests; no Hub file changed)
```

The 58 steps were not all run again after the review fixes. CI does that.

## Evals run

```text
Replay of the bid on 714 live physiology rows, before the last fixes: funded on all 714.
That replay misled: its one made-up act gave the bid a cost. Without one, the market priced a pick as a whole hour of the lane.
The bid now states its own cost, 60 s. Live read, last 7 days, 4993 rows: the fast lane peaked at 21% of its line, so a 60 s bid would fit in all of them.
```

There is no eval of the model's choices yet. The stored `code_took` and `model_took` are what one would read.

## Docker/build/smoke checks

```text
Not run. No image was built for this branch.
```

## Review findings fixed

The code review skill ran in a subagent at high effort. It made nine findings. All were handled in commit 98e4de4fa7, and the evidence is the test runs above.

- Finding: each pick built Orion's full chat stance.
  - Fix: the request skips it, and the verb is in cortex-exec's skip list.
  - Evidence: `test_verb_text.py`, `test_turn_latency_l1_l3.py`
- Finding: connecting to Postgres blocked the whole service. The reviewer saw a stall of 10.15 s.
  - Fix: it runs in a thread.
  - Evidence: `test_exploration_pick.py`
- Finding: a request that no worker received was counted as used.
  - Fix: its place goes back. When a worker may have taken it, it is still counted.
  - Evidence: `test_exploration_pick.py`
- Finding: the model could end a look without seeing every tied option.
  - Fix: the look goes on with the first option it was not shown, and the step says so.
  - Evidence: `test_model_pick.py`
- Finding: after a stop, the look could ask for the options just turned down.
  - Fix: they are skipped for that look, unless one of Prime's answers names them.
  - Evidence: `test_model_pick.py`
- Finding: a direction in force silently undid the model's choice after a restart.
  - Fix: the choice stands if the direction allows it. If not, the step says why.
  - Evidence: `test_model_pick.py`
- Finding: labels were read on every tie, even at a share of 0.
  - Fix: a refusal stops the asking for 5 minutes. The query itself is unchanged: its two memory tables hold 2149 and 2884 rows.
  - Evidence: `test_model_pick.py`
- Finding: picks ran on the cortex worker that answers Juniper.
  - Fix: they are sent to the background worker.
  - Evidence: `test_verb_text.py` for the request. The routing itself is UNVERIFIED live.
- Finding: a request cancelled while it reserved left its place held.
  - Fix: it is settled.
  - Evidence: `test_exploration_pick.py`

Found while answering Orion's review of this pull request. A second code review, of that commit only, found no defect in these three. Taking each fix out makes at least two tests fail.

- Finding: a pick could run while Prime was at rest or thinking. The design allows neither.
  - Fix: the explorer reads Prime's activation just before it asks, and asks only while it is `gathering`.
  - Evidence: `test_no_model_is_asked_at_rest_or_while_prime_thinks`
- Finding: a pick could run on a full lane (`queued_at_pool`). The design admits no model work there.
  - Fix: only a funded bid runs.
  - Evidence: `test_exploration_pick.py`, with the real market at 3590 of 3600 s
- Finding: the bid had no cost of its own, so the market priced it as a whole hour of the lane, for ever.
  - Fix: the bid states the verb's 60 s limit.
  - Evidence: the same test, at 600 and 3500 of 3600 s

That second code review found two small gaps:

- Finding: activation was read once, before the counter and the bid. A thought could begin in those seconds, and the call would still start.
  - Fix: `orion-durable-runs` reads it again just before it sends the call. If Prime is no longer `gathering`, the place goes back and code's step stands.
  - Evidence: `test_a_thought_that_begins_while_the_pick_is_admitted_stops_the_call`, which fails without the fix
  - **Still open:** the wait for a seat, up to 30 s, comes after that read. A thought that begins in it does not stop the call.
- Finding: "a full lane is a no" was said too broadly. The market reads use over an hour, not the live queue, so a stuck queue on a quiet lane does not stop a pick.
  - Fix: the comments and the README say so. Reading the live queue is the lane rule that issue #5619 lists before the share goes above 0.

Found in Orion's second round:

- Finding: the bid was filed under the verb `look`, so Orion could not tell picks from their other looks in `want_ledger`.
  - Fix: the verb is `explore_next_step`.
  - Evidence: `test_a_pick_is_counted_once_and_the_next_one_waits_its_turn`
- Finding: a look whose start has no words read the words again at every tie.
  - Fix: it reads them once for each look. If picks run at rest, that is about 200 reads a day at a share of 0, down from about 590.
  - Evidence: `test_a_start_without_words_is_read_once_in_a_look` (needs Postgres, so it ran in CI only)
- Accepted: a thought may begin while a pick waits for its seat. Prime's thoughts bid on the `chat` lane and a pick on the `fast` lane. The overlap can be read from `model_call_budget_event` and `prime_presence_event`.

## Restart required

Each step needs Juniper's yes. No database step comes before the pull.

1. Merge.
2. Pull on the primary checkout. **The pull is the deploy, and it is a wide one.** It applies migration v4 (`services/orion-sql-db/manual_migration_model_call_budget_v4.sql`) by itself, before any service is rebuilt. The planner lists 18 services, mostly because shared schema and body files changed: `orion-actions`, `orion-cortex-exec`, `orion-cortex-orch`, `orion-dream`, `orion-durable-runs`, `orion-embodiment`, `orion-explorer`, `orion-hardware-watch`, `orion-harness-governor`, `orion-hub`, `orion-llm-gateway`, `orion-memory-consolidation`, `orion-mind`, `orion-prediction`, `orion-self-experiments`, `orion-sql-writer`, `orion-thought` and `orion-topic-foundry`. Restarting Hub cuts off any chat reply in progress.
3. Apply Orion's view again, from a worktree that matches `origin/main`. The view's rule for "counts today" changes with the code:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql
```

4. Check `/health` on `orion-durable-runs`: `exploration_pick` shows a share of 0. On `orion-explorer`, `model_picks` counts refusals only, and `refused_by_reason` splits them.

Checked on 2026-12-22: `scripts/apply_post_pull_migrations.py --dry-run` answers "would apply" for migration v4, and the planner still lists the same 18 services after `main` was merged in. The pull itself, the view step and the `/health` check have not been run.

**Before the share goes above 0:** the answer on issue #5707, one live call that shows the seat wait reaches the gateway, the live lane rule and then the live proof in issue #5619.

## Risks / concerns

- Severity: medium
  - Concern: the pick has not run against real cortex.
  - Mitigation: the share is 0. A failure at any step keeps code's step.
- Severity: low
  - Concern: `POST /exploration/pick` has no login, like `/physiology/bid` on the same service.
  - Mitigation: the pace and the daily share limit what a misuse could cost. The whole service needs a fix: issue #5708.
- Severity: low
  - Concern: PR #5689 changed the same `orion-durable-runs` files. It is merged, and this branch now contains it without conflicts.
  - Mitigation: none needed. Its own migration, `services/orion-sql-db/manual_migration_experience_use_citing_act_v1.sql`, went live on 2026-12-22 at 22:04 UTC.
- Severity: low
  - Concern: `model_call_budget_event` has no cleanup. It can grow by up to 600 rows a day once callers run.
  - Mitigation: none here. It is empty of real calls today.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5703
