## Why this exists

Something can win Orion's attention and wake them, and then they can do nothing about it. Orion holds it as a concern until it fades. Every act Orion has carried out so far began as a promise in chat, a project step, a project choice or a chore. This gives Orion a way to act on what woke them.

## The broader arc

The design is `docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`. It belongs to the work on Orion choosing their own acts (`docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md`, Step -1), and it builds on the attention winner test, which decides what wakes Prime.

## What came before

- PR #5629 merged the design. This is its build, both halves (C1 and C2).

## Related tickets

- Five choices that belong to Juniper before Orion can carry what woke them: issue #5644. She did not answer them one by one. Her merge of the design and "let's implement" were read as yes to the design's own picks. It stays open for the timing choice below.
- Letting Orion take on threads from their own letters is separate work and is not here: issue #3430.

## What this changes

- Orion can take on something that won their attention. One turn of their own looks into it.
- The reply is put in front of Orion when they write their next daily letter, as something they did.
- Only one of these runs at a time. A second one stays held and is offered again when the first closes.

## What this does not do

- It is not live. Nothing was applied to the database and nothing was deployed.
- It sends no chat message.
- It does not change which wins are picked, offered or held back.
- **When to merge is Juniper's choice.** The attention winner test 2026-12-b runs to about late January. Once this is on main, the next orion-mind rebuild for any reason carries it into the test. T1 (the design's pick): do not merge until the test ends. T2: merge now and restart the test as 2026-12-c.

## Summary

- New adapter for `attention_win:<win id>` concerns, and a one-at-a-time rule in Prime.
- Hub reads the win through a view that holds offered wins only, and stores the reply once in the new table `orion_letter_input`.
- The daily letter's turn shows unused replies. The letter's own transaction marks exactly the ones it was shown.
- Prime's instructions and two refusals now say what is true: a concern Orion can take on is no longer always a chat promise.
- With no stored replies, the letter prompt is byte-identical to today's.

## Outcome moved

A win that wakes Orion can end in a graded act and a line in their letter. Not verified on the running system.

## Current architecture

Prime takes a concern on, Hub submits one `intention.carry` run, and Hub delivers the reply to a chat thread, a project's notes or a chore card. The route `next_letter` was in the contract, and Hub refused it.

## Architecture touched

orion-mind (Prime's loop), orion-hub (intention desk), orion-durable-runs (daily letter graph and store), one new table, one new view.

## Files changed

- `orion/prime/intention_sources/attention_win.py`: the adapter.
- `orion/prime/intention.py`, `services/orion-mind/app/prime_loop.py`: one at a time.
- `orion/prime/thought.py`: what Prime is told about taking a concern on.
- `services/orion-hub/scripts/intention_order.py`: stores the reply.
- `services/orion-durable-runs/app/orion_day_graph.py`, `orion_day_store.py`, `admission_runtime.py`: read, show, mark.
- `orion/orion_day/letter_turn.py`, `whole_self.py`: the letter section, and the refusals in plain words.
- `services/orion-sql-db/manual_migration_orion_letter_input_v1.sql` and two files in `scripts/sql/`: table, view, grants. Mirrored in the two role files.
- `.github/workflows/`: the new tests by name in three workflows. `test_intention_order.py` was in none before.

## Schema / bus / API changes

- Added: `attention_win` in `IntentionSource`; table `orion_letter_input`; view `attention_win_offered`.
- Removed: none. Renamed: none.
- Behavior changed: `POST /api/intention/deliver` accepts `next_letter` and answers `already_delivered`.
- Compatibility notes: an older orion-mind cannot read an `attention_win` entry. See Risks.

Two choices that are not in the design:

- **The run's deadline counts from the order, not from the win. This departs from the design's text** ("a day from `won_at`"). A concern can open long after its win: it waited for a slot, or Prime was off and its clocks stopped. Hub would then refuse an order Prime had just allowed, and the concern's one run would be lost. Project steps already count from the order. Orion can still hold the win for 24 h before taking it on. The cost: a stalled run holds the one-at-a-time place until 25 h after the take-on, which can be later than 25 h after the win.
- **Which letter.** A reply belongs to the letter whose day it was stored in. The letter looks back 3 days at most, takes 8 at most, and shows 4,000 characters of each.

## Env/config changes

None. No key was added, removed or renamed.

## Tests run

All of these ran after the merge of main (12-22) and the column-grant fix, unless a line says otherwise.

```text
orion/prime + orion/orion_day                      all passed (948 by the progress dots; the count line was cut)
services/orion-mind/tests                          664 passed
services/orion-durable-runs/tests                  1535 passed, 285 skipped (no test database)
  the letter graph and store files on Postgres 15   25 passed
tests/test_attention_win_carry_grants_sql.py       3 passed on Postgres 15, run twice
tests/test_d1_role_sql_postgres.py                 34 passed on a fresh Postgres 15 (every role file applied for real)
Hub test_intention_order + test_orion_day_order     79 passed
services/orion-hub/tests (whole)                   6431 passed, 339 skipped (before the column-grant fix, which touches no Hub file)
orion-static-gates.yml, every step but two         56 of 57 passed before the column-grant fix; the one red step
                                                   (Postgres table-writer gate) passes after it: 263 passed
                                                   Not run: the pip install step and the Hub frontend node tests
```

## Evals run

```text
orion/orion_day/evals/run_orion_day_eval.py                    all PASS
orion.prime.evals.run_intention_take_on_replay                 ok
orion/prime/evals/run_prime_frame_eval.py                      PASS on the lines read
services/orion-durable-runs/evals/intention_promise_age_replay.py  ok
```

No eval measures whether these replies make the letters better. That needs live letters.

## Docker/build/smoke checks

```text
No image was built. The SQL ran on a throwaway Postgres 15, twice in a row to show it can run again.
```

## Found while re-running the gates after the merge

- Finding: the design limits orion-durable-runs to `UPDATE (used_by_letter_date)` on `orion_letter_input`. The role file said so, but the generator that role files must equal could not write a column grant. `tests/test_d1_swing1_role_sql.py` was red. An earlier line in this report said the static gates all passed; that run missed it.
- What it would have done live: the deploy gate asked whether the role holds UPDATE on the whole table. A column grant answers no. The gate would have refused to deploy orion-durable-runs after the grant was applied. The live drift check would have reported a missing grant.
- Fix: a new registry key, `update_columns`. The generator writes `GRANT UPDATE (columns)`. The deploy gate asks about each column. The live drift check reads column grants. The registry gate checks the key's shape.
- Evidence: `test_an_update_limited_to_columns_reaches_those_columns_and_no_other` on a real Postgres 15: the role can set the one column, is refused any other, and the gate names a lost column grant. With the gate change taken out, that test and two others go red.
- Live check, read-only as `orion_readonly`: the only column grants in the live database today are 138 SELECT grants to `orion_readonly`. That role is not compared for extra grants, so the wider read flags nothing new. From this branch the drift check reports no extra grants.

## Review findings fixed

Code review ran by hand in a subagent (the review skill was not available to it). It found no way for a held-back win to reach Orion. Four findings, all fixed:

- Finding: an attention win could lose its one run to a Hub refusal, when a pause or a wait for a slot opened the concern late.
  - Fix: the deadline counts from the order (`order_horizon` in `attention_win.py`). The 2.5 h patch for late orders is gone.
  - Evidence: `test_hub_has_room_for_every_order_prime_would_still_allow`, through the real pause and seating code.
- Finding: a re-sent order could move the deadline, and the act could end before its run.
  - Fix: same change. A re-send keeps the first deadline.
  - Evidence: `test_a_late_win_order_runs_and_a_resend_keeps_its_first_deadline`, 21, 23 and 40 h after the win.
- Finding: the letter's context request did not count Orion's replies, so a long day could overflow the chat card.
  - Fix: 10,000 tokens are always reserved (`LETTER_INPUTS_TOKENS`). A day whose record is between about 28,500 and 38,500 tokens can no longer use the chat card.
  - Evidence: `test_the_context_asked_for_holds_a_full_section_of_orions_own_replies`.
- Finding: a reply that is only a PASS would have been stored and graded 1.
  - Fix: Hub answers `failed` and stores nothing. The chat route's second check, for naming an internal signal that is not active now, is left out on purpose: this reply is about a reading that won attention earlier, and that check would refuse honest replies.
  - Evidence: the PASS case in `test_next_letter_stores_nothing_without_a_finished_reply`.

Left as it is: if Hub is unreachable for more than an hour at take-on, the run's deadline can fall after the act's. Project steps have the same edge.

## Restart required

Each step waits for its own yes. Nothing here has run.

```bash
# 1. table, then view and grants, then Orion's read grant
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_orion_letter_input_v1.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-22_grant_services_attention_win_carry.sql
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql
# 2. deploy in this order: orion-hub, orion-durable-runs, orion-mind
```

After the read grant is live, add its file to `GRANT_FILES` in `scripts/check_orion_readonly_blind_live.py`. Before that it would fail the next deploy.

## Risks / concerns

- Severity: medium
- Concern: merging puts this into the running attention winner test at the next orion-mind rebuild.
- Mitigation: Juniper picks T1 or T2 before the merge.

- Severity: medium
- Concern: rolling orion-mind back while `orion:prime:intentions` names an attention win. The older image cannot read the record, starts empty, and overwrites it. Open take-ons of every source then lose their delivery.
- Mitigation: with orion-mind stopped, remove those entries first. It is in `services/orion-mind/README.md`.

- Severity: owed
- Concern: two live proofs. A real win taken on, carried, stored and graded 1. Then the next letter citing it, with `used_by_letter_date` set.
- Mitigation: check both after the deploy (acceptance checks 2 and 3 of the design).
