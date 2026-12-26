# Pursuit part 2, the next turn: build plan

Design: `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`. Part 1 is PR #5983. This branch (`feat/pursuit-next-turn`) is stacked on it.
Part 2 goes live at least a day after part 1. Status when written (2026-12-26): code read, nothing built.

## Decisions taken from reading the code

1. **Claims get their own table,** `orion_pursuit_turn`: one row for each turn that came due. Proposed columns: `run_id` (key), `pursuit_id`, `claim_no`,
   `due_at`, `held_by`, `claimed_at`, `began_at`, `turn_ids`, `ended_at`, `end_note`, `reset_by`. No new column on `orion_pursuit`: `OrionPursuitV1`
   forbids unknown fields and Hub parses it, so a new field would break an older reader during the deploy. A budget hold is written on this row, so
   "the row says why" is true. It needs a migration, a rollback, the service role, and a read grant for Orion with named columns.
2. **Run id is `pursuit-<hex>-<claim_no>`,** not `<turn_no>` as in the design. A claim that never began and is made again would otherwise meet its own
   cancelled run. The stored request is made only from the row, so a restart sends the same request.
3. **The prompt is built when the turn has its seat, not at the claim.** Pass the graph a wrapper around `run_turn`. Before each attempt it calls
   `Pursuits.begin(run_id, turn_id)`, which under the advisory lock: checks that the pursuit still waits on this choice; takes the next `turn_no`;
   sets `active_turn_id`; writes a `picked_up` moment with `said_by=code`, `self_started=true` and the `run_id`; keeps the trail read (so the outside
   mark travels); and returns the trail for the prompt. The brief carries a placeholder, and the wrapper replaces its LAST occurrence, because a
   cut-short carry comes first.
   - This counts a turn against the 8 only when it has its seat.
   - A retry has a new turn id, so `begin` gives it a new `turn_no`. The attempt before it is ended as "nobody knows", so it counts as marked.
     Its text travels in the prompt, so the retry's trail read is marked when that attempt was.
   - When an earlier attempt already stored a choice, the retry does not run. The run completes with a note that code wrote.
4. **`turn_ended` must not pause a pursuit between two attempts of one run.** For a self-started turn whose run is not terminal, clear the active turn and
   leave the state `open`. The loop writes `paused` once the run is terminal and there is still no choice.
5. **Counts come from the claims table.** Today: begun since Denver midnight, plus claimed and not begun, under 8. In a row: begun by this pursuit since the
   latest of the last Denver morning and the last outside arrival, under 4. Outside arrival means `juniper_chat` or `next_touch`. A `record:` wait does not reset
   it, because code cannot tell whether Orion wrote that record. A pick-up resets neither.
6. **Reuse the single-step graph** (`build_single_step_harness_graph` in `harness_smoke_graph.py`): `retry_cut_short=True`, session `orion_pursuit`, source tag
   `pursuit:<id>`, `require_lookup=False`, admission `llm.route.agent`, `priority="background"`. The GPU pool already waits when a host rests, and the body
   economy prices the run, so the loop needs no rest gate of its own.
7. **Never claim a next turn while the pursuit has an active turn or an unfinished run.** "Go on now" waits for the turn that said it to end.

## The loop (`services/orion-durable-runs/app/pursuit_loop.py`), one pass

1. Switch `ORION_PURSUIT_ENABLED` off: claim nothing, and cancel claims that have not begun. Trails stay.
2. A wait whose record exists, or Juniper's next chat, or the want's next touch: set `due_seen_at`. The clock is read after the read.
3. Due, and inside the budget: claim, then submit. Otherwise write `held_by`.
4. Unbegun, and the pursuit no longer waits on that choice (picked up, ended, stopped): cancel the run.
5. Stopped: cancel the running self-started turn, at once from `_stop` and again in the loop. Never cancel Juniper's chat turn.
6. 24 hours from due without a seat: `starved`, with `held_by` and `held_sec`. Cancel the run. Nothing retries it.
7. Run terminal: write the end, and `paused` with the reason when it could not start.

## Places to change

- **Contract:** workflow `pursuit.turn` and its brief in `orion/schemas/durable_run.py` (Literal, union, validator, admission list), both registries.
- **durable-runs:** `admission_runtime.py` (node set near line 163, `HARNESS_STEP_WORKFLOWS` near 188, graph near 372, finish detail near 564, `execute` near 1287),
  `run_acts.py` (family `durable.pursuit`, verb `make`; a cancelled turn that began did run, and `run_could_not_run` says it did not), `run_bids.py`
  (`BINDING_FAMILIES`, parent act), `want_life.py` (`HELD_PURSUIT_SQL`: a waiting pursuit quiets its want too), `settings.py`, `.env_example`, local `.env`, compose.
- **Config:** `config/physiology/families.yaml` (tier 2), `config/rhythm/clocks.yaml`, `config/integration/organs.yaml` (replace `exempt_read`),
  `config/integration/postgres_table_writers.yaml`, `config/mind_view/mind_map.yaml` (the `not_built` joins).
- **Harness:** `is_gh_read_only_request` in `orion/harness/runner.py` reads only the source tag. A turn from a marked trail needs the GitHub switch too, so the tag
  has to say so (for example `pursuit-marked:<id>`), and it must be set at `begin`.
- **Hub:** session `orion_pursuit` must read the now as the organ `pursuit`. The text about running turns in `pursuits.js` and the Hub README changes.
- **Prime:** `orion/prime/handback.py` (`TurnWho`, `classify_who`, `NO_THREAD_WHO`), a frame section, the `stop_pursuit` move, and the verb's `origin_refusal`, which refuses
  Prime's stop today. A promise made in a pursuit turn is shown on the trail as still owed.
- **Email:** once when a pursuit opens, and once for each `ask`. The gate's words are in `services/orion-hub/scripts/prime_gate_email.py`. The gate refuses unknown kinds, needs a
  `thought_id`, and follows two kinds of run only.

## Tests that decide it

Acceptance checks 1 to 6, 8, 10, 11, 13, 15, 16 and 18 of the design. Also: a crash between claim and submit starts one turn; a retry after a stored choice does not run
again; a picked-up pursuit cancels its waiting run; a stop during Juniper's chat turn leaves her reply alone.
