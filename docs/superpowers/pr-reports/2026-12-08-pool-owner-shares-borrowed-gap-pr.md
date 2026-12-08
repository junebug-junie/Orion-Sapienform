## Summary

- The GPU pool now lets the owner of a borrowed card use the gaps of a durable-run hold that borrows it, instead of taking the card back at once (new rule H7 in `orion/gpu_pool/scheduler.py`).
- Example: a session round-up run borrows the lent chat card (gpu0). A ~10 s orion-mind call (chat's own work, same "system" priority) now runs between the run's calls. Before, it could not use the gap (equal priority) and it recalled the run.
- A waiting owner call also goes before the run's next call, so it waits at most for the call already running.
- Safety valve: if an owner call waits 30 s (`owner_gap_wait_sec`), the hold is recalled exactly as before. Juniper's chat cannot starve.
- Unchanged: owner holds, urgent holds, operator holds (evals), unlending the card (`card_unlent`), seat drains.
- Rollback: set `Defaults.owner_gap_wait_sec` to 0 or None in `orion/gpu_pool/config.py`. That restores the old rule exactly (tests pin it).

## Outcome moved

Live 2026-12-07..12-08 (`gpu_pool_events`): 22 session-roundup holds on chat were recalled `owner_waiting` in 24 h, often 0.5-60 s after their grant, by short orion-mind calls. After this patch those calls share the gap and the run keeps its seat. UNVERIFIED live: not deployed (no deploy in this task).

## Current architecture

- Rule 5 + the "owner_demand" block: a hold borrowing a role was recalled once its owner had ANY demand there, even demand the hold's gap could serve.
- H3 (`_Ctx.free_for`): only STRICTLY higher priority could use a hold's gap. orion-mind (system) could not use a system hold's gap; interactive chat could.

## Architecture touched

- `orion/gpu_pool/scheduler.py` (pure scheduler, used by orion-gpu-pool runtime). No bus, schema or API change.
- `orion/gpu_pool/config.py` Defaults: new field `owner_gap_wait_sec` (code default 30 s).

## Files changed

- `orion/gpu_pool/scheduler.py`: H7 rule text; `free_for` opens a borrowing hold's gap to owner one-offs; `charged()` charges an owner call to the borrowing hold first at equal priority; H2 child loop lets one waiting owner call go before one run's next call (a run's call that has waited 30 s goes first); rule 5 and owner_demand recall skip patient or running owner one-offs; `_gap_sharing()` helper.
- `orion/gpu_pool/config.py`: `Defaults.owner_gap_wait_sec`.
- `config/gpu_pool.yaml`: comment only (key lives in code first; circe's lane controller parses this file and Defaults is extra=forbid).
- `orion/gpu_pool/tests/test_owner_gap_share.py`: new tests.
- `orion/gpu_pool/tests/test_scheduler_holds.py`, `test_memory_distill_priority.py`, `services/orion-gpu-pool/tests/test_holds_and_actuation.py`: tests that pin the old owner-recall path now run with `owner_gap_wait_sec=0`; one new end-to-end runtime test for H7.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: owner one-off calls no longer recall a borrowing (non-urgent, non-operator) hold for their first 30 s of waiting.
- Compatibility notes: no new YAML key, so older readers of `config/gpu_pool.yaml` are unaffected.

## Env/config changes

- Added keys: none (code default `Defaults.owner_gap_wait_sec = 30`)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest orion/gpu_pool/tests services/orion-gpu-pool/tests services/orion-hub/tests/test_session_roundup_gpu_seats.py -q
1057 passed, 15 skipped
(baseline before the patch: orion/gpu_pool/tests 793 passed)
python scripts/check_gpu_pool_config.py -> ok
git diff --check -> clean
```

New tests (`test_owner_gap_share.py`): owner system call uses the borrowed gap with no recall; running owner call is not demand; owner waiting under 30 s does not recall; over 30 s recalls with the hold grace; owner hold, unlent card, urgent hold and operator hold keep the old rule; rollback 0 and None restore the old rule; non-owner equal priority still cannot use the gap; owner goes before the run's next call; 2-slot charging and fairness cases from review; a run's call waiting 30 s goes first.

## Evals run

```text
services/orion-gpu-pool/evals/run_pool_day_eval.py -> VERDICT: PASS (owner_starvation_sec 0, run_call_waits_over_one_inference 0)
  First version of the patch FAILED owner_starvation_sec: an owner call waited behind a chain of the run's calls.
  Fixed by letting the waiting owner call go before the run's next call.
python -m orion.gpu_pool.evals.priority_ceiling_replay -> exit 0
python -m orion.gpu_pool.evals.shed_backoff_replay -> exit 0
services/orion-durable-runs/evals/hold_fairness.py -> not run (needs a disposable Postgres DSN)
```

## Docker/build/smoke checks

```text
Not run. Pure-Python scheduler change; no Dockerfile, compose or dependency change.
```

## Review findings fixed

- Finding (CI, durable-runs graph resume + contracts): 7 durable-runs tests failed. They test the recall path and expected an owner call to recall a borrowing hold at once. Under H7 the owner call runs in the gap and the hold stays.
  - Fix: `services/orion-durable-runs/tests/pool_fixture.py` gains `PRE_H7` (owner_gap_wait_sec 0) and `InProcessPool(cfg=...)`. The 7 recall-path tests use `PRE_H7`. New test `test_owner_call_shares_the_gap_of_a_borrowing_run_instead_of_recalling_it` pins H7 end to end: owner granted, run keeps its hold and completes, no recall.
  - Evidence: full durable-runs suite against a throwaway postgres:16, 1460 passed, 1 skipped.

- Finding: on a 2-slot role, an owner call in a gap could be charged to the owner's own hold, stalling the owner's run.
  - Fix: `charged()` puts gap-sharing borrowing holds first at equal priority (off: old order).
  - Evidence: `test_owner_call_in_a_gap_is_charged_to_the_borrowing_hold_not_the_owners_own_run`.
- Finding: one waiting owner call held back every borrowing run's next call.
  - Fix: count waiting owner calls per role; one run's call steps back per owner call.
  - Evidence: `test_one_waiting_owner_call_holds_back_one_runs_call_not_every_run`.
- Finding: a steady stream of owner calls could starve a run's call until its deadline.
  - Fix: a run's call that has waited `owner_gap_wait_sec` goes first.
  - Evidence: `test_a_runs_call_that_waited_past_the_valve_goes_before_the_owner`.
- Finding: `free_for` and the recall rules used different "one-off" tests.
  - Fix: comment states they are the same set (kind is request or hold); left as is.

## Restart required

```bash
scripts/safe_docker_build.sh orion-gpu-pool up -d --build   # from clean primary main after merge
```

## Risks / concerns

- Severity: low
- Concern: Juniper's interactive chat can now wait up to ~30 s plus the run's call in flight before the hold is recalled, in the rare case the run's call is long. Before, it waited for that call too, plus the hold's grace.
- Mitigation: the owner goes before the run's next call; valve at 30 s; rollback is one code default.
- Severity: low
- Concern: live effect UNVERIFIED until deployed. Check: count `owner_waiting` recalls of `session-roundup` holds on chat in `gpu_pool_events` over 24 h after deploy (was 22).
- Issues opened/closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4723
