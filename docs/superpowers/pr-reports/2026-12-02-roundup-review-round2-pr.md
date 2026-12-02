# fix(roundup): Orion's review round 2 on #4134 -- seat count after a cancel, visible GitHub failures, outage-aware draft gate, dated baseline

## Summary

- An overdue round's threads go back to held at once, but its run can still hold a GPU seat until durable-runs sees the cancel (next lease heartbeat, about 15 s) or for ever if the cancel call failed. Hub now keeps counting that seat (`_draining`) until the run is final, so it never starts a round past `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` while the old run still holds a seat. Runs that hold no seat (waiting, paused, between attempts) are not drained. Cap: 1 h.
- A GitHub read that fails at round time is now said in the prompt: the old diff stays, with a Hub line on top naming the failure (per-PR error, empty head, empty diff, reader not ready, whole refresh failed). The prompt also tells Orion to say which gh read failed in its own turn and not to ask about code it could not read.
- The first failed durable-runs call is logged with its error (`session_roundup_durable_unreachable err=...`). After the deploy, Hub logged `durable_back` twice with no cause on record.
- The draft gate's 24 h no-answer wait pauses during a durable-runs outage: it does not end while Hub reports one, and the last outage that ended is added to the wait (Hub `status()` gains `durable_last_outage`).
- Dated pre-change baseline for #4142/#4133: `docs/superpowers/evidence/2026-12-02-roundup-parallel-baseline/README.md`.

## Outcome moved

- Failure mode closed: a 4th round started while a cancelled round's run still held a GPU seat (Orion r2 Q6).
- Failure mode closed: Orion reviewing a stale diff as if it were the PR head after a silent GitHub failure (Orion r2 Q7).
- Failure mode closed: `gh pr ready` allowed by the 24 h wait when no round-up could run (Orion r2 Q5).

## Current architecture

`SessionRoundupLoop._in_flight` counted rounds only from `reading` threads. The overdue path cancelled the run (best effort) and released the threads in the same tick. Diff refresh failures were logged only; the prompt showed the old diff with no note. `_durable_seen(False)` recorded an outage start with no cause. `pr_draft_gate.ready_verdict` allowed ready after 24 h from the thread's creation, whatever Hub's state.

## Architecture touched

- orion-hub round-up loop (`services/orion-hub/scripts/session_roundup_loop.py`), prompt text (`orion/session_threads/core.py`), host hook `scripts/hooks/pr_draft_gate.py`. No bus, schema, or env change.

## Files changed

- `services/orion-hub/scripts/session_roundup_loop.py`: `_draining`, `_check_draining`, `_give_up_drain`, `_cancel_run` returns whether the run is final, stale-diff notes, `_durable_seen(err=)`, `durable_last_outage` on `status()`.
- `orion/session_threads/core.py`: one prompt sentence about failed gh reads.
- `scripts/hooks/pr_draft_gate.py`: `durable_outage(lib)`; `ready_verdict(durable_down_since=, last_outage=)`.
- `services/orion-hub/tests/test_session_roundup_loop.py`, `tests/scripts/test_orion_session_thread_hooks.py`: tests below.
- `docs/superpowers/evidence/2026-12-02-roundup-parallel-baseline/README.md`: baseline and first live rounds.

## Schema / bus / API changes

- Added: `durable_last_outage` ({since, back} or null) on `GET /api/debug/session-threads` (debug surface, additive).
- Removed: none. Renamed: none.
- Behavior changed: as in Summary.
- Compatibility notes: the gate treats a Hub without the field (or unreachable) as "no outage", same as before.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: no. local `.env` synced: not needed. Skipped keys: none.

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider services/orion-hub/tests/test_session_roundup_loop.py \
  tests/scripts/test_orion_session_thread_hooks.py services/orion-hub/tests/test_session_threads_core.py \
  services/orion-hub/tests/test_session_thread_routes.py
313 passed, 60 skipped (skips: Postgres mode, ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set)
.venv/bin/python -m pytest -q -p no:cacheprovider services/orion-hub/tests/test_session_roundup_gpu_seats.py \
  services/orion-hub/tests/test_durable_runs_client_cancel.py services/orion-hub/tests/test_session_pr_backfill.py \
  services/orion-hub/tests/test_session_thread_routes.py tests/scripts/test_session_roundup_recon.py tests/test_agent_contract_docs.py
46 passed, 14 skipped (first commit)
```

New tests: `test_an_overdue_round_whose_run_is_not_final_after_the_cancel_keeps_its_seat_counted`, `test_a_draining_round_stops_counting_after_the_drain_cap`, `test_an_overdue_run_that_holds_no_seat_or_ends_on_cancel_is_not_drained`, `test_a_failed_diff_refresh_is_said_in_the_prompt_not_hidden`, `test_a_reader_that_cannot_read_github_at_all_marks_every_attached_diff`, `test_an_empty_head_or_empty_diff_is_said_in_the_prompt`, `test_the_first_failed_durable_runs_call_is_logged_with_its_error`, `test_an_outage_that_just_ended_extends_the_wait_by_its_length`, `test_the_gate_reads_hubs_durable_outage_and_treats_an_unread_status_as_up`, plus outage cases in `test_ready_waits_for_the_answer_to_orions_first_review`.

## Evals run

```text
None. The round-up loop has no eval harness beyond its scenario tests; the live checks are #4133, #4142, #4202.
```

## Docker/build/smoke checks

```text
Not run (task rule: no deploy, no restart). Live evidence gathered read-only: see the evidence file.
```

## Review findings fixed

- Finding: the drain held a round slot for runs that hold no seat (paused, waiting_resource, queued).
  - Fix: `_SEATLESS_RUN_STATUSES` are never drained, and a draining run that moves into one is dropped.
  - Evidence: `test_an_overdue_run_that_holds_no_seat_or_ends_on_cancel_is_not_drained`.
- Finding: the draft gate opened the moment an outage ended.
  - Fix: Hub exposes `durable_last_outage`; the gate adds its overlap with the wait.
  - Evidence: `test_an_outage_that_just_ended_extends_the_wait_by_its_length`.
- Finding: the drain was set before `_fail`; a failed `_fail` would leave reading threads stuck in drain.
  - Fix: set after `_fail` returns.
  - Evidence: code order in `_poll`; existing overdue tests pass.
- Finding: empty head / empty diff exits showed the old diff with no note.
  - Fix: both now carry the Hub note. Evidence: `test_an_empty_head_or_empty_diff_is_said_in_the_prompt`.
- Finding: three durable calls per tick per draining round; silent get_run failure in `_cancel_run`; the cap never fired while get_run failed; the gate keyed on verdict wording.
  - Fix: `_check_draining` calls cancel directly; `session_roundup_run_cancel_unconfirmed` warning; cap checked on read failure; the gate always passes the outage state.
  - Evidence: tests above.
- Finding (not fixed, documented): `_draining` is per process; a Hub restart forgets it (the run's own deadline and durable-runs' cancel still end it).

## Restart required

```bash
# After merge, from the clean primary main checkout (Juniper's OK first: a Hub restart is a deploy):
scripts/safe_docker_build.sh orion-hub up -d
```

The draft gate is a host hook: no restart.

## Risks / concerns

- Severity: low. Concern: `_draining` lives in Hub's memory only. Mitigation: documented; worst case is the pre-patch behavior until the old run ends.
- Severity: low. Concern: the gate only knows the LAST outage Hub saw since it started. Mitigation: an ongoing outage always refuses.
- Issues opened: #4203 (round-up turns keep no record of their GitHub reads), #4202 (verify-live: cancel frees the seat within one heartbeat; needs-juniper, a forced test is a production write).
- Issues updated: #4142 (baseline file, tripwire, A/B design), #4133 (first live rounds; split packing vs concurrency).
- Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4205

🤖 Generated with [Claude Code](https://claude.com/claude-code)
