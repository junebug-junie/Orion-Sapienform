# fix(roundup): Orion's review round 2 on #4134 -- seat count after a cancel, visible GitHub failures, outage-aware draft gate, dated baseline

## Summary

- An overdue round's threads go back to held at once, but its run can still hold a GPU seat until durable-runs sees the cancel (next lease heartbeat, about 15 s) or for ever if the cancel call failed. Hub now keeps counting that seat (`_draining`) until a read right after a cancel shows the run final, so it never starts a round past `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` while the old run holds (or can still be granted) a seat. A run durable-runs cannot find (404) is not taken as final. Cap: 1 h.
- A GitHub read that fails at round time is now said in the prompt: the old diff stays, with a Hub line on top naming the failure (per-PR error, empty head, empty diff, reader not ready, whole refresh failed). The prompt also tells Orion to say which gh read failed in its own turn and not to ask about code it could not read.
- The first failed durable-runs call is logged with its error (`session_roundup_durable_unreachable err=...`). After the deploy, Hub logged `durable_back` twice with no cause on record.
- The draft gate's 24 h no-answer wait pauses during a durable-runs outage: it does not end while Hub reports one, and every outage that ended in Hub's last 7 days is added to the wait (Hub `status()` gains `durable_outages` and `durable_last_outage`).
- Hub's own diff cut ends with "Full diff: `gh pr diff N`. Read the part not shown here with it before asking about that code" (`core.diff_rest_note`), in the stored cut and in the prompt-budget cut.
- Dated pre-change baseline for #4142/#4133: `docs/superpowers/evidence/2026-12-02-roundup-parallel-baseline/README.md`, with the gpu_pool_events range exported hourly (the table is pruned at 30 days).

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
- Compatibility notes: the gate treats a Hub without the field as "no outage". A Hub whose status cannot be read is "unknown": the 24 h wait does not end (Orion r2 Q2); a real review still marks the PR ready.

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

New tests: `test_an_overdue_round_whose_run_is_not_final_after_the_cancel_keeps_its_seat_counted`, `test_a_draining_round_stops_counting_after_the_drain_cap`, `test_an_overdue_run_that_holds_no_seat_or_ends_on_cancel_is_not_drained`, `test_a_failed_diff_refresh_is_said_in_the_prompt_not_hidden`, `test_a_reader_that_cannot_read_github_at_all_marks_every_attached_diff`, `test_an_empty_head_or_empty_diff_is_said_in_the_prompt`, `test_the_first_failed_durable_runs_call_is_logged_with_its_error`, `test_an_outage_that_just_ended_extends_the_wait_by_its_length`, `test_the_gate_reads_hubs_durable_outage_and_marks_an_unread_status_unknown`, plus outage cases in `test_ready_waits_for_the_answer_to_orions_first_review`.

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
  - Fix (first pass): seatless runs were not drained. Replaced in Orion's round 1 (Q1): a run whose cancel failed can be granted a seat later, so only a confirmed final status ends the drain.
  - Evidence: `test_an_overdue_run_whose_cancel_lands_is_not_drained`, `test_a_seatless_run_whose_cancel_failed_stays_counted_until_a_cancel_lands`.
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

## Orion review round 1 on this PR (thread 2fb0b0f6ed31)

- Q1 seatless escape: removed. The overdue path drains unless a read right after the cancel shows the run final; a draining run is dropped only when final (an accepted cancel shows `cancelled` at once, admission_runtime.control). Tests: `test_a_seatless_run_whose_cancel_failed_stays_counted_until_a_cancel_lands`, `test_an_overdue_run_whose_cancel_lands_is_not_drained`.
- Q2 not-found: durable_admission_runs rows are never deleted (no delete path; oldest row 2026-09-14), so a 404 is an anomaly. It stays counted until the cap (`session_roundup_drain_run_missing`). Tests: `test_a_draining_run_durable_runs_cannot_find_stays_counted_until_the_cap`, `test_an_overdue_run_missing_right_after_its_cancel_is_drained`.
- Q3: no live drain evidence yet, because the code is not deployed and no round went overdue in 96 h. Plan in #4202.
- Q4: every ended outage (7 days, 200 max) is kept and summed by the gate. Restart persistence: #4264.
- Q5: `core.diff_rest_note`; tests in `test_a_code_diff_is_kept_cut_with_the_gh_command_and_shown_as_a_diff` and `test_the_round_prompt_cut_names_the_diff_files_it_drops`.
- Q6: measurement plans on #4142 and #4133.
- Q7: hourly export `gpu_pool_hourly_2026-11-25_to_2026-12-02T0851Z.csv`; the README's "no prune job" was wrong (sql-writer, 30 days).
- Code review (two subagent passes): nothing material. Fixed minors: a re-cancel that lands frees the slot in the same tick; `status()` filters aged outages; the keep window is 7 days so it outlasts any wait setting in use.

## Orion review round 2 on this PR (thread 2fb0b0f6ed31), answered by an unattended keep-up run

- Q1 drain cap vs turn budget: the run's admission deadline binds both. durable-runs clips each attempt to the deadline and the pool refuses grants past it; the drain starts 30 min after the deadline. Written at `DRAIN_MAX_SEC`. No behavior change.
- Q2 fail open: fixed. `durable_outage()` returns `known=False` when Hub's status cannot be read; `ready_verdict(durable_known=False)` refuses on the 24 h path only. Restart window: #4264, not fixed here.
- Q3 audit store: the README gains a check Orion can run on `gpu_pool_events` (max concurrent round-up leases; leases held past their round's deadline). Not run live in this run (DB reads refused): UNVERIFIED. Grant: #4171 (needs Juniper).
- Q4 the one number: daily p90 seat wait from `session_roundup_recon.py seats` (durable_resource_events); baseline 19.8-28.3 min. Written in the README.
- Q5 priority: README gives the by-priority query and pins #4141's deploy time; the export itself is #4292.
- Code review (subagent) on the round-2 diff: the gate change and the comment were sound. Fixed in the README SQL: cancelled holds emit `cancelled`, not `released`, so they now end a lease; the deadline is computed in UTC whatever the session zone; 5 min slack so a turn that runs to its deadline is not a false breach; hour buckets in UTC.

## Orion review round 3 on this PR (thread 2fb0b0f6ed31)

All README SQL was run live 2026-12-02 22:06-22:08Z as `postgres`. Commits 8df57d901, 76d7a6be0 (docs only, no code change).

- Q1 failure reading: the seat checks now state failure readings before deploy (more than 3 rounds holding seats at once; any hold past deadline + 5 min). They moved to README section 6 and are labelled health checks, not drain evidence.
- Q2 unterminated leases: a hold is now one grant to the next end event (released, expired, aborted, cancelled, dead_lettered). `recalled` is not an end. An open hold is counted on its own line, never stretched to now. Live: 247 closed holds, at most 3 rounds at once, 0 past deadline, 1 open (not past deadline). `cancelled` comes from durable-runs ending a cancelled run's hold; 0 round-up cancels because no round went overdue; 454 from other holders. A round-up cancel is #4202.
- Q3 non-released hours: printed beside the released baseline. Round-up: released-only drops 1.55 of 28.31 h (5.5%). Other: 30.27 of 698.99 h (4.3%). `dead_lettered` adds no seat time (it follows a heartbeat_lost expiry).
- Q4 effect size: rank correlation -0.18 between daily p90 and round-up load; a real effect needs most after-days above ~50 min (one-sided Mann-Whitney, U <= 11). Recommended closing #4142 as not measurable; needs-juniper added.
- Q5: neither check can see a broken drain (the drain does not end GPU holds; the pool and durable-runs do). Said so in the README; retracted on #4133 the claim that the deadline check closes its seat-safety part.
- Code review (subagent) on the round-3 diff: no material findings. Fixed minors: an `expired` and `released` in the same step is one hold (other-holder drop is 30.27 h / 4.3%, not 31.96 h / 4.6%); "same millisecond" became "a few ms"; 17 recalls are on 16 leases; the max-at-once figure counts closed holds only, now stated as a limit; section 2 paragraph leads with what the table shows.

## Restart required

```bash
# After merge, from the clean primary main checkout (Juniper's OK first: a Hub restart is a deploy):
scripts/safe_docker_build.sh orion-hub up -d
```

The draft gate is a host hook: no restart.

## Risks / concerns

- Severity: low. Concern: `_draining` lives in Hub's memory only. Mitigation: documented; worst case is the pre-patch behavior until the old run ends.
- Severity: low. Concern: the gate only knows outages Hub saw since it started (a restart forgets them). Mitigation: an ongoing outage and an unreadable Hub status both refuse; the restart window stays open until #4264.
- Issues opened: #4203 (round-up turns keep no record of their GitHub reads), #4202 (verify-live: cancel frees the seat within one heartbeat; needs-juniper, a forced test is a production write).
- Issues updated: #4142 (baseline file, tripwire, A/B design), #4133 (first live rounds; split packing vs concurrency).
- Issues opened (round 1): #4264 (outage spans live only in Hub memory).
- Issues updated (round 1): #4142, #4133 (measurement plans), #4202 (why no live drain line yet; evidence without forcing).
- Issues opened (round 2): #4292 (export the baseline by priority before #4265 deploys; rows prune ~12-25).
- Issues updated (round 3): #4142 (recommend close as not measurable; needs-juniper added), #4133 (retracted the deadline-check claim; live health-check result), #4269 (24 round-up leases dead-lettered on 12-02 vs 0 the six days before; heartbeat RPC timeouts).
- Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4205

🤖 Generated with [Claude Code](https://claude.com/claude-code)
