# fix(durable-runs,roundup): Orion's review round 3 on #4134 -- the sweep lock behind the "flapping", visible short outages, gh --version

Stacked on #4205 (`fix/roundup-review-round2`, head f19494f17). The Hub change extends #4205's outage list (`_durable_outages`), so it touches the same lines. Merge #4205 first.

## Summary

- **Root cause of Q2 and Q4, proven live.** durable-runs' resume sweep (`runner.unfinished_threads`, every 120 s) lists every LangGraph checkpoint with `alist(None)`. LangGraph's Postgres saver (3.1.2) takes one lock per saver for every call, and `alist` keeps it until the listing ends. The listing of 84.5k checkpoints took 3-5 minutes. While it ran, every `GET /runs/<id>` and every checkpoint write in durable-runs waited. Hub's 15 s reads timed out (the "flapping"), and a run granted a GPU seat could not wake within the pool's 90 s heartbeat window, so the pool took the seat back.
- **Fix:** the sweep lists on its own saver over the same connection pool. It has its own lock, so reads and writes no longer wait for it.
- **Hub:** three or more durable-runs outages ended in an hour now log `session_roundup_durable_flapping` (once per round-up bucket), and `status()` shows `durable_outages_1h` and `durable_down_min_1h`. The old 30-minute warning never fired for the 31 short outages.
- **Hub:** `session_roundup_left_held` now logs `due`, `taken` and `oldest_wait_min` (Q5's arrivals vs taken). A new test pins first fit's fairness bound: a thread waits at most one round per thread older than it.
- **mesh-edge hook:** `gh --version` and `gh --help` were refused in read-only round-up turns (the pattern read `--version` as an unknown subcommand). They now pass when nothing follows them in that call. A flag in front of a write is still refused.
- **/health** on durable-runs shows the checkpoint pool counters (`checkpoint_pool`), so a wait for a connection is visible.

## Outcome moved

- Before: `GET /runs/<id>` on durable-runs got no answer for 3.6 min at a time (probe 12:08:57-12:12:36Z on 12-02), then 11 ms again. Hub logged 31 `durable_back` lines in 3 h and no warning. Finished rounds waited 3-453 s to be applied (median about 60-90 s; most of that is Hub's 120 s tick).
- After (expected, UNVERIFIED until deploy): status reads stay fast while the sweep runs; `session_roundup_durable_back` and `durable_hold_heartbeat_failed` drop toward zero; no `heartbeat_lost` on a round-up grant caused by a stalled wake. Tracked in #4269.

## Current architecture

- durable-runs: one `AsyncPostgresSaver` over an `AsyncConnectionPool` (max 8) serves every graph, the status endpoint and the resume sweep. The sweep runs at boot and every `DURABLE_RUNS_RESUME_SWEEP_SEC` (120 s).
- Hub's round-up loop reads each in-flight round's run every 120 s tick (15 s client timeout). A failed read only delays applying that round. A new round starts only after durable-runs confirms its id is unused (fails closed). #4205 added the outage list and the first-failure log line.
- First fit (`core.select_for_prompt`): each round starts with the oldest due thread (cut to fit if it is too big alone), then adds younger threads that fit the remaining room.

## Architecture touched

- `orion-durable-runs`: runner sweep saver, main wiring, `/health` field.
- `orion-hub`: session round-up loop logging and `status()` fields.
- `orion/fcc/mesh_edge_hook.py`: used by the FCC `claude -p` turns that Hub and harness-governor spawn.

## Files changed

- `services/orion-durable-runs/app/runner.py`: `sweep_checkpointer` argument; `unfinished_threads` lists on it.
- `services/orion-durable-runs/app/main.py`: `_sweep_saver` (second saver, same pool, same serde; None for a test double), wired into `DurableRunner`; `checkpoint_pool` on `/health`.
- `services/orion-durable-runs/tests/test_resume_sweep_own_saver.py`: a status read finishes while the sweep is mid-listing; the same read waits on one shared saver (reproduces the live failure); wiring and health counters.
- `services/orion-hub/scripts/session_roundup_loop.py`: flapping warning and counts; `left_held` fields.
- `services/orion-hub/tests/test_session_roundup_loop.py`: flapping test; `left_held` fields.
- `services/orion-hub/tests/test_session_threads_core.py`: fairness-bound simulation (20 rounds, 3 new small threads per round).
- `orion/fcc/mesh_edge_hook.py`, `orion/fcc/tests/test_mesh_edge_hook.py`: `_gh_group`; read and refuse cases.

## Schema / bus / API changes

- Added: durable-runs `/health` keys `checkpoint_pool` and `boot`; log line `session_roundup_durable_boot`; `GET /runs/unfinished` answers 503 while a sweep lists; Hub round-up `status()` keys `durable_outages_1h`, `durable_down_min_1h`; log lines `session_roundup_durable_flapping`, new fields on `session_roundup_left_held`.
- Removed: none.
- Renamed: none.
- Behavior changed: the resume sweep and `GET /runs/unfinished` list on a separate saver. Read-only turns may run `gh --version` / `gh --help`.
- Compatibility notes: additive JSON keys only; no bus or schema change.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-durable-runs: python -m pytest tests -q -p no:cacheprovider          1210 passed, 162 skipped
services/orion-hub (session-threads-tests.yml set + test_consult_loop.py)            262 passed, 78 skipped
  (the skips need ORION_MEMORY_EPISODE_TEST_DATABASE_URL; CI runs them with Postgres)
lived-memory-recall-tests.yml mesh-edge set + fcc breaker + session_thread hooks      271 passed
```

## Evals run

```text
No eval harness covers the round-up loop or the resume sweep. The live evidence below is the check:
- probe: GET :8124/runs/session-roundup-20261202T1000 every 2 s, 12:07:54-12:13:28Z (no answer 12:08:57-12:12:36)
- pg_stat_activity: the sweep's unfiltered checkpoint SELECT active 28.6 s -> 194 s (pid 1076376)
- next sweep started ~12:21:51Z, 120 s after the previous ended
#4269 turns this into a before/after check after deploy.
```

## Docker/build/smoke checks

```text
Not run: no Docker build from this worktree (no new dependency; LangGraph 3.1.2 constructor signature checked inside the
running orion-athena-durable-runs container: AsyncPostgresSaver(conn, pipe=None, serde=None)).
```

## Review findings fixed

- Finding: `_sweep_saver` read `saver.conn` on a test double; the lifespan test in `tests/test_personality_loop.py` failed (material).
  - Fix: return None when the saver has no connection; the runner keeps one saver.
  - Evidence: full durable-runs suite 1210 passed.
- Finding: a help/version flag followed by more flags still hid a later write (`gh --version -R o/r pr comment ...`).
  - Fix: the flag maps to help/version only when it is the last word of that gh call.
  - Evidence: three new refuse cases in `test_read_only_flag_still_refuses_writes_behind_flags`.
- Finding: `taken` in `left_held` counted every due thread no longer held, not only threads a round took.
  - Fix: count the chosen threads in the round loop.
  - Evidence: `test_threads_that_do_not_fit_stay_held_oldest_first` asserts `due=3 taken=2`.
- Finding: `status()` computed the flapping numbers twice. Fix: once.
- Finding: the fairness test depended on prompt framing size. Fix: older threads of 11,000 characters, so two never share a round.
- Finding (kept, ticketed): the sweep still scans every row; only the waiting is gone. Pool use rises by one connection at most while it runs (UNVERIFIED live; now visible on `/health`).
- Finding (Orion r1 on #4268, Q1): a read-only turn could hide a write on the next line. `gh --version`, `gh status` or `gh search`, then a newline, then `gh pr merge 5` was allowed: the regex's optional second word crossed the line break and ate the next `gh`. The status/search case was open on main too.
  - Fix (252741b4e): the words after `gh` are joined by spaces or tabs only.
  - Evidence: seven multi-line refuse cases and three write cases in `orion/fcc/tests/test_mesh_edge_hook.py`.
- Finding (Orion r1 Q2): `/health`'s pool counters count since start, so they cannot show what one sweep did.
  - Fix (14b1620f4): each sweep logs `durable_run_sweep_window` with `took_s` and the growth of the pool counters over that sweep. #4269 now has numeric pass criteria built on it.
  - Evidence: `test_each_sweep_logs_its_own_window_of_pool_counters`; durable-runs suite 1211 passed.
- Finding (Orion r1 Q4): the fairness bound was untested when a round fails.
  - Fix (14b1620f4, test only): `test_a_failed_round_keeps_its_threads_place_in_line`. A failed round clears its turns' round id and keeps their time, so the thread goes first next hour.
- Finding (code review of the r1 fixes): the place-in-line test passed even with a re-stamp, because the re-stamp tied the young thread and the id tie-break chose the old one.
  - Fix: the clock moves 60 s before the failure, so a re-stamp puts the old thread behind.
  - Evidence: a mutation that re-stamps failed turns now fails the test.
- Finding (code review): psycopg_pool keeps counters in a `Counter`, so a key appears only after its first event. The sweep log dropped the first queue wait ever seen.
  - Fix: a counter missing before the sweep counts as 0.
  - Evidence: new assertion in `test_each_sweep_logs_its_own_window_of_pool_counters`; psycopg_pool 3.3.1 `get_stats` source read.
- Finding (code review, kept, ticketed): the read-only guard misses quoted, escaped or `eval`/`bash -c` gh writes. Present on main too. #4296.
- Finding (Orion r3 Q1): the `gh api` write check cut its tail at the first newline, so `gh api /repos/o/r/issues` + newline + `  -X POST` (or `-f title=x`) passed, in both `is_github_write` and `read_only_violation`.
  - Fix (15900f1ec): fail closed. Once a `gh api` call is seen, the whole rest of the command is scanned for a write method or a field. Accepted cost: a later command's `-f`/`-F` (`| jq -f`, `| grep -F`, `| cut -f`) is a false refusal; the session can split the command.
  - Evidence: next-line and blank-line cases in both write and read-only tests; mesh-edge suite 105 passed.
- Finding (Orion r3 Q5): three rounds failing inside one durable-runs outage set a thread `failed`, with no way back but a new session message. Live check: 0 threads `failed` now, and no Hub line ever said "Hub stopped trying", so no thread was retired by an outage yet.
  - Fix (6aeb83d95): `core.is_outage_failure` (run `cancelled`, `abandoned`, or failed with `gpu_hold_lost`) is no strike, like a body refusal: the thread is held again, one quiet Hub line per streak. The 14-day age backstop still strikes. `abandoned` was a strike before.
  - Evidence: `test_durable_runs_outages_never_end_a_thread`, `test_durable_runs_outages_are_not_strikes`; Hub round-up suites 202 passed (Postgres mode runs in CI).
- Finding (Orion r3 Q2): once durable-runs is recreated its log is gone, so an earlier `durable_back` cannot be matched to a restart.
  - Fix (2e5884f7f, a4105ad85): durable-runs `/health` carries `boot` (`boot_id`, `started_at`). When an outage ends, Hub reads it and logs `session_roundup_durable_boot ... restarted=yes|no|unknown` in its own log. A start after Hub's last good answer, or a changed boot id, is a restart.
  - Evidence: `test_each_durable_back_logs_whether_durable_runs_restarted`, `test_health_carries_this_process_boot`.
- Finding (Orion r3 Q6): `GET /runs/unfinished` shares the sweep saver's lock, so a caller could wait minutes and delay the next sweep.
  - Fix (2e5884f7f): it answers 503 at once while a sweep is listing.
  - Evidence: `test_runs_unfinished_fails_fast_while_the_sweep_is_listing`.
- Finding (Orion r3 Q3, Q4): the 24 h pass bar on #4269 counted outages and could pass on absent pool keys.
  - Fix (comment on #4269): gate on shape (0 flapping lines, no `heartbeat_lost` after a grant, pool delta keys present in at least 95% of sweeps); report the counts, each outage's restart verdict, and the `took_s` distribution.
- Finding (code review of the r3 fixes): a crash and restart before Hub's first failed call read `restarted=no` (the start was compared with the first failed call). Fix (a4105ad85): compare with the last good answer before the outage; no earlier answer and no earlier boot id reads `unknown`.
- Finding (code review of the r3 fixes): `gh api ... -ftitle=x` and `-Fbody=@b.md` (value joined to the flag) passed. Present on main too. Fix (a4105ad85): `_GH_API_WRITE` matches `-f`/`-F` followed by any character.
- Finding (code review, kept): if Hub's own `_fail` raises after it cancels an overdue run, the next poll sees `cancelled` and fails the round with no strike. Rare (a database error in between); the age backstop still bounds it.

## Restart required

After #4205 and this PR merge, from the clean primary `main` checkout (the post-pull rebuild does this):

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: medium. Concern: the sweep still runs a 3-5 min full scan every ~7 min; it now holds its own pool connection while the main saver takes others (pool max 8, admission claims hold several). Mitigation: `checkpoint_pool` on `/health`; #3374 (apply the prune, needs Juniper) cuts the rows about 9x; #4270 for a newest-per-thread query.
- Severity: low. Concern: gpu-pool's own lock wait (seat probes inside the lock; hecate's agent-deep times out at 3 s every tick) still delays heartbeats by 1.6 s median, 15.5 s worst. Mitigation: #4267.
- Severity: low. Concern: Orion's "23.7 min to apply T1000" was a mix-up (T1000 applied 48 s after it finished; 11:12:59 was T1030). No Hub fix was needed for that number.
- Severity: low. Concern: tonight's outages on main line up with the sweep's listing (01:31:55Z listing start = Hub read sent; answered 01:34:40Z when the listing ended), but one sampled listing (01:29:01Z) did not block a Hub read 40 s later. The lock hold varies; UNVERIFIED that every outage tonight is the sweep. `took_s` after deploy settles it (#4269).
- Issues opened: #4267 (gpu-pool probe lock), #4269 (verify-live for this PR), #4270 (sweep reads every checkpoint; newest-per-thread query). Commented: #3374, #4133, #4142, #4269 (numeric pass criteria; r3: shape gates, report counts, `took_s` distribution), #4264 (durable-runs side of attribution now in Hub's log). Opened in Orion r1 round: #4296 (guard misses quoted/eval'd gh). Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4268
