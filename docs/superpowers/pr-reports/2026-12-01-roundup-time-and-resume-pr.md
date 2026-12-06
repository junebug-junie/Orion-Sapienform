## Summary

- **Finalize always keeps its time (#4126).** Hub now tells the harness its 330 s finalize reserve, and the motor's budget is measured from the time really left after the warm-up steps. Before, a motor that ran to its fixed budget left finalize a few seconds, the turn came back empty, and the whole attempt was thrown away.
- **Up to an hour of hands-on-keyboard time per review, in two steps.** This PR makes every part of the path accept a 4320 s attempt (60 min of tool loop + ~6 min warm-up + 330 s reserve + 30 s grace) and a 5 h run: the brief's cap goes 3600 -> 7200. The live values stay 1800 / 10800 here, because a Hub on older code refuses any brief above 3600 and every round would fail. A one-line follow-up raises them to 4320 / 18000 after this deploys (branch `chore/roundup-one-hour`). The prompt tells Orion roughly how many minutes it has.
- **Cut-short work is kept and carried, in durable-runs.** A cut-short attempt is retried with its findings; a timed-out attempt's unfinished draft is carried too. If the last attempt is still cut short, durable-runs keeps the labelled text, Hub never posts it, writes a pointer (`carry_run_id`) on the threads, and the threads' next round starts from that text. Cut short is no longer a strike.
- **Hub restarts no longer kill a round (#4127).** durable-runs re-sends a round-up turn whose Hub vanished mid-reply (up to 2 times), without spending an attempt.
- **Orion can read the current PR (#4113, #4021).** `gh` works in Orion's containers again (the real binary is mounted beside the shim). Hub refreshes each PR thread's diff to the PR's head at round time.
- **First-fit packing (#3666), a recon, and no gpu3 (#4131).** The oldest thread is always taken, then every later one that fits. A recon (hourly in Hub, and a script) alerts on any session message left unanswered past 6 h. Round-up turns no longer send a metacog side call to circe gpu3.

Stacked on #4134 (parallel round-ups). Merge #4134 first.

## Outcome moved

Waste in round-up GPU time (7 days to 2026-12-01: 1,175 GPU-min held, 53% useful). The 251 GPU-min of silent retries came from #4126; the 145 min of cut-short rounds were thrown away; 119 min were failed runs (two from #4126, one from a Hub redeploy). After this patch: a timed-out attempt returns its work, and that work moves forward instead of being redone.

## Current architecture

Hub's round-up loop (`services/orion-hub/scripts/session_roundup_loop.py`) submits one durable run (`session_roundup.orion_turn`) per round. durable-runs waits for an agent-class GPU hold, then sends one Hub turn: pre-turn appraisal, `orion:thought`, the FCC motor in orion-harness-governor, then finalize. Before this patch: the motor got a fixed 1440 s, finalize could be starved, cut-short rounds were dropped with a strike, the diff was the one attached at first send, `gh` died with exit 127 in Orion's containers, and selection stopped at the first thread that did not fit.

## Architecture touched

- orion-hub: `curiosity_investigation._generate` (reserve in payload, partial draft on failure), round-up loop (carry pointer, resume, diff refresh, time line, recon, settings), compose (gh.real mount).
- orion-durable-runs: `harness_smoke_graph` (round-up: retry_cut_short, carry_drafts, in_flight_resends, fenced carry), `harness_step` (partial draft on failure).
- orion-mind: `uncertainty_metacog` skips round-up sessions.
- orion-harness-governor: compose (gh.real mount).
- Shared: `orion/session_threads/core.py` (first fit, carried block, carry pointers, recon), `orion/schemas/session_roundup_run.py` (timeout cap 7200, session-id helper).
- Scripts: `scripts/gh_shim.sh` (marker 7), `scripts/install_gh_shim.sh`, new `scripts/session_roundup_recon.py`.

## Files changed

- `services/orion-hub/scripts/curiosity_investigation.py`: send `harness_finalize_reserve_sec`; carry `partial_draft` on a failed turn.
- `services/orion-durable-runs/app/harness_smoke_graph.py`, `app/harness_step.py`: carry cut-short work and drafts, keep last draft, re-send on Hub restart.
- `orion/schemas/session_roundup_run.py`: `timeout_sec` cap 3600 -> 7200.
- `orion/schemas/thought.py` `StanceReactRequestV1`, `orion/mind/v1.py` `MindRunRequestV1`, orion-mind `MindLLMRequestContext`: `background_metacog: bool = True`. Hub sets it False on round-up turns; Mind skips the unheld metacog trigger when False (Orion review r1, Q9: an explicit field, not a session-id prefix).
- `orion/session_threads/core.py`: first fit, time line, carried block, carry pointers, recon, overdue text.
- `services/orion-hub/scripts/session_roundup_loop.py`: carry pointer, resume, diff refresh, recon, Hub overdue line.
- `services/orion-hub/scripts/session_pr_backfill.py`: `GitHubPrReader.head_sha`.
- `services/orion-hub/scripts/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`: wiring, new defaults, gh.real mount.
- `services/orion-harness-governor/docker-compose.yml`: gh.real mount.
- `services/orion-mind/app/uncertainty_metacog.py`: no metacog trigger for round-up sessions.
- `scripts/gh_shim.sh`, `scripts/install_gh_shim.sh`: find gh.real beside the shim; never treat a directory as gh.
- `scripts/session_roundup_recon.py`: recon and seats readout.
- Tests: `services/orion-hub/tests/test_curiosity_held_turn_finalize.py`, `test_session_roundup_loop.py`, `test_session_threads_core.py`, `session_thread_fakes.py`; `services/orion-durable-runs/tests/test_session_roundup_graph.py`, `test_listener_wait.py`, `test_consult_turn_graph.py`; `services/orion-mind/tests/test_uncertainty_metacog.py`; `tests/test_gh_shim.py`; `tests/scripts/test_session_roundup_recon.py`.
- Docs: Hub README, durable-runs README, `docs/superpowers/specs/2026-11-15-session-threads-design.md`.

## Schema / bus / API changes

- Added: `background_metacog` field (three schemas above; every model ignores unknown fields, deploy mind, thought, hub back to back). Hub turn debug `partial_draft` on a failed turn (in-process dict, not a schema). Hub line meta `carry_run_id`, `recon_overdue`; Orion turn meta `resumed_from` (JSONB, no migration).
- Removed: none. Renamed: none.
- Behavior changed: `SessionRoundupBriefV1.timeout_sec` upper bound 3600 -> 7200.
- Compatibility notes: consumer-first. Deploy orion-durable-runs before Hub sends a brief above 3600. The live Hub `.env` is deliberately NOT changed yet (see Env).

## Env/config changes

- Added keys: none. Removed: none. Renamed: none.
- Changed values: none live. `.env_example` comments only (orion-hub). The loop's constructor defaults are 4320 / 18000 (what tests use); settings, `.env_example` and compose stay 1800 / 10800 until the follow-up.
- local `.env` synced with `python scripts/sync_local_env_from_example.py --all-keys orion-hub`: ran; nothing to add. `--check` (main's version): ok, recorded for this HEAD.
- skipped keys requiring operator action: none. The follow-up changes `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC` 1800 -> 4320 and `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC` 10800 -> 18000, after deploy.

## Every timeout clamp on the path (attempt 4320 s, run 18000 s)

Changed:
- `orion/schemas/session_roundup_run.py:87` brief `timeout_sec` le 3600 -> 7200 (was the hard cut).
- `services/orion-hub/scripts/session_roundup_loop.py:667-668`: constructor defaults 4320 / 18000.
- `services/orion-hub/app/settings.py` (`HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC`, `..._RUN_DEADLINE_SEC`), `.env_example:1757,1759`, `docker-compose.yml:243-244`, live `.env:1096-1097`: 1800 / 10800 now; 4320 / 18000 in the follow-up (the value that actually sets the hour).
- `services/orion-hub/scripts/curiosity_investigation.py:5112` + `orion/hub/turn_orchestrator.py:447`: finalize reserve re-applied at motor start (#4126).

Derived from the brief, no change needed:
- `services/orion-durable-runs/app/admission_runtime.py:871-874` attempt timer = min(brief, time to deadline).
- `services/orion-durable-runs/app/graph.py:247` `attempt_timeout_sec`; `app/harness_step.py:49` `TURN_REPLY_GRACE_SEC=30`.
- `services/orion-durable-runs/app/admitted_graph.py` `retry_would_run`/`retry_cannot_finish`: a retry starts only if a whole attempt fits before the deadline (3 attempts fit in 5 h).
- `services/orion-hub/scripts/curiosity_investigation.py:5940` turn limit counts from receipt; `orion/hub/turn_orchestrator.py:428` 10 s transit slack.

Already high enough:
- `services/orion-durable-runs/app/settings.py:55` `DURABLE_RUNS_TURN_RPC_TIMEOUT_SEC` 8940.
- `services/orion-hub/app/settings.py:2189,2194` `HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC` 8300 / `..._MAX_WAIT_SEC` 8940.
- `services/orion-harness-governor/app/settings.py:125` `HARNESS_FCC_TIMEOUT_SEC` 7200 (fallback only).
- `services/orion-harness-governor/app/settings.py:135` `HARNESS_FCC_STREAM_STALL_TIMEOUT_SEC` 420: cuts only a single tool step silent > 7 min.
- GPU pool (`config/gpu_pool.yaml`, `orion/gpu_pool/scheduler.py:990`): `background_max_hold_sec` applies only to priority background; round-ups are priority system, so no time limit on gpu1 `agent`. A hold can still be recalled: 600 s grace on a borrowed role or a gpu2 drain (`gpu_pool.yaml:28,95`), 5 s for urgent work (`:47`). A recall replays the step without spending an attempt; the work in flight is lost (UNVERIFIED how often this hits an hour-long turn).

## Answers to Juniper's questions

- **"Why are deploy failures an issue on durable runs?"** durable-runs already waits out a deploy when the request reached nobody. It does not re-send a request a worker already took and then lost, unless the workflow says that is safe. Round-ups never said so. On 12-01 T0915 attempts 1 and 2 were already burned by #4126, so the Hub redeploy hit the last attempt and the round failed. Fixed: round-ups now opt in (2 re-sends).
- **"What's wrong with 100k?"** Nothing. The prompt was never shrunk this week. The problem was the selection rule: it stopped at the first thread that did not fit, so one 81k diff blocked eight small replies. First fit fixes that.

## Tests run

```text
services/orion-hub: tests/test_session_roundup_loop.py tests/test_session_threads_core.py tests/test_session_roundup_gpu_seats.py
  tests/test_session_pr_backfill.py tests/test_curiosity_held_turn_finalize.py -> 212 passed, 66 skipped (pg mode: no test DB here; CI runs it)
services/orion-hub full suite -> 5392 passed, 4 failed + 4 errors; the same 8 fail on the base branch (#4134) too:
  cwd-relative UI smoke paths, async-route lint, fcc labels, consult SQL (needs a DB) -- not touched here
services/orion-durable-runs: tests -> 1125 passed, 158 skipped
services/orion-mind: tests -> 462 passed
tests/test_gh_shim.py tests/scripts/test_session_roundup_recon.py tests/test_agent_contract_docs.py -> 78 passed
#4126 regression test fails on the old code (KeyError harness_finalize_reserve_sec), passes now.
```

## Evals run

```text
No eval harness for session round-ups. Live readouts instead (read-only):
python3 scripts/session_roundup_recon.py recon   (today, before deploy)
  threads checked: 86, young: 13, OVERDUE: 2 (PR #4106, #4108, held 6.1 h -- the packing bug), stuck 0, recorded failures 0 -> exit 1
python3 scripts/session_roundup_recon.py seats --days 7   (baseline, before deploy)
  day         runs  p50 min  p90 min  max min  roundup seat-h  leases
  2026-11-25   143     37.4     83.5    120.3            3.36      24
  2026-11-26   219     16.5     52.3    277.9            3.79      14
  2026-11-27   149      5.2     22.4     67.8            0.28       3
  2026-11-28   136      9.6     28.3     80.5            0.00       0
  2026-11-29   154      6.0     26.6     71.1            0.81       3
  2026-11-30   145      9.7     24.4     35.8            3.59      21
  2026-12-01   107      5.3     21.0     36.0            8.00      30
  ("runs" = non-review durable runs on the agent lane; p50/p90/max = minutes from accepted to first GPU grant)
```

## Docker/build/smoke checks

```text
Not run. No deploy (task rule). scripts/check_settings_defaults.py orion-hub --example-drift: OK.
check_env_template_parity: PASS. check_env_key_single_source: OK. check_integration_seam: OK. check_bus_reply_channels: OK.
#4131 live evidence (before the fix): 23 of 49 round-up turns in 48 h put one metacog grant on role fast (gpu3),
  holder cortex-exec, e.g. 12-01 16:26:32 (session-roundup-20261201T1615); orion-mind logs session_id=orion_session-roundup-*.
```

## Review findings fixed

- Finding: text carried between attempts sat above Hub's rules, outside the data fence, and could push the prompt past 120000.
  - Fix: `roundup_continue_prompt` puts it after Hub's prompt, inside the round's fence (nonce read from the prompt), quoted, capped.
  - Evidence: `test_carried_findings_sit_inside_the_rounds_fence_quoted_and_capped`.
- Finding: a docker-created `gh.real` directory could make the installer write the shim over the real gh.
  - Fix: installer refuses when `gh.real` is not a file; shim checks `-f` and `-x`.
  - Evidence: `test_installer_refuses_when_gh_real_is_a_directory`, `test_a_directory_named_gh_real_is_not_a_gh`.
- Finding: the last attempt's unfinished draft was dropped and the thread got a strike.
  - Fix: kept as labelled cut-short text (`unfinished_draft`), so Hub carries it.
  - Evidence: `test_the_last_attempts_unfinished_draft_is_kept_as_cut_short_text_not_dropped`.
- Finding: draft carrying also changed consult and intention runs.
  - Fix: `carry_drafts` is round-up only. Evidence: `test_a_consult_turns_unfinished_draft_is_not_carried`.
- Finding: a later failure of another kind erased the carry pointer.
  - Fix: newest line WITH a carry. Evidence: `test_carry_pointer_is_the_newest_failure_line_until_an_answer_comes`.
- Finding: carried text was chosen before threads, and could raise the prompt floor.
  - Fix: carry only for chosen threads; carry shrinks to keep MIN_PROMPT_CHARS; the time line counts in the overhead.
- Finding: recon alerts only went to a log.
  - Fix: one Hub line on the overdue thread (Hub chat), once per wait. Evidence: `test_an_overdue_message_gets_one_hub_line_from_the_recon`.
- Nits fixed: diff head read from the header line only; a GitHub client failure keeps the attached diffs.

## Restart required

Deploy order matters. From the clean primary main checkout after #4134 and this PR merge:

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/install_gh_shim.sh
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

Then merge the follow-up (`chore/roundup-one-hour`: 4320 / 18000), sync the live `.env`, and redeploy orion-hub.

(`install_gh_shim.sh` puts shim marker 7 on the host; the containers bind-mount the host copy. A Hub or governor redeploy kills a round in flight; with this patch durable-runs re-sends it.)

## Risks / concerns

- Severity: medium. Concern: an hour-long review holds an agent seat up to ~72 min per attempt, and up to 3 rounds run at once (#4134), so other agent-lane work may wait longer. Mitigation: `session_roundup_recon.py seats` baseline above; verify-live issue to re-run it 7 days after deploy.
- Severity: medium. Concern: re-sends and cut-short retries are duplicate-safe only for what Hub posts. Orion's own tool loop now has a working `gh` and its own token; if Orion chose to write to GitHub mid-turn, a retry could repeat it. UNVERIFIED whether the round-up's tool policy blocks gh writes.
- Severity: low. Concern: a thread cut short every round is never struck out. Mitigation: the recon writes a Hub line after 6 h and logs a WARNING.
- Severity: low. Concern: a pool recall mid-turn (borrowed seat, gpu2 drain, urgent work) still loses the in-flight work; only cut-short/timeout work is carried.
- Postgres-mode loop tests did not run locally (no test DB); CI runs them.
- UNVERIFIED until deploy: every live claim (finalize reserve in production, gh in containers, diff refresh, carry, recon line, no gpu3 grants).
- Issues: fixes #4126, #4127, #4113 (round-up part: gh in Orion's containers), #4021, #3666, #4131. Opened: verify-live seat-wait comparison (see PR comments); #4171 (needs-juniper: Orion's read role on its round-up tables + a per-round record).

## Orion review round 1 (thread ccd0398781bc)

- Q1: carried text is labelled unfinished working notes, not findings; Orion re-checks claims (no "do not redo").
- Q2: a heading inside carried notes is shown visibly as not a heading; Orion retypes headings; test that a carried round's reply parses.
- Q3: a lost carry is a WARNING line, counted on recon (`carry_unreadable`) and alerts; caps keep start and end (`core.keep_ends`).
- Q6: recon does not call a thread with live carried work overdue; Hub's bound covers a bucket wait plus a whole round.
- Q8: round-up turns are read-only on GitHub (`--gh-read-only` on the mesh-edge hook; no warm slot).
- Q9: explicit `background_metacog` field replaces the session-id prefix check.
- Q7: follow-up draft PR for the hour (see PR thread).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4141 (draft, stacked on #4134)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
