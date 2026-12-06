# fix(roundup): Orion's second review of #4141

## Summary

- Carried notes now say what they read: Hub writes one line above a carried note's fence naming each thread, its PR and the head commit that round's diff was cut at (Q1).
- The recon script uses Hub's own bounds (`core.recon_bounds`) from Hub's real run deadline, and prints them (Q2).
- Read-only round-up turns: when the Bash hook's check itself raises, the error path now uses the read-only allowlist (`gh workflow run`, `gh run rerun`, `gh auth token` are held); `gh.real` is checked like `gh` (Q3).
- A second layer under the hook: the gh shim refuses every non-read when `ORION_GH_READ_ONLY=1`, which `fcc_motor` sets on round-up turns. This catches a gh call made from a script or a variable (Q4). The rule lives in one place: `tests/test_roundup_github_read_only_contract.py` (Q5).
- cortex-orch forwards `background_metacog` to the Mind request (Q6).
- Each Orion answer's turn meta records `head_sha`, `head_recorded`, `round_threads`, `run_correlation_id`; the seats readout adds consult wait p50/p90 (Q7).

- Orion's first review of this PR (r1): the gh matcher no longer reads across a newline (`gh version` then a write on the next line was missed; the test now also pins `;`, `&&`, `||`, `|` and `&` chains after `gh version`/`help`/`status`/`auth`, and fails with the old `\s+` pattern on the newline case); the carry exemption in recon ends when the waiting message passes the 24 h carry clock; Hub's hourly recon line names its bounds; each answer also records the turn's own `turn_correlation_id`; Mind's metacog skip line names its turn; a carry dropped for lack of room is a WARNING with a count; `session_roundup_recon.py rounds` reads the per-round record.

Stacked on draft #4205 (base `fix/roundup-review-round2`): both touch `session_roundup_loop.py`. Merge #4205 first; GitHub then retargets this PR to main.

## Outcome moved

- A carried note can no longer pass off old-code findings as current: the head it read is named.
- The script and Hub agree on "overdue": live Hub runs a 5 h deadline (18000 s), so the bound is 6.5 h, not the script's old 6 h.
- A round-up turn that runs `gh workflow run` while the hook's guard is broken is held, not let through.

## Current architecture

Round-up turns run in harness-governor with `gh_read_only=True` (runner -> fcc_motor). The mesh-edge Bash hook refused GitHub writes by command text; its error path used `is_github_write`, which counts run/workflow/auth as reads. The recon script hard-coded an 18000 + 1800 s reading bound and a 6 h answer bound. Carried notes had no head stamp. cortex-orch built `MindRunRequestV1` without `background_metacog` (default True).

## Architecture touched

Hub round-up loop and core (orion-hub), mesh-edge hook and fcc_motor (harness-governor), gh shim (host + containers via bind mount), cortex-orch Mind request, recon script, CI workflows.

## Files changed

- `orion/session_threads/core.py`: `carry_covers_line`, `carry_covers`, `carried_block(covers=)`, `roundup_prompt(carry_covers=)`, `recon_bounds`.
- `services/orion-hub/scripts/session_roundup_loop.py`: `_diff_heads`, `_run_correlation_id`, `_round_heads`; `carry_heads` on the cut-short Hub line; per-round record in answer meta; recon uses `core.recon_bounds`.
- `scripts/session_roundup_recon.py`: run deadline from env, live Hub container, `.env`, `.env_example`, settings default; prints bounds; consult wait columns.
- `orion/fcc/mesh_edge_hook.py`: `_error_path_message` (read-only allowlist on the error path, fail closed), `gh.real` matched.
- `scripts/gh_shim.sh` (marker 8): `ORION_GH_READ_ONLY=1` refuses non-reads and unknown subcommands, whatever token is set. Normal sessions unchanged.
- `orion/harness/fcc_motor.py`: `_build_subprocess_env(gh_read_only=)` sets or pops `ORION_GH_READ_ONLY`.
- `services/orion-cortex-orch/app/mind_runtime.py`: forwards `metadata.background_metacog` (only an explicit False turns it off).
- `tests/test_roundup_github_read_only_contract.py`: the rule and its four layers, one test each; a read on one line cannot hide a write on the next (r1 Q1).
- `services/orion-mind/app/uncertainty_metacog.py`: the `background_metacog_off` skip line carries `correlation_id` and `session_id` (r1 Q5).
- Tests: `services/orion-hub/tests/test_session_roundup_loop.py`, `test_session_threads_core.py`, `orion/fcc/tests/test_mesh_edge_hook.py`, `tests/test_gh_shim.py`, `tests/scripts/test_session_roundup_recon.py`, `services/orion-cortex-orch/tests/test_mind_background_metacog.py`.
- `.github/workflows/session-threads-tests.yml`, `mind-tier-by-caller-tests.yml`: run the new tests.
- `docs/superpowers/specs/2026-11-15-session-threads-design.md`: two lines pointing at the rule and the record.

## Schema / bus / API changes

- Added: turn meta keys `head_sha`, `head_recorded`, `round_threads`, `run_correlation_id`, `turn_correlation_id` (Orion answers); `carry_heads` (cut-short Hub lines). JSONB, no migration. Reader: `scripts/session_roundup_recon.py rounds` (r1 Q7).
- Removed: none. Renamed: none.
- Behavior changed: cortex-orch's Mind request carries `background_metacog`.
- Compatibility notes: old Hub lines without `carry_heads` read as "head not recorded".

## Env/config changes

- Added keys: none in any `.env_example`. `ORION_GH_READ_ONLY` is a per-turn subprocess env value set by code, not a service key.
- `.env_example` updated: no. Local `.env` sync: not needed.
- Note: live Hub runs `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC=18000` while `.env_example` and settings say 10800. Not changed here; the script now reads the live value.

## Tests run

```text
pytest services/orion-hub/tests/test_session_threads_core.py test_session_roundup_loop.py test_curiosity_gpu_lease.py  -> pass (Postgres half skipped locally; CI runs it)
pytest orion/harness/tests orion/fcc/tests tests/test_gh_shim.py tests/test_roundup_github_read_only_contract.py tests/scripts/test_session_roundup_recon.py tests/scripts/test_orion_session_thread_hooks.py tests/test_agent_contract_docs.py
  -> all pass except orion/fcc/tests/test_claude_spawn.py::test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file, which fails the same way on main (host file)
pytest services/orion-cortex-orch/tests/test_mind_background_metacog.py test_mind_utterance_origin_tier.py -> 12 passed
```

## Evals run

```text
No eval harness for the round-up loop. Live read-only readouts instead:
python3 scripts/session_roundup_recon.py recon --days 3
  bounds: overdue after 6.50 h, stuck after 5.50 h (run deadline 18000 s from container orion-athena-hub)
  OVERDUE 0, STUCK 0, OK: nothing lost
python3 scripts/session_roundup_recon.py seats --days 7
  2026-12-01: 165 runs p50 5.3 p90 19.8 | consult 7 runs p50 0.0 p90 8.1 | round-up 12.2 seat-h, 48 leases
  2026-12-02 (partial): 21 runs p50 0.1 p90 8.8 | consult 2 runs p50 0.2 p90 0.3 | 6.1 seat-h, 43 leases
```

## Docker/build/smoke checks

```text
Not run. No image change (Python and a bind-mounted shell script).
```

## Review findings fixed

- Finding: read-only shim let an unknown subcommand (extension, alias) through.
  - Fix: unknown first word counts as a write in read-only mode.
  - Evidence: `test_read_only_refuses_an_extension_or_alias`.
- Finding: the covers line sat outside the carry cap and could squeeze threads below their minimum room.
  - Fix: its length comes out of the carry's room.
  - Evidence: `test_a_long_covers_line_shrinks_neither_the_notes_nor_the_thread_floor` (fails with `covers_chars` removed from `carry_room`: thread budget 5234 < 8000); `test_carried_notes_with_no_room_are_dropped_with_a_warning_not_silently`.
- Finding: covers wording was wrong when #4205's stale-diff note is on the diff.
  - Fix: reworded; `_diff_heads` reads the header under the note.
  - Evidence: `test_the_recorded_head_is_the_one_orion_read_when_the_refresh_failed`.
- Finding: an apply that raised part-way lost its heads.
  - Fix: read at start, pop only when the apply ends.
- Finding: `nothing_fits` rounds leaked `_round_heads` entries.
  - Fix: set after that check; popped on `round_already_applied`.
- Finding: hook error path could fail open if reading the payload raised.
  - Fix: falls back to the serialized payload.
  - Evidence: `test_read_only_error_path_fails_closed_when_the_payload_cannot_be_read`.
- Finding: `.env` parse ignored `export` and inline comments.
  - Fix: handled. Evidence: `test_env_file_value_handles_export_and_comments`.
- Finding: shim comment overstated the guard. Fix: says it is one layer, not a seal; #4246 tracks the token.
- Finding (keep-up review of r1 fixes, pre-existing): a gh call right after a quote (`bash -c "gh pr comment ..."`) passed both hook checks.
  - Fix: `"` and `'` may open a gh call in `_GH_CALL`.
  - Evidence: `test_layer2_a_write_inside_a_quoted_shell_string_is_held`.
- Finding (pre-existing): a `-h` flag value makes a real write skip the bot token. Filed #4247.
- Finding (Orion on merged #4141, thread ccd0398781bc): a script written with the Write tool and run as `bash notes.sh` never shows `gh` to the Bash hook, so on main a write inside it is not stopped.
  - Fix: none needed beyond this PR. The shim on PATH sees the turn's `ORION_GH_READ_ONLY=1` in the script's own children and refuses the write.
  - Evidence: `test_read_only_catches_a_gh_call_inside_a_written_script` (48579d9af). It fails against origin/main's shim (the write runs, `after=0`) and passes here. Review subagent on the merge (21a919edc) and this test: no material findings.
- Finding (CI, "Session threads" job): after main brought #4194 (round-up deadline default 18000 s), `test_hub_settings_default_is_pinned` failed because the recon script still pinned 10800 s as Hub's settings default.
  - Fix: `HUB_SETTINGS_DEFAULT_SEC = 18000.0` in `scripts/session_roundup_recon.py`.
  - Evidence: the CI step's four test files, 196 passed locally.

## Restart required

After #4205 and this PR merge (agent deploys, primary main checkout):

```bash
scripts/install_gh_shim.sh && scripts/install_gh_shim.sh --check
scripts/safe_docker_build.sh orion-harness-governor up -d
scripts/safe_docker_build.sh orion-hub up -d
scripts/safe_docker_build.sh orion-cortex-orch up -d
```

The shim is a single-file bind mount: containers keep the old file until they are recreated.

## Risks / concerns

- Severity: low. Concern: the shim is the host's `gh` for every Claude session. Mitigation: normal-session behavior compared old vs new by the reviewer (same exit codes and output); tests cover both modes.
- Severity: low. Concern: a deliberate bypass of read-only (gh.real, `env -u`, raw HTTP with the token). Mitigation: accepted; #4246.
- Severity: low. Concern: `head_sha` is lost if Hub restarts mid-round. Mitigation: `head_recorded: false` says so.
- UNVERIFIED: no live round-up has yet run with the shim guard, the covers line, or the per-round record. Proof after deploy: a round-up turn's meta has `head_sha`; `docker exec orion-athena-harness-governor grep -m1 '^# orion-gh-shim:' /usr/local/bin/gh` prints 8 (#4077 standing check).
- Q6 proof (restated, r1 Q5): join the turn's own id, not the round's. `select count(*) from gpu_pool_events e join harness_turn_trace h on h.correlation_id = e.turn_correlation_id::text where h.workflow like 'session_roundup%' and e.work_class='metacog'`. Live 2026-12-02: 12-01 had 25 of 46 round-up turns take a metacog lease (role fast, gpu3); the last one was 06:59Z on 12-02; 0 of 46 round-up turns since 07:00Z (main's #4131 skip). After deploy this query must stay 0. The round's uuid5 never appears on a model call, so a query on it reads 0 whatever happens.
- Anyone with docker or host psql access reads the round-up tables as postgres today; `orion_readonly` cannot (#4171). The `rounds` readout uses that same psql path.
- Merge order with #4268: both change the same `_GH_CALL` line in `orion/fcc/mesh_edge_hook.py`. `git merge-tree` shows a one-line content conflict once #4268 lands. Resolve by keeping this PR's line: it already has #4268's spaces-or-tabs-only rule, plus quotes and `gh.real`.
- Issues opened: #4246 (follow-up, accepted risk), #4247 (bug). Issues commented (r1): #4287, #4289, #4290, #4291, #4171. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4254

🤖 Generated with [Claude Code](https://claude.com/claude-code)
