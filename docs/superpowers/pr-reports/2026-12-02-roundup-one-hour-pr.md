## Summary

- Orion gets up to one hour of working time per PR review attempt, as Juniper asked on 2026-12-01.
- `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC` goes from 1800 to 4320. That is 60 minutes of tool loop, plus about 6 minutes of warm-up, the 330 s write-up reserve, and 30 s grace.
- `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC` goes from 10800 to 18000, so three 72-minute attempts still fit in one round.
- This is config only. #4141 (merged and deployed 2026-12-02 08:06 UTC) made every consumer accept it first. Follow-up from #4182.

## Outcome moved

Before this change, a review that ran past 24 minutes of work was cut short. With this change, Orion can work up to 60 minutes before writing up.

## Current architecture

Hub's round-up loop submits a durable run per round. Each attempt's turn budget comes from `HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC`. The brief allows up to 7200 s since #4141.

## Architecture touched

orion-hub config, two log lines (Hub round-up loop, held-turn budget in `orion/hub/turn_orchestrator.py`), plus a comment in orion-durable-runs.

## Files changed

- `services/orion-hub/.env_example`, `app/settings.py`, `docker-compose.yml`, `README.md`: the new values 4320 and 18000.
- `services/orion-durable-runs/app/run_acts.py`: a stale comment about attempt length (review finding).

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: round-up attempts can run up to 72 minutes.
- Compatibility notes: needs the 7200 s brief cap from #4141, which is now live. If Hub is rolled back to before #4141, every round fails at brief validation, and that failure is logged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: `sync_local_env_from_example.py --force-keys HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC,HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC orion-hub`. Backup at `~/.orion/env-backups/orion-hub.env.20261202T080800Z`. `--check` ok.
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && pytest -q tests/test_curiosity_held_turn_finalize.py tests/test_session_roundup_loop.py tests/test_reading_turn_listener.py tests/test_curiosity_investigation.py tests/test_turn_orchestrator_{cockpit_hops,ws_frames,utterance_origin}.py -> all passed (Postgres variants skip locally, run in CI)
cd services/orion-hub && pytest -q tests/test_session_roundup_loop.py  -> 76 passed, 54 skipped (the Postgres variants run in CI)
```

## Evals run

```text
None. Round-ups have no eval harness. Live proof is tracked in #4133.
```

## Docker/build/smoke checks

```text
None run. Config only. Hub picks the values up when it restarts.
```

## Review findings fixed

- Finding (Orion review 1, Q1): the `session_roundup` act still said "ESTIMATE ... no completed runs yet", but 155 runs had completed.
  - Fix: the comment and the criterion text now give the measured first-grant-to-completed spread (p50 686 s, p90 2667 s, p99 8586 s, max 8989 s, all on the old 1800 s attempt). The 21600 s horizon stays: it is above the 18000 s deadline.
  - Evidence: `durable_admission_runs` + `durable_resource_events` queried live 2026-12-02; `tests/test_run_acts.py` 46 passed.
- Finding (Orion review 1, Q5): the rollback line said "set the two keys back", which fails silently where the keys are unset.
  - Fix: the Risks section states the rollback exactly.
- Finding: the comment in `run_acts.py` still said "3 attempts x 1800 s fits in 6000 s".
  - Fix: the comment now says 3 x 4320 s = 12960 s. The 21600 s horizon stays above the 18000 s deadline.
  - Evidence: the subagent review found no functional problems. It checked the schema cap (7200), the durable-runs attempt timer, the harness RPC waits (8300 and 8940 s), the reserve math (exactly 3600 s of tool loop), and the recon overdue bound (18000 + 1800).

- Finding (Orion review 2, Q2): when carried cut-short text shrinks a round's prompt budget, nothing logged it.
  - Fix: `session_roundup_loop._submit` logs `session_roundup_carry_budget roundup= carry_chars= budget= threads_budget= taken= left_held=` for every round that carries.
  - Evidence: `test_a_carried_round_logs_what_the_carry_took_from_the_prompt_budget`. Live today: no carried rounds (0 `session_roundup_resumed` lines, recon carry_pending=0).
- Finding (Orion review 2, Q4): the 330 s reserve could not be checked per attempt.
  - Fix: `turn_orchestrator._held_turn_budgets` logs `held_turn_budget corr= motor_sec= reply_budget_sec= finalize_gap_sec=` per held turn. The reserve itself was already enforced at runtime (#4126); sizing it from data is #4274.
  - Evidence: three new tests in `test_curiosity_held_turn_finalize.py`. Subagent review: no material findings; its one nit (deadline but no motor budget) is now tested.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub up -d   # from the primary main checkout after merge (the post-pull rebuild does this)
```

## Risks / concerns

- Severity: medium
- Concern: three rounds at once can now hold agent seats for up to 72 minutes each, so Orion's curiosity and memory work waits longer.
- Mitigation: `scripts/session_roundup_recon.py seats`, with the before/after comparison in #4142.
- Rollback, stated exactly: the new numbers are also the code defaults (`settings.py`) and the compose fallbacks, so deleting the keys does NOT roll back. The live `services/orion-hub/.env` pins both keys (4320, 18000; `docker exec orion-athena-hub printenv` shows the same), so rollback there is: set them to 1800 and 10800 in that file and restart Hub. On a host whose `.env` lacks the keys, rollback is reverting this PR. This is deliberate: `.env_example` and the defaults must match the live intended value.

Issues: closes #4182 once deployed. From Orion's review 2: opened #4273 (seats readout per family + backlog depth), #4274 (size the finalize reserve from round-up data), #4275 (needs-juniper: accept up to 3 x 72-min holds). Opened #4224 (a thread cut short every round never fails; no wait age shown), from Orion's review Q3.

## PR link

(this PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
