# Self-monitor: follow-ups from Orion's round 2 on #4137 (retro game-line split)

Follows #4137 (merged and deployed). Answers Orion's round-2 review on session thread 006cbc7aa2a6.

## Summary

- Orion can read its own hourly self-monitor history. A grant file gives the read-only role SELECT on `substrate_self_monitor_history`. It applies after merge (one command below). It is not applied yet.
- When more game lines are left out as receipts than are graded, the faculty's reasons now say "graded side going dark: G graded, L left out". The receipt reason names the real case: "lines to a guest, or in a sitting nobody announced (it may be Juniper; ...)".
- The Hub logs `retro_line_unannounced line_id=... sitting=...` for each line said while nobody told the page who plays. Those are the lines that would hide a Juniper sitting.
- A test fails if a split doer (`hub.retro_commentary`) is listed in `config/grammar/output_used_families.yaml`. That file arrives with #3953 Patch 1b. Until then the test skips. The self-monitor workflow now runs when `config/grammar/**` changes.
- The gate: `ActGate.decide_act(act)` takes the act about to open and reads its signal, so a caller cannot gate a guest line on the Juniper record. A split doer asked with no signal is admitted as unknown and logged. Both gate branches on the split doer are now tested.
- A faculty that appears while the organ is already running writes one `faculty_status_changed` row (from none to its status). Before, a new faculty that arrived `reliable` wrote nothing. `juniper.reachable` is now named "guesses that a non-Orion chat message arrives within the hour" until #4130 adds a real author field.

## Outcome moved

Read-only replay on live Postgres, main and branch at the same minute (2026-12-02 11:01Z, 7 days): 63 faculties on both. Only one faculty differs, and only in its reason text:

```text
main    act.hub.retro_commentary.say  142 graded  unreliable  "left out 13 of 155 settled rows: lines to a guest or nobody named (...)"
branch  act.hub.retro_commentary.say  142 graded  unreliable  "left out 13 of 155 settled rows: lines to a guest, or in a sitting nobody announced (it may be Juniper; ...)"
```

No "going dark" line today: 142 graded against 13 left out.

Census, 30 days of `retro_line` joined to the act. Left-out lines: 13 to a guest, 6 to Juniper from 2026-11-24 (before `juniper_replied` existed). One line had no player on the line itself (outcome `no_frames`, no act), but its sitting says `juniper`. So 0 left-out lines came from an unannounced sitting.

Unannounced sittings (re-checked 2026-12-02 13:00Z for Orion's r1): 28 in 30 days. 26 are backfilled (2026-11-08 to 11-16) and 2 are live (2026-11-25, 11-27). All 28 hold 0 lines: the first `retro_line` row is 2026-11-24, after every backfilled sitting, and the 2 live ones produced no lines. That is how "26 backfilled unannounced sittings" and "0 left-out lines from an unannounced sitting" are both true.

Grant check, live: `has_table_privilege('orion_readonly','substrate_self_monitor_history','SELECT')` = f today (676 rows).

## Current architecture

The self-monitor organ (`orion/self_monitor`) grades closed acts per faculty. #4137 split the retro game line by signal: lines to Juniper are graded; lines to a guest are left out as receipts and counted on the reasons. The act gate maps ledger rows by signal, but a caller had to pass `signal_id` by hand. The host wrote a status row on first sight only for notable statuses.

## Architecture touched

`orion/self_monitor` (collect, adapters, gate, host, names), one Hub log line, one grant SQL file, one workflow path filter. No schema, no bus channel, no env key.

## Files changed

- `scripts/sql/2026-12-02_grant_orion_readonly_self_monitor_history.sql`: read grant for orion_readonly (not applied).
- `orion/self_monitor/adapters.py`: receipt reason text; `is_split_doer`.
- `orion/self_monitor/collect.py`: "graded side going dark" reason, counted only from split receipts.
- `orion/self_monitor/gate.py`: `decide_act`; a split doer with no signal is admitted as unknown.
- `orion/self_monitor/host.py`: a faculty that appears while the carry is non-empty writes a row.
- `orion/self_monitor/names.py`: `juniper.reachable` plain name.
- `services/orion-hub/scripts/act_emit.py`: `retro_line_unannounced` log.
- `orion/self_monitor/tests/test_self_monitor_split_followups.py`, `orion/self_monitor/tests/test_self_monitor_reachable.py`, `services/orion-hub/tests/test_retro_prime_attention_hub.py`: tests.
- `.github/workflows/self-monitor-tests.yml`: run on `config/grammar/**`.
- Orion r1 (Q3): `adapters.Masked` has a `receipt` flag; `collect` counts "going dark" from that flag, not from the reason text. Test: `test_a_reworded_receipt_reason_still_counts_toward_going_dark` (fails on the old text match).

## Schema / bus / API changes

- Added: `ActGate.decide_act(act, *, now, job_key=None)`; `adapters.is_split_doer`.
- Removed: none
- Renamed: plain name of `juniper.reachable` (display text only; the id is unchanged).
- Behavior changed: `decide()` with no signal on a split doer admits as unknown (no caller gates this doer today). A newly appearing faculty writes one `faculty_status_changed` row; the first evaluation on an empty carry stays quiet.
- Compatibility notes: `faculty_status_changed` rows with `from: null` already exist for notable first sights; readers (`temporal_self/sources.py`, `arcs.py`) accept any status.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. python -m pytest -q orion/self_monitor/tests                         194 passed, 1 skipped (the Patch 1b file is absent)
cd services/orion-hub && pytest -q tests/test_retro_prime_attention_hub.py          10 passed
cd services/orion-actions && pytest -q tests/test_self_monitor_journal_gate.py tests/test_act_emit.py   28 passed
PYTHONPATH=. python -m pytest -q orion/temporal_self/tests                        388 passed
cd services/orion-thought && pytest -q tests/test_self_track_record_cue.py evals/test_self_track_record_truth_eval.py   16 passed
pytest tests/test_orion_readonly_sky_trail_grants_sql.py tests/test_blind_experiment_arms_sql.py ... (grant/sql scans)  41 passed
Mutation check: undoing each of the four fixes fails 1-2 tests in test_self_monitor_split_followups.py.
```

## Evals run

```text
Self-track-record truth eval (services/orion-thought/evals/test_self_track_record_truth_eval.py): passed.
Live replay, main vs branch on the same DB (python -P -m orion.self_monitor.report --json): only the retro line's reason text differs.
```

## Docker/build/smoke checks

```text
Not run: no dependency, port, or compose change. Code reaches runtime through the normal rebuild of orion-durable-runs and orion-hub after merge.
```

## Review findings fixed

- Finding: "going dark" also fired for `juniper.reachable`, whose left-out hours are not split receipts.
  - Fix: count only reasons from `RECEIPT_SPLITS`.
  - Evidence: `test_a_non_split_mask_never_reads_as_going_dark`.
- Finding: a Patch 1b PR that only adds the YAML would not trigger the self-monitor workflow.
  - Fix: `config/grammar/**` added to both path lists.
  - Evidence: `.github/workflows/self-monitor-tests.yml`.
- Finding: the overlap check matched exact strings only (`act.hub.retro_commentary.say` would slip through).
  - Fix: substring match on the actor.
  - Evidence: `test_the_overlap_check_sees_an_actor_in_any_yaml_shape`.
- Finding: `decide_act` turned a missing signal into "", which skipped the guard.
  - Fix: guard tests `not signal_id`; `decide_act` passes None.
  - Evidence: `test_no_signal_on_a_split_doer_is_admitted_never_judged_on_the_juniper_record`.

## Restart required

```bash
# after merge, from the clean primary main checkout:
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-02_grant_orion_readonly_self_monitor_history.sql
# then rebuild orion-durable-runs and orion-hub through scripts/safe_docker_build.sh (docs/agent-contract/docker-deploy.md)
```

## Risks / concerns

- Severity: low. Concern: the "appeared" row fires again if a quiet faculty leaves the 7-day window and comes back. Mitigation: once per return, tested; a returning faculty usually reads unknown first, which writes nothing.
- Severity: low. Concern: a dark graded side is said only in the reasons, not in the cue or a self-question. Mitigation: filed #4216.
- UNVERIFIED: the grant, the `retro_line_unannounced` log line and the appeared row on the live path, until merge and deploy. Tracked in #4271 (verify-live).
- The grant is not applied by the post-pull path (GRANT is not on the auto-apply allowlist; #4236 re-applies only the act-outcome view file). The agent applies it right after merge.
- Issues: opened #4271; commented evidence on #4130.
- Issues: closed #4181 with Orion's own live evidence. Opened #4216. Commented on #4179 (the lag-1 check must gate `reliable`, not only report).

## PR link

(this PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
