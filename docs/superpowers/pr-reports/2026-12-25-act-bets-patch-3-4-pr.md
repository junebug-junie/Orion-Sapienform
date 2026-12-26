## Why this exists

Prime still cannot see how its acts went, or who used them. After paintings, looks, and sleeps started betting that another part of Orion would use the output, the frame, hunger, self-inquiry, and the now still ignore that record. This branch builds the missing readers and ships them switched off.

## The broader arc

This belongs to acts that bet on their consequences: `docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md` (issue #3953). That arc wants each act to bet that its output will be used, then let Prime, hunger, and introspection read the result. Shared-bet Patch D in `docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md` is the same Prime line: read FacultyRecordV1 P(hit).

## What came before

- PR #3994 added the `output_used` signal and its grader. This patch reads that grade; it does not change it.
- PR #4103 made act surprise `-ln q(y)`. That is why `action_outcome` can now rank by `surprise_nats`.
- PR #4100 held a faculty's old grade until a new bet key has 30 answers. The track-record line reads that faculty record.
- PR #4263 turned the `output_used` bet on for paintings, Retro looks, and sleeps. Issue #4259 still tracks the live verify of that switch.
- PR #5924 put Understanding's standing picture in Prime's frame. This rebase kept that picture, the look pins, and the new wants prompt flags.

## Related tickets

- Prime has no frame line that names who used each act kind, and hunger still holds every `output_used` surprise. Issue #4631. Closed as not planned on 2026-12-22, not finished.
- Self-inquiry does not yet take the day's most surprising act outcome as a question seed, and the organ registry still treats act surprise as if it drifted with age. Issue #4632. Closed as not planned on 2026-12-22, not finished.
- Live verify of the Patch 1b `output_used` switch is still open, including dream.cycle cite lag. Issue #4259. Building this branch switched off does not require that gate to pass.
- The act-effect posterior never forgets, so a stated hit rate can lag the current used-rate. Issue #4010. Closed as not planned. This patch does not give the posterior a half-life. The track-record line still names readers; the rate can lag.
- The learned chooser needs decisions with real outcomes. Issue #3433. Closed as not planned. This patch does not build that chooser.

## What this changes

Nothing a person or Orion can see while the switch stays off. After someone flips `ACT_CONSEQUENCE_READERS_LIVE` to True and redeploys, Prime's frame can show a track-record line with readers named, hunger can wake when a family's used-rate drops and name the reader who stopped, self-inquiry can seed from the day's top-surprise unused or unexpected-used act, surprising act outcomes can rank in the now, and the daily roundup can watch say-reply and ask-answer rates against cite rate.

## What this does not do

It does not turn the switch on. It does not deploy, restart, or apply the new mind database grants. It does not change `output_used` grading, whole-arc credit, or family weights. It does not add a ledger or a channel. It does not claim that a live thought cites an `action_outcome`.

## Summary

- One code switch, `ACT_CONSEQUENCE_READERS_LIVE = False` in `orion/act_consequence.py`. Every live reader uses that constant. There is no env flag, so two processes cannot disagree.
- While the switch is off: Prime's frame is unchanged, hunger still holds `output_used` acts, self-inquiry seeds are unchanged, and now ranking ignores the new `action_outcome: surprise_nats` rule.
- Patch 3, behind the switch: track-record line from FacultyRecordV1 plus the open or last goal episode; week-over-week used-rate drop at p < 0.05 that names the reader; hunger and the chooser still do not read the posterior until at least 3 citing organs and none above 70%.
- Patch 4, behind the same switch: self-inquiry seed from the day's top-surprise `output_used` action_outcome; now ranking of `action_outcome` by surprise; Goodhart watch on say→juniper_replied and ask→juniper_answered.
- Mind role SQL in the repo now grants SELECT on `experience_use`, `field_goal_episode`, and `act_downstream_use`. Those grants were not applied live.
- Rebased onto `origin/main` at `f80253a739`. Hunger SQL hold now lives in `orion/prime/hunger.py`. Relief still uses an always-hold SQL text. Look pins stay in the now include list. Pin cap stays 3 while the switch is off.

## Outcome moved

No live behavior moved. The off-path tests and eval show the frame, hunger hold, seed, ranking, and roundup stay as they are. The on-path fixtures show the line, the seed, the ranking, and the hunger gate. Live proof stays UNVERIFIED until the switch is on and the services are redeployed.

## Current architecture

Patch 1b already writes `output_used` closes and real act surprise. Hunger holds those surprises (`HELD_ACT_SIGNAL` in `orion/prime/hunger.py`) until Patch 3. Main now keeps that hold in shared SQL (`HUNGER_COUNTS_SQL`) used by durable-runs hunger and, before this branch, by relief. `config/integration/organs.yaml` left `action_outcome` without a magnitude because the old comment said surprisal drifted with age. That comment was stale after PR #4103. Self-inquiry picked from its existing question pool. The roundup had no Goodhart line for say and ask.

## Architecture touched

- Switch and helpers: `orion/act_consequence.py`
- Prime frame and reads: `orion/prime/thought.py`, `orion/prime/reads.py`, `services/orion-mind/app/prime_loop.py`
- Hunger: `orion/prime/hunger.py`, `services/orion-durable-runs/app/main.py`, `services/orion-durable-runs/app/temporal_self_store.py`, `services/orion-durable-runs/app/relief_store.py`
- Now ranking: `orion/temporal_self/now.py`, `config/integration/organs.yaml`
- Self-inquiry: `services/orion-hub/scripts/curiosity_investigation.py`
- Roundup: `orion/dig/organs.py`
- Hunger schema: optional `signal_id`, `verdict`, and `use_drops` on the hunger read, omitted while empty or while the switch is off
- Mind reads: `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_mind.sql`

## Files changed

- `orion/act_consequence.py`: switch, track-record line, citing-organ gate, use-drop, seed, ranking gate, Goodhart line, SQL
- `orion/prime/hunger.py`: hold stays while off; SQL hold is switch-gated; relief keeps an always-hold SQL text; on path uses the citing-organ gate and verdict wording
- `orion/prime/thought.py`: track-record section after the attention-schema line; cite ids; `act_track` prompt flag
- `orion/prime/reads.py`: lists the track-record section only while the switch is on
- `orion/prime/tests/test_act_consequence_patches.py`: off and on fixtures
- `orion/prime/tests/test_prime_reads.py`: places the new frame inputs
- `orion/prime/tests/test_prime_look.py`: look off-path hash leaves `act_track` off
- `orion/prime/evals/run_act_consequence_eval.py`: off and on eval
- `orion/temporal_self/now.py`: drops `action_outcome` magnitude while off; pin cap stays 3 while off
- `orion/schemas/temporal_self.py`: optional hunger fields, omitted when empty
- `orion/dig/organs.py`: Goodhart query and line only while on
- `config/integration/organs.yaml`: lists `action_outcome: surprise_nats`; stale age-drift comment updated
- `config/integration/postgres_table_writers.yaml`: mind reads the three tables
- `scripts/sql/2026-12-11_create_role_orion_mind.sql`: GRANT SELECT those tables; not applied live
- `services/orion-mind/app/prime_loop.py`: fills the line only while on; pins look ids, hunger ids, and track-record ids into the now
- `services/orion-durable-runs/app/temporal_self_store.py`: uses shared hunger SQL; hold stays while off
- `services/orion-durable-runs/app/relief_store.py`: reads `HUNGER_COUNTS_SQL_RELIEF`, so the output_used hold stays even if the switch flips
- `services/orion-durable-runs/app/main.py`: citing gate, use-drop rows, pin cap
- `services/orion-hub/scripts/curiosity_investigation.py`: seed only while on
- `docs/superpowers/pr-reports/2026-12-25-act-bets-patch-3-4-pr.md`: this report

## Schema / bus / API changes

- Added: optional `signal_id` and `verdict` on `HungerSurpriseV1`; optional `use_drops` on `TemporalHungerInputsV1`. All omitted while empty, so an older `extra=forbid` reader still accepts the dump while the switch is off.
- Removed: none.
- Renamed: none.
- Behavior changed: none while the switch is off. On path is listed under What this changes.
- Compatibility notes: no new bus channel. No new ledger.

## Env/config changes

- Added keys: none. The switch is a code constant, the way `STREET_RHYTHM_SHADOW` works.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not needed. `python3 scripts/sync_local_env_from_example.py --check` exited 0.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=<worktree> .venv/bin/python -P -m pytest orion/prime/tests/test_act_consequence_patches.py -q
  37 passed, 1 skipped  (Postgres citing fixture skips: ORION_ADMISSION_TEST_DSN unset)

PYTHONPATH=<worktree> .venv/bin/python -P -m pytest orion/prime/tests orion/dig/tests/test_organs.py -q
  1349 passed, 1 skipped

PYTHONPATH=<worktree> .venv/bin/python -P -m pytest orion/temporal_self/tests/test_now.py orion/prime/tests/test_prime_hunger.py orion/prime/tests/test_prime_reads.py -q
  136 passed

PYTHONPATH=<worktree> .venv/bin/python -P -m pytest orion/prime/tests/test_prime_look.py -q
  97 passed

services/orion-mind: pytest tests/test_prime_loop.py tests/test_prime_hunger_loop.py tests/test_prime_look_loop.py tests/test_prime_now.py -q
  145 passed

services/orion-durable-runs: pytest tests/test_prime_hunger_inputs.py tests/test_experience_now.py tests/test_relief_store.py tests/test_prime_hunger_sql_postgres.py -q
  27 passed, 7 skipped (no DSN)

services/orion-hub: pytest tests/test_curiosity_self_inquiry.py -q
  60 passed

pytest tests/test_d1_swing1_role_sql.py tests/test_d1_swing2_role_sql.py tests/test_d1_swing3_role_sql.py tests/test_d1_swing4_role_sql.py tests/test_check_postgres_table_writers.py -q
  79 passed

python scripts/check_integration_seam.py --require-base
  OK

python scripts/check_env_template_parity.py
  PASS

python scripts/sync_local_env_from_example.py --check
  exit 0

Switch proof:
  ACT_CONSEQUENCE_READERS_LIVE is False
  readers_live() is False
  magnitude_rule_for("action_outcome", "surprise_nats") is None
  load_organs().magnitude_rule.get("action_outcome") is None
  is_held_output_used_act(...) is True
  now_pin_cap() is 3
```

## Evals run

```text
PYTHONPATH=<worktree> .venv/bin/python -P orion/prime/evals/run_act_consequence_eval.py
  all checks passed; live cite of action_outcome remains UNVERIFIED while the switch is off

PYTHONPATH=<worktree> .venv/bin/python -P orion/prime/evals/run_prime_frame_eval.py
  all PASS

PYTHONPATH=<worktree> .venv/bin/python -P orion/prime/evals/run_prime_hunger_replay.py
  all PASS

PYTHONPATH=<worktree> .venv/bin/python -P -m pytest orion/integration/evals/test_now_ablation_eval.py -q
  12 passed

orion/prime/evals/run_prime_hunger_surprisal_replay.py
  UNVERIFIED: needs docker exec into the live SQL container; not run
```

## Docker/build/smoke checks

```text
No Docker build. No live service was deployed, restarted, or stopped.
Live GRANT apply: not done. Production write needs Juniper's yes.
```

## Review findings fixed

- Finding: citing SQL counted cites on the `action_outcome` grade row.
  - Fix: join the act's own-organ experience by `correlation_id` and kind, same as the grader; seed cites refused; downstream use counted.
  - Evidence: `test_citing_sql_joins_the_acts_own_organ_experience_not_the_grade_row`
- Finding: orion-mind could not SELECT the tables the track-record read needs.
  - Fix: registry reads plus regenerated mind role SQL. Live GRANT not applied.
  - Evidence: `test_mind_registry_and_role_sql_grant_the_track_record_reads`; role SQL equals `render_role_sql`
- Finding: relief store lifted the hold if the switch flipped, without the citing-organ gate.
  - Fix: relief keeps the unconditional hold, now through `HUNGER_COUNTS_SQL_RELIEF`.
  - Evidence: `test_relief_store_keeps_the_output_used_hold_even_if_the_switch_flips`
- Finding: hunger said an output was used from `signal_id` alone.
  - Fix: wording follows stored `claim_upheld` / verdict.
  - Evidence: `test_on_path_surprise_need_does_not_say_nobody_used_an_output_used_act`
- Finding: drop SQL omitted downstream use; citing SQL was looser than the grader.
  - Fix: drop SQL unions downstream use and start-at bounds.
  - Evidence: `test_drop_sql_includes_the_downstream_use_path`
- Finding: dominant-reader removal counted cites, not acts.
  - Fix: `used_acts` counts acts.
  - Evidence: `test_use_drop_without_dominant_counts_acts_not_cites`
- Finding: seed wording assumed every action_outcome was `output_used`.
  - Fix: seed SQL and `action_outcome_seed` require `output_used`.
  - Evidence: `test_on_path_self_inquiry_can_seed_from_top_surprise_action_outcome`
- Finding: track-record P(hit) called `gate.begin`, which clears the probe batch.
  - Fix: read `gate._read_view`.
  - Evidence: `test_track_record_reads_the_published_view_without_resetting_the_act_gate`
- Finding: track-record cites were not pinned into the now, so `record_use` dropped them.
  - Fix: read the line before the now; pin those ids; pin cap stays 3 while off. Rebase kept main's look pins in the same include list.
  - Evidence: `test_track_record_ids_are_pinned_into_the_now_read`, `test_off_path_now_pin_cap_stays_three`
- Finding: the track-record line could name non-act faculties.
  - Fix: keep only `act.*` names.
  - Evidence: `test_families_keep_only_act_faculties`
- Finding: week-over-week drop counted void closes as unused.
  - Fix: SQL and Python skip `void:` notes.
  - Evidence: `test_drop_sql_and_rows_skip_void_closes`
- Finding: citing-organ gate counted downstream sites as organs.
  - Fix: gate uses experience-path organs only; the line may still name downstream readers.
  - Evidence: `test_citing_organ_gate_counts_organs_not_downstream_sites`
- Finding: Postgres citing fixture lacked `outcome_note`.
  - Fix: add the column.
  - Evidence: fixture CREATE TABLE; DSN run still skipped locally
- Finding: rebase onto current main moved the hunger hold into shared SQL, so the relief source check no longer saw the hold text, and the look off-path hash treated `act_track` as an always-on flag.
  - Fix: relief reads `HUNGER_COUNTS_SQL_RELIEF`; the look hash leaves `act_track` off.
  - Evidence: patch tests 37 passed, 1 skipped; look tests 97 passed

## Restart required

```text
No restart required while the switch stays off.
```

If the switch is later turned on, after Juniper's yes: apply the mind SELECT grants, then redeploy orion-mind, orion-durable-runs, and orion-hub. Do not turn the switch on in this branch.

## Risks / concerns

- Severity: high for a later flip, none while off.
  Concern: live cite of an `action_outcome` is UNVERIFIED. Mind cannot SELECT the three tables until the grants are applied. Postgres row proof skipped locally.
  Mitigation: leave the switch off. Apply grants only with Juniper's yes.

- Severity: medium.
  Concern: FacultyRecordV1 P(hit) can lag because the posterior never forgets (issue #4010). The line still names readers.
  Mitigation: do not treat the percent as the current used-rate.

- Severity: medium.
  Concern: danger 3 counts citing organs. Live credited uses have often been the downstream path. After a flip, hunger may keep holding until three organs cite.
  Mitigation: fail closed. Do not count downstream sites as organs.

- Severity: medium.
  Concern: open PR #5972 touches `organs.yaml`, `postgres_table_writers.yaml`, `orion/prime/hunger.py`, `orion/prime/reads.py`, `orion/prime/thought.py`, `test_prime_look.py`, durable-runs `main.py`, and mind `prime_loop.py`. Open PR #5976 touches `organs.yaml`, `temporal_self.py`, `now.py`, and durable-runs `main.py`. Open PR #5975 touches `postgres_table_writers.yaml`. Merge order matters.
  Mitigation: this branch is rebased onto `origin/main` at `f80253a739`. Later merges of those PRs may need another rebase.

- Severity: low.
  Concern: issue #4259 is still open. Dream.cycle cite lag fails the rollout gate.
  Mitigation: building switched off does not require that gate. Do not turn the switch on.

## PR link

Draft pull request opened after this report. URL filled in after `gh pr create --draft`.
