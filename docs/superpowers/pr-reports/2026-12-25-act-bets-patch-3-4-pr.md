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
- Mind role SQL in the repo now grants SELECT on `experience_use`, `field_goal_episode`, and `act_downstream_use`. Those grants are not live yet; ordinary rights for a service's own login go in with the pull.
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
- `orion/schemas/temporal_self.py`, `orion/schemas/registry.py`: optional hunger fields (`signal_id`, `verdict`), typed `HungerUseDropV1` / `HungerUseDropWeekV1` models on `use_drops` (omitted when empty)
- `orion/dig/organs.py`: Goodhart query and line only while on
- `config/integration/organs.yaml`: lists `action_outcome: surprise_nats`; stale age-drift comment updated
- `config/integration/postgres_table_writers.yaml`: mind reads the three tables
- `scripts/sql/2026-12-11_create_role_orion_mind.sql`: GRANT SELECT those tables; not applied live
- `services/orion-mind/app/prime_loop.py`: fills the line only while on; pins look ids, hunger ids, and track-record ids into the now
- `services/orion-durable-runs/app/temporal_self_store.py`: uses shared hunger SQL; hold stays while off
- `services/orion-durable-runs/app/relief_store.py`: reads `HUNGER_COUNTS_SQL_RELIEF`, so the output_used hold stays even if the switch flips
- `services/orion-durable-runs/app/main.py`: citing gate, use-drop rows, pin cap
- `services/orion-hub/scripts/curiosity_investigation.py`: seed only while on
- `orion/grammar/output_used_families.py`, `orion/grammar/output_used.py`: `act_output_kinds` moved to the first, unchanged
- `services/orion-mind/Dockerfile`: copies the two registry files the track-record read loads
- `services/orion-durable-runs/tests/test_act_consequence_sql_postgres.py`: every new query on a real Postgres
- `docs/superpowers/pr-reports/2026-12-25-act-bets-patch-3-4-pr.md`: this report

## Schema / bus / API changes

- Added: optional `signal_id` and `verdict` on `HungerSurpriseV1`; optional `use_drops: list[HungerUseDropV1]` (with `HungerUseDropWeekV1`, both `extra=forbid` and registered in `orion/schemas/registry.py`) on `TemporalHungerInputsV1`. All omitted while empty, so an older `extra=forbid` reader still accepts the dump while the switch is off.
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
  see "Keep-up run" below for the current numbers; the Postgres fixture moved to durable-runs, where CI has a database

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

Keep-up run, 2026-12-26, after Orion's first review (disposable local Postgres 16 for the DSN tests):

```text
services/orion-durable-runs: tests/test_act_consequence_sql_postgres.py, test_prime_hunger_inputs.py,
  test_prime_hunger_sql_postgres.py, test_relief_store.py, test_experience_now.py: 39 passed in 6.22s
orion/prime/tests, orion/dig/tests/test_organs.py, orion/temporal_self/tests/test_now.py and the registry tests: 1486 passed in 54.96s
services/orion-mind/tests: 966 passed, 4 warnings in 30.31s
services/orion-hub/tests/test_curiosity_self_inquiry.py: 60 passed in 3.72s
Mutations: putting LIKE 'void:%' back fails 2 of the 4 SQL tests; counting producer closes fails 3 of 4.
Both queries also ran read-only on the live database through scripts/orion_sql_read.py.
```

Round 2 review + merge of `origin/main` (2026-12-26, disposable local Postgres 16):

```text
orion/prime/tests, orion/temporal_self/tests/test_now.py, orion/dig/tests/test_organs.py, orion/schemas/tests: 1581 passed in 29.31s
services/orion-durable-runs (real Postgres 16): test_act_consequence_sql_postgres.py, test_prime_hunger_sql_postgres.py,
  test_prime_hunger_inputs.py, test_relief_store.py, test_experience_now.py: 40 passed in 5.91s (0 skipped)
services/orion-mind: test_prime_loop.py, test_prime_hunger_loop.py, test_prime_now.py: 101 passed in 4.22s
services/orion-hub: test_curiosity_self_inquiry.py: 60 passed in 4.50s
orion/prime/evals/run_act_consequence_eval.py: 16/16 PASS
orion/prime/evals/run_prime_frame_eval.py, run_prime_hunger_replay.py: all PASS
scripts/check_integration_seam.py --require-base: OK
scripts/check_ready_to_pull.py --pr 5979: READY to pull (lists the 3 orion_mind GRANT SELECT statements under pull-applied grants)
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

- Finding (Orion's review, question 7): the weekly drop query could never run. `LIKE 'void:%'` beside parameters makes psycopg raise, so the first flip would have failed every hunger read.
  - Fix: `left(note, 5) <> 'void:'`. The SQL now runs on a real Postgres in the durable-runs CI job.
  - Evidence: `test_act_consequence_sql_postgres.py`, `test_parametrized_sql_has_no_bare_percent_sign`
- Finding (Orion, question 2): an error in the citing read took the whole hunger read down.
  - Fix: it fails closed. `output_used` stays held, no drop is reported, one warning is logged, and the rest of the read is served.
  - Evidence: `test_a_failed_citing_read_keeps_the_hold_and_the_rest_of_the_hunger_read`
- Finding (keep-up run, from question 1): the orion-mind image had no `config/`, so the track-record read would have failed on every thought, grants or not.
  - Fix: the Dockerfile copies `organs.yaml` and `output_used_families.yaml`.
  - Evidence: `test_every_image_that_reads_the_registry_for_the_acts_carries_both_files`. The image was not built.
- Finding (CI job `prime`, red on this branch before the keep-up run too): the same read imported `sqlalchemy`, which orion-mind does not install. It would have failed on every thought.
  - Fix: `act_output_kinds` moved to `orion/grammar/output_used_families.py`, which needs no database library.
  - Evidence: `test_the_track_record_read_needs_no_sqlalchemy`, and the `prime` job, which installs orion-mind's own requirements
- Finding (Orion, question 5): the seed could come from an act that never had an output. Void closes carry no surprise, so they were already out. Failed runs and runs that made nothing (29 of 98 closes in 14 days) do carry one.
  - Fix: the seed, the drop and the Goodhart rate read only closes where an output existed.
  - Evidence: `test_the_seed_is_the_top_surprise_among_closes_that_had_an_output`
- Finding (Orion, question 6): a rate showed with "readers unread".
  - Fix: no reader named, no rate. An actor whose readers are never counted takes no place on the line.
  - Evidence: `test_a_rate_with_no_reader_named_is_not_shown`, `test_an_actor_whose_readers_are_never_counted_takes_no_place`
- Finding (Orion, question 3): nothing said why the citing gate held.
  - Fix: one log line per hunger read, `temporal_self_hunger_citing_gate`, with organs, largest share and cites per actor.
  - Evidence: `test_citing_gate_note_says_why_it_holds`
- Finding (Orion, question 8): the Goodhart cite rate moved with unrelated events and cites.
  - Fix: it is the used share of graded `output_used` acts. An empty window reads as unread, not as "did not rise".
  - Evidence: `test_the_goodhart_cite_rate_is_the_used_share_of_output_used_acts`
- Finding (code review subagent): a failure after the counts were read left the gate open; an unread cite rate read as "did not rise"; actors with no countable readers filled the line.
  - Fix: all three, in the tests above.
- Finding (Orion's round 2 review, Q1): the self-inquiry seed had no surprise floor, so routine closes (~0.19 nats) minted false "I did not expect that" questions.
  - Fix: `TOP_SURPRISE_ACTION_OUTCOME_SQL` requires `e.surprise_nats >= ln(10)` and `< 'Infinity'::double precision`, and `action_outcome_seed` checks `math.isfinite` and `>= SURPRISE_BAR_FLOOR`. A day with nothing over the bar seeds nothing.
  - Evidence: `test_on_path_seed_refuses_surprise_under_the_hunger_bar`, `test_the_seed_is_the_top_surprise_among_closes_that_had_an_output` (real Postgres 16).
- Finding (Orion's round 2 review, Q2): unsplit act faculty keys (`act.thought.painting.make`) pool signals while the readers half counts `output_used` cites only.
  - Fix: keep `output_used` doers out of `SIGNAL_FACULTY_NAMES` (deliberate, pinned by self-monitor tests), and label unsplit faculties as `P(hit) pooled across signals` on the track-record line.
  - Evidence: `test_pooled_faculty_rate_is_not_shown_as_a_used_rate`.
- Finding (Orion's round 2 review, Q4): drop drive `1 - p` put marginal drops at 0.95–1.0, and `ref = use_drop:<actor>:<reader>` re-keyed when the named reader shifted; keying on the actor alone would never re-arm in `track_troughs` and bare `use_drop` damping coupled actors together.
  - Fix: scale drive by relative drop size, key `ref` and `damp_as` on `use_drop:<actor>`, and re-arm `surprise:use_drop:*` in `track_troughs` / `track_rises` only when `hunger_read` is current and 14 days (`USE_DROP_REARM_WINDOW`) have passed since the last wake so a flapping gate cannot re-fire mid-week.
  - Evidence: `test_use_drop_drive_scales_with_the_drop_and_ref_keys_on_the_actor`, `test_use_drop_damps_per_actor_and_rearms_only_after_both_weeks_roll`.
- Finding (Orion's round 2 review, Q5): drop lines said "stopped using" when the reader or family still had uses this week.
  - Fix: say "used them less" / "were used less" (or "used a smaller share" when volume grew while rate fell) with both weeks' counts, reserving "stopped" for zero this week.
  - Evidence: `test_use_drop_says_used_less_when_the_reader_still_used_them`, `test_use_drop_review_fixes_rate_growth_roundtrip_caps_and_guards`.
- Finding (Orion's round 2 review, Q6): `now_pin_cap()` raised the pin cap to 10 for every reader when the switch is on.
  - Fix: scope the extra 7 track-record pins to `organ="prime"` in `now_pin_cap`, `build_now`, `temporal_self_now`, and `prime_loop.py`.
  - Evidence: `test_on_path_extra_now_pins_are_primes_alone`, `test_on_path_only_prime_may_pin_past_three`.
- Finding (Orion's round 2 review, Q7): `LIKE 'act:%%'` used driver-specific escaping, and flipping `ACT_CONSEQUENCE_READERS_LIVE` to True let no-signal act rows through both SQL (`HUNGER_HELD_OUTPUT_USED = "FALSE"`) and `is_held_output_used_act` when the citing gate passed.
  - Fix: use `left(coalesce(e.payload_json->>'dispatch_kind', ''), 4) = 'act:'`, keep `_HUNGER_NO_SIGNAL_ACT_SQL` held in SQL even when live, and return `True` unconditionally in `is_held_output_used_act` for no-signal act rows.
  - Evidence: `test_no_signal_act_row_stays_held_even_when_switch_is_on_and_citing_gate_passes`, `test_prime_hunger_sql_postgres.py` (real Postgres 16).
- Finding (Orion's round 2 review, Q8): `use_drops` crossed the hunger endpoint as untyped `list[dict[str, Any]]`.
  - Fix: add `HungerUseDropV1` and `HungerUseDropWeekV1` (`_Forbid`, registered in `orion/schemas/registry.py`) and test end-to-end from `GET /temporal-self/hunger` into `compute_needs`.
  - Evidence: `test_use_drops_row_shape_is_typed`, `test_hunger_route_emits_typed_use_drops`.
- Finding (Round 2 code review subagent): volume growth (`now_n >= then_n`) inverted count-based reader wording and zeroed single-reader drive; `HungerUseDropWeekV1.used_acts` defaulting to `[]` flipped family drops into single-reader drops on schema round-trip; long actor names exceeded `NeedV1.damp_as` `REF_CAP`; `track_troughs(now=None)` failed open and `track_rises` dropped `use_drop` at 24 h; Postgres `NaN` sorted above finite surprises in `TOP_SURPRISE_ACTION_OUTCOME_SQL`.
  - Fix: rate-based reader selection/drive and share wording; `used_acts: list[list[str]] | None = None` + `_used_without` guard; truncate `damp_as` to `REF_CAP`; fail closed without `now` and hold `use_drop` in `track_rises` for 14 days; add `e.surprise_nats < 'Infinity'::double precision`.
  - Evidence: `test_use_drop_review_fixes_rate_growth_roundtrip_caps_and_guards`, `test_the_seed_is_the_top_surprise_among_closes_that_had_an_output`.

## Restart required

```text
No restart required while the switch stays off.
```

If the switch is later turned on, after Juniper's yes: do it in this order. Do not turn the switch on in this branch.

1. This pull request is deployed first, switched off, on orion-mind, orion-durable-runs and orion-hub. An orion-mind older than this build rejects `signal_id`, `verdict` and `use_drops`, and with them the whole hunger read. So the flip must be its own later deploy, not the same pull.
2. The three mind grants are live. Check: `python3 scripts/orion_sql_read.py "select t, has_table_privilege('orion_mind', 'public.'||t, 'SELECT') from unnest(array['grammar_acts','temporal_self_event','experience_use','act_downstream_use','field_goal_episode']) t"` shows five `t`.
3. Flip, then orion-durable-runs. Check: `GET /temporal-self/hunger?organ=prime` answers 200, its log has `temporal_self_hunger_citing_gate` and not `..._unread`, and orion-mind logs no `prime_hunger_unread`. Until orion-mind follows, a used act that surprises can read "nobody has used it yet".
4. orion-mind. Check: no `prime_act_track_unread`, and the section is in Prime's next frame. If it went before durable-runs, the now would keep only 3 pinned ids and cites of the track-record ids would be dropped.
5. orion-hub, in any order.

## Risks / concerns

- Severity: high for a later flip, none while off.
  Concern: live cite of an `action_outcome` is UNVERIFIED. Mind cannot SELECT the three tables until the grants are live.
  Mitigation: leave the switch off. Follow the order under Restart required.

- Severity: medium.
  Concern: FacultyRecordV1 P(hit) can lag because the posterior never forgets (issue #4010). The line still names readers.
  Mitigation: do not treat the percent as the current used-rate.

- Severity: medium.
  Concern: danger 3 counts citing organs. Live on 2026-12-26 both actors pass (dream.cycle 6 organs, largest 47%; thought.painting 4 organs, largest 43%), on only 15 and 14 cites. So a flip would let these surprises into hunger at once, and a few cites can move the gate either way.
  Mitigation: the log line names the counts at every read. Downstream sites are not counted as organs.

- Severity: medium.
  Concern: the week-over-week drop test sees only a collapse. About 29 painting closes a week at 20% used gives 86% power for a drop to 0% and 19% for a drop to 10%. dream.cycle has about 6 a week, so it is close to blind.
  Mitigation: written into the spec's acceptance checks. No drop reported is not "still used".

- Severity: low.
  Concern: a held citing gate is in the log, not in Prime's frame, so in the frame it still reads as silence.
  Mitigation: the track-record line names the readers and is not gated.

- Severity: low.
  Concern: `origin/main` (including PR #5972, PR #5976, and PR #5983) was merged into this branch; PR #5979 is back to draft while Orion reads Round 2.
  Mitigation: conflicts in `hunger.py`, `thought.py`, and `test_prime_look.py` are resolved and tested.

- Severity: low.
  Concern: issue #4259 is still open. Dream.cycle cite lag fails the rollout gate.
  Mitigation: building switched off does not require that gate. Do not turn the switch on.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5979 (draft)
