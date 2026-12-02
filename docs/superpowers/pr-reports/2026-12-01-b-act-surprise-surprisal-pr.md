# PR report: shared bet primitives Patch B (act surprise is -ln q(y))

Stacked on #4086 (merged 12-02 05:28Z; origin/main merged in).

## Summary

- When an act closes and is graded, its surprise is now "how unlikely was what happened, by the act's own stated chance": -ln q(y). q is the p the act stated when it opened. One miss costs at most 4.6 nats, because q(y) is never read below 0.01.
- Each graded close also writes which unit it used, `surprise_kind = 'surprisal'`, on `grammar_acts` and `substrate_action_outcomes`. B0 (#4086) already copies that into the now, and Prime's hunger reads only those rows.
- A close that is not graded writes no surprise: void, unobservable, not_graded, and the output_used "I made it" close that waits for the resolver.
- The switch is one code constant, `ACT_SURPRISE = "surprisal"` in `orion/grammar/act_ledger.py`. No env flag. Setting it to `"kl"` brings back the old KL path, which a test keeps alive.
- Readers that average surprise now keep the two units apart (`GET /act/ledger`, `report_action_value.py`).
- A close the clock wrote because nobody reported an outcome (`expired` on any signal but `output_used`) is still graded, but keeps the KL with `surprise_kind = 'kl'`. So an act nobody saw never reads as a loud surprise (Orion's review, question 6). An expired `output_used` close stays surprisal: the resolver looked and nobody used the output.
- The now labels each act outcome's surprise unit, and for a surprisal how many closes the chance rests on. Orion's read-only view gains `surprise_kind` (#4102).
- Juniper's option A on #4125: an act close can now say "this act could not run" (`ActOutcomeV1.ran = False`). Such a close is still graded 0, but keeps the KL (`surprise_kind = 'kl'`), so it cannot wake Prime. The producer sets it from its own state, never from note text: the retro look when the GPU pool gave no seat; a durable run that was cancelled, hit its deadline before any attempt failed, or failed because its request reached no listener or got no seat.

## Outcome moved

Before: act surprise was the KL of a posterior update. It was about 0.001 nats for almost every act, so a confident act that failed looked as calm as one that worked. After: a confident miss reads loud. Replay of the last 7 days (2,121 graded closes, 12-01 11:47Z):

- 20 closes reach Prime's bar (s >= ln 10, "stated chance of what happened was 10% or less"): 17 misses and 3 hits. The design's earlier replay said about 12 and 0. The 3 hits are `hub.retro_commentary.say` lines stated at 0.088-0.092 that Juniper engaged with. The bar counts an unlikely hit as news on purpose.
- Misses by family: `hub.retro_watch.look` 12, `durable.session_roundup.ask` 3, `durable.pr_field_note.make` 2.
- Acceptance 3a: 276 closes (13.0%) reach ln 2, from 14 families. The bar is at least 1% from at least 3 families.
- Per-family mean surprise (n >= 30, with mean excess s - H and its calm standard error):

| family | n | hits | mean s | old mean KL | mean excess (SE) | reads |
|---|---|---|---|---|---|---|
| hub.retro_watch.look | 449 | 362 | 0.518 | 0.0012 | +0.058 (0.027) | stale or wrong |
| hub.world_pulse_read.look | 385 | 305 | 0.517 | 0.0002 | -0.051 (0.024) | underconfident |
| actions.journal.make | 230 | 229 | 0.294 | 0.0001 | -0.269 (0.031) | underconfident |
| hub.retro_commentary.say | 157 | 27 | 0.316 | 0.0088 | -0.055 (0.050) | calibrated |
| prime.infer | 153 | 153 | 0.215 | 0.0002 | -0.275 (0.046) | underconfident |
| durable.pr_field_note.make | 122 | 120 | 0.086 | 0.0001 | +0.018 (0.044) | calibrated |
| thought.painting.make | 83 | 83 | 0.001 | 0.0000 | -0.008 (0.050) | calibrated |
| vision.ask.ask | 72 | 56 | 0.534 | 0.0008 | +0.052 (0.068) | calibrated |
| durable.session_roundup.ask | 55 | 52 | 0.245 | 0.0019 | +0.097 (0.081) | calibrated |
| hub.chat_reply.say | 53 | 27 | 0.715 | 0.0018 | +0.044 (0.029) | calibrated |
| durable.self_inquiry.ask | 50 | 50 | 0.015 | 0.0000 | -0.062 (0.072) | calibrated |
| durable.curiosity_investigate.infer | 50 | 50 | 0.040 | 0.0000 | -0.126 (0.088) | calibrated |
| durable.self_sense_eval.sense | 48 | 48 | 0.010 | 0.0000 | -0.047 (0.067) | calibrated |
| hub.outreach.say | 41 | 31 | 0.562 | 0.0014 | -0.057 (0.056) | calibrated |
| thought.dream_hop.make | 33 | 33 | 0.008 | 0.0000 | -0.038 (0.080) | calibrated |

"Underconfident" means the family wins more often than it says. `actions.journal.make` states about 0.72 but hit 229 of 230. That is the stale-p problem the spec names (#4010). It costs about 0.3 nats per hit, below both hunger bars.

**#4125 (round 2).** Same 7-day replay, 12-01 18:35Z, with "could not run" applied (2,190 graded closes):

- Misses over Prime's bar fall from 17 to 2. 91 closes that could not run keep the KL: `hub.retro_watch.look` 87, `durable.session_roundup.ask` 3, `durable.pr_field_note.make` 1.
- The 2 misses left are on purpose. One ran: a field-note turn worked 39 steps, ran out of its time budget, and saved no note. That is a real miss. The other is a `workflow_deadline` close from 11-25; the old close does not record whether an attempt had already failed, so the replay cannot say. From now on the producer says it.
- The 3 over-bar hits are unchanged. Acceptance 3a: 184 closes (8.4%) reach ln 2, from 13 families.
- The grade itself is unchanged (value 0, outcome row, posterior update). "Artifact produced" is the bet, and it was not produced, so the family's track record and price should still learn that these runs fail. Only the surprise unit changes, because a seat shortage is news about the body, not about the act's bet; heat, strain and the pool's price already carry that to Prime.

**Live change: none until this is deployed.** Live 12-02 06:00Z: the B0 migration is applied (both tables have `surprise_kind`); nothing writes it yet, and Orion's view still lacks it.

## Current architecture

`close_act` (orion-sql-writer) graded a close through the effect posterior and stored the KL of that update as `surprise_nats` on `grammar_acts` and `substrate_action_outcomes`. B0 (#4086) added the nullable `surprise_kind` column, copied it into the now's act-carrying kinds, and made Prime's hunger read only `'surprisal'` rows. Nothing wrote the column yet.

## Architecture touched

- orion-sql-writer: `close_act` writes the new surprise and its kind. The posterior update is unchanged.
- orion-durable-runs: `GET /acts/{id}` returns `surprise_kind`.
- Shared: `orion/prediction/surprisal.py` gains `outcome_surprisal`, the one function both the ledger and the B0 replay use.
- Postgres: no new migration. B0's migration header now also names `orion-sql-writer`.

## Files changed

- `orion/grammar/act_ledger.py`: `ACT_SURPRISE`, `act_surprise_nats`; `close_act` writes `surprise_kind` on both tables; loop-outcome features carry the kind; `GET /act/ledger` averages surprisal rows only.
- `orion/prediction/surprisal.py`: `OUTCOME_Q_FLOOR = 0.01`, `outcome_surprisal(p, happened, floor)`.
- `orion/prime/evals/run_prime_hunger_surprisal_replay.py`: imports `outcome_surprisal` instead of its own copy.
- `orion/grammar/reply_base_rate.py`: docstring now true (surprise is scored on the hour's base rate).
- `scripts/analysis/report_action_value.py`: the KL ranking skips surprisal rows.
- `services/orion-durable-runs/app/main.py`: `ACT_BY_ID_SQL` selects `surprise_kind`.
- `services/orion-sql-db/manual_migration_act_surprise_kind_v1.sql`: REQUIRED-BY adds `orion-sql-writer`.
- `services/orion-sql-writer/app/models/grammar_trace.py`: `surprise_kind` column on the model.
- `services/orion-sql-writer/evals/act_surprisal_replay.py` + `test_act_surprisal_replay_eval.py`: the 7-day replay above.
- `services/orion-sql-writer/tests/test_act_surprisal_integration.py` (new), `conftest.py`, and four test DDLs that gain `surprise_kind`.
- `tests/test_act_ledger_contract.py`: unit tests for both modes.
- `.github/workflows/orion-sql-writer-tests.yml`: new tests in the unit step and the act-ledger Postgres step.
- Round 1 (Orion's review): `orion/grammar/act_ledger.py` (expired keeps KL), `orion/temporal_self/now.py` + `sources.py` + durable-runs `temporal_self_sources.py` (unit label, `posterior_n`), `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql` (view gains `surprise_kind`), both replays, `.github/workflows/orion-readonly-blind-guard.yml` (runs the grant shape test, whose drift gate was failing outside CI since B0's migration), tests.
- Spec: "Build notes: Patch B".
- Round 2 (#4125): `orion/schemas/grammar.py` (`ActOutcomeV1.ran`), `orion/grammar/acts.py` (`act_closed_event(ran=)`), `orion/grammar/act_ledger.py` (`act_surprise_nats(ran=)`), `services/orion-hub/scripts/retro_watch.py` + `act_emit.py` (no seat sends `ran=False`), `services/orion-durable-runs/app/run_acts.py` (`run_could_not_run`), `services/orion-durable-runs/app/harness_step.py` (`HarnessTurnNotRun`, a `HarnessStepFailed` raised when the runner's turn error code says the turn reached no Hub), the replay and its test, and tests in the four suites below.

## Schema / bus / API changes

- Added: none (the column is B0's). `GET /acts/{id}` returns `surprise_kind`. The `action_outcome` Temporal Self payload gains `act_id` (the row's `dispatch_id`, which equals `grammar_acts.act_id` on every act row: 942 of 942 in 3 days) and `signal_id`; its now label ends with `, act_id <id>`. Payloads are free-form dicts (`TemporalSelfEventV1.payload: dict[str, Any]`) and every reader reads by key, so no forbid model rejects the new keys.
- Removed: `HungerSurpriseV1.source_p90` / `source_n` (B0's one-release deploy bridge). Deploy order matters both ways: a pre-B0 mind requires the fields and a B mind rejects them. So #4086 must be live in both services (durable-runs, then orion-mind) before this PR's durable-runs goes up; then durable-runs B, then orion-mind B.
- Added (#4125): `ActOutcomeV1.ran: bool | None` (None = not said, today's behaviour). Optional on an `extra="forbid"` model, so it is consumer-first. A close with `ran` None serializes without the key, exactly as before, so a producer rebuilt early only breaks an old reader when it sends `ran: false`. `ran=False` with value 1 is rejected.
- Renamed: none.
- Behavior changed: `surprise_nats` on a graded act close is -ln q(y), not KL. `GET /act/ledger` `mean_surprise_nats` averages surprisal rows only.
- Compatibility notes: rows before the switch keep KL with `surprise_kind` NULL. Readers that split on the kind (hunger, the replay, the reports above) read them as KL.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
act-ledger Postgres step (throwaway postgres:16 container), 11 files incl. new test_act_surprisal_integration.py: 120 passed
sql-writer unit step (incl. new replay eval test, tests/test_act_ledger_contract.py): 1425 passed, 312 skipped (DB tests run above)
orion/prime orion/prediction/tests orion/temporal_self/tests orion/grammar/tests: 854 passed
services/orion-durable-runs/tests/test_ref_reads.py test_prime_hunger_inputs.py: 6 passed
tests/test_action_value_contrast.py: 26 passed
promise gate / self-monitor promise shadow / promise ledger report: 98 passed
services/orion-sql-writer/evals/promise_acts_mutations.py: every mutant CAUGHT
Mutants on this patch: ACT_SURPRISE = "kl" -> 6 of the new tests fail; two-sided floor removed -> floor test fails
scripts/check_migration_required_by.py: OK; git diff --check: clean
Round 1 (12-01 17:46Z): act-ledger Postgres step 121 passed; sql-writer unit 1402 passed, 313 skipped;
orion/prime orion/grammar orion/prediction orion/temporal_self + act contract + grant shape: 912 passed;
orion-durable-runs tests 1118 passed, 160 skipped; promise_acts_mutations: every mutant CAUGHT
Round 2 (#4125, 12-01 18:35Z): act-ledger Postgres step (throwaway postgres:15) 123 passed;
sql-writer unit + evals 1427 passed, 319 skipped; act contract + replay eval test 33 passed;
orion/grammar orion/prime orion/prediction + act contract + producer catalog 518 passed;
orion-durable-runs tests 1137 passed, 160 skipped; hub retro_watch + act producers 50 passed;
promise_acts_mutations: every mutant CAUGHT
Mutants: close_act ignoring ran -> 3 tests fail; cancelled not "could not run" -> 1 fails;
no-seat sends None -> 1 fails
```

## Evals run

```text
PYTHONPATH=. python services/orion-sql-writer/evals/act_surprisal_replay.py --live --days 7   (read-only; numbers above)
PYTHONPATH=. python orion/prime/evals/run_prime_hunger_replay.py: all PASS
Round 1: act_surprisal_replay --live --days 7: 2,178 graded, 12 unreported kept KL, 17 misses + 3 hits over ln 10
Round 2: act_surprisal_replay --live --days 7: 2,190 graded, 91 could-not-run kept KL, 2 misses + 3 hits over ln 10
Round 1: run_prime_hunger_surprisal_replay --weeks 6: PASS missed=0; 14, 21, 4, 10, 1, 26 a week;
  538 of 12,097 reads cap-full, 315 owned by one family; 0 died unseen
```

## Docker/build/smoke checks

```text
No image built. Runtime change is Python only, inside images that already copy orion/.
```

## Review findings fixed

Code review ran in a subagent on this diff. No material findings. Minor ones fixed:

- Finding: `GET /act/ledger` averaged KL and surprisal rows together.
  - Fix: `FILTER (WHERE surprise_kind = 'surprisal')`.
  - Evidence: `test_ledger_summary_averages_surprisal_rows_only`.
- Finding: `report_action_value.py` would rank act groups first for a unit reason.
  - Fix: KL ranking skips surprisal rows (`to_jsonb` read, safe before the migration).
  - Evidence: query run live read-only, 2,121 rows; `tests/test_action_value_contrast.py` 26 passed.
- Finding: `GET /acts/{id}` and loop-outcome features had no kind.
  - Fix: both carry `surprise_kind`.
  - Evidence: `test_ref_reads.py` passed; act-ledger Postgres step passed.
- Finding: stale docstring in `reply_base_rate.py`; replay's `mean_kl` would read surprisal rows after deploy; no close-before-open test.
  - Fix: docstring rewritten; replay reads KL only when the kind is not surprisal; new close-before-open test.
  - Evidence: 120 passed in the act-ledger step.
- Not fixed here: Orion's read-only view `orion_scope.substrate_action_outcomes` has no `surprise_kind`. Filed #4102.

## Orion's review of #4086 (B-side answers)

- Q3, provenance: the need text (B0's `chance_words`) now says "the act ledger's estimate for this kind of act gave what happened a X% chance", never "stated". Q3, actionability: the `action_outcome` payload carries `act_id` and `signal_id`, and the label shows the act id, so a wake resolves to the act (`GET /acts/{id}`). `object_ref` is not added: it is not on `substrate_action_outcomes`, and the act id already reaches it.
- Q4, wake share under B (replay with wakes, 10-19..11-30): 77 wakes, 1.83 a day, 7.6% of the 24/day budget; burst days 10-25 (11), 10-27 (10), 11-26 (10), each one family. The miscalibration guard Orion proposed was replayed against `substrate_self_monitor_history`: it removes 7 of 77 wakes and none of the burst days (retro_watch turned miscalibrated on 11-27, a day late). So it is not added here; the burst problem is filed as #4110 with two options.
- Q8: B removes B0's bridge fields (above).

### Review findings fixed (round 1 change, d981bf92d)

- Finding: removing the bridge fields is safe only if the B0 mind already runs; shipping #4086 and #4103 in one rebuild could put a pre-B0 mind next to a B durable-runs.
  - Fix: deploy order written above (B0 in both services first).
  - Evidence: reviewer's read of origin/main `HungerSurpriseV1` (fields required there).
- No other material findings: payload keys are read by name everywhere (arcs, day letter, hunger, output_used); no golden file or hash covers the payload; stored rows keep their old payload on conflict.

### Review findings fixed (round 2, #4125)

- Finding (material): `HarnessStepFailed` and `retry_skipped_insufficient_time` also cover acts that ran and missed (no receipt, empty reply, cut short), so matching them hid real misses.
  - Fix: the class carries "never ran". `run_harness_step` raises `HarnessTurnNotRun` (a subclass, same retry policy) only when the runner's own turn error code says the turn reached no Hub (`no_bus`, `rpc:RpcNoListener`, `rpc:RpcPublishedToNobody`). `run_could_not_run` reads the exception class at `last_error`'s fixed position (also inside a skipped retry). A `workflow_deadline` counts only when no attempt failed first.
  - Evidence: `test_close_says_ran_false_only_from_the_runs_terminal_state` (ran-and-missed cases stay None), `test_a_turn_that_never_reached_hub_raises_the_not_run_class`, `test_a_deadline_after_a_failed_attempt_is_not_said`; replay now leaves the 39-step field-note miss as a miss.
- Finding (minor): the wrap serializer makes the serialization-mode JSON schema a free object.
  - Fix: comment in the model; nothing in the repo reads serialization schemas; the validation schema is unchanged.
- Finding (minor): deploy order is only in a code comment.
  - Fix: written below.
- Noted, not changed: retro_watch's no-seat branch tags any failure to get a seat (pool refusal, timeout, no bus). In every case the look truly did not run, so `ran=False` is true.

## Restart required

Deploy order matters. The migration must be applied before orion-sql-writer restarts, or every act close fails. The wrapper enforces this through the REQUIRED-BY header.

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-substrate-runtime up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

#4125 order: the readers that parse `orion:grammar:event` with the forbid model (orion-sql-writer, orion-substrate-runtime) go first. Then the producers (orion-durable-runs, orion-hub). If a producer goes first, its `ran: false` closes are rejected, the act expires at its horizon, and that expired close keeps the KL anyway. Closes that do not say `ran` are unaffected in any order.

After the migration is applied, re-apply the read-only grant file so Orion's view has `surprise_kind` (#4102):

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql
python3 scripts/check_orion_readonly_view_live.py   # must print ok; exit 1 names the missing column
```

The deploying agent runs both lines, after the migration. Live 12-02 06:21Z the check exits 1: "lacks surprise_kind".

Post-deploy check (Orion's review, question 6): closes by source and unit since the writer restarted. Expect graded `expired` rows with `kl` (except `output_used`), `producer`/`resolver` graded rows with `surprisal`, and no rows left open past a day:

```sql
select outcome_source, surprise_kind, count(*) from grammar_acts where closed_at > '<restart time>' group by 1, 2;
select count(*) from grammar_acts where closed_at is null and opened_at < now() - interval '1 day';
```

## Risks / concerns

- Severity: medium
- Concern: if orion-sql-writer starts before `manual_migration_act_surprise_kind_v1.sql` is applied, every close UPDATE fails and acts stay open.
- Mitigation: the header names `orion-sql-writer`, so `safe_docker_build.sh up` refuses until it is applied. Merge #4086 first.

- Severity: low
- Concern: stale p (#4010) makes always-winning families read underconfident. It costs about 0.3 nats per hit, below both hunger bars.
- Mitigation: none here; #4010 owns p formation.

- Severity: low
- Concern (#4125, fixed here): over-bar misses were all acts that could not run. Now 15 of the 17 carry `ran=False`. One left is a real miss. One old `workflow_deadline` close cannot be told apart in old data; new ones can.
- Mitigation: `ActOutcomeV1.ran`. Producers that do not set it (actions, topic-foundry, dream, thought, mind) keep today's behaviour. Bursts by family: #4110.

- UNVERIFIED: live path. Acceptance checks 3b, 4b, 5 and 8 run after deploy.
- Issues opened: #4102, #4125, #4174 (needs Juniper: should a could-not-run close still lower the family chance?), #4175 (store `ran` so the now can say "could not run"), #4176 (gh broken inside hub and harness-governor). Issues closed: #4125 (this PR). #4102 closes when `scripts/check_orion_readonly_view_live.py` prints ok.

### Review findings fixed (round 1 on Orion's review, 165ffd047..)

- Finding (material): the KL rule caught every `expired` close, including the `output_used` "made, nobody used it" grade, which is a real observation.
  - Fix: `outcome_unreported(source, signal_id)` (expired on any signal but `output_used`), used by `close_act` and both replays.
  - Evidence: `test_an_expired_close_keeps_its_kl_and_never_reads_as_surprisal` and the replay eval test cover both cases.
- Finding: outreach acts' chance is Juniper's hourly base rate, not a pooled estimate; the label said "pooled".
  - Fix: the payload carries `base_rate` (the row's `baseline`, 0 on every other act), and the label says "her usual reply rate this hour".
  - Evidence: `test_action_outcome_label_names_the_surprise_unit_and_its_basis`.
- Finding: the unit clause could push a long label past 200 characters and cut the verdict.
  - Fix: shorter clause; test pins a 32-character act id under the cap.
  - Evidence: same test.
- Noted, not changed: `posterior_n` is the count after this close, so it is one more than what the open rested on; the label says "n=" rather than "closes before". `report_action_value.py`'s KL ranking now includes unreported act closes; the unit is the same KL, so the ranking stays consistent.

## Orion's review of #4103, round 1 (2026-12-01)

- Q1 (17 of 17 over-bar misses are execution failures): confirmed live. No structured field separates them (`ActOutcomeV1`: value, observed_at, source, note; all 17 `source = producer`). Not filtered here; decision filed, #4125 (needs Juniper).
- Q2/Q3 (one incident fills the cap; displacement): replay now prints full-cap reads owned by one family (315 of 538) and rows that died unseen by family (0). Data added to #4110.
- Q4 (no band at ln 10): answered, no change. Recorded in the spec's round-1 build notes.
- Q5 (whose chance): the now's act label names the basis: "-ln chance (pooled, n=N)", "(cold start)", or "(her usual reply rate this hour)" for outreach. The need text already says "the act ledger's estimate for this kind of act".
- Q6 (expired closes): fixed. An unreported close keeps the KL (`surprise_kind = 'kl'`); the grade is unchanged. Post-deploy count above.
- Q7 (#4102): fixed here. The view gains `surprise_kind` (re-apply the grant file after the migration), and the now's label names the unit for every act outcome.
- Q8 (`GET /act/ledger` consumers): none in the repo, and 0 requests in the writer's access log since it started 11-26 (1,509 other GETs). Nothing reads a missing mean as zero.
- Q9 (window numbers): reconciled in the spec's round-1 build notes; the replay prints candidates per 1,000 graded closes.

## Orion's review of #4103, round 2 (2026-12-01 21:52Z)

- Q1 (a could-not-run close still lowers the family's chance and faculty record): yes, on purpose in this PR (option A on #4125 changed only the surprise unit). Live: hub.retro_watch.look is 505 hits of 599 graded closes (about 0.84); without its 92 seat refusals it is 505 of 507 (about 0.996). Voiding them is a cognition change: #4174, needs Juniper.
- Q2 (B0 replay ignored the not-run rule): fixed. Both replays now share one eval-only `replay_ran` (`orion/grammar/evals/act_replay_ran.py`). Restated below; #4110 updated.
- Q3 (drift; which number ships): 7-day replay at 12-02 06:15Z: 2,193 graded closes, 89 could-not-run keep KL, 3 misses + 3 hits over the bar. All 3 misses are `durable.pr_field_note.make` `field_note_no_receipt`; the old `workflow_deadline` close aged out of the window. Two of the three are gh broken inside the containers (#4176); one is a 39-step turn cut short. The report's "17 to 2 / 91" (18:35Z) is right; commit 951f70c12's "17 to 0 / 94" was written before review narrowed the rule. Changing a pushed commit message needs a force-push, which needs Juniper; the report is the record.
- Q4 (`ran` is not stored): partly true. It is kept in the close event (`grammar_events.event_json`), not in either table or the now's payload. Filed #4175.
- Q5 (grant re-apply has no live gate): new `scripts/check_orion_readonly_view_live.py`, run by the deploying agent after the grant file (Restart required). Live today it fails with "lacks surprise_kind".

Round 2 replays (live, read-only, 12-02 06:15Z):

```text
run_prime_hunger_surprisal_replay --weeks 5 (10-26..11-30): PASS missed=0; 81 could-not-run skipped;
  candidates a week 21, 4, 10, 1, 7 (was 21, 4, 11, 1, 26); 110 of 10,081 reads cap-full (was 384), none owned by one family
run_prime_hunger_surprisal_replay --weeks 6 (10-19..11-30): PASS; 264 of 12,097 cap-full (was 538), one family owns it in 41
  (hub.outreach.say; retro_watch 274 -> 0); wakes 57 (was 77), 1.36 a day, 5.7% of budget; 0 died unseen
act_surprisal_replay --live --days 7: 2,193 graded, 9 unreported keep KL, 89 could-not-run keep KL, 3 misses + 3 hits over ln 10
```

Review (round 2, subagent on 63315bd6c): no material findings. Fixed minor ones in 0afac5df1: the live check also fails if `arm` shows in the view; a test pins the replay's built SQL (no placeholder left); a stale noqa.

Files (round 2): `orion/grammar/evals/act_replay_ran.py` (new, moved from the Patch B replay), `orion/prime/evals/run_prime_hunger_surprisal_replay.py` + test, `services/orion-sql-writer/evals/act_surprisal_replay.py`, `scripts/check_orion_readonly_view_live.py` (new) + `tests/test_orion_readonly_sky_trail_grants_sql.py`, `.github/workflows/orion-prime-tests.yml` and `orion-readonly-blind-guard.yml` (paths).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4103 (stacked on #4086; merge #4086 first)
