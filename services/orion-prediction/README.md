# orion-prediction

Forecasts Orion's telemetry, grades every forecast against what really happened, and estimates
cause and effect ("if X happens, how much does the cabinet warm?"). Targets: the Athena cabinet
temperature, and the office (room) temperature from the pan-1 SHT40 installed 2026-10-28.

Spec: `docs/superpowers/specs/2026-10-15-orion-prediction-service-design.md`.

## What it does, in order

1. **Select** (every 6 h). Backtest every model from 40 past starting points. At each forecast
   distance (5 min, 15 min, 1 h, 6 h, 24 h), pick the model that beats the better of two
   baselines and whose error ranges are calibrated. If none does, serve the baseline there.
2. **Issue** (every completed 5-minute bucket). Fit the chosen models, stitch their forecasts,
   attach error ranges built from their own past errors (split-conformal; adaptive from the
   last 3 days of live scores scaled to how hard the last hour was, up to 15 min ahead -- see Surprise), and compute the chance
   of crossing each declared threshold (34 °C shed, 32 °C experiment guard; the cabinet lines are read from `orion/autonomy/thermal_gate.py` via `value_from`, never restated in the registry). Store it, publish it.
3. **Score** (each tick, before issuing). When the real bucket arrives, write the actual value, the error, and whether it fell
   inside the 80 % and 95 % ranges. A bucket with no readings is scored `missing`, never guessed.
4. **Monitor**. Alerts in `/health` and `/series/{id}/live` (and one log line when they change):
   live coverage out of band, worse than baseline over 24 h, stale input, stale forecast,
   degenerate output (refused, never stored), failed selection.

A **young series** (too little history for the backtest) gets no selection and no forecast. That is a
lifecycle state, not a fault: `/health` shows `series.<id>.not_ready` with buckets held vs needed and
`ready_at`, no alert fires, and selection is re-checked at `ready_at` (or every 6 h). The backtest needs
2 days of training + the longest horizon + 10 origins 3 h apart: ~4.1 days for a 24 h horizon.

## Targets

| series | what | source |
|---|---|---|
| `athena.cabinet_temp_c` | cabinet air (Nano ESP32 in the cabinet) | `orion_biometrics_summary` (biometrics) |
| `office.temp_c` | office air = the cabinet's intake (pan-1 SHT40, `orion-office-env`) | `office_env_sample` (office_env: stale/offline rows dropped) |

`office.temp_c` has no thresholds and no covariates of its own. It is a cabinet covariate since
2026-11-03, listed under `overlap_covariates`: younger than the cabinet's training window, so only
`direct_arx_overlap` uses it (below). Move it out of `overlap_covariates` once its history covers the
whole training window.

Live coverage on a young series (2026-11-03: `office.temp_c` 80 % coverage 0.67 over 1069 scores) is
a calibration-pool problem, not a code bug: the conformal pool is 10-18 backtest windows spanning
30-54 h, the 80 % and 95 % levels both clip to the pool's min/max below 39 paths, and the room swings
up to 2.5 C/h with weather and doors (11-03 00-03 UTC: -6 C in 3 h). Live 60-min coverage was 0.54.
It closes as the pool reaches 40 windows (~5 days of origins); until then the alert is correct.

## Models

| model | role |
|---|---|
| `naive` (same as now), `seasonal_naive` (same time yesterday) | baselines; the better one per horizon is the bar |
| `window_average_1h` | short-horizon smoother |
| `mstl_ets`, `mstl_arima` | MSTL decomposition (cycles up to 1 day) + ETS / ARIMA trend |
| `prophet` | changepoints + every declared seasonality as Fourier terms (incl. weekly, custom) |
| `direct_ar` | one ridge regression per lead time from the temperature's own recent history (`app/direct.py`) |
| `direct_arx` | the same plus the series' covariates with full history (chassis watts, AC watts) as known at the origin -- never a future value |
| `direct_arx_overlap` | the same plus every covariate incl. `overlap_covariates` (the room), trained only on the rows where all of them read |

`direct_ar` vs `direct_arx` vs `direct_arx_overlap` is a standing ablation: the scoreboard shows what
the covariates (and the room) add. The overlap model refuses windows whose overlap is too short
(< ~3 days at the 24 h lead), so the gate only compares it with the baseline on windows it really
forecast, and refuses it until it has a residual on 90 % of the baseline's windows -- by the live
route too (GATE_VERSION 4). Earliest it can serve: ~2026-11-07.

## Covariates

| series | what | source |
|---|---|---|
| `athena.chassis_watts` | athena power (iLO) | biometrics |
| `circe.chassis_watts` | circe power (PDU, read by athena) | `orion_biometrics_cluster` |
| `hecate.chassis_watts` | hecate power (BMC, read by athena); 0 before 2026-10-04 | `orion_biometrics_cluster` |
| `athena.cabinet_cooling_watts` | portable AC power (Shelly plug) | `home_cooling_sample` |
| `athena.central_ac_proxy` | outdoor F above 75, 3 h earlier: the central AC's switch | `prediction_weather_hourly` |
| `office.temp_c` | the room air the cabinet draws in (overlap covariate) | `office_env_sample` |
| `closet.top_temp_c` | the closet top (pan-1 SCD40, above the cabinet: circe/hecate exhaust); heat per watt ONLY, never forecast, not a cabinet covariate | `closet_env_sample` |

A covariate's own registry exclusions are masked too (the room sensor's settling hour), and a 5-min
bucket that straddles an exclusion's edge is masked whole.

Weather comes from the shared Open-Meteo client (`orion/weather/openmeteo.py`, also used by the
situation layer) at the situation layer's location (`ORION_SITUATION_WEATHER_LAT/LON`): refreshed hourly
(past 7 days + next 48 h), backfilled from the archive on first start, observed values replacing
forecasts. `evals/run_house_heat_balance_eval.py` re-checks the proxy against the house meter.

A seasonality is used only when training holds 2 full cycles (monthly is refused today). MSTL
skips cycles longer than a day: STL at the weekly period costs ~26 s per fit vs ~2.3 s.

## Shadow scoring: live evidence for the gate

Every model that beat the baseline somewhere in the backtest (plus whatever serves) also forecasts at
every issue, unserved, into `prediction_shadow_forecast`; the reducer scores those rows like the served
ones. Per model and horizon, `app/live.py` pairs them with the baseline forecast for the same origin,
keeps one origin per horizon-long time block (independent, anchored to the clock), and with >= 20 of
them gives a verdict: `better` (Holm-adjusted p < 0.05 across every model x horizon tested), `worse`
(p < 0.05), `unclear`, or `pending`. Each horizon looks back long enough to collect 20 (25 horizons,
at least 7 days: 24 h -> 25 days); shadow rows are kept 35 days. The gate then:

- never serves a model that is live-`worse`;
- serves a live-`better` model that also beats the baseline in the backtest, even on a borderline p;
- otherwise uses the backtest: p < 0.05 to start serving, p < 0.10 to keep serving (no flicker);
- ranks live winners before backtest-only winners.

Shadow models are fitted after the served forecast is stored and saved in their own transaction, so
they never delay or cost it; failures show in `/health` (`shadow_failed`).

`worse_than_baseline` alerts on the SERVING model's own live verdict. `/live` lists every verdict.
Cost: ~13 s of CPU per 5-minute issue with four contenders (measured 2026-10-22). Rollback lever:
`PREDICTION_SHADOW_ENABLED=false` -- which also turns off `worse_than_baseline` (it reads live verdicts).

## Grading the overheat warning

Every issued forecast stores each threshold's probability (`prediction_exceedance`). Once its window
has passed it is scored two ways: `hit_raw` (any single reading crossed -- what the 34 C reflex acts on)
and `hit_mean` (a 5-minute mean crossed -- what the forecast models). `GET /series/{id}/live` returns,
per threshold and per outcome: Brier score, the base-rate Brier, skill (above 0 = knows *when*, not just
*how often*) and calibration bins. `worse_than_baseline` now compares only forecasts where champion and
baseline differ, and needs >= 5 % worse with p < 0.05.

## Change events

Known moments the world changed under a series, stored in `prediction_change_event`:

| effect | what the forecaster does |
|---|---|
| `exclude` (start, end) | masks the window out of training and backtest actuals (e.g. the cabinet door open) |
| `break` (a moment) | Prophet fits a level shift there at once; after 10 days of data past it, every model trains only on data after it, and the selection reruns immediately |

`POST /change-events` (`scope` = a series id or `*`), `GET /change-events`; `/health` shows each
series' pending and adopted breaks. Seeded 2026-10-20 with the athena T10 swap (break, 10-15 18:57 UTC)
and the vision bring-up (cabinet open 10-16 21:30 -> 10-17 00:35 excluded; vision services
brought up: break at 00:35). The 00:35 break is **real heat** (the cabinet reads ~2 C warmer
after). It was first seeded as "cabinet sensor geometry changed"; that was wrong: the sensor never
moved (Juniper, 10-29). The live row needs a one-time UPDATE (see the 10-29 PR report).

## Cause and effect: three levels, always labelled (`claim_kind`)

| level | endpoint | what it can claim |
|---|---|---|
| `conditional` | `POST /scenario` | "if chassis watts follow this path, temp is forecast to…" -- correlation. Live example: more AC power *goes with* a hotter cabinet, because the AC works harder when it is hot. |
| `observational_effect` | `POST /interventions` then `POST /effects/estimate` | interrupted time series; interval and p-value from placebo runs at earlier times |
| `experimental_effect` | `POST /experiments/design`, log blocks, `POST /experiments/{id}/analyze` | randomised ON/OFF switchback; the only causal answer |

### Does event A make event B more likely? (`POST /effects/event-pair`)

Always `observational_effect`. Reads `vision_events` read-only (10 s statement timeout, same
`conjourney` database as the telemetry). Body:

```json
{"a": {"event_type": "doorbell_ring"},
 "b": {"event_type": "person_presence", "stream_id": "walkway"},
 "start": "2026-10-06T00:00:00Z", "end": "2026-10-20T00:00:00Z",
 "lag_min_sec": 0, "lag_max_sec": 300, "n_placebo": 999, "seed": 0, "placebo": "same_time_of_day"}
```

Each A opens a window `[a + lag_min, a + lag_max)`; overlapping windows merge, so no B counts twice.
`rate_ratio` = B seen in the windows / (B's rate over the whole range x window length). The p-value
comes from shifting all of A by one random offset many times (`p = (1 + #placebo >= real) / (N + 1)`).
`same_time_of_day` (default) shifts by whole days +/- 1 h, so two streams that only share the daily
rhythm read as no effect (needs >= 7 days; the range is cut to whole days); `circular` shifts anywhere (38 % false positives on daytime-only
independent streams, ~5 % on rhythm-free ones). Too few A (< 5) or no B -> `422` with
`detail.error = "refused"` and the counts. Each answer is stored in `prediction_effect_estimate`
(`action = event_pair:<A>`, `series_id = <B>`, `effect` = rate ratio, details hold every count).
Counts are rows unless a selector sets `visit_gap_sec` (whole seconds 0-3600, default 0): then a row closer than that
to the previous row of the same selector joins its visit, and only each visit's first row counts. Use it
for bursty streams (cam0 `person_presence` logs one person as many rows). The stored label gains
`~visit<gap>s`, e.g. `vision_events:person_presence@cam0~visit300s`, so row and visit answers stay apart.

Live (2026-10-20, 14 days): no `doorbell_ring` rows exist yet, so the doorbell pair refuses;
walkway presence -> walkway caption (0-60 s) 32x, p = 0.006.

### How much cabinet (or closet-top) heat is a watt? (`GET|POST /effects/heat-per-watt`)

Two fits, same method (`app/heat_balance.py`; hourly means, lags 0-2 h summed = a load held ~2 h,
AR(1) feasible GLS + Newey-West intervals):

- **local**: `cabinet - room` on each machine's chassis watts -- how much warmer than its intake air
  the cabinet runs, room held fixed;
- **total**: `cabinet` on the same watts with outdoor air (`prediction_weather_hourly`, observed hours)
  as a control -- the room is free to warm too, since the machines' heat goes into the office. A 0-2 h
  response, not a steady state.

Both fits run on the same hours, and a missing hour is a break: hours on either side of it are never
treated as neighbours by the AR(1) step or the Newey-West kernel.

Query: `series_id` (default `athena.cabinet_temp_c`), `days` (2-21, default 7), optional
`experiment_id`: converts that experiment's measured watts (its manipulation check, recomputed from
the logged blocks) into a predicted cabinet change. Both bases are returned; the headline
`predicted_c` (`basis`) is `local` when the experiment's blocks are shorter than the 2 h fit window
(the room cannot follow on/off blocks that fast) and `total` otherwise. The experiment watts are cached
only once the experiment is finished and every reading succeeded. GET is read-only; POST stores rows in
`prediction_effect_estimate`: `heat_per_watt:<watts id>` (local) and `heat_per_watt_total:<watts id>`
(`effect` in C per W, the whole fit in `details`). Always `observational_effect`. The local fit is
refused (`422`, `detail.error = "refused"`) with fewer than 48 complete hours, a flat gap, no machine
whose watts vary (>= 10 % of hours 20 W from the median), or R^2 < 0.10; the total fit is refused on
its own without refusing the local answer. A machine that does not vary (hecate; the AC in fan mode)
is left out and named.

Live (2026-11-03, 7 days, the same 129 h for both fits), C per 100 W: local athena **+0.09 (95 %
-0.01..+0.19)**, circe -0.02 (-0.06..+0.02); total athena **+0.92 (+0.39..+1.46)**, circe **+0.32
(+0.17..+0.47)** -- most of a machine's 0-2 h effect on the cabinet comes back through the room. (The older whole-cabinet fit in
`config/physiology/heat_sensitivity.yaml`, 09-26..10-27: athena 0.64, circe 0.31.) A plain level fit of
the local gap says +0.43 (R^2 0.90) -- it rests on one unlogged step (2026-10-30 02:20 UTC: gap -1.1 C
with athena flat at ~740 W; athena's real 300 W drop at 04:00 moved it ~0.1 C), and the response says
so (`levels_disagree`). The walkway focus experiment (20-minute blocks, so `basis = local`; +7.8 W
athena, +50 W circe) converts to -0.00 C (-0.03..+0.02) local and +0.23 C (-0.04..+0.51) total,
against its measured +0.21 (-0.16..+0.58): the experiment cannot tell these apart. The "95 %"
interval covers ~90 % in simulation (`evals/run_heat_per_watt_eval.py`).

`GET /effects/{action}?series_id=` returns the best available level. An experimental answer on the
cabinet also carries `heat_balance_prediction`: what the newest stored heat-per-watt fit predicts from
the watts that experiment moved (`predicted_c: null` + a reason when no fit is stored). `GET /experiments/guard`
says whether it is safe to start an ON block (P(≥ 32 °C within 30 min) < 5 %).

**Second target: the closet top** (`series_id=closet.top_temp_c`; air-path design
`docs/superpowers/specs/2026-11-12-orion-air-path-design.md`, #3234). The closet-top board (pan-1,
`sensor_id` scd40-closet, `closet_env_sample`; stale or offline samples never read) sits above the
cabinet, where circe's and hecate's exhaust goes. The cabinet sensor cannot see circe (local slope ~0);
the closet top can. Same fits, same refusals, room = `office.temp_c`, watts circe / hecate / athena,
control the portable AC. The series is a `covariate` (never forecast, never a cabinet covariate: it does
not lead the cabinet); `heat_per_watt` accepts any registered series declared in `HEAT_BALANCE`. Stored
rows go under `series_id = closet.top_temp_c` (`details.what` = "closet top minus room" / "closet top,
room free"), so nothing that reads the cabinet fit -- the experiment conversion above,
`heat_sensitivity.yaml`, the heat quote (#3194) -- ever sees them. Do not use a closet-top slope as a
cabinet slope (it is ~18x larger for circe). Use slopes, not the gap's level: the SCD40 and the office
SHT40 may differ by a fixed offset. Live 2026-11-15 (21 d window, 238 h): circe **+0.27 C per 100 W
(95 % +0.21..+0.33)**; hecate refused as flat (on only since 2026-11-14 20:00 UTC) until it runs >= 10 %
of the window's hours -- then the same GET returns its slope with no code change.
`evals/run_air_path_eval.py --days 30` (read-only) re-checks lead/lag, the one-hour cabinet forecast
with and without closet heat (paired test), these slopes, and the daily residual (stuck-air watch).

**The experiment queue starts experiments by itself** (`app/experiment_queue.py`,
`config/prediction/experiment_queue.v1.yaml`, 2026-12-22, issue #3291). Today it holds one thing: new world pulse
reads, for four random 40-minute blocks out of eight, starting between 06:15 and 06:55 Denver time, to measure what reading costs in
GPU watts on circe. Rules: at most two experiments a day in total, one a day per candidate, the cabinet heat guard, and
a funded `prediction.experiment` bid. A deferral by the body economy (price or sated) ends the
day, also when only the want ledger has it. The queue stops for good once at least 3 runs together are within 20 W (about 14 usable
mornings), or after 30 tries; it stores that final answer once, and only a change to the queue file asks again (another block
length or limit, a finer precision after an answer, more tries or a coarser precision after a stop; not the number of blocks). It waits 7 days after 3 runs in a
row with no usable result. Each result becomes one
`experiment_result` experience for Orion. `GET /experiments/queue` shows what it would run next and why;
`POST /experiments/runner/abort` stops a run (the queue does not start another that day);
`PREDICTION_EXPERIMENT_QUEUE_ENABLED=false` turns it off.

**An operator can start one with `POST /experiments/run`** (`app/experiment_runner.py`, 2026-10-29). It
performs `vision.focus:<stream_id>` only: during ON blocks it holds Redis key
`orion:vision:experiment:<stream_id> = on` (TTL `PREDICTION_EXPERIMENT_OVERRIDE_TTL_SEC`, refreshed
every tick), and the vision frame router forces that stream's triggered tier. OFF blocks are normal
operation. Body defaults: `series_id=athena.cabinet_temp_c`, `block_min=20`, `n_blocks=12`,
`burn_in_min=10`, `start_delay_min=2` (blocks start on a 5-min boundary).

- Refuses (409) unless the guard passes, and while another run holds `orion:prediction:experiment:runner`.
- Re-checks the guard before every ON block and every `PREDICTION_EXPERIMENT_GUARD_EVERY_SEC`; any
  raw cabinet reading at or above the guard line (32 °C), a missing reading, or a failed guard
  aborts: key cleared, an abort row logged (`arm` NULL, so analysis ignores it), status `cancelled`.
- The periodic guard runs beside the ticks, so a slow one no longer lets the key lapse (issue #5831). The raw reading is
  still checked every tick. A guard with no answer within the key's TTL (vision focus, which adds heat) or one guard
  interval (a run cap, which only takes work away) aborts too. Each block's notes hold `guard_slowest_sec`,
  the slowest guard judged since the block before it was logged, or null when none answered.
  The stored result repeats them in block order as `details.guard_slowest_sec`. `GET /experiments/runner` shows only the block in progress.
- Logs each finished block through the normal intervention path (`arm`, `experiment_id`, router
  dispatch-count deltas in `notes`), then runs `analyze_experiment` plus a **manipulation check**:
  ON-minus-OFF `athena.gpu_watts_total`, `athena.chassis_watts`, `circe.chassis_watts`, and the
  router's triggered fraction per arm (verdict `tier_raised`, `no_lever_off_arm_already_triggered`
  or `override_never_took_effect`).
- On boot, a run the last process left half-done is marked `cancelled` and its
  key deleted; a hard kill leaves focus on for at most the TTL.
- `GET /experiments/runner` shows the live run; `POST /experiments/runner/abort` stops it.
  `PREDICTION_EXPERIMENT_RUNNER_ENABLED=false` turns the endpoint off.

Other actions still need a human or another service to log blocks by hand. The 34 °C reflex in
hardware-watch stays the hard stop.

## Action bets

An action bet is a yes/no prediction about one of Orion's own body actions: "this action, in this
situation, at this place, works with probability p". The body adapter (the Hub for Zelda) asks for a
quote on each possible move, places a bet on the move it starts, and settles the bet when the move
ends. The service only sees opaque strings (`skill`, `context` values, `place`); what a skill means
and when it succeeded is the body's business. Spec:
`docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md` ("the action bet").
Contracts: `ActionBet*V1` in `orion/schemas/prediction.py` (HTTP only, no bus channel). Code:
`app/action_bets.py`.

| endpoint | does |
|---|---|
| `POST /action-bets/quote` | `{domain, body, options: [{option_id, skill, context, place?}]}` (at most 20) -> `{domain, body, served_model, quotes: [{option_id, model, p, p_baseline, interval80, eig_nats, level, counts}]}`. Read-only, one grouped count query. |
| `POST /action-bets` | place: `{bet_id, domain, body, skill, context, place?, action, chosen_rank?, session_id?}` -> the stored bet. The service computes `p` and `p_baseline`; a caller cannot send them (422). Idempotent by `bet_id`: a repeat returns the stored bet unchanged. |
| `POST /action-bets/{bet_id}/settle` | `{result: success\|failure\|void, outcome, detail?}` -> the stored bet. Open -> settled only: the same result again is 200, a different one 409 (`detail.bet` is the stored bet), an unknown bet 404. |
| `POST /action-bets/forget` | `{domain: "car:home", place_id, dry_run}` -> `{bets, deleted}`. Orion forgot a place of the car's house map: every car bet on it goes, open or settled. `dry_run: true` only counts. No undo. There is no `body` field: the SQL pins the car. Needs DELETE for `orion_prediction` (`scripts/sql/2026-12-29_grant_orion_prediction_forget_car_bets.sql`); without it the call answers 503. |
| `GET /action-bets/live?domain=&body=` | per-skill and per-situation posteriors (counts, mean, interval80, eig), the top 20 place beliefs, grading of the served and baseline p, the live verdict, open / never-settled / void counts (24 h), the last 20 bets |
| `GET /action-bets?session_id=` | that session's bets, oldest first, at most 500 |

**Model** `action_beta_backoff` (served): a Beta-Bernoulli rate with three levels of backoff, strength
k = 4, over settled `success` / `failure` bets (void never counts). Skill: `Beta(1+s, 1+f)` over every
domain of the same body. Situation (same domain, skill, exact context): prior = the skill mean with strength k.
Place (same domain, place): prior = the situation mean with strength k. `p` is the mean of the deepest
level with at least one settled bet (`level`); no data -> `prior`, p = 0.5. `interval80` is the
10 %/90 % Beta quantile of that level; `eig_nats` the expected information gain of one more try
(0.193 at no data, 0.022 at 10 of 20). With k = 4, five failures at a place read p < 0.2 only when the
situation mean is below about 0.45.

**Baseline** `action_skill_rate`: the skill mean alone, stored on every bet as `p_baseline`. Each bet
also stores its counts at placing, so the model's p is recomputable for every bet even while the
baseline serves.

**Gate**: squared error of the model's p vs the baseline's, one pair per session (a bet without a
session is its own unit), the paired test from `app/live.py`/`backtest.paired_win_p`: `pending` under
20 sessions, then `better` / `worse` / `unclear` at p < 0.05. One verdict a body, cached 60 s.
When the model is live-`worse`, quotes and new bets serve the baseline (`model` / `served_model` say
`action_skill_rate`). Grading of served and baseline p uses `orion/prediction/grading.py` `grade` (`enough` at
n >= 50; `reportable` false under 10 bets).

**World-model shadow** `transition_mlp` (never served). A bet can carry body-level `features` and a `feature_version`, from `orion/embodiment/transition.py`; the Hub sends them for every Zelda bet. When the version matches the loaded weights, the service runs the trained TransitionModel in numpy and stores the result on the bet as `shadow` = `{model, tag, p, heads}`. `p` is the model's chance of the skill's success:
- traverse and enter: the place changes;
- acquire: an item is gained;
- hold: no heart is lost and the body lives;
- engage and withdraw: no shadow, because no head predicts "completed".

The weights are `PREDICTION_WORLD_MODEL_WEIGHTS` (default `/models/transition.npz`). The host directory `PREDICTION_WORLD_MODEL_DIR` is mounted read-only there, and the file is reloaded when it changes. A missing or bad file means no shadow; `/health` shows it under `action_bets.world_model_shadow`. `/action-bets/live` carries `shadow_verdict`: the shadow's p against the p each bet was actually served, on the same settled bets, with the same per-session paired test as the gate. Kill switch: `PREDICTION_WORLD_MODEL_SHADOW_ENABLED`. Migration: `manual_migration_prediction_action_bet_shadow_v1.sql` adds the nullable `shadow` column.

**Bodies** (`SUPPORTED_BODIES`, listed in `/health`): `retro` (Zelda), `mind` (Orion's ways) and `car` (the body car's house
map). Each has its own counts and its own verdict. The car's bets, placed by `orion-body-roam`: `bet_id` `car-<decision_id>`,
`domain` `car:home`, `skill` `roam_step`, `context` `{way}`, `place` `<place_id>|<way>`, `session_id` the roam. Success: the
step met no trouble. Void: the car went another way, was not measured, or the roam ended.

**Expiry**: a bet still open 1 h after placing is closed `void` with outcome `never_settled` (checked
at most every 30 s, on quote / place / live). Never graded; counted in `/health`
(`action_bets: {open, never_settled_24h, served_model}`) and `/live`. Log lines: `action_bet_placed`,
`action_bet_settled`, `action_bet_expired`, `action_bets_forgotten` (a count, never the place).

**Table** `prediction_action_bet`, operator migration (also auto-applied by the post-pull rebuild;
the service checks it at boot like every other prediction table):

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_prediction_action_bet_v1.sql
```

## Juniper reachable (`GET /reachable`)

Every hour: "will Juniper send Orion a message in the next hour?" (`app/reachable.py`; spec
`docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`). Issued in the first 10 min
of the hour from data before it, settled 300 min after the hour ends (a row landing later is listed on `/health`, `reachable.last_pass.late_rows`) from `chat_message`
(`role = 'user'`, outside `orion_*` sessions). The wait is there because a message is saved with its send
time, but only once Orion's reply ends (issue #5797). Served model: ridge logistic on hours since her last
message, her clock rules (asleep 03-08, weekend mornings, evenings, Mondays), whether she typed to
Claude Code recently (`juniper_affective_state_log`) and whether she had the Hub open and in view in
the 15 min / 15-60 min before the hour (`hub_attention_minute`, any client; her rule "looking at the Hub
means reachable"). Hours before the Hub sensor's first minute read `hub_unknown` and still train the
rest; a Hub that is down reads as "not looking" (she cannot look at it). Each of her rules starts as a prior on its
coefficient and moves with the data; that model is always served. The state model alone and the base
rate are graded beside it. Graded per local day against a recency-weighted
base rate, for all hours and cold hours (no message in the prior 3 h), as a loss gap, its standard
error and `prob_better` -- no alpha. Table `prediction_reachable_forecast`. Flag
`PREDICTION_REACHABLE_ENABLED`. No consumer and no bus event yet.

`GET /reachable` also returns `silent_tracker` (#3926): how many of the last 14 days' hour origins
had a Juniper Hub `chat_message` in `[h-15m, h-5m)` but no `hub_attention_minute` in that window.
The reachable loop (every 60s, `PREDICTION_REACHABLE_ENABLED`) refreshes that count once an hour and
puts it on `/health` under `reachable.last_pass.silent_tracker`. `status=silent_tracker` only when
`message_hours` is at least 20 and `silent_rate` is at least 0.15. Fewer message hours is
`thin_sample` (counts, no alarm). One miss under that share stays `ok`, because the browser only
beats while the page is visible, focused, and had input in the last 120s. The payload prints
`message_hours`, `attention_minutes` across the checked windows, and `silent_origins` (each silent
hour's message count and attention-minute count). It is not a forecast input. It does not see Hub
write-error logs.

Replay 07-31..11-10 (`evals/run_reachable_replay_eval.py`): 26 % lower loss than base overall
(P 0.95), tied with the state model; cold hours about level with base (P 0.25); somewhat timid at the top.

Hub attention (2026-11-25, #3578), replay over the 14 full days the sensor covered, Hub vs no Hub on the
same origins: all hours -0.028 loss/day (se 0.021, P 0.90), cold hours -0.013 (se 0.011, P 0.87); last 7
days -0.054 (P 0.97) and -0.027 (P 0.95). The first sign of cold-hour skill. Fitted: Hub in the last
15 min +1.29 log-odds, 15-60 min +0.68.

Outreach arm (2026-12-22, #3944). If Orion timed outreach on `p`, her replies to that outreach would
teach `p` it was right. So every row also stores `p_no_outreach`: the served model refit without the
past hours an unsolicited Orion message touched (`[h-65m, h+1h)`, `reachable._exposed`, the same
predicate the grade uses). **Code that times outreach reads
`orion.prediction.outreach_timing.outreach_timing_p(row)`, or `current.outreach_timing_p` on
`GET /reachable`, never `p`.** `p_no_outreach` is NULL unless `fit.outreach_arm` is `excluded_train`; the helper also refuses an hour that opens with outreach waiting (`fit.outreach_open`). A timer must ship with a hold-out. `tests/test_reachable_forecast_readers.py` (static gate) fails on a new
unexplained reader of this forecast. `GET /reachable` `grade.outreach_vs_served` reports the arm
counts, `fallback_rate`, and the clean arm against the served one and the base rate on all, cold,
natural and exposed hours. Replay `--days 41 --until 2026-12-22T22:00:00+00:00`: 454 of 977 hours
exposed, fallback rate 0.7%, cold log loss 0.264 (clean) vs 0.256 (served) vs 0.305 (base); the clean
arm is slightly worse than the served one (cold P(clean better) 0.02) and still beats the base rate.
A `last_exposed_origin` some days old in that grade means the Hub's outreach stamp stopped
(`no_outreach_seen` says the same, 60 days later). About a quarter
of her known replies (25 of 101) come later than the mask reaches and still train the clean arm.
It removes training examples, not inputs: "hours since her last message" can still come from a reply
to outreach. Spec `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md`.

## Act chain: what will Orion do in the next 15 minutes? (`GET /act-chain`, family B)

`app/act_chain.py`; spec `docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`,
"B. Markov chains". Each 15-minute bucket's state is the main verb of Orion's acts in it
(`grammar_acts`, written by orion-sql-writer), or `idle`. Served model: a first-order Markov chain
conditioned on Juniper's clock blocks (asleep 03-08, weekend mornings, day, evening, Denver time). Each
level backs off to the coarser one with a strength chosen from training data by leave-one-out; the
served cell backs off to a blend of "what follows the last act" and "what happens in this clock block"
(parallel backoff), so a thin night cell keeps the night mix. Graded
per local day against the marginal, the clock hour and the clock block, as a loss gap, its standard
error and `prob_better` (no alpha). Surprise = -log P(observed state); excess surprise = surprise minus
the forecast's entropy, which is 0 on average when the forecast is calibrated. A replay sees only the
rows that had landed (`created_at`) at each origin.

Live: one forecast per bucket, issued in its first 3 min from rows landed before it, settled 20 min
after it ends (late rows never count, however late the settle runs). Table
`prediction_act_chain_forecast` (every model's distribution, the served model's surprise and excess;
raw rows kept). `GET /act-chain`: the current forecast, issuance coverage, and the 14-day live grade in
the replay's shape. Flag `PREDICTION_ACT_CHAIN_ENABLED`. No bus event, node or consumer: the asleep
block reads overconfident in replay (#3344), so nothing reads this until that is explained.

Replay 10-30..11-15 (`evals/run_act_chain_replay_eval.py`, 1,535 buckets, 17 days): served loss 1.770
nats vs 1.795 for the clock hour (gap -0.061/day ± 0.063, P 0.83) and 1.855 for the marginal
(P 0.98); excess surprise +0.05 ± 0.07 overall, +0.16 ± 0.05 in the asleep block (rarer acts --
ask, sense, infer, say -- are more common at night than forecast; #3344).

## Checks on lived answers (`app/answer_checks.py`)

Orion may leave a query behind a claim in a lived answer, with what the number must be for the claim to stay true. This
runs each live check from Hub's `self_answer_check` once within about a minute, then once a day, exactly as a finding
bet's query runs: read-only, as `orion_readonly`, 10 s at most. Each run is one `self_answer_check_reading` row: a number
and whether the claim holds, or the reason there is no number. It is not a bet: nothing is scored, no surprise is made,
and Orion's own tables are allowed. It runs after the finding bets, at most 5 checks a pass. Progress is in `/health` under
`turn_self_bets.answer_checks`. No flag, no bus event. Rules: `orion/curiosity/answer_check.py`.

## Expecting: guesses from Orion's picture (`app/mind_expectations.py`, `POST /expectations/menu|place`)

Orion keeps a picture of what is going on. After each new picture, orion-durable-runs asks the model what is now more or less likely than
usual. This service says what can be asked, keeps the guesses, and checks them. No model decides who was right. Design:
`docs/superpowers/specs/2026-12-24-expecting-loop-design.md`.

- **The menu** (`orion/expecting/menu.py`, shared with `scripts/analysis/replay_expecting.py`): at most 8 things that code can check, each
  with how often it usually happens. Only things between 10 and 90% are on it. "Juniper writes" has one rate for when she has just written
  and one for when she has been quiet. One forecast this service already holds may be on it, with its own chance. A thing is not offered
  again while a guess about it runs. Named people are never on it: Orion does not want to predict them (2026-12-25).
- **Placing** is all or nothing for a bad request (422), and safe to repeat. At most 3 things in one run, one open guess about a thing, and
  one open guess that names a claim. What is left out is counted by reason in `refused`. The same guess made without the picture is stored
  beside it (`with_picture` false).
- **Settling**, once a minute: after the deadline, plus the time a late row may still need (5 h for a message, 2 h for the timeline, 6 h
  for a visit to the office, which is stored when it is over, 14 h for a memory). Acts are settled by the act ledger and a finding bet by its own grader. A quiet window means that it did not happen. It is
  unknown only when something else proves that it could not have been seen: Hub up, or the camera watching, for under 20% of the window,
  nothing at all reaching the timeline afterwards, no memory of anything, or an act closed as void. When Hub went down and nothing shows that it came back, her silence waits. What nobody could settle in 7 days is unknown.
- **What comes out:** one `mind_expectation_result` row for each guess, with its surprise and its weight against the usual rate. The chronicle
  in orion-durable-runs turns each settled guess made with the picture into one `expectation_result` event.
- **`/health` `mind_expectations`:** the last pass, and a 28-day summary. It has the usual rate against what happened, by kind; the unknown
  results for "more" and "less" apart; each word against what happened; and the gain of the picture over the same model without it, over the
  usual rate, and over always saying "more".

No switch here: `UNDERSTANDING_EXPECTING_ENABLED` in orion-durable-runs starts and stops new guesses, and what is placed is still settled.
Needs `manual_migration_mind_expectation_v1.sql`. Without its tables only this part stops, and both routes answer 503.

## The car's house map (`app/house_map.py`)

`POST /house-map/results` stores three things, each once, as `prediction_effect_estimate` rows (`action` `body_car.house_map`):
a `check` (from `services/orion-body-roam/evals/house_map_replay.py --store`; 409 under 12 roams or 25 minutes, and only the
first reading at 25, 90 and 180 minutes counts), the `end` of the map's time (from orion-body-roam), and `asked`, a mark that
Juniper was asked. A check and an end each become one `experiment_result` event. An end after a won check says
`won_and_time_up`, else `no_verdict`. The same id again answers `stored: false` with the first row. Rules and words:
`orion/embodiment/roam/house_map_result.py`.

## Lost bets that came back (`app/returned_bets.py`)

Hub shows a lost curiosity bet beside the belief it tested. This counts whether that leads to another test. When the
first ten fair tries (first shown within a day of the grade, to a run that finished) are all more than 7 days old, it
stores one `prediction_effect_estimate` row (`details.estimator` `returned_bets_answer`) and then stops. The
comparison is held bets over the same weeks. `works`: at least 5 of 10 were tested again, and more often than the held
bets (one-sided Fisher p <= 0.05). `adds_nothing`: no more often than the held bets, or no more than 5 in 34, the rate
lost bets had with no note. Else `unclear`. If ten are not in 60 days after the first, it stores one interim row,
`too_few`; the final row still follows. Each row becomes one `experiment_result` event on Orion's timeline. Progress is in
`/health` under `turn_self_bets.finding_bets.last_pass.returned_bets`. It runs in the finding-bet pass. No flag, no
bus event. Rules: `orion/curiosity/returned_bets.py`.

The running count, readable by Orion's own role before there is an answer. It leaves out the fair-try and
first-ten rules, so it can read higher; the stored row is the one that counts:

```sql
SELECT count(*) FILTER (WHERE b.placed_at > now() - interval '14 days') AS placed_14d,
       count(b.prior_ids) FILTER (WHERE b.placed_at > now() - interval '14 days') AS named_a_live_belief_14d,
       count(*) FILTER (WHERE b.returned_run_id IS NOT NULL) AS lost_and_shown_again,
       count(*) FILTER (WHERE b.returned_run_id IS NOT NULL AND EXISTS (
         SELECT 1 FROM curiosity_run_outcomes o, jsonb_array_elements(o.per_prior) e
         WHERE o.completed_at > b.returned_at AND o.completed_at <= s.settled_at + interval '7 days'
           AND e->>'kind' = 'tested' AND e->>'prior_id' = ANY(b.returned_prior_ids))) AS of_those_tested_again
FROM curiosity_finding_bet b
LEFT JOIN prediction_turn_self_bet s ON s.bet_id = 'curiosity.finding:' || b.run_id
WHERE b.status = 'placed';
```

## Power-bill bet (`GET /bill-forecast`)

Once a day: "this Rocky Mountain Power bill will come to X kWh and $Y before tax", each with an 80 %
range (`app/bill_forecast.py`). Settled when RMP's bill for that period lands in `energy_bill_actual`.
This is Orion's only money bet; the self-monitor grades it (`forecast.energy.bill_kwh`, `..._usd`).

- **Point**: `orion.energy.reconcile.project_period`, the same run rate the stakes snapshot uses, priced
  by `Tariff.itemize`. Nothing is re-priced here. The period is orion-energy's cycle (meter-read dates
  from past bills, else `ENERGY_BILLING_CYCLE_START_DAY`), so the four `ENERGY_*` keys must equal
  orion-energy's (a test checks); the tariff file is baked into this image.
- **Range**: the run rate predicts R more days from a mean of n days. With daily kWh spread s and
  day-to-day persistence rho (last 28 complete meter days before the bet), the miss has variance
  `s^2 (1+rho)/(1-rho) (R + R^2/n)`: R future days plus the error of the mean, AR(1)-inflated. 80 % =
  +-1.28 sd, never below the kWh already used; the $ range prices those two kWh numbers. Under 7
  complete meter days: the bet is stored with no range (`range_reason`). Not covered: tariff error
  (-0.9 % on the 2026-10-19 bill) and the meter-read date moving (the 09-18 bill ran one day past the
  scheduled read).
- **Why not past bills' errors**: only one completed bill period (09-18 -> 10-19) has meter data; the
  feed has a hole 08-07 -> 09-17. One period cannot give a range. The bills will grade this one.
- **Corrected bill**: each tick compares every graded guess with the current bill and grades it again when they
  differ (log `bill_bets_regraded`). `settled_at` keeps the first grading time; `regrades` keeps each replaced grade
  and when. The newest copy of a bill wins; on equal stamps, the later end date.
- **Settle**: the bill whose start is within 10 days of the bet's period start (the ledger's read-snap
  rule). kWh vs `kwh_billed`; $ vs `current_charges - taxes` (`reconcile._utility_pretax`). A bill with
  no tax line settles kWh only.
- **Replay**: on each boot, every past day without a row is backfilled as of 00:05 local, knowing only
  the meter hours the feed would have delivered by then (its measured lag, ~70 h) and the bills already
  retrieved. Stored with `origin = 'replay'`; never graded (the method was chosen on that history).
- **Grading** (`orion/self_monitor`): one row per quantity per live bet, `claim_kind = interval`,
  `stated = 0.8`, `answer_key` = the bill. The ~30 guesses at one bill are one answer: the organ averages
  them into one unit and counts units, over its own 400-day window (half-life 180 days). Status stays
  `unknown` until 10 bills have settled with live bets: about 10 months.

Table `prediction_bill_forecast` (`manual_migration_prediction_bill_forecast_v1.sql`, auto-applied by
the post-pull rebuild). Flag `PREDICTION_BILL_FORECAST_ENABLED` (on), tick
`PREDICTION_BILL_FORECAST_TICK_SEC` (900). No bus event. Live dry run (writes nothing):
`POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_bill_forecast_replay_eval.py`.

## Surprise

Each scored outcome becomes surprise (`app/surprise.py`; spec
`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`):

- **p** = two-sided p of the actual value under the forecast's stored quantiles (CDF linear
  between levels). Outside the 95 % range p is censored at 0.05, never extrapolated.
- **surprisal** = -ln p. **Calm point** = 1 - 0.05 = 0.95: the expected surprisal of a calibrated
  forecaster. **excess** = surprisal - 0.95. Calm reads 0, a bad miss reads up to +2.05.
- A bucket with no readings stays `missing` (scoring above), never calm.
- **Display gate**, per horizon (`/series/{id}/surprise` only): the served model is not a baseline,
  live 80 % coverage in 0.72-0.88 over >= 200 scores, not live-worse than the baseline.
- **Bus event** `prediction.surprise.v1` on `orion:prediction:surprise` (2026-11-11, kill switch
  `PREDICTION_SURPRISE_EVENTS_ENABLED`, on). One per scored row that passes `event_gate`, judged on
  the row alone: champion; the model that served this horizon in the run that ISSUED the forecast
  (`prediction_model_run.assignment`) is not a baseline; the range is adaptive
  (`interval_source = 'adaptive'`, so 5 and 15 min only); a real actual. A missing bucket never
  publishes. No monitor pass is needed, so outcomes scored right after a restart are not lost; an
  error building events never costs the scores, exceedance or shadow scoring (`last_error` in
  `/health` `series.<id>.surprise_events`, with published / refused-by-reason counters).
  Consumer: orion-substrate-runtime folds it into `node:prediction.room` (office) and
  `node:prediction.body` (cabinet) (`orion/substrate/prediction_surprise.py`).
- **Chat-turn surprise** (2026-11-13, `app/turn_surprise.py`, kill switch
  `PREDICTION_TURN_SURPRISE_EVENTS_ENABLED`, on). After each turn self-bet settle pass, every settled
  chat turn (bare-UUID session) whose used bets carry information publishes one
  `prediction.turn_surprise.v1` on `orion:prediction:turn_surprise`. Used bets: asks a question and
  more steps than usual, the two kinds that beat the chat caller's own trailing base rate held out
  (`evals/run_turn_surprise_replay_eval.py`; fetches and longer-reply do not and are left out). Each
  stated p goes through a logistic map fit on the faculty's settled chat bets of the 7 days strictly
  before the turn (ridge toward the identity map; fewer than 20 earlier bets: skipped). Per bet:
  excess = -ln q(outcome) minus its expected value, calm variance q(1-q)logit(q)^2; per turn they are
  summed into a z. A turn placed more than 60 min before it settles (a backlog) is never published.
  Consumer: orion-substrate-runtime's `node:prediction.chat_turn` (replaces `node:substrate.chat`).
  `/health` `turn_self_bets.turn_surprise` holds the counters.
- `GET /series/{id}/surprise?hours=24`: mean excess per horizon vs its 95 % null band (independent
  origins only), share of p <= 0.05 / 0.2, and each horizon's gate reason.

**Calm check, 2026-11-10.** With one backtest width per horizon, a quiet 24 h read cabinet 15 min
-0.28 and office 15 min -0.36 (7 days: -0.12 each, band +-0.06). The ranges were calibrated on
average, but calm and busy hours got the same width, so calm days read too calm.

**Adaptive ranges** (`app/adaptive.py`, kill switch `PREDICTION_ADAPTIVE_INTERVALS_ENABLED`, on by
default). The champion's range at horizons up to 15 min is calibrated on the last 3 days of the
live scores of the model serving that horizon now. Each miss is divided by how big the 5-min misses were in the hour before (normalized
conformal), and the range is then multiplied by the current hour's value. Calm hours get narrow
ranges and busy hours wide ones. Scaling by how fast the reading moved was tried first and
overcorrects: smooth ramps the model tracks read as busy. Horizons past 15 min (60 min went too
narrow in replay), thin pools (under one day of that model's scores), a stale last hour, steps served
by the baseline after a model failure, and any error here keep the backtest range. Each stored
forecast row records its source (`prediction_forecast.interval_source`, migration
`manual_migration_prediction_forecast_interval_source_v1.sql`); `/health` shows the last one per
horizon. Exceedance probabilities still use the backtest paths.

Replay with this code (`evals/run_adaptive_interval_replay_eval.py --days 14`, same days and same
forecasts), days calm at 5/15 min: cabinet 13/13, 12/13 (backtest ranges 2/13, 7/13); office 6/6,
6/6 (backtest 1/6, 2/6). 80 % coverage 0.76-0.81.

**Calm check, 2026-11-11 (passes)**, live forecasts issued with adaptive ranges, 24 h
(`evals/run_surprise_calm_live_eval.py --hours 24 --source adaptive`): mean excess cabinet 5 min
+0.004 +-0.230 (n=52, thin: its 5-min model changed 11-10 13:08 and the adaptive pool refills),
cabinet 15 min -0.072 +-0.167, office 5 min -0.032 +-0.099, office 15 min -0.050 +-0.179; all calm,
80 % coverage 0.79-0.85. This is what let the bus event ship.
`evals/run_surprise_node_replay_eval.py --hours 72` replays the event gate and the substrate fold
over live rows: what the two nodes would have read.

## Organ sentinels (`app/scouts/`, issue #5157, shadow)

A sentinel notices when one of Orion's organs goes quiet, or writes far more or less than it normally does. A region is one kind of
event in Orion's chronicle (`temporal_self_event`). Plain code, no model. Design:
`docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md`.

About every 24 minutes the loop makes one look, at most 60 a day:

1. **Pick** (`schedule.py`). Any region that would otherwise go 24 h without a look goes first. Otherwise the best
   `expected surprise * reach / read seconds`. One scored pick in five ignores reach. Reach is 1 for every region for now.
2. **Forecast** (`forecast.py`), from the latest 28 days outside any change already found, and store it in `scout_look`. A silence
   is judged by its length in whole hours. A count is judged only when the 6 h window holds rows, by time of day.
3. **Read** (`reads.py`), one bounded SQL as `orion_readonly`. The window ends before now by the time in which 95 % of that kind's rows
   arrive, and later rows are left out of the past too.
4. **Grade**. `stable`, `changed` (one in ten, after the charge `ln(60)`, the looks a day), `unavailable` (the read failed, never
   `stable`), or `inconclusive` with its reason. `quiet_too_early` on a stable look means silent now, but not yet long enough to
   tell: `silence_visible_h` says how long that takes. A silence that has changed stays `changed` until a row comes.
5. **Say whose doing it was** (`grading.py`). `independent` is true, false or unknown: false when an act Prime or Juniper decided on
   has a stored path to what was graded, unknown when it cannot be traced.

- **Weekly check**. Each region is tested against its own forecast on 56 windows the fit did not use, so it needs 42 days of rows (about
  2026-12-27). Before that, and after a failed check, a look is `inconclusive` (`calibration_not_run`, `not_calibrated`) and has no
  surprise. The result travels in `forecast_json.calibration`.
- **Prime's presence**. Off, or not saved for 3 ticks (`orion:prime:presence:latest`): no look starts.
- **Shadow**. A look never leaves `scout_look`. Its reader, orion-explorer, has the switch (`SCOUTS_SHADOW`, there): no finding while true.
- **Endpoints**. `GET /scouts/census?hours=6`, `GET /scouts/regions` (never reach, the arm or a score: they are hidden while the
  comparison of modes runs), `POST /scouts/regions/{id}/accept` with `{"accepted_by": "...", "ended": false}`: what the region does
  now is its new normal, or it has ended (an ended region can be accepted again). Kinds that nothing writes any more are listed in
  `config/prediction/scout_sources.yaml` (`retired`) and never looked at. `traced` keeps two shares apart: looks with a particular act to
  check, and how many of those were traced; and looks with none, where `independent` only means there was nothing to check.
  `acts_not_read` counts looks whose acts could not be read. The half mark of the hunger road counts only the looks with an act to check.
  `failed_checks` says how many weekly checks a region has failed in a row, and since when. `regions_unread` says why the list of regions is
  old. `/health` `scouts` holds the last look.
- **Kill switch** `SCOUTS_ENABLED=false`. Tables: `services/orion-sql-db/manual_migration_scout_look_v1.sql`, then
  `scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql` and `scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql`.
- **Eval** (reads only): `PREDICTION_PG_DSN=... python evals/run_sentinel_replay_eval.py` says how many past windows the fitted
  forecast calls ordinary, region by region.

## Street rhythm surprise (`app/street_rhythm.py`, 2026-11-25, shadow)

How surprised the walkway rhythm forecast was by who did or didn't appear. This is Orion's one real
perception prediction error. The room camera has no forecast, so it has no counterpart. Design:
`docs/superpowers/specs/2026-11-24-pe-retire-perception-and-alarms-design.md` rev 4, item 5.

- **Source** (read-only): orion-sql-writer's rhythm learner (`vision_rhythm.py`) writes each
  expectation in `vision_percept_expectation` before its window opens ("this subject appears on the
  walkway in this window, with probability p"). It scores the expectation after the window closes:
  met, missed, or unscorable.
- **Score**: the RAW stated p, clamped to [0.02, 0.98]. Surprisal = -ln p(outcome); excess = surprisal
  minus the binary entropy of p (mean 0 under calibration); calm variance p(1-p)logit(p)^2. No
  recalibration: held out, it made log loss worse by 0.0067 nats.
- **Refused, never scored as misses**: unscorable windows (the camera did not watch), and
  `individual:` subjects with no sighting in the 7 days before the window (`stale_key`) or no
  sighting at all (`unknown_key`; a re-anchor can remove a key, #3388). Label subjects
  (`label:vehicle`, `label:mail truck`; not stated any more since 2026-12-30) are classes and have no stale rule.
- **Publish**: every `PREDICTION_STREET_RHYTHM_TICK_SEC` (60 s), each new outcome scored in the last
  30 min goes out as one `prediction.street_rhythm_surprise.v1` on
  `orion:prediction:street_rhythm_surprise`. Kill switch `PREDICTION_STREET_RHYTHM_EVENTS_ENABLED` (on).
  `/health` `street_rhythm` holds the counters (scored / refused by reason / published).
- **Consumer**: orion-substrate-runtime folds it into `node:prediction.street_rhythm`, a world node.
  The node is in SHADOW: it is written and recorded, but attention and curiosity skip it until the
  calm check below passes.
- **Calm check (the go-live gate)**: `evals/run_street_rhythm_calm_eval.py --days 7 --check`. It passes
  when the mean-excess 95 % CI covers 0, p99 <= 1.2 nats, max <= 4.0 nats, and there are at most 2
  misses at stated p >= 0.9. It also reports the refusal rate, n per calibration bucket, excess by key
  age, and the correlation with walkway scene change and the street alarm. CI runs it on the committed
  14-day fixture (`evals/fixtures/street_rhythm_2026-11-25.json`, ids hashed, no names).

## The walkway by parts of the day (`app/street_bands.py`, 2026-12-30)

How likely is a person, a dog or the mail truck between 9 and 12 tomorrow? Design:
`docs/superpowers/specs/2026-12-30-street-bands-design.md`. Model: `orion/prediction/street_bands.py`.

- **State**: after 22:10 local, 15 rows for tomorrow (3 kinds x 5 bands: 6-9, 9-12, 12-15, 15-18, 18-22), from the
  same band on the 28 days before. For people also a range of how many times someone came by. That counts arrivals (in
  view after five minutes without one), never heads. A band with under 10 watched days states nothing. A row is written
  once, before its band opens. `flat_p` beside each chance is the guess that knows only how busy the street is: arrivals
  spread evenly over the watched hours of these five bands, so 6 to 22, never the night.
- **Grade**: 10 minutes after a band ends. `met` if it came; `missed` only when the camera delivered at least 80 % of
  the band's minutes, otherwise `unscorable`.
- **Out**: rows in `street_band_forecast`; each graded one also goes out as `prediction.street_rhythm_surprise.v1` with
  `subject_kind: band`. An orion-substrate-runtime from before 2026-12-30 does not know that word: it counts the event
  in `invalid_total` and drops it.
- **Reader**: orion-actions' nightly walkway entries (22:30 local), and the self-monitor (`vision.street_bands`).
- **Switch**: `PREDICTION_STREET_BANDS_ENABLED` (on). It runs with `PREDICTION_STREET_RHYTHM_EVENTS_ENABLED=false` too;
  then nothing is published. `/health` `street_bands` shows the last pass.
- **Eval** (reads only): `PREDICTION_PG_DSN=... python evals/run_street_bands_replay_eval.py --days 14` replays the model
  against the flat guess. After 14 days live, a kind that does not win is dropped from `SUBJECTS`.

## Family A: every body and room reading at once

"What will my body and room read next?" for every raw reading together, 5 and 15 min ahead (spec:
`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`, "A. Neural forecaster").
Slice 1 (#3267) built the gate and the baselines and measured them. Slice 2 runs them live in this
service's own select -> issue -> score loop as one multivariate series (`app/family_a_live.py`, own task,
same `PREDICTION_TICK_SEC`). Since #3575 (2026-11-18) its body and room joint groups are published as
`prediction.joint_surprise.v1` and become `node:prediction.body_joint` / `.room_joint` in substrate-runtime
(successor of `node:substrate.biometrics`); see **Joint groups** below.

**Live loop** (`PREDICTION_FAMILY_A_ENABLED`, on):

- **Select** at start and every `PREDICTION_SELECT_INTERVAL_SEC` (~15-30 s at host load ~150): 14 days,
  screen every input, backtest `ridge_var` vs the better baseline on 2 seeds (inputs screened on each
  seed's training rows only), serve `ridge_var` at a horizon only if it wins on both, else `ar`. Refit
  the served rung on the whole window. A calibration pool under 200 rows refuses the selection (the
  previous run keeps serving). Rows in `prediction_model_run` (`series_id = 'family_a'`): one
  `model` row per rung (backtest per seed) and the served `champion_blend` (`assignment`: horizon ->
  rung; `metrics`: manifest, targets, standardisation, whitening covariance, both calibration pools,
  ~100 KB), so rows issued before a restart are scored with the run that issued them. Run rows are not
  pruned (~4 a day). A selection longer than ~4 min makes the next bucket's 5 min horizon late (skipped).
- **Issue** each completed 5-min bucket: the hygiene gate on the last 24 h of every named input (present,
  fresh, inside its training band, and not frozen). Frozen (#3370): one value other than the rest floor
  covers more of the 24 h than `flat_margin` (0.5) of the way from the input's flattest normal training
  day (`stats.max_day_mode_share`: largest such share among whole days at or under `max_mode_share`) to
  1.0. The rest floor (`stats.rest_floor`) is a low reached on at least two normal days (PM2.5's 0), never
  the window minimum, so a probe dead at -127 is a new low, not rest. Values at the rest floor never count;
  a sensor frozen AT its rest floor is therefore not caught. The bucket is refused (`flat_beyond_training`) until the next select, which drops the input
  with the same reason and serves the rest. Live smoke: real readings held at their median were refused
  after 12-14 h, and a probe held at -127 after 12 h (`evals/run_family_a_gate_replay_eval.py --freeze <input>
  [--freeze-at -127]`); before, ~12 days (and the dead probe read as rest after the next select). Refused
  -> one `prediction_joint_surprise` row per horizon with `status = 'refused'` and the reasons
  (`refusal`), a `family_a_issue_refused` log line, nothing forecast. Passed -> per reading a
  `prediction_forecast` row (`series_id = 'family_a:<reading>'`, role `champion`, model = the rung,
  80/95 % ranges from its validation residuals, `interval_source = 'validation'`), the other rung as a
  `prediction_shadow_forecast` row, and per horizon one joint row (`status = 'issued'`, `difficulty` =
  the hour-before miss size known now). A horizon whose target bucket already completed is skipped
  (`late_horizons`), never back-filled. ~23k reading rows a day; reading rows are pruned after 35 days,
  joint rows kept.
- **Score** each tick, before issuing: reading rows get the real bucket mean or `missing`; each joint row
  gets d^2 on the readings that arrived (whitened by the issuing run's covariance), `p_static`,
  `p_adaptive`, the served `p` (`calibration` = `adaptive`, or `static:no_difficulty` when the last hour
  holds < 6 scored rows, e.g. after a restart) and `excess` = -ln p - `calm_point`. Fewer than half the
  usable readings -> `missing` (`too_few_readings`); a run with no calibration -> `missing`, never calm.
  Tails are log tails, so two extreme misses never tie at 0.
- `/health` -> `family_a`: served run and rungs, last select / issue / score, counters (issued, refused,
  late horizons, scored, missing), errors. A missing `prediction_joint_surprise` table or a bad config
  stops family A only (`family_a.error = "not started: ..."`), never the service.
- BLAS (OpenBLAS) is held to 4 threads for the whole process from start (`family_a_live.limit_blas`):
  its default of one thread per core made one family A fit take > 120 s on the loaded host vs 1.5 s.
  The single-series loop's numpy calls run on the same 4 threads.
- The self-monitor does not grade `family_a:` reading rows yet (`orion/self_monitor/collect.py`).
- **Joint groups** (#3575 / #3580): every input has a `group` in the config (`body`: machines, cabinet,
  closet, AC, office temp; `room`: office eCO2/TVOC, PM2.5, lux, humidity -- classified by cause; `none`: office sound, blend only until #3581 fixes the meter).
  Select fits each group's own covariance, static and adaptive calibration tails on the same residuals
  (`metrics[h]["groups"]`; a group with no target or a pool under 200 rows is skipped, `groups_skipped`).
  Issue writes one more joint row per group per horizon (`family = 'family_a_body' / 'family_a_room'`,
  own hour-before difficulty); score scores them in the same pass from the same readings. Scored group rows
  with the adaptive p and a target <= 30 min old are published on `orion:prediction:joint_surprise`
  (`PREDICTION_JOINT_SURPRISE_EVENTS_ENABLED`, on); the blended row is stored, never published. Calm check
  per group: `evals/run_family_a_calm_live_eval.py --family all` (also `--exclude START..END` for outages).

- **Inputs**: `config/prediction/family_a.v1.yaml`, 45 candidates read as 5-min means from the raw tables
  only (`orion_biometrics_summary.measurements`, `orion_biometrics_cluster`, `home_cooling_sample`,
  `office_env_sample` / `closet_env_sample` payload measurements; `app/family_a_load.py`). A key or id
  that names a hint channel (`*_pressure`, `prediction_error*`, `action_warrant`, ...) or any other table
  is refused when the config loads.
- **Hygiene gate** (`app/family_a.py`, thresholds fixed in the config): present in >= 50 % of buckets; no
  value over 85 %; >= 50 distinct values; >= 75 % of whole days touch the central 80 % band and daily
  medians are not a monotone drift (a decay-to-zero fails); not a duplicate of an earlier input (|corr|
  > 0.999). Resting on its floor > 50 % of the time = event-like = input only, never a target. Missing is
  NaN plus a mask channel, never 0.0. Standardisation from training rows only, kept in the manifest. At
  scoring time (windows < 7 days) every named input must be present, inside its training band and fresh
  (30 min), or the bucket refuses. The degeneracy checks (one value, few distinct, event-like) run only at
  select time over 14 days, never per bucket: a reading resting flat at its floor for a day (office PM2.5
  at 0 in clean air) is calm, not broken. A reading resting at its training minimum is in regime even
  when that minimum sits below the band.
- **Rungs**: persistence; per-series AR (ridge on the last 6 buckets); `ridge_var` = the AR forecast plus
  a ridge on lags 0-12 of every input + masks + time of day (so at a large penalty it is AR, and it can
  only win by what the other readings add). Backtest: the repo's `block_purged_temporal_split`
  (`orion/mood_arc/fit_encoder.py`), 5 blocks, purged by lag + lead, >= 2 seeds that move the block
  edges. A win needs the overlap-aware paired t (`backtest.paired_gap`) AND a 2-hour block bootstrap both
  at p < 0.05, against the better baseline per target.
- **Joint surprise**: ridge residuals whitened by their own covariance (shrunk,
  eigen-clipped to stay positive definite; Mahalanobis
  d^2 on the observed readings, chi-square tail), then a conformal p against calibration rows that chose nothing (the ridge penalty is picked on a
  second split of the fit rows).
  surprisal = -ln p; calm point = E[-ln p] of a uniform conformal p (-> 1.0); excess rests at 0 by theory.
  One event moving four coupled readings scores about one miss, not four. The eval also names the
  readings that carry each big miss (a hint, not a cause; stored per row as `top_shares`).
- **Adaptive calibration** (served): d^2 is divided by the hour-before difficulty (mean d^2 / dof of the
  rows whose target fell in the hour up to the origin, floored at the 5th percentile) and the conformal
  p is taken against calibration rows scaled the same way (normalized conformal, as `app/adaptive.py`).
  One covariance gave calm and busy hours the same yardstick: a calm day read below 0, a busy one far
  above. A busy stretch reads as surprise for about an hour, then as the new normal.

Slice 1, 2026-10-30..11-13 (14 days, 3 seeds): 41 targets, 1 covariate (cabinet light), refused hecate watts
(98.6 % one value), office TVOC (duplicate of eCO2), office sound dBA (only 38 % present: starts 11-07).
`ridge_var` beats the best baseline at every seed: 5 min loss x0.94-0.96, 15 min x0.96-0.98 (paired t
p <= 0.005, bootstrap p <= 0.001). The joint excess on the last 24 h (model trained before it) reads -0.03
(5 min) and -0.18 (15 min), both 95 % intervals contain 0. Only 9 days hold every target (closet, PM and lux sensors
started 11-05), so no neural rung yet: the spec asks for 21 days (2026-11-26 at the earliest).

Slice 2, 2026-10-30 07:10..11-13 07:10 (masks at every lag, train-rows screen, gap-respecting bootstrap,
log tails): `ridge_var` still wins at every seed (5 min x0.939-0.959, 15 min x0.968-0.981). Joint score,
static vs adaptive on held-out blocks (6 runs): mean excess CI contains 0 in 5/6 vs 6/6, p <= 0.05
0.057-0.097 vs 0.050-0.060, hours at rest 0.45-0.67 vs 0.56-0.65 (calibrated 0.54). On the last 24 h
(busy: host load ~150): static +1.00 / +0.84 with 28-29 % of p <= 0.05, adaptive +0.04 / +0.04 (CIs
contain 0), 7 %. Replay of the live loop itself over 11-12 07:11..11-13 07:11
(`run_family_a_calm_live_eval.py --replay-hours 24`): 287 issues, 0 refused, 570 joint rows scored;
served excess +0.07 [-0.07, +0.27] (5 min), +0.07 [-0.08, +0.29] (15 min); median per-reading 80 %
coverage 0.80 (athena load / CPU watts 0.41 / 0.43: #3310). The 7-day live calm check is #3309.

## Family C: what do my own actions do? (`GET /effects/table`)

Spec: `docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`, "C. Causal effects".
Code: `app/family_c.py`. Slice 1 is read-only and eval-only: no bus event, no node, no consumer.

**The effect table.** One row per (actuator, reading, window). The window is minutes after the act
starts: from the experiment's burn-in to the end of its block (the part of each block the switchback
analysis reads). Each row has the ON-minus-OFF estimate, its 95 % interval, SE, blocks per arm, and
the experiment ids. Rows come only from finished (`analyzed`) randomised switchback experiments, over
every raw reading family A reads. Nothing is stored: `GET /effects/table` recomputes the rows from the
logged blocks and the raw readings (cached per experiment). Several experiments of the same actuator
pool by inverse variance. `family_c.choose()` is the only reader for acting or forecasting, and it
refuses any row whose method is not `randomised`.

**The efference copy.** Before an act: take a family A forecast whose bucket closed at or before the
act started (it has not seen the act) and whose target falls in the row's window, while the act is
still on. Move its quantiles by the effect, and widen them for the effect's SE (read off the row's own
t interval). After the act: score the real reading in family A's unit (excess = -ln p - 1, calm 0 by
theory). The same reading is also scored against the forecast alone. `gain` is the log predictive
density with the effect minus without it. That is a proper score: a table that only adds uncertainty
loses. It is positive when knowing the effect helped.
`family_c.gate()` reports the mean gain over acts, its SE and prob_better. There is no alpha line.

Live state, 2026-11-15 (`evals/run_family_c_live_eval.py`): one experiment ever ran
(`vision.focus:walkway`, 2026-10-29, 12 x 20-min blocks). 45 rows, 31 with an estimate. 1 of 31 rows
has p <= 0.05, which is about what chance gives with 31 rows. Cabinet temperature: +0.29 C, 95 %
-0.47..+1.04. The other 14 readings had no data during that experiment. No act has been scored live. Rest
check with no act (48 h of scored family A forecasts): mean excess +0.099 (5 min) and -0.030
(15 min); both 95 % intervals contain 0. A single Gaussian read off the 80 % range did not rest
(+0.614 / +0.257), so the scorer reads all 9 stored quantiles.

### Experiment 1: hold a town session, at random (`app/town_hold.py`, 2026-11-16)

Design: `docs/superpowers/specs/2026-11-16-family-c-first-experiment-economy-native.md`; Juniper's yes on #3482.
When an AI Town session is about to be allowed to start, the runner takes the next arm from the night's
seeded list. ON: nothing happens, the town plays as today. OFF: no new session for 40 minutes (Redis
`orion:physiology:run_cap:aitown.session`, TTL 90 s refreshed every 30 s, `set_at` fixed at the block start;
orion-embodiment obeys it at its start gate). Running sessions are never stopped; the 2 h daily cap is
unchanged. The list is balanced and never has 3 OFF in a row.

- **Start (operator only):** `POST /experiments/town-hold/run {"nights": 16}`. Holds nothing until the next
  night (00:00-08:00 America/Denver). Refused while another run is scheduled or active, or while embodiment
  cannot be read or does not obey the override. The schedule lives in Redis
  (`orion:prediction:experiment:town_hold:schedule`): a rebuild cancels the night in progress (`recover()`)
  and the run continues from the next night. `POST /experiments/town-hold/abort` ends the night and the run.
- **Per decision:** 60 s before the town's own `start_eligible_at` a pending hold goes on, then the town is read
  again (a start already in flight voids the decision). At eligibility: the stop rules (tier-0/1 work queued
  on `fast` > 5 s; cabinet at/above `thermal_gate.hot` or missing; strain latched, stale or unknown) and the
  experiment's own binding bid (family `prediction.experiment`, tier 2, producer
  `orion-prediction.experiment.binding`): anything but `funded` refuses the decision (no arm used; logged).
  The arm is logged before the key changes. A session inside an OFF block aborts the night as contaminated.
- **Read:** `GET /experiments/town-hold` (the live night), `GET /experiments/town-hold/preview` (dry run, no
  writes), `GET /effects/table` (rows `actuator = run_cap:aitown.session`, window 2..35 min, `method =
  randomised`, pooled over nights with night as stratum and a restricted permutation test). Lane-cost targets
  computed per block from `gpu_pool_leases` and Kev's appraisals: `lane.fast.tier1_hold_s` (primary),
  `lane.fast.grant_wait_s`, `lane.fast.grant_wait_p95_s`, `lane.kev.latency_ms_p50`.
- **After the last night** the runner stores ONE result row (`prediction_effect_estimate`, estimator
  `family_c_pooled_run`); orion-durable-runs turns it into Orion's experience `experiment_result`. A run whose
  manipulation check did not pass tells Orion no number, and no answer or effect table uses it.
  `POST /experiments/town-hold/{run_id}/result` re-does it.
- Evals: `evals/run_town_hold_synthetic_eval.py` (CI), `evals/run_town_hold_replay_eval.py` (Patch 0, live
  read-only: per-block spread and MDE), `evals/run_town_hold_dry_run_eval.py` (live read-only: tonight's plan).

## Learning progress (`GET /learning-progress`)

Are Orion's forecasts getting better or worse? (`app/learning_progress.py`; choice-as-EFE design Step 1,
`docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md`.) Oudeyer and Kaplan's learning
progress: the drop in error over time, not low error.

- `skill(day) = 1 - MAE(champion) / MAE(baseline)` over paired scored rows at 15 min, one UTC day. A hard day moves
  both errors, so skill cancels most of the weather.
- `learning_progress = mean skill(last 7 complete days) - mean skill(the 7 before)`.
- **Only cabinet and office temperature.** The metric gate passed for these two only.
- **Same models on both sides.** Only days after the last roster change count. The roster key per day is the set
  of fitted model names plus the selection config on the day's last `champion_blend` run: `gate_version`,
  `covariates`, `overlap_covariates`. So a gate-rule or covariate change under the same model names also counts
  (cabinet: 10-21 covariates, 10-23 gate v3, 11-03). A model joining is our deploy, not learning. Fewer than 5
  usable days on a side: `insufficient`, with a reason (never 0). Known gap: a change to a model's own code under
  the same name is not seen; no table records a code or image version (#3691).
- **Rest.** `direction` is `flat` unless the t passes Student's two-sided 5% cut at the Welch-Satterthwaite df
  (about 2.2-2.4 live) and the change is at least 0.05 in skill. Flat is the calm reading.
- **Weather spells.** Daily skill is autocorrelated, so independent-day (Welch) errors were too small: at a
  day-to-day correlation of 0.2-0.3 that rule called a move on 9-12% of null looks, not 5%. The standard error is
  now the exact AR(1) one (window means, their covariance, bias-corrected variances, matching df). `rho` is
  estimated from 56 days of same-roster history: residuals of 7-day blocks after their own mean and trend, lag-1,
  moment-matched; clamped to [0, 0.6]; then shrunk toward 0.3 (the prior counts as 24 day pairs); under 12 day
  pairs it is 0.3. At `rho` 0 it is the Welch test exactly. Null false-move rate per look: 1.7-5.1% at `rho` 0-0.3
  (Welch 4-13%). Per week (7 overlapping daily looks) it is about 12-21%; Prime reads each look's `p_value`.
- Computed on read. No table, no node, no bus event. Not a market family (design: not before Step 3).

Response: `{as_of, horizon_min, window_days, alpha, min_effect, series: [{series_id, status, reason,
learning_progress, se, t, t_crit, p_value, direction, recent: {start, end, days, mean_skill}, prior: {...},
roster_changed_on, rho, rho_pairs, rho_source, se_iid}]}`. `se`/`t`/`p_value` are the AR(1) ones; `se_iid` is the
plain Welch SE for comparison; `rho_source` is `estimated` (history, shrunk), `prior` (fewer than 12 pairs) or
`given`. `?series_id=` reads one; any other series is 404.

Live replay (`evals/run_learning_progress_live_eval.py`, 2026-11-18, after #3691): cabinet flat 3, insufficient
17; office flat 3. Office's earlier `better` (11-16) came from days before the 11-03 gate-rule change and is now
excluded. Null eval: `evals/run_learning_progress_null_eval.py` (shuffled labels, circular shifts, simulated AR(1)).

## Contracts

- Bus: `orion:prediction:forecast` (`PredictionForecastV1`, `orion/schemas/prediction.py`).
  Consumer: orion-hardware-watch shows the shed probability beside each reflex decision
  (observe-only).
- Tables: `services/orion-sql-db/manual_migration_prediction_v1.sql`, `manual_migration_prediction_change_events_v1.sql`, `manual_migration_prediction_action_bet_v1.sql`, `manual_migration_prediction_bill_forecast_v1.sql`, `manual_migration_prediction_joint_surprise_v1.sql` (family A).
  Reads (read-only, other services' tables): `orion_biometrics_summary`, `orion_biometrics_cluster`,
  `home_cooling_sample`, `office_env_sample` (index: `manual_migration_prediction_office_env_idx_v1.sql`), `energy_usage_interval`, `energy_bill_actual`.
- Series registry: `config/prediction/series.v1.yaml` (baked into the image).

## Run

```bash
# apply the migration first (additive):
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_prediction_v1.sql
scripts/safe_docker_build.sh orion-prediction up -d --build      # from clean primary main only
curl -fsS http://localhost:8132/health
curl -fsS http://localhost:8132/series/athena.cabinet_temp_c/models
```

## Tests and evals

```bash
cd services/orion-prediction
PYTHONPATH=../..:. python -m pytest tests -q
PYTHONPATH=../..:. python evals/run_causal_calibration_eval.py          # planted effects, many seeds
PYTHONPATH=../..:. python evals/run_family_c_synthetic_eval.py          # family C: switchback -> table -> efference copy (planted)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_family_c_live_eval.py --hours 48  # family C table + rest check + planted-act replay (read-only, ~15 s)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_surprise_calm_live_eval.py --hours 24   # surprise calm check (live, read-only)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_surprise_node_replay_eval.py --hours 72  # gate + node fold replayed (live, read-only)
OPENBLAS_NUM_THREADS=4 POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_family_a_baselines_eval.py --days 14 --seeds 0 1 2 [--out <dir>]  # family A gate + rungs + static vs adaptive joint surprise (read-only, ~75 s)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_family_a_calm_live_eval.py --hours 168 --family all  # family A calm check on stored joint rows, blend + each group (PASS needs 7 days)
OPENBLAS_NUM_THREADS=4 POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_family_a_calm_live_eval.py --replay-hours 24  # dry run of the live loop in memory (read-only, ~4 min)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_family_a_gate_replay_eval.py --hours 24 [--compare-module /tmp/fa_old.py]  # per-bucket gate replay vs stored refusals; FAIL on any degeneracy refusal (read-only, ~10 s)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_adaptive_interval_replay_eval.py --days 14   # adaptive ranges replayed (read-only, ~6 min)
PYTHONPATH=../..:. python evals/run_cabinet_replay_eval.py --windows 16 # real cabinet history
PYTHONPATH=../..:. python evals/run_cabinet_replay_eval.py --train-from 2026-10-23T19:25:21Z [--without-overlap]
PYTHONPATH=../..:. python evals/run_heat_per_watt_eval.py [--live --experiment-id <uuid>]  # planted slope, null
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_air_path_eval.py --days 30  # closet top: lead/lag, forecast gain, slopes, residual (read-only, ~45 s)
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_event_pair_live_eval.py  # live vision pairs, read-only
POSTGRES_URI=... PYTHONPATH=../..:. python evals/run_act_chain_replay_eval.py [--since 2026-10-23]  # family B act chain, read-only, ~3 s
python evals/export_cabinet_fixture.py --until <iso>                     # refresh the fixture
```

## Rest mode

A turn bet that overlaps circe's rest is voided. Joint surprise is not published for a forecast that spans circe or hecate going to rest or waking (`events_dropped_host_resting`); the scored row is kept. The `room` group, and forecasts inside a settled rest, are told as usual. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.
