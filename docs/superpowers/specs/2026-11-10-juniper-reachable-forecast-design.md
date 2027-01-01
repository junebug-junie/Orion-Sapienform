# Juniper reachable: hourly forecast (prediction-error suite, family B, item 1)

Parent spec: `2026-11-08-prediction-error-suite-rebuild-design.md` (PR #3168), family B.
Juniper's go (2026-11-10): build it in full; "we can be honest that it fails and still roll w it".

## What it does

Every hour, orion-prediction forecasts: will Juniper send Orion a message in the next hour? An hour
later it checks what really happened and grades itself against a plain base rate. No consumer yet
(outreach timing is the intended one, in a later patch). No bus event: the metric-lineage ratchet
refuses a channel with no consumer, so the event ships with its consumer.

## Inputs

- **Outcome / history:** `chat_message` rows with `role = 'user'` outside `orion_*` sessions
  (`store.JUNIPER_MESSAGE_SQL`). Read-only; the hub owns the table. Replies to Orion's outreach count
  (25 of 120): a reply is reachability. The timestamp is when the turn landed, not when she hit send.
- **State (Markov):** hours since Juniper's last message, 5 buckets: <1 h, 1-3, 3-12, 12-48, >48.
- **Juniper's own rules of thumb (2026-11-10), checked against her history before use:**

  | rule | hours | messages | in the model |
  |---|---|---|---|
  | asleep 03:00-08:00 Denver | 510 | 0 | yes |
  | weekends, no coding before noon | 361 | 0 | yes |
  | Mondays out of Claude tokens until reset | 360 | 4 (0.4x) | yes |
  | evenings 18:00-03:00 | 926 | 38 (3.3x) | yes |
  | weekday kid pickup 15:00-16:30, driving | 144 | 4 (1.2x) | yes, as her prior; the data may pull it back |

- **Activity (cocreation signals):** `juniper_affective_state_log.message_count`, Juniper's own typed
  Claude Code messages in ~15 min windows (orion-cocreation-signals, since 2026-08-14). Typed in the
  last hour: 4.0x overall, 3.1x in cold hours. Claude commits, PR merges and git pulls show the same
  2.5-4x lift but are not in the DB the service reads, and typing is the direct form of them.
- **Tested and dropped:** office camera `cam0` (1.2x; the first test mixed in walkway and doorbell
  passers-by), day-of-week x hour cells (21 active days cannot fill them).
- Recency weight 0.5^(age / 60 d).

## Models (all fit from scratch each hour, from data strictly before the origin)

| name | role | what |
|---|---|---|
| `reachable_base_rate` | baseline | weighted rate over all past hours, prior 2 % (0.5 in 25 h) |
| `reachable_state` | contender | state-bucket rate, backed off to base (K = 8) |
| `reachable_activity_logit` | **served** | logistic, Juniper's rules as priors: state + clock rules + Claude typing |

Lambda 1 and half-life 60 d were picked from a 4-point grid (lambda {0.1, 1} x half-life {14, 60})
on the same replay, for the best cold-hour result. That choice is a forking path; the live record is
the clean test.

## Grade (no alpha)

Juniper, 2026-11-10: "0.05 is arbitrary." The grade draws no pass/fail line. Per subset it reports
the daily mean log-loss gap (model - reference), its overlap-aware standard error
(`backtest.paired_win_p`, lag 1, unit = local day), and `prob_better` = the chance the model is
really better (flat prior, t approximation; `backtest.paired_gap`). A consumer sets its own bar on `prob_better` from the cost of
acting wrongly: outreach timing will have to state that cost.

Subsets: **all** hours; **cold** hours (no message in the 3 h before the origin: "will she come
back?"). Also `activity_vs_state` (do the clock rules and typing add anything over the state alone)
and a calibration table. A Wilcoxon / sign test on daily differences is banned here: quiet days give
the model dozens of hair-thin wins, and the sign test called a cold-hour model "significant"
(p < 0.001) whose mean loss was worse.

## Juniper's rules are starting beliefs, not features the data may veto (2026-11-11)

Juniper: "I gave you a shit ton of heuristics... Why are you going for perfection? We will only get
more and more datapoints." An earlier draft let the data drop her pickup rule and let a lowest-loss
contest serve the plain state model, which sidelined every rule she gave. Now each rule is a prior on
its coefficient (`PRIORS` in app/reachable.py: mean in log-odds, strength). A rule with no data stays
at her value; data moves a rule only as far as the evidence pushes it. The rules model is always
served; state and base are graded beside it.

| rule (her words) | prior log-odds | strength |
|---|---|---|
| asleep by 3am (03-08) | -3.0 | 4 |
| weekends, never coding before noon | -3.0 | 4 |
| evenings | +1.0 | 4 |
| Mondays out of tokens until reset | -1.0 | 4 |
| weekday kid pickup 15:00-16:30 (15:00 and 16:00 hours) | -1.5 | 4 |
| typed to Claude in the last hour / 1-3 h / not for 6 h | +1.0 / +0.5 / -0.5 | 1 |

Next inputs (not yet in the DB this service reads): git pulls, PR merges, the Claude limit reset time
(bus only), the Hub attention minutes (live 2026-11-11, ~2 weeks of data first).

## Replay (evals/run_reachable_replay_eval.py, live data, read-only, 07-31..11-10)

Typing-log coverage: the log starts 2026-08-14 and had outages (one of 23 h). An hour whose prior 6 h
the log covered < 90 % is left out of training, and an uncovered origin serves the state model's p
(423 of 2,457 origins).

| origins | subset | rules model LL | state LL | base LL | vs base | P(beats base) | P(beats state) |
|---|---|---|---|---|---|---|---|
| all | all hours | 0.0786 | 0.0774 | 0.1066 | +26 % | 0.95 | 0.40 |
| all | cold | 0.0497 | 0.0500 | 0.0484 | -3 % | 0.25 | 0.46 |
| typing-covered | all hours | 0.0906 | 0.0892 | 0.1250 | +28 % | 0.95 | 0.33 |
| typing-covered | cold | 0.0560 | 0.0563 | 0.0550 | -2 % | 0.22 | 0.35 |

- The rules model ties the state model overall and in cold hours: the rules cost nothing, and they
  steer the forecast where the data is thin.
- Cold hours (her coming back after 3+ quiet hours): about level with the base rate. 21 come-back
  hours in ~1,900 quiet ones; the Hub attention minutes are the next candidate clue.
- Calibration (all origins): stated 0.030 -> 0.063 observed; 0.091 -> 0.108; 0.244 -> 0.40;
  0.471 -> 0.588. Better in the middle than the ridge-at-zero draft (0.077 -> 0.14); still timid at the top.

## Metric quality gate

1. **Provenance:** `chat_message` written by the hub per user turn; reconciled against
   `chat_history_log` non-empty prompts (121 vs 120, one mismatch). `cockpit_turn_sighting` ingress
   was rejected: Juniper's hub session also carries Orion's own outreach prompts.
2. **Independence:** the outcome is Juniper's behaviour, not any substrate node; no existing metric in
   the PE suite reads chat arrival times.
3. **Theory anchor:** human messaging is bursty (inter-message times are heavy-tailed, Barabási 2005),
   so time-since-last is the first-order state; circadian rhythm is the second.
4. **Live sanity:** 2.3 % base rate; per state 48 % / 10 % / 3.6 % / 2.4 % / 0.4 % — not degenerate,
   and the rest state (>48 h quiet) reads ~0.4 %, not a floor.
5. **Existing mechanism:** none forecasts Juniper's arrival. `event_pair` tests A-raises-B, not a forecast.
6. **Reversibility:** one new table, one loop, one endpoint, one flag. Drop table + delete module.
   Claude typing: provenance `orion/dev_economics/claude_code_ingest.py` (human typed turns only, compact
   summaries and tool echoes excluded); live: 1,559 non-empty windows since 08-14, writing every ~15 min.

## Hub attention joins the model (2026-11-25, #3578)

The sensor (orion-hub #3179) records a minute when the Hub page is visible, focused, and had input in
the last 2 min (`services/orion-hub/static/js/hub-attention-tracker.js`, written by
`services/orion-hub/scripts/hub_attention_routes.py` into `hub_attention_minute`). First row
2026-11-11 03:22Z.

Inputs (`app/reachable.py`, `features`):

- `hub_lt15m`: an attended minute in `[h - 15 min, h)`. A minute row is stamped at its start, so the
  minute is wholly before the origin. Prior +1.0, strength 1 (Juniper: looking at the Hub means reachable).
- `hub_15_60m`: an attended minute in `[h - 60 min, h - 15 min)` and none in the last 15. Prior +0.5,
  strength 1.
- `hub_unknown`: the hour's 60 min window starts before the sensor's first minute. Both hub inputs are
  0 there. Prior 0.0, strength 1. These hours are NOT dropped from training (unlike the typing log's
  coverage mask): that would drop ~3 months of every other rule's data.
- Any client counts (desktop 1,445 minutes, mobile 6). A Hub that is down reads as "not looking",
  which is honest: she cannot look at a Hub that is down.
- Stored per forecast in `prediction_reachable_forecast.features` (jsonb; no migration).

Metric gate:

1. Provenance: the tracker above; one beat per minute at second :30, one row per (minute, client).
2. Independence: separate sensor from chat_message (the outcome) and the Claude typing log. Not
   independent of the outcome in spirit (she messages Orion from the Hub), which is why the window is
   strictly before the origin and the test is "next hour", not "this minute".
3. Theory: Juniper's rule, and the plain mechanism: she messages Orion through the Hub, so a Hub in
   view is the strongest available "she is at the keyboard and near Orion" signal.
4. Live sanity (Juniper's check, 2026-11-25): 1,448 minutes over 15 days, ~1 beat/minute (no double
   count), 0 minutes 03:00-10:00 Denver: it rests at 0 when she is asleep.
5. Existing mechanism: none in this forecast; `hub_attention_minute` had no reader in prediction.
6. Reversibility: three columns of the design matrix and two store reads; delete them.

Evidence before the build (Juniper's stacked check, 2026-11-25): hub features stacked on the LIVE served p
of 334 settled forecasts, trained on earlier days only:

| | all hours | cold hours |
|---|---|---|
| message rate, hub < 15 min vs not | 52 % vs 9 % | 27 % vs 7 % |
| message rate, hub 15-60 min vs not | 31 % vs 14 % | 30 % vs 5 % |
| held-out log loss, with hub vs served | 0.3156 vs 0.3500 | 0.2345 vs 0.2620 |
| gap/day (se), P(helps) | -0.034 (0.016), 0.97 | -0.039 (0.018), 0.97 |

Full fit: hub < 15 min +1.35, hub 15-60 min +0.79 log-odds.

Replay after the build (`evals/run_reachable_replay_eval.py`, 07-31..11-25, 2,814 hours, 115 with a
message; `--no-hub` for before):

| | before (no hub) | after (hub) |
|---|---|---|
| all: log loss model / state / base | 0.1124 / 0.1156 / 0.1623 | 0.1096 / 0.1156 / 0.1623 |
| all: vs base gap/day (se), P | -0.050 (0.019), 0.99 | -0.052 (0.021), 0.99 |
| all: vs state gap/day (se), P | -0.003 (0.005), 0.74 | -0.006 (0.006), 0.84 |
| cold: log loss model / state / base | 0.0708 / 0.0733 / 0.0709 | 0.0700 / 0.0733 / 0.0709 |
| cold: vs base gap/day (se), P | -0.0001 (0.004), 0.52 | -0.0017 (0.004), 0.65 |

Over ~117 days, ~103 have no sensor, so the whole-history numbers barely move. The fair comparison is
the same origins with and without hub, over the sensor's full days (`hub_paired` in the replay output; each origin refit from scratch, data
before it only):

| `hub_paired`, 11-11 00:00 .. 11-25 00:00 Denver (14 full days) | hours / msgs | loss with hub vs without | gap/day (se), P(hub better) |
|---|---|---|---|
| all | 336 / 56 | 0.3220 vs 0.3500 | -0.028 (0.021), 0.90 |
| cold | 235 / 18 | 0.2587 vs 0.2679 | -0.013 (0.011), 0.87 |

Last 7 of those days alone (scratch split of the same rows): all -0.054 (se 0.023, P 0.97), cold -0.027
(se 0.013, P 0.95).

The first week is about level (the hub coefficients sit at the prior with little sensor data behind
them); the second week is where it pays. `hub_paired` starts at the first full Denver day, so a 2-hour
stub day cannot swing a day mean. Coefficients at 2026-11-25 06:00Z: hub < 15 min
+1.29, hub 15-60 min +0.68, hub_unknown -0.34. Juniper's direction holds; the data put the 15-60 min
rule a bit above her +0.5.

## Caveats raised by Orion on #3927 (2026-11-25)

Checked against live data on 2026-11-25:

- **Hub downtime does not explain the lift.** orion-hub restarted 5 times in the 14 sensor days, 93 s in total. Of 108 messages since 11-11, 107 had an attended Hub minute in the 60 min before them: she messages through the Hub.
- **Composing spill.** In warm hours with Hub attention, 8 of 29 message hours have their first message in the first 5 min of the hour. Typing that starts before the hour can count as "looking". Cold hours with Hub attention: 0 of 3, so the cold lift is not spill, but n = 3. Tracked in #3945.
- **The "last 7 days" split was post hoc.** It was chosen after the 14-day means were seen. The live test of the Hub inputs, with its bar stated in advance, is #3945.
- **hub_unknown is an era marker.** It is 1 for every pre-11-11 hour and 0 for every live origin, so it acts as an era intercept: it absorbs the base-rate gap between the summer and November. The other coefficients are still pooled across both eras; the 60-day half-life limits how much the summer counts.
- **The sensor measures "the Hub is in focus and touched in the last 2 min".** It does not measure reading. A Hub on a second monitor, or reading without input, reads as "not looking".
- **The table holds one row per (minute, client).** The primary key is (minute, client). On 11-25: 1,489 rows = 1,489 distinct minutes (desktop 1,483, mobile 6, no minute on both); 5 rows had 2 beats (two tabs). The service reads DISTINCT minute.
- **Outreach feedback loop.** A reply to Orion's outreach is a positive label. Before outreach timing consumes this forecast, the loop must be broken: #3944. Built 2026-12-22 (PR #4539): each row also stores `p_no_outreach`, the same model refit without the past hours Orion's unsolicited messages touched. **Outreach timing reads `orion/prediction/outreach_timing.py: outreach_timing_p` and never `p`.** About a quarter of her known replies arrive too late for the mask and still train it. `tests/test_reachable_forecast_readers.py` fails on any new unexplained reader of this forecast. Spec: `2026-12-06-reachable-outreach-confound-design.md`.
- **What the live Hub test decides (#3945).** It decides nothing about the forecast: the Hub inputs are Juniper's rule and stay in. It decides whether the Hub inputs may be cited as helping, by Orion, by outreach, or by any reader of the number. A reader who acts on p should treat the Hub part as unproven: the 28-day read did not show that the Hub inputs help.
- **How big an effect the live test can see.** At 14 live days the daily gap SE is about 0.02 nats/day (replay: 0.021 all hours, 0.011 cold). A true gain of about 0.03 nats/day (the replay's all-hours size) reads P(better) of about 0.9. To read P(better) above 0.97, the gain must be about 2 SE, i.e. 0.04. A gain under 0.015 cannot be told from zero at 14 days. Stopping rule: read at 14 and at 28 live days after #3945 deploys; the 28-day read is final. P below 0.5 means that on average the Hub inputs made the forecast worse.
- **Composing spill, measured both ways (342 hours, 11-11..11-25).** (a) End the Hub window 5 min before the origin ([h-20m, h-5m)): 6 of 62 Hub hours flip off, 2 of them with a message; the message rate with the Hub on stays 49% vs 9% off. (b) Drop hours whose first message lands in the first 5 min: 9 hours removed. #3945 uses (a), because it changes the input rather than discarding outcomes, and re-runs the 14-day paired comparison for its own number.
- **How much the live era counts.** With the 60-day half-life, the 14 live days carry about 20% of the training weight (310 of 1,540 weighted hours); the ~103 pre-sensor days carry 80%. The live era becomes the majority after about 46 live days (around 2026-12-27).
- **What it adds where outreach aims: in hours with no recent Hub attention, it adds almost nothing.** Those hours have a 9% message rate (7% in cold hours), and the forecast cannot yet tell which of them she will break. What it can say there is "low" and "lower at night, weekend mornings and Mondays", Juniper's rules.
- **Orion's read access.** orion_readonly had no grant on hub_attention_minute or prediction_reachable_forecast, so Orion could not check any of these numbers. The grant file is scripts/sql/2026-11-25_grant_orion_readonly_reachable_tables.sql, applied by hand.
- **When family B item 1 counts as done.** It is done when the forecast is live and graded (true since 11-10), the Hub inputs are live (true since 11-25), and #3945's 28-day read is recorded, whatever it says. That read is recorded below, on 2027-01-01. A number is required only of a consumer: outreach timing must state its own bar on cold prob_better before it reads the forecast, and the number it reads is `p_no_outreach` (see the outreach feedback loop above), not p.

## Re-read at 22 live days (2026-12-01)

Live grade from `GET :8132/reachable`, read 2026-12-01 10:53Z: 482 settled hours over 22 local days,
82 hours with a message.

- **All hours.** Log loss 0.357 vs base rate 0.549. Gap -0.237 nats/day, SE 0.055, P(better) 0.9998.
  Against the state-only model: gap -0.057, SE 0.025, P 0.98. The rules add something beyond "how long
  since her last message".
- **Cold hours** (no message in the prior 3 h; 327 hours, 26 with a message). Log loss 0.260 vs 0.288.
  Gap -0.039, SE 0.027, P(better) 0.92. Against state: P 0.95. This is the first live cold-hour skill
  on stored message times, from `GET :8132/reachable` that morning. It is a forecast-against-base-rate
  read, labeled stored-time and descriptive. The line stays as that stored-time read of that date.
  It is small: about 0.04 nats per day.
- **Calibration.** The top bin is right (said 0.56, saw 0.55, n 56). The middle is timid: said 0.035,
  saw 0.114 (n 79); said 0.085, saw 0.123 (n 155); said 0.31, saw 0.54 (n 39). The bottom bin said
  0.004 and saw 0.013 (2 of 153). The model under-states her chance of messaging in the bottom bin
  and in the middle of its range. Not refit on the replay; the decision waits for more live rows
  (see "Next").

## The live Hub arm (#3945, 2026-12-01)

- Every hourly row stores `p_no_hub`: the same model, refit at the same origin from the same rows,
  without the three Hub columns (`manual_migration_prediction_reachable_forecast_v2.sql`, nullable).
  When the served model falls back to the state model, `p_no_hub` falls back with it, so those hours
  grade as a true tie. When only the no-Hub fit fails, `p_no_hub` is NULL and the hour is left out.
- The arm drops only the two looking inputs. `hub_unknown` stays in both: it is an era flag (1 before
  the sensor, 0 at every live origin), and dropping it would credit any change in her message rate
  since the summer to the Hub. Review caught this; with it dropped, the replay gap below was about twice
  as large.
- `verdict()["hub_vs_no_hub"]`: all, cold and hub_on (hours with a looking input on), mean log loss,
  daily gap (hub - no hub, nats), SE, P(hub better), first_origin, hub-on hour count, tie count. Only
  rows that carry `p_no_hub` count, so the clock starts at deploy. Only full local days count (>= 20
  graded hours); stub days (deploy day, outages) are dropped and counted, so a 2-hour day cannot weigh
  as much as a full one.
- Gap and P are shown only when the subset has its own >= 14 full days and a message hour, and the
  graded days hold >= 20 hub-on hours. Below that, counts only. Reason: if the Hub sensor goes silent,
  both arms converge and P drifts to 0.5 for a reason that is not predictive value (#3926 tracks
  detecting that). The 20 is a sanity floor (the Hub ran at all), not a power estimate.
- Ties: `n_tied` counts hours where the arms are equal by construction; `gap_untied` is the same read
  without them, so their dilution shows.
- `no_outreach`: the same read without outreach-exposed hours. An hour is exposed when an unsolicited
  Orion message (`chat_message` role assistant, `metadata.client_meta.unsolicited = true`) landed in
  [h-65m, h+1h): far enough back that a notification could have opened the Hub
  inside the looking windows, and through the hour, where it could have drawn her reply. The predicate
  is exposure, not "her message was a reply", so dropping these hours does not select on the outcome.
  Until PR #4539 the SQL also required a session outside `orion_*`, which missed outreach sent with no
  browser open (stored under `orion_outreach`; issue #4582). Reads taken before that deploy undercount
  exposure: the live grade on 2026-12-22 showed 206 of 480 hours exposed under the old filter, and the
  41-day replay with the filter gone shows 449 of 960. The 14-day read below used that old filter.
  The 28-day read records both filters.
- Each row stores `fit` (jsonb): Hub window version (`v2`; rows before #3945 are v1 and never pooled,
  since they have no `p_no_hub`), arm (rules / state_fallback / prior; the last two are ties by
  construction), typing_log_covered, and both arms' fitted coefficients. The replay's
  `fit_last_hour` (`--until 2026-12-01T17:00:00+00:00`, origin 16Z) reads: bias -3.94 with Hub vs -3.18 without; hub_unknown -0.19 vs -0.98. Without the looking columns,
  the era flag and intercept absorb the Hub's average lift. That is where a gap outside hub-on hours
  comes from.
- Spill fix (a) is live in the same patch: both Hub windows end 5 min before the origin,
  [h-20m, h-5m) and [h-65m, h-20m).
- Replay with the spill fix, `evals/run_reachable_replay_eval.py --days 25 --until
  2026-12-01T17:00:00+00:00`. Its `hub_paired` is the live grade (`hub_vs_no_hub`) on the sensor's
  full days, 2026-11-11 07:00Z on (20 full days, 480 hours; the 12-01 stub dropped):
  all: gap -0.015, SE 0.008, P 0.96 (untied: -0.015, P 0.96);
  cold (327 h): gap -0.015, SE 0.009, P 0.95;
  hub-on (161 h): gap -0.031, SE 0.018, P 0.95;
  no outreach exposure (345 h): gap -0.012, SE 0.008, P 0.92.
  135 of 480 hours were outreach-exposed, and 72 of the 161 hub-on hours. These are in-sample for a
  rule Juniper chose after seeing Hub data, so they are not the test. The test is the live read.
- Earlier quotes of this replay (-0.024 / -0.019 all, "P 0.97") used a separate pairing in the eval
  that kept the partial current day. At a fixed clock the code at fe0ece419 and at e564f0555 gave
  identical numbers; the move came from 6 more hours on the 12-01 stub, which weighed as a full day.
  The eval now calls the grade itself, so this cannot happen again.
- Read schedule (unchanged, pre-registered 2026-11-25): 14 and 28 live days after deploy; the 28-day
  read is final. P(hub better) below 0.5 on all hours means the Hub inputs may not be cited as helping.
  They stay in either way. Only `all` carries this bar. cold, hub_on and no_outreach are descriptive:
  no verdict, positive or negative, is taken from them. hub_on is underpowered (replay SE 0.018 at 161
  hours, about the same order at 28 live days), so a P of 0.6-0.8 there does not mean "the Hub does
  not help".
- If a read shows counts and no P (fewer than 20 hub-on hours, or fewer than 14 full days), the spec
  records "no read: <counts>" with the date. That is a missing measurement, not P = 0.5 and not "no
  effect". At day 28 it means the test did not run; it is not a pass or a fail.
- Power, stated before the read: the replay's cold gap is about -0.02 nats/day. At 14 live days the
  SE is about 0.02, so a cold P anywhere from about 0.5 to 0.9 is expected even if that gain is real.
  A cold P near 0.5 at day 14 does not mean "the Hub does not help in cold hours".
- Outreach during the read: Orion's outreach is live (20 of 112 of her messages in the 14 days to
  12-01 were replies to outreach). A notification can make her open the Hub and then reply, so part of
  the Hub arm's edge can be Orion's own act causing her message. The clock does not restart. Each read
  records `all` (the bar) and `no_outreach` side by side. If `all` clears the bar and `no_outreach`
  does not, the Hub inputs may be cited only with that caveat (#3944).
- **14-day read, taken late, on 2026-12-22** (it was due about 12-16; nobody recorded it). The stored
  rows of the first 14 full Denver days, origins 2026-12-02 07:00Z to 2026-12-16 07:00Z, 336 hours,
  graded with `hub_vs_no_hub`. Later hours were not used. Gap is Hub minus no Hub per day; negative
  means the Hub inputs help.

  | Hours | n | with a message | gap/day | SE | P(Hub better) |
  |---|---|---|---|---|---|
  | all (the bar) | 336 | 67 | -0.018 | 0.019 | 0.82 |
  | no_outreach | 207 | 42 | -0.020 | 0.016 | 0.89 |
  | cold (descriptive) | 207 | 20 | -0.059 | 0.029 | 0.97 |
  | hub_on (descriptive) | 158 | 56 | -0.027 | 0.035 | 0.78 |

  P on all hours is above 0.5, so the bar is not failed. It is not the final read. `no_outreach` uses the
  session filter live at the time, which missed messages stored under `orion_outreach` (issue #4582): it
  counts 129 exposed hours. With those messages counted, 158 are exposed and `no_outreach` reads 178 h,
  gap -0.021, SE 0.018, P 0.87. PR #4539 removes that filter, so the exposure counts in the 28-day read
  (about 2026-12-30) will differ from this one. `all` does not use them.
- **28-day read, taken late, on 2027-01-01** (it was due about 2026-12-30). The stored rows of the
  first 28 full Denver days, origins 2026-12-02 07:00Z to 2026-12-30 07:00Z, 672 settled hours.
  `hub_vs_no_hub` also saw the 2026-12-02 06:00Z stub, dropped that partial day, and graded those
  672 hours over 28 days. Gap is Hub minus no Hub per day; negative means the Hub inputs help. This is the final
  read. PR #4539 deployed 2026-12-23.

  | Hours | n | with a message | gap/day | SE | P(Hub better) |
  |---|---|---|---|---|---|
  | all (the bar) | 672 | 142 | -0.005 | 0.012 | 0.67 |
  | no_outreach | 342 | 75 | -0.005 | 0.011 | 0.68 |
  | cold (descriptive) | 402 | 46 | -0.018 | 0.021 | 0.80 |
  | hub_on (descriptive) | 327 | 111 | -0.019 | 0.018 | 0.85 |

  P on all hours is above 0.5, so the bar is not failed. The Hub inputs stay in. The gap is smaller
  than its SE, so this read does not show that the Hub inputs help. The 14-day gap on all hours was
  -0.018; the 28-day gap is -0.005.

  Outreach filter, same stored hours. The new filter (after PR #4539) counts 330 exposed hours.
  `no_outreach` is the table above. The old filter (`AND coalesce(session_id, '') NOT LIKE 'orion\_%'`)
  counts 298 exposed hours. Under that old filter, `no_outreach` reads 374 h, 76 with a message,
  gap -0.005, SE 0.010, P 0.70. `all` does not use the filter: 672 h, gap -0.005, SE 0.012, P 0.67
  under both.

  Beside the gap, for the same window: `grade.outreach_vs_served.last_exposed_origin` 2026-12-30
  01:00Z. After PR #4539, over 168 rows with origin from 2026-12-23 07:00Z to 2026-12-30 06:00Z,
  `fit.n_outreach_read` ranged 979 to 1007, and the highest `fit.hours_since_outreach` was 11.33.
  `grade.missing_hours` still 3, last 2026-11-24 18:00Z.

  Send times (issue #5797), beside the stored grade. Before PR #5806 (live 2026-12-23 17:36Z) a message
  was stored when the reply ended, not when she sent it. The bar above is graded on those stored times,
  because that is what was pre-registered and what the service settled: about 21 of its 28 days. So the
  same stored forecasts are also graded here on the outcomes by send time. No forecast is changed.

  | Stored forecasts, graded on | Hours | message hours | gap/day | SE | P |
  |---|---|---|---|---|---|
  | Hub against no Hub, all (the bar): stored times | the 672 bar hours | 142 | -0.005 | 0.012 | 0.67 |
  | Hub against no Hub, all: send times | the same 672 | 144 | -0.002 | 0.010 | 0.57 |
  | Hub against no Hub, cold: stored times | 398 of the 672 | 38 | -0.005 | 0.018 | 0.60 |
  | Hub against no Hub, cold: send times | the same 398 | 44 | +0.004 | 0.015 | 0.40 |
  | Forecast against base rate, cold: stored times | the same 398 | 38 | -0.047 | 0.020 | 0.98 |
  | Forecast against base rate, cold: send times | the same 398 | 44 | +0.022 | 0.073 | 0.38 |

  "Cold" in this table means no message *sent* in the 3 h before, so it is 398 hours and not the 402 in the
  first table. Cold rows are descriptive: no verdict, positive or negative, is taken from them. On send
  times the Hub bar (`all`) is still above 0.5 and still does not show that the Hub inputs help.

  The longer window, origins 2026-11-11 05:00Z to 2026-12-30 06:00Z. This is every row the service had
  settled, 1,175 hours, not the 672-hour read and not the 2026-12-01 read. It comes from
  `run_reachable_replay_eval.py --days 60 --until 2026-12-30T07:00:00+00:00 --send-times`, forecast against
  base rate:

  | Graded on | all hours | cold hours |
  |---|---|---|
  | as the service grades them | n 1,175, 227 with a message, P >0.999 | n 745, 73 with a message, P 0.994 |
  | stored outcomes, cold by send time | the same | n 743, 62 with a message, P 0.986 |
  | outcomes by send time | n 1,175, 228 with a message, P >0.999 | n 743, 71 with a message, P 0.46 |

  Why 0.994 became 0.46: 39 outcomes flipped, 19 from message to silent and 20 from silent to message. In
  cold hours none went to silent and 9 went to message, and one of those 9 makes nearly the whole drop:
  origin 2026-12-14 14:00Z. The forecast gave it 0.002, against a base rate of 0.096. She sent a message at
  14:34Z, stored at 15:08Z. Without that hour, cold reads P 0.993 (n 742) here and 0.990 (n 397) in the
  28-day window, and the Hub bar reads 0.60 on all hours and 0.62 cold. Without any one of the other 8, P
  here stays between 0.45 and 0.47. The hour is real and the miss counts, so the grades stay 0.46 and 0.38;
  the figures without it only show what they rest on. In the 672 bar hours 26
  flipped (12 and 14; cold 0 and 6), all before the fix. Of the 531 messages the replay reads, 68 were
  stored in a later hour than they were sent, 76 were not saved yet at the next forecast, and none was saved
  after its hour settled. Message hours with no Hub attention fall from 5 of 20 to 1 of 20.

  Forecast against the base rate, all hours, still holds on send times (P >0.999). Cold hours are
  descriptive: no verdict, positive or negative, is taken from them. On send times the cold
  forecast-against-base-rate read has no power in either direction this window: P 0.38 in the 28-day
  hours (SE 0.073) and P 0.46 in the longer window. One hour, 2026-12-14 14:00Z, moves those numbers.
  The Hub cold rows above are the same kind of descriptive read (P 0.40 on send times).

  That hour is a miss at the bottom of the forecast's range. The stored row: p 0.00195, p_no_hub
  0.00321, p_baseline 0.09634, happened false (stored times; she sent at 14:34Z). The 2026-12-01
  calibration already showed the bottom bin under-stating her chance of messaging (said 0.004, saw
  0.013, 2 of 153). Live on 2027-01-01 `GET :8132/reachable` still under-states that bin (mean p
  0.0045, observed 0.021, n 327). Those bin counts are the endpoint's 60-day calibration window,
  not the 672 bar hours. This is under-statement of a near-zero forecast: the model said
  0.002, and she wrote. One hour does not prove that near-zero forecasts are the only weak point.

  `GET :8132/reachable` is a rolling grade on stored `happened` rows. Those rows stay on stored
  times. Read 2027-01-01: `hub_vs_no_hub` 29 full days, 696 hours, all gap -0.0068, SE 0.0115,
  P 0.722; cold (descriptive) P 0.815. The frozen 28-day read stays P 0.67 on stored times and
  0.57 on send times. This pull request leaves the endpoint as it is.

  The Hub bar with both arms *refitted* on send times was run on 2027-01-01 from this branch, with
  the prediction role: `run_reachable_replay_eval.py --days 60 --until 2026-12-30T07:00:00+00:00
  --send-times`. On the same 672 hours: all gap -0.006, SE 0.010, P 0.73. Cold (descriptive)
  P 0.48. The gap is still smaller than its SE, so this arm still does not show that the Hub
  inputs help. The pre-registered bar stays the stored-time service grade (P 0.67).
  orion_readonly cannot rerun the refit. `juniper_affective_state_log` is closed. `chat_message`
  is granted only timestamp and role
  (`scripts/sql/2026-12-06_grant_orion_readonly_causal_geometry.sql`: a full-table SELECT would
  expose Juniper's chat). Live check 2027-01-01: `session_id`, `correlation_id` and `metadata` are
  all false. The message filter needs `session_id` and `correlation_id`. Outreach times need
  `metadata`. This pull request leaves those columns closed.
  Opening them is Juniper's call. Issue #4124 closes when this spec on main holds the 28-day read.

## Files

- `services/orion-prediction/app/reachable.py` (models, verdict, `Reachable` loop)
- `services/orion-prediction/app/store.py`, `app/main.py` (`GET /reachable`, health), `app/settings.py`
- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v1.sql`
- `services/orion-prediction/.env_example`, `docker-compose.yml`: `PREDICTION_REACHABLE_ENABLED=true`
  (compose also gains the two turn-self-bet keys it was missing; review catch)
- `services/orion-prediction/tests/test_reachable.py`, `evals/run_reachable_replay_eval.py`
- Hub attention (#3578): `app/reachable.py` (`hub_*` inputs), `app/store.py` (`juniper_hub_minutes`,
  `juniper_hub_since`), replay `--no-hub`
- Live Hub arm (#3945): `p_no_hub` column (`manual_migration_prediction_reachable_forecast_v2.sql`),
  `reachable.hub_vs_no_hub`, `reachable.mark_outreach`, `store.orion_outreach_times`, `HUB_GAP` spill
  fix; the replay's `hub_paired` is the same grade (`--until` fixes the clock)
- Outreach arm (#3944): `p_no_outreach` column (`manual_migration_prediction_reachable_forecast_v3.sql`),
  `reachable._exposed`, `orion/prediction/outreach_timing.py`, `reachable.outreach_vs_served`,
  `tests/test_reachable_forecast_readers.py`; spec `2026-12-06-reachable-outreach-confound-design.md`

## Non-goals

No consumer, no bus event, no outreach change, no household-arrival or turn-lane targets (later B items).

## Acceptance checks

- Live: one row per hour in `prediction_reachable_forecast`, settled ~70 min after its origin.
- `GET :8132/reachable` returns the current p and the rolling grade on stored `happened` rows
  (gap, SE, prob_better; no pass/fail bar). The frozen 28-day read lives in this spec.
- Re-read the grade at 20 live days (~2026-12-01): cold `prob_better`, calibration. Done 12-01, above.
- After #3945 deploys: every new row has `p_no_hub`; `/reachable` grade shows `hub_vs_no_hub`.
  Read it at 14 and 28 live days; record the 28-day read here. Done 2027-01-01, above.
