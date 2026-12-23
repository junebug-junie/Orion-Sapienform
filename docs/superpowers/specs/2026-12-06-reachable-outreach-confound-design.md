# Reachable forecast: outreach replies must not train the model that times outreach

Issue: #3944.
Parent: `2026-11-10-juniper-reachable-forecast-design.md` (family B item 1 of
`2026-11-08-prediction-error-suite-rebuild-design.md`).
Grade observability already live: PR #4099 (`no_outreach` subset, `n_hours_outreach`).
Status: option (b) is built in PR #4539 (2026-12-22). Not deployed when this was written. Nothing
times outreach on this forecast yet.

## Arsonist summary

If Orion timed outreach on a high "will Juniper message soon?" probability, her reply to that
outreach would count as proof she was reachable. The model would learn its own poke. A second loop:
the poke makes her open the Hub, so "looking at the Hub" also starts measuring "Orion just reached
out."

PR #4099 graded Hub skill on hours with no open outreach, side by side with all hours. That was a
report. Training and serving still used every hour.

**Built: option (b).** Every hourly row now also stores `p_no_outreach`: the served model refit at
the same origin without the past hours Orion's own unsolicited messages touched. That is the only
number an outreach timer may read. It is NULL unless it came from a real fit
(`fit.outreach_arm = excluded_train`). The helper also refuses an hour that opens with outreach
already waiting. A timer gets it from `outreach_timing_p` in
`orion/prediction/outreach_timing.py`, or from `current.outreach_timing_p` on `GET /reachable`. The
served `p` is unchanged and stays for the grade and for every other reader.

**How the rule is kept.** No outreach code reads this forecast today. The live trigger is
`tension_outreach_trigger.current_run` (wired in `services/orion-hub/scripts/main.py`). A rule
written only in a spec gets buried, so `tests/test_reachable_forecast_readers.py` (a static CI gate)
fails whenever a new file names the forecast's table, column, helper or HTTP path (env templates
included), until someone adds the file to its list with a reason. The failure message states the rule and points here.

Options (a) and (c) are not built. See "Not built" below.

## Juniper's answers (2026-12-22)

1. **(b) first.** Build the second forecast, in the same pull request as the design, so nothing has
   to be remembered later.
2. **No cold-positive floor for now.** The arm falls back only when no message is left in the hours
   it may train on. How many cold examples it kept is stored on every row
   (`fit.n_train_cold_positives_kept` beside `fit.n_train_cold_positives`). Issue #4583.

Not asked, because they only matter when something times outreach on this number. The defaults below
stand until then. The first is in `outreach_timing_p`, and the static gate asks a timer for the
second:

- While an outreach is already open at the current hour, the timer refuses a second one. The row is
  still stored with both numbers.
- Hold-out rate for option (c): 20% of otherwise-eligible cold hours.
- A count of hours where her message carried `in_reply_to_source` is not built. The Hub read (issue
  #4124) keeps `all` and `no_outreach` side by side.

## What the forecast is

Every hour, `orion-prediction` answers: will Juniper send Orion a message in the next hour?
(`services/orion-prediction/app/reachable.py`). The outcome is a `chat_message` user turn outside
`orion_*` sessions (`store.JUNIPER_MESSAGE_SQL`). A reply to outreach counts as a positive. That is
right as a description of reachability, and wrong as training fuel for the timer that caused it.

Served model: logistic with Juniper's clock rules, Claude typing and Hub attention, always fit from
scratch before the origin. Cold hours (quiet for 3+ h) are the subset outreach timing cares about.

### Two loops

1. **Training / serving loop.** Act on high `p`, a reply gets more likely, the reply trains `p`.
   Raised on PR #3927. About 25 of 120 messages were replies to outreach
   (`client_meta.in_reply_to_source`); later window: 20 of 112.
2. **Hub input inflation.** A notification opens the Hub, an attended minute fires, she replies. The
   Hub inputs then partly measure Orion's own act. Orion's comment on issue #3944 (2026-12-01).

Option (b) answers loop 1 for the number a timer reads. It does not rename loop 2 on the served
model; that is option (a). One reading on loop 2 from the replay below: with outreach-touched hours
removed, the fitted `hub_lt15m` coefficient is +1.58, against +1.42 on the served model. On that
one fit the Hub coefficient is not smaller without the outreach hours.

## What counts as outreach

`store.ORION_OUTREACH_SQL`: every `chat_message` assistant row with
`metadata.client_meta.unsolicited = true`. No session filter (issue #4582). When no browser session is
known (no browser attached, or an open page that has not sent a message yet), outreach is stored under session `orion_outreach` (`HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID`),
and under `orion_journal` before November. The old filter dropped those. `JUNIPER_MESSAGE_SQL` still
excludes `orion_*`, because those rows are not Juniper's messages.

Read 2026-12-22 with the service's own login, last 161 days: 999 unsolicited rows. 760 in a browser
session, 147 under `orion_outreach` (last 12-12), 92 under `orion_journal` (last 10-28). By
`client_meta.source`: 427 carry none, 198 `reading_finding_outreach`, 194 `retro_commentary`, 119
`curiosity_outreach`, 25 `intention_carry`, 16 `consult_brief`, 13 `office_reach_out`, 5
`strain_report`, 2 `self_finding_outreach`.

Every one counts. There is no list of sources. `retro_commentary` is a game line said to whoever is
playing, so it marks hours when she was already there; counting it drops a few more hours than a
strict reading of "poke" would. That errs toward a thinner clean arm, never toward a contaminated
one.

## Exposure: one predicate

An hour `h` is **exposed** when an unsolicited Orion message landed in
`[h - HUB_REACH, h + 1 h)`, `HUB_REACH` = 65 min, half-open at the end. `reachable._exposed` is
that predicate. The training mask and the grade (`mark_outreach`) both call it, so they cannot
drift apart.

- The hour that contains the message is exposed.
- The next hour is always exposed too: the message is at most 60 min before it. The hour after that is
  exposed only when the message landed in the last 5 min of its hour. So one message exposes 2 hours,
  or 3.
- The hour before is not exposed when the message falls at or after that hour's end.
- Exposure is about Orion's send, not "her message was a reply", so dropping exposed hours does not
  select on the outcome.
- Only messages sent before the origin being forecast are read, and training hours end at the
  origin, so nothing from the forecast hour itself reaches the mask.

## Fit contract (`reachable.forecast`)

At each origin:

1. Build the usual design matrix over the past hours.
2. Fit the full model: `p` (unchanged).
3. Fit the no-Hub arm: `p_no_hub` (unchanged).
4. Fit the same columns, weights and priors on the past hours that are not exposed:
   `p_no_outreach`, with `fit.outreach_arm = excluded_train`.
5. The origin itself is never dropped from serving. Exposure at the origin is a policy input for a
   timer, not a missing forecast.

When the arm is not a real fit, `p_no_outreach` is NULL and the row says why. There is no stand-in
number, so "not NULL" means "a real fit" to a reader in SQL. It does not mean "send now":
`fit.outreach_open` is a second check, and `outreach_timing_p` makes both:

| `fit.outreach_arm` | When | `p_no_outreach` holds |
|---|---|---|
| `excluded_train` | the fit ran on unexposed hours | the fitted number |
| `state_fallback` | the origin's typing log is uncovered, or no message is left in the unexposed hours, or the fit failed | NULL |
| `prior` | no past messages at all | NULL |
| `no_outreach_read` | the read ran and found no outreach in 120 days: the fit would be a copy of `p`, and a Hub that stopped stamping looks exactly like this | NULL |
| `unavailable` | outreach times were not read | NULL |

Rows from before the column have NULL and no `outreach_arm`; they are refused too.

Each row's `fit` also carries `outreach_open` (an unsolicited message landed in
`[origin - 65 min, origin)`), `hours_since_outreach` (a stamp that stopped shows here within days),
`n_outreach_read` (outreach messages read in the last 120 days), `n_train_outreach_excluded` (past hours left out),
`n_train_cold_positives` and `n_train_cold_positives_kept` (cold message hours before and after the
mask), and `coef_no_outreach` when the fit ran.

## Schema

- `prediction_reachable_forecast.p_no_outreach real`, nullable
  (`services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql`, additive).
- `fit` jsonb gains the keys above. `fit.outreach_arm` is on the allow-list of
  `scripts/check_orion_readonly_blind_live.py`: that check flags any key ending in `_arm`, and this
  one names how a number was made, not an experiment assignment.
- No bus channel and no env key.

## Grade (`GET /reachable`, `grade.outreach_vs_served`)

Descriptive. No bar.

- `arms`: settled rows by `outreach_arm`.
- `fallback_rate`: the share that is not `excluded_train`: the hours with no clean number at all.
- `timing_refused_rate`: that, plus the hours that opened with outreach already waiting. This is how
  often a timer is told no.
- `all`, `cold`, `natural` (not exposed), `exposed`: on the `excluded_train` rows only, the log loss
  of `p_no_outreach`, of the served `p`, and of the base rate on the same hours, plus the daily gap,
  its standard error and `prob_better` (the chance the clean arm is the better forecast).
- `no_outreach_seen`: true when 20 or more graded days hold not one exposed hour. Read it as "the
  outreach stamp is missing". It looks back 60 days, so it is slow. It reads every row, refused ones
  too. `last_exposed_origin` is the one to
  watch: outreach touches nearly half the hours, so a value some days old means the stamp stopped.
- `hub_vs_no_hub.no_outreach` and `n_hours_outreach` from PR #4099 stay. Their counts change when
  this deploys, because the session filter is gone.

`grade.missing_hours` (beside this block) counts hours with no row at all, and names the last one. It tells
"no forecast was made" from "a forecast was made and refused". An outage still running shows
as an old `current.origin`, then as an empty `current` once the last row is two hours old. Its hours are counted
once the first row after it settles.

Nothing renders these on a page and nothing alerts on them. They are in the JSON of `GET /reachable`
only. The alarm for a stamp that stops is a ticket (see "Not built").

## Measured: replay, 2026-12-22

`evals/run_reachable_replay_eval.py --days 41 --until 2026-12-22T22:00:00+00:00`, read-only, run in
the service image with this branch mounted. 984 hours from 2026-11-11 22:00Z. Run three times, same
numbers, the last time after the review fixes.

- **Almost half the hours are outreach-touched.** 454 of the 977 hours where the clean arm was a real
  fit are exposed (46%). (The replay's `hub_paired` block says 449 of 960: full local days only.) Under
  the old filter and the earlier 20-day window it read 135 of 480 (28%).
- **Fallback rate 0.7%.** 977 `excluded_train`, 7 `state_fallback`. All 7 are the hours the typing
  log did not cover. The mask never emptied the fit.
- **Cold examples kept: 31 of 78** at the last hour's fit (origin 2026-12-22 21:00Z); 1,053 past
  hours were left out of it.
- **The clean arm is a slightly worse forecast than the served one, and clearly so in cold hours.**

| Hours | n | with a message | clean arm | served | base rate | gap/day (clean - served) | SE | P(clean better) |
|---|---|---|---|---|---|---|---|---|
| all | 977 | 180 | 0.386 | 0.381 | 0.547 | +0.0039 | 0.0033 | 0.12 |
| cold | 636 | 57 | 0.264 | 0.256 | 0.305 | +0.0115 | 0.0051 | 0.02 |
| natural | 523 | 93 | 0.341 | 0.338 | 0.534 | +0.0042 | 0.0045 | 0.18 |
| exposed | 454 | 87 | 0.436 | 0.431 | 0.562 | +0.0039 | 0.0057 | 0.25 |

Log loss, lower is better. What it says:

- The clean arm still beats the base rate everywhere, cold hours included (0.264 against 0.305). It
  is a usable number.
- It pays for being clean. It trains on about 63% of the hours and keeps 31 of 78 cold examples, and
  in cold hours it is worse than the served forecast by about 0.01 per day.
- It is not better on the natural hours either. So this replay does not show the served forecast
  being fooled by outreach replies today. That fits: nothing times outreach on `p` yet, so loop 1
  has not run. The arm is there so it never starts.

## Known limits

- **About a quarter of her known replies to outreach still train the clean arm.** Exposure is timed by
  Orion's send, but an in-app message waits until she opens the Hub. Read 2026-12-22, last 120 days:
  101 of her messages carry `in_reply_to` pointing at an unsolicited message. Half came within 0.8 h, a
  quarter after more than 2.1 h, a tenth after more than 5 h. 25 of the 101 landed in an hour the mask
  calls natural. So the clean arm weakens loop 1; it does not remove it. A longer reach catches more
  and costs more:

  | Reach before the hour | Replies still in natural hours | Exposed hours (41 days) | Cold examples kept |
  |---|---|---|---|
  | 65 min (built) | 25 of 101 | 47% | 31 of 78 |
  | 3 h | 11 of 101 | 69% | 19 of 78 |
  | 6 h | 2 of 101 | 88% | 4 of 78 |

  65 min stays, because 6 h leaves almost nothing to learn from. Dropping exactly the hours of her
  late replies is not an option: that selects on the outcome. Option (c), random no-outreach hours, is
  what measures what is left of the loop. Replies she did not mark as replies are not in these counts.
- **Inputs can still carry outreach.** The mask removes exposed hours as training examples. It does
  not clean the inputs. If she answers a poke at 14:15, the hours from 16:00 on are not exposed, and
  their "hours since her last message" comes from that reply. The same holds for the origin's own
  inputs. So `p_no_outreach` means "fit without the hours outreach touched", not "what she would
  have done had Orion never written".
- **The reader test finds names, not behavior.** It cannot see a reader that builds the table name
  at run time, or one that takes the number from a file already on its list.
- **A stamp that stops and comes back leaves a hole.** Outreach sent while the Hub was not stamping looks
  like natural hours, and trains the clean arm until it is 120 days old. The row shows a stamp that is
  still stopped, not one that has resumed. After any such outage, distrust the number until the gap ages out.
- **A thinner arm.** Nearly half the hours leave the fit. If outreach grows, the arm gets thinner.
  `fallback_rate` and `n_train_cold_positives_kept` are where that shows.

## Consumer contract

- A timer reads `orion.prediction.outreach_timing.outreach_timing_p(row)`, or
  `current.outreach_timing_p` on `GET /reachable`. None means: do not time outreach on this hour.
- `current.outreach_timing_p` is None until this hour's row exists. A Python reader takes the row whose
  `origin` is the current hour.
- The row is made at the start of the hour. A timer that acts later in the hour checks for its own and
  any other outreach sent since; the row cannot know.
- A stamp that stopped is refused only once nothing is left in 120 days. Before that, read
  `fit.hours_since_outreach`. It is a signal and not a refusal: Orion may simply have chosen to be
  quiet, and a refusal there would keep them quiet.
- `fit.n_train_cold_positives_kept` is not a refusal, zero included. Juniper chose no minimum (issue
  #4583). At zero, the cold-hour part of the number is her clock rules and nothing learned. A timer for
  cold hours that wants a minimum says so in its own pull request.
- It never reads `p`.
- It ships with option (c), the hold-out. The clean arm still learns from late replies, and only random
  no-outreach hours measure how much that matters. Its file goes in `TIMERS` in
  `tests/test_reachable_forecast_readers.py` with the test that proves its hold-out; the gate
  fails without it.

## Not built

- **An alarm for a stamp that stops.** The signs are on the rows and in the grade; nobody is told. Issue #5765,
  to be done before the first timer ships.
- **Option (a), an `outreach_open` input on the served model.** 1 if an unsolicited send landed in
  `[origin - HUB_REACH, origin)`. It would give the poke its own coefficient so the Hub
  coefficients on the served model stop absorbing it. It lives on the diagnostic model only; a timer
  must not read it. The one replay reading above does not show the Hub coefficient shrinking without
  outreach hours, so this has no evidence behind it yet.
- **Option (c), random no-outreach hours.** Needs a timer to hold out from. Eligible cold hours, a
  Bernoulli hold-out (default 20%), logged, the row still settled, and `p_no_outreach` graded on the
  held-out hours separately. That is the clean test that the timer is not fooling itself.

## Files

- `orion/prediction/outreach_timing.py`: `outreach_timing_p`, the reader any service can import
- `services/orion-prediction/app/reachable.py`: `_exposed`, the third fit in `forecast`,
  `outreach_vs_served`, `mark_outreach` on the shared predicate
- `services/orion-prediction/app/store.py`: the column; `ORION_OUTREACH_SQL` without the session
  filter
- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql`
- `services/orion-prediction/tests/test_reachable.py`, `tests/test_reachable_forecast_readers.py`
  (wired into `.github/workflows/orion-static-gates.yml`)
- `services/orion-prediction/evals/run_reachable_replay_eval.py`
- `scripts/check_orion_readonly_blind_live.py`: the allow-list entry

## Non-goals

- Shipping an outreach timer or a bus event.
- Changing the Hub citation bar from issue #3945 or restarting its clock.
- Masking by reply stamps. That would select on the outcome.
- Dropping Hub inputs or changing Hub windows.
- A list of outreach sources or words to match.

## Acceptance checks

1. Every new row after the migration carries `p_no_outreach`, or NULL with a `fit.outreach_arm`
   that says why. Test: `test_tick_stores_the_outreach_arm_from_the_live_read`. Live: UNVERIFIED
   until deploy.
2. Replies that only follow pokes move `p` and leave `p_no_outreach` where it was. Test:
   `test_replies_to_outreach_move_p_and_not_p_no_outreach`.
3. The train mask has the grade's edges. It sees nothing from the origin on, by construction: training
   hours end at the origin. A message stored under
   `orion_outreach` counts. Tests: `test_train_mask_has_the_grade_edges_and_sees_nothing_from_the_origin_on`,
   `test_outreach_sql_counts_messages_sent_with_no_browser_open`.
4. Live `GET /reachable` shows `grade.outreach_vs_served` with the arm counts and the fallback rate.
   UNVERIFIED until deploy.
5. The replay prints both arms' cold log loss. Done: the table above.
6. Every arm that is not a fit is refused for timing, a missing stamp included, and so is an hour that
   opens with outreach waiting. Tests:
   `test_every_way_the_outreach_arm_is_not_a_fit_is_refused_for_timing`,
   `test_timing_refuses_an_hour_that_opens_with_outreach_already_waiting`.
7. A new reader of the forecast fails CI until it is explained. Test:
   `tests/test_reachable_forecast_readers.py`. The hold-out's test must have `hold_out` in a
   test's name and must name the timer; the gate cannot tell whether that test is good. A file that names both
   the forecast and the outreach sender counts as a timer. So does a file that names the clean number and is
   not listed as a timer with its hold-out's test. A file that reads `p` and gives a false reason in `READERS`
   is not caught.

These tests were seen to fail on 2026-12-22 with their claims broken in the code: a stand-in number
stored in each no-fit case, the missing-stamp flag switched off, the number left out of
`GET /reachable`, the mask removed, the session filter put back, the arm check removed from `outreach_timing_p`, the 65 min
reach removed, a fallback labelled as a fit, the fallback rate pinned to zero, and a new unexplained
reader added.

## After merge

1. Apply migration v3 first, then restart `orion-prediction`. Both need Juniper's yes. The order
   matters: the service reads the column at boot (`_store.check_schema` in `app/main.py`), and without it
   the container exits and restarts in a loop, every forecast family down, not only this one. The deploy script refuses a restart while the migration is unapplied. The file is meant for
   the post-pull auto-apply; that it applies there is UNVERIFIED until `~/.orion/applied_migrations.log` shows it.
2. Read one new row: `p_no_outreach` set and `fit.outreach_arm = excluded_train`.
3. Read `grade.outreach_vs_served` on `GET /reachable`: the arm counts and `fallback_rate`.
4. Run `python3 scripts/check_orion_readonly_blind_live.py`.
5. Note on issue #4124 that the exposure counts changed on the deploy date.
