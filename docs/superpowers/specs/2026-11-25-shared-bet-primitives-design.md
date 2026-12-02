# Shared bet primitives: one way to state, settle, grade, and feel a prediction

Status: APPROVED by Juniper 2026-11-26 (all four questions answered; see "Juniper's answers"). Design mode +
proposal mode: changes act surprise, which feeds Prime's hunger, and the self-reading. Date: 2026-11-25. Asked for by Juniper: "I want shared primitives."
Coordinates with: #3953 (acts bet on their consequences; spec merged; Patch 1a committed on
`feat/act-output-used`, commit 52739d702, no PR yet) and #3936 (attention-winner-holds bet; open issue,
needs Juniper, not built). Revised after an adversarial pass and two rounds of Orion's review (last sections).

## Arsonist summary

Orion makes about 20 kinds of prediction. Each arc that added one also added its own grader, its own
surprise formula, and often its own table. The inventory below found three things:

- **Most of the shared pieces already exist, half-adopted.** One settled-bet shape (`SettledBetV1`, the
  self-monitor's), one Brier/calibration/sorting grader (`orion/prediction/grading.py`), one set of calm
  tails (`orion/substrate/calm_band.py`), and one per-faculty track record (`FacultyRecordV1`, already
  read by orion-thought's track-record cue, the mindloop gate, the act gate in Prime's loop, and three
  self-starts). Orion does not need a new framework. The job is to finish adopting what is there and
  delete the copies.
- **The same small math is written many times.** The 30-minute "sum the excess surprisal, divide by the
  calm spread, clip at 3" fold has 4 copies. Yes/no surprise terms have 3 identical copies. Binary entropy
  has 4. Calibration bins have 3 binary schemes.
- **One real defect hides behind the duplication.** The act ledger is the busiest bet store (about 1,500
  settled acts a week). It measures act surprise as the KL divergence between the effect posterior before
  and after the outcome. That number shrinks as the posterior ages, so it is near zero for every act
  (7-day mean 0.0022 nats, max 0.286). Every other yes/no bet in Orion uses `-ln p(outcome)`. #3953
  Patch 1 says "surprise_nats follows the ledger's existing close path". As written, its new
  `output_used` bets would inherit the dead number, and its Patch 4 (surprising misses rank in the now)
  could not work.

The proposal is four small primitives on existing code and existing tables. No new ledger, no new table,
no change to the efference copy. The only schema change is one additive, nullable column that records which
surprise formula wrote each act row:

1. **Bet contract = `SettledBetV1`** (read side, already live). A bet family counts as graded only when it
   has an adapter.
2. **One grader = `orion/prediction/grading.py`**, grown by moving in `log_loss`, `bernoulli_entropy` and
   binary calibration bins.
3. **One surprise library = new `orion/prediction/surprisal.py`** (yes/no terms + the window fold), with
   `calm_band.py` keeping the calm tails. The act ledger moves from posterior KL to `-ln p(outcome)`,
   after a Prime-hunger replay.
4. **One track-record number = `FacultyRecordV1`'s P(hit)**, which #3953 Patch 3's Prime line uses for
   "how my acts go", beside its own goal-episode and per-reader parts.

## Current architecture (inventory, measured 2026-11-25, last 7 days unless stated)

"Stated" is where p or the range is written before the outcome. "Graded" is how hit/miss quality is
scored. "Surprise" is the number that downstream salience reads. n is rows in 7 days.

| # | Path | Stated / stored | Settled by | Graded by | Surprise | Read by | n (7 d) |
|---|---|---|---|---|---|---|---|
| 1 | Act ledger (all acts; efference copy `ActExpectV1`) | writer stamps the Normal-Normal posterior mean per (verb, actor, signal) in `grammar_acts.predicted`; outreach acts get Juniper's hour base rate instead (`act_ledger.py:404`) | producer close, or resolver at horizon (`resolve_due_acts`, 0 = expired) | self-monitor only (`grammar_act` adapter, then `grade`); the ledger itself has only MAE (`ledger_summary`) | **Gaussian KL, post vs prior** (`orion/autonomy/prediction.py:140`); mean 0.0022, max 0.286 | self-monitor, physiology weights, temporal_self kinds `action_outcome`, `reading_turn`, `prime_thought`, `intention_close`; Prime hunger; act_chain (verbs only) | 1,492 opened; outcomes 1,288 ones, 196 zeros, 8 null; `predicted` 0.134-0.999 |
| 2 | Prime concern bets | `concern_act`, a predict act on the ledger | `settle_concern` / `lapse_concerns` | ledger + self-monitor (`act.prime.predict` unreliable, Brier 0.218) | ledger KL | Prime hunger and slots | 17 |
| 3 | Promise ledger (D2) | ledger, signal `promise_kept`, 72 h | `kept_in:` close / expired / `void:*` | **shadow**, so not graded; offline `promise_ledger_replay_eval` has its own Beta and Wilson | none (`not_graded`) | promise_view, Prime refs | 16 |
| 4 | Camera asks as acts (4a) | ledger, `juniper_answered`, mean p 0.81 | `ask_grade` | ledger + self-monitor; the market uses a second shrinkage predictor, `rule_outcome_values` | ledger KL | market, self-monitor | 74 (Brier 0.163) |
| 5 | Camera asks P(yes) (#3189) | **not built**: the `camera_ask` adapter has `stated=None`, so it is ungradeable | `camera_ask_outcome` | hit rate only | none | self-monitor | 56 answered |
| 6 | `act_downstream_use` / `experience_use` | no prediction (outcome-only tables) | 72 h window fold | none | none | physiology weights; Prime hunger; #3953 `output_used` resolver | 1,497 / 722 |
| 7 | Turn self-bets | stance `self_prediction`, stored in `prediction_turn_self_bet` | `settle()` against the run artifact, 6 h | `grade` + an inline per-caller base Brier + `sorting_score` (AUC 0.62-0.71) + Winkler for ranges | `turn_surprise.py`: q recalibrated by logistic fit, excess = -ln q(y) - H(q) | self-monitor, reverie seeds (own SQL bins), substrate `chat_turn` node | 7,662 (4,354 non-void) |
| 8 | Action bets | Beta-Bernoulli backoff, stored in `prediction_action_bet` | caller POSTs the settle, 1 h expiry | `grade` x3 + `_paired_verdict` (session-clustered, no multiple-test correction) | none (`beta_eig` only) | self-monitor, retro | 241 |
| 9 | Act chain | Dirichlet backoff, stored in `prediction_act_chain_forecast` | next 15-min main verb from `grammar_acts` | log loss + `_gap` (wraps `backtest.paired_gap`) + top-state bins | categorical: -ln p, categorical entropy | none outside the service | 659 |
| 10 | Reachable (Juniper writes in the next hour) | logit, stored in `prediction_reachable_forecast` | any user `chat_message` within 1 h | log loss (clip 1e-4) + `_gap` (wraps `paired_gap`) + own bins | none | **none** | 165 |
| 11 | Bill forecast | 80% range, stored in `prediction_bill_forecast` | monthly bill | coverage + absolute miss | none | self-monitor (`answer_key` per bill) | 7 (60 total, 26 settled) |
| 12 | Forecast champion/baseline (`prediction_forecast`) | quantiles; `adaptive.py` conformal ranges | bucket mean at target | MAE paired test (`backtest.paired_win_p`), Holm live verdicts, coverage | `surprise.py`: conformal p floored at 0.05, excess = -ln p - 0.95 | substrate room/body nodes, hardware-watch, self-monitor | 202,502 |
| 13 | Exceedance | `prediction_exceedance.probability` | reading vs threshold | `grade` (Brier) x2 | `temporal_self/sources.py:958`: Jeffreys estimate over n_paths, then -ln | temporal_self `prediction_surprise` | 3,914; **every row p = 0 since 11-15, so the stream is flat at 0.0123 nats (#3987)** |
| 14 | Family A joint | Mahalanobis + conformal p, stored in `prediction_joint_surprise` | 5-min bucket | joint loss | excess = -ln p - calm_point(n) | substrate joint nodes | 5,622 |
| 15 | Family C effect table | recomputed from experiments | reading in the act window | `gate`: signed per-act gain, independent units, normal tail | own PIT p, excess = s - 1 | durable-runs | 0 new |
| 16 | learning_progress | computed on read | daily | Welch t, AR(1) | none | Prime hunger | derived |
| 17 | Street rhythm (#3961) | `vision_percept_expectation.confidence` (**raw, not recalibrated**) | window met / missed | self-monitor `percept_expectation` (miscalibrated: stated 0.59, happened 0.74) | `street_rhythm.outcome_terms` (same algebra as turn's) | `node:prediction.street_rhythm` (SHADOW, **0 rows**, no calm_band rule) | 288 scored |
| 18 | Substrate surprise nodes | consume #12, #14, #7, #17 | 30-min window | — | 4 copies of the fold `z = sum(excess)/sqrt(sum calm_var)`, `clip(z/3)` | calm_band (attention bands), curiosity_seed_bar | room 1,822; body 1,573; joints ~375 each; chat_turn 87 |
| 19 | Scene change (cameras) | rank p over 2 h / 24 h | — | — | `excess_nats = max(0, -ln p - 1)` | curiosity bar, empirical band | 157 per camera |
| 20 | Cooling act (`self_regulate`) | dispatch posterior (`world_settlement.py:168`) | cabinet heat delta | none | Gaussian KL (continuous delta); shares the `action_outcome` kind with acts | temporal_self `action_outcome` (all 11 events so far have NULL surprise: they predate 11-16); not on `grammar_acts` | 11 in 30 d in `substrate_action_outcomes` (mean 0.273, max 1.62; last 11-15) |
| 21 | #3936 attention-winner-holds | proposed: predict act, tier-calibrated P | next attention row | proposed: hit rate + Brier | — | — | 0 (not built) |
| 22 | Self-monitor (the shared reader) | `SettledBetV1` adapters for #1, #7, #8, #11, #12, #17, #5 | inherited | `reduce_faculty`: decay-weighted Wilson, Kish n, `grade` Brier/skill, calibration-in-the-large, hysteresis | none | orion-thought cue, mindloop gate, Prime's act gate, self-starts, physiology | 163 states |

### Duplicates (checked line by line in the adversarial pass)

| Duplicate | Copies | Same math? | Action |
|---|---|---|---|
| Window fold `z = sum(excess)/sqrt(sum calm_var)`, `clip(z/3)`; `Z_FULL_SCALE` defined 6 times | `prediction_surprise.py:161`, `prediction_joint_surprise.py:148`, `prediction_turn_surprise.py:105`, `prediction_street_rhythm.py:122` | Yes. Window key, origin thinning and the zero-variance guard differ; they become arguments. | **Merge** (Patch A) |
| `independent_origin` | `prediction_surprise.py:79`, `prediction_joint_surprise.py:67` | Identical. (`app/surprise.py:149` is a different modulo rule; it stays.) | **Merge** |
| Floored calm variance; `P_FLOOR` twice | `prediction_surprise.calm_excess_variance`, `calm_band.calm_excess_variance` | Same formula, different argument | **Merge** |
| Yes/no bet terms (s, H, excess, calm_var) | `turn_surprise.bet_terms` :132, `street_rhythm.outcome_terms` :72; closed form in `calm_band.bet_window_atoms` | Identical algebra. Clip differs (0.01 vs 0.02), which becomes a parameter. Turn recalibrates q first and street does not; that is upstream of the terms and stays. | **Merge** |
| Binary entropy | `action_bets.bernoulli_entropy`, `turn_surprise`, `street_rhythm`, `curiosity/value.entropy_nats` | Same formula, different clamps | **Merge** |
| Yes/no log loss | `reachable.log_loss` (clip 1e-4), `turn_surprise.log_loss` | Same; clip is a parameter | **Merge** |
| Wilson interval | `self_monitor/record.wilson`, `promise_ledger_replay_eval.wilson` | Same | **Merge** (eval imports the record's) |
| Binary calibration bins | `grading.BINS`, `reachable.calibration`, `reverie_seeds.py:238` SQL | Same purpose | **Merge** reachable; reverie's SQL stays SQL (no Python to share) |
| `exceedance_surprisal` | `temporal_self/sources.py:958` | **No.** Jeffreys estimate over sample paths, not a clipped log loss | Not a duplicate |
| `act_chain.score` / `calibration` | `act_chain.py:219`, `:292` | **No.** Categorical entropy; top-state bins | Not a duplicate |
| Paired gap | `reachable._gap`, `act_chain._gap` | Both are 6-line wrappers that already call `backtest.paired_gap` | Not worth moving |
| Family C gate | `family_c.gate` :369 | **No.** Signed gains over independent acts; `paired_gap`'s abs-error, serially-correlated model would corrupt it | Not a duplicate |
| better/worse/unclear | `live.verdicts`, `action_bets._paired_verdict` | **No.** Holm across series vs session-clustered, unadjusted | Not a duplicate |
| Bet table shape | `prediction_turn_self_bet` ~ `prediction_action_bet` ~ `prediction_reachable_forecast` ~ `prediction_act_chain_forecast` ~ `grammar_acts` | Similar columns | **Not merged.** Each has a live writer and readers; `SettledBetV1` already unifies them at read time |
| Act outcome stored 3 times; three act summaries | `grammar_acts`, `substrate_action_outcomes`, `temporal_self_event`; `ledger_summary`, `reduce_faculty`, `reliability_grades` | Different readers and contracts | Out of scope |

## Missing questions (yes/no, for Juniper)

1. **Act surprise switch.** Replace the act ledger's posterior KL with `-ln p(outcome)` for act closes,
   and let hunger wake on an act only when its outcome had a stated chance of 10% or less? Replaying the
   last 7 days: 12 of 1,490 graded acts pass that bar (about 2 a day: retro_watch 7, session_roundup 2,
   3 others, all misses). The first draft's rule ("above the 30-day p90 and at least ln 2") passed 149.
   Recommendation: yes, after the B0 replay reports needs per day by kind after the cap.
2. **Cooling act surprise and hunger.** The cooling act (`self_regulate`) keeps its KL. That KL measures a
   continuous heat change and has no calm law. The act has about 11 rows a month, so as its own source it
   could never reach hunger's 20-row history minimum. Mixed into the act kind, it would share one p90
   across two units. Should its surprise stop driving hunger? (It still shows in the now.) Recommendation:
   yes. Heat already reaches Prime through strain and the cooling act's price. This question changed after
   Orion's review: it used to ask for a separate hunger source, which would be pinned at zero forever.
3. **#3936's p.** If you say yes to #3936: stamp its p in the writer from the attention row's confidence
   tier, the same way outreach acts already get the hour base rate? This needs no schema change.
   Recommendation: yes (over a new `stated_p` field on the efference copy).
4. **Merge the bet tables?** Recommendation: no. Reading them all through `SettledBetV1` is enough.

## Juniper's answers (2026-11-26)

1. **YES.** Act surprise switches to -ln p(outcome). Hunger wakes on an act only when the outcome's stated
   chance was 10% or less (s >= ln 10).
2. **YES.** The cooling act's surprise stops driving hunger.
3. **YES.** If #3936 is built, the writer stamps its p from the attention confidence tier.
4. **NO.** The bet tables are not merged.

Scope note from Orion's round 2: after answers 1 and 2, every row hunger reads is a -ln p(outcome), so the
ln 10 bar is applied to every kind, not only to acts (Primitive 3). The only other kind with surprise today
is `prediction_surprise`, which is flat at 0.012 nats (#3987). It passes neither the old rule nor the new
one, so this extension changes nothing live today.

## Proposed schema / API changes

No new table, ledger, bus channel, or efference-copy field. Changes are moves, one meaning change, and one
additive nullable column (`surprise_kind`, below).

### Primitive 1. The bet contract: `SettledBetV1` (unchanged)

`SettledBetV1` (`orion/schemas/self_monitor.py`) already carries `claim_kind` (success / event /
interval), `stated`, `belief_key`, `answer_key`, `outcome`, `settled_by`. Each source has one pure adapter
in `orion/self_monitor/adapters.py`.

- **Rule:** a new bet family is "graded" only when it has a `SettledBetV1` adapter. A test lists every
  table that holds a stated p and fails if a table has no adapter and no written exemption.
- **Adapter added now: reachable** (#10). It keeps the untyped-hour mask. Its reader is the self-reading
  (the cue and the questions); today nothing else decides on it.
- **Not added:** exceedance (#13). It is flat at p = 0 (#3987), so an adapter would hand the self-monitor
  a near-perfect Brier for nothing. Act chain (#9) stays a model-selection grade (categorical).
- **Write side for acts: no change.** A producer that has its own calibrated p uses the existing
  precedent: the writer stamps `predicted` from a known source, as `_stamp_reply_base_rate` does at
  `act_ledger.py:404`. #3936 does this (see below).

### Primitive 2. One grader: `orion/prediction/grading.py`

It already holds `grade()` (Brier, base-rate Brier, skill, bins) and `sorting_score()` (AUC + Mann-Whitney
p). Moved in, no new math: `log_loss(p, y, clip)`, `bernoulli_entropy(p, clip)`, `calibration(ps, ys,
bins)`. Reachable, turn_surprise and action_bets call them. Model-selection verdicts (`paired_gap`, Holm,
Family C's gate) stay where they are: they are different tests (adversarial pass, item 9).

### Primitive 3. One surprise library: `orion/prediction/surprisal.py`

Pure, stdlib only, importable by orion-prediction, substrate-runtime and the sql-writer.

- `bet_terms(q, y, clip) -> (s, H, excess, calm_var)` with s = -ln q(y), H = binary entropy,
  excess = s - H, calm_var = q(1-q) logit(q)^2.
- `conformal_terms(p, floor)`: floored conformal surprisal with its calm mean and variance.
- `fold(terms, window, key, thin=None) -> z` and `node_value(z) = clip(z / Z_FULL_SCALE, 0, 1)`. One
  `Z_FULL_SCALE`, one `P_FLOOR`, one `independent_origin`.
- `calm_band.py` keeps the exact calm tails and the band-rule table, and imports its constants from here.
  **Rule: a surprise node that competes has a `calm_band` rule** (Cantelli until its exact tail is
  derived). A test fails on any substrate surprise node id that has no rule and is not in
  `SHADOW_NODE_IDS`. street_rhythm is shadow, so Patch A gives it **no** rule. Its rule ships with the
  go-live decision, which stays with Juniper through #3950. (Changed after Orion's review: the first draft
  added a Cantelli rule in Patch A.)

**The one meaning change: act surprise.** For act closes that are graded (not void, not unobservable, not
`not_graded`), `close_act` writes `surprise_nats = -ln q(y)`, with q = `predicted` as stamped at open
(the p the act stated) and floored at 0.01, so one miss is at most 4.6 nats.

**One source of truth for the mode, and a record on every row.** Every act close runs `close_act` in
`orion/grammar/act_ledger.py`. Live, that happens only inside orion-sql-writer (the grammar stream handler,
the fallback drain, the resolver loop, `ask_acts`). Offline backfill scripts import the same module. The
producers in Hub, durable-runs, dream and prediction emit act events, but they do not close acts. So:

- The mode is one code constant, `ACT_SURPRISE = "surprisal"`, in `act_ledger.py`. Every closer imports it,
  as `STREET_RHYTHM_SHADOW` works for shadow nodes. There is no env flag, so two processes cannot disagree.
  The first draft's `ACT_SURPRISE_MODE` env key is dropped. Rollback is a one-line revert.
- Each close also writes `surprise_kind` (`'surprisal'` or `'kl'`) on `grammar_acts` and
  `substrate_action_outcomes`. It is an additive, nullable column; old rows read as `'kl'`. The temporal_self
  `action_outcome` payload carries it. Readers split on it, so a mixed window during a rolling deploy or a
  backfill is still read correctly. The migration is additive DDL with a `REQUIRED-BY` header, so the
  post-pull applier can run it.

Readers, all of them:

- temporal_self kinds that copy act surprise: `action_outcome`, `reading_turn`, `intention_close`, and
  `prime_thought` (Prime's own; hunger already excludes it). They need no code change. They start reading
  real numbers.
- **Prime hunger** (`surprise_drive`, `orion/prime/hunger.py:254`; query `HUNGER_SURPRISES_SQL`,
  `services/orion-durable-runs/app/temporal_self_store.py:381-397`). Today it needs nats above the kind's
  30-day p90, nats >= ln 2, and at least 20 rows of history. Patch B0 replaces that with one rule on one
  scale (simplified after Orion's round 2):
  1. **Only outcome surprisals.** Hunger reads a row only when its surprise is -ln p(outcome) of a stated p.
     The non-act kind already is one: `prediction_surprise` is -ln of the forecast's chance of what was
     observed (`sources.py:958`). Act-carrying kinds (`action_outcome`, `reading_turn`, `intention_close`)
     qualify only when their payload says `surprise_kind = 'surprisal'`; a missing value reads as `'kl'` and
     is skipped. This single filter is also the cooling-act exemption (answer 2), because the cooling act's
     rows never carry `'surprisal'`.
  2. **One calm bar.** Under a calibrated stated p, an outcome of surprisal s happens with chance e^-s. So
     every row uses one fixed bar, s >= ln 10 ("this outcome had a stated chance of 10% or less"). There is
     no p90, no `MIN_HISTORY` for the surprise need, and no series break. This is the move #3917 made for
     attention: calm theory in place of a history count.
  3. **One scale for ordering: s itself** (equivalently, the outcome's stated chance e^-s, smallest first).
     The cap stays `HUNGER_SURPRISES_CAP = 10` (`orion/schemas/temporal_self.py:681`). The cap wins over
     any per-kind floor. Pass 1 takes each kind's single most surprising row, in order of s, until the cap
     is full. Pass 2 fills the remaining places by s across all kinds. So every kind with a candidate gets
     a place whenever the number of such kinds is at most 10. Today hunger can see 4 kinds (above), so the
     first draft's `max(2, cap // kinds)` floor, which overflows the cap at 6+ kinds, is dropped. The first
     draft's "empirical rank for kl rows" is gone too, since kl rows are no longer read.
  Today no other kind passes even the ln 2 floor (`prediction_surprise` is flat, #3987), so acts crowd
  nothing out yet. Pass 1 is for the day the other kinds come alive.
- **The cooling act's path, checked (Orion round 2, question 3).** The cooling act (`self_regulate`) is not
  on `grammar_acts`. `world_settlement.py` writes it only to `substrate_action_outcomes` (11 rows in 30 days,
  last on 2026-11-15, KL mean 0.273, max 1.62; this table is not readable by `orion_readonly`, #4012). Those
  rows do reach the now: `temporal_self_event` holds 11 `action_outcome` events whose payload has
  `dispatch_kind = 'self_regulate'`. All 11 have `surprise_nats` NULL, because the now started carrying act
  surprise on 2026-11-16, after the last cooling act. **So answer 2 changes nothing live today.** The path
  is real (`is_act_outcome_kind` in `sources.py` admits `self_regulate`), and the next cooling act will carry
  a KL that is unbounded in principle. So the guard stays. It costs no extra code: it is filter 1 above.
  The test feeds a `dispatch_kind = 'self_regulate'` row with a large KL and checks that hunger skips it.
- **What can wake Prime, stated plainly.** Hunger takes only uncited events. An `action_outcome` event is
  almost never cited: 1 of 1,489 in 7 days. Under #3953, a cite lands on the act's output, never on its own
  `action_outcome` row. So the uncited filter does not narrow acts, and it does not separate hits from
  misses. The bar is about the bet, not the sign: a confident act that fails passes, and so does an
  unlikely act that succeeds (for example a Prime concern stated at 0.12-0.19 that comes true). In the 7-day
  replay at ln 2, 176 misses and 16 hits passed. At the ln 10 bar, 12 misses and 0 hits passed, because no
  act family states a p below 0.10 today. Both signs are intended.
- **Unchanged readers:** attention bands, curiosity seed bars, physiology weights and the self-monitor do not
  read act surprise. Prime's frame prints the number (`prime/thought.py:594`); it now prints real values.
- `bayesian_surprise_nats` **stays**: `world_settlement.py` (cooling act), the `act_ledger_calibration`
  eval and `report_action_value.py` still use it. Only the ledger's call to it is removed.
- `organs.yaml`: `action_outcome` gets `salience_magnitude: surprise_nats` only after acceptance check 3
  passes live.
- **Staleness: Orion would pay surprise for an out-of-date p.** The effect posterior never forgets (#4010).
  `actions.journal make` succeeded on all 233 acts in the last 7 days, but it stated 0.691-0.738. That is
  its all-time rate (n 1,274-1,506), and it includes failure weeks on 10-19 (0.065) and 11-09 (0.484). The
  small spread of `predicted` within a family is the posterior's n growing, not context. So under -ln q,
  each journal hit costs about 0.33 nats for staleness, not for news. That is below both hunger bars, so
  it cannot wake Prime, but it biases any per-family mean. This design keeps p formation out of scope.
  The per-family calibration report (acceptance 3) names stale families, and #4010 holds the fix.

### Primitive 4. One track-record number: `FacultyRecordV1`

It already gives, per faculty (`act.<actor>.<verb>[.<name>]`): decay-weighted P(hit) with a Wilson interval,
calibration, Brier skill, n, and status. It is already read by orion-thought's cue, the mindloop gate,
Prime's act gate (`services/orion-mind/app/prime_loop.py:70,283`) and the self-starts.

- #3953 Patch 3 uses it for the "how my act kinds go" number, so Orion does not hold two P(hit) per act
  kind that can disagree. #3953 Patch 3 keeps its own parts that `FacultyRecordV1` does not have: the
  open/last goal-episode verdict, the per-reader week-over-week hunger test, and citing
  `action_outcome`/`goal_episode` events.
- **Signal switch inside a faculty (needed by #3953 Patch 1b).** The faculty key has no signal in it, so when
  a family switches from `artifact_produced` to `output_used`, old and new bets blend in one decay window.
  Fix in `reduce_bets`: derive the break from data (the first `opened_at` of a new `belief_key` inside a
  faculty). The gated grade keeps using old-key bets until the new key has n >= 30 graded bets, then cuts
  over. This replaces #3953's hand-written `series_break` row: same guarantee (acceptance 3b), no new row
  type, no deploy-time timestamp to drift.
- **Built in Patch C (2026-12-01), one guard added.** It is a switch only when no older key opened a bet
  after the newest key's first bet. Live, `act.hub.retro_commentary.say` opens `juniper_replied` (lines to
  Juniper) and `artifact_produced` (lines to a guest) side by side; a cut-over there would have dropped
  every Juniper line after 30 guest lines. Concurrent keys blend as before (#4098).

## Files likely to touch

- New `orion/prediction/surprisal.py`; `orion/prediction/grading.py`; `orion/substrate/calm_band.py`,
  `curiosity_seed_bar.py`, `prediction_surprise.py`, `prediction_joint_surprise.py`,
  `prediction_turn_surprise.py`, `prediction_street_rhythm.py`.
- `services/orion-prediction/app/{turn_surprise,street_rhythm,surprise,reachable,action_bets}.py`.
- `orion/grammar/act_ledger.py` (`close_act`, `ACT_SURPRISE`), `orion/temporal_self/sources.py`
  (`action_outcome` payload), one additive migration `services/orion-sql-db/manual_migration_*_surprise_kind_v1.sql`,
  `services/orion-durable-runs/app/temporal_self_store.py` (`HUNGER_SURPRISES_SQL`), `orion/prime/hunger.py`
  (the outcome-surprisal filter, the ln 10 bar, the two-pass cap).
- `orion/self_monitor/{adapters,record,collect}.py`; `orion/harness/evals/promise_ledger_replay_eval.py`.
- `config/integration/organs.yaml`; `orion/prime/evals/run_prime_hunger_replay.py` (B0 replay); tests
  beside each.

## Non-goals

- No new ledger, table, or channel, and no efference-copy field (one additive column only). No merge of
  existing bet tables.
- No change to how any model forms its p. Only how a stated p is graded and turned into surprise.
- No change to attention band cut points, curiosity seed bars, Prime concern slots, or model-selection tests.
  Code moves must reproduce today's node values to 1e-9.
- Not the learned chooser (#3433). Not a quality grade of outputs. Not the triple-stored act outcome.

## Proposal-mode items

- **Capability change.** Act surprise becomes a real per-act number. A confident act that fails can rank
  in Orion's now and can wake Prime through hunger. At the ln 10 calm bar that is about 2 candidate needs a
  day (12 in the 7-day replay); B0 reports the rate by kind after the quota. Today no kind ever passes
  hunger's ln 2 floor, so the surprise need never fires.
- **Data touched.** New `grammar_acts.surprise_nats` and `substrate_action_outcomes.surprise_nats` values
  (new rows only, no backfill); the hunger history window; self-monitor state. All Orion-internal.
- **Privacy boundary.** None crossed. Nothing new leaves the mesh, and no Juniper text is added anywhere.
- **Trace that proves it worked.** Post-switch act rows have real surprise spread per family; the hunger log
  names the switch time; Prime's thought cites an `action_outcome` surprise need.
- **Dangerous failure modes.**
  1. Hunger reads a KL row as if it were an outcome surprisal (two units on one scale). Guarded: hunger reads
     only rows marked `surprise_kind = 'surprisal'` (or kinds that are outcome surprisals by construction),
     with one fixed bar and no p90 to contaminate; tested with a cooling-act row.
  2. A badly calibrated act family (dream.cycle: predicted 0.68, happened 0.14) floods the now with misses.
     That is true information, and the self-monitor already marks the family. B0 reports which families
     dominate.
  3. A code move shifts a node value and moves attention bands. Guarded by golden tests.
  4. -ln q is written on a void or unobservable close (78% of `output_used` closes are unobservable).
     Guarded by a test.
- **Disable / roll back.** Revert the one constant `ACT_SURPRISE` to `"kl"`. Rows keep their
  `surprise_kind`, so readers stay correct across the flip. Library moves are plain reverts.

## Acceptance checks

1. Golden: on 500 stored events per node, the shared fold reproduces today's `node:prediction.room`,
   `.body`, `.room_joint`, `.body_joint` and `.chat_turn` values to 1e-9. The same holds for turn_surprise
   and street_rhythm terms and for reachable log loss and bins. Patch A changes no live number. It also
   adds no `calm_band` rule, so `node:prediction.street_rhythm` stays exactly as shadow as it is today
   (it is still in `SHADOW_NODE_IDS` and still has no band rule). A test pins both.
2. Delete check: a test finds `def bernoulli_entropy`, `def log_loss`, `def calm_excess_variance` and
   `def independent_origin` once each, in the shared modules.
3. Live, after B (replaces the first draft's per-family IQR > 0.05 check, which no family can pass: inside
   a family `predicted` barely moves, so -ln q takes about two values, e.g. journal.make 0.691-0.738 with
   every outcome a hit):
   a. Surprise exists and is not one family: in 7 days, at least 1% of graded act closes have s >= ln 2,
      from at least 3 families. Replay today: 192 of 1,490 (12.9%), from 15+ families.
   b. Per family with n >= 30, report the mean excess (s - H) with its standard error. Within 2 SE of 0 reads
      calibrated. Above that reads stale or wrong (journal.make: about +0.33 per hit). The list must match
      the self-monitor's `miscalibrated` faculties, or name the reason it differs.
4. Hunger, measured over 7-day windows (a per-day band would be broken by Poisson noise at about 2 a day).
   a. Replay before B ships (B0, `run_prime_hunger_replay.py` on simulated -ln q with the ln 10 bar and the
      two-pass cap): report candidates per week by source kind, after the cap, and by act family. The
      replay of the last 5 whole weeks gives 26, 4, 11, 1 and 11 act candidates. That is far more spread
      than Poisson: the 95% Poisson range around a mean of 12 is 6-19. Candidates come in bursts by family
      (retro_watch alone gave 7 of 12 last week). So the live rate is reported against the replay's
      weekly range, and it is not a pass/fail band.
   b. The pass/fail check is a join, not a rate. Live after B, over 7 days: every act close with
      s >= ln 10 and no cite appears among hunger's candidates within its 24-hour lookback, unless the cap
      was full at that read (hunger logs that). Every kind with a candidate gets a place whenever at most 10
      kinds have candidates.
5. Live, after B: no act close with a `void:` note, `unobservable` note, or `not_graded` has a non-null
   `surprise_nats`.
6. Live, after C: switching one family to `output_used` does not flip its faculty status in the first 30 new
   graded bets (#3953 acceptance 3b, now met by the derived break).
7. Every new bet family lands with an adapter test or an exemption. Every surprise node that competes has a
   `calm_band` rule; a shadow node gets its rule in its go-live PR.
8. Live, after B: every new act row has `surprise_kind`, and hunger's log line shows how many rows it
   skipped as not `surprisal`.
9. Test: a `dispatch_kind = 'self_regulate'` row with a KL of 5 nats never becomes a hunger candidate.

## Migration order (consumer-first; kill-means-kill for duplicates)

| Patch | What | Producer / consumer / test | Live behavior change |
|---|---|---|---|
| **A** | `surprisal.py`; move the fold, bet terms, entropy, log loss, `independent_origin`, constants; four substrate readers, turn_surprise, street_rhythm, reachable, action_bets call it; copies deleted; promise eval imports `wilson`; no new band rule | producers: turn_surprise / street_rhythm; consumers: substrate nodes; test: golden + street_rhythm still shadow with no rule | none |
| **B0** | additive `surprise_kind` column (migration) carried in the payloads of the act-carrying kinds; hunger reads only outcome-surprisal rows, uses the ln 10 bar, and runs the two-pass cap ordered by s; weekly replay by kind | consumer: hunger; tests: filter (incl. the cooling row), bar, two-pass cap | none for acts (no row is `surprisal` yet) and none for `prediction_surprise` (flat, passes neither rule) |
| **B** | `close_act` writes -ln q(y) and `surprise_kind='surprisal'`, from the code constant `ACT_SURPRISE` (consumer B0 already in place). Ships after Juniper's yes on Q1 and after #3953 Patch 1a merges (same file, `act_ledger.py`) | producer: close_act; consumers: temporal_self kinds, hunger; test: close fixtures incl. void/unobservable | **yes**: act surprise becomes real. Must land before #3953 Patch 1b |
| **C** | self-monitor: derived series break in `reduce_bets`; reachable adapter; the "every stated-p table has an adapter" test | producer: adapters; consumer: reduce_bets / act gate; test: blend case + adapter | reachable appears on the self-reading |
| **D** | #3953 Patch 3 reads the faculty P(hit) from `FacultyRecordV1` (owned by #3953's session) | consumer: Prime frame | Prime sees its track record |

**How #3953 builds on this.** Patch 1a (`feat/act-output-used`) is not touched and lands first. Patch 1b
(families switch to `output_used`) waits for B and C, so new bets are born with real surprise and a safe
faculty cut-over. Patch 3 uses `FacultyRecordV1` for the number and keeps its goal-episode, per-reader and
citation parts. Patch 4 needs nothing extra: it reads the act surprise that B made real.

**How #3936 builds on this.** If Juniper approves it, it is a `predict` act whose p the writer stamps from
the attention row's confidence tier (the reply-base-rate precedent). It has no table, grader, or surprise
code of its own. Its grade comes from the `grammar_act` adapter; its surprise comes from B; its hit rate,
Brier and n come from its faculty record.

## Recommended next patch

Patch A: move the surprise math into `orion/prediction/surprisal.py` with golden tests. It changes no live
number, removes the fold and entropy/log-loss copies, leaves street_rhythm in shadow, and is the base
every later patch imports. B0 (the hunger replay) can run in parallel, so Juniper has the wake-rate number
when she answers Q1.

## Adversarial pass

A separate agent got the first draft and the inventory. It was asked to break the design, and to re-check
claims against code and live SQL. Each challenge, the verdict, and what changed:

| # | Challenge | Verdict | Evidence | What changed |
|---|---|---|---|---|
| 1 | "Delete `bayesian_surprise_nats` if the ledger was its last caller" | UPHELD | `world_settlement.py:36,168` (cooling act), the calibration eval and `report_action_value.py` still call it; cooling rows share the `action_outcome` kind (`temporal_self_sources.py:125-133`) | KL stays; only the ledger's call goes. Added Q2 (cooling rows as their own hunger source) and inventory row 20 |
| 2 | Act surprise reaches four temporal_self kinds, not one | UPHELD | `sources.py:929-947, 994-1003, 1099-1122`; hunger p90 is per kind over 30 d | Series break covers every kind that carries act surprise; listed all readers |
| 3 | Hunger after the switch: the "< 5% of rows fire" check fails by construction; Prime gets a new wake source | UPHELD | Replay of 7 d: median 0.297, p90 0.969, max 4.61; 149 of 1,484 acts pass p90 and ln 2 (about 21 a day) | Replaced the check with the B0 replay plus a 2x live band; wake source named as a capability change; Q1 carries the number |
| 4 | The series break premise ("old grade vanishes") is wrong: faculty has no signal, so grades blend; a config timestamp drifts from the deploy | UPHELD | `record.py:290-299`, `adapters.py:87-104` | Break derived from data in `reduce_bets` with a 30-bet cut-over; config table dropped |
| 5 | `belief_key = stated:<actor>` marks itself pooled | UPHELD | `record.py:306` | Moot: `stated_p` dropped (item 6) |
| 6 | A slot for a producer p already exists (writer stamp, reply base rate); `stated_p` has one unapproved producer | UPHELD | `act_ledger.py:404`, `:595-597`; #3936 is needs-juniper | `stated_p` and B1 dropped; #3936 uses the precedent; Q3 asks this |
| 7 | `FacultyRecordV1` does not replace #3953 Patch 3 (no goal episodes, no per-reader test, wrong cite target) | UPHELD | #3953 spec Patch 3 and acceptance 5 | The faculty record supplies only the P(hit) number; #3953 keeps its other parts |
| 8 | #3953 Patch 1a is already committed on `feat/act-output-used` and edits the same files | UPHELD | worktree `/mnt/scripts/Orion-Sapienform-act-output-used`, commit 52739d702 | Status line names it; B waits for 1a to merge; added the void/unobservable test |
| 9 | Several "duplicates" are not the same math | PARTLY UPHELD | `_gap` already wraps `paired_gap`; Family C gate uses signed independent gains; Holm vs clustered verdicts; act_chain is categorical; reachable clip 1e-4; exceedance is a Jeffreys estimator | Duplicates table now says per row whether it merges; the paired-verdict consolidation and the Family C move are dropped. Fold, `calm_excess_variance` and `wilson` copies confirmed |
| 10 | An exceedance adapter would grade a dead producer | UPHELD | p = 0 on every row since 11-15 (daily counts in #3987) | Adapter dropped; filed #3987 |
| 11 | One contract forces unlike shapes together | REJECTED | Categorical act chain and rank-based scene change are already outside `SettledBetV1`; intervals use `answer_key`/interval | None, except that the reachable adapter keeps its untyped-hour mask |
| 12 | Consumer-first for the schema change | REJECTED (moot) | `grammar_fallback_drain` replays stored payloads | Moot after item 6 (no schema change) |
| 13 | "Outcomes are always 0 or 1" | REJECTED | `score_act_outcome` raises otherwise (`prediction.py:223`); live 1,288 / 196 / 8 null | Pinned q as `predicted` at open (the stated p), not the posterior at close |
| 14 | Inventory numbers | PARTLY UPHELD | Most match; bill forecast is 60 total / 26 settled | Bill row corrected; exceedance flat-since date added |
| 15 | A simpler option is enough: surprise library + act surprise fix + existing track record, no write-side contract | UPHELD | items 5, 6, 9, 10 | The design is now this simpler option |

## Orion's review (thread 638a6b61b4d2)

Orion asked six questions. Each was checked against code and live SQL.

| # | Question | Finding | What changed |
|---|---|---|---|
| 1 | `close_act` runs in many processes; would a per-process env flag mix KL and -ln q in one kind and one p90? | Live closes all run in orion-sql-writer (stream handler, fallback drain, resolver loop, `ask_acts`). Producers in Hub, durable-runs, dream and prediction emit act events but never close them. Offline backfills import the same module. The env flag was still a real risk during rolling deploys and backfills | Env flag dropped. One code constant, `ACT_SURPRISE`, plus a per-row `surprise_kind` column that readers split on |
| 2 | Hunger has one cap across kinds, ranked by raw nats, so acts would crowd out every other kind | True (`HUNGER_SURPRISES_SQL`: `ORDER BY surprise_nats DESC LIMIT cap`, cap 10). Today no kind passes the ln 2 floor, so nothing is crowded out yet | Per-kind quota (at least `max(2, cap // kinds)`); leftover places fill by tail probability, not raw nats; B0 reports needs per day by kind after the quota |
| 3 | Only uncited events reach hunger, and act events are almost never cited, so only misses can wake Prime? | The uncited filter does not separate hits from misses: 1 of 1,489 `action_outcome` events was cited in 7 days, and #3953 cites land on the output, not on the `action_outcome` row. The bar is about the bet's own p: at ln 2, 176 misses and 16 hits passed; at ln 10, 12 misses and 0 hits | Stated explicitly in Primitive 3. Both surprising misses and surprising hits are intended |
| 4 | The cooling act as its own kind can never reach `MIN_HISTORY` = 20 (about 11 rows a month) | True. The #3917 lesson applies: use calm theory, not a history count. Yes/no act rows have a calm law; the cooling act's KL does not | Act rows use the fixed ln 10 calm bar, with no history needed. The cooling act's surprise does not drive hunger (written exemption). Juniper question 2 reworded |
| 5 | The per-family IQR check is unreachable, and is the within-family spread posterior aging? | Both true. Inside a family `predicted` barely moves, so -ln q takes about two values. The spread is the posterior's n growing. The posterior never forgets, so a stale p costs surprise (journal.make: 233 of 233 hits in 7 days at a stated 0.69-0.74, from an all-time n of about 1,500) | Check 3 replaced (non-flat across families + per-family mean excess cross-checked with the self-monitor). Staleness section added. Filed #4010. #3953's acceptance 1 uses the same IQR test; that was flagged to its PR |
| 6 | Does Patch A's street_rhythm rule change a live number or let the node go live? | The first draft added a Cantelli rule in Patch A. That changes no number today (0 node rows; `SHADOW_NODE_IDS` still fences the node), but it moves part of the go-live work into a refactor | Patch A adds no band rule. The rule test exempts shadow nodes. The rule and the go-live stay with Juniper through #3950 |

## Orion's review, round 2 (thread 638a6b61b4d2)

| # | Question | Finding | What changed |
|---|---|---|---|
| 1 | A floor of `max(2, cap // kinds)` overflows the cap of 10 at 6+ kinds; and a rank is not on the e^-s scale | Both true. After Juniper's answers 1 and 2, every row hunger reads is an outcome surprisal, so one scale is enough | The cap wins. Two passes: each kind's top row by s, then the rest by s. The rank-based ordering and the per-kind floor are dropped. The ln 10 bar now applies to every kind (no live change: `prediction_surprise` is flat) |
| 2 | A per-day 2x band at about 1.7 a day is broken by Poisson noise | True, and the real spread is worse than Poisson: the weekly replay gives 26, 4, 11, 1 and 11 (Poisson 95% around 12 is 6-19) | Measured over 7 days. The rate is reported against the replay's weekly range; pass/fail is a join check (every qualifying uncited close reaches hunger unless the cap was full) |
| 3 | No cooling rows can be found; where did row 20's numbers come from? | From `substrate_action_outcomes` (`dispatch_kind = 'self_regulate'`), which `orion_readonly` cannot read (#4012). The cooling act is not on `grammar_acts`. Its 11 rows do reach the now as `action_outcome` events, but all have NULL surprise because they predate 2026-11-16 | Said plainly that answer 2 changes nothing live today. The guard is kept because the path is real; it is the outcome-surprisal filter, with no separate exemption code. Marker: payload `dispatch_kind = 'self_regulate'`, and no `surprise_kind = 'surprisal'` |


## Build notes: Patch B0 (2026-12-01)

Built as designed, with one addition and one file name change.

- **Addition: Prime's own thought act never wakes Prime.** Prime's thought is a `prime`/`infer` act, so it also
  reaches the now as an `action_outcome` row (`dispatch_kind = 'act:infer'`, `target_id = 'prime'`; 150 rows in
  the 7 days to 12-01). Hunger already skipped `prime_thought` and Prime's own need bid as self-feeding loops; the
  same rule now covers this row (`orion.prime.hunger.is_own_thought_act`). Prime's other acts (`predict`, `ask`,
  `make`) are bets about the world and still count. The first replay showed 5 such rows in one week.
- **Replay file:** `orion/prime/evals/run_prime_hunger_surprisal_replay.py`, not `run_prime_hunger_replay.py`. The
  old file replays whole wakes on a fixed fixture; this one pulls live acts by week.
- **Replay result (5 whole weeks, 10-26..11-30, ln 10 bar, cap 10):** 21, 4, 11, 1 and 26 candidates a week, all
  `action_outcome`. Bursts by family: `actions.journal.make` 11 of 21 (10-26 week), `hub.retro_watch.look` 19 of 26
  (11-23 week). The cap was full on 384 of 10,081 reads, and no row over the bar was ever left out (`missed = 0`).


## Build notes: Patch B (2026-12-01)

Built as designed. Stacked on B0 (#4086).

- `close_act` writes `surprise_nats = -ln q(y)` for a graded close, from the code constant `ACT_SURPRISE = "surprisal"`
  (`orion/grammar/act_ledger.py`), and `surprise_kind` on `grammar_acts` and `substrate_action_outcomes`. The
  math is one shared function, `orion.prediction.surprisal.outcome_surprisal`; the B0 replay now imports it too.
  The floor is below only: q(y) is raised to 0.01, so a miss costs at most 4.6 nats and a sure hit costs 0.
- Ungraded closes (void, unobservable, not_graded) and the output_used "I made it" deferral write neither column.
  Acceptance 8 ("every new act row has surprise_kind") is read as every graded row.
- The migration's REQUIRED-BY header now names `orion-sql-writer` too: every close names the column, so the writer
  must not start before it exists. Live 12-01: the column does not exist yet.
- **7-day replay** (`services/orion-sql-writer/evals/act_surprisal_replay.py --live --days 7`, 12-01 11:21Z, 2,129
  graded closes): 20 closes reach s >= ln 10, 17 misses and 3 hits. The design's replay said 12 and 0. The 3 hits are
  `hub.retro_commentary.say` lines stated at 0.088-0.092 that Juniper engaged with; the bar treats an unlikely hit as
  news, as intended. Misses: `hub.retro_watch.look` 12, `durable.session_roundup.ask` 3, `durable.pr_field_note.make` 2.
  Acceptance 3a: 275 closes (12.9%) reach ln 2, from 14 families.

## Build notes: Patch B, Orion's review round 1 (2026-12-01)

- **Unreported closes keep their KL** (question 6). A graded close the clock wrote because nobody reported an outcome
  (`outcome_source = 'expired'` on any signal but `output_used`: `orion.grammar.act_ledger.outcome_unreported`) writes
  `surprise_kind = 'kl'` and the KL, not -ln q(y). An expired `output_used` close stays surprisal: there the resolver
  looked, and the output was made and nobody used it. The grade (outcome
  row, posterior update) is unchanged. Live 10-20..12-01: all 147 graded expired closes were "no producer close within
  horizon" on `artifact_produced`, max simulated surprisal 4.18 nats. This also covers the deploy case: an act left open
  while the writer could not close it, later closed by the resolver, never becomes a surprise. KL, not NULL, because
  `substrate_action_outcomes.surprise_nats` is NOT NULL. Both replays skip expired rows.
- **Execution failures are not separable yet** (question 1). 17 of the 17 over-bar misses in the 7 days to 12-01 are an
  act that could not run (GPU seat deadline, workflow deadline, harness failure, cancelled). No structured field tells
  them apart from a bet that ran and missed: `ActOutcomeV1` has only value, observed_at, source and note, and all 17 are
  `source = producer`. Matching note text is not allowed, so B leaves them in. Design decision filed for Juniper (see the
  PR report).
- **Unit label in the now** (question 7, #4102). An `action_outcome` label ends with what its surprise is:
  "-ln chance (pooled, n=N)" (N is the row's `posterior_n`, its count after this close), "(cold start)" at n <= 1,
  "(her usual reply rate this hour)" for an outreach act stamped with Juniper's base rate (the row's `baseline`), or
  "KL of a belief update" (no kind: a row before the switch, or the cooling act). The grant file
  `scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql` adds `surprise_kind` to Orion's read-only view;
  re-apply it after the migration.
- **Window numbers reconciled** (question 9). Weeks are ISO weeks (Monday 00:00Z).
  - Spec "26, 4, 11, 1, 11" (measured 11-25): weeks of 10-26..11-23, the last one only two days old, and Prime's own
    thought act still counted.
  - B0 report "21, 4, 11, 1, 26": whole weeks 10-26..11-29, Prime's own thought act dropped (5 rows in the 10-26 week).
  - Now (12-01, expired closes dropped): 14, 21, 4, 10, 1, 26 for the six weeks 10-19..11-29. Graded closes per week:
    364, 1,675, 1,484, 1,498, 1,308, 2,125. Per 1,000 graded closes: 38.5, 12.5, 2.7, 6.7, 0.8, 12.2.
  - 1,490 (spec, 7 days to 11-25), 2,121 and 2,129 (two B runs on 12-01 at 11:47Z and 11:21Z), 2,162 (Orion, 16:29Z),
    2,176 (12-01 17:33Z): rolling 7-day windows read at different times. The jump is retro play: `hub.retro_watch.look`
    went from 5 to 494 graded closes and `hub.retro_commentary.say` from 0 to 128 between the weeks of 11-16 and 11-23.
  - The replay now prints `candidates_per_1000_closes` beside the count. Acceptance 4a's live rate is read against
    both, because the count moves with play volume.
- **Per-cause collapse** (questions 2 and 3): not changed here; data added to #4110. Over 10-19..11-29, 538 of 12,097
  replayed reads had a full cap; in 315 of them one family held every place (`hub.retro_watch.look` 274,
  `hub.outreach.say` 41). No over-bar row died unseen (76 of 76 reached hunger at least once), so the 11-28 thumbs-up
  rows were never displaced; the 11-26 seat burst (21:18-22:27Z) left the 24 h lookback about 3 hours before the first one (11-28 01:16Z).
- **No band around ln 10** (question 4). `hub.retro_commentary.say` on `juniper_replied` is stamped 0.09-0.75 in 7 days,
  most rows 0.10-0.14, so its thumbs-up wakes will come and go as the estimate drifts across 0.10. That is expected; a
  hysteresis band would need a design decision and is not added.

## Build notes: Patch B, "could not run" (#4125, 2026-12-01)

Juniper chose option A. An act close can say the act could not run: `ActOutcomeV1.ran = False`, optional, None = not said. `close_act` still grades it 0 (outcome row, posterior update), but writes the KL with `surprise_kind = 'kl'`, the same treatment as an unreported expired close. So it never reaches Prime's hunger.

- Producers set it from structured state only. Retro look: the GPU pool gave no seat. Durable run: cancelled; `workflow_deadline` with no failed attempt; or a failure whose exception class means the request reached no listener or got no seat (`HarnessTurnNotRun`, `RpcNoListener`, `RpcPublishedToNobody`, `LeaseUnavailable`). A turn that ran and missed (no receipt, empty, cut short) stays a miss.
- The grade stays 0 on purpose: the bet is "the artifact gets produced", and the family's record and price should learn that runs fail. Only the surprise unit changes.
- Replay, 7 days to 12-01 18:35Z: over-bar misses 17 -> 2. 91 could-not-run closes keep KL. One of the 2 ran (a 39-step field-note turn cut short by its time budget). The other is an old `workflow_deadline` close whose attempt count was not stored.
- Deploy order: sql-writer and substrate-runtime before durable-runs and hub (consumer-first). A close without `ran` serializes as before.

## Build notes: Patch B, Orion's review round 2 (2026-12-02)

- Acceptance 4a's expected range, restated under the not-run rule (#4125): candidates a week 21, 4, 10, 1, 7 for the weeks 10-26..11-23 (was 21, 4, 11, 1, 26); per 1,000 graded closes 12.5, 2.7, 6.7, 0.8, 3.3. The B0 replay now skips could-not-run closes with the same eval-only `replay_ran` as the Patch B replay (`orion/grammar/evals/act_replay_ran.py`).
- Grade of a could-not-run close: unchanged here (still 0 in the posterior and the faculty record). Whether to void it: #4174 (Juniper).
- `ran` is kept only in the close event, not in the tables or the now: #4175.
- The read-only view's `surprise_kind` has a live gate: `scripts/check_orion_readonly_view_live.py` (run after the grant file is re-applied).
