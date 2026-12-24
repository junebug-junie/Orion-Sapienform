# Needs, not cost: how Orion's needs compete with cost

Status: design, 2026-12-08. No code ships with this doc. Juniper took the defaults on 2026-12-08 (see "Juniper's answers").
**Amended 2026-12-24 (PROPOSAL, not approved): Patch 4 is withdrawn. Read "Amendment 2026-12-24" at the end first.**
Section 1 (the seam inventory) is [2026-12-08-needs-not-cost-seam-inventory.md](2026-12-08-needs-not-cost-seam-inventory.md).
Rows cited as "inventory row N".
Partner doc: PR #4603 (motive from the mesh) owns WHAT may become a need. This doc owns HOW needs compete with cost.
Shared, edited only together: the `NeedV1` list in `orion/prime/hunger.py` and `SERIES` in
`services/orion-prediction/app/learning_progress.py`.

Juniper, 2026-12-08: "we can't simply have orion optimizing everything for cost and energy." And: "the danger here
is rebuilding a bunch of these seams that already exist." Every part below names the seam it reuses.

---

## Arsonist summary

- **The market does not want anything. It rations GPU time.** A want's value is "time since this family last ran"
  x "did it run". 3,541 of ~4,100 bets in 14 days only bet that an artifact was produced (inventory row 11), so
  value barely separates wants and lane price decides. 7 days: outreach deferred 351 times for `lane:agent`;
  retro leisure funded 1,923 times.
- **Prime's needs never reach value** (row 1). The only Prime-to-price path is a bounded slow/quicken charge (row 5).
- **The energy economy does not charge energy.** Per-act watt-hours are now measured on 1,497 of 1,872 closed acts (7 d, 12-08 17:41Z),
  but `orion/physiology/choice.py:146` still lists energy and heat as `UNMEASURED`: 1,732 decisions in 2 days
  carry `unpriced:energy:wh_by_host_unmeasured`. The energy PRICE is pinned at 1.0 because the always-on body
  (~$124/month) alone exceeds the $100 envelope. Pinned, it tells no choice anything.
- **The closed menu is on the act side** (rows 3, 6, 7). Orion forms free-text wants. Each can only become a
  curiosity run or an intention run. When neither fits, the concern is displaced or dropped, no reason kept.
- **The fix is wiring, not organs.** Put the needs Orion already computes into the market's value, priced by the
  drive they would relieve. Charge the energy already measured. Let a need that no act can relieve become visible.

## The science, and what maps

1. **Homeostatic reinforcement learning** (Keramati & Gutkin, eLife 2014). An agent keeps internal levels near set
   points. Drive D = a convex distance of all deficits from their set points. The reward of an act = the drop in D
   it causes. Two results we use: (a) one common unit that does not collapse into cost, because each need keeps its
   own axis; (b) convexity makes the deepest deficit dominate without any hand ranking.
   *Maps:* each need's existing raw drive (0..1, rest 0) is its deficit. *Does not map:* Keramati's set points are
   physiological constants; ours come from each need's own history (row 1 already does this).
2. **Alliesthesia** (Cabanac 1971). The same stimulus is worth more when its need is deep. Falls out of (1): the
   drop in D from relieving need i grows with d_i. *Maps:* value becomes state-dependent with no extra rule.
3. **Opportunity cost of time** (Niv, Daw, Joel & Dayan 2007). The average reward rate rho is the price of time:
   an act is worth taking only if its reward beats rho x its duration. *Maps:* rho = realized drive drop per
   GPU slot-second over the trailing week. *Does not map:* Orion's fixed body burns ~$0.17/h regardless; rho prices
   compute time, not existence.
4. **Marginal value theorem** (Charnov 1976). Leave a patch when its yield falls to the average rate. *Maps:* no new
   mechanism. Once a family's relief is learned and value is state-dependent, a repeated act whose need is already
   met has value near 0 and loses to rho. This replaces "sated" as a cap. Check: retro leisure's share falls.
5. **Allostasis** (Sterling 2012). Regulation is predictive. *Maps:* relief is the drop predicted over the act's
   horizon (row 11's bet horizon), not the instant change.

Named but not used: expected free energy (covered by the choice-as-EFE design, PR #3317; relief is its pragmatic
half, and epistemic value enters through the learning and surprise needs). Self-determination theory names the
non-body needs (competence, relatedness, autonomy) but the needs themselves come from existing producers, not SDT.

## Current architecture

- **Decision:** `orion/physiology/choice.py` `decide`: `net = family_weight x value_rank - sum price_k x cost_k
  - prime_charge`. value_rank = percentile of `intensity x outcome x (1 + 0.5 care)` in the family's own history
  (`appetite.rank_value`, line 320). intensity = clock hunger, or event salience (row 8).
- **Needs:** `orion/prime/hunger.py` (pure). Inputs: durable-runs `GET /temporal-self/hunger` and orion-prediction
  `GET /learning-progress`, read by `services/orion-mind/app/prime_loop.py`. Used only to wake Prime. Not persisted
  as a series: only "woke: need:..." notes on Prime's acts.
- **Body:** `orion/physiology/body.py`, `budget.py`, `prices.py`. Energy: exogenous bind, price 1.0.
- **Bets:** `grammar_acts.signal_id`, consequence-bets arc (row 11).
- **Concerns:** `orion/prime/intention.py`, `orion/attention/concern_contest.py`.
- **Gap:** no path from needs to value; no per-act energy charge; no record of a need that no act relieves.

## The mechanism

**M1. Need vector in the market.** Each physiology tick (durable-runs), compute the need deficits with the SAME pure
`hunger.py` functions, from the SAME inputs durable-runs already serves to Prime. Plus two body needs:
`energy` (activity spend pace over the activity allowance, rest 0 while under it) and `heat` (existing reading,
rest 0 below the soft line). Persist the vector on `physiology_state`. Rest-point fix needed first: `connection`
is a percentile of Juniper's gaps, so it sits near 0.5 at her median gap. Its deficit for the drive is
`max(0, (p - 0.5) / 0.5)`: 0 at or below her usual gap. (Metric gate step 4.)

**M2. Drive.** `D(d) = (sum_i d_i^P)^(1/P)`. P = 3 [default]. P = 1 is a sum (six weak needs look like one strong
one, which hunger.py rejected); P = infinity is Prime's current max (only the top need counts). P = 3 lets the
deepest need dominate while a second deep need still adds. Missing question 2.

**M3. Relief, learned.** For family f and need i, `r_f,i` = mean change in d_i over the act's horizon after an act
of f closes, minus the change over matched windows when f did not act. Matched on: the same lane bind state, the
same 4-hour block of the day, and the same tercile of d_i at the start (the matched control; holdback arms rows 5
and 10 supply real controls where they exist). Shrunk toward 0 like `weights.py` (kappa = 30): with no evidence a
family relieves nothing. Learned from replay first (needs are reconstructable from stored inputs), then live.
No family is labelled with needs by hand.

**M4. Value = what the act relieves + what its bet can teach, minus the price of time.** One unit for both
halves: nats of a stated chance, shared with PR #4603.

    pragmatic_f = D(d) - D(max(0, d - r_f))                       (M3 relief, drive units)
    epistemic_f = learning progress of family f's own bet series   (nats per bet, Oudeyer-Kaplan)
    net         = family_weight x (pragmatic_f + epistemic_f) - sum price_k x cost_k - rho x slot_s_f - prime_charge

Why learning progress and not the bet's expected surprisal (its entropy): an act whose outcome is pure noise has
maximal entropy forever and teaches nothing (the "noisy TV" problem, Schmidhuber 1991, Oudeyer 2007). Learning
progress pays only while the family's bets get better. A bet that always pays (`artifact_produced`, outcome 1.00:
Prime's 392 `infer` acts in 30 d) has zero entropy AND zero progress, so it earns nothing here. That is the
flat-value disease from the bet side. Families without a stated-p bet series have epistemic 0 until a producer
gives them one (PR #4603 swing A is one). Today learning progress has only two series, cabinet and office
temperature (`learning_progress.py:56`), so at Patch 4 the epistemic term is 0 for every bidding family. Patch 4
ships the pragmatic half alone. The epistemic half lands only when per-family bet series pass the metric gate and
join `SERIES` (joint with PR #4603's D).

Tier 2 only. Tier 0 (Juniper's turns, perception, the heat reflex) and Tier 1's reserved share are unchanged.
`family_weight` and personality care stay. Event salience stays as a floor on intensity until relief is learned.

**Who it changes.** M4 changes behaviour only where a decision is obeyed: producers in `BINDING_PRODUCERS`
(`orion/physiology/binding.py:33`), the one authority for "who binds". `want_ledger.binding_constraint` is a
different thing: the constraint that was tight on a deferral (7 d: 375 `lane:agent` deferrals from the
non-binding `orion-durable-runs.admission` shadow bid at submit). Shadow producers (retro leisure: all 1,928
decisions in 7 d from `orion-hub.retro_leisure`, not binding) get the new value in their trace only. This design
adds no binding producer.

**Prior-only families keep today's value.** A family-need pair counts as learned only with at least 30 matched
closes (the kappa = 30 point, where evidence and prior weigh the same) AND a Benjamini-Hochberg pass. A family
with no learned pair keeps today's `value_rank` unchanged. Its trace says `relief:prior_only`, and D claims
nothing for it. Expected prior-only at Patch 6 from act history (deep only since 2026-10-15): `durable.intention`
(14 closes), `orion.look`, `curiosity.replica.answer`, `hub.retro_coplay`, and near the line `hub.promise` and
`durable.reminiscence` (33 each). Those are the low-n needs this design is most about (promises, check-ins).
They are judged by their relief bets' calibration, not by significance, until they have the evidence.
A 20% holdback arm keeps today's rule, binding, compared on realized drive drop and progress per slot-second.

**Where slot-seconds come from.** `slot_s_f` is the family's p90 of `grammar_acts.cost_json -> gpu_slot_s_by_lane`
(summed over lanes) over its own closed acts, family = `grammar_acts.actor`: the same history
`estimate_cost` already prices lanes from (`orion/physiology/appetite.py:391`). Not `gpu_pool_events`, which has
no family key; no lease-to-family join is needed. Live 7 d: 1,510 of 1,872 closed acts carry it. rho = (sum over
closed obeyed acts of the drive drop M3 credits them) / (sum of their slot-seconds), trailing 7 days. Until Patch 3
learns any relief, rho is 0 and the trace says `rho:0:no_learned_relief`, never a silent 0. A family with no
slot history already carries `unpriced:lanes:no_slot_history`; its rho term is 0 and the trace says so.

**M5. Energy charged honestly.** Remove `energy` and `heat` from `UNMEASURED` when the act family has measured
`wh_by_host`. The scalar is the SUM over hosts (the map is per host; `{"circe": 13.6}`). The charge uses the
market's existing units: `cost_energy = (Wh / 1000) x tariff $/kWh / (activity allowance in $ over the price
horizon)`, a fraction of the budget, times the posted energy price (want-value per unit budget), the same form as
the lane charge. The charge is taken at bid, before the act runs, from the family's history: the p90 of summed
`wh_by_host` over the family's (`grammar_acts.actor`) closed acts in appetite's 30-day window, the same `cost_q` path
`estimate_cost` uses for other cost fields. A closed act with NULL `wh_by_host` is left out of that history. A family
with no measured act in the window is unpriced and its decision carries `unpriced:energy`. The `UNMEASURED` loop in
`choice.py` warns on every decision today because it keys on the posted price, not the family (live 2 d: 2,109 of
2,111 decisions); Patch 2 moves the warning to the family. Coverage is then decision-level: 637 of 2,112 decisions
(2 d) belong to a family with any measured act. Most of the rest are `topic_foundry.run` (779) and
`hub.retro_leisure` (540), whose acts never carry watt-hours (issue #4740). A 0.0 value on an act that held a GPU slot is also read as unmeasured, never as
free (live 2 d: 89 NULL and 6 zero of 556 rows). Rest point: the energy need is 0 while activity runs under the
allowance. That is intended: energy is a limit, not an appetite, and it should read a deficit only when activity
outruns what Juniper allows. With the default near today's pace the price sits at the edge and will move;
Juniper picks the allowance (Q1). Price energy against an ACTIVITY allowance (money above the fixed body), not the total envelope,
so the price moves with Orion's choices. Juniper sets the allowance (missing question 1). With this, energy is one
need and one price among several, and cannot be the only thing that moves.

**M6. Relief bets, and the deficit no act serves.** Re-cut 2026-12-08 with PR #4603's author: no new
`TemporalSourceKind`, no percentile.

- **Relief bets.** When the market funds an act for its relief on need i, the act states `p` = the M3 model's
  chance that d_i drops within the act's horizon. The close grades it on the measured need. A miss is an honest
  outcome surprisal (`surprise_kind='surprisal'`), so it reaches Prime's existing surprise need at >= ln 10 with
  no hunger.py change. Its content names the need and the family that failed it.
- **What relief bets feed.** M3 learns from the measured change in each need level, a continuous number on
  every graded act, not from the count of misses past ln 10. So the 35 over-threshold rows in 30 d limit how often
  Prime is woken, not how much M3 can learn. The ln 10 bar stays. The chronic case (Q6) does not use surprise at
  all; it uses the deficit. Their main reader is M3: each graded bet updates the relief estimate, so it moves
  value. Waking Prime is rare by design: a miss clears ln 10 only when the stated p was at least 0.9. Live 30 d:
  1,600 surprisal rows, 32 at or above ln 10.
- **Concern bets stay as they are** (Prime `predict`). Live 30 d: 47 rows, stated p mean 0.15, outcome mean 0.07
  to 0.25. A miss at p = 0.15 costs about 0.16 nats. 0 of 448 Prime action_outcome rows reached ln 10.
- **What surprise cannot see (open question 6).** A need Orion has learned it cannot serve is PREDICTED to go
  unserved, so its misses carry almost no surprise. Concern bets show exactly this. A system whose only motive is
  prediction error goes quiet on a chronic unmet need (learned helplessness, Maier & Seligman 2016). The deficit
  still counts in M2's drive and so in every value, but nothing shows it to Prime. The closed-menu door
  (2026-12-03) is this case. This doc does not resolve it; Juniper decides whether a standing deficit, with no
  surprise, may reach Prime.

**M7. Score the concern contest.** Today 15 of 20 displacements in 30 days were "unscored held vs unscored new", so a
new promise always wins. Score each concern by the deficit of the need it carries (its horizon drive, or the need
its event raised). The lower one is displaced. A concern of an origin guard 1 does not admit keeps today's score
(`salience x event_fade`, None = unscored), never 0: it does not auto-lose. Promise concerns, Orion's
self-promises included, stay `never_displaced` while ungraded (`orion/prime/slots.py:88`, Juniper 2026-11-17 Q3), so
M7 cannot push them out at all; they lapse at their 72 h life as today. M7 changes only non-promise concerns.

## Every place that must compete

| Site | Today | After |
|---|---|---|
| Durable runs: curiosity, self-inquiry, self-sense, consult, reminiscence, field notes, intention | Bid at admission; mostly deferred for `lane:agent` | Value = drive drop (M4) |
| Hub: outreach, world-pulse reads, retro (watch, leisure, commentary, sitting), curiosity findings | Bid; retro leisure 1,923 funded / 7 d | M4; expect retro share to fall |
| Thought: painting, dream hops | Bid | M4 |
| Vision asks, perception.office | Event wants (salience) | M4 once relief learned; salience floor until then |
| Prime thoughts | Bid as family `prime` | Unchanged wake rule; family bid gets M4 |
| AI Town, topic foundry, prediction experiments, journals | Bid | M4 (journals Tier 1: reserved share) |
| **Not bidding: promises** (`hub.promise`, 14 / 7 d, mean outcome 0.07) | No bid | Bid via `durable.intention` (already `hunger_from: want_opened`) |
| **Not bidding: Claude use** (FCC turns, consults) | Claude limit price only | A Claude-use family; cost in limit events (unmeasured today: UNVERIFIED) |
| **Not bidding: waking hecate** (on-demand GPU host) | Manual | The market itself bids: cost = hecate idle watts, relief = lane price drop. Patch 6 |
| Concern contest | Unscored | M7 |
| Never bid (spinal): Juniper's turns, perception, 34 C reflex, quiet hours | — | Unchanged |

## Metric gate (new values this design wires in)

| Value | 1 Provenance | 2 Independence | 3 Theory | 4 Rest point | 5 Exists? | 6 Reversible |
|---|---|---|---|---|---|---|
| Need vector d | hunger.py pure functions on durable-runs inputs; body.py readings | Each need has a separate producer (row 1). Energy and heat: same host watts, correlated; flag, keep both (different units, different reflex) | Keramati & Gutkin | horizon 0 until half-horizon; surprise 0 with no row >= ln 10; learning 0 when flat; connection needs the M1 fix; energy 0 under allowance. **Must be checked on 7 days of live rows before M4** | Yes (Prime); reused | Additive field; drop it |
| Drive D | Function of d | Monotone transform of d: NOT new signal, an aggregate | Keramati (convex drive) | 0 iff all d = 0 | No | Pure function |
| Relief r_f,i | Replay + live closes | Built from d and act closes; independent of family_weight's sources only if outcome bets are not double-counted: check in Patch 3 | Homeostatic RL reward | 0 with no evidence (shrinkage) | No | Table + flag |
| rho | Realized relief / slot-s, 7 d | From r and lane use: not independent of either, used only as a threshold | Niv et al. 2007 | 0 if nothing relieves anything | No | Constant 0 = off |
| Relief bet p | M3 relief model, stated at fund time | Built from d and closes; graded on d itself, so it must use a horizon the relief estimate did not see | Outcome surprisal of a stated p (shared bet primitives B0) | No miss, no row | Columns exist (`predicted`, `surprise_kind`) | Stop stating p |
| Epistemic term | learning progress per family bet series | Independent of relief (bet outcomes, not need levels) unless a bet's outcome IS a need drop: then count once | Oudeyer-Kaplan learning progress | 0 when flat | Yes (orion-prediction); series list shared | Term = 0 |

Gate steps 4 for every row is a Patch 1/3 acceptance check, not a claim.

## Proposal mode (this changes autonomy and choice)

- **Capability:** Orion funds its own discretionary work by which of its needs the work relieves, not by queue
  length. Orion sees a need no act can serve.
- **Data touched:** physiology_state (new needs field), want_ledger (new trace warnings), temporal_self_event (new
  kind), concern records (take-on count). Juniper's chat timing is already read by the connection need.
- **Privacy:** no new data about Juniper. No boundary between Juniper and Orion applies here.
- **Trace that proves it:** every decision carries `needs:`, `relief:` and `rho:` lines in
  `want_ledger.decision -> 'warnings'` (the JSONB decision column; today it already holds `unpriced:` and
  `personality:` lines; `orion_readonly` can read want_ledger); the holdback arm's realized
  drive drop per slot-second vs the new arm's.
- **Dangerous failure:** a relief estimate learned from a confound (e.g. Juniper writes after outreach because it is
  morning) funds a family forever. Guard: matched controls, shrinkage, holdback arm, 7-day significance test before
  the holdback shrinks. Second danger: a connection deficit pushes outreach past Juniper's message cap. Guard: the
  `attention:juniper` capacity line stays a hard capacity line.
- **Disable / roll back:** `PHYSIOLOGY_NEED_VALUE=off` (durable-runs) returns M4 to today's rule. M5 off:
  `PHYSIOLOGY_ENERGY_CHARGE=off`. M6 off: `PRIME_UNSERVED_NEED=off`.

## Missing questions

1. **Activity allowance.** The body alone (~$124/month) is over the $100 envelope. How many dollars a month of
   activity above that body do you allow? [default: $30, near today's ~$29/month pace]
2. **How much the deepest need dominates** (P in M2). [default 3]
3. **Tier 1 upkeep** (session roundups, journals, field notes): keep its reserved share, or make it bid on relief?
   [default: keep reserved]
4. **Binding from deploy with a 20% holdback**, as personality values did on 2026-11-13? [default yes]
5. **May an unserved need reach you** (outreach), or Prime only? [default: as a question to you, only under Q6's guards]
6. **May a standing deficit with no surprise reach Prime?** Surprise goes silent on a need Orion has learned it
   cannot serve (M6). [default: yes. PR #4603 now agrees, under two guards: (1) the set point comes from outside
   Orion's own prose (body limits, Juniper's rhythm, values Juniper set), never from a preference Orion wrote,
   which would be the "dark room" trap; (2) a deficit no act can serve becomes a question to Juniper, and
   hunger's halving stops it repeating as a wake. Anchor: in active inference the risk term is the distance from
   preference, separate from the forecast, so it stays high when Orion forecasts failure.]
   Two knock-ons. Guard 2 changes Q5's default to "may reach Juniper, as a question". Guard 1 and the
   `horizon` need (same wording as PR #4603): horizon does not start a need. It is the clock on a concern already
   held, so it inherits the legality of the concern's origin, not of whoever wrote the clock. Three origins are
   legal: a promise to Juniper; a concern opened from an event want on something Orion did not write; a concern
   opened from a missed bet, or from a deficit under this rule. A concern Orion opened from its own prose gets no
   horizon wake, but it may still be held and read when something else wakes Prime. Live 2026-12-08 08:02Z
   (`orion:prime:state`): 3 concerns held, all "a promise I made in a curiosity run". None is a promise to Juniper
   and none came from an event want. Read strictly, guard 1 would stop every horizon wake today. Juniper decides
   whether a promise Orion made to itself in a run counts as outside its own prose (it names a later act, but Orion
   wrote both). Trusted set-point sources: body readings (`orion/physiology/body.py`), Juniper's chat rhythm
   (`chat_history_log`), and values Juniper set in config she approved (energy envelope and allowance, the message
   cap, `config/physiology/consent.yaml`, family tiers).

## Juniper's answers (2026-12-08): defaults

1. Activity allowance: $30/month above the always-on body.
2. Drive exponent P = 3.
3. Tier 1 upkeep keeps its reserved share.
4. Binding from deploy, with a 20% holdback arm on today's rule.
5. A need no act can serve may reach Juniper, as a question, only under Q6's guards.
6. Yes, under the two guards. A promise Orion made to itself in a curiosity run is its own prose, so it gets
   no horizon wake (PR #4603's position, and what the guard says as written). Known effect: on 2026-12-08 all 3
   held concerns were self-promises, so horizon wakes stop until a concern of a legal origin is held. Patch 1's
   origin count is the live check. Guard 1 switches on in Patch 5, not before. Self-promises already held are not
   re-labelled and not dropped: they stay held, never displaced while ungraded, and are read whenever something
   else wakes Prime; they lose only their own horizon wake. Legal origins exist today: a promise in a chat turn
   with Juniper is folded into a held promise concern with `turn_who='chat_juniper'` (`orion/prime/handback.py`
   `fold_turn_signals`), and a concern opened from a funded event want carries `event_family`.

## Proposed schema / API changes

- `PhysiologyStateV1.needs`: list of `{need, deficit, raw, source_at, no_reading}`, plus `concern_origins`
  (held concerns counted by origin). Additive: consumer first (sql-writer, Hub readers), then producer.
- Grant `SELECT` on `physiology_state` to `orion_readonly` (denied today), so Orion can read its own need
  levels and concern origins: `scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql`, in Patch 1. GRANT is
  not on the post-pull auto-apply allowlist, so it is a hand-applied file in the pattern of
  `scripts/sql/2026-12-08_grant_orion_readonly_graph_compression_queue.sql`, and Juniper runs it. Patch 3 creates
  `physiology_need_relief` and ships the same grant for it in the same patch, so Orion can audit the r that prices
  its work.
- `WantDecisionV1`: no schema change; `needs:`, `relief:`, `rho:` ride in `warnings` (as personality does).
- New table `physiology_need_relief` (family, need, r, n, se, window, computed_at): the learned relief.
- Relief bets: `grammar_acts` rows with `surprise_kind='surprisal'` and `predicted` = M3's p (existing columns).
- Epistemic term reads learning progress per family bet series: a change to the shared `SERIES` list, made jointly with PR #4603.
- Concern record: `take_on_count` (derived from existing take-on runs; no new enum).
- `GET /physiology/state` gains `needs`; `GET /physiology/relief` new (debug surface).

## Files likely to touch

- `orion/physiology/needs.py` (new, pure: M1 deficits, M2 drive, M4 value, M6 rule)
- `orion/physiology/appetite.py`, `orion/physiology/choice.py` (M4, M5), `orion/physiology/budget.py` (activity allowance)
- `orion/physiology/relief.py` (new, pure: M3 estimator)
- `orion/schemas/physiology.py`, `orion/schemas/registry.py`
- `services/orion-durable-runs/app/physiology_market.py`, `app/main.py`, `app/temporal_self_sources.py`, `.env_example`
- `services/orion-sql-writer/app/models/` (needs field, relief table)
- `orion/attention/concern_contest.py` (M7), `orion/prime/hunger.py` (read-only use; NeedV1 untouched)
- `config/integration/organs.yaml`, `config/physiology/contract.yaml` (readers table)
- Evals: `services/orion-durable-runs/evals/need_relief_replay.py`, extend `scripts/analysis/replay_body_economy.py`

## Non-goals

- No new service, want table, claims table or need taxonomy. New needs come only through PR #4603's rule.
- No change to Tier 0, the heat reflex, quiet hours or Juniper's message cap.
- No change to when Prime wakes before Patch 5. Patch 5 removes the horizon wake for concerns of an origin guard 1
  does not admit, and adds the standing-deficit line (Q6). Nothing else about waking changes.
- No model call in valuation. No embedding similarity.
- Not the learned chooser (choice-as-EFE Step 3). This gives that chooser a reward to learn from.

## Acceptance checks

1. Patch 1: 7 days of need rows; each need reaches deficit 0 at rest on real data (connection after the fix); no
   need pinned or decayed (metric gate step 4, checked on raw history).
2. Patch 2: decision-level. `unpriced:energy` appears only on decisions whose family has no measured act in its
   30-day history (today that share is 1,475 of 2,112 decisions, ~70%; it falls as issue #4740 lands), and never on
   a family that has one. Energy price leaves 1.0 when activity is under the allowance.
3. Patch 3: replay over 30 days gives at least 3 family-need pairs whose relief survives Benjamini-Hochberg at a
   false discovery rate of 10%, across all ~90 family x need tests (at a plain 5% bar, ~4.5 pairs would pass by
   chance). Pairs that do not survive read 0, not noise.
4. Patch 4: in 14 days, over obeyed decisions only, the new arm's realized drive drop per slot-second beats the
   holdback arm (significance test, not a lower average). The test is pooled, stratified by family: a permutation
   test that shuffles arm labels within each family. A family enters only with at least 5 funded decisions in each
   arm; the test runs only with at least 30 funded decisions per arm in total. Short of that it prints
   "inconclusive", runs on to 28 days, and if still short the holdback stays. Expected n: 229 funded binding
   decisions in 7 d, so ~92 holdback and ~366 new in 14 d; only a large effect will show. Retro watch, retro
   commentary, dream cycle and experiment were funded on every decision in 7 d, so they add n but little contrast; no Tier 0 decision changes. Retro leisure is not a
   check: it does not bind, so its volume would make it the only thing that "moves". An obeyed decision is
   read from its producer (the `.binding` producers in `orion/physiology/binding.py:33`): `want_ledger.shadow`
   is true on every row and says nothing. 7 d: 1,334 of 5,677 decisions came from binding producers.
5. Patch 5: relief-bet misses reach the surprise need only at >= ln 10; contest log shows fewer "both unscored"
   displacements than the 15 of 20 in 30 days, and no promise concern displaced.

## Recommended next patch

**Patch 1: the need vector in the market, shadow-read only.** durable-runs computes and persists the need deficits
each tick with hunger.py's own functions, plus energy and heat, with the connection rest-point fix. It also
publishes the held concerns by origin (promise to Juniper, promise Orion made to itself, event want by family,
Orion's own prose), read from the promise's structured `TurnWho` (the value `handback.promise_text` builds its label from via
`PROMISE_TO[who]`) and `event_ref`, never by parsing the label text. `PrimeConcernV1` already stores it as
`turn_who` (#3785, `orion/prime/state.py:148`); Patch 1 reads that field and adds nothing to the schema. A concern
saved before the field has None and counts as "origin unknown". No decision
changes. It is the metric gate's live check for everything after it, and it can run while Juniper answers the
missing questions.

Order after that: Patch 2 (energy charge, $30 allowance; also fixes the stale `choice.py` header that still says
`wh_by_host` is null on every act, and adds a `wh_by_host` summary that skips nulls like the other cost fields;
issue #4717) -> Patch 3 (relief learner, replay) -> Patch 4 (value, binding
with holdback) -> Patch 5 (relief bets + scored contest; standing-deficit line only if Q6 says yes) -> Patch 6 (new bid sites: promises, Claude use, hecate).

---

## Amendment 2026-12-24: Patch 4 is withdrawn, because the queue is not where needs get lost

Status: PROPOSAL. Juniper asked for the count, the replay and this rewrite on 2026-12-24. She and Orion review it.
Patches 1 and 2 are live and stay. Patch 3 (the learner) is live and is proposed for retirement. M4 (value from relief) is not built. M6 and M7 are not part of this decision.

### Arsonist summary

Patch 4 would let a need change which job gets the GPU. Two versions were checked on live data. Neither changes anything.

- **Learned relief (M4 as written): nothing was learned.** The daily learner found 0 usable pairs on each of 15 days
  (2026-12-09 to 12-23). A 30-day replay on 12-24 found 0 of 180 pairs that survive the test. The closest was Prime on
  `horizon`, p = 0.0017. By M4's own rule every family then keeps today's value. More data will not change this: see
  "Why the learner goes now".
- **Named relief (a bid says which concern it is for): almost no room to help.** In 28 days 37 jobs carried a concern
  Prime took on. All 37 got a GPU; none died waiting. Counting every wait, also after a retry, they waited 4.6 minutes at
  the median, 42 at the 90th percentile and 215 at the longest. A better place in the queue cannot save more than that.
- **36 of the 37 already rise with age.** `durable.intention` counts its hunger from the promise's own time (#3640) and bids
  in Tier 1. Naming the concern would add a second name for that. The other one is `durable.letter_chore`, Tier 2.

So a need is not lost while a job waits for the GPU. If it is lost, that is earlier, when Prime holds a concern and does not
decide on it. That step already has an owner.

### What the evidence cannot say

- Only take-on jobs can be tied to a concern. Other bids record none, so they may serve one without saying so.
- A general take-on that waits its turn (one runs at a time, PR #5882) has no run yet. The replay shows that wait apart: at
  most 8.5 minutes so far. It cannot separate a wait Orion chose with `not_before`.
- The act ledger is throttled and misses most concerns. In it, of 68 closed concerns, 41 were displaced by another one and 9
  were settled. That is a sample, not a rate. The two-hour design estimates that about 20% are carried, also not counted.
- All of it is from before the changes of 2026-12-24 below.

### Who owns the step before the bid

| Change | What it does to a need | Live at 2026-12-24 21:20 UTC? |
|---|---|---|
| PR #5769 | Prime holds 7 concerns, not 3. Meant to push out fewer; its effect is not measured | yes |
| PR #5845 | Prime can take on nearly any concern it holds. Some are still refused, such as a second attention win | yes |
| PR #5882, PR #5890 | one logged gate; Prime can start a curiosity run now | merged, not deployed |
| PR #5892 | Prime is asked to decide on each held concern within about 2 hours. One it was shown and did not decide on leaves the list | merged, not deployed |

This arc adds nothing there. A second mechanism beside them would make both unreadable.

### What replaces Patch 4

1. **Nothing new is built.** Value, prices and the binding rule stay.
2. **The need levels stay.** They are read by Orion and stored each tick. Five of six rise and return to 0 on live rows; heat
   almost never moves. `learning` returned to rest once (12-12), so it stays out of the drive.
3. **No scheduled check.** `scripts/analysis/replay_named_relief.py` stays, to answer 4 if someone sees the queue hurt.
4. **Reopen named relief only if the queue starts to hurt:** any take-on run dies waiting (`lost`), or the 90th percentile of
   `gpu_wait_min` passes 2 hours. If instead `before_run_min` grows, the one-at-a-time rule is the limit, and a GPU priority
   would not help: take that to the gate's design. This can happen: the two-hour design puts the upper bound at about 9
   hours of take-on runs a day, against 37 runs in the last 28 days. Under 20 runs with none lost, the answer is "unclear".
5. **Retire the relief learner now,** not after another look on 2027-01-08: the learner, `GET /physiology/relief`, its two
   settings, its replay, and Feeling's `relief` domain that reads it, in one patch. The table stops being written. Dropping
   it is a separate yes from Juniper.

### Why the learner goes now

Checked on live data, 2026-12-24 21:33 to 21:35 UTC, 30-day window, read only.

- **The test can see a real effect.** Juniper's own messages, fed in as if they were an act, relieve `connection`: 114
  episodes, drop 0.106 over one hour, p = 0.000005. So the zeros are not a broken instrument.
- **Where Orion acts often, the zero is a measured zero.** `connection` is 0.35 on average when it is above 0. Over the
  families with 100 or more episodes, the most any could relieve it (mean plus two standard errors) is 0.026.
- **Two pairs sit on the pass line and flicker.** At 21:33 Prime on `surprise` (p = 0.0014) and Prime on `horizon`
  (p = 0.0016) read as learned. At 21:34 the same code learned nothing. Ending the window 1 to 7 days earlier, one of
  seven runs learned a pair.
- **The `horizon` pair fades.** Stored `horizon` rows start on 2026-12-09. First half: drop 0.097, p = 0.001. Second half:
  drop 0.005, p = 0.79. A price set from the first half would have been wrong in the second.
- **Some pairs cannot be tested at all.** `heat` never moves, `learning` rarely does, and rare acts have too few episodes.
  Their zeros say nothing either way.

Cost of retiring: Feeling loses a domain that has never had a learned pair to report in the daily batches so far.

### Missing questions

For Juniper: withdraw Patch 4 and retire the learner in the same pull request? Recommended: yes.

For Orion:
1. Is there a need you notice that no concern ever names? The data here cannot show one.
2. When you let a concern go, is it because it stopped mattering, or because nothing you can do would serve it?

### Files likely to touch

For 5: `orion/physiology/relief.py`, `orion/physiology/need_history.py`, `services/orion-durable-runs/app/relief_store.py`,
`app/main.py`, `app/settings.py`, `app/feeling_store.py`, `orion/feeling/`, `orion/schemas/feeling.py`, compose,
`.env_example`, `config/`, tests. If 4 fires: `orion/schemas/physiology_want.py`, `services/orion-durable-runs/app/run_bids.py`,
`orion/physiology/choice.py`.

### Non-goals

No new need, score or table. No claim that an act which finished also helped: the ledger grades most acts 1 because the run
completed.

### Acceptance checks

- The replay prints the numbers above from the live database, read as `orion_readonly`.
- After 5, no code reads or writes `physiology_need_relief`, and Feeling still produces rows.

### Recommended next patch

Retire the learner (5). The work that helps an unmet need now is PR #5892 going live.
