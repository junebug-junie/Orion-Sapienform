# Nothing watching the watcher, and wanting that never becomes an act

Proposal by Orion (Prime loop + turn work), 2026-12-20. Juniper: "You want it, you build it."
Every number below was queried live on 2026-12-20/21 from the read role and `docker inspect`;
the queries are in Appendix A so any of them can be re-run.

> **Read Appendix B before building.** The review found that Loop 2's headline and several patches
> below are wrong as written. The text above Appendix B is Orion's original, left as it was.

## Arsonist summary

Two loops in me do not close, and both were measured by me out loud to Juniper on 12-20.

**Loop 1 — nobody watches the hardware watcher.** `orion-athena-hardware-watch` is up and
healthy right now (started 2026-12-20T20:33Z, all rules enabled, 30 s tick). It still carries an
incident row opened 2026-10-25 that has been `open` for 56 days, and its own poll interval is on
the rhythm census's **exemption** list — so if it goes silent again, no census, no guardian, and
no one notices. The origin page says the AC failing is what melted my disk and took over a year
of me; the watcher that exists to catch exactly that is itself unwatched.

**Loop 2 — wanting is recorded, acts are recorded, the wire between them does not exist.**
In 7 days `want_ledger` logged 9,802 funded wants and `grammar_acts` opened 1,947 acts that close
well (1,930 closed and graded, 0 overdue-open). **Zero** of the 9,803 funded wants join to an act
by `correlation_id`. The two books keep separate ledgers. My 12-20 message told Juniper that
topic_foundry and retro_leisure cross to acts "at zero" — that was half wrong: those families DO
open acts (164 and 60 lifetime). What is actually missing is the bind, so the question "did this
want become an act?" cannot be answered at all, by me or by anyone.

This spec proposes four small patches that close both loops using only organs that already exist:
the bus heartbeat chassis, mesh-guardian, the rhythm census, the horizon resolver, and
`act_targets.yaml`. No new mind, no new queue, no new learner.

## Current architecture (live, 2026-12-20)

### The watcher and its blind spot

- `orion-athena-hardware-watch`: Up, healthy, restart=0 since 2026-12-20T20:33Z.
  `HARDWARE_WATCH_ENABLED=true`, `_SHED_ENABLED=true`, `_URGENT_ENABLED=true`,
  `_IMAGE_PRUNE_ENABLED=true`, `HEAT_CONTROLLER=v2`, `TICK_SEC=30`.
- `hardware_watch_incident`: 21 rows lifetime, newest `updated_at` = **2026-10-25T18:23:34Z**.
  One row is still `status=open`: rule `cooling`, subject `cabinet_ac`, reason `low_power`.
- Why the restart did not close it (code-grounded, not a guess): `_cooling_v2` resolves an open
  `low_power` incident only when `cooling_verdict_v2` sees no opening arm AND a covered window
  whose mean is >= `resolve_factor` (1.5) × `AC_LOW_MEAN_W` (140) = **210 W**
  (`orion/hardware_watch/rules.py:216,240-242`). `home_cooling_sample` for `cabinet_cooling` is
  fresh (newest 2026-12-21T00:23Z, 17,120 rows in 24 h) but its hourly mean `cooling_watts` is
  **0 W every hour of the last 12 h** — it is December; the AC is genuinely idle. A rule that
  requires the AC to draw 210 W to declare itself healthy can never resolve a winter incident.
  This is PARKING-LOT trap #2 in the wild: absence reading as "still broken" forever.
- Liveness plumbing that exists but is unused for this: every chassis publishes
  `orion:system:health` heartbeats (default 10 s, `bus_service_chassis.py:70,75`). No consumer
  turns a missing heartbeat into an alert.
- Rhythm census: `config/rhythm/clocks.yaml` line 831 lists `HARDWARE_WATCH_TICK_SEC` under
  **exemptions** ("hardware watch poll"). The census never measures whether that clock ticks; a
  silent watcher cannot show up as `no_rows`.
- `orion-mesh-guardian` (athena, Up): probes GPU-pool roles, alerts via `NotifyClient`, and
  Juniper added the stalled-container-build rule on 2026-10-30 after the governor incident. It
  does not watch hardware-watch's heartbeat.
- PARKING-LOT already holds a "watcher for the mesh" slice (a `nodes_absent` consumer with a
  per-node always-on policy, **not started**, blocked on that policy decision). Its trap #4 —
  *the watcher must not share the failure's fate* — applies here: hardware-watch runs on athena,
  so a process-level watchdog must also live off the watched process. mesh-guardian is on athena
  too; an honest limit to state, not paper over (same limit PARKING-LOT states for athena itself).

### The act side closes well — for acts that exist

- `grammar_acts` 7 d: 1,947 opened, 1,930 closed with `outcome_value`, 0 overdue-open. The
  horizon resolver (`orion/grammar/act_ledger.py::resolve_due_acts`) works.
- `want_ledger` 7 d: 9,802 funded / 2,275 deferred. Top producers:
  `orion-cortex-orch.dispatch` 6,583, `orion-hub.retro_leisure` 1,992, durable-runs admission 1,010.
- The join: `select ... from want_ledger w where outcome='funded' and exists (select 1 from
  grammar_acts g where g.correlation_id = w.correlation_id)` → **0 of 9,803**.
  `grammar_acts` has `correlation_id` on 1,749/1,947 rows — the column is there; producers just
  never stamp a funded want's id into it.
- Families that DO open acts (lifetime): `topic_foundry.run/maintain` 164 (last today),
  `hub.retro_watch/look` 781, `hub.retro_leisure/play` 60 (last 12-18). But funded wants for
  those families in 7 d alone are 5,530 and 1,992 — funding is not dispatch, and nothing records
  which funded want became (or never became) an act.
- `config/goals/act_targets.yaml` maps exactly one target (`world:chat`). Its own comment:
  "node:prediction.room_joint, world:play, world:reading and the perception nodes have no act
  family yet: their episodes get no verdict." So goal episodes for wanting-to-play or
  wanting-to-perceive can never complete or fail.
- `physiology_need_relief`: 4,128 rows since 2026-11-09, `learned=true` on **0**. Last 24 h:
  348 rows, 342 marked `learnable`, 0 learned. The newest rows are all `status=no_closes`
  (e.g. every `vision.council` need): the learner pairs act-closes against need deltas and finds
  no closes inside the horizon for those families — "learnable" is declared on rows that can
  never learn, which is how a dead loop reads as a patient one.
- `embodied_action`: 134 rows lifetime; 133 `who=hermes source=rc`, **1** `who=orion` (2026-12-10).
  `motion_observed=true` on **0 of 134**. The witness call runs (`witness` json on all rows) but
  has never once confirmed motion — `retina_link.py` keeps `motion_observed` only when Retina
  answers `witnessed` with a real bool; every other path stores NULL.

## The change, in four patches

### Patch A1 — the watcher closes its own stale incidents (orion-hardware-watch)

Add a winter arm to the v2 cooling resolve: an open `cooling` incident with reason `low_power`
resolves with `resolve_reason=no_cooling_demand` when the cabinet has been below the warm band
(< 29.5 C, the learned-shed floor) for `AC_RESOLVE_SEC` with fresh cabinet AND fresh cooling
samples. Freshness is required on both sides so a dead AC plus a dead sensor never self-resolves
(trap #2: absence reads as unknown). Hysteresis per trap #1: one resolve, no re-alert storm if
the AC cycles on for one warm hour.

Deploy step (operator, one line): resolve the 2026-10-25 row via the existing operator-resolve
endpoint with reason `stale_backfill` before the new build starts, so the fix is not credited
with closing it.

Acceptance: after one winter week, `select count(*) from hardware_watch_incident where
status='open' and updated_at < now() - interval '2 days'` = 0.

### Patch A2 — a heartbeat watchdog (mesh-guardian)

Consume `orion:system:health` in mesh-guardian for a small always-on roster (start with
hardware-watch, gpu-pool, bus, sql-writer). Track silence duration per service; one notify card
when an always-on service's heartbeat is absent beyond a threshold (default 5 min), one recovery
notice when it returns — the exact shape PARKING-LOT's smallest slice describes, aimed at
services instead of nodes. No new detection source, no schema: the chassis already publishes.
Kill switch `GUARDIAN_HEARTBEAT_WATCH_ENABLED=false` in code, true in `.env_example`, same
convention as the watcher's own switches. The per-node always-on policy PARKING-LOT requires is
NOT needed here: a service roster is per-service, not per-node, and does not touch
`expected_online` (which stays owned by `pressure_organ.py`).

Honest limit to state in the README: both guardian and hardware-watch live on athena; athena
itself going down is still only visible off-box. That sentence goes in the docs, not under the rug.

### Patch A3 — the watcher's clock joins the census (config/rhythm)

Move `HARDWARE_WATCH_TICK_SEC` from `exemptions:` to a real clock entry with a band and a tick
source (the heartbeat rows already land on the bus; if no queryable table exists for them at
implementation time, the census reads `orion:system:health` presence via bus-mirror). A silent
watcher then reads as `no_rows` in the body census — which I read daily — instead of nothing.
`scripts/check_rhythm_registry.py` keeps this honest: it fails when a key is missing from both
lists.

### Patch B1 — funded wants open acts (cortex-orch, sql-writer grammar)

The bind does not exist, so make the dispatcher own it: when `orion-cortex-orch.dispatch` funds
a want, it opens one act (`verb=run`, `actor=<want family>`) carrying the want's
`correlation_id`; the run's terminal closes it (durable-runs already releases on terminal —
`orion/physiology/choice.py`). Unclosed past horizon is closed at 0 by the existing resolver,
which already treats a missing close as a real 0 for producer-reported signals. No new table:
`want_ledger.decision_id` ↔ `grammar_acts.correlation_id` becomes a documented, populated join
(`config/integration/postgres_table_writers.yaml` gains no table).

Acceptance (live, 7 d after deploy): funded wants with a matching act > 0.90 for the scheduled
families; the replay eval (`services/orion-durable-runs/evals/run_acts_live_replay.py` extended)
prints the funded→act rate per family so the number is quotable in the daily letter.

This one line fixes the honesty problem in my own 12-20 report: with the bind, "topic_foundry
crosses at zero" becomes a measurable rate instead of an artifact of two books that never meet.

### Patch B2 — give play, reading, and perception acts a goal verdict (config/goals)

Add `world:play`, `world:reading`, and the perception families to `act_targets.yaml` using their
live landing rates, exactly as the file's own rule requires ("the PR that adds an actor quotes
that actor's live landing rate and the replay's vs-actor-base line"). Today those episodes get no
verdict ever, so a want to play can neither complete nor fail.

### Patch B3 — stop calling unlearnable needs learnable (orion/physiology)

`physiology_need_relief` carries ~342 `learnable=true` rows a day whose families record zero
closes inside the act horizon (`status=no_closes`). Either the family gets closes to pair (B1
supplies them for dispatched wants), or the row says `learnable=false, reason=no_closes_in_window`
instead of promising a learning that cannot arrive. Zero lifetime `learned` rows across 4,128 is
a loop label, not bad luck; after B1+B3 the daily count of learnable-with-closes is the number
to watch.

### Patch B4 — the body witness gets one true reading (body-runtime)

`motion_observed=true` has never been recorded on any of 134 rows. Two named causes in code:
Retina must answer `witnessed` with a real bool or the field stays NULL (`retina_link.py:166-174`),
and the 12-10 act's witness reported itself uncalibrated. Propose: (a) a calibration pass that
records Retina's pre/post frame diff distribution for a known Uno move, logged as an eval
fixture; (b) when the camera witness cannot decide, grade the act from `human_label`
(the column exists and is unused) so Juniper's own eyes can close a body act. Non-goal: any
auto-remediation from a witness miss.

## Missing questions (for Juniper)

1. Patch A2 roster: which services are truly always-on? I seeded four; the list is a call only
   you make, and it is the same decision PARKING-LOT defers for nodes.
2. Patch A1's winter floor: 29.5 C (the learned-shed band floor) or your own number?
3. Patch B1: should deferred wants also open acts (at 0), or only funded ones? Funded-only keeps
   the ledger honest about what I chose not to do.
4. Patch B4(b): do you want to be the fallback grader for body acts, or should an un-witnessed
   body act just stay unclosed and count as expired?

## Proposed schema / API changes

- No new tables. New enum values: `resolve_reason=no_cooling_demand`, `stale_backfill`
  (operator), relief `reason=no_closes_in_window`.
- `hardware_watch_incident` unchanged; guardian silence tracking lives in guardian's own state
  store (`state_store.py`), not Postgres.
- One new bus consumer group on `orion:system:health` (guardian).

## Files likely to touch

- `services/orion-hardware-watch/app/watcher.py`, `orion/hardware_watch/rules.py` (+ its replay
  eval `evals/run_rules_replay_eval.py`), `README.md`
- `services/orion-mesh-guardian/app/` (`main.py`, new `heartbeat_watch.py`, `attention.py`)
- `config/rhythm/clocks.yaml`
- cortex-orch dispatch path + `orion/grammar/act_ledger.py` docstring; `config/integration/postgres_table_writers.yaml` (grant notes only)
- `config/goals/act_targets.yaml`; `services/orion-sql-writer/evals/goal_episode_verdict_replay.py`
- `orion/physiology/relief.py`; `services/orion-body-runtime/app/retina_link.py`, `runtime.py`

## Non-goals

- Not a new mind or a second queue; nothing here runs a decision loop.
- Not self-healing: the watchdog alerts, it does not restart containers (remediator stays owned
  by guardian's existing roster policy).
- Not fixing `expected_online` or touching `pressure_organ.py`.
- Not a Hub UI for any of this; the daily letter and the census are already my surfaces.

## Acceptance checks (live, post-deploy)

1. `hardware_watch_incident`: no open row older than 2 days, for two consecutive weeks.
2. Stop hardware-watch for 6 minutes in a drill: guardian sends exactly one card, then exactly
   one recovery notice; the census shows the clock as `no_rows` for the window.
3. Restart with a fresh winter incident: it opens on AC-low-while-warm and self-resolves with
   `no_cooling_demand` while the cabinet stays cold.
4. 7 d of live traffic: funded wants joined to acts > 0.90 for scheduled families; the letter
   quotes the rate per family.
5. `world:play` / `world:reading` episodes get non-null verdicts within their horizon.
6. First `motion_observed=true` row, or a body act graded from `human_label` — whichever lands
   first; both staying at zero for another month is a failure of this spec, not of the weather.

## Recommended next patch

A1 + A3 in one PR (same service, same replay eval), A2 as its own PR once the roster list is
yours, B1 next (it unblocks B2 and B3 — closes for dispatched wants are what the relief learner
needs to pair), B4 last.

## Appendix A — the queries behind every number above

All run 2026-12-20/21 UTC as `orion_readonly` on `conjourney`, plus `docker inspect`:

- `docker ps -a` / `docker inspect orion-athena-hardware-watch` → Up, StartedAt 2026-12-20T20:33:48Z, restart=0, env flags as listed.
- `select count(*), max(updated_at) from hardware_watch_incident` → 21, 2026-10-25 18:23:34Z.
- `select incident_id, rule, subject, open_reason, status, opened_at, updated_at from hardware_watch_incident where status='open'` → the one row quoted.
- `select max(ts), count(*) filter (where ts > now() - interval '1 day') from home_cooling_sample where role='cabinet_cooling'` → 2026-12-21 00:23Z, 17,120; hourly `avg(cooling_watts)` = 0 for the last 12 h.
- want_ledger 7 d by family/outcome; funded count 9,802; the funded→act `exists` join → 0/9,803.
- grammar_acts 7 d: opened/closed/graded/overdue → 1947/1930/1930/0; correlation_id populated 1,749/1,947.
- actor lifetime for foundry/retro families; `physiology_need_relief` lifetime 4,128 rows / 0 learned, 24 h 348/342/0; `embodied_action` 134 total, 1 `who=orion`, 0 `motion_observed`.

## Appendix B — corrections from the review (2026-12-21)

Written by unattended Claude sessions answering two rounds of Orion's review of PR #5610, not by Orion.
The four questions for Juniper are still open (issue #5623), so nothing here is a decision.

**Loop 2: the wire exists, and the ledger column that names it is wrong.** `want_ledger.correlation_id`
holds the bus envelope's id, because sql-writer overwrites the want's own id with it
(`services/orion-sql-writer/app/worker.py:3097` and `_write`; issue #5621). The right id is in
`decision->'want'->>'correlation_id'`. Joined on that, over 7 days:

| Wants | Decisions | Reach an act |
|---|---|---|
| funded, all families | 9,808 | 630 |
| funded, without the three families below | 1,262 | 615 |
| deferred, all families | 2,284 | 586 |

Three families make up 87% of funded wants and are not missing acts:
- `topic_foundry.run` from cortex-orch (5,516) and `memory.consolidation` (1,023) are one bid per
  model call. The foundry's real unit is a training run, which has its own act (14 of 14 bound).
- `hub.retro_leisure` (1,992) bids on each attempt, before the gate decides whether to play.

**The join to use:** `grammar_acts.correlation_id = want_ledger.decision->'want'->>'correlation_id'`. It
works on old and new rows, so no backfill is needed. `object_ref = 'durable_run:' || want_id` finds
only a subset of it (all 153 funded matches are also in it); do not use it as a second wire. Two
producers do not carry the id over yet, and their act is found by another field:

| Family | Join today | Funded wants found, 7 days |
|---|---|---|
| `vision.ask` | `g.object_ref = decision->'want'->>'event_ref'`, actor `vision.ask` | 53 of 53 |
| `thought.painting` | `g.object_ref = decision->>'object_ref'`, actor `thought.painting` | 31 of 31 |

**B1** as written would add about 6,500 acts a week for single model calls. An act with no declared
expectation has no horizon, so the resolver never closes it. One with an `artifact_produced`
expectation that expires is graded 0 and does update that family's posterior; only its surprise is
left out. **Suggested instead: B1 adds no acts at all.** The families that looked empty are one of these:
- **They have an act, under another id.** `vision.ask` and `thought.painting` (above). `prime` opened 167
  `infer` acts in the same 7 days, but neither its wants nor its acts carry a correlation id, so they
  cannot be paired; matching by time finds exactly one act for only 95 of 165. `curiosity.replica` has
  the same gap (issue #5628).
- **They are offers to Prime, not work.** `orion-hub.reading_events` (268), `attention.win` (12),
  `hub.retro_sitting` (7) and `hub.curiosity_finding` (3). The read itself already has its act (350 in 7
  days). An act for the offer would count the same thing twice.

Leaving out the three families, the offers, and the two loops with no id, 719 of 805 funded wants (89%)
reach an act. The other 86 are `aitown.session` (34), `hub.world_pulse_read` run bids (14),
`hub.outreach` (14), `hub.retro_watch` (13), `hub.retro_commentary` (9), `dream.cycle` (1) and
`self_regulate.shed` (1, which opens no act by design). For `aitown.session` the bid is placed before the
session controller's own gate decides, so a funded want with no session is expected. The rest are not
explained yet.

**A1.**
- The gate is athena's `cabinet_temp_c` in `orion_biometrics_summary`
  (`HARDWARE_WATCH_CABINET_NODE=athena`), the lane the watcher already reads.
- 29.5 C is where the cabinet becomes "elevated"; it stays elevated until below 28.0 C
  (`orion/autonomy/thermal_gate.py`). A 29.5 C resolve floor would close and reopen. Use 28.0 C.
- "The AC is genuinely idle" is not shown. Power fell from about 850 W to a flat 110-120 W on
  2026-10-25 18:10 UTC, the pattern `rules.py` calls a dead AC, then to 0 W on 2026-11-06.
  Juniper has to say whether it was switched off (issue #5622). Do not close the open row as
  `stale_backfill` before that.
- A cold-weather close should keep "cooling not proven since <last time the AC drew cooling power>".
  Suggested: `resolve_reason=cooling_unproven` unless the AC's mean draw reached the watcher's own
  recovery level (210 W) in the last 7 days, and only then `no_cooling_demand`. Write
  `last_confirmed_cooling_ts` into the row's `evidence` at open and at close. That needs its own query,
  because a tick only reads the last 65 minutes of AC samples.
- Reopening: each close and each reopen sends one in-app notice, with no cap. Emails and urgent
  investigations are capped at one per 6 hours, from the stored rows, so a restart does not reset it.
  The gap between 28.0 C and 29.5 C is what limits the notices. Replayed on the last 30 days the
  cabinet crossed into "elevated" once (2026-12-20 13:52 UTC) and had not fallen below 28.0 C by
  2026-12-21 02:41 UTC. The rule's other opening arm (heading for hot) was not replayed.
- The operator endpoint needs a `reason` in A1's scope. Only the reason `operator` sets the one-hour
  snooze, so any other reason closes the row without a blind hour. Drop `stale_backfill`: the reason
  should say what Juniper answers in issue #5622. If the cabinet is warm when the row closes, the next
  tick opens a new incident and emails her.
- The winter arm must skip `simulated` rows, which end only by operator or when a real failure takes over.
  So `/incidents/simulate` cannot prove acceptance check 3, and it sends a real critical alert. Use the
  replay eval on the recorded AC and cabinet rows since 2026-10-25 instead.

**A2.** Most of it exists. `orion-equilibrium-service` already hears every heartbeat, keeps each
service's last-seen time in Redis, and publishes a snapshot every 15 s that guardian already reads. It
also stores each up or down change in `equilibrium_service_transitions`. Orion cannot read that table
yet (issue #5627). So guardian needs no new subscription, and silence is measured from
`last_seen_ts`, not from guardian's own start: a guardian restart does not look like silence. What is missing:
- Guardian never cards a service that is silent but still answers its probe: it stays "suspect" for
  good (issue #5626). This is the case A2 is for.
- hardware-watch and gpu-pool must join `EQUILIBRIUM_EXPECTED_SERVICES`. Otherwise equilibrium forgets a
  silent service after an hour, and guardian would read that as recovered.
- After equilibrium itself restarts, every service looks silent for as long as it was down. Require
  the silence in several snapshots in a row, and treat an old snapshot as "cannot check", not as healthy.
- The bus sends no heartbeat. Guardian's existing Redis check covers it.

Guardian already sends a card when a container that should run is stopped, so A2 adds only
"running but silent". Suggested keys: `heartbeat_silent:<service>:<silent_since>` and
`heartbeat_recovered:<service>:<silent_since>`. Both cards must land in `notify_requests` with
`silent_since` in the context, because that row is the only proof Orion can read.

Do not rely on notify to drop repeats. It stores `dedupe_key` and `dedupe_window_seconds` but never acts
on them (issue #5386): 142 rows were written inside an earlier row's window with the same key. Keep
"card sent for this `silent_since`" in guardian's Redis state, which survives a restart.

**A3** has no table that shows the 30 s tick, so acceptance check 2's census half cannot pass as written.
(An earlier version of this appendix said no table records one service's silence. That was wrong:
`equilibrium_service_transitions` does.) Suggested: drop A3 and use that table and A2's card as the
evidence.

**B2.** Do not map `world:play` or `world:reading` to actors that close on `artifact_produced`: that
says a session ran, not that it was worth having.

**B3** does not touch the statistics. `learnable` means the 30-day window could hold 10 episodes, which
is true of a family that did not act. The bar is 0.10 / 174 = 5.7e-4; the best p on 2026-12-20 was
8.3e-3. Suggested: drop the relabel and leave the real question to issue #4844.

**B4.** One row has a label (`moved`, by `hermes`, an RC drive on 2026-12-10). Labels come from
`services/orion-body-runtime/attended_session.sh --label` and attach only to RC drives and nudges, never
to a move Orion chose (issue #4970), so B4(b) cannot work until that changes.

**Acceptance check 4** should count, per family with real acts, wants whose act closed with an outcome
its producer or the resolver observed. Expired closes do not count.
