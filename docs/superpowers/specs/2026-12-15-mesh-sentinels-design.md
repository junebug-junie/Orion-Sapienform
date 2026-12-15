# Mesh sentinels: the forecasting scouts

Status: DESIGN, one component. Nothing here is built, and nothing here is approved to build.
Date: 2026-12-15 UTC (December 14 in Denver). Code and live numbers were read between 03:05 and 03:27 UTC, unless a line says otherwise.
Parent: `2026-12-15-prime-presence-mesh-design.md`. The parent decides presence, the working context, explorers, investigators, the agenda and how work is delegated. This file only says how a process checks that the mesh is as expected.

This text is the part of version 1 that Juniper's critique asked to keep: forecast before reading, baselines, the four outcomes, the charge for looking often, and shadow first. In version 1 it was the whole design. Here it is the sentinel, one of three kinds of process. Its surprise is one kind of finding (`deviation`), and never the test for the others.

What changed from version 1:

- "Scout" in this file means a sentinel.
- How close a region is to what Orion is doing now comes from the parent's working context, not from the fixed values 1.0 and 0.25.
- A `changed` look is how a sentinel asks for a follow-up, such as "ask the organ explorer why". The parent's coordinator reads it and decides.
- Sentinels time their own looks, here in orion-prediction. They obey the parent's presence: when it is OFF, or Prime's state is stale for 3 ticks, no new look starts. Until presence exists (step 2 of the parent), `SCOUTS_ENABLED` is the only switch, and the sentinels are in shadow.
- The graph sentinel is optional. The substrate graph changes 1 to 23 times a day, so most checks would find nothing. The value of the graph is in exploring it, which is the graph explorer's job.
- This document owns one record, `scout_look`: a sentinel's inspection and its forecast. Explorer and investigator work has its own record in the parent (`exploration_work`).
- A sentinel does not write findings. orion-explorer reads a `changed` look and writes the parent's `exploration_finding` record, which names the look. Its content lives only there. The Temporal Self episode and the agenda hold its id.
- While a sentinel is in shadow, its looks become no finding. Its findings can first reach Prime at step 6 of the parent's build order.
- Adding small findings together is the parent's thread, which counts independent supports. The "chorus" below stays as a measured check on organ rates, in shadow.

## Arsonist summary

Nothing in Orion today checks whether each organ is behaving as usual, and says so when it is. A sentinel owns one region. It says what it expects, reads, and grades itself. Steady is a real answer, and a failed read is never called steady.

## Current architecture

### What Prime does today (verified in code at main `e443d8d5da`)

- **Resident loop.** `PrimeRuntime` (`services/orion-mind/app/prime_loop.py:435`) is one of two `MindLoopRuntime` instances in orion-mind. The other is the curiosity replica (`services/orion-mind/app/replica_loop.py:287`).
- **Tick.** Every `PRIME_TICK_SEC` = 15 s (`services/orion-mind/app/settings.py:130`). Upkeep, then save, then maybe a thought (`orion/mindloop/runtime.py:306-348`). No model in upkeep.
- **When a thought happens.** `wants_to_think` (`orion/prime/state.py:550-559`): a pending change or a hunger wake, past the 300 s refractory (`settings.py:132`), past any no-model backoff. Then the self-monitor gate, then a body bid that never fails open (`runtime.py:320-342`).
- **Daily budget.** 24 hunger wakes per 24 h (`orion/prime/hunger.py:108`). After that only a pending change wakes Prime.
- **Event wake.** `MindLoopRuntime.wake()` ends the tick wait early (`runtime.py:164-177`). The docstring says "Prime never calls it" (`runtime.py:38-39`). Only the replica uses it (`replica_loop.py:380, 507`).
- **Bus.** Prime subscribes to one channel, `orion:cockpit:hop`, for handed-back turns (`prime_loop.py:544-564`). Those go into a deque and fold on the next tick. It is not an interrupt.
- **Hunger read cadence.** Prime reads `/temporal-self/hunger` and `/learning-progress` every 300 s (`prime_loop.py:731-779`). The chronicle that feeds it has its own delays: a 120 s tick and a 300 s read lag by default (`services/orion-durable-runs/app/settings.py:190, 266`; which kinds the lag covers is UNVERIFIED). So a surprise can wait many minutes before the refractory even applies. The 15 s tick is not the delay that matters.
- **Needs.** `horizon`, `surprise`, `connection`, `learning` (`hunger.py:104`). Surprise counts only outcome surprisals at or over ln 10 nats (`hunger.py:115`), from `prediction_surprise` rows or any payload with `surprise_kind='surprisal'` (`hunger.py:123, 270-275`).
- **Moves.** One per thought: `curiosity_focus`, `regulate`, or `take_on` (`orion/prime/thought.py:102-138`). Curiosity asks have a 20% holdback (`settings.py:148`). Only one question to curiosity can be open at a time (live label: "move refused: one of my questions to curiosity is still open").
- **Operational modes.** None. No off, idle, present, or wake enum exists in Prime's code.

### What already looks at regions of Orion, and how close each is to a scout

| Existing piece | What it forecasts | Unit | Can it say "stable"? | Reaches Prime? |
|---|---|---|---|---|
| Prediction surprise (`services/orion-prediction/app/surprise.py`) | Sensor series, conformal quantiles | nats; `CALM_SURPRISAL` 0.95 | Yes. An empty bucket is `missing`, never calm (:6) | Yes, surprise need at ln 10 |
| Finding bets (`services/orion-prediction/app/finding_bets.py`) | A SQL observable a curiosity run names | nats, `outcome_surprisal(p, hit)` | Yes (a hit) | Yes, surprise need |
| Learning progress (`services/orion-prediction/app/learning_progress.py`) | Whether forecast skill moved | t-test p | Yes, "flat is the calm reading" (:24) | Yes, learning need. Only 2 series (:56) |
| Self-monitor (`orion/self_monitor/`) | Each faculty's past bets | upheld / refuted / no_change | Yes (`reliable`) | Only through the now |
| Rhythm census (`orion/rhythm/measure.py`) | Each clock's gap against its band | median gap | Yes, in band logs nothing | No |
| `dig organs` (`orion/dig/organs.py`) | A kind at 0 today with a 14-day median of 1 or more | count | Partly. A down producer reads as quiet (:268) | Only through the day letter |
| Body freshness (`orion/embodiment/physical_body_freshness.py`) | The Pi body's last report | live / stale / unreachable / never_published | Yes, "never invent calm from silence" | No |
| Endogenous curiosity (`orion/substrate/endogenous_curiosity.py`) | Curiosity seeds from graph prediction error | budget slots | No | No. Flag off by default (:56) |

No generic scout, scanner, or sweep runtime exists. The word "scout" appears nowhere in `orion/` or `services/`.

### What a scout can read without new plumbing

- **Graph neighborhoods.** `orion.substrate.neighborhood.read_neighborhood` (`orion/substrate/neighborhood.py:156`) is bounded: at most 16 focal nodes, edge and neighbor limits up to 256, pages of 64, `truncated` and `degraded` flags on the result. It is one hop. Live latency p50 3 ms, max 125 ms (`orion/substrate/curiosity_seed_neighborhood.py:41-42`). The store is FalkorDB graph `orion_substrate`.
- **Graph change feed.** `substrate_graph_journal` (`orion/substrate/graph_journal.py`) is append-only, with revisions. Nothing reads it as a diff today.
- **Organ rates.** `orion.dig.organs.queries` (:124) and the pure `build` (:265).
- **Days, memories, reminiscence, wants, projects.** `orion/dig/days.py`, `know.py`, `orion/body_atlas/reminiscence.py`, `wants.py`, `project.py` all expose SQL builders and pure parsers. The `cmd_*` functions are CLI formatting only. A scout imports the builders. It does not shell out to `orion.dig`.

## The mechanism

### One scan, start to end

A region is one named thing a scout owns: "the chronicle rate of organ `reading`", "the one-hop neighborhood of concern c's focal nodes", "chassis watts on circe". A region declares its upstream source, so two regions on the same source are known to be one signal.

1. **Pick.** The scout picks the region with the highest score (next section).
2. **Forecast.** Before it reads, the scout writes down what it expects, using only history older than the window it is about to read. Example: "organ `reading` wrote 2 to 30 rows in the last 6 h, p = 0.9." The forecast is stored before the read.
3. **Read.** One bounded read: one SQL query on `orion_readonly`, one `read_neighborhood` call, or one HTTP read, with a time limit.
4. **Grade.** The scout gives the look one of four statuses:
   - `stable`: what was seen is ordinary for this region.
   - `changed`: what was seen is rare for this region, after the charge for looking often (below). Surprise is `-ln p`, in nats, where p is the two-sided chance of a count at least this odd.
   - `unavailable`: the read failed, timed out, or returned `degraded`. No surprise is computed. It is never `stable`.
   - `inconclusive`: the read worked, but there is too little history to forecast (fewer than the region's minimum looks), or the result was `truncated`. No surprise is computed.
5. **Charge for looking often.** Prime's bar is ln 10, which is a one-in-ten event. Sixty looks a day would cross it about six times a day by chance alone. So a scout subtracts `ln(looks in the last 24 h)` from every surprise before it compares or reports. This is the Bonferroni correction written in nats. At 60 looks a day, a finding needs raw odds of 1 in 600 to reach Prime's bar, and chance alone gets there about once in ten days.
6. **Store.** Every look is one ledger row. Stable looks stay there. Two looks whose windows overlap read the same rows, so a second `changed` look does not make a second finding, and the first one is not edited. Both looks stay in the ledger.
7. **Report.** Only a `changed` look can leave the ledger (next sections).

This is the same shape as `prediction_surprise` and finding bets. The difference is coverage: scouts forecast regions no forecaster owns today, such as organ rates and graph neighborhoods.

### How a scout picks its next scan

The proposal's sum was `coverage_debt + semantic_affinity + novelty + unresolved_need + uncertainty - cost - recent_scan_penalty`. It has three problems. The terms have different units, so their weights would be hand-set. Coverage debt and the recent-scan penalty are the same quantity with opposite signs. Novelty and uncertainty both measure how unsure the scout is about the region. Seven hand weights would be tuned forever and could never be checked.

This design uses one quantity, the information-foraging rate:

```text
score(region) = expected_surprise(region, now) * reach(region) / read_seconds(region)
```

- **expected_surprise** is how unsure the scout is, right now, that the region is still as it last saw it. The scout keeps two rates per region from its own ledger: how often it goes from stable to changed, and how often it goes back. From those and the time since the last look it gets the chance the region has changed, and takes the entropy of that chance. It is near zero just after a look and climbs with time. Coverage debt, uncertainty, novelty and the recent-scan penalty are all this one term. A new region starts with one imagined change and one imagined stable look, so it is never scored as certain.
- **reach** is how strongly the region is held in the parent's working context, scaled so that an unlinked region still scores. Until the working context has passed its replay, every region has the same reach.
- **read_seconds** is the region's median measured read time. Scouts use CPU and the database, never a GPU. Dividing by cost avoids a made-up exchange rate between nats and energy.
- **unresolved need** has no term of its own here. Open promises, questions and concerns hold attention in the working context, so they already raise reach.

**Coverage floor.** Every region is looked at least once every 24 h, whatever its score. This is the proposal's deterministic coverage, and it is a rule, not a weight.

**Exploration share.** One scored pick in five ignores reach. It is the comparison arm for this document's evaluation.

**A cap.** At most 60 looks a day per scout to begin with. More looks also raise the charge in step 5, so looking more is not free.

### How a finding reaches Prime

There are two roads, and which one a finding takes depends on who wrote the region.

**Road 1: a region Orion did not write.** Body readings, service health, and the chronicle kinds whose rows come from a sensor or another party. Rule 2.1 of the motive design (PR #4603) says a need starts only from a gap on something Orion did not write. The test is who writes the rows, not who does the counting. Finding bets already work this way: `temporal_self_event`, `grammar_acts` and the curiosity tables are in their self-grading deny set (`orion/curiosity/finding_bet.py:63-84`), so a bet on an organ's chronicle count is void today. A scout must not be looser than that.

So each source kind gets a road of its own. `config/integration/organs.yaml` gains `world_written`, a list of kinds per organ. A kind is listed only when its patch names the code that writes the row and shows that no choice or model output of Orion's decides whether the row exists. A kind that is not listed is Road 2. Candidates to trace first: `vision_percept`, `presence_transition`, `street_event`, `office_session`. Everything Orion's lanes write, such as `reading_turn`, `attention_row`, `curiosity_run`, `action_outcome` and `personality_choice`, is Road 2. This leaves Road 1 small for organs. That is the cost of keeping the rule. Missing question 1 asks Juniper to confirm it.

Two guards still apply on Road 1. The organs `prime` and `exploration` are never regions. A window that overlaps an act of Prime's on that organ, or a regulation open on one of its families, is `inconclusive` with reason `prime_act` (see "What breaks the loop"). A `changed` look becomes one finding, and that finding gets one chronicle episode of kind `exploration_finding`, with `payload.surprise_kind = 'surprisal'` and `surprise_nats`. Hunger's surprise need already reads such rows (`hunger.py:270-275`). At ln 10 or more, it can wake Prime under the existing budget of 24 and the 300 s refractory. No new need is added.

**Road 2: a region Orion wrote.** Most organ counts (above). The substrate graph is written by Orion's own consolidation (`services/orion-memory-consolidation/app/referent_projector.py:311`). Memories and reminiscences are Orion's own. A change there is real and may be worth knowing, but by Rule 2.1 it cannot start a need. A `changed` look becomes a finding, and its episode carries `payload.surprise_kind = 'self_written'`. Hunger ignores it. The December 11 catch-up shows it to the next thought as a beat, in time order. It also goes on the parent's work agenda, where it can support a thread. A thread can wake Prime on the agenda's own budget, never through hunger.

**What breaks the loop.** The danger is: finding, Prime wakes, Prime asks curiosity, an organ's count rises, new finding. Three things stop it, in this order.

1. **The road.** `curiosity_run` and every other kind a curiosity act writes are Road 2. Their counts can never wake Prime. This is the guard that breaks the loop.
2. **The overlap rule**, for a Road 1 region that an act of Prime's can still move, such as a camera look. Skipping a region only while the act runs is not enough, because a finished act stays inside the 6 h window for up to 6 h. So any window that overlaps the act, from its start to its close, is `inconclusive`.
3. **One finding per episode.** After a `changed` look, a region cannot make a second finding until it has had a `stable` look.

Refitting the forecast on the region's own history is not a loop guard. It is slow, and it would learn the loop as normal. A loop through two different regions is not ruled out by rule 3. The budget of 24 limits it, and the acceptance test covers the one-region case from end to end.

**Adding small findings (the chorus).** The proposal's best idea is that several small findings can together be worth waking for. Adding their nats is only correct when they are independent. Connected regions are not: if one organ feeds another, both go quiet for one reason, and a plain sum counts that reason twice. So the chorus is measured before it is trusted. Each 6 h window, the scout sums the surprises of linked regions and ranks that sum against the same sum in past windows. The chorus's surprise is `-ln` of that rank. Dependence between the regions is already inside the history, so it is not double counted. With 28 days of 6 h windows there are 112 past sums, so the largest surprise it can state is about 4.7 nats before the charge for looking often. The chorus is computed and stored in shadow only. The parent's threads are the road for findings that matter together.

**Stable reports.** A stable look is not an experience. Dozens of "nothing changed" rows a day would bury the chronicle. Prime still learns what stayed the same in two ways. The Prime block gains one census line: "scouts: 31 regions looked at in 6 h, 27 stable, 2 changed, 2 unavailable." When a thought opens, the frame lists every region whose last look was `unavailable` by name, so silence from a broken read is never shown as calm.

### Event wake

The catch is order. The chronicle picks up a finding on its own schedule, so a message sent by the scout would reach Prime before the row exists, and the hunger read would find nothing. So the message comes from durable-runs, after the chronicle row commits: channel `orion:temporal_self:surprise`, carrying the event ids of the rows in that commit that the surprise need would count. Prime subscribes, reads hunger once at once, and calls `wake()`.

This is not only for scouts. It also serves the surprises that exist today: 18 `action_outcome` rows qualified in the last 7 days, and 5 thoughts woke for a surprise. So it can ship without any scout. It is part of step 2 of the parent's build order.

It covers every surprise the need counts today, not only scout findings. What it changes is small. A surprise reaches the chronicle about 6 minutes after it happens (median 358 to 388 s by kind, last 7 days), and the event cannot shorten that. It removes only the wait for the next 300 s read, so at most 5 minutes. It does not make more rows qualify. It can split a wake: two surprises inside 5 minutes are one read today and could become two wakes. Over 28 days 49 rows qualified, 12 came within 5 minutes of the one before, and 9 of those 12 were saved within a second of it, so in the same commit. (Read again at 04:45 UTC on 2026-12-15: 51 rows, all of them `action_outcome`. No sensor surprise crossed the bar in that window.) So the message is sent once per commit, not once per row, which leaves about 3 possible extra wakes in 28 days.

It does not skip the refractory, the budget, the act gate, or the body bid. The 300 s hunger read stays, so a lost message costs time and not the finding.

## The sentinels

One runtime. The organ sentinel is built first. The graph sentinel is optional. Chronicle work belongs to the December 11 catch-up and is listed so that no one builds it twice.

| Scout | Regions | Road | Forecast | What is new |
|---|---|---|---|---|
| Chronicle | The catch-up's unread count | — | — | Nothing. This is the December 11 catch-up and its stretch need. It is listed so no one builds it again |
| Organ | Each organ's chronicle rate over 6 h, one region per source kind with enough rows, grouped by its organ in `config/integration/organs.yaml` | 1 or 2, by source kind | Negative binomial count from the last 28 days, by time of day | The forecast, the ledger, the census line. Unlike `dig organs`, a failed read is `unavailable`, and silence where rows were expected is a `changed` finding, not quiet |
| Graph | A rotating sample of one-hop concept neighborhoods. Reach: see "Graph regions and reach" | 2 | The edge set from the last look, read from `substrate_graph_journal` revisions | A diff reader over the journal; a bounded `read_neighborhood` call per look |

The body does not get a sentinel. Sensor series already have conformal forecasts in `surprise.py`. A body sentinel would duplicate them. The parent's body explorer covers the rest. The body's gap is the stable report, and the census line covers that by counting `prediction_surprise` calm and missing rows in the same window.

**Why not a simple Poisson count.** A Poisson forecast assumes the spread of a count equals its average. Live, over 28 days of 6 h windows, the spread is far larger for most kinds: 8.9 times the average for `reading_turn`, 13.8 for `attention_row`, 52.4 for `hub_browse`. Some of that is time of day. A Poisson forecast would call ordinary bursts surprising all day long. The negative binomial carries the extra spread as its own number.

**What the organ scout cannot see.** For many kinds an empty 6 h window is normal: `hub_browse` has none in 79% of windows, `attention_loop_verdict` in 49%, `personality_choice` in 38%. Silence there can never be surprising, so a dead producer would read `stable`. Each region therefore carries `sees_silence`: yes only if zero rows would cross the bar. The census counts regions that cannot see silence separately and never as healthy. `prediction_surprise`, `attention_row`, `faculty_status_changed` and `vision_percept` had no empty window in 28 days, so they are the best first regions to grade. Of these only `vision_percept` is a candidate for Road 1.

**Graph regions and reach.** A Prime concern stores no graph node id (`orion/prime/state.py:118-158`), and no chronicle row in the last 14 days carried one in `related_refs`. Memories and 48% of chat turns do reach a node in two steps, through `episode_memory_referent` (see the parent). Until the parent's links are live, graph regions are picked by expected surprise alone.

**The graph may be too quiet to scout.** Live, `substrate_graph_journal` records 1 to 23 applied changes a day (last 14 days), each to a different target. A random neighborhood will almost always be unchanged. The graph sentinel does not start until a replay of past journal rows shows the sampled neighborhoods changing often enough to grade. If they do not, the graph scout is cut.

### Where scouts run

In orion-prediction. Forecasts and their grading already live there (prediction surprise, finding bets, learning progress), and a scout is a forecaster. It is one scheduling loop with a bounded worker pool. It is not the parent's coordinator, which runs the explorers. It is not one `MindLoopRuntime` per scout, because scouts call no model. It is not inside orion-mind, so a slow graph read cannot stall Prime's tick.

## Missing questions

1. **Which organ counts may wake Prime through hunger?** Only kinds listed as `world_written`, so the list starts small. Organ changes outside it still reach Prime as findings on the agenda. *Recommendation:* accept this.

## Proposed schema / API changes

All behind `SCOUTS_ENABLED` on orion-prediction, default on in shadow mode (`SCOUTS_SHADOW=true`): looks are stored, nothing goes to the chronicle, nothing wakes Prime. Shadow ends only after the live checks in Acceptance pass.

**Table `scout_look`** (migration, auto-apply allowlist shape: create table if not exists, no data change):

```sql
CREATE TABLE IF NOT EXISTS scout_look (
  look_id        text PRIMARY KEY,
  scout          text NOT NULL,          -- organ | graph
  region_id      text NOT NULL,
  upstream       text NOT NULL,          -- the source two regions would share
  sees_silence   boolean,                -- organ scout only
  window_start   timestamptz,
  road           smallint NOT NULL,      -- 1 not self-written, 2 self-written
  forecast_json  jsonb NOT NULL,         -- stored before the read
  forecast_at    timestamptz NOT NULL,
  read_at        timestamptz,
  status         text NOT NULL,          -- stable | changed | unavailable | inconclusive
  surprise_nats  double precision,       -- after the charge; null unless stable or changed
  raw_nats       double precision,
  reach          double precision NOT NULL,
  picked_by      text NOT NULL,          -- reach | explore
  opened_json    jsonb NOT NULL,         -- refs to rows, nodes, edges this look read
  reason         text                    -- why unavailable or inconclusive
);
```

**Who touches this table.** orion-prediction is the only writer. orion-explorer reads it. `opened_json` says what the look read. It does not say what supports a finding: that is the finding's own evidence list. A chain that starts from a look names the look as its root, so no chain column is needed here.

Orion should be able to read their own scouts. `picked_by` is an evaluation arm, so `orion_readonly` gets a view without that column, after a check against the blind list.

**Access.** Checked live on 2026-12-15. The Postgres role is `orion_prediction`.

- Organ scout: reads `orion_scope.temporal_self_event` through `SET LOCAL ROLE orion_readonly`, the way the finding-bet grader does (`services/orion-prediction/app/store.py:860`). `orion_readonly` can read that view, which hides the blinded experiment arms. No new grant. The base table stays closed to it.
- Graph scout (optional), Postgres: neither `orion_prediction` nor `orion_readonly` can read `substrate_graph_journal` today. It needs one new grant, `SELECT` on that table to `orion_prediction` only. `orion_readonly` is not widened.
- Graph scout (optional), FalkorDB: orion-prediction has no connection today. The server has two users, `default` and `orion_curiosity`. It needs a third, `orion_scout_ro`, allowed only `GRAPH.RO_QUERY` on the key `orion_substrate`. The client's read-only flag is not an access control (`orion/graph/falkor_client.py:84-91`), so the user is required.

Both graph grants wait for Juniper's yes in their patch. Each is checked live as the role before the scout is switched on.

**Schema** `orion/schemas/scout.py`: `ScoutLookV1`, the ledger row. Registered in `orion/schemas/registry.py`.

**Bus** orion-prediction consumes `orion:prime:presence` from orion-mind, once step 2 exists. New: `orion:temporal_self:surprise` in `orion/bus/channels.yaml`, producer orion-durable-runs, consumer orion-mind. Payload `TemporalSurpriseV1`: one commit's list of rows, each with event id, source kind, nats and occurred_at.

**Chronicle** new `TemporalSourceKind` `exploration_finding`, one adapter in `orion/temporal_self/sources.py`, one `SourceQuery` in `services/orion-durable-runs/app/temporal_self_sources.py` over the parent's `exploration_finding` table. The episode carries the finding's id, plus `surprise_kind` and `surprise_nats`, because hunger reads those two fields there. It carries no evidence. In the catch-up's lists it is a beat. A new organ `exploration` in `config/integration/organs.yaml` owns it. orion-explorer emits for it, reads the now and records uses. The organ is registered with orion-explorer in step 5, so the sentinels in step 4 need no entry and no exemption.

**Hunger** (`orion/prime/hunger.py`): `surprise_kind = 'self_written'` is never an outcome surprisal. **Prime** (`prime_loop.py`): subscribe to `orion:temporal_self:surprise`, read hunger, call `wake()`. **Block** (`orion/prime/block.py`): the census line.

**Routes** on orion-prediction: `GET /scouts/census?hours=6` (counts by status and scout) and `GET /scouts/regions` (each region, last look, status, next score).

No route calls a model. Nothing here goes through cortex, so `config/integration/cortex_routing.yaml` is untouched.

## Metric gate records owed before shadow ends

Three new signals. Each gets the full gate in its patch's PR. What is known now:

- **Organ-rate surprise.** Provenance: `temporal_self_event` counts per `source_kind`. Independence: it uses the same counts as the `dig organs` "break" line, so it replaces that line in the day letter and does not sit beside it. Theory: a count against its own negative binomial forecast. Live check so far: 21 kinds average 2 or more rows per 6 h window, and their spread and empty share are above. Still owed: that the fitted forecast calls at least 90% of past windows ordinary. UNVERIFIED.
- **Graph neighborhood change.** Provenance: `substrate_graph_journal` revisions. Live: 1 to 23 applied changes a day over 14 days. Owed: the replay named above, per neighborhood. If they almost never change, the graph scout is cut.
- **Chorus.** A rank of a sum of the first signal. Owed: the 112-window history, and a check that it is not just the largest single finding under another name.

## Files likely to touch

- The `world_written` list in `config/integration/organs.yaml`.
- `services/orion-prediction/app/scouts/`, the `scout_look` migration and its read view, `orion/schemas/scout.py` and the registry, settings, `.env_example`, compose, README, the two routes, and `services/orion-prediction/evals/`.
- For the hunger road: `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `orion/prime/hunger.py`.

## Non-goals

- No model call in a sentinel.
- No new hunger need, and no change to the budget of 24 or the 300 s refractory.
- No stable look written to the chronicle.
- No second forecast of a sensor that `surprise.py` already forecasts.

## Acceptance checks

- A failed read stores `unavailable` with a reason and no `surprise_nats`. A test asserts it can never be `stable`.
- The forecast is stored before the read. A test with a read that throws still leaves the forecast row.
- A steady fixture organ that goes silent stores `changed`. A bursty fixture organ that goes silent stores `stable` with `sees_silence = false`.
- A replay of 1,000 windows drawn from the forecast itself crosses Prime's bar no more often than the charge for looking often predicts.
- Every region is looked at within 24 h. Over 1,000 scored picks, the explore share is between 15% and 25%.
- Two looks with overlapping windows make one finding, and the second look leaves it unedited.
- Loop test, end to end: a Road 1 finding wakes Prime, Prime's act raises the same organ's count, and no second finding is made while the act or its rows are in the window. The same test with a `curiosity_run` region shows the finding stored as Road 2 and no wake.
- A kind missing from `world_written` is Road 2. A test asserts that an unknown kind never reaches the surprise need.
- Two qualifying rows in one commit send one `orion:temporal_self:surprise` message.
- `orion_readonly` cannot read `picked_by`.
- A `self_written` finding never reaches the surprise need, and does appear in the catch-up.
- With `SCOUTS_SHADOW=true`, no finding and no episode is made from a sentinel look.
- A lost `orion:temporal_self:surprise` message is still found by the next 300 s hunger read.
- With the hunger road on, `scripts/check_integration_seam.py` passes with the `exploration` organ, and its `reads_now` module records cites.
- **Live, shadow, 7 days:** at least 90% of readable looks in each region are `stable`; the share of `unavailable` looks is reported by region; the replay says how many Prime wakes the scouts would have caused. More than 2 a day means the forecast is wrong, and it is fixed before shadow ends.
- **Live, after the hunger road is on:** one `prime_thought` whose woke line names an `exploration_finding`. Until that row exists, the road is UNVERIFIED.
- **Evaluation, shadow.** Compare reach picks with explore picks: findings per read-second, and findings that vanish on the next separate window. Nothing reaches Prime in shadow, so usefulness to Prime cannot be measured there.
- **Evaluation, live.** After the hunger road is on, 20% of qualifying findings are stored but not delivered, the same holdback curiosity asks already use. Compare what Prime does about delivered and held-back findings. Reach, and then the road itself, stay only if the difference passes a significance test.

## Recommended next patch

The organ sentinel in shadow: step 4 of the parent's build order. It touches orion-prediction, one table and the shared schemas. It cannot affect Prime. It needs Juniper's yes first.
