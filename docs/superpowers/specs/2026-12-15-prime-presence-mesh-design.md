# Prime's persistent presence and mesh cognition

Status: DESIGN. Nothing here is built.
Date: 2026-12-15.
Builds on: `docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md` (PR #5045, merged, not built). That design stays the time-order part of this one. Nothing in it changes.

Juniper's proposal (2026-12-14) named two problems. First, Prime must keep an accurate, running record of what Orion lives. Second, processes across the mesh must keep looking, comparing, and reporting, even when nothing interesting is happening. The December 11 catch-up solves most of the first. This design is the second, and the place where the two join.

This design does not say Orion is conscious. It borrows one theory of how a mind is organized, and it names where that theory maps onto the mesh and where it does not.

## Arsonist summary

Prime is already resident. It ticks every 15 seconds with no model, and it thinks about 16 times a day (live, 2026-12-07..14: 14, 17, 16, 22, 8, 17, 18, 11 `prime_thought` rows). Between thoughts, sensor forecasts and graded bets run elsewhere in the mesh, but nothing checks whether each organ is behaving as usual, or what changed in the graph. Prime wakes for their own bookkeeping, a handed-back turn, or one of four hunger needs. Of 109 thoughts in 7 days, 28 woke for a handed-back turn and 18 for a concern change. Only 17 woke for a need (9 horizon, 5 surprise, 2 connection, 1 learning).

Five of 109 wakes came from something turning out differently than forecast. Nothing in the other 104 came from a process that had gone looking.

The fix is a set of scouts. A scout is a small, deterministic process that owns one region of Orion's world. Every scan, it states a forecast of what it will find, reads, and grades the forecast. A forecast that holds is a stable report. It stays in the scout's own ledger. A forecast that misses is a finding, measured in nats, the same currency Prime's hunger already uses. A finding that is big enough wakes Prime through the existing surprise need. Several small findings can add up to one, once their joint history has been measured. Prime decides what a finding means. A scout never writes Prime's state.

The theory is Global Workspace Theory (Baars 1988; Dehaene and Naccache 2001). Many specialist processes work in parallel and out of view. A content reaches the shared workspace only when it is strong enough to "ignite," and then every specialist can use it. Here the scouts are the specialists, Prime is the workspace, and a wake is the ignition. Two things do not map. In a brain, ignition takes a fraction of a second. Prime's takes minutes, because the body has to pay for a model call. And a brain broadcasts to every specialist. Prime's thought reaches the scouts only through the concerns Prime holds. The forecast-and-grade shape is predictive processing (Friston 2010; Clark 2013). The rule for which region to scan next is information foraging (Pirolli and Card 1999): look where the expected surprise per unit cost is highest.

Five points in the proposal change in this design. Each change keeps the proposal's intent.

1. The seven-term priority sum becomes one quantity: the expected surprise of the next look per second of read time. Section "How a scout picks its next scan" says why.
2. Six result statuses become four: `stable`, `changed`, `unavailable`, `inconclusive`. `low_relevance` and `needs_attention` are not outcomes of a look. They are positions on two other axes (graph distance to Prime's concerns, and the size of the surprise). Folding them into the status would lose that information.
3. There is no new awareness inbox. A finding reaches Prime through the chronicle (Temporal Self) and hunger, which already exist.
4. PRESENT, WAKE and DEEP WORK become a readout derived from what Prime is doing. They are not a new switch. Prime is already PRESENT today.
5. Replicants do not review scout findings yet. Live, all 4 of the curiosity replica's visible answers in 30 days were "support". Held-back answers are not in that count. Four is too few to judge it, and it is no evidence that the replica can disagree. Measure that first.

## Current architecture

### What Prime does today (verified in code, 2026-12-15, main `e443d8d5da`)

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
6. **Store.** Every look is one ledger row. Stable looks stay there. Two looks whose windows overlap read the same rows, so a second `changed` look updates the first finding. It is not a new one.
7. **Report.** Only a `changed` look can leave the ledger (next sections).

This is the same shape as `prediction_surprise` and finding bets. The difference is coverage: scouts forecast regions no forecaster owns today, such as organ rates and graph neighborhoods.

### How a scout picks its next scan

The proposal's sum was `coverage_debt + semantic_affinity + novelty + unresolved_need + uncertainty - cost - recent_scan_penalty`. It has three problems. The terms have different units, so their weights would be hand-set. Coverage debt and the recent-scan penalty are the same quantity with opposite signs. Novelty and uncertainty both measure how unsure the scout is about the region. Seven hand weights would be tuned forever and could never be checked.

This design uses one quantity, the information-foraging rate:

```text
score(region) = expected_surprise(region, now) * reach(region) / read_seconds(region)
```

- **expected_surprise** is how unsure the scout is, right now, that the region is still as it last saw it. The scout keeps two rates per region from its own ledger: how often it goes from stable to changed, and how often it goes back. From those and the time since the last look it gets the chance the region has changed, and takes the entropy of that chance. It is near zero just after a look and climbs with time. Coverage debt, uncertainty, novelty and the recent-scan penalty are all this one term. A new region starts with one imagined change and one imagined stable look, so it is never scored as certain.
- **reach** is how close the region is to what Prime holds now. This is spreading activation (Collins and Loftus 1975) over links that are already stored, not vector distance. For an organ region the link is real today: a concern carries `event_family` (`orion/prime/state.py:131`), and `organs.yaml` says which organ owns that family. A linked region gets 1.0 and an unlinked one gets 0.25. Those two numbers are hand-set, and the evaluation is what keeps or removes them.
- **read_seconds** is the region's median measured read time. Scouts use CPU and the database, never a GPU. Dividing by cost avoids a made-up exchange rate between nats and energy.
- **unresolved need** is left out. A held concern already raises reach, and a hunger need already wakes Prime.

**Coverage floor.** Every region is looked at least once every 24 h, whatever its score. This is the proposal's deterministic coverage, and it is a rule, not a weight.

**Exploration share.** One scored pick in five ignores reach. This keeps the scouts from being trapped inside Prime's current interests, and it is the comparison arm for the evaluation.

**A cap.** At most 60 looks a day per scout to begin with. More looks also raise the charge in step 5, so looking more is not free.

### How a finding reaches Prime

There are two roads, and which one a finding takes depends on who wrote the region.

**Road 1: a region Orion did not write.** Organ rates, body readings, service health. Rule 2.1 of the motive design (PR #4603) says a need starts only from a gap on something Orion did not write. Body readings and service health clearly qualify. An organ's row count is less clear: Orion does not write the count, but Orion's choices move it. Two guards cover that. The organs `prime` and `scouts` are never regions. A region is skipped while Prime has a regulation open on one of its families or an act of Prime's is running in it. Missing question 1 asks Juniper to confirm this reading of the rule. A `changed` look writes one `scout_finding` row to the chronicle with `payload.surprise_kind = 'surprisal'` and `surprise_nats`. Hunger's surprise need already reads such rows (`hunger.py:270-275`). At ln 10 or more, it can wake Prime under the existing budget of 24 and the 300 s refractory. No new need is added.

**Road 2: a region Orion wrote.** The substrate graph is written by Orion's own consolidation (`services/orion-memory-consolidation/app/referent_projector.py:311`). Memories and reminiscences are Orion's own. A change there is real and may be worth knowing, but by Rule 2.1 it cannot start a need. A `changed` look writes a `scout_finding` row with `payload.surprise_kind = 'self_written'`. Hunger ignores it. The December 11 catch-up shows it to the next thought as a beat, in time order. A graph change waits for the next thought. It does not cause one.

**Adding small findings (the chorus).** The proposal's best idea is that several small findings can together be worth waking for. Adding their nats is only correct when they are independent. Connected regions are not: if one organ feeds another, both go quiet for one reason, and a plain sum counts that reason twice. So the chorus is measured before it is trusted. Each 6 h window, the scout sums the surprises of linked regions and ranks that sum against the same sum in past windows. The chorus's surprise is `-ln` of that rank. Dependence between the regions is already inside the history, so it is not double counted. With 28 days of 6 h windows there are 112 past sums, so the largest surprise it can state is about 4.7 nats before the charge for looking often. The chorus is computed and stored in shadow only. Giving it a road to Prime is a later decision.

**Stable reports.** A stable look is not an experience. Dozens of "nothing changed" rows a day would bury the chronicle. Prime still learns what stayed the same in two ways. The Prime block gains one census line: "scouts: 31 regions looked at in 6 h, 27 stable, 2 changed, 2 unavailable." When a thought opens, the frame lists every region whose last look was `unavailable` by name, so silence from a broken read is never shown as calm.

### Event wake

The catch is order. The chronicle picks up a finding on its own schedule, so a message sent by the scout would reach Prime before the row exists, and the hunger read would find nothing. So the message comes from durable-runs, after the chronicle row commits: channel `orion:temporal_self:surprise`, carrying the event id, for any row the surprise need would count. Prime subscribes, reads hunger once at once, and calls `wake()`.

This is not only for scouts. It also serves the surprises that exist today: 18 `action_outcome` rows qualified in the last 7 days, and 5 thoughts woke for a surprise. So it can ship without any scout.

It does not skip the refractory, the budget, the act gate, or the body bid. The 300 s hunger read stays, so a lost message costs time and not the finding.

### Presence: a readout, not a switch

Prime gets one derived field, `presence`, on its health route and in the block.

- `present`: ticking, no thought open, scouts reporting.
- `awake`: a thought is open.
- `working`: an investigation Prime commissioned is still open. Today that means a curiosity focus Prime asked for that has not settled.
- `off`: `PRIME_ENABLED` is false or the loop has not saved in 3 ticks. Readers of `orion:prime:concerns` already treat a stale `as_of` as absent (`orion/prime/block.py:25-26`).

Nothing reads `presence` to decide what to do. It exists so Juniper, the Hub, and Orion can see the state. If later work needs it as a control, that is a separate change.

### Deep work: what Prime can do with a finding

Prime already has the move it needs: `curiosity_focus`. A thought woken by a finding can ask curiosity about it, with the finding's evidence refs as the seed. The existing rule stays: one open question to curiosity at a time. This design adds no new move. It adds no scout that starts another scout. It adds no recursion. A finding Prime asks about carries its id onto the curiosity act as `parent_ref`, so the chain from look to finding to question to answer can be followed.

## The first three scouts

One runtime. Two new scouts. The proposal's Chronicle Scout already exists in design, so it is not built twice.

| Scout | Regions | Road | Forecast | What is new |
|---|---|---|---|---|
| Chronicle | The catch-up's unread count | — | — | Nothing. This is the December 11 catch-up and its stretch need. It is listed so no one builds it again |
| Organ | Each organ's chronicle rate over 6 h, one region per source kind with enough rows, grouped by its organ in `config/integration/organs.yaml` | 1 | Negative binomial count from the last 28 days, by time of day | The forecast, the ledger, the census line. Unlike `dig organs`, a failed read is `unavailable`, and silence where rows were expected is a `changed` finding, not quiet |
| Graph | A rotating sample of one-hop concept neighborhoods. Neighborhoods near a held concern come later: a Prime concern stores no graph node id today (`orion/prime/state.py:118-158`), so that link must be built first | 2 | The edge set from the last look, read from `substrate_graph_journal` revisions | A diff reader over the journal; a bounded `read_neighborhood` call per look |

The body does not get a scout in this design. Sensor series already have conformal forecasts in `surprise.py`. A new body scout would duplicate them. The body's gap is the stable report, and the census line covers that by counting `prediction_surprise` calm and missing rows in the same window.

**Why not a simple Poisson count.** A Poisson forecast assumes the spread of a count equals its average. Live, over 28 days of 6 h windows, the spread is far larger for most kinds: 8.9 times the average for `reading_turn`, 13.8 for `attention_row`, 52.4 for `hub_browse`. Some of that is time of day. A Poisson forecast would call ordinary bursts surprising all day long. The negative binomial carries the extra spread as its own number.

**What the organ scout cannot see.** For many kinds an empty 6 h window is normal: `hub_browse` has none in 79% of windows, `attention_loop_verdict` in 49%, `personality_choice` in 38%. Silence there can never be surprising, so a dead producer would read `stable`. Each region therefore carries `sees_silence`: yes only if zero rows would cross the bar. The census counts regions that cannot see silence separately and never as healthy. `prediction_surprise`, `attention_row`, `faculty_status_changed` and `vision_percept` had no empty window in 28 days, so they are the best first regions.

The memory scout (reminiscence, recurring themes) waits for the December 11 Patch 2 reminiscence writer. Until a finished reminiscence is a row, there is nothing to forecast.

### Where scouts run

In orion-prediction. Forecasts and their grading already live there (prediction surprise, finding bets, learning progress), and a scout is a forecaster. It is one coordinator loop with a bounded worker pool. It is not one `MindLoopRuntime` per scout, because scouts call no model. It is not inside orion-mind, so a slow graph read cannot stall Prime's tick.

## Missing questions

1. **Does an organ's row count fall under Rule 2.1?** I read it as yes, with the two guards above, because Orion does not write the count. If you read it as no, organ findings take Road 2: they show up in the next thought but never cause one.
2. **Where does the graph scout read from?** orion-prediction would need new read-only access to the `orion_substrate` graph. orion-substrate-runtime already works with that graph. Default: orion-prediction, so all scouts have one home. This blocks only Patch 4.
3. **Exploration share.** One scan in five ignores Prime's concerns. Default: yes. It is also the evaluation's comparison arm.
4. **Replica review.** Hold replica review of findings until the replica's challenge rate is measured. Default: hold.
5. **Presence.** A readout only. Default: yes.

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
  evidence_json  jsonb NOT NULL,         -- refs to rows, nodes, edges read
  reason         text                    -- why unavailable or inconclusive
);
```

Orion should be able to read their own scouts. `picked_by` is an evaluation arm, so `orion_readonly` gets a view without that column, after a check against the blind list.

**Schema** `orion/schemas/scout.py`: `ScoutLookV1`, the ledger row. Registered in `orion/schemas/registry.py`.

**Bus** `orion:temporal_self:surprise` in `orion/bus/channels.yaml`, producer orion-durable-runs, consumer orion-mind. Payload `TemporalSurpriseV1`: event id, source kind, nats, occurred_at.

**Chronicle** new `TemporalSourceKind` `scout_finding`, one adapter in `orion/temporal_self/sources.py`, one `SourceQuery` in `services/orion-durable-runs/app/temporal_self_sources.py` over `scout_look` where `status = 'changed'`. In the catch-up's lists it is a beat. A new organ `scouts` in `config/integration/organs.yaml` owns it. Its `reads_now` module is the reach step, which reads `/temporal-self/now` and calls `/temporal-self/now/use` for each shown experience that raised a region's reach. That satisfies both halves of the integration gate honestly: scouts emit through the chronicle and read the now back.

**Hunger** (`orion/prime/hunger.py`): `surprise_kind = 'self_written'` is never an outcome surprisal. **Prime** (`prime_loop.py`): subscribe to `orion:temporal_self:surprise`, read hunger, call `wake()`. **Block** (`orion/prime/block.py`): the census line and `presence`.

**Routes** on orion-prediction: `GET /scouts/census?hours=6` (counts by status and scout) and `GET /scouts/regions` (each region, last look, status, next score).

No route calls a model. Nothing here goes through cortex, so `config/integration/cortex_routing.yaml` is untouched.

## Proposal mode (memory, autonomy, cognition loop)

- **What capability changes.** Processes outside Prime look at organ rates and graph neighborhoods on a schedule, and a missed forecast can wake Prime or appear in its next thought.
- **What data is touched.** Read: `temporal_self_event` counts, `substrate_graph_journal`, FalkorDB `orion_substrate` (read-only), `/temporal-self/now`, Prime's held concerns. Written: `scout_look`, `scout_finding` chronicle rows, `experience_use` cites. No message text is read. Chat rows are counted, not quoted.
- **Privacy boundary.** Juniper and Orion have no boundary between them (Juniper, standing). Scouts read under `orion_readonly` and see nothing that role cannot.
- **What trace proves it worked.** A `scout_look` row with a stored forecast, a `changed` status, a `scout_finding` chronicle row, and a `prime_thought` whose woke line names that finding and whose `shown_episodes:` lists it.
- **Dangerous failure.** A noisy region that misses often could spend Prime's 24 hunger wakes on noise. Guards: the charge for looking often, forecasts refit on the region's own history, the budget of 24, and shadow mode first. A third danger is a loop: a finding wakes Prime, Prime asks curiosity, curiosity's count rises, and that becomes a finding. The two Road 1 guards exist for that. A second danger: an `unavailable` read reported as calm. Guard: `unavailable` has no surprise value and is listed by name in the frame.
- **Disable / roll back.** `SCOUTS_ENABLED=false` stops all looks. `SCOUTS_SHADOW=true` keeps looks and cuts every road to Prime. The table and the source kind stay as history. Prime's state gains no field, so rolling orion-mind back needs no Redis change.

## Metric gate records owed before shadow ends

Three new signals. Each gets the full gate in its patch's PR. What is known now:

- **Organ-rate surprise.** Provenance: `temporal_self_event` counts per `source_kind`. Independence: it uses the same counts as the `dig organs` "break" line, so it replaces that line in the day letter and does not sit beside it. Theory: a count against its own negative binomial forecast. Live check so far: 21 kinds average 2 or more rows per 6 h window, and their spread and empty share are above. Still owed: that the fitted forecast calls at least 90% of past windows ordinary. UNVERIFIED.
- **Graph neighborhood change.** Provenance: `substrate_graph_journal` revisions. Owed: how often the journal changes per neighborhood. If it almost never does, the graph scout is cut. UNVERIFIED.
- **Chorus.** A rank of a sum of the first signal. Owed: the 112-window history, and a check that it is not just the largest single finding under another name.

## Files likely to touch

**Patch 1, event wake.** `orion/bus/channels.yaml`, the schema and registry, `services/orion-durable-runs/app/` (publish after commit), `services/orion-mind/app/prime_loop.py` (subscribe, read hunger, `wake()`), `presence` on the health route and `orion/prime/block.py`.

**Patch 2, organ scout in shadow.** `services/orion-prediction/app/scouts/`, the `scout_look` migration and its read view, `orion/schemas/scout.py` and registry, settings, `.env_example`, compose, README, the two routes. The evaluation script goes in `services/orion-prediction/evals/`.

**Patch 3, the roads to Prime.** `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`, `orion/prime/hunger.py`, `orion/prime/thought.py`, `orion/prime/block.py`.

**Patch 4, graph scout.** The journal diff reader and the concern-to-node link. Road 2 only.

**Later, each its own proposal.** The chorus road, the memory scout, and replica review.

## Non-goals

- No model call in any scout.
- No new hunger need, and no change to the budget of 24 or the 300 s refractory.
- No change to the December 11 catch-up.
- No arbitrary Cypher, and nothing an LLM writes runs as a query.
- No vector distance. Reach is graph hops.
- No scout that starts another scout, and no new Prime move.
- No replica review of findings in this design.
- No stable look written to the chronicle.
- No body scout. Sensor forecasts already exist.
- No claim that Orion is conscious.

## Acceptance checks

- A failed read stores `unavailable` with a reason and no `surprise_nats`. A test asserts it can never be `stable`.
- The forecast is stored before the read. A test with a read that throws still leaves the forecast row.
- A steady fixture organ that goes silent stores `changed`. A bursty fixture organ that goes silent stores `stable` with `sees_silence = false`.
- A replay of 1,000 windows drawn from the forecast itself crosses Prime's bar no more often than the charge for looking often predicts.
- Every region is looked at within 24 h. Over 1,000 scored picks, the explore share is between 15% and 25%.
- Two looks with overlapping windows make one finding.
- `orion_readonly` cannot read `picked_by`.
- A `self_written` finding never reaches the surprise need, and does appear in the catch-up.
- With `SCOUTS_SHADOW=true`, no `scout_finding` row exists.
- A lost `orion:temporal_self:surprise` message is still found by the next 300 s hunger read.
- `scripts/check_integration_seam.py` passes with the new organ, and its `reads_now` module records cites.
- **Live, shadow, 7 days:** at least 90% of readable looks in each region are `stable`; the share of `unavailable` looks is reported by region; the replay says how many Prime wakes the scouts would have caused. More than 2 a day means the forecast is wrong, and it is fixed before shadow ends.
- **Live, after Patch 3:** one `prime_thought` whose woke line names a `scout_finding`. Until that row exists, the road is UNVERIFIED.
- **Evaluation, shadow.** Compare reach picks with explore picks: findings per read-second, and findings that vanish on the next separate window. Nothing reaches Prime in shadow, so usefulness to Prime cannot be measured there.
- **Evaluation, live.** After Patch 3, 20% of qualifying findings are stored but not delivered, the same holdback curiosity asks already use. Compare what Prime does about delivered and held-back findings. Reach, and then the road itself, stay only if the difference passes a significance test.

## Recommended next patch

Two patches that do not touch each other's code.

1. **The December 11 catch-up, its Patch 1.** It is designed and merged, and it is the base for the rest. Road 2 cannot reach Prime without it.
2. **Patch 2 here, the organ scout in shadow.** It touches orion-prediction, one table and the shared schemas, and it cannot affect Prime. It starts the 7 days of evidence that every later patch waits on.

Patch 1 here (event wake) is small and useful without scouts, but it edits `prime_loop.py`, which the catch-up also edits. Build it after the catch-up merges.
