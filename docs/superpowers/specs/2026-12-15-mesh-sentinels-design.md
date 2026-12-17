# Mesh sentinels: the forecasting scouts

Status: DESIGN, one component. Nothing here is built, and nothing here is approved to build.
Date: 2026-12-15 UTC (December 14 in Denver). Code and live numbers were read between 03:05 and 03:27 UTC, unless a line says otherwise. Version 3.5 of the parent added the calibration and act-to-run numbers, read between 08:02 and 08:06 UTC. Version 3.6 corrected the silence table and added the deletion and late-row numbers, read at 08:48 UTC.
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
- While a sentinel is in shadow, its looks become no finding. An episode still open when shadow ends makes its one finding then. Its findings can first reach Prime at step 6 of the parent's build order.
- Adding small findings together is the parent's thread, which counts independent supports. The "chorus" below stays as a measured check on organ rates, in shadow.

## Arsonist summary

Nothing in Orion today checks whether each organ is behaving as usual, and says so when it is. A sentinel owns one region. It says what it expects, reads, and grades itself. Steady is a real answer, and a failed read is never called steady.

## Current architecture

### What Prime does today (verified in code at main `e443d8d5da`)

- **Resident loop.** `PrimeRuntime` (`services/orion-mind/app/prime_loop.py:435`) is one of two `MindLoopRuntime` instances in orion-mind. The other is the curiosity replica (`services/orion-mind/app/replica_loop.py:287`).
- **Tick.** Every `PRIME_TICK_SEC` = 15 s (`services/orion-mind/app/settings.py:130`). Upkeep, then save, then maybe a thought (`orion/mindloop/runtime.py:306-348`). No model in upkeep.
- **When a thought happens.** `wants_to_think` (`orion/prime/state.py:550-559`): a pending change or a hunger wake, past the 300 s refractory (`settings.py:132`), past any no-model backoff. Then the self-monitor gate, then a body bid that never fails open (`runtime.py:320-342`).
- **Daily budget.** 24 thoughts of any kind in 24 h (`orion/prime/hunger.py:108`). After that only a pending change wakes Prime.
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
2. **Forecast.** Before it reads, the scout writes down what it expects, using only history older than the window it is about to read. Example: "organ `reading` wrote 2 to 30 rows in the last 6 h, p = 0.9." For a silence, the stored forecast is the two hourly chances and the length that would cross the bar. Its history ends at the last row the previous look saw, or at the window's start if that is earlier. The forecast is stored before the read.
3. **Read.** One bounded read: one SQL query on `orion_readonly`, one `read_neighborhood` call, or one HTTP read, with a time limit.
4. **Grade.** The scout gives the look one of four statuses:
   - `stable`: what was seen is ordinary for this region.
   - `changed`: what was seen is rare for this region: at or above ln 10 after the charge for looking often (below). At 60 looks a day that is 6.4 nats before the charge, or 7.1 for one of the two tests of an organ look. Surprise is `-ln p`, in nats, where p is the chance of something at least this odd. An organ look makes two tests. *Silence:* the chance of a silence at least as long as the one running now, in whole hours, even when the 6 h window holds rows. *Count:* only when the window holds rows, the two-sided chance of a count at least this odd, given that it is not empty. The look takes the smaller p and doubles it, because it had two chances.
   - `unavailable`: the read failed, timed out, or returned `degraded`. No surprise is computed. It is never `stable`.
   - `inconclusive`: the read worked, but there is too little history to forecast (fewer than the region's minimum looks), or the result was `truncated`, or the region failed its calibration check. No surprise is computed. The look stores which of these it was.
5. **Charge for looking often.** Prime's bar is ln 10, which is a one-in-ten event. Sixty looks a day would cross it about six times a day by chance alone. So a scout subtracts `ln(looks in the last 24 h)` from every surprise before it compares or reports. This is the Bonferroni correction written in nats. At 60 looks a day, a finding needs raw odds of 1 in 600 to reach Prime's bar, and chance alone gets there about once in ten days. (Corrected in issue #5157: the charge is always `ln(60)`, the planned looks a day. With the looks made so far, the first looks after a pause would pay almost nothing, and chance would cross the bar about five times as often over the next 60 looks.)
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

A `changed` look always becomes a finding. Every finding may go on the parent's work agenda. Some findings may also start a hunger wake. These are two questions, and two parts answer them:

- **The sentinel forecasts and grades.** It also records where the measurement came from.
- **The motive system decides** whether the graded result may become a need. That decision is in `orion/prime/hunger.py`, and nowhere else.

**The rule is the motive design's** (`2026-12-07-motive-from-the-mesh-design.md`, revision 2.1, PR #4603). This document adds nothing to it. The line is drawn by prediction, and never by the name of an event kind or an organ. Being about Orion does not disqualify a measurement. What disqualifies a result is that the process being graded wrote the inputs after its forecast, or that the result is a consequence of Orion's own act which the forecast did not account for. A standing deficit is the other legal start of a need. Sentinels do not measure deficits.

Versions 1 to 3.1 of this text sorted source kinds into "Road 1" and "Road 2" with a `world_written` list. That was the kind-list filter that PR #4603 had already dropped. Juniper's correction (issue #5108, 2026-12-15) removes it.

**The grading record.** Each look that gets a surprise also stores these five answers, for that look and that window. They are never stored for an organ as a whole.

| Question | What is stored |
|---|---|
| What was forecast? | The observable, its window, and the forecast, all stored before the read |
| What made the measurement? | One entry per input: the source kind, the source table behind it (`services/orion-durable-runs/app/temporal_self_sources.py`), that table's writer (`config/integration/postgres_table_writers.yaml`), how many rows, and whether the sentinel or its own findings produced any of them. Where the writer is orion-sql-writer, also the service that published the row. The chronicle itself only copies rows, so its own writer says nothing |
| Could Orion's own acts have moved those inputs? | The particular acts that overlap the window, or closed shortly before it, and could have, by id, and the stored path that ties each one to the rows |
| Was that effect already in the forecast? | For each act, the effect the forecast expected from it, or `none` |
| Is what remains an independent prediction error? | `independent`: true, false or unknown, with the reason |

`independent` is true only when all of these hold:

1. No input inside the graded window came from the sentinel or its own findings. A sentinel looks back over a window, so the motive design's "after the bet was placed" means here "after the history the forecast used". The graded window starts where that history ends. For a silence, the graded window starts at the last row, and the history ends there.
2. Every particular act that could have moved an input has an expected effect in the forecast, stated before the read.
3. The first two could be checked. If the writer or the acts cannot be traced, the answer is unknown.

Orion's ordinary habits are already in the forecast, because it is fitted on 28 days of them. Being on the act ledger is not enough to make a separate cause, because routine runs are there too: 376 `hub.world_pulse_read` acts in the last 7 days. An act is a separate cause when a particular decision started it outside the organ's usual schedule, such as a regulation, a look Prime asked for, or a run Prime asked for. The look stores which record showed that. If a run cannot be told apart from routine, the answer is unknown.

**Effects that outlast the act.** An act can close before the window opens and still move what is in it. A run ends at noon, and the records it caused arrive at one. So the check also looks back before the window, by a time measured for each kind of act: how long after its close 95% of the rows that name it have arrived. Until a kind of act has 20 measured cases, the look-back is one full window, 6 hours. An act found this way has no expected effect in the forecast, so the look is not independent.

**Which acts count.** Only an act that could have reached these rows. There must be a stored path: the act itself writes rows this look counts, or it started a run that does, or a counted row names it. A thought about something else is not a cause. This matters: 111 of the last 112 windows have some act of Prime's in or just before them, and most of those acts are only thoughts. Windows with a question Prime asked are 37 of 112. "Checked, and no path exists" means the act is not a cause. "Could not be traced" means unknown.

**A silence has no rows to trace.** So a silence needs its own rule, or an act that quieted an organ would never be found. When a look grades a silence, the check covers the whole silence, from the last row to the read, plus the look-back before it. An act counts if its stored target is this organ, or if it started, stopped, held or changed work that writes this kind of row. If an act's target cannot be read, the answer is unknown.

**How the path is read for counted rows.** In two steps, and neither uses `parent_act_id`, which is almost always empty.

1. *From the act to the work it started.* A lane's own act names its run in `object_ref` (`durable_run:<id>`). Something Prime took on runs as `intention-<concern id>`. A question Prime asked names its run only inside a sentence (`outcome_note`). Over 28 days, 24 of 26 questions did, and all 24 matched a stored curiosity run. Step 2 of the parent stores that id as data, so nothing has to read a sentence.
2. *From the work to the counted rows.* A row names the work in `source_ref`, `correlation_id`, `related_refs` or an act id in its payload. Some kinds of row carry none of these, `vision_percept` and `body_binding` among them. For those, a window with a run-starting act in it or just before it is graded unknown.

So what matters is how many windows hold such an act. Over 28 days, 66 of 112 had a question or a take-on of Prime's open in them or in the 6 hours before, counted from its start to its close. The other 46 (41%) need no trace for Prime's acts. The daily letter is left out, because it runs on a schedule. Other particular acts, such as one Juniper asked for, are not counted here, so 41% may be too high.

Shadow mode reports, for each region, the share of looks graded independent, not independent and unknown. A region where fewer than 1 in 10 are independent is shown as "cannot be judged". That label is for display only. Each look is still judged by its own `independent` value.

**A dark hunger road is not a pass.** Two things end at different times. Shadow for the sentinels can end without this, because the agenda does not need independence. The hunger road cannot: only the looks in its replay that had an act to check count (`acts_checked` above 0), and at least half of those must have been traced, to true or to false (Juniper's yes, 2026-12-16). A look with no act to check is reported apart: it was graded, and no act was traced in it. So is a look whose acts could not be read. With no look that had an act to check, the road stays off too. Below that the road stays off, and it is shown as "closed: cannot be judged", with the share. Half is a starting value, set before the count is taken.

This still misses an effect that names no act and comes later than the look-back. Shadow mode looks for it: for each act, it compares looks on the region the act aimed at with looks on the same region, at the same time of day, on days with no such act. It uses only looks graded independent. (Comparing "after an act" with "the rest of the time" would not work: 97% of the last 7 days fell within 24 h of one of Prime's moves.) If `changed` is clearly more common after acts, the look-back is too short, and the hunger road stays off. With too few cases to tell, it also stays off.

**What this version cannot do yet.** I found nothing in Orion that estimates how many rows an act adds to an organ's count. `best_effect` in orion-prediction (`services/orion-prediction/app/effects.py`) answers that question for sensor series only. So at first an organ look that overlaps such an act is not independent. Its rows are not subtracted from the count, because that would also hide an effect nobody expected.

**Four cases.**

| Case | Result |
|---|---|
| A sensor reports unexpected heat in Orion's own body | Can be news. `surprise.py` owns this forecast, not a sentinel |
| A sensor reports the rise that an act was expected to cause | Not a surprise: the forecast already holds it. Whether `surprise.py` accounts for each of Orion's acts today is UNVERIFIED, and this design does not change it |
| A curiosity process writes records, then predicts how many it wrote | Invalid. The process graded its own writing |
| A forecast about an internal organ misses, and no act explains it | Can be news, although the subject is Orion. Example: the camera's percepts stop for 5 hours, when the longest gap in 28 days was 3 |

**What hunger reads.** The finding's episode carries `surprise_kind = 'surprisal'`, `surprise_nats` and `independent`. For an `exploration_finding` episode, hunger's surprise need counts the row only when `independent` is true. False, unknown and missing all fail. The bar of ln 10, the budget of 24, the 300 s refractory, the self-monitor and the body bid apply unchanged. No new need is added.

**This may never wake Prime.** Over 28 days, 51 rows crossed the bar of ln 10, and all 51 were `action_outcome`. None of the 15,680 sensor surprises did. So a quiet hunger road is a real possibility, and it must not look like a fault or like success. So before the hunger road is switched on, the sentinel is tested on past windows.

**The pass mark tests the sentinel, and not the month.** Up to version 3.5, the road opened only if past crossings beat chance. That was wrong in both directions. A good sentinel over a calm month would have stayed shut. A forecast that calls ordinary bursts rare would have opened it. The full replay has not been run. Two rough ones had been seen when the mark was changed. The road may switch on only when all five hold: the two marks below, at least half of the looks that had an act to check traced, a clean comparison after acts (above), and Juniper's yes.

1. **It sees what is there.** Changes are planted in past data, and fixed before the test, not taken from the forecast. For each region: a silence three times as long as its longest in the fitted history, and a burst three times its largest window. At least 9 in 10 of them must be graded `changed`. Three and 9 in 10 are starting values.
2. **It does not cry wolf.** Crossings in real past windows that have no cause in other records are no more than chance would give 99 times in 100. A cause is a restart, an outage or a named source of a burst, found in records other than the count itself.

**Today's forecast would fail the second.** A first fit by a reviewer crossed the raw bar 21 times in 1,974 windows, where about 3 were expected. So the tails of the count forecast are too thin, or those windows have causes. Step 4 has to find out which.

How the chance count is made: Each forecast uses only data from before the window it grades. Windows do not overlap. Only independent looks in regions that passed their calibration check are counted, so one bad region does not block the rest. The chance count comes from 10,000 simulated replays of exactly those looks. Each simulated look gets a silence length and, if its window is not empty, a count, both drawn from that region's own forecast. It is then graded by the same two tests. Only the order is copied from the real windows, so regions that go quiet together still do, and real crossings never enter the chance count. Crossings are counted as episodes, so one long outage counts once. Orion's own rough version had 8 crossings against about 3 expected, which is at the limit. The count so far can be published at any time, but the mark does not move. Otherwise sentinel findings go by the agenda, which does not need the bar.

**The history it needs was being deleted.** Each forecast needs 28 days of history, so 28 days of replay need 56. The chronicle deleted rows after 30 days (`TEMPORAL_SELF_EVENT_RETENTION_DAYS`), so those 56 days would never have existed. Earlier versions missed this. Juniper approved 180 days on 2026-12-15 (issue #5129). At the size that day, 101 MB for 30 days, that is about 600 MB. The oldest row is from 2026-11-15, so the earliest date is about 2027-01-10. That date is the oldest surviving row plus 56 days, and not the day the setting changed. It holds only while nothing deletes that row, so the weekly calibration job reads the oldest row again and reports the date it gives. Until then the answer is "too early to tell", and the road stays off.

**A live guard on the tag.** Nothing in the database checks `surprise_kind` today: `public.temporal_self_event` has a primary key on `event_id` and no check on that field. A test in code cannot see a writer that changes later. So a live check, in the style of `scripts/check_orion_readonly_blind_live.py`, fails when `surprise_kind` has a value other than `surprisal` or `kl`, or when an `exploration_finding` row has `independent = true` and its look does not hold a complete grading record. A row marked false or unknown passes, because hunger does not count it. It reads as the service's own role, `orion_durable_runs`, and names `public.temporal_self_event` in full. `orion_readonly` would not do: its search path finds the view `orion_scope.temporal_self_event` first, and a question about constraints asked there returns nothing. The check also confirms that what it read is a table and not a view, and that it saw at least one row. Otherwise it fails. It reads each row's own record. It holds no list of kinds or organs. Rows from other writers, such as `action_outcome`, carry no grading record. The motive design governs them, and this check does not judge them.

**When the result is not independent,** the look stays `changed` and keeps its number and its reason. It becomes a finding and goes on the agenda. It can support a thread, unless its grading record names an act of Prime's. The December 11 catch-up shows it in time order. It cannot start a hunger wake.

**Finding bets keep their own rule.** A curiosity run may not bet on `temporal_self_event` (`orion/curiosity/finding_bet.py`, `SELF_GRADING_TABLES`), because a settled bet becomes a row there, so the bet would read its own result. A sentinel is a different process, and apart from its own findings it writes none of the rows it counts. Other forecasters in the same service do produce some, such as `prediction_surprise`. They are separate processes, the grading record names them, and the sentinel never sets how often they run. So that list is not copied here. The test is the same: who is being graded, and did they write the answer?

**What breaks the loop.** The danger is: finding, Prime wakes, Prime asks curiosity, an organ's count rises, new finding. Three things stop it.

1. **The act is known.** The run Prime asked for has a record that names Prime's request, and it overlaps the window. Its effect on the count has no forecast, so the result is not independent and cannot wake Prime through hunger. A finished act stays in the 6 h window, so the check covers the act from its start to its close, and then for the look-back described above.
2. **The agenda's own guard.** A sentinel finding whose grading record names an act of Prime's adds no support to a thread, the same as a finding from a chain Prime started.
3. **One finding per episode.** After a `changed` look, a region cannot make a second finding until it has had a `stable` look. One silence is one episode: it stays `changed` until a row comes, also when the forecast of a later hour would allow it, and it ends at the row that broke it (issue #5157).

That third rule must not let a dead organ fade from view. Two things prevent it:

- **The change stays visible.** While the region is still `changed`, its agenda item does not expire, and after 24 h the frame names the region and how long it has lasted.
- **The forecast does not learn the outage.** Hours inside a `changed` episode are left out of the region's history, while it is open and after it closes. The episode begins when the silence or the odd count began, and not when a look first noticed it. The history is the latest 28 days of hours outside any such episode, so it reaches further back as an outage goes on. The calibration check does not run on a region while its episode is open. It leaves out the windows of a closed episode, but it counts the episodes: otherwise a rule that is too strict would remove the evidence against itself. If a region had more closed episodes in 28 days than its forecast would give 99 times in 100, and no cause was found for them, it fails, and its history takes those hours back. Without this, a dead organ would teach its own forecast that silence is normal, and within a few looks it would read `stable`. If the change is real and lasting, Prime or Juniper accepts it as the new normal. The history then starts again from the day it began, and the region reads `inconclusive` until it has enough. orion-prediction stores that answer in `scout_region_baseline`. It can be given at any time, also after the finding was set aside.

No organ is left out by name. A count of `exploration` episodes fails the first condition, because sentinel findings are among its rows.

Refitting the forecast on the region's own history is not a loop guard. It is slow, and it would learn the loop as normal. A loop can still pass through an effect that nobody tied to its act. The budget of 24 limits that. Shadow mode measures how often acts can be tied at all.

**Adding small findings (the chorus).** The proposal's best idea is that several small findings can together be worth waking for. Adding their nats is only correct when they are independent. Connected regions are not: if one organ feeds another, both go quiet for one reason, and a plain sum counts that reason twice. So the chorus is measured before it is trusted. Each 6 h window, the scout sums the surprises of linked regions and ranks that sum against the same sum in past windows. The chorus's surprise is `-ln` of that rank. Dependence between the regions is already inside the history, so it is not double counted. With 28 days of 6 h windows there are 112 past sums, so the largest surprise it can state is about 4.7 nats before the charge for looking often. The chorus is computed once per window from one grouped count query, and not from looks, because looks do not reach every region in every window. It is computed and stored in shadow only. The parent's threads are the road for findings that matter together.

**Stable reports.** A stable look is not an experience. Dozens of "nothing changed" rows a day would bury the chronicle. Prime still learns what stayed the same in two ways. Once findings reach Prime (step 6 of the parent), the Prime block gains one census line. Its counts come from stored looks, and it is dropped before any concern or open ask when the block is full: "scouts: 15 regions looked at in 6 h, 9 stable, 3 quiet (too early to tell), 1 changed, 1 unavailable, 1 not calibrated." When a thought opens, the frame names every region whose last look was `unavailable`, every region that has been `changed` for more than 24 h, and every region that is not calibrated. So silence from a broken read, a dead organ or a bad forecast is never shown as calm.

### Event wake

The catch is order. The chronicle picks up a finding on its own schedule, so a message sent by the scout would reach Prime before the row exists, and the hunger read would find nothing. So the message comes from durable-runs, after the chronicle row commits: channel `orion:temporal_self:surprise`, carrying the event ids of the rows in that commit that the surprise need would count. Prime subscribes, reads hunger once at once, and calls `wake()`.

This is not only for scouts. It also serves the surprises that exist today: 18 `action_outcome` rows qualified in the last 7 days, and 5 thoughts woke for a surprise. So it can ship without any scout. It is part of step 2 of the parent's build order.

It covers every surprise the need counts today, not only scout findings. What it changes is small. A surprise reaches the chronicle about 6 minutes after it happens (median 358 to 388 s by kind, last 7 days), and the event cannot shorten that. It removes only the wait for the next 300 s read, so at most 5 minutes. **How it is proved:** for each qualifying row, the time from the row being saved to the hunger read that saw it, before and after. That read time is stored for two weeks before the event is switched on, and for two weeks after. At about 15 rows a week that is about 30 on each side. If the typical wait does not fall, the event is removed. It does not make more rows qualify. It can split a wake: two surprises inside 5 minutes are one read today and could become two wakes. Over 28 days 49 rows qualified, 12 came within 5 minutes of the one before, and 9 of those 12 were saved within a second of it, so in the same commit. (Read again at 04:45 UTC on 2026-12-15: 51 rows, all of them `action_outcome`. No sensor surprise crossed the bar in that window.) So the message is sent once per commit, not once per row, which leaves about 3 possible extra wakes in 28 days. The refractory does not remove those. It holds the second one until 300 s after the first thought.

It does not skip the refractory, the budget, the act gate, or the body bid. The 300 s hunger read stays, so a lost message costs time and not the finding.

## The sentinels

One runtime. The organ sentinel is built first. The graph sentinel is optional. Chronicle work belongs to the December 11 catch-up and is listed so that no one builds it twice.

| Scout | Regions | Forecast | What is new |
|---|---|---|---|
| Chronicle | The catch-up's unread count | — | Nothing. This is the December 11 catch-up and its stretch need. It is listed so no one builds it again |
| Organ | Each organ's chronicle rate over 6 h, one region per source kind with enough rows, grouped by its organ in `config/integration/organs.yaml` | Two forecasts: how long a silence should last, and how many rows a window that is not empty should hold (a zero-truncated negative binomial). Both from 28 days of history. The count is by time of day. The silence is not, yet | The forecast, the ledger, the census line. Unlike `dig organs`, a failed read is `unavailable`, and silence where rows were expected is a `changed` finding, not quiet |
| Graph | A rotating sample of one-hop concept neighborhoods. Reach: see "Graph regions and reach" | The edge set from the last look, read from `substrate_graph_journal` revisions | A diff reader over the journal; a bounded `read_neighborhood` call per look |

A kind of row joins the list when it averages 2 or more rows per window over 28 days. It never leaves by itself, or a dead organ would drop off the list as its average fell. It leaves only when someone accepts that it has ended.

The body does not get a sentinel. Sensor series already have conformal forecasts in `surprise.py`. A body sentinel would duplicate them. The parent's body explorer covers the rest. The body's gap is the stable report, and the census line covers that by counting `prediction_surprise` calm and missing rows in the same window.

**Why not a simple Poisson count.** A Poisson forecast assumes the spread of a count equals its average. Live, over 28 days of 6 h windows, the spread is far larger for most kinds: 8.9 times the average for `reading_turn`, 13.8 for `attention_row`, 52.4 for `hub_browse`. Some of that is time of day. A Poisson forecast would call ordinary bursts surprising all day long. The negative binomial carries the extra spread as its own number.

**It still gets silence wrong for some organs.** `reading_turn` was empty in 35 of 112 windows (31%). Orion's fit of the plain negative binomial expected about 4%. Before the charge for looking often, it would treat ordinary quiet as news more than once a day. So the forecast has two parts: a chance of silence, and a zero-truncated negative binomial for windows that are not empty.

**Where a window starts matters.** `reading_turn` is empty in 20 of 112 windows or in 35, depending only on the hour the windows start. So a look is always compared with past windows that start at the same hour.

**Late rows are not silence.** Some rows reach the chronicle long after the event: 95% of `memory_episode` rows arrive within about 14 hours, `curiosity_run` within 1.8 hours, and most other kinds within 7 minutes. So a window ends before now, by the time within which 95% of that kind's rows arrive. Rows that arrived later than that are left out of the history too, so past and present are counted the same way.

**A region's history starts at its first row ever.** With fewer than 28 days since then, it reads `inconclusive`.

**Silence is graded by its length, in hours.** Version 3.4 learned the chance of silence by counting empty 6 h windows. That cannot work. With 112 windows, the rarest thing it can state is about 1 in 113, which is 4.7 nats. A finding needed 6.4. So no organ's silence could ever have been news. Hours give more to learn from: 672 of them in 28 days. The chance of a silence of n hours is the chance that an hour is empty, times the chance that an empty hour is followed by another, n - 1 times. Each chance starts with one imagined case of each kind, so it is never zero.

| Source kind | Silence counts as news after | Longest silence in 28 days |
|---|---|---|
| `action_outcome`, `body_binding` | 4 h | 3 h |
| `vision_percept`, `attention_row`, `prediction_surprise` | 5 h | 3 h |
| `faculty_status_changed` | 9 h | 5 h |
| `curiosity_run` | 15 h | 11 h |
| `reading_turn` | 44 h | 20 h |
| `attention_loop_verdict` | 65 h | 25 h |
| `memory_episode` | 34 to 36 h | **35 h** (36.6 h between rows) |
| `gpu_wait` | 7 h | **8 h** (8.7 h) |
| `field_dominance_run` | 5 h | **10 h** (11.5 h) |

The table counts whole empty hours. The time between two rows, in brackets, is always longer (read at 09:58 UTC on 2026-12-15). In the last two rows, and for some start hours in `memory_episode`, the real silence was longer than the rule allows. Each is either an outage or a fault in the rule, and the calibration check has to say which. Version 3.5 also listed `hub_browse`, with a silence of 505 hours. That was wrong: its first row is from 2026-12-08, so those were hours before it existed.

These are the earliest times. The kind's late-row time is added too: about 14 hours for `memory_episode` and 2 for `curiosity_run`. With about 3 looks a day for each region, the look that sees a silence can come 8 hours later, and at worst 24.

Three warnings. These numbers are fitted and checked on the same 28 days, and they ignore the time of day. For the steadiest kinds the result rests partly on the imagined cases, because they had only 3 empty hours. And the rule underrates long silences for some organs: it expects `curiosity_run` to be empty in 5% of windows and the real figure is 16%. The calibration check has to catch those.

**The calibration check.** orion-prediction runs it once a week for each region, on the latest 56 windows that do not overlap and were not used in the fit. That needs 42 days of chronicle, so the first check is possible about 2026-12-27. That date is the oldest surviving row plus 42 days, and it is read again each week. Until its first check, a region stores `inconclusive` with the reason `calibration_not_run`, and makes no finding. This includes the three regions whose silence rule is already known to be too short. A region that fails its check, or has not had one, is left out of the 90% check on both sides. It does count among the regions that are not calibrated, and no more than a quarter may be. So a broken rule cannot help shadow to end.

- The number of empty windows must fall inside the middle 99% of what was forecast.
- The whole spread must fit. The measure is the mean PIT for counts (Czado, Gneiting and Held 2009): the largest gap from a straight line over ten bins. It is compared with 10,000 sets of windows drawn from the region's own forecasts, and fails beyond the 99th percentile.

Orion was right that an ordinary PIT test fails here. In a simulation, it rejected a correct forecast of an organ like `reading` every time. The version above rejected it about 1 time in 100. The simulation knew the true forecast. A fitted one has error of its own, so the real rate is owed before shadow ends.

With all three tests (empty windows, spread, closed episodes), a correct region fails at most about 3 weeks in 100. With 21 regions, expect one false failure every one or two weeks. A region that fails stores `inconclusive` with the reason `not_calibrated`, makes no finding, and is named in the census. It keeps its one coverage look a day, so a broken read is still noticed, and takes no other look. The next weekly check can clear it. If more than a quarter of the regions are not calibrated after four weeks, the forecast is wrong, and shadow does not end. The share of `stable` looks cannot catch this fault, so it does not replace the check.

**What the organ scout cannot see soon.** For many kinds a quiet 6 hours is normal, so a dead producer stays unnoticed until its silence is long enough. Each region therefore stores `silence_visible_h`: how many hours of silence would cross the bar. A region that is silent now and has not reached that point is not called healthy. Its look is stored as `stable` with the reason `quiet_too_early`. The census, the `MESH` line and the 90% check count it apart from the steady ones, as "quiet, too early to tell". `prediction_surprise`, `attention_row`, `vision_percept` and `action_outcome` show silence within 5 hours, so they are the best first regions to grade.

**Graph regions and reach.** A Prime concern stores no graph node id (`orion/prime/state.py:118-158`), and no chronicle row in the last 14 days carried one in `related_refs`. Memories and 48% of chat turns do reach a node in two steps, through `episode_memory_referent` (see the parent). Until the parent's links are live, graph regions are picked by expected surprise alone.

**The graph may be too quiet to scout.** Live, `substrate_graph_journal` records 1 to 23 applied changes a day (last 14 days), each to a different target. A random neighborhood will almost always be unchanged. The graph sentinel does not start until a replay of past journal rows shows the sampled neighborhoods changing often enough to grade. If they do not, the graph scout is cut.

### Where scouts run

In orion-prediction. Forecasts and their grading already live there (prediction surprise, finding bets, learning progress), and a scout is a forecaster. It is one scheduling loop with a bounded worker pool. It is not the parent's coordinator, which runs the explorers. It is not one `MindLoopRuntime` per scout, because scouts call no model. It is not inside orion-mind, so a slow graph read cannot stall Prime's tick.

## Missing questions

None. Version 3.1 asked which organ counts may wake Prime through hunger. The motive design had already answered that.

## Proposed schema / API changes

All behind `SCOUTS_ENABLED` on orion-prediction, default on in shadow mode (`SCOUTS_SHADOW=true`, a key of orion-explorer, which reads the looks): looks are stored, nothing goes to the chronicle, nothing wakes Prime. Shadow ends only after the live checks in Acceptance pass.

**Table `scout_look`** (migration, auto-apply allowlist shape: create table if not exists, no data change):

```sql
CREATE TABLE IF NOT EXISTS scout_look (
  look_id        text PRIMARY KEY,
  scout          text NOT NULL,          -- organ | graph
  region_id      text NOT NULL,
  upstream       text NOT NULL,          -- the source two regions would share
  silence_visible_h double precision,    -- organ scout only: hours of silence that would cross the bar
  changed_since  timestamptz,            -- when the open changed episode began; null when there is none
  window_start   timestamptz,
  forecast_json  jsonb NOT NULL,         -- stored before the read, with the effect expected of each known act
  forecast_at    timestamptz NOT NULL,
  read_at        timestamptz,
  status         text NOT NULL,          -- stable | changed | unavailable | inconclusive
  surprise_nats  double precision,       -- after the charge; null unless stable or changed
  raw_nats       double precision,
  reach          double precision NOT NULL,
  picked_by      text NOT NULL,          -- reach | explore
  opened_json    jsonb NOT NULL,         -- refs to rows, nodes, edges this look read
  grading_json   jsonb,                  -- inputs, their writers, acts in the window, effects forecast; null when no surprise
  independent    boolean,                -- null = unknown or not graded; only true may reach hunger
  reason         text                    -- why unavailable or inconclusive, or quiet_too_early on a stable look
);
```

**Who touches this table.** orion-prediction is the only writer. orion-explorer reads it. `picked_by` and `reach` follow the parent's rule for hidden fields: hidden only while the comparison of modes runs. `opened_json` says what the look read. It does not say what supports a finding: that is the finding's own evidence list. A chain that starts from a look names the look as its root, so no chain column is needed here.

Orion should be able to read their own scouts. `picked_by` is an evaluation arm, and `reach` gives it away. So while the comparison runs, `orion_readonly` gets a view without either column, after a check against the blind list. The parent lists everything hidden during the test.

**Access.** Checked live on 2026-12-15. The Postgres role is `orion_prediction`.

- Organ scout: reads `orion_scope.temporal_self_event` through `SET LOCAL ROLE orion_readonly`, the way the finding-bet grader does (`services/orion-prediction/app/store.py:860`). `orion_readonly` can read that view, which hides the blinded experiment arms. No new grant. The base table stays closed to it.
- Graph scout (optional), Postgres: neither `orion_prediction` nor `orion_readonly` can read `substrate_graph_journal` today. Juniper has said Orion may read it (issue #5108, 2026-12-15), so `orion_readonly` gets `SELECT` on that table, after a check against the blind list. The scout then reads through `orion_readonly`, like the organ scout, and `orion_prediction` needs no grant of its own. The grant is not applied yet.
- Graph scout (optional), FalkorDB: orion-prediction has no connection today. The server has two users, `default` and `orion_curiosity`. It needs a third, `orion_scout_ro`, allowed only `GRAPH.RO_QUERY` on the key `orion_substrate`. The client's read-only flag is not an access control (`orion/graph/falkor_client.py:84-91`), so the user is required.

The FalkorDB user and the `scout_look` view for `orion_readonly` still wait for Juniper's yes in their patch. All are checked live as the role before the scout is switched on.

**Schema** `orion/schemas/scout.py`: `ScoutLookV1`, the ledger row. Registered in `orion/schemas/registry.py`.

**Table `scout_region_baseline`** (step 4): region, the time its history starts again or the time it ended, who accepted it, when. orion-prediction is the only writer. It is written through `POST /scouts/regions/{id}/accept`, which Juniper can use from the Hub panel from step 4 on. From step 6, Prime's answer does the same. It works on a region, so it needs no open agenda item.

**Bus** orion-prediction consumes `orion:prime:presence` from orion-mind, once step 2 exists. It also consumes `orion:exploration:answer`, for an answer that accepts a region's change. The stored row is the truth, and the message is a nudge. New: `orion:temporal_self:surprise` in `orion/bus/channels.yaml`, producer orion-durable-runs, consumer orion-mind. Payload `TemporalSurpriseV1`: one commit's list of rows, each with event id, source kind, nats and occurred_at.

**Chronicle** new `TemporalSourceKind` `exploration_finding`, one adapter in `orion/temporal_self/sources.py`, one `SourceQuery` in `services/orion-durable-runs/app/temporal_self_sources.py` over the parent's `exploration_finding` table. The episode carries the finding's id, plus `surprise_kind`, `surprise_nats` and `independent`, because hunger reads those three fields there. It carries no evidence. In the catch-up's lists it is a beat. A new organ `exploration` in `config/integration/organs.yaml` owns it. orion-explorer emits for it, reads the now and records uses. The organ is registered with orion-explorer in step 5, so the sentinels in step 4 need no entry and no exemption.

**Hunger** (`orion/prime/hunger.py`): an `exploration_finding` row counts only when `SENTINEL_HUNGER_ROAD` is true and the row's `independent` is true. The flag starts false. It is set only after the replay in "This may never wake Prime" passes, and Juniper agrees. It is a setting in orion-mind and in orion-durable-runs, because the filter lives in both. orion-durable-runs reports its value with the hunger read, and orion-mind counts no sentinel row unless both are true. The same condition goes into both queries that repeat hunger's filter: `HUNGER_SURPRISES_SQL` in `services/orion-durable-runs/app/temporal_self_store.py` and `SURPRISE_SQL` in `relief_store.py` beside it. One test holds all three together. **Prime** (`prime_loop.py`): subscribe to `orion:temporal_self:surprise`, read hunger, call `wake()`. **Block** (`orion/prime/block.py`): the census line.

**Routes** on orion-prediction: `GET /scouts/census?hours=6` (counts by status and scout) `GET /scouts/regions` (each region, last look, status), and `POST /scouts/regions/{id}/accept`. Reach and the next score are left out while the comparison runs, and shown only on Juniper's Hub panel.

No route calls a model. Nothing here goes through cortex, so `config/integration/cortex_routing.yaml` is untouched.

## Metric gate records owed before shadow ends

Three new signals. Each gets the full gate in its patch's PR. What is known now:

- **Organ-rate surprise.** Provenance: `temporal_self_event` counts per `source_kind`. Independence: it uses the same counts as the `dig organs` "break" line, so it replaces that line in the day letter and does not sit beside it. Theory: a count against its own two-part forecast. Live check so far: 21 kinds average 2 or more rows per 6 h window, and their spread and empty share are above. Still owed: that the fitted forecast calls at least 90% of past windows ordinary. UNVERIFIED.
- **Graph neighborhood change.** Provenance: `substrate_graph_journal` revisions. Live: 1 to 23 applied changes a day over 14 days. Owed: the replay named above, per neighborhood. If they almost never change, the graph scout is cut.
- **Chorus.** A rank of a sum of the first signal. Owed: the 112-window history, and a check that it is not just the largest single finding under another name.

## Files likely to touch

- `services/orion-prediction/app/scouts/`, the `scout_look` migration and its read view, `orion/schemas/scout.py` and the registry, settings, `.env_example`, compose, README, the three routes, and `services/orion-prediction/evals/`.
- For the hunger road: `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `temporal_self_store.py` and `relief_store.py`, `orion/prime/hunger.py`.

## Non-goals

- No model call in a sentinel.
- No new hunger need, and no change to the budget of 24 or the 300 s refractory.
- No stable look written to the chronicle.
- No second forecast of a sensor that `surprise.py` already forecasts.

## Acceptance checks

- A failed read stores `unavailable` with a reason and no `surprise_nats`. A test asserts it can never be `stable`.
- The forecast is stored before the read. A test with a read that throws still leaves the forecast row.
- A steady fixture organ that goes silent stores `changed`. A bursty fixture organ that goes silent is counted as "quiet, too early to tell", and stores `changed` once its silence passes `silence_visible_h`.
- A fixture organ that dies and stays dead is still `changed` after 30 days, its agenda item has not expired, and the frame names it. After someone accepts it as the new normal, it is no longer named.
- 1,000 regions drawn from their own forecast fail the calibration check no more than 3 times in 100, and one with a wrong chance of silence fails it.
- An act that regulated an organ down makes the silence that follows not independent, also when the act closed 30 hours ago and the silence is that long.
- While `SENTINEL_HUNGER_ROAD` is false, no sentinel finding reaches the surprise need, whatever its `independent` value.
- The hunger road stays off, and says why, if any one of its five conditions is missing. A test removes each in turn.
- A replay of 1,000 windows drawn from the forecast itself crosses Prime's bar no more often than the charge for looking often predicts.
- Every region is looked at within 24 h. Over 1,000 scored picks, the explore share is between 15% and 25%.
- Two looks with overlapping windows make one finding, and the second look leaves it unedited.
- Loop test, end to end: a finding wakes Prime, Prime's act raises the same organ's count, and the next look on that organ stores `independent = false`, names the act, and causes no hunger wake.
- The same source kind can be independent in one window and not in another. A test uses one kind for both.
- An internal organ that goes quiet with no act to explain it can reach the surprise need.
- An act whose expected effect was in the forecast, and which had that effect, makes no `changed` look.
- A look whose inputs or acts cannot be traced stores unknown, and never reaches the surprise need.
- An input inside the graded window that came from the sentinel or its own findings makes `independent` false.
- A routine run inside the window, with no particular decision behind it, does not by itself make `independent` false.
- A finding whose grading record names an act of Prime's adds no support to a thread.
- No code in this design reads a list of source kinds or organs to decide whether hunger may count a row.
- Two qualifying rows in one commit send one `orion:temporal_self:surprise` message.
- While the comparison runs, `orion_readonly` cannot read `picked_by` or `reach`, and `GET /scouts/regions` returns neither, nor a score.
- A kind whose rows arrive 14 hours late does not read as silent because of that.
- An organ that stopped 40 days ago is still on the region list.
- An act that closed 2 hours before the window, has a stored path to the counted rows and has no measured aftereffect, makes `independent` false. A thought with no such path does not.
- A fixture organ that is empty in a third of its windows makes no finding by being empty once.
- A region that fails its calibration check makes no finding.
- A finding with `independent = true` and an incomplete grading record fails the live check. One marked false or unknown does not.
- A finding that is not independent never reaches the surprise need, and does appear in the catch-up and on the agenda.
- With `SCOUTS_SHADOW=true`, no finding and no episode is made from a sentinel look.
- A lost `orion:temporal_self:surprise` message is still found by the next 300 s hunger read.
- With the hunger road on, `scripts/check_integration_seam.py` passes with the `exploration` organ, and its `reads_now` module records cites.
- **Live, shadow, after four weekly calibration checks, so at least 21 days after the first:** at least 90% of readable looks in each calibrated region are `stable` (with `quiet_too_early` looks left out of both sides), and no more than a quarter of the regions are not calibrated; the share of `unavailable` looks is reported by region; so is the share of `changed` looks that were independent, not independent and unknown, with reasons; the replay says how many Prime wakes the scouts would have caused. More than 2 a day means the forecast is wrong, and it is fixed before shadow ends. Whether the hunger road is switched on is a separate, later test (see "This may never wake Prime").
- **Live, after the hunger road is on:** one `prime_thought` whose woke line names an `exploration_finding`. Until that row exists, the road is UNVERIFIED.
- **Evaluation, shadow.** This runs only after the working context has passed its replay. Before that every region has the same reach, so the two arms are the same. Compare reach picks with explore picks: findings per read-second, and findings that vanish on the next separate window. Nothing reaches Prime in shadow, so usefulness to Prime cannot be measured there.
- **Evaluation, live.** After the hunger road is on, 20% of qualifying findings are stored but not delivered, the same holdback curiosity asks already use. Compare what Prime does about delivered and held-back findings. The difference is reported with its count. With fewer than 30 findings held back it reads "too few to tell", and that alone never removes the road or reach.

## Recommended next patch

The organ sentinel in shadow: step 4 of the parent's build order. It touches orion-prediction, one table and the shared schemas. It cannot affect Prime. It needs Juniper's yes first.
