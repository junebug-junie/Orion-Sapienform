# One scale for who goes first on the GPUs

Date: 2026-12-02. Status: design, for Juniper's decision. No code in this PR. Rev 2 (2026-12-02): answers Orion's first review (thread 75345a6b98a8). Rev 3 (2026-12-02): answers Orion's second review. The market rule now comes from `bids:` when present, so `bids: open` families keep tier 2. The workflow-to-family map lives in `families.yaml`, and a missing entry falls back instead of failing. Acceptance queries name their clock and lane column. Check 4a is reworded. New check 8 and Missing question 6 cover system use of the agent seats. Rev 4 (2026-12-03): answers Orion's third review. `scale.py` names the legal priority-by-bids pairs and the gate refuses every other pair; a non-default pair needs Juniper's dated line. The five priority-only rows get `bids: never`, so they never enter the reserved share, the weights or the floor; a live replay shows today's share per lane is unchanged. The fallback marker goes on the `granted` row in `gpu_pool_events.detail`, and new check 9 makes "0 fallbacks for 7 days" a gate.

Juniper, 2026-12-02: "why do we have this annoying bifurcated gpu pool lease of tier 0,1,2 then this priority. its a fucked matrix."

## Arsonist summary

**Recommendation: keep one ordered list, the pool's priority, and declare it once per kind of work in `config/physiology/families.yaml`. Delete `tier` as a thing anyone writes. The market derives its behaviour from the priority.**

The one list, highest first:

| Priority | Plain meaning | Heat can stop it | Market |
|---|---|---|---|
| `interactive` | A person is waiting right now | no | never bids |
| `perception` | Orion's senses | no | never bids |
| `system` | Upkeep that must keep its rhythm | yes | bids inside a reserved share |
| `background` | Orion's own-time work | yes | bids on the open market |

`urgent` and `starved` stay in the pool. They are lifts, not kinds of work. `urgent` lifts one run for an incident. `starved` lifts one retry that lost its whole wait. No kind of work declares them.

Why this is right:

- Tier and priority are almost the same list today. Tier 0 is "never bids, never deferred". `interactive` and `perception` are "never shed". Tier 1 is upkeep, and so is `system`. Tier 2 is discretionary, and so is `background`.
- The two lists never read each other. The pool queue sorts by priority, then age (`orion/gpu_pool/scheduler.py:508`). No file under `orion/gpu_pool/` reads `tier`. The market never reads priority.
- So a tier change does nothing at the GPU seat until someone also edits a priority in another service. That is what happened to the PR round-up on 2026-11-30 (commit `f243766f1`: two files, two services, one intent).
- The priority itself is written in at least seven places, by hand, with five different silent defaults. The list is below.

What tier still does alone: it picks the market rule for a family. That is three rules, all inside `orion/physiology/choice.py`. The rules stay. Their input becomes the family's priority.

One named exception is needed. Some acts are Orion's choice to start, but a person waits once they run (AI Town speech, Zelda co-play). Those families keep their live priority and carry one extra line, `bids: open`. CI lists every family that has it. The `bids:` line sets the market rule, and the derived tier comes from the market rule, never straight from the priority. So `aitown.session` and `hub.retro_coplay` stay tier 2 in the market (weights normalized with the other tier-2 families, budget = what Tier 1's share leaves), exactly as today.

## Current architecture

### Where each thing is declared and read

**A. Tier (body-economy market)**

| Declared | Read by | Effect |
|---|---|---|
| `config/physiology/families.yaml` `tier:` (49 families; 6 tier 0, 19 tier 1, 24 tier 2) | `orion/physiology/families.py:77-110` | loads it; `bids` true for tier 1 and 2 (`:50`) |
| | `orion/physiology/choice.py:500` | tier 0: bid refused, `family_never_bids` |
| | `choice.py:135-137, 322-348, 587-593, 646-649` | tier 1: reserved share of each lane (75th percentile of its own 14-day use, cap 50%); tier 2 gets what is left |
| | `choice.py:141, 797` | tier 2 only: exploration floor (a family under 5% of its tier's funded acts gets funded) |
| | `orion/physiology/weights.py:324-354` | family weights are normalized inside each tier |
| 99 verb files `orion/cognition/verbs/*.yaml` `physiology.tier` | `scripts/check_verb_physiology.py:45-83` (shape only) | second copy of tier. 59 verbs use family `turn` and 14 use `autonomic`; neither is in `families.yaml` |
| Callers pass `tier=` again in `WantV1` (`services/orion-mind/app/prime_loop.py:322`, `orion-dream/app/cycle.py:312`, `orion-actions/app/main.py:1495`, and others) | `choice.py:504-506` | third copy. Config wins; a mismatch is only a warning |
| | sql-writer `want_ledger.tier`; `services/orion-durable-runs/app/physiology_report.py:221,400,1971` | history and the body report |

**B. Pool priority**

| Declared | Read by | Effect |
|---|---|---|
| `config/gpu_pool.yaml` `priorities:` and `orion/gpu_pool/config.py:31` | `config.py:433` `priority_rank`, `scheduler.py:508` | queue order |
| `config/gpu_pool.yaml` `routes:` (28 routes, each with a priority) | `services/orion-llm-gateway/app/pool_placement.py:343` | every one-shot model call takes the route's priority |
| `gpu_pool.yaml` `hold_routes.diffusion.priority` | nobody (the file says "informational") | dead |
| `ResourceRequirementV1.priority` (`orion/schemas/resource_admission.py:25`), set in 18 producer files | `services/orion-durable-runs/app/pool_hold.py:136` | the hold's priority; it overrides the route's |
| | `services/orion-durable-runs/app/admission_runtime.py:1657-1680` | driver slots: 4 for background, 1 for system, urgent apart |
| Direct callers hard-code it: `orion/retro/commentary.py:45`, `services/orion-hub/scripts/retro_watch.py:714`, `services/orion-world-model/app/main.py:33`, `services/orion-thought/app/visual_chain.py:1197`, `orion/evals/leased_llm.py:42` | `orion/gpu_pool/client.py:136` | |
| | `orion/gpu_pool/shed.py:43,56-68` | heat stops `background`, `system`, `starved`; Orion's own shed stops `background` only |
| | `orion/gpu_pool/value_order.py:30`, `scheduler.py:516` | only `background` holds are re-ordered by market value |
| | `scheduler.py:411-424` | a strictly higher priority may use the gap in a hold |

**C. Hand-copied translations between the two**

- `services/orion-prediction/app/town_hold.py:68`: `TIER01_PRIORITIES = (urgent, interactive, perception, system)`. It leaves out `starved`.
- `services/orion-cortex-orch/app/physiology_bid.py:47`: `INTERACTIVE_PRIORITIES = {interactive, urgent}`. It leaves out `perception`.
- `orion/llm/routes.py` `BACKGROUND_LLM_ROUTES` / `SYSTEM_LLM_ROUTES`, read by `orion/gpu_pool/route_view.py:49`: a third per-route list ("what the route IS, not the pool's queue priority").

**D. Five silent defaults**

`RouteSpec` = system (`config.py:289`). `GpuLeaseRequestV1` = system (`orion/schemas/gpu_pool.py:86`). `gpu_lease()` = system (`client.py:136`). `acquire_hold()` = background (`client.py:361`). `ResourceRequirementV1` = background (`resource_admission.py:25`).

### Live disagreements, 7 days to 2026-12-02 11:46 UTC

Source: `gpu_pool_events` (147,999 rows), `gpu_pool_leases`, `durable_admission_runs` (1,331 runs), `want_ledger` (7,190 rows).

1. **Tier 1 work that waits in the background line.** Tier bought these nothing at the seat. They queued with tier 2 reading (740 holds, wait p50 637 s, p90 2,071 s).

   | Family (tier 1) | Holds | Priority | Wait p50 / p90 |
   |---|---|---|---|
   | `durable.pr_field_note` | 139 | background | 195 s / 745 s |
   | `dream.cycle` (the `dream.day` run) | 8 | background | 456 s / 1,211 s |
   | `durable.journal_compose` | 6 | background | 0 s / 1 s |
   | `durable.intention` | 1 | background | 546 s |
   | `compactor.digest`, `curiosity.compaction` | 12 + 3 runs | background | no family on the lease |

2. **The round-up, fixed by hand in two places.** `durable.session_roundup`: 27 holds at background (wait p50 330 s, p90 1,127 s), then 92 at system (p50 0 s, p90 308 s) after `f243766f1`. `want_ledger` shows the same family at tier 2 (24 rows) and tier 1 (88 rows). The comment at `families.yaml:248-250` states the cause: "the pool queue orders by priority, then age, and ignores tier." Issue #4042 still waits on live proof.

3. **Tier 2 work at upkeep or live priority.**
   - `topic_foundry.run` is tier 2. Its calls hold 3,994 `system` grants on the fast class (holder `orion-topic-foundry`). The body-economy spec says topic-foundry gets gpu3 "only from what Tiers 0 and 1 leave". At the seat it is equal to upkeep.
   - `aitown.session` is tier 2. Its speech runs on `quick_embodied`, `interactive` (Juniper 2026-10-23).
   - `hub.retro_coplay` is tier 2. Its planner runs on `metacog_turn`, `interactive` (2026-10-24).
   - Counts for the last two: UNVERIFIED. Events record holder and class, not route, so they mix with turn calls.

4. **Work with no family at all.** `orion_day.letter`: 8 runs at system. `orion/orion_day/brief.py:126` calls it "Tier 0", but system is stopped by heat and tier 0 means never stopped. `memory.episode_distill`: 15 runs at system, no family. `reverie.visual`: 116 holds with no family on the lease.

5. **Background runs whose calls are system.** 11,721 one-shot `system` grants on the agent class from holder `http:anthropic` (16,271 held minutes), next to 1,080 background runs. This is issue #4217. The parallel agent on branch `fix/gpu-priority-leak` owns the fix. This design does not touch it and assumes it lands.

6. **Words that are now wrong.** `families.yaml:95` says Prime runs "at background priority". `gpu_pool.yaml` moved `prime` to system on 2026-11-03. `services/orion-durable-runs/app/run_acts.py` called the round-up "tier 2, design default" twice; it is tier 1 since 2026-11-30 (fixed in this PR). Step 5 rewrites every `run_acts.py` docstring that names a tier to name the family's priority.

7. **No drift guard.** `want_ledger` shows 0 `tier_mismatch` warnings in 7 days, so the verb copies agree with `families.yaml` today. Nothing in CI keeps that true.

8. **`urgent`: 0 events in 7 days.** It works as a rare lift, not as a kind of work. The count means unused, not disabled: the rollback switch `urgent_max_concurrent` (0 turns urgent into background, `scheduler.py:578-580`, `admission_runtime.py:1658-1660`) has been 3 since it was added (`33615fc58`, 2026-09-28; the only commit that touches the line), and it has no env override. Producers exist (`curiosity_investigation.py:3228`). This design does not depend on how often `urgent` is used, so the CI gate does not assert the switch. The switch is a rollback and must stay free to turn.

9. **Side finding.** `want_ledger.shadow` is true on all 7,190 rows, including the producers named `*.binding`. UNVERIFIED whether the column is stale or binding is off. Filed as issue #4248.

### Prior decisions this design keeps

- Tiers are Juniper's decision (2026-10-23, `families.yaml:36`). This design changes where the decision is written. Each family's place still needs her sign-off (see Missing questions).
- `perception` is its own priority and heat never stops it (2026-10-23, body-economy Patch A0; council was refused 25,430 times in 7 days before).
- Work on a person's turn is never shed (thermal controller redesign D4, 2026-10-06).
- Every route has an explicit priority, because the short form silently meant `system` (2026-10-06 C6).
- "Tiers attach to callers, not lanes" (body-economy spec, decision 8). One declaration per family follows this.
- Round-up is must-run upkeep (Juniper 2026-11-30). Consult turn is discretionary (Juniper 2026-11-12). The day letter "needs to happen each day" (Juniper 2026-11-12). AI Town speech is live (2026-10-23).
- The body-economy spec already saw the split: "Being Tier 0 in the economy alone would not have changed that" (line 379). It fixed one family with a new priority and left the two lists apart.
- The reserved share, the exploration floor, value order, lending, owner-before-borrower, H5 and H6 all stay.

## Missing questions

These need Juniper. Each has my recommendation.

1. **Tier 1 families that run at background (disagreement 1).** With one scale each is either upkeep or own-time. Recommendation:
   - `system`: `durable.intention` (Prime ordered it), `durable.journal_compose`, `dream.cycle` (daily rhythm).
   - `background`: `durable.pr_field_note`, `compactor.digest`, `curiosity.compaction` (24 h window, nobody waits).
   - A family that moves to `system` changes four things. It goes ahead of reading in the queue. It shares the one system driver slot (`MAX_CONCURRENT_SYSTEM_DRIVERS = 1`), so that cap may need to rise. No number is chosen yet. Step 3 measures first: for each system run over 7 days, the time from `admitted` to its first pool hold request (the wait for the driver slot, apart from the wait for a GPU seat), from `durable_admission_runs` and `gpu_pool_events`. The cap rises to 2 only if that wait's p90 is over 10 minutes once the moved families run at system. Heat: a driver holds no GPU while it waits, and the agent class has four seats (`agent`, `agent-gpu2`, `agent-deep`, `chat`). Background drivers can already hold four at once, so a second system driver does not raise the ceiling on concurrent GPU work. It changes which run holds a seat. Heat still stops `system` at the pool (`shed.py`). The heat cost of the moved families is UNVERIFIED until step 3 compares agent-seat busy minutes and cabinet temperature before and after. Orion's own shed no longer stops it. The 2.5 h background hold limit (H6) no longer applies to it.
2. **The day letter.** "Tier 0" in words, `system` in fact. Recommendation: `system`, with its own family, and fix the words. If it must run even in a heat shed, that is a heat decision and needs its own answer.
3. **topic-foundry.** Recommendation: `background` (route `quick_background`), as the 10-23 spec intended. It was the system work that blocked AI Town speech on 10-23.
4. **`autonomic` verbs (14).** They are tier 0 with no family row. Recommendation: one family `autonomic` at `perception`. I did not check each verb's caller.
5. **Rename the words?** Recommendation: no. `system` and `background` are in six months of stored events.
6. **How much of the agent seats may upkeep hold?** Today two things bound it, and only for durable runs. First, one system driver at a time (`MAX_CONCURRENT_SYSTEM_DRIVERS = 1`, `admission_runtime.py:183`), so durable upkeep holds at most one of the agent seats at once (`urgent` apart, cap 3). Second, the `agent-gpu2` seat's own 9000 s clock (`gpu_pool.yaml:95`), which applies to every priority. A `system` hold on `agent` or `chat` has no time limit, because the 2.5 h limit (`background_max_hold_sec`, `config.py:76`) covers `background` only. One-shot `system` calls through gateway routes have no cap at all. Live, 7 days to 2026-12-02 ~22:00 UTC, held minutes on the agent seats from `released` events: `system` 22,451, `background` 17,630, `interactive` 278, `starved` 3 (`agent-deep`: no events). Much of the `system` share is the #4217 leak. Recommendation: a durable run that derives `system` keeps the same 9000 s limit as a background hold (the moved families' work fits under it; it only stops a stuck hold), and the system driver cap stays 1. It rises to 2 only if Missing question 1's driver-slot wait calls for it and acceptance check 8 still passes with 2. With 2, durable upkeep may hold at most two of the agent seats at once. This changes H6's scope, so it is Juniper's call; until she answers, families stay at `background` (issue #4305).

## Proposed schema / API changes

**1. One declaration.** `config/physiology/families.yaml`, per family:

```yaml
durable.session_roundup:
  priority: system          # replaces tier: 1
aitown.session:
  priority: interactive
  bids: open                # the exception: Orion chooses to start it, then a person waits
compactor.digest:
  priority: background
  durable_workflows: [compactor.digest]   # where a durable run's hold priority comes from
```

- `priority` is one of `interactive | perception | system | background`. Required. No default.
- Market rule: `bids:` when present, else `bids_for(priority)`. Derived tier: `tier_for(rule)` with `never` = 0, `reserved` = 1, `open` = 2. So a `bids: open` family is tier 2 whatever its priority.
- Only these priority-by-bids pairs are legal. `scale.py` holds the table as `LEGAL_PAIRS`, and the gate refuses every other pair:

  | Priority | Default rule (no `bids:` line) | Allowed exception | Who may use the exception |
  |---|---|---|---|
  | `interactive` | `never` | `open` | a family on the exception list with Juniper's dated line (from step 1: `aitown.session`, Juniper 2026-10-23; `hub.retro_coplay`, 2026-10-24) |
  | `perception` | `never` | none | |
  | `system` | `reserved` | `never` | a priority-only row on the exception list with Juniper's dated line: it names `durable_workflows:`, opens no acts and sends no wants (proposed change 4) |
  | `background` | `open` | `never` | same as `system` |

  Every pair not in the table is refused, so `system` + `open`, `background` + `reserved`, `perception` + `open` and `interactive` + `reserved` fail CI. `system` + `open` would put a run ahead of reading in the queue while it stays discretionary in the market; that is the split this design removes.
- A written `bids:` line is a second knob, so it is kept rare and visible. No family carries a `bids:` line today; `bids` is computed from `tier` (`families.py:50`) and the parser does not read a `bids:` key. After step 1, 47 of today's 49 families carry no `bids:` line: their market rule comes from their priority, one knob. The two others are `aitown.session` and `hub.retro_coplay`. The five new priority-only rows (proposed change 4) carry `bids: never` and go on the same exception list, with this design PR as `ref`; Juniper signs them at step 3, and until she does, the fallback below keeps their runs at the priority they send today. The second knob exists only where the table allows it.
- Adding any family to the exception list, in either column, needs Juniper's sign-off, the same as moving a family between tiers. The gate makes the claim explicit: each exception entry carries `juniper: <date>` and `ref: <issue or PR>`, and the gate fails an entry without both. CI cannot prove that she signed. It makes the claim one reviewable line, where today a tier move has no gate at all.
- `durable_workflows:` names the `DurableWorkflowV1` values whose hold priority comes from this family. Each value appears on exactly one family. This is a separate question from `run_acts.run_act_family`, which answers "is this run one of Orion's own wants, and which act does it open". That function stays as it is.
- `tier:` is removed from `families.yaml` and from the 99 verb blocks. A verb names its family only.
- Families `turn` (`interactive`) and `autonomic` get rows, so every verb's family exists.

**2. One module that owns the list.** `orion/physiology/scale.py`: the order, `NEVER_SHED`, `bids_for(priority)` (`never | reserved | open`), `LEGAL_PAIRS` (the table in proposed change 1), and `tier_for(rule)` (0, 1, 2; it takes the market rule, so a `bids:` line is honoured). `shed.py`, `town_hold.py:68`, `physiology_bid.py:47` and `gpu_pool/config.py:31` import from it. The three hand-copied tables are deleted. Each one becomes a named set in `scale.py` with exactly its members today, so step 1 moves nothing: `TOWN_HOLD_STOP_PRIORITIES = (urgent, interactive, perception, system)` (no `starved`), `TURN_PRIORITIES = {interactive, urgent}` (no `perception`). `town_hold.py` is a live run-cap experiment (`run_cap:aitown.session`, knob `hold_starts`); its stop rule `tier0_1_queued_on_fast` counts fast-lane leases queued over 5 s at those priorities (`town_hold.py:657`, `store.py:272`). Adding `starved` would add stop reasons and change AI Town speech admission mid-experiment, and `starved` is a lift that can carry background work, so it does not belong there anyway. Any change to these sets is its own patch with its own replay. Guard: a unit test pins each set's members.

**3. Market reads the derived rule.** `FamilyConfig.tier` becomes a derived property. `choice.py` and `weights.py` keep their logic. `want_ledger.tier` is still written (derived), so history joins hold. `WantV1.tier` becomes optional, then is removed after every producer stops sending it (consumer first: it is a forbid model).

**4. Durable holds derive priority.** `ResourceRequirementV1.priority` becomes optional. Missing means: durable-runs finds the family whose `durable_workflows:` names the run's workflow, and uses its priority. It does not use `run_acts.run_act_family` (that answers a different question, see above). The only explicit value left is `urgent`. Every durable workflow must map to a family for this lookup. `run_acts.py:186-195` leaves 7 workflows out of its act map on purpose; they need a priority family, not a new act. Proposed map, with each workflow's live priority (7 days of `durable_admission_runs.request->'admission'->>'priority'`):
   - `compactor.digest` (12 runs, background) and `curiosity.compaction` (3, background) map to their existing rows of the same name.
   - `reading.turn` (793, background), `reverie.visual` (122, background), `dream.carry` (11, background), `memory.episode_distill` (14, system), `orion_day.letter` (8, system: Prime opens its act) get new priority-only rows, set to today's live priority so nothing moves at the GPU seat. Each row carries `bids: never` (a legal exception in the pair table). That keeps the row out of the market by construction: `FamilyConfig.bids` is false, so `weights.py:323` skips it, and its derived tier is 0, so `tier1_reserved_share` (`choice.py:322-348`, which counts only tier 1) and the exploration floor (`choice.py:797`, tier 2 only) never see it. Rev 3 used `weighted: false`, which only covers the weights; Orion found that `choice.py` never reads `weighted`, so a tier 1 row would have entered the reserved share. If one of these already belongs to an existing family (for example `reverie.visual` under `thought.painting`), it joins that row instead and takes that family's rule; that choice is made in step 3 with each producer's owner, UNVERIFIED today, and the step 3 replay (acceptance check 6) runs on whatever map is chosen.
   - What the rows would change in the market, measured live on 2026-12-03 01:27 UTC. I ran the real `tier1_reserved_share` (its own 14-day lookback; I loaded 15 days of `grammar_acts`, 3,974 closed acts) with the latest `physiology_state` lane budgets, once with today's `families.yaml` and once with the five rows added. To make the test hard, I added them as rev 3 had them (two at tier 1, three at tier 2), not with `bids: never`. Reserved share per lane, before and after: `agent` 15.77% and 15.77%; `fast` 0.04% and 0.04%; `agent-gpu2`, `chat`, `kev`, `world` 0% and 0%; `agent-deep`, `diffusion`, `experiment` have budget 0, so share 0. The share did not move because it sums acts by their actor, and 0 of those 3,974 acts carry any of the five names: these workflows open no acts (`run_acts.py:186-195` leaves them out of the act map; reading and reverie open their acts under other actors in Hub and thought, which are already counted today), and the letter's act is opened under `prime`. Floor: `want_ledger` has 0 wants from the five names in 14 days, so 0 wants become floor-eligible. With rev 3's rows the tier 2 family count rose from 24 to 27, which changes nothing while they send no wants but would put them under the floor the first time one did. `bids: never` removes that risk.
   - **No family found at admission: fall back, never fail.** Order: the request's own `admission.priority` if present (every producer still sends it until step 5), else `background`. The run is admitted as usual. Reason string on the run: `priority_family_missing`. The run also writes the marker where Orion can read it; see the next bullet. Log line: `durable_priority_family_missing run_id=<id> workflow=<w> fallback=<priority> source=<request|default>`. A config gap can delay a run; it never stops one, so `reverie.visual` keeps dreaming. The CI gate makes the gap impossible on a committed config; the fallback covers a host whose config lags its code.
   - **The fallback marker goes on a surface Orion can read.** Orion's read role (`orion_readonly`) has SELECT on `gpu_pool_events` only, not on `durable_admission_runs` or `gpu_pool_leases` (checked live in `information_schema.role_table_grants`, 2026-12-03). So the marker travels with the hold. The hold request (`GpuLeaseRequestV1`, `orion/schemas/gpu_pool.py`) gets one optional field, `priority_source`: `family`, `request`, `default` or `lift`. Durable-runs sets it on every hold it asks for. An `urgent` run sends `lift` (it is the one explicit value left, and it is a lift, not a fallback). The pool stores the field with the hold's request and copies it, and the hold's `want_family` when present, into the `detail` of every `granted` event for that hold, including a re-grant after an expiry (the re-grant path is UNVERIFIED today and gets its own unit test), beside the existing `grant` key (today `grant` is the only key on `granted` rows: 7,004 of 7,004 in the last day). A fallback grant then reads `detail->>'priority_source' in ('request','default')`. The request model forbids extra fields, so this is consumer first: the pool ships the field before durable-runs sends it, `acquire_hold` re-asks today only when it sent want fields and the refusal names `want_` (`client.py:380-384`), so step 3a also widens that re-ask: it covers a named list of optional fields that includes `priority_source`, matches each field's name in the refusal, and clears only the refused ones, with a unit test. Without that, a pool rolled back after step 3b would refuse every hold with `invalid:`. A re-ask without the field means the pool predates it, and the run logs that. This pool writer moves from step 4 into step 3, because the fallback starts in step 3. A run that fails before any grant holds no GPU and has no `granted` row; its marker stays in the log and on the run.
   - A producer drops its literal only after its workflow's `durable_workflows:` entry is on main and durable-runs is deployed. The gate refuses a producer file with no literal whose workflow has no entry.
   - Deploy durable-runs before any producer drops the field.
   - A durable run may only derive `system` or `background`. `ResourceRequirementV1.priority` keeps its `Literal[background, system, urgent]`. The derived value does not pass through that model: `pool_hold.hold_placement` returns a plain string to `acquire_hold`, and the pool's request model accepts all six words. So without a check, an `interactive` family would reach the pool silently, with no rejection and no clamp. Two checks close that: the CI gate refuses a durable workflow whose family is `interactive` or `perception`, and durable-runs fails the run closed at admission (`priority_not_allowed_for_durable_run`) if one slips through.
   - No live family hits this today. `aitown.session`, `vision.council` and `hub.retro_coplay` are not durable workflows (`orion/schemas/durable_run.py:74`). Their GPU use goes through gateway routes (`quick_embodied`, `metacog_turn`) and direct `gpu_lease(...)` calls (`retro_watch.py:714`), which step 5 covers. Every durable workflow's family is tier 1 or 2 today, so it maps to `system` or `background`.

**5. One-shot calls carry the family.** The lease request already has `want_family` (`orion/schemas/gpu_pool.py`, `gpu_pool_leases.want_family`). Callers send it on every lease, not only on holds. The pool then sets priority from the family. Rollout is observe first: the pool copies `want_family` into the `detail` of every `granted` event in `gpu_pool_events`, and records `detail.declared_priority` there when the caller's priority and the family's differ. It changes nothing else. The counter lives on `gpu_pool_events` because Orion's read role can read it and cannot read `gpu_pool_leases` (issue #4286). Today no event carries the family: 0 of 46,256 `granted` events in 7 days have `detail->>'want_family'`, and only `granted` carries `waited_ms`. So every "0 for 7 days" clock in this design starts at the first `granted` event that carries `detail.want_family`, after this writer deploys (migration step 4), never at step 1. The seat is the `role` column (filled on all 46,256 `granted` events; it holds the same names as a family's `lanes:`), and the work class is `work_class`. Enforce after the mismatch count is 0 for 7 days.

**6. Routes shrink to an address.** When family-less grants reach 0 for 7 days, `priority` is removed from `routes:` in `gpu_pool.yaml`. Until then it is the fallback. `RouteSpec.priority` first becomes optional (`None` = from the family), and every loader ships that code before the YAML loses the field. One loader is circe's lane controller (`services/orion-gpu-lane-controller/app/pool_fence.py:53`): it loads the whole file from the live checkout but reads no route priority (it reads `launch`, `drain` and the digest). An old controller image still loads a route with no `priority:`, because today's default is `system`. `test_route_priorities_explicit.py` is retired in the same patch. `hold_routes.diffusion.priority` is deleted now (nobody reads it). `BACKGROUND_LLM_ROUTES` / `SYSTEM_LLM_ROUTES` are derived from the same file.

**7. Defaults deleted.** Four silent defaults become required arguments. `RouteSpec.priority` is the exception: it becomes optional (step 6), never required, so a YAML file without it still loads everywhere.

**8. CI gate.** `scripts/check_priority_one_scale.py`, run in `.github/workflows/orion-static-gates.yml` next to `check_verb_physiology.py`:

- every family has exactly one `priority` from the list; `urgent` and `starved` are refused;
- no `tier:` key in `families.yaml` or any verb file;
- every family's priority and market rule form a pair in `LEGAL_PAIRS`; any other pair fails, whatever the allowlist says;
- `bids:` appears only on families in the exception list in the script, and each entry carries `juniper: <date>` and `ref: <issue or PR>`. This covers both exception columns: `interactive` + `open` and the priority-only `never` rows;
- a `bids: never` row at `system` or `background` names at least one `durable_workflows:` value, and no verb file, no `run_acts.py` act family and no `WantV1(family=...)` literal names it;
- every `DurableWorkflowV1` value appears in exactly one family's `durable_workflows:`;
- no priority word as a literal argument to `ResourceRequirementV1(...)`, `gpu_lease(...)` or `acquire_hold(...)` outside a ratchet file. The ratchet file may only shrink;
- no tuple, list or set literal holding two or more priority words outside `scale.py` and tests;
- `gpu_pool.yaml` `priorities:` equals the order in `scale.py`. This checks the committed pair only, where code and YAML change together. The loader's tolerance stays: `config.py` still inserts `perception` and `starved` when a lagging file leaves them out, so a host whose YAML is behind its code keeps working during a rolling deploy;
- every durable workflow's family is `system` or `background`.

How the named lists shrink. The gate goes in green, with today's disagreements listed, because the static-gates workflow ships only gates that are green on main. Three rules keep the lists from growing into a new split:

- **Every entry names a ticket.** A step 1 disagreement entry carries its `needs-juniper` issue number. The gate fails on an entry with no ticket.
- **A stale entry fails.** If an allowlisted family no longer disagrees, or a ratchet file entry no longer matches a literal in the code, the gate fails until the entry is removed. A fix cannot leave its exception behind.
- **The migration lists cannot grow.** The gate compares the disagreement list and the ratchet file with `origin/main` and fails when either gains an entry. Only the `bids:` exception list may grow, and each entry carries Juniper's dated line in the script, as `aitown.session` and `hub.retro_coplay` do today (2026-10-23, 2026-10-24).

Existing-mechanism check: `check_verb_physiology.py`, `orion/physiology/tests/test_family_lanes.py`, `orion/gpu_pool/tests/test_route_priorities_explicit.py` and `check_gpu_pool_config.py` each guard one file. None compares tier with priority. The new gate is the missing cross-check and reuses their loaders.

### Migration steps

1. **Gate first, no behaviour change.** Add `scale.py`. Add `priority:` beside `tier:` in `families.yaml`. The gate requires `tier == tier_for(rule)` (the `bids:` line if present, else `bids_for(priority)`), with today's disagreements in a named allowlist. `aitown.session` and `hub.retro_coplay` carry `bids: open`, so they pass with tier 2 and are not on the allowlist. Replace the three hand tables. Drift stops here.
2. **Decide the allowlist.** Juniper answers Missing questions 1 to 4. Each answer is a one-line edit and removes one allowlist entry.
3. **Holds derive.** In this order. (a) The pool copies `priority_source` and `want_family` from the hold request into the `granted` event detail (pool deploys before durable-runs). (b) Durable-runs derives hold priority from the family and sends `priority_source` on every hold; producers still send their literal, so a missing family falls back to `request`. (c) Producers drop their literal only after acceptance check 9 has read 0 fallbacks for 7 days. Raise the system driver cap if question 1 moves families to `system`.
4. **Calls carry the family, observe only.** After #4217 lands. Watch the mismatch count.
5. **Enforce and delete.** Pool sets priority from the family. Remove `tier:` everywhere, route priorities, the defaults, and the ratchet file.

Rollback for steps 3 to 5: one flag on the pool (`GPU_POOL_PRIORITY_FROM_FAMILY=on|observe|off`, shipped `observe`, then `on`) and one on durable-runs. Steps 1 and 2 are config and CI only.

## Files likely to touch

- `config/physiology/families.yaml`, `orion/physiology/families.py` (parser reads `priority:`, `bids:`, `durable_workflows:`), new `orion/physiology/scale.py`
- `orion/physiology/choice.py`, `weights.py` (read the derived value)
- `orion/cognition/verbs/*.yaml` (99 files, drop `tier`), `scripts/check_verb_physiology.py`
- `config/gpu_pool.yaml`, `orion/gpu_pool/config.py`, `shed.py`, `client.py` (`acquire_hold` re-ask covers `priority_source`), `route_view.py`
- `orion/schemas/resource_admission.py`, `orion/schemas/gpu_pool.py` (`GpuLeaseRequestV1.priority_source`), `orion/schemas/physiology_want.py`
- `services/orion-durable-runs/app/pool_hold.py`, `admission_runtime.py`, `run_acts.py`
- `services/orion-gpu-pool/app/runtime.py` (copy `priority_source` and `want_family` into `granted` detail), `settings.py`, `.env_example`
- `services/orion-llm-gateway/app/pool_placement.py`
- `services/orion-prediction/app/town_hold.py`, `services/orion-cortex-orch/app/physiology_bid.py`, `orion/llm/routes.py`
- The 18 `ResourceRequirementV1(...)` producer files and 5 direct lease callers
- New `scripts/check_priority_one_scale.py`, `tests/test_check_priority_one_scale.py`, `.github/workflows/orion-static-gates.yml`

## Non-goals

- No fix for #4217 (owned by `fix/gpu-priority-leak`).
- No change to heat shed rules, lending, owner-before-borrower, value order, H5, H6, or how `urgent` and `starved` work. One exception waits on Juniper: Missing question 6 would give a durable `system` hold the same 9000 s limit.
- No change to market prices, weights, the reserved share size, or the exploration floor.
- No rename of the six priority words. No rewrite of stored history.
- No new service, no new bus channel, no new metric feeding a model.
- No family's place moves without Juniper's answer.

## Acceptance checks

1. `python scripts/check_priority_one_scale.py` passes. It fails when a test adds `tier:` to a family, a second priority tuple, or a literal priority in a new producer.
2. `rg -n "^\s+tier:" config/physiology orion/cognition/verbs` returns nothing (after step 5).
3. Live, 7 days after step 5, this returns 0 rows (one family, one priority). It reads `gpu_pool_events`, which Orion's read role can read. The seat is the `role` column; it is in the output so a failing row says where:
   `select detail->>'want_family' as family, array_agg(distinct priority) as priorities, array_agg(distinct role) as seats from gpu_pool_events where event = 'granted' and created_at > now() - interval '7 days' and detail->>'want_family' is not null and priority not in ('urgent','starved') group by 1 having count(distinct priority) > 1`
   Before step 4 the family is not on the event (0 of 46,256 today), so the 7 days start at the step 4 writer. The same check today runs only on `gpu_pool_leases.want_family`, where it returns `durable.session_roundup`; Orion cannot read that table until issue #4286 is decided.
4. Live: `granted` events with no `detail->>'want_family'` reach 0 for 7 days before route priorities are removed. Same table; the 7 days start at the step 4 writer. Leftovers by seat and holder: `select role, holder, count(*) from gpu_pool_events where event = 'granted' and created_at > now() - interval '7 days' and detail->>'want_family' is null group by 1, 2 order by 3 desc`.
4a. Families that never bid (`interactive`, `perception`: `hub.chat_reply`, `orion.look`, `orion.look_check`, `orion.watch_choice`, `perception`, `vision.council`) have no market record, so their test is at the pool and in the ledger's absence: (a) query 3 holds for them, and every `granted` event carrying one of their names has their declared priority; (b) `select family, count(*) from want_ledger where family in (<those six>) and decided_at > now() - interval '7 days' group by 1` returns 0 rows. Today it returns 0 rows (Orion, 2026-12-02: tier 0 = 0 of 6,194 decisions; lifetime rows with reason `family_never_bids` = 0). A row there means a producer sent a want it should not send, and `choice.py:500` refused it correctly with a written deferral. It is a producer bug to fix, not a market failure. This is an absence check: while producers never send these wants, it has no live signal either way. (c) A unit test feeds `choice.py` a want from each of them and expects `family_never_bids`. (d) The read that shows whether their GPU work was refused is at the pool, by priority and holder: `select priority, holder, event, reason, count(*) from gpu_pool_events where created_at > now() - interval '7 days' and priority in ('perception','interactive') and event in ('unavailable','cancelled','expired','dead_lettered') group by 1,2,3,4 order by 5 desc`. Live 7 days: `perception` 3,847 granted (all holder `vision-council`), 2 `expired` (`heartbeat_lost`), 0 `unavailable`. `interactive` 3,526 admitted, 233 `unavailable` (`deadline`; 227 from `orion-recall`, its reranker's degraded mode, #3573), 99 `cancelled`, 8 `expired`. A producer that skips its work before it asks the pool leaves no row here; whether any perception producer does that is UNVERIFIED.
5. Changing one family's `priority` line, and nothing else, moves both its queue place and its market rule. Test: a unit test on `hold_placement` and `choice` from one edited config; then one live family move with before and after wait p50 from `gpu_pool_events`.
6. Market replay (`services/orion-gpu-pool/evals/value_queue_replay.py` and the body-economy replays) gives the same decisions before and after step 1. It runs again at the step 3 cutover, with the priority-only rows and any `durable_workflows:` joins in place. That replay reports, per lane, `tier1_reserved_share` before and after (the real function on the last 14 days of `grammar_acts` and the latest `physiology_state` lane budgets), the tier 1 and tier 2 family counts, and the number of `want_ledger` wants over 14 days that would be floor-eligible before and after. Pass: every lane's share and the floor-eligible count are unchanged. Any change goes to Juniper before step 3 ships. Baseline, run live 2026-12-03 01:27 UTC with rev 3's rows as the hard case: `agent` 15.77% before and after, `fast` 0.04% and 0.04%, every other lane 0%; 0 acts and 0 wants carry the five names; floor-eligible wants unchanged (0 added).
7. `want_ledger.tier` keeps the same value per family across the cutover, except families Juniper moved. Query: `select family, array_agg(distinct tier) from want_ledger where decided_at > now() - interval '14 days' group by 1 having count(distinct tier) > 1`. `tier_for(priority)` keeps the numbers 0, 1 and 2, so readers that group on tier keep their meaning: the physiology report (`physiology_report.py:221` hourly `MAX(tier)`, `:1969` per family from config), and `orion.dig body-economy`, which reads that report. One edge: a window that spans a family's move shows `MAX(tier)`, the newer number only if it is the larger one. Step 5 adds a note to the report naming each moved family for 14 days after its move. The priority-only rows (`bids: never`) show as tier 0 in the report's per-family list from config (`:1969`); step 3 labels them "priority only, no market" there, so a reader does not take them for live work that heat never stops. `bids: open` families (`aitown.session`, `hub.retro_coplay`) keep tier 2 (rule `open`), so this query does not flag them at the cutover.
8. Upkeep does not crowd out own-time work on the agent seats. Before and after each family moves to `system`, for 7 days each, two reads on `gpu_pool_events`: held minutes by priority per seat, `select role, priority, round(sum(held_ms)/60000.0) from gpu_pool_events where event = 'released' and role in ('agent','agent-gpu2','agent-deep','chat') and created_at > now() - interval '7 days' group by 1, 2`, and the wait own-time work sees there, `select role, percentile_cont(array[0.5,0.9]) within group (order by waited_ms) from gpu_pool_events where event = 'granted' and priority = 'background' and role in ('agent','agent-gpu2','agent-deep','chat') and created_at > now() - interval '7 days' group by 1`. Baseline, 7 days to 2026-12-02: held minutes `system` 22,451, `background` 17,630, `interactive` 278; `background` wait p50 / p90 `agent` 406 s / 1,749 s (770 grants), `agent-gpu2` 480 s / 1,892 s (426), `chat` 284 s / 1,180 s (149). Proposed stop rule: if the `background` wait p90 on a seat more than doubles after a move, the move goes back to `background` and Juniper hears why. The read is the measure; the doubling threshold is a proposal for Juniper (Missing question 6).

9. The fallback is never used. Live, the 7 days start at the first durable-runs hold that sends `priority_source` (step 3b; after step 3a alone every row still reads `absent`). This query must return 0 for 7 days before any producer drops its literal (step 3c), and again before step 5 removes route priorities and the defaults: `select detail->>'priority_source' as source, holder, count(*) from gpu_pool_events where event = 'granted' and holder like 'durable-runs:%' and created_at > now() - interval '7 days' and priority not in ('urgent','starved') and coalesce(detail->>'priority_source', 'absent') not in ('family','lift') group by 1, 2 order by 3 desc`. An `absent` row means a hold from a durable-runs build that does not send the field yet, so it fails the gate too. Orion's read role can run it; it reads only `gpu_pool_events`. Today it returns rows for every durable hold, because no hold sends the field yet; the clock has not started.

## Recommended next patch

Step 1 only: `scale.py`, `priority:` beside `tier:`, the CI gate with today's disagreements as a named allowlist, and the three hand-copied tables replaced. It changes no queue order and no experiment stop rule: each hand-copied table becomes a named set in `scale.py` with the same members. Then bring the allowlist to Juniper as Missing questions 1 to 4.
