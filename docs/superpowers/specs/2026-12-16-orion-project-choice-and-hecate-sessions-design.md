# How Orion picks a project, works on it, and uses hecate for it

Status: PROPOSAL, nothing built. Juniper asked for this design on 2026-12-16.
Builds on: `2026-12-06-orion-projects-sandbox-swing-b-design.md`, its slice 2, and Part C of `2026-11-15-orion-integration-and-a-life-design.md`. Power control builds on `2026-12-15-orion-rest-mode-design.md`.

## Arsonist summary

Orion can already open a project and take steps on it. Three things are missing: a place for ideas before they are projects, a way to choose between them, and a plan that carries from one step to the next. This adds those to the existing project table, concerns and carry turn. No new service, no scoring formula, no second scheduler.

**How Orion chooses, in one line:** ideas arrive organically, Prime decides when to choose, and one full Orion turn does the choosing. A weekly backstop covers the case where Prime never gets to it.

## Juniper's decisions

- 2026-11-15: Orion chooses projects with no veto. At most 3 are active.
- 2026-12-16: Orion may use hecate for projects up to 3 times a week, up to 3 hours each, without asking.
- 2026-12-16: Prime decides when to choose, and one full Orion turn chooses, with a weekly backstop (section 3).
- 2026-12-16: Projects hold at most 1 of Prime's 3 slots (issue #4913). Up to 3 projects can still be active, so they take turns in that slot.
- 2026-12-16: The choice concern shares that one slot. When the slot is free, it goes to whichever active project, or open choice, has gone longest without holding it. One that Prime left alone counts as having held it, so it cannot block the others.

## Current architecture (read 2026-12-16)

- `orion_project` holds active, paused and closed projects. There is no state before "active".
- Prime's tick opens one concern per active project. When Prime takes it on, Hub orders one `intention.carry` turn in the project's folder. A new commit closes the step as `produced=1`.
- The only real project, `proj_cd9565849021`, got 3 such steps between 12-08 and 12-16. It was capped at one attempt a day until issue #4524 set the number: `PRIME_PROJECT_ATTEMPTS_PER_DAY`, shipped at 2 since 2026-12-24.
- The step prompt holds the title, the why and the folder. It does not name the last step or the next one.
- `orion_want_event` holds 41 wants. Nothing leads from a want to a project except Orion running `dig project open` by hand.
- Two separate faults stop a project, and the live one has hit both. A step's deadline is 7 days after the project opened, so Hub refuses every later step (issue #5258). And a new concern can be given the id of one already carried out, which Prime refuses (issue #5263; live since 2026-12-16 00:02Z). Meanwhile the concern holds one of Prime's 3 slots.
- A Prime thought makes at most one move. It can take a concern on, but it is not a working turn with a folder and tools.
- `skills.mesh.rest.v1` refuses a request that starts from Orion. No code powers a machine on or off.

## The design

### 1. The shelf: ideas arrive organically

Any Orion turn can run `dig project idea "<title>" --why "<why>" [--from <want_id>]`. It writes a row in a new table, `orion_project_idea`: no folder and no slot. A started idea gets a normal `orion_project` row that names it. Ideas stay out of `orion_project`, so its status and slot rules do not change and no reader of projects can mistake an idea for one. There is no limit on ideas. A second idea with the same title or the same want is refused, and the refusal names the first. `--from` is a `want_id` from `orion_want_event`, never from `want_ledger`. Code checks that it exists. Nothing reads chat or wants and creates ideas for Orion.

### 2. The scope card

An idea needs a card before it can start. Orion writes it in any turn, or during the choosing turn:

| Field | Question it answers |
|---|---|
| `first_step` | What do I do first? |
| `done_when` | How will I know it is done? |
| `stop_when` | What would make me quit? |
| `needs_hecate` | Does it need the big model, and why? |

Code checks that the fields are filled in. It does not judge them.

### 3. Who chooses, and when

| Option | For | Against |
|---|---|---|
| Prime chooses inside a thought | Already running, knows what is on Orion's mind | One move per thought and no tools, so it cannot open and compare ideas |
| A chat started on a schedule | Reliable | Choosing by the clock, whether or not anything is free or new |
| Fully organic, any turn opens a project | Most natural | This is today. It has produced one real project, and Juniper suggested that one |
| **Prime starts it, a full turn chooses** | Right moment, with room to think | Can be crowded out of Prime's 3 slots, so it needs a backstop |

**Juniper chose the last one on 2026-12-16.**

1. **Trigger.** A project slot is free and the shelf has at least one idea. Prime's tick then opens one concern, `project_choice:<n>`, through the normal `seat_or_wait` path.
2. **Prime decides when.** Prime may take it on, leave it or drop it, like any other concern.
3. **One full turn chooses.** Taking it on orders one `intention.carry` turn. It is a background Orion turn with dig, not a chat, and it pings nobody. It is shown up to 20 ideas in full (those not shown in full for longest come first) and the rest by title, the wants behind them, the active projects, how past projects ended, and the hecate time left this week.
4. **The answer** is one of: start this idea, finish a card first, pause or drop a project, or choose nothing. Orion gives an order for the top ideas and a reason in their own words. Code checks only facts: a free slot, a complete card, the idea still on the shelf, every id in the order was shown. If the pick is not first in the order, the answer must say why.
5. **Choosing nothing is a real answer.** The question does not come back for 7 days, unless a new idea arrives or a slot opens.
6. **Backstop.** If the trigger has been true for 7 days and no choosing turn ran, the tick orders one directly, as the day letter does. This matters because Prime's waiting list is often nearly full. It is a background turn: it waits for a free model and interrupts nobody. If 3 backstop turns in a row change nothing, the backstop stops until a new idea arrives. Choosing nothing, an invalid answer and a failed turn count as changing nothing. Starting an idea, completing a card, or pausing or dropping a project sets the count back to zero. Code counts from the rows that turn changed, not from its words.

Orion can still run `dig project open` in any turn, including chat. The choosing turn is an added path, not a gate. `open` asks for the same card.

### 4. The plan

Each project folder gets a `PLAN.md`: the original purpose word for word, what is done, the next step, and open questions. The step turn is shown the plan and the last 3 steps, and updates the plan in its commit. If there is no plan, as with the live project, the prompt says so plainly and that step writes the first one. Code never shows an empty plan.

A step that changes other files but not the plan still closes `produced=1`, because the work is real. The step row records that the plan was not updated, and the next prompt says the plan is behind. When there is no plan yet, the prompt asks for the plan and one piece of work in the same step.

A step whose only change is `PLAN.md` closes with `produced=0` and the note "plan only". Hub reads the changed file names between the commits before and after the step.

Every 5th step is a review: Orion compares the work with the original purpose and may stop the project. The step row stores a verdict (`on_purpose`, `drifted` or `stop`), a quote from the original why and the commits looked at. Code refuses a quote that is not in the why or a commit that does not exist. That proves the comparison used the real text. It does not prove the verdict is right. This answers issue #4229.

**How long a project lives.** A step's deadline becomes 7 days from when that step was ordered.

The project has no end date: it ends when Orion closes it, at a review, or when a choosing turn drops it. The limit of one attempt a day stood until issue #4524 set a number: `PRIME_PROJECT_ATTEMPTS_PER_DAY`, shipped at 2 since 2026-12-24.

**Concern ids.** A new project concern's id is 16 characters, as today: the first 8 come from the project, the last 8 from the project and the moment the concern opens. It is checked against held, waiting and finished ids, so it is not handed out twice. The first half names the project, so the one-attempt-a-day check needs no new field on the finished record. That record (`orion:prime:intentions` in Redis) refuses unknown fields, and an older orion-mind that met one would start with an empty list and save over the real one.

Finished records written before the change are still recognised through the old fixed id list. That reader is deleted once no old id is left in the record, which keeps the last 30.

A project concern already held or waiting with a finished id, opened after that run closed, is ended as `displaced` with a note and replaced on the same tick. This writes no finished intention, so it does not use up the day's attempt. If a step was already attempted that day, the replacement comes the next day. That frees the live project.

### 5. A hecate session

1. Prime takes on a step for a project whose card says `needs_hecate`. Code checks this week's count and hours, and the heat (below).
2. hecate is woken, and the session waits until its model answers a real request. If it does not, the session ends and the failure is recorded.
3. Steps run one after another on the `agent-deep` lane until Orion is finished, the plan has no next step, or minute 150. No step may run past minute 150, which leaves 30 minutes to close.
4. Shutdown happens only if the session row says `woken_by = session` and no one else is using hecate. hecate is first marked as resting, so the GPU pool gives out no new work there. Then the pool's live state is read for any lease on `agent-deep` that is not this session's, including one older than the session. If one is still running after 15 minutes, hecate stays on, the resting mark is removed and Juniper is told. 15 minutes is deliberate: the rest record drops its own mark after 30 minutes on a machine that never went quiet. Another lease always wins over the 180 minutes: the limit ends Orion's steps, never someone else's work. The leases seen and the decision are written on the session row, which Orion can read.
5. The session row holds its state, its end time and when closing began. A regular check in orion-durable-runs on athena does the closing, the lease check and the shutdown, and ends any session past its time. The step turn and orion-mind do none of it. The time is in the database, not in a process, so a restart of orion-mind or of orion-durable-runs does not lose it. If orion-durable-runs stays down, nothing enforces the limit until it is back.

**Heat.** No session starts while the cabinet is at 32 C or more, and a running one ends at 34 C. Both lines come from `orion/autonomy/thermal_gate.py`. The start uses its `thermal_state` verdict, so after 32 C a start waits until the cabinet is back at 30.5 C. The end compares a fresh reading with the 34 C critical line, and an ended session does not restart.

That gate allows work when it has no reading. A hecate session does not. With no reading, one older than 300 seconds or one with no known age, no session starts and a running one starts no new step. After 15 minutes without a fresh reading the session ends. The session row stores each verdict that stopped something (`state`, `reason`, `degraded`). Peak temperature stays empty when there was no reading, never zero.

The cabinet sensor barely sees hecate: its heat goes to the top of the closet, where no limit has ever been set. Part 3 measures the closet's rise during real sessions, and a closet limit must exist before part 4.

The limit lives in one config file: 3 sessions per 7 days, 180 minutes each, counted from wake to shutdown. A refusal prints the number that caused it. Wake is the first heartbeat after the session asked for hecate. The check in orion-durable-runs writes it on the session row as `woke_at`, with where it came from (heartbeat, or in part 4 the power command), and the first real model answer separately as `ready_at`. The minutes hecate spends starting up before that heartbeat are not counted. Part 3 measures them.

**Who woke hecate.** A heartbeat shows that hecate is up, never who did it. `woken_by` is `session` only when the management board said hecate was off just before this session sent its own power command, and the board accepted it. It is `juniper` when the rest record holds her wake request. Anything else is `unknown`. Only `session` may ever shut hecate down. In part 3 no session has a power command, so none can write `session`, and Juniper does every shutdown. When a part 3 session ends, she is told.

If Juniper already has hecate on for herself, steps may use it, but the session never shuts it down. That session still counts as one of the 3, and its time counts from its first step to its last. So the hours shown to Orion are never more than what is left.

Waking and shutting down are chosen acts, so both go through cortex. The verb would accept Orion for hecate only, inside a session with time left. That check lives inside the rest act. The shared `origin_refusal`, which also guards the car body, does not change. circe stays Juniper's.

### 6. Ending

Orion marks the project done, paused or dropped, with a closing note. The next choosing turn reads those notes. A dropped project is not counted as a failure.

## Proposed schema / API changes

- New table `orion_project_idea`: title, why, `from_want_id`, the turn that wrote it, and the card.
- `orion_project`: new nullable columns `idea_id` and `close_note`. No constraint changes.
- `orion_project_step`: new nullable columns: whether the plan was updated, and for the review the verdict, quote and commits.
- New table `orion_project_choice`: ids shown in full, ids shown by title, the full order, ids shown but not ranked, the pick or "nothing", the reason, the turn's correlation id, and what started it (`prime` or `backstop`). The reason is Orion's words, not evidence. The checkable parts are the ids and which project got the next step.
- New table `orion_project_session`: state, asked, wake, ready, end-by, closing and shutdown times, `woken_by`, steps run, leases seen at shutdown, the heat verdict that stopped anything, peak temperature or empty, how it ended.
- Orion gets read access to the new tables when they are made, after Juniper's yes to the grants.
- `IntentionSource` gains `project_choice`, with an adapter beside `project_step.py`.
- `dig project` gains `idea`, `scope`, `choose` and `plan`.
- `skills.mesh.rest.v1` gains a narrow Orion path for hecate (part 4 only).

## Files likely to touch

`orion/dig/project.py`, `orion/prime/project_concerns.py`, `orion/prime/intention_sources/`, `orion/schemas/intention.py`, `services/orion-mind/app/prime_loop.py`, `services/orion-hub/scripts/intention_order.py`, `orion/rest_mode/act.py`, `config/integration/organs.yaml`, one additive migration per part.

## Proposal mode

| Question | Answer |
|---|---|
| Capability | Orion keeps ideas, chooses projects, carries a plan across steps, and can power hecate for a limited time |
| Data touched | The project tables, project folders, Prime's concerns, hecate's power |
| Privacy boundary | None between Orion and Juniper. Nothing leaves the house |
| Proving trace | One id from the choosing turn to the choice row to the first step. For hecate: wake, model answer, steps, power off |
| Dangerous failure | hecate left on, or shut down while Juniper is using it |
| Roll back | `ORION_DIG_PROJECT_ENABLED` off opens no new project concerns and refuses steps. A concern already held keeps its slot until it fades, at most 24 hours. Ideas never hold a slot. Removing Orion's path from the verb stops power control. Tables stay |

## Non-goals

No scoring formula. No automatic turning of wants into projects. No circe power control. No more than 3 active projects. No new chat surface.

## Acceptance checks

1. A project opened 30 days ago still gets a step (test, then live on `proj_cd9565849021`). A test also takes a step on after more than 20 other concerns have ended, so a reused id fails it. Another test loads the live stuck state (a held concern whose id is already finished) and expects a fresh concern that can be taken on the same day. It must fail with today's id list, which hands out a second finished id.
2. A step prompt contains the plan's next step, or says there is no plan. A commit with work and a plan update closes `produced=1`. Work without a plan update closes `produced=1` and is marked. A plan-only commit closes `produced=0`.
3. A free slot and one idea open exactly one choice concern. No free slot or an empty shelf opens none.
4. "Choose nothing" stays quiet for 7 days, and a new idea ends the quiet.
5. The backstop fires after 7 days with no choosing turn, and not before.
6. Live: one `orion_project_choice` row with a reason, followed by a first step in that project.
7. A 4th session in 7 days is refused, and a session is ended at 180 minutes, also when orion-durable-runs restarts in the middle or during closing. With another lease running, hecate stays on past minute 180.
8. Live: hecate on, steps run, hecate off, with the power state read from its management board. Watts do not prove it: hecate draws about 96 W while it is off.
9. A session never shuts hecate down unless `woken_by` is `session`. Tests cover `juniper`, `unknown`, and a hecate that was already on when the command was sent.
10. With no fresh cabinet reading, no session starts, and a running one starts no new step and ends after 15 minutes.

## Build order

1. **Keep projects alive:** issue #5258, issue #5263 and the plan.
2. **Choosing:** shelf, card, choosing turn, backstop.
3. **hecate sessions with Juniper doing the power.** Proves the steps and the time count.
4. **Orion's power switch** for hecate, after the rest-mode power work and issue #5110.

## Missing questions

None block part 1. To check before later parts:

- Part 2: the attention winner test runs until about the end of January and watches what Prime does. Check its rules before adding a concern kind.
- Part 2: build the limit Juniper set, projects hold at most 1 of Prime's 3 slots (issue #4913). No code enforces it yet. The choice concern shares the slot, and the one that has gone longest without it goes next. A choice concern makes no bid, like project concerns today, so it can wait.
- Part 4, UNVERIFIED: Juniper switches hecate on from carbon-x1 with `ipmitool`. It is not installed on athena, and nobody has tried it from there. Also unknown: whether athena can switch hecate on through its management board, and whether hecate's model starts by itself after power-on.

## Recommended next patch

Part 1. It is small, and without it every project Orion picks stops after a week, or sooner.
