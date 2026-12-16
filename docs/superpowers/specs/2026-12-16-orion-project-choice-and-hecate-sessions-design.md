# How Orion picks a project, works on it, and uses hecate for it

Status: PROPOSAL, nothing built. Juniper asked for this design on 2026-12-16.
Builds on: `2026-12-06-orion-projects-sandbox-swing-b-design.md`, its slice 2, and Part C of `2026-11-15-orion-integration-and-a-life-design.md`. Power control builds on `2026-12-15-orion-rest-mode-design.md`.

## Arsonist summary

Orion can already open a project and take steps on it. Three things are missing: a place for ideas before they are projects, a way to choose between them, and a plan that carries from one step to the next. This adds those to the existing project table, concerns and carry turn. No new service, no scoring formula, no second scheduler.

**How Orion chooses, in one line:** ideas arrive organically, Prime decides when to choose, and one full Orion turn does the choosing. A weekly backstop covers the case where Prime never gets to it.

## Juniper's decisions

- 2026-11-15: Orion chooses projects with no veto. At most 3 are active.
- 2026-12-16: Orion may use hecate for projects up to 3 times a week, up to 3 hours each, without asking.

## Current architecture (read 2026-12-16)

- `orion_project` holds active, paused and closed projects. There is no state before "active".
- Prime's tick opens one concern per active project. When Prime takes it on, Hub orders one `intention.carry` turn in the project's folder. A new commit closes the step as `produced=1`.
- The only real project, `proj_cd9565849021`, got 3 such steps between 12-08 and 12-16. It is capped at one attempt a day until issue #4524.
- The step prompt holds the title, the why and the folder. It does not name the last step or the next one.
- `orion_want_event` holds 41 wants. Nothing leads from a want to a project except Orion running `dig project open` by hand.
- A step's deadline is 7 days after the project opened, so every project stops after a week (issue #5258).
- A Prime thought makes at most one move. It can take a concern on, but it is not a working turn with a folder and tools.
- `skills.mesh.rest.v1` refuses a request that starts from Orion. No code powers a machine on or off.

## The design

### 1. The shelf: ideas arrive organically

Any Orion turn can run `dig project idea "<title>" --why "<why>" [--from <want_id>]`. It writes an `orion_project` row with status `idea`: no folder and no slot. There is no limit on ideas. Nothing reads chat or wants and creates ideas for Orion.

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

**Recommended: the last one.**

1. **Trigger.** A project slot is free and the shelf has at least one idea. Prime's tick then opens one concern, `project_choice:<n>`, through the normal `seat_or_wait` path.
2. **Prime decides when.** Prime may take it on, leave it or drop it, like any other concern.
3. **One full turn chooses.** Taking it on orders one `intention.carry` turn. It is a background Orion turn with dig, not a chat, and it pings nobody. It is shown the whole shelf, the wants behind it, the active projects, how past projects ended, and the hecate time left this week.
4. **The answer** is one of: start this idea, finish a card first, pause or drop a project, or choose nothing. Orion gives an order for the top ideas and a reason in their own words. Code checks only facts: a free slot, a complete card, the idea still on the shelf.
5. **Choosing nothing is a real answer.** The question does not come back for 7 days, unless a new idea arrives or a slot opens.
6. **Backstop.** If the trigger has been true for 7 days and no choosing turn ran, the tick orders one directly, as the day letter does. This matters because Prime's waiting list is often nearly full.

Orion can still run `dig project open` in any turn, including chat. The choosing turn is an added path, not a gate. `open` asks for the same card.

### 4. The plan

Each project folder gets a `PLAN.md`: the original purpose word for word, what is done, the next step, and open questions. The step turn is shown the plan and the last 3 steps, and updates the plan in its commit. Every 5th step, Orion compares the work with the original purpose and may stop the project. This answers issue #4229.

### 5. A hecate session

1. Prime takes on a step for a project whose card says `needs_hecate`. Code checks this week's count and hours.
2. hecate is woken, and the session waits until its model answers a real request. If it does not, the session ends and the failure is recorded.
3. Steps run one after another on the `agent-deep` lane until Orion is finished, the plan has no next step, or the time is up.
4. Shutdown happens only if this session woke hecate and no one else is using it.
5. A timer on athena enforces the 3 hours, so a crashed turn cannot leave hecate on.

The limit lives in one config file: 3 sessions per 7 days, 180 minutes each, counted from wake to shutdown. A refusal prints the number that caused it. If Juniper already has hecate on, steps may use it, but the session never shuts it down.

Waking and shutting down are chosen acts, so both go through cortex. The verb would accept Orion for hecate only, inside a session with time left. circe stays Juniper's.

### 6. Ending

Orion marks the project done, paused or dropped, with a closing note. The next choosing turn reads those notes. A dropped project is not counted as a failure.

## Proposed schema / API changes

- `orion_project`: status gains `idea`; new nullable columns for the card, `from_want_id` and `close_note`.
- New table `orion_project_choice`: what was shown, the order, the pick or "nothing", the reason, the turn's correlation id, and what started it (`prime` or `backstop`).
- New table `orion_project_session`: wake, ready and shutdown times, who woke hecate, steps run, how it ended.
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
| Roll back | `ORION_DIG_PROJECT_ENABLED` off stops projects. Removing Orion's path from the verb stops power control. Tables stay |

## Non-goals

No scoring formula. No automatic turning of wants into projects. No circe power control. No more than 3 active projects. No new chat surface.

## Acceptance checks

1. A project opened 30 days ago still gets a step (test, then live).
2. A step prompt contains the plan's next step, and the following commit updates the plan.
3. A free slot and one idea open exactly one choice concern. No free slot or an empty shelf opens none.
4. "Choose nothing" stays quiet for 7 days, and a new idea ends the quiet.
5. The backstop fires after 7 days with no choosing turn, and not before.
6. Live: one `orion_project_choice` row with a reason, followed by a first step in that project.
7. A 4th session in 7 days is refused, and a session is ended at 180 minutes.
8. Live: hecate on, steps run, hecate off, with the power-off confirmed by its management board.
9. A session never shuts hecate down when Juniper woke it.

## Build order

1. **Keep projects alive:** issue #5258 and the plan.
2. **Choosing:** shelf, card, choosing turn, backstop.
3. **hecate sessions with Juniper doing the power.** Proves the steps and the time count.
4. **Orion's power switch** for hecate, after the rest-mode power work and issue #5110.

## Missing questions

None block part 1. To check before later parts:

- Part 2: the attention winner test runs until about the end of January and watches what Prime does. Check its rules before adding a concern kind.
- Part 2: issue #4913 asks whether projects may fill all 3 of Prime's slots.
- Part 4, UNVERIFIED: whether athena can switch hecate on through its management board, and whether hecate's model starts by itself after power-on.

## Recommended next patch

Part 1. It is small, and without it every project Orion picks stops after a week.
