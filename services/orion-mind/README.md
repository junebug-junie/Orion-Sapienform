# orion-mind

FastAPI service exposing `run_mind()` (`orion.mind.v1.MindRunRequestV1` -> `MindRunResultV1`). This README does not attempt to cover the whole service -- it documents one specific, verified piece: the `llm_surface_instability` metacog trigger, added here because `services/orion-equilibrium-service/README.md`'s trigger-taxonomy documentation flagged this as the one real `MetacogTriggerV1` producer living outside that service with no README coverage anywhere (2026-07-21).

## `llm_surface_instability` metacog trigger

`app/uncertainty_metacog.py`'s `maybe_publish_llm_surface_instability_trigger()` fires an *advisory* `trigger_kind=llm_surface_instability` metacog trigger when an LLM response's own logprob telemetry looks unstable -- not a factual-confidence signal, a language-surface-instability one. Gated by `MIND_LLM_UNCERTAINTY_METACOG_ENABLED`.

**Flipped on 2026-08-11**, same call as `EQUILIBRIUM_METACOG_INSIGHT_TRIGGER_ENABLE`/`FLOW_TRIGGER_ENABLE` in `services/orion-equilibrium-service/README.md` -- see that file for the full context (an 11-day mesh outage meant no live window existed to judge any of these advisory triggers until now).

Fires (`should_emit_llm_surface_instability()`) when, off the response's `llm_uncertainty` telemetry dict:
- `unstable_span_count >= 1` (reason: `unstable_span`), or
- `mean_top1_margin < 0.75` (reason: `low_mean_margin`), or
- `low_logprob_token_count / token_count_observed > 0.15` (reason: `high_low_logprob_ratio`)

Never fires if `llm_uncertainty.available` is falsy or `token_count_observed <= 0` (reason: `unavailable`/`no_tokens`). `pressure` on the trigger is `min(1.0, low_logprob_token_count / token_count_observed)`; `upstream` carries the full `llm_uncertainty` dict, the phase name, and the specific `instability_detail` reason string.

**Unlike every trigger documented in `orion-equilibrium-service`'s README, this one bypasses equilibrium's gate logic entirely** -- `_publish_metacog_trigger_async()` publishes `MetacogTriggerV1` directly onto `MIND_METACOG_TRIGGER_CHANNEL`, which defaults to `orion:equilibrium:metacog:trigger` (the same channel equilibrium-service's own `_publish_metacog_trigger()` writes to for `orion-cortex-orch` to consume). There is no confidence/level floor here the way `relational`/`telemetry_anomaly` have -- the three boolean/threshold conditions above are the only gate.

| Env | Default | Purpose |
|-----|---------|---------|
| `MIND_LLM_UNCERTAINTY_METACOG_ENABLED` | `true` | Master gate |
| `MIND_METACOG_TRIGGER_CHANNEL` | `orion:equilibrium:metacog:trigger` | Publish channel -- shared with equilibrium-service's own triggers, not a dedicated inbound channel |
| `ORION_BUS_URL` | `redis://100.92.216.81:6379/0` | Bus connection (fresh `OrionBusAsync` per publish, one-shot connect/publish/close). Was stale (`redis://redis:6379/0`) in this table and in `settings.py`'s code-level default before the service-heartbeat rollout fixed it -- the checked-in `.env_example` already had the correct value. |

## Bus-native heartbeat

Publishes a `SystemHealthV1` heartbeat to `orion:system:health` every
`HEARTBEAT_INTERVAL_SEC` (default 10s), on its own independent bus connection via
`app/main.py`'s FastAPI `lifespan` (this service had no `lifespan` at all before this patch).
Separate from the LLM-gateway RPC bus connections used by `MIND_LLM_USE_BUS`. See
docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.

## RPC-health snapshot publish (2026-09-24)

Every LLM call (`MIND_LLM_USE_BUS`) opens its own short-lived bus to
`orion:exec:request:LLMGatewayService` and closes it afterwards, so its timing tally used to
vanish with it. Each call now folds its tally into one process-wide sink
(`app.llm_client.RPC_HEALTH_SINK`, in the `finally` that closes the bus, so timeouts and
errors count), and a separate long-lived bus opened in the FastAPI `lifespan` publishes it
every `RPC_HEALTH_PUBLISH_INTERVAL_SEC` as an `RpcHealthSnapshotV1` on
`orion:rpc_health:snapshot` (`instance=main`, organ `rpc_health_mind`).

| Key | Default | Meaning |
| --- | --- | --- |
| `RPC_HEALTH_PUBLISH_ENABLED` | `true` | start the publisher |
| `RPC_HEALTH_PUBLISH_INTERVAL_SEC` | `30` | window length |
| `RPC_HEALTH_CHANNEL_LATENCY_ENABLED` | `true` | include the per-hop `channel_latency` breakdown |

Rollout is consumer-first: the schema is `extra="forbid"`, so rebuild
`orion-signal-gateway` and `orion-equilibrium-service` on PR #2312's build before deploying
this service with `RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true`.

## The curiosity replica: loop-library instance #2 (2026-11-04)

A small planner beside Prime. Design: `docs/superpowers/specs/2026-11-04-curiosity-replica-design.md` (patch 3).
Code: `app/replica_loop.py` (I/O) and `orion/curiosity/replica/` (pure: candidates, plan check, frame, grading).
Identity: actor and family `curiosity.replica` (tier 2, lane chat), Redis key `orion:curiosity:replica:state`,
settings `CURIOSITY_REPLICA_*`, logs `curiosity_replica_*`.

- **Woken by Hub.** On a replica-arm curiosity run Hub publishes a plan request on
  `orion:curiosity:replica:plan:request`. The listener queues it and wakes the loop.
- **Bids, then thinks once.** The loop bids `curiosity.replica` every tick until it goes ahead (funded, or a lane-full
  `capacity_reserved` deferral with a positive net, which queues at the GPU pool) or until there is no
  time left for one model call before Hub's deadline (90 s, 5 s margin). Then it answers `unfunded` or
  `model_failed`, so Hub records the real reason. One call on route `prime` (the warm chat lane), seat wait cut
  so the answer lands in time.
- **Reads (its frame):** the candidates from the request; Hub's last investigate runs and their spend-log scores;
  the stale ids; Prime's published concerns view (`orion:prime:concerns`, which Prime now writes on every save)
  and any regulate signal on curiosity (arm hidden); the pending focus; the newest chat-history compactor digest
  (card summary + journal title, with its age; no raw chat); its own last plans (picks tested, nats moved,
  fallbacks). A failed read is a named gap. Postgres reads use `CURIOSITY_REPLICA_PG_DSN`, read-only.
- **Answers** on `orion:curiosity:replica:plan:result:<correlation_id>` with 3-5 picks, checked first with the
  same `validate_plan` Hub runs. A stance on a PRIME focus or signal is an answer to Prime (below), delivered
  before the plan result so a refused focus has left the slot before Hub takes it.
- **Its act** (`infer`) opens when the model is reached. A plan that cannot be used closes 0 at once. A used plan
  stays open and closes on its run's score: 1 when the run moved at least one belief (`realized_nats > 0` on a
  completed turn), the number the three-arm test scores.
- **Never reads Prime's state** (a test checks the module has no reference to it).
- Off: `CURIOSITY_REPLICA_ENABLED=false` (Hub's replica-arm runs then time out to the rule order).
- Eval: `orion/curiosity/replica/evals/run_replica_frame_eval.py` (live inputs captured 2026-11-04).

### The replica answers Prime (patch 4, design section 9)

- **What it answers:** each of Prime's acts on curiosity, once: a focus question Prime queued (never Juniper's,
  never one Orion chose in a conversation), or a regulate signal on `durable.curiosity_investigate`. With
  **support**, **challenge** or **refuse**, always with a one-sentence reason.
- **When:** inside a plan (its `focus_stance` / `signal_stance`), or between runs: the tick watches the signal
  hash (every tick) and Hub's pending focus row (every 60 s, read-only Postgres); a new Prime act wakes ONE reply
  thought (bid, one short call, a stance-only frame) even with no plan request.
- **Every answer is an act:** actor `curiosity.replica.answer` (its own actor: answers stay out of the
  `curiosity.replica` family's history; nothing bids as it, so it has no families.yaml entry), verb `ask`, parent = Prime's act, closed at once; the note starts with the stance (`refuse: <reason> | ...`).
- **What it does:** refuse a focus -> the RPC `orion:curiosity:replica:focus_refusal:request` (Hub runs
  `refuse_focus`; the focus is not shown to the run). Refuse a signal -> `PrimeChargeRefusalV1` next to the
  signal in `orion:prime:regulate:durable.curiosity_investigate`; the market stops applying the charge from the
  next bid. Challenge -> Prime is shown the reason. Delivered challenges and refusals go in Redis
  `orion:curiosity:replica:replies` (written on every save), which Prime reads for its frame's ORGAN REPLIES
  section and its settle notes.
- **Caps:** `CURIOSITY_REPLICA_ANSWERS_PER_DAY` (3) in any 24 h, `CURIOSITY_REPLICA_ANSWER_REFRACTORY_SEC` (1800)
  apart, never an answer to an answer.
- **Every answer is delivered.** The random holdback ended on 2026-12-30: its draw and its two settings are gone.
- **Guard:** its frames show its own refusal rate over its last 20 answers;
  `scripts/analysis/curiosity_replica_answers_readout.py` reports it daily (above 50% for 14 days: back to Juniper).
- Off: `CURIOSITY_REPLICA_ANSWERS_ENABLED=false` (stances recorded on the plan row only; Prime shows no section).
- **Deploy order:** orion-durable-runs (its chronicle must accept a reply thought with no stored arm, or that thought
  stays out of the now; and the market must read a signal refusal before one is written; an old market
  keeps charging while the replica records the refusal as delivered), then orion-hub (the focus refusal
  listener; without it a refusal fails fast as not delivered), then orion-mind.
- **Rollback:** switch answering off first (above). Code from before 2026-12-30 cannot read an
  answer saved after it (it wants an `arm`), so that rollback also starts the replica empty. Rolling orion-mind code back past this patch makes the older
  replica refuse its saved state (three new fields, `extra="forbid"`): it starts empty, and its open plan acts
  expire at the ledger horizon ungraded. The replies view expires on its own after 48 h.
- A reply thought that is not funded, or that its act gate refuses, waits 5 minutes before it bids again. A plan
  request that arrives during a reply thought and runs out of time says so in its fallback reason.
- A focus refusal whose reply is lost is settled from the focus row (read-only): the request carries `not_after`
  and Hub writes nothing after it.

## Orion Prime 2A: the resident loop (2026-10-30)

orion-mind keeps thinking between conversations. Design: `docs/superpowers/specs/2026-10-29-orion-prime-design.md`
(PR #2980), rollout step 2A. Code: `app/prime_loop.py` (Prime's I/O), `orion/prime/` (pure logic) and, since
2026-11-04, the loop library `orion/mindloop/` (the tick, Juniper-first yield, the bid, the model call with seat
wait, no-model backoff and starved route, the thought act, act publishing, state in Redis). Prime is the library's
instance #1 (`PrimeRuntime(MindLoopRuntime)`); the curiosity replica is #2 (below). The move changed no behavior:
`tests/test_prime_replay.py` replays recorded tick sequences against a golden recorded before the move, and loads
the live persisted state captured from Redis on 2026-11-04.

**What it does.** Every `PRIME_TICK_SEC` a CPU-only tick reads the body (durable-runs `GET /physiology/state`)
and attention (`GET /temporal-self/frame`) and records what changed: one of Prime's own questions settled, a concern
faded, or first wake. The 6-hour quiet floor is deleted (2026-11-16): a **need** wakes Prime instead (see "Hunger"
below). Attention moving (since 2026-11-03) and
the set of binding body constraints changing (since 2026-11-04) are **not** changes: both are shown in every frame,
but neither wakes Prime. Both drove concern churn (attention: 22 of 38 drops said "attention has moved"; binding, live
11-03: 26 thoughts in 12 h, 21 did nothing, all 4 drops said "lane X is no longer binding"). Replayed on live data the
rate is about 5 thoughts a day. Every thought's act note starts with `woke: <what woke it>`.
**Hunger (integration design Part B, `orion/prime/hunger.py`, `PRIME_HUNGER_NEEDS_ENABLED`, ships on).** Needs with
content wake Prime: `horizon` (a held concern or promise past three quarters of its life, or a funded event want Prime
does not hold past three quarters of its window), `surprise` (another organ's uncited experience with surprisal at least
ln 2 and above its own source's 30-day 90th percentile) and `connection` (Juniper silent longer than her own usual gap
between conversations) and `learning` (a cabinet or office forecast's skill against its baseline moved this week,
past Student's 5% cut and 0.05: orion-prediction `GET /learning-progress`, drive 1 - p, one wake per move, choice-as-EFE Step 1). Drives are 0 at rest; the strongest damped need at `PRIME_HUNGER_THRESHOLD` (0.5) wakes Prime.
Guards: a thought that changes nothing halves the needs it was shown (unless it answered that need), recovering over the
need's own horizon; at most `PRIME_HUNGER_DAILY_BUDGET` (24) thoughts in any 24 h, after which only a change wakes
Prime; the same content line wakes Prime again only after its drive rose 0.1 from its lowest point since. Surprise and
connection come from durable-runs `GET /temporal-self/hunger?organ=prime` every `PRIME_HUNGER_READ_SEC` (300 s). The
frame shows the needs' content lines (no numbers) under WHAT IS PULLING AT YOU; a need's experience is pinned into the
now read (`include=`), so it can be cited. When a need wakes Prime the bid carries `salience` = its damped drive (no
`event_ref`: that would list Prime's own bid as an event for Prime). **The trace:** a need-woken thought's act close note (`grammar_acts.outcome_note`, also the
`prime_thought` experience label) starts `woke: need:<name> <ref>` (with a pending change too: `woke: need:<name> <ref> (also: <changes>)`;
`orion.prime.hunger.parse_woke_need`); a
change-woken one starts `woke: <changes>` as before. Off: no needs, Prime wakes on changes only (the floor is not
restored). Replay on live data: `orion/prime/evals/run_prime_hunger_replay.py`.
**The catch-up: what happened, in order (`orion/prime/stretch.py`, `PRIME_CATCHUP_ENABLED`, ships on).** The now below is
a glance; this is the stretch. Each thought reads durable-runs `GET /temporal-self/catch-up?run_ref=prime_thought:<id>` into
the frame section WHAT HAPPENED, IN ORDER: the finished episodes Prime has not been shown yet, oldest lived first, at
most 12, with the gaps between them and what the senses counted there. The thought's act note ends with
`shown_episodes: <ids>` (that list is the proof of reading), and the read is closed with `POST /temporal-self/now/use`.
Only a closed read marks episodes read, by id, so closing 12 never skips the 13th; a try that never reached the model
closes nothing. On every tick Prime also looks (no `run_ref`: nothing is stored) and publishes the unread count and the
latest beat to Redis `orion:prime:stretch` (`PrimeStretchViewV1`), which the Prime block shows as one
`[stretch:<id>]` line. Reading never wakes Prime and adds no field to its saved state. A failed read closes nothing and the
frame says the stretch was not read. Design: `docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md`, patch 1.

**Why a thought woke, as data (`orion/prime/wake.py`, issue #5156).** Each waiting change is a record: its sentence, a code
from a fixed list, the stored record behind it and a time. A thought's act note ends with `wake_data: {...}`, and the
`prime_thought` experience carries it as `wake_road` (`hunger`, `change` or `agenda`), `wake_reason`, `wake_ref` and `wake_also` (everything
else that waited). Hunger goes before a change; the oldest change is the reason. The 24 a day are the `hunger` rows plus
the `change` rows. A permission answer has no `wake_road`. A call that records a change with no listed code fails
`orion/prime/tests/test_prime_wake.py`; a reason outside the list is stored as `unlisted`.
`wake_dropped` counts changes the list of 20 had no room for. `wake_unreadable` means wake data was there and did not read;
a row with no `wake_` key had none.

**Presence and activation (`orion/prime/presence.py`, `PRIME_PRESENCE_ENABLED`, ships on).** Presence is `off` or `present`.
Activation is `low_activity`, `gathering` (a relevant event whose stored record no tick has read yet), `wake` (a thought is
under way). DEEP WORK of the design is not in the code until an investigation can produce it. A thought never changes presence. While the body reads `strained` or
`unknown`, activation stays at `low_activity`, except for a thought. The reason says which: `body_holds_down` is strained,
`body_unread` is no usable reading, and each stored change carries the level read (`body`).
A reading that stops (`body_unread`) or comes back (`body_read`) is stored even when nothing else moved, but not while Prime is off: the row of coming back on carries the level. The value is saved to Redis
`orion:prime:presence:latest` on every save, and every 15 s while a thought waits or runs, for no longer than one thought may
take. **A reader must use `orion/schemas/presence.py` `presence_now`: no save for 3 ticks (45 s) means off.**
`GET /presence` answers that way. Each change goes out on `orion:prime:presence` and is stored by orion-durable-runs in
`prime_presence_event`.

**The OFF switch** is Juniper's: the Prime button in Hub's Operator Tools (Redis `orion:prime:presence:switch`). The stored
change says what wrote it (`switched_by`: the door and the client address; Hub has no login) and the reason typed
(`switched_why`). A lost switch key does not turn Prime back on. Off: a thought
under way finishes, then Prime starts no thought, orders nothing and lets nothing expire. Turns are still heard; they wait in
`orion:prime:presence:heard` (400 at most) and are taken in when Prime is back.
Permission answers for Claude's tools go on. Back on: the time limits of concerns and of work Prime took on move forward by
the pause. The age of a question sent to curiosity does not move: its run goes on in Hub. The day letter's deadline does not
move either: a letter whose deadline passes while Prime is off is missed. Back on, each day that got no letter is recorded, and
the next letter names it.

**Deploy and roll back.** orion-hub, orion-durable-runs and orion-harness-governor read Prime's saved state and refuse a shape
they do not know. Rebuild those three before orion-mind (`scripts/service_rebuild_paths.yaml` does). To go back to an
orion-mind from before issue #5156: stop orion-mind, run `scripts/prime_state_to_plain.py --redis-url <url> --apply`, then start the
old image. Without that step Prime starts empty and loses the concerns it holds.

**The work agenda (issue #5158, `app/prime_agenda.py`, rules in `orion/prime/agenda.py`, on when `PRIME_EXPLORER_URL` is set).** What the
explorers and sentinels found, grouped into threads that Prime can answer. orion-mind alone writes it: Redis `orion:prime:agenda`
(`PrimeAgendaV1`), with a nudge on the bus channel of the same name after each change, and a save every minute so that `as_of` shows it is alive.

- **Read.** `GET /exploration/findings` on orion-explorer, at once after `orion:exploration:finding` and every minute, always from 72 h back.
  What Orion holds comes from orion-durable-runs `GET /working-context`. When that can not be read, Prime's own concerns and open questions count.
- **Guesses that keep going wrong.** In the same minute, `GET /expecting/findings` on orion-durable-runs: three misses on one thing with no known
  cause come as three findings of one thread, so Prime is asked once. When that can not be read, the log says `prime_misses_unread` and the
  explorers' findings go on.
- **An agenda that can not be read is never replaced.** Nothing is admitted, answered or saved, `GET /agenda` answers 503 with the reason, and
  the frame says so. A value that does not parse stays until someone repairs or removes the key.
- **Wakes.** Hunger goes first, then a change, then a ripe thread. At most `AGENDA_DAILY_BUDGET` (8) in 24 h on a list of its own. Also held by the
  5-minute spacing, a Juniper turn, the self-monitor, the body bid, and a strained or unread body. A thread that is held stays ripe and presence
  stays `gathering`. `AGENDA_WAKES=false`: findings are kept and shown and start nothing.
- **OFF.** Nothing is read or admitted, and the clocks stop. Juniper's answers still count.
- **The frame** has WHAT YOUR PROCESSES ARE DOING in every thought (`orion/prime/processes.py`, reads in `app/process_reads.py`). A part that is empty
  says so, and a part that could not be read says that. The mode of a look is never read.
- **Answers.** `threads` in Prime's reply: keep, set aside, join, split, accept, each read alone. A bad one becomes a line in the next frame. An
  answer may carry directions for the next look from that thread (`prefer_refs`, `avoid_refs`). The reply template in the prompt shows the
  two fields, because Prime did not use them while they were only described in a paragraph: replayed on 7 real agenda wakes on 2026-12-23,
  0 of 35 thread answers carried directions without fields in the template and 10 of 21 with them. A `domains` list on Prime's thread answer
  is left out and told: it takes every start outside it out of the draw until a widen, Prime is not shown the domain of a start, and in that
  replay 23 of the 37 answers that gave domains cut a start of their own thread. Narrowing by domain is the `steer` move's (and Juniper's
  `POST /agenda/{id}/answer` still takes it). A ref named in both lists is left out of both and told. The log line `prime_agenda_answered`
  and the thought's note carry `directed=N`: the answers that named a ref, not the ones that copied the template's empty lists. And
  the act's close note carries the direction ids after its 500 characters (` | directions: <id>, <id>`, whole ids only, a steer's too).
  orion-explorer writes the same id on the look it opens (`asked_by = agenda_direction:<id>`), so the two can be paired from the act
  ledger alone. `not_carried_out=N` counts answers that were lost; `left_out=N` counts fields that were trimmed from an answer that
  stood, and the lost ones are listed first. In the frame, a look that an answer opened is marked "opened because an answer said to look
  somewhere first" and is listed before other looks. Two
  larger moves: `commission_look` and `steer`, both verb `look` in the act ledger. No share of them is held back at random.
- **`commission_look` runs through cortex** (`skills.exploration.commission_look.v1`). orion-mind waits up to 20 s for orion-cortex-exec, whose verb posts
  the look back to `POST /agenda/looks`. Only a look this process waits for is taken. No answer in time is not a yes and is not tried again.
- **`investigate` and `request_review`** (issue #5159, step 7b) exist only while `PRIME_INVESTIGATIONS_ENABLED` or `PRIME_REVIEW_REQUESTS_ENABLED` is on. Both
  ship off. Off, neither is in the prompt, and an answer that names one is told what it is told of any unknown move. On: Prime asks a question about one thread; for a
  review it also names one finding. The request is saved on the agenda (`PrimeAgendaV1.work`), then sent through cortex (`skills.exploration.commission_work.v1`)
  to orion-durable-runs, which runs it for up to a day. orion-mind reads how it stands once a minute from `GET /exploration/commissions`, so a restart or a lost
  reply loses nothing: work nobody knows after 5 minutes has failed, and says so. The answer is shown under WHAT YOU ASKED ABOUT A THREAD. A finished investigation makes its
  thread ripe once (`thread:investigation_closed`), so it can start one thought; a review, a refusal and a failure wait for the next one. An answer never counts
  as support for a thread. The act (verb `look`) closes as produced when an answer came back, whatever it says.
- **Accept** is also told to orion-prediction (`POST /scouts/regions/{id}/accept`), for up to 2 h until it has it.
- **`POST /agenda/{id}/answer`** is Juniper's: `{action, reason, item_ids, with_thread_id, prefer_refs, avoid_refs, domains}`, where the id is a thread or the
  `request_id` of a look. Other containers get 403 (`app/caller.py`). Hub runs on the host and reaches it at `http://127.0.0.1:6611`: the port is
  published on 127.0.0.1 only, so nobody else arrives as the host. 409 says why the rules refuse it.

**Earlier hunger reads.** When orion-durable-runs says on `orion:temporal_self:surprise` that it stored a surprise hunger counts,
the next tick starts at once and reads hunger. The message carries ids only. Without it, the read happens at its usual time
(`PRIME_HUNGER_READ_SEC`).

**Orion's now (integration patch 3).** Each thought reads durable-runs `GET /temporal-self/now?organ=prime&since=<last
thought - 120 s>` into the frame section WHAT YOUR ORGANS LIVED SINCE YOUR LAST THOUGHT (at most 24 experiences of other
organs, a seat for every organ since #4752, each with `[experience:<id>]`, salience, refs). Prime cites what it used with `refs: [{"kind": "experience",
"id": ...}]`; at the thought's close the shown cites (at most 3) go to `POST /temporal-self/now/use` with the read's
`shown_id`. The now off (404, `TEMPORAL_SELF_NOW_ENABLED=false` on durable-runs) or unreachable: no section, and the
thought goes on. A failed use POST is logged (`prime_now_use_failed`), never a failed thought. Logs: `prime_now_read`,
`prime_now_unread`, `prime_now_use`. The frame no longer reads Hub's curiosity dashboard; curiosity's runs arrive
through the now (settling still reads it).
`WAY_ROUND_SEATS_ENABLED` (default `false`; the same key is in orion-durable-runs, which must be on first): Prime sends `about=` with the
beliefs, wants and pursuits it holds, never a claim of the picture, and a row that a stored link ties to one says "it happened to something of
yours". An old orion-durable-runs ignores `about=`.
If something changed, the refractory interval has passed and no Juniper turn is running, Prime bids in the body
economy (family `prime`, Tier 1, lane `chat`) and **obeys the answer**: funded thinks, and so does a `capacity_reserved` deferral with a positive net (the lane is full
but the thought is worth its price; it queues at the GPU pool). Any other deferral, or no answer, waits.
A thought is one model call on route `prime` (circe chat lane 0 at pool priority `system`; Juniper's call always
starts first). Prime answers with how it reads things now, edits to its at most 7 concerns, and at most one move.

**Waiting for the model (2026-11-03).** A try may wait `PRIME_SEAT_WAIT_SEC` (600) for a GPU pool seat, and then
generate for `PRIME_LLM_TIMEOUT_SEC` (60). The two are separate numbers (llm-gateway option
`gateway_pool_wait_sec`); the bid is priced at the 60 s of generation only. A try that never reached the model --
no seat, no gateway reply, or an upstream 5xx after one immediate retry -- is **not a thought**: no act is opened,
the refractory interval does not start, and the next tick bids again. After 3 such tries in a row each one backs off
(refractory x 2^n, at most 1 h); a heat-shed answer's own `retry_after_sec` is always waited out. After a no-seat
try, the next try uses `PRIME_STARVED_LLM_ROUTE` (`prime_starved`, pool priority `starved`: ahead of other system
work, behind Juniper's turn and Orion's senses, shed by the heat reflex like system work). Log lines:
`prime_try_no_model kind=... reason=... streak=...`, `prime_upstream_5xx_retry`, and `prime_thought ... route=...`.
Why: live 10-30..11-03, 96 of 254 thoughts failed, 78 of them because the call spent its whole 60 s queued behind
system work on the chat class. The thought act is opened only once the model answered, so a queue failure is
neither a 0 on Prime's record nor a reset of its hunger.

**The one move (2A).** A question for curiosity's next regular investigate run, queued in Hub's existing focus slot
(`orion/curiosity/focus.py`) with `binding.invocation_context = "prime"`. Hub stores it origin `self` with
`chat_correlation_id = "prime:<thought_id>"`, never replaces a pending focus with it, and tells the run it was
chosen "between conversations", not in a chat. Why not allocator candidates (the spec's first plan): reading,
painting and retro leisure are already admitted on almost every dispatch tick (live 10-30: 3,519 / 2,129 / 3,322 a
day), so a duplicate candidate from Prime could not change anything.

**Narrator control.** `PRIME_HOLDBACK_FRACTION` of questions are opened as acts and never sent. Both arms are graded
the same way: did the curiosity run that took the question (treated) or the next one after it (control) write
something. Prime is told when a question was held back. Readout: `orion/prime/evals/run_prime_report.py`.

**Acts** (`grammar_acts`, `actor = 'prime'`): `infer` per thought (produced = the answer parsed; `preempted` when a
Juniper turn overlapped the call), `ask` per question (`test_before = holdback:<arm>`, `parent_act_id` = the
thought, `goal_ref = prime_concern:<id>`), `predict` per concern (below).

**Self-monitor act gate (2026-11-03).** Prime opens its acts itself, so the self-monitor's act gate
(`orion/self_monitor/gate.py`, PR #3062) sits in the loop too: the thought (`infer`) in `orion/mindloop/runtime.py`,
concern bets and moves in `app/prime_loop.py`, the gate builder in `orion/mindloop/gate.py`. When the self-monitor (Redis
`orion:self_monitor:latest`, fresh) holds a Prime faculty `broken` or `unreliable` (today `act.prime.predict`,
the concern bets, works about 2-6% of the time), the act is not opened (`track_record_failing`), except one
re-test probe per faculty per `SELF_MONITOR_PROBE_INTERVAL_SEC` (21600). What a refusal means:
`predict` places no bet, but the concern stays held, fades, settles and counts in the track record exactly as
before; a refused concern never gets a late bet when it ends. `ask`/`regulate` are refused before the holdback
arm is drawn, so both arms lose the move alike. `infer` is refused before the bid. Prime is told in its next
frame ("was not placed" / "my move was not sent" / "I did not start a thought"), as a line that does not wake it.
Unknown or stale state, or a gate fault, changes nothing. Logs: `prime_act_refused verb=...`,
`self_monitor_probe_started`, `self_monitor_same_job_retry`. Kill switch: `SELF_MONITOR_ACT_GATE_ENABLED=false`.
Ledger read: `SELF_MONITOR_LEDGER_PG_DSN` (read-only).

**Concerns are graded acts (step 1, 2026-10-30).** Holding a concern is a prediction: "acting on this will
produce something". Each concern gets one `predict` act (`object_ref = prime_concern:<id>`, act id stable on the
concern id). It closes **1 (settled)** when a question Prime sent about it (the move's `concern_id`) gets a
curiosity run that writes something, within 144 h of the act opening (two question horizons: only one question
is open at a time). It closes **0** when Prime drops the concern, lets it fade (not kept for a day), or holds it
past 144 h unsettled ("lapsed"). A held-back (control) question never settles a concern. Settling or lapsing does
not remove the concern; Prime decides whether to keep it. Nothing forbids a drop: the cost is the record. Each
thought's frame shows Prime's last 20 concerns: how many settled, how many were dropped (and how many of those
within an hour), faded, or lapsed. The record lives in `orion:prime:state` (`concern_record`), the same place
the concerns live, so it survives a restart and resets only if the concerns are lost too. The record is also the
outbox: a close is marked sent only after the bus accepts it, and the ledger keeps the first close of an act, so
a restart never closes a concern twice. A concern held from before this change gets its act on the first tick.

These acts are `actor = 'prime'`, the body-economy family `prime` (orion/physiology/appetite.py reads
`grammar_acts.actor` as the family). Once the family has 30 graded closes in 30 days, its want's value is
`intensity x mean outcome` ranked against its own history, so every abandoned concern (a 0) lowers the value of
Prime's next bid. No new price, no veto.

Known side effect, left on purpose for now: appetite also reads every close of the family as "the drive was fed".
So a concern close (a 0 included) resets Prime's hunger clock, and adds a gap to the close rhythm that sets how
fast hunger grows. A fade is closed on a quiet tick, so it can make Prime slightly less hungry after a day with
no thought. A drop is closed inside a thought, seconds from that thought's own close, so it barely moves the
clock, but it adds a near-zero gap that shortens the rhythm. Not measured live yet (no concern act existed before
this PR); `run_prime_report.py` now counts concern ends, so it can be checked after a week. If it matters, the fix is in `orion/physiology/appetite.py`:
count only `infer` closes for the clock and the rhythm, and keep `predict` closes for the value.

**References (step 1).** A question cites ids only through the move's `refs` (`[{kind, id}]`, kinds `arc` and
`act`, `orion/refs.py`). Before sending, Prime opens every ref with the same resolver a curiosity run uses
(`python -P -m orion.dig arc <id>` / `act <id>`, both GET orion-durable-runs). A ref that does not open, a
malformed ref, or an id-looking word in the question or why that is not in `refs` (a 12+ character hex run with
digits and letters, an `act_` id, or a UUID) refuses the move; the refusal is shown in the next frame as an
outcome, not as news, so it cannot loop. Refs travel on the focus row (`curiosity_focus_request.refs`) and the
run's focus section prints the command that opens each one.

**Regulate signals (step 3, 2026-10-30).** Prime's second kind of move asks one organ to slow down or quicken:
`{"kind": "regulate", "family", "direction": "slow" | "quicken", "why", "hours": 1-6}`. It uses the existing act
verb `regulate` (no new verbs). Only a family that declares the signal under `receptors` in
`config/physiology/families.yaml` takes it (today: curiosity investigate and the dream cycle, both `slow` only; dream since step 4). Prime reads that file from the read-only
repo mount (`PRIME_FAMILIES_PATH`). A signal to any other family, or a direction the family does not handle, is
refused, and the reason is shown in Prime's next frame; it is never dropped silently.

The signal is not a command. Prime writes it to Redis `orion:prime:regulate:<family>`, and the body-economy market
(orion-durable-runs) turns it into a temporary charge on that family's bids, at most half of what the want is
worth: a hungry, valuable run still outbids it (`orion/physiology/prime_charge.py`). The market writes back what the
charge did to each bid. Prime's frame shows, per signal, how many runs bid, how many its charge held and how many
outbid it, with the market's own sentence for the latest one.

Each signal is a `regulate` act (`test_before = holdback:<arm>`). Two minutes after the signal ends, Prime reads the
market's record and closes the act: **1** when the charge changed at least one of the organ's decisions (slow: a run
that would have gone was held; quicken: one that would have waited went), **0** when every bid outbid it or no bid
came. If the market's own switch is off (its `/health` says so), the 0 says that instead of "no bid came".
The write is one Redis transaction: the signal is in force with its expiry, or not at all (then the act closes 0,
"not delivered"). A held-back signal (`PRIME_HOLDBACK_FRACTION`) is written as `control`: the market records what it would have
done and does not apply it, so both arms are graded the same way, and `run_prime_report.py` compares the organ's real
starts per hour under treated vs control signals. If the market's record is gone (Redis lost it), the act is left to
the ledger's horizon expiry, which is not counted as Prime's outcome.

Guards: one signal per organ until it is graded, then the organ rests from Prime's signals for as long as the last
signal lasted (so Prime's charge can hold an organ at most half the time); 1-6 hours per signal.

**State** persists in Redis `orion:prime:state` (concerns, open questions, open regulate signals, last reading,
concern record), so a restart resumes. Rolling the image back to before step 3 needs the two new keys stripped
first (the older code refuses unknown keys and would start empty):
`redis-cli -u redis://100.92.216.81:6379/0 GET orion:prime:state | python3 -c "import json,sys;d=json.load(sys.stdin);[d.pop(k,None) for k in ('open_regulations','regulation_rest_until')];print(json.dumps(d))" | redis-cli -u redis://100.92.216.81:6379/0 -x SET orion:prime:state`.

**Juniper first.** `main.mind_run` marks a positively-marked Juniper turn (`engine.carries_live_turn`). Her
turns have their own lane: a background Mind run (world-pulse reading, curiosity, PR round-ups) no longer makes them
wait (issue #5284). Each lane does one run at a time. Every run logs `mind_run_slot lane= waited_ms=` and stores the
wait as `slot_wait_ms` in `timing_ms_by_phase`. A run whose caller left before it started is not run: it logs
`mind_run_skipped reason=caller_gone` and the next one starts (issue #5295). One already running is not stopped. `/health` shows `mind_runs_in_progress` per lane: read it before a
restart, because a run in progress is cut and its turn goes on without Mind. `run_mind` runs in a worker thread, so
Prime's tick goes on during a turn, and the `active()` check keeps Prime from bidding. A thought whose model call overlapped a turn is discarded
(`preempted`), and the `background` route keeps a Prime call from starting while Juniper's call holds the slot.
NOT done: cancelling a model call already generating on the chat lane (the bus RPC has no cancel);
`PRIME_MAX_TOKENS` bounds that delay (live smoke: ~220 tokens, 3-7 s on the 8B metacog model; lane 0 UNVERIFIED).
Prime's model calls do not count in orion-mind's RPC-health window (`MindLLMClient(rpc_health=False)`): they wait
for slack by design.

| Key | Default | Meaning |
| --- | --- | --- |
| `PRIME_ENABLED` | `true` | the loop; off = no bids, no acts, run_mind unchanged |
| `PRIME_TICK_SEC` | `15` | CPU tick |
| `PRIME_REFRACTORY_SEC` | `300` | least time between thoughts (at most 12 an hour while E9 is measured) |
| `PRIME_HUNGER_NEEDS_ENABLED` | `true` | hunger needs wake Prime (off: changes only; the quiet floor is deleted) |
| `PRIME_CATCHUP_ENABLED` | `true` | each thought shows up to 12 unread episodes in lived order and marks them read; off: no read, no close, no section, no block line |
| `PRIME_PROJECT_ATTEMPTS_PER_DAY` | `2` | how many attempts ONE active project may use on a UTC day before Prime stops opening its concern again (issue #4524; `orion/prime/project_concerns.py`): an attempt is a step closed today, a finished `project_step` intention that wrote no step, or a project concern that got its answer, and the count is the largest of those three, never the sum; a concern Prime dropped or let fade waits out the rest of the day at any value; range 1-6, where 6 is the widest attempt count the step read can see |
| `PRIME_SITTING_WAKE_ENABLED` | `true` | a game sitting wakes Prime when it passes 3 min and when it ends; at most 2 thoughts name one sitting; the frame shows one sitting line (`orion/prime/sitting.py`; reads `orion:retro:sitting` and `orion:retro:watch` on the bus Redis) |
| `PRIME_ATTENTION_SCHEMA_LINE_ENABLED` | `true` | the frame shows YOUR ATTENTION SCHEMA: one line from the newest `substrate_attention_self_model` row (what is salient, top-down or bottom-up, its confidence or "unknown"); older than 10 min reads as absent (`orion/prime/attention_line.py`); false = no read, no section |
| `PRIME_ATTENTION_SCHEMA_PG_DSN` | empty | read-only Postgres for that line; empty = the line says the read is not configured |
| `PRIME_HUNGER_THRESHOLD` | `0.5` | damped drive at which a need wakes Prime |
| `PRIME_HUNGER_DAILY_BUDGET` | `24` | thoughts in any 24 h before only a change wakes Prime |
| `PRIME_HUNGER_READ_SEC` | `300` | how often surprise and connection are read from durable-runs |
| `PRIME_PREDICTION_URL` | `http://orion-athena-prediction:8132` | orion-prediction, for the learning need (`GET /learning-progress`, on the hunger clock); empty = off |
| `ORION_NEED_REACH_ENABLED` | `false` | a need can bring a want Orion named for it, or come as an open need; `orion-durable-runs` has the same switch and both must be true (orion-mind on first and off last); false = the frame and the prompt are as before |
| `PRIME_EXPLORER_URL` | `http://orion-athena-explorer:8133` | orion-explorer, for the work agenda; empty = no agenda, no section in the frame |
| `AGENDA_WAKES` | `true` | a ripe thread may start a thought |
| `AGENDA_DAILY_BUDGET` | `8` | thoughts the agenda may start in any 24 h, beside hunger's 24 |
| `AGENDA_ITEM_TTL_HOURS` | `72` | how long a finding, a kept thread or a commissioned look waits |
| `SENTINEL_HUNGER_ROAD` | `false` | a sentinel's changes also feed the surprise need, if orion-durable-runs' setting of the same name is true too; a decision for Juniper |
| `PRIME_SETTLE_INTERVAL_SEC` | `300` | how often open questions are checked against curiosity's runs |
| `PRIME_LLM_ROUTE` | `prime` | gateway route (config/gpu_pool.yaml) |
| `PRIME_BID_LANE` | `chat` | lane named in the bid and shown in the frame |
| `PRIME_MAX_TOKENS` | `1800` | answer budget. Without threads to answer: 317 tokens at the middle, 626 at most (439 thoughts, 2026-12). Raised from 700 for the answers to the agenda, at about 80 tokens a second |
| `PRIME_LLM_TIMEOUT_SEC` | `60` | model call timeout |
| `PRIME_HOLDBACK_FRACTION` | `0.2` | narrator arm share |
| `UNDERSTANDING_REACHES_PRIME_ENABLED` | `true` | on: a thought asks orion-durable-runs for the standing picture and reads it in place of its last reading. `orion-durable-runs` draws the blind holdback (`UNDERSTANDING_PRIME_HOLDBACK_FRACTION`, single-sourced there, so closing the trial changes only `orion-durable-runs`), and holds it back while an attention winner's test is open (none is since 2026-12-24). A thought that got none because of a failure logs `prime_picture_not_offered reason=...`; one from the held-back share logs nothing. `POST /turns/live` is the other half of Step 2: a turn of Juniper's that skipped its Mind run is marked there, and Prime yields to it as to one that runs Mind |
| `PRIME_READS_SELF_ENABLED` | `false` | on: a thought asks orion-durable-runs (`POST /self/prime-read`) for Orion's own words (`self:definition` story + `self:showing:prime`) and reads them at the start of the frame (`WHO YOU ARE NOW`). Held back at random from a share, and while an attention winner's test is open. A thought that got none because of a failure logs `prime_self_not_offered reason=...`; one from the held-back share logs nothing. Waits for the step 9c rerun and Juniper's yes |
| (no key) | closed | the positions Orion has lived by (`POST /positions/prime-read` on orion-durable-runs), one section after their own words. `POSITIONS_OPEN` in `orion/curiosity/wonder_mine.py` opens it for both services. A failed read shows as one in the frame and logs `prime_positions_not_offered reason=...`; a held-back thought logs nothing |
| `PRIME_DURABLE_RUNS_URL` | `http://orion-athena-durable-runs:8121` | body + attention |
| `PRIME_HUB_URL` | `http://100.92.216.81:8080` | curiosity runs + pending focus |
| `PRIME_CURIOSITY_DASHBOARD_TIMEOUT_SEC` | `30` | timeout for the curiosity dashboard read (settling only); the move check reads `/curiosity/api/focus/pending` with 4 s (#3366) |
| `PRIME_REGULATE_ENABLED` | `true` | offer the regulate move; off = not offered, answers using it refused (open signals still graded) |
| `PRIME_FAMILIES_PATH` | `/repo/config/physiology/families.yaml` | where Prime reads the receptors (read-only repo mount) |

### Prime asks a camera a question (2026-12-25, ships off)

`PRIME_LOOK_ENABLED` (default `false`). One more kind of move, `look`: `{camera, question, why, expect, concern_id}`. Design:
`docs/superpowers/specs/2026-12-25-prime-looks-design.md`. Rules: `orion/prime/look.py`. Loop side: `app/prime_look_side.py`.

- **The way.** The look is saved in Redis (`orion:prime:looks`, kept 48 h), its act is opened, and one background task sends it through cortex
  (`skills.perception.prime_look.v1`) to orion-vision-council, which shows the newest picture to the chat model. The thought does not wait.
- **What comes back** calls the loop. The act is closed. A real answer, "can not tell" too, goes to orion-durable-runs
  (`POST /prime/look-answer`) and becomes one experience of the camera organ (kind `camera_answer`). The next thought that reaches the model is
  shown it first, under WHAT YOU ASKED A CAMERA, with the time of the picture and an id it can cite.
- **Read once.** An answer counts as read when the thought that showed it came to its end. A thought cut short by Juniper's turn leaves it for the next.
- **Kept once.** What was seen is in the experience, and for 48 h in the Redis record. The act's note names the experience, and the trace of the
  cortex run leaves the words out. "Can not tell" closes its act without a grade (`void:`), so an honest answer never counts against the camera.
- **What does not come back.** No answer in time is `unknown`. No fresh picture, an empty answer or a full GPU pool is a failure. Prime is told, no
  experience is made, and nothing is asked again. After a restart an open look ends as `unknown`,
  at the latest when its time ran out. An act the ledger closed by then is left alone.
- **When the loop is called.** For an answer: when a thought can be shown it, so once it is stored, or once it failed to store twice. It is offered
  to orion-durable-runs five times at most, over about two hours, with 4 s for each try.
- **One story.** Nothing is said, stored or closed before the end of the look is saved in Redis.
- **Names.** The model is told not to say who a person is. That is an instruction to the model and not a check: a name in its reply would be stored.
- **Not asked at all:** a camera that can not be asked, a look without a question or a reason, a second look while one is under way, a look past
  the daily limit, a GPU pool that sheds work like this or does not answer, and a record of looks that can not be read. Prime is told why.
- **Off:** the prompt, the frame and the readings are the same to the byte, and nothing is sent, read or written (`orion/prime/tests/test_prime_look.py`).
- **To turn it on:** it changes what Prime reads, so it needs Juniper's yes, and a new test id if a test in `config/attention_win_test.json` is open then. First deploy the
  readers of the new kind (orion-thought, orion-hub, orion-prediction) and orion-cortex-exec. Then set `PRIME_LOOK_ENABLED=true` in orion-durable-runs,
  then orion-vision-council, and orion-mind last. Turn it off in the other order.

| Variable | Default | What it does |
|---|---|---|
| `PRIME_LOOK_ENABLED` | `false` | the move is offered and carried out. orion-vision-council and orion-durable-runs have the same key |
| `PRIME_LOOK_DAILY_LIMIT` | `6` | looks in any 24 h |
| `PRIME_LOOK_TIMEOUT_SEC` | `90` | how long an answer may take, 30 to 120 |

### Prime sees Orion's pursuits and can stop one (2026-12-26)

Rules: `orion/prime/pursuits.py`. Loop side: `app/prime_pursuit_side.py`. Design: `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`.

- **What Prime reads.** Once a thought, `GET /pursuits` on orion-durable-runs. The section WHAT YOU ARE PURSUING lists what goes on or rests. With none, nothing is
  shown. A read that failed says so. Words written after outside content are left out.
- **The one move**, `stop_pursuit` `{pursuit_id, why}`, is offered only in a thought that was shown a pursuit. It goes through cortex (`skills.pursuit.v1`) and the
  thought waits up to 20 s. Stored, refused and unknown are three answers, and unknown is never told as a stop. orion-durable-runs files the act.
- **It does not ask the act gate,** and the section has no switch of its own. `ORION_PURSUIT_ENABLED=false` on orion-durable-runs stops turns from starting; the section stays.

### Prime can take up a want nothing offered (2026-12-30)

`PRIME_WANTS_MENU_ENABLED` (default `false`, `true` in `.env_example`). Rules: `orion/prime/wants_menu.py`. Loop side: `app/prime_wants_side.py`. Design: the
amendment of 2026-12-30 in `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`. It needs `PRIME_INTENTION_TAKE_ON_ENABLED` and `PRIME_CONCERNS_FROM_EVENT_WANTS`.

- **What Prime reads.** Once a thought, `GET /wants/to-take-up` on orion-durable-runs: the held wants first (at most 5), then at most 8 other
  open ones, drawn anew every six hours. It is not a ranking. The frame says when the 8 changed. A want whose words name a private person is never listed, only counted. A want with a live pursuit, one offered in the last day, one that waits for a plan, one Prime already
  holds and one whose take-on just ended (`cooling_goals`) are left out. A want said only into a graded prompt is listed only while it is held (Orion's rule).
- **The one move**, `take_up_want` `{want_id, why}`, becomes a concern and a take-on of it in the same thought. The act gate, the one-at-a-time rule and the email
  are the take-on's. With every slot full, or a promise waiting for the free one, it is refused, and Prime is told. When the gate or the
  act ledger refuses it, no concern stays behind.
- **What was shown.** The thought's row in `prime_thought_attention` keeps the ids in `wants_listed`, so `dig want <id>` can tell shown and left alone from never shown.
- **Prime opens no pursuit and writes no want.** The turn does, or says no. The thought's note says `took up <want_id>`.
- **Off:** the frame has no such section, the prompt no such move, and nothing is read. Deploy orion-durable-runs before orion-mind: without its page the section says it could not be read.
  An orion-mind from before 2026-12-31 can not read the page of a newer orion-durable-runs, and says the same until it is rebuilt too. A newer orion-mind refuses the page of an older orion-durable-runs, which checks no names.

### After a choice, Prime names a value, or none (2026-12-30)

`PRIME_VALUES_ENABLED` (`false`, in `.env_example` too: Orion wants a baseline first, `orion/prime/evals/run_prime_value_baseline.py`). Rules: `orion/prime/values.py`. Loop side: `app/prime_values_side.py`. Design: part 4 of
the same amendment. Orion set the rule: nothing of the charter or the bill of rights is read at the moment of choosing.

- **When.** Once a thought has ended, its act is closed and the state is saved, and only when it chose something: a move it made, a concern taken up
  or dropped, a further take-on. A move that a gate, a check or Hub refused is not a choice. A move whose outcome nobody knows is one, and so is a question that
  chance held back. The question is a job of its own that `tick` starts last and does not wait for. If the state could not be saved, or the tick failed after the
  choice, nothing is asked and the row says so (`no_answer`).
- **What it is asked.** The thought's own reading, what it chose and why, then the duties D1 to D6 and the articles A1 to A11 in full, in an order drawn from the thought
  id. They are read from the repo mount `/repo` at that moment, and nothing of them is kept. The answer is one id and why, or `none`.
- **The call.** The thought's own route and client, thinking off, about 5,500 tokens in and at most 400 out. It waits at most 60 s for a seat and 45 s for the
  model, and less when the thought itself waited long: it is over before the next thought may start, or it is not asked and the row says so. `llm_call_usage.verb` is `mind_prime_value`.
- **What it leaves.** One row in `prime_choice_value`, through `POST /prime/choice-value` on orion-durable-runs: `named`, `none`, `unreadable` or `no_answer`, the last
  two with a reason. They are never told as `none`. A reply that the gateway itself refused as bad JSON arrives as a failed call, so it is `no_answer`.
  The reply does not go to the vector collection `orion_main_store`, where every other model reply goes (`skip_embedding_publish`, read by orion-llm-gateway),
  and not out as a spark candidate (`skip_spark_candidate_publish`). The gateway counts the call in `llm_call_usage`. When the texts can not be read, the log
  says `prime_value_texts_unread`.
- **Who sees it.** `dig values`. Nothing of the texts or the answer goes into the state, the act's note, the outcomes, the kept readings or any later frame. A later thought
  can meet the answer only if Orion writes about it in a turn.
- **Off:** no second call and no row. Prime's own prompt is the same either way.

### One past choice, and whether it was worth it (2026-12-31)

`WAY_ROUND_ANSWERS_ENABLED` (ships `false`; Join 6, part 6c, `docs/superpowers/plans/2026-12-31-way-round-build.md`). Rules: `orion/prime/worth_doing.py`. Loop side: `app/prime_worth_side.py`.

- **What.** A thought that can take a concern on is shown one concern Orion took up before, with what came of it as facts. The reply may say in `worth_doing`: keep, change, let_go or not_sure, and why. One a day, each in at most two thoughts.
- **What it never shows.** No mark that code gave the act, and none of Orion's earlier answers. Orion's hold of 2026-12-29 keeps those out of the story, and here they would steer the choices that step 9c measures. The answer is shown to no later thought.
- **Where.** orion-durable-runs picks the act (`GET /prime/worth-doing`) and stores the answer or the silence (`POST`), one row of `mind_answer`. A showing counts only when the model answered. A failure of either costs the thought nothing.
- **Off:** no read, no section, no key in the reply, no row, and the list of what Prime reads is as before. On, that list changes, so an attention test that is open needs a new id. Deploy orion-durable-runs first.

### Prime's concerns from funded event wants (2026-11-04, patch 2)

`PRIME_CONCERNS_FROM_EVENT_WANTS` (default true): the frame's ATTENTION section (Temporal Self arcs,
`GET /temporal-self/frame`) is replaced by EVENTS WORTH EFFORT: the event wants the body economy funded
and that have not expired (durable-runs `GET /physiology/event-wants?hours=PRIME_EVENT_WANTS_HOURS&limit=
PRIME_EVENT_WANTS_LIMIT`, highest net first). A new concern must name one of those `event_id`s
(`PrimeConcernV1.event_ref`); a concern without one is not added, and Prime sees why. Log:
`prime_concern_added concern=... event_ref=...`. An unread menu is a frame gap, never calm. false = the
arc path, unchanged. Replay: `services/orion-durable-runs/evals/event_wants_replay.py`. Spec: docs/superpowers/specs/2026-11-04-attention-as-want-competition-design.md.

### Prime's concern evidence clock (2026-11-17, #3574)

`PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED` (default true): a concern lives while evidence touches it, not while the
model says "keep". What renews a concern's clock (`last_evidence_at`): a question Prime sent about it (the move's
`concern_id`, either hold-back arm; not when Hub refused it, and never a refused move; an unknown Hub answer counts
as sent) and taking it on (renewed on
every tick while the take-on's run is open). A concern nothing touched for 24 h (a promise: 72 h) fades: its act
closes `faded: nothing renewed it for a day`. A bare keep also no longer answers the concern's horizon need, so a
thought that only keeps halves that need. A turn whose prompt cites `prime_concern:<id>` still settles it (hand-back,
below); it does not renew it (#3644: a letter's prompt quotes Orion's own refs). An untouched promise therefore frees
the hand-back's one turn-concern slot 24 h after it opened, while it stays held up to 72 h. The frame line reads
"last touched", and the system prompt says keeping does not renew.
false = a keep renews, as before. No state migration: the field keeps its name and type. Replay (11-14..11-17 on
the live state): `python orion/prime/evals/run_concern_evidence_clock_replay.py`. Spec:
docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md (patch 1).

### What Prime holds is decided in about 2 hours (2026-12-24)

`PRIME_CONCERN_DECIDE_ENABLED` (default true) and `PRIME_CONCERN_DECIDE_HOURS` (default 2). Rules: `orion/prime/decide.py`. Loop:
`app/prime_decide_side.py`. Spec: docs/superpowers/specs/2026-12-24-prime-two-hour-rule-design.md.

- A held concern has 2 hours from its slot, or from when something last happened about it. Orion takes it on (now, or later with a
  `not_before`), asks curiosity about it, or lets it go with a why. There is no "keep holding".
- The clock stands still while something taken on about it is open (also one that waits), while a question about it is open, while another
  carry holds it back, and on the waiting list. The 24 h and 72 h lives stay as they were for those.
- After 30 minutes a thought is told DECIDE IN THIS THOUGHT. After 60 minutes with no such thought, one wake for all that wait
  (`concern_undecided`), outside the daily limit of 24. At 2 hours it leaves the list as undecided, only if a finished thought was told to
  decide: never after an outage, a restart or presence OFF alone, however long. The act closes `faded: held 2 hours with no decision`, or
  `... and what I chose for it was refused` when Orion did decide and could not have it (one more try in each clock).
- Two answers in a row that can not be read: the decision wake rests 30 minutes.
- One answer can carry any number of take-ons (`"take_on": [...]`), beside one other move.
- A promise from a chat with Juniper that leaves the list unkept, by any road, is one email through Hub's gate (`what: promise_left`). It is
  owed in Redis `orion:prime:decide` until Hub has stored it, and Hub finds a second one by its id. Kept means that its reply was stored or a
  chat with her answered it. A curiosity run that looked into it is not that.
- A start that can not read `orion:prime:decide` tries again each tick and does not write over it. One that can not be understood is kept
  under `orion:prime:decide:unread`.
- A project whose concern Orion let go of, or left undecided, does not open again the same UTC day. This part has no switch.
- `GET /decisions`: for each day how the concerns left, the share taken on or asked about, and how long a decision took.

Deploy orion-hub before orion-mind: an older Hub answers 422 to `promise_left`, and Prime sends it again until it is stored. Rollback: the flag to
false. An older image does not read `orion:prime:decide` and leaves it alone.

### Prime's concern contest (2026-11-24, #3574 patch 2, #3656)

`PRIME_CONCERN_CONTEST_ENABLED` (default true) and `PRIME_CONCERN_CONTEST_MARGIN` (default 0.1). Prime still holds
at most 7 concerns (3 until 2026-12-23), but nothing is lost for lack of room any more:

- A letter thread, a dream concern, or a concern Prime names while every slot is full goes to a waiting list
  (`waiting` in `orion:prime:state`, at most 10). It takes a free slot on the next tick (a letter at most 2).
- The contest runs on Prime's tick (`orion/prime/slots.py`, rules in `orion/attention/concern_contest.py`). A
  waiting concern takes the slot of a held one only when nothing touched the held one for half its life (12 h) and
  no question about it is open, and the waiting one wins: score = own-source salience x fade, unscored ranks
  below scored, newer evidence breaks an unscored tie, a tie keeps the incumbent. At most 2 per tick.
- A new promise always gets a slot: it pushes out the weakest held concern that is not a promise and not taken on.
  A promise never pushes out a promise. If every slot holds a promise or something Prime took on, the promise waits;
  a promise the hand-back's loop guard holds back (1 turn concern held, 4 a day) also waits. The turn record says
  `waiting: ...`.
- Every push-out closes the concern with end `displaced`; the note gives both scores and the reason.
- Prime's frame shows a `contest:` line under each concern and a WAITING FOR A SLOT section.

false = no displacement; waiting concerns still take free slots. Today almost every concern is unscored (only event
want concerns carry a salience), so the contest is mostly recency. Replay (11-17..11-24 on the live record):
`python orion/prime/evals/run_concern_contest_replay.py`.

Rollout is consumer-first: `orion:prime:state` gains `waiting`, `evidence_salience` and the `displaced` end, and
every reader validates it with `extra="forbid"` (orion-hub's Prime block, orion-durable-runs' dream day,
orion-harness-governor's and orion-room-companion's Claude tools, Orion's `dig` in the FCC sandbox). Rebuild those
before orion-mind. To roll orion-mind back, first remove `waiting`, every `evidence_salience`, and every
`concern_record` entry with end `displaced` from `orion:prime:state`. Setting the flag to false is not a rollback:
waiting concerns still fill `waiting`, which an older orion-mind image cannot load either.

Two choices beyond the spec, both from the replay: a quiet concern yields only after Prime has thought once since it
went quiet and since it got its slot (without this the replay displaced concerns at exactly 12.0 h, before Prime could
act); and a new promise may push out a concern with a question open (ranked last), because #3656 says a promise
always gets a slot unless every slot holds a promise.

### Every turn ends back in Prime: the turn hand-back (2026-11-12, living Prime Part 2)

`PRIME_TURN_HANDBACK_ENABLED` (default true). Prime listens to `orion:cockpit:hop`, the hops Hub already
publishes for every unified turn (no new bus event). It joins each turn's `ingress` hop (session, prompt) to its
`finalize` hop (reply, verdict, the judge's `promises_made` / `promises_kept`) by correlation id and folds the
turn into its state on the tick (`orion/prime/handback.py`, pure). Only four kinds of turn are handed back:
`chat_juniper` (Hub turns Juniper typed: ingress carries `mode`, session not `orion_*`), `curiosity`
(`orion_curiosity`), `consult` (`consult-*`) and `letter` (`orion_day_letter`, used by Part 3). World-pulse
reads, self-sense evals, PR field notes, reminiscence and outreach are not.

- **Thread opened:** a turn with at least one promise (`promises_made`, offers excluded) opens a concern with
  `event_ref = turn:<correlation_id>` and an id derived from the turn. It links the promises
  (`harness_turn_trace:<corr>#promises_made[i]`, i = the promise's own index), never copies them. It places
  NO bet (`act.prime.predict`): nothing can settle it until the intention ledger's D2 gives kept promises act
  ids, so a bet would only close 0 and feed a false failure into the self-monitor gate. Bounds: total
  `MAX_CONCERNS` (3), at most 1 turn-opened concern held, at most 4 opened in 24 h. A refused thread is
  recorded on the turn. Accepted offers (`offers_accepted`) are out of scope until D2.
- **Concern answered:** a turn whose PROMPT cites `prime_concern:<id>` of an open concern and that completed
  with a reply (verdict `completed`) settles it (produced = 1; `CONCERN_BASIS` names this path). A reply that
  only mentions the id settles nothing.
- Only those two wake a thought; the funded-thought rule still decides. Every handed-back turn shows in the
  frame's TURNS THAT HANDED BACK TO YOU section (last 5).
- Turns Prime started: the existing nomination grading closes the act; the run's
  `harness.turn_correlation_id` is linked onto the turn record (`started_by_act`, also when the turn hands
  back after its run settled) and the act's close note.
- `stop()` folds and saves hops heard since the last tick, so a deploy loses none of them.
- `PrimeStateV1.last_thought_id`: the thought that wrote `last_reading`, for the Prime block to cite.
- Record: Redis `orion:prime:turns` (`PrimeTurnsStateV1`: pending turns, last 20 turns, 300 seen ids for
  dedupe), separate from `orion:prime:state` so a rollback still loads Prime's state.
- Log: `prime_turn_handback corr=... who=... opened=... settled=...`; `prime_handback_subscribed`.
- Pub/sub is not durable: a turn that finishes while orion-mind is down is not handed back.
- Replay eval (read-only, live Postgres): `python -m orion.prime.evals.run_turn_handback_replay --days 3`.

### Prime's choice point and tending lines (2026-11-13, personality rev 4)

Spec: docs/superpowers/specs/2026-10-16-orion-dynamic-personality-graph-design.md (rev 4, move 1 and move 4).

- **Choice point (orion/prime/choice.py):** the thought's answer gains `"pick": "<concern_id>" | "none"` in the
  same model call (no new call). After the thought settles, Prime publishes one `personality.choice.v1` on
  `orion:personality:choice` (lane `prime`, `choice_id` `prime:<thought_id>`, act id = the thought act,
  correlation id None): chosen concern + the other held concerns when 2 or more were shown, or
  `declined_all` over every shown concern on "none". The options are the concerns the frame showed. A pick
  that contradicts the move's concern records nothing. A malformed pick never fails the thought. No `pick`
  key: a move's `concern_id` stands in. `market_rank` = the concern's event's position in the body economy's
  funded-event list (highest net first), among the shown concerns; None when its event is not listed (turn
  promises, day-letter threads, arc mode), and all None when fewer than 2 shown concerns are listed. `situation`: binding constraints and the strain dial from BODY
  (Prime sees no arousal reading). Holdback (PRIME_HOLDBACK_FRACTION) draws after the pick, so a held-back
  question still records its choice. A publish failure logs `prime_choice_publish_failed` and the thought goes
  on. The `prime_thought` log line carries `choice=<outcome>` (`chosen:published`, `declined_all:published`,
  `no_concerns`, `one_concern_picked`, `pick_not_shown`, `pick_conflicts_move`, `no_pick`, `publish_failed`). Not behind a flag: it is
  the graph's evidence and costs nothing.
- **Tending lines:** with `PRIME_PERSONALITY_LINE_ENABLED` (ships false until the live labels read cleanly; a label fix is in progress) the frame gains WHAT YOU
  TEND TO CHOOSE, the same <= 2 `tending: <label> [disposition:<id>]` lines Hub's Prime block shows, read from
  `PRIME_DURABLE_RUNS_URL/personality/frame` (active choice nodes with >= 10 weighted choices). An unreadable
  or stale frame is a gap line; none yet reads "(none yet: ...)".

### Orion's consent to a Claude tool call (2026-11-13, Patch 1b)

`app/prime_consent.py` answers `orion:prime:consent:request` from the Claude tools broker
(orion-harness-governor): may Claude in Hub chat read this part of you? Pure parts:
`orion/prime/consent.py`. Design: `docs/superpowers/specs/2026-11-12-claude-hub-tools-orion-consent-design.md`
section 3.

- One model call on `PRIME_CONSENT_LLM_ROUTE` (`prime_consent`: circe chat lane 0, pool priority
  interactive; never fast or metacog), thinking off, 200 tokens, seat wait 15 s then 20 s generation. The
  frame (Prime block, the ask, the invite text, the last five answers in that category, how to set a
  standing grant) is capped at 4,000 characters in code.
- The answer is one JSON object (yes/no, once/conversation, reason). Anything else is a no, and the answer's
  `path` says which no (`unparsed`, `gate_refused`, `no_model`, `error`).
- Each call that reached the model is an act: actor `prime`, verb `infer`, `object_ref`
  `claude_tools:consent:<call_id>`, so the self-monitor faculty is `act.prime.infer.consent`, apart from
  Prime's thoughts. The E1 gate on that faculty can refuse ("Orion's consent faculty is paused").
- Its own bus connection and task per ask; `PRIME_CONSENT_ENABLED=false` = no listener (every ask is a no).

## Held turns run on their own GPU seat

A `MindRunRequestV1` with `gpu_lease` set (orion-thought copies it from the stance request of a durable/background turn, e.g. a world-pulse read) runs all three LLM phases on route `agent` with the hold on `options.gpu_lease`, whatever `MIND_*_MODEL_ROUTE` / `MIND_TURN_MODEL_ROUTE` say (`app/engine.py`, `orion.llm.resource_lease.held_call_route`). Juniper's rule, 2026-11-12: world-pulse work never goes to the fast or the metacog lane. Unheld runs are unchanged. `MindRunRequestV1` ignores unknown fields, so orion-mind and orion-thought may deploy in either order.

A held run's phases each get `MIND_LLM_HELD_TIMEOUT_SEC` (150 s) instead of `MIND_LLM_TIMEOUT_SEC` (60 s). The held seat may be the agent-gpu2 Bonsai-2-27B, which thinks before it answers: on 11-10..12 its served Mind calls took 10-56 s and 18 of 59 hit the 60 s cap. 150 s covers a full 2048-token semantic reply at Bonsai's slow end (~14 tok/s). The run wall (`policy.wall_time_ms_max`, 180 s from orion-thought) still bounds the whole run, so orion-thought's 210 s HTTP wait and Hub's 400 s stance wait are unchanged; a slow first phase leaves later phases less time and they are skipped with `wall_budget_insufficient`.

Held seats invent claim labels (issue #3274, 2026-11-13). The `agent` seat (Strata flash-next) and the `agent-gpu2` seat (Bonsai 27B) return complete semantic claims with real summaries and evidence refs, but they make up `claim_kind` / `anchor` / `recommended_effect` values (`event_claim`, `technical`, `acknowledge`, ...). Until this fix every held semantic phase failed `semantic_schema_invalid` and the run ended `fallback_contract_only`. Two changes in `app/synthesis.py`: the semantic system prompt now lists the allowed values (read from the contract's `Literal` types), and `try_coerce_off_vocab_claim_fields` maps an invented value onto the contract (anchor -> `unknown`, effect -> alias or `no_effect`; kind -> `current_turn_claim` only when a ref cites `current_turn:`, else `situation_claim`). Each coerced claim keeps the original values in `metadata._orion_off_vocab_fields`, and the run notes `normalized_off_vocab_claim_fields`. Nothing else is rescued: a claim without a non-blank `claim_id`/`label`/`summary`/`claim_kind`, with non-dict `metadata`, or with an out-of-range number, still fails `semantic_schema_invalid`, and claims whose evidence refs are not in the pack are still dropped by the guardrail filter. Fixtures: `tests/fixtures/held_semantic_replies_2026-11-13.json`.

The model nests its claims (2026-12-16). Qwen3.5-9B, which serves typed turns, often returns a complete reply one level too deep: `{"semantic_synthesis": [claims]}`, `{"semantic_synthesis": {"claims": [...]}}` or `{"mind": {"semantic_synthesis": [...]}}`. `claims` defaults to `[]` in the contract, so each one read as "nothing to claim" and the work was lost with no error. `unwrap_semantic_root` in `app/synthesis.py` lifts the claims back to the root notes `normalized_from_wrapped_root`, and sets the flag of the same name on the semantic phase telemetry so that recovered runs can be counted; after that the reply passes the same checks as a flat one. Two outcomes that used to look the same are now apart:
- No `claims` at the root or in one of those wrappers, and not a bare single claim, or zero claims read while claim-shaped items sit under a key the reader does not know: an error, `semantic_schema_invalid:claims_missing:root_keys=<what it sent>`.
- Notes and suppressed items written beside the wrapper are kept too. Malformed ones are dropped, so they cannot sink the claims.
- An explicit empty list (`"claims": []`, also inside a wrapper): allowed, `semantic_synthesis_empty` as before. A very short message can have nothing to claim.

Fixtures: `tests/fixtures/wrapped_semantic_replies_2026-12-16.json` (real replies to made-up messages).

The frontier judge runs with thinking off on a held seat (issue #3294, 2026-11-13). The judge is the only Mind phase that ran with thinking on (`MIND_LLM_THINKING_APPRAISAL=true`). On the held seats the reasoning used the whole `MIND_LLM_MAX_TOKENS_APPRAISAL` (3072) budget, and 12 of 13 held runs ended `invalid_handoff`:
- Bonsai 27B (agent-gpu2) wrote ~9 KB of reasoning; the JSON was cut off (`json_parse_failed`) or never started (`empty_llm_response`).
- Strata flash-next (agent) thought to its 2304-token thinking budget, the answer was cut at 3072, and Strata refused the incomplete structured output with HTTP 502. Mind saw `empty_llm_response` from model `Active-GGUF-Model` (the gateway's default label when no model answered).

A held run now sends the judge `enable_thinking=false`, like the semantic and stance phases (`MIND_LLM_THINKING_APPRAISAL_HELD`, default false; true = rollback). Unheld runs are unchanged. The same captured requests, replayed on the same seats with thinking off, return complete frontiers in 357-846 tokens and 9-23 s. Smaller changes in `app/appraisal.py`:
- The judge prompt lists the allowed `matter_kind` / `recommended_effect` values (from the contract `Literal`s).
- A `matter_kind` that is a claim kind (`task_claim`, `uncertainty_claim`) maps like a claim kind instead of becoming `turn_anchor`. Each replaced value is kept in `metadata._orion_off_vocab_fields`, and the frontier notes `normalized_off_vocab_matter_fields`.
- A `deferred` / `suppressed` entry that does not fit its contract (for example a free-text suppress reason) is dropped and counted (`dropped_invalid_deferred:N`, `dropped_invalid_suppressed:N`) instead of failing the whole reply. Object-shaped hazards use their own text field; an object without text is dropped.
- Telemetry names the cause: an empty reply carries the gateway's reason (`empty_llm_response:upstream_http_5xx:http_502`), and a schema failure carries the field (`frontier_schema_invalid:selected.0.score`).

A reply with no real matter (no label, summary, or claim id) or with an out-of-range number still fails. Fixtures: `tests/fixtures/held_frontier_judge_replies_2026-11-13.json`.

### The day letter is Prime's end-of-day turn (2026-11-12, living Prime Part 3)

`PRIME_DAY_LETTER_ENABLED` (default true; the kill switch for the whole end-of-day move -- Hub's letter timer
is retired, so off means no letters). Pure parts: `orion/prime/day_letter.py`; I/O: `app/prime_loop.py`
`_day_letter_*`. No thought is spent on it: the tick decides.

1. **Day close.** Every 5 min the tick asks whether yesterday (America/Denver) is closed --
   `GET {PRIME_DURABLE_RUNS_URL}/temporal-self/day/<date>` answers 200 once the temporal chronicle drained it --
   and whether Hub has a letter for it (`GET {PRIME_HUB_URL}/api/orion-day/letters/<date>`). Closed with no
   letter: Prime holds it as its own end-of-day concern (`PrimeDayLetterOpenV1`), tracked apart from the
   concern list so a full list never crowds out the letter.
2. **No bid (tier 0).** Juniper, 2026-11-12: "It needs to happen each day." The letter is not priced, never
   deferred by the market and not asked of the self-monitor gate. (Live 11-11: a tier-2 bid was deferred 10 h,
   then one failed run ended the day.)
3. **The act and the order.** The `make` act opens at once (actor `prime`, object `orion_day_letter:<date>`),
   and Prime POSTs `OrionDayLetterOrderV1` to Hub (`/api/orion-day/letter-run`): run id
   `orion-day-<date>-<attempt>`, a correlation id derived from the date and attempt, the act id, the run deadline
   (`PRIME_DAY_LETTER_RUN_DEADLINE_HOURS`, 12, shared by every attempt) and the missed days not yet told to a
   letter. Hub gathers the day and submits ONE durable unified turn (`orion_day.letter`) at GPU pool priority
   `system` (above background work, below Juniper's chat). An unanswered order is re-sent (Hub answers
   `exists`); Hub's `already_written` / `empty_day` / `refused` close the act at 0.
4. **Settle.** `GET {durable}/runs/<run_id>`: a run that wrote nothing (failed, cancelled, no row) is ordered
   again as the next attempt, up to `PRIME_DAY_LETTER_MAX_ATTEMPTS` (3), while the deadline holds. Otherwise
   terminal -> the act closes (1 = a run wrote the row), and the letter's threads (the run's finish detail) open up to 2 Prime concerns (never past 3 in
   total; the rest are counted as without room). They place the usual concern bet, and the note wakes a
   thought, so curiosity hears the letter only through Prime's own graded `ask`. The letter turn's correlation
   id is linked onto the hand-back record.
5. **Missed days** (every attempt failed, Hub refused) ride on the next order's `missed_letters`, once; Hub
   adds the day before by itself when it has no row and Prime did not list it (Prime was down).

- Record: Redis `orion:prime:day_letter` (`PrimeDayLetterStateV1`: the open day, the last 14 days).
- Logs: `prime_day_letter_due`, `prime_day_letter_opened`, `prime_day_letter_act_open_failed`,
  `prime_day_letter_ordered`, `prime_day_letter_retry`, `prime_day_letter_own_attempt_wrote_it`,
  `prime_day_letter_closed`.
- A run that wrote the row and then ended failed or cancelled (a later step failed) is a written letter. A cancelled
  run with no row is not retried: a cancel is someone's decision.
- Deploy order: orion-hub, then orion-durable-runs, then orion-mind (Prime orders only once both are live).

### Intentions Prime takes on or lets go (2026-11-13, choice-as-EFE Step -1)

`PRIME_INTENTION_TAKE_ON_ENABLED` (default true). Design: `docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md`
(Step -1). Pure parts: `orion/prime/intention.py` and the adapters in `orion/prime/intention_sources/`
(`turn_promise.py`, `project_step.py`, `project_choice.py`, `chore.py`, `attention_win.py`, and `own_choice.py` for every
concern the others do not claim); I/O: `app/prime_loop.py` `_take_on`, `_intention_*`.

Prime has three choices about a concern it holds:

1. **Take it on.** A new move, `{"kind": "take_on", "concern_id", "why", "not_before"?}`, offered on every
   held concern its adapter does not refuse (the frame marks it "you can take this on"). Prime opens a `make` act (actor
   `prime`, object `intention:<concern_id>`); that act is the graded bet, since a turn concern places none. Prime
   holds the order until `not_before` itself, then POSTs `IntentionOrderV1` to Hub (`/api/intention/run`). Hub reads
   the promise (the exact quote from `harness_turn_trace`, the one exchange from `chat_history_log`), builds the
   brief and submits ONE `intention.carry` durable run (run id `intention-<concern_id>`; one per concern, no retry
   in v1). The run binds in the body economy as family `durable.intention`, tier 1 (Juniper 2026-11-13: once Orion
   chose, follow-through is keeping its word; the reserved share stops curiosity and consults crowding it out, and
   the economy still picks the time). Its admission deadline is the concern's horizon: promise time + 72 h.
2. **Let it go.** The existing concern `drop` with why. With an open take-on, the act closes 0 (`let go: <why>`)
   and the reply is never delivered.
3. **Not yet.** The existing `keep`, or no edit. A concern that was never taken on ages out at its adapter's
   horizon, or at the end of its own life when the adapter gives none (`own_choice`).

The carry turn runs in session `orion_intention` with `prime_concern:<id>` first in its prompt, so the turn
hand-back settles the concern when it completes (`classify_who` -> `intention`). Loop guard: a promise made inside
that session opens no concern, and the adapter refuses one that got through. When the run is
terminal Prime POSTs `IntentionDeliverV1` (`/api/intention/deliver`): Hub writes the reply into the originating chat
thread and makes one outreach attempt through the normal gates (quiet hours, the shared daily cap, the economy). A
blocked attempt still leaves the reply in the thread. The act closes 1 when the reply is stored, else 0. A concern
taken on does not fade while its run is open.

Time budget (#3354): the order carries `timeout_sec` = `PRIME_INTENTION_TURN_TIMEOUT_SEC` (default 3600, max 3600).
Durable-runs uses it as the carry attempt's timer, and Hub gives the FCC motor that limit minus the 30 s reply grace
and its finalize reserve (`HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC`, 330 s live), so about 3,240 s. At the old
1800 the first live carry (a "lazy browse" dig on the agent lane) was cut at 1,440 s of motor time; with its findings
carried, attempt 2 needed 317 s more, ~1,757 s in all. A cut attempt is still retried on the durable run with what it
found (`retry_cut_short`).

**What Juniper is told** (`PRIME_GATE_ENABLED`, default true; `app/prime_gate_side.py`, rules in `orion/prime/gate.py`). Prime's answer may
carry `to_juniper: {subject, text}` beside any move or with none. With a take-on the words travel on its order, so Hub emails them with
the start; otherwise they go to Hub's gate alone (`POST /api/prime/gate`). Prime also tells the gate which moves were refused, which
starts Orion put off, and which take-ons ended without their run ending. All of it is saved in Redis (`orion:prime:gate`) before it is
sent, and sent again every minute until Hub has it. An answer that could not be read (a bad id) is not a refusal and is not recorded.
The frame shows today's emails beside the chat messages that count on the cap. A second general take-on is taken on and waits for the
first, where it was refused before. Deploy orion-hub first: an older Hub refuses every order that carries `gate`, so
take-ons wait until it is upgraded. If only Hub has to be rolled back, set `PRIME_GATE_ENABLED=false` too. Logs:
`prime_gate_unstored`, `prime_gate_dropped`, `prime_gate_words_mismatch`. Hub's half: `services/orion-hub/README.md`, "Prime's gate".

**A curiosity run now** (`app/prime_run_now_side.py`, rules in `orion/prime/run_now.py`; the same switch). A `curiosity_focus` move with
`"now": true` goes to Hub's gate and not to the waiting slot, so a question that waits there does not block it. CURIOSITY in the frame says
how many are left today (not while a question of Prime's is open: the count would show which one was held back), what one would wait for,
and why none can be asked for when that is so. An older Hub answers 404 and the move is
not offered. A question held back as a control is not sent. An ask that waits keeps its question open; a question sent the normal way takes
its place, after the slot was read as free and Hub has said that no run has started or is being started. One held back as a control leaves
the waiting one where it is. Saved in `orion:prime:gate:run_now`. Logs: `prime_nomination_now`, `prime_run_now_unstored`.

**One fix from a daily letter** (`PRIME_LETTER_CHORE_ENABLED`, default true; `orion/chores/letter_chore.py`). Every 15 min
Prime asks Hub (`GET /api/chores/letter/status`) for the latest letter written for one of the last two Denver days, never
today's. Each letter is offered once, as concern `letter_fix:<date>`, and holds at most one slot. Dropping it without
taking it on is a no: Hub stores it and the letter is not offered again. Ageing out after 24 h is not a no. A yes is one
`intention.carry` run of at most two hours, family `durable.letter_chore` (tier 2), started through Cortex. The act's note
says how it ended: `pull request <url>` (1), `nothing to fix: ...` (1, only when every part of the letter was read),
`blocked: ...` (0), `unclear: ...` (0), `never ran: ...` (0: no GPU came before the deadline). Logs:
`prime_letter_chore_offered`, `prime_letter_chore_lived_unstored`, `prime_intention_cortex_admission_disabled`.

**The live check of that fix** (same switch; `orion/chores/letter_verify.py`). When the pull request has merged, Hub's
answer names a check, and Prime is offered it before any new letter fix: the two share one place. Dropping it is a no,
and that check is never offered again. A yes is one carry run that looks at the running system and answers in Juniper's
chat. The act waits until the chat has the reply, then closes with Hub's words: `verified fixed: ...` (1),
`still broken: ...` (1), `not deployed (attempt n): ...` (0), `unclear: ...` (0), `never ran: ...` (0). An answer Hub did
not store is sent again for three days, unless this service restarts first.

**Something that won Orion's attention** (`attention_win:<win id>`, 2026-12-22; design
`docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`). Prime can take it on like a promise, with three
differences. Prime may hold it for 24 h, and its run has 24 h from the order. The reply goes to the next daily letter, not to a chat (route `next_letter`). Only one is
open at a time, whatever its source: a second one stays held and unmarked until the first closes. The act closes 1 when
Hub has stored the reply, before any letter uses it.

**Anything else Prime holds** (source `own_choice`, 2026-12-23; Juniper: no hand-made adapter for every kind of thing). A
letter thread, a dream's concern, a funded event, a concern Prime wrote. Prime sends the concern's words with the order
(`IntentionOrderV1.concern_text`); nobody reads the letter or the dream for it, so there is no new grant. The turn is told
what it holds, where it came from and why, that it may use any tool it already has, and that a refusal is not to be worked
around. Same act, same durable run, same 24 h from the order, reply to the next daily letter. One of these is open at a time
(`ONE_AT_A_TIME`), apart from the attention win's one. A specific adapter always wins, and its refusal is final. The same event,
whatever id its concern has by then, waits before it can be taken on again: 24 h when a reply was stored or Prime let it go
(`RETAKE_SEC`), 2 h when it ended with no reply for another reason (`RETAKE_FAILED_SEC`), and 24 h after the second such end within
24 h. So one event gets at most two runs in any 24 h. A concern with no event goes by its words (a hash of them is saved, case and
spacing aside); written in other words it is a new one. The refusal says which it was and when it can go again. The turn is told the
command that opens where the concern came from, or that none does (`own_choice.how_to_open`). The concern's words and the why are quoted in the turn's prompt as notes, not instructions.

**A want Orion holds** (`want:<want_id>:<offer_id>`, `orion/prime/wants.py`; design
`docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`). orion-durable-runs offers it when a new record touches the want or its
plan comes due (family `want.touched`). The offer wakes Prime at once, inside the 24 thoughts a day, and is quieted for each want
apart. A newer offer waits while Prime still has an older one of the same want, for at most three quarters of its life. Prime can
take it on, ask Juniper, wait, or let it go. A plan to wait is stored by a short take-on turn with `dig want wait`, because only a turn
of Orion's writes a want. The take-on goes through `own_choice` and its act carries `goal_ref = want:<want_id>`. Its turn stores what it
expects before it acts (`dig want try`). At the end it compares, answers met, changed, still open or no longer wanted, and marks the
touches that have no mark yet. A dropped or undecided concern leaves the want held, and a finished run never marks it met.

**A need that reaches for a want** (`ORION_NEED_REACH_ENABLED`, off; design
`docs/superpowers/specs/2026-12-25-need-reaches-want-design.md`; rules `orion/wants/needs.py`, words `orion/prime/wants.py`). When a
connection, surprise or learning need rises, orion-durable-runs offers one held want that Orion named for it (`want.touched`, its label
says `for a need:`), or, when no held want is named for it, the open need (`need.open`, ref `need:<need>:<reach_id>`). One rise is one
thought: such a need waits up to 6 minutes for its offer, and does not wake Prime by itself while the offer is open. With no offer it
wakes Prime as before. Once the need woke Prime, or its offer was in the frame of any thought, orion-mind keeps that
(`needs.reached`) until the need is gone, and neither the need nor a later offer wakes Prime again (guard 6 in
`orion/prime/hunger.py`). The offer's own id stays there for a day, so it wakes nobody after its need is gone. While the event list is unread, the last known offers stand. One silence of Juniper's leads to at most one
`to_juniper` message from what it brought (`needs.silence_offers`): a second is left out, and the next frame says so. The limit
ends when she writes; before a message is left out, her last message is read once more, and when that read fails the message goes. A
message whose answer picks or acts on any other concern goes and is not counted. Every other message goes as before. Both are saved under a Redis key of their own (`orion:prime:need_reach`), never in `orion:prime:state`:
other services read that and refuse a key they do not know. Switch orion-mind on first and off last. Before it is on, orion-hub must run this build: an older one
refuses an order with `for_need`, which Prime logs (`prime_intention_order_unanswered`) and sends again. So must orion-harness-governor: Orion's `dig want` needs
`--for` there. A start with the switch off removes the key. An open need that Prime takes on becomes one turn
that opens the wants and holds one for the need, says a new one, or says that nothing is wanted. Its act names no goal, because
there is no want yet; the want it ends in names the need (`from_need`).

**A take-on that ends without a delivery stops its run.** Prime asks orion-durable-runs to cancel it, also when the order's
answer was lost (the run may exist) and when the run could not be read 30 times in a row. Not when the run ended, when Hub
refused the order, or when the carry turn already answered the concern. The act closes at once either way. When
orion-durable-runs did not say the run is over, the ended take-on keeps `cancel_until` (the run's latest deadline, saved in
`orion:prime:intentions`) and Prime asks again once a minute. Until that is settled the run counts as open for `ONE_AT_A_TIME` (the
frame and the refusal say so) and for the offers of a chore, a letter fix and a choosing turn (`counts_as_open`). This asking goes on
while presence is OFF; nothing else does. It is settled when the run's status is terminal, when `cancel_until` passes
(`prime_intention_run_cancel_given_up`), or on a 404 later than 10 min after the close (`CANCEL_404_FINAL_SEC`). An earlier 404 can
mean Hub is still starting the run: each order carries `IntentionOrderV1.start_by`, 120 s after it was sent, and Hub starts no run
later than that. A letter fix starts through Cortex, which has no such limit, so its 404 is never final. A run that had already
finished delivers nothing, and the ended take-on's note says so. Failures log `prime_intention_run_cancel_failed`.

**An order sent again** (its answer was lost) keeps its words after the concern is gone: they are read from the record of ended
concerns. For a general take-on and an attention win the order names the latest deadline the act can wait for
(`IntentionOrderV1.horizon_at`), so an order answered hours late cannot start a run that outlives its act.

**A promise made outside a chat with Juniper** (a curiosity run, a consult, a daily letter, a game sitting; 2026-12-23) can be
taken on too. Its reply goes to the next daily letter. The turn is told to check first whether it was already done. A promise
from a carry turn stays refused (loop guard). The slot order is unchanged: a promise made to Juniper in a chat goes first.

**Bad references do not cost Prime a question** (2026-12-23). A ref that cannot be used is dropped, an id the run could not
open is taken out of the text, and the act's note says so. The question is refused only when no words are left. When a
question cannot go (one is waiting, one of Prime's is open, or Hub's answer could not be read twice), the frame says so
before Prime thinks.

Deploy order for these: orion-durable-runs, then orion-hub, then orion-mind. orion-mind last matters most for a promise: an
older Hub refuses that order, and a refusal spends the concern's one run. An older Hub answers every order from this orion-mind
with 422 (it does not know `start_by`); Prime asks again, so nothing goes out until Hub is updated.

Rolling back past 2026-12-23 goes the other way round: orion-mind first, then the clean-up script with orion-mind stopped, then
orion-hub, then orion-durable-runs. `services/orion-durable-runs/app/needs_reader.py` reads `orion:prime:intentions` strictly: an
older orion-durable-runs that finds one `own_choice`, `carry_ref` or `cancel_until` reads the whole record as unread
(`physiology_needs_prime_intentions_unreadable`), and the needs then lose what Prime has taken on. An older orion-hub refuses the
order's words with 422. The hazard for orion-mind itself and the script are the ones below, with `--own-choices-only` instead of
`--attention-wins-only` (which takes both kinds out). The script also takes out `carry_ref` and `cancel_until`: the older image never
asks for a cancel again, so such a run goes on until its own deadline.

Rolling back orion-mind past 2026-12-22 while `orion:prime:intentions` names an `attention_win` (open or done): the older
image cannot read the record, logs `prime_intentions_load_failed` and starts empty, and its next save overwrites the whole
record. Open take-ons of every source lose their delivery. So, with orion-mind stopped, run
`scripts/prime_state_to_plain.py --redis-url <url> --attention-wins-only --apply` before the older image starts. It takes out only
those entries, keeps the old value for 7 days, and refuses while the record still changes. Without `--apply` it only prints.

- Record: Redis `orion:prime:intentions` (`PrimeIntentionsStateV1`; no quote text is ever stored in Prime's state).
- Logs: `prime_intention_taken`, `prime_intention_ordered`, `prime_intention_order_unanswered`,
  `prime_intention_closed`, `prime_intention_open_failed`, `prime_intention_step_failed`.
- Deploy order: orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch, orion-durable-runs, then orion-mind.
