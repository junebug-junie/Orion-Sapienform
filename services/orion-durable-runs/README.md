# orion-durable-runs

Durable, resumable cognition runs, kicked off from cortex. Step 3 of the
attention-schema-surface ordering; design and evidence in
`docs/superpowers/specs/2026-09-06-durable-cognition-runs-from-cortex-design.md`.

**What it does, in one sentence:** a curiosity investigation (Orion's longest act
of cognition, 10-40 minutes) used to live entirely in Hub's process memory and died
with every Hub redeploy; now its state machine lives here under a Postgres
checkpointer, a restart of Hub or of this service resumes the run at its next
node with the same `run_id`, and cortex sees every kickoff.

## Flow

```
Hub tick (scheduling, material, worldview, prompt)
  -> orion:cortex:request  (context.metadata.durable_run = DurableRunRequestV1)
  -> orion-cortex-orch dispatches -> orion:durable:run:request   (this service, single consumer)
  -> graph: harness_turn -> read_turn_result -> publish_attention_row -> journal -> finish
       harness_turn = RPC back to Hub on orion:curiosity:turn:request (only Hub can run the saga)
  -> every node transition: orion:durable:run:state -> sql-writer (substrate_durable_run_state)
                                                    -> Hub (completed + reach_out -> outreach)
                            + one attention-surface row (process=durable_run)
```

## Resume semantics

- A thread is unfinished when the compiled graph's state snapshot still has a
  `next` node, or a step whose results are saved while the checkpoint after it is not
  (`pending_node` in `app/runner.py`, issue #5801). That step is not run again.
  Unadmitted unfinished ids live in `durable_runner_open_runs` (`terminal IS NULL`).
  GPU-booked unfinished ids live in `durable_admission_runs`. On boot and every
  `DURABLE_RUNS_RESUME_SWEEP_SEC` the runner opens those ids only and re-invokes
  each with `None` input; LangGraph continues from the next node with every earlier
  node's result intact. Boot does not list `public.checkpoints` (issue #5903).
  Boot refuses to start when that table is missing or its login cannot write it, and logs
  `durable_runs_open_run_list store=PostgresOpenRunStore`.
- One driver per run id in the process: a start and a pickup both claim the id first (`DurableRunner._claimed`),
  so a request that lands while boot resumes the same run does not drive it a second time.
- A run whose saved state cannot be read, or that cannot be put on the list, is refused: nothing runs, and a
  `failed` state event says `run_state_not_read` or `open_run_not_recorded`. A finished run whose row cannot be marked stays listed (`durable_run_end_not_recorded`);
  the next sweep reads the end from its checkpoint and marks it, without running a step or reporting it again.
- A listed run that was killed before its first save has no brief to run from: one `abandoned` event with
  `never_saved`, and the row ends. Asking for the same id again lists it again.
- `harness_turn` is the one node whose *work* is not resumable: Hub runs an FCC
  subprocess. A restart mid-turn re-issues the turn (same `run_id`, `attempt+1`).
  Resume saves the daily-cap slot, the continuation, and everything after the turn --
  not the FCC minutes.
- A thread older than `DURABLE_RUNS_MAX_AGE_HOURS` is abandoned (one `abandoned` state
  event), never resumed into a different day's material. Its age counts from the request, so a first
  step that always fails is not retried for longer than that. If the mark that ends it cannot be saved, the log
  says `durable_run_abandon_unsaved` at each sweep; the event is written once per process.

### Checkpoint pruning (2026-11-12)

The Postgres saver keeps every checkpoint, pending write and channel version forever, and every
saver call runs behind ONE lock per saver. Measured 2026-11-12, when the resume sweep still listed every
checkpoint (`alist(None)`): the listing read 53.8k checkpoints in
16 s warm (~4M buffer hits), 9 s of it the three `temporal_self` day threads, whose blob join
hashes every blob the thread ever wrote (5,321 rows to return 10). While it ran, temporal_self's
own checkpoint read waited on that lock.

Since issue #5219 the sweep stopped listing every checkpoint of every thread. Since issue #5903 it does
not list checkpoint threads at all: it reads `durable_runner_open_runs` where `terminal IS NULL` and
opens those run ids. GPU-booked unfinished work is `durable_admission_runs`, not this list.

After a deploy, read two `durable_run_sweep_window` lines: `took_s`, `list_ms` (the open-run list query),
`listed`, and `unfinished`. The number of kept checkpoint threads is not on that line any more: read `threads=` on the
hourly `checkpoint_prune` line, or `checkpoint_prune.last.totals.threads` on `/health`. No alarm watches it: the sweep no longer reads those threads, so growth costs disk and the prune pass, not boot. `GET /runs/unfinished` lists only what this sweep drives, not admitted runs,
and answers 503 when it cannot say.

`app/checkpoint_prune.py` keeps, per `(thread_id, checkpoint_ns)`: the newest checkpoint, its
pending writes, and the blob each channel's newest version points at. It deletes older checkpoints,
their writes, and superseded channel versions. Nothing at or above the newest is touched, so a
writer racing it is safe. Durable-runs never reads history (no `aget_state_history`).
Resume opens a checkpoint by run id. It does not list newest ids across `public.checkpoints`.

- In-service: `DURABLE_RUNS_CHECKPOINT_PRUNE_MODE` = `off` | `dry_run` (shipped) | `apply`, every
  `DURABLE_RUNS_CHECKPOINT_PRUNE_INTERVAL_SEC` (3600), first pass 5 min after boot, on its own
  connection (never the saver's lock). Log line `checkpoint_prune mode=... ckpt_del=...`;
  `/health` -> `checkpoint_prune`. Skips a pass while a `pg_dump` runs.
- By hand: `docker exec orion-athena-durable-runs python /app/scripts/prune_checkpoints.py`
  (dry run; `--apply` deletes; `--thread-prefix temporal_self:` limits it; `--json`).
- Only the `public` checkpoint tables (durable-runs). The GPU pool's `gpu_pool` schema is not covered.
- It never deletes whole threads: a finished run keeps one checkpoint. The resume sweep no longer
  grows with that count, because it reads the open-run list. Dropping finished threads still needs
  a separate yes.
- Repo-wide readers of older history: `orion/memory/referents/backfill.py` (now falls back to the
  newest checkpoint's `answer_text`). A `DeltaChannel` (`add_messages`) in any durable-runs graph
  would be truncated; `tests/test_checkpoint_prune.py` fails if one appears.

### One failed-attempt policy for admitted work nodes (2026-10-23)

`app/admitted_graph.py:failed_attempt` decides what an exception from a work node does, so a
crash or timeout resumes from the checkpoint instead of ending the run. Used by
`curiosity.investigate`, `self_sense_eval`, `self_study.reflect` and `curiosity.compaction`.

- **Transient** (any other exception: the node timer's `TimeoutError`, a failed turn's
  `RuntimeError`, a transport error that raises): the hold is handed back (a re-queued hold
  keeps its place), `attempt` +1, and the run waits `DURABLE_RUNS_RETRY_BASE_SEC * 2^(n-1)`
  (capped at `DURABLE_RUNS_RETRY_MAX_SEC`) in `retry_wait`, or re-queues at once in graphs
  without that node (reflect, compaction: `backoff=False`). Note: the runner's turn RPC turns
  a bus timeout or bad reply into an `ok=False` result, not an exception, so for self-sense
  that is a recorded empty answer (the per-question contract), not a retry.
- **Deterministic** (`ValueError` incl. pydantic `ValidationError`, `TypeError`,
  `LookupError`, `AttributeError`, ...; `is_deterministic`, by type, never by error text):
  fails at once with `last_error = "deterministic: ..."`: a code or input bug a retry cannot fix.
- **Rejected model answer** (`orion.cognition.model_output.ModelOutputRejected`, a `ValueError`
  subclass raised only where an LLM answer is parsed/validated, e.g. `record_answer` in
  `orion/curiosity/compaction.py`): treated as **transient** -- the next sample differs. Failing
  these fast (#2899) stopped curiosity.compaction: 0 batches saved 2026-10-24..27 over 9 runs.
- **Budget spent** (`DURABLE_RUNS_RETRY_MAX_ATTEMPTS`; urgent runs 2) or a retry that cannot
  get a whole attempt before the deadline: `failed`.

Not on this policy, on purpose: `reading.turn` (Hub's seed queue owns bounded retries; a
second loop would nest), `journal.compose` and `memory.episode_distill` (an unparseable
draft does recover on a fresh sample: their own minimum-attempt retry), `compactor.digest`
(falls back to the deterministic merge), `orion_day.letter` (per-node attempts),
`reverie.visual` / `dream.carry` (deferrals that never spend an attempt). Each already
retries with backoff.

### A step's RPC published to nobody waits out the deploy (2026-11-03)

Every RPC a work step sends asks the bus for a live listener (`require_listener=True`). When the
answering service is restarting, the bus raises `RpcPublishedToNobody` (a subclass of
`RpcNoListener`): PUBSUB NUMSUB read 0 workers in the same transaction as the PUBLISH, so nobody
received the request. Live 2026-10-31: 16 reading runs failed this way in four bursts, each a
redeploy.

`app/admitted_graph.py:listener_wait` handles it before any graph's normal failure path: the
hold is handed back, the run waits `DURABLE_RUNS_LISTENER_WAIT_BASE_SEC * 2^(n-1)` (capped at
`DURABLE_RUNS_LISTENER_WAIT_MAX_SEC`; defaults 60 s doubling to 300 s), then takes a fresh hold
and replays the step. **No attempt is spent.** `listener_waits` counts these per run; past
`DURABLE_RUNS_LISTENER_WAIT_MAX_TRIES` (default 6, ~22 min in total; 0 = off), or when the wait
would leave no whole attempt before the deadline, the error takes the graph's normal path as
before. Urgent runs (`brief.urgent`) wait within the urgent budget instead: at most 2 waits, 10 s
then 20 s. Each wait is a `run.listener_wait` event (`waits`, `case`, `retry_at`, `error`; `case` is
`published_to_nobody` or `lost_in_flight`). Graphs that go
straight back to `resource_request` (reading, compactor digest, curiosity compaction) are parked
by `hold = {"retry_at", "listener_wait"}`, which `AdmissionRuntime.register` waits out; graphs
with a `retry_wait` node also get `retry_at` on the state.

Wired into: `curiosity.investigate`, `self_sense_eval`, `harness.echo_smoke`, `pr.field_note`,
`reminiscence.episode`,
`curiosity.compaction` (via `failed_attempt`), `reading.turn`, `compactor.digest`,
`journal.compose`, `memory.episode_distill`, `orion_day.letter`. `reverie.visual` and
`dream.carry` already treat any transport error as a backed-off deferral that spends no attempt.

**The in-flight case is replayed only for `reading.turn`.** `RpcNoListener` "while awaiting its
reply" means the request WAS delivered and its listener went away mid-step: it may have done work
(a curiosity turn has tools), and a request that itself crashes its worker would loop. Every other
workflow keeps the normal attempt path for it. `reading.turn` opts in with
`app/reading_graph.py:IN_FLIGHT_RESENDS` (2): the Hub reading turn is read-only (`no_write`, no
chat history; the motor gets WebFetch/WebSearch only) and nothing lands until Hub consumes the
run's result, so a duplicate costs compute plus its own trace rows under a fresh turn correlation
id. Same backoff, urgent and deadline rules; its own counter `listener_in_flight_resends`; past 2
the run fails as before. `DURABLE_RUNS_LISTENER_WAIT_MAX_TRIES=0` turns this off too. Live
2026-11-03: 3 readings failed this way during Hub redeploys at 18:12 and 18:26 UTC.

**A chat turn the GPU pool gave no card waits too (case `no_gpu`).** A chat run holds no GPU, so the pool can refuse one of its
model calls: it is busy, restarting, or shedding heat. The run waits 15 s, doubling to
`DURABLE_RUNS_LISTENER_WAIT_MAX_SEC`, and runs the same attempt again. No attempt is spent (`no_gpu_waits`,
`last_error` `no_gpu_wait:N/30`). The run's deadline ends the waiting. A request that can never fit is a failed attempt as before
(`orion/hub/chat_turn_path.py:refused_for_no_gpu`). So is a refusal after a model already answered in that attempt's harness turn
(`debug.model_answered`): running it again repeats work. Hub's page text uses the same test.
`DURABLE_RUNS_LISTENER_WAIT_MAX_TRIES=0` turns this wait off too.

A wonder sitting that finds Juniper talking (or the body busy) before a turn also waits without spending an attempt: 5 minutes at
a time, with the GPU handed back, until its deadline (`quiet_waits`, `last_error` `quiet_wait:N/100`). Its saved turns are never
asked again. Hub going away in the middle of one is waited out too, up to 3 times (`WONDER_IN_FLIGHT_RESENDS`). Any other fault,
or a reply that could not be read, gets the ordinary `DURABLE_RUNS_RETRY_MAX_ATTEMPTS`.

Eval: `evals/deploy_window_listener_wait.py` (16 readings unheard for a deploy window: all 16 fail
with the wait off, all 16 complete with it on, no attempt spent; plus a Hub that vanishes
mid-turn: those readings are re-sent and complete, at most 2 re-sends each). Mutation eval:
`evals/listener_wait_mutations.py`.

## Workflow registry (2026-09-21)

### Admitted reading turns (2026-09-26)

`reading.turn` exists only in the admission registry, not the legacy unleased
runner. Its typed brief names a seed, stage, immutable prompt, session and turn
budget. Resource waiting uses the same checkpoint/hold/heartbeat/recovery machinery
as the existing admitted graphs. The work node calls Hub over
`orion:reading:turn:request`, with a required hold, and checkpoints its result and
source-fetch receipts. Hub owns parsing, evidence validation and journal landing.
There is no second model retry loop: Hub's seed queue retains bounded retries.
Hold recall/loss requeues without spending a reading attempt.

The status API includes `reading_result`, `error` and `work_started` for this
workflow. The last field comes from the existing persisted `run.started` event,
not config or a guessed elapsed-time threshold. Failed/completed events carry
the actual hold-fenced turn correlation. Queue cancellation is not completion.

### Memory episode distiller (`memory.episode_distill`, 2026-10-02, SHADOW)

One closed conversation episode distilled into Orion-voiced memories (`app/episode_distill_graph.py`,
contracts `orion/schemas/memory_episode.py`, spec `docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md`):
`load_episode -> resource_request -> resource_wait -> distill -> persist -> finish`.

- **Trigger:** this service subscribes `orion:memory:episode:closed` (orion-memory-consolidation's
  Rule 3 shadow tracker) and submits the run itself through admission. `run_id = memdistill-<episode_id>`,
  so a re-delivered event is a duplicate the store refuses. Command-only and non-direct episodes get no run.
- **Hold:** route `memory_distill` (`config/gpu_pool.yaml`: its own class `memory_distill`, roles `[agent]`,
  i.e. the 27B on gpu1 only -- never the gpu2 seat or the lent chat card) at `priority: system`. System runs share a small driver pool (`MAX_CONCURRENT_SYSTEM_DRIVERS=3`, sized for Hub's parallel session round-ups), so a
  distill run is not stuck behind four background turns, and the pool ranks it above background holds.
- **distill:** one direct LLM gateway call (more only when an answer is cut at the token limit) (`orion:exec:request:LLMGatewayService`) with `options.gpu_lease`;
  not through cortex-orch (its recall step would mix retrieved memories into the evidence). JSON-object output,
  thinking off. An unparseable answer is a bounded, backed-off attempt.
- **persist:** releases the hold, validates deterministically (`orion/memory/episode/validate.py`: every quote
  checked against the turn's FULL text; voice downgraded when its evidence does not support it; internal channels
  never labelled as Juniper's words), then writes `episode_memory*`, `memory_tension_shadow` and
  `episode_distill_run` in one idempotent transaction. Rejected candidates go only to `episode_memory_event`.
- **Reconciler** (`app/episode_distill_reconcile.py`, every `MEMORY_EPISODE_RECONCILE_INTERVAL_SEC`): closed
  episodes with no `episode_distill_run` are resubmitted as ordinary durable runs -- the base id for a lost close
  event, `memdistill-<episode>-a<N>` for a failed one older than 1 h, at most `MEMORY_EPISODE_DISTILL_MAX_ATTEMPTS`.
- **By hand:** `POST /memory/episodes/<episode_id>/distill-again` submits one closed conversation again after those runs are used up,
  however old it is. It answers with the new run id, and refuses a conversation that has a distill run or one still going.
- **Nothing live reads these tables.** The daily old-vs-new report (orion-memory-consolidation) does.
- **Env:** `MEMORY_EPISODE_WRITER_ENABLED` (kill switch), `CHANNEL_MEMORY_EPISODE_CLOSED`,
  `MEMORY_EPISODE_DISTILL_ROUTE`, `MEMORY_EPISODE_DISTILL_TIMEOUT_SEC` (<= 900), `MEMORY_EPISODE_DISTILL_MAX_TOKENS` (8192, for each call:
  a conversation whose answer is cut there is split at a turn boundary and each part is asked on its own; one turn that is still too
  long fails as `distill_truncated_at_max_tokens`, or `answer_cut_at_max_tokens` when the gateway refuses it, not as invalid JSON),
  `MEMORY_EPISODE_DISTILL_DEADLINE_HOURS` (< 24), `CHANNEL_LLM_INTAKE`.
- **Deploy order:** apply `manual_migration_episode_memory_v1.sql`; deploy orion-sql-writer (parses
  `DurableRunStateV1` with the new workflow), orion-llm-gateway and orion-gpu-pool (they read the new
  `memory_distill` route from `config/gpu_pool.yaml`), then this service. orion-memory-consolidation (the
  producer of the close event) can go any time after.

#### Referents after each distill (memory Stage 2, 2026-10-06)

After the memories are written, the same transaction (in a savepoint, so a fault never loses
them) resolves each memory's referent keys to graph nodes and keeps Juniper's own names for them
(`orion/memory/referents`). Kill switches, all shipped on:

| Concept | What it means in plain English | Producer | Consumer | Test |
|---|---|---|---|---|
| `MEMORY_REFERENTS_ENABLED` | Run the referent step at all. | settings | `AdmissionRuntime._referent_policy` | `tests/test_episode_distill_referent_policy.py` |
| `MEMORY_ALIAS_GROUNDING_AUTO_ACCEPT` (`alias_grounding_v1`) | A name Juniper actually said is usable at once. Off: every name waits for review. | settings | `orion/memory/referents/resolve.py` | same + `orion/memory/referents/tests` |
| `MEMORY_COOCCURRENCE_AUTO_ACCEPT` (`source_cooccurrence_v1`) | Things named together in one of Juniper's sentences are linked at once. Off: the links are only proposed. | settings | `orion/memory/referents/cooccurrence.py` | same |

### Admitted journal compose (`journal.compose`, 2026-09-30)

One journal entry, composed under a GPU pool hold (`app/journal_compose_graph.py`, contract
`orion/schemas/journal_compose_run.py`): `resource_request -> resource_wait -> compose -> publish -> finish`.
Admission-only (the request validator refuses it without `admission`). `compose` sends the
`journal.compose` cortex verb (`orion.journaler.build_compose_request`) with `options.gpu_lease`, so
the gateway attaches the call to the hold; `llm_route` stays the brief's route (the hold's role is
never a route). Waiting for the hold is never an attempt -- a busy pool at 06:00 local is a
checkpointed wait bounded by `admission.deadline_at`. A failed compose (non-ok, empty or unparseable
draft, transport) is an attempt: the hold is handed back and the run sleeps in `retry_wait`
(`DURABLE_RUNS_RETRY_BASE_SEC` * 2^n, capped at `DURABLE_RUNS_RETRY_MAX_SEC`) before asking again,
at least `JOURNAL_COMPOSE_MIN_ATTEMPTS` (6) times. `publish` releases the hold, then publishes
`journal.entry.write.v1` with the brief's fixed `entry_id` and the checkpointed `created_at`; a
publish failure raises and the driver's bounded checkpoint resume retries publish without
recomposing. sql-writer's journal table is insert-only, so a replayed write with the same entry_id
is dropped and `journal.created` is not re-emitted (no second email). The brief carries the
curiosity section as pre-rendered text (`body_appendix` + `body_appendix_markers`), never another
service's schema. First producer: orion-actions'
world-pulse journal (`trigger_kind=world_pulse_digest`, run_id `world-pulse-journal:<world-pulse run_id>`,
deadline = next local midnight). Finish detail: `line=journal`, `entry_id`, `trigger_kind`,
`published`, `attempts`.

Deploy order (additive `Literal`/brief on `extra="forbid"` models): orion-durable-runs, then
orion-cortex-orch (it validates `DurableRunRequestV1`) and orion-sql-writer (it validates
`DurableRunStateV1` rows), then the producer.

### Admitted visual reverie (`reverie.visual`, 2026-09-28)

One image per run, checkpointed after every stage
(`app/reverie_visual_graph.py`; spec
`docs/superpowers/specs/2026-09-28-visual-reverie-durable-graph-design.md`).
orion-thought does every stage's work over `orion:reverie:visual:step:request`
(reply `orion:reverie:visual:step:reply:<correlation>`, one correlation per RPC,
derived from run id + step + call count + restart fence so replies never cross):

```text
prepare -> resource_request -> resource_wait -> generate -> caption -> finish
   ^            ^                                  |            |
   |            +------ retry_wait <---------------+------------+
   +-- retry_wait                                     (any node) -> failed
```

- **prepare** (no hold): thought claims the attempt, runs interpret, freezes the
  prompt. `done` saves `attempt_id`; `terminal` (e.g. `already_satisfied`) goes
  straight to `finish` without ever asking the pool for a hold.
- **generate** runs under the run's pool hold: `resource = service.route.diffusion`
  is placed by `config/gpu_pool.yaml` `hold_routes.diffusion` (class `diffusion`).
  The hold is **released as soon as generate answers**, so caption (and interpret,
  inside prepare) never carry it.
- **caption** (no hold). `retry` with reason `needs_generate` (the image is gone from
  disk) goes back through the hold to generate, after a backoff of
  `DURABLE_RUNS_RETRY_BASE_SEC * 2^(n-1)` (capped at `DURABLE_RUNS_RETRY_MAX_SEC`) on the
  run's regeneration count `n` (state `regenerations`), so a storage fault that keeps
  losing the image cannot re-render back to back. Still bounded only by the deadline.
- **Retries never spend the run's attempt budget.** A step `retry`, an RPC timeout or
  a transport error releases any hold and waits `retry_after_sec` (thought's hint) or
  `DURABLE_RUNS_RETRY_BASE_SEC * 2^n` capped at `DURABLE_RUNS_RETRY_MAX_SEC` (never
  below 1 s), then resumes at the same stage. A recalled/lost hold re-queues. A generate
  or caption `retry` whose reason says thought has no prepared attempt (`not_prepared`,
  `plan_not_frozen`, `attempt_missing`) releases any hold and resumes at **prepare**
  instead, since retrying the same stage could never fix it.
- **The run deadline is the only failure bound**: `admission.deadline_at` (submit +
  baseline interval; a resubmit of the same run with a different `deadline_at` is the
  same run -- the first submission's deadline wins). Whichever node, wait or driver
  notices it ends the run `failed` with `last_error = retry_window_expired`.
- **Abandon is reliable.** Whenever a run ends without `completed` (deadline, operator
  cancel, resume-failure bound, any graph failure), the driver records
  `run.abandon_pending` in the run's event log *before* the terminal projection, then
  sends thought `step = abandon` in the background (30 s bound) *after* it -- the
  terminal never waits on thought. `attempt_id` is sent when known; otherwise thought
  resolves the attempt by `visual_request.dispatch_id` (a lost prepare reply cannot
  strand a claimed attempt). Only `done`, or `terminal` with reason `attempt_mismatch`
  (nothing of ours to close), counts: it is recorded as `run.abandon_acked` and clears
  the pending record. A timeout, transport error, `retry`, or any other `terminal`
  (e.g. an older thought rejecting the request) stays pending and the reconcile loop
  re-sends it after `DURABLE_RUNS_RETRY_BASE_SEC * 2^(n-1)` (capped at
  `DURABLE_RUNS_RETRY_MAX_SEC`). Pending records live in `durable_resource_events` (no
  new table; optional index `manual_migration_durable_resource_abandon_pending_v1.sql`),
  are re-read newest-first every `DURABLE_RUNS_HOLD_STATUS_POLL_SEC`, and so survive a
  durable-runs restart. After `ABANDON_GIVE_UP_SEC` (3 h, `orion/durable_runs/registry_store.py`)
  retries stop: thought's own max-age sweep has released the attempt by then. Paused or
  completed runs are never abandoned.
- Restart: `generate` is the work node. A restart mid-generate fences it and replays it
  under the same hold (thought's generate is idempotent: the recorded artifact, or a
  `generate_in_flight` retry). A restart after generate resumes at caption, with no
  hold and no second generate.
- Stage RPC wait: `DURABLE_RUNS_REVERIE_VISUAL_STEP_TIMEOUT_SEC` (generate waits
  `max(that, brief.timeout_sec)`; the held generate is also bounded by the brief's
  budget and the deadline).

`run.completed` detail: `dispatch_id`, `proposal_id`, `decision_id`, `attempt_id`,
`chain_id`, `outcome`, `reason`, `artifact_sha256`, `execution_receipt`, `retries`,
`generate_elapsed_sec`, `visual_elapsed_sec` (thought's real-work seconds summed over
done steps -- dispatch's cost; never queue or hold-wait time), `started_at`,
`finished_at`. `run.failed` / `run.cancelled` carry the same ids plus `retries`,
`error` / `last_error` and the last stage `reason`. The status API adds a
`reverie_visual` block (attempt, outcome, retries, retry_at, elapsed, deadline),
`error` and `work_started`.

A **dream image hop** is a `reverie.visual` run whose brief carries `dream_hop`
(`DreamHopImageV1`, submitted by a `dream.carry` run below). Every step request it sends
(prepare/generate/caption/abandon) carries the same `dream_hop`, and its `run.completed`
detail adds `caption` (what thought saw). A waking painting is unchanged: its step payloads
omit `dream_hop` entirely (an older orion-thought keeps accepting them during a rolling
deploy) and its detail has no `caption` key.

### Admitted dream carry-through (`dream.carry`, 2026-10-10)

Spec: `docs/superpowers/specs/2026-10-10-dream-carry-through-design.md`. Contract:
`orion/schemas/dream_carry.py`. Graph: `app/dream_carry_graph.py`.

```text
next_hop -> resource_request -> resource_wait -> text_hop -> next_hop      (even hop: text)
next_hop -> image_submit -> image_wait (polls itself) -> next_hop          (odd hop: image)
next_hop -> finish_dream -> finish                                         (all hops made)
hop stage: retry_wait -> same stage;  deadline / terminal -> finish_dream (partial)
```

- **Text hop:** one `DreamCarryStepRequestV1(step="text")` RPC to orion-dream on
  `orion:dream:carry:step:request`, under the run's own hold (admission
  `llm.route.metacog_background`, class metacog, background); the hold is released as soon as
  the hop is checkpointed. `retry` (or transport trouble) hands the hold back and backs off: never
  an attempt. `terminal` stops the carry.
- **Image hop:** a child `reverie.visual` run submitted inside durable-runs
  (`AdmissionRuntime.submit`), run id `reverie_visual_run_id(dream_hop_dispatch_id(carry, hop))`,
  painting the previous text hop's `image_prompt`, diffusion hold, deadline
  `min(carry deadline, now + DREAM_CARRY_CHILD_WINDOW_SEC)` (default 2400, never above 6600), so a
  hot cabinet cannot keep thought's single painting slot on a dream picture for hours. No child
  (first or replacement) is submitted with less than `DREAM_CARRY_CHILD_MIN_WINDOW_SEC` of the carry
  left: the carry finishes partial (`image hop N: only Ns left`). The carry holds nothing:
  `image_wait` re-reads the child's terminal fact (`DurableRunRegistryStore.terminal_detail`) every
  30 s (one checkpoint per poll: LangGraph has no checkpoint-free wait in this runtime).
  - A child that ends without a picture for a **retryable** reason (failed with
    `retry_window_expired` / `workflow_deadline`, or completed `deferred_thermal` /
    `deferred_busy` / `deferred_resource` / `unknown`) is replaced, after
    `max(admission backoff, DREAM_CARRY_CHILD_RETRY_GAP_SEC)` (default 900: thought's 600 s cooldown
    plus a baseline tick, so a waking painting can claim the slot in between), by a fresh child for the same hop with dispatch
    `dream-carry:<run>:<hop>:r<n>`, at most `DREAM_CARRY_CHILD_MAX_ATTEMPTS` (3) children per hop and
    only while `DREAM_CARRY_CHILD_MIN_WINDOW_SEC` (900) of the carry is left. Live reason: most
    waking paintings end `retry_window_expired` after `thermal_refused`.
  - Anything else (cancelled, a terminal failure, a non-deferral outcome), or attempts / window
    exhausted, stops the carry (`image hop N: <why>`, e.g. `image hop 3: thermal_refused x3`).
  - Every child id is kept in `child_run_ids`; a carry that ends (any terminal, completed-partial
    included) cancels the current attempt's child if it is still running.
- **Finish:** `step="finish"` with every hop made and `stopped_reason`; orion-dream writes the
  dream. It keeps retrying for `DREAM_CARRY_FINISH_GRACE_SEC` (default 1800) past the deadline so
  a partial carry is still written; after that the run fails with the last finish error.
- **Deadline** (`admission.deadline_at`, required: `AdmissionRuntime.submit` refuses a carry
  without one, since text/finish retries never spend attempts): any hop stage past it finishes **partial** with
  `stopped_reason="deadline at hop N: <last reason>"`. A carry that made no hop at all still calls
  finish with `hops=[]`: orion-dream answers done with `dream_id="story-fallback:<trigger_id>"` (the
  sleep's one-paragraph story) or terminal for a hand-started carry (run failed). The driver does not fail a pending carry at its deadline (the graph
  owns it); it only backstops it after deadline + grace + `DURABLE_RUNS_RETRY_MAX_SEC`.
- Hops in the checkpoint are never redone (the next hop index is `len(hops)`); a replayed image
  submit dedupes on the deterministic child run id.
- **Orion's now** (#3972, `DREAM_CARRY_NOW_ENABLED`, default true): just before hop 0 the carry reads
  `GET /temporal-self/now?organ=dream` once (`app/dream_day_store.py read_now`, `reader_run_ref
  dream_carry:<run_id>`, `since` = the later of 24 h ago and the dream organ's newest closed read (a carry's or the day dream's)) and checkpoints
  `now_shown_id` and the items. The explicit `since` makes it an inspection read: it never moves the dream
  organ's cursor, so carries never shrink dream.day's window, and consecutive carries are not shown the same items
  (`evals/dream_carry_now_live_read.py`, read-only). An orion-dream older than #3972 refuses `now`
  (`invalid_request`): hop 0 is asked again without it (`dream_carry_now_refused_by_orion_dream`,
  `now_status=refused`, read never closed), so deploy order costs no carry. Hop 0 alone is shown the items; its `now_cites` are checkpointed, kept to the shown
  ids. When the run ends at finish (done, terminal, or past its grace), the cites (possibly none) go to
  `POST /temporal-self/now/use` (`record_cites`, citing ref `dream_carry:<run_id>`), which closes the read.
  A read whose hop 0 never came back stays open. The now unavailable -> the carry runs as before; a failed
  close is recorded (`now_close_error`), never a failed run.

`run.completed` detail: `trigger_id`, `hops_planned`, `hops_made`, `stopped_reason`, `dream_id`,
`child_run_ids`, `retries`, and `now_status`, `now_shown_id`, `now_shown`, `now_cites`, `now_closed`,
`now_close_error`. `run.failed` / `run.cancelled` add `error` / `last_error` and the
in-flight `child_run_id`. The status API adds a `dream_carry` block.

### Admitted compactor digest (`compactor.digest`, 2026-09-30)

The LLM half of cortex-orch's daily `github_compactor_pass` / `chat_history_compactor_pass`
(`app/compactor_digest_graph.py`; contract `orion/schemas/compactor_digest_run.py`). Before this
the compactors made several digest calls in-process inside one synchronous workflow RPC, each on a
one-inference gateway lease; at 06:00 the pool was busy and those failed with
`gpu_pool_unavailable:deadline`, papered over by an in-process retry and a 3600 s scheduler wait.

    resource_request -> resource_wait -> digest (loops) -> finalize -> finish

- cortex-orch fetches the day (GitHub PRs / chat turns), builds the chunk inputs, and submits the
  run on `llm.route.agent` background admission with `deadline_at` = window end + 24 h. The
  `run_id` is `compactor:<workflow>:<window>[:<repo>]:<input sha256[:12]>` (plus `:g<N>` for a
  re-submission after a failed/cancelled run), so a re-dispatch of the same window finds the
  existing run instead of starting a second one.
- `digest` makes ONE call per node run under `AdmissionRuntime.execute` -- a chunk digest, or the
  merge -- with `options.gpu_lease` so the gateway attaches it to the hold, and checkpoints the
  result before the next call. Which call is next is the pure step machine in
  `orion/cognition/compactor/map_reduce.py`. A restart resumes at the first undigested chunk.
  Waiting for the hold is never an attempt; a failed call (verb failure, empty / rejected / invalid
  JSON) is one of `DURABLE_RUNS_RETRY_MAX_ATTEMPTS` for that call (reset after each success).
  A chunk that exhausts them fails the run; a merge that exhausts them, drops a chunk's refs, or
  whose input is over `DIGEST_INPUT_CHAR_BUDGET` falls back to the deterministic join
  (`merge_mode=concatenated`, `merge_skipped_reason` says why).
- `finalize` releases the hold (no GPU needed), assembles the digest (card prose fitted,
  `journal_body` untrimmed) and sends `CompactorDigestResultV1` back to cortex-orch as
  `workflow_request.durable_digest`; orch writes the memory card + journal entry (stable ids, so a
  replay upserts) and notifies per the schedule's policy. A failed finalize raises and is retried by
  the driver's bounded checkpoint-resume without re-running any LLM call.
- `WORK_NODES["compactor.digest"] = {"digest"}`. The terminal state row settles the orion-actions
  schedule run that submitted it.

### Harness steps: `app/harness_step.py` + smoke `harness.echo_smoke` (2026-10-29)

A durable workflow can run one step as one harness turn (the same `claude -p` motor chat and
curiosity use) and checkpoint the turn's final text as the step's result. This is the seam the
planned `reminiscence.episode` hops sit on.

- **Transport: nothing new.** The step sends the existing `CuriosityTurnRequestV1` on
  `orion:curiosity:turn:request` through `Runner._run_turn`, the RPC curiosity.investigate and
  self_sense_eval already use. Hub runs it with `execute_unified_turn` (`no_write`) under the run's
  GPU pool hold; Hub refuses a stale hold before the turn starts, and the governor dispatches it
  exactly as it dispatches a self_sense_eval question (a held turn skips Hub's own `_run_lock`). Explicit `session_id` and `source_tag`, so a step never
  borrows curiosity's investigation session.
- **Result:** `run_harness_step` returns `{step_key, text, final_len, turn_correlation_id, debug
  (bounded), harness_elapsed_sec, harness_started_at, harness_finished_at}`; the graph stores it at
  `state["steps"][step_key]`. `turn_correlation_id` is the harness turn's correlation id: the turn's
  stages are in `cockpit_turn_sighting` under it.
- **Failure:** `ok=False` (refusal, Hub timeout, `no_lookup`, `error_shaped_text`), empty text, or a
  reply for another turn raises `HarnessStepFailed` (a `RuntimeError`, so retryable). The graph sends
  it through the shared `failed_attempt` policy: backoff in `retry_wait`, a fresh hold, a fresh turn
  id (`harness_step_correlation_id`: uuid5 over run, step, attempt, fence, hold seq, take-backs).
  Past `DURABLE_RUNS_RETRY_MAX_ATTEMPTS` the run fails with the turn's error and names the turn
  (`detail.turn_correlation_id`). A step never completes with `final_len=0`.
- **Resume:** a checkpointed step is never re-run. A worker that dies mid-step: recovery cancels the
  pending step's turn by its checkpoint-derived id, then replays under the same hold.
- **Hub's lookup gate applies (hard constraint):** Hub's `_generate` requires at least
  `MIN_HARNESS_STEPS` (3) harness stream steps by default, and `_turn_result_for` does not override
  it. A step that uses no tool comes back `no_lookup` (a step failure) on every attempt. The smoke's
  prompt runs one Bash command for that reason. A pure writing step needs an optional
  `require_lookup` on `CuriosityTurnRequestV1` first (not built).
- **Session:** Hub resumes one claude session per `(run_id, source_tag)`. A retry continues the
  failed attempt's session; steps that need separate sessions need distinct `source_tag`s.

**Smoke `harness.echo_smoke`** (`app/harness_smoke_graph.py`, contract
`orion/schemas/harness_step_run.py`): `resource_request -> resource_wait -> harness_step -> finish`,
one step `echo`, agent lane, nothing persisted beyond the checkpoint, the admission row and its state
rows. Hand-triggered only:

```bash
python3 services/orion-durable-runs/scripts/harness_echo_smoke.py
```

It POSTs the run to `http://localhost:8124/runs`, polls `GET /runs/<id>` (which shows
`harness_steps`, `error`, `attempt`, `retry_at`, `harness_turn_meta` for this workflow), prints PASS
only when the run completed and the step text carries `harness echo smoke ok`, and prints the
`cockpit_turn_sighting` query for the turn. `--print` shows the request without submitting it.
Exit codes: 0 PASS, 1 FAIL, 2 submit refused or unreachable, 3 still running when polling gave up.
Brief `timeout_sec` must be 60..3600 s. Finish detail: `line=harness_smoke`, `turn_correlation_id`, `steps.<key>` (text capped at 2000
chars, `text_truncated`).

**Deploy order:** `harness.echo_smoke` is an additive `DurableWorkflowV1` value on
`extra="forbid"` models. Deploy orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch
before triggering the first smoke, or an old validator drops its state rows.

### PR field notes: GitHub poll + `pr.field_note` (2026-11-04, spec Patch 2)

After every merged PR, Orion writes a short field note on what changed in their body (spec
`docs/superpowers/specs/2026-11-04-pr-field-notes-design.md`; the dig half is #3100). This service
runs the automatic half.

- **Poll** (`app/pr_field_note_poll.py`, every `PR_FIELD_NOTES_POLL_SEC`=900 s). One unauthenticated
  GitHub search for PRs merged since `max(now - PR_FIELD_NOTES_LOOKBACK_H, PR_FIELD_NOTES_NOT_BEFORE)`.
  No token, no gh, no git: the repo is public. The 72 h lookback repairs a missed tick. A PR with a
  ledger record is done. A new PR costs one `/pulls/<n>/files` call to classify it:
  - dependency-only or tiny docs-only (Juniper's decision 2): the poll writes its **code record** at
    once (two more calls: merge sha, commit authors). No run, no model turn.
  - anything else: one `pr.field_note` run, id `pr-field-note-<n>`, agent lane, background priority,
    deadline 20 h.
  A PR whose runs all failed gets one more run (`-a2`) an hour later; then it stops and shows as a
  miss in `dig field-notes`. At most one note run is in flight (the spec's "one at a time"), at most
  10 GitHub detail calls per tick (the public limit is 60/h). A rate limit, a 5xx or a network error
  ends the tick. One PR's own trouble (a 404 on its files, a refused code record) is logged in
  `pr_errors` and that PR alone waits for the next tick. A PR whose first files page is full (100)
  always gets a note run, never a code record.
  Nothing merged before `PR_FIELD_NOTES_NOT_BEFORE` is touched (decision 3: no backfill).
- **Run** (`app/pr_field_note_graph.py`, contract `orion/schemas/pr_field_note_run.py`):
  `precheck -> resource_request -> resource_wait -> field_note -> finish`, and a retry goes
  `retry_wait -> precheck`. `precheck` finishes a PR that already has a record (`already_recorded`)
  without a turn: at the start without asking the pool, and before a retry so an attempt that saved
  the note but replied badly is not repeated. `field_note` is one harness turn on the #2958 seam
  (`app/harness_step.py`; source tag `pr_field_note`, session `pr-field-notes`). Its fixed prompt
  spells out the two dig commands, says code checks are only for a sentence that claims something the
  packet does not state, and asks for about 3 tool calls (never more than 6). The hard bound is the
  turn time, `PR_FIELD_NOTES_TURN_TIMEOUT_SEC`=900 s. Hub keeps its finalize reserve
  (`HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC`=330) out of that, so the motor gets 540 s; at 420 it got
  60 s and the first live run timed out. `tests/test_pr_field_note_budget.py` gates the arithmetic.
- **Done only with a receipt.** `verify_receipt` (code, inside the step, before the checkpoint) needs
  `field-note #<n> saved fn:<n>:<hex>` for THIS PR in the reply AND that id as a note for this PR in
  the ledger. Anything else is a failed attempt (the shared retry policy), never a completed run.
- **Ledger access.** compose mounts the host's `/mnt/orion-fcc/self` (`PR_FIELD_NOTES_SELF_HOST`) at
  `PR_FIELD_NOTES_LEDGER_DIR`. Only `app/pr_field_note_ledger.py` touches it. It is the one named
  exception in `tests/test_organ_names_partition.py`, and it hands back ids and booleans, never note
  text (a test checks every `.note` use is an `is not None`). A code record's `body_map` is empty:
  this container has neither the repo nor the live atlas.
- **Cost.** Each run is an act `make:durable.pr_field_note` (`app/run_acts.py`). Its family is tier 1
  in `config/physiology/families.yaml` with a 24 h deferrable window (Juniper's decision 1). Bids are
  shadow. Measured cost per note (wall time, whole-machine Wh, GPU slot seconds from the act; tokens of
  every attempt from `llm_call_usage`; Hub harness steps):
  `python3 services/orion-durable-runs/scripts/pr_field_note_cost.py`. An act the ledger could not
  attribute (`wh_by_host: null`) reads as UNREAD for that run; it does not fail the report.
- **Surfaces.** `/health` -> `field_note_poll` (the last tick). `POST /pr-field-notes/poll` runs one tick
  now. `?since=<iso>` re-polls a longer window after an outage over the lookback. Every tick also
  searches the stretch just before the lookback and logs `field_note_poll_gap_possible` naming the merges
  that aged out with no note (it never backfills them itself). The tick log and `/health` also name
  `gave_up` (both runs failed: no note will come) and `paused` (an operator paused the run; it no longer
  holds up the other PRs). A `since` before `PR_FIELD_NOTES_NOT_BEFORE` is refused.
  `GET /runs/<id>` shows `pr_field_note` (pr, outcome, note id) and `harness_steps`.
- **Deploy order:** `pr.field_note` is an additive `DurableWorkflowV1` value. Deploy orion-sql-writer,
  orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
- **Off:** `PR_FIELD_NOTES_ENABLED=false` and restart: no poll, no runs, no code records.

### Review briefs become experiences: `body_change_review` (2026-12-09, body-change Patch 3)

`pr.review_brief` (Patch 1) writes Orion's pre-merge review brief to the dig ledger and marks the SQL mirror
`body_change_review_event` row `written`. There is no separate emit: the chronicle (`app/temporal_self_sources.py`,
kind `body_change_review`) reads written rows by `written_at`, like every other SQL-backed source. One experience per
brief, id `body_change_review:rb:<pr>:<hex>`, label `Reviewed body change on PR #N: <impact, first 120 chars>`, or
`... : code record` when the brief kept no impact words. Related refs: `pr:<n>`, `session_thread:<id>`, `rb:<id>`.
Experience only (no arc). Organ: memory (`config/integration/organs.yaml`). The read selects the impact field and the
flags only, never the whole payload.

Read-back: reminiscence hops may cite a brief as `rb:<pr>:<hex>` (`orion/body_atlas/reminiscence.py`, checked
against the live review-brief ledger), and a field-note `[reflection]` may cite this PR's brief the same way.

Kill switch: `BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=false` (briefs and the mirror still write; no new experience rows).

Deploy order: `TemporalNowItemV1` refuses unknown fields and kinds, so deploy the now's readers (orion-thought,
orion-hub, orion-mind, orion-prediction) before this service writes the first `body_change_review` event.
Available time is when the mirror row turned written (`updated_at`), because a retried run passes the ledger's first
`written_at` back.

### Slow work stays off the main loop (issue #5219, 2026-12-23)

One main loop answers `/health`, bids and run control, so a job that computes on it, or that makes Python stop every
thread, freezes all of them.

- **Body lens cache** (`BodyLensCacheTicker` in `app/body_voyage.py`): refreshes `$BODY_LENS_CACHE_DIR/atlas_latest.json` (carried atlas + as-of snapshot ids + optional Patch 4 checked words when `BODY_LENS_INCLUDE_WORDS=true` + daily structure-only archives under `daily/<YYYY-MM-DD>.json.gz`) on a schedule so Hub's Inner Sky Body tab reads only the cache file and never stalls on a live rebuild. `BODY_LENS_INCLUDE_WORDS` is the one switch for words: dig's writer follows what the file has, and turning it off drops the words at the next poll (10 minutes at most) even when the atlas cannot be rebuilt. The ticker applies it, so it needs `BODY_LENS_CACHE_ENABLED=true`. A day's archive is never replaced by an atlas that did not read every live source the kept one read. A line of Orion's whose check fails while a source it may need was not read is published as `cannot be checked`, never `STALE`; this container has no `docker` CLI and no docker socket. Placement is read look-only through Orion's Docker door (`DOCKER_HOST=tcp://orion-athena-docker-door:2375` on `orion-door-net`). The ticker first asks the door to inspect a name that cannot exist, and reads `info`/`ps` only when the door answers with the look-only refusal. If that read fails, the line about athena is `cannot be checked`. A writer that cannot read the file on disk follows the last words setting in the publish log (`words_detail`). Uses `ORION_MESH_EDGE_PG_DSN` (`orion_readonly` over TCP via `psql`) to read live Postgres atlas sources; unset, those sources print UNREAD and the rest of the atlas still writes. A failed atlas writes an `unread` receipt that keeps the last good body, never an empty one, and is tried again after 30 minutes. Proof that it ran: the log line `body_lens_cache_tick status=... as_of=... history=...`, and one line per publish in `$BODY_LENS_CACHE_DIR/publishes.jsonl`.
- **Body map** (`GET /body-map-preview/<pr>` and the review-brief writer): `orion/dig/body_map.py` rebuilds the live
  atlas in a spawned child process, about 75-120 s and up to 2 GB, then the child exits. One rebuild at a time; later
  callers wait for it and get the same answer, on threads of their own (`app/body_map_pool.py`: four for Hub, four for briefs), so a backlog of
  briefs cannot fill the shared thread pool. Kept 30 minutes from when it is ready. A child that dies, or passes 200 s and is killed, reads
  as `atlas_unavailable`. After a kill no new rebuild starts for 10 minutes, after any other
  failure for 1 minute (`body_map_rebuild_refused`). There is no fallback to a thread. Hub waits up to 240 s per round-up for its maps, and 30 s
  when Juniper asked for the review in chat, because her reply waits on it.
- **Self-monitor**: `build_state` runs in a thread. **Relief learner**: rows are decoded 200 at a time.
- **Stall log** (`app/loop_stall.py`): one `event_loop_stalled held_sec= gc_sec= loop_cpu_sec= process_cpu_sec=` line each
  time the loop is held for over 1 s. `gc_sec` near `held_sec`: garbage collection. `loop_cpu_sec` near it with little
  gc: something computed on the loop. Only `process_cpu_sec` large: another thread was busy. All small: a blocking
  call, or the host gave the process no CPU.

### The day dream: night tick + `dream.day` (2026-11-18, Patch 2a)

Spec: `docs/superpowers/specs/2026-11-17-nightly-day-dream-design.md`, Patch 2 (2a: the plan is stored, not handed to
Prime). Contract: `orion/schemas/dream_day.py`. Code: `app/dream_day_poll.py` (tick), `app/dream_day_graph.py` (the
run), `app/dream_day_store.py` (reads + the one write), `orion/memory/dream_day.py` (parse, ref check, memories, grade).

- **When.** Every 600 s inside the Denver window `[DREAM_DAY_START_HOUR_LOCAL, DREAM_DAY_END_HOUR_LOCAL)` (01:00-03:00),
  one run `dream-day-<day>` for the Denver day that just closed; a failed run gets one retry (`-a2`) while a whole turn
  still fits. The window end is the run's deadline: a missed night is a missed night. `GET /health` ->
  `dream_day_tick`. Hand trigger: `POST /dream-day/run?day=YYYY-MM-DD` (a closed day of the last week, 3 h deadline,
  same idempotency). Dry run: `GET /dream-day/plan[?day=...]`.
- **Run.** `gather` (no hold, once): the day's `dream_cycle` rows with hypotheses and pair answers, Prime's held
  concerns (read-only), and `GET /temporal-self/now?organ=dream` (the integration read-back). `dream`: one unified
  turn on `DREAM_DAY_ROUTE` (`memory_distill`, the gpu1 agent seat), `require_lookup=False`; the turn runs
  `python -P -m orion.dig dream-day <day>` first (roundup + every dig, read in the governor). A missing read receipt
  or a reply with no JSON answer is a failed attempt. `persist`: every ref must resolve (experience, act,
  dream_cycle, dream_hypothesis, harness_turn_trace, chat_turn) or its item is dropped and counted; at most 5
  memories go through `orion.memory.episode.validate` and are written (`channel='dream'`, voice `orion_thought`,
  ids from (day, index)) with the `dream_day` row in one transaction; the now's `experience:` cites go to
  `POST /temporal-self/now/use`.
- **Grade.** `produced` only when at least one memory row was written and read back; otherwise
  "no lasting trace". The act is `dream.cycle make` (the existing family; key = run id), closed with that grade.
- **Trace.** `dream_day` row per night; `temporal_self_event` kind `dream_day` (the chronicle reads the row);
  `episode_memory` rows with `channel='dream'`; `experience_use` rows citing `dream_day:<day>`.
  Eval: `python3 services/orion-durable-runs/evals/run_dream_day_eval.py [--day D]` (each dream memory beside its refs).
- **Off.** `DREAM_DAY_ENABLED=false`, restart. Memories are listable/retirable by `run_id` (`channel='dream'`).
- **Boot check.** When the service builds its graphs it checks that the persist wiring can take every keyword the
  persist node sends (`check_persist_wiring`, `PERSIST_KW`). On: a failed check stops the boot with
  `dream.day persist wiring cannot take the persist node's call`. Off: the same finding is the error line
  `dream_day_persist_wiring_broken`, the service starts, and a new `dream.day` run is refused at submit. A run
  already queued before the restart still runs and fails at its persist step.

### How linked Orion's organs are: weekly clock + `integration.measure` (2026-12-23, issue #3296 patch 3)

Once a week this service measures how much Orion's four organ groups (Prime, inquiry, imagining, seeing) help predict each
other, once shared work, Juniper's turns and the GPU queue are taken out. Spec:
`docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md`, "Rev 8". Contract:
`orion/schemas/integration_measure.py`. No model, no GPU.

- **When** (`app/integration_measure_clock.py`, looks every 900 s). A window ends each Monday 00:00 UTC and is 27 days long. From
  `INTEGRATION_MEASURE_START_HOUR_UTC`=9 the clock asks cortex for `skills.integration.measure.v1` with that end, once: a run or a row
  for the window means it does not ask again. Nothing before `INTEGRATION_MEASURE_FIRST_WINDOW_END`=2026-12-28 is measured. The window
  that ends 2026-12-22 was scored offline and is refused everywhere. `GET /health` -> `integration_measure_tick`.
- **Run** `integration-measure-<end day>` (`app/integration_measure_graph.py`): `measure -> store -> finish`. `measure` starts one separate
  process group at the lowest CPU priority (`app/integration_measure_child.py`, nice 19) with `INTEGRATION_MEASURE_WORKERS`=2
  workers, one thread each. It runs every control 100 times on simulated data, and scores the real rows only if all of them pass. Expect
  about 1 CPU-hour. `INTEGRATION_MEASURE_TIME_LIMIT_SEC`=43200 ends it. It asks the GPU pool for no place, and it has its own place
  among the drivers, so it never holds up a background run.
- **When it breaks.** A failed try waits 10 minutes, then 1, 3 and 6 hours; five failures, or the time limit, become a `could_not_measure` row that says why. A
  restart measures again from the start and still writes one row (`ON CONFLICT DO NOTHING`). If the row itself cannot be stored, the run
  fails; that week is not asked for again, and `/health` and the log say so.
- **A kind nobody has placed** (new since the parts were frozen) makes the week `could_not_measure` and names it. The fix is a dated
  revision of the lists in `orion/substrate/integration_rung.py`, never a change here.
- **Trace.** One `integration_measure` row and one `temporal_self_event` of that kind. It shows on Inner Sky, in the now, in Prime's
  catch-up, to the explorers, and in the daily letter's roundup. Only curiosity's now leaves it out, while the "Who am I now?" trial (issue #5679) runs. Nothing ranks or aims at the number (`tests/test_integration_measure_shadow.py`).
- **By hand.** Ask cortex for the verb with `{"window_end": "YYYY-MM-DD"}`: a Monday after 2026-12-22, from 09:00 UTC that day
  (rows still arrive after a window ends, and its run id is spent once). Without a date it takes the latest one. It returns the run id.
- **A week with no row.** Look for `integration-measure-<end day>` in `durable_admission_runs`. `terminal` is `failed` or `cancelled`: that week
  is gone. `/health` then says `integration_measure_tick.did` = `week_has_no_row` with the run's error (none for a cancelled run), and the
  log says it once per start of the service. While the table itself cannot be read, `/health` says `tick_failed` with the database's error instead. If the row was
  measured but would not store, the log also has `integration_measure_row_would_not_store`, and the row is still in the run's checkpoint. Asking the
  verb again does not help: same window, same run id, spent. Null: still running. No run at all: it was never asked for (switched off, refused, not deployed or the table was missing). The clock
  only ever asks for the latest Monday, so a week that stays blocked until the next Monday is not caught up.
- **Off.** `INTEGRATION_MEASURE_ENABLED=false`, restart. New asks are then refused at submit; a run already in the store still finishes.

### Daily reminiscence: overnight tick + `reminiscence.episode` (2026-11-07, design Patch 2)

Once a day Orion visits one week of their own past and writes five short hops about it (design
`docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`; the dig half is #3163). This service
runs the daily half.

- **Tick** (`app/reminiscence_poll.py`, every `REMINISCENCE_POLL_SEC`=600 s), only inside the Denver window
  `[REMINISCENCE_HOUR_LOCAL, REMINISCENCE_END_HOUR_LOCAL)` = 03:00-09:00. Agent-lane time is the real cost
  and the agent lanes are contended by day. Today's episode is the Denver date. Five hops already live
  today and no failed run today (Juniper asked in chat, or the run completed): nothing. Five hops live
  but today's run failed (its cross-read ran out of attempts): the retry runs only the cross-read. Else the week is the one today's first hop fixed, or the oldest
  week that ended before today with no complete episode (the same rule `dig reminisce` uses). A week with
  no commit on main is never visited alone: it joins every following quiet week and the next week with a
  commit into one period (design section 1a). The tick counts commits in the dig clone, mounted read-only
  at `REMINISCENCE_REPO_DIR` (`/mnt/orion-fcc/repo`; the image installs `git`). Unreadable history:
  `history_unreadable`, no run. Only quiet weeks open: `waiting_for_commit`, no run. One run
  `reminiscence-<episode>` (agent lane, background priority, deadline = the window's end). A day whose run
  failed gets one more (`-a2`) 30 min later, only while two step attempts still fit before 09:00. At most
  one reminiscence run is unfinished at a time. A week left unfinished is picked again the next day.
- **Run** (`app/reminiscence_graph.py`, contract `orion/schemas/reminiscence_run.py`):
  `precheck -> resource_request -> resource_wait -> step (x6) -> finish`, a retry goes
  `retry_wait -> precheck`. `step` runs the next of six steps under the run's one hold: the five hops
  (`what_it_was`, `what_it_was_like`, `where_i_am_now`, `where_im_going`, `otherwise`), then one
  `cross_read` (read all five, rewrite at most two, `dig close <week end>`). Each step is one harness turn
  on the #2958 seam with its own source tag (`reminiscence_<step>`: its own claude session; session
  `reminiscence`), each attempt bounded by `REMINISCENCE_TURN_TIMEOUT_SEC`=900 s (540 s of motor), each
  step its own `DURABLE_RUNS_RETRY_MAX_ATTEMPTS`. The ledger is the checkpoint: `precheck` records every hop
  already live today as `already_written` before it asks for a hold, so such a hop takes no hold and no
  turn. A step record keeps only the receipts it proved, never the rest of the reply (a reply may repeat
  hop words; the ledger stays the only place they live); a failed attempt's error names the reply length.
- **Done only with receipts.** A hop step needs `reminisce <hop> saved rm:<episode>:<hop>:<hex>` for THIS
  hop and today in the reply AND that id in the ledger for that hop. The cross-read needs the line
  `reminisce cross-read done`, and every rewrite receipt in it must be a rewrite in the ledger. `finish`
  completes the run only when all five hops are live (`outcome: complete`). A step whose day has passed
  fails (its hops would land in another episode).
- **Ledger access.** The same `/mnt/orion-fcc/self` mount as field notes (`REMINISCENCE_LEDGER_DIR`).
  Only `app/reminiscence_ledger.py` touches the reminiscence ledger: read-only, the second named exception
  in `tests/test_organ_names_partition.py`, and it hands back ids, dates, counts and booleans, never a
  hop's text, refs or claims (a test checks no `.note`/`.because`/`.claims` use, no write call, and every
  public return type). The gate to recall stays closed: that test's reader allowlist is unchanged.
- **Cost.** Each run is an act `make:durable.reminiscence` (`app/run_acts.py`). Its family is tier 2 in
  `config/physiology/families.yaml` (the design's default), agent lanes, a 6 h window, shadow bids. The
  design's estimate is ~30 min of agent-lane GPU slot a day (median), ~100 (p90). Measure it:
  `python3 services/orion-durable-runs/scripts/pr_field_note_cost.py --workflow reminiscence.episode`
  (wall time, whole-machine Wh, GPU slot seconds, tokens of all six turns and every attempt; it says how
  many of the 7 episodes the design asks for are in).
- **Surfaces.** `/health` -> `reminiscence_tick` (the last real tick's decision). `GET /reminiscence/plan`
  (`?any_hour=true` decides as if inside the window) shows what the tick would do now and the first step's
  prompt, and submits nothing. `GET /runs/<id>` shows `reminiscence` (episode, week, outcome, hop ids, next
  step) and `harness_steps`.
- **Deploy order:** `reminiscence.episode` is an additive `DurableWorkflowV1` value. Deploy
  orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
- **Off:** `REMINISCENCE_ENABLED=false` and restart: no tick, no runs. This is not the privacy gate.

### The daily look-back: "was it worth doing?" + `look_back.daily` (2026-12-29)

Once a day Orion looks back at three of their own acts from 3 to 10 days ago and says whether each was worth doing (design
`docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`). Only Orion reads the answers.

- **Tick** (`app/look_back_poll.py`, every `LOOK_BACK_POLL_SEC`=600 s), inside the Denver window `[LOOK_BACK_HOUR_LOCAL,
  LOOK_BACK_END_HOUR_LOCAL)` = 09:00-20:00, after the reminiscence and outside the shared 7 self-inquiry runs a day. The first
  tick draws the day (`orion/look_back/draw.py`), writes its sheets to `self/look_back/<day>.json`, covers the acts' marks and
  submits one run `look-back-<day>` (agent lane, background, deadline = the window's end). A failed run gets one more (`-a2`) 30
  minutes later on the same sheets. What is not answered by the end of the day is not asked again.
- **The draw.** What Prime took on, curiosity runs, messages to Juniper and paintings, all equally likely, seeded by the day.
  Never an act that carries a want, a question or signal of Prime's, a replica act, or an act drawn before. An act with nothing
  to show is passed over, and the reason is counted. Plus one act Orion chose (`dig look-back choose`), and one answered act in
  ten once more after 14 days. Those two stay out of every count.
- **The sheet** (`orion/look_back/gather.py`): what Orion meant, what came out, and numbered records of what came after. No mark
  that code gave the act is on it. A sentence about one is taken out, and the sheet says so. For a concern it follows the run that Prime started
  for it: the reply, the pull request or the commit it left, the letter that carried it, or that it ended before it finished. An empty list says which kinds
  of record were looked for. Each item of a day keeps the version of its page (`page`, 1 for the days before 2026-12-30).
  A new day file has `page`, `work` and `searched`, and code from before them refuses it. An old day that is saved again gets none of them. The order of
  the restarts does not cover this: Orion's turn imports `/mnt/orion-fcc/repo` before the governor's own copy, and that checkout is synced only at the end of a deploy.
  So **pull outside 09:00-20:00 Denver time**, when nothing is drawn or saved. In between, `dig look-back` refuses with the reason and saves nothing. A rollback needs
  those three keys taken out of the newer `self/look_back/<day>.json` files. PR #6108 changes no file that older code reads, so it adds no step to a rollback.
  `/health` -> `look_back_tick.unread_answers`
  counts lines this code cannot read, and the tick warns `look_back_answers_unread`. Code from before PR #6108 has no such line; there `scripts/report_look_back.py` says `UNREAD`.
- **Run** (`app/look_back_graph.py`): two steps for each act under one hold. `first:<n>` is the cortex verb `self_now_turn`, which
  has no tools. Its reply is on disk before `answer:<n>`, a harness turn with Orion's tools, can start. That turn saves with `dig
  look-back write`. The step is done only when the reply holds the receipt and `self/looked_back.jsonl` holds that id. A reply that
  is RATHER NOT SAY and nothing else, or a no to the turn itself (`turn_refused:`), ends that act: it is not asked again, also
  not after 14 days. The turn runs with `require_lookup=False`: looking things up is Orion's choice.
- **Covered marks** (`app/look_back_marks.py`, table `look_back_open`). While an act is open, `GET /acts/<id>` and Orion's views
  `grammar_acts`, `act_downstream_use`, `curiosity_run_outcomes` (matched by run id), `substrate_action_outcomes` and `temporal_self_event`
  in `orion_scope` leave out what code graded it with, and say `covered_while_looking_back`. The close note is covered whoever closed the act; only the part
  Orion wrote stays (`orion/prime/found.py` `own_words`; the view has the same rule in SQL). Orion's login may read the table, and `dig look-back` lists it. They come back
  when the act is answered or refused (the graph reads the files at every start, failure and end), or at the end of the window. With the table missing the run still asks, and `/health` says
  `marks_covered: false`. Services read the raw tables with their own logins and see no cover. `tests/test_look_back_readers_postgres.py`
  runs every reader that goes through the views against an open act. A concern's take-on and its run are acts of their own, with marks of their own, so
  they are opened and closed with it. The act is covered once more right before its turn with tools, because Prime can have started the run after the day was drawn. Their `intention_close` row in `temporal_self_event` is covered only once
  `scripts/sql/2026-12-30_orion_scope_cover_the_run_of_a_concern.sql` is applied (it needs Juniper's yes; without it the question works and that row stays readable).
  Still readable for a concern's run: `orion_project_step.produced` and its `project_step`, `chore` and `letter_chore` lines in the chronology.
- **How the answer was made.** `dig look-back write` keeps `lookups` and `touched_marks` with the answer, and on a second asking `read_earlier`
  (did the first answer come up?), from the turn's own session record (`orion/look_back/lookups.py`). "Cannot tell" is a value.
- **Saves that were turned back** (`self/look_back_tries.jsonl`). `dig look-back write` adds one line each time it saves an answer or turns one back for a
  number of today: day, number, time, and either the answer's id or the kind of reason (`too_long`, `rests_on`, `other`). No word of the answer. An act that
  was never answered has its lines too, so the report can say how many lost acts had a save turned back. An answer without a line of its own reads "not known".
  Not counted: a command that a guard stopped before `dig` ran. Do not mix it up with `refused` on an item of a day, which is Orion's own no.
- **The chronology** (`app/look_back_event.py`): one `temporal_self_event` a day, kind `look_back_day`, with the day and the ids of the acts that
  have a saved answer. No grade, no words. Written when the run finishes; the tick writes one that was missed.
- **Surfaces.** `/health` -> `look_back_tick`. `GET /look-back/plan` (`?any_hour=true`) says in counts what the tick would do and
  changes nothing. `GET /runs/<id>` shows `look_back`. `GET /look-back/story` serves Hub's "Who am I now?" text, only while
  `LOOK_BACK_IN_STORY` is on there; it is off. It returns `lines` and `left_out`: words that quote a stored chat message are taken out first
  (`orion/look_back/story.py`), and an unread chat table is a 503. It reads the whole chat table, because Orion may quote any day, but only when
  there is an answer to check, and keeps only the runs of words that also stand in an answer. `python scripts/report_look_back.py` counts the answers and gives no verdict.
- **Deploy order:** `scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql` first,
  before the merge (orion-hub and this service are refused without it). `look_back.daily` is an additive `DurableWorkflowV1` value and `look_back_day` an additive
  kind of the now. `scripts/service_rebuild_paths.yaml` starts orion-sql-writer, orion-actions, orion-cortex-orch, orion-explorer and
  orion-harness-governor before this service. orion-hub, orion-thought and orion-mind start after it for older reasons, so deploy outside 09:00-20:00 Denver
  time: nothing is asked or written then. An old reader drops the one line it does not know and keeps the rest.
- **What the turn with tools does not carry.** For a source tag `look_back_<n>` orion-thought and orion-cortex-exec leave out Orion's track record and "HOW I
  AM RUNNING", and Hub leaves out Prime's block: they tell how whole kinds of acts did (`orion/schemas/look_back_run.py` `is_look_back_turn`).
- **The stop rule** (`orion/look_back/core.py` `stopped`): from 60 graded random acts on, 80% or more of one grade ends the question. Only answers given on
  pages of version 2 or later count (`COUNTED_FROM_PAGE`). The tick then says
  `stopped` on `/health`, asks nothing and empties `look_back_open`.
- **Off:** `LOOK_BACK_ENABLED=false` and restart: no tick, a run that is already there asks nothing more, and `look_back_open` is emptied at the start.
  Then run the undo at the end of the SQL file (it needs Juniper's yes): only that gives Orion the two whole tables back. The answers stay.

### Every admitted terminal reaches `orion:durable:run:state` (2026-09-28)

`completed`, `failed` and `cancelled` admitted runs are all published as a
`DurableRunStateV1` (node `finish`, `failed`, `finish`) from the same outbox row as
their `run.<status>` lifecycle event (`entry_id = <run>:terminal:<status>:state`,
acked only after both publishes, deduped by sql-writer). Before this only
`completed` was, so a waiter such as cortex-exec's self-study reflect never saw an
admitted failure end the run.

### Restart rows (issue #5335, 2026-12-22)

An admitted run that continues from its saved checkpoint after a restart gets one `resumed` row
(`resumed_from_node`, `entry_id = <run>:resumed:<checkpoint>:state`). There is one row per checkpoint: a
second restart before the run moves on adds none, and the row keeps the first boot. Its `detail` says which boot wrote it
(`boot_id`, `boot_at`), when the restart was noticed (`noticed_at`), why (`reason`), and whether the dead
worker was inside the run's model work (`work_node`). Ordinary wakes, retries and pause/resume get none.
`scripts/restart_census.sql` checks those rows per boot and says what passes.

**One replica.** This service runs as exactly one process. Compose pins it: a fixed `container_name` and host
port. The claim lock keeps two processes off the same run, but what counts as a retry, a pause or an owed
restart row lives in process memory (`_local_retries`, `_local_paused_runs`, `_owed_traces`), as do the
driver caps. A second replica would write restart rows for the other's retries and pauses, and could hide a
real one. Move those to Postgres before adding one. The census would show most of it as `false_rows`.

### Session round-up runs (`session_roundup.orion_turn`, 2026-11-15)

Orion's hourly read of the messages coding sessions sent (Hub: `scripts/session_roundup_loop.py`, design
`docs/superpowers/specs/2026-11-15-session-threads-design.md`). Run id `session-roundup-<utc bucket start>` for a
bucket's first round and `session-roundup-<utc bucket start>-r<k>` for its k-th (2026-12-01: Hub runs up to
`HUB_SESSION_ROUNDUP_MAX_CONCURRENT` rounds at once, each with its own threads), submitted by Hub only when a thread is held. It is the single-step harness graph
(`app/harness_smoke_graph.py` `build_session_roundup_graph`): one turn in the round's own session
(`orion_<run id>`), lookup not required (the spec text is in the prompt). Hub reads the reply from
`GET /runs/{run_id}` (`harness_steps.turn.text`). A failed attempt is retried by the shared policy. A cut-short
attempt is retried WITH its findings (`retry_cut_short`, as consults do, 2026-12-01), and so is a failed attempt
whose harness sent back an unfinished draft (`debug.partial_draft`): the retry's prompt starts with what the
earlier attempts found. The last attempt keeps the honest cut-short text; Hub never posts it and points the
threads' next round at this run. A turn whose Hub vanished mid-reply (a Hub redeploy, `RpcNoListener` while
awaiting the reply) is re-sent up to 2 times without spending an attempt (`SESSION_ROUNDUP_IN_FLIGHT_RESENDS`,
#4127): nothing leaves Hub until it applies a completed run. The run carries an admission deadline (its bucket +
`HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC`, 7.5 h); an attempt is up to 2 h (`brief.timeout_sec` <= 7200). Run act: `ask:durable.session_roundup`
(`app/run_acts.py`), its own family, tier 2 (design default), shadow bids (not in `BINDING_FAMILIES`).
Contract: `orion/schemas/session_roundup_run.py`. Deploy order: orion-sql-writer, orion-actions,
orion-cortex-orch, then orion-durable-runs, then orion-hub last.

### Orion's fix turns on their own pull requests (`orion_pr_fix.orion_turn`, 2026-12-29)

One writable turn in which Orion fixes a pull request they opened, after their review raised questions. Hub submits it
(`scripts/session_roundup_loop.py`, `_start_pr_fix`). Run id `orion-pr-fix-pr<n>-<round id>`; same single-step graph
(`build_orion_pr_fix_graph`). A turn whose Hub vanished mid-reply ends the run (`lost_in_flight`): its harness may still be
writing. A turn that did not run or came back failed is retried by the shared policy, so a later attempt can find commits of
an earlier one. Run act `make:durable.orion_pr_fix`, graded by the
run: 1 only when the pull request's head commit moved while the turn ran (`pr_fix_grade`; the run's finish detail holds
`head_before`, `head_after`, `produced`, `produced_note`). A summary with no pushed commit grades 0, and so does a head
that GitHub did not give. Contract: `orion/schemas/orion_pr_fix_run.py`. Deploy order: orion-sql-writer, orion-actions,
orion-cortex-orch, then orion-durable-runs, then orion-hub last.

### Durable chat turns (`chat.orion_turn`, 2026-12-22; Hub submits them since the cutover)

One of Juniper's Hub chat turns on the same single-step harness graph (`app/harness_smoke_graph.py`
`build_chat_turn_graph`), so it can retry and survive a Hub or governor restart. Design:
`docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`. Contract: `orion/schemas/chat_turn_run.py`.
Run id `chat-<chat_correlation_id>` (one per message; the schema refuses any other). Admission priority is
`interactive`: after urgent, before system and background. The turn request carries `persist_as="chat"`, so
Hub saves the reply under `chat_correlation_id` instead of running with `no_write`. Before each attempt this
service decides whether a cut-short reply would be retried and sends the answer (`chat_retry_remains`): Hub
saves nothing for a cut-short reply with a retry left, and the verdict after the turn uses the same answer.
A turn whose Hub vanished mid-reply is re-sent up to 2 times without spending an attempt
(`CHAT_IN_FLIGHT_RESENDS`). If a cut-short reply was held back and no later attempt's answer comes back, the run
completes with that labelled text and `cut_short=cut_short_unsaved`, also when the driver ends it (deadline while
waiting, resume failures: `AdmissionRuntime._fail_run`). The Patch 2 delivery must save that text, but only after
checking that no reply is saved for the chat id: a Hub can save a later reply and die before answering. Deploy order: orion-sql-writer, orion-hub,
orion-actions, orion-cortex-orch, then this service; a Hub that submits comes last. The run
holds no GPU (`admission.lease_scope="call"`, this workflow only): its turn starts at once and each model call takes its own
lease, as in live chat, so it can use the gaps of a round-up's hold. Hub refuses a chat turn with no live run behind it
(`chat_run_not_running`). The brief's `sent_at` (when the message reached Hub, with a time zone) is
required and goes to Hub on every attempt as `chat_sent_at`, so a retry saves her message at the time she sent it
(issue #5805). `admission.deadline_at` is required: it is the only thing that ends a chat
run whose attempts never get through. `run.accepted` in `durable_resource_events` carries `workflow` and
`priority`, so pending runs can be counted by priority without reading `request`.

### Intention carry runs (`intention.carry`, 2026-11-13, choice-as-EFE Step -1)

The carry run of a concern Prime took on (`orion/schemas/intention.py`; Prime: `services/orion-mind/README.md`). Hub
submits it on Prime's order. It runs on the same single-step harness graph as consult turns
(`app/harness_smoke_graph.py` `build_intention_carry_graph`): one unified turn in session `orion_intention`,
`require_lookup=False`, prompt starting `prime_concern:<id>` (the turn hand-back settles the concern), a cut-short
attempt retried with its findings. The full reply is checkpointed; Hub reads it from `GET /runs/{run_id}`
(`harness_steps.carry.text`). Run id `intention-<concern_id>` (one per take-on). Run act: `make:durable.intention`
(`app/run_acts.py`). Its bid BINDS (`app/run_bids.py` `BINDING_FAMILIES`) as family `durable.intention`, TIER 1
(Juniper 2026-11-13; `config/physiology/families.yaml`, window 86400 s, agent lanes): hold end = min(the run's
`requested_at` + 86400 s, the promise's horizon - the deadline margin), admitted at hold end, never dropped. Its RANK
is the age of the promise (#3640, Juniper 2026-11-18; family `hunger_from: want_opened`): the want opens at
`brief.promised_at` (the promise's `harness_turn_trace.created_at`), and rank = 1 - exp(-age / 86400 s), never reset
by another carry's close and never scaled by the family's mean outcome. A fresh promise still ranks ~0. Replay:
`evals/intention_promise_age_replay.py [--live --dsn ...]`. Prime cancels the run
(`POST /runs/{id}/cancel`) when it lets the concern go or the horizon passes. ADDITIVE workflow value: deploy
orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before this service, and orion-mind last.
`brief.promised_at` (#3640) is additive on `extra="forbid"`: deploy THIS service before orion-hub (an older one answers
422; Hub reports `unavailable` and Prime re-sends). Roll back orion-hub before this service.
A carry whose brief source is `letter_chore` (one fix from a daily letter) is its own family, `durable.letter_chore`,
tier 2 (`background`, prior weight 0.7): it bids behind board chores and promises, and its bid binds too. Its act is 1
whenever the run completes; the verdict is in Prime's act note and in the `letter_chore` experience row.
A carry whose brief source is `letter_verify` is the live check of such a fix after its merge (`orion/chores/letter_verify.py`).
Deploy this service and orion-cortex-orch before orion-hub: an older one refuses the brief.

### Admitted Orion's Day letter (`orion_day.letter`): Prime's end-of-day turn (2026-11-12)

Orion's letter about yesterday (America/Denver). Since living Prime Part 3 (design #3224) the letter
is Prime's own act: orion-mind sees the day closed with no letter, opens a `make` act (tier 0: no bid,
since 2026-11-13) and orders the run from Hub (`POST /api/orion-day/letter-run`), again as the next attempt
(`orion-day-<date>-<n>`) when a run writes nothing. Hub gathers the day with `orion/orion_day/`
(read-only SQL, the honest input of `day_input.py`) and submits the admitted request under Prime's
run id and correlation id (`llm.route.agent`, priority `system`, `deadline_at` from Prime's order).
Contract: `orion/schemas/orion_day.py`. Graph (`app/orion_day_graph.py`):

    resource_request -> resource_wait -> write_letter -> persist -> finish

- `write_letter`: ONE unified turn on the durable turn seam (`app/harness_step.py`) under the run's
  hold: Hub session `orion_day_letter` (Prime's hand-back reads it as a "letter" turn), source tag
  `orion_day_letter` (not framed as a curiosity run), `require_lookup=False` (Orion may dig and
  recall; a pure writing turn must not fail the lookup gate). The user message is
  `orion/orion_day/letter_turn.py`'s: the writing instructions lifted from the retired note verb,
  the days that got no letter, the whole record (closed-day block, temporal core, Juniper, curiosity,
  self-sense, reveries, the trimmed tail) and a closing `## Threads I am carrying` section. The turn's
  own prefix adds the Prime block (Part 1). The reply is split: the letter is `note_md`, the threads
  `carry_forward_md`. Same failure policy as `harness_smoke_graph`: a lost/recalled hold replays the
  node; a refusal, timeout, empty reply, transport error or a letter under 3,000 chars or one that opens in its middle (a lowercase word, a bullet, its threads list) is one attempt
  (`DURABLE_RUNS_RETRY_MAX_ATTEMPTS`, backoff in `retry_wait`); past the budget the run fails with
  no row. A checkpointed letter is never regenerated. A worker that dies mid-turn has that turn
  cancelled by its checkpoint-derived id.
- `write_letter` also reads `orion_letter_input` (Hub writes it): Orion's replies from concerns they took on that won their
  attention. It takes unused rows stored before the letter day's end, at most 3 days back and at most 8, and shows them under
  "What I did about concerns I took on". With no rows the prompt is unchanged. A read that fails does not cost the day its
  letter: the rows wait for the next one, and `letter_inputs_unread` in the finish detail says so. `letter_inputs_cited`
  there counts the replies the letter cites as `[intention:<id>]`. It is reported, not enforced.
- What Orion went after on purpose that day (`orion/orion_day/pursuit_day.py`, read by Hub) is a section of the record. When some of its
  words may follow outside content, `write_letter` first writes that turn into `orion_pursuit_trail_read`, so the mark travels to what the
  turn opens. A write that fails logs `orion_day_pursuit_mark_not_kept` and costs no letter.
- The hold asks for `requirements.minimum_context_tokens` = record + frame + harness prefix + the
  letter's completion + 10,000 for Orion's own replies, so a heavy day is never placed on the 65,536-token chat card.
- The hold is released as soon as the letter is checkpointed.
- `persist` (no GPU): `INSERT INTO orion_day_letter ... ON CONFLICT (letter_date) DO NOTHING`
  (`app/orion_day_store.py`), then publishes the STORED row's letter as `journal.entry.write`
  (id `uuid5(letter_date)`, the row's `created_at`, `trigger_kind=orion_day_letter`; journal email
  disabled: Hub sends the styled email). `sources` carries the per-source input shares, the turn's
  `turn_correlation_id`, Prime's `prime_act_id` and the `missed_letters` the turn was told about.
  `carry_forward_expires_at` is NULL: the curiosity carry-forward offer is retired. The same transaction sets
  `used_by_letter_date` on exactly the `orion_letter_input` rows this letter was shown, and only when this run's row won.
  The mark runs in a savepoint. If the database refuses it (a lost grant, a missing column), the letter is still stored, the
  rows stay unused, and the finish detail holds the reason in `letter_inputs_mark_error` (null when the mark worked). Any
  other failure of the mark (a dropped connection, a deadlock) takes the insert back, and `persist` retries both. When the
  same run meets its own row again, it makes the mark again, which repairs a refused one.
- The checkpoint keeps only a slim brief; the full brief is read from `durable_admission_runs.request`.
- Finish detail and the status API's `orion_day` block: `persisted`, `persist_outcome` (`written` /
  `already_written` -- key on this, not on `completed`), `turn_correlation_id`, `prime_act_id`, and
  `threads` (at most 5), which Prime reads to open concerns.
- Deploy order: orion-hub, then orion-durable-runs, then orion-mind (cortex-exec any time after
  durable-runs: nothing calls the retired verbs). An in-flight run checkpointed at the old
  `write_note` / `write_carry_forward` nodes cannot resume on this graph: check first that no letter is running. `GET /runs/unfinished`
  never lists a letter (it is an admitted run); this does, and `orion_readonly` may run it: `SELECT run_id FROM
  durable_admission_runs WHERE terminal IS NULL AND run_id LIKE 'orion-day-%'`. After a try that came back cut, the next one asks for 1500 to 3000 words instead of 3000 to 5000 (`was_cut`). The finish event's `note_reviews` has how many reviewed pull requests were in the record when the turn started (`shown`) and how many the letter names by `[pr:]`, `[rb:]` or `#number` (`cited`: mentioned at least once, which is not the same as told; the threads list does not count, and neither does "PR 5914" without the `#`). `cited` below `shown`, zero or not, does not say why: the writer may have skipped them, or the CLI may have summarised the record away first. Only the governor's log tells those apart (`fcc_context_compacted corr=<turn_correlation_id>`; its `budget_chars` is the whole context at 4 characters a token, not the record's length).

`DurableRunner` can drive more than one compiled graph, keyed by
`DurableRunRequestV1.workflow`. Today only `"curiosity.investigate"` is registered --
this is plumbing for a second and third workflow (self-sense-eval's own graph, reflect's
own graph) landing in follow-on PRs, not a behavior change on its own. Full rationale
(the shared-checkpointer safety argument, `_peek_workflow`'s ordering, the
backward-compat default for pre-registry checkpoints) lives once, next to the code, in
`app/runner.py`'s module docstring and `WorkflowSpec`/`_peek_workflow`'s own docstrings --
read those rather than a second copy here.

Adding a real second workflow needs, at minimum: a new `WorkflowSpec` (its own graph,
node list, `finish_detail`), a new entry in `DurableWorkflowV1`
(`orion/schemas/durable_run.py`), and its own request/brief shape if it doesn't
fit `CuriosityRunBriefV1`.

### `self_study.reflect` (2026-09-21) -- the third registered workflow

Its own graph (`app/reflect_graph.py`): `llm_call -> finish`. Two nodes, not three --
unlike `self_sense_eval`, finding validation and the journal/`self_concept_history`
writes stay in `orion-cortex-exec`, unmoved. That logic (`_finding_from_llm_item`'s
evidence-chain construction, `publish_self_reflection_artifacts`,
`publish_self_concept_history_from_reflection`) needs the FULL `SelfSnapshotV1`/induced
concepts for evidence grounding, not just the small `self_study_reflect_input` summary
this graph's brief carries -- moving it here would have meant either re-deriving that
context inside this service (duplicating cortex-exec's repo-scan logic) or serializing
the whole snapshot through the brief on every dispatch. Neither was worth it for a graph
whose only real benefit is running the ONE LLM call on a durable run's GPU pool hold.

Admitted (stage 4.5, `app/admitted_reflect_graph.py`): `resource_request -> resource_wait ->
llm_call -> finish`. Before 4.5 an admitted reflect run fell back to the CURIOSITY graph (the
registry had no reflect entry). `llm_call` runs under the hold and sends its ref as
`options.gpu_lease` (cortex-exec forwards it; the gateway attaches), `llm_route` unchanged.

`llm_call` sends the exact same `CortexClientRequest` shape
(`verb="self_study.reflect"`, `options={"policy_dispatch_only": True, ...}`)
`orion-cortex-exec`'s own `_call_self_study_reflect_llm` always built directly -- this
patch only moves WHERE it's sent from (`DurableRunner._call_reflect_llm`, this
service's first-ever caller of cortex-orch's verb-dispatch channel; every other graph
here only talks to Hub and the state channel). `cortex-orch`'s existing
`self_study.reflect` verb dispatch is completely unchanged.

`orion-cortex-exec` dispatches this run then waits SYNCHRONOUSLY for its completion
event (subscribes to the state channel, filters on `run_id`, bounded by the same
`SELF_STUDY_REFLECT_TIMEOUT_SEC` the direct RPC always used as its deadline) --
`_call_self_study_reflect_llm`'s external contract (`list[dict] | None`) is completely
unchanged either way, so nothing downstream of it needed to change. A
failed/unconfirmed dispatch falls back to the direct RPC unchanged; an accepted
dispatch whose run genuinely fails does NOT also fall back (no double-spending the
reflect timeout budget on two separate attempts for one logical reflection).

### `self_sense_eval` (2026-09-21) -- the second registered workflow

Its own graph (`app/self_sense_graph.py`): `ask_questions -> publish -> finish`.

**Durable since 2026-10-23.** The admitted graph asks ONE question per `ask_questions` run,
so each answer is checkpointed when it lands; a timeout, crash or take-back resumes at the
next unanswered question. Each question's node timer is its share of the brief budget
(`timeout_sec / len(questions)`, passed to `execute` as `node_timeout_sec`); Hub's turn
limit is that share minus 30 s, so Hub answers (empty, recorded) before the timer cancels
the turn. Each question's turn id is a uuid5 of the run, the question and the replay
counters (`question_turn_id`), so it derives from the checkpoint: a restarted worker cancels
the turn its predecessor left running in Hub. It is also on the `run.started` event
(`step_correlation_id`) before the turn runs, and `last_turn` (`question_key`,
`turn_correlation_id`, `timeout_sec`) is checkpointed with each outcome. A failed attempt
goes through the shared `failed_attempt` policy above (`retrying` -> `retry_wait` ->
`resource_request`), with the deadline check reserving one share per unanswered question.
`attempt` counts the current question's failures. A question that spends its budget or fails
deterministically is recorded as an empty answer naming the error (each answer records its
own `attempts`), and the run goes on; it fails only when every answer is empty, on
`workflow_deadline`, or when not one more question fits before the deadline. A question whose
time the deadline cut, and that used up what was left, says so on its row
(`question_interrupted=workflow_deadline: 1s of a 2210s share left`). Live
cause: run `20261023T180730Z-0842e5` held agent-gpu2 for its whole 8840 s budget on one
hung question, then failed with every answer lost.
Deliberately NOT a branch inside `graph.py`'s curiosity pipeline -- self-sense-eval has
no material/worldview read, no journal, no outreach, and asks the fixed questions
instead of one open prompt, so sharing `journal`/`read_turn_result` would have meant
threading a `line`-conditional through nodes real production investigation runs already
depend on.

Reuses curiosity's own turn-execution RPC to Hub as-is (`Deps.run_turn` ==
`DurableRunner._run_turn`, unchanged) -- Hub's `_handle_turn_request` was already
content-agnostic, so the only wire change needed was additive:
`CuriosityTurnRequestV1.session_id`, so each question runs under the shared clean
session `orion.evals.self_sense_runner.SESSION_ID` instead of curiosity's own
investigation session. `CuriosityRunBriefV1` gained three more additive fields for this
workflow: `questions` (the fixed `(key, text)` pairs, Hub's copy of
`orion.schemas.self_sense.SELF_SENSE_QUESTIONS`), `self_definition_version` and
`lived_answers` (read by Hub before dispatch, same "Hub does the DB reads, the runner
just executes" split `material` already uses for investigation).

Hub's dispatch (`curiosity_investigation.py:_dispatch_self_sense_eval_durable_run`)
uses the exact same generic ingress every verb already shares
(`cortex-orch/app/durable_runs.py`) -- not a new RPC path, one more
`CortexClientRequest` carrying a `durable_run` metadata blob, same as
investigation/self-inquiry's own `_dispatch_durable_run`.

**Caught before merge, not after:** `self_sense_graph.py` transitively imports
`orion.evals.self_sense_runner` -> `orion.evals.self_sense`, and that module reads
`config/field/orion_field_topology.v1.yaml` at IMPORT time. Since this module is
imported eagerly at `DurableRunner.__init__` (building both graphs), this service's
Dockerfile needed the same `COPY config/field /app/config/field` line that fixed the
exact same bug in `orion-hub` on 2026-09-21 -- without it, this container would have
failed to boot entirely the moment this workflow was registered, not just failed one
tick. Verified with a real `docker build` + import + `DurableRunner()` construction
inside the built image, not just a scratch-container copy.

## Finish detail fields (`orion:durable:run:state`, `detail`)

`DurableRunStateV1.detail` is a free dict (no schema change when a key is added). What
each workflow's `completed` event carries, and what every `failed` event carries:

**`curiosity.investigate`** (`app/graph.py::finish_detail`): `line`, `self_definition`,
`lived_answer`, `self_question_family`, `reach_out`, `reach_out_why`, `continue_line`,
`finding_text` (<= 8000 chars), `journal_entry_id`, `attempts`, plus -- when the runner
recorded them (2026-09-22) -- `turn_correlation_id`, `harness_elapsed_sec`,
`harness_started_at`, `harness_finished_at`.

- `turn_correlation_id`: the correlation the harness turn actually ran under -- the
  per-lease derived id when admitted (`turn_correlation_id()`), else the run's own.
  This is the PK of `harness_turn_trace`, so a run's harness row is now joinable
  structurally instead of by text-searching `final_text`.
- `harness_elapsed_sec`: wall seconds the runner itself measured around the Hub RPC
  (monotonic clock; includes bus transit and reply decode). Hub's own
  `debug.elapsed_sec` is a different, in-Hub measurement and still goes to the journal.
- `harness_started_at` / `harness_finished_at`: ISO-8601 UTC stamps from the same
  measurement.

All four are additive and optional. They come from the `harness_turn_meta` state key
`harness_turn` writes; a thread checkpointed before that key existed (turn already
done, resumed after deploy) finishes with them absent -- not null, not an error. A
leased pre-key checkpoint still yields `turn_correlation_id` from the older
`debug.turn_correlation_id` breadcrumb.

Urgent runs (`brief.urgent` set, Plan 3 of the urgent-curiosity spec) add three keys,
absent on every ordinary run:

- `urgent`: `{incident_id, trigger, subject, question, requested_at}` from the seed (the
  evidence bundle stays in the brief).
- `incident_report`: the run's newest valid `:IncidentReport`
  (`orion/curiosity/incident_report.py`) as `{incident_id, is_real, likely_cause,
  evidence: [...], severity, operator_action, confidence}`, or `null`.
- `report_flag`: `null` with a report; `"no_structured_verdict"` whenever
  `incident_report` is `null` (missing/malformed node, unreadable graph).

The seed also rides the Hub turn request (`CuriosityTurnRequestV1.urgent`), and an urgent
admitted run gets at most `min(DURABLE_RUNS_RETRY_MAX_ATTEMPTS, 2)` attempts per node with
`10 s·2^n` backoff (capped by `DURABLE_RUNS_RETRY_MAX_SEC`) instead of the service budget.
An urgent admitted run's terminal `failed` detail also carries `urgent`, and its `cancelled`
detail is `{"error": "cancelled", "urgent": {...}}` (ordinary cancels stay `{}`), including
when a cancel wins the race against completion. Hub gives an urgent admission `deadline_at` (its overall urgent timeout); a run still
queued or mid-turn at that moment fails with `workflow_deadline` and the `urgent` detail.
An urgent run never keeps the outreach hold, even when the turn asks to reach out: its
report replaces reach-out.

**`self_sense_eval`** (`app/self_sense_graph.py::finish_detail`): `line`, `published`,
`failed`, `empty`, `attempts`, `turns` -- a `{question_key: {turn_correlation_id,
harness_elapsed_sec, harness_started_at, harness_finished_at}}` map, one entry per
answered question, same field meanings as above (one self-sense run is several turns).

**`self_study.reflect`** (`app/reflect_graph.py::finish_detail`): unchanged.

**`failed`** (any workflow, `DurableRunner._failed_detail`): `error`, `node`, and
`turn_correlation_id` when the workflow can name it (curiosity only: the recorded value
if the turn had completed, else the identity the raising `harness_turn` derived from the
same state). The admitted path's terminal projection (`AdmissionRuntime._terminal`,
which serves `failed` and `cancelled`) carries `error` plus `turn_correlation_id` only
when the graph recorded it -- never re-derived there, because the lease is already
cleared by then and a fresh derivation would name the run's lineage instead of the turn
that failed. On that path the recorded id is the one the last attempt was issued, or
would have been issued, under: if admission raised before the RPC left (lease lost), the
id names an attempt no turn ran for, so the join returns no row -- never a wrong row.
The worker-recovery fence stashes the same id before clearing an in-flight attempt's
lease, so a later deadline/cancel terminal names the fenced generation, not an older one.

**`compactor.digest`** (`app/compactor_digest_graph.py::finish_detail`): `line="compactor"`,
`workflow_id`, `window_label`, `chunk_count`, `merge_mode`, `merge_skipped_reason`,
`journal_entry_id`, `card_id`, `attempts` (call attempts, pool waits excluded), `gpu_roles`.

## RPC-health publish (mesh transport coverage, 2026-09-24)

The long-lived `rpc_bus` (opened in `app/main.py`'s lifespan) publishes an
`RpcHealthSnapshotV1` to `orion:rpc_health:snapshot` every
`RPC_HEALTH_PUBLISH_INTERVAL_SEC` (default 30) with `instance="main"`
(`RpcHealthPublisher`, `orion/core/bus/rpc_health_publish.py`). The signal gateway maps it
to organ `rpc_health_durable_runs` (pass-through, unregistered/exogenous).

Hops in `channel_latency` (when `RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true`):

- the runner's `rpc_request` channels (harness turn to Hub, verb dispatch to cortex-orch);
- the GPU pool lease RPCs (`gpu_pool_lease`: acquire / status / heartbeat / release of the
  run's hold). Waiting in the pool's line is recorded by the pool under `gpu_pool_wait`, which
  equilibrium excludes from transport.

Stage 4.5 deleted every outbound HTTP hop this service had (gateway `/routes`, lane `/slots`,
cabinet, thought visual activity, the gpu2 controller) with `app/http_hops.py`; no reader keys
on those hop names.

Keys: `RPC_HEALTH_PUBLISH_ENABLED` (true), `RPC_HEALTH_PUBLISH_INTERVAL_SEC` (30),
`RPC_HEALTH_CHANNEL_LATENCY_ENABLED` (true). Consumer-first: rebuild
`orion-signal-gateway` and `orion-equilibrium-service` on PR #2312's build before this
service ships `channel_latency` (the schema is `extra="forbid"`).

## Core memory pages: the nightly `page:juniper` and `page:origin` folds (2026-11-15, Phase 1)

**What it does:** once a night, Orion rewrites their own short page "who Juniper is to me" from the
records about her, checks that every sentence points at a real record, and makes it the live version.
The unified chat turn shows that page as its RELATIONSHIP block. Spec:
`docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`.

Not a durable run: it is one LLM call, so it is a tick (`app/core_page_fold.py`) like the reminiscence tick.

- **When:** every `CORE_PAGE_FOLD_POLL_SEC`, inside the Denver window
  [`CORE_PAGE_FOLD_HOUR_LOCAL`, `CORE_PAGE_FOLD_END_HOUR_LOCAL`) (01-03). Skips with `done_today` (a version
  written today), `attempts_spent` (`CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY` LLM calls today, failed ones
  included; in memory, so a restart can spend one more day's worth), or `no_new_sources` (no person_fact
  added or removed and no episode_memory added, rejected or superseded since the current version).
- **Reads** (this service's Postgres pool, read-only): `person_fact` joined to `person` (removed facts
  left out), `episode_memory` purpose `about_juniper` plus `happened` rows that name her (rejected and
  superseded rows left out), and the current `page:juniper` row. SQL lives in `orion/memory/pages/juniper.py`.
- **Removed facts (#5328):** the current page goes into the prompt, so a claim on it can be copied after its
  fact is gone. A sentence that cites a person fact since removed (or one on a card marked `not_a_person`) is
  left out first, whole, whatever else it cites. The attempt row then carries `removed_fact_sentences_dropped`,
  plus `removed_fact_page_all_dropped` when nothing of the page was left. When that read fails, the tick ends
  `db_unreadable`: no model call, no attempt spent, and the next tick tries again. A claim whose sentence cites
  only live records cannot be found this way. Dry run: `scripts/core_page_dry_run.py --assume-removed <fact_id>`.
  The same rule holds for a memory Juniper took back with "Forget this" on Hub's page of past questions
  (`episode_memory.invalid_reason = 'forgotten'`), on every page this folder writes.
- **LLM:** one gateway call on `CORE_PAGE_FOLD_ROUTE` (`memory_distill`: the agent seat on gpu1; the gateway
  takes its own pool lease). Thinking off. The fast and metacog lanes are refused in settings.
- **Check** (`check_page`, deterministic): every sentence carries `[S..]` cites, every cite names a record,
  every quote of 3+ words is in a cited record, optional `[[slug]]` wiki links (at most 5 per page, gated by
  `CORE_PAGE_WIKI_LINKS_ENABLED=true`, rollback `false`) obey the scratch-wiki slug grammar, pass
  `config/privacy/personal_terms.sha256` (preferring the live read-only `ORION_DIG_NOW_ROOT` copy), stay
  outside quotation marks, and keep numbers/dates checked against cited records (never a substitute for `[S..]`,
  and headings/lists stay refused), at most 350 words, at least 3 sentences, and no sentence
  calls Juniper he/him/his (a sentence that starts with "Juniper", or the one right after it). A failed check
  publishes nothing (`rejected`, errors in `/health`); the next tick in the window tries again.
- **Write:** a passing page is published as `SelfConceptHistoryV1` (`concept_id='page:juniper'`,
  `produced_by='core_page_fold'`, `version` = max + 1, cites stored as real record ids) on
  `orion:self_concept:history:write`; orion-sql-writer appends it. No approval step (Juniper's decision 1).
- **Reader:** orion-cortex-exec's grounding capsule (`core_pages`, felt-state lane `orion_core_page_juniper`)
  -> `orion/harness/prefix.py` renders it as RELATIONSHIP; the identity-yaml relationship bullets move
  under RESPONSE POLICY.
- **Anchor (issue #3460):** a few fixed lines Juniper wrote (who Orion is, her pronouns, her family) show
  first in RELATIONSHIP, above the page, with or without a page. They live only on the host DB, never in
  git: one hand-written `self_concept_history` row, `concept_id='page:anchor'`,
  `produced_by='juniper_anchor'`, read by the felt-state lane `orion_core_page_anchor`. The fold never
  touches it: every fold query is bound to `page:juniper`, and `juniper_anchor` is not an accepted
  producer value, so no bus message can write an anchor row. To change the lines, insert a new version
  by hand with `WRITE_ANCHOR_SQL_TEMPLATE` from `orion/memory/pages/anchor.py`:
  `python3 -c "from orion.memory.pages.anchor import WRITE_ANCHOR_SQL_TEMPLATE as t; print(t)" | docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 -v anchor="<new lines>"`
  (cortex-exec picks it up within 5 minutes; no restart).
- **Manual:** `curl -X POST 'http://localhost:8124/core-pages/juniper/fold?dry_run=true'` (or `.../origin/fold`)
  folds now at any hour and returns the page and its check without publishing; `dry_run=false` publishes a
  passing page. Offline from the host: `scripts/core_page_dry_run.py --page juniper|origin|lately`.
- **Health:** `/health` -> `core_page_fold` (page:juniper's last decision, version, check; never the page
  text) and `core_page_folds` (the same, per page slug). From another container, use
  `http://orion-athena-durable-runs:8121` in place of `http://localhost:8124`. The next tick replaces the error; the
  host's journal keeps it longer: `journalctl CONTAINER_NAME=orion-athena-durable-runs -g core_page_fold`.
- **Flattening guard (#3553):** before a page is published, the fold checks it against the previous
  version. A fold that drops a pinned quote of Juniper's words is rejected (`dropped_pinned_quote`). A quote
  is pinned while a record in the fold's sources holds it as her own words (a person fact, a stance, her chat
  prompt, or a memory's verified `chat_prompt` evidence quote) and no quote veto names it. It counts as kept
  only inside quotation marks, under a cite that holds it. The next prompt names the quote. Every real
  attempt is stored in `memory_page_fold_attempt` (decision, error kinds, pin counts; no page text). An
  `llm_failed` row names why: `no_gpu_seat`, `llm_timeout`, `answer_cut_at_max_tokens`, `no_gateway_reply` or `llm_error`. The
  day's count is read back after a restart.
- **How a page goes unwritten** (`app/core_page_fold.py`). The old page stays. The attempt or tick row names why:
  - `llm_failed`: the model call failed. `error_kinds` holds one of `no_gpu_seat`, `llm_timeout`, `answer_cut_at_max_tokens`, `no_gateway_reply`, `llm_error`.
  - `rejected`: the model answered, and `check_page` refused the page. Two kinds are `unbacked_number` and `unsupported_quote`. Other check kinds use the same decision. The next tick in the window tries again.
  - `attempts_spent`: `CORE_PAGE_FOLD_MAX_ATTEMPTS_PER_DAY` LLM calls are already spent today, failed and rejected ones included. The day is closed for that page.
  - `outside_window`: the Denver clock is outside [`CORE_PAGE_FOLD_HOUR_LOCAL`, `CORE_PAGE_FOLD_END_HOUR_LOCAL`). Each page's folder records this on its own tick.
  - `done_today`: a version of that page was already written today, or this process already published one today.
  A seat-only alarm would miss a `rejected` night that later ends in `attempts_spent`. A night the read of her verified words failed carries the error
  kind `her_words_unreadable` (the pin fell back to every quote a source holds, and the prompt does not call
  them hers). Every loop tick, attempt or not, upserts its decision into `memory_page_fold_tick` (page, Denver
  day, decision, first/last time, count): the heartbeat for nights with no attempt. Its `notes` carry `veto_table_missing` while `memory_page_veto`
  does not exist (the same kind is on attempt rows; on #4105 alone it read `pinned_without_veto_valve`). With no bus the folders never start;
  then one `not_started` row per page per Denver day records the reason (nothing, if the database is down too). Kill switch: `CORE_PAGE_PIN_QUOTES=false`. After publishing, the fold writes one
  `memory_page_fold_guard` row per version (migration `manual_migration_memory_page_guard_v1.sql`). Each
  row holds drift flags against the previous version, the fixed anchor (the last version Juniper reviewed in
  `memory_page_review`, else v1) and the 7-day rolling anchor. Flags never stop a fold. A failed guard read
  or write is logged and noted in `guard_error`; the page still ships. `pinned_quote_released`
  fires on the fold where a released or over-cap quote actually left the page; `quote_not_hers` flags a quote
  still shown in quotation marks that only Orion's wording holds (review, never rewrite). Logic:
  `orion/memory/pages/guard.py`.
  Read-only replay over live versions: `scripts/core_page_guard_replay.py --live-sources`.
- **Vetoes (#3588):** each tick reads Juniper's active vetoes (`memory_page_veto`, written by the Hub page
  view). The prompt lists them. A fold that says a vetoed claim again (75% of its words outside quotes,
  names left out), or holds a vetoed quote, is rejected (`vetoed_claim_returned` / `vetoed_quote_returned`, counts only). Before the migration
  (`manual_migration_memory_page_veto_v1.sql`) there are no vetoes and the fold runs as before; each attempt row then
  carries the error kind `veto_table_missing` and the log says so once, so a half deploy is visible.
  Veto fallback (#4157): when the day's attempts are spent, at least one of them was refused for a veto, and the live page
  still says a vetoed claim, the next tick publishes the live page with the vetoed sentences dropped (no model
  call, every other sentence word for word; attempt decision `veto_fallback`, guard detail `veto_fallback: N`).
  Once a Denver day. Refused (`veto_fallback_blocked`) when the drop would empty the page or drop a pinned quote.
  It also leaves out sentences that cite a removed person fact, counted apart; if the facts cannot be read it
  publishes nothing (`db_unreadable`) and the next tick tries again. If such a sentence holds a pinned quote, the
  whole fallback is blocked and the vetoed claim stays up that night: a new version would hide the removal from
  the next night's change check. Blocked, the page is older than the removal, so it is folded again each night
  until a version ships. The guard detail counts these sentences as `veto_fallback_removed_facts`.
- **Off / rollback:** `ORION_CORE_PAGES_ENABLED=false` (here: no fold; cortex-exec: today's RELATIONSHIP).
  Rows are insert-only: to roll back a bad version, publish a copy of the previous one as a new version.
- **Phase 2 birth dry-run (Swing 5):** once per Denver day in the core-page fold window, `app/concept_birth_dry_run.py`
  writes `memory_page_birth_dry_run` (Juniper-spoke vs all-hub, ≥2 memories, denylist, scratch-slug collision)
  and copies new scratch opens into `memory_page_read` as `dig.wiki`. `MEMORY_PAGE_BIRTH_APPLY=false`.
  This patch never writes a `page:concept:*` row, even if the flag is flipped.
- **`page:origin` and a kept answer (issue #5595):** when a `self.now` sitting ends `unchanged`, Hub stamps
  `reaffirmed_at` on the standing `self:definition` row and writes no copy. The fold reads that stamp: it
  counts as a change (so the page refolds that night), and the record's label says it is my answer today
  and the last day I was asked again and kept it. Pre-split parts answers are labelled as an earlier question.
- **`page:origin` "how I came to be" (issue #3462, 2026-11-19):** the same tick folds a second page
  right after page:juniper (one at a time; `CORE_PAGE_FOLD_PAGES=juniper,origin` picks which; each page
  has its own once-a-day and attempt counts). Built ahead of the `matters` grade gate (#3590) by
  Juniper's decision of 2026-11-18: none of its sources use that grade. It reads, through the lived-memory
  serving SQL (`orion/memory/lived_memory.py`, so a row an active correction points at is dropped too):
  Juniper's salience-1 `stance` crystallizations (verbatim), `episode_memory` `happened`/`orion_view`
  rows, and an evenly spaced sample of 8 `self:definition` versions (first and newest always in). Its
  check adds one rule to the shared one (spec Decision 3): when a source records the memory loss (the
  disk dying, a year lost), some sentence must say a loss in plain words and cite that record
  (`memory_loss_not_stated` otherwise). Rendered in WHO YOU ARE right after the self-definition
  (felt-state lane `orion_core_page_origin`). Page logic: `orion/memory/pages/origin.py`; shared check
  and stored row: `orion/memory/pages/fold.py`. The mesh-edge check guards its sentences like page:juniper.
- **`page:lately` "what has mattered lately" (issue #3463):** the third page in the same tick, after
  page:origin. It reads the last 14 days of `episode_memory` plus active `follow_up` rows up to 45 days
  old (nothing can close a follow-up yet, so the page calls them "follow-ups I wrote down", never "open"),
  through the lived-memory serving SQL (active only; never superseded, rejected, expired, pointed at by an
  active correction, or with `invalid_at` set), and Hub chat turns where Juniper spoke that the episode
  distiller has not distilled yet (an episode in `memory_episode_shadow` with no `episode_distill_run`
  row; command turns left out). Sources are dated on Juniper's (Denver) calendar. No `matters` grade yet (#3590): when there are too many rows, follow-ups, `about_juniper` rows,
  high-stakes rows and corrections are kept first, then the newest of the rest. Its check adds one rule:
  when some source is from the last 7 days, the page must cite one of them (`not_recent` otherwise). The
  change signal also moves when a row ages out of the 14-day window, so a quiet day with nothing new and
  nothing aging out is skipped (`no_new_sources`). Rendered at the top of DURABLE MEMORY, above the
  recall digest (felt-state lane `orion_core_page_lately`, shown while under 21 days old). Page logic:
  `orion/memory/pages/lately.py`. Coverage eval (counts only):
  `python -m orion.memory.pages.evals.lately_coverage --page-json <dry-run json>`.
- **`CORE_PAGE_FOLD_PAGES` and deploy order:** an unknown slug fails startup on purpose (a typo must not
  turn a page off). So set `CORE_PAGE_FOLD_PAGES=juniper,origin,lately` in the live `.env` only once code
  that knows `lately` is what you deploy, and before rolling this service back to an older image,
  remove `lately` from that key first. The sync script reports this key as "diverged" and leaves it alone.
- **Deploy order:** orion-sql-writer first (it validates the new `core_page_fold` producer value), then
  this service. orion-cortex-exec and the harness renderer can go in any order (the capsule field is additive
  on a model that ignores unknown fields).

## Situation graph: `situation.update` (2026-10-07, shadow)

Orion's running situation, per the spec `docs/superpowers/specs/2026-10-07-situation-graph-design.md` (step 2). One self-driven LangGraph thread per UTC day, `situation:juniper:<date>`, written by `app/situation_driver.py`. It is never submitted, never admitted, and needs no GPU lease.

- **Inputs:**
  - `orion:chat:history:turn`: a finished turn. Its prompt cues recall.
  - `orion:durable:run:state` rows for a completed `memory.episode_distill`: new facts landed.
  - A clock tick every `SITUATION_TICK_SEC`.

  Events that arrive during a step are coalesced into the next one.
- **Graph** (`app/situation_graph.py`): `ingest -> reduce -> expire -> cue -> prime_recall -> project -> done`. Facts are re-derived from `episode_memory` on every step (`app/situation_store.py`), so a step is idempotent. Checkpoints are written once per step (`durability="exit"`), not per node.
  - **Current state** (`whereabouts`, `doing`): only memories whose end date Juniper stated.
  - **`recent`:** `happened` memories told within `SITUATION_DEFAULT_TTL_HOURS`.
  - **`waiting_on`:** open follow-ups.
  - **Priming:** memories that share a cue referent, ranked by strength decayed over their half-life.
- **Output:** on a changed revision, Redis `orion:situation:latest` and bus `orion:situation:state` (`SituationStateV1`). A step that changed the situation, or failed to prime, also writes one `DurableRunStateV1` row (workflow `situation.update`). Quiet steps write nothing. Nothing reads the state until step 3.
- **Retention:** a new day's thread is seeded from the latest earlier day within `SITUATION_RETENTION_DAYS`. Older threads are removed with `adelete_thread`. The resume sweep reads `durable_runner_open_runs`, so situation threads are not discovered by walking checkpoints.
- **Health:** `/health` -> `situation: {steps, revision, queued, last_error}`.
- **Kill switch:** `SITUATION_GRAPH_ENABLED=false`.

## Regulation: `temporal_self.update` / `regulate` (2026-10-10, no reader yet)

Temporal Self rev 4 (PR #2369) order 3. A second self-driven thread, `temporal_self:orion:<local
date>` (`ORION_SITUATION_TIMEZONE`), steps every `TEMPORAL_SELF_TICK_SEC` (120 s) and immediately
on a Juniper chat turn (`orion:chat:history:turn`; Orion's own outreach does not wake it):

    ingest -> regulate -> done

`regulate` reads three inputs and folds them through the pure reducer
`orion.regulation.arousal.classify_arousal` (hysteresis carried by the checkpoint):

- E1, minutes since Juniper's last turn (`orion.regulation.juniper_turns`: a row with a prompt
  that is not `client_meta.unsolicited`; the same rule the dream's idle gate now uses);
- S1, the cabinet reflex (`orion.autonomy.cabinet_heat`, `cabinet_hot` only, immediate);
- S2, GPU pool `queue_depth` summed, `>= ORION_REGULATION_STRAINED_GPU_QUEUE_MIN` (2) for
  `ORION_REGULATION_STRAINED_GPU_QUEUE_SEC` (300 s), from `gpu_pool_state_history`.

Result: `engaged` (turn within `DREAM_IDLE_MINUTES`), `idle`, `strained` (leaves only after
`ORION_REGULATION_STRAINED_CLEAR_SEC` of fresh, clear inputs), or `unknown` (any stale input;
never idle). Written to Redis `orion:regulation:latest` (TTL `ORION_REGULATION_REDIS_TTL_SEC`,
360 s) and `GET /regulation/state`; each new level episode (a level change, or a restart after a
gap longer than three ticks) is one `arousal_transition` row in
`temporal_self_event` (`services/orion-sql-db/manual_migration_temporal_self_event_v1.sql`,
hand-applied). The latest rest-drive reading (`orion:drive:rest:latest`) is embedded verbatim
for the trace; arousal never reads it. No dial reads arousal yet (spec order 6).

Strain loop part 1 (2026-10-20, `docs/superpowers/specs/2026-10-20-strain-loop-design.md`): a
level row is written only when the level changes, so a cause that joins an episode already
strained (the cabinet going critical mid-episode) was never recorded. While strained, the node
now also writes one row per strain cause new to the episode (`cause_row`, event id
`...:strained:at:<observed_at>`, `payload.joined`), one seed row (`payload.seed = true`) when
the episode has nothing recorded yet (the first step after deploy, a lost onset row), and a
keepalive (`joined = []`) every `STRAIN_KEEPALIVE_SEC` (1,800 s) so the chronology can close an
arc whose closing row was lost, and a row when the causes present now differ from the last row's
(a cause left, e.g. the cabinet cooled; at most every `STRAIN_CAUSE_CHANGE_MIN_SEC`, 600 s, so a
flapping cause costs at most one row per 10 min). Every row's reading carries the causes present
at that moment. A failed write is retried on the next step. Same table, kind and label, so readers of levels still
read `strained` (`scripts/analysis/measure_arousal_reader_replay.py` filters them out, since they
would restart a level's age). The causes already recorded and the last row's time ride in the
checkpoint as `strain_causes_seen` / `strain_row_at` / `strain_causes_now`.
Kill switch: `TEMPORAL_SELF_STRAIN_ARCS_ENABLED=false` (no cause rows, no strain arcs).

**Binding arcs (2026-11-03, body economy design Organ 5 "Felt state").** Strain only fires at the 34 °C
reflex; between the soft line and that, the heat price binds and the hot gate refuses GPU work, but
nothing in Orion's day said so. After pricing, the `physiology` node now writes `body_binding` rows
into `temporal_self_event` (`source_table='physiology'`, subject `orion:body:<constraint>`;
`app/body_binding.py`, insert `regulation_store.record_binding`). Bound means the price's
`bind_state` is `binding`, `exogenous_bind` or `stuck_at_ceiling` (what the body report calls
BINDING). Rows: `onset` once bound for 240 s, `change` when the bound state changes (at most every
600 s), `keepalive` every 30 min while bound, `release` once slack for 240 s (the arc ends at the first
slack reading). `no_reading` writes nothing; the reducer's 4,500 s stale timeout closes the arc at its
last row. An open episode that went unread (no_reading, or a reading gap over 3 x
`TEMPORAL_SELF_TICK_SEC`) marks its next row `after_gap`, so the chronicle never counts the unread
stretch as binding time. Event id `body_binding:<constraint>:<episode start>:<row>:<written at>`; the payload carries
the level, line, price, ceiling, the price's `why` and `self_spent`. The per-constraint episode rides
in the checkpoint as `binding_episodes`; a failed write keeps it, so the next tick retries. The
chronicle folds the rows into one `binding` arc per constraint (several open at once). Awareness only:
no price or gate reads it. Kill switch: `TEMPORAL_SELF_BINDING_ARCS_ENABLED=false` (no rows, no arcs).
Replay: `python -P services/orion-durable-runs/evals/body_binding_replay.py [--live --days 7]`.
Deploy order: orion-thought and orion-hub before this service (`binding` is new to `extra="forbid"`
frame readers).

**Self-monitor node (2026-11-03, self-monitor organ patch 2: host and publish).** Spec:
`docs/superpowers/specs/2026-10-20-self-monitor-organ-design.md`. Orion keeps a track record of their
own faculties (acts, forecasts, turn self-bets, vision expectations). The `self_monitor` node runs
after `immune`, at most once per `SELF_MONITOR_INTERVAL_SEC` (3,600 s):

1. It reads every bet source for the last 7 days (`app/self_monitor_store.py`; the SQL and adapters are
   `orion/self_monitor/collect.py`, the same path `python -P -m orion.self_monitor.report` uses). Each
   source reads in its own read-only transaction with a 15 s statement timeout. A failed source is
   named in `source_errors`, never skipped silently.
2. It reduces the bets per faculty and applies hysteresis: a new status must hold 3 evaluations
   (`orion/self_monitor/host.py`). The memory for that is a small per-faculty carry in this thread's
   checkpoint (`self_monitor.carry`), carried over midnight.
3. It publishes the held `SelfMonitorStateV1` to Redis `orion:self_monitor:latest` (TTL 3 h) and
   appends one row to `substrate_self_monitor_history` (migration
   `services/orion-sql-db/manual_migration_self_monitor_history_v1.sql`; rows older than
   `SELF_MONITOR_HISTORY_RETENTION_DAYS`, 30, are pruned by the node).
4. Each held status change writes one `temporal_self_event` row (`source_kind =
   faculty_status_changed`, subject `faculty:<name>`). While a notable status (broken, unreliable,
   miscalibrated) holds, a keepalive row follows every 12 h. The chronicle folds these rows into one
   `faculty` arc per notable stretch (see `orion/temporal_self/README.md`, "Faculty arcs"). A failed
   write is retried at the next evaluation.

`GET /self_monitor/state` returns the Redis state verbatim plus `view` (fresh or stale); 404 when no
evaluation landed in the last 3 h. `/health` shows the node's last summary under
`temporal_self.self_monitor` (counts by status, source errors, rows written). Own timeout
(`SELF_MONITOR_TIMEOUT_SEC`, 120 s); a failure is the warning `self_monitor_failed` and never touches the
regulation reading. Nothing obeys the state yet: effects (act gate, self-question, telling Juniper) are
later patches. Kill switch: `SELF_MONITOR_ENABLED=false` (no state, no rows, faculty arcs not read).

**Live operational self-state (evolving self Patch 6, 2026-12-23).** How Orion is running right now, measured
by code, in one snapshot: Redis `orion:self:operational:latest` (`OperationalSelfStateV1`,
`orion/schemas/operational_self.py`). It holds the failing or off faculties, changes in the last 24 h (each with
its `temporal_self_event` id), machines, the model per route, and the last car link record.
`app/operational_self.py` builds it from stored rows, so losing the key loses nothing. It runs right after
the `self_monitor` node, after the chronicle commits a faculty, rest or car row, and every 10 minutes on its
own timer, which does not need the Temporal Self graph. When that graph stops, only the change list goes stale,
and says so. Which snapshot a chat turn saw is in `cockpit_turn_sighting` (stage `motor_boot`,
`summary->'operational_self'`), next to the whole prompt. Its `reason` is `fresh` or `kept_after_read_failed`
(with the snapshot's time), `stale` (the turn was only told it is too old), `off` (the switch), `absent` (nothing
written in 24 h), `read_failed`, `unparseable`, `not_read` (the turn never asked), `no_capsule` (the turn carried
no grounding capsule) or `no_receipt` (it did, from an older orion-cortex-exec image). No such key at all: an older Hub. The key lives 24 h, and readers call a snapshot older than 3 h old. orion-cortex-exec prints it in chat and stance
under HOW I AM RUNNING, beside Orion's self-definition and never inside it. A source that is missing or old
prints a "Not known" line. `/health` shows `operational_self` (last write, last error). Replay:
`scripts/replay_operational_self_state.py`. Kill switch: `OPERATIONAL_SELF_STATE_ENABLED=false` (one snapshot
that says so is written at start; both prompts print nothing).

**Retro play source (2026-10-22, Orion plays Zelda section F).** The chronicle reads orion-hub's
`retro_play_sessions` (migration `services/orion-sql-db/manual_migration_retro_play_sessions_v1.sql`,
REQUIRED-BY this service and orion-hub) as source `retro_play`: one `play` arc per finished Retro
session, shown in the chat stance cue. The query is skipped while the table does not exist
(`to_regclass`), so the source can never fail the whole read. Kill switch:
`TEMPORAL_SELF_RETRO_PLAY_ENABLED` (ON).

**Retro look source (2026-11-18, game company patch 3).** The chronicle reads orion-hub's `retro_watch_look`
as source `retro_look`, but only notes a line turn checked against frames of the same moment and found to
hold (`verdict = 'checked_holds'`, `outcome = 'stored'`, `settled_at` set; columns from
`services/orion-sql-db/manual_migration_retro_lines_v1.sql`, REQUIRED-BY this service). The event is keyed by
`settled_at`, its subject is the sitting (`retro_sitting:<id>`), its label is "Saw on the game screen:
<note>", and it carries no salience. The first look opens the sitting's `play` arc, later looks refresh it
(counts plus first and last look only), and the sitting's `human_play` `retro_play` row closes it. Kill
switch: `TEMPORAL_SELF_RETRO_LOOK_ENABLED` (ON).

**Street episodes (2026-10-23, walkway follow-ups spec PR #2763 item 1).** The chronicle reads notable
outside events as source `street_event`, three reads of one kind: published clean motion stories whose
rules version passed Juniper's spot-check gate (`vision_motion_story` + `vision_motion_story_verdict`;
labels carry no people count), doorbell rings (`vision_events`), and graded
handoffs with p < 0.05 (`vision_handoff_street_outbox`). One `street` arc each, labelled "Outside
(<camera>): ...", at most `TEMPORAL_SELF_STREET_EPISODES_PER_DAY` (12) a local day. Each read is skipped
while one of its tables is missing. Log lines: `temporal_self_street_episode arc_id=... source=...` per
new arc, `temporal_self_street_capped count=...` when the cap kept events out,
`temporal_self_street_visit_merged arc_id=... added=...` when a row joined an earlier arc of the same
visit (handoff link, or a ring and a story within 84 s; it spends no slot). A street row is available
when it was written (`created_at`, never before its end), so a story written after the 300 s read lag
is read in the window it was written in and folds (before 2026-10-29 it was stored late, never folded).
The story read adds the handoff loop's links (`vision_handoff`) and Juniper's word on a name
(`vision_motion_story_verdict`, `orion_ask`); each is skipped while its table is missing. Read-only
replay: `python -P services/orion-durable-runs/evals/run_street_episode_replay.py --days 7` (add
`--repo <old checkout>` for a before run). Kill switch: `TEMPORAL_SELF_STREET_EPISODES_ENABLED` (ON); off, the
source is not read and episodes are room-only again. Deploy order: orion-thought and orion-hub before
this service (the `street` arc kind is new to `extra="forbid"` frame readers).

**Office sessions (2026-11-05, office camera design PR #3127 step B).** The chronicle reads orion-sql-writer's
`vision_office_session` (migration `manual_migration_vision_office_session_v1.sql`, REQUIRED-BY sql-writer)
as source `office_session`: FINAL rows only (`status = 'closed'`), available at `closed_at` (a row is final
660 s after the visit ended). It adds no arc: it relabels today's closed office `company` arc that overlaps
it most, e.g. "Juniper (probably) in the office: sitting at a desk, opening a box; reaching into a cabinet",
and records `vision_office_session:<id>` in the arc's `related_refs`. The read is skipped while the table is
missing. Known limit: a visit that becomes final after local midnight finds no arc (yesterday's arcs are
already drained) and labels nothing. Kill switch: `TEMPORAL_SELF_OFFICE_SESSIONS_ENABLED` (ON). No new arc kind
or schema field reaches frame readers (only a label), so there is no deploy order.

**Expanded chronology arcs (`TEMPORAL_SELF_EXPANDED_ARCS_ENABLED`, default `true`):** folds `body_change_review` (`review`), `embodied_roam` and admitted Orion `embodied_action` (`roam`), `intention_close`/`project_step`/carried `chore` & `letter_chore` (`carry`), and Expecting's standalone `expectation_result` into Temporal Self (spec `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`, PR 2). Setting `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=false` stops folding those 3 arc kinds and `expectation_result` immediately and restores `embodied_roam` / `embodied_action` context buffering. Consumer-first deploy required (`ArcKind` sits inside `extra="forbid"` models).

Kill switches: `TEMPORAL_SELF_ENABLED=false` (no thread), `ORION_REGULATION_AROUSAL_ENABLED=false`
(reads `unknown`). Health: `/health` -> `temporal_self`.

## Temporal Self chronology: the `chronicle` node (2026-10-10, patch 3, no reader yet)

The same thread now runs `ingest -> regulate -> chronicle -> done`. `chronicle`
(`app/temporal_self_chronicle.py`) runs the pure reducer `orion/temporal_self/` live: it turns
rows Orion already writes into **arcs** (a stretch of the day Orion kept coming back to one
subject, or one bounded process) and one frame of "where am I in my day".

Each step reads forward from the stored watermark to `now - TEMPORAL_SELF_READ_LAG_SEC` (300 s), in
windows of at most an hour. Per window:

1. `app/temporal_self_sources.py` reads every bound source (the reference for every query is
   `orion/temporal_self/evals/export_fixture_day.sql`): broadcast ticks by `generated_at`, and every
   event whose *available* time (a process at its end) is in `[lo, hi)`;
2. a late-row probe re-reads the previous 30 min (visual deferrals: 3 h, because `abandoned`
   replaces `active` ~90 min after `started_at`; memory episodes need none: they are read by
   `created_at` and fold in the window they land in, bound by `occurred_at`) for rows that were not
   there yet; they are folded as late (the reducer counts them in
   `frame.skipped_at_or_before_watermark`, never folds them) and stored with
   `temporal_self_event.late_unfolded = true`, so each is counted once;
3. ONE `fold` (ticks and events together), `advance_clock(hi)`, `build_frame`, `drain_closed_days`,
   in a worker thread (pure, CPU-bound; it shares the event loop with admission and `/health`
   otherwise). An in-window row that is already stored with an EARLIER available time (an upsert
   moved it, e.g. a rewritten `completed_at`) is dropped and counted (`moved_total`), never folded
   twice;
4. one body read (`orion_biometrics_cluster`, athena's cabinet temperature, `cabinet_ambient_spike`,
   stored visual deferrals) per newly closed non-reverie arc, into `arc.body`;
5. ONE transaction (`app/temporal_self_store.py`): new events, changed arcs, closed days, the
   `current_day` frame, cursors, and the reducer's own state (gzipped, `temporal_self_state`). The
   in-memory state advances only after the commit, so a crash or a failed commit re-reads the same
   window: no double fold, no dropped row. The commit refuses if the stored watermark moved (a
   second writer).

Bounded: a step stops starting new windows after 30 s, every chronicle statement has a 30 s
`statement_timeout`, and the node gives up after 120 s (`chronicle_failed`, retried next step).

Reducer state lives in its own table, never in the LangGraph checkpoint (it reaches ~1.2 MB at a
busy midday). A chronicle failure is a `chronicle_failed` warning on the step; `regulate` is
unaffected. First boot (no stored state) starts at local midnight `TEMPORAL_SELF_BACKFILL_DAYS` ago
(1: yesterday is closed on the first step). A stored state that no longer validates is reported
and that whole local day is re-folded from its midnight (arc ids are deterministic).

Routes (all read Postgres): `GET /temporal-self/frame` (current-day `TemporalSelfFrameV1`),
`/temporal-self/day/{day_id}` (closed day, or 404), `/temporal-self/arcs?day_id=&kind=`,
`/temporal-self/arcs/{arc_id}` (one arc by id from any retained day, or 404; the resolver for
reference kind `arc` in `orion/refs.py`), and outside the chronicle `GET /acts/{act_id}` (one
`grammar_acts` row, or 404; reference kind `act`; on a curiosity-replica act `test_before` is null and
`outcome_note` is one fixed sentence, because the three-arm offer-order test (PR #3183) is blind, how it turned out and the numbers worked out
from that are null too, and its plan acts are a 404 as they are absent from the view; the view `orion_scope.grammar_acts` nulls
`test_before` only when it starts with `holdback:`, and shows the note unless a known word from a test is
left in it; which rule both should follow for the note is an open decision; neither shows the numbers of a replica act),
`/temporal-self/threads` (concern loops raised in conversation with no verdict yet),
`/temporal-self/cursors` (per-source last folded row, the read watermark and its lag, late rows in
the last 24 h; a watermark more than `READ_LAG + 10 ticks` behind is named in `warnings`).

Retention every 6 h: `temporal_self_event` 180 days (this includes the regulate node's
`arousal_transition` rows), closed arcs 90 days, days 365 days
(`TEMPORAL_SELF_{EVENT,ARC,DAY}_RETENTION_DAYS`).

Tables: `services/orion-sql-db/manual_migration_temporal_self_v1.sql` (hand-applied BEFORE
deploy). Kill switch: `TEMPORAL_SELF_CHRONICLE_ENABLED=false`. Health: `/health` ->
`temporal_self_chronicle`. Eval: `evals/temporal_self_live_replay.py` runs this code path over the
10-09 fixture on a disposable Postgres (`--source-dsn` reads real tables read-only instead).

## Orion's now: experiences, salience, cites (2026-11-15, integration design Part A patch 1)

Spec: `docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md` (A1-A5). Every
`temporal_self_event` row is an **experience**; its organ comes from the organ registry
`config/integration/organs.yaml` (loaded by `orion/integration/organs.py`, rules in
`orion/temporal_self/now.py`).

- **Three new sources** (no arc folds them): `reading_turn` (a closed `hub.world_pulse_read` act;
  the spec's `reading_durable_turn` is the stage request queue and holds no finished state),
  `prediction_surprise` (a scored `prediction_exceedance`, surprisal `-ln P(observed)` Laplace-smoothed
  over its paths, joint-surprise rows of the same window as related refs), `prime_thought` (a closed
  `prime`/`infer` act, its outcome note as label). `action_outcome` now carries its row's `surprise_nats`.
- **One experience per sitting of choices** (`choice_sitting`, issue #5348): each time Orion chose what to read next, what
  to test or what to tell Juniper, all the `personality_choice` rows of that one decision become one experience
  (`choice_sitting` in `orion/temporal_self/sources.py`; lanes `reading`, `curiosity`, `outreach`). Prime's choices stay
  `personality_choice`. A sitting stored without a row it announced waits 10 minutes, then is stored with what is there; its label and `not_saved` say how many are missing.
  If the missing row lands later, the fuller sitting replaces the short one and the old words go to `payload.supersedes`.
  It links the choice ids, and the reading seed or curiosity run (an outreach row names no act); reading and outreach carry the row's
  `correlation_id` (curiosity rows store none). It never carries `situation`, a market rank or the options' stored order.
  No magnitude, so salience is NULL. No backfill. If an operator has one reading done again, that is a second
  sitting: the id ends in the time of the choice (`:t<epoch seconds>`).
  `personality_choice` keeps one row per seed and link, so a pick made both times stays with the first sitting: the second counts it as
  not saved, and a second sitting with only repeated picks leaves nothing. No live sitting has been read twice yet. `now.HELD_FROM_READERS` keeps it out of `organ=curiosity` only, while the "Who am I
  now?" trial (issue #5679) runs; the holds for the attention winner test ended with it on 2026-12-24 (`tests/test_choice_sitting_hold.py`).
  The trial's own pass comment (`scripts/post_self_now_gate_changes.py`) says to lift curiosity's.
  `camera_answer` (Prime can look, ships off) is kept from curiosity for the same reason and is lifted with it.
- **A name Orion was told, and a name that was wrong** (`name_told`, `name_correction`; needs PR #5913's tables). `name_told`: one moment per
  person and visit, at the first turn of any kind the chronicle reads that carried a camera's name for them. Proof: the name and its ids are in that turn's stored brief
  (`cockpit_turn_sighting`, stage `situation`, `raw.diagnostics.face_names_told`), and its `harness_turn_trace` row names the model that replied (`fcc_served_model`). Steps prove nothing: the tool's own start-up can write five.
  A resumed attempt (`session_continuation.reason` = `resumed_after_*`) never counts: its new brief is stored but not sent to the model.
  Most kinds of turn never resume and store no reason. Hub marks a turn that may (`raw.may_resume` on its `ingress` row); if that turn's record has a model and no reason, there is no moment, and `no_reason` counts it. Either the stamp was lost, or the harness could not plan the session and sent the whole prompt after all (its log says `fcc_session_resume_plan_failed`); then a true telling is missed, not made up.
  The moment's id is the belief and the turn, never a name or a hash of one.
  "No camera named anybody" or "the proof never came"? Six hours after a turn began, a brief that named somebody is counted in the log line `temporal_self_named_briefs named= proven= no_record= no_model= resumed= no_reason=`:
  a warning when one had no proof. `proven` means a model read the brief, not that a moment was stored. A pass that is retried after an error logs its briefs again. No line: no brief named anybody, or the read waits for its grant (`temporal_self_source_waits_for_grant`, once per start).
  Is the running service able to read names? Its log says `temporal_self_source_reading kind=name_told` once, at the first pass that read them. An old image, a missing table or a missing grant never gives that line.
  A name with no turn, or cut from a full brief, is no moment. Nor is one told by the older chat path in orion-cortex-exec, which stores no brief.
  To see on a real database that both would be stored, before any camera may say a name: `/mnt/scripts/Orion-Sapienform/.venv/bin/python services/orion-durable-runs/scripts/rehearse_name_moment.py`
  (made-up rows, read and stored as `orion_durable_runs`, in one transaction that is always rolled back).
  `name_correction`: Juniper said the name was wrong (`vision_name_correction`, `was_told`). It links the `name_told` moment when there is one, and only
  then says Orion was told. When she takes it back, the same row says so and the old words go to `payload.supersedes`; `name_told` is never rewritten.
  A name whose belief is silent (`shadow`) is never said, so a name that was withheld has no moment. "Somebody else" (empty `true_label`) names only the wrong name and
  still links. Keys: `belief_id`, `visit_id`, `visit_kind` on both (null for a body match, which has no belief), `correction_id` on the second.
  A correction stored while the telling turn still ran has no link until she takes it back. `now.HELD_FROM_READERS` keeps both out of `organ=curiosity` while that trial runs, and out of `organ=play` for good: a guest can be the one playing.
- **Who somebody was** (`who_told`; table `vision_who_told`, Juniper's yes of 2026-12-29). She answered a "Who is this?" card of the sitting: a visit no
  camera could name. One moment per answer, at the time she gave it: "Juniper said who somebody was: at 7:48 pm on December 27 at the door it was Kit Marlow".
  It says what she said, never that Orion saw or knew them. Somebody she does not know, and a name Orion may not read ("there is no name to give here"),
  are said without a name; the table has no such name, and this service has no right to the two tables that do (`vision_who_card`, `vision_picture_answer`).
  Taken back, the same row says so and the old words go to `payload.supersedes`; taken back before it was stored, it never becomes a moment. It links the
  visit's belief (`vision_visit_belief:<belief_id>`). Without the table or its grant the rest goes on (`temporal_self_source_waits_for_grant`, once per start),
  and an answer from before the grant gets its moment once it is there, up to 14 days later (`LATE_PROBE_OVERRIDES`). Held from the same readers as the two above.
- **These three may support a claim of the standing picture** (Juniper's yes of 2026-12-30, `orion/understanding/evidence.py`). An answer she took back supports nothing, and a name
  Orion was told that she then called wrong is not gathered: her correction is. The event of a new version holds counts, so a claim's words reach play and curiosity's now only if Orion puts them in something of their own (a want, a concern a guess is about). The words of a claim go to Prime, the grader and
  the guessing step, and `orion_readonly` may read them (`understanding_claim.claim_text`), as it may read the answers themselves (`vision_name_correction`).
- **What was said on autopilot** (`autopilot_turn`; table `chat_autopilot_line`, `docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md`).
  One moment per chat message of Juniper's that got a quick ack or a mutter, at the time its turn ended: how many lines, how the turn ended, and
  if the reply left something of the quick ack unsettled or did not know of it. When nobody saw the end, it says so. Never a word of a line. A turn that died has no chat row, so this is its only moment.
  When its reply is saved after it was marked dead, the same row says so and the old words go to `payload.supersedes`. Without the table or its
  grant the rest goes on. Not on Prime's catch-up, and held from `organ=curiosity` while that trial runs.
- **Salience at insert** (`SalienceBook` in the chronicle): the share of the same kind's events in the
  30 days before that were strictly smaller by the kind's declared magnitude
  (`orion.physiology.event_wants.source_salience`). NULL under 20 past events or for a kind with no
  magnitude. `surprise_nats` is written only where the source carried a real prediction's surprisal.
  Scoring runs off the event loop; a failed history read stores NULL for that window and retries next.
- `limit=<n>` on the next route lowers the cap for one read (Orion set the feed of their curiosity runs to short, `dig shown`): only what is
  picked is stored as shown. It can never raise the cap.
- `GET /temporal-self/now?organ=<id>[&since=<iso>][&run_ref=<ref>]` -> `TemporalNowV1`: at most
  `min(TEMPORAL_SELF_NOW_MAX_ITEMS, NOW_MAX_ITEMS)` (`NOW_MAX_ITEMS=32` since #5637; `TEMPORAL_SELF_NOW_MAX_ITEMS` defaults to `32` since Feeling Patch 2) experiences of other organs ingested since `since` (default: this organ's cursor, the cut-off of its last
  CLOSED default read, else 24 h; #3498),
  at most 2 per organ, highest salience first (NULL last, newest first on ties). Every call writes one
  `experience_shown` row. The read cuts 120 s below the clock (`ingested_at` is a commit's start time, so a
  window still committing is read next time, never skipped). A read with an explicit `since=` is an
  inspection: stored, but it never moves the organ's cursor. A read moves the cursor only once the reader
  closes it (`POST /temporal-self/now/use`, even with no cites); a read never closed (its model never ran) is
  offered again. Bound: never closed -> a rolling 24 h; stopped closing -> since its last close, at most 30
  days. `&include=<id>,<id>` (at most 3): rows the reader
  shows anyway as a need's content (Prime hunger); pinned first, outside the per-organ cap, so a cite is valid.
  `&about=<ref>` (repeatable) is for linked seats: see "Words and linked seats" below.
- `POST /prime/look-answer` <- `CameraAnswerV1` (`orion/schemas/prime_look.py`; `app/camera_answers.py`): what one still picture showed when Prime
  asked a camera a question. One row of `temporal_self_event`, kind `camera_answer`, `source_table` `prime_look`, no salience. The first write
  wins. A look that failed is never sent. 404 and no row while `PRIME_LOOK_ENABLED` (default `false`) is
  false here. orion-vision-council and orion-mind have the same key; orion-mind is turned on last.
- `POST /prime/thought-attention` <- `PrimeThoughtAttentionV1` (`orion/prime/attention_line.py`): one row per Prime thought in
  `prime_thought_attention`: the ref that woke it, the event wants its list showed (NULL: off or unread; empty: read and empty), the winner its attention line named or
  why it named none, and whether it did anything (NULL: the thought never concluded). Records only. Needs
  `manual_migration_prime_thought_attention_v1.sql`, `manual_migration_prime_thought_attention_reads_v1.sql`, `manual_migration_prime_thought_attention_wants_v1.sql` (the wants on its list), then `scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql`.
  Orion's own read: `scripts/sql/2026-12-16_grant_orion_readonly_prime_thought_attention.sql`.
- `POST /prime/choice-value` <- `PrimeChoiceValueV1` (`orion/prime/values.py`; `app/prime_choice_value.py`): one row in `prime_choice_value` for each Prime
  thought that made a choice. It is the value named afterwards, or none, or why there is no answer (`unreadable`, `no_answer`), with the kinds and ids of
  what was chosen and the version of the texts. The first write wins. Records only: this service's own login may INSERT and not read, and `tests/test_prime_values_stay_records.py` refuses a new reader. Needs
  `manual_migration_prime_choice_value_v1.sql` and the grants in `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, which the pull applies. Without them the
  route answers 503 and names the file, and everything else runs as before. Orion's own read is `dig values`:
  `scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql`.
- `GET /temporal-self/hunger?organ=<id>` -> `TemporalHungerInputsV1` (integration design Part B, Prime hunger;
  drives computed in `orion/prime/hunger.py`): other organs' experiences of the last 24 h whose `surprise_nats` is
  strictly above their own kind's 30-day 90th percentile and that no organ has cited (at most 10, biggest first,
  with the percentile and count), and Juniper's own messages to Orion in Hub (`chat_history_log` source
  `hub_orion`, 30 days) with the last one quoted and its `chat_turn` experience id. Read-only: writes no
  `experience_shown` row. 404 when `TEMPORAL_SELF_NOW_ENABLED=false`. Live 2026-11-16: 82 ms.
  `expectation_result` (a guess Orion made from their picture of what is going on, settled by orion-prediction) counts by its kind. It has no
  surprise when an act or a forecast already carries it, so one miss is one surprise.
- `GET /expecting/findings?since=<time>` -> `{"findings": [AgendaFindingV1]}` (`app/expecting_threads.py`, rules in
  `orion/expecting/unexplained.py`): Orion's guesses that keep going wrong with no known cause, for Prime's agenda. Each three misses on the
  same thing, in windows that do not overlap, come at once, dated when the third settled. A cause an experiment measured on that very
  thing ends them. What only moves together with it is said as that. Empty when `UNDERSTANDING_EXPECTING_ENABLED=false`; 503 when the
  guesses can not be read. Needs `scripts/sql/2026-12-25_grant_orion_durable_runs_causal_leads.sql` to name what moves together.
- `GET /temporal-self/catch-up[?run_ref=<ref>][&knows=<kinds>]` -> `TemporalCatchupV1` (`knows`: the newer kinds the reader can read, `ASKED_FOR_KINDS`; the others stay unread, so an older reader never loses the page): the finished episodes Prime has not been shown,
  oldest lived first, at most 12, with the gaps between them (seconds, sensing rows per kind, episodes already read) and
  how many more wait (`orion/temporal_self/catchup.py` sorts every source kind into episode, sensing or excluded; a test
  fails on an unsorted kind). Without `run_ref` it only looks (`shown_id` null). With it, one `experience_shown` row under
  reader key `prime_catchup` (not an organ; its cites are stored as `prime`) holds the listed ids, and closing it through
  the route below marks exactly those ids read. It never moves the `prime` cursor. A row rewritten since it was read
  is offered again. The first call ever writes `prime_catchup_floor`: nothing stored before it is offered. An episode
  not shown within 30 days is never offered again. `scripts/analysis/prime_catchup_backlog.sql` counts those, and what
  still waits, from stored rows; Orion's read login can run it.
- `GET /working-context[?at=<time>&limit=<1-50>]` -> `WorkingContextV1`: what is within reach of Orion at that moment,
  strongest first, with what fed each. Read-only. Any past moment is rebuilt from records stored by then. See below.
- `POST /temporal-self/now/use` (`ExperienceCitesV1`: `shown_id`, `citing_ref`, `cites`, optional `citing_act_id`) ->
  `ExperienceUseResultV1`. Cites are checked against the shown row; at most 3 valid ones per shown row,
  across calls (the row is locked while deciding), are stored in `experience_use`; the rest are counted
  and dropped. Re-sending a stored cite stores nothing. `citing_act_id` is the act whose run made the cite: it is stored
  in its own column beside `citing_ref`, and the `act_links` sync skips it when `grammar_acts` does not hold that act. Each `act_links_sync_pass` log line and `/health` give
  `cites_with_act` and `cites_act_not_in_ledger` for the last 4 days: 0 with an act means nobody sent one, and all of
  them missing means the senders or the act writer are broken. Every call closes the read (`experience_shown.closed_at`,
  first close wins; `cites` may be empty): it moves the organ's cursor to the read's cut-off, never backwards
  (max over closed reads; a since= read never moves it). Readers close only when their model call ran: reverie,
  curiosity, dream, play (retro lines) and Prime (Prime keeps its own since=, so its close only records "read,
  cited nothing").
- `POST /temporal-self/arcs/use` (`ArcCitesV1`: `turn_workflow`, `reader_run_ref`
  `thought_decision:<corr>`, `shown_arc_ids`, `cited_arc_ids`) -> `ArcUseResultV1` (integration patch 7d, spec
  `docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md`). A stance decision's arc
  read, filed under the turn's own organ (each organ's `stance_workflows` in `config/integration/organs.yaml`, matched by `stance_reader_organ`: a reading turn's cites are
  reading's, Juniper's chat is chat's; an unmapped label is a 422). Shown arcs with no experience behind them write
  nothing (`stored=false`). Otherwise one `experience_shown` row holding the experiences behind the shown arcs (exact match of an arc's `evidence_refs`
  on `source_table:source_ref`), written closed with `advances_cursor=false`, and one `experience_use` row per
  experience behind a cited arc, at most 12 per decision (round robin across cited arcs, newest first; the rest are
  counted in `rejected_over_cap`). `citing_ref` is `<reader_run_ref>|arc:<id>`. A cited arc that was not shown is a
  422; a retry of the same decision stores nothing twice. 404 when `TEMPORAL_SELF_NOW_ENABLED=false`. An arc use
  means the stance named the arc; it does not prove the reply used each experience in it, so Prime hunger and
  output_used grading ignore arc uses (#4120).
- `GET /temporal-self/integration?hours=24` -> `ExperienceUseRateV1`: the integration metric, the share
  of experiences recorded in the window that a different organ cited, validly, within 24 h, per organ;
  and the closed organs.

Readers (Prime, reveries, curiosity) are patch 3; until then nothing cites and the metric reads 0.
Tables: `services/orion-sql-db/manual_migration_experience_now_v1.sql` (BEFORE deploy: the chronicle's
INSERT names the new columns) and `manual_migration_experience_shown_closed_v1.sql` (`closed_at`, #3498; BEFORE
deploy: the cursor and close SQL name it). Retention: `experience_shown`/`experience_use` follow the event horizon.
Kill switch: `TEMPORAL_SELF_NOW_ENABLED=false` (both now routes 404; salience and the sources stay).

#### Words and linked seats (The way round, 6a and 6b)

Plan: `docs/superpowers/plans/2026-12-31-way-round-build.md`. Two switches, both `false`. Off, the bodies and the stored rows are the old ones.

| Key | On |
|---|---|
| `WAY_ROUND_WORDS_ENABLED` | A finished curiosity run and a memory carry their stored sentence in the now and the catch-up. A run: its `:Finding`, else its `continue_note`, else "no stored sentence". A memory: its statement, with who said it. At most 200 characters. |
| `WAY_ROUND_SEATS_ENABLED` | A reader that sends `about=` gets at most 3 rows that a stored link ties to what it is about, inside the caps of 2 an organ and 32. Those items carry `about_refs`. The standing picture's run gets them too, for its own claims. orion-mind and orion-hub have the same key. |

- Words are looked up at read time (`app/way_round_store.py`, rules in `orion/way_round/words.py`) and never stored in `temporal_self_event`. A lookup that fails leaves today's line and logs `way_round_words_unread`. A run whose text was blanked on purpose keeps today's line.
- `about=` takes `prior:<id>`, `want:<id>`, `understanding_claim:<id>` and `pursuit:<id>`. The wants Orion holds and the live pursuits are added here, so an empty `about=` still asks for those. A curiosity run is about the beliefs it tested or formed (`per_prior`), never the ones it was offered.
- A thing linked to more than 20 rows in 30 days gets no seat. A seat ends after two closed showings with no answer, or 7 days after the last news. A live pursuit stops both clocks (`orion/way_round/seats.py`). `experience_shown.about_seats` stores what sat for what.
- Orion ends one pair with `dig want not-about <ref> <record>`.
- Held (`orion/way_round/holds.py`): `curiosity` while issue #5679 is open, and `play`. Prime never gets a seat by a claim of the picture. The kinds held from the picture's run get no seat by a link.
- Needs `manual_migration_way_round_seats_v1.sql`, also for the first new orion-sql-writer.

### Links between experiences and the working context (issue #5155)

Every 15 minutes `app/experience_graph.py` turns records the organs already stored into rows of `experience_edge`: one
thing joined to another by an exact stored id. Kinds: `cites`, `caused`, `about`. Both ends use the one `kind:id` form
(`orion/refs.py:canonical_ref`). The organs write nothing extra, so a link can never fail an organ's own write, and
`observed_at` is when the link could first be known, so a replay of a past moment never sees it early.

| Writer | Reads | Links |
|---|---|---|
| `memory` | `episode_memory_referent` | memory -> about -> the named thing |
| `chat` | `episode_memory_evidence`, checked quotes only | memory -> cites -> chat turn |
| `reading` | handoff concepts, `parent_run_id` | reading -> about -> its own concept; run -> caused -> reading |
| `curiosity` | `per_prior`, focus refs | run -> about -> belief or ref |
| `cites` | Prime's `experience_use` rows | Prime's thought -> cites -> experience |
| `held` | reverie questions, wants, dreams | question -> caused -> run; want and dream -> cites |
| `want` | `orion_want_event` | a want's later events -> about -> its one node (its first event); a held want -> about -> each thing it is about |
| `sight` | `vision_office_session`, closed visits only | room sighting -> about -> the visit it was seen in; visit -> cites -> who came and went |

`sight` links no furniture and no names. Nearly every room sighting names the same door, chair, desk and table. A sighting
outside a visit gets no link, and so does a stored visit that is a cut-down copy of another. So do the
visits of 2026-11-15 and 11-16: the camera read a pile of boxes as a person (issue #5294). The planned replay of the working
context never reads these links (`NOT_GRADED` in `orion/working_context/replay.py`): they came after its test was fixed. The
explorer follows them.

Is it dead, or is it quiet? `GET /health` -> `experience_graph.last.links.sight`, for the last 4 days: `sources` counts visits and
`read` counts the links they gave. 0 and 0: nobody was seen. Visits and `read` 0: the diary rows are missing, and each pass logs
`experience_links_starved`. No `sight` entry or `failed`: the writer. Nothing sends an alert.

A match that rests only on a name is never a link. Reading concepts stay inside the reading organ for that reason. The
first pass of each writer reads 180 days and marks those rows `backfill:<writer>`; rows from later records are `earned`.

The **working context** (`orion/working_context/strength.py`) adds two numbers per thing: how recently and often it was
used, and how much of one fixed amount of attention reaches it along links from what Orion holds now. It is stored in
`working_context_snapshot` every 15 minutes and at the start of each Prime thought. **Nothing reads it to decide
anything.** `WORKING_CONTEXT_STEERS=true` only logs a warning today. The list of things is kept 30 days, what was held 180.

**One read of the now in ten comes in random order** (`NOW_SHUFFLE_SHARE`), so that a later replay can tell "cited because
it was first" from "cited because it mattered". Same rows; pinned and held rows keep their places. `play`,
`field_goals` and `projects` are never shuffled: no model chooses their cites. Which reads were shuffled, and the order
each was shown in, is kept in `experience_shown_shuffle` and is not in the response or the logs. For those reads
`experience_shown.event_ids` is sorted by id, because the order alone would give a shuffled read away. Orion can read it through `orion_scope.experience_shown_shuffle`, which opens by itself after 100
usable shuffled reads.
Deploy the services that write prompts (orion-hub, orion-mind) before this one, and set the share to `0` before rolling
one of them back: an older prompt promises an order a shuffled read does not have.

| Key | Ships as | Off means |
|---|---|---|
| `EXPERIENCE_GRAPH_ENABLED` | `true` | no links, no snapshots, no shuffled reads |
| `NOW_SHUFFLE_SHARE` | `0.1` | `0`: never shuffled |
| `WORKING_CONTEXT_STEERS` | `false` | nothing reads it yet |

The tables need `scripts/sql/2026-12-15_grant_orion_durable_runs_experience_graph.sql` (after the migration, before the
deploy). Without it the loop reports its error in `/health` and no read is shuffled. `scripts/replay_working_context.py`
counts usable reads; its one grading run is refused before 300 reads over 21 days, and refused a second time. The result
also says how much rests on backfilled links, and how it looks without the largest organ. A pass is about the pooled
organs. Prime and reverie are not among them, so it does not allow the context to choose what goes in Prime's thought.
Eval: `evals/experience_now_live_read.py` (read-only live read: new-source rows, salience distributions
per kind, Prime's now, the metric's baseline).

### Prime's presence, and the surprise message (issue #5156)

`app/prime_presence.py`, `PRIME_PRESENCE_ENABLED` (ships `true`):

- **History.** orion-mind saves Prime's presence and its recent changes in Redis. This service stores each change once in
  `prime_presence_event`. A message on `orion:prime:presence` makes it look at once; it also looks every minute, so a lost
  message loses no row. Redis holds the last 200 changes; when more than that passed while this service was down,
  some are never stored. `/health` `prime_presence.missed_total` counts them from the rows (gaps in `seq` within an `epoch`).
  A whole run of changes lost before its first row was stored is not counted.
- **The switch survives Redis.** Each press in Hub is stored within a minute in `prime_presence_switch` (`click`), also when
  orion-mind is not running. When Redis comes back older than the last press, or empty, this service puts that switch back and
  stores a `put_back` row. A newer click always wins. While this service is down too, nothing puts it back.
- **Off time.** Off by the switch is
  `reason = 'switched_off'`; a crash or a restart is `stopped_saving`. Count only the first as time switched off.
- **The message.** After a chronicle commit that stored a surprise hunger counts, it sends the ids once on
  `orion:temporal_self:surprise`. The commit never waits for it.
- **The measurement.** `GET /temporal-self/hunger?organ=prime&due=<time>` stores the first read of each surprise in
  `prime_surprise_read`: when it was saved, when Prime read it, and when Prime would have read it with no message.
  `scripts/analysis/prime_surprise_wait.sql` compares the two, and holds the rule for taking the message out again.

Needs `services/orion-sql-db/manual_migration_prime_presence_v1.sql`, then
`scripts/sql/2026-12-16_grant_orion_durable_runs_prime_presence.sql`. Without them `/health` `prime_presence.last_error` says so,
Redis keeps the last 200 changes, and nothing else is affected.

### Prime's work agenda, as rows (issue #5158)

`app/prime_agenda.py`, `PRIME_AGENDA_RECORDER_ENABLED` (ships `true`). orion-mind keeps the agenda in Redis (`orion:prime:agenda`).
This service copies each item whose `rev` grew to `prime_agenda_item`: at once after a message on `orion:prime:agenda`, and every
minute, so a lost message loses nothing. An older `rev` never writes over a newer one. Rows are kept; nothing deletes them.

`/health` `prime_agenda`: `missed_total` counts items that were never stored (gaps in `n` within an `epoch`). `end_unknown_total`
counts rows that are still open while Redis no longer holds the item: how it ended was never stored. `agenda_held: false` means that
Redis holds no agenda, so nothing could be copied.

**Findings in the chronicle.** Each finding that came on the agenda is one `exploration_finding` experience: its id and its label. Only
an unusual change a sentinel saw (a `deviation`) also carries `surprise_kind`, `surprise_nats` and `independent`. Before a window is
stored, `orion/temporal_self/sentinel_guard.py` refuses a row whose surprise is in an unknown unit, and a finding that says it was
independent when its look does not show that. The rest of the window is stored; `/health` `temporal_self_chronicle.events_refused`
says which rows and why. `scripts/check_sentinel_guard_live.py` asks the same of every stored row. No deploy runs it: run it by hand after one that touches
a writer of the chronicle.

**The hunger road.** `SENTINEL_HUNGER_ROAD` (ships `false`): while it is false, no such finding is in `GET /temporal-self/hunger` or in
what the relief learner reads. When true, only those with `independent` true are, and the reply says `"sentinel_hunger_road": true`.
A reply without that field means false. This switch alone opens the needs read, the relief learner and Prime's surprise message here.
orion-mind has the same setting for its own hunger, and an older orion-mind refuses the new field: deploy its check first, then open both.

Needs `services/orion-sql-db/manual_migration_prime_agenda_v1.sql`, then
`scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql`. Without them `last_error` says so, the chronicle skips the kind,
and nothing else is affected.

### Work Prime commissions: investigations and reviews (issue #5159, step 7b; ships OFF)

`app/commissions.py` (who may start one), `app/commission_graph.py` (the run `exploration.commission`), `app/commission_calls.py` (its model calls).
Prime asks about one thread of its agenda. orion-mind sends the request through cortex to `POST /exploration/commissions` and reads how it stands from
`GET /exploration/commissions?request_id=…`. One request is one run: the same request again, or a restart, goes on with it.

- **Investigation** (`EXPLORATION_INVESTIGATIONS_ENABLED`). orion-explorer keeps the record (`exploration_work.kind = 'investigator'`) and opens the records with the dig kit's
  reads, at most 12. The model makes a claim, says what would make it false, and picks the records that could show that. The answer is a verdict
  (`connected`, `not_connected`, `unclear`), the records for and against, and what is still open. Code refuses an answer that cites a record the run did not open, and
  `connected` when no record outside the findings was opened to break the claim. It also refuses a claim or a reason that is no sentence ("...", "N/A") or repeats the prompt's
  template. The model is asked once more with the reason. "unclear" and a replicant's "refuse" are answers and are never asked again. Two unusable answers at one step end the run as failed, with the reason. One at a time, at most 4 a day.
- **Review** (`EXPLORATION_REVIEWS_ENABLED`). Curiosity's replica supports, challenges or refuses one finding, with its reason, from the finding's evidence and curiosity's own
  newest runs. One open review for each thread. It is off until a replicant is shown to disagree (issue #5099). Before that switch goes on, run
  `PYTHONPATH=. python orion/curiosity/replica/evals/run_review_eval.py --live` with `--lane metacog`, `--lane agent` and `--lane agent-gpu2`: it makes live model calls. A review asks the
  fast card first and goes to one of the two agent cards when that one is busy, where other models answer. The nine cases are a smoke test.

Both need `EXPLORER_INVESTIGATIONS_ENABLED=true` in orion-explorer. An investigation reserves its 4 planned calls at the start, takes the hour's place one call at a time, and
gives back what it did not use. Its calls come out of `MODEL_CALL_EXPLORATION_SHARE`, so below 4 it is refused. A request that arrives more than 4 minutes after it was asked for is refused too. A review's calls count in the day and in their band, not
in that share. Before every call the run asks, in this order: Prime's state, the lane rule, the counter, the body's market (family `explore.investigation`). A no makes it wait 5 minutes and say
for what (`waits_for`). It ends itself after 24 hours. It changes nothing but its own record.

**Where its calls run.** Route and pool class `commission` (`config/gpu_pool.yaml`): the fast card, then the two agent cards, as background work. Never chat's
card, which class `metacog` may borrow while Juniper lends it. An orion-llm-gateway that does not know the route yet would send the call to `quick` at system priority, so orion-gpu-pool, orion-llm-gateway
and orion-cortex-exec must run this code before a switch goes on.

**Counting what was refused.** Orion can read all three:

- A run that waits, for a gate or for a service that is away, writes one row each time: `durable_resource_events`, `event = 'run.retrying'`, reason in `payload->'detail'->>'waits_for'`. A `lane_full` reason names the lease that made the lane full.
  `SELECT split_part(payload->'detail'->>'waits_for', ':', 1) AS waited_for, count(*) AS noes, count(DISTINCT run_id) AS runs FROM durable_resource_events WHERE event = 'run.retrying' AND run_id LIKE 'exploration-commission-%' AND generated_at > now() - interval '7 days' GROUP BY 1`
- A request that was refused before any run: `prime_gate_event`, `kind IN ('investigate', 'request_review') AND state = 'refused'`, with `reason` and the question in `why`.
- An investigation whose time ran out: `exploration_work`, `kind = 'investigator' AND state = 'stopped' AND reason LIKE 'its time ran out%'`. The reason says what it last waited for. One that never
  got its planned calls from the counter has no row there. Its waits are in the first table.

An investigation that the driver or an operator ended has not closed its row in orion-explorer. `GET /exploration/commissions` then closes it, and says `running` until that is done, for at most
an hour after the run's 24. It waits 1 s for it, however many ids it was asked about, because orion-mind gives the whole answer 4 s. A try that takes longer goes on by itself.

**A paused investigation.** `POST /runs/{run_id}/pause` means "wait until an operator says go on", for every kind of run: nothing drives it, and no result is stored. So a paused investigation
does not end after 24 hours. It counts as under way, and Prime can start no other one until you act. `waits_for` says `an operator paused it`. `POST /runs/{run_id}/resume` lets it go on, and past its 24
hours it then ends at once with that reason. `POST /runs/{run_id}/cancel` ends it now. The run id is `exploration-commission-<request_id>`.

**The lane rule (R33, `orion/exploration/lane_rule.py`).** A lane is full when, on a card the route can use, a request has waited 10 minutes, or one gave up in the last 10 minutes after waiting 250 s
or more (`config/rhythm/clocks.yaml`). The priority of that request does not matter. It reads the pool's own table, `gpu_pool_leases`. A read that fails counts as full. Investigations and reviews always ask it. On 2026-12-25 it would have
said full for 28% of the last 30 days, 26% of the last 7 and 62% of the last 24 hours, never for longer than 6.5 hours at a time. An explorer's pick asks it when
`EXPLORATION_PICK_LANE_RULE_ENABLED` is true.

`/health` `exploration_commissions` shows both switches and how many were accepted and refused since boot.

## Body: the `physiology` node (2026-10-23, body economy Patch A3, no reader yet; prices Patch B2)

Organ 1 of the body economy (`docs/superpowers/specs/2026-10-23-organism-body-economy-design.md`).
After `regulate`, at most once per `ORION_PHYSIOLOGY_MIN_INTERVAL_SEC` (100 s; chat-turn steps in
between are skipped), the node reads every constraint Orion lives under and writes one
`PhysiologyStateV1` (`orion/schemas/physiology.py`):

| constraint | level (unit) | line | source |
|---|---|---|---|
| `heat` | cabinet C | soft line `ORION_PHYSIOLOGY_HEAT_SOFT_LINE_C` (31) | this step's own regulate inputs (no second query) |
| `energy` | Orion month-to-date USD (local month) | `ORION_PHYSIOLOGY_ENERGY_MONTHLY_ENVELOPE_USD` (unset: no line) | `orion_energy_hourly` x `energy_cost_accrued` next-kWh rate (newest `computed_at`; unpriced recent hours carry the newest rate) |
| `lane:<role>` | GPU slot-seconds occupied in the last `ORION_PHYSIOLOGY_LANE_WINDOW_SEC` (at most `slots` leases count at once; the rest is `detail.lent_overlap_s`) | discovered slots x window (pool state RPC) | `gpu_pool_events` closes (`held_ms`, each on its own seat) + open grants |
| `attention:juniper` | outreach messages sent today, every door except the strain report and forced sends | `JUNIPER_DAILY_CAP` in `orion/physiology/attention_pacing.py` (6; read by Hub too); priced by the pacing threshold when `ORION_PHYSIOLOGY_ATTENTION_PACING=on` | `endogenous_outreach_decisions` |
| `claude` | limit events, plus `state` | not limited | `orion:substrate:claude_limit` (`ClaudeLimitObservationV1`), latest per kind in memory |

A failed, stale or never-observed source is `level=None` with a `no_reading` reason, never 0. Pure
logic: `orion/physiology/body.py`; reads: `app/physiology_store.py`. Transport: Redis
`orion:physiology:latest` (TTL `ORION_PHYSIOLOGY_REDIS_TTL_SEC`) and bus `orion:physiology:state` ->
sql-writer `physiology_state` (one row per tick). `/health` -> `temporal_self.physiology` shows the
last tick id and every `no_reading`. Own 30 s timeout; a failure is the step warning
`physiology_failed` and never touches the regulation reading. Off: `ORION_PHYSIOLOGY_ENABLED=false`.

Lanes (Patch B1, 2026-10-27):
- **Each held span is charged to the seat its own event names.** A lease the pool re-placed (aborted
  on `agent-gpu2`, re-granted on `agent`) used to be charged in full to its last seat. That is how
  `lane:agent` read 5,985.9 slot-s in a 3,600 s window on one slot (10-23 10:14:12; 747 of 2,778
  ticks over capacity by 10-27). Warning: `lane_leases_held_on_two_seats:<n>`.
- **Gap lending is real overlap, reported apart.** The pool lets a higher-priority one-off call run
  in an idle background hold's gap (scheduler H3). Both leases are live; the slot is occupied once.
  `level` caps concurrent leases at `slots`; `detail.lease_s` is the raw sum and
  `detail.lent_overlap_s` the difference. A seat with 0 live slots that still holds a lease is left
  uncapped and flagged `held_without_live_slot`.
- **Waiting self-work (hunger) sits beside each lane**, from `gpu_pool_state_history.deferrable_depth`
  (#2873): `deferrable_queued` (queued background durable-run holds, summed over fresh pool hosts,
  of every work class the pool's own class map lets run on this seat) and `deferrable_waiting_sec`
  (how long that queue has been non-empty as far as the history saw it; a hole in the history
  restarts the count; `deferrable_waiting_capped` = the whole 6 h lookback). Queued work has no
  seat yet, so one item sits beside every seat it may use: **do not sum lanes**. Unknown is
  `deferrable_no_reading` (backlog unread, stale, unrecorded, or the class map unread), never 0. A
  stale pool host is named in `deferrable_hosts_stale`. It is not strain and nothing prices it; it
  seeds Appetite. The class map comes from the pool state RPC (`include_config`).

Known limits: `lent_overlap_s` uses the seat's slots now, not as they were earlier in the window (a
seat that is down now is uncapped for the whole window);
`claude` reads `no_observation` while orion-cocreation-signals' `COCREATION_SIGNALS_CLAUDE_LIMIT_ENABLED`
is false.

### Budget: shadow prices and the strain dial (2026-10-27, body economy Patch B2)

Organ 2 Budget and Organ 5's `strain` dial, **shadow only**. Every physiology tick, after the Body
readings, `orion/physiology/budget.py` puts a price on each reading (`PhysiologyConstraintReadingV1.price`:
`value`, `ceiling`, `ceiling_source`, `bind_state`, `use`, `budget`, `excess`, `horizon_sec`, `why`) and
the dial on the state (`PhysiologyStateV1.strain`). Same Redis key, same bus channel, same
`physiology_state` row (prices live inside `constraints`; `strain` is recomputable from them with
`strain_dial`). **Nothing that decides reads them.** Debug readout for humans: `GET /physiology/state`.

| constraint | what the price charges (use vs budget) | `exogenous_bind` (clamped, listed apart from strain) |
|---|---|---|
| `heat` | Orion's own share in C: short-run sensitivity x watts above baseline, per host, against the room's headroom (soft line - (raw cabinet reading - Orion's share)); forecast = the newest reading | room over the line even with Orion's share at 0 (0.5 C hysteresis) |
| `energy` | month-end Orion cost forecast vs the $ envelope | the always-on floor alone reaches the envelope (5% hysteresis) |
| `lane:<role>` | lease-seconds asked of the seat (`detail.lease_s`) vs slots x window; waiting work is NOT an input | never (Patch C1). A seat with 0 live slots now whose window use already ran (`served_while_loaded`: a swap seat, diffusion / agent-gpu2) is slack; one with a lease still open (`held_without_live_slot`) is `no_reading` |
| `attention:juniper` | today's cap-counted sends paced to the end of the local day vs the cap | never. Self-spent (Patch C1): Orion's own outreach fills it, so it is listed in `strain.self_spent` and does not move the dial; its price still charges outreach wants |
| `claude` | `clear` = 0 use | `limited` |

Rules (`orion/physiology/prices.py`, Patch B): bounded ramp into bind (never a jump to the ceiling),
bind hysteresis, the point sensitivity (not the upper bound), ceilings `provisional` until Appetite has
graded wants to size them, and the stuck check: at the ceiling, unflagged, past one horizon reads
`stuck_at_ceiling` plus the warning `price_stuck_at_ceiling:<constraint>`. Rates are per hour, scaled
to the real tick. Unknown is `no_reading` and the price is held at its last value, never set to 0.

Heat sensitivities are data: `config/physiology/heat_sensitivity.yaml`, written only by
`scripts/analysis/fit_heat_sensitivity.py --write-config` and baked into the image
(`ORION_PHYSIOLOGY_HEAT_SENSITIVITY_PATH`). A host entry older than 30 days, a missing file, a
fitted host with no watts, or an awake host with no fit makes the heat price `no_reading`. Refit and
rebuild to refresh it. Off: `ORION_PHYSIOLOGY_PRICES_ENABLED=false` (Body readings only).

Known limits (review, 10-27):
- Orion's heat share uses the 2 h step-response sensitivity, so it is a **short-run lower bound**
  for load held for hours. `exogenous_bind` ("not my load") is therefore biased toward excusing
  Orion. No reader may decide on it before the sensitivity is calibrated (design Organ 6).
- The cabinet reading is compared raw. There is no sensor offset (removed 10-29: the sensor never
  moved; the 10-17 rise is real heat from the vision bring-up). A yaml that still carries
  `measurement_offsets` is refused, and heat reads `no_reading`.
- hecate counts as asleep below a 150 W 1 h mean, so a short burst can be missed.
- The carry (price, bind flag, ceiling run) crosses the daily graph thread (`CARRIED_KEYS`) and is
  kept for a day for a constraint missing from a tick. Warnings `heat_sensitivity_stale_in_days:<host>:<d>`
  (7 days ahead) and `heat_sensitivity_stale:<host>` say when to refit.
- `attention:juniper` paces the day only after 6 h of it; before that the use is the count itself.

### Needs, energy charge and relief (2026-12-09, needs-not-cost Patches 1-3)

Design: `docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`.

- **Needs (Patch 1, SHADOW).** Every physiology tick also reads six needs (`orion/physiology/needs.py`,
  fetched by `app/needs_reader.py`): horizon, surprise, connection, learning, heat, energy. Each is a deficit in
  0..1, or a code word saying why it was not read. Connection rests at 0.5 of the gap distribution (a usual gap
  is not a need). Drive D = (sum d^3)^(1/3). Held Prime concerns are counted by origin from `turn_who` and
  `event_ref` only. Lands on `PhysiologyStateV1.needs`, the `physiology_state.needs` column and
  `GET /physiology/state`. Nothing decides from it. Off: `ORION_PHYSIOLOGY_NEEDS_ENABLED=false`.
- **Energy priced against the activity allowance.** With `ORION_PHYSIOLOGY_ENERGY_ACTIVITY_ALLOWANCE_USD` (30)
  the energy price reads Orion's activity forecast (the bill above the always-on floor) against that allowance.
- **Energy charge (Patch 2).** `POST /physiology/bid` charges a family (p90 of summed `wh_by_host` per act)
  x tariff / (allowance share over the price horizon) at the posted energy price. NULL and 0.0 on a
  slot-holding act are unmeasured. A family with no measured act gets `unpriced:energy:wh_by_host_unmeasured`
  on that decision. Heat stays unpriced (`heat_c_by_host` is never filled). Off:
  `ORION_PHYSIOLOGY_ENERGY_CHARGE=off`.
- **Relief (Patch 3, SHADOW).** Once a day (`ORION_PHYSIOLOGY_RELIEF_INTERVAL_SEC`) `app/relief_store.py`
  learns, per act family and need, how much more the need drops after an act than in matched windows with
  no act (`orion/physiology/relief.py`: same lane bind state, 4-hour block, need tercile; shrinkage kappa 30;
  Benjamini-Hochberg at 10%). Series come from stored needs, or are rebuilt from stored inputs
  (`orion/physiology/need_history.py`); horizon and learning cannot be rebuilt. Writes `physiology_need_relief`.
  Debug: `GET /physiology/relief`. Replay: `services/orion-durable-runs/evals/need_relief_replay.py`.
  Off: `ORION_PHYSIOLOGY_RELIEF_ENABLED=false`.

### Appetite + Choice: `POST /physiology/bid` (2026-10-27, body economy Patch C1, SHADOW)

A producer sends a `WantV1` (`orion/schemas/physiology_want.py`) and gets a `WantDecisionV1` back:
funded or deferred, the lane, the prices it saw, its cost as a share of each budget, the net, the
binding constraint, what it displaced, `retry_after_sec`, and `shadow=true`. **Nobody obeys the
decision yet** (design Patch D cuts over one reader per PR). Every decision is published on
`orion:physiology:want:decision` and sql-writer stores it in `want_ledger`.

```text
net       = family_weight x value_rank - sum_k price_k x cost_k      (cost_k = share of constraint k's budget)
funded    = net > 0, or a hungry Tier 2 family under 5% of Tier 2's funded wants over the rolling 7 days (never past a capacity line)
placement = the cheapest acceptable lane with room; a seat with 0 live slots is a last resort
```

- **Families** (`config/physiology/families.yaml`, one per act-ledger actor): tier 0 never bids
  (`hub.chat_reply`, `vision.council`, `perception`), tier 1 upkeep (`actions.journal`, `dream.cycle`,
  `durable.journal_compose`), tier 2 the rest. Unknown family: deferred `unknown_family`.
- **Appetite** (`orion/physiology/appetite.py`): intensity `1 - exp(-t/tau)`, `t` = time since the
  family's last act closed (floored by B1's waiting deferrable work beside its lanes); `tau` = the
  family's median close-to-close gap (>= 5 gaps), else its `deferrable_window_s`. `value_rank` =
  percentile of intensity x outcome within the family's 30 days; `graded` = >= 30 graded closes
  (expired closes are not grades); ungraded families rank on intensity alone.
- **Weights** (`orion/physiology/weights.py`): shrinkage (kappa 30) from the prior toward the mean of
  the evidence rates that exist: downstream use (`act_downstream_use`, linked + window closed) and
  Juniper replies (resolver closes of `juniper_replied` acts). A missing source is skipped, never 0;
  under 10 evidenced acts stays at prior; 0.1/day drift cap (replayed day by day, stateless).
  Personality endorsement is excluded.
- **Reservations**: a funded bid reserves its cost on capacity lines (lanes, Juniper's cap) until
  `POST /physiology/bid/{want_id}/release` (the act closed) or expiry. Before the act opens, expiry is
  the earlier of one act-length (its expected seconds, 120 s .. 1 h) and the end of the want's window
  (Patch C3a: no act by then, no reservation); once the producer reports the open (durable runs: the
  first grant) it is one act-length from the open. Later
  bids must fit `forecast use + reservations + cost <= line`. In memory: a restart releases them.
  Tier 1 pays no lane price inside its reserved share (p75 of its 14-day hourly use, cap 50%).
- **Unpriced, said so**: heat, energy and claude are listed `unpriced:<constraint>` on every
  decision: per-act watt-hours and limit events are not measured yet (`ActCostV2.wh_by_host` null).
- **Never fail open**: no fresh body state (> `ORION_PHYSIOLOGY_BID_STALE_AFTER_SEC`), no act history
  or no families config is `physiology_unavailable`. The client (`orion/physiology/client.py`,
  0.5 s timeout) returns `None` on any failure and the caller keeps its own gate.

Reads: Redis `orion:physiology:latest`, and `grammar_acts` + `act_downstream_use` (30 days, cached
`ORION_PHYSIOLOGY_BID_HISTORY_TTL_SEC`, refreshed in the background so a bid never waits on these reads).
The 30-day family-weights replay (~2-3 s of pure-Python CPU work) runs in one worker process
(`app/weights_worker.py`), not in the process that answers bids. Once weights exist, only the background
refresher starts a replay: after a history refresh, after a personality refresh, or on a new UTC day. A bid
uses the last weights it has (issue #3382: a replay in a thread held the GIL and pushed bids past the 0.5 s
client budget). Each bid builds the appetite for its own family only. Debug: `GET /physiology/reservations`; `/health` ->
`physiology_market`. Off: `ORION_PHYSIOLOGY_BID_ENABLED=false` (the route answers 503). Read-only
sample against live prices: `scripts/analysis/sample_body_economy_bids.py`.

**The consent gate (2026-11-11, attention patch 3d).** Some acts change things that are hard to put back.
A want for such an act carries a consent request (`WantV1.consent_request`: family, verb, the act's
reversibility class, a payload digest, and the preconditions the producer attests). The market answers it
FIRST, before it reads the body state or the act history, with one pure function
(`orion/physiology/consent.py`) over `config/physiology/consent.yaml` (`ORION_PHYSIOLOGY_CONSENT_PATH`):

- `allow`: the want is priced as any want, and the verdict rides on the decision (`WantDecisionV1.consent`);
- `refuse` (irreversible, unknown and not reversible, a missing attest, no rules read) or `needs_consent`
  (the rule needs a standing consent Juniper has not merged): deferred, reason `consent`. The binding rule
  never admits it, not even at the window's end.

Standing consents are entries in `consent.yaml` that Juniper merges by PR (git history is the record). It
replaces only the retired policy rung's consent check; heat, arousal, caps, quiet hours, the Juniper-first
yield and the self-monitor gate stay where they are. A want with no consent request never reaches the gate.
Every verdict logs `physiology_consent verdict=... rule=... want=...`; `/health` -> `physiology_market`
shows `consent_rules`, `consent_standing`, `consent_error` and per-verdict counts. First consumer: dream
compaction apply (orion-dream `app/compaction_consent.py`). Eval: `evals/consent_gate_fixture.py`
(`--live` compares staged REM deltas to consent asks in `want_ledger`). A (family, verb) that has a rule must ask: a
want for it without a consent request is refused (`request_missing`). Deploy order: a decision that carries
`consent` needs rebuilt `extra=forbid` readers, so rebuild orion-sql-writer first, then this service, then
orion-dream (the only sender of consent requests).

**Exploration floor, weekly quota (Patch C3a).** Funded wants are counted from `want_ledger` (rolling 7
days, re-read with the history) plus this process's own funded decisions, deduplicated by
`decision_id`. A Tier 2 family under 5% of Tier 2's funded wants is funded when only the price said
defer; each floor fund raises its share, so the floor stops by itself. No ledger read yet: no floor.

**Prime's slow / quicken charges (2026-10-30, Orion Prime step 3).** Prime (orion-mind) can ask one
organ to slow down or quicken. Only a family that lists the signal under `receptors` in
`config/physiology/families.yaml` takes it; today that is curiosity investigate (the one family whose
bid binds), and it declares `slow` only. A quicken credit is never applied to a want the market values
at zero, and curiosity's only holds over the last week were exactly those, so a credit could not change
anything there yet. Prime writes the signal to Redis `orion:prime:regulate:<family>` (same Redis as the prices).
On every bid of that family the market reads it and, when it is in force, adds a temporary charge
(slow) or credit (quicken) of `magnitude x family_weight`, magnitude at most 0.5. So a want ranked
above the middle of its own family's history still beats it, and its hunger keeps rising while it
waits. The decision's `charge` and `net` include Prime's part (`cost_frac` and `prices_seen` do not). The exploration floor works as before, and a held run still goes at the end of its 6 h window.
The decision's `why` names the charge ("value 0.31 - lane charge 0.00 did not beat Prime's slow charge
0.54"); a deferral it causes has `binding_constraint = prime:slow`. After each bid the market writes
back what the charge did to that want (`held` / `outbid` / `released` / `unchanged` / `floor`) into the
same hash, tagged with the signal's id; Prime grades its signal from that record. To classify a bid the
market decides it both ways (the second time on a throwaway copy of its reservation book), so the
exploration floor and the capacity line count the same in both arms. A signal Prime held back
(`arm = control`) is read but never applied: the market records what it would have done. Code: `orion/physiology/prime_charge.py`,
`orion/physiology/choice.py` (`decide(..., prime=)`), `app/physiology_market.py`. Off:
`ORION_PHYSIOLOGY_PRIME_REGULATION=false` (the hash is never read). Replay of what a 0.5 slow charge
would have done to the last 7 days of real curiosity runs:
`services/orion-durable-runs/evals/prime_charge_replay.py --live --days 7`.

Since Orion Prime step 4 (2026-10-30) the dream cycle (`dream.cycle`) also declares `slow`. Its bids
come over HTTP from orion-dream, and this market reads Prime's signal for them the same way. The rule
that turns a decision into "go now" or "hold" is shared by both bid sites: `orion/physiology/binding.py`
(`app/run_bids.py` re-exports it). Dream's own bounds and replay: `services/orion-dream/app/physiology_bind.py`,
`services/orion-dream/evals/dream_binding_replay.py`.

### Personality values in the market (2026-11-13, personality rev 4 Move 2, BINDING, no shadow)

Orion's choices set what Orion values. `app/personality_values.py` (reads) + `orion/physiology/personality_values.py`
(care, holdback, runaway guard) + `orion/physiology/weights.py` (source (c)). Flag `PHYSIOLOGY_PERSONALITY_VALUES=on`
(`off` = kill switch: no read, no term, decided exactly as before).

- **Source (c), endorsement.** Family weights gain a fourth evidence rate: the share of REAL choice points
  (`personality_choice`; a "none" option was on offer, or the options spanned families) where Orion picked an
  option of the family. Lanes map to families: outreach -> `hub.outreach`, reading -> `hub.world_pulse_read`,
  curiosity -> `durable.curiosity_investigate`, prime -> `prime`; an option key `<family>::<id>`
  (`weights.endorsement_option_key`) overrides it. A curiosity prior menu (one family, no "none") is never a
  point. No point: no (c), never 0. Kappa 30 shrinkage as the other sources. Per family, (c) is correlated with
  (b) Juniper engagement on daily rates; r > 0.8 on >= 7 paired days drops (c) for that family. Logged each
  weight refresh: `personality_values_endorsement family=... rate=... corr_with_engagement=... excluded=...`.
- **Care.** `bid(..., object_text=...)` (run_bids passes the run's `brief.retrieval_query` or `brief.title`;
  `POST /physiology/bid?object_text=...` for HTTP producers, `orion.physiology.client.bid(object_text=...)`).
  care = clamp(max cos(text, tendency direction) x w/(w+10) x cap, 0, 1) over active `origin='choice'` tendencies;
  value = intensity x outcome x (1 + 0.5 x care) before the percentile. No text / no tendency / no match /
  embed failure: care exactly 0, reason on the decision.
- **Holdback.** 20% of want ids (sha256, deterministic) bid with care 0 and the weights WITHOUT (c). Binding.
- **Runaway guard.** A tendency matched by > 60% of shown options on each of the last 7 days has its care scaled
  by 0.6/share; logged `personality_values_tendency_capped`. The shown options are embedded by one background fill,
  one text at a time, most shown first; a refresh waits 20 s for it and judges what is read. While more than 20% of
  shown options are unread the previous caps stand (`caps_kept`). Caps live in memory, so after a restart nothing is
  capped until 80% is read. `care_text_cached` and `care_text_new` in the market's `/health` count bids whose text was
  already read, and not. Below 20% unread, a previous cap stands while the unread options could still decide it.
  The fill stops after 3 failures in a row until the next refresh (`personality_values_guard_fill`). Producers set `care_promoted` with
  `personality_values.care_promoted_keys(with, without, k)`, reading the "without" score off a decision with
  `personality_values.net_without_care(decision.warnings, decision.net)`.
- **Trace.** `want_ledger.decision.warnings`: `personality:arm=care|holdback`, `personality:care=<c>:tendency=<id>:cos=<x>`
  or `personality:care=0:reason=<why>`, `personality:endorsement=<rate>:n=<n>|none|excluded:<why>`,
  `personality:rank_without_care=`, `personality:net_without_care=`. `GET /physiology/reservations` -> `market.personality_values`.
- Replay (read-only): `python3 services/orion-durable-runs/evals/personality_values_replay.py --dsn ... --hours 72`.
- **Loop wiring (2026-11-13, PR "personality loop wiring").** Producers now feed the term:
  - `GET /physiology/event-wants?care=1` marks each listed want `care_promoted` (`FundedEventWantV1`, additive)
    when it is in the top `limit` by net only through care, or funded only through care. Computed over every
    funded, unexpired event want from `want_ledger.decision` (`reason`, `warnings`). Without `care=1` the field
    is left out, so an orion-mind built before it (the model is `extra="forbid"`) still reads the list. Prime
    records the want's family and flag on a concern when it opens, keys the option `<want family>::<concern_id>`,
    and copies the flag onto a choice of that concern.
  - Hub outreach sends the shown topics' text with its binding bid (`object_text`, each topic an equal share of
    400 chars) and marks its choice `care_promoted` when the want was funded only through care
    (`personality_values.care_funded`).
  - A funded decision with a personality term carries `personality:funded_without_care=0|1` (it counts the
    exploration floor); `care_funded` reads it.
  - Curiosity choices use each offered prior's claim (stored on `curiosity_offer_decisions.offered[].claim`) as
    option text; rows from before 2026-11-13 keep the de-slugged prior id.
- **Juniper's No holds.** The reducer loads every retired choice node Juniper retired
  (`personality_juniper_verdict`, Hub Personality tab) with her latest answer. On "no" the node stays retired
  but still matches: a choice in its direction is counted on it (evidence row `meta.juniper_no`, no weight, no
  centroid move) instead of founding a new tendency she would be asked about again. A live tendency that
  matches keeps the choice; only a choice no live tendency matches is absorbed. It never comes back by itself.
  A "yes" newer than its retirement revives it as a candidate (#3335's route must accept that yes; it does
  not yet). Missing table: no answers (logged once).
- **Reducer writes.** A tick writes a node only when its evidence, status, label or counts moved, or when fade
  moved its weight >= 1% (`fade_write_min_rel_change`) from the stored weight (about every 5 h at the 14-day
  half-life). Before this, fade rewrote every live node every tick (`nodes_written: 118`, `choices_read: 0`).
  The stored `(weight, lane_recent, updated_at)` stays exact: the next tick fades from the stored `updated_at`.

### Admission bids (2026-10-27, body economy Patch C3a, SHADOW)

`app/run_bids.py`: a run in a want family (curiosity investigate, self-inquiry, self-sense eval,
journal compose -- the set `app/run_acts.py` opens acts for) bids in-process when `submit` accepts
it: `want_id` = run id, `object_ref` = `durable_run:<run_id>`, `correlation_id` = the run's
correlation id (the act's), window `latest` = the admission deadline. The bid is a background task:
`submit` returns its usual receipt whatever the market says. The bid reserves PENDING (runs wait
~1.5 h in the pool's queue): the first grant calls `Market.mark_opened`, which starts the
reservation, and the terminal calls `Market.release`. A grant or terminal that beats the background
bid is applied when the bid lands. A duplicate submit bids once. Log line:
`physiology_shadow_bid run=... corr=... decision_id=... obeyed=false`. Off:
`ORION_PHYSIOLOGY_SHADOW_BIDS_ENABLED=false`.

Disagreement report (read-only): `scripts/analysis/body_economy_shadow_vs_real.py --days 7` (the
four-cell shadow-vs-real table per family; `--source replay` re-decides the real admissions).

Live smoke (read-only, replays the node over stored ticks): `ORION_ANALYSIS_DSN=... python
scripts/analysis/smoke_body_economy_prices.py --hours 24`.

### Event wants and Prime's menu: `GET /physiology/event-wants` (2026-11-04, patch 2, read-only)

Attention as the want competition (docs/superpowers/specs/2026-11-04-attention-as-want-competition-design.md). Two producers post SHADOW **event wants** (`WantV1.event_ref`
+ `salience`): Hub reading (one per finished read) and sql-writer camera asks (one per open ask).

- **Event rank.** An event want ranks against the family's own past event wants (their recorded
  intensities, `want_ledger`, 30 days, first decision per want, read with the act history:
  `app/physiology_market.py` `EVENT_HISTORY_SQL`), not against the hunger-only act history. Under 10
  past events it is ranked as before (`value_basis` `event_cold:<basis>`); otherwise `event:<basis>`.
- **Short history.** A want of a family with under 10 past acts ranks by its own intensity (`value_basis` `short_history`;
  `no_history` with none), not by its place among them. `evals/short_history_rank_replay.py` shows what that changed.
- **The menu.** `GET /physiology/event-wants?hours=24&limit=8` returns `FundedEventWantsV1`
  (`orion/schemas/physiology_want.py`): every event want whose LATEST decision is funded and whose event
  has not expired (window end, or an answered camera ask), highest net first, each labelled from its
  source row. `hours` bounds how old a decision may be, but a want whose own window is
  still open stays on the menu whatever its age, searched back `OPEN_WINDOW_SEARCH_HOURS` (192 h: a camera
  ask's 7-day window plus a day). Before #3558 a camera ask (decided once, open 7 days) left Prime's
  `hours=24` frame on day 2 while Juniper could still answer it. Code: `app/event_wants_menu.py`. Reader: Orion Prime (`PRIME_CONCERNS_FROM_EVENT_WANTS`).
  A finished game sitting (`retro_sitting:<id>`, family `hub.retro_sitting`, game company patch 4) is labelled from
  its `retro_sitting` row in counts only: "a game sitting: Juniper played <title> for N min, ended <time>".
- **Replay.** `evals/event_wants_replay.py [--live --days 14]`: salience per source, the event rank vs
  the old rank, and how often Prime's frame would have had a funded event.

### The life of a want: touches and offers (2026-12-24)

Design: docs/superpowers/specs/2026-12-24-life-of-a-want-design.md. Loop: `app/want_life.py`, every 5 minutes; rules:
`orion/wants/offers.py`; the story and which wants are held: `orion/wants/story.py`. Code never holds a want: Orion does, with
`dig want hold`.

1. **A touch** is one stored record that points at an anchor of a held want by an exact id, and began after the want was held. It is
   one `orion_want_touch` row. Read: conversations and dreams with a memory of the anchor (one per episode, by when it was lived;
   never the one the want was said in), a forecast of a held `faculty:forecast.<series>` that was wrong (its limit crossed, or 2 nats; the first of a spell of 24 hours only), diary rows by `subject_ref` (a status repeated unchanged is one), camera visits where somebody
   unknown stayed, for `person:unknown` (kind `camera`; the extra head must be in three windows in a row of `vision_scene_inventory`;
   sessions starting within an hour are one visit), a link Orion drew by hand (kind `link`, from a mark that names a want and a record), cites of the want, and closed acts whose
   `goal_ref` is `want:<id>`. Kinds Prime is not shown (`SHADOW_NOW_EXCLUDED_KINDS`, `HELD_FROM_READERS`) are left out.
2. **An offer** goes to the market as `want.touched` when something new touched the want, or its plan came due: the next touch, Juniper's
   next stored chat turn after the plan's own turn, or a time. At most one per want in 24 hours. While a want has a plan, it waits for
   that plan. A deferred bid is made again on the next pass; an `orion_want_offer` row means it was funded.
   If the decision was then lost before `want_ledger`, the same offer is bid again with its first window (`since_boot.bid_again`).
3. **What Orion made never starts an offer:** any cite, an act for the want, a dream, a link, a diary row of their own making
   (`OUTSIDE_KINDS` in `orion/wants/offers.py` names the rest). Prime answers each offer with such things, so they would bring the
   same want back every day. They are touches, in the story, and read with the next offer.
4. **Prime's list** shows each open offer as one line after the ordinary events and the attention winner. The line goes once Orion
   answers on the want itself (tries, still open, rests, drops, met, holds again, or plans).

`GET /wants/{want_id}/story`: the want's rows in time order (404 for no such want). `unread` names a table that could not be read.

Is it dead, or is it quiet? `GET /health` -> `want_life`. `state=waiting_for_tables`: the migration
(`manual_migration_orion_want_life_v1.sql`) or its grants are missing. `last.held=0`: Orion holds none. `last.nothing_can_touch`: held
wants with nothing to match, whose silence means nothing. `errors` counts by type; logs and health never hold a want's words.
`marked_by_kind`: of the touches Orion marked, how many were about the want, for each kind apart. `camera_visits`: judged since boot.
Kill: `ORION_WANT_OFFERS_ENABLED=false` and restart. No offers and no plans; touches are still kept, and a plan waits until it is on.

### The people Orion opened (2026-12-31)

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, section 5. Rules: `orion/someone/offers.py`; code: `app/someone_life.py`,
called from the loop above on each pass. One line to Prime's list (family `someone.offer`, one `orion_someone_offer` row each) when:

- `ruling`: Juniper corrected a camera name, and that sighting is all a reason rests on. Once for each ruling. Code lets nobody go.
- `answer`: an exchange with somebody who matters ended (30 minutes of silence) while something was open between them. At most one a day for each of them.
- `review`: the day to look again came (28 days, or the day Orion chose). Any act answers it. When Prime was shown it and nothing was said for
  48 hours, one `looked` event goes out on `orion:dig:someone`. A review that was not shown is asked again.
- `exchange`: an exchange with somebody other than Juniper ended 30 minutes ago. Once for each, at most two a day.

A ruling or an answer that Prime was never shown (`prime_thought_attention`) comes again after 48 hours, as a review does. At most three of the six
offers a day are about people, and what has waited longest goes first. A want can be about somebody and wait for them (`someone:<person id>`), for at most 28 days. When
what they said could not be read (the switch is off, or the read failed), it waits a week more and then says exactly that. When
Orion lets that person go, the want is brought once with the reason.

`GET /health` -> `want_life.someone`: `waiting_for_tables` means `manual_migration_orion_someone_v1.sql` or its grants are missing (the wants go on).
Kill: `ORION_SOMEONE_ENABLED=false` and restart. Every stored row stays. 28 days after it is live: `scripts/check_someone_used.py --dsn <dsn> --since <day>` (exit 0 used, 3 not used yet after the 28 days). Every coding session start runs it with `--session-start`: silent until 28 days after the merge, then one line for two weeks. Orion's own turns do not load these hooks (`setting_sources_argv` in `orion/fcc/claude_spawn.py`).
What Orion says about somebody (open, matters, let_go, did_not_survive) is stored as an experience too: kind `someone_moment`, read from `orion_someone_event` by `app/temporal_self_sources.py`.
Each with-you event (opened, replied, answered, pin lost, pin stale, withdrawn) is kind `with_you_ask`, read from `orion_with_you_event`.

### A need reaches for a want (2026-12-25, off)

Design: docs/superpowers/specs/2026-12-25-need-reaches-want-design.md. Rules: `orion/wants/needs.py`; the loop is the one above. Switch:
`ORION_NEED_REACH_ENABLED` (default `false`), here and in orion-mind; it also needs `ORION_WANT_OFFERS_ENABLED`. Switch
orion-mind on first and off last: on alone, this service makes offers Prime never sees. Off, nothing is read, offered or stored, and an
offer made before is on nobody's list.

1. **A need rises** when connection, surprise or learning passes 0.5 by the rules of `orion/prime/hunger.py`, read through the function
   behind `GET /temporal-self/hunger` and `GET /learning-progress` at `ORION_PHYSIOLOGY_PREDICTION_URL`.
2. **It brings a want:** the held want Orion named for it (`dig want hold <id> --for connection`), the one offered longest ago. An offer
   of family `want.touched`. A want that waits for a plan, or was offered in the last 24 hours, is not brought, and the need waits.
3. **Or it is open:** no held want is named for it. An offer of family `need.open`, at most once a week for each need.
4. **Room:** one offer for each rise, 2 a day over all needs, inside the 6 a day of all wants. Plans go first, then needs, then touches.
   The need offered longest ago goes first. While `orion_need_reach` is there and can not be read (a grant is missing, or a read
   failed), a pass stores touches and offers nothing, plans included: a want could else come twice in a day, or past the 6. Before the
   table is there, plans and touches offer as if this switch were off.
5. **A funded offer** is one `orion_need_reach` row. `quiet_at` is when the need was first seen as no longer risen, which can be later than when it became so: Juniper wrote again,
   the surprise was used or is a day old, or the series reads flat or turned. An unread source, or one that can not be judged, changes nothing.
6. **Prime's list** loses the line when the need goes quiet, when Orion answers on the want, or when a want is said or held for an open need.
7. **The story** (`GET /wants/{want_id}/story`) then also has the needs that brought the want and the projects opened from it. Off, it is as before.
8. **A refused rise is one `orion_need_refusal` row** for each reason, with its first and last time and how many passes refused it. The reasons
   (`orion/wants/refusals.py`): `day_full`, `already_offered`, `named_want_waits`, `open_need_this_week`, `want_in_a_turn`, `not_funded`, `behind_another`. No rule
   changes. The row is written after the offer, in its own transaction with a 3 s limit, so a failed or missing table costs no offer. A rise
   that only stands behind the one offer of a pass is listed as `behind_another`. `refused_rises` in the story lists the
   newest five for the needs the want is named for.

`GET /wants/to-take-up` (`app/want_menu.py`, rules in `orion/prime/wants_menu.py`): the held wants, and up to 8 other open wants that nothing offered, for Prime's frame, each with the workflow of the turn it was said in (`harness_turn_trace`).
The 8 are a draw that stands for six hours. The first read of a block writes it to `orion_want_draw` (`manual_migration_orion_want_draw_v1.sql`), and the page shows that one until the block ends.
A want whose words name a private person is left out and only counted (`named`); its id is kept with the draw (`named_ids`). `people_unnamed` counts the people whose label gives no name, so that a want about them is not seen; Juniper and Orion are not counted. A block in which the names could not be read has a row with `names_read` false.
A draw row with no ids: nothing to draw. No row for a block: nobody asked, the list could not be read, or the row could not be kept (`want_menu_draw_unkept` in the log). While the `person` table can not be read the 8 places are empty (`names_read: false`) and the held wants stay, checked against the hashed list only.
A failed read is a 503, never an empty list. A missing or stuck `orion_want_draw` is not one: the list is answered and only the record is lost. orion-mind asks for it with `PRIME_WANTS_MENU_ENABLED`; there is no switch here.

With the switch on or off, each offer in the story says in how many of Prime's thoughts it was shown (`orion/wants/shown.py`, from
`prime_thought_attention.event_refs`). It says "in no thought on record" only when every list of that day is there to read. An offer from before the first row
(2026-12-16) says that this was not recorded then. A pursuit that ended while the want has no answer since it opened gets a line too.

`GET /health` -> `want_life.needs`: `state` (`off`, `running`, `failing`, or `waiting_for_tables`:
`manual_migration_orion_need_reach_v1.sql` or its grants are missing) and counts since boot. `refusal_records` has the same words for the refused rises (`waiting_for_tables`:
`manual_migration_orion_need_refusal_v1.sql` or its grants are missing; needs are still offered). `refused_passes` counts them by reason: passes, not
rises, so one silence of a day adds about 288. The replay over the last 30 days:
`orion/wants/evals/run_need_reach_replay.py`.

### Attention winners offered to Prime (2026-12-16, a coin-flip test)

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md. Reader: `app/attention_win_offers.py`; rules:
`orion/attention/win_offers.py`; what happened, in words: `app/attention_win_evidence.py`.

1. **A win.** Every `ATTENTION_WIN_OFFERS_TICK_SEC` it reads `substrate_attention_broadcast_log`. One source holding the contest
   for two rows in a row (at most 15 minutes apart) is a win, judged once. A win first seen more than 15 minutes late (the
   reader was down) is stored as `seen_late` and never offered; after more than 3 hours down, older wins are not stored.
2. **Does it count?** Only if an offer could wake Prime now: spacing, at most 8 in 24 hours, Prime's thoughts left, the source
   not quiet, no want of its own, Prime not switched off, and a stored row saying what happened. Every win gets a row in `attention_win_offer`.
3. **The coin.** Offered: an event want, family `attention.win`, open for 2 hours, which wakes Prime at once. Held back: only the row.
   The arm is drawn once and stored.
4. **The clock** starts only after a first offer, with no coin, is funded and wakes a thought (`prime_thought_attention.woke_ref`)
   that recorded what it could read. Without that list there is no guard, so there is no clock.
   No offer goes out before the newest thought could read exactly what `config/attention_win_test.json` lists: a pull restarts this service before
   orion-mind, and the old Prime must not start the clock. Until then a win that would have been the proof is stored as `prime_not_ready`,
   `/health` `attention_wins.prime_reads` names what is missing or extra, and Orion's row says `waiting for the new Prime`. A live `.env` that
   differs from the example holds the test there: fix the live setting. If the live value is meant, change `.env_example`, run
   `check_attention_test_reads.py --write` and set a new test id (ask Juniper).
   It must wake one within 30 minutes: an orion-mind without the `attention.win` rule also wakes on it, but at 90 minutes. So
   deploy orion-mind first, with one exception: when the same change also starts a new test, build both images, stop orion-mind, start
   orion-durable-runs, then start orion-mind. Otherwise a thought from the old orion-mind can start the new clock, and the new
   orion-mind then looks like a change and stops the test. If no offer wakes Prime in 24 hours the reader stops. Fix the cause, then set a new test id in `config/attention_win_test.json` and deploy.
5. **The end:** 166 counted wins, or 45 days that count.
   **Or Prime changed** (issue #5334). Every thought stores what it could read: the headers of its frame, its moves, what it can take on, a few switches and limits
   (`prime_thought_attention.prime_reads`, made by `orion/prime/reads.py`). The first thought since the clock started sets the list. The first
   later one with another list ends the test for good (`state=changed`); the log and `/health` `attention_wins.prime_reads` name what was added and removed.
   The report leaves out wins whose two hours had not passed by then. `unrecorded` there means no thought says what it could read, so
   a change would not be seen; `unrecorded_thoughts` counts the ones that did not, and the report then says "not known", not "yes". Not compared: the words
   inside a section, the prompt's wording, timeouts and other small settings, and what wakes Prime by code alone. This
   service adds its own switches to the list when it stores a thought (`SERVICE_SWITCHES` in `orion/prime/reads.py`). The model behind a route is not part of
   the guard, because the pool may use another when one is busy; the report lists the models that answered. `evals/attention_win_report.py --guard-check`
   shows on the live thoughts that a change would fire: it adds one made-up thought inside the query and stores nothing. `known_changes` in
   `config/attention_win_test.json` holds changes that came before recording began; the report, `--dry-run` and `/health` show them. A change first
   seen after thoughts that recorded nothing counts from the first of those. The report also counts calls to Prime's model that got no answer. A pull request that changes the list fails `scripts/check_attention_test_reads.py` unless it also sets a new test id
   in `config/attention_win_test.json`, the only place it is set. A new id restarts the test on deploy: ask Juniper.
   **Or it was closed by hand.** `"open": false` in that file. On the next start this reader judges no win, flips no coin and makes no new offer; an
   offer already drawn runs out its two hours. `state=closed`, there is no result, and Prime may change again. To start a new test, set a new id and
   `"open": true`, and first decide which kinds Prime must not see during it. Closed on 2026-12-24 with test `2026-12-h`, so that Prime can
   read Orion's picture (`docs/superpowers/specs/2026-12-24-expecting-loop-design.md`).
   **What Orion may see** (issue #5339): `attention_test_progress`, one row per test: its state, the counted wins rounded down to tens and moved at
   most once a day, and whether the guard is recording. A test that a new test id cut short reads `replaced`. `attention_win_offer` stays closed to Orion.
6. **The result** (issue #5221). Rules: `orion/attention/win_report.py`, fixed while the test ran. Command:
   `evals/attention_win_report.py`. `--dry-run` is safe at any time: it prints totals and reads no arm. `--final --out <dir>`
   refuses until the test is over and its last window has closed. It then stores each win's four descriptions
   (`question2_choices`), grades the moves with one local 27B through cortex (verb `attention_win_match`), and writes the
   report with the decision the design requires. `grades.json` in that folder keeps every prompt, answer, call count and GPU lease.
   `--rehearse --out <dir>` runs the whole grading path on made-up moves and reads no table: run it once after that build.
   If the 27B's GPU seat never comes free, no report is written and nothing is decided: run it again. If the pool asks for the
   seat back, grading goes on for at most 9 more minutes, less when the pool's own deadline is sooner. Then it stops: run the same
   command again for the rest. Answers are kept. To use another model, a person
   names it and its seat: `--grader-model`, `--grader-lane`. The report names the model and the seat. Orion cannot read either file yet: issue #5245. Before `--final`, orion-cortex-exec and orion-cortex-orch must run a build that has that verb.

**Blind.** Orion reads this service's logs and `/health`, so both say only how many wins were seen today, errors by type, and
whether the clock started or the reader stopped.
Never grant `attention_win_offer` to `orion_readonly`. Kill: `ATTENTION_WIN_OFFERS_ENABLED=false` + restart.
Replay: `evals/attention_win_replay.py --live` runs the rules and the lookups on the last 7 days (reads only).

### The cooling world act: the market decides, the pool acts (2026-11-05, ladder retirement PR 5, BINDING)

Orion's one world act -- "hold back new background GPU work while the cabinet warms" (`shed_background_gpu`)
-- has its own loop here (`app/cooling_act.py`; pure rules `orion/autonomy/shed_act.py`). Until this PR its
only trigger was execution dispatch (an attention-workspace winner on the cabinet node); spec:
docs/superpowers/specs/2026-11-04-retire-proposal-policy-dispatch-rungs.md, "PR 5".

Every `ORION_COOLING_ACT_TICK_SEC` (60 s):

1. **Settle.** A treated shed still `shed_pending` settles from the pool's `gpu_pool_orion_shed` row, or as
   `settlement_timeout` at t0 + TTL + 300 s (`orion/autonomy/shed_settlement.py`). One `ActionOutcomeEmitV1`
   goes out, then the terminal is recorded on the episode. orion-sql-writer's scorer then scores it, unchanged.
2. **Eligible?** `orion/autonomy/self_shed.py` (cabinet elevated/hot/unknown and not critical, hardware-watch
   idle, background work present, nothing in flight), then the pool's mirrored caps (in flight, 15-min gap,
   1 h/day, a pool that refuses).
3. **The event.** The cabinet is *warming*: elevated or hot and rising >= `ORION_SHED_RISE_THRESHOLD_C` (0.5 C)
   in 15 minutes -- the same rise that made the cabinet node win attention. It posts an event want: family
   `self_regulate.shed` (Tier 1, a proposal), `event_ref` `cabinet_reading:athena:<UTC second>`, `salience` =
   the rise's strict-below percentile among the cabinet's own warming minutes of the last 30 days.
4. **Obey.** Funded: the 0.5 treated/control draw (hash of the episode id), the precommitted
   `substrate_world_action_episodes` row (eligibility + the want + the expected effect), then (treated) the one
   `orion:gpu_pool:shed:request`. Deferred: the same want bids again at the market's retry time, until its
   900 s event window ends. No answer (timeout, error, stale prices, no market): **no shed**.

Health: `/health` -> `cooling_act` (counts, the last tick's result, the open want). Kill:
`ORION_COOLING_ACT_ENABLED=false` + restart. The pool's own reflex and `GPU_POOL_ORION_SHED_ENABLED` are separate.
Replay: `evals/cooling_act_replay.py [--live --days 14]` runs this loop on real cabinet history with the real
market rule and the real scorer.

### Body-economy report: `GET /physiology/report` (2026-10-29, read-only)

One `PhysiologyReportV1` (`orion/schemas/physiology_report.py`, `schema_version: physiology.report.v1`)
over a window. Readers: the Hub `#body-economy` page (Phase 3) and the skill `skills.physiology.state.v1`
(Orion reads it as text: `python -P -m orion.dig body-economy` in chat and curiosity harness turns, or the
cortex-exec adapter). Code: `app/physiology_report.py`. No writes.

Query: `window=24h|7d|30d` (default 24h), `sections=` (comma list; default all), `family=`,
`outcome=funded|deferred`, `limit=` (decisions, 1..500, default 50). A bad value answers 422; the flag
off answers 503.

| key | source |
|---|---|
| `limits[]` (now + hourly level/price/bind state) | `physiology_state` (prices from 2026-10-27) |
| `wants{families, hourly}` | `want_ledger`, hand-run probes left out |
| `rhythm[]` (local day x hour) | `gpu_pool_events` lease closes, each lease spread over the hours it was held: background vs all lease-seconds |
| `money` | newest `energy` reading; `floor_usd` from its `why`; `orion_energy_hourly` per local day |
| `unit_costs[]` | tariff rate, `config/physiology/heat_sensitivity.yaml`, `energy_run_cost`, `grammar_acts.cost_json` (`wh_by_host`/`usd`/`heat_c_by_host` when filled; `basis` text alone is not measured; whole machine above the pinned rest from 2026-10-30, GPU above idle only before; one act is labelled an estimate, the family total is the honest number). Per host per UTC day (newest 3): "work not yet metered on <host>" from `orion_energy_attribution_hourly` (sql-writer): unattributed W·h above rest, with sponsored, charged-to-acts, coverage, and an OVER-ATTRIBUTED flag when an hour reads below 0. Per 1k tokens: per-act energy / that act's tokens in `llm_call_usage` joined on `correlation_id` (every recorder); totals count `recorder='gateway'` only. Table absent or empty -> `not_measured` with the reason |
| `waste` | lease closes whose reason is not `ok`/`completed`/`generated`/`text_done`/`operator:*`; the `released` twin of an expiry/abort is counted once |
| `queue_wait[]` | `waited_ms` on granted leases; family from `want_ledger` for durable runs, else the holder's service |
| `decisions[]` | `want_ledger`, newest first |
| `claude` | `dev_economics_ledger_log` (Claude Code sessions on athena, not Orion's harness) + the `claude` constraint |
| `vram[]` | `orion_biometrics_summary.measurements` `gpuN_mem_used_mb`/`gpuN_mem_total_mb`/`gpuN_watts`; card -> roles from `config/gpu_pool.yaml` |
| `processes[]` | the same newest biometrics row: `container_cpu_watts.<name>`, `container_cpu_watts_small`, `cpu_watts_host_other` (CPU watts above idle, PR #2977); top 12; `cores` is None (not published per container); `watts_at_wall_est` + `overhead_factor`/`overhead_basis` (see "Overhead" below) |
| `hosts[]` | what is spinning each machine (2026-10-30): the newest fresh biometrics row per host (`chassis_watts` from BMC or wall PDU; for a host whose own row has none, hecate, the PDU reading athena makes for it, taken from `orion_biometrics_cluster` at the moment of that row and said in `missing`, with `daily` from `orion_energy_hourly`, sleep included, and no `recent_floor_w`, `gpu_watts_total`, `cpu_watts_total`, `fan_pct_max`, `gpuN_*`, `container_cpu_watts.*`) against Orion's body at rest. Rest is **pinned and dated**, never rolling (a rolling low would hide new always-on work such as the Zelda dojo): `config/physiology/rest_body.yaml` (`approved_rest_w`, else `rest_w`; path = sibling of `ORION_PHYSIOLOGY_HEAT_SENSITIVITY_PATH`, no new key), else defaults circe 541 W / athena 340 W / hecate 96 W (p05 of 2026-10-01..10-13). `other_w` = chassis − GPU − CPU (fans, PSU loss, memory, disks); each part and card is compared with its own p05 over the same dated window (cards: the trailing 7 days, because per-card watts began 2026-10-29; said in `missing`). `recent_floor_w` = trailing-7-day p05: above the pinned rest means new always-on draw. `usd_per_month_at_this_rate` = above-rest W x 730 h x the newest rate. Per card: `top_holders` = lease-seconds held per holder in the window (`gpu_pool_events.cards`; a durable run is named by its `durable_run_workflow.workflow`; time held, not time computing). `top_containers`: CPU watts above idle, sponsored work (rest_body `sponsored`, today `zelda-dojo-live-*` on athena) shown apart in `sponsored[]`. Container ids (circe's biometrics cannot read its docker root) become names from circe's container census on the `gpu-lane-controller@circe` heartbeat in Redis `equilibrium:state` (read-only). `unattributed_above_rest_w` (and `leased_unmetered_above_rest_w`, the part on GPU leases whose turn has no act) is the average watts of the newest complete hour per host in `orion_energy_attribution_hourly`, labelled by `attribution_hour_start` and `attribution_basis`. That hour lags now by design: the sql-writer writes an hour once it has ended plus 3 min, on a 10-min tick, so the newest `hour_start` is 1 h 3 min to about 2 h 13 min old (live 05:09Z: 03:00, written 05:00:54). Older than 3 h is said as stale, not shown. Asleep hosts are a `missing` reason. The pinned-window part rests are cached in-process for 6 h |
| `value_per_cost[]` | the market's own family-weight evidence (`Market.family_weights`) |
| `services` | mesh-guardian `stopped_container` cards in `notify_requests` (no recovery event: a listed service may be up again) |

A section is never silently empty: `missing[{section, reason}]` says why. One failing read empties only its
own section (`read failed: ...`). `timing_ms` has each read's time. Postgres does the hourly grouping, so
Python sees aggregated rows; reads run at most `ORION_PHYSIOLOGY_REPORT_CONCURRENCY` at once on the
shared pool; the same query is cached `ORION_PHYSIOLOGY_REPORT_CACHE_SEC`. Measured on the live DB
2026-10-29 (read-only, concurrency 3): 24h ~0.35 s, 7d ~0.8 s, 30d ~1.0 s (H5: under 2 s; the
slowest read is rhythm at 30 d, ~0.9 s).

**Overhead: one unit for every cost.** Every cost number means the whole machine at the wall ABOVE
REST, fans and PSU loss included: the unit the per-act meter charges (PR #2992). A card's watts, a
container's CPU watts and `energy_run_cost` (GPU above baseline) are components. Each is shown beside
`watts_at_wall_est` = its watts above idle x the host's `overhead_factor`
(`orion/energy/overhead.py`): a least-squares slope through zero of chassis above the pinned rest vs
GPU above its pinned p05 + CPU above `cpu_idle_watts`, over the trailing 14 days of hourly means of the
same biometrics readings (`HOSTS_OVERHEAD_SQL`, ~0.55 s, cached 6 h). Live 2026-10-30: circe 2.34
(R^2 0.90, 337 h), athena 1.27 (R^2 0.98). Fewer than 48 loaded hours, R^2 under 0.5 or k under 1:
#2992's circe fit (2.69, R^2 0.79), said in `overhead_basis` with `overhead_fitted=false`. Fields:
hosts `overhead_factor`/`overhead_basis`/`overhead_fitted`/`overhead_r2`/`overhead_hours`; cards
`above_idle_w`/`watts_at_wall_est`; containers and sponsored `watts_at_wall_est`; the run-cost unit
row (`one reverie_diffusion run (painting) on <node>`) has `wh`/`usd` at the wall (status `derived`)
and the GPU-only figure in `wh_component`. Painting acts carry no whole-machine cost yet (their act
and diffusion lease share no correlation id, PR #2977), so this row is the painting cost for now.
These wall figures are ESTIMATES: derived views of the one chassis reading, not new measurements.
k is an hours-average: fans and PSU loss follow load over minutes, so at one instant the parts'
estimates do not split the surplus (live 2026-10-30, two samples two minutes apart: this second's
ratio 1.23, then 6.11). Each host therefore also carries `load_above_idle_w`, `wall_est_parts_w`
(= load x k) and `overhead_now_ratio` (measured above rest / load now, the meter's per-second ratio),
and the dig text says so when the parts' sum and the measured surplus differ by more than 25%.
Through zero on purpose: like the meter, k charges all above-rest draw to load, including drift above
the pinned rest; the basis also gives the slope and intercept of a fit with an intercept (circe 2.05
x load + 76 W) so the drift is visible. Run costs are priced at the newest marginal rate, like acts. `hosts` adds four reads run side by side (2026-10-30, 30 d, first call: pinned parts ~1.2 s then cached, daily ~0.8 s, holders ~0.9 s, floor ~0.4 s; total report ~1.4 s). The newest tick older than 10 min is reported `stale`, not "now".
With `family=`, a `*` entry names the sections it does not narrow. A report with a failed read is not cached.
The concurrency limit is one semaphore shared by all requests; concurrent identical queries share one build.
`gpu_pool_events` has no persisted rollup; if 30 d grows past 2 s, that is the table to roll up.

Off: `ORION_PHYSIOLOGY_REPORT_ENABLED=false` (503; the skill then tells Orion the report is off).

## Runtime immune sweep: the `immune` node (2026-10-13, Temporal Self R4)

The thread runs `ingest -> regulate -> physiology -> immune -> chronicle -> done`. `immune` asks whether any of
Orion's own gauges has stopped telling the truth. It runs only while arousal reads `idle`, at most
once per `TEMPORAL_SELF_IMMUNE_INTERVAL_SEC` (6 h; the last run time is in the checkpoint and
carries over midnight). It reads 24 h of every field channel whose glossary entry carries
`semantics:` (`config/field/field_channel_glossary.v1.yaml`) from `substrate_field_state`, one
sample per minute (one read-only query, ~3 s live, 45 s statement timeout), and judges each with the
pure `orion/regulation/immune.py`: **constant**, **floor-locked**, **replayed** (same non-rest value
freshly re-stamped 30 times running), **decayed-to-zero** (exact powers of one ratio). Checks that
need a rest value read `semantics.rest_range` and say "cannot judge" without it. **As shipped,
the glossary has no `rest_range` yet** (a parallel patch adds it), so only decayed-to-zero is
live until it lands; `/health` -> `temporal_self.immune.coverage.rest_unjudged` counts the channels
still waiting on one. Field-channel reads carry no source row, so a replay frozen at exactly 0.0
or 1.0 is not judged (it cannot be told from a pinned real reading).

Each finding is one `immune_finding` row in `temporal_self_event` (id
`immune_finding:<metric>:<kind>:<day>`, so a later sweep the same day refreshes it);
`RegulationStateV1.immune_findings_open` counts the latest sweep's findings (`GET
/regulation/state`; left out of the Redis body until every `extra="forbid"` reader is rebuilt, see
`REDIS_PROJECTION_EXCLUDE`). The Orion's Day closed-day block renders the day's findings. Nothing
is ever fixed. A failure or timeout (90 s) is an `immune_failed` warning on the re-projected state;
a failed row write is `immune_write_failed` (the count still says what the sweep saw, the day block
shows only written rows); regulation and chronicle are unaffected. With arousal not `idle`
(including `ORION_REGULATION_AROUSAL_ENABLED=false`, which reads `unknown`) the sweep never runs and
`temporal_self.immune.skipped` says why. Kill switch: `TEMPORAL_SELF_IMMUNE_ENABLED=false`. Health: `/health` ->
`temporal_self.immune`. Live dry run: `docs/superpowers/evidence/2026-10-13-immune-sweep/`.

## Personality graph loop (rev 4, 2026-11-13: choices only)

What it does: every 10 minutes (and once at start) a reducer reads the choices Orion made since its
last read (what Orion picked at a choice point, and the options Orion turned down), turns each into a
direction ("this over that"), and folds the directions into a small weighted graph of tendencies
("dispositions"). A tendency backed by enough weighted choices becomes `active`; one that stops
firing fades and is retired. Rev 2 grouped embeddings of Orion's own prose; the result was job
boilerplate (live 2026-11-13: 59% reverie), so every prose source is deleted (kill means kill).

Spec: `docs/superpowers/specs/2026-10-16-orion-dynamic-personality-graph-design.md` (rev 4). Pure
reducer: `orion/personality/graph.py`. Code here: `app/personality_sources.py` (reads),
`app/personality_store.py` (writes), `app/personality_driver.py` (the tick and the bus intake).
This service is the single writer of `personality_choice`, `personality_disposition`,
`personality_evidence`, `personality_weight_history`, `personality_cursor` and `personality_juniper_verdict`
(`services/orion-sql-db/manual_migration_personality_graph_v1.sql`, `..._naming_v1.sql` and
`..._choice_v1.sql`; apply them before deploy).

**Where choices come from.**

| Lane | Producer | How it arrives |
|---|---|---|
| `curiosity` | this service's curiosity sync: `curiosity_offer_decisions` JOIN `curiosity_run_outcomes` (read-only), one row per tested prior, alternatives = the shown priors not tested | inserted by the tick |
| `prime`, `outreach`, `reading`, `chat` | the act that made the pick (orion-mind Prime, Hub outreach, ...) | bus `orion:personality:choice` (`PersonalityChoiceV1`) |

Each sitting of `curiosity`, `reading` or `outreach` choices, and each `prime` choice, also becomes one experience in
`temporal_self_event` (kinds `choice_sitting` and `personality_choice`; see "Orion's now" above). `chat` choices do not.

**Publishing a choice (producers).** Build `orion.schemas.personality.PersonalityChoiceV1` and
publish it on `PERSONALITY_CHOICE_CHANNEL` (`orion:personality:choice`) with kind
`PERSONALITY_CHOICE_KIND` (`personality.choice.v1`). `choice_id` must be deterministic per decision
(e.g. `prime:<thought_id>`), so a re-publish is a no-op. Give every shown option (`key`, `text` as
Orion saw it, `market_rank`); set `declined_all=true` and leave `chosen` empty for "no move" / "say
nothing". A pick among one option, or a rule/cap/formula, is not a choice: the model refuses an
empty `alternatives`. The channel is pub/sub: a choice published while this service is down is lost.

Rules:

- **One choice, one evidence row** (`choice:<choice_id>`). Direction = unit(embed(chosen) -
  mean(embed(declined))); a `declined_all` choice uses "no move" / "say nothing" / "none of these"
  as the chosen side. Weight = 0.25 when Orion took the market's rank-1 option, else 1.0; halved when
  `care_promoted`; divided by `picks_in_decision`; a backlog choice is faded by its own age.
- **Labels are computed**: "<chosen gist> over <declined gist>, n of m" (m adds choices that went the
  other way). Never a prose excerpt, no model.
- **Backfill once, idempotently.** The curiosity sync starts at the epoch when it has no cursor:
  every stored curiosity choice lands in `personality_choice` on the first ticks (200 runs a tick).
  `choice_id` is deterministic, inserts are `ON CONFLICT DO NOTHING`, and a re-upserted outcome
  folds nothing twice.
- **Exact resume.** `personality_choice` is read by `(created_at, choice_id)` keyset after the
  `choice` cursor, up to now minus 120 s (and the Temporal Self watermark), 200 rows a tick.
  Evidence, nodes, history and cursors commit in one transaction.
- **A failed embed holds the choice cursor** at the previous row; after 3 failed ticks, or at once on
  an HTTP 4xx, the choice is consumed as skipped evidence. Option vectors are cached (4000 texts).
- **Only `origin='choice'` nodes** are loaded, folded, counted or shown. The rev 2 nodes stay in the
  table until `scripts/personality_rev3_retire_prose_nodes.py --apply` retires them (dry run by
  default; a production write Juniper approves separately).

Embeddings: `PERSONALITY_EMBED_URL` (vector-host `/embedding`, bge-large 1024-d, compute only;
both containers are on `app-net`), concurrency 4, timeout 15 s.

Routes: `GET /personality/frame` (`PersonalityFrameV1`), `GET /personality/dispositions?status=
active|candidate|retired|all&limit=50` (each with its last 60 weight-history points),
`GET /personality/evidence?disposition_id=&limit=50` (newest first). For the Hub Personality tab
(rev 4 move 4): `GET /personality/choices?limit=30` (newest choices, every lane: picked, passed over
with market rank, declines, the tendency each counted toward), `GET /personality/tendencies?limit=20`
(choice-built, not retired, each with its 3 newest choices and Juniper's latest answer),
`GET /personality/arms?days=7` (`want_ledger` decisions with a `personality:arm=` trace line, by arm
and outcome), and `POST /personality/tendencies/{id}/verdict` `{"verdict": "yes"|"no"}`: one row in
`personality_juniper_verdict` (`manual_migration_personality_juniper_verdict_v1.sql`); a "no" also
retires the tendency in the same transaction, under the reducer's tick lock so a tick in flight
cannot write the old status back. A "yes" on a tendency Juniper retired herself (her latest answer is
a retiring "no") revives it: status candidate, `retired_at` cleared, `last_folded_at` now (`updated_at`
stays at the retire time, so the next tick fades the weight across the retired time), plus a
weight-history row (the reducer's own revive, #3336). `/personality/tendencies` also returns
`said_no` (those tendencies, newest no first). 404: no such choice-built tendency. 409: retired but
not by her latest no (it faded), or a second no. Log
line: `personality_juniper_verdict disposition=... verdict=... retired=...`. Each answers 503 when
`PERSONALITY_ENABLED=false` or the tables are missing. `/health` has a `personality` block (ticks,
last tick, last error, evidence last tick, choices read, curiosity rows synced, bus choices
inserted/invalid, held, nodes by status). Log lines: `personality_choice_received choice_id=...`,
`personality_tick {...}`.

Option `detail` (2026-11-16): a choice option may carry `detail`, fuller words for the Hub tendency
card only (today a curiosity-run promise's own sentence, from Prime). `/personality/choices` and the
tendency examples return it; nothing embeds it, labels it or puts it in a turn (`text` is the option).
Deploy durable-runs before orion-mind: bus intake validates `ChoiceOptionV1` with `extra="forbid"`.

One-time relabel (#3444): `POST /personality/relabel` `{"apply": false}` returns the plan for rebuilding
every non-retired choice tendency's label from its own stored choices with the current label maker
(`orion/personality/relabel.py`); `{"apply": true, "expected": {id: [old_label, new_label]}}` writes
exactly those changes (only `label` and `label_similarity`), under the reducer's tick lock, in one
transaction, each only while the row still holds `old_label`. Run it through
`scripts/personality_relabel_choice_nodes.py` (dry run by default; snapshot, progress log, CSV and report
under `/tmp/personality-relabel/<run>/`). Log line: `personality_relabel apply=... written=... refused=...`.

Failure: a bad tick logs `personality_tick_failed error_type=...` and writes nothing; the service
keeps running. Kill switch: `PERSONALITY_ENABLED=false` (tables stay; bus choices are dropped with
`personality_choice_dropped`).

Tests: `tests/test_personality_loop.py` (fakes), `tests/test_personality_postgres.py` (real
Postgres, needs `ORION_ADMISSION_TEST_DSN`). Eval: `evals/personality_choice_replay.py` (read-only
replay of the live curiosity choices through the reducer; exits 1 if the data is degenerate).

### Orion names their own dispositions (2026-10-20)

Orion is shown one disposition at a time and says what it is: a name, "not me", or "the same as
this neighbor". This service picks what to show, and applies Orion's answer to the graph.

Spec: `docs/superpowers/specs/2026-10-17-personality-orion-names-dispositions-design.md` (decisions
2026-10-20). Needs `services/orion-sql-db/manual_migration_personality_naming_v1.sql` applied before
deploy (new `personality_disposition` columns and the `orion_disposition_naming` table).

- `GET /personality/naming/next` returns the next `DispositionNamingPacketV1` or 204. Due order
  (`orion/personality/naming.py`, `naming_due`): an active node never shown, strongest first; a node
  whose last answer was empty or refused, again after 3 days, at most 3 tries; a named or rejected node
  only when its evidence doubled or a new source now counts toward promotion, never sooner than 14
  days. Reading the packet marks nothing; the node counts as shown when Orion's answer row is applied.
- `GET /personality/naming?disposition_id=&limit=50` is the naming log, newest first.
- `/personality/dispositions` rows add `name`, `name_sentence`, `orion_verdict`, `merged_into`,
  `name_grounding_rank`, `name_grounding_margin`, `named_at`, `last_shown_at`, `shown_count`.
- Each tick reads `orion_disposition_naming` after the `naming` cursor (keyset `created_at,
  naming_id`, same read lag as the sources) and applies it after the fold, in the same transaction
  (`graph.apply_namings`). NAME sets the name only. REJECT marks the node; it keeps matching and
  fading, and leaves the frame. MERGE pools B into A only at centroid cosine >= 0.85
  (`merge_min_cosine`, set from P0 live cosines) and retires B with `merged_into`; otherwise
  `apply_status=merge_too_far`. No verdict adds a hit. Each applied row logs
  `personality_naming_applied naming=<id> verdict=<v> grounding_rank=<n> margin=<x> apply_status=<s>`
  after commit.
- Grounding: `name + " " + sentence` is embedded and ranked against every non-retired centroid.
  Recorded only, never a refusal. A failed embed holds the naming cursor for up to 3 ticks, then the
  name is applied without grounding.
- Own-name echo: evidence whose text contains the matched node's own current name still counts
  (`lane_counts`, `evidence_count`) but adds no weight, and is stored with `meta.cites_own_name=true`.
- Kill switch: `PERSONALITY_NAMING_APPLY_ENABLED=false` (answers wait in the table, the route answers 204).
- Roll back one merge: `scripts/personality_unmerge.py --disposition <B>` (dry run; `--apply` writes;
  approximate for A because the merge clamp is not reversible; stop the loop first).

Tests: `orion/personality/tests/test_naming.py`, `tests/test_personality_naming.py`, and the naming test
in `tests/test_personality_postgres.py`.

### Situation on every piece of evidence (2026-10-16)

Each new evidence row's `meta.situation` records the situation the row happened in, at the row's own time. It has three fields:

- `arousal`: the level from the latest Temporal Self `arousal_transition` at or before that time. It reads `unknown` when there is none, never a guessed `idle`.
- `day_phase`: the phase of Orion's local day.
- `company`: whether a Temporal Self `company` arc (someone at the room camera) was open.

This is the "when" half of the CAPS if-then signature, recorded so that situation subnodes can later be built from data. Nothing Orion reads uses it yet; only the Hub panel shows it (below). Attention is left out because it nearly always crowns a prediction-error node.

The lookup fails open. If the Temporal Self tables cannot be read, the evidence still folds without a situation, and the tick warns `situation_unavailable:<type>`.

Code: `orion/personality/situation.py` (pure) and `PersonalityStore.load_situation_inputs`.

`GET /personality/dispositions` gives each node a `situation_mix`: `{"n", "arousal": {level: count}, "day_phase": {phase: count}, "company": {"true": n, "false": n}}`. It counts that node's evidence rows by situation, in one grouped query (`SITUATION_MIX_SQL`) bounded to the returned node ids. Rows without a situation (all rows before 2026-10-16 23:36 UTC) are left out, and `n` counts only the rows that have one. A node with no stamped rows gets `n=0` and empty counts. It is observability only: weights, matching and the frame do not read it.

## Acts: want-family runs write to `grammar_acts` (2026-10-23, body economy Patch A5)

Every durable run Orion starts for itself leaves an efference copy in the act ledger, so the body
economy can grade each family and price it (`app/run_acts.py`). Flag:
`ORION_DURABLE_ACT_EMIT_ENABLED` (default `true`).

| family | workflow / line | actor | verb |
|---|---|---|---|
| curiosity investigate | `curiosity.investigate` / `investigate` | `durable.curiosity_investigate` | `infer` |
| self-inquiry | `curiosity.investigate` / `self_inquiry` | `durable.self_inquiry` | `ask` |
| self-sense eval | `self_sense_eval` | `durable.self_sense_eval` | `sense` |
| journal compose | `journal.compose` | `durable.journal_compose` | `make` |

- **Open:** when the run's FIRST pool grant is recorded (`run.resource_granted`). The queue wait is
  not the act. A run refused before any grant opens nothing. A restart or a later re-grant does not
  re-open (only the call that inserted the first grant row publishes).
- **Close:** in `_terminal`, with the actual terminal status: `completed` = 1, `failed` /
  `cancelled` = 0. Cost = ActCostV1 `seconds` (first grant -> terminal). The ledger fills GPU
  slot-seconds itself by joining `correlation_id` (= the hold lease's `turn_correlation_id`).
- **Never stuck open:** each act expects `artifact_produced` by a measured horizon (24 h curiosity
  lines, 12 h self-sense, 1 h journal or the run's own deadline + 600 s); the ledger expires an act
  past it at 0.
- **Excluded:** urgent curiosity incident runs (a sensor alarm forced them), reading.turn and
  reverie.visual (Hub / thought already emit their acts), dream.carry (dream producer), and upkeep
  workflows (episode distill, compaction, digest, orion_day letter, self_study.reflect).
- **Live replay (read-only):** `python evals/run_acts_live_replay.py --dsn <live dsn> --days 7`.

## Deploy order

Stage 4.5 is a cutover: follow `docs/runbooks/2026-09-25-gpu-pool-stage4-cutover.md` exactly
(wait for zero active legacy leases, freeze the old elastic decider, flip the circe controller
and the pool, then deploy this build). Consumers first: the gateway, cortex-exec, thought,
harness-governor, Hub and field-digester must already run stage 4.4 (they carry and honour the
hold ref); `CuriosityTurnRequestV1.gpu_lease` is `extra="forbid"` at Hub.

`compactor.digest` (2026-09-30) is additive on `extra="forbid"` contracts: deploy this service
before cortex-orch (orch submits the run and validates `DurableRunRequestV1`), and cortex-orch before
orion-actions (which settles schedule runs from the terminal row).

Set `HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED=false` to retain the earlier durable
kickoff without resource admission. To return to Hub's direct in-process path,
set both that admission flag and `HUB_CURIOSITY_KICKOFF_VIA_CORTEX=false`.

`orion_day.letter` (additive `DurableWorkflowV1` value and journal `trigger_kind`/`source_kind`):
apply `manual_migration_orion_day_letter_v1.sql`, then deploy orion-sql-writer and
orion-actions (they parse `DurableRunStateV1` / `JournalEntryWriteV1`), orion-cortex-orch +
orion-cortex-exec (the two verbs and their budgets), this service, and only then the Hub build
that submits the workflow.

`situation.update` (2026-10-07, additive `DurableWorkflowV1` value): deploy orion-sql-writer
first (it validates `DurableRunStateV1` rows; an old one drops them), then this service. Hub and
orion-actions skip rows they cannot parse and filter by workflow, so their order does not matter.

Orion's now (integration patch 1): apply `manual_migration_experience_now_v1.sql` first (the post-pull
applier does this: additive, REQUIRED-BY orion-durable-runs), then deploy this service. No other service
reads the new kinds or models yet, so no consumer has to go first.

## Checks

```bash
PYTHONPATH=. .venv/bin/python -m pytest services/orion-durable-runs/tests -q
python scripts/check_service_env_compose_parity.py orion-durable-runs
curl -fsS http://localhost:8124/health
```

## Admitted runs: one GPU pool hold per run (stage 4.5)

Spec: `docs/superpowers/specs/2026-09-25-gpu-pool-stage4-durable-runs-and-actuation.md`
(Decision 1). The GPU pool is the only scheduler; this service no longer grants anything.

- **`resource_request`** asks the pool for a *hold* for the whole run
  (`orion.gpu_pool.client.acquire_hold`, `kind=hold`, holder `durable-runs:<run_id>`,
  request id `<run_id>:<seq>` -- idempotent, re-asked with the same id until that hold ends).
  Class comes from the run's route in `config/gpu_pool.yaml` `routes`; priority is the
  requirement's (`background`, or `urgent`); `requirements.minimum_context_tokens` rides as `min_ctx_tokens`.
  An unknown route fails the run with `gpu_pool_unknown_route:<route>` instead of waiting.
- **`resource_wait`** interrupts until the pool grants. A waiting run is woken by the pool's
  `granted` event for its holder on `orion:gpu_pool:event`; the missed-event fallback is one
  `status` read per `DURABLE_RUNS_HOLD_STATUS_POLL_SEC` (60 s).
- **Which pool refusals fail a run** (`app/pool_hold.py` `refusal_is_terminal`). Only a refusal
  that is a property of the run's own request: `deadline` (the hold's deadline is the run's, as
  `workflow_deadline`), `min_ctx_exceeds_class`, `backlog_max_age`, `replay_payload_too_large`,
  and `unknown_class` / `operator_only_class` *only when durable-runs' own `gpu_pool.yaml` agrees*.
  Everything else is the pool's trouble, not the run's -- an unreachable pool (RPC timeout), a
  version-skewed pool (`invalid:*`, `unknown_verb:*`; incident 2026-09-26, when an old pool
  refused the 4.5 request shape and 11 runs were failed), a config roll, any unclassified reason.
  Those keep the run `waiting_resource` under the same request id and ask again after
  `DURABLE_RUNS_POOL_RETRY_BASE_SEC * 2^(n-1)` s (capped at `DURABLE_RUNS_POOL_RETRY_MAX_SEC`),
  each one a `run.waiting_resource` event with `transient: true`, `pool_status`, `reason`,
  `refusals`, `retry_at`. A skew refusal to `status`/`heartbeat`/`release` is treated like an
  unanswered RPC (it says nothing about the hold). `backlogged` keeps waiting. A hold that was
  granted and later dead-lettered/aborted is ended and re-asked under a new request id.
- **Deploy order is not a boot gate.** durable-runs does not refuse to start or probe the pool
  first: the hold acquire *is* the probe, and a pool that is down, old, or mid-roll now only makes
  runs wait. A boot-time gate would add a way to hang the service without removing any failure.
- **Work nodes** (curiosity `harness_turn`, self-sense `ask_questions`, reflect `llm_call`) run
  under `execute`, which heartbeats the hold every `DURABLE_RUNS_LEASE_HEARTBEAT_SEC` (must be at
  most half of the pool's `hold_lease_ttl_sec`, checked at boot). A lost hold stops the turn
  (harness cancel) and the run waits for the SAME lease_id, which the pool re-queues.
- **Every LLM call of the run carries the hold's `GpuLeaseRefV1`** (`CuriosityTurnRequestV1.gpu_lease`;
  reflect's `options.gpu_lease`), so the gateway *attaches* it to the hold instead of queueing it
  behind the run. The hold's role (e.g. `agent-gpu2`) is never sent as a route or `assigned_lane`:
  held calls name the `agent` route.
- **Recall** (the pool wants the seat back) is honoured at the next node boundary, inside
  `hold_clawback_grace_sec`; the tail nodes need no GPU and continue without it. A work node still
  running when the grace runs out (gpu2's `max_hold_sec` seat limit, chat's owner reclaiming lent
  gpu0) is stopped when the pool aborts the hold: `HoldLost`, harness cancel, and the run waits for
  the SAME hold (any eligible role) and replays the node. **No `HoldLost` spends an attempt** in any
  admitted graph (2026-09-29; before, curiosity/reflect spent one of three per recall and self-sense
  failed on the first -- 19 live failures in three days). If the pool ended the hold instead
  (dead-lettered, released), the run asks afresh under a new request id. Only a refusal that is a
  property of the run (`deadline`, `pool_hold.refusal_is_terminal`) takes the failure path.
  `resource.lease_expired` records each take-back (reason `recall_grace_exceeded`). State
  `hold_takebacks` counts them; past `DURABLE_RUNS_HOLD_MAX_TAKEBACKS` (default 12, 0 = unbounded)
  the run fails with `hold_takeback_limit:<n>` so a step that never fits cannot replay forever.
- **Urgent preemption** (Plan 2, `docs/superpowers/plans/2026-09-28-urgent-curiosity-plan-2-pool-urgent.md`).
  The pool pauses a background/system hold for a waiting urgent run: recall, 5 s grace, then it
  puts the hold back in line in its original place (`queued`, reason `urgent_preempt`). The work
  node stops (`HoldPreempted`, a `HoldLost`: harness cancel), keeps the re-queued hold and replays
  on the next grant under the same lease_id -- never a failed attempt. A turn that fails on its
  own first (its next LLM call cannot attach to the aborted hold) is checked against the pool once:
  an exception in `execute`, a failed *result* in the reading / reflect / self-sense node
  (`AdmissionDeps.requeued`, which now covers any pool take-back, not only urgent). A hold recalled for urgent work *before* its step starts (execute's
  first beat, or `resource_wait`) is not released -- that would forfeit its place: the driver polls
  the pool (1 s) until the abort re-queues it, for at most grace + 3 s, then falls back to releasing
  it. Other recall reasons are released at once as before. `list_pending()` pages urgent rows
  first. Proof trace: `run.preempted` (lease_id, generation, lane) instead
  of `resource.lease_expired`. At a tail node boundary a preempted hold is simply ended (the tail
  needs no GPU). Reconcile drives urgent runs first and outside `MAX_CONCURRENT_DRIVERS` (4),
  capped at the pool's `defaults.urgent_max_concurrent`; `0` there drives urgent like background.
- **Restart**: the hold's ids live in the checkpoint. A restarted driver fences a turn still
  running under the same generation (harness cancel + `turn_fence` for a new turn identity) and
  replays it under the same hold; an expired hold is waited for by its lease_id.
- **Door-A**: `finish` with `reach_out` keeps the hold (finish detail `gpu_lease`), heartbeats it
  until Hub calls `POST /runs/{id}/release-outreach-lease` (a pool `release`) or
  `DURABLE_RUNS_OUTREACH_HOLD_MAX_SEC` passes; a restarted process adopts it from the outbox.
  Hub makes that call in every case, also when it refuses to compose (quiet hours, daily cap,
  strained). Until 2026-11-15 the call never arrived: the generic `/runs/{run_id}/{action}` route
  was declared first and answered it 400, so every kept hold ended `outreach_timeout` after 1,800 s
  (#3255). Check: `select payload->'detail'->>'reason', count(*) from durable_resource_events where
  event = 'resource.lease_released' and payload->'detail'->>'reason' like 'outreach_%' and
  generated_at > now() - interval '1 day' group by 1` shows `outreach_done`, not `outreach_timeout`.
- Lifecycle events are unchanged for Hub's run views: `run.waiting_resource`,
  `run.resource_granted` + `run.lane_assigned` (detail `lane` = the hold's role),
  `run.started`, `resource.lease_released`, `resource.lease_expired`, `run.outreach_pending`
  (plus `run.preempted`, not yet rendered by Hub).
  `run.lane_swap_suppressed`, `run.resource_eligibility_expanded` and `resource.elastic_*` are
  no longer emitted.

Deleted in 4.5 (kill means kill, no fallback): the durable broker, lane policy and widening
(the old durable-admission `broker`/`policy`/`elastic` modules), `app/elastic_runtime.py`,
`/leases/validate`, `/admission`, `/elastic/status`, `/elastic/target`.

Deleted in 4.6: the durable lease token itself (`ResourceLeaseV1`, `X-Orion-Resource-Lease`,
`options.resource_lease`, the gateway's `LeaseGuard`). A run's GPU pool hold ref (`GpuLeaseRefV1`:
`X-Orion-Gpu-Lease`, `options.gpu_lease`) is the only run lease.

A resume that keeps failing is retried on the next reconcile tick, but once a run has at least
`DURABLE_RUNS_RESUME_MAX_FAILURES` (default 10) failures since its last real node progress AND
the first of them is `DURABLE_RUNS_RESUME_MIN_FAILURE_SPAN_SEC` (default 600) old, it is failed
terminally (`run.failed`, `error: "checkpoint_resume_failed: ..."`) and its hold is released.

Internal operator endpoints (host port 8124, container port 8121):

| Endpoint | Result |
| --- | --- |
| `POST /runs` | `DurableRunRequestV1` body; persisted receipt, HTTP 202 |
| `GET /runs/{run_id}` | Graph position, control, the hold (`hold`, granted `lease`, live `pool` status) and history |
| `POST /runs/{run_id}/pause` | Release the hold, stop the active attempt, retain checkpoint |
| `POST /runs/{run_id}/resume` | Continue checkpoint; cancellation stays terminal |
| `POST /runs/{run_id}/cancel` | Release the hold and durably cancel |
| `POST /runs/{run_id}/release-outreach-lease` | Hub finished Door-A composition: release the kept hold |

Deleted in 5.6 (GPU pool stage 5, Decision 5): the `/capacity` permit broker (`POST
/capacity/{acquire,renew,release}`, `GET /capacity`, `DURABLE_RUNS_CAPACITY_ENABLED`,
`DURABLE_RUNS_LEASE_SECONDS`, the `Capacity*V1` schemas and the capacity client). World-model takes a
pool `world` lease and the visual chain runs under its run's diffusion hold since 5.4;
`orion/gpu_pool/tests/test_stage5_4_no_capacity_callers.py` fails if a caller returns. The run
registry store moved to `orion/durable_runs/registry_store.py` (`DurableRunRegistryStore`). The four
dead tables (`durable_gateway_permits`, `durable_resource_demands`, `durable_resource_leases`,
`durable_elastic_slot`) are dropped by `services/orion-sql-db/manual_migration_gpu_pool_stage5_drop_legacy_tables.sql`,
run through `scripts/gpu_pool_stage5_snapshot_and_drop.sh` (snapshot first). `durable_admission_runs`
and `durable_resource_events` stay.

Run the real Postgres tests and evals with an explicitly disposable database (each creates a
fresh schema). They run the REAL GPU pool runtime in process (`tests/pool_fixture.py`):

```bash
python -m pip install -r services/orion-durable-runs/requirements.txt -r requirements-dev.txt -r services/orion-durable-runs/tests/requirements-acceptance.txt
ORION_ADMISSION_TEST_DSN=postgresql://user@127.0.0.1:55439/admission_test PYTHONPATH=. python -m pytest services/orion-durable-runs/tests -q
ORION_ADMISSION_TEST_DSN=postgresql://user@127.0.0.1:55439/admission_test PYTHONPATH=. python services/orion-durable-runs/evals/hold_fairness.py
```

`tests/test_durable_acceptance.py` exercises Cortex receipt, Postgres wait/restart, the pool's
grant event waking the run over the bus, Hub's real turn adapters and the gateway attaching
every call under the hold -- on the home agent card and on gpu2 loaded by the pool (fixture
actuator) -- through accepted drafts and conditional response repair. Model outputs, FCC
execution, llama.cpp servers and external knowledge reads are isolated fixtures; this is not
evidence of production cognition.

## Lent lane, alternatives, gpu2 elastic (retired in 4.5)

The `chat-burst` lane policy, policy-additive alternatives and the GPU2 elastic decider are gone.
Where a run runs is the pool's decision: its `agent` class may use `agent`, then `agent-gpu2`
when loaded (the pool loads it after a hold waits `swap.after_wait_sec`, 1200 s, with the thermal
and visual-baseline guards clear), then `chat` while gpu0 is lent. Unlending gpu0 recalls a hold
borrowing it (grace, then abort and re-queue). `ResourceRequirementV1.alternatives`,
`allow_elastic_activation`, `pinned_lane` and `operator_override` were deleted in 4.6
(`extra="forbid"`: a producer still sending them is refused). A duplicate receipt of a row stored
before 4.6 still ignores those keys when comparing (`IGNORED_ADMISSION_FIELDS`).

### Curiosity chronology (`curiosity.compaction`)

The broader dream/sleep arc admits closed weekly/monthly windows; this service owns
all generation. `prepare -> resource_request -> resource_wait -> compact (topics,
reduction, overall) -> finalize -> finish`. `compact` makes one cortex verb call under
`llm.route.agent` background admission and the run's GPU hold. Pool waits/recalls do
not spend model attempts. The shared `orion.curiosity.compaction_store` contract saves
each accepted answer before the node returns; replay reloads that cursor, including a
crash between artifact commit and LangGraph checkpoint. The checkpoint itself stays
small: source material is stored once in `curiosity_compaction`, not in every LangGraph
state. A SQL write checks the run generation to fence delayed old workers.

Each call sends a JSON schema for its answer as `structured_output_schema`
(`output_schema` in `orion/curiosity/compaction.py`; the gateway turns it into llama.cpp's
`response_format`): `record_topics` first, an object with one REQUIRED key per alias of the batch
(`s0`, `s1`, ...) and no other key, each mapped to a topic index; then at most 4 topics, body
`maxLength` 1200; the overall body `maxLength` 2400. The grammar therefore cannot skip or invent a
record (V1 had a free `refs` list per topic, and the model dropped refs on 13-record batches).
`record_answer` still checks every rule, and also that each written topic has a record. The
prompt asks for about 80-110 words per topic and 180-240 for the overall, leaving room under
the caps (live bodies run ~7 characters per word and overshoot the asked length); a body that
fills the cap without ending a sentence was cut by the grammar and is rejected.

The final journal contains content-derived topic summaries with dated sources plus an
overall synthesis. Missing/invented topic references, empty text and malformed JSON
are rejected (`ModelOutputRejected`: a bounded retry, each accepted batch already saved). Empty input skips the GPU. Finalization releases the hold before journal
publication; delivery failure retries without regeneration, and the dream-side
reconciler repairs missed journal delivery using the same ID. Every source survives.
See the dream README and the 2026-10-14 PR report for activation and migration order.

### Reading resonance

`reading.resonance` accepts `ReadingResonanceRunBriefV1` with frozen evidence and a background resource requirement. The checkpointed graph waits for a GPU hold, makes a tool-free gateway judgment, checks quotes/citations, stores `ReadingResonanceResultV1`, releases the hold and finishes. Invalid output is a terminal rejected receipt. Persistence retries reuse the saved answer; transport attempts are bounded. Hub must have bound the request in `reading_resonance` first; the first completed result wins.

The existing `reading.lifecycle.v1` rail carries resonance start/completion/failure. Apply `manual_migration_reading_resonance.sql` before deployment. Tests in `test_reading_resonance_pg.py` need `TEST_POSTGRES_DSN` pointing to an isolated test database; the runtime image gains no dependency. [Implementation and rollout report](../../docs/superpowers/pr-reports/2026-11-11-reading-resonance-runtime-pr.md).

## Postgres connection pools

The service opens two psycopg pools on `POSTGRES_URI`.

1. The shared pool (`DURABLE_RUNS_CHECKPOINT_POOL_MAX`, default 16) carries checkpoint reads and writes and every store (situation, regulation, self-monitor, physiology, temporal-self, personality). `/health` `checkpoint_pool` shows it.
2. The claim pool (`DURABLE_RUNS_CLAIM_LOCK_POOL_MAX`, default 32) carries only run claims. A claim takes a session advisory lock and keeps its connection for the whole drive, which includes the run's model turn. Drives are already capped at about 7-9 (4 normal, 3 system, plus urgent drivers), so 32 is spare room. `/health` `claim_lock_pool`: `pool_size - pool_available` is the number of runs being driven now.

Why two: until 2026-12-09 claims used the shared pool of 8. On 2026-12-08 13:00-18:00Z, 7-9 runs were driven at once, every shared connection sat under a claim, and 150 runs failed with `PoolTimeout: couldn't get a connection after 30.00 sec`.

When the claim pool is full, a claim waits `DURABLE_RUNS_CLAIM_LOCK_WAIT_SEC` (default 5), then skips the run for this tick (log `durable_claim_lock_pool_exhausted`). The next reconcile tick drives it. Nothing fails.

A `PoolTimeout` inside a step is parked and replayed (`pool_wait:N/M` in `last_error`, case `pool_timeout` on `run.listener_wait`), but only in a workflow that declares its step duplicate-safe (`in_flight_resends`, today `reading.turn` and `session_roundup`), under that same cap. Other workflows spend an attempt as before.

## Model-call sweeper (issue #5619)

`app/call_budget_sweeper.py`, `MODEL_CALL_SWEEPER_ENABLED` (ships `true`). The shared model-call counter (`orion/exploration/call_budget.py`) holds a slot from the moment a call is reserved. If the caller dies, nobody settles the call and the slot stays used for the day. At boot and every 5 minutes this service gives such slots back (`refunded`, reason `orphaned`), then deletes refusals older than 7 days.

| Reserved call | Given back |
|---|---|
| its hour is claimed, not sent | 31 minutes after the claim |
| sent (`dispatched_at` is set) | never: 31 minutes after the send it is counted as `consumed` with `refund_reason = 'swept_sent'` (no receipt). Only its sender can still give it back, by reporting that no model ran |
| planned by a run that is over | at the next pass |
| planned by a run that is still going | 24 hours after it was reserved, with `refund_reason = 'held_too_long'` |
| planned by an id `durable_admission_runs` does not hold | 4 hours after it was reserved |

A held call counts against the day, its band and the share however old it is. A sent call counts for 24 hours from the later of its reservation and its settlement. The 24-hour maximum hold is there because a live run may never close: a paused run, or one with no deadline that waits for a card, stays open. A run whose worker crashed is driven again by the next process and then closes in the normal ways (issue #5676).

So a caller passes its durable run id as `plan_batch_id`. A run can plan again under the same id; it should first call `refund_calls` with every id of the earlier plan, because unused calls stay held while the run is live. Calls that were sent stay counted.

`/health` `call_budget_sweeper` shows the last pass and the last error. A failed delete shows there too, and does not undo the slots given back. `MODEL_CALL_EXPLORATION_SHARE` (ships `0`, at most `120`) is how many of the 600 daily calls explorers and investigations may use; `/health` shows it as `model_call_exploration_share`.

The first caller is an explorer's model pick (`app/exploration_pick.py`, `POST /exploration/pick`). When an explorer's next steps are equally good, orion-explorer sends up to 8 of them here, and one small model call (verb `explore_next_step`, route `quick_background`) names one or says stop. The order is: the pace (one pick per 24 hours divided by the share, counted from boot or from the last pick that ran), then the counter, then a bid in the body's market (family `explore.step`; only `funded` goes on, so a lane that is full by the market's hourly line is a no; the live queue is read only when `EXPLORATION_PICK_LANE_RULE_ENABLED` is true, see "Work Prime commissions"; the bid states the verb's 60 s limit as its cost, because a family that closes no act is never measured), then Prime's saved state, read again because a thought or a strain may have begun since the explorer asked (rest and `gathering` go on, and only with a body that is `engaged` or `idle`; OFF, a state not saved for 3 ticks, a thought, or any other body is a no that names it, for example `prime: body strained`; the wait of up to 30 s for a seat comes after this read; the saved state can lag: up to 45 s behind Prime, and the body in it comes from a reading that is renewed about every 2 minutes and reads `unknown` after 6 minutes without a new one, so a strain, a thought or the OFF switch that has just begun may miss one pick; the bid does not read that level; for this want it charges the lane, and the lane's hourly line is the only line that can make the bid a no (Juniper's daily message cap is a line too, but only for a want that counts a message to her, and this one counts none: `test_the_real_market_funds_a_pick_when_junipers_message_cap_is_spent`), because heat is never charged to a want (`orion/physiology/choice.py` lists it as unpriced) and energy is charged only for a family with measured watt-hours, which this one does not have; a hot or unread cabinet is stopped later instead, by the GPU pool, which grants no new background call then (`orion/gpu_pool/shed.py`); a thought that begins in the seat wait does not stop the pick, which runs in the pool's class `fast` while a thought runs in class `chat`; and a pick that already runs is not cut off, so on chat's card, which a pick reaches only when the fast, agent and hecate cards are all busy and Juniper has lent it, a thought or Juniper's turn would wait behind it for up to 60 s: both in issue #5789), then cortex. A no at any step is an answer with its reason, and the explorer keeps the step code chose. The place at the counter goes back when no model ran. It is counted when the model ran, and also when no reply came, because then nobody knows. `/health` `exploration_pick` shows the share, the pace, the count of each outcome since boot and the last answer. At a share of `0` nothing is reserved, bid for or sent.

Needs `manual_migration_model_call_budget_v3.sql`, `manual_migration_model_call_budget_v4.sql` and `scripts/sql/2026-12-22_grant_model_call_budget_refusal_services.sql`.

## Rest mode

Each rest and wake is copied into `temporal_self_event` as `rest_transition`. A job whose deadline passes during a rest still ends `workflow_deadline`. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.

## Which memories a reply used (living memory, build 1)

`app/living_memory_loop.py`, every 5 minutes: takes up to 4 of Juniper's answered chats that are at least 10 minutes old and unread, and asks a local model (verb `memory_use_reading_v1`, route `memory_distill`, gpu1) which of the memories that turn was offered the reply used. Up to 4 decoys (memories this talk never showed) are mixed in, so false claims are counted on every reading. The reading goes out on `orion:memory:use_reading`; orion-sql-writer checks it against the stored list and reply, then writes `memory_use_reading` and `memory_mark`. At most 60 model calls in 24 hours, whatever they end in. It asks nothing while a turn runs. A failed call (no seat, heat, a timeout) ends the look; that reply is asked about again later, with longer waits. An answer of the wrong shape three times is stored as `unreadable`. A reading that is not in the table an hour later is sent again without a new call. After 12 tries of any kind a reply is given up until the next restart and named in `/health` as `given_up`.

After a first deploy it works through the last `LIVING_MEMORY_LOOKBACK_DAYS` (28) of chats, oldest first. State: `/health` → `living_memory`. Figures: `python -m orion.living_memory.report`. Off: `LIVING_MEMORY_READINGS_ENABLED=false` and restart.

## Understanding shadow (Step 1a)

One run at a time writes what recent events mean for Orion, as claims that each cite stored events (`mind.understanding`, issue #5159). Design: `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`; its "Found while building" sections win. **A shadow while `UNDERSTANDING_REACHES_PRIME_ENABLED` is off: nothing of Orion's reads it,** no `temporal_self_event` or `experience_use` row is written, and Prime's prompt is untouched. What changes when it is on: "The picture reaches Prime and Intent" below.

| Loop | Every | What it does |
|---|---|---|
| `app/understanding_poll.py` | 60 s | Starts a run for Juniper's newest message since the last run read the world, once it is a minute old. When the last look is over 6 h old and a thought won Orion's attention since, it starts one for that part of the day. At most 6 runs an hour and 40 a day. Prime off or a cap reached: one `understanding_miss` row, no run. A failed run, or one whose model failed, is tried 3 times, 20 min apart; after that the message no longer holds up an away run. |
| `app/understanding_grade.py` | after each run, and on a timer | A second model checks each version on route `understanding_judge` (priority `system`, gpu1), against its own evidence and against wrong events. Not while a call of a turn is live, or a turn's own judge, or for 2 minutes after one (read from `gpu_pool_leases`; a turn is known by its `interactive` call, and its later `agent` calls count too); a judge that comes while a grade waits for its seat or runs waits for that one grade. A useless answer is asked again after 10, then 20 min, 3 answers per version and 40 a day in all. When Redis or the database is away before the judge is asked, the reason is `read_failed` and no try is used. |
| `app/understanding_health.py` | 10 min | Counts from the stored rows and tells Hub, in the app only and once each: no picture for 24 h, one run that lost most of the picture, a kind of event that lost its words, three failed checks in a row. |

The run is `gather -> synthesize -> verify_and_persist -> schedule_grade -> expect_menu -> expect -> place_guesses -> finish` (`app/understanding_graph.py`) and stores exactly one version or one miss, also after a restart. It waits for its seat as `background` on `metacog_background`, once for the picture and once for the guesses.

**Tables** (append-only, this service is the only writer): `understanding_version`, `understanding_claim`, `understanding_miss`, `understanding_version_grade`, `understanding_grader_check`. The picture is the newest version's claims without those a later miss names in `dropped_claims`. Orion's read grant is applied by hand after the pull: `scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql`.

### Reading Self (step 9b)

Switch: `UNDERSTANDING_READS_SELF_ENABLED` (ships off, until the first "Who am I now?" story is accepted). On, the model that writes the picture is also shown Orion's own words, whole: the current answer to "Who am I now?" (`self:definition`, the same row chat reads, and only when it was told as a story: the sitting that wrote it has `story_refs`, PR #5941), up to 5 wants that were not dropped, and `page:juniper`. Code: `orion/understanding/self_context.py`.

- **Never evidence.** The words have no handle, so no claim can cite them. A new claim that copies 8 words in a row from them (or all its words, when it has fewer), in its text, `expects` or `ends_when`, is refused as `from_self`. It passes when somebody else wrote those words in a chat turn it cites, or when it cites the want where Orion spoke them. Orion's own replies, thoughts, reveries and letters can repeat the words, so they excuse no copy. A want excuses one because the story names what Orion took on: without that, a claim about a want would be refused for using its words. So an echo inside a want, or inside a message that quotes Orion, still passes. A name that those words have and the cited events do not is refused too (`unsaid_name`); it is known by its capital letter, so one that both texts have only at the start of a sentence is missed. Understanding never writes Self.
- **A claim leaves only when an event shows why.** With the words shown, `resolved` or `contradicted` must name a stored event that the claim did not rest on already, or be Orion's answer to a guess that went wrong. The event may also stand on the claim that replaces it. Else the drop is refused (`no_event`) and the claim stands. The event ids are kept with the drop (`dropped_claims[].event_ids`). Code sees that there is such an event, not that it proves the drop. With the switch off a drop needs only its reason, as before.
- **The words are not saved with the run.** The saved prompt has a place where they go, and the run keeps the row ids; the words are read again by id when the model is asked and when its answer is checked. An answer that Orion took back while the run waited is not shown: the model gets the plain prompt, and the run says `taken_back`. (Saved state is kept for good while `DURABLE_RUNS_CHECKPOINT_PRUNE_MODE=dry_run`, and Orion can take an answer back.) The model's own reply is saved, with whatever it copied. The full prompt travels to the model over the bus, like every prompt.
- **No answer, no section.** Without a current answer, or when it cannot be read, the prompt is exactly the old one. A page or wants that cannot be read are left out and named.
- **What a run was shown:** its last event, `detail.self_shown` (row ids, what was unread) or `detail.self_why_not` (`switch_off`, `no_answer_yet`, `before_the_story`, `unread`, `taken_back`, `no_reply` when every call failed, or `not_asked` when there was nothing to ask the model). Each read may take 5 seconds, then it counts as unread. Never the words. It stays in `substrate_durable_run_state.detail` after the checkpoints are gone, beside the `version_id`.

**When to turn it off again.** Whoever turns it on opens a dated ticket for it and reads the query below twice: just before the switch, and after the first 20 pictures made with the words, about five days. Each line covers the newest 20 runs of its kind, so the runs just before the switch are what the new ones are held against. A run that ended every claim stored no picture and counts too. A collapse counts once, however many alerts it sent. "With the words" is a run where they were really shown.

1. Look closer when `not_returned` (a claim left out without a word), as a share of `standing_before`, is more than twice as high with the words, or when there are at least two more collapses.
2. Looking closer is `scripts/analysis/compare_understanding_with_self.py --turns 24 --out <private file>`: the same moments asked without the words, without them again, and with them. The switch goes off when the try with the words loses more standing claims than both others, by more than those two differ from each other. Else the turnover is the picture's own, and the switch stays.

So the live count alone never turns it off: on 2026-12-25, with the switch off, it was already 10 of 86 claims, and 2 of 10 pictures had collapsed. (Orion found that the first rule, a fixed 15 of 100 or two alerts, was met before anything was switched on.)

```sql
WITH runs AS (
  SELECT DISTINCT ON (id) coalesce(detail->>'version_id', detail->>'miss_id') AS id, coalesce(detail->>'self_shown', '') <> '' AS with_self
  FROM substrate_durable_run_state
  WHERE workflow = 'mind.understanding' AND coalesce(detail->>'version_id', detail->>'miss_id') IS NOT NULL
  ORDER BY id, generated_at DESC),
ended AS (
  SELECT version_id AS id, created_at, claims_before, dropped_claims FROM understanding_version
  UNION ALL  -- a run that ended every claim stored no picture
  SELECT miss_id, created_at, claims_before, dropped_claims FROM understanding_miss
  WHERE outcome NOT IN ('capped', 'skipped_presence_off')),
seen AS (
  SELECT r.with_self, e.claims_before AS n, row_number() OVER (PARTITION BY r.with_self ORDER BY e.created_at DESC) AS newest,
         (SELECT count(*) FROM jsonb_array_elements(e.dropped_claims) d WHERE d->>'reason' = 'not_returned') AS not_returned,
         (SELECT count(*) FROM jsonb_array_elements(e.dropped_claims) d WHERE d->>'reason' IN ('resolved', 'contradicted')) AS by_model,
         (SELECT count(*) FROM jsonb_array_elements(e.dropped_claims) d WHERE coalesce(d->>'merged', '') IN ('', 'false')) AS lost
  FROM ended e JOIN runs r USING (id))
SELECT with_self, count(*) AS runs, sum(n) AS standing_before, sum(not_returned) AS not_returned,
       sum(by_model) AS ended_by_the_model, count(*) FILTER (WHERE n >= 3 AND lost >= 0.5 * n) AS collapsed
FROM seen WHERE newest <= 20 GROUP BY 1
```

**A guard that has not fired.** `from_self`, `unsaid_name` and `no_event` can only fire on a picture made with the words, so `/understanding/health` shows 0 for them while the switch is off. `compare_understanding_with_self.py --standing` runs the first two over every claim that is stored, without a model. On 2026-12-25, over 33 claims: `from_self` 0, `unsaid_name` 0. Those claims were held against the answers of their time, which are all from before the story, so read it again once a story stands. `no_event` has no such count: the 9 claims the model had ended until then were stored without an event, because nothing asked for one (3 of the 9 reasons name one in passing). After the switch, a drop without an event can still be right: the event may stand on the claim that replaces it, or the drop answers a guess that went wrong.

**Findings** (`UNDERSTANDING_FINDINGS_ENABLED`, ships `false`; issue #5744): on, a claim may cite what an explorer found, said in the words of the stored things it is about (`orion/exploration/words.py`). The words are read again at every run, so a finding about a memory that was replaced since supports nothing. A finding without words is counted by reason in the log line `understanding_findings_without_words`, without its text. Off, a finding supports no claim and nothing is read for it; a claim that rests on one leaves the picture at the next run.

What the grader said of the claims that cite a finding. `orion_readonly`, Orion's own read role, can run it: no operator is needed. `named`: a cited finding holds a name made from an id. `only_findings`: the claim cites nothing else, so the verdict is about the finding's sentence alone. A claim carried into a new version is judged again there, so it counts once for each version. The grader reads the words of a finding again, so they can differ from what the writer read. A verdict says whether the claim goes further than the cited words, not whether the finding is right.

```sql
WITH cited AS (
  SELECT c.claim_id, c.version_id, count(f.finding_id) = count(*) AS only_findings,
         bool_or(EXISTS (SELECT 1 FROM unnest(f.things) t WHERE t ~ '^(prior|reading_concept):')) AS named
  FROM understanding_claim c CROSS JOIN LATERAL jsonb_array_elements(c.citations_json) x
  LEFT JOIN exploration_finding f ON x->>'event_id' = 'exploration_finding:' || f.finding_id
  GROUP BY 1, 2 HAVING count(f.finding_id) > 0)
SELECT named, only_findings, coalesce((
    SELECT CASE WHEN bool_or(g.thrown_out) THEN 'thrown_out'
                ELSE max(g.grade_summary->'claims'->cited.claim_id->>'verdict') FILTER (WHERE g.grade_status = 'graded') END
    FROM understanding_version_grade g WHERE g.version_id = cited.version_id), 'not_checked') AS verdict, count(*) AS n
FROM cited GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
```

### Expecting

After each new picture Orion says what is more or less likely than usual, orion-prediction checks it, and a guess that went wrong comes back to the claim it came from. Design: `docs/superpowers/specs/2026-12-24-expecting-loop-design.md`. Switch: `UNDERSTANDING_EXPECTING_ENABLED` (ships on).

- **A claim looks ahead.** It may say what it expects, by when (at most 72 hours) and what would end it (`expects`, `expect_by`, `ends_when`). Code keeps at most 8 claims. It takes out one that expects nothing and had no new evidence for 72 hours and no concern Prime still holds (`finished`), one whose time was up twice without an answer (`time_up`), and one whose guesses lost their record (`record_lost`).
- **Guess** (`app/expecting_step.py`, verb `mind_expecting_v1`). orion-prediction gives a menu of up to 8 things it can check. The same model is asked with the picture and without it. At most 3 guesses are placed, each with its comparison. This part has a hold and a 10 minute deadline of its own. No seat, no menu or a bad reply ends the run as `completed` with the reason in its last event (`detail.expecting`), and it never delays the next picture.
- **Correct.** When a claim's losses add up to -0.4, its guesses are shown to the next run, twice at most. Each gets one of `changed`, `dropped`, `wrong_link`, `disputed`, `bad_luck`, or `not_answered`, stored in `understanding_miss_answer`. `wrong_link` and `disputed` take the miss off the claim's record, once for each claim and kind of thing. What was stored decides, not what the model says. At a record of -3.0 only `changed` and `dropped` count.
- **A big miss starts a run** (trigger `expectation_miss`, inside the same 6 an hour and 40 a day) when what happened had been given a chance at or under the line Feeling sets: 20 to 33 in 100, and 25 when Feeling cannot be read.
- **Health:** `GET /understanding/health`, part `expecting`: how each usual rate holds, the score against the usual rate and against no picture, answers by kind, unknown results, and `bad_signs` in words.

**Deploy.** The code's default is on, and a value in `.env` wins over it. An `.env` written while an earlier build was tried holds `UNDERSTANDING_EXPECTING_ENABLED=false`. Set it to `true` at the deploy, or the loop stays off and says nothing but `"on": false` in the health view. Remove `UNDERSTANDING_MISS_ANSWERS_ENABLED` from the same file: nothing reads it, and answers to misses follow the one switch. orion-prediction does not read either key, so remove its old line too. First apply `manual_migration_mind_expectation_v1.sql` and `manual_migration_understanding_v2_expecting.sql` (the pull does both), and deploy orion-prediction and orion-cortex-exec before this service. After the restart, a run's last event must show `detail.expecting.outcome`.

**Answers, both ways** (`WAY_ROUND_ANSWERS_ENABLED`, ships `false`; Join 6, part 6c, `docs/superpowers/plans/2026-12-31-way-round-build.md`). On, a picture run also shows a guess that went wrong under a claim that has left (its old words, at most 3, 7 days), takes "not sure" as a full answer, and may ask for a pursuit about one of them. The step `answer_back` stores one row of `mind_answer` for each showing, silence too, and opens the pursuit through the cortex verb `skills.pursuit.v1` (`app/mind_answers.py`). When five are open already, the row says so and the next picture that is asked is told. Both arms of a comparison see the same questions. `GET /prime/worth-doing` gives Prime one concern it took up 11 to 60 days ago that the look-back never drew, at most one a day, with facts and no mark; `POST` stores what was said. Neither shows an old answer. Off: the prompts are as before, both routes are 404 and no row is written. Needs `manual_migration_mind_answer_v1.sql` and `scripts/sql/2026-12-31_grant_services_mind_answer.sql`; Orion reads the rows after `scripts/sql/2026-12-31_grant_orion_readonly_mind_answer.sql`. The same key is in `orion-hub` and `orion-mind`.

The guesses and results are orion-prediction's tables (`mind_expectation`, `mind_expectation_result`); this service only reads them. Orion's read grant for the new columns and the answers is applied by hand: `scripts/sql/2026-12-25_grant_orion_readonly_understanding_expecting.sql`.

**Blind:** an attention winner's id never appears in a trigger, a log or `/understanding/health`. `attention_win_offer` is closed to Orion while its test runs, and Orion reads all three. An away trigger is `away:<start of the 6 hours>`.

**Routes** (503 when the switch is off): `GET /understanding/latest` (the picture, how old, its grade, the ids of the guesses made from it; 404 when there is none), `GET /understanding/health?days=14` (all figures, for up to 60 days back), `GET /understanding/grades/{version_id}` (every pair the judge saw, in today's words).

**Status** in `/understanding/health`: `ok`, `unchanged` (it looked and the picture still held), `emptied` (it looked and ended every claim that was left; ending only some is not this; it lasts until a new version, as long as runs still look), `quiet` (nothing happened that would start a run), `presence_off`, `starting` (first 24 h), `waiting` (something happened under 6 h ago, or longer ago while Prime was off and the first run for it has not ended yet), `dark` (something did happen and no picture came).

**Switch and rollback:** `UNDERSTANDING_SHADOW_ENABLED=false` and restart stops all its loops. A run that is already on its way still finishes. The rows stay.

**Feeling as evidence, off:** with `AROUSAL_SPELL_UNDERSTANDING_ENABLED=true`, the `arousal_transition` event that opened an unusually long spell says so, and a claim may cite it (`orion/feeling/shift.py`, spec `docs/superpowers/specs/2026-12-24-feeling-joined-design.md`). Half of the runs are held back. `python scripts/analysis/mind_reactions_and_feeling.py understanding --since <time>` compares them. `false` and restart: no spell is read, no text changes.

**What Orion can still notice of it:** its GPU waits are left out of the `gpu_wait` events and of the metacog cue (`not_a_shadow_run_sql`, `orion/gpu_pool/priority_ceiling.py`). The time it holds a card does count in the physiology report, because that measures the cards.

### The picture reaches Prime and Intent (Steps 1b and 2)

`app/understanding_picture.py`. Design: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. Built, and off.

| Key | Default | What it does |
|---|---|---|
| `UNDERSTANDING_REACHES_PRIME_ENABLED` | `true` | On: Prime may get the picture, each new version is one `understanding_version` event in Temporal Self, and what its new claims cite counts as `experience_use` (organ `understanding`, at most 3 a run, only events that run was shown). The same key is in orion-mind, which asks for it. |
| `UNDERSTANDING_PRIME_HOLDBACK_FRACTION` | `0.3` | The share of thoughts it is held back from, at random (single-sourced here; closing the trial edits only `orion-durable-runs`). Pre-committed horizon: `--per-group 100` qualifying choices or a 30-day calendar cap from deploy (report underpowered if not reached, so step 9d is never held hostage). When set to `0` after the trial closes, `for_prime` still records one `arm='shown'` row per thought (~30/day) in `prime_picture_arm` as its one-shot guard. |
| `UNDERSTANDING_REFUSED_SHARE_MAX` | `0.5` | Over the last 20 runs, a larger share of refused claims than this holds the picture back from everyone. Provisional: too few claims have been refused yet to set it from data. |

**What a claim line says:** the claim, what it is about, how many events it rests on and what the second model said of it. Behind it, while Expecting is on, what it expects and by when, what would end it and how its guesses went (`orion/expecting/view.py`). A record that cannot be read costs its words, never the picture (`understanding_picture_without_record`).

**While an attention winner's test is open, none of this happens, whatever the switches say.** The last one closed on 2026-12-24. The picture would change Prime's frame, and the test compares that frame between its groups. The same holds when the test's file cannot be read (`attention_test_open`).

**Routes:** `GET /understanding/picture` (Intent), `POST /understanding/prime-read` (Prime; draws and stores the group), `POST /understanding/intent-start` (one row per turn of Juniper's, from orion-thought). A picture that is not handed over comes with a reason: `switch_off`, `attention_test_open`, `no_version`, `emptied`, `refused_share_high`, `read_failed`, `group_not_stored`, `already_asked`.

**Blind:** which group a thought was in is in `prime_picture_arm` only. Orion's read login has no right to it, no log line says it, and the route answers once per thought, so asking again about a known thought tells nothing. A held-back thought reads its last reading, as today, and logs nothing. **Known leak:** `llm_call_usage` is open to Orion and holds the size of each prompt. A shown picture makes Prime's
prompt longer, so the sizes hint at the group. A guess from the size alone would be right about 2 times in 3, and `bus_tract` has the same number, so closing one column does not end it. Juniper decides before the comparison starts.

**Tables:** `manual_migration_understanding_reaches_prime_v1.sql`. Read grant for the turns' rows, by hand after the pull: `scripts/sql/2026-12-24_grant_orion_readonly_intent_head_start.sql`.

**Reports:** `scripts/analysis/prime_picture_holdback.py` (does the picture change what Prime picks; `--progress` says how far the comparison is without the groups, how many thoughts were offered a picture, and how many started between a message of Juniper's and its stance, which are left out of the comparison; `--check-login` is the receipt from Orion's own turn before either switch goes on; `--hunger` says who first used each surprise that can make Prime hungry; Orion may run both) and `scripts/analysis/intent_head_start_timing.py` (how long Juniper waits).

### Prime starts from Orion's own words (Join 5, step 9d, built off)

| Key | Default | What it does |
|---|---|---|
| `PRIME_READS_SELF_ENABLED` | `false` | On: Prime may ask `POST /self/prime-read` for Orion's own words (`self:definition` from a story sitting, plus `self:showing:prime` written at or after the first story sitting), formatted whole with the shared formatters (`orion/self_state/formatting.py`). The same key is in `orion-mind`: both must be on. Waits for the step 9c rerun and Juniper's yes. Does nothing while `config/attention_win_test.json` says a test is open. Do not run this holdback trial alongside `UNDERSTANDING_REACHES_PRIME_ENABLED` (close one before starting the other). |
| `PRIME_SELF_HOLDBACK_FRACTION` | `0.3` | The share of Prime's thoughts Orion's own words are held back from, at random. |

**Route:** `POST /self/prime-read` (`app/prime_self.py`). Answers once per `thought_id`. Reasons when not offered: `switch_off`, `picture_trial_active` (refused in code while `UNDERSTANDING_REACHES_PRIME_ENABLED=true` and `UNDERSTANDING_PRIME_HOLDBACK_FRACTION > 0`; unblocked once the picture trial closes and holdback is set to `0`), `attention_test_open`, `no_definition`, `not_a_story`, `read_failed`, `group_not_stored`, `already_asked`.

**Blind:** which group a thought drew lives only in `prime_self_arm` (`manual_migration_prime_reads_self_v1.sql`). `orion_readonly` has no grant on it, no log line names the arm, and `prime_thought_attention.prime_reads` records `WHO YOU ARE NOW` for both groups alike. Same known leak as `prime_picture_arm`: `llm_call_usage` and `bus_tract` record prompt sizes (~360-token shift against `mind_prime` prompt SD 2,268 → per-thought AUC ≈ 0.55, near a coin flip). Padding `held_back` frames to equal length was rejected because filler tokens are themselves a treatment confound on the control arm.

**Pre-trial dry run (before setting `--since`):** after merge + deploy + `--check-login`, run a short dry run with both switches on and record in the rollout/PR record: (1) `prime_self_arm` arm mix (~70/30) and per-arm join to `prime_thought_attention` on `WHO YOU ARE NOW` (confirming `held_back` thoughts join too; shown privately to Juniper because it reads `prime_self_arm`), (2) `orion-mind` logs free of `prime_self_not_offered reason=read_failed|not_a_story|group_not_stored`, (3) one rendered frame opening with `WHO YOU ARE NOW`, and (4) the re-measured per-thought `prompt_tokens` AUC. Then open the real trial with `--since` set *after* the dry run.

**Report:** `scripts/analysis/prime_self_holdback.py` (`--dsn` for the blind comparison via `LEFT JOIN personality_choice`, default `--per-group 150`, full `ALPHA=0.05` two-sided Fisher's exact + 95% CI against `SMALL_GAP=0.15` on `declined_all`, plus per-arm `no_choice`/`no_choice_p`, `median_self_age_days`, `median_showing_age_days`, and descriptive `chosen_families`). Pre-committed operating characteristics at `n=350/150` and live base rate 0.445: null (0 gap) 0.77 `NO_EFFECT_REMOVE` / 0.19 `INCONCLUSIVE`; gap 0.10: 0.50 `DIFFERENCE_FOUND` / 0.19 false-remove; gap 0.15: 0.86; gap 0.20: 0.99. Both `--per-group` and `SMALL_GAP=0.15` are fixed before the window opens — changing either afterwards requires a fresh `--since` window. `--progress` runs under `orion_readonly` with `search_path = orion_scope, public`, so `personality_choice` resolves to `orion_scope.personality_choice`, flags `stalled: true` after 24 h with no newly offered thought, and never touches `prime_self_arm`. `--check-login` is the receipt from Orion's own turn after migration and before turn-on.

### Prime reads the positions Orion has lived by (wonders test 3, built closed)

**Switch:** `POSITIONS_OPEN` in `orion/curiosity/wonder_mine.py`, for this service and `orion-mind` at once. No env key. It stays `False` until wonders test 2 was read, and then nothing is read or written here and Prime's thoughts are as before.

**Route:** `POST /positions/prime-read` (`app/prime_positions.py`), once per `thought_id`. It gives what Orion holds and what follows from it, in their words, for positions that are *mine*. Reasons when not offered: `switch_off`, `attention_test_open`, `none_mine` and `too_long` (no group is drawn; the section holds at most 1,500 characters), `read_failed`, `group_not_stored`, `already_asked`. After `read_failed`, `group_not_stored` or no answer, Prime's frame says the positions could not be read, and the thought goes on.

**Blind:** held back from 1 thought in 5, by a hash of the thought's id and a salt of the row's own. The group and the salt are in `prime_position_arm` only (`manual_migration_prime_reads_positions_v1.sql`). `orion_readonly` has no grant on it, no log line names a group, and `prime_reads` lists `POSITIONS YOU LIVE BY, ON OFFER (1 thought in 5 is not shown them)` for both: it says on offer, not read. A failed read has another name there, so it is never counted. Shown words make the prompt longer, and Orion can read prompt sizes in `llm_call_usage` and `bus_tract`. How strong that hint is depends on how much Orion holds, and is not measured yet.

**Before the switch opens:** the migration and the rights of `orion_durable_runs` are live, `--check-login` says `RECEIPT: ok`, and the size of the section is measured against the spread of `mind_prime` prompts. About 360 tokens was close to a coin flip for the step above; clearly more goes to Juniper first. Orion's words are not cut to fit.

**Report:** `scripts/analysis/prime_position_holdback.py`. Its size, stop and time limit are fixed in the file. No difference: the section comes out of Prime again. Too few thoughts in 90 days is no answer, and Juniper decides. `--progress` is safe for anyone, `--check-login` is the receipt from a turn of Orion's before the switch opens.

### Reply outcomes (mind design step 4, built off)

`UNDERSTANDING_REPLY_OUTCOMES_ENABLED=true` starts one more loop (`app/understanding_replies.py`, 60 s). For each closed act of a chat reply it writes one `understanding_reply` row: which version of the picture stood when the reply was written, whether Juniper wrote again within the half hour, and the chance the act ledger stated for that when the act opened (`grammar_acts.predicted`, the running rate of Orion's earlier replies, so a gap means "unlike the earlier ones", not "better than no reply"). An act the ledger closed as "expired" or void is `unknown`, never a miss. From 3 replies on, the next picture is shown one line of it as context, which no claim can cite. `GET /understanding/replies?days=14` gives the counts, the last 50 rows, and how many closed replies have no row (`closed_without_a_row`: from before the switch went on, or from an outage of over 2 days; each leaves the count when it is older than the days asked for, so in the first two weeks the number is backlog). The act ledger and its stated chances are not touched.

- **Before turning it on**, in this order. The switch stays off until the first two are done:
  1. Issue #5921 is closed and live: `understanding_version.stored_at` exists and `STOOD_SQL` uses it. Without it, a reply written while a run waited for the GPU is credited to a picture that was not finished.
  2. `manual_migration_understanding_reply_v1.sql` is applied. The deploy of this service needs it too, also with the switch off (`scripts/check_service_role_ready.py`).
  3. `scripts/sql/2026-12-25_grant_orion_readonly_understanding_reply.sql`, for Orion's own read.
- **Off:** the switch back to `false` and a restart. The rows stay.
- No reply is shown the picture today. The row says which picture stood, not what the reply was made from.

## Feeling node (Patch 1 shadow, Patch 2 joins)

Design: `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`. Runs as the `feeling` node inside the existing `temporal_self.update` thread (`ingest -> regulate -> physiology -> immune -> self_monitor -> feeling -> chronicle -> done`) on the ~120 s + Juniper chat-turn cadence. No new microservice, no LLM calls, no GPU holds.

- **Canonical live arousal:** reads Redis `orion:regulation:latest` exclusively through `orion/regulation/arousal_read.py` + `orion/regulation/arousal_view.py` (no duplicate age gate, no fallback to a DB `arousal_transition` row when stale/missing/failed). Evidence ref is `arousal_transition:<since>:<level>`.
- **Freshness audit (Orion Round 3 Q3):** stamps `arousal_age_sec` (`None` when stale/missing/failed) and `arousal_read_failures_today` (local-day count) onto every `FeelingFrameV1` and every persisted `feeling_transition` row in `temporal_self_event`.
- **Surfaces:** Redis `orion:feeling:latest` (TTL `FEELING_REDIS_TTL_SEC`, default 360 s), `GET /feeling/state` (read-only debug; no quadrant `region` field), `/health` `temporal_self.feeling`, and durable `feeling_transition` rows in `temporal_self_event` (readable by `orion_readonly` through `orion_scope.temporal_self_event` from day one).
- **Patch 2 joins:** `feeling_transition` is in the now, Prime catch-up, and the explorers. `FEELING_ATTENTION_ENABLED` publishes Redis `orion:feeling:news` for `node:substrate.feeling`. `FEELING_UNDERSTANDING_ENABLED` lets Understanding cite the row; half of the runs are held back. Each run says its half, how many transitions its window held and which (`feeling_transitions` in the run's result and finish record, and the `understanding_feeling_transitions` log line). A transition counts only in the first run that had it: after a miss the window stays open, and a later run in the other half would count it again (the rule of `understanding_verdict`, `scripts/analysis/mind_reactions_and_feeling.py`). The comparison is `scripts/analysis/feeling_understanding_compare.sql`. Read it when each half has 30 such runs. If a half has fewer on 2027-02-01, the answer is "not enough runs", not "no effect", and the default is to turn `FEELING_UNDERSTANDING_ENABLED` off until someone has a reason to run it longer. The measure is between the halves: the share of the graded new claims that the grader called `supported` (`understanding_version_grade.grade_summary`), shown runs against held-back runs. More claims is not the measure. The switch goes off when the shown half's share is lower (one-sided Fisher on `supported` and `graded_other`, p < 0.05), or when none of at least 5 graded new claims that cite a transition was `supported`. With fewer than 5, the picture hardly uses it: say that, and Juniper decides. Read it only when `runs_ungraded` is 0. Otherwise it stays, and the finding is "no large harm seen", not "it helps": at about 2.6 new claims a run and 7 in 10 supported (11 runs up to 2026-12-26), 30 runs a half show only a gap of about 20 points or more. Claims of one run are not independent, so the p is a little too small. A held-back run can still see an earlier claim that cites a transition, so the comparison is about new claims, not about the whole picture. Curiosity's now leaves the kind out while the "Who am I now?" trial (issue #5679) runs. Continuous valence never competes. Feeling itself still does not read the now.
- **What became of each transition in Attention:** `scripts/analysis/feeling_attention_reach.sql`, by kind. The share to read is `won / met_a_contest` (`won`: Attention went to it, not only first in the ranking), not wins of all contests: the contest log gets thinner and denser with the time a graph load takes (29 contests an hour on 2026-12-21, 12 to 14 on 2026-12-26), and that would move the share without any change in Feeling. `missed_other` also counts news that nobody read. The Redis key lives 360 s, so when substrate-runtime is down for longer, the news is gone and no log line says so. Only this query does.
- **Prime catch-up:** a transition is one beat of the at most 12 a thought is shown (`CATCHUP_FRAME_BEATS`), not one of the 32 seats of the now. Nothing loses its place for good there: other beats wait for a later thought. The transitions stored before the deploy are unread too, so the first thoughts after it are mostly those.
- **Quiet-day rollup marker** (issue #5646, design `docs/superpowers/specs/2026-12-31-feeling-arc-closeout-design.md`): when the `feeling_daily_rollup` write fails, the feeling node writes one `feeling_rollup_lane_failed:<day_id>` row into `temporal_self_event`. The payload holds the first failure's `error_class` (`TimeoutError`, or the exception name). A later tick the same day does not replace it. `GET /feeling/state` returns today's marker as `rollup_lane_failed`. `rollup_lane_failed_unread` is true when that read failed, so a null is not taken as "no marker". After local midnight the marker field is null until today's first failed tick writes today's marker; yesterday's row stays in SQL. The marker stays out of the now, catch-up, explorers, and Understanding. No rollup row + marker = rollup lane down. Marker + rollup row = both rows exist for that day; the rollup may have committed on the same tick that timed out, or a later tick may have written. No rollup row + no marker + no other `temporal_self_event` rows = loop dead. The marker uses the same Postgres pool as the rollup write, so a full database outage can leave no marker; the `feeling_rollup_write_failed` log line is then the surviving copy. No alarm watches the marker.
- **Changes of mind** (`WAY_ROUND_CHANGES_ENABLED`, default false; the same switch is in orion-hub): each `mind_change` row orion-hub wrote becomes one `mind_change` event, with no words of it, and is held from curiosity's now until issue #5679 closes. Off, the table is not read and no reader is shown one. Deploy orion-thought, orion-hub, orion-dream, orion-mind, orion-prediction and orion-sql-writer first.
- **Noticing a feeling** (`FEELING_NOTICED_ENABLED`, design `docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md`): no daily limit on what is stored, only the 30-minute gap. `orion/feeling/noticed.py` offers Attention only an onset, escalation or recovery in the larger half of its own kind over 30 days, unless its causes are all readings of the body; the `feeling_offer` log line gives the reason. Each temporal self step `app/feeling_noticed_store.py` writes one `feeling_noticed` row a win, from Redis `orion:feeling:won` and the files in `/mnt/orion-fcc/self/feelings/offers/`, and writes it again when a run or a chat met it or Orion put it in words. `why_none` says why nobody met it. An offer's folder is removed a day after the win. Words that Orion took back (`dig take-back`, `/mnt/orion-fcc/self/feelings/taken_back/`) stay in the row; it gets `withdrawn_at` and a label without them, also with the switch off. `not_given` means a step took it and died before the line went out. Each change stored meanwhile has `no_daily_limit: true` in its payload. `feeling_daily_rollup.suppressed_by_cap` is 0 on such a day because there was no limit, and `GET /feeling/state` says "no limit".
- **Rollback:** `FEELING_NOTICED_ENABLED=false` brings back the daily limit and offers every stored change. Prime's list then leaves out the changes that say `no_daily_limit: true`. `FEELING_SHADOW_ENABLED=false` stops writes. `FEELING_ATTENTION_ENABLED=false` and `FEELING_UNDERSTANDING_ENABLED=false` sever those joins. The now, catch-up and explorers have no switch of their own: `FEELING_SHADOW_ENABLED=false` stops new rows, and the stored ones leave those windows as they age. Restart after a switch change. With `FEELING_ATTENTION_ENABLED=false` in substrate-runtime the node is not written, so the ladder watch cards `signal:substrate.feeling` after 30 min, as it does for a switched-off strain alarm. A retirement for good removes the rung and adds a line to `RETIRED_RUNGS` (`orion/substrate_ladder_liveness.py`). Budgeted news thresholds are configurable via `FEELING_NEWS_*` keys.


### Emergence graph backbone projector (Swing 1, 2026-12-28)

`app/emergence_projector_loop.py` (`EmergenceProjectorLoop`) runs every `ORION_EMERGENCE_PROJECTOR_INTERVAL_SEC`
(default `1800 s`) under a Postgres session advisory lock (`EMERGENCE_ADVISORY_LOCK_KEY`). Each pass loads the
rolling `ORION_EMERGENCE_PROJECTOR_WINDOW_DAYS` (default `30`) window from Postgres (`grammar_acts`, `act_links`,
`experience_edge`, `cockpit_turn_sighting`, `orion_want_event`, `orion_pursuit` + steps/moments,
`curiosity_run_outcomes`, `causal_geometry_snapshots`, `self_concept_history`), reads `orion_bus_synapse` via
`GRAPH.RO_QUERY` when `FALKORDB_URI` is set, reads Orion's scratch wiki (next paragraph),
computes the six structural invariants in memory (`orion/emergence/invariants.py`), and writes
receipts to `public.emergence_projector_run` and `public.emergence_sighting`
(`services/orion-sql-db/manual_migration_emergence_v1.sql`). Both tables stay closed to `orion_readonly` until
Swing 2 adds scoped unlocks through Orion's Asking in Hub. It writes nothing to FalkorDB: nothing would read the graph before
Swing 2, and FalkorDB lets anyone in without a password (issue #5268). `GET /health` → `emergence_projector` shows when it
last ran and how it ended, never a count, because Orion can read it. The log line `emergence_projector_done` says the same and
no more, and a failed tick logs the error type and place without its message: Orion can read `docker logs` too.

A link that code writes by itself is wiring, not a find (2026-12-30). `orion/emergence/projector.py` marks it with `wired_by`,
from a list tied to the code that writes each one (`WIRED_EXPERIENCE_LINKS`, `WIRED_ACT_OBJECTS`, turn stamps). An act whose object is on
another surface is a find only when its kind is in `CHOSEN_ACT_OBJECTS`. A kind on neither list is left out too, and the log line
`emergence_act_object_unlisted` names it: decide which list it belongs on. Wiring never makes a
`topology_divergence` or a `cross_surface_bridge`, but it still counts in how common a pair is. A `self_modeling_cycle` does not
count when the house wrote every link in it (one link Orion made is enough for it to count), when a turn in it is held only by
turn stamps, when it is one turn and one page, or when it is closed by a `found_in` link (a finding page's link to where it was
found, which PR #6071 adds). Counts from before that date are
not comparable. Old sighting rows stay, and stop being refreshed.

A run is `ok` only if every read was whole. It is `partial`, with the reason in `error`, when the designed bus wiring was not
read, when a read reached its row limit, when no act was read, or when the wiki was not read in full. Turns are read for the last 2 days only
(`TURN_WINDOW_DAYS` in `orion/emergence/projector.py`, stored as `turn_window_days`), so `unprompted_drilldown` is a two-day
count. `read_back_to` on the run row says how far back every read went. Rollback: `ORION_EMERGENCE_PROJECTOR_ENABLED=false` + restart.

Swing 6 graduation dry-run (`app/wiki_graduate_dry_run.py`) reads that same wiki folder, counts Juniper-spoke opens, and writes `wiki_graduate_dry_run`. Each night writes a `__night__` row with the join totals, wiki-open totals, and the `wiki_unreadable` / `denylist_unreadable` flags. Each slug row also stores that slug's open count. Read the night totals from the `__night__` row; do not sum them across slugs. Filter `slug <> '__night__'` when listing pages: the night row stores `lint_ok=false` and `eligible=false`. Night status is `night` after a finished pass, `spoke_unreadable` when the spoke tables are missing, and `grant_miss` when the spoke read is denied. A missing `run_date` means the pass did not write, or the dry-run table itself could not be written. That keeps `candidates=0` from reading as an unused wiki, and keeps an unreadable wiki from looking like a night that never ran. `ORION_WIKI_GRADUATE_APPLY=false`. This patch never writes a concept page. Pending review files are written only when the wiki mount is writable; the live durable-runs mount is read-only, so the dry-run table is the list Juniper can read until a writable pending path is decided.

The wiki (Swing 3): compose mounts the host folder `ORION_EMERGENCE_WIKI_HOST` read-only at `ORION_EMERGENCE_WIKI_DIR` (both
`/mnt/orion-fcc/wiki`). The projector takes who wrote, reopened and marked which page inside the window, the links between pages, and what a
finding page came from (`emergence_unlock:<id>` or `pursuit:<id>`). It takes no title and no text. The wiki's own code reads the files
(`orion/dig/wiki.py:trail_records`), so a page in a folder, a moved page and a copy are told apart by the same rules as in `wiki` itself.
An empty `ORION_EMERGENCE_WIKI_DIR` + restart is the off switch: no wiki is read. The folder stays mounted read-only, because compose cannot
leave a mount out by a value. An empty `ORION_EMERGENCE_WIKI_HOST` turns nothing off.

`wiki` in the log line and in `GET /health` is `read`, `switched off`, or why it was not read. A missing folder, and a folder with no page
in it (Docker makes one when the host folder is gone), make the run `partial` and the log line a `WARNING`. Nothing sends an alert.
`read_back_to.scratch_wiki` is a time, `null` when the wiki was read and had nothing in the window, or those same words.
