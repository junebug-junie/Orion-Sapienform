# Stage D build contract: what the processes find reaches Prime, and Prime's answer reaches them

Issue #5158, spec step 6. Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 7 to 9 ("the design" below). Where this page and the design differ, this page says so and why. One draft PR, one commit per task.

Juniper's yes (2026-12-16) covers the code, the draft PR and Orion's review rounds. It covers no migration, grant, role, deploy or restart.

## Who holds what

| Thing | Owner | Where | How others get it |
|---|---|---|---|
| Finding content | orion-explorer | `exploration_finding` (exists) | `GET /exploration/findings` on orion-explorer |
| Agenda: items, threads, Prime's answers, commissioned looks | orion-mind | Redis `orion:prime:agenda` (`PrimeAgendaV1`) | orion-explorer reads the key before every step. orion-durable-runs copies each changed item to `prime_agenda_item` |
| Why a thought woke, and the 8 a day | orion-mind | Prime's saved state, and the thought's wake data | recounted from `temporal_self_event` rows |
| The episode of a finding on the agenda | orion-durable-runs | `temporal_self_event`, source kind `exploration_finding` | Orion's now |

**Change from the design:** it calls orion-mind the only writer of `prime_agenda_item`. orion-mind has no database login that writes, so orion-durable-runs stores the rows, as it does for `prime_presence_event`. orion-mind still decides every value. Copy the pattern in `services/orion-durable-runs/app/prime_presence.py` (a nudge, a look every minute, `ON CONFLICT`, missed counts in health).

Every bus message is a nudge about a stored record. A lost one costs time, not work.

## Shared shapes: `orion/schemas/agenda.py` (register all; `extra="ignore"` so readers never blank)

- `AgendaFindingV1`, one entry of `GET /exploration/findings?since=<iso>&limit=<n>` (oldest first, with `more`): `finding_id, kind, things, evidence_refs, upstream, source_keys, linked_refs, hub_things, chain_id, started_by_prime, request_id, names_prime_act, region_id, region_status, surprise_kind, surprise_nats, independent, acts_checked, measure, measure_json, shares_with, replaces, found_at, label, start_ref, domain`.
  - `source_keys`: the evidence refs reduced with `one_source` (what fed what), plus `upstream`.
  - `linked_refs`: records one stored link away from its things, hubs left out, at most 60. A stored link only, never a name.
  - `hub_things`: its things joined to more than `HUB_OVER` others.
  - `label`: one line built by code from the finding. Never evidence.
- `AgendaDirectionV1`: `action` (`keep, set_aside, join, split, accept, narrow, widen, stop`), `prefer_refs`, `avoid_refs`, `domains`, `reason`, `at`, `by` (`prime` or `juniper`), `thought_id`.
- `AgendaItemV1`: `item_id, rev, thread_id, kind` (`finding, request, delegation, follow_up`), `finding_id, request_id, state` (`open, answered, expired, closed`), `owner, refs, start_ref, direction, opened_at, due_at, closed_at, outcome, reason, label, prime_answer` (`none_before_close` when the work closed first).
- `AgendaThreadV1`: `thread_id, core_refs, item_ids, supports, support_count, contradiction, ripe_reason, ripe_at, taken_up_at, state, no_join` (pairs Prime split, with what evidence each had), `opened_at, as_of`.
- `CommissionedLookV1`: `request_id, start_ref, domain, why, prefer_refs, avoid_refs, domains, asked_at, thought_id, thread_id, concern_id, state` (`asked, admitted, refused, done, expired`), `work_id, chain_id, reason`.
- `PrimeAgendaV1`: `schema_version, epoch, seq, as_of, items, threads, looks, directions, read_up_to`, `dropped`. Closed items stay 48 h, so the recorder cannot miss one. Caps are named constants and what a cap drops is counted.

## Rules (pure code, no I/O, no clock)

`orion/prime/agenda.py`:

1. **Joining the agenda.** A finding joins when it is a sentinel's `changed`, a contradiction, the answer to a look Prime commissioned, or shares a thing or a stored link with something Orion holds (the working context's held set, read from orion-durable-runs; if that read fails, Prime's own concerns and questions) or with another open finding. Any other is left off, and is looked at again when a new finding touches the same thing.
2. **Threads.** A finding joins the open thread whose **core** it touches through a shared thing or stored link. The core is the things of the thread's first finding and does not grow, so threads cannot chain into one. A hub is never a reason to join. Several fit: the most shared refs, then the oldest. Code never merges two threads. Only Prime joins or splits, and a split pair is not joined again until one of them has evidence it did not have then.
3. **Support.** Two findings are one support when they share an `upstream` or any `source_key`. A finding adds no support when its chain was started by Prime, when its grading record names an act of Prime's, when Prime set it aside, or when it is a deviation with `independent` not true or `acts_checked` of 0.
4. **Ripe** on: two supports (`thread:support`); a contradiction where one side bears on something Orion holds (`thread:contradiction`); a finished investigation (`thread:investigation_closed`, in the list, no producer until step 7b). A thread taken up by a thought is ripe again only on new support or a new contradiction.
5. **Expiry** at `AGENDA_ITEM_TTL_HOURS` (72) with the reason stored. Not for a finding whose region is still `changed`. Clocks stop while presence is OFF, as `stop_clocks` does.
6. **Answers** touch only threads and items the frame showed. A refused answer is kept with its reason.

**Nothing checked may not wake Prime.** This is still open for Juniper (issue #5158). Until her answer, a deviation with no act to check adds no support and reaches hunger as `independent=false` with `independent_unchecked=true`. One named constant.

`orion/exploration/direction.py`: what an explorer does with an answer, used before **every** step, choosing the start included.

- Avoided: out of the options of every later look from that start, until a record newer than the answer names it.
- Preferred: taken first, once. After a look has opened it, an ordinary option.
- Domains: options outside them are not taken. `stop`: the look ends as `stopped` with Prime's reason.
- A set-aside finding no longer counts as a use of what it opened.
- **Repeats (a choice the design did not settle).** A look that Prime or Juniper asked for, and a preferred start, is a repeat only of another asked-for look from the same start within 24 h; a look the explorers chose never blocks it, and while any look from that start waits or runs, it waits and is admitted when that one ends. Automatic looks keep the old rule, and asked-for looks count against them.
- A failed read of the agenda keeps the last one read and says so in health. It never means "no direction".

## Tasks

- **D0. Contract.** The schemas, both pure modules, channels, registry, migration `manual_migration_prime_agenda_v1.sql` (additive; must pass the post-pull allowlist), grant files (written, never run), presence additions.
- **D1. The agenda in orion-mind.** Reads findings on `orion:exploration:finding` and on the tick; saves the key; `GET /agenda`. New settings, all in `.env_example`, compose and settings: `PRIME_EXPLORER_URL`, `AGENDA_WAKES=true`, `AGENDA_DAILY_BUDGET=8`, `AGENDA_ITEM_TTL_HOURS=72`.
- **D2. Threads,** with an eval that replays stored findings and prints threads a day, ripe threads a day, the largest thread, and the same with found times shuffled. This is the metric gate's live check: if nearly every finding ripens something, support means nothing, and the PR says so.
- **D3. Agenda wakes.** Road order is hunger, change, agenda. Own list, at most 8 in any 24 h, kept out of the 24. Also held by: 300 s spacing, Juniper's turns, the self-monitor, the body bid, and a `strained` or `unknown` body. A ripe thread raises `gathering`; the ninth stays ripe and waits for the next thought. `AGENDA_WAKES=false` keeps findings and starts no thought.
- **D4. One episode per finding on the agenda.** `TemporalSourceKind` `exploration_finding`, a reader in `temporal_self_sources.py`, the organ's entry in `organs.yaml`. The row holds the finding's id and its label. Only a deviation also carries `surprise_kind, surprise_nats, independent`. The sentinels design's live guard ships as a check script, and as code that refuses such a row: `surprise_kind` outside `surprisal`/`kl`, or `independent=true` without a `scout_look` row with a complete grading record. Every list of source kinds (clocks, want families, labels, now) changes with it.
- **D5. The frame section** `WHAT YOUR PROCESSES ARE DOING`, in every thought, with the parts in the design's section 9. Counted from stored rows at that moment. An empty part says so; an unreadable part says that and is never counted as steady. The block's warm line is the first dropped.
- **D6. Prime's answers.** Several threads in one thought (keep, set aside, join, split, accept), and two new moves, `commission_look` and `steer`, under the same act ledger, self-monitor gate and limits as today's moves. `investigate` and `request_review` are not offered. At most one larger move per thought stays true.
- **D7. Explorers obey.** `direction.py` before every step; commissioned looks go first, chain `started_by_prime=true`; `request_id` through to the finding; work that closes unanswered stores `none_before_close`.
- **D8. Seeing it.** Hub panel, `POST /agenda/{id}/answer` for Juniper, `dig mind-now`, `dig thread <id>`, READMEs, design wording (below), PR report.

## Through cortex, or not

- **Not:** making, grouping, expiring and showing findings. They are always on and nobody chooses them.
- **Not:** keep, set aside, join, split, accept, steer. They are parts of the thought's answer, stored with its `thought_id`.
- **`commission_look` goes through cortex,** because it is an act Orion chooses ("look" in `contracts.md`). Verbs with no model call have live precedents: `skills.body.traverse.v1` and `skills.mesh.rest.v1`. The new verb is `skills.exploration.commission_look.v1`. orion-mind asks for it from the thought's ledger act; the verb's adapter in orion-cortex-exec sends the one typed request to orion-mind, which alone writes the agenda, and returns admitted or refused with the reason. No answer in time is `outcome_unknown`, never success, and is never retried. Deploy order gains orion-cortex-exec, before orion-mind.

## Not in Stage D

- Any model call by an explorer, investigations, replicant review (step 7).
- Explorers reading Orion's now. Code would pick the use and settle an open act with it (issue #5266).
- Context-led looks and `REPLAY_PASSED`. The items owed there stay on issue #5158.
- Ending the sentinels' shadow. `SENTINEL_HUNGER_ROAD` ships **false**, because the design opens that road only after measured checks. Its half mark counts only looks with an act to check (Juniper, 2026-12-16); the sentinels design's wording changes here.

## What D0 settled, and who reads each widened shape

**Added to the shapes above,** because a rule needs it:

- `GET /exploration/findings` also returns `regions` (how every region that ever made a deviation is now: `changed`, `stable`, `unread`) and `looks` (what became of the looks Prime asked for). Null means it could not be read. Each finding may say `chain_closed`. orion-mind asks from the earlier of `read_up_to` and 72 h ago, not only for what is new: a finding left off can join later only if it is read again.
- A direction names what it is about (`applies_to`: the start, the region, `work_chain:<id>`, `prime_request:<id>`) and the findings it set aside. A stop names only the work, never the start.
- An item has `epoch` and `n`, so the recorder can count one it never stored. Refused answers have their own list, so nothing can obey one.

**Channels.** `orion:exploration:finding` did not exist (Stage C added none), so D0 adds it: orion-explorer to orion-mind, ids only. `orion:prime:agenda` is new too: orion-mind to orion-durable-runs and orion-explorer, "look now". The design's `orion:exploration:request` and `orion:exploration:answer` are not added. Both are on the agenda, which the explorer reads before every step.

**Readers.** "Forbids" means an image built before this stage refuses the whole value.

| Shape | What is new | Reader | Extra field | An old image then |
|---|---|---|---|---|
| Prime's saved state, `orion:prime:state` (`PrimeStateV1`) | `agenda_thoughts_at`, left out while empty | orion-mind `app/prime_loop.py`, `app/prime_consent.py` | forbids | starts with no state, and its first save wipes the concerns: run `scripts/prime_state_to_plain.py` before a rollback |
| | | orion-hub `scripts/room_claude_context.py`, `orion/hub/turn_orchestrator.py` (through `orion/prime/block.py`) | forbids | no Prime block in the turn |
| | | orion-durable-runs `app/dream_day_store.py`, `app/needs_reader.py`, `app/experience_graph.py` | forbids | concerns read as unreadable |
| | | orion-harness-governor, through `orion/claude_tools/readers.py` `prime_now` | forbids | the tool says "Not available" |
| | | `scripts/report_promise_ledger.py`, `scripts/prime_state_to_plain.py` | reads plain JSON | no change |
| Presence, `orion:prime:presence:latest` and its message (`PrimePresenceV1`, `PrimePresenceEventV1`) | two values of `reason`: `thread_ripe`, `threads_settled`. No new field | orion-prediction `app/main.py`; orion-explorer `app/main.py` | ignores a field, refuses an unknown `reason` | takes Prime as OFF and starts no look |
| | | orion-durable-runs `app/prime_presence.py` | the same | stores no change until it is rebuilt |
| | | orion-hub `scripts/prime_presence_routes.py` (and `static/js/prime-presence.js`) | the same | shows Prime as not saving |
| | | orion-mind `app/prime_loop.py`, `app/main.py` | the same | starts a new epoch |
| Source kinds (`TemporalSourceKind`). D4 adds `exploration_finding`; D0 does not | one value | orion-mind `app/prime_loop.py`: `TemporalCatchupV1` (ignores fields), `TemporalHungerInputsV1` (forbids) | refuses an unknown kind | the catch-up page, or the hunger read, fails |
| | | orion-thought `app/temporal_self_cue.py`; orion-hub `scripts/curiosity_now.py`, `scripts/retro_commentary.py`; orion-durable-runs `app/dream_day_store.py` (all through `coerce_temporal_now`) | forbids, one item at a time | that one item is left out |
| | | orion-durable-runs (it writes the rows, and reads them as `TemporalSelfEventV1`) | forbids | not possible: the writer is the new image |
| | | orion-attention-runtime `app/goal_now.py`, `orion/dig/project_now.py`, `orion/prime/thought.py`, orion-hub `scripts/inner_sky_routes.py` (events) and `scripts/mind_atlas_routes.py`, orion-prediction `app/scouts/reads.py` | read plain rows | no change |
| | | orion-hub `scripts/inner_sky_routes.py` (explain) and `dig sky`, through `orion/sky_trail/refs.py` | refuses an unknown kind | 404 for that one row |
| | | orion-explorer `app/readers.py` (`CHRONICLE_KINDS` is every kind but `SKIP_KINDS`) | reads plain rows | no change |
| Finding rows (`ExplorationFindingV1`, table `exploration_finding`) | nothing | orion-explorer `app/store.py`, `app/coordinator.py` | ignores | no change |
| Finding message, agenda key and message (`orion/schemas/agenda.py`) | all new | orion-mind (message); orion-explorer, orion-durable-runs (key and message) | ignores | no old image reads them |

**For D4.** Explorers start from every source kind that is not in `SKIP_KINDS`, and the sentinels watch every kind that has rows. With `exploration_finding` in the chronicle, both would look at their own output. D4 leaves the kind out of both.

**The order this gives:** the migration and its grant; orion-durable-runs, orion-hub, orion-harness-governor, orion-explorer, orion-prediction, orion-thought in any order; orion-mind last. Only orion-mind can write the first new value of each kind: the agenda thoughts, the two reasons, and the agenda that makes orion-durable-runs store the first `exploration_finding` row. To roll orion-mind back: stop it, run `scripts/prime_state_to_plain.py`, start the old image. To roll a reader back, roll orion-mind back first.

## Deploy order, each with Juniper's yes

The migration and grants; then the readers (orion-hub, orion-durable-runs, orion-harness-governor, orion-explorer, orion-prediction, orion-thought); **orion-mind last.** D0 lists every reader of the widened shapes. Rolling orion-mind back needs its saved state readable by the old code: extend `scripts/prime_state_to_plain.py`.

## Done when

The list in issue #5158, as tests where a test can show it. The closed loop is shown by one test that runs the real coordinator, the real agenda and a scripted Prime answer end to end, against a throw-away Postgres: a find, a follow, a thread, an answer, and a next look that differs from the same look without the answer. Live it stays UNVERIFIED until the chain exists.
