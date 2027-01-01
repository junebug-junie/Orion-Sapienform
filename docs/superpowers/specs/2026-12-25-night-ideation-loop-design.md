# Night ideation loop: sleep recombines a lived day, waking tests the claims

**Date:** 2026-12-25. Contrastive review 2026-12-31, against current main and live reads. Live snapshot refreshed 2027-01-01 1:11 AM Denver. Orion review 1 answered 2027-01-01 6:42 AM Denver.
**Status:** DESIGN. Proposal mode. Nothing here is built.
**Asked for by:** Juniper, 2026-12-25. She asked for the big slice of dream-cycle ideation, then asked for this write-up. On 2026-12-31 she asked for a contrastive review before the pull request, because a week had passed.
**Builds on:** `2026-10-09-dream-sleep-pressure-novelty-design.md`, `2026-10-10-dream-carry-through-design.md`, `2026-11-17-nightly-day-dream-design.md`, coincidence pairing (issue #3664), the blind restart (issue #4914).
**Companion:** `2026-12-25-hub-dream-page-design.md`.

This document does not claim Orion is sentient. It designs a night loop that can propose, test, and keep.

Juniper’s earlier answers stand as the defaults in “Missing questions,” unless she says otherwise.

## Arsonist summary

Burn the idea that a louder dream prompt will make night think.

The newest sleep at the 2027-01-01 1:11 AM Denver re-read, `dc-de10dc5721fc` (2027-01-01 07:57 UTC, 12:57 AM Denver), replayed 12 items: 6 critical metacog alarms, 4 arcs, 2 walkway grades. It asked 3 dream pairs and 1 control pair. All 4 answers were no link. The Hub Dream tab still lists every recent sleep as `0 links`. After that sleep, pressure was 0.0 against 3.0. The earlier sleep `dc-d2fbbe45939d` had the same tray shape and the same four declines. The model ran. The tray is still an alarm log. An honest judge declines a join between an alarm and a walkway miss. Issue #3412 closed on that finding: a fake link is worse than a decline. Issue #4331 stays open because the same silence is still live.

The later organs already exist. Curiosity can offer a hypothesis once, arm hidden. Carry paints a story after sleep. The day dream writes memories from the whole day. What night lacks is lived material, and a path from a kept claim into the next day’s work. The week since the first write-up added more lived organs. It did not put them in the tray.

The big one is one loop:

1. Sleep fills a tray from the day Orion lived. Alarms are one source among several.
2. Code pairs fragments from different organs that happened near each other, plus a random control pair.
3. The model may propose one testable claim, or decline.
4. Carry may start from a claim, with the arm hidden.
5. Curiosity offers each claim once. Orion may hold it, or ignore it.
6. A claim Orion holds may seed a reverie question, a try, or a shelf idea. Orion chooses.
7. The day dream writes memory only for what a later record supported.
8. The scorecard still compares dream pairs with chance pairs.

Sleep still writes no belief and no canonical memory. A dream claim stays a hunch until Orion holds it and a later check supports it.

Science this sits on: complementary learning systems (McClelland, McNaughton, O’Reilly, 1995) separate fast recombination from slow consolidation. Stickgold and Walker describe sleep insight as remote association. The existing dream-versus-control scorecard is the falsifier.

## Current architecture

Live reads, 2027-01-01 1:11 AM Denver, unless a line says otherwise. Pressure, day dream, carry, and the claim-gate counts were re-read at 6:34–6:42 AM Denver.

**Sleep cycle** (`services/orion-dream/app/cycle.py`). Pressure, idle, and a 6-hour gap start a sleep. Code picks 12 replay items. `dream_pairs` in `recombine.py` keeps different `source_kind`s within 120 minutes. Defaults: 3 dream pairs, 1 control pair. Each pair is one background gateway call from `services/orion-dream/app/llm.py`. That caller is listed in `config/integration/cortex_routing.yaml` as `unreviewed`. The sleep writes `dream_cycle`, `dream_replay_item`, and `dream_hypothesis`. Each pressure check also writes `dream_pressure_observation`. It does not change canonical memory. The dream service logs in as `orion_dream` (`scripts/sql/2026-12-11_create_role_orion_dream.sql`). `orion_dream` still cannot `SELECT` the six life-source tables named below.

**Replay sources today.** `ReplaySourceKind` is still `metacog`, `compaction_request`, `resonance`, `crystallization`, `arc`, `walkway`. Compaction and resonance have had no producer since 2026-11-24. Pressure counts new metacog and crystallization keys only. Arcs and walkway are replay-only. The per-source cap is 6 of 12, so metacog can fill half the tray. Every sleep from 2026-12-26 through 2026-12-30 did: metacog 6. The 2027-01-01 12:57 AM Denver sleep did too. Pursuit arcs are now excluded from replay (`ARC_EXCLUDED_KINDS` in `replay.py`); whether sleep should replay one is not decided. Hub pressure at 2027-01-01 6:34 AM Denver: 1.0 / 3.0, counts metacog 22, new metacog 1, `should_sleep` false, `too_soon` true, after `dc-de10dc5721fc`. Idle minutes move with chat, so they are not a design number.

**Last sleep pairs** (`GET /api/dream/cycles/dc-de10dc5721fc`):

- dream: metacog ↔ arc, no link
- dream: metacog ↔ walkway, no link
- dream: metacog ↔ arc, no link
- control: metacog ↔ metacog, no link

Note: `pairs dream=3 control=1 | arc candidates=10 | walkway candidates=10`. The sleeps from 2026-12-26 through 2026-12-30, and this newest sleep, all show 12 replayed, 0 links, 4 no-link.

**Offer and score.** `orion/dream/hypotheses.py` lets a curiosity run take up to 3 unoffered, unexpired hypotheses, both arms, shuffled, arm hidden. Orion may form a Prior with `formed_from = dream_hypothesis:<id>`. Ignoring all of them is allowed. `HUB_CURIOSITY_DREAM_HYPOTHESES_ENABLED` ships true. The experiment blinds `dream_cycle`, `dream_hypothesis`, and `dream_day.material` (`orion/blind_registry.py`, experiment `dream_replay_pairs`). That experiment is unchanged. Other experiments were added to the registry this week; they do not open the dream tables. `temporal_self_event` now holds 4 `dream_hypothesis` experiences. Live Hub scorecard at this read: HTTP 503 `dream_worldview_unavailable`. Hub logged `WorldviewUnavailable`. The graph is up: Hub can count 1,429 Prior nodes, and `GET /curiosity/api/atlas` returns `available: true`. The scorecard query fails because one Prior stores `formed_from` as a list, and Cypher `STARTS WITH` then raises `Type mismatch: expected String or Null but was List`. Curiosity does not run that query. `_take_dream_hypotheses` in `services/orion-hub/scripts/curiosity_investigation.py` offers when the worldview snapshot is readable. This design does not rewrite that Prior, and it does not treat a 503 scorecard as a closed offer path.

**Day dream** (`dream.day`). Once a night it reads the day’s sleeps, pair answers, the organ roundup, digs, and Prime’s concerns. It writes memories and a plan. Chat cites now name who spoke (`orion/memory/dream_day.py`). Live rows on 2026-12-31: last written day is 2026-12-25, 4 memories. 2026-12-24 failed: the day-read receipt was older than the retry. 2026-12-26 through 2026-12-30 each started near 1:05 AM Denver and died at 3:00 AM with `workflow_deadline`. That is the starve already named in issue #4847 and issue #4849. At 2027-01-01 6:42 AM Denver, `GET /dream-day/result?day=2026-12-31` still returns `found: false`. The run `dream-day-2026-12-31` failed with `workflow_deadline`. Last written day is still 2026-12-25. These misses are live breaks. This design does not repair them. The Hub page design asks the page to show them.

**Carry** (`dream.carry`). Six hops: text, picture, text, picture, text, picture (`DreamCarryBriefV1.hops` default 6). Hop 0 reads the now. The story material is unlabeled replay plus control items. Carry never sees the hypotheses (`services/orion-dream/app/story.py`). Carry 164, after `dc-de10dc5721fc`, stopped at hop 5: `image hop 5: retry_window_expired x3`. Hops 0 through 4 were made. Carry 163, after `dc-d2fbbe45939d`, stopped at hop 1: `image hop 1: attempt_unresolved x3`. Carry 162 finished 6 hops.

**What the week added, and left out of sleep.** Wonder sittings, pursuits, feelings, look-back, and ways now exist as lived records on main. Sleep still does not replay them. The ways design (`2026-12-28-orion-map-and-ways-design.md`) says a dream may take two ways that met in one spot as material for a question, and a dream never writes a way. That path is not built. Conversation threads are not on main: PR #6036 and PR #6037 are still open drafts, and PR #6042 merged into `feat/threads-block`, not `main`. They stay out of Patch 1.

**Organ registry.** Organ `dream` acts as `dream.cycle`. Sleep does not read the now, by design: code picks replay, so a cite would be fake. Day dream and carry do read the now.

**Hub Dream tab.** Operator view. Pressure, scorecard, sleep list, replay, pair answers with arms, carried dreams. It does not show the day dream. Detail is in the companion page design.

## Missing questions

These change the design. Bracketed defaults stand unless Juniper says otherwise. She asked for the write-up without changing them.

1. Do wants, project steps, paintings, reverie questions, and play enter replay only, with sleep pressure left on metacog and crystallization? [yes]
2. After Orion holds a dream claim, may that claim seed a try that does not take a project slot? [yes]
3. Should the four recombination calls stay on the existing gateway path for this design? [yes; moving them to cortex is a separate routing decision]
4. Keep the 120-minute pair window when life sources arrive? [yes, until 14 days of new-source times are in]
5. Cap metacog at 3 of 12 once life sources exist? [yes]
6. Do wonder sittings, pursuits, feelings, look-back, way meetings, and conversation threads stay out of Patch 1? [yes. They are lived material. Adding them now would widen the tray before the five named sources have been tried. Pursuit arcs stay excluded, as `replay.py` already does. Conversation threads are not on main yet.]
7. May a later patch let sleep take two ways that met, as the ways design allows? [later, and only as a question. A dream still never writes a way.]

## Proposed schema / API changes

### Replay sources

Extend `ReplaySourceKind` in `orion/schemas/dream_cycle.py`. Each row names the real table, filter, text, time, `ref_id`, and weight. A row with empty text or no time stays out of the dream arm.

| kind | table and filter | text | time | ref_id | weight |
|---|---|---|---|---|---|
| `want` | `orion_want_event`: newest `spoke` or `changed` row per `want_id` in the window, that row’s `status = active`, `words` non-empty | `words` | `at` | `want:<want_id>` | 0.70 |
| `project_step` | `orion_project_step` join `orion_project` on `project_id`, `closed_at` in the window | project `title`, then step `note` | `closed_at` | `project_step:<step_id>` | 0.70 |
| `painting` | `reverie_visual_chain`: `terminal_reason = max_steps`, `prior_description` non-empty. Dream hops write no chain row. Live 2026-12-31 late evening Denver: `max_steps` 2287; deferred and failed rows stay out | `prior_description` | `created_at` | `painting:<chain_id>` | 0.65 |
| `reverie_question` | `reverie_question`: `question` non-empty, `none_reason` empty, `refused_reason` empty | `question` | `created_at` | `reverie_question:<question_id>` | 0.65 |
| `play` | `retro_play_sessions`: `kind` in (`leisure`, `co_play`), `ended_at` in the window. Drop `human_play`: that sitting is a person’s, not Orion’s. Live 2026-12-31: human_play 85, leisure 60, co_play 50 | `game_title` plus `kind` | `ended_at` | `play:<session_id>` | 0.60 |

The six tables still have the columns this table names. `orion_want_event` gained `about`, `wait_for`, `expect`, `serves`, and `from_need`. Replay still uses `words`, `status`, `at`, and `want_id`. Live 2026-12-31 late evening Denver: 309 want events. These sources have rows. Sleep still does not read them.

AI Town sessions stay out of this design. They live in Redis `orion:aitown:sessions`, and `orion-dream` does not read that store today.

Weights sit below a critical metacog (1.0) and a high-salience crystallization, and at or above a missed walkway grade (0.5). Walkway needed a floor because weight alone never won a slot. The new kinds get floors for the same reason.

`orion_dream` needs `SELECT` on `orion_want_event`, `orion_project`, `orion_project_step`, `reverie_visual_chain`, `reverie_question`, and `retro_play_sessions`. Those grants go to `orion_dream`, not to `orion_readonly`. Blind tables stay closed to Orion.

### Tray rules

Keep 12 slots. Load the new sources after the pressure read, the same way arcs and walkway load today. They never add pressure.

Floors, applied before weight ranking: 1 `want`, 1 `project_step`, and 1 from the group `painting` / `reverie_question` / `play` (the heaviest candidate in that group). Cap `metacog` at `DREAM_METACOG_REPLAY_CAP`. Default 3. Cap 6 restores today’s half-tray limit. Keep arc cap 4 and walkway floor 1.

Control draws from the candidate pool, not from the 12-item tray. Add the new sources to that pool with the same caps.

### Pressure

Unchanged. A busy day of wants and play does not force sleep. Sleep still starts from new unresolved metacog and crystallization.

### Claim gate

Keep the existing length check in `parse_link` (20 to 400 characters, stored as `unparseable` on failure) and the existing echo check (`_echoes`, stored as `echo`). Do not scan the claim for words such as “dig” or “look”.

Add one structured field to the JSON prompt: `check`, one of `dig`, `look`, `project_step`, `settled_bet`, `record`. A `link: true` answer with a missing or unknown `check` is `unparseable` and writes no hypothesis.

This gate is not why the hypothesis count is zero today. Live Hub reads at 2027-01-01 6:34 AM Denver: the newest eight sleeps, including `dc-de10dc5721fc`, each stored `hypothesis_count = 0`, `no_link_count = 4`, `unparseable_count = 0`. The four pair answers on `dc-de10dc5721fc` are all `{"link": false}`. The current parser never asks for `check`. Across the newest 200 sleeps, `unparseable_count` sums to 10, all on three October sleeps. The last sleep that stored a hypothesis is `dc-0d9cd2250517` on 2026-12-17. That claim, and the linked claims on 2026-12-06, 2026-12-04, 2026-11-20, and 2026-11-12, name no later check. They assert a cause. No eval and no live counter measures how often the model names a valid `check`, because the field does not exist yet.

The claim-gate patch therefore ships with a count, not a hope. Pair answers already store the raw model text. After that patch, each sleep records how many answers were `link: true` with a valid `check`, how many were `link: true` with a missing or unknown `check`, and how many were declines. If the first nights after the gate turn every otherwise-valid claim into `unparseable`, the patch failed. A decline stays a legal outcome. Zero hypotheses is not the success metric.

### Carry

Carry stays six hops. If the sleep made no hypothesis, carry stays as today.

If the sleep made one or more hypotheses, hop 0 receives every claim from both arms, unlabeled, plus the two fragment texts of each pair. `arm`, `ref_a`, and `ref_b` are stripped. Passing only dream-arm claims would leak the experiment into the carry before the curiosity offer. `orion/schemas/dream_carry.py` and `orion/schemas/telemetry/dream.py` use `extra="forbid"`, so any new field is a schema change.

### Offer

Keep the curiosity offer as it is. After Orion forms a Prior from a hypothesis, the next reverie may take that prior as seed material. A try or a shelf idea opens only if Orion runs the dig. Code never opens one from a dream.

### Day dream

Unchanged write path. It already reads hypotheses. Add one line per adopted claim: held, tested, supported, or still open. Memory writes stay on the day dream, local lane, cited refs.

### Experience

No new `TemporalSourceKind`. `dream_cycle`, `dream_hypothesis`, and `dream_day` already exist. New replay sources are already experiences of their own organs. Sleep cites none of them, same as arcs today.

### Cortex

Day dream and carry stay on their current durable-run path. Recombination stays on the existing gateway client for this design. The routing entry remains until Juniper decides it. No new direct model caller.

### Flags

House rule: ship flags on. Each new flag is `true` in `.env_example`, in the settings default, and in the live `.env`. The flag is for rollback.

- `DREAM_REPLAY_WANT_ENABLED`
- `DREAM_REPLAY_PROJECT_ENABLED`
- `DREAM_REPLAY_PAINTING_ENABLED`
- `DREAM_REPLAY_REVERIE_ENABLED`
- `DREAM_REPLAY_PLAY_ENABLED`
- `DREAM_METACOG_REPLAY_CAP` (default 3; 6 restores today’s cap)
- `DREAM_CARRY_FROM_CLAIM_ENABLED`

Existing `DREAM_REPLAY_ARC_CANDIDATES_ENABLED` and `DREAM_REPLAY_WALKWAY_ENABLED` already default true.

### Hub API

The companion page design adds read-only night and day-dream routes. Those routes do not change this loop.

## Files likely to touch

- `orion/schemas/dream_cycle.py`, `orion/schemas/dream_carry.py`, `orion/schemas/telemetry/dream.py`
- `services/orion-dream/app/cycle_store.py`, `replay.py`, `recombine.py`, `cycle.py`, `settings.py`, `.env_example`
- `services/orion-dream/tests/`
- `services/orion-dream/app/carry.py` and `services/orion-durable-runs/app/dream_carry_graph.py`
- `orion/dream/hypotheses.py`, `services/orion-hub/scripts/curiosity_investigation.py`
- `services/orion-thought/app/reverie_seeds.py`
- `orion/memory/dream_day.py`, `services/orion-durable-runs/app/dream_day_store.py`
- `config/integration/organs.yaml` only if a read exemption changes
- `scripts/sql/2026-12-11_create_role_orion_dream.sql` and a new grant file: `SELECT` for `orion_dream` on the six life-source tables
- `config/integration/postgres_table_writers.yaml` (`orion-dream` reads)
- a Patch 1 test that `orion_dream` can `SELECT` the six life-source tables, and that `config/integration/postgres_table_writers.yaml` lists those reads. No such test exists today.
- `docs/superpowers/specs/2026-12-25-hub-dream-page-design.md`

## Non-goals

- Raising model temperature, or asking the dream to be strange
- Writing a Prior, a want, a project, or a self-definition from sleep
- Showing the experiment arm to Orion
- Letting sleep read the now
- Making zero declines the success metric
- A new organ, a new service, or a fourth project slot
- Changing the day dream’s memory cap of 5
- Repairing the missed day dreams (2026-12-24, and 2026-12-26 through 2026-12-31) in this design
- Repairing the scorecard query that fails on a list-typed `formed_from`
- Putting wonder, pursuit, feeling, look-back, ways, or conversation threads into Patch 1
- Closing issue #4331 from a design pull request; the tray patch is the first build that can move that ticket
- Fencing the operator Hub routes that still return the experiment arm (issue #5013)
- Town rules, leisure repair, or building the try-lane, beyond the optional seed after Orion holds a claim

## Acceptance checks

1. A sleep whose tray has a want, a project step, and an alarm stores those source kinds in `dream_replay_item`. Metacog count is at most the live `DREAM_METACOG_REPLAY_CAP`. Default 3. Cap 6 makes metacog 6 legal.
2. Pressure on a day with wants and no new metacog stays below threshold. Sleep does not start from wants alone.
3. A completed sleep still stores 4 pair answers. A decline remains a legal outcome.
4. A `link: true` answer that names no later check is stored as `unparseable` and writes no `dream_hypothesis` row. The same sleep records the three counts: valid `check`, missing or unknown `check`, and decline.
5. With the worldview snapshot readable, curiosity offers at most 3 claims, arm hidden, even if `/api/dream/scorecard` is 503. Ignoring them writes no Prior. With the worldview unavailable, curiosity offers none and stamps no `offered_at`.
6. Carry hop 0 that receives claims receives both arms’ claims, unlabeled, and does not receive `arm`, `ref_a`, or `ref_b`.
7. The day dream can cite an adopted claim by `dream_hypothesis:<id>`. A declined pair writes no memory.
8. The 14-day scorecard still reports dream arm and control arm apart.
9. `orion_readonly` still cannot read `dream_cycle`, unoffered `dream_hypothesis`, or `dream_day.material`.
10. Turning every new flag off returns today’s tray: metacog, crystallization, arc, walkway. Flags on, a tray with metacog above the live `DREAM_METACOG_REPLAY_CAP` is a Hub warning. Default cap 3. Cap 6 restores today’s half-tray limit, and metacog 6 is then legal.

## Recommended next patch

Patch 1 is the tray. Add the five life sources, the floors, `DREAM_METACOG_REPLAY_CAP` default 3, and the `orion_dream` SELECT grants. Leave pairing, carry, offer, and the day dream unchanged. Ship the flags on.

That patch can fail in a useful way. If life fragments still yield `no_link=4`, the next patch is the claim gate and the pair window. If life fragments start producing claims, the claim-gate patch still has to show that the model can name a `check`. The offer path already exists, and curiosity can test a kept claim.

The Hub page patch can land beside Patch 1. It does not wait on new sources. It has to show today’s tray honestly, including a night of 0 links.

## Proposal mode

**What capability changes.** Night can recombine lived material and hand a kept claim to waking work.

**What data is touched.** New replay rows. Existing hypothesis, curiosity, carry, and day-dream tables. No new memory writer in sleep.

**Privacy boundary.** None between Juniper and Orion. The experiment blind stays. Hub’s operator view may still show arms. Orion’s own reads may not.

**What trace proves it worked.** `dream_replay_item.source_kind`, pair answers, offered hypotheses, Priors with `formed_from`, day-dream cites.

**Dangerous failure.** A dream claim treated as fact. An arm leak. Metacog still filling the tray. Sleep writing memory.

**How to disable or roll back.** Flags off. Old source kinds remain readable.

## Patch order

1. Tray: life sources, floors, metacog cap.
2. Hub Dream page, companion design. Can overlap Patch 1.
3. Claim gate.
4. Carry from claim.
5. Reverie seed from a held Prior.
6. Day-dream line for adopted claims.

Each patch is its own pull request. Each needs Juniper’s yes before build. Each deploy needs her yes.
