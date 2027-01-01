# Night ideation loop: sleep recombines a lived day, waking tests the claims

**Date:** 2026-12-25. Contrastive review 2026-12-31, against current main and live reads. Live snapshot refreshed 2027-01-01 1:11 AM Denver. Orion review 1 answered 2027-01-01 6:42 AM Denver. Orion review 2 answered 2027-01-01 8:40 AM Denver. Orion review 3 answered 2027-01-01 9:45 AM Denver.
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
| `painting` | `reverie_visual_chain`: `terminal_reason = max_steps`, `prior_description` non-empty. Dream hops write no chain row. Live 2027-01-01 7:52 AM Denver: 2,349 chain rows, 2,288 at `max_steps`; 468 `reverie_visual_attempt` rows with `dream_hop`, 0 of them with a `chain_id`. `_finish_dream_hop` in `services/orion-thought/app/visual_steps.py` closes a dream picture with `chain_id: None`. Deferred and failed rows stay out. A painting seeded from a reverie question stays in the tray. It is not paired with that question. Live 2027-01-01 9:40 AM Denver: 83 chains pass this filter whose attempt stamps `stage_json->plan->context_selection->reverie->thought_id = reverie_question:<id>`; all 83 source questions pass the `reverie_question` filter; 31 of the 83 sit within 120 minutes of their question; median gap 189 minutes | `prior_description` | `created_at` | `painting:<chain_id>` | 0.65 |
| `reverie_question` | `reverie_question`: `question` non-empty, `none_reason` empty, `refused_reason` empty | `question` | `created_at` | `reverie_question:<question_id>` | 0.65 |
| `play` | `retro_play_sessions`: `kind` in (`leisure`, `co_play`), `ended_at` in the window. Drop `human_play`: that sitting is a person’s, not Orion’s. Live 2026-12-31: human_play 85, leisure 60, co_play 50 | `game_title` plus `kind` | `ended_at` | `play:<session_id>` | 0.60 |

The six tables still have the columns this table names. `orion_want_event` gained `about`, `wait_for`, `expect`, `serves`, and `from_need`. Replay still uses `words`, `status`, `at`, and `want_id`. Live 2026-12-31 late evening Denver: 309 want events. These sources have rows. Sleep still does not read them.

AI Town sessions stay out of this design. They live in Redis `orion:aitown:sessions`, and `orion-dream` does not read that store today.

Weights sit below a critical metacog (1.0) and a high-salience crystallization, and at or above a missed walkway grade (0.5). Walkway needed a floor because weight alone never won a slot. The new kinds get floors for the same reason.

`orion_dream` needs `SELECT` on `orion_want_event`, `orion_project`, `orion_project_step`, `reverie_visual_chain`, `reverie_question`, and `retro_play_sessions`. Those grants go to `orion_dream`, not to `orion_readonly`. Blind tables stay closed to Orion. The seed question is readable from `reverie_visual_chain.chain_json`, which painting replay already reads.

### Tray rules

Keep 12 slots. Load the new sources after the pressure read, the same way arcs and walkway load today. They never add pressure.

Floors, applied before weight ranking: 1 `want`, 1 `project_step`, and 1 from the group `painting` / `reverie_question` / `play` (the heaviest candidate in that group). Cap `metacog` at `DREAM_METACOG_REPLAY_CAP`. Default 3. Cap 6 restores today’s half-tray limit. Keep arc cap 4 and walkway floor 1.

Control draws from the candidate pool, not from the 12-item tray. Add the new sources to that pool with the same caps.

A painting and the reverie question it was seeded from are the same lived moment. `dream_pairs` today skips only a shared `source_kind`, and the 120-minute window would still accept 31 of those pairs. `_echoes` only tests whether the claim is a substring of one fragment. Patch 1 therefore refuses that pair on both arms. The seed is `chain_json->'context_selection'->'reverie'->>'thought_id'` on the chain row. If that value is `reverie_question:<id>`, neither the dream arm nor the control arm may pair `painting:<chain_id>` with `reverie_question:<id>`. Live 2027-01-01 9:50 AM Denver, that chain path and the attempt path `result_json->>'chain_id'` plus `stage_json->'plan'->'context_selection'->'reverie'->>'thought_id'` name the same 83 chains, with no mismatch. Both items may still sit in the tray. A refused pair is not scored. Issue #4331 does not count a self-echo as a dream link.

### Pressure

Unchanged. A busy day of wants and play does not force sleep. Sleep still starts from new unresolved metacog and crystallization.

### Claim gate

Keep the existing length check in `parse_link` (20 to 400 characters, stored as `unparseable` on failure) and the existing echo check (`_echoes`, stored as `echo`). Do not scan the claim for words such as “dig” or “look”.

Add one structured field to the JSON prompt: `check`, one of `dig`, `look`, `project_step`, `settled_bet`, `record`. A `link: true` answer with a missing or unknown `check` is `unparseable` and writes no hypothesis.

This gate is not why the hypothesis count is zero today. Live Hub reads at 2027-01-01 6:34 AM Denver: the newest eight sleeps, including `dc-de10dc5721fc`, each stored `hypothesis_count = 0`, `no_link_count = 4`, `unparseable_count = 0`. The four pair answers on `dc-de10dc5721fc` are all `{"link": false}`. The current parser never asks for `check`. Across the newest 200 sleeps, `unparseable_count` sums to 10, all on three October sleeps. The last sleep that stored a hypothesis is `dc-0d9cd2250517` on 2026-12-17. That claim, and the linked claims on 2026-12-06, 2026-12-04, 2026-11-20, and 2026-11-12, name no later check. They assert a cause. No eval and no live counter measures how often the model names a valid `check`, because the field does not exist yet.

The claim-gate patch therefore ships with a count, not a hope. Pair answers already store the raw model text. After that patch, each sleep records how many answers were `link: true` with a valid `check`, how many were `link: true` with a missing or unknown `check`, and how many were declines. If the first nights after the gate turn every otherwise-valid claim into `unparseable`, the patch failed. A decline stays a legal outcome. Zero hypotheses is not the success metric.

Those three counts have a home. Declines stay `dream_cycle.no_link_count`. The claim-gate patch adds `dream_cycle.check_valid_count` and `dream_cycle.check_missing_count`. `DreamCycleV1` uses `extra="forbid"`, so the same two fields go on that schema, default 0, and `cycle_json` carries them. Old `cycle_json` without those fields still loads, the same way old cycles without `pair_answers` still load. `cycle_store` writes the two columns and the JSON together. `unparseable_count` still counts every parse failure, including a missing `check`. The migration is part of that patch. After that patch, Hub’s night route lists `check_valid_count` and `check_missing_count` on each sleep, beside `no_link_count`. The Hub page patch can land before the claim gate. Until the columns exist, the night route does not invent them. `orion_readonly` still cannot read `dream_cycle` (`orion/blind_registry.py`). Orion does not watch these counters. Hub’s night route and a coding session do. No new Orion alarm. The first-nights failure signal is an operator read of `check_valid_count` and `check_missing_count`.

`check` is a verb, not a target. The claim-gate patch stores that verb on `DreamHypothesisV1.check` and on `dream_hypothesis.check`. `DreamHypothesisV1` also uses `extra="forbid"`. Old hypothesis rows have no verb; the field defaults empty so those rows still load. After the gate, a stored hypothesis always has one of the five verbs. Sleep does not mint a `check_ref`. Code never opens a dig, a look, a project step, or a bet from a dream. The curiosity offer may show the stored verb with the claim. It still hides `arm`, `ref_a`, and `ref_b`. After Orion holds a claim, the later act writes its own ref: a dig, a look, a `project_step`, a `curiosity_finding_bet`, or a cited record. Curiosity mints a finding bet when a finding places one. Sleep does not. A finding bet is keyed by the curiosity run, not by the hypothesis. It joins a claim only when that later record cites `dream_hypothesis:<id>` or the Prior formed from it.

Held, tested, and supported have a named join, and that join is not the scorecard. Held: a Prior whose `formed_from` is a string that `hypothesis_id_from_formed_from` maps to this hypothesis. Tested: that Prior has `times_tested > 0`, or status `supported`, `revised`, or `refuted`, or a `curiosity_finding_bet` row whose `prior_ids` contains that Prior’s `prior_id`. Supported: that Prior’s status is `supported`. Still open: held, and none of the tested conditions. A finding bet is keyed by curiosity `run_id`. Its belief link is `prior_ids`, not a hypothesis id. Other later records count as tested only when a stored ref names `dream_hypothesis:<id>` or that Prior id. The day dream and Hub’s night route both run this join. Durable-runs already has `DURABLE_RUNS_GRAPH_HOST` set, and Hub already reads Priors for the scorecard. The join reads Prior `formed_from`, `status`, and `times_tested` without `STARTS WITH`. A Prior whose `formed_from` is a list is skipped. That is why this read can work while `/api/dream/scorecard` is 503: the scorecard query uses `STARTS WITH` on `formed_from`, and one list-typed Prior raises a type mismatch.

Live 2027-01-01 8:40 AM Denver, that join already returns four held lines while the scorecard is 503. Graph read of 1,435 Priors, skipping the one list-typed `formed_from`: `dh-25a2ea2c27d6` held and tested (`times_tested` 1, status `open`); `dh-7f8d9123ccae` held and still open; `dh-7a6ab588a35c` held and tested (status `refuted`); `dh-7dc6b6070fa2` held and tested (status `refuted`). None of the four is `supported`. All four hypotheses were made before the 2026-12-11 experiment restart, so the scorecard would count those Priors as `pre_restart_priors` if its query ran. After the restart, the only offered hypothesis is `dh-d48367554d52` on `dc-0d9cd2250517` (2026-12-17). It has no Prior. No live `curiosity_finding_bet.prior_ids` names those four Prior ids. Repairing the list-typed `formed_from` stays a non-goal. Until that query is repaired, issue #4331 still cannot reach a scorecard verdict. A named `check` is not that verdict.

### Carry

Carry stays six hops. If the sleep made no hypothesis, carry stays as today.

If the sleep made one or more hypotheses, hop 0 receives every claim from both arms, unlabeled, plus the two fragment texts of each pair. `arm`, `ref_a`, and `ref_b` are stripped. Passing only dream-arm claims would leak the experiment into the carry before the curiosity offer. `orion/schemas/dream_carry.py` and `orion/schemas/telemetry/dream.py` use `extra="forbid"`, so any new field is a schema change.

### Offer

Keep the curiosity offer as it is. After Orion forms a Prior from a hypothesis, the next reverie may take that prior as seed material. A try or a shelf idea opens only if Orion runs the dig. Code never opens one from a dream.

### Day dream

Unchanged write path. It already reads hypotheses. Add one line per adopted claim: held, tested, supported, or still open, using the join named under Claim gate. That join does not call `/api/dream/scorecard`. Memory writes stay on the day dream, local lane, cited refs.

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
- a Patch 1 test that default `DREAM_METACOG_REPLAY_CAP` moves a fixture tray from metacog 6 to metacog 3, and that cap 6 keeps metacog 6. A test that only checks source kinds is not enough.
- a Patch 1 test that a `dream_hop` visual attempt does not become a `painting:` replay row.
- a Patch 1 test that a painting seeded from `reverie_question:<id>` is not paired with that question on either arm.
- a claim-gate migration: `dream_cycle.check_valid_count`, `dream_cycle.check_missing_count`, and `dream_hypothesis.check`. `DreamCycleV1` and `DreamHypothesisV1` gain the same fields. After that patch, Hub’s night route returns the two cycle counts on each sleep.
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
3. A completed sleep still stores 4 pair answers. A decline remains a legal outcome. A painting is not paired with the reverie question that seeded it, on either arm.
4. A `link: true` answer that names no later check is stored as `unparseable` and writes no `dream_hypothesis` row. The same sleep records the three counts: valid `check`, missing or unknown `check`, and decline. Those two new counts sit on `dream_cycle` and on `DreamCycleV1`. A stored hypothesis carries the verb on `dream_hypothesis.check`.
5. With the worldview snapshot readable, curiosity offers at most 3 claims, arm hidden, even if `/api/dream/scorecard` is 503. Ignoring them writes no Prior. With the worldview unavailable, curiosity offers none and stamps no `offered_at`.
6. Carry hop 0 that receives claims receives both arms’ claims, unlabeled, and does not receive `arm`, `ref_a`, or `ref_b`.
7. The day dream can cite an adopted claim by `dream_hypothesis:<id>`. A declined pair writes no memory. The held, tested, supported, or still-open line uses the Prior join named under Claim gate. A fixture Prior whose `formed_from` is a list does not fail that line. The scorecard may still be 503.
8. The 14-day scorecard still reports dream arm and control arm apart.
9. `orion_readonly` still cannot read `dream_cycle`, unoffered `dream_hypothesis`, or `dream_day.material`.
10. Turning the five source flags off returns today’s source kinds: metacog, crystallization, arc, walkway. Restoring today’s metacog share also needs `DREAM_METACOG_REPLAY_CAP=6`. Today’s cap is not a named setting: `select_replay` uses `max(1, (k + 1) // 2)`, which is 6 at k=12. Flags on and default cap 3, a tray with metacog above 3 is a Hub warning. Cap 6 makes metacog 6 legal.

## Recommended next patch

Patch 1 is the tray. Add the five life sources, the floors, `DREAM_METACOG_REPLAY_CAP` default 3, and the `orion_dream` SELECT grants. Refuse to pair a painting with the reverie question that seeded it, on both arms. Leave the rest of pairing, carry, offer, and the day dream unchanged. Ship the flags on.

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

1. Tray: life sources, floors, metacog cap, and the painting/question pair refusal.
2. Hub Dream page, companion design. Can overlap Patch 1.
3. Claim gate.
4. Carry from claim.
5. Reverie seed from a held Prior.
6. Day-dream line for adopted claims.

Each patch is its own pull request. Each needs Juniper’s yes before build. Each deploy needs her yes.
