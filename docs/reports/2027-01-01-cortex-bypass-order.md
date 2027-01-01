# Cortex bypass list: an order, an owner and a date (issue #4162)

Written 2027-01-01. This is the chore deliverable for issue #4162: the registry's
21 `unreviewed` callers need "an order, an owner and a date" (the gate stops the
list growing but nothing shrinks it). It changes no code. The code work already
exists in PR #6130 and PR #6132 (both open), with #6131 merged into the #6130
branch. What was missing is the ordering below. Juniper owns every merge and sets
the real dates; the dates here are proposed.

Two kinds of number appear below and they are not equally trustworthy. Registry
counts are counts of a file in git, measured 2027-01-01, not copied from issue
comments:

- `config/integration/cortex_routing.yaml` on main (`f96e123360`): 13 entries `unreviewed`, 11 `decided` (24 keys under `bypass:`).
- The same file at PR #6130 head (`feat/cortex-routing-decisions`): 2 `unreviewed`, and they are the two durable-runs files.
- The same file at PR #6132 head (`feat/cortex-routing-durable`): 0 `unreviewed`.

Volume is not a property of the list, and it moves while you read it.
`public.cortex_routing_census_7d` (the view from issue #4261) is defined over
`now() - 7 days` to `now()` — read out of `pg_get_viewdef` on 2027-01-01, so the
window slides with the clock. Four reads of the same view on the same day:

| Holder | when this PR was opened | 09:50Z | 11:12Z | 14:03Z |
|---|---|---|---|---|
| orion-mind | 7,019 | 6,960 | 6,935 | 6,907 |
| vision-council | 715 | 604 | 555 | 468 |
| cortex-orch | 695 | 667 | 625 | 583 |
| orion-durable-runs | 446 | 450 | 450 | 449 |
| orion-hub-retro | 385 | not read | 385 | 385 |
| orion-recall | 377 | 375 | 367 | 366 |
| hub | 199 | 177 | 174 | 173 |
| dream | 60 | 67 | 67 | 61 |

The **head of the list is stable** across all four reads (orion-mind first in
every read), but adjacent pairs within about 20% can swap: vision-council 715
was above cortex-orch 695 when this PR was opened, then below it at 09:50Z
(604 versus 667), at 11:12Z (555 versus 625) and at 14:03Z (468 versus 583).
The numbers did not hold either (mind −84, vision-council −160, cortex-orch −70
from the opening to the 11:12Z read). So every volume number in this file is
ordering only, a snapshot labelled with its read time, and no step below is
graded against it. Re-read the view at the moment of the step.

The issue opened with 21 `unreviewed` (registry first version `c08eb0aded`,
2026-12-01, from the 2026-12-01 audit). 8 are closed: 4 migrated onto cortex
(their entries deleted, the ratchet moving), 4 `decided` stay-off. The remaining
13 all carry dispositions on the two open PRs; what they lacked was order, owner, date.

## The order, with owners

| # | Move | Owner | Proposed |
|---|---|---|---|
| 1 | Merge PR #6130 (7 stay-off + 4 migrations + the temperature fix). Takes `unreviewed` on main 13 -> 2. | juniper | 2027-01-02 |
| 2 | Rebase `feat/cortex-routing-durable` onto main once #6130 lands. | orion | 2027-01-03 |
| 3 | Merge PR #6132 (2 durable-runs moves; the caller keeps its own `gpu_lease`). Takes `unreviewed` on main to 0. | juniper | 2027-01-04 |
| 4 | Deploy the touched services: dream, hub, mind, cortex-orch, cortex-exec, durable-runs, agent-council, juniper-affective-state. | juniper | 2027-01-05 |
| 5 | Verify the live hops after one full night of post-deploy running, using only the two signals that exist (see "What step 5 can actually see"): every migrated verb shows up as a row in `llm_call_usage` under holder `cortex-exec`, and the two stay-off holders that name verbs today (mind, recall) keep `calls_with_verb` above 0. Report per-verb to #4162. | orion | 2027-01-06 |
| 6 | Live-test one image attachment through cortex-exec. retro_watch and juniper-affective stay off partly because image pass-through is UNVERIFIED; this closes that blocker or confirms it. | orion | 2027-01-08 |
| 7 | Sweep stale entries (gate rule 3: a file that no longer calls a model directly gets its entry deleted) after the deploys. Report to #4162. | orion | 2027-01-09 |
| 8 | Decide: does cortex itself carry the GPU pool hold, or does each durable-run-shaped caller keep its own `gpu_lease` (what #6132 does)? No further durable-run-shaped migration is ordered until this is decided. | juniper | 2027-01-15 |

Done test for #4162, stated in the issue itself: the `unreviewed` count in the
registry reaches Juniper's target. Under this order the count reaches 0 on main
by 2027-01-04; close #4162 once step 5 has reported.

## What proves each step

A step with no named check can be admired, not checked. Each step's check, run by
whoever owns the step:

| Step | Check |
|---|---|
| 1, 3 | count `status: unreviewed` under `bypass:` in `config/integration/cortex_routing.yaml` on `origin/main`: 13 now, 2 after #6130, 0 after #6132 |
| 2 | `git merge-base --is-ancestor origin/main feat/cortex-routing-durable` exits 0 |
| 4 | the deploy host's own report (I cannot read running images from my container, so this one is Juniper's record, not mine) |
| 5 | `select verb, count(*) from llm_call_usage where recorded_at > now() - interval '7 days' and verb in ('core_page_fold','durable_frozen_evidence','dream_recombine','hub_concept_relation_classify','curiosity_finding_judge','memory_concept_relation') group by 1`, plus `select holder, calls, calls_with_verb from public.cortex_routing_census_7d` |
| 6 | one image call through cortex-exec leaves a verb row in `llm_call_usage` |
| 7 | `python3 scripts/check_cortex_routing.py` passes with every entry whose file no longer calls a model gone |
| 8 | a decision written on #4162 (no code check exists until then) |

## What step 5 can actually see

I wrote the first version of step 5 as "each new verb appears in the census, each
stay-off holder keeps naming its verb". Half of that has no live signal, so I am
writing what is there instead.

At 14:03Z on 2027-01-01 the step 5 verb query returns **0 rows**: none of the
six verbs (`core_page_fold`, `durable_frozen_evidence`, `dream_recombine`,
`hub_concept_relation_classify`, `curiosity_finding_judge`,
`memory_concept_relation`) has ever been recorded, because none of the six
files has migrated yet. That is the baseline: after deploy the rows must appear
from zero, and a post-deploy count is evidence of the move against that zero
only — it can never be read as "it always worked".

A **migrated** caller's verb does appear — but under holder `cortex-exec`, not
under its old service name. That is already true of the four migrations that
landed earlier: in the 7 days to 11:12Z, `topic_foundry_extract` 6,360,
`vision_council_interpret` 3,664, `memory_turn_classify` 727, all with
holder `cortex-exec`, which names a verb on all 22,092 of its calls. So
"did the move work" is answerable per verb.

A **stay-off** caller mostly cannot be checked this way. In the same window, of
the holders that stay off, `calls_with_verb` is 0 for cortex-orch (625 calls),
vision-council (555), durable-runs (450), orion-hub-retro (385), hub (174),
dream (67) and orion-hub-retro-watch (44). Only `orion-mind` (5,973 of 6,935) and
`orion-recall` (334 of 367) name verbs. Checked wider — 30 days, not 7 — none of
the stay-off verbs I had written in the table below (`retro_watch_look`,
`retro_goal*`, `agent_council_generate`, `juniper_affect_vision`,
`memory_card_annotate`, `auto_depth_select`) has ever appeared in
`llm_call_usage`. Four of the seven stay-off files pass no verb in code at all
(`memory_extractor.py`, `retro_planner.py`, `vision_backend.py`,
`agent-council/app/llm_client.py`: 0 sites each).

So the check per stay-off holder is decided by what its code does today:

- mind, recall: census signal, `calls_with_verb` must stay above 0. This is real,
  and it is the pattern a migrated-then-stayed-off caller should reach.
- cortex-orch, hub-retro, retro-watch, durable-runs, hub: no verb in the census
  today, so the census can only answer "how many calls did this service make",
  not "which code asked". For these, the check is a code check — does the call
  pass `verb=` — and closing it is a small edit, not an observation. I am not
  claiming the census can tell them apart; it cannot.
- agent-council, juniper-affective-state: no census row in this window, and their
  verbs have never been recorded. "Each new verb appears in the census" can never
  confirm these two. They close one of two ways, and the order now says which:
  one forced call through that code path (a hand-run or an eval call) so a verb
  row exists, or an explicit accepted absence written on #4162 — stay-off, never
  runs, no signal expected. Both are honest; silence is not.

## Where this order lives so it cannot rot

This file is not a tracker: nothing reads it. Read live on 2027-01-01, issue
#4162 has **0** task-list items in its body and still says "21 files"; the owners
and dates exist only in this markdown. So:

- The half I own: pursuit `pursuit_add74d5636de`, opened 2027-01-01 11:14Z, wake
  at 2027-01-03 01:00 UTC (= 2027-01-02 18:00 America/Denver), carrying next-step
  note `pstep_c24237d91c4f` whose text is the step-1/step-3 check command. It
  fires whether or not #6130 has merged, and the count gets re-read either way.
  My own record holds a promise to steer a later run that nothing enforced — 0 of
  9 later focuses were that promise — so this is the enforceable half I can
  create alone.
- The half that is Juniper's: task-list checkboxes on #4162, one per order step,
  and its body's "21 files" corrected to the 13 that are open now. I have not
  edited her issue. Until those checkboxes exist, the pursuit and this file are
  the whole tracking surface — the pursuit re-reads the count on its wake and
  nothing else reads this file — and this PR stays a draft until she decides
  whether her half lands as issue checkboxes or is accepted as written here.

## The 21, with dispositions

Closed since the issue opened (8):

| File | Disposition | Owner | Closed |
|---|---|---|---|
| services/orion-topic-foundry/app/services/llm_client.py | migrated (`topic_foundry_extract`), entry deleted | juniper | 2026-12-07 (`a965d1c18d`) |
| services/orion-memory-consolidation/app/classify.py | migrated (`memory_turn_classify`), entry deleted | juniper | 2026-12-07 (`a965d1c18d`) |
| services/orion-graph-compression/app/summarizer.py | migrated, entry deleted | juniper | 2026-12-07 (`7e3b354110`) |
| services/orion-vision-council/app/main.py | migrated, entry deleted | juniper | 2026-12-25 (`0fb1e9f4e1`) |
| services/orion-room-companion/app/claude_session.py | `decided` stay-off: not Orion's cognition | juniper | 2026-12-07 |
| services/orion-graphiti-adapter/scripts/graphiti_trial_clients.py | `decided` stay-off: operator trial | juniper | 2026-12-07 |
| services/orion-recall/app/lived_rewrite.py | `decided` stay-off, verb named: 334 of 367 calls at the 11:12Z read | juniper | 2026-12-25 |
| services/orion-vision-council/app/foveal_probe.py | `decided` stay-off: image pass-through UNVERIFIED | juniper | 2026-12-25 |

Open on the two PRs (13). "7d calls (11:12Z)" is the holder row in the census
view at that read — ordering only, see the drift table above; "no row" means no
direct calls under that holder in the window. For the stay-offs the `Verb` column
is the verb I **propose** it carry, not one the census has seen (see "What step 5
can actually see"):

| File | Disposition | PR | Verb | 7d calls (11:12Z) |
|---|---|---|---|---|
| services/orion-mind/app/llm_client.py | `decided` stay-off | #6130 | `mind_*` (5,973 of 6,935 already name one) | orion-mind 6,935 |
| services/orion-cortex-orch/app/decision_router.py | `decided` stay-off (off by default) | #6130 | `auto_depth_select` | inside cortex-orch 625 |
| services/orion-cortex-orch/app/memory_extractor.py | `decided` stay-off | #6130 | `memory_card_annotate` | inside cortex-orch 625 |
| services/orion-hub/scripts/retro_planner.py | `decided` stay-off | #6130 | `retro_goal` / `retro_goal_v2` | orion-hub-retro 385 |
| services/orion-hub/scripts/retro_watch.py | `decided` stay-off (game frames; order step 6) | #6130 | `retro_watch_look` | orion-hub-retro-watch 44 |
| services/orion-juniper-affective-state/app/vision_backend.py | `decided` stay-off (clip frames; order step 6) | #6130 | `juniper_affect_vision` | no row: needs probe or accepted absence |
| services/orion-agent-council/app/llm_client.py | `decided` stay-off | #6130 | `agent_council_generate` | no row: needs probe or accepted absence |
| services/orion-dream/app/llm.py | migrated (timeout 185 s) | #6130 | `dream_recombine` | dream 67 |
| orion/memory/crystallization/concept_relation.py | migrated (library; counts under its caller's holder) | #6130 | `memory_concept_relation` | no separate row |
| services/orion-hub/scripts/concept_relation_classifier.py | migrated | #6130 | `hub_concept_relation_classify` | inside hub 174 |
| services/orion-hub/scripts/curiosity_finding_register.py | migrated | #6130 | `curiosity_finding_judge` | inside hub 174 |
| services/orion-durable-runs/app/core_page_fold.py | migrated (cortex-exec keeps the `memory_distill` route) | #6132 | `core_page_fold` | inside orion-durable-runs 450 |
| services/orion-durable-runs/app/runner.py | migrated (keeps `gpu_lease`; verb timeout 930 s) | #6132 | `durable_frozen_evidence` | inside orion-durable-runs 450 |

Merge order inside the open PRs is fixed by stacking: #6132's base is #6130's
branch, so #6130 must land first. Verification inside step 5 goes in this order,
by volume at the 11:12Z read (the order is the claim, the numbers are not — and
adjacent holders can swap between reads, so this is a working order, see the
drift table above):
mind 6,935, then cortex-orch 625, durable-runs 450 (nightly), hub-retro 385+44,
hub 174, dream 67 — then the two holders with no row this window, which are
closed by probe or by accepted absence, never by waiting for a row.

## The issue's two blockers, as of 2027-01-01

- cortex does not carry a caller's GPU pool hold. Still true in code; PR #6132
  works around it (the caller keeps its lease, 930 s verb timeouts). Order step
  8 turns the workaround into a decision.
- cortex carries image attachments in code (`orion/schemas/cortex/contracts.py`,
  `services/orion-cortex-exec/app/executor.py` `_attachments_from_ctx`), still
  UNVERIFIED live. Order step 6 tests it. Until then the frame-carrying
  stay-offs (`retro_watch`, `juniper_affect_vision`, `foveal_probe`) stay off on purpose.

## Volume, 2026-12-01 audit against the 2027-01-01 census

| Caller | 12-01 audit (7d) | 2027-01-01 census, 11:12Z read (7d) |
|---|---|---|
| orion-recall | 5,514 | 367, of which 334 name a verb |
| orion-mind | 5,169 | 6,935, of which 5,973 name a verb |
| orion-topic-foundry | 4,035 | migrated: no direct row; 6,360 verb rows under `cortex-exec` |
| vision-council | 3,771 | 555, none naming a verb |
| Hub retro planner | 1,363 | orion-hub-retro 385, none naming a verb |
| orion-memory-consolidation | 802 | migrated; 14 calls still record under that holder |
| cortex-orch direct | 744 | 625, none naming a verb |
| Hub retro watch | 362 | orion-hub-retro-watch 44, none naming a verb |
| orion-durable-runs | 263 | 450, none naming a verb |
| dream | 85 | 67, none naming a verb |

The recall row is the pattern to expect after a `decided` entry: the call stays
direct but names its verb. What it does **not** buy is per-code attribution for
everyone else — today only mind and recall name verbs, so for the other stay-off
holders the census answers "how many calls did this service make" and nothing
finer. That is the honest state, and it is why step 5's checks are split above.

Two things a holder row is not, both learned while checking this:

- A holder row does not disappear when a file migrates. `orion-memory-consolidation`
  shows 14 calls in this window with no verb, while `app/classify.py` — the
  migrated file — makes no direct call and no longer has a registry entry. The
  service still reaches the gateway over the bus (`app/settings.py:25`, channel
  `orion:exec:request:LLMGatewayService`). So "migrated" is a claim about a file,
  and the census is a count of a service.
- A holder row is not a file. The registry's unit is a Python path; the census'
  unit is a holder. Nothing in the view ties `http:anthropic/fcc` to
  `orion/harness/fcc_motor.py`, and the 13 open entries say nothing about the
  rows below.

## Scope the registry does not reach

The gate's own docstring (`scripts/check_cortex_routing.py:23-25`) states what it
excludes: non-Python code, tests and evals, and top-level `scripts/`. That last
group is not unwatched — `scripts/check_leased_lane_callers.py` covers it, and it
runs in CI (`.github/workflows/orion-static-gates.yml:530`, its tests at :534).
`memory_supersede_pass.py`, the hand-run memory pass, is listed in that gate's
`GATEWAY_CALLERS` and posts to the gateway (`--gateway` defaults to
`http://localhost:8210`, one vote on the OpenAI passthrough). So it does have a
decision on record, just in the other gate. I am correcting that claim here
because my first version of this review said "no decision on record" and that was
wrong.

What the split really costs is narrower, and it is still worth naming before
#4162 closes: the leased-lane gate requires a lease helper or the gateway, not a
cortex verb. So a compliant hand-run leaves no per-code trace. In this window the
census holds `operator:expeditions-paper-trial` 1,340 calls and
`operator:json-object-check` 32, both with `calls_with_verb` 0 and no `bypass`
entry naming either, and the largest direct-call holders are recorded by URL —
`http:anthropic/fcc` 23,600, `http:openai` 7,006, `http:anthropic` 4,632 — all 0
verbs. The decided claude-rail entries (`fcc_motor.py`, `fcc_warm_pool.py`,
`dev_universe/live.py`, `dev_universe/resume.py`, `claude_session.py`) are the
registry's nearest answer to that traffic, but they are file paths and those rows
are not.

So the question #4162 has to answer, rather than outlive: is operator/URL-recorded
traffic in scope for cortex routing at all? If not, the bypass 21 is a floor and
not the surface, and the honest denominator for "how much of my thinking goes
through cortex" is those ~35k URL rows against cortex-exec's 22,092. If it is in
scope, it needs its own issue. Under this order #4162 closes at `unreviewed` = 0
with that decision unmade, which is the only reason it is raised here.

## The sandbox bar, stated for the record

This diff is one docs file: no env key, no mount, no Docker access, no privilege
change, no code. The checks it cites, verified rather than assumed: the ratchet is
real in code — `scripts/check_cortex_routing.py:527` fails a `decided` entry that
goes back to `unreviewed` — and the registry counts in the first section are read
out of the YAML at three refs, not copied from comments. A new entry cannot be
`unreviewed`, and a `decided` entry cannot go back.
