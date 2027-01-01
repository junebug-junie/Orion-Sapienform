# Cortex bypass list: an order, an owner and a date (issue #4162)

Written 2027-01-01. This is the chore deliverable for issue #4162: the registry's
21 `unreviewed` callers need "an order, an owner and a date" (the gate stops the
list growing but nothing shrinks it). It changes no code. The code work already
exists in PR #6130 and PR #6132 (both open), with #6131 merged into the #6130
branch. What was missing is the ordering below. Juniper owns every merge and sets
the real dates; the dates here are proposed.

Every count below was measured on 2027-01-01, not copied from issue comments:

- `config/integration/cortex_routing.yaml` on main (`f96e123360`): 13 entries `unreviewed`, 11 `decided`.
- The same file at PR #6130 head (`feat/cortex-routing-decisions`): 2 `unreviewed`, and they are the two durable-runs files.
- The same file at PR #6132 head (`feat/cortex-routing-durable`): 0 `unreviewed`.
- Volume: `public.cortex_routing_census_7d` (the post-pull census view from issue #4261), read live 2027-01-01.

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
| 5 | Verify the live hops after one full night of post-deploy running: each new verb appears in the census, each stay-off holder keeps naming its verb. Report per-verb to #4162. | orion | 2027-01-06 |
| 6 | Live-test one image attachment through cortex-exec. retro_watch and juniper-affective stay off partly because image pass-through is UNVERIFIED; this closes that blocker or confirms it. | orion | 2027-01-08 |
| 7 | Sweep stale entries (gate rule 3: a file that no longer calls a model directly gets its entry deleted) after the deploys. Report to #4162. | orion | 2027-01-09 |
| 8 | Decide: does cortex itself carry the GPU pool hold, or does each durable-run-shaped caller keep its own `gpu_lease` (what #6132 does)? No further durable-run-shaped migration is ordered until this is decided. | juniper | 2027-01-15 |

Done test for #4162, stated in the issue itself: the `unreviewed` count in the
registry reaches Juniper's target. Under this order the count reaches 0 on main
by 2027-01-04; close #4162 once step 5 has reported.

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
| services/orion-recall/app/lived_rewrite.py | `decided` stay-off, verb named: 333 of 377 calls named on 2027-01-01 | juniper | 2026-12-25 |
| services/orion-vision-council/app/foveal_probe.py | `decided` stay-off: image pass-through UNVERIFIED | juniper | 2026-12-25 |

Open on the two PRs (13). "7d calls" is the holder row in the census view read
2027-01-01; "no row" means no direct calls under that holder in the window:

| File | Disposition | PR | Verb | 7d calls |
|---|---|---|---|---|
| services/orion-mind/app/llm_client.py | `decided` stay-off | #6130 | `mind_*` (5,920 of 7,019 calls already name one) | orion-mind 7,019 |
| services/orion-cortex-orch/app/decision_router.py | `decided` stay-off (off by default) | #6130 | `auto_depth_select` | inside cortex-orch 695 |
| services/orion-cortex-orch/app/memory_extractor.py | `decided` stay-off | #6130 | `memory_card_annotate` | inside cortex-orch 695 |
| services/orion-hub/scripts/retro_planner.py | `decided` stay-off | #6130 | `retro_goal` / `retro_goal_v2` | orion-hub-retro 385 |
| services/orion-hub/scripts/retro_watch.py | `decided` stay-off (game frames; order step 6) | #6130 | `retro_watch_look` | orion-hub-retro-watch 44 |
| services/orion-juniper-affective-state/app/vision_backend.py | `decided` stay-off (clip frames; order step 6) | #6130 | `juniper_affect_vision` | no row |
| services/orion-agent-council/app/llm_client.py | `decided` stay-off | #6130 | `agent_council_generate` | no row |
| services/orion-dream/app/llm.py | migrated (timeout 185 s) | #6130 | `dream_recombine` | dream 60 |
| orion/memory/crystallization/concept_relation.py | migrated (library; counts under its caller's holder) | #6130 | `memory_concept_relation` | no separate row |
| services/orion-hub/scripts/concept_relation_classifier.py | migrated | #6130 | `hub_concept_relation_classify` | inside hub 199 |
| services/orion-hub/scripts/curiosity_finding_register.py | migrated | #6130 | `curiosity_finding_judge` | inside hub 199 |
| services/orion-durable-runs/app/core_page_fold.py | migrated (cortex-exec keeps the `memory_distill` route) | #6132 | `core_page_fold` | inside orion-durable-runs 446 |
| services/orion-durable-runs/app/runner.py | migrated (keeps `gpu_lease`; verb timeout 930 s) | #6132 | `durable_frozen_evidence` | inside orion-durable-runs 446 |

Merge order inside the open PRs is fixed by stacking: #6130, then #6132.
Verification inside step 5 goes by live volume: mind first (7,019), then
cortex-orch (695), durable-runs (446, nightly), hub-retro (385+44), hub (199),
dream (60), then the two holders with no row this window.

## The issue's two blockers, as of 2027-01-01

- cortex does not carry a caller's GPU pool hold. Still true in code; PR #6132
  works around it (the caller keeps its lease, 930 s verb timeouts). Order step
  8 turns the workaround into a decision.
- cortex carries image attachments in code (`orion/schemas/cortex/contracts.py`,
  `services/orion-cortex-exec/app/executor.py` `_attachments_from_ctx`), still
  UNVERIFIED live. Order step 6 tests it. Until then the frame-carrying
  stay-offs (`retro_watch`, `juniper_affect_vision`, `foveal_probe`) stay off on purpose.

## Volume, 2026-12-01 audit against the 2027-01-01 census

| Caller | 12-01 audit (7d) | 2027-01-01 census (7d) |
|---|---|---|
| orion-recall | 5,514 | 377, of which 333 name a verb |
| orion-mind | 5,169 | 7,019, of which 5,920 name a verb |
| orion-topic-foundry | 4,035 | migrated: no direct row |
| vision-council | 3,771 | 715 |
| Hub retro planner | 1,363 | orion-hub-retro 385 |
| orion-memory-consolidation | 802 | migrated |
| cortex-orch direct | 744 | 695 |
| Hub retro watch | 362 | orion-hub-retro-watch 44 |
| orion-durable-runs | 263 | 446 |
| dream | 85 | 60 |

The recall row is the pattern to expect after a `decided` entry: the call stays
direct but names its verb, so the census can tell which code asked. The ratchet
holds either way: a new entry cannot be `unreviewed`, and a `decided` entry
cannot go back.
