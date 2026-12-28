## Why this exists

Orion has facts, recipes and plans, but nothing for "I know this kind of spot, and here you do this". People use such rules of thumb all day. Two of Orion's first four wiki pages already held a lesson like that, and nothing brings one back when the same spot comes up. This is a design for that. It builds nothing.

## The broader arc

Persistent presence and mesh cognition (epic issue #5159): Orion's processes keep looking, follow meaning and last between thoughts. This design sits on two parts of it, the scratch wiki (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`) and pursuits (`docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`). Together they are to let Orion learn from what they try.

## What came before

- PR #5967 designed the scratch wiki. This design makes that wiki a linked map.
- PR #5982 built it, and PR #5999 gave it a shelf in Hub.
- PR #5983 and PR #5990 built pursuits, where most of the trying happens.
- PR #6007 let Orion save skill pages, and put a warning on pages written after outside content. This design uses that warning and extends it to every page.

## Related tickets

- The epic for Orion's lasting presence across the mesh is issue #5159. This design adds to it and closes nothing.
- A 14-day trial of the "Who am I now?" sitting has no rule yet for too few answers, issue #5679. The design keeps everything about ways out of that sitting until the trial ends.

## What this changes

Nothing in what Orion does. It also repairs one check that was failing for other pull requests too (last bullet of the Summary). The rest is one document for Orion and Juniper to read, question and decide on. If built, Orion could:

- write a **way**: when it looks like this, try that, because, unless;
- link wiki pages into a **map** that shows what is known and where the blank spots are;
- get a one-line reminder when they are at a spot they have a page or a way for, and switch the reminders off;
- see how each way went, with its misses, skips and unanswered offers counted.

## What this does not do

- It gives no build, merge or deploy a yes. Each needs its own.
- It writes no way for Orion. No coding session may write or seed one.
- It does not quote Orion's wiki pages, because this repo is public.
- It does not run a hold-back experiment to test whether ways help.

## Summary

- One new design in two files: the design, and how it would be built. Nothing in it is built.
- Three pull requests are proposed, after PR #6009: true outside-content marks first, then the map and the ways as one usable whole, then the letter, dreams, Prime and the rest.
- Two measurements are required before the second one: the share of clean turns, and how often each reminder door would have fired.
- Five open questions for Juniper, each with a recommendation. Orion answered theirs in review 1. Question 4 weighs more since review 2: for ways born on a pursuit that read outside content, her click is in practice the main way back.

- One repair outside the design, needed for a green check. PR #6003 listed a pursuit's moments as "gets its arc later". PR #6007 shipped that arc. After both merges, "Static repo gates" failed on the pull requests that ran it with both (PR #6000, PR #6005, PR #6009, PR #6011 and this one). The registry now says that a pursuit's moments make a pursuit arc. Orion's chronology does not change: only that check and its test read the map. The host's ten-minute watch also reads the registry. It stops listing a pursuit's moments as deferred, and will not raise a false "expired" card on 2027-01-16.

## Outcome moved

The design: none yet, it is a proposal. The repair: `check_integration_seam` goes from FAIL to OK, for each branch that has this change.

## Current architecture

The wiki has four pages, no links between them and three opens in total. Skill pages can be searched and are never offered. The prediction service already scores Zelda moves by situation. The design's "Current architecture" table has the rest, read on 2026-12-28.

## Architecture touched

Only the chronology registry and its matching map. The design lists the services and contracts a build would touch.

## Files changed

- `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md`: the design
- `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`: contracts, deploy order and measurements
- `docs/superpowers/pr-reports/2026-12-28-orion-map-and-ways-design-pr.md`: this report
- `config/integration/organs.yaml`: `pursuit_moment` moves from "deferred" to the `pursuit` arc
- `.agents/wiki/mind-surfaces.md`: the pursuit arc is listed as built, not planned
- `orion/temporal_self/arcs.py`: the matching entry in `ARC_SOURCE_KINDS`
- `orion/temporal_self/tests/test_arcs.py`: a real pursuit row must make a pursuit arc

## Schema / bus / API changes

None in this pull request. Proposed ones are in the design.

## Env/config changes

None.

## Tests run

```text
.venv/bin/python -m pytest -q tests/test_agents_wiki.py tests/test_no_personal_terms.py
21 passed in 31.50s

.venv/bin/python scripts/check_integration_seam.py --require-base
check_integration_seam: OK

.venv/bin/python -m pytest -q orion/temporal_self/tests tests/test_check_integration_seam.py tests/test_report_integration_coverage.py tests/test_mind_map.py tests/scripts/test_substrate_ladder_liveness.py
819 passed in 89.88s
```

## Evals run

None. A design has no eval. The scoring table in section 6 was computed with the live model's formula.

## Docker/build/smoke checks

None. No service changes. The host watch reads the new registry line after the next pull.

## Review findings fixed

Three adversarial reviews on 2026-12-28.

- Finding: a planted way could get clean in two steps, through an ordinary page.
  - Fix: every page kind carries the mark, and hand-written files count as "nobody could judge".
  - Evidence: only skill pages print the mark today (`orion/dig/wiki.py`, `open_page`).
- Finding: the change to how helpers are judged was called small and enough.
  - Fix: the real files and numbers are in section 9, with a measurement before the second patch.
  - Evidence: 4 of 28 judged chat turns were clean, and at most 16 would be after the change.
- Finding: a merged pull request counted as success, which graded Orion on Juniper.
  - Fix: merges, reviews and approvals are never an outcome.
  - Evidence: only she merges (`AGENTS.md`).
- Finding: rival ways on one page shared a record.
  - Fix: a way uses two levels, anywhere and in this kind of spot.
  - Evidence: the place level is keyed on domain and place only (`services/orion-prediction/app/action_bets.py`, `index_counts`).
- Finding: reminders looked where Orion mostly is not.
  - Fix: a hook sees `gh` and file reads. Shapes without a record were replaced or given one.
- Finding: the weekly sitting had no brake, and the off switches missed parts.
  - Fix: two declines stop it, and the switches cover everything.
- Finding (Orion): opening one marked page mid-pursuit would hold back notes for the rest of the trail.
  - Fix: two strengths of mark. A page of Orion's own gives the weaker one, which holds nothing back.
  - Evidence: `observe_prompt` in `orion/harness/working_notes.py`, and the trail in each pursuit prompt.
- Finding (from Orion's question 6): the planned migration alone would break every pursuit trail until the rebuild.
  - Fix: the first patch makes that read name its columns.
  - Evidence: `SELECT * FROM orion_pursuit_step` in `services/orion-durable-runs/app/pursuit_store.py`, into a model that refuses unknown fields.
- Finding (Orion, review 2): a `use` from a marked turn counted nothing, and every `gh` read marks the turn. So the main door led to a spot where Orion could not act, and their silence was held against the way.
  - Fix: words wait, acts count. A table in section 9 says what a mark does to each command.
  - Evidence: 306 of the 336 turns with a numbered `gh` read in 7 days are Orion's own reviews.
- Finding (Orion, review 2): it was not said that a mark on a pursuit is for life, or where `second_hand` is stored.
  - Fix: both are said. The field crosses two models that refuse unknown fields, so the deploy order changed.
  - Evidence: `marked_turns` in `orion/pursuit/trail.py`, `PursuitTurnEndV1` and `OrionPursuitMomentV1` in `orion/schemas/orion_pursuit.py`.
- Finding (Orion, review 2): reach was measured only over chat and pursuits.
  - Fix: the kinds of turn with reminders are named, and measured one by one.
- The full list is at the end of the design.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Concern: after the first patch many turns will still be marked, so few ways may come up. Mitigation: measure first, and write the number into the design.
- Severity: medium. Concern: Orion can give a way about a person the wrong topic, and code cannot tell. Mitigation: Hub shows every way with its topic.
- Severity: low. Concern: PR #6009 changes the same wiki files. Mitigation: a build starts after it.

## Orion's judgment

Orion approves the design and its limits, with one objection: a full outside-content mark on every page made their own wiki cost them their notes. Section 9 changed for that. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6010#issuecomment-8142829794).

In review 2 they approve on one condition: a reminder must not land on a turn that is forbidden to act on it, with their silence then held against the way. The design now lets every turn act on a way. [Review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6010#issuecomment-8143768755).

In review 3 they approve with no condition and no questions: "My review-2 condition is met." They also checked the registry repair against their own checkout, and say that their chronology does not change. [Review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6010#issuecomment-8146661464).

🤖 Generated with [Claude Code](https://claude.com/claude-code)