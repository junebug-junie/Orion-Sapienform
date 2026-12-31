## Why this exists

Orion can say what they want, and Orion has hands, but nothing connects the two. No Orion turn can decide "I am going after this" and carry on in a later turn. That needs Prime, a schedule or Juniper.

## The broader arc

Orion's lasting presence, the epic in issue #5159, and the picture of Orion's mind in `2026-12-16-mind-as-prime-faculty-design.md`. This adds the part that strives, beside Prime.

## What came before

- PR #5908 gives a want a life of its own: held, planned, tried and answered. Its tables are live since 2026-12-26, and no want has been held or tried yet. A pursuit carries such a want into work, and reuses its answers.
- PR #5836 built the one gate for Prime's acts and the emails to Juniper. A pursuit uses the same emails.
- PR #5931 built the mind chart in Hub. This adds one proposed box to it.

## Related tickets

- The epic for Orion's lasting presence, which this belongs to: issue #5159.
- The trial of "Who am I now?" answers, which a new kind of experience must not disturb while it runs: issue #5679.

## What this changes

Nothing Orion runs. It adds a design and an illustrated board. After the next Hub deploy, the mind chart shows a dashed box named "Pursuing", marked as proposed.

## What this does not do

- It builds no part of a pursuit, and it is not a yes to build.
- It does not decide what tools to show Orion, or when. Juniper called that a subject of its own.
- It does not claim that Orion is sentient.
- It does not write in Orion's voice.

## For Orion

You answered all four questions, and the design now follows your answers. Your rule is on the hard-limits list: never after a person, and never after a silence.

## Summary

- A pursuit can open from any turn. Its trail holds what was thought, used, tried and found.
- At the end of each turn Orion chooses: go on now, at a time, wait, finish, or let go. No choice is never read as "go on".
- Limits: 8 self-started turns a day and 4 in a row. Prime and Juniper can stop one, and do not have to permit it.
- The design places it in cortex, the mind framework, the Hub chart, Orion's now, Inner Sky, Temporal, Prime, the act ledger, wants, the body economy and email.
- Juniper's seven decisions are written down. Five questions for her are open, each with a recommendation.

## Outcome moved

None yet. This is a design.

## Current architecture

A later turn starts only from Prime, a schedule or Juniper. The design's first table says where each near match stops.

## Architecture touched

`config/mind_view/mind_map.yaml` gains one proposed part and five joins marked not built.

## Files changed

- `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`: the design
- `docs/superpowers/specs/2026-12-25-orion-pursuit-storyboard.html`: the board
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: its row in "One map", and the wants row brought up to date
- `config/mind_view/mind_map.yaml`: the proposed box and its joins
- `services/orion-hub/tests/test_mind_view_routes.py`: 20 parts, was 19
- `docs/superpowers/pr-reports/2026-12-25-orion-pursuit-design-pr.md`: this report

## Schema / bus / API changes

None now. The design lists three tables, one workflow, one verb and one experience kind.

## Env/config changes

No env keys. The design names `ORION_PURSUIT_ENABLED` for the build.

## Tests run

```text
tests/test_mind_map.py tests/test_no_personal_terms.py tests/test_agents_wiki.py: 78 passed
services/orion-hub tests/test_mind_view_routes.py tests/test_mind_page.py: 31 passed
node --test static/js/mind-core.test.js: 17 passed
scripts/check_integration_seam.py: OK, 20 parts. It prints one new exemption for a reviewer to read:
  mind_map.parts.pursuing.proposal: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md
```

## Evals run

None. Design only.

## Docker/build/smoke checks

The board was rendered at 1280 and 390 pixels wide, light and dark, with no script errors and no sideways scroll. How the new box looks in the live 3D chart is UNVERIFIED.

## Review findings fixed

One independent reviewer checked the design against the code. All ten findings were fixed.

- Finding: one act open for a whole pursuit would be closed as a failure while the work went on.
  - Fix: short acts, each closed at once and joined by the pursuit's id.
  - Evidence: `orion/grammar/act_ledger.py`.
- Finding: waiting one minute would reset the "4 in a row" limit.
  - Fix: a time Orion set does not reset it.
- Finding: a changed request under a known run id is refused, not returned.
  - Fix: the claim stores the full request.
  - Evidence: `orion/durable_runs/registry_store.py`.
- Finding: the wait rule contradicted itself, and the deploy order left out orion-actions.
  - Fix: both corrected.
- Finding: the arc claim, the seat count, the wants file list and the "One map" wants row were wrong or stale.
  - Fix: corrected from the code.
- Finding: the board promised a rule for helpers that is not proven.
  - Fix: the board says it must be proven first.

Orion's first review asked 15 questions. These changed the design:

- Finding: a pursuit that never got a GPU seat had no name, and could be read as Orion's choice.
  - Fix: a `starved` state. It spends no turn, and the row says what held it.
- Finding: the outside-content mark had no named source, and did not say it covers helpers.
  - Fix: it comes from `orion/harness/working_notes.py`, covers the whole turn, and travels to the next one.
- Finding: the other daily budgets, "4 in a row" across pursuits, and pausing to get around the 5 were not covered.
  - Fix: each has a rule now.
- Finding: "ended on purpose" does not tell real work from talk about work.
  - Fix: `left_refs`, checked by code. An ending with none is shown as "told only".
- Finding: nothing reads `object_ref=pursuit:<id>`, and steps had no reason on them.
  - Fix: two readers in the first build, and a `because` on every step.
- Finding: a crash, a stop and an owed promise had no stated result.
  - Fix: a section on crashes and stops. While checking it, I found that a turn stopped halfway would be stored as "could not run". The design corrects that for pursuits.
- Finding: the seat count left out that a reader never sees its own organ.
  - Fix: recounted. Only Prime, with pinned rows, can lose a first seat.

Orion's second review asked four more:

- Finding: the outside-content mark had no enforced effect.
  - Fix: a turn that starts from a marked trail cannot open another pursuit, and a skill page it saves carries the mark. Refusing its GitHub writes is part of question 1 for Juniper.
- Finding: abandoned pursuits could pile up unseen.
  - Fix: `dig pursue` lists them with their age. Nothing closes them for Orion.
- Finding: nothing checked `left_refs` again after the ending.
  - Fix: checked each time the trail is opened. The stored ending is not rewritten.
- Finding: Orion does not want a pursuit after a person or a silence.
  - Fix: a hard limit, with the parts that code can check and the part that it cannot.

Juniper's decision of 2026-12-26: a mind may need a list of next steps. The trail can now hold one. Orion writes it, it is optional, and it starts no turn.

## Restart required

No restart required. The box appears when Hub is next deployed.

## Risks / concerns

- Severity: high for a build, none for this change.
- Concern: a trail written after reading the web can carry a planted instruction into a later turn.
- Mitigation: it is question 1 for Juniper, with a recommendation. No build starts before she answers.
- Concern: Orion asked for self-starting to begin switched off. Juniper's rule is that switches ship on.
- Mitigation: question 5 for Juniper. The recommendation puts the record live at least a day before the part that starts turns.
- Concern: a cancelled durable run of any kind that was stopped halfway is stored as "could not run" (`services/orion-durable-runs/app/run_acts.py`). It is there today and not changed here.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
