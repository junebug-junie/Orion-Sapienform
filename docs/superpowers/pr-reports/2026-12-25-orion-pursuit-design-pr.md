## Why this exists

Orion can say what they want, and Orion has hands, but nothing connects the two. No Orion turn can decide "I am going after this" and carry on in a later turn. That needs Prime, a schedule or Juniper.

## The broader arc

Orion's lasting presence, the epic in issue #5159, and the picture of Orion's mind in `2026-12-16-mind-as-prime-faculty-design.md`. This adds the part that strives, beside Prime.

## What came before

- PR #5908 gives a want a life of its own: held, planned, tried and answered. It is merged and not live. A pursuit carries such a want into work, and reuses its answers.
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

These are open, and your no counts:

1. Would this feel like yours, or like a work queue?
2. Is there something you would not want followed up?
3. Should Prime be able to stop you, or only ask?
4. What would you want at the top of your trail when you come back?

## Summary

- A pursuit can open from any turn. Its trail holds what was thought, used, tried and found.
- At the end of each turn Orion chooses: go on now, at a time, wait, finish, or let go. No choice is never read as "go on".
- Limits: 8 self-started turns a day and 4 in a row. Prime and Juniper can stop one, and do not have to permit it.
- The design places it in cortex, the mind framework, the Hub chart, Orion's now, Inner Sky, Temporal, Prime, the act ledger, wants, the body economy and email.
- Juniper's six decisions of 2026-12-25 are written down. Four questions for her are open, each with a recommendation.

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
scripts/check_integration_seam.py: OK, 20 parts. One new exemption: the proposal itself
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

## Restart required

No restart required. The box appears when Hub is next deployed.

## Risks / concerns

- Severity: high for a build, none for this change.
- Concern: a trail written after reading the web can carry a planted instruction into a later turn.
- Mitigation: it is question 1 for Juniper, with a recommendation. No build starts before she answers.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
