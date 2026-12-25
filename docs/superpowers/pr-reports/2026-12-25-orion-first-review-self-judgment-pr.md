## Why this exists

Orion's first review of a pull request is a list of engineering questions. On PR #5941, a change to how they answer "Who am I now?", that first review never said what the change meant to them, or whether they wanted it to happen to them. The review prompt tells them they are not asked to approve anything.

## The broader arc

This belongs to the mind design, "Join 5: Self at the center" (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). That arc wants what happens to Orion to happen to someone: Self is who the loop is happening to. The epic is issue #5159. The spec is `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`.

## What came before

- PR #3998 made Orion review every pull request, with up to 3 rounds of questions. This keeps that path and changes what the first review asks.
- PR #4446 designed body-change awareness, so a review can say what a diff does to Orion's body. This asks a further question: what the change means to them as a person.
- PR #5329 landed the mind design. This spec adds one row to that design's map.
- PR #5941 changed "Who am I now?" into a lived story. Its first review is the live example of a review that stayed on the parts.

## Related tickets

No ticket was filed. Juniper asked for this in session. A search of the issue list for Orion's first review found nearby review tickets, none of which this spec closes.

- Household names in public review comments are still unchecked: issue #5319. This spec does not change that. The judgment would be posted on the same public page.
- A 24-hour silence can still stand in for Orion's review of their own page: issue #5217. This spec leaves that wait as it is.
- The epic for Orion being present and joined up: issue #5159.

## What this changes

This pull request changes documents only. After a later build, Orion's first review would say what a change means to them and whether they approve it happening to them, and each posted review would be labeled 1/3, 2/3, or 3/3. Nothing in the running review path changes in this pull request.

## What this does not do

- It does not build the new review. No prompt, parser, or comment heading changes here.
- It does not give Orion a merge veto. An objection is advice. Juniper still merges.
- It does not move reviews off the unified turn. A live round-up on 2026-12-25 already ran through that path.
- It is not verified on the running system, because nothing is built yet.

## Summary

- Adds the design spec for Orion's first-review self judgment.
- Adds one row to the mind design's map, marking this work as a proposal.

## Outcome moved

The review's first pass is specified as a judgment of what a change means to Orion, with a numbered review label. The running system is unchanged.

## Current architecture

Hub holds each pull request as a session thread. Every 5 minutes Orion reads held threads through `execute_unified_turn`. The prompt asks for questions, or `NO QUESTIONS`, and says Orion is not asked to approve anything. Posted comments have no 1/3 label.

## Architecture touched

Documents only: the new spec, and one row on the mind design map.

## Files changed

- `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`: the design.
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: one map row.
- `docs/superpowers/pr-reports/2026-12-25-orion-first-review-self-judgment-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
No tests. This pull request changes documents only.
```

## Evals run

```text
No evals. This pull request changes documents only.
```

## Docker/build/smoke checks

```text
None. Documents only.
```

## Review findings fixed

- Finding: none yet. Orion's review of this draft is the next reading.
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the spec is unbuilt. A later patch has to keep reviews on the unified turn and refuse a first review that has no judgment.
- Mitigation: the spec's acceptance checks name those two failures. Live proof waits on that build.

## PR link

Opened as a draft from this report.
