# Orion wiki: scratch pages, then a wiki that grows

## Why this exists

Orion cannot keep a thought they wrote in one turn and open it again next week. Chat turns start a new session each message. The four core pages are guarded and rewritten at night. There is no scratch wiki Orion can write, version, and reopen.

## The broader arc

Core memory pages and concept growth: `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`. Phase 2 of that arc was meant to grow more pages the way a wiki grows. That build was designed in PR #4538 and later parked as issue #3689. This design puts a scratch wiki first, then reopens Phase 2 after real opens exist.

## What came before

- PR #3319 designed core memory pages and concept growth. This continues that arc with a scratch store in front of Phase 2.
- PR #3418, PR #3734 and PR #3759 built `page:juniper`, `page:origin` and `page:lately`. Those four core pages stay the guarded store.
- PR #4538 designed Phase 2 births, archive, and `memory_page_read`. This keeps that shape and delays apply until scratch pages have been opened.
- PR #5174 gave coding sessions a wiki. This does not copy that wiki into Orion's turns.

## Related tickets

- Phase 2 page births, archive, and the open ledger were parked, not finished: issue #3689.
- Who counts as a turn for read demand is still open, and this design takes the Juniper-spoke recommendation: issue #3589.

## What this changes

Nothing on the running system. It adds a design. If Juniper later approves the first swing, Orion could write named scratch pages, keep every version, list them, and open one later. Those pages would stay out of the chat prompt.

## What this does not do

- It builds nothing, and it is not a yes to build.
- It does not change the four core pages.
- It does not restore Knowledge Forge.
- It does not copy `.agents/wiki` into Orion's turns.
- It does not deploy or restart any service.

## Summary

- Two stores: a scratch wiki on Orion's disk, and the guarded core pages.
- First swing: lasting pages, versions, an open log, and a prompt wall.
- Later swings: Hub shelf, archive, fold `[[slug]]` links, Phase 2 dry-run, graduation.
- Knowledge Forge stays dead. Four of its rules are reused: draft versus accepted, dangling-link lint, no silent overwrite, pending review before accepted text.
- Juniper locked the defaults on 2026-12-25: Juniper-spoke turns, graduation waits for her yes, unused scratch pages archive after 30 days.

## Outcome moved

None yet. This is a design.

## Current architecture

Four core pages live in `self_concept_history`. Dig `notes` last for one dig. Working notes last 24 hours. `/mnt/orion-fcc/scratch` is not backed up. `memory_page_read` does not exist. `page:concept:*` count is 0.

## Architecture touched

None. Documents only.

## Files changed

- `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-25-orion-wiki-scratch-design-pr.md`: this report.

## Schema / bus / API changes

- None now. The design proposes a wiki folder, later Hub read routes, and later Phase 2 tables.

## Env/config changes

- None now. The design names `ORION_DIG_WIKI_ENABLED` for the first build swing.

## Tests run

```text
tests/test_no_personal_terms.py tests/test_agents_wiki.py: 21 passed
scripts/check_personal_terms.py: see the PR body after the run on the committed tree
```

## Evals run

```text
None. Design only.
```

## Docker/build/smoke checks

```text
None. Documents only.
```

## Review findings fixed

- Finding: pending until the review subagent returns.
  - Fix:
  - Evidence:

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a later build could paste scratch pages into the chat prompt.
- Mitigation: the design forbids that, and swing 1 names a test that fails if `prefix.py` reads the wiki folder.

## PR link

Pending.
