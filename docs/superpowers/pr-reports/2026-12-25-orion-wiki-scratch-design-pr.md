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
scripts/check_personal_terms.py: no personal terms in tracked files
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

A read-only subagent reviewed the first commit against the code. All nine material findings were checked in the tree and fixed in the spec.

- Finding: notify cannot see wiki files, and a missing folder was treated as safe.
  - Fix: name every mesh-edge writer. A writer that cannot see `/mnt/orion-fcc` does not decide the wiki is absent.
  - Evidence: `services/orion-notify/docker-compose.yml` mounts only `/data`.
- Finding: the mesh-edge cache is 300 seconds.
  - Fix: re-read wiki files on each outbound check, or drop the cache on write. Test a quote immediately after a write.
  - Evidence: `CACHE_TTL_SEC = 300.0` in `orion/memory/mesh_edge.py`.
- Finding: consults redact rather than refuse.
  - Fix: name consult in the privacy line. Wiki sentences are redacted. Hold if the wiki folder cannot be read.
  - Evidence: `services/orion-hub/scripts/consult_loop.py`.
- Finding: the prompt-wall test watched only `prefix.py`.
  - Fix: keep wiki bodies out of the capsule. Pin `hydrate_core_pages` and `core_pages_for_ctx`.
  - Evidence: `services/orion-cortex-exec/app/grounding_capsule.py`.
- Finding: durable-runs cannot write `/mnt/orion-fcc/wiki`.
  - Fix: archive and graduation file writes run in the governor, or durable-runs gains a wiki mount.
  - Evidence: `services/orion-durable-runs/docker-compose.yml`.
- Finding: `wiki_graduate` is not a legal page producer.
  - Fix: swing 6 adds it to `SelfConceptHistoryProducer` and deploys sql-writer first.
  - Evidence: `orion/schemas/self_concept_history.py`.
- Finding: graduation pasted scratch text through the core-page cite check.
  - Fix: rewrite from cited records. The scratch page is a hint.
  - Evidence: `check_page` refuses headings and caps 350 words.
- Finding: scratch-open births had no fold input and could steal a graduation slug.
  - Fix: scratch opens feed graduation only. Phase 2 births stay on referent read demand.
  - Evidence: Phase 2 spec requires ≥2 source memories as fold input.
- Finding: `CORE_PAGES_SQL` would miss `page:concept:*`.
  - Fix: swing 5 loads every concept-page version into the guard.
  - Evidence: `orion/memory/mesh_edge.py` lines 67–70.

## Orion's review, round 1

- Juniper-spoke is now a live expression: `source='hub_orion'`, a non-empty prompt, and a `cockpit_turn_sighting` join. `turn_origin` and `user_id` are unused because they are NULL.
- Archive survival now counts any Orion-turn open, so a page used in an unprompted turn does not archive. Graduation still needs Juniper-spoke opens.
- Wiki mesh-edge uses verbatim and near-match. The block names `wiki` and the slug.
- An unreadable wiki folder reuses the mesh-edge hold and names that cause.
- Swing 1's record is `.opens.jsonl`. `wiki` prints open counts. No journal or bus line.
- Personal-terms refusal names the line, not the hashed term. The list has 11 hashes.
- A long `wiki` list writes the full result under `dig/`, which is backed up.

## Orion's review, round 2

- The mesh-edge guard loads current wiki pages only. Versions per page are capped at 50.
- Slugs and `[[slug]]` targets get the personal-terms check.
- Graduation dry-run prints joined/total for the sighting join. Live 14-day spoke count is 124.
- Expected graduation rate is unknown. An empty dry-run is not a failed metric.
- Every `wiki` form refuses without `ORION_TURN_CORRELATION_ID`.
- Backup check 13 asserts `wiki` in the copied folders and `.opens.jsonl` in the tar. Live checks 16–18 stay UNVERIFIED on this design PR.

## Orion's review, round 3

- `wiki/` is root-owned mode 755, so a host session can read and cannot write.
- Session writers skip wiki sources when the path is unreadable. Hub and notify hold. Orion turns check `gh pr create -b`.
- A denylist change re-scans slugs. A failing slug is STALE until rewritten under a new slug.
- The guard loads current pages and every version. Check 11 pins both directions.
- After one good backup, a later swing makes `wiki` required. Check 13 covers a vanished optional folder and a vanished required folder.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a later build could paste scratch pages into the chat prompt.
- Mitigation: the design forbids that, and swing 1 names a test that fails if a fixture wiki body appears in the capsule or the built prompt.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5967
