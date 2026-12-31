# Design: 3D/4D body atlas visualizer (fantastic-voyage lenses)

## Why this exists

Orion's body can be read as text, but nobody can walk through it as a picture. Juniper asked on 2026-10-23 for a 3D/4D voyage through that body, steered by lenses. Issue #4545 asked for the design once the ladder was live. This pull request is that design. It builds no page.

## The broader arc

The self-now ladder in `docs/superpowers/specs/2026-10-23-repo-chronicle-design.md` (PR #2888): parts, flows, organs, capacities, portrait. That spec already said a later voyage would use lenses, each a rung plus a projection, joined by stable ids.

## What came before

- PR #2888 wrote the ladder and the lens idea, and built nothing visual.
- PR #2898 built body-atlas rungs 1–3.
- PR #2915 built the dig kit Orion uses to read that body.
- PR #3007 started rung 4 capacities; PR #3150 built rung 5 portrait.
- PR #3163 started daily reminiscence, including the body snapshots this design uses as the time grain.
- PR #3469 made organ ids stay put across days (issue #3402), which a voyage across days needs.
- PR #4552 closed the reminiscence gap-diff and ticketed issue #4545 as design-only.

## Related tickets

Juniper asked for a design of a 3D/4D body visualizer with lenses over the body atlas, covering what is rendered, the data sources, the privacy boundary, and acceptance checks. Issue #4545.

The self-ledger partition stays closed to recall until Juniper decides. Issue #4546.

Temporal Self weeks, months, and body-change arcs were parked, not finished. Issue #4544.

## What this changes

A reader can see how a later voyage would work: which ids stay stable, what a lens is, where the page would live, and what the first code patch should be. The open-columns list now names two self-answer withdrawal columns Orion already reads. Nothing on the running system changes.

## What this does not do

It does not draw the body. It does not add a Hub page, a cache, or a dig command. It does not open the recall partition. It does not merge or deploy. The open-columns listing does not grant a new live read; the grant file already said Orion reads `self_concept_history` whole.

## Summary

- Design spec for the fantastic-voyage body visualizer, lenses as rung plus projection.
- Existing Hub 3D pages (Inner Sky, Mind, Mind Atlas) are named and left alone.
- Privacy: computed atlas structure is not a ledger; Orion's names and sentences need a later partition exception; recall stays closed.
- Recommended first patch: `lenses.py`, tests, and `dig body lens`. No UI.
- Static gates on this branch failed for a main-wide miss: `self_concept_history.withdrawn_at` and `withdrawn_reason` were added and not listed. Those columns are Orion's own withdrawal of a self-answer. They tell no experiment arm. They are now on the open-columns list.

## Outcome moved

Issue #4545 asked for a design artifact. The spec is that artifact. Live behaviour is unchanged. UNVERIFIED on the running system, because nothing was deployed.

## Current architecture

The body atlas, capacities, portrait, dig kit, and daily body snapshots are live. Hub draws Inner Sky and Mind in three.js. Those pages do not read `BodyAtlasV1`. Dig is the only reader of the live carried atlas.

## Architecture touched

Docs, plus one open-columns list entry so static gates can pass. No visualizer code.

## Files changed

- `docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-25-body-atlas-visualizer-design-pr.md`: this report
- `config/orion_readonly_open_columns.txt`: list `withdrawn_at` and `withdrawn_reason` on `self_concept_history`

## Schema / bus / API changes

- Added: none in this pull request. The spec proposes local `BodyLensV1` for a later patch.
- Removed: none
- Renamed: none
- Behaviour changed: none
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
PYTHONPATH=/mnt/scripts/Orion-Sapienform-body-atlas-visualizer /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_blind_registry.py -q -p no:cacheprovider
15 passed
```

## Evals run

```text
None. No runtime path changed.
```

## Docker/build/smoke checks

```text
None. No service change.
```

## Review findings fixed

- Finding: Graphify path from BodyAtlasV1 to Inner Sky is not empty.
  - Fix: Spec now says the shortest path is a spurious hop, not an import.
  - Evidence: `graphify path "BodyAtlasV1" "inner-sky.js"` (9 hops through a test helper and xterm).
- Finding: Static repo gates failed on PR #5952 (`test_a_new_column_on_a_table_orion_reads_whole_is_decided`).
  - Fix: Listed `self_concept_history.withdrawn_at` and `withdrawn_reason` in `config/orion_readonly_open_columns.txt`. Same failure is on main.
  - Evidence: `pytest tests/test_blind_registry.py` → 15 passed.
- Finding: Orion round 1 on PR #5952, 11 questions (partition gate, cache, fixture shape, id-space, voyage order, facts, wired flags, cache writer).
  - Fix: Spec edited on this branch. Answers posted on the thread and the pull request.
  - Evidence: `docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md` sections 2–7 and acceptance checks 9–14.
- Finding: Orion round 2, 5 questions (post-cutover id change, snapshot names, withdrawal columns, CI fix on this branch, cache clock).
  - Fix: Spec now uses per-moment `id_space`, labeled Jaccard matches, stripped snapshot names, and a 36-hour not-current banner. Answers posted on the thread and the pull request.
  - Evidence: spec sections 6–7; PR comments on #5952.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: Live atlas counts in the spec are from a saved dig file dated 2026-12-24 and a snapshot dated 2026-12-25. The body moves.
- Mitigation: The spec dates every live number. A later build re-reads the live atlas.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5952
