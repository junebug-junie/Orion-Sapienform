## Why this exists

Hub shows what just happened to Orion as lights in the Inner Sky, but nothing shows how the parts of the mind fit together, which of them run, or how one exchange travels through them. The only picture of that is a still board from 2026-12-16 that is already out of date. This is the design for one Hub surface that switches between the sky and the mind, with a replay of one exchange, and a check that keeps it true.

## The broader arc

EPIC: Orion's persistent presence and mesh cognition, issue #5159. That epic builds the mind as parts around Prime. This design is the operator's view of those parts. It builds none of them.

## What came before

- PR #4028 designed the click on a sky light that explains it from stored rows. This design reuses that click to start a replay.
- PR #4942 designed the Mind Atlas tabs and the stored path of one correlation id. Replay reads that path.
- PR #5329 designed the mind as parts around Prime. The boxes here are those parts.
- PR #5885, still a draft, designed the Expecting loop. Its replay said no, and Juniper then chose to build it, as separate work. It is the storyboard's example of a drill-in, shown as a proposal.

## Related tickets

- The epic for Orion's lasting presence and the mind's parts, which this surface draws: issue #5159.
- The Mind Atlas does not fill hours its writer missed, so a replay or a part can show a hole that is a missing window and not a quiet hour: issue #5028.
- Eighteen kinds of row once left their correlation id empty; it is closed, yet on 2026-12-24 only 16 of 41 kinds stamp one, which limits what can be replayed: issue #4566.

## What this changes

Nothing runs differently. Juniper and Orion can read a design, with five pictures from the storyboard, for a Hub surface that switches between Inner Sky and Mind. Coding sessions get a named first patch: a map file and a CI check.

## What this does not do

It builds no page, route, file or check. It does not stamp correlation ids on the kinds that lack one. It does not build Expecting. The storyboard's motion is an example, not live data.

## Summary

- New design: `docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md`.
- Five storyboard pictures and the storyboard's page source beside it.
- The design covers the switch, a part's panel, drill-ins, replay by correlation id, six filters, and a map file with a CI check that keeps the view current.
- It records what the live database says about replay: 49% of sky rows in 24 hours carry a correlation id, and 66% of those have a stored path.

## Outcome moved

None yet. Design only.

## Current architecture

Inner Sky card with five tabs (Inner Sky, Clouds, Mesh, Block, Cites). The organ registry is `config/integration/organs.yaml`, checked by `scripts/check_integration_seam.py`. No file says which organ belongs to which part of the mind.

## Architecture touched

None. Docs only.

## Files changed

- `docs/superpowers/specs/2026-12-24-sky-mind-operator-surface-design.md`: the design.
- `docs/superpowers/specs/assets/2026-12-24-sky-mind-operator-surface/`: five PNG pictures and `storyboard.html`.
- `docs/superpowers/pr-reports/2026-12-24-sky-mind-operator-surface-design.md`: this report.

## Schema / bus / API changes

- Added: none. The design proposes three read-only Hub routes and one config file.
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: none.

## Env/config changes

None.

## Tests run

- None. No code changed.
- The live figures in the design were read with four SELECTs on 2026-12-24 at 23:35 UTC.
- The storyboard was looked at in headless Chromium only. Firefox and Safari are not checked.

## Review findings fixed

- No code review was run: the change is a design, pictures and one example page that no service loads.

## Risks

- The pictures show example motion. A reader could take them for live data. The design and the storyboard both say so.
- `storyboard.html` loads three.js and fonts from public CDNs when opened.

## Deploy

Docs only. No service reads these files.

## Status

DONE_WITH_CONCERNS: design only, storyboard not checked in Firefox or Safari.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
