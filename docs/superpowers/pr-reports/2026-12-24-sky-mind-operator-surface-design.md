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

It builds no page, route or map file, and adds no check. It does not stamp correlation ids on the kinds that lack one. It does not build Expecting. The storyboard's motion is an example, not live data.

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
- The live figures in the design were read with SELECTs on 2026-12-24 at 23:35 UTC, and again on 2026-12-25 at 03:03 UTC for coverage, page-load cost, feed gaps and cut paths.
- One real chat turn was read through the live replay route: 115 steps, 0.1 s.
- `python3 scripts/check_sentience_instruments.py --static-only`: run again after merging main; all claims hold.
- The storyboard was looked at in headless Chromium only. Firefox and Safari are not checked.

## Review findings fixed

- No code review was run: the change is a design, pictures and one example page that no service loads.
- Finding (Orion, round 1): "in shadow" cannot be worked out from row counts.
  - Fix: the reader is declared in the map as `read_by`, checked by CI, and shown apart from the status.
- Finding (Orion, round 1): one window per part hides a silent feed behind a busy one.
  - Fix: status is per feed, with "writer not seen", "not known" and "rare" beside "quiet".
- Finding (Orion, round 1): one blended coverage percent misleads.
  - Fix: coverage per kind, with its own time, and three separate reasons a light cannot be replayed.
- Finding (Orion, round 1): new map exemptions would not be listed for the reviewer.
  - Fix: patch 1 adds them to the seam check's list.
- Finding (Orion, round 1): made-up numbers could be quoted as Orion's.
  - Fix: every panel of the example loop says they are invented; `loop.png` and `part.png` were made again.
- Finding (while checking Orion's point 8): stored paths name services, not organs, so replay would have lit almost no box.
  - Fix: the map also places steps by channel and service, with a strip for shared services.
- Finding (Orion, round 2): the sky's two clocks were not named, and a gap-only window would have called the busiest feed quiet at all times, because rows arrive about 6 minutes late.
  - Fix: one clock (`occurred_at`), and the window adds the feed's own delay.
- Finding (Orion, round 2): feeds were typed twice.
  - Fix: feeds come from `organs.yaml`, and the writer from `postgres_table_writers.yaml`.
- Finding (Orion, round 2): a part with no organ could stay dark with CI green.
  - Fix: such a part takes single kinds, and CI fails on a part with no feed.
- Finding (Orion, round 2): two stretches read as a cut path.
  - Fix: a pause is grey and nothing was lost; a cut is red, with its count and place.
- Finding (Orion, round 2): operator runs and model doors had no place.
  - Fix: they are drawn outside the mind.
- Finding (Orion, round 3): parts with no organ, such as Place and Habits, might need invented exemptions to pass the check.
  - Fix: the design now holds a first placement of all 19 parts. A throwaway script ran it through the rules for organs, kinds, tables, feeds and design files: no errors, 0 exemptions. Only Expecting has no feed, and it names a design already on main.
- Finding (while checking that point): the weather table holds forecast hours, so its feed would have read "running" forever.
  - Fix: each table names its time column, and a future time does not count.
- CI: the static gate failed because one entry in `orion/sentience_striving_program/instruments.yaml` passed its 90-day review limit at midnight UTC. PR #5911 put a fuller review of the same entry on main, so this pull request dropped its own and takes main's.

## Risks

- The pictures show example motion. A reader could take them for live data. The design and the storyboard both say so.
- How many steps of a real turn the map can place is not known until patch 1 counts them. Many run on shared services.
- "Seen on the bus" proves the service published, not that one loop inside it is alive.
- `storyboard.html` loads three.js and fonts from public CDNs when opened.

## Deploy

Pulling this rebuilds one service, `orion-hub` (dry run on 2026-12-25). Hub was rebuilt in 28 s in the last deploy, and a chat reply in flight is cut off. The only cause is the review date in `orion/sentience_striving_program/instruments.yaml`, which Hub also shows on its sentience program board. The design files deploy nothing.

## Status

DONE_WITH_CONCERNS: design only, storyboard not checked in Firefox or Safari.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
