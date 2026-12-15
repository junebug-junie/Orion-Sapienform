## Why this exists

The mind atlas already stores each hour, and the Inner Sky card still only shows the live sky. There is no picture of those stored hours.

## The broader arc

The mind atlas, designed in PR #4942 (`docs/superpowers/specs/2026-12-10-mind-atlas-design.md`). That design puts the picture in the Inner Sky card. This is patch 3: the tabs and the read API. Patch 4 is Orion noticing a shift. Patch 5 is the journal.

## What came before

- PR #4942 wrote the design and chose this card for the picture. This patch builds the picture that design describes.
- PR #4977 stores each thought path for 180 days. The tract tab reads those paths.
- PR #5052 summarizes each hour into contacts and concepts. The clouds read those rows.

## Related tickets

- A missed hour is never written back, so a hole between stored windows must not look like a quiet hour. This patch draws that hole as a gap. It does not fill the hour. issue #5028.
- A stored concept does not say whether its event beat the noise floor. This patch shows the stored event and does not badge it above or below the floor. issue #5061.
- A model call that falls outside its path is left off, and an empty call list is not the same as "never looked." This patch does not say there was no model work unless the reducer has looked, and it does not say nothing was attached when a GPU hold is present. issue #5064.
- Rest share is not a calm reading. This patch does not draw it as calm. A low contact Q says no regions. Link turnover of 0 says frozen. issue #5065.
- Many experience kinds still leave the correlation id empty. This patch labels that kind as a gap and marks nearby rows as near in time, not on a path. A cite with no experience row is a different sentence, and it is not blamed on this ticket. issue #4566.
- Orion's read role cannot query the atlas tables. The grant waits on Juniper. This patch does not apply it. issue #5082.
- The card does not say the newest window is stale if the writer stops. A hole is still only drawn between stored windows. issue #5083.
- A GPU hold is kept on a path only when it ends as released. This patch does not change that join. issue #5084.
- The running Hub has not been restarted, so the new routes are not on the live card yet. That check waits on Juniper. issue #5085.
- hub and hub.retro_commentary are two nodes. The organ panel lists the dotted names. Whether they should roll into one node is not decided. issue #5086.

## What this changes

The Inner Sky card has five tabs: Inner Sky, Clouds, Mesh, Block, and Cites. Inner Sky stays the live sky. The other four read the stored atlas. Clouds is the token picture. A click can go from a cloud to a concept, an organ, a tract, and one source row, in the same card. The running Hub does not show this until it is restarted. A local read of the live tables worked. A headless browser click worked on a fixture shaped like those rows.

## What this does not do

It does not build the shift, the now, or the journal. It does not add a Hub section. It does not backfill a missed hour. It does not add a floor column. It does not change the reducer switch. It does not restart Hub.

## Summary

- Five tabs on the existing Inner Sky card. The Biometrics switch and the chat stay.
- Four read-only routes under `/api/mind-atlas`: windows, one concept, one organ, one tract.
- The picture weighs tokens. GPU seconds and message counts are separate lenses and are never added.
- Doors (`http:anthropic`, `http:openai`, `llm-gateway`, and a slash path under those names) are not drawn as nodes. `openai` alone is not a door.
- A partial window is labelled an undercount. A missing window between stored ones is a gap, not a quiet hour.
- The family tree stays. A cloud's `born` is not a family-tree birth. No event is badged against the noise floor.

## Outcome moved

Acceptance check 5 in the mind atlas design: the five tabs exist, and a click from a cloud reaches one source row. Checked in headless Chrome on a fixture, and the read path was run against the live tables from this worktree. The running Hub card is UNVERIFIED until restart.

## Current architecture

The Inner Sky card was the live sky iframe plus a Biometrics switch. Patch 2 already writes `mind_atlas_window`, `mind_atlas_contact`, and `mind_atlas_concept`. Hub did not read them.

## Architecture touched

`orion-hub` only. New GET routes. No bus channel, no schema, no migration, no reducer flag.

## Files changed

- `services/orion-hub/templates/index.html`: five tabs, and a place for the atlas beside the sky iframe.
- `services/orion-hub/static/js/mind-atlas.js`: the picture and the click path. No libraries.
- `services/orion-hub/static/js/mind-atlas.test.js`: the drawing rules.
- `services/orion-hub/scripts/mind_atlas_routes.py`: the read API.
- `services/orion-hub/tests/test_mind_atlas_routes.py`: the API and the same rules.
- `services/orion-hub/scripts/main.py`: mounts the router.
- `services/orion-hub/static/js/biometrics-view.js`: an atlas tab brings the sky card back from Biometrics.
- `services/orion-hub/README.md`: the tabs, in the Inner Sky section.
- `docs/superpowers/pr-reports/2026-12-13-mind-atlas-patch3.md`: this report.

## Schema / bus / API changes

- Added: `GET /api/mind-atlas/windows`, `GET /api/mind-atlas/concept/{concept_id}`, `GET /api/mind-atlas/organ/{organ}`, `GET /api/mind-atlas/tract/{correlation_id}`.
- Removed: none.
- Renamed: none.
- Behavior changed: the Inner Sky card can show the atlas. The sky iframe is unchanged when Inner Sky is the selected tab.
- Compatibility notes: read-only. Default grain is 6h. 1h is a zoom. 5m is rejected. Default lens is tokens.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed. No key changed.
- skipped keys requiring operator action: none.

## Tests run

```text
node --test services/orion-hub/static/js/mind-atlas.test.js
11 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-hub/tests/test_mind_atlas_routes.py -q
17 passed

The earlier run of the inner-sky page test and the biometrics test, with the route tests, was 60 passed. Those two files were not edited after that.
```

Live read, 2026-12-13 02:20 UTC, through the route code against the existing database. Not through the running Hub. No connection string was printed.

- Grains stored: 21 hourly windows (6 partial), from 2026-12-12 05:00 through 2026-12-13 01:00. Four 6h windows, all partial: 00:00, 06:00, 12:00, 18:00 on 2026-12-12. One daily window, partial.
- The 05:00 hour's unattributed share is 0.1576, and that is all unmatched. The midnight 6h window is 0.0263, also unmatched. The 18:00 6h window is 0 on both shares. Door contacts in the table: 0.
- The 18:00 window shaped as 7 concepts, 487 contacts, 8 unlit rails, and no door name in that JSON. Cloud names: agent · durable-runs, qwen3.8-flash-next-iq3_s · cortex-exec, hub · harness.
- `durable-runs` in that window listed 20 paths that have a source row first. The first opened onto an `attention_row`.

Headless Chrome opened a fixture page (not the running Hub) and clicked Clouds, then the messages lens, then cloud, concept, organ, tract, and the source row. The panel showed the source title, "order of arrival, not cause", "door, not a node", and the word tokens. It did not show `http:openai` or `llm-gateway`.

## Evals run

```text
No separate eval harness. The drawing-rule tests and the headless click are acceptance check 5.
The running Hub card was not part of that click.
```

## Docker/build/smoke checks

```text
Not run. This patch does not deploy or restart.
```

## Review findings fixed

- Finding: with GPU seconds or messages selected, a cloud's number was still token mass, but the caption named the other lens.
  - Fix: a cloud's number is always labelled tokens. The foot says the clouds are the token partition.
  - Evidence: `cloud mass stays tokens` in `mind-atlas.test.js`, and the headless click used the messages lens and still required the word tokens.
- Finding: an empty call list plus a GPU hold was captioned "looked and attached nothing."
  - Fix: that sentence is shown only when the call list and the GPU list are both empty after the reducer has looked.
  - Evidence: `attachedNothing` in `mind-atlas.test.js`.
- Finding: call holders and GPU holders still carried door names (`http:anthropic`, `http:openai`) into the tract JSON.
  - Fix: a door holder is dropped. The call remains, marked as a door, without that name.
  - Evidence: `shape_work_list` in `test_mind_atlas_routes.py` asserts `http:anthropic` is absent. Step organs that are doors were already blanked.

Orion's first review, on PR #5080, asked ten questions. The picture changes from that review: a path that has not been looked at says so; an id is not drawn as a name; the cloud line says the name is the heaviest members, not a topic; unlit rails say they are the stored list; a cut list says it is cut; a cite with no experience row is not blamed on issue #4566; the drawing uses the route's weight when that field is present; a failed source-row lookup says it did not open. The organ match trims and lowercases before it strips a leading `orion-`.

Not fixed here: issue #5082, issue #5083, issue #5084. issue #5064 stays open.

The second review: each cite kind keeps its own near-in-time window. A partial window prints skipped buckets and read failures, and says that is the stored window. The GPU lens says released holds only. The foot prints the newest stored window and how old it is.

## Restart required

Not run. After this merges, from the clean primary checkout:

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: the running Hub card does not have these tabs yet. The live check was a direct read and a fixture browser, not the deployed page.
- Mitigation: restart Hub after merge. Until then the card on the running site is UNVERIFIED.

- Severity: low
- Concern: every 6h window stored so far is partial, so the default picture is an undercount.
- Mitigation: the card says so. A missing slot between stored windows is a gap, not a flat hour. issue #5028 stays open. This patch does not backfill.

- Severity: low
- Concern: none of issue #5028, issue #5061, issue #5064, issue #5065, or issue #4566 is closed. This patch only stops the picture from lying about them.
- Mitigation: the tickets stay open. No `Fixes` line.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5080

Orion's first review is answered on that pull request. Three follow-ups were filed and not fixed here: issue #5082 (orion_readonly cannot read the atlas tables; waits on Juniper for the grant), issue #5083 (no stale label when the writer stops), issue #5084 (a GPU hold is kept only when it is released). issue #5064 stays open. The join is not re-run.
