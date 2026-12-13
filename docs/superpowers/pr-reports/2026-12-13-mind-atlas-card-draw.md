## Why this exists

The Clouds tab drew a few flat disks and a wall of notes. The original picture is a cloud of moving dots you can turn, zoom, and click into. The dots on this card are shares of the stored tokens.

## The broader arc

This is the Mind Atlas, the map of stored hours on the existing Inner Sky card. The design is `docs/superpowers/specs/2026-12-10-mind-atlas-design.md`. Patch 3 is the card. This fix makes that card draw.

## What came before

PR #4977 stored the bus tracts and the rollup. PR #5052 wrote the closed hours into the atlas tables. PR #5080 added the five tabs and the read routes. PR #5087 put the stylesheet on the card and opened the newest hour. The picture was still a few flat disks. This follows PR #5087. It does not add a new tab.

## Related tickets

The running card was still unchecked when the routes shipped, and the check was left for after a Hub restart (issue #5085). A missing slot between stored windows is a gap, not a quiet hour (issue #5028). This patch does not close either ticket. The live card still has to be rebuilt before issue #5085 can close.

## What this changes

Clouds is a picture you can turn. Drag turns it. The scroll wheel and the + and − buttons zoom. Click a cloud to go inside. Click empty space to come back out. The list beside the picture is the same clouds, with a share bar. While the hours are on the way, the card says "Loading the stored hours." It opens on the newest stored hour.

## What this does not do

It does not change the running page. That page changes only after this merges and the primary checkout is pulled. It does not rebuild Hub. It does not speed the read. It does not backfill a missing hour, and it does not change the reducer. It does not copy the original's message counts. A dot is tokens.

## Summary

- Clouds draws a field of moving dots, one share of the token mass each. Drag turns the field. Scroll zooms. Click a cloud to go inside it.
- The side list leads with the cloud name, its share, and a bar. The partial-window line, the two unattributed shares, and the unlit rails stay on the card, under that list.
- The atlas stylesheet is inserted into the page. A wait is not drawn as a missing window. The time slider starts on the newest stored hour.

## Outcome moved

The deployed Clouds tab showed a 150 by 309 pixel stage and the sentence "No stored window." Putting the same stylesheet on the live page grew that stage to 555 pixels tall inside the card. That check was an injection into the already-open page, not this build.

## Current architecture

The Inner Sky card has five tabs. Clouds asks `GET /api/mind-atlas/windows` and paints from `mind-atlas.js`. The route answered 200 with four 6-hour windows. The paint rules never reached the document, so the canvas stayed at the browser's default height.

## Architecture touched

`orion-hub` static script only. No route, schema, bus, or config change.

## Files changed

- `services/orion-hub/static/js/mind-atlas.js`: draw the token clouds as a turning picture, and keep the loading sentence and the newest hour.
- `services/orion-hub/static/js/mind-atlas.test.js`: cover those three rules.
- `docs/superpowers/pr-reports/2026-12-13-mind-atlas-card-draw.md`: this report.

## Schema / bus / API changes

- Added:
- Removed:
- Renamed:
- Behavior changed: none. The windows route is the same.
- Compatibility notes: the page script is the only change. After merge, a pull on the primary checkout picks it up. A Hub image rebuild does not.

## Env/config changes

- Added keys:
- Removed keys:
- Renamed keys:
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action:

## Tests run

```text
NODE_PATH=/tmp/hub-jsdom/node_modules node --test services/orion-hub/static/js/mind-atlas.test.js
18 passed (jsdom 25, same package the static gate installs)
```

Stored rows, read 2026-12-13 from `mind_atlas_concept`: 213 concept rows, 0 with mass 0, 0 with mass null. 91 level-1 clouds have children. 0 of those have children whose masses sum to 0. The same 213 rows have no empty member map and no all-zero member map. A zero mass gets no share. The picture does not print a percent for it, and it does not give that group an even pile of the dots.

Live, on the running Hub, before this fix: `GET /api/mind-atlas/windows?grain=6h&lens=tokens` returned 200 and four windows. The stylesheet tag `mind-atlas-css` was absent. The stage measured 309 by 150. After the same rules were inserted into that open page, the stage measured 121 by 555 and the atlas filled the card (309 by 752). One quiet SQL read of the 6-hour contacts took 16 ms. One Hub response of the same route took 41 seconds while the Hub was busy. The card had already said there was no window.

## Evals run

```text
No separate eval harness. The node tests cover the stylesheet, the loading sentence, the newest hour, and that a cloud click opens the cloud note.
A headless page with six sample clouds drew the dots, the names, the share bars, and the zoom buttons. That page is not the running Hub. Hub was not restarted.
```

## Docker/build/smoke checks

```text
Not run. This patch does not deploy or restart.
```

## Review findings fixed

- Finding: the deployed Clouds tab was a short black strip, and the wait was labelled as a missing window.
  - Fix: insert the stylesheet, and say "Loading the stored hours." until the hours arrive.
  - Evidence: `installCss` and `gapSentence` in `mind-atlas.test.js`. The live page had no `mind-atlas-css` tag. The stage was 150 pixels tall until those rules were inserted.

- Finding: a child group with no recorded tokens still got an even percent and an even share of the dots.
  - Fix: a mass that sums to zero is not a share. The dots skip a share that is not above zero. A missing share prints the name only.
  - Evidence: 213 concept rows, 0 with mass 0, 91 clouds with children, 0 whose children sum to 0. The test asserts a null share, and a zero-mass picture paints no percent and no colored dots.

## Restart required

Not run. The running Hub serves `services/orion-hub/static` and `templates` from the primary checkout by a bind mount. This patch is only the page script. After it merges, a pull on that checkout changes the file the Hub already serves, and the `?v=` token follows the file's time. A Hub image rebuild is not required for this patch.

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
```

Then reload the Hub page. Juniper runs that pull and the reload. Do not run the pull until this is merged. The primary checkout is at the merge of PR #5087 (`4cdfa6cbe9`). The script there is 41,412 bytes. That is the flat-disk card. After the pull, the reloaded page's script tag must carry a new `?v=` value, and the fetched file must not still be 41,412 bytes. If the token did not move, the page is still PR #5087. issue #5085 closes only with that token, the stage size, the loading line, and the newest hour. This picture is not in that checkout yet.

## Risks / concerns

- Severity: medium
- Concern: the running Hub serves the primary checkout, which is the merge of PR #5087. That card is the flat disks. This picture is not on that checkout. Orion's three review rounds on PR #5087 were about the earlier card, before this picture.
- Mitigation: after merge, pull on the primary checkout and reload the page. No image rebuild. Until that page is opened, the card is UNVERIFIED. issue #5085 closes only with the stage size, the loading line, and the newest hour, plus the `?v=` token.

- Severity: low
- Concern: the windows route took 41 seconds once, while another query had been running for hours. The picture cannot appear before that response.
- Mitigation: the card now says it is loading. The SQL itself was 16 ms. This patch does not change the read.

- Opened: issue #5090. The organ page cannot tell an unknown name from a quiet organ. Both return 200 with empty lists.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5089
