## Why this exists

The Clouds tab on the running Inner Sky card loaded the stored hours, then drew them in a 150-pixel strip. While it waited, the card said "No stored window" and called that a missing window. The drawing rules were built in the page script and never inserted into the page.

## The broader arc

This is the Mind Atlas, the map of stored hours on the existing Inner Sky card. The design is `docs/superpowers/specs/2026-12-10-mind-atlas-design.md`. Patch 3 is the card. This fix makes that card draw.

## What came before

PR #4977 stored the bus tracts and the rollup. PR #5052 wrote the closed hours into the atlas tables. PR #5080 added the five tabs and the read routes, and that is the page that was deployed. This follows PR #5080. It does not add a new tab.

## Related tickets

The running card was still unchecked when the routes shipped, and the check was left for after a Hub restart (issue #5085). A missing slot between stored windows is a gap, not a quiet hour (issue #5028). This patch does not close either ticket. The live card still has to be rebuilt before issue #5085 can close.

## What this changes

Clouds fills the card instead of a short black strip. While the hours are on the way, the card says "Loading the stored hours." It opens on the newest stored hour.

## What this does not do

It does not rebuild Hub. The running card stays the broken one until that rebuild. It does not speed the read. It does not backfill a missing hour, and it does not change the reducer.

## Summary

- The atlas stylesheet is inserted into the page. Before this, the function built the style tag and stopped.
- The picture grows to fill the card. The notes under it do not shrink away. A narrow card stacks the notes under the picture.
- A wait is not drawn as a missing window.
- The time slider starts on the newest stored hour, not the oldest.

## Outcome moved

The deployed Clouds tab showed a 150 by 309 pixel stage and the sentence "No stored window." Putting the same stylesheet on the live page grew that stage to 555 pixels tall inside the card. That check was an injection into the already-open page, not this build.

## Current architecture

The Inner Sky card has five tabs. Clouds asks `GET /api/mind-atlas/windows` and paints from `mind-atlas.js`. The route answered 200 with four 6-hour windows. The paint rules never reached the document, so the canvas stayed at the browser's default height.

## Architecture touched

`orion-hub` static script only. No route, schema, bus, or config change.

## Files changed

- `services/orion-hub/static/js/mind-atlas.js`: insert the stylesheet, say when the hours are loading, open on the newest stored hour.
- `services/orion-hub/static/js/mind-atlas.test.js`: cover those three rules.
- `docs/superpowers/pr-reports/2026-12-13-mind-atlas-card-draw.md`: this report.

## Schema / bus / API changes

- Added:
- Removed:
- Renamed:
- Behavior changed: none. The windows route is the same.
- Compatibility notes: the page script is the only change. A Hub rebuild picks it up.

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
14 passed (jsdom 25, same package the static gate installs)
```

Live, on the running Hub, before this fix: `GET /api/mind-atlas/windows?grain=6h&lens=tokens` returned 200 and four windows. The stylesheet tag `mind-atlas-css` was absent. The stage measured 309 by 150. After the same rules were inserted into that open page, the stage measured 121 by 555 and the atlas filled the card (309 by 752). One quiet SQL read of the 6-hour contacts took 16 ms. One Hub response of the same route took 41 seconds while the Hub was busy. The card had already said there was no window.

## Evals run

```text
No separate eval harness. The node tests cover the stylesheet, the loading sentence, and the newest hour.
The rebuilt card is not verified. Hub was not restarted.
```

## Docker/build/smoke checks

```text
Not run. This patch does not deploy or restart.
```

## Review findings fixed

- Finding: the deployed Clouds tab was a short black strip, and the wait was labelled as a missing window.
  - Fix: insert the stylesheet, and say "Loading the stored hours." until the hours arrive.
  - Evidence: `installCss` and `gapSentence` in `mind-atlas.test.js`. The live page had no `mind-atlas-css` tag. The stage was 150 pixels tall until those rules were inserted.

## Restart required

Not run. The running Hub serves `services/orion-hub/static` and `templates` from the primary checkout by a bind mount. This patch is only the page script. After it merges, a pull on that checkout changes the file the Hub already serves, and the `?v=` token follows the file's time. A Hub image rebuild is not required for this patch.

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
```

Then reload the Hub page. Do not run that pull until this is merged. The primary checkout is still `901bf44263`, and its script is the 37105-byte file without this fix.

## Risks / concerns

- Severity: medium
- Concern: the running Hub still serves the broken script from the primary checkout. This fix is not on that checkout.
- Mitigation: after merge, pull on the primary checkout and reload the page. No image rebuild. Until that page is opened, the card is UNVERIFIED. issue #5085 closes only with the stage size, the loading line, and the newest hour, plus the `?v=` token.

- Severity: low
- Concern: the windows route took 41 seconds once, while another query had been running for hours. The picture cannot appear before that response.
- Mitigation: the card now says it is loading. The SQL itself was 16 ms. This patch does not change the read.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5087
