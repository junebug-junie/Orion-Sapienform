## Why this exists

The GPU tab in Hub's Biometrics window left out hecate, never showed how hot a card was, and drew one small unlabeled line per card that you could not read a value from. Juniper asked for hecate, GPU temperature, and prettier charts of real values that respond to the pointer, like the ones in the Cabinet / Office section, with the existing numbers kept and explained.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the open issues for "biometrics GPU hecate" and found no epic or design for the GPU tab. This is a direct request from Juniper on 2026-12-24.

## What came before

- The commit `bed1158fed` (2026-10-09) made the GPU tab ignore a stale answer after a node switch. This change keeps that guard and extends it to the new time window.
- The commit `dfcdee39f7` (2026-10-09) showed hecate's motherboard temperature on the Hecate tab. The server could already answer GPU questions for hecate; only the tab's node picker left it out.
- The office and closet charts (`static/js/office-env.js`, `static/js/chart-hover.js`) set the look and the hover readout this change follows.

## Related tickets

No ticket. Juniper asked for this in the session; nothing was filed.

## What this changes

In Biometrics → GPU, Juniper can pick athena, circe or hecate. Each card shows temperature, busy, memory and power as real values with a line of plain words under each, and a chart of each one. Moving the pointer over a chart, or tapping it on a phone, shows the exact value and time. The charts can show about the last 50 minutes, or 24 hours, 3 days or 7 days. A node that is switched off still shows what it recorded. A fold-out explains what every number means.

## What this does not do

- It does not keep a history of "busy %". No node stores that per card, so that chart only exists for the last 50 minutes.
- It does not change the small charts on the Athena, Circe and Hecate tabs.
- It does not change what any node measures or stores, and it adds no setting.
- It is not verified in the running Hub. It was rendered in a local test page against the live nodes and the live database.

## Summary

- Node picker gains hecate; a window picker (now / 24h / 3d / 7d) is new.
- Cards show temperature, busy, memory (GB) and power (W against the card's limit), each with a caption.
- New chart module `static/js/metric-chart.js`: scale, time span, low and high, a hover and touch readout, and a line that breaks across a gap.
- New route `GET /api/biometrics/preview/gpu_history` reads per-card temperature, power and memory that every node already writes.
- `GET /api/biometrics/preview/gpu` now returns temperature, the power limit, and a trend of every charted reading; its `limit` goes up to 100.

## Outcome moved

The GPU tab went from one unreadable utilization line per card on two of three nodes to four readable, interactive charts per card on all three, with temperature.

## Current architecture

`biometrics-view.js` polled `/api/biometrics/preview/gpu?node=&limit=40` every 10 s for athena or circe. The route read the node's own `/raw/recent` buffer and returned the newest sample plus a utilization-only trend. The card drew that trend with `sparkline()`, which has no axis and no hover. Temperature was in the raw sample and was dropped.

## Architecture touched

- Hub read API: `services/orion-hub/scripts/biometrics_preview_routes.py`.
- Hub page: `templates/index.html` (GPU subview), `static/js/biometrics-view.js`, new `static/js/metric-chart.js`.
- Read only: `orion_biometrics_summary.measurements` (keys `gpu{index}_temp_c`, `_watts`, `_mem_used_mb`, `_mem_total_mb`, written by `orion/telemetry/biometrics_pipeline.py`). No writer changed.

## Files changed

- `services/orion-hub/scripts/biometrics_preview_routes.py`: `_gpu_num`, extra card and trend fields, `limit` up to 100, `query_gpu_history_rows`, `gpu_history_from_rows`, the `/gpu_history` route.
- `services/orion-hub/static/js/metric-chart.js`: the chart (new).
- `services/orion-hub/static/js/metric-chart.test.js`: its unit and DOM tests (new).
- `services/orion-hub/static/js/biometrics-view.js`: tiles, chart models, history cache, node and window pickers.
- `services/orion-hub/static/js/biometrics-view.test.js`: tests for the above.
- `services/orion-hub/templates/index.html`: hecate button, window buttons, legend, "What these numbers mean", the script tag.
- `services/orion-hub/tests/test_biometrics_preview_api.py`, `tests/test_biometrics_view_ui.py`: route and wiring tests.
- `services/orion-hub/tests/test_gpu_history_pg.py` (new), `.github/workflows/orion-hub-energy-pg.yml`: the history SQL on a real Postgres.
- `services/orion-hub/README.md`: the GPU cards paragraph.

## Schema / bus / API changes

- Added: `GET /api/biometrics/preview/gpu_history?node=&window=24h|3d|7d`. Returns `{ok, node, window, bucket_sec, clock_ahead_rows, cards: [{index, memory_total_mb, series: {temperature_c|power_draw_watts|memory_used_mb: [{t, v, max}]}, stats: {name: {min, max}}}]}`. `ok` is false only when the read failed (`error: history_unavailable`).
- Added on `GET /api/biometrics/preview/gpu` cards: `temperature_c`, `power_limit_watts` (numbers or null). Trend items gain `temperature_c`, `memory_used_mb`, `power_draw_watts`.
- Behavior changed: `/gpu` accepts `limit` up to 100 (was 60).
- Removed / renamed: none.
- Compatibility notes: the added fields also reach the urgent-curiosity evidence bundle (`scripts/urgent_evidence.py`), which drops `trend`; 281 bytes in all on the live bundle (16,910 to 17,191, cap 32,000; measured 2026-12-24 ~15:20Z). No bus channel and no schema registry entry changed.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
cd services/orion-hub && PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_biometrics_preview_api.py tests/test_biometrics_view_ui.py tests/test_urgent_evidence.py tests/test_biometrics_node_client.py -q
  103 passed, 4 skipped

cd services/orion-hub && ... -m pytest tests -q -x -k "panel or ui or biometrics or index or template or static or hub_home or cabinet or office or gpu"
  1201 passed, 40 skipped, 6163 deselected   (run before the review fixes; the four files above were re-run after them)

cd services/orion-hub/static/js && NODE_PATH=<jsdom> node --test metric-chart.test.js biometrics-view.test.js chart-hover.test.js
  54 passed, 0 skipped (the 8 DOM tests need jsdom, which CI installs)

cd services/orion-hub && ORION_TEST_PG_URI=<throwaway Postgres> ... -m pytest tests/test_gpu_history_pg.py -q
  2 passed (the real SQL; CI runs it in orion-hub-energy-pg.yml, where it must not skip)
```

## Evals run

```text
None. This is a read-only page with no model call and no scored behavior; there is no eval harness for it.
```

## Docker/build/smoke checks

```text
No image built. Local smoke, 2026-12-24 ~12:04Z: a throwaway FastAPI app served the real router and
static files from the worktree, reading the live node APIs and live Postgres (read only), and
headless Chromium (puppeteer) drove the GPU subview cut from index.html:
  - athena, now:   2 cards, 4 charts each; hover readout "Thu, Dec 24 11:43:29 AM · Temperature 43 °C"
  - hecate, 24h:   status "2 GPU(s) on hecate"; gpu_history ok=True, bucket_sec=300, 2 cards,
                   288 temperature points, raw low 38 / high 75 °C
  - circe, 7d:     4 cards at phone width (390 px); ~19,900 rows, query about 1.7 s
  - no page error (one 404 for the favicon the test page does not have)
After Orion's first review, 2026-12-24 ~13:48Z: Playwright Firefox (desktop), WebKit (desktop) and WebKit
(iPhone 14 size, touch), a small test page with made-up readings that change on every poll:
  - code before the fix: the readout was gone after two redraws in all three
  - code now: same reading and time still showing after two redraws, and it closes on leaving or tapping elsewhere
Not checked: Safari itself, a real phone, and the page inside the running Hub.
```

## Review findings fixed

A subagent reviewed `git diff origin/main...HEAD` by hand (it reported no code-review skill in its tool list). No blocking bug; six findings, all fixed in `a945c93b3a`.

- Finding: bucketing a week of circe rows took 0.85 s of plain Python on Hub's event loop, once a minute while the tab is open.
  - Fix: `gpu_history_from_rows` runs in `asyncio.to_thread`.
  - Evidence: the reviewer measured it on live rows; route tests pass through the thread.
- Finding: on a phone, a tap showed the readout only while the finger was down.
  - Fix: a touch pointer leaving does not hide the readout; a tap elsewhere does.
  - Evidence: DOM test "a tap on a phone keeps its readout after the finger lifts, until a tap elsewhere". UNVERIFIED on a real phone.
- Finding: the line was drawn through one or two empty buckets, against the README.
  - Fix: points sit on a fixed bucket grid; the line breaks past 1.5 buckets.
  - Evidence: `test_gpu_history_points_sit_on_a_grid_so_an_empty_bucket_is_a_hole`, and the JS test "a missing bucket breaks the line".
- Finding: a row stamped after now was plotted, and a series could hold 289 points.
  - Fix: future rows are dropped; the last bucket takes a row exactly at now.
  - Evidence: `test_gpu_history_drops_a_row_from_the_future_and_never_exceeds_max_points`.
- Finding: an empty window was reported as a failed read and re-queried every 10 s, and labelled "history unavailable".
  - Fix: `ok` is true when the read worked; "history unavailable" only on an error.
  - Evidence: `test_gpu_history_route_with_no_rows_is_an_empty_answer_not_a_failure`, and the JS chart-model test.
- Finding: a history chart's head number is a bucket average but was labelled "now".
  - Fix: it reads "latest avg" and the aria label says "latest average".
  - Evidence: DOM test "a history chart says its head value is the latest average".

Orion's first review, nine questions. Four led to changes:

- Finding: a redraw (about every 30 s) wiped the readout Juniper was looking at.
  - Fix: `restoreReadout` puts it back on the same chart at the same moment.
  - Evidence: the browser check above, and two DOM tests.
- Finding: holes in a history line could move between refreshes, because buckets were counted from `now`.
  - Fix: buckets are counted from the epoch.
  - Evidence: `test_gpu_history_a_hole_stays_where_it_is_when_only_now_moves`.
- Finding: a node whose clock runs slightly fast lost its newest readings with no notice.
  - Fix: up to 2 minutes ahead counts as now; further ahead is left out and logged.
  - Evidence: `test_gpu_history_a_slightly_fast_clock_keeps_its_newest_reading_and_a_broken_one_is_logged`.
- Finding: no test ran the history SQL or pinned its TEXT-timestamp cutoff.
  - Fix: `tests/test_gpu_history_pg.py` runs the route on a real Postgres, in CI.
  - Evidence: with an ISO-Z cutoff put in on purpose, the 24h test fails.

Orion's second review, four questions, all acted on:

- Finding: with no cards and a failed history read, the status line said "nothing recorded".
  - Fix: it says "history unavailable".
  - Evidence: JS test "no cards: a failed history read and a fast clock are named".
- Finding: a failed history read was retried every 10 s, against a database that may already be slow.
  - Fix: a failure is held for 60 s, like a good answer.
  - Evidence: JS test "a failed history read is held for a minute".
- Finding: a node whose clock is more than 2 minutes fast showed an empty window with no reason.
  - Fix: the route returns `clock_ahead_rows` and the status line says how many readings were left out and why.
  - Evidence: `test_gpu_history_route_counts_the_rows_of_a_node_whose_clock_is_broken`, and the JS test above.
- Finding: the size of the urgent-curiosity bundle was asserted, not measured, and its test payload was small.
  - Fix: measured live (above), and a live-sized test bundle must keep every section.
  - Evidence: `test_a_live_sized_bundle_keeps_every_section` (19,680 bytes).

## Restart required

```bash
# after merge, from the primary main checkout, with Juniper's yes (rebuilds orion-hub; Hub is down for the rebuild, about a minute)
ORION_DEPLOY_ASK="rebuild orion-hub for the GPU tab" scripts/rebuild_services_from_git_diff.sh
```

## Risks / concerns

- Severity: low
- Concern: the 7-day read walks about 20,000 summary rows per node (about 1.7 s on circe) and repeats once a minute while that view is open.
- Mitigation: one read per node and window per minute in each open page (client cache), a Postgres pool of 4 that only this module's three history routes use, bucketing off the event loop. Bucketing in SQL was measured and does not help on circe: 2.2 to 2.3 s, against 1.6 to 1.8 s plus 0.7 to 0.8 s of Python now.

- Severity: low
- Concern: busy % per card is not stored, so it stays live-only. No change is planned here; storing `gpu{index}_util` would be a separate change to `orion/telemetry/biometrics_pipeline.py`.
- Mitigation: the chart says so in words.

- Severity: low
- Concern: not seen in Safari itself, on a real phone, or inside the running Hub.
- Mitigation: the charts work in Playwright's Firefox and WebKit; check both devices after deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5889

🤖 Generated with [Claude Code](https://claude.com/claude-code)
