## Summary

- Builds the #4028 spec: click anything on the Inner Sky, see what it is, keep it in a pocket, and put it into the chat box to ask Orion.
- New shared resolver `orion/sky_trail/`: a sky ref (one id string) in, a plain-words dossier (`SkyDossierV1`) out. No model writes it.
- Hub: `GET /api/inner-sky/explain?ref=...`, plus `ref`/`corr` on `/api/inner-sky/events` rows. Side card, pocket tray above the composer, and an Ask Orion button that inserts a `> sky:` block and never sends.
- Orion: `python -P -m orion.dig sky <ref>` runs the same resolver as `orion_readonly`. The chat turn's note says `> sky:` lines can be opened with it.
- Both callers read the same relations (`orion_scope.<table>` when that view exists). A blind filter keeps experiment arms out of every dossier.

## Outcome moved

Before: the sky showed that things happened, but nothing said what one light was. The trail stopped at a hover label.

After: one click gives the real story. Worked live example, `experience:gpu_wait:006ff733dece4f9186431049a51e0b80`: "A background reading run waited 11 min 10 s for the agent GPU (gpu1), then got it. Granted means it worked; nothing failed." The trail names the paper (arxiv.org/pdf/2611.12197), who asked (world_pulse), and who held the card (`http:anthropic`, system, 9 min 9 s of the wait).

## Current architecture

- `scripts/inner_sky_routes.py` served `/events` and `/state`. Page rows dropped source_table, source_ref and correlation_id.
- The page had hover only, with no click handler. The chat composer took text and images.
- `dig` could open `arc|act <id>`, but nothing opened one experience or one correlation id.
- The verdict severity table lived in `services/orion-hub/scripts/inner_sky_verdicts.py`, which `dig` cannot import.

## Architecture touched

- New package `orion/sky_trail/` (refs, db port, relations, blind, retention, hops, resolve, verdicts).
- New schema `orion/schemas/sky_dossier.py`, registered in `orion/schemas/registry.py` (`_REGISTRY`; HTTP/CLI payload, no bus kind).
- orion-hub route, page JS, Hub template, CSS.
- `orion/dig`: new `sky` command. `orion/harness/working_notes.py`: one prompt line.
- CI: `dig-kit-tests.yml` runs `orion/sky_trail/tests`.

## Files changed

- `orion/sky_trail/refs.py`: ref grammar. Splits on the first colon only. 400 for a non-ref, 404 for an unknown id shape. Refuses backslashes.
- `orion/sky_trail/db.py`: one port, `query(sql, params)`. Rows come back as one JSON array, so Hub (SQLAlchemy) and dig (ReadOnlyPsql) get the same types. Permission denied becomes `NoGrant`.
- `orion/sky_trail/relations.py`: `rel(table)` gives `orion_scope.<t>` when the view exists, else `public.<t>`.
- `orion/sky_trail/blind.py`: `BLIND_COLUMNS`. Hides arm and frame_dispatch_count (action outcomes), the dream experiment's own forbidden columns (arm, ref_a, ref_b, cycle_json), and payload_json.arm, except on self-inquiry curiosity runs. A dream hypothesis not yet offered is hidden whole.
- `orion/sky_trail/retention.py`: a pruned ref's gap reads the oldest kept date from the data, never a day count.
- `orion/sky_trail/hops.py`: generic hop (source row by primary key, same-correlation, arc) and the `gpu_pool_events` hop. Also `GENERIC_OK` and the coverage check over `ADAPTERS` and `HISTORY_ADAPTERS`.
- `orion/sky_trail/resolve.py`: resolvers for experience, cite, corr, organ, service, link and arc, plus `dossier_lines`.
- `orion/sky_trail/verdicts.py`: moved from `services/orion-hub/scripts/inner_sky_verdicts.py`, adds `rule_of`.
- `orion/schemas/sky_dossier.py`, `orion/schemas/registry.py`: `SkyDossierV1` and its parts. The validator enforces "no hop means gaps says why".
- `services/orion-hub/scripts/inner_sky_routes.py`: `/explain`, plus `ref`/`corr` on rows.
- `services/orion-hub/static/js/inner-sky.js`, `static/inner-sky.html`, `static/js/inner-sky-core.js`: click, side card, pocket store, `> sky:` formatter, hit tests.
- `services/orion-hub/static/js/sky-pocket.js`, `templates/index.html`, `static/css/style.css`: the tray and Ask Orion insert.
- `orion/dig/sky.py`, `orion/dig/__main__.py`: `dig sky`. The help text is still under its 4800-character cap.
- `orion/harness/working_notes.py`: the `> sky:` line in the chat prompt.
- Tests: `orion/sky_trail/tests/*` (live-exported event_id fixture), `orion/dig/tests/test_sky_cmd.py`, Hub route and page tests, `inner-sky-core.test.js`.
- Evals: `services/orion-hub/evals/run_sky_dossier_eval.py` (live), `evals/inner_sky_pocket_browser.cjs` + `inner_sky_pocket_server.py` (browser smoke).
- `services/orion-hub/static/catalog/orion-abilities.json`: a `dig-sky` entry (the catalog test requires one per dig command; CI caught it).
- Docs: Hub README, dig README, the spec (copied from #4028).

## Schema / bus / API changes

- Added: `SkyDossierV1`, `SkyStatusV1`, `SkyFactV1`, `SkyHopV1`, `SkyRowV1`; `GET /api/inner-sky/explain`; `ref`/`corr` on `/events` rows, `ref` on cite rows; `dig sky`.
- Removed: `services/orion-hub/scripts/inner_sky_verdicts.py` (moved, not changed).
- Renamed: none.
- Behavior changed: none for existing routes beyond the added fields.
- Compatibility notes: the added row fields are read only by this page. No bus channel, no migration.

## Env/config changes

- Added keys: none. Removed: none. Renamed: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
PYTHONPATH=. pytest -q orion/sky_trail/tests orion/dig/tests/test_sky_cmd.py   -> 45 passed (after Orion round 1)
PYTHONPATH=. pytest -q orion/dig/tests                                         -> 406 passed
PYTHONPATH=. pytest -q orion/harness/tests/test_working_notes.py               -> passed (in a 507-test run)
cd services/orion-hub && pytest -q tests/test_inner_sky_routes.py tests/test_inner_sky_page.py -> 46 passed
node --test services/orion-hub/static/js/inner-sky-core.test.js                 -> 16 passed
pytest -q tests/test_agent_contract_docs.py tests/test_blind_experiment_arms_sql.py -> 8 passed
check_integration_seam --require-base, check_async_routes_not_blocking, check_scripts_dir_no_stdlib_shadow,
check_definition_drift --gate, check_metric_lineage --gate, check_settings_defaults orion-hub --example-drift,
check_env_key_single_source -> all OK
```

## Evals run

```text
PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py --recent 120 --old 40
  160 live experiences (31 kinds; 40 aged 25-30 days), each resolved as postgres (Hub) and as orion_readonly (dig).
  0 FAIL: every dossier built (gaps invariant held), red/amber all had a detail or a gap, no blind key or arm value,
  and both roles agreed on severity everywhere.
  hopped/sampled is lowest for action_outcome 0/7, attention_loop_verdict 0/7, metacog_observation 0/6, vision_percept 0/7
  (generic hop only: they say why in gaps). orion_readonly cannot read orion_metacog (a gap for dig sky).
Re-run after the review fixes (--recent 60 --old 20): 0 FAIL.
After Orion round 1 (--recent 80 --old 30, 110 sampled): 0 FAIL. No live source_kind outside TemporalSourceKind.
  Hub-only rows or reasons (Orion's role cannot read the source table) on 13 kinds, e.g. metacog_observation 6/6,
  prediction_surprise 3/3, field_dominance_run 5/5. Filed #4123.
Feed eval (run_inner_sky_feed_eval.py, not in CI, loads verdicts.py by path): PASS.
Browser smoke (puppeteer, real Hub template, mocked /api): 12 checks passed, writes 0:
  feed line opens the card, trail hop opens the next dossier, Pocket puts a chip above the composer,
  Ask Orion inserts the "> sky:" block after typed text, nothing sent, a message from another frame is ignored.
Live dig sky: gpu_wait (worked example), pruned ref (exit 0, "oldest experience still kept is from 2026-11-01"),
  bogus prefix (exit 1), closed arc, amber metacog, organ, corr, action_outcome (frame_dispatch_count hidden),
  dream_hypothesis (arm, ref_a, ref_b hidden).
```

## Docker/build/smoke checks

```text
No Docker build run. The Hub change is Python + static files inside the existing image (no new dependency).
UNVERIFIED: the /explain route and the UI against the live Hub container. They are proven by unit tests, the live
resolver run through the same code, and the mocked browser smoke.
```

## Review findings fixed

- Finding: the blind filter missed the dream experiment's other columns. `dream_hypothesis` dossiers printed ref_a and ref_b, and `dream_cycle` printed cycle_json, which holds the arm of every replay pair.
  - Fix: `BLIND_COLUMNS` uses `orion.dream.introspect_sql.BLIND_FORBIDDEN_COLUMNS` for both tables. A hypothesis not yet offered is hidden whole.
  - Evidence: three new tests, the live `dig sky experience:dream_hypothesis:dh-2422a3ad14b0` shows "hidden: experiment blind (arm, ref_a, ref_b on dream_hypothesis)", and the eval now fails on any of these keys.
- Finding: a backslash in a ref failed the whole `dig sky` (ReadOnlyPsql refuses backslashes).
  - Fix: `parse_sky_ref` refuses backslashes (400).
  - Evidence: `test_a_backslash_ref_is_refused_before_it_reaches_psql`.
- Finding: a missing hop table returned 503 instead of a gap.
  - Fix: every secondary hop read turns any database error into a gap (`soft_query`, `gap_of`).
  - Evidence: `test_a_missing_hop_table_is_a_gap_not_a_failed_dossier`.
- Finding: a row filtered by an `orion_scope` view would read as "deleted".
  - Fix: the gap says "gone, or the orion_scope view does not show it" for view-backed tables.
  - Evidence: code path in `hops.source_row`; not reachable today (the views drop columns, not rows).
- Self-found while building: `status.detail` showed the GPU grant blob, and the JSON wrapper's alias `t` clashed with a column named `t`. Both fixed.

## Orion round 1 (thread 19492939c1a3)

- Finding: the Hub reads as postgres and shows rows and reasons that `dig sky` (orion_readonly) cannot open; the eval only compared severity.
  - Fix: the Hub dossier adds a `hub-only:` gap for each such row, and the `> sky:` block always carries it. The eval now reports Hub-only counts per kind.
  - Evidence: `test_hub_read_of_a_table_orion_cannot_read_says_hub_only`, a JS test, the eval's `[hub-only]` section. Grants are Juniper's call: #4123.
- Finding: a failed correlation count read as "on no other experience".
  - Fix: a failed read leaves only its gap; nothing claims zero.
  - Evidence: `test_row_values_with_a_quote_and_a_backslash_cost_one_hop_not_the_dossier` (runs through the real `psql_meta_refusal`).
- Finding: "held it 9 min 9 s of the wait" hid that it was 7 separate leases, and dropped holders past the top 3.
  - Fix: the line says "over 7 leases"; a fact counts the other holders.
  - Evidence: `test_gpu_holder_line_counts_its_leases`, live dig sky output.
- Finding: a new source_kind not in TemporalSourceKind would open a 404 card.
  - Fix: the eval fails on any live source_kind outside TemporalSourceKind.
- Added a walled-ref test: empty trail, no grant, gaps say why.

## Restart required

```bash
# after merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

`dig sky` needs no restart: the harness governor runs `python -P -m orion.dig` from the repo checkout. UNVERIFIED until a chat turn runs it.

## Risks / concerns

- Severity: medium. Concern: Orion's read-only role can read `dream_hypothesis` and `dream_cycle` directly. That undoes the 2026-11-18 blind REVOKE, so the dream experiment is not blind at the table level. Mitigation: dossiers hide those columns. Fixing the grant is a production change. Filed #4085 (needs-juniper).
- Severity: low. Concern: the cooling holdback is still nominally blind. `frame_dispatch_count` is hidden in dossiers but readable through the view. Mitigation: waits on #4039 (already open).
- Severity: low. Concern: comets, organs, services and links are clicked by screen position in WebGL, and the browser smoke clicks only feed lines and trail hops. Mitigation: the hit-test math is unit-tested. UNVERIFIED by a real click.
- Severity: low. Concern: hand-written hops exist only for `gpu_pool_events`. Other kinds use the generic hop, and the eval shows 4 kinds with no hop beyond the row (they say why). Mitigation: the coverage test makes each kind name a reason. More hops are the spec's next step, in volume order.
- Issues opened: #4085, #4123. Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4087

🤖 Generated with [Claude Code](https://claude.com/claude-code)
