# PR report: Hub memory pages view + reviewed marker (#3588, part a)

## Summary

- A new Hub card, "Orion's memory pages", shows every version of page:juniper, page:origin, page:lately and page:anchor.
- Opening a version shows its sentences with their cites, and a sentence diff. A toggle switches between "since the previous version" and "since the anchor".
- The diff matches sentences on their words, not their cites. A sentence that kept its words but changed its cite shows as "re-cited", with the old cites beside it.
- The flattening guard's flags (#3553, PR #4105) show beside the diff.
- "I read this version: mark it reviewed" writes `memory_page_review`. The newest review becomes the guard's fixed anchor from the next fold on.
- Stacked on PR #4105. The per-sentence veto is the next stacked PR (part b).

## Outcome moved

Before: nobody could see a page's versions or diffs without psql, and the guard's fixed anchor could only ever be v1. After: Juniper reads each version and its diff in the Hub, and her review moves the anchor.

Live check, read-only. The real `get_page` route ran against the live database through an asyncpg pool set to read-only transactions:

| page | versions | newest vs previous | newest vs anchor (v1) |
|---|---|---|---|
| page:juniper | 14 | 14 same, 4 re-cited, 1 added, 1 removed | 9 same, 6 re-cited, 4 added, 6 removed |
| page:origin | 14 | 1 same, 13 re-cited | 6 same, 7 re-cited, 1 added, 1 removed |
| page:lately | 10 | 4 same, 2 re-cited, 6 added, 8 removed | 1 same, 11 added, 11 removed |
| page:anchor | 1 | (first version) | (is the anchor) |

The guard and review tables are not migrated yet. The view still shows every version and reports `memory_page_fold_guard_unavailable` and `memory_page_review_unavailable`.

## Current architecture

No Hub surface read core pages. The only HTTP surface was orion-durable-runs' manual fold trigger.

## Architecture touched

- orion-hub: new routes, a new card in `templates/index.html`, a new static script.
- `orion/memory/pages/page_view.py`: pure diff and payload, shared with the guard's rules.
- Migration header: `memory_page_guard_v1` is now REQUIRED-BY orion-durable-runs and orion-hub.

## Files changed

- `orion/memory/pages/page_view.py`: sentence diff, fixed-anchor rule (the guard's: newest review only, else the first fold version), per-version payload.
- `services/orion-hub/scripts/memory_page_routes.py`: `GET /api/memory-pages`, `GET /api/memory-pages/{slug}`, `POST /api/memory-pages/{slug}/versions/{version}/review`.
- `services/orion-hub/scripts/main.py`: mounts the router.
- `services/orion-hub/templates/index.html`: the card (after "People Orion knows"), script tag with `HUB_UI_ASSET_VERSION`.
- `services/orion-hub/static/js/memory-pages.js`: tabs, version list, diff toggle, guard flags, review button. textContent only.
- `services/orion-sql-db/manual_migration_memory_page_guard_v1.sql`: REQUIRED-BY header.
- Tests: `orion/memory/pages/tests/test_core_page_view.py`, `services/orion-hub/tests/test_memory_page_routes.py`, `services/orion-hub/tests/test_memory_pages_ui.py`.

## Schema / bus / API changes

- Added: the three HTTP routes above. Writes `memory_page_review` (table created by PR #4105's migration).
- Removed / Renamed: none.
- Behavior changed: none for Orion. A review only moves the guard's anchor; it never gates a fold.
- Compatibility notes: before the migration, the GETs work without flags and the review POST answers 503 `review_not_saved`.

## Env/config changes

- None.

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider orion/memory/pages/tests                                  -> 150 passed
(services/orion-hub) .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_memory_page_routes.py tests/test_memory_pages_ui.py -> 9 passed
tests/test_memory_pages_ui.py runs memory-pages.js in node with a fake DOM and a payload from the real page_view():
  clicks a page tab, checks the version list (newest first), the previous-version diff ops, the flag row,
  clicks the "anchor" diff toggle and checks the anchor diff ops and the removed sentence's cite, toggles back,
  opens v2, clicks review, checks the POST URL, the re-render and the anchor status line.
```

## Evals run

```text
No new eval: this is a read-only view. The drift eval for the flags it shows is in PR #4105.
Live read-only render of all four pages: table above.
```

## Docker/build/smoke checks

```text
Not run. No dependency or Dockerfile change (the Hub image already copies orion/). Live Hub render is UNVERIFIED until deploy.
```

## Orion's review, round 1 (thread 033af8fcc589)

1. First guard row: the #4105 migration auto-applies on the post-pull step (dry run: "would apply"); the first row lands at the first nightly fold after deploy. Until then each version says "No guard reading".
2. All-clear vs no reading: the list API now returns `latest_guarded` and the newest fold attempt (`memory_page_fold_attempt`, from #4105). A tab with no guard reading shows "?" and says why; it never reads as an all-clear.
3. Ref labels: origin's refs are `self_concept_history:self-definition:<id>` (no `definition` kind); `shortRef` now shows the last id part ("self-definition 5e00ee", was "self-d"). Re-cites onto Orion's own records: a support check is ticket #4143.
4. One anchor rule: `guard.anchor_version` is now the only implementation; the view calls it. A test pins the view and the guard to the same answer.
5. Review before veto: deliberate. A review moves the baseline only when Juniper clicks; a later shrink still raises flags (never blocks). The veto is #4112 (stacked on this PR).
6. Which version is in Orion's context: nothing records it per turn today. Ticket #4144.
7. Render: every live version of all three pages drawn through the card's JS in node, read-only, nothing stored: 14 + 14 + 10 versions, 1350 diff rows, no error. Payload today: 218 KB (page:juniper); about 0.93 MB at the 60-version cap, so the cap bounds it. Browser render still UNVERIFIED until deploy.

## Orion's review, round 2 (thread 033af8fcc589)

1. Deploy sequence: written out under "Restart required". One pull rebuilds both orion-durable-runs and orion-hub after the migrations apply; the grant is by hand after.
2. Anchor moving back: the resurfacing is deliberate (the anchor is the baseline she chose, so changes since it count). The guard row now says so: `anchor_moved` is true when the newest review was written after the previous fold. It is true only when that review names a different anchor than the previous fold used (`REVIEWED_BEFORE_SQL`), so re-reviewing the current anchor is not a move. The card shows "You moved the anchor to vN after the previous fold..." above the anchor line. Flags still fire; none are suppressed.
3. Non-fold versions: `POST .../review` now answers 400 `not_an_anchor_candidate`, and each version carries `anchor_candidate`. The button is disabled with the label "Not written by the nightly fold: it cannot be the anchor".

Also from #4105 round 2: the card names the new flag `quote_not_hers`, and `pinned_quote_released` text covers the over-cap case.

## Review findings fixed

- Finding (round-2 code review): re-reviewing the version that already was the anchor read as "anchor moved".
  - Fix: `anchor_moved` also needs the previous fold's anchor (the review in effect then) to differ.
  - Evidence: `test_a_review_after_the_previous_fold_marks_the_anchor_as_moved` (re-review case).
- Finding (round-2 code review): a reviewable page with no fold versions offered review buttons that the POST refuses.
  - Fix: reviewable pages anchor only on fold versions, even an empty list.
  - Evidence: `test_a_reviewable_page_with_no_fold_versions_offers_no_anchor`.
- Finding (round-2 code review): on a night the read of her words failed, `quote_not_hers` silently could not fire.
  - Fix: the card says "whose words the quotes are could not be checked" from the guard row's `pins.fallback`.

- Finding: the view's anchor rule walked older reviews; the guard uses only the newest one.
  - Fix: `fixed_anchor_version` uses the newest review only, else the first fold version.
  - Evidence: `test_fixed_anchor_matches_the_guard_newest_review_only_else_first`.
- Finding: the view counted versions the fold did not write; the guard does not.
  - Fix: the anchor comes only from `produced_by='core_page_fold'` versions (all versions for page:anchor).
  - Evidence: `test_only_fold_versions_can_be_the_anchor_and_older_versions_get_no_anchor_diff`.
- Finding: past 60 versions, the oldest listed version was diffed against v1 as its "previous".
  - Fix: anchor text is fetched apart from the list; the window's first row gets no previous diff; truncation uses a 61st row.
  - Evidence: `test_a_window_edge_has_no_previous_diff_and_the_anchor_comes_from_outside_it`.
- Finding: the missing-table catch swallowed every error.
  - Fix: only asyncpg UndefinedTable/UndefinedColumn; other errors answer 503.
  - Evidence: `test_a_dropped_connection_is_a_503_not_a_quiet_missing_table`.
- Finding: anchor diff read backwards for versions older than the anchor. Fix: none shown, with a line saying why.
- Finding: an older reviewed version could not be made the anchor again. Fix: the button is disabled only on the current reviewed anchor.
- Finding: the guard line and the toggle could name different anchors. Fix: the guard line says "at fold time".
- Not changed: payload size (each version carries its text up to 3 times; about 200 KB today, about 1 MB at 60 versions). Acceptable on the local Hub; revisit with on-demand loading if it grows.

## Restart required

Both services must move in the same deploy. The guard rows and fold attempts are written by orion-durable-runs (the fold imports `guard.py`); the Hub only reads them and writes reviews. A Hub-only deploy leaves every tab at "?" forever.

Exact sequence, after Juniper merges #4105, #4108 and #4112 (in that order, same day):

1. On the clean primary `main` checkout: `git pull --ff-only`. The post-pull rebuild applies `manual_migration_memory_page_guard_v1.sql` (and #4112's `manual_migration_memory_page_veto_v1.sql`) first, then rebuilds orion-durable-runs and orion-hub, because both have changed files. The Hub restart waits for any chat turn to finish.
2. Only if that run skipped one of them: `scripts/safe_docker_build.sh orion-durable-runs up -d`, then `scripts/safe_docker_build.sh orion-hub up -d`. Each refuses while a migration it needs is unapplied.
3. Apply the grant by hand: `docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-01_grant_orion_readonly_memory_page_guard.sql`.
4. Check: the grant file's `has_table_privilege` query returns true for every table it names; within 10 minutes each page has a `memory_page_fold_tick` row for today; after the next 01:00-03:00 Denver window each folded page has a `memory_page_fold_guard` row.

## Risks / concerns

- Issues opened in Orion's round: #4143 (re-cite support), #4144 (which page version a turn carried).

- Severity: low. Concern: "reviewed" is an explicit button, not an automatic "opened and closed without veto". Reason: an automatic mark on open would move the anchor on a glance. Open question for Juniper.
- Severity: low. Concern: payload size, above.
- Live Hub render: UNVERIFIED until deploy.
- Issues: works toward #3588 (veto is part b). No issues opened or closed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4108 (stacked on #4105)
