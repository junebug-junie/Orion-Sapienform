# PR report: core-page flattening guard (#3553)

## Summary

- The nightly core-page fold now checks each new page against three earlier versions: the previous one, a fixed anchor (the last version Juniper reviewed, else v1), and the oldest version in the last 7 days.
- One gate: a fold that drops a pinned quote of Juniper's words is rejected and retried. A quote stays pinned while a record in tonight's sources still holds it, no quote veto names it, and the pinned quotes together stay under 70 words.
- Everything else is a flag, never a block: `steady_shrink`, `uncorrected_cite_loss`, `anchor_claims_missing`, `large_rewrite`, `pinned_quote_released`, `quote_not_hers`. Flags are stored per version in a new table, `memory_page_fold_guard`.
- A re-cite (the same sentence, word for word, now resting on another record) is counted, not flagged.
- A read-only replay script runs the guard over every live version.
- Orion's review (10 questions) tightened it: a pin is only Juniper's own words (by where the record came from, and for a memory its verified chat_prompt evidence quote), it counts as kept only quoted and cited, every real attempt is stored (`memory_page_fold_attempt`) so a pin-rejected night is visible and a restart keeps the budget, and Orion can read the three tables (hand-applied grant).

## Outcome moved

Before: slow drift across nightly folds was invisible, and nothing kept Juniper's quoted words on a page. After: each version carries its drift flags, and a quote of hers can leave a page only when its record leaves, a pin budget is hit, or she vetoes it.

What the replay says about the live pages (`scripts/core_page_guard_replay.py --live-sources`, re-run 2026-12-02 at this branch's head, after the sentence-splitter fix; newest version with the real sources):

| page | versions | newest | flags on newest |
|---|---|---|---|
| page:juniper | 14 | v14 | uncorrected_cite_loss (1 cite lost since v1), quote_not_hers (1 quoted span of Orion's wording, on every version) |
| page:origin | 14 | v14 | none |
| page:lately | 10 | v10 | uncorrected_cite_loss (2). Its one quote's record left the 7-day window: released, counted, not flagged (rolling-window page) |

Flags across all stored versions (v2 onward): page:juniper uncorrected_cite_loss on 8 of 13, quote_not_hers on 13 of 13; page:origin uncorrected_cite_loss on 11 of 13, none on 2; page:lately uncorrected_cite_loss on 6 of 9 and anchor_claims_missing on 5 of 9 (from the v5 rewrite), large_rewrite on 1.

- No page shows `steady_shrink`. page:juniper's 3670 -> 3517 char drop (v1 -> v3, issue comment) was cites, not words: the text without cites held at 1734 chars, and is 1767 at v14.
- Dropped cites are mostly re-cites: 23 of 26 on page:juniper and 32 of 37 on page:origin across all versions (the earlier 33 of 38 on page:origin was before the splitter fix).
- 0 unexplained missing claims against v1 on page:juniper and page:origin. page:lately's 11 v1 sentences that left are all explained by their records leaving its window.
- No fold so far would have been rejected by the pin.

## Current architecture

`services/orion-durable-runs/app/core_page_fold.py` folds `page:juniper`, `page:origin` and `page:lately` once a night, one LLM call each, through the cite check in `orion/memory/pages/fold.py`. A passing page is published to orion-sql-writer as the next `self_concept_history` version. Nothing compared versions.

## Architecture touched

- orion-durable-runs fold tick: pin gate before publish; guard read before publish; guard row written after publish.
- New pure module `orion/memory/pages/guard.py` and its SQL in `guard_sql.py`.
- New Postgres tables `memory_page_fold_guard` (writer: orion-durable-runs) and `memory_page_review` (reader: the guard; writer: the Hub page view, #3588).

## Files changed

- `orion/memory/pages/guard.py`: comparisons, flags, pin gate (pure).
- `orion/memory/pages/guard_sql.py`: history, record-state, review and upsert SQL; row mapping.
- `orion/memory/pages/fold.py`: unchanged behavior (a retry-note change was added and then reverted in the review round).
- `services/orion-durable-runs/app/core_page_fold.py`: pin note in the prompt, pin gate, guard read and write, `guard`/`guard_error`/`pinned_quotes` on the result.
- `services/orion-durable-runs/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: `CORE_PAGE_PIN_QUOTES`.
- `services/orion-sql-db/manual_migration_memory_page_guard_v1.sql`: the three tables (`memory_page_fold_attempt` added in Orion's review round).
- `scripts/sql/2026-12-01_grant_orion_readonly_memory_page_guard.sql`: `orion_readonly` SELECT on the three tables. Applied by hand after the migration (GRANT is not on the auto-apply allowlist).
- `orion/memory/pages/fold.py`: `PageSource.juniper_words`, `juniper_words()`, `FoldSpec.rolling_window`. `juniper.py`, `origin.py`, `lately.py`: set her words on person facts, stances, chat prompts; page:lately is a rolling window.
- `scripts/core_page_guard_replay.py`: read-only replay over live versions (counts only).
- `orion/memory/pages/evals/guard_drift.py`: drift eval on made-up pages.
- Tests: `orion/memory/pages/tests/test_core_page_guard.py`, `test_core_page_guard_replay.py`, `test_guard_drift_eval.py`, `services/orion-durable-runs/tests/test_core_page_fold.py`.
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: "Built" note under Flattening guard.
- `.github/workflows/core-memory-pages-tests.yml`: replay script path.

## Schema / bus / API changes

- Added: tables `memory_page_fold_guard`, `memory_page_review`, `memory_page_fold_attempt`.
- Removed: none.
- Renamed: none.
- Behavior changed: a fold that drops a pinned quote is rejected (`dropped_pinned_quote: N of M`, counts only).
- Compatibility notes: no bus schema change. The guard read and write never stop a fold: before the migration the guard row write fails and is logged as `guard_error`; the review read falls back to v1 on a missing table only.

## Env/config changes

- Added keys: `CORE_PAGE_PIN_QUOTES=true` (orion-durable-runs).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`: yes (+CORE_PAGE_PIN_QUOTES). Diverged list was two existing keys, unchanged.
- skipped keys requiring operator action: none.

## Metric gate (flags are telemetry on the page, not inputs to cognition)

1. Provenance: every flag is computed in `guard.py` from stored `self_concept_history` versions and the cited records' status columns (`person_fact.removed_at`, `episode_memory.status/confirmation_state/invalid_at`, `memory_crystallizations.status`).
2. Independence: shrink is length; cite loss is refs; missing claims is sentences; large rewrite is text similarity. Shrink and large rewrite can co-fire on a big cut; they are shown side by side, not summed.
3. Theory anchor: the spec's flattening guard and Juniper's #3553 comments (fixed anchor, cumulative drift).
4. Live data: replay above (re-run at head). Honest reading: `uncorrected_cite_loss` is on for most versions of page:juniper and page:origin because it is measured against v1 and one cite each never came back; it clears when Juniper reviews a version (#4108). It is not stuck: it is off on v12-v13 of page:juniper and on v14 of page:origin. `quote_not_hers` is on every page:juniper version because one quoted span of Orion's wording has sat there since v1; it clears when that quote leaves its marks or is vetoed (#4112). `steady_shrink` never fired; `large_rewrite` fired once, on the real page:lately rewrite. `pinned_quote_released` now fires only on the fold a quote leaves, so it cannot stay on.
5. Existing mechanism: none compared page versions (#3553, #3588).
6. Reversibility: drop the table, set `CORE_PAGE_PIN_QUOTES=false`. No consumer in cognition.

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider orion/memory/pages/tests            -> 154 passed
(services/orion-durable-runs, PYTHONPATH=<wt>:<wt>/services/orion-durable-runs)
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_core_page_fold.py      -> 38 passed
.venv/bin/python -m pytest -q -p no:cacheprovider tests                              -> 1124 passed, 158 skipped (before the review round)
scripts/apply_post_pull_migrations.py --dry-run <migration>                           -> would apply (single transaction)
scripts/check_migration_required_by.py                                                -> OK
check_env_template_parity / check_env_key_single_source / check_metric_lineage --gate /
check_definition_drift --gate / check_integration_seam / check_async_routes_not_blocking -> PASS
```

## Evals run

```text
.venv/bin/python -m orion.memory.pages.evals.guard_drift
  guard: 4 of 4 drift scenarios caught, 0 of 4 false flags
  previous-version-only check: 1 of 4 caught, 1 of 4 false flags (it flags honest corrections)
Dry-run folds, live sources, worktree code, nothing published (2026-12-01):
  page:origin would_write (1 pinned, 0 dropped, no flags); page:lately would_write (no pins, no flags);
  page:juniper 1 would_write (1 pinned, 0 dropped; flags uncorrected_cite_loss, anchor_claims_missing)
  and 3 refused by the existing number check before the pin ran. 0 pin rejections.
POSTGRES_URI=... scripts/core_page_guard_replay.py --live-sources   -> table above (read-only)
```

## Docker/build/smoke checks

```text
Not run. No image dependency changed. The live fold path is UNVERIFIED until the first fold after deploy.
```

## Orion's review, round 1 (thread 828cdcfa5daf)

1. Orion reads the tables: grant file added (hand-applied after the migration).
2. A pin-rejected night is now stored: `memory_page_fold_attempt` (decision, error kinds, pin counts). Restart reads today's count back.
3. A pin is kept only inside quotation marks under a cite that holds it as her words. New eval scenario: her quote as plain prose is caught.
4. Speaker check: her words come from person facts, stances, chat prompts, and a memory's verified `chat_prompt` evidence quotes. Live: page:juniper had 2 quotes; 1 is hers (pinned), 1 is Orion's wording (not pinned).
5. Pin ships ON. A correction releases a pin by superseding its record; the quote veto is #4112 (stacked).
6. Anchor stays v1 until Juniper reviews (Hub view, #4108). No timer: a machine-moved anchor would let drift become the baseline.
7. Re-cite support is not checked. Word overlap cannot judge it (old and new records both hold a median 9% of the sentence's words). Ticket #4143.
8. No contradiction: a looked-up ref with no row is gone since EPOCH; only kinds with no lookup have no entry. Test added.
9. "correctly" never matched (word boundaries). The guard now uses a narrower rule: a supersede link, or "corrected"/"correction" with its ending.
10. Six dry-run folds on live data, nothing published: 0 pin rejections. page:lately's aged-out quote no longer flags.

Found while answering: the guard's sentence splitter gave a cite written after the period (`... ". [ref] Next`) to the next sentence. On page:origin v7, v8, v12, v13 that made her quote read as wrongly cited. Fixed; replay now shows 0 of 37 stored changes would be refused.

## Orion's review, round 2 (thread 828cdcfa5daf)

1. The fallback is stored: an attempt whose read of her verified words failed carries the error kind `her_words_unreadable`, and the guard row's pin detail has `fallback: true`. The prompt no longer says "Juniper's own words" on such a night; it says the quotes are pinned and their speaker could not be checked.
2. New flag `quote_not_hers`: a quote the speaker check says is not hers, still shown in quotation marks on the new page. Flag only, no rewrite. It clears when the quote leaves its marks or a quote veto names it (#4112).
3. Heartbeat: every loop tick, attempt or not, upserts `memory_page_fold_tick` (page, Denver day, decision, first and last time, count). Added to the migration and the grant.
4. No veto valve in this PR alone. #4105 should not run live long without #4112: merge and deploy the stack together. Until then the only valve is `CORE_PAGE_PIN_QUOTES=false` (whole pin off).
5. Not reproduced live. Durable-runs logs since its 2026-11-30 start show page:juniper folded first try on 2026-12-01 (v14), no rejections. The dry-run refusals were model output (a number no cited record holds), not a fixed bad record. `error_kinds` reads `unbacked_number` for that refusal and `dropped_pinned_quote` for a pin refusal (test).
6. Replay re-run at head; table above republished. Only page:origin's re-cite count moved (33 of 38 -> 32 of 37).
7. `pinned_quote_released` now fires only on the fold where a released or over-cap quote actually left the page. Review choosing which quotes stay pinned: #4153.

## Orion's review, round 3 (thread 828cdcfa5daf)

1. The pin running with no veto valve is now visible. Each real tick, with the pin on, checks `to_regclass('public.memory_page_veto')`. While it is NULL, every attempt row carries the error kind `pinned_without_veto_valve` and the tick row's `notes` say so. It stops once #4112's migration creates the table. A failed check notes nothing (unknown is not "missing"). Test: `test_a_pin_with_no_veto_table_is_stamped_on_attempt_and_tick_rows_until_the_table_exists`.
2. Folders that never start (no bus) now write one `not_started` tick row per page per Denver day, with the reason in `notes` (`run_not_started_forever`, retried hourly until the day's rows land). If the database is unreachable too, nothing can be written; only the log line `core_page_fold_not_started` remains. Test: `test_not_started_writes_one_row_per_page_per_denver_day_with_the_reason`.

## Review findings fixed

- Finding (round-2 code review): a tick that raised before counting an attempt left no heartbeat row.
  - Fix: it writes a tick with decision `error`.
  - Evidence: `test_a_tick_that_raises_before_an_attempt_still_leaves_a_heartbeat`; also tests that a dry run writes no tick and that the upsert's conflict target equals the table's primary key.

- Finding: pinned quotes could pile up past the 350-word cap and block every fold.
  - Fix: `PIN_MAX_WORDS = 70`; quotes past it are released and flagged.
  - Evidence: `test_pins_past_the_word_budget_are_released_not_kept_forever`.
- Finding: a sentence reworded into generic prose under the same cite counted as kept.
  - Fix: a shared cite also needs 30% of the sentence's content words.
  - Evidence: `test_a_full_reword_under_the_same_cite_is_a_missing_claim`; eval 2/3 -> 3/3 caught; replay unchanged (0 missing claims on juniper/origin).
- Finding: the "flags never block" test raised no flag.
  - Fix: the test now folds over a rewritten v1 and asserts `steady_shrink` and `large_rewrite` with decision `folded`.
  - Evidence: `test_flags_never_block_and_a_guard_failure_never_blocks`.
- Finding: dropped quote text reached `/health` through `errors`.
  - Fix: errors hold counts only; the retry note names the count; the quotes are only in the prompt.
  - Evidence: test asserts the quote is not in `health()`.
- Finding: the review-table fallback caught every error.
  - Fix: catches `psycopg.errors.UndefinedTable` only.
- Finding: the pin instruction was repeated on retry.
  - Fix: the retry note no longer lists quotes.
- Finding: `memory_id::text = ANY(...)` could not use the primary key.
  - Fix: `memory_id = ANY(%(ids)s::uuid[])`; non-uuid ids are skipped before the query.
- Not changed: "cite-loss flag can't clear on its own until a review exists." Juniper's #3553 comment asks for cumulative flags against the fixed anchor; the Hub review (#3588, stacked PR) resets it. With live sources it fires on page:juniper only (1 cite).

## Restart required

After merge, from the clean primary main checkout (the post-pull step applies the migration first):

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d
```

Deploy together with #4108 (Hub) and #4112 (veto): the full sequence is in #4108's report. Then apply the grant by hand (`scripts/sql/2026-12-01_grant_orion_readonly_memory_page_guard.sql`, now four tables including `memory_page_fold_tick`).

## Risks / concerns

- Severity: low. Concern: if the evidence read fails, the pin falls back to the stricter rule for that night (it may pin a phrase of Orion's, never miss one of hers). Noted in `her_words_error`.
- Issues opened: #4143 (re-cite support check), #4153 (pin budget is first-come in page order).
- Severity: medium. Concern: this PR has no veto valve; the quote veto is #4112. Deploy the stack together.

- Severity: medium. Concern: a model that cannot keep a pinned quote spends the night's 3 attempts and the page stays at yesterday's version. Mitigation: the pin is in the prompt and in the retry note; the old page stays live; `CORE_PAGE_PIN_QUOTES=false` turns the gate off.
- Severity: low. Concern: claim matching uses word overlap, not meaning, so a true paraphrase reads as missing (a false flag, never a silent loss).
- Severity: low. Concern: `uncorrected_cite_loss` against v1 stays on page:juniper until Juniper reviews a version (#3588).
- Live fold path: UNVERIFIED until the first night after deploy (check `memory_page_fold_guard` gets a row per page).
- Issues: works toward #3553 (the Hub half is #3588, stacked PR). No issues opened or closed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4105
