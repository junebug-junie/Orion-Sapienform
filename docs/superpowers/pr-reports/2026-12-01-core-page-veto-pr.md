# PR report: core-page veto, honored by the fold (#3588, part b)

## Summary

- In the Hub memory pages card, Juniper can veto one sentence's claim ("Veto this claim") or one quote of her words in it ("Veto quote"). "Undo" takes a veto back.
- A veto is stored as a negative fact in `memory_page_veto`: the sentence as shown (cites removed), its cites, and the quote for a quote veto.
- Every nightly fold reads the active vetoes. The prompt lists them. A page that says a vetoed claim again, or holds a vetoed quote, is rejected and retried, with counts only in errors and logs.
- A claim veto leaves her quoted words pinned. Only a quote veto releases a quote, including a longer pinned quote that contains it.
- A version that holds a vetoed claim (set on it, or the same words carried from another version) cannot be marked reviewed, so it cannot become the guard's anchor.
- Stacked on PR #4108 (view) and PR #4105 (guard).

## Outcome moved

Before: there was no way to reject a sentence on a page. A wrong claim stayed until a chat correction happened to land in the right record. After: one click rejects the claim, and the next fold cannot bring it back through any record that says it in most of the same words.

## Current architecture

PR #4108 shows every version, with diffs and a review marker. The fold (`services/orion-durable-runs/app/core_page_fold.py`) had one gate, from PR #4105: pinned quotes.

## Architecture touched

- orion-hub: two new routes; the review route now refuses a version that holds a vetoed claim; veto buttons in the card.
- orion-durable-runs: reads `memory_page_veto` each tick (a missing table reads as no vetoes); a second gate before the pin gate.
- `orion/memory/pages/guard.py`: `veto_check`, `veto_note`, `veto_gates`; `pins_for` releases quotes a quote veto names, or contains.

## Files changed

- `services/orion-sql-db/manual_migration_memory_page_veto_v1.sql`: the table (REQUIRED-BY orion-hub, orion-durable-runs; additive, allowlist dry run: would apply).
- `orion/memory/pages/guard.py`, `guard_sql.py`: veto rule, prompt lines, VETO_SQL, row mapping.
- `orion/memory/pages/page_view.py`: per-sentence veto marks, `has_veto`, `vetoes` list.
- `services/orion-durable-runs/app/core_page_fold.py`: veto read, prompt line, gate, `vetoes` count on the result.
- `services/orion-hub/scripts/memory_page_routes.py`: `POST .../versions/{version}/veto`, `POST .../vetoes/{veto_id}/revoke`, review refusal (409).
- `services/orion-hub/static/js/memory-pages.js`: veto, quote veto and undo buttons; review button disabled with the reason.
- `orion/memory/pages/evals/veto_match.py`: veto rule eval.
- Tests: `orion/memory/pages/tests/test_core_page_guard.py`, `test_veto_match_eval.py`, `services/orion-durable-runs/tests/test_core_page_fold.py`, `services/orion-hub/tests/test_memory_page_routes.py`, `test_memory_pages_ui.py`.
- Docs: spec "Flattening guard" built notes, orion-durable-runs README.

## Schema / bus / API changes

- Added: table `memory_page_veto`; routes `POST /api/memory-pages/{slug}/versions/{version}/veto` (`{"sentence_index": n, "quote"?: "..."}`) and `POST /api/memory-pages/{slug}/vetoes/{veto_id}/revoke`.
- Removed / Renamed: none.
- Behavior changed: the fold rejects a page that says a vetoed claim again (`vetoed_claim_returned: N`) or holds a vetoed quote (`vetoed_quote_returned: N`). The review route answers 409 `version_has_veto`.
- Compatibility notes: before the migration the fold sees no vetoes and runs as before; the veto POST answers 503 `veto_not_saved`.

## Env/config changes

- None. Rollback for the gate: revoke the veto in the Hub, or set `CORE_PAGE_FOLD_PAGES` / `ORION_CORE_PAGES_ENABLED` as before.

## The veto rule

- Words: content words outside quotes, with the names Juniper and Orion left out.
- A vetoed claim is "said again" when one new sentence holds 75% of its words and at least 2 of them, whatever it cites.
- A claim of fewer than 2 such words matches only the same sentence, word for word.
- A claim veto on a sentence that is almost only her quote is in the prompt but does not gate. Her pinned quote must be able to stay, and removing her words is what a quote veto is for.
- Rewording past the rule is possible. The prompt asks the fold not to.
- A quote veto needs a pinnable quote (3+ words; the route answers 400 `quote_too_short` otherwise) and gates only where those words are inside quotation marks. The same words in Orion's unquoted prose do not refuse a fold.
- Known cost (#4156): a correction that changes one word of a vetoed sentence is refused on 41 of 45 live sentences.

## Tests run

```text
.venv/bin/python -m pytest -q -p no:cacheprovider orion/memory/pages/tests                       -> 158 passed
(services/orion-durable-runs) ... tests/test_core_page_fold.py                                   -> 35 passed
(services/orion-durable-runs) ... tests                                                          -> 1127 passed, 158 skipped (before the review round)
(services/orion-hub) ... tests/test_memory_page_routes.py tests/test_memory_pages_ui.py          -> 14 passed
(services/orion-hub) ... tests (whole folder)                                                    -> 5378 passed; 4 failed + 4 errors that fail the same way on main
                                                                                                    (cwd-relative template path, async-route repo check, fcc labels default, consult store needs Postgres)
UI interaction (node, fake DOM, payloads from the real page_view): veto a claim -> POST body, "vetoed" + Undo shown,
  review button disabled with reason; open v2 -> veto a quote -> POST body with quote; undo quote -> revoke POST,
  marker gone; undo claim -> revoke POST, review button enabled again.
check_migration_required_by / check_async_routes_not_blocking / check_integration_seam                -> OK
```

## Evals run

```text
.venv/bin/python -m orion.memory.pages.evals.veto_match
  made-up set: 6 of 6 repeats refused, 0 of 8 honest sentences refused
  (corrected fact, unrelated, shorter true claim, her quote kept under a claim veto).
  The cases were written with the rule in view: they pin its intent, they are not a live measurement.
.venv/bin/python -m orion.memory.pages.evals.guard_drift  -> unchanged (3 of 3 caught, 0 false flags)
```

## Docker/build/smoke checks

```text
Not run. No dependency change. Live path UNVERIFIED until deploy and a first real veto.
```

## Orion's review, round 1 (thread 089000d8f53f)

1. self:definition and other pages do not read vetoes. That is a scope choice for Juniper: ticket #4145 (needs-juniper).
2. A veto set or undone now counts as a change (`VETO_NEWEST_SQL`), so the next nightly fold answers it. Once a Denver day still holds: a veto set after tonight's fold waits for tomorrow night. A veto gets one night of tries (up to 3 attempts); after a night has tried with it, only new sources start another fold (`LAST_ATTEMPT_BEFORE_SQL`), so a claim the model keeps saying cannot spend every night.
3. Real prose, real dry runs (one in-memory claim veto on a real sentence, nothing stored, nothing published): 3 of 4 folds left the claim out on the first try; 1 said it again and that attempt was refused. That is one attempt of three, not all three.
4. The Hub tab shows "✕" when the newest fold attempt came after the newest version and was refused, with the reason (e.g. vetoed_claim_returned). Veto errors list only the kinds that happened.
5. #4109 (recall vs vetoes) lands after this stack. Until then a veto changes the page only. Live proof needs #4109 plus a chat turn that no longer gets the claim: UNVERIFIED.
6. Per page today; per claim is the same decision as 1 (#4145).
7. Intended: an anchor is a version Juniper accepts as the baseline, so a version holding something she vetoed cannot be one.
8. A replay over real pairs cannot be committed (private text). The dry runs in 3 are the real-prose check; Orion's own replay found 0 cross-blocks in 49 sentences.
9. Order: #4105, then #4108, then #4112. The post-pull step applies the guard migration, then the veto migration (filename order). The grant file is applied by hand after both.
10. The prompt now lists a claim or quote once, however many versions it was vetoed on. No expiry or cap: a cap would hide a veto the gate still enforces.
11. The button and migration header now say what the gate does: refused when one sentence repeats most (75%) of the claim's words; a claim in new words can pass.

## Orion's review, round 2 (thread 089000d8f53f)

1. Fixed. The route requires a pinnable quote (3+ words, else 400 `quote_too_short`). `veto_check` now matches a quote veto only inside quotation marks, and `veto_gates` is false for a quote under 3 words. Test: the "front door" case passes.
2. No fallback today: a page whose veto night is fully refused stays on the vetoed version until Undo or a new source. Ticket #4157 (recommend: drop the vetoed sentence deterministically the next night). The card now says "The live page (vN) still says something you vetoed: Orion reads it until a fold without it passes."
3. Ran on real prose (read-only, counts only): 45 newest-version sentences. One-word correction refused on 41 of 45; two-word correction refused for every pair on 30 of 45. The cause is the rule, not short claims: a one-word change keeps (n-1)/n of the words, which is 75% or more whenever n is 4 or more. Ticket #4156 (recommend: a sentence that cites a correction record newer than the veto passes).
4. Agreed; commented on #4145 with your reciprocal-pair finding.
5. The grant now covers five tables: `memory_page_fold_guard`, `memory_page_review`, `memory_page_fold_attempt`, `memory_page_fold_tick`, `memory_page_veto`. The verify query names all five. The card says self:definition has no veto yet (#4145).
6. Diff resent at the new head after push (`orion_session_thread.py send --pr 4112`); this report is refreshed to it.

## Orion's review, round 3 (thread 089000d8f53f)

1. Shipped the fallback (Fixes #4157). When the day's attempts are spent, at least one of them was refused for a veto, and the live page still says a vetoed claim, the next tick publishes the live page with the vetoed sentences dropped (`guard.drop_vetoed`, same rule as the gate, no model call). Every other sentence stays word for word with its cites. Recorded: attempt decision `veto_fallback` (error kind `veto_fallback`, version set), guard detail `veto_fallback: N`, a card line. Once a Denver day. Refused as `veto_fallback_blocked` (`veto_fallback_empty`, `veto_fallback_still_vetoed`, `veto_fallback_pinned_quote`) when the drop would empty the page, leave the claim matched, or drop a pinned quote of hers. Never in a dry run.
2. Rehearsal on live prose, read-only, deterministic path (the replay tooling has no model path): 45 newest-version sentences of page:juniper v14, page:origin v14, page:lately v10. Veto each, then a correction that changes one word: refused on 41, passed on 4. For the 41, the fallback publishes a page with exactly one sentence dropped, every other sentence word for word, and the vetoed claim gone (41 of 41). 1 of the 41 sentences holds a quoted span of 3+ words: if that quote is hers and pinned, the fallback refuses (`veto_fallback_pinned_quote`). The corrected fact itself does not ship that night; it waits for #4156 or for a fold that words it differently. UNVERIFIED until live: the model's real behaviour under a veto plus a correction, the nightly timing, and the Hub render.
3. Nothing reads vetoes outside the page they were set on: not self:definition, not other pages. No interim read added to the self-inquiry writer (that would decide #4145 in code). Interim noted on #4145.
4. The card lists the page's active vetoes, one line each (version, claim or quote), each with Undo. The banner names the version the veto was set on and points to that list, so Undo is reachable from the live version.
5. Missing migration: the fold runs with no vetoes, logs `core_page_fold_veto_table_missing` once, and every attempt row carries the error kind `veto_table_missing`. The veto and Undo POSTs answer 503 `veto_table_missing`. Live proof: #4159 (verify-live).

Merged #4105 round 3 up (commit after 6da58b676): on this branch the "pin with no veto valve" fact and the missing veto table are one error kind, `veto_table_missing`, on attempt rows and tick notes, whichever read found it; `pinned_without_veto_valve` exists only on #4105 alone.

## Pre-close live checklist (#4159; the merge does not wait on it)

1. The post-pull step applied both migrations: `memory_page_fold_guard`, `memory_page_review`, `memory_page_fold_attempt`, `memory_page_fold_tick`, `memory_page_veto` exist.
2. Grant applied by hand; the verify query reads true for all five tables:
   `SELECT t, has_table_privilege('orion_readonly', 'public.' || t, 'SELECT') FROM unnest(ARRAY['memory_page_fold_guard','memory_page_review','memory_page_fold_attempt','memory_page_fold_tick','memory_page_veto']) t;`
3. Within 10 minutes: one `memory_page_fold_tick` row per page for today.
4. After the next 01:00-03:00 Denver window: a guard row per folded page; attempt rows carry no `veto_table_missing`.
5. Juniper sets one real veto in the Hub, sees it in the page's veto list, and Undoes it from the list (both POSTs 200).
6. With a veto active: the fold leaves the claim out, or the tab shows ✕ and the banner names the veto's version; a fully refused night is followed by a `veto_fallback` attempt and a version without the sentence.

## Review findings fixed

- Finding (round-3 code review): `drop_vetoed` lost a cite that opens a line, so the sentence after it shipped uncited.
  - Fix: a cite at the start of a line stays with its own sentence (the `page_sentences` rule).
  - Evidence: `test_drop_vetoed_keeps_a_cite_that_opens_a_line`.
- Finding: the fallback had no dry-run guard. Fix: it never runs in a dry run. Evidence: `test_the_veto_fallback_never_runs_in_a_dry_run`.
- Finding: one error kind covered "empty" and "still matched". Fix: `veto_fallback_still_vetoed` is separate. Docs say "at least one try refused for a veto", which is what the code checks.
- Not changed: after a restart, a refused fallback can run once more that day (one extra attempt row, never a second publish).

- Finding (round-2 code review): the card's veto marks used exact matching while the review route used `veto_check`, so a version could show no veto and still answer 409.
  - Fix: `has_veto` adds `veto_check(content, active, review=True)`; quote marks use the same quoted-span rule as the gate.
  - Evidence: `test_has_veto_uses_the_same_rule_as_the_review_route`.

- Finding (blocker): a claim veto on a sentence that is mostly her pinned quote rejected every fold.
  - Fix: names left out of claim words; a claim veto with fewer than 2 framing words around a quote does not gate; the prompt shows the claim with her words as "...".
  - Evidence: `test_a_claim_veto_on_an_almost_all_quote_sentence_never_blocks_the_fold`, `test_a_claim_veto_on_her_quote_sentence_does_not_block_the_fold_that_keeps_her_pinned_words`.
- Finding (blocker): a quote veto inside a longer pinned quote could never be met.
  - Fix: `pins_for` releases a pinned quote that holds a vetoed quote.
  - Evidence: `test_a_quote_veto_inside_a_longer_pinned_quote_releases_the_pin`.
- Finding: short claims blocked the corrected fact ("lives in <new town>").
  - Fix: 75% and at least 2 words, names left out; under 2 words, the same sentence only.
  - Evidence: `test_a_corrected_fact_is_not_the_vetoed_claim_and_short_claims_match_only_exactly`; veto eval.
- Finding: a claim with no content words was saved but never checked. Fix: the exact-sentence path.
- Finding: a later version carrying the vetoed claim could still be reviewed.
  - Fix: `has_veto` also from sentence marks; the review route runs `veto_check` on the version's text.
  - Evidence: `test_a_double_click_makes_one_veto_and_a_later_version_with_the_same_claim_is_not_reviewable`.
- Finding: a double click made two vetoes. Fix: an active identical veto is returned, not duplicated.
- Finding: the UI test covered undo only partly. Fix: it now undoes both and checks the re-render and the review button.
- Finding: docs said "in any words". Fix: docs state the 75% rule.
- Second review of the deadlock fixes: "no way that a veto made through the Hub can make every nightly fold reject forever." Its four low items, fixed:
  - an empty claim matched every quote-only sentence -> an empty claim never gates;
  - any quote exempted a claim veto -> only a pinnable quote (3+ words) does;
  - "Juniper's" counted as a claim word -> possessive names are left out too;
  - review missed later versions repeating a quote-only vetoed sentence -> the review check matches the whole sentence word for word.
  - Evidence: `test_second_review_edges_empty_claim_short_quote_possessive_and_review_strictness`.

## Restart required

Same deploy as #4105 and #4108; the exact sequence is in #4108's report. One `git pull` on clean primary main applies both migrations and rebuilds orion-durable-runs and orion-hub. Then apply the grant by hand and run its verify query; all five rows must read true:

```sql
SELECT t, has_table_privilege('orion_readonly', 'public.' || t, 'SELECT')
FROM unnest(ARRAY['memory_page_fold_guard', 'memory_page_review', 'memory_page_fold_attempt',
                  'memory_page_fold_tick', 'memory_page_veto']) t;
```

## Risks / concerns

- Issues in Orion's round 3: fixes #4157 (fallback); opened #4159 (verify-live); commented #4145 (interim) and #4156.
- Issues opened in Orion's round 2: #4156 (veto refuses one-word corrections), #4157 (frozen page, no fallback). Commented: #4145.
- Issues opened in Orion's round: #4145 (veto scope, needs-juniper); from its code review: #4146 (refused-page errors carry page text into logs and /health; older than this stack). Related: #4143, #4144 (from #4105/#4108 rounds), #4109 (recall).

- Severity: medium. Concern: an active veto plus a model that keeps restating it can spend the night's 3 attempts; the page then stays at yesterday's version. Mitigation: the prompt lists vetoes; Undo in the Hub; no veto can make a fold impossible by construction (quote sentences and nested quotes do not gate; a quote veto needs 3+ words and gates only quoted occurrences). A correction can still be blocked: #4156.
- Severity: low. Concern: word overlap is not meaning: a determined rewording passes, and two different claims that share 75% of their words collide.
- Opened: #4109 (recall does not check hits against vetoes yet; the spec wants both fold and retrieval). Works toward #3588 (closes it together with #4108 once live).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4112 (stacked on #4108, on #4105)
