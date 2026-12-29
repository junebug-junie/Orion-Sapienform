## Why this exists

Orion's nightly core memory pages (`page:juniper`, `page:origin`, and `page:lately`) currently emit zero `[[slug]]` wiki links because neither their fold prompts nor the deterministic page checker treats `[[slug]]` as an explicit link construct. Allowing folded core pages to emit optional `[[slug]]` links—including links to not-yet-written pages—lets core pages cross-reference each other, scratch wiki pages, and referents without turning core pages into scratch pages or weakening cite, quote, number, referent, or veto checks.

## The broader arc

This implements **Swing 4 (fold emits `[[slug]]`)** of the Orion scratch-wiki and guarded page-growth design (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`), under the core memory pages and concept-growth arc (`docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`).

## What came before

- PR #5982 built Swing 1: Orion's flat scratch wiki store under `/mnt/orion-fcc/wiki/`, versions, open log, prompt wall, optional backup, and mesh-edge privacy guard.
- PR #5999 built Swings 2 and 3: read-only Hub scratch-wiki shelf, deterministic 30-day archive loop (shipped off until live opens mature), `wiki help`, and the updated `dig-wiki` abilities card.
- PR #6007 added scratch skill pages (`wiki skill`, `wiki worked`, `wiki find`) and outside-content page marks.
- PR #6009 added nested folder paths up to 4 segments deep, `wiki move`, move-history tracking, and Hub folder grouping.

## Related tickets

- The parked Phase 2 concept-growth ticket tracks guarded concept page births from read demand that later swings will build on once live open history matures, issue #3689.
- The open read-demand scoping follow-up tracks counting only distinct Hub-turn correlation IDs for Phase 2 read logs rather than AI Town chatter, issue #3589.

## What this changes

After merge and deploy:
- The nightly fold prompts for `page:juniper`, `page:origin`, and `page:lately` include one shared optional `[[slug]]` wiki-link rule (`wiki_link_rule()`, capped at `MAX_WIKI_LINKS = 5` per page), while `page:anchor` stays hand-written and unfolded.
- `check_page()` imports the exact slug grammar, reservations, and `CORE_PAGE_SLUGS` directly from `orion.dig.wiki`, enforces the 5-link cap (`too_many_wiki_links`), screens every `[[slug]]` against `config/privacy/personal_terms.sha256` (fail-closed when links are present; copied into `services/orion-durable-runs/Dockerfile`), keeps `sentence_numbers` and `unbacked_dates` checking numbers/dates inside `[[slug]]` identically to prose, keeps `[S..]` as the only cite syntax (`[[S1]]` rejected as both `invalid_wiki_link` and `uncited`), still refuses headings and lists, and rejects links injected inside double-quoted spans unless the matching cited record literally contains them.
- `orion/dig/wiki.py` reserves top-level `juniper`, `origin`, `lately`, and `anchor` (`CORE_PAGE_SLUGS`) so scratch pages and `find_ref` (`page:<slug>@<n>`) never collide with core memory page ids, while allowing nested paths like `notes/origin` and reporting `[[origin]]` as a core link instead of `missing:`.
- `page_view.py`, `services/orion-hub/scripts/memory_page_routes.py`, and `services/orion-hub/static/js/memory-pages.js` resolve core-page `[[slug]]` links read-only against `CORE_PAGE_SLUGS` and `shelf_list()` (`core`, `scratch`, `missing`, or `unchecked`) and render them in Hub's Memory Pages card using strictly `textContent`.
- Valid `[[slug]]` tokens are stripped with a punctuation boundary (`" ; "`) before referent mention checks (`referents.py`), `page:origin` Decision 3 memory-loss checks (`origin.py`, `evals/origin_history.py`), and stored claim-veto word extraction (`guard.py`).

None of these behaviors is verified on the running system until merge and deploy of `orion-durable-runs`, `orion-hub`, `orion-cortex-exec`, and `orion-harness-governor`.

## Orion's review

Orion conditionally approved the capability in [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6017#issuecomment-8172353945) pending answers and fixes for word-cap pressure, core-page link resolution/linting, core-vs-scratch slug collisions, number/date backing inside slugs, and personal-terms screening on core-page slugs; all five fixes landed in this PR (along with Hub link-status rendering and `orion-durable-runs` denylist packaging).

## What this does not do

- It does not birth new concept pages (`page:concept:*`) or graduate scratch pages (Swings 5 and 6 remain unbuilt).
- It does not turn core pages into scratch pages or touch `/mnt/orion-fcc/wiki/`.
- It does not change `page:anchor` (still hand-written and never folded).
- It does not enable automatic 30-day scratch archiving (`ORION_WIKI_ARCHIVE_ENABLED` stays `false`) or change backup required-folder config (live root-owned backup logs were not readable from uid 1000 to verify `wiki/` backup completion).

## Summary

- Imported wiki slug grammar and reservations directly from `orion.dig.wiki` into `orion/memory/pages/fold.py` (`is_valid_wiki_slug`, `extract_wiki_links`, `invalid_wiki_links`, `strip_wiki_links`, `wiki_link_rule`).
- Hardened `_HANDLE_GROUP`, `_STORED_CITE`, `origin_history._STORED_GROUP`, and `mesh_edge._CITE` with single-bracket lookarounds so `[[...]]` can never be parsed as a cite handle or stored ref.
- Enforced strict link validation in `check_page()` (`invalid_wiki_link`, `wiki_link_in_quote` with matching-record check), extracted `wiki_links` before handle substitution, kept raw slugs out of `PageCheck.as_dict()`, `FoldResult.as_dict(with_text=False)`, `memory_page_fold_attempt`, and `retry_note()`.
- Added boundary-safe `strip_wiki_links()` integration across prose number/date checks (`fold.py`), single-word renamed referent checks (`referents.py`), claim-veto checks (`guard.py`), and `page:origin` Decision 3 loss checks (`origin.py`, `evals/origin_history.py`).
- Added `wiki_link_rule()` to `juniper.py`, `origin.py`, and `lately.py` fold prompts, surfaced `wiki_links` on `page_view.py` versions, and added comprehensive unit tests (including Swing 4 acceptance check 21).

## Outcome moved

- Unblocks Swing 4 of the wiki design: folded core pages can now emit valid `[[slug]]` links without weakening cite, quote, number, date, referent, veto, or mesh-edge guards.

## Current architecture

- Core page folding runs in `services/orion-durable-runs/app/core_page_fold.py` using pure `FoldSpec`s in `orion/memory/pages/{fold,juniper,origin,lately}.py`, guarded by `guard.py`, `referents.py`, and `orion/memory/mesh_edge.py`.
- Previously `_HANDLE_GROUP` and `_STORED_CITE` matched single `[...]` inside `[[...]]`, fold prompts never mentioned `[[slug]]`, and downstream checks (`unbacked_numbers`, `unbacked_dates`, `referents`, `veto_check`, `origin._LOSS_STATED`) treated `[[slug]]` tokens as ordinary prose.

## Architecture touched

- Pure shared library: `orion/memory/pages/` (`fold.py`, `juniper.py`, `origin.py`, `lately.py`, `guard.py`, `referents.py`, `page_view.py`, `evals/origin_history.py`) and `orion/memory/mesh_edge.py`.
- Consumers using those modules: `orion-durable-runs` (nightly fold), `orion-hub` (`page_view` API + mesh-edge), `orion-cortex-exec` (`core_page_from_payload` / `render_text`), `orion-harness-governor` (mesh-edge).
- No new bus channels, schemas, Postgres tables, migrations, or env keys.

## Files changed

- `orion/dig/wiki.py`: define `CORE_PAGE_SLUGS`, reserve top-level core page ids in `_check_slug()`, and treat `CORE_PAGE_SLUGS` as core links (not `missing`) in `open_page()`, `shelf_page()`, and `shelf_version()`.
- `orion/memory/pages/fold.py`: import scratch-wiki slug grammar/reservations/`CORE_PAGE_SLUGS`; add `MAX_WIKI_LINKS = 5`, `is_valid_wiki_slug`, `count_wiki_links`, `extract_wiki_links`, `resolve_wiki_links`, `invalid_wiki_links`, `strip_wiki_links`, `wiki_link_rule`; tighten `_HANDLE_GROUP`/`_STORED_CITE`; validate links, link cap, in-quote links, and `personal_terms.sha256` denylist (fail-closed) in `check_page`; keep numbers/dates inside `[[slug]]` checked against cited records; add count-only `wiki_links` to `PageCheck.as_dict()`; add generic retry notes (including cuttable links on `over_cap`).
- `orion/memory/pages/juniper.py`: add `wiki_link_rule()` to `_FOLD_RULES`.
- `orion/memory/pages/origin.py`: add `wiki_link_rule()` to `_FOLD_RULES`; strip valid `[[slug]]` before `_LOSS_STATED` check.
- `orion/memory/pages/lately.py`: add `wiki_link_rule()` to `_FOLD_RULES`.
- `orion/memory/pages/referents.py`: strip valid `[[slug]]` before referent mention checks in `prompt_current` and `apply_referent_check`.
- `orion/memory/pages/guard.py`: add `_veto_claim_words` stripping valid `[[slug]]` on stored claims in `veto_gates` and `veto_check` so dropping a link cannot bypass a claim veto.
- `orion/memory/pages/page_view.py`: expose read-only `wiki_links` and resolved `wiki_link_status` (`core`/`scratch`/`missing`/`unchecked`) per version.
- `orion/memory/pages/evals/origin_history.py`: tighten `_STORED_GROUP` lookarounds and strip valid `[[slug]]` before `_LOSS_STATED`.
- `orion/memory/mesh_edge.py`: tighten `_CITE` lookarounds so double brackets are never confused with stored cites.
- `services/orion-durable-runs/Dockerfile`: copy `config/privacy/personal_terms.sha256` into `/app/config/privacy/personal_terms.sha256`.
- `services/orion-hub/scripts/memory_page_routes.py`: read live scratch slugs read-only via `shelf_list()` to populate `wiki_link_status` (degrading cleanly with `wiki_shelf_unavailable`).
- `services/orion-hub/static/js/memory-pages.js`: render resolved `[data-wiki-links]` chips (`core`/`scratch`/`missing`/`unchecked`) using strictly `textContent`.
- `orion/memory/pages/tests/test_core_page_wiki_links.py`: 19 unit tests covering Swing 4 Check 21, grammar & `CORE_PAGE_SLUGS` parity, link cap, personal-terms screening, malformed/reserved/adjacent brackets, quote/number/date/referent/veto/loss/mesh-edge/resolution interactions.
- `services/orion-durable-runs/tests/test_core_page_fold.py`: end-to-end `CorePageFolder` test for publishing `[[slug]]`, count-only `with_text=False`, and sanitized retry notes (`over_cap`, `invalid_wiki_link`, `wiki_link_in_quote`).
- `services/orion-hub/tests/test_memory_page_routes.py` & `test_memory_pages_ui.py`: route + JS DOM tests for live `wiki_link_status` resolution and degraded shelf handling.
- `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`: document Swing 4 under "As built".
- `services/orion-durable-runs/README.md`: update `check_page` bullet to document optional `[[slug]]` link checks.

## Schema / bus / API changes

- Added: read-only `wiki_links: list[str]` field on each version object returned by `orion.memory.pages.page_view.page_view()` (and `GET /api/memory-pages/{slug}`), plus integer `wiki_links` count on `PageCheck.as_dict()`.
- Removed: none.
- Renamed: none.
- Behavior changed: `check_page()` rejects malformed/reserved/unbalanced `[[...]]` tokens (`invalid_wiki_link`) and `[[slug]]` links injected inside quotes (`wiki_link_in_quote`), while accepting valid `[[slug]]` links and preserving them through `render_text`.
- Compatibility notes: fully backwards-compatible for pages with zero `[[slug]]` links; no schema registry, bus channel, or DB migration changes.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not applicable (no env keys touched).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `python3 scripts/sync_local_env_from_example.py --check` exited 0 (0 keys added/changed).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=.:services/orion-durable-runs .venv/bin/python -m pytest \
  orion/memory/pages/tests/ \
  services/orion-durable-runs/tests/test_core_page_fold.py \
  orion/memory/tests/test_mesh_edge.py \
  orion/dig/tests/test_wiki.py -q
-> 368 passed in 30.60s

PYTHONPATH=.:services/orion-hub .venv/bin/python -m pytest \
  services/orion-hub/tests/test_memory_page_routes.py \
  services/orion-hub/tests/test_memory_pages_ui.py \
  services/orion-hub/tests/test_wiki_routes.py -q
-> 30 passed in 1.58s

PYTHONPATH=.:services/orion-cortex-exec .venv/bin/python -m pytest \
  services/orion-cortex-exec/tests/*grounding* \
  services/orion-cortex-exec/tests/*core_page* -q
-> 53 passed in 1.12s

.venv/bin/python scripts/sync_local_env_from_example.py --check
-> exit 0 (ok for HEAD)
```

## Evals run

Pure unit tests for all core-page evals (`test_guard_drift_eval.py`, `test_juniper_facts_eval.py`, `test_lately_coverage_eval.py`, `test_origin_history_eval.py`, `test_origin_qa_eval.py`, `test_veto_match_eval.py`) ran and passed inside `orion/memory/pages/tests/` (included in the 365 passed above). No live LLM fold dry-run was executed on this branch (`UNVERIFIED` live model emission of `[[slug]]` until merge and deploy).

## Docker/build/smoke checks

Verified `COPY orion /app/orion` is present in `services/orion-durable-runs/Dockerfile`, `services/orion-hub/Dockerfile`, and `services/orion-cortex-exec/Dockerfile`. No live service was restarted or deployed (`UNVERIFIED` live until merge + deploy).

## Review findings fixed

Independent code review subagent (`aba9814a-f36d-4294-b790-57d856f10b19`) reviewed `feat/wiki-fold-links` and found 3 Must and 4 Should issues; all 7 were fixed and covered by regression tests:

- Finding (Must 1): Single-word renamed referents linking to their own `[[slug]]` (e.g. `"Biscuit ..., see [[biscuit]]"`) were falsely rejected as `one_referent_as_two` and dropped by `prompt_current`.
  - Fix: Stripped valid `[[slug]]` tokens via `strip_wiki_links()` in `orion/memory/pages/referents.py` (`prompt_current` and `apply_referent_check`).
  - Evidence: `test_single_word_renamed_referent_linking_to_own_slug_is_not_double_counted` passed.
- Finding (Must 2): `strip_wiki_links` replaced `[[slug]]` with `" "`, gluing adjacent tokens (`"March [[lately]] 15"` -> `"March 15"`) into a phantom date and bypassing `unbacked_numbers`, or gluing `"August 13 [[lately]] 2025"` in `unbacked_dates`.
  - Fix: Changed `strip_wiki_links()` replacement to `" ; "` punctuation boundary.
  - Evidence: `test_strip_wiki_links_keeps_boundary_so_adjacent_tokens_cannot_glue_into_phantom_date` passed.
- Finding (Must 3): Claim veto bypass when a vetoed sentence carried a `[[slug]]` and the next fold repeated the claim without the link (`len(words)` denominator inflated by slug words).
  - Fix: Added `_veto_claim_words()` in `orion/memory/pages/guard.py` stripping valid `[[slug]]` from stored veto claims in `veto_gates()` and `veto_check()`, keeping candidate page sentences unstripped.
  - Evidence: `test_claim_veto_cannot_be_bypassed_by_dropping_or_adding_wiki_links` passed.
- Finding (Should 4): `page:origin` Decision 3 (`_LOSS_STATED`) could be satisfied by a bare `[[memory-loss]]` slug without stating the loss in prose.
  - Fix: Ran `_LOSS_STATED.search(strip_wiki_links(sentence))` in both `orion/memory/pages/origin.py` and `orion/memory/pages/evals/origin_history.py`.
  - Evidence: `test_bare_memory_loss_wiki_link_does_not_satisfy_origin_decision_3` passed.
- Finding (Should 5): Unused `WIKI_LINK_RE` constant in `fold.py` did not enforce reservations or `MAX_SLUG_LEN`.
  - Fix: Deleted dead `WIKI_LINK_RE`; `is_valid_wiki_slug` / `extract_wiki_links` / `invalid_wiki_links` / `strip_wiki_links` are the sole API.
  - Evidence: `assert not hasattr(fold, "WIKI_LINK_RE")` in `test_cross_cite_quote_link_loophole_short_quote_link_and_phantom_link_on_reject`.
- Finding (Should 6): Cross-cite loophole in `wiki_link_in_quote` allowed `[S2, S3]` to pass if `[S2]` held the unbracketed quote and `[S3]` separately held `[[slug]]`.
  - Fix: Checked `f"[[{slug}]]"` only against cited records whose text actually matched the quoted span (for 3+ word quotes).
  - Evidence: `test_cross_cite_quote_link_loophole_short_quote_link_and_phantom_link_on_reject` passed.
- Finding (Should 7): `check_page` extracted `wiki_links` after `_HANDLE_GROUP.sub`, synthesizing a phantom `["ab"]` from malformed `[[a[S1]b]]`.
  - Fix: Extracted `wiki_links = extract_wiki_links(text)` before `_HANDLE_GROUP.sub`.
  - Evidence: `test_cross_cite_quote_link_loophole_short_quote_link_and_phantom_link_on_reject` passed.

## Restart required

After merge (with Juniper's explicit yes):

```bash
git pull --ff-only
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs,orion-hub,orion-cortex-exec,orion-harness-governor
```

## Risks / concerns

- Severity: Low
- Concern: Live model emission of `[[slug]]` under `wiki_link_rule()` (and whether Strata stays inside `WORD_CAP = 350` on `page:lately`) is `UNVERIFIED` until a live dry-run or the first nightly fold after deploy.
- Mitigation: `MAX_WIKI_LINKS = 5` bounds link overhead, `over_cap` retry notes explicitly instruct dropping optional `[[slug]]` links first, numbers/dates inside slugs stay checked, personal-terms screening fails closed on slugs, and Hub's Memory Pages UI surfaces both `latest_attempt.error_kinds` and resolved `wiki_link_status` (`core`/`scratch`/`missing`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6017
