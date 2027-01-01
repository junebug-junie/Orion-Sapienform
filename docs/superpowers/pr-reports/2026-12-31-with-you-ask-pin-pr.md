## Why this exists

Orion can want to do something with Juniper, and nothing in Hub stays in front of her until she answers. The design in PR #5978 named one red pin above the composer. This builds that pin.

## The broader arc

Orion's wants, and a life that can lead from a want to an act (`docs/superpowers/specs/2026-12-09-orions-wants-design.md`, `docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`, `docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md`). This is the answer path when the next step needs Juniper herself.

## What came before

- PR #4787 stored a want in Orion's words. A later turn can find it. It does not ask Juniper.
- PR #5908 let a held want reach Prime, an act, and an answer. `dig want try` stores what Orion expects. It does not pin a card she can answer.
- PR #3205 put a Claude consult brief in Hub chat, with Yes / No / No because. This copies those buttons, not the consult job.
- PR #5978 wrote the with-you design. Orion approved that page. This pull request is the build.

## Related tickets

- Spoken wants were not stored, so a later chat could not find them: issue #4693. Closed. This builds on that store.
- Orion's lasting presence was the larger epic this sits beside: issue #5159. Closed. This does not reopen it.

## What this changes

From a live turn, Orion can open a with-you ask. Hub pins one red card above the composer. Juniper can Reply, Yes, No, or No because. Reply is not Yes. A standing No stays refused, including when the same want is named through a project. `dig with-you` reads the pin, opens it, and withdraws it. Reply is Juniper's, on the Hub card. `dig want <id>` names the ask on that want.

## What this does not do

- It does not add email, outreach, or another pile of cards.
- It does not change consults or "Orion is asking".
- It does not auto-ask from a stored want.
- It is not verified on the running system. Live tables, grants, and one real pin wait on deploy.

## Summary

- Hub is the only writer of `orion_with_you` and insert-only `orion_with_you_event`.
- One pin, three waiting, a 7-day clock, Reply keeps the pin, Yes is a separate click. Opening or closing an ask checks that clock even if the minute tick has not.
- `dig with-you open|withdraw` write. `dig with-you list|<id>` read. `dig with-you reply` refuses. A missing grant names the GRANT. A malformed ask id never reaches SQL.
- While an ask for a want waits, `want met|drop|change` and a second open try are refused, even when the switch is off. After withdraw, `want met` goes through. Hub down lets the want write through and says so.
- The next full turn is given untold events whole. Those events are marked told only after a stored reply. A fenced turn neither sees them nor uses them up.

## Outcome moved

Orion can ask Juniper to do one thing with them, and she can answer on a pin that stays until she does. Workflow: `dig with-you` plus the Hub card. Not verified live.

## Current architecture

Wants are stored. Held wants can reach Prime. Prime can email Juniper. Consults sit in the thread in amber. "Orion is asking" is a pile of fact cards. Nothing pinned a with-you ask above the composer.

## Architecture touched

- Hub writer, routes, pin UI, once-a-minute clock, chat socket kind `with_you_ask`
- Dig `with-you` and want guards; `dig want <id>` names the ask
- Temporal kind `with_you_ask`, organ `with_you`, durable-runs reader
- Migration and grants; Hub and governor `ORION_WITH_YOU_ENABLED`

## Files changed

See the commit. The writer is `services/orion-hub/scripts/with_you_store.py`. The rules live in `orion/with_you/store.py`. Dig is `orion/dig/with_you.py` and the want guards in `orion/dig/wants.py`.

## Schema / bus / API changes

- Added: tables `orion_with_you`, `orion_with_you_event`; schemas `OrionWithYouV1`, `OrionWithYouEventV1`, `WithYouOpenV1`, `WithYouReplyV1`, `WithYouDecisionV1`; Hub routes under `/api/with-you`; kind `with_you_ask`
- Removed: none
- Renamed: none
- Behavior changed: Hub chat shows one red pin when an ask is waiting
- Compatibility notes: no new bus channel. Readers of `TemporalSourceKind` must know `with_you_ask` before the first write.

## Env/config changes

- Added keys: `ORION_WITH_YOU_ENABLED` (default true) on Hub and governor
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub orion-harness-governor`, and `--check` exits 0 after commit
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> pytest orion/dig/tests orion/with_you/tests orion/temporal_self/tests/test_with_you_ask_source.py orion/temporal_self/tests/test_now.py tests/test_orion_readonly_with_you_grant_sql.py tests/test_agents_wiki.py
1418 passed, 5 skipped (working tree before the next merge of origin/main)

Hub with-you tests after the merge, including PG on throwaway 55435:
36 passed, 1 skipped (browser smoke skipped in the primary venv; the eval below ran with Playwright)

Consult PG job tests including with-you store:
23 passed

PYTHONPATH=<worktree> pytest orion/temporal_self/tests
650 passed
temporal evals: arc precision PASS, play cue PASS

PYTHONPATH=<worktree> pytest orion/understanding orion/expecting ...
620 passed

PYTHONPATH=<worktree> pytest services/orion-durable-runs/tests
2101 passed, 776 skipped

sql-writer unit (grammar, db, writer tests, act ledger):
1904 passed, 660 skipped

explorer service tests: 15 passed, 194 skipped (needs explorer Postgres)
explorer planted eval: PASS

sky_trail + physiology + body_atlas + integration rung + explorer rules + prime + mindloop + dig-kit extras:
2853 passed, 9 skipped
held-turn + agency: 87 passed
orion-thought cue tests: 101 passed
Hub turn-trace + ws frames + role-teach: 111 passed
Hub full suite from repo root:
1 failed, 8162 passed, 1079 skipped
The fail is test_pdf_fills_fields_and_saves_nothing: 422, ModuleNotFoundError for pypdfium2 in the primary venv. Unrelated to this change.

Focused after the last review fixes:
orion/dig/tests/test_with_you.py + orion/with_you/tests/test_store.py: 40 passed
Hub routes + JS: 19 passed

CI on PR #6143 then failed two jobs. `dig want <id>` reads `orion_with_you`, and those Postgres fixtures had not applied that migration. Prime's catch-up backlog SQL also missed kind `with_you_ask`. After those fixtures and the SQL were updated:
ORION_TEST_PG_URI=throwaway pytest services/orion-sql-writer/tests/test_orion_want_pg.py
4 passed
ORION_ADMISSION_TEST_DSN=throwaway pytest the seven durable-runs tests that failed
7 passed
same DSN, blast radius: need_reach, need_refusal, whole_life, experience_graph, want_with_you_guard, catchup
68 passed
```

## Evals run

```text
/home/athena/.venvs/rmp-portal/bin/python services/orion-hub/evals/with_you_pin_browser.py
PASS pin visible, red (rgb(196, 30, 58)), Reply/Yes/No, consult brief stays amber, Reply opens a box, Yes posts a yes

physiology_state_skill_eval: PASS
agency_episode_eval: 10/10
body atlas organ structure evals: PASS
node --test services/orion-hub/static/js/inner-sky-core.test.js: 22 pass
```

## Docker/build/smoke checks

```text
check_integration_seam.py --require-base OK (3 new exemptions a reviewer reads)
check_rhythm_registry.py OK
check_env_template_parity.py PASS
sync_local_env_from_example.py --check exits 0
check_async_routes_not_blocking.py OK
check_postgres_table_writers.py --require-base OK
check_migration_required_by.py --base origin/main OK
check_settings_defaults.py orion-hub --example-drift OK
check_inner_state_registry.py OK
check_definition_drift.py --gate PASS
check_cortex_routing.py --require-base OK
check_host_reach.py --require-base OK
```

## Review findings fixed

- Finding: after No, the same want could be opened again through a project
  - Fix: Hub copies `from_want_id`; a different `--want` does not skip that want
  - Evidence: `test_after_no_the_same_want_through_a_project_is_refused`, `test_a_project_keeps_its_own_want_when_another_want_is_named`
- Finding: switch off let `want met` through while the ask still waited
  - Fix: dig refuses met/drop/change while a waiting ask exists, switch on or off
  - Evidence: `test_switch_off_still_refuses_met_while_the_ask_waits`, `test_switch_off_lets_met_through_after_withdraw`
- Finding: `dig want <id>` never named the ask
  - Fix: show reads `orion_with_you` for that want and prints `dig with-you <id>`
  - Evidence: `test_show_names_the_waiting_with_you_ask`
- Finding: want write tests called live Hub
  - Fix: `orion/dig/tests/conftest.py` stubs no waiting ask unless a test replaces Hub
  - Evidence: `test_want_met_does_not_depend_on_live_hub`
- Finding: a fake `--want` could be stored
  - Fix: Hub loads want events; an empty list refuses the open
  - Evidence: `test_a_named_want_with_no_events_is_refused`
- Finding: a fenced turn still marked untold events told
  - Fix: mark told only when `open_say_act`
  - Evidence: `test_a_fenced_turn_does_not_see_or_use_up_the_untold_block`
- Finding: a with-you act closed with `ran=False` and never published
  - Fix: close with produced=True; publish `[opened, closed]`
  - Evidence: `test_open_files_a_produced_with_you_act`
- Finding: `dig with-you reply` could write Juniper's words
  - Fix: refuse; she answers on the Hub card
  - Evidence: `test_reply_is_refused_because_the_words_are_junipers`
- Finding: the always-on brief did not name `ref with-you`
  - Fix: brief line names it; `MAX_BRIEF_CHARS` is the line length
  - Evidence: `test_the_always_on_brief_names_with_you`
- Finding: the 7-day pin clock was not checked when an ask opened or closed
  - Fix: open ticks before the new row; decide and withdraw tick after close
  - Evidence: `test_open_moves_a_seven_day_pin_even_if_the_minute_tick_has_not`, `test_withdraw_marks_a_seven_day_pin_stale_even_if_the_minute_tick_has_not`
- Finding: a malformed ask id reached SQL
  - Fix: dig refuses anything that is not `with_` plus 12 hex
  - Evidence: `test_a_malformed_ask_id_is_refused_before_sql`
- Finding: a withdraw that was nested under the reply refusal never ran
  - Fix: restore the withdraw and show paths; add a withdraw test
  - Evidence: `test_withdraw_posts_hub_with_the_turn_id`
- Finding: CI failed because `dig want <id>` read `orion_with_you` on Postgres fixtures that never created it, and Prime's catch-up backlog SQL omitted `with_you_ask`
  - Fix: apply `manual_migration_orion_with_you_v1.sql` in those want Postgres fixtures; add `with_you_ask` to `scripts/analysis/prime_catchup_backlog.sql`
  - Evidence: sql-writer want PG 4 passed; the seven durable-runs failures 7 passed; blast radius 68 passed
- Finding: Orion round 1: a withdraw event stored the turn id in `words`, and pin-lost / pin-stale events had no words
  - Fix: withdraw writes no words; pin-lost and pin-stale write a plain line
  - Evidence: `test_withdraw_event_does_not_put_the_turn_id_in_the_words_slot`, `test_pin_lost_and_pin_stale_events_have_readable_words`
- Finding: Orion round 1: the minute tick rewrote every event row
  - Fix: persist inserts new events and updates only `told_at` / `told_corr`; a no-op tick leaves event `xmin` unchanged
  - Evidence: `test_a_minute_tick_does_not_rewrite_unchanged_event_rows`; throwaway 55435 after the merge: 1 event load 2.0 ms / tick 2.0 ms; 101 events 3.7 / 2.8; 1001 events 45.0 / 13.3. The load is still the whole table.
- Finding: Orion round 1: Hub turn tests stubbed both with-you functions
  - Fix: `test_with_you_turn_real.py` runs `situation_with_with_you` and `mark_told_after_reply`, including a full `execute_unified_turn`
  - Evidence: real-turn tests passed
- Finding: a look-back turn is unfenced, so it could be shown the untold block and mark those events told
  - Fix: look-back skips inject and persists with `open_say_act` false
  - Evidence: `test_a_look_back_turn_does_not_see_or_use_up_the_untold_block`, `test_a_look_back_full_turn_leaves_the_real_untold_events`
- Finding: later untold acts reprinted her Reply through a `reply_text` fallback, and a wordless withdraw reused the ask words on the now label
  - Fix: prompt and `with_you_ask` use the event's own `words` only
  - Evidence: `test_a_later_event_does_not_reprint_her_reply_as_its_words`, `test_a_withdrawn_event_with_no_words_does_not_reuse_the_ask`
- Finding: the pin UI could not answer a waiting ask that did not hold the pin
  - Fix: every waiting ask gets Reply / Yes / No; if no row holds the pin, the first waiting ask is shown with buttons
  - Evidence: `test_an_unpinned_waiting_ask_can_still_be_answered`, `test_waiting_asks_with_no_pin_held_still_paint_a_card_with_buttons`
- Finding: Hub could store a reply and die before `told_at`, and recovery never marked those events
  - Fix: inject keeps the shown ids on the chat-turn fact; recovery and a retry that finds the reply already stored mark those ids
  - Evidence: `test_recovery_after_a_stored_reply_marks_the_shown_events_told`; skipping the recovery mark made that test fail
- Finding: the minute-tick xmin test ran insert and tick in one uncommitted transaction, so xmin could not change
  - Fix: the test commits between insert and tick
  - Evidence: rewriting every event on persist made the test fail; persist skip restored

Review also asked to add `ORION_WITH_YOU_ENABLED` to `.agents/wiki/config.md`. That page names how env sync works. It does not list service keys. The key is in Hub and governor `.env_example`. Left.

## Restart required

```bash
# After Juniper merges and says yes to deploy: rebuild Hub and durable-runs, apply the migration and grants. Not done in this session.
```

No restart in this session.

## Risks / concerns

- Severity: medium
- Concern: live pin, answer, and `dig with-you` are UNVERIFIED until deploy, migration, and grants
- Mitigation: additive migration; Hub refuses open when the tables cannot be read; want writes fail open if Hub is down, and dig prints `WITH_YOU_UNCHECKED`. That line is not stored on the want event.
- Chat organ does not read the now. A chat turn hears the answer from the untold prompt block. Other now-readers can see `with_you_ask` after durable-runs rebuilds. Curiosity and play hold that kind. Prime catch-up holds it until orion-mind sends `knows=with_you_ask`.
- A chat-born No does not bind the next chat turn. The design named that limit. `dig with-you open` prints the noes that stand.
- Merge order: origin/main is at `09165ece2a` (PR #6142). This branch still has to merge that main. Help and the always-on brief both grew on main (`page` / `pages`, play rooms, guarded pages). After the merge the brief must keep both the with-you pointer and the guarded-page pointer, and the measured lengths must be raised. Open PRs that still share files include PR #6142 now on main, PR #6134, and draft PR #6036.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6143
