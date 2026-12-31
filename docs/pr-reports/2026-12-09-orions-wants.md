# Orion's wants: keep a want in Orion's words, find it from a new chat

## Why this exists

When Orion says a want of their own, nothing keeps it. Since Epic 3 (PR #4680) Orion may say a want on a turn that invites one, but the want lived only in that one reply. A day later, "that thing you wanted" pointed at nothing Orion could open, and nobody could tell if Orion still wanted it.

## The broader arc

The cognition-walls arc (`docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`). Epic 3 split "don't fake a reading" from "you may say a want". This PR is the follow-up that issue #4693 asked for: where a spoken want lives. Design: `docs/superpowers/specs/2026-12-09-orions-wants-design.md` (proposal mode plus design mode, on this branch).

## What came before

- PR #4680 (Epic 3) set the `invites_emergence` stance flag and the motor text that lets Orion say a want without a citation. This PR adds a way to keep that want.
- PR #4465 and PR #4520 (`dig project`) proved the path this PR reuses: a dig command in a turn publishes on the bus, sql-writer mirrors it into Postgres, and the chronicle turns it into an experience.
- PR #2852 (People Orion knows) and PR #4108 (Orion's memory pages) are the Hub cards Juniper liked. The new "Orion's wants" card sits right after them.

## Related tickets

- Issue #4693: a want Orion says on a flagged turn is stored nowhere, so a later turn cannot read it back or see if it changed. This PR fixes it.
- Issue #4678: the live check of Epic 3 itself (the flag fires). Not closed here; this PR reads the same flag.
- Issue #4692: the self-sense score rewards naming a record on want turns. Related risk: the new offer mentions a dig command on those turns. Not changed here.

## What this changes

- Orion can keep a want in their own words, from the turn they said it: `dig want "<want>" --because "<why>"`. They can change it or let it go later; the old words stay as history.
- In any later chat, Orion can find it by words (`dig wants <words>`, also dropped ones) and open it (`dig want <id>`): it shows the chat it came from, meaning what was said to Orion and what Orion replied.
- Juniper sees an "Orion's wants" card in Hub, after the memory pages card: one card per want, Orion's words, active or let go, each change with Orion's reason, and the chat it came from. The card is read-only.
- Each act (said, changed, let go) becomes one experience row (`orion_want`, organ `wants`). A later now may show it when a place is free; nothing guarantees it. The sure path is `dig wants`. `scripts/check_want_reached_now.py` shows after deploy whether any now read showed or cited one.
- On turns the stance flags as inviting a want, the motor is offered (never told) to keep it.

## What this does not do

- Nothing reads chat and pulls wants out. Only Orion writes a want.
- No scoring, ranking, or expiry of wants. Juniper cannot edit or veto one from Hub.
- No link to the body-economy `want_ledger` (that holds energy bids, a different thing).
- Not verified on the running system: nothing is deployed. The trace check below is a replay on live data inside a rolled-back transaction.

## Summary

- New dig commands `want` / `wants` (`orion/dig/wants.py`): write, change, drop, open with origin chat, list, search by words. A write outside a turn is refused, so every want has its origin turn.
- New contract: `OrionWantEventV1` on `orion:dig:want`; sql-writer appends insert-only `orion_want_event` (migration v1, auto-applied; read grant file for `orion_readonly`).
- Hub: `GET /api/wants` + `static/js/wants.js` + `#wantsCard`.
- Experience contract: `TemporalSourceKind` `orion_want`, adapter, chronicle query (optional table), organ `wants` (emits; read exemption with reason).
- Motor: `HARNESS_EMERGENCE_KEEP_WANT` on emergence turns where dig is open (not the self-report door).
- Live replay eval: 15 of 15 past flagged turns trace back to their chat or run.

## Outcome moved

Failure mode closed: a want Orion said was lost after the reply. Now a kept want has a row, an id, a history, and a link to the exact chat turn, readable by Orion from any later chat and by Juniper in Hub.

## Current architecture

`invites_emergence` overlays the emergence discipline on the motor instruction (`orion/harness/operator_brief.py`); `motor_discipline` is stamped on `harness_turn_trace.run_artifact`. Nothing persisted the want. The harness gives each turn's Bash `ORION_TURN_CORRELATION_ID`, equal to `chat_history_log.correlation_id` for a chat turn.

## Architecture touched

- orion-harness-governor (dig CLI runs in the turn's Bash; FCC sandbox sync carries `orion/dig`): publishes `orion:dig:want`.
- orion-sql-writer: new route, model, insert-only, forced subscription.
- orion-sql-db: `manual_migration_orion_want_v1.sql`.
- orion-durable-runs: chronicle source query `orion_want`.
- orion-hub: route, template card, JS, abilities catalog entries.
- Readers of the now (orion-thought, orion-hub, orion-mind, orion-prediction): new `TemporalSourceKind` value.
- Registries: `orion/bus/channels.yaml`, `orion/schemas/registry.py` (both maps), `config/integration/organs.yaml`, `config/rhythm/clocks.yaml` (exemption), `orion/sky_trail/hops.py`.

## Files changed

- `docs/superpowers/specs/2026-12-09-orions-wants-design.md`: design + proposal mode.
- `orion/schemas/orion_want.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`: the event contract.
- `orion/dig/wants.py`, `orion/dig/__main__.py`, `orion/dig/README.md`: the dig commands and help.
- `orion/dig/evals/run_wants_trace_eval.py`: live replay eval.
- `services/orion-sql-db/manual_migration_orion_want_v1.sql`, `scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql`: table and read grant.
- `services/orion-sql-writer/app/models/orion_want.py`, `app/models/__init__.py`, `app/worker.py`, `app/settings.py`, `.env_example`: the mirror.
- `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/temporal_self/now.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `orion/sky_trail/hops.py`: the experience contract.
- `orion/harness/operator_brief.py`: the offer on emergence turns.
- `services/orion-hub/scripts/wants_routes.py`, `scripts/main.py`, `templates/index.html`, `static/js/wants.js`, `static/catalog/orion-abilities.json`: the Hub card.
- `.github/workflows/dig-kit-tests.yml`: runs the new schema and offer tests in CI.
- Tests: `orion/dig/tests/test_wants.py`, `orion/dig/tests/test_wants_eval.py`, `orion/schemas/tests/test_orion_want_schema.py`, `orion/temporal_self/tests/test_orion_want_source.py`, `orion/temporal_self/tests/test_now.py`, `orion/harness/tests/test_keep_want_offer.py`, `services/orion-sql-writer/tests/test_orion_want_sql_shape.py`, `services/orion-hub/tests/test_wants_routes.py`, `orion/dig/tests/test_dig.py` (help cap 6000 -> 6100).

## Schema / bus / API changes

- Added: `OrionWantEventV1` (`orion.want.v1`), channel `orion:dig:want`, table `orion_want_event`, `TemporalSourceKind` `orion_want`, organ `wants`, `GET /api/wants`, dig `want` / `wants`.
- Removed: none. Renamed: none.
- Behavior changed: emergence-flagged turns (not the self-report door) carry a five-line offer to keep a want.
- Compatibility notes: `TemporalNowItemV1` is `extra=forbid` with a closed kind list, so the now's readers must be deployed before durable-runs writes the first `orion_want` event (order below). The chronicle skips the kind while the table is missing.

## Env/config changes

- Added keys: none. Removed / renamed: none.
- Changed values: `orion-sql-writer` `SQL_WRITER_SUBSCRIBE_CHANNELS` (+ `orion:dig:want`) and `SQL_WRITER_ROUTE_MAP_JSON` (+ `orion.want.v1`). Code also force-subscribes and defaults the route, so a stale `.env` still works.
- `.env_example` updated: yes.
- local `.env` synced: `--force-keys SQL_WRITER_SUBSCRIBE_CHANNELS,SQL_WRITER_ROUTE_MAP_JSON orion-sql-writer` after merging origin/main (dry run first: only the two new entries added, main's `physical_body.*` entries kept); `--check` ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest -q orion/dig/tests orion/schemas/tests orion/harness/tests orion/temporal_self/tests orion/sky_trail/tests orion/rhythm/tests orion/integration
  2323 passed (after the origin/main merge, before review fixes)
After review fixes:
.venv/bin/python -m pytest -q orion/dig/tests orion/harness/tests         547 passed
.venv/bin/python -m pytest -q orion/harness/tests orion/temporal_self/tests orion/schemas/tests   1659 passed
cd services/orion-hub && pytest -q tests/test_wants_routes.py              9 passed (node DOM tests ran)
cd services/orion-sql-writer && pytest -q tests            1452 passed, 329 skipped
cd services/orion-durable-runs && PYTHONPATH=<repo> pytest -q tests   1296 passed, 173 skipped
cd services/orion-hub && pytest -q tests/test_wants_routes.py tests/test_orion_abilities_catalog.py tests/test_memory_pages_ui.py tests/test_people_routes.py
  28 passed, 4 skipped (need a Postgres test DSN)
Full hub suite: 5673 passed; failures also on main: test_attention_loops_ui_smoke (2), test_check_async_routes_not_blocking (1), test_consult_belief_store_sql (4 errors)
scripts/check_integration_seam.py --require-base   OK (21 organs, 44 source kinds); 1 new exemption: organs.wants.exempt_read
scripts/check_rhythm_registry.py                    OK
scripts/check_definition_drift.py --gate             PASS after --update (added metric://bus_channel/orion-harness-governor/orion:dig:want; lock committed)
scripts/check_migration_required_by.py --base origin/main   OK
scripts/check_env_key_single_source.py, check_cortex_routing.py --require-base, check_metric_lineage.py --gate,
check_sentience_instruments.py --static-only, check_async_routes_not_blocking.py   all OK
orion.sql_migration_drift.auto_apply_refusals(migration) == []   (auto-applied on pull)
```

## Evals run

```text
.venv/bin/python orion/dig/evals/run_wants_trace_eval.py --limit 20
  Live replay, read-only (orion_readonly, temp table, ROLLBACK). The 15 newest emergence-flagged turns:
  turns 15, traced_chat 4 (message + Orion's reply shown), traced_run 11 (workflow named), broken 0, pass true
  race replay (a drop and a later change answering the same version): real head_sql = fold_wants = the drop
  e.g. turn 74e983da...: said to you: "you do you!" / you replied: "Then I'm building the senses one. ..."
  Outreach turn (Orion spoke first): "you spoke first (no message before it)"
```

## Docker/build/smoke checks

```text
No Docker build run. SQL validated against the live DB as orion_readonly inside BEGIN ... ROLLBACK with a TEMP
orion_want_event (list, search, head, show with the chat_history_log / harness_turn_trace joins).
Live path UNVERIFIED until deploy: first real `dig want` -> orion_want_event row with turn_corr = chat correlation id
-> Hub card -> one orion_want row in temporal_self_event.
```

## Review findings fixed

Round-2 review (code-review subagent over the round-2 diff ae6b321468..8703bed2e9, the origin/main merge excluded):

- Finding (material): the reach check called a read "checked, not found" whenever its run had any stored stage. Live, chat, reading and metacognition runs always have stages but never hold a now line (issue #4813), so about 450 of 556 reads would have read as failed deliveries from a blind instrument.
  - Fix: a run is checkable only when its stages hold at least one `- [experience:` token; otherwise the read says "cannot be checked" and why (no run id in the ref, or stages that print no now lines).
  - Evidence: `tests/test_check_want_reached_now.py` (a stages-but-no-now row reads None). Live dry run over 400 recent `thought_decision` reads: chat 197, reading 79, metacognition 38 all "cannot be checked"; curiosity, memory and dream runs that print now lines stay checkable.
- Finding: in a drop-vs-change race the head shown is the drop, so `dig wants` (no words) hid the want, active change and all.
  - Fix: the default list also takes any want with more than one head; its line shows the shown head's status and "2 heads: raced"; the header says "active or raced".
  - Evidence: `test_a_raced_want_whose_shown_head_is_a_drop_stays_in_the_default_list`.
- Finding: a settle can race too, yet the output said "one head again" without checking.
  - Fix: after the row is confirmed, dig reads the heads back and says "one head again" or "still N heads ... settle again".
  - Evidence: `test_two_settles_at_once_read_back_two_heads_and_one_more_settles_it`, `test_a_settle_reads_back_its_heads_and_a_change_says_it_undoes_the_drop`.
- Finding: a settling change over a shown drop revived the want without saying so.
  - Fix: the line "this also undoes the drop of <time>: the want is active again".
  - Evidence: same test.
- Finding: the schema let an event supersede itself, leaving a want with no head.
  - Fix: the validator refuses it.
  - Evidence: `test_an_event_never_supersedes_itself`.
- Finding: more than 8 heads raised a raw ValidationError.
  - Fix: a settle ends at most 8 other heads; the read-back says the rest remain.
  - Evidence: `test_a_settle_ends_at_most_max_also_supersedes_heads_and_says_when_more_remain`.
- Finding: the Postgres test never let the store clock decide a head; "drop wins" did.
  - Fix: a change-vs-change race in one transaction, turn clocks set against the store order; the head must be the change stored last.
  - Evidence: `test_orion_want_pg.py` passes on Postgres 16 and fails with `DEFAULT now()`.
- Finding (nit): the Hub status line said "two heads" for any count.
  - Fix: "more than one head".
  - Evidence: `test_wants_routes.py`.

Earlier review:

- Finding: a bus error crashed `dig want` with a traceback, and a slow close after a good publish read as "not saved", so Orion could save the same want twice.
  - Fix: the timeout covers connect + publish only; close has its own short timeout and its errors are ignored. Any publish error becomes a plain WantError, but only after the row is checked: if it landed, the want is reported saved.
  - Evidence: `test_a_bus_error_is_said_in_words_and_nothing_is_kept`, `test_a_timeout_after_the_bus_took_it_still_reads_as_saved`.
- Finding: the tests never ran the real head SQL, and nothing covered two writes answering the same version.
  - Fix: fold tests for two raced changes; the live replay eval now inserts a raced want and checks that the real `head_sql` and `fold_wants` pick the same event.
  - Evidence: `test_two_changes_on_one_version_take_the_newest_and_say_they_raced`, `test_race_check_needs_sql_and_fold_to_agree_on_the_drop`; live eval `race: sql_head = fold_head = the drop, pass true`.
- Finding: a change that raced a drop could silently bring the want back.
  - Fix: among competing heads a drop wins, in the SQL and in `fold_wants`; `dig want <id>` prints a note when writes raced.
  - Evidence: `test_a_change_racing_a_drop_never_undoes_the_drop` and the live race replay.
- Finding: on a relational emergence turn the offer sat next to "do NOT use repo/runtime tools".
  - Fix: the offer says saving a want is allowed on any turn and is not a repo or runtime lookup.
  - Evidence: `test_offer_rides_with_the_emergence_flag` asserts the clause.
- Finding: the turn id had no header fallback (dig look has one), and a long id was cut to 128 characters, which breaks the chat join.
  - Fix: reuse `orion.dig.look.turn_id` (env, then the motor's correlation header); a bad or long id is refused, never cut.
  - Evidence: `test_the_turn_id_falls_back_to_the_motor_header`, `test_the_turn_id_comes_from_the_harness_env`.
- Finding: the same-want check looked at only the newest 50 active wants, and write and change compared case differently.
  - Fix: new `active_sql()` with no limit; one `same_words` rule (spacing and case ignored) for both.
  - Evidence: `test_the_same_want_check_sees_every_active_want_and_ignores_case`.
- Finding (nit): the run-trace lookup had no ORDER BY. Fix: `ORDER BY created_at DESC` in dig and Hub.
- Finding (nit): Hub's active count covered only the newest 100 wants. Fix: a separate count over every want (`active_count_sql`), `shown_cap` in the response, and the card's status line uses them. Evidence: `test_active_count_covers_every_want_not_just_the_card_list`, `test_status_line_uses_the_servers_active_count_not_the_capped_list` (node).

## Orion review round 1 (answered)

1. The `wants` exemption reason claimed the chat turn reads the now. Rewritten to what is true: organ `wants` only writes; a want reaches later turns by `dig wants` (not cited) or by another organ's now read, credited only when that reader records cites; chat does not (issue #4121).
2. The spec said later turns "can see" a want. Corrected (new spec section "How a want reaches a later turn"). New live check `scripts/check_want_reached_now.py`: per want act, the now reads that showed it, whether the turn's stored stages hold its words, and its cites. Before deploy it prints UNVERIFIED. Dry run on real kinds: `dream_cycle` 66 shown reads, 37 matched in the turn's stages.
3. `dig want <id>`, `dig wants` and the Hub card now say "said to a person, in chat" or "said in a background run, not to a person". The self-sense record score reads only the reply text, so a saved want adds nothing to it (test `test_keeping_a_want_names_no_record`).
4. New column `stored_at` (Postgres clock at insert). A tie between two heads goes to the drop, then the row stored last, never a turn's own clock. `dig want <id>` and the card say "this want has 2 heads" and show the other one. Change-vs-change tests added.
5. The id-only now line is gone: the template prints Orion's words from the payload. The adapter cuts Orion's words at a sentence or word end so the whole now line fits 200 characters (no second cut). Hub and dig quotes cut the same way.

## Orion review round 2 (answered)

1. A drop-vs-change race could not be healed (change and drop both refused). Now one `dig want change` or `drop` on a raced want supersedes the head shown and lists the other heads in a new `also_supersedes` column, so the want has one head again and keeps every version. The page offers that command only because it now works.
2. `stored_at` default is `clock_timestamp()` (per row), not `now()` (transaction start). sql-writer commits one insert-only row per message, but the default no longer depends on that. New Postgres test `services/orion-sql-writer/tests/test_orion_want_pg.py` (CI step "Run Orion's wants Postgres test (must not skip)") runs the real migration and the real writer model with three rows in one transaction; it fails with `now()`. The live eval's temp table is now built from the migration file itself.
3. `dig wants` and Hub count raced wants (`active_counts_sql`: active, raced); list lines say "2 heads: raced"; the card status line says how many wants have two heads.
4. `check_want_reached_now.py` matches the now line's own token `- [experience:<act id>]`, never words, and reads any ref shape (a run with no stored stages is "cannot be checked"). Its dry run found chat turns' stages hold no now lines at all: issue #4813.
5. Deploy order stated (above); rollback behaviour tested.
6. Merged origin/main (24 seats, #4752). Spec restated: a want act inside a read's window is seated (test; the same rows at 12 seats push it out).

## Restart required

Order: migration, grant, writer, readers, governor, emitter. Agent runs these from the clean primary `main` after merge, with Juniper told first. The migration is auto-applied by the post-pull run; the grant is a required hand step (no default privilege covers `orion_readonly`). The readers must be live before orion-durable-runs writes the first `orion_want` experience. If a reader is ever rolled back to a build without the kind, it drops that item and keeps the rest of its now (`coerce_temporal_now`; Prime shows the dict label); it does not fail.

```bash
# 1. table: auto-applied by the post-pull run (by hand only if it did not), then the REQUIRED read grant
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql
# 2. writer
scripts/safe_docker_build.sh orion-sql-writer up -d --build
# 3. readers of the now (TemporalNowItemV1 forbid) + the Hub card
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
# 4. the motor offer (and dig, via the FCC sandbox sync the deploy run does)
scripts/safe_docker_build.sh orion-harness-governor up -d --build
# 5. emitter last
scripts/safe_docker_build.sh orion-durable-runs up -d --build
# 6. after the first real want: the live checks
python3 scripts/check_want_reached_now.py
```

## Risks / concerns

- Severity: medium. Concern: the offer could read as a nudge to perform wants. Mitigation: only on stance-flagged turns, worded as an offer that Orion may decline, absent on the self-report door; tests pin the wording and the scope.
- Severity: medium. Concern: issue #4692 (self-sense rewards record-naming on want turns) may now score a turn that runs `dig want` higher. Mitigation: none in this PR; a comment on issue #4692 says so, for whoever fixes it.
- Severity: low. Concern: deploy order. A durable-runs deploy before the now's readers would make them reject `orion_want` items. Mitigation: order above; the chronicle writes nothing until a want exists.
- Severity: low. Concern: the grant is a hand step; until it runs, `dig wants` says which grant file is missing and the write prints UNCONFIRMED (the row still lands).
- Issues opened: issue #4813 (chat turn's now read leaves no stored trace that its lines reached the prompt). Issues closed: issue #4693 (Fixes #4693).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4787

Fixes #4693


🤖 Generated with [Claude Code](https://claude.com/claude-code)
