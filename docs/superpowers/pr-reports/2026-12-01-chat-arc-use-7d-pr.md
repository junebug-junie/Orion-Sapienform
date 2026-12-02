## Summary

- The chat stance's arc cites now become Orion's experience use. When a stance decision's day cue showed arcs, orion-thought posts the shown arc ids and the arc ids the citation gate kept to a new durable-runs route, `POST /temporal-self/arcs/use`.
- The route stores one closed `experience_shown` row per decision (the experiences behind the shown arcs, `advances_cursor=false`) and one `experience_use` row per experience behind a cited arc, at most 12 per decision, round robin across cited arcs, newest first. `citing_ref` is `thought_decision:<corr>|arc:<id>`.
- New schemas `ArcCitesV1`, `ArcUseResultV1`, `ARC_USE_MAX_EVENTS=12`, registered. Pure `arc_events`, `record_arc_use`, `arc_shown_id` in `orion/temporal_self/now.py`, sharing `record_use`'s check (`record_use` behavior unchanged).
- `TEMPORAL_SELF_ARC_USE_ENABLED=true` (flag ON). The `chat` exemption reason in `organs.yaml` is rewritten as the spec says. The coverage report gains a "via arc" line and stops counting arc reads as now reads.
- `orion/temporal_self/evals/run_arc_use_replay.py` implements the spec's fixed step-3 replay rule (live mode) and a pre-deploy simulation mode.
- Design doc: Juniper's answers of 2026-12-01 recorded (defaults accepted). Not built here: the weight switch, the sql-writer kill, the freeze.

Part of #3429. Fixes #4191 (an empty now read counted only as empty in the coverage report; deferred from #4092 until this PR rewrote NOW_READS_SQL).

## Outcome moved

Before: chat wrote 0 `experience_use` rows, so the new "was this used?" measure missed the one decision site the old measure (`act_downstream_use`) sees. Painting, retro leisure and dream lost their use credit in the new table.

After: the read-only replay of the 2026-11-16 week (simulated from current arcs, like the old measure) gives A = 53, B = 53, overlap 53, Jaccard 1.00 at cap 12; painting 17/17, retro leisure 6/6, dream 2/2. Cap 6 gives Jaccard 0.89 (6 chat replies lost), cap 3 gives 0.72 (15 lost), matching the spec's table. The live effect is UNVERIFIED until deploy (#4093).

## Current architecture

- orion-thought `run_stance_react` fetched the day frame, showed up to 7 arcs, and `gate_day_citations` kept only shown arc cites in `thought_decision.day_citations.cited_valid`. Nothing wrote them anywhere else.
- `experience_use` / `experience_shown` were written only by `GET /temporal-self/now` + `POST /temporal-self/now/use` (max 3 cites per read). Chat had `reads_now: null` and an exemption.
- `act_downstream_use` (sql-writer loop) was the only place chat arc cites counted, read by body economy weight (a).

## Architecture touched

- orion-durable-runs: new HTTP route and two store methods (`ExperienceStore.arc_evidence`, `record_arc_use`). Prime hunger's surprise query ignores arc-expanded uses.
- orion-thought: background, bounded post after the stance pipeline.
- Shared: `orion/schemas/temporal_self.py`, `orion/schemas/registry.py`, `orion/temporal_self/now.py`, `orion/integration/coverage.py`, `config/integration/organs.yaml`.
- No bus channel. No table or migration.

## Files changed

- `orion/schemas/temporal_self.py`: `ArcCitesV1` (chat only, run ref must start `thought_decision:`, cited arcs must be shown), `ArcUseResultV1`, `ARC_USE_MAX_EVENTS`.
- `orion/schemas/registry.py`: registers both models.
- `orion/temporal_self/now.py`: `arc_events`, `record_arc_use`, `arc_shown_id`; `record_use` split into `_check_cites` (same rule).
- `services/orion-durable-runs/app/main.py`: `POST /temporal-self/arcs/use` (404 when `TEMPORAL_SELF_NOW_ENABLED=false`, 422 on a cited arc not shown).
- `services/orion-durable-runs/app/temporal_self_store.py`: arc evidence read (exact `source_table:source_ref` match), one-transaction shown-row insert + uses + close, statement timeout; hunger surprise query ignores `|arc:` uses.
- `services/orion-thought/app/temporal_self_cue.py`: `post_arc_use` (3 s bound, never raises), `schedule_arc_use` (background task).
- `services/orion-thought/app/bus_listener.py`: calls `schedule_arc_use` after `apply_stance_react_pipeline`.
- `services/orion-thought/app/settings.py`, `.env_example`: `TEMPORAL_SELF_ARC_USE_ENABLED=true`.
- `config/integration/organs.yaml`: `chat.exempt_read` reason rewritten.
- `orion/integration/coverage.py`, `scripts/report_integration_coverage.py`: `VIA_ARC_SQL`, `ARC_READS_SQL`, "via arc" line; `NOW_READS_SQL` leaves out chat arc reads.
- `orion/temporal_self/evals/run_arc_use_replay.py`: step-3 replay (live / simulate).
- Tests: `orion/temporal_self/tests/test_arc_use.py`, `services/orion-durable-runs/tests/test_arc_use_route.py`, `services/orion-durable-runs/tests/test_arc_use_postgres.py`, `services/orion-thought/tests/test_stance_arc_use.py`, `tests/test_report_integration_coverage.py`.
- Docs: the design doc (answers line, behavior notes), both service READMEs.

## Schema / bus / API changes

- Added: `POST /temporal-self/arcs/use` (`ArcCitesV1` -> `ArcUseResultV1`), HTTP only.
- Removed: none.
- Renamed: none.
- Behavior changed: `experience_use` gains `citing_organ='chat'` rows; `experience_shown` gains closed chat rows (~1,400/week). Coverage report and dig organs page: chat arc reads are not counted as now reads. Prime hunger: an arc-expanded use does not mark a surprise as attended.
- Compatibility notes: no migration. orion-durable-runs must deploy before (or with) orion-thought; until then the post gets 404/405 and logs `arc_use_failed`, never touching the turn.

## Env/config changes

- Added keys: `TEMPORAL_SELF_ARC_USE_ENABLED=true` (orion-thought).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (orion-thought).
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-thought`: `+TEMPORAL_SELF_ARC_USE_ENABLED='true'`. Diverged list: empty.
- skipped keys requiring operator action: none.

## Tests run

```text
orion/temporal_self/tests (incl. new test_arc_use.py): 379+ passed
services/orion-durable-runs/tests with an isolated throwaway Postgres (ORION_ADMISSION_TEST_DSN): 1281 passed, 1 skipped
services/orion-thought/tests: 639 passed, 31 skipped
tests/test_report_integration_coverage.py, test_check_integration_seam.py, test_check_service_env_compose_parity.py,
  test_env_key_single_source.py, test_organ_names_partition.py, test_agent_contract_docs.py,
  test_report_dead_env_keys.py, orion/dig/tests/test_organs.py, orion/integration: 143 passed, 1 skipped
scripts/check_integration_seam.py: OK (1 changed exemption: organs.chat.exempt_read)
scripts/check_env_template_parity.py: PASS
scripts/check_env_key_single_source.py: OK
git diff --check: clean
Imported module paths confirmed under /mnt/scripts/Orion-Sapienform-chat-arc-use-7d (PYTHONPATH set to the worktree).
```

## Evals run

```text
Read-only against live Postgres (localhost:55432, SET TRANSACTION READ ONLY):
python orion/temporal_self/evals/run_arc_use_replay.py --week-start 2026-11-16 --mode simulate --cap 12
  A=53 B=53 overlap=53 Jaccard=1.00; painting 17/17, retro leisure 6/6, dream 2/2 -> PASS (rule 3 skipped in simulate)
  --cap 0 (none): Jaccard 1.00; --cap 6: 0.89 (6 hub.chat_reply lost); --cap 3: 0.72 (15 lost)
python orion/temporal_self/evals/run_arc_use_replay.py --week-start 2026-11-23 --mode live
  NOT_READY (no chat rows before deploy; windows still open) -- expected
python scripts/report_integration_coverage.py (live, read-only): runs; no via-arc line yet (no chat rows)
```

The spec's 2026-11-25 numbers were 51/51; today's 53/53 comes from the same week re-read after arcs were rewritten and the old loop recomputed. Same Jaccard, same cap curve.

## Docker/build/smoke checks

```text
No Docker build run. No deploy (task scope). Postgres SQL proven on an isolated throwaway postgres:16-alpine container
(test_arc_use_postgres.py, test_experience_now_postgres.py), removed after the run.
```

## Review findings fixed

Orion's second review (round 2), fixed in fdc63a230 and 4f2ae5475:

- Finding (q1): after the act_downstream_use kill, painting/dream/retro `output_used` bets could only expire unused (path (b) frozen, path (a) refuses arc cites). Fix: the kill is blocked on #4120 in the spec (decision 5), #4093's kill step and the `output_used.py` comment.
- Finding (q2a): the label map was a frozen code table and nothing re-checked live labels. Fix: the map moved into `config/integration/organs.yaml` (`stance_workflows` per organ, one owner per key); the coverage report now shows stance decisions per organ vs arc reads stored, MISSING? per organ, and the decisions the route would refuse (no label, unmapped label). Evidence: `test_stance_line_splits_by_organ_lists_refusals_and_flags_a_silent_organ`; live run lists 0 unmapped labels and 6 no-label decisions in 24 h.
- Finding (q2b): `arc_shown_id` hashed organ + run ref, so a re-attributed workflow could double a decision. Fix: keyed on the run ref alone.
- Finding (q2c): only chat's entry described the arc path. Fix: every organ with `stance_workflows` carries a comment saying its turns' arc cites are its uses.
- Review subagent on fdc63a230: no material issues; fixed the unindexed stored check (bounded by shown_at), unmapped labels grouped by family, README wording.
- Rebased on origin/main (hunger SQL conflict resolved keeping the arc rule; its Postgres test updated to the new surprisal bar).

Orion's first review (thread b1a6864bc5a8, 9 questions), fixed in 49a14316f and the commit after it:

- Finding (q6, material): the stance runs on every unified turn. Live week 2026-11-24..12-01: 1,677 stance decisions, 263 of them Hub chat; the rest readings (714), curiosity runs (326), PR field notes (149) and others. Filing every arc cite as `chat` would credit chat with other organs' reading.
  - Fix: Hub sets `StanceReactRequestV1.turn_workflow` (the harness workflow label); orion-thought forwards it; the route files cites under `stance_reader_organ(turn_workflow)` and refuses unknown labels. No label: no post.
  - Evidence: `test_every_live_turn_workflow_maps_to_its_own_registered_organ` (every live label), `test_cites_are_filed_under_the_turns_own_organ`, `tests/test_stance_turn_workflow.py`.
- Finding (q2): output_used path (a) would grade arc-spread cites. Live: 0 output_used acts ever; replay of the 2026-11-16 week: 0 painting/dream/retro acts would flip; 7 chat-reply hits were all already used via path (b).
  - Fix: path (a) ignores `|arc:` cites, same rule as Prime hunger (#4120).
  - Evidence: `services/orion-sql-writer/tests/test_output_used_acts_integration.py::test_an_arc_spread_cite_is_not_a_use` on Postgres; it fails with the clause removed.
- Finding (q3): readers branch on citing_ref / run ref strings. Fix: `ARC_RUN_REF_PREFIX` / `ARC_CITE_MARK` constants and a test pinning every SQL that uses them. Column question moved to #4120.
- Finding (q4): over-cap drops visible only in logs. Fix: the coverage report counts arc reads that reached 12 uses per organ. Measured: 6 of 156 citing decisions over cap; dropped events older; 0 used acts lost.
- Finding (q5): empty-shell rows. Fix: shown arcs with no experience write nothing (`stored=false`). Evidence: `test_shown_arcs_with_no_experience_write_nothing`.
- Finding (q7): the exemption hid the Prime-block gap. Fix: the reason names it as an open gap; #4121 opened.
- Finding (q8): an arc use is not proof the reply used each experience. Fix: caveat on `ArcUseResultV1`, the coverage via-arc line, and the dig organs page ("via arc:<id>").
- Finding (q9): a failing post looked like a quiet week. Fix: the coverage report prints stance decisions vs arc reads stored and flags `BROKEN?` when citing decisions stored nothing.
- Finding (q1): simulate is not live. Fix: #4093 now blocks the weight switch until a `--mode live` replay passes; the 11-to-29-day retention window is written in the spec, #4093 and the replay script.
- Second review subagent (on 49a14316f): no material issues. Fixed: spec question 1 and the weight table now say weight (a) counts own-organ arc uses (retro leisure, dream); `BROKEN?` only when a citing decision stored nothing; "reached the 12-use cap" wording; explicit `curiosity_outreach` row.

First-round review (before Orion):

- Finding: chat's ~1,400 weekly arc reads would show as "now reads, cited nothing" in the coverage report and the dig organs page, which Orion reads about itself.
  - Fix: `NOW_READS_SQL` leaves out chat rows whose run ref starts `thought_decision:`; `ArcCitesV1` now requires that prefix; arc reads get their own count on the "via arc" line (`ARC_READS_SQL`).
  - Evidence: `test_arc_use_store_on_postgres` runs both SQLs on Postgres: now reads `{"prime": 1}`, arc reads `{"chat": (1, 0)}`.
- Finding: Prime hunger hides any surprise with any `experience_use` row, so a coarse arc cite (up to 12 events) would hide surprises the stance never looked at.
  - Fix: `HUNGER_SURPRISES_SQL` ignores uses whose `citing_ref` holds `|arc:`. Documented in the spec.
  - Evidence: `test_a_chat_arc_cite_does_not_hide_a_surprise_from_prime_hunger` (Postgres): the surprise stays after a chat arc use and goes after a direct reverie cite.
- Finding: the replay crashed with `--cap` above 12 (the result model caps uses at 12).
  - Fix: `simulate_uses` uses `arc_events` + the shared cite check directly; `--cap 0` means no cap.
  - Evidence: `test_simulate_uses_runs_the_routes_code_with_the_cap`; live `--cap 0` run above.
- Finding: the write transaction had no statement timeout.
  - Fix: `SET LOCAL statement_timeout` first in `record_arc_use`.
  - Evidence: Postgres test passes with it.
- Finding (own testing): a 422 from the model validator crashed JSON encoding.
  - Fix: `exc.errors(include_context=False)`.
  - Evidence: `test_refusals_and_the_flag`.
- Finding (minor, kept): the fixed rule's B - A branch can never fail in live mode, and an event behind a shown but uncited arc reads as unexplained. Kept as the spec wrote it; stated in the script's docstring.
- Finding (minor, no change): the post can name a decision that is later not persisted. The uses stay truthful (the model saw and cited the arcs).
- Nit fixed: replay skips act rows with a NULL start or window end.
- Finding (CI, Static repo gates + contracts-and-lifecycle): `test_every_unresolved_candidate_is_declared` failed: `ArcCitesV1` is read by durable-runs with no writer code can see.
  - Fix: declared in `orion/schema_skew_discovery.py` `DECLARED_WRITERS` (None: orion-thought sends plain JSON), same as `ExperienceCitesV1`.
  - Evidence: `tests/scripts/test_schema_skew_discovery.py`: 18 passed.

## Restart required

```bash
# After merge, from the clean primary main checkout synced with origin/main. Order: durable-runs, Hub, thought.
scripts/safe_docker_build.sh orion-durable-runs up -d
scripts/safe_docker_build.sh orion-hub up -d
scripts/safe_docker_build.sh orion-thought up -d
```

## Risks / concerns

- Severity: low
  - Concern: live path UNVERIFIED. No chat row exists until both services are redeployed and Juniper chats.
  - Mitigation: #4093 (verify-live) holds the two checks: rows the first chat day, then the step-3 replay on the first full week. Weight (a) does not switch until it passes.
- Severity: low
  - Concern: `orion/grammar/output_used.py` path (a) now also closes `output_used` acts (painting, dream) through chat arc uses. Same credit path (b) already gives through `act_downstream_use`.
  - Mitigation: none needed; intended.
- Severity: low
  - Concern: the arc evidence read matches refs by a hash join over `temporal_self_event` (~80k rows, 86 ms live EXPLAIN). It runs in the background, off the turn.
  - Mitigation: 3 s client bound, 30 s server statement timeout. Add an index on `(source_table, source_ref)` if it grows.
- Severity: low
  - Concern: merge order. Open drafts touch the same files: #4090 (orion-thought settings, .env_example, temporal_self_cue.py, README, organs.yaml), #4092 (organs.yaml, durable-runs README), #4087 (registry.py).
  - Mitigation: whichever merges second rebases; the overlaps are additive blocks.
- Issues opened: #4093 (verify-live, patch 7d live proof + step-3 replay; now gates the weight switch on a live pass), #4094 (design, widen weight (a) to reading and Prime: Juniper's answer 4), #4121 (follow-up, Prime block now lines stored nowhere). Commented on #4120 (arc exclusion in both readers; column vs string markers).
- Issues closed: none. Part of #3429 (stays open for the weight switch and the kill).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4097

🤖 Generated with [Claude Code](https://claude.com/claude-code)
