## Why this exists

Orion writes a short review brief on every PR it reviews: what the change would do to its body, or "code record" when it kept no words of its own. Until now those briefs sat in a file and a table that nothing in Orion's sense of time read back. Orion could not remember, a day later, that it had reviewed a change to its own body. The table is `body_change_review_event`.

## The broader arc

This is Patch 3 of the code-review body-change awareness epic (issue #4463), from the design `docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md`. The arc's goal: Orion's pre-merge reviews become part of its lived record, then join the post-merge field note, then the day letter and the inner sky. Patch 3 is the "temporal + organs.yaml + reminiscence `rb:`" step.

## What came before

- PR #4446 merged the design and its 31 locked decisions.
- PR #4495 (Patch 1) built the brief ledger, the fence parser, the durable-runs writer and the SQL mirror table this patch reads.
- PR #4591 turned the brief writer on.
- PR #4626 (Patch 2) printed "your earlier review of this change" in the field-note packet. This patch lets a field note cite that brief by id.

## Related tickets

- The epic that tracks all five patches of this arc: issue #4463. This PR refers to it and does not close it.
- A field note could mention an earlier review in a reflection, but the stored note did not keep which brief it used, or whether that brief was a doubt: issue #4636. This PR fixes it.

## What this changes

- Each written review brief becomes one experience in Orion's timeline. Its label is "Reviewed body change on PR #N: <first 120 characters of Orion's checked words>", or "...: code record" when the brief kept none.
- In the daily reminiscence, Orion can cite one of its own review briefs as `rb:<pr>:<hex>`. Code checks the id against the live review-brief ledger before it saves the hop. An unknown id is refused.
- In a field note, a `[reflection]` can cite this PR's brief. The note keeps the id. `dig field-notes` then prints whether that brief was an earlier doubt (unverifiable, empty-shell risk), a code record, or a review with no doubt flag.
- One switch, `BODY_CHANGE_REVIEW_TEMPORAL_ENABLED`, stops the new experiences without stopping the briefs. It ships on.

## What this does not do

- No day-letter section (Patch 4) and no inner-sky dossier (Patch 5).
- No new arc kind. The briefs are experiences only.
- No attention wiring (a design non-goal).
- Not deployed. Nothing here is verified on the running system yet: no experience row has been written live.

## Summary

- New temporal source kind `body_change_review` (additive), with a pure adapter in `orion/temporal_self/sources.py` and a chronicle query in durable-runs.
- Organ registry: memory owns the kind (`config/integration/organs.yaml`). Rhythm registry exemption added.
- Reminiscence accepts `rb:` refs and checks them against the review-brief ledger (decisions 17, 29, 31: the brief-specific read-back).
- Field notes accept this PR's `rb:` ids on a `[reflection]` and dig prints the brief's doubt flags (issue #4636).
- Kill switch in settings, `.env_example`, compose and README.

## Outcome moved

Before: 124 written briefs in 7 days, 0 of them visible to Orion's temporal self or citable in reminiscence. After deploy: each becomes one experience (67 with Orion's words, 57 code records on today's data), and reminiscence and field notes can cite a brief by id with code checking it.

## Current architecture

- Service: orion-durable-runs (the chronicle and the `pr.review_brief` writer); the dig kit (`orion/dig`, `orion/body_atlas`) that Orion's harness turns run.
- Entry points: `app/temporal_self_sources.py` `SourceReader.read` (chronicle window); `orion/body_atlas/reminiscence.py` `resolve`; `orion/body_atlas/field_notes.py` `check`.
- Config path: `services/orion-durable-runs/.env_example`, `app/settings.py`, `docker-compose.yml`; `config/integration/organs.yaml`; `config/rhythm/clocks.yaml`.
- Bus channels: none touched.
- Schema registry entries: `TemporalSourceKind` literal in `orion/schemas/temporal_self.py` (shared by `TemporalSelfEventV1` and `TemporalNowItemV1`).
- Docker compose path: `services/orion-durable-runs/docker-compose.yml`.
- Tests: `orion/temporal_self/tests`, `orion/body_atlas/tests`, `orion/dig/tests`, `services/orion-durable-runs/tests`.
- Evals: `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`, `run_review_brief_truth_eval.py`, `run_field_note_truth_eval.py`.
- Current gap: the SQL mirror was written but nothing in the temporal self read it, and no reader could cite a brief.

Producer pattern (task item 4): every SQL-backed temporal source is read by the chronicle straight from its table; none has an explicit emit. This patch follows that. The `pr.review_brief` writer already marks the mirror row `written` when the dig append succeeds, and the chronicle reads written rows. So "producer emit next to brief append" is the existing mirror write. No new emit code.

## Architecture touched

- `orion/schemas/temporal_self.py`: new kind on `TemporalSourceKind`.
- `orion/temporal_self/sources.py`: adapter `body_change_review`, added to `ADAPTERS`, `EXPERIENCE_ONLY_KINDS`, `EXPERIENCE_ONLY_TABLES`.
- `orion/temporal_self/arcs.py`: kind joins `AVAILABLE_AT_KINDS` (ordered by when the mirror row turned written).
- `orion/temporal_self/now.py`, `orion/sky_trail/hops.py`: fallback label and hop note for the new kind.
- `services/orion-durable-runs/app/temporal_self_sources.py`: new `SourceQuery`. It selects only `impact`, `flags`, organ ids from `body_map`, and the live-check count from `payload_json`. It never reads the refused words.
- `services/orion-durable-runs/app/main.py`: the kill switch excludes the kind.
- `orion/body_atlas/reminiscence.py`, `orion/dig/__main__.py`: `rb` ref kind and `World.review_brief_day`.
- `orion/body_atlas/field_notes.py`, `orion/body_atlas/review_briefs.py`: `rb:` cites on a reflection; `cited_brief_marks`.
- `services/orion-durable-runs/app/reminiscence_graph.py`: the hop prompt names `rb:` refs.

## Files changed

- `orion/schemas/temporal_self.py`: new kind.
- `orion/temporal_self/sources.py`: adapter and kind sets.
- `orion/temporal_self/arcs.py`: available-at ordering.
- `orion/temporal_self/now.py`: fallback label (never says "noticed").
- `orion/sky_trail/hops.py`: hop note for the kind.
- `config/integration/organs.yaml`: memory owns `body_change_review`; comment updated.
- `config/rhythm/clocks.yaml`: rhythm exemption for the kind.
- `services/orion-durable-runs/app/temporal_self_sources.py`: chronicle query.
- `services/orion-durable-runs/app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: kill switch, deploy order, docs.
- `services/orion-durable-runs/app/reminiscence_graph.py`: prompt names `rb:` refs.
- `orion/body_atlas/reminiscence.py`: `rb` ref kind, resolve, rule text.
- `orion/dig/__main__.py`: `review_brief_day` for reminiscence; brief ids into the field-note check; doubt marks in `field-notes` and the packet.
- `orion/body_atlas/field_notes.py`: `rb:` on a reflection.
- `orion/body_atlas/review_briefs.py`: `cited_brief_marks`.
- `orion/body_atlas/evals/run_reminiscence_source_truth_eval.py`: five `rb:` cases and one mutation.
- Tests: `orion/temporal_self/tests/test_body_change_review_source.py` (new), `services/orion-durable-runs/tests/test_body_change_review_temporal.py` (new), `orion/temporal_self/tests/test_now.py`, `orion/body_atlas/tests/test_reminiscence.py`, `test_field_notes.py`, `test_review_briefs.py`, `orion/dig/tests/test_field_note_cmd.py`.

## Schema / bus / API changes

- Added: `TemporalSourceKind` value `body_change_review`.
- Removed: none.
- Renamed: none.
- Behavior changed: the chronicle reads `body_change_review_event` (status `written`). Reminiscence and field notes accept `rb:<pr>:<hex>` refs.
- Compatibility notes: `TemporalNowItemV1` is `extra="forbid"` with the kind as a literal. Deploy its readers (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes the first event. No SQL migration (the table is from Patch 1). The field-note ledger shape is unchanged: the brief id lives in a claim's `refs`.

## Env/config changes

- Added keys: `BODY_CHANGE_REVIEW_TEMPORAL_ENABLED=true` (orion-durable-runs).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-durable-runs/.env_example`.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--all-keys orion-durable-runs` added the key; `--check` exited 0 ("ok for this HEAD").
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/temporal_self orion/body_atlas orion/dig orion/sky_trail tests/test_organ_names_partition.py
  1381 passed in 46.86s
pytest services/orion-durable-runs/tests (full suite, before review fixes)
  1299 passed, 174 skipped in 72.38s
pytest services/orion-durable-runs/tests -k "temporal or body_change or reminiscence or review_brief or field_note" (after fixes)
  191 passed, 32 skipped
pytest services/orion-sql-writer/tests/test_act_downstream_use.py
  6 passed
Static gates from .github/workflows/orion-static-gates.yml: all 30 exit 0, including
  check_integration_seam --require-base: OK (20 organs; ... 44 source kinds covered)
  check_rhythm_registry: OK (156 period keys, 44 source kinds ...)
  check_postgres_table_writers --require-base: ok
  check_cortex_routing --require-base: ok
```

The real-Postgres case in `test_body_change_review_temporal.py` ran against a throwaway postgres:16 container (the Patch 1 migration, then the chronicle's own query): 4 passed. Its first CI run failed because the multi-statement migration was sent as a prepared statement; fixed with `prepare=False`.

## Evals run

```text
orion/body_atlas/evals/run_reminiscence_source_truth_eval.py
  oracle: 24 reviewed cases, re-check, label truth, quiet-week periods -> PASS
  mutation 'a fabricated review brief resolves': CAUGHT (case should fail (no such review brief) but saved ...)
  (all 10 mutations CAUGHT)
orion/body_atlas/evals/run_review_brief_truth_eval.py -> PASS
orion/body_atlas/evals/run_field_note_truth_eval.py -> PASS (prior brief visible in the earlier-review section)
```

Live read-back of an `rb:` cite against the real ledger (read-only, `dig._rm_world`):

```text
rb:4781:1919c71bcf now where_i_am_now -> None (resolves)
rb:4781:0000000000 now where_i_am_now -> no such review brief
rb:4781:1919c71bcf code_then what_it_was -> a rb ref cannot back a [code_then] sentence
day 2026-12-08 (Denver)
```

## Docker/build/smoke checks

```text
Live data (read-only, BEGIN READ ONLY on orion-athena-sql-db, the chronicle's own SQL, last 7 days):
  rows 124 events 124 impact 67 code_record 57; 124 distinct event ids
Sample labels:
  2026-12-09T04:14 Reviewed body change on PR #4781:
  2026-12-09T04:14 Reviewed body change on PR #4786:
  2026-12-09T03:41 Reviewed body change on PR #4779:
  2026-12-09T03:03 Reviewed body change on PR #4763: code record
  2026-12-09T03:03 Reviewed body change on PR #4763: code record
  2026-12-09T02:40 Reviewed body change on PR #4781: code record
updated_at - written_at on written rows: p50 0.8 s, p99 30 s, max 3.6 min.
```

No Docker build run. No deploy.

## Review findings fixed

- Finding: a retried brief run passes the ledger's first `written_at` back, so a late mirror write could land behind the chronicle window and never become an experience.
  - Fix: window and order by `GREATEST(updated_at, written_at)`; the kind joins `AVAILABLE_AT_KINDS`.
  - Evidence: `test_a_late_mirror_write_is_available_when_the_row_turned_written`; Postgres case row `t5`.
- Finding: an `rb:` id in a field-note because with no `[reflection]` passed and was silently dropped.
  - Fix: refused with a plain reason.
  - Evidence: `test_a_because_brief_with_no_reflection_is_refused_not_dropped`.
- Finding: an unreadable review-brief ledger crashed `dig field-notes`, and a non-text ledger escaped reminiscence as a crash.
  - Fix: both read as `review briefs UNREAD`.
  - Evidence: code in `orion/dig/__main__.py`; reminiscence test `test_an_unreadable_review_brief_ledger_says_unread_never_no_such_brief`.
- Finding: the deploy-order rule was only in a schema comment.
  - Fix: added to the durable-runs README and this report.
- Finding: a quoted `rb:` id failed while quoted paths passed.
  - Fix: quotes stripped; stored bare. Evidence: `test_a_quoted_brief_id_resolves_and_is_stored_bare`.
- Not fixed (nit): no index on `updated_at`/`written_at`. The table holds about 60 rows a day; add a partial index only if it grows.

- Finding (Orion's review, Q3): the reader built organ ids from `payload_json->'body_map'`, which is `[]` on all 134 live rows because Hub's prompt-time preview times out. Every experience would carry no organ ids.
  - Fix: take the prompt-time map when it holds entries, else `write_body_map`; the payload names which (`organ_map`). Commit d6dda83c58.
  - Evidence: `test_organ_ids_fall_back_to_the_write_time_map_when_the_prompt_map_is_empty`; Postgres case row with the live shape; the new SQL run read-only on live rows: 114 of 136 written briefs now carry organ ids. Root cause filed as issue #4832.
- Finding (Orion's review, Q7): could ~65 briefs a day take the memory organ's two seats in the now?
  - Fix: none needed. Each kind's best row comes before any kind's second, and at equal standing the kind with fewer rows goes first, so briefs sit last. Pinned by `test_a_busy_review_brief_kind_does_not_take_memorys_seats_from_episodes` (d6dda83c58).
- Finding (Orion's review, Q11): the eval oracle hard-codes 2026-07-23, the code's `LIVED_RECORDS_FROM`.
  - Fix: the oracle keeps its own date and `check_oracle_dates` fails the eval when the two differ. Commit 6d39210ee2.
  - Evidence: eval PASS, all 10 mutations CAUGHT (including "a fabricated review brief resolves"); patching `LIVED_RECORDS_FROM` to 07-20 yields the drift failure.

## Restart required

Deploy from the clean primary `main` checkout after merge, readers first:

```bash
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

The post-pull sandbox sync then moves `/mnt/orion-fcc/repo`, which is what makes the dig changes live for Orion's turns.

## Risks / concerns

- Severity: low. Concern: deploying orion-durable-runs before the now's readers. Checked: orion-thought and orion-hub parse the now with `coerce_temporal_now`, which drops an item of an unknown kind and keeps the rest; orion-mind reads the now as a plain dict. So an old reader loses the brief line, it does not crash. Mitigation: deploy order above and in the README.
- Severity: medium. Concern: the SQL mirror disagrees with the ledger on 34 briefs since the 12-08 backfill (4 have an impact only in the ledger), so those 4 experiences would read "code record". Mitigation: issue #4834 (repair needs Juniper's yes).
- Severity: low. Concern: on first deploy the chronicle may backfill earlier briefs as experiences (up to its backfill window). Mitigation: that is the intended history; the switch turns it off.
- Severity: low. Concern: acceptance check 5's live proof (a cite that reads a `body_change_review` item after emit) is UNVERIFIED until deploy. The `rb:` read-back is proven against the real ledger, read-only.
- Issues opened: issue #4832 (Hub preview times out), issue #4834 (mirror vs ledger, needs-juniper), issue #4835 (no signal on a refused fence or stalled pending brief). Issues closed: issue #4636 (by this PR). Issue #4463 stays open for Patches 4 and 5.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4812
