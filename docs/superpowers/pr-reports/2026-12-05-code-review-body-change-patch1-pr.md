## Summary

- Patch 1 of the code-review body-change design (design PR #4446, epic issue #4463). After Orion answers a round-up on a pull request with a code diff, Hub peels the `body_change` fence and durable-runs writes one review brief.
- The brief lives in the dig ledger `pr_review_briefs.jsonl`. The same turn written twice stays one live brief. An answer Hub could not parse writes nothing.
- A new service directory is marked `atlas_gap`. That mark covers only that new part. An organ that belongs to neither the new part nor a touched service forces `impact` null.
- A brief with no impact is a code record. Reflection alone cannot be stored as Orion's words about a body change.
- Attention is not wired. Follow-up issue #4464 waits on a metric gate.
- No temporal event, day letter, or sky dossier in this patch.

## Outcome moved

A parsed review of a code diff can become one inspectable brief: which files the claim names, which organs the prompt showed, and whether Orion's words survived the check. A mismatch, a missing fence, or an unparsed reply does not become a claim that Orion noticed a body change.

## Current architecture

Orion already answered the body-change question on every pull request that carries a code diff. The answer stayed in the session thread. Nothing wrote a brief, a ledger line, or a SQL row. Field notes still start only after merge. They did not see the earlier review.

## Architecture touched

- Hub round-up: peel the fence before the no-questions check and the pull-request comment. After a parsed answer, store a pending SQL row and submit `pr.review_brief`.
- Durable-runs: `GET /body-map-preview/<pr>` builds the prompt-time map. The run appends the dig ledger and fills the SQL mirror. Hub does not import the body atlas.
- Dig: `review-briefs` and `review-brief` read the ledger.
- Memory owns the workflow in `config/integration/organs.yaml`. Patch 1 does not emit a temporal source. That is Patch 3.
- SQL table `body_change_review_event` is in the migration file. It is not applied on the live database.

## Files changed

- `orion/body_atlas/review_briefs.py`: ledger, fence checks, one live brief per turn.
- `orion/body_atlas/field_notes.py`: `atlas_gap` on a service group the atlas does not know.
- `orion/body_atlas/evals/run_review_brief_truth_eval.py`: planted truth cases, no network.
- `orion/session_threads/body_change_fence.py`: peel and parse. The opening comment no longer trips the ledger partition grep.
- `orion/session_threads/core.py`: peel before no-questions, question count, and the pull-request comment.
- `orion/dig/__main__.py` and `orion/dig/body_map.py`: list and open briefs; build the map the writer uses.
- `orion/schemas/pr_review_brief_run.py` and `orion/schemas/durable_run.py`: workflow `pr.review_brief`.
- `services/orion-hub/scripts/session_roundup_loop.py`: preview, pending row, submit after a parsed answer.
- `services/orion-durable-runs/app/pr_review_brief_*.py`: preview, graph, ledger write, SQL mirror.
- `services/orion-sql-db/manual_migration_body_change_review_event_v1.sql`: the table. Not applied live.
- `config/integration/organs.yaml`: memory owns `pr.review_brief`.
- `services/orion-hub/static/catalog/orion-abilities.json`: catalog entries for the two dig commands.
- Tests under body atlas, dig, durable-runs, Hub, and `tests/test_organ_names_partition.py`.

## Schema / bus / API changes

- Added: `PrReviewBriefRunBriefV1`; `DurableWorkflowV1` value `pr.review_brief`; registry name `PrReviewBriefRunBriefV1`.
- Added: HTTP `GET /body-map-preview/{pr_number}` on durable-runs.
- Added: dig ledger line `body_change_review_brief.v1` (a file, not a bus schema). `BodyMapEntryV1.atlas_gap`.
- Added: Postgres table `body_change_review_event` (migration file only).
- Removed: none.
- Renamed: none.
- Behavior changed: a round-up answer with one closed `body_change` fence is peeled before Hub decides no-questions or posts the comment. The comment does not contain the fence.
- Compatibility notes: `pr.review_brief` is additive on a strict workflow enum. Deploy the state consumers (sql-writer, Hub, actions, cortex-orch) before durable-runs submits the first run, or an old validator drops the run's state rows. Same order as `pr.field_note`.

## Env/config changes

- Added keys (durable-runs): `BODY_CHANGE_REVIEW_BRIEF_ENABLED`, `BODY_CHANGE_REVIEW_NOT_BEFORE`, `BODY_CHANGE_REVIEW_LEDGER_DIR`, `ORION_DIG_NOW_ROOT_HOST`, `ORION_DIG_NOW_ROOT`.
- Added keys (Hub): `BODY_CHANGE_REVIEW_BRIEF_ENABLED`.
- `BODY_CHANGE_REVIEW_BRIEF_ENABLED` now defaults to false in both services (code, compose fallback, `.env_example`). It stays off until the migration is applied and one live round shows the preview log, one written brief, and one dig line.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, both services.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --check`: ok for this HEAD (6 keys this branch added or changed, in 2 services).
- skipped keys requiring operator action: none for this patch.

## Tests run

```text
PYTHONPATH=<worktree> /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/body_atlas/tests/test_review_briefs.py \
  orion/dig/tests/test_review_brief_cmd.py \
  tests/test_organ_names_partition.py -q
# 41 passed

cd services/orion-durable-runs && PYTHONPATH=<worktree> \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_pr_review_brief_graph.py \
  tests/test_pr_review_brief_ledger.py \
  tests/test_pr_review_brief_preview.py -q
# 11 passed
# (cwd is the service: those tests import app.*)

cd services/orion-hub && PYTHONPATH=<worktree> \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_session_threads_core.py -q
# 121 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py
# check_integration_seam: OK (17 organs; 52 families, 20 workflows, 1 intention adapters, 36 source kinds covered)

python3 scripts/sync_local_env_from_example.py --check
# ok for this HEAD
```

One command from the repo root cannot collect the durable-runs files: pytest then imports them as `tests.*` and hits the repo `tests` package. CI runs that suite from `services/orion-durable-runs`.

## Evals run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python orion/body_atlas/evals/run_review_brief_truth_eval.py
# PASS (exit 0)
# pr_diff refs 3/3, review_answer 1/1
# atlas_gap new service kept; narrow atlas_gap + hub + foreign organ → impact null
# organ mismatch → impact null; reflection-only refused
# unparsed → no ledger line; double write → one live brief
# code-only impact null judged as a code record
```

`python` is not on PATH here. The project venv interpreter ran the eval.

## Docker/build/smoke checks

```text
Not built. Not deployed. Migration not applied on the live database.
Hub SQL upsert and the durable-runs submit path are unit-tested. Live submit is UNVERIFIED.
Durable-runs organ ids from the live atlas / Falkor are UNVERIFIED.
```

## Review findings fixed

- Finding: the ledger partition grep treated the fence module's docstring as a reader, because the comment contained `body_atlas.review_briefs`.
  - Fix: the comment now says "the brief module" and does not contain that search string.
  - Evidence: `tests/test_organ_names_partition.py` passed (41 passed in that pytest run).

- Finding: a reply that was only a parsed `body_change` fence became an empty asked turn and could post an empty pull-request comment.
  - Fix: after the peel, no public words and a parsed fence is `NO QUESTIONS`, and the fence is kept. A fence that did not parse, with no other words, is unparsed, so Hub does not post it and does not call it `NO QUESTIONS`.
  - Evidence: `test_a_body_change_fence_only_reply_is_no_questions_and_keeps_the_fence` and `test_a_bad_body_change_fence_alone_is_not_no_questions`.

- Finding: a closing note still submitted a review brief. Decision 12 allows at most one brief per question round, three at most. The closing note is after those rounds.
  - Fix: when the answer is a closing note, Hub drops the pending row and does not submit `pr.review_brief`.
  - Evidence: `test_a_closing_note_submits_no_review_brief`.

- Finding: a write that refused after the pending SQL row was loaded left that row pending.
  - Fix: `mark_failed` sets `status` to `failed` on a pending row. The graph calls it after a loaded row fails (denylist miss, validate refuse, and the other failures). `disabled` and `before_cutoff` do not.
  - Evidence: `test_a_denylist_miss_marks_the_pending_row_failed` and `test_a_skip_does_not_mark_the_row_failed`.

- Finding: two fences, or a fence that never closed, could leave fence text in the pull-request comment. Peel still treats that as no brief.
  - Fix: the comment path strips every `body_change` fence, including an unclosed one. Peel is unchanged.
  - Evidence: `test_a_comment_drops_a_second_body_change_fence_and_an_unclosed_one`.

## Restart required

```bash
# From the clean primary main checkout, after merge. Do not run from this worktree.
# Apply the migration first (the deploy wrapper refuses `up` while it is unapplied,
# and prints this command). Post-pull may apply it when the statements stay additive.
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_body_change_review_event_v1.sql

# State consumers of the new workflow value before durable-runs submits a run:
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-actions up -d --build
scripts/safe_docker_build.sh orion-cortex-orch up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: high
- Concern: migration `manual_migration_body_change_review_event_v1.sql` is not applied live. Hub upsert and durable-runs completion writes need that table.
- Mitigation: the flag defaults to false, so a deploy does not write the table. Do not set it true until the migration is applied. The wrapper refuses `up` while the migration is missing. An empty or missing file list is not stored as `[]` and is not a `claims_refused` brief. The writer fetches, and a still-empty list fails the row as `prompt_files_empty`.

- Severity: high
- Concern: Hub SQL upsert and the live durable-runs submit are UNVERIFIED. Tests use fakes.
- Mitigation: after deploy, one real round-up on a diff PR should show one pending row, then one live dig brief. Tracked in verify-live issue #4494. Until that happens, say UNVERIFIED.

Issues opened: epic #4463, attention follow-up #4464, verify-live #4494.

- Severity: high
- Concern: durable-runs organ ids from the live atlas and Falkor are UNVERIFIED. The preview and the write-time map were not run against the live body.
- Mitigation: `GET /body-map-preview/<pr>` on a known service PR after deploy. Compare organ ids to the atlas. A miss becomes `atlas_gap` or `fence_organs_rejected`, not a silent organ.

- Severity: low
- Concern: attention is out of this patch (follow-up issue #4464). A body-touching merge does not raise salience.
- Mitigation: intentional. Do not wire attention until the metric gate in that issue passes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4495
