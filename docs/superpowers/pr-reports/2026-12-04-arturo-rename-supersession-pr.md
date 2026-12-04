## Summary

- Chose `supersedes_memory_id` through `apply_link`, relation `update`. The four 2026-11-08 Arturo events stay events. Each successor says el Coco, formerly Arturo. The old row is retired, not deleted.
- The 2026-11-27 rename row stays active. It is the record that the two names are one dog. It is not the single pointer for all four events.
- Live apply on conjourney wrote the four update links. A second dry-run proposed nothing.
- `page:juniper` inputs no longer hold Arturo as a living second dog. Three re-fold dry-runs still copied version 16's "also have a dog" clause. That prose was not stored. Follow-up is issue #4428.

## Outcome moved

Recall and the page fold no longer read the four adoption-day Arturo sentences as current. Past-tense reads can still reach them (`invalid_reason=update`, `invalid_at` 2026-11-26 21:33 UTC). The stored page is still version 16, which says two dogs.

## Current architecture

`apply_link` in `orion/memory/episode/supersede.py` marks an old episode row `superseded`, sets `invalid_at` / `invalidated_by` / `invalid_reason`, and points the new row's `supersedes_memory_id` at the old one. Live recall uses `EPISODE_SQL` in `orion/memory/lived_memory.py`, which drops a row another active row supersedes. `page:juniper` reads only active rows (`orion/memory/pages/juniper.py`). The generic pass in `scripts/memory_supersede_pass.py` is model-classified and will not retire a follow-up. Nothing scheduled had linked the Arturo rename to the four older events. Evidence: `docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`.

## Architecture touched

- Writer: `apply_link` (same marks as every other supersede, including `invalid_*`).
- Operator script: `scripts/arturo_rename_supersede.py` plans the four known rows, prints before/after, then applies with `--yes`.
- Consumer unchanged: lived-memory SQL and the page SQL already skip superseded rows.
- No new column, no `person.role=pet`, no bus or schema change.

## Files changed

- `orion/memory/episode/rename_alias.py`: former-name wording and the four-row plan.
- `orion/memory/episode/supersede.py`: `apply_link` may retire a follow-up only when the operator names that purpose. Confirmed rows and Orion's views stay blocked.
- `scripts/arturo_rename_supersede.py`: dry-run, apply, audit.
- `orion/memory/episode/tests/test_rename_alias.py`: event kept, follow-up gate, fold inputs are not two living names.
- `docs/superpowers/pr-reports/2026-12-04-arturo-rename-supersession-pr.md`: this report.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: an operator can pass `allow_purposes=("follow_up",)` to `apply_link`. The classifier and `scripts/memory_supersede_pass.py` do not.
- Compatibility notes: existing links are unchanged. Undo is the generic pass undo command below.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run (no env change).
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/memory/episode/tests/test_rename_alias.py \
  orion/memory/episode/tests/test_supersede.py -q
68 passed
```

Live dry-run, then apply, then a second dry-run (`pending 0`, `already_linked 4`). Postgres audit is below.

## Evals run

```text
No eval harness for this script.
Three live page folds (dry-run only) are the fold evidence. They did not yield one-dog prose.
Follow-up: issue #4428.
```

## Docker/build/smoke checks

```text
No image rebuild. The apply used the worktree script against conjourney on localhost:55432.
Recall's serving SQL already excludes superseded rows. A live chat turn was not replayed (UNVERIFIED).
```

## Review findings fixed

- Finding: a follow-up is normally not supersedable, and one of the four events is a follow-up. Blank-skipping it would leave "Arturo" active in recall.
  - Fix: `row_supersede_blocked` allows purpose `follow_up` only when the caller passes it. `orion_view` and `confirmed` stay blocked. Unit test covers all three.
  - Evidence: `test_follow_up_stays_blocked_unless_the_operator_names_that_purpose`; live event on `e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01` has `operator_purpose=follow_up` and `relation=update`.
- Finding: one rename row cannot point at four events (`supersedes_memory_id` is one id).
  - Fix: four successor rows, each an update of one event. The rename row is left active.
  - Evidence: audit below. Successor statements still contain adopted / crate / naps / patrolled.

Reviewed in this session. No second reviewer was spawned.

## Restart required

```text
No restart required.
```

The four links are already applied. To fold the page later (do not store a draft that still says the household also has a dog):

```bash
curl -sS -X POST "http://127.0.0.1:8124/core-pages/juniper/fold?dry_run=true"
# only if that prose is one dog:
curl -sS -X POST "http://127.0.0.1:8124/core-pages/juniper/fold?dry_run=false"
```

Undo one pair:

```bash
.venv/bin/python scripts/memory_supersede_pass.py undo \
  --old <OLD_ID> --new <NEW_ID> --actor operator --note "put the Arturo wording back"
```

Re-run the pass (idempotent; a second dry-run already showed 0 pending):

```bash
.venv/bin/python scripts/arturo_rename_supersede.py dry-run --dir /tmp/arturo-rename-supersede
.venv/bin/python scripts/arturo_rename_supersede.py apply --yes \
  --pairs /tmp/arturo-rename-supersede/pairs.jsonl
.venv/bin/python scripts/arturo_rename_supersede.py audit
```

## Risks / concerns

- Severity: medium
- Concern: stored `page:juniper` is still version 16 (two dogs). Three dry-run folds on 2026-12-04 rewrote the name to el Coco (formerly Arturo Sol) and kept "though they also have a dog named el Coco". Attempt 2 would have passed the cite check. It was not published.
- Mitigation: issue #4428. Fold inputs are already one living name (`page_juniper_two_living_dogs False`).

- Severity: low
- Concern: a live hub turn after the apply was not replayed. Chat recall dropping the old rows is UNVERIFIED on a turn, verified in Postgres and by the serving SQL.
- Mitigation: `EPISODE_SQL` requires `status = active` and no active superseder. The four old rows are `superseded`.

## Dry-run before / after

Rename row kept active: `bf26841e-3208-5837-8459-00a849c4e6ad`. "Juniper told me that Arturo Sol and el Coco are the same dog, renamed the day after adoption."

| Event | Old id | Before | After |
|---|---|---|---|
| adoption | `ec39f0db-f7f7-50a5-be04-901c208900a6` | adopted a 3-year-old dog named Arturo Sol | named el Coco (formerly Arturo Sol); rescue clause kept |
| crate | `7247d2c9-2905-515d-8392-bf8496043208` | Arturo goes to the crate | el Coco (formerly Arturo) goes to the crate |
| nap | `71a74d69-4b27-5279-bf5f-9534286ed196` | sitting near Arturo while he naps | sitting near el Coco (formerly Arturo) while he naps |
| follow_up | `e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01` | if Arturo slept his first night or patrolled | if el Coco (formerly Arturo) slept his first night or patrolled |

## Postgres audit (after apply)

All four old rows: `status=superseded`, `invalid_reason=update`, `invalid_at=2026-11-26 21:33:00+00`, `invalidated_by` = the successor. Each successor is `active` and `supersedes_memory_id` points at its old row. Actor `memory.arturo_rename_alias`, path `operator`.

Page version 16, stored 2026-12-04 08:18 UTC, still says Arturo Sol and el Coco are two dogs. Fold dry-run (not stored), attempt 2, decision `would_write`: the adopted dog is "el Coco (formerly Arturo Sol)" and the sentence still says they also have a dog named el Coco.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4429
