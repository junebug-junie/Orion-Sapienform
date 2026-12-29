## Summary

- Chose `supersedes_memory_id` through `apply_link`, relation `update`. The four 2026-11-08 [old name] events stay events. Each successor says [dog], formerly [old name]. The old row is retired, not deleted.
- The 2026-11-27 rename row stays active. It is the record that the two names are one dog. It is not the single pointer for all four events.
- Live apply on conjourney wrote the four update links. A second dry-run proposed nothing.
- `page:juniper` inputs no longer hold [old name] as a living second dog. Three re-fold dry-runs still copied version 16's "also have a dog" clause. That prose was not stored. Follow-up is issue #4428.

## Outcome moved

Recall no longer reads the four adoption-day [old name] sentences as the current wording. Each successor keeps that event's own `occurred_at` (2026-11-08), not the rename moment. The prior-name row stays reachable for a past-tense read until `invalid_at` 2026-11-26 21:33 UTC (`invalid_reason=update`). `due_after` on the follow-up stays 2026-11-08 16:00.

The page fold is not gated. `fold_inputs_two_dogs` only reports whether the fold's inputs still hold [old name] as a living name beside [dog]. Nothing in `orion/memory/pages/` calls it, so a producer never refuses a two-dog fold. It also does not catch a page that names [dog] twice: "formerly [old name]" is not a living name. The stored page is still version 16, which says two dogs. That prose is issue #4428.

## Current architecture

`apply_link` in `orion/memory/episode/supersede.py` marks an old episode row `superseded`, sets `invalid_at` / `invalidated_by` / `invalid_reason`, and points the new row's `supersedes_memory_id` at the old one. Live recall uses `EPISODE_SQL` in `orion/memory/lived_memory.py`, which drops a row another active row supersedes. `page:juniper` reads only active rows (`orion/memory/pages/juniper.py`). The generic pass in `scripts/memory_supersede_pass.py` is model-classified and will not retire a follow-up. Nothing scheduled had linked the [old name] rename to the four older events. Evidence: `docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`.

## Architecture touched

- Writer: `apply_link` (same marks as every other supersede, including `invalid_*`).
- Operator script: `scripts/arturo_rename_supersede.py` plans the four known rows, prints before/after, then applies with `--yes`.
- Consumer unchanged: lived-memory SQL and the page SQL already skip superseded rows.
- No new column, no `person.role=pet`, no bus or schema change.

## Files changed

- `orion/memory/episode/rename_alias.py`: former-name wording and the four-row plan.
- `orion/memory/episode/supersede.py`: `apply_link` may retire a follow-up only when the operator names that purpose. Confirmed rows and Orion's views stay blocked.
- `scripts/arturo_rename_supersede.py`: dry-run, apply, audit, and `repair-occurred-at`.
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
71 passed
```

Round 2 added `test_rename_apply_stages_the_rename_then_restores_the_event_time` in `orion/memory/episode/tests/test_supersede_pg.py`. It runs the script's stage, `apply_link`, and restore against a throwaway Postgres. One passed locally with `ORION_MEMORY_EPISODE_TEST_DATABASE_URL` pointed at the conjourney admin DSN (a database the test creates and drops). CI runs that file with its own Postgres.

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

- Finding: a follow-up is normally not supersedable, and one of the four events is a follow-up. Blank-skipping it would leave "[old name]" active in recall.
  - Fix: `row_supersede_blocked` allows purpose `follow_up` only when the caller passes it. `orion_view` and `confirmed` stay blocked. Unit test covers all three.
  - Evidence: `test_follow_up_stays_blocked_unless_the_operator_names_that_purpose`; live event on `e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01` has `operator_purpose=follow_up` and `relation=update`.
- Finding: one rename row cannot point at four events (`supersedes_memory_id` is one id).
  - Fix: four successor rows, each an update of one event. The rename row is left active.
  - Evidence: audit below. Successor statements still contain adopted / [place] / naps / patrolled.

Reviewed in this session. No second reviewer was spawned.

## Restart required

```text
No restart required.
```

The four links are already applied. To fold the page later (do not store a draft that still says the household also has a dog):

```bash
curl -sS -X POST "http://127.0.0.1:8124/core-pages/juniper/fold?dry_run=true"
# only if that prose is one dog:

Private details in this file are in brackets.
curl -sS -X POST "http://127.0.0.1:8124/core-pages/juniper/fold?dry_run=false"
```

Undo one pair:

```bash
.venv/bin/python scripts/memory_supersede_pass.py undo \
  --old <OLD_ID> --new <NEW_ID> --actor operator --note "put the [old name] wording back"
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
- Concern: stored `page:juniper` is still version 16 (two dogs). Three dry-run folds on 2026-12-04 rewrote the name to [dog] (formerly [old name]) and kept "though they also have a dog named [dog]". Attempt 2 would have passed the cite check. It was not published.
- Mitigation: issue #4428. It has to change the fold, not re-run it. The stored page is fed back in as "My current page. Rewrite it", so the two-dog sentence has its own carrier. The cite check lets "also have a dog named [dog]" pass. `fold_inputs_two_dogs` is report-only and would not refuse that sentence.

- Severity: low
- Concern: a past-tense read between the event and the rename now sees both the retired wording and the successor. At exactly 2026-11-26 21:33:00 UTC only the successors (and the rename row) qualify. One second earlier, both do, because the successor's `occurred_at` is the event and the old row's `invalid_at` is still the rename.
- Mitigation: live recall serves only the successor. The overlap is the cost of not dating the event on the rename day.

- Severity: low
- Concern: `POST /lived/know` on 2026-12-04 returned the adoption successor `daaa8510` dated 2026-11-08, plus the [place] and nap successors on that day. The retired ids were absent. The follow-up successor `feb2c363` was not in those 8 hits. A full Hub chat reply was not generated.
- Mitigation: none for the date. Recall is serving the repaired event time.

## Dry-run before / after

Rename row kept active: `bf26841e-3208-5837-8459-00a849c4e6ad`. "Juniper told me that [old name] and [dog] are the same dog, renamed the day after adoption."

| Event | Old id | Before | After |
|---|---|---|---|
| adoption | `ec39f0db-f7f7-50a5-be04-901c208900a6` | adopted a 3-year-old dog named [old name] | named [dog] (formerly [old name]); rescue clause kept |
| [place] | `7247d2c9-2905-515d-8392-bf8496043208` | [old name] goes to the [place] | [dog] (formerly [old name]) goes to the [place] |
| nap | `71a74d69-4b27-5279-bf5f-9534286ed196` | sitting near [old name] while he naps | sitting near [dog] (formerly [old name]) while he naps |
| follow_up | `e20ac4a5-2ee5-50a5-9d2a-c30fd12eeb01` | if [old name] slept his first night or patrolled | if [dog] (formerly [old name]) slept his first night or patrolled |

## Postgres audit (after apply)

All four old rows: `status=superseded`, `invalid_reason=update`, `invalid_at=2026-11-26 21:33:00+00`, `invalidated_by` = the successor. Each successor is `active` and `supersedes_memory_id` points at its old row. Actor `memory.arturo_rename_alias`, path `operator`.

Page version 16, stored 2026-12-04 08:18 UTC, still says [old name] and [dog] are two dogs. Fold dry-run (not stored), attempt 2, decision `would_write`: the adopted dog is "[dog] (formerly [old name])" and the sentence still says they also have a dog named [dog].

## Round 1 repair

Live `repair-occurred-at --yes` on 2026-12-04 put the four successors' `occurred_at` back to the event. `due_after` and the old rows' `invalid_at` were not written.

| Successor | Event time after repair | due_after | Old invalid_at |
|---|---|---|---|
| `daaa8510` adoption | 2026-11-08 03:57 UTC | empty | 2026-11-26 21:33 UTC |
| `93b48ee0` [place] | 2026-11-08 04:21 UTC | empty | 2026-11-26 21:33 UTC |
| `eaf45233` nap | 2026-11-08 03:57 UTC | empty | 2026-11-26 21:33 UTC |
| `feb2c363` follow-up | 2026-11-08 03:57 UTC | 2026-11-08 16:00 UTC | 2026-11-26 21:33 UTC |

Before, every successor `occurred_at` was 2026-11-26 21:33 UTC. Private before/after: `/tmp/arturo-occurred-at-repair/`. That repair is an in-place `UPDATE` of `occurred_at`. It writes no `episode_memory_event`. A dry-run after the name-as-word exemption no longer stops on `fff43ea0` ("the name [old name]"). `pending 0`, `already_linked 4`.

## Round 3

`fff43ea0` ("the name [old name]") is the word, so the dry-run stays idempotent (`pending 0`, exit 0, re-run 2026-12-04). `49a3fd94` said the dog "is no more, and he has been renamed." That read as a death. `restate-death --yes` on 2026-12-04 rewrote only that shape to "has been renamed" and left `confirmation_state` at `pending_confirmation`. A second dry-run updated 0 rows. It is not a new supersede. `apply_link` will not retire an open confirmation.

The window read still returns both wordings when the successor is dated on the event and the old row is still valid. That is the update contract: past-tense can still reach the prior name. Dropping the old row whenever the successor is also in the window would hide a real change that happened inside the window (the Fort Collins case in `test_an_update_ends_validity`). No third mechanism.

The nightly fold is not paused. Issue #4428 has the deadline: 2026-12-05 01:00 America/Denver. A veto row was not inserted. The two-dog clause shares a sentence with the adoption, so a veto drops that whole sentence if the night's rewrites fail. Juniper decides hold or veto.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4429
