# Orion project choice, part 2: build contract

Design: `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`, sections 1 to 3 and 6. Approval: issue #5273 (a draft pull request, no deploy). Slot limit: issue #4913. Written 2026-12-16 after reading the code at baa36da213. **No code is written yet.** Items marked (my reading) are not Juniper's decisions.

About 30 files. The wiki asks for a question about splitting past about 20, so it is built in two halves, as separate commits. Half A stands alone. Ask Juniper whether half B is a second pull request before opening one (a stacked pull request gets no CI).

## Facts that shape it

- A turn cannot write Postgres. `dig project` publishes on the bus and orion-sql-writer writes. Reads go through `orion_readonly`.
- Hub writes `orion_project_step` on its own asyncpg pool. It can insert the choice row the same way.
- `IntentionOrderV1.prime_act_id` and the carry brief's copy require at least 1 character. orion-durable-runs only echoes it (`harness_smoke_graph.py:160`, `admission_runtime.py:1952`).
- The id in the turn's Bash (`ORION_TURN_CORRELATION_ID`) comes from `harness_step_correlation_id(state, step_key)`. Do not assume it equals the order's `correlation_id`. So the prompt gives the choice id and every command in that turn can name it.
- `orion-sql-writer` `prepare_project_write` already clears the slot for any status that is not active, and gives a paused project a new slot when it becomes active again.
- `orion_project_row` writes every column on each merge. A new column must be carried by `cmd_close`, or a close blanks it.
- A wake code must be in the list at `orion/prime/wake.py:24`. Add `project_choice`.
- `ConcernEnd` has only settled, dropped, faded, lapsed, displaced. Use `displaced` with a note. Add no value.

## Half A: shelf, scope card, endings

1. **Schema** (`orion/schemas/orion_project.py`, both registries, checked with `resolve()`): `OrionProjectIdeaV1`, kind `orion.project.idea.v1`, channel `orion:dig:project_idea`: idea_id (`idea_<12 hex>`), title, why, from_want_id, written_corr, written_at, first_step, done_when, stop_when, needs_hecate (text; "no" is an answer), card_at, card_choice_id. `OrionProjectV1` gains optional idea_id, close_note, end_choice_id and opened_choice_id.
2. **Migration** `manual_migration_orion_project_v6.sql` (sorts after v5, must pass the auto-apply allowlist, REQUIRED-BY orion-sql-writer, orion-hub, orion-mind): tables `orion_project_idea` and `orion_project_choice`, nullable columns on `orion_project`. Grants go in a separate hand-applied file under `scripts/sql/`, marked as waiting for Juniper's yes.
3. **Commands**, in a new file `orion/dig/project_shelf.py` (`project.py` is already 1,704 lines): `project idea`, `project ideas`, `project scope <idea_id>` (writes the card; refuses an empty field), `project open --idea <idea_id>`, `project pause`, `project resume`, `project close <id> --as done|dropped --note`. A direct `open "<title>"` takes the same card flags and writes an idea row too, so every project names one.
   - Refuse a second idea with the same title (case and spaces folded) or the same want, and name the first. Check that `--from` exists in `orion_want_event`.
   - After publishing, wait for the row with `MIRROR_RETRY_AT_SEC` and print UNCONFIRMED when it does not land.
   - close_note is stored as `done: ...` or `dropped: ...`. No new status.
4. **sql-writer**: models, route map, subscribe channel, `.env_example`, worker row mapping.
5. **Reader for the card**: the step prompt shows done_when and stop_when for a project that has an idea (`project_step.py` `FETCH_SQL` and `adapt`). Otherwise nothing reads the card once a project starts.
6. **Registries**: `channels.yaml`, `organs.yaml` (exemption beside `orion:dig:project`), `postgres_table_writers.yaml`, `finding_bet.py` `INTENTION_LANE_TABLES` (both new tables), `metric_definitions.lock.json` (regenerate), `orion-abilities.json`, dig README and help.

## Half B: one slot, choosing turn, backstop

1. **One slot for projects.** `orion/prime/slots.py` `_group_full`: concerns whose event_ref starts with `project:` or `project_choice:` share a cap of 1. `_group_full` already guards `seat_or_wait` and `run_contest`. The promise path does not use it and does not need it.
   `project_concerns.py`: open a concern only when no group concern is held or waiting. The candidate that has gone longest without holding the slot wins; never held comes first, then oldest opened. Being held counts, even when Prime left it alone.
2. **State**, new Redis key `orion:prime:project_choice`, its own schema, loaded and saved like the day letter: last_held_at per ref, question_open_since, slot_opened_at, last free-slot count, open backstop run. Nothing is added to `orion:prime:intentions` records.
3. **The question is open** when a project slot is free, the shelf has an idea, and it is not quiet. Quiet: the newest choosing turn chose nothing less than 7 days ago, and no idea was written and no slot opened since. A failed read changes nothing and opens nothing.
   At most one choosing turn per UTC day, and a choice concern Prime dropped or let fade is not opened again the same UTC day (my reading; without it, a drop reopens on the next tick).
4. **Adapter** `intention_sources/project_choice.py`, source and event_ref prefix `project_choice`, route `notes_only`, quote_ref `orion_project_choice:<choice_id>`, choice_id `choice_<concern_id>`. Prompt: up to 20 ideas in full (longest since shown in full first), the rest by title, the wants behind them, active and paused projects, how past ones ended, and one line saying hecate sessions are not built yet. It must fit 20,000 characters: move ideas from full to title, never cut an idea short.
5. **Hub order**: insert the choice row (shown ids, started_by) before the submit, stamp ordered_at once the run is accepted, and mark it `not_run` on a refusal. A re-send updates the shown ids only while there is no answer.
6. **`project choose <choice_id>`** with one of `--start <idea>`, `--card <idea>`, `--end <project>`, `--nothing`, plus `--order` and `--reason`, and `--why-not-first` when the pick is not first. It checks facts only: the choice is open, every id was shown, the idea is still on the shelf, its card is complete, a slot is free. `--start` opens the project. The answer goes out on the bus and sql-writer updates the row only while it has no answer.
7. **Hub delivery** closes the row: started, card, ended, nothing, invalid or failed, and `changed`. `changed` is counted from idea and project rows that carry this choice id, never from the answer's words. The handback must not read a finished turn as a made thing when nothing changed.
8. **Backstop.** When the question has been open 7 days with no choosing turn, the tick orders one directly. Time counts from when the question opened, so after a quiet week Prime still gets 7 days to choose first (my reading). It opens no Prime act: use `prime_act_id = "backstop:<choice_id>"` (my reading; a Prime make act would add noise to the attention winner test). It ends any held choice concern first, and no choice concern opens while it runs. It asks Hub to deliver on any end, also a failed run, so the row is closed.
   Three backstop turns in a row with `changed` not true stop it until a new idea arrives. Any choosing turn that changed something sets the count to zero.
9. **Integration**: `organs.yaml` projects `intention_sources`, `IntentionSource` literal, `ADAPTERS`.

**Rollback risk to state in the pull request:** an older orion-mind cannot read an intention record whose source is `project_choice`. It would start with an empty list and save over the real one. Roll back orion-mind only when no such record is in `open` or `done`, or after removing it.

**Deploy order:** migration, orion-sql-writer, orion-durable-runs, orion-harness-governor, orion-hub, orion-mind last. Not approved.

## Tests that must exist

- Acceptance 3: a free slot and one idea open exactly one choice concern; no free slot or an empty shelf opens none.
- Acceptance 4: choosing nothing is quiet for 7 days; a new idea ends it; a slot opening ends it.
- Acceptance 5: the backstop fires at 7 days and not at 7 days minus one minute; it stops after 3 unchanged turns; a new idea restarts it.
- Issue #4913: two live projects over many ticks never hold two slots, and they take turns. A choice concern takes its turn too.
- The whole life, not set state by hand: concern, take-on, order, answer, delivery, row closed, next question.
- An order naming an id that was not shown is refused. A pick that is not first needs its reason. A turn that claims a change but left no row counts as unchanged.
- A real Postgres test for the migration and the inserts, beside `orion/dig/tests/test_project_step_pg.py`, wired in `orion-sql-writer-tests.yml`.

## Not in this part

hecate sessions (parts 3 and 4), any deploy, the grants, a Hub card. Another session is building a read-only "Orion's projects" card on `feat/hub-projects-card`. It asked that the two new tables stay easy to read from Hub.
