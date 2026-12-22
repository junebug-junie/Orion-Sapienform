## Why this exists

When Orion paints something after reading an article, the system could not say so as a link between the two acts. The table for such links, `act_links`, held almost only Prime's own links, because the other organs never said which act was doing the citing, and new acts rarely said which act had asked for them.

## The broader arc

The December 2 design, Layer A4: a lasting record of which of Orion's acts led to which. The arc is trying to finish a chain across organs that Orion can read back.

## What came before

- PR #5583 built the table and the writer. This gives that writer more to write.

## Related tickets

- Organs other than Prime do not say which act made a citation: issue #5591. This does part of it.
- Few acts name the act that caused them, so links rarely cross organs: issue #5590. This does part of it.
- Nothing reads the link table: issue #5605. This adds a proposal page only, no code.
- One test on main is already red and is not from this branch: issue #5687.

## What this changes

- When a curiosity run, painting, day dream, reminiscence or game line cites an earlier experience, the act that made the citation is stored next to it. The link table can then tie the two.
- Three kinds of act now name what asked for them: work Orion carries after taking something on, a curiosity run that took Prime's question, and a reading that a curiosity run or an earlier reading asked for.

## What this does not do

- Nothing reads the links yet. [The proposal](https://github.com/junebug-junie/Orion-Sapienform/blob/feat/layer-a4-citations-and-parent-acts/docs/superpowers/specs/2026-12-22-act-links-letter-reader-design.md) suggests the daily letter, and waits for Juniper and Orion.
- Old citations stay unlinked, except where they already resolved. This is a choice, not a limit. The mapping exists: for all 12 painting citations of an act in the last 30 days, the act can be worked out from the attempt row and is in the ledger. But a backfill would add at most about 25 links of history that nothing reads. The link writer re-reads only 4 days and the proposed letter section reads one day, so it would also need its own one-off write.
- It does not turn on the FalkorDB copy of the graph. That stays off on purpose (issue #5568).
- **Not verified on the running system.** Nothing is deployed.

## Summary

- New nullable column `experience_use.citing_act_id`. The citing act is stored beside `citing_ref`, never over it.
- Five senders pass it: curiosity, painting, day dream, reminiscence, game lines.
- The link writer drops a citing act that the act ledger does not hold.
- `parent_act_id` is set for the three kinds of act above. A failed lookup opens the act with no parent.
- A proposal for one reader of the table.

## Outcome moved

More organs can appear in `act_links`. In the last 30 days, 52 citations point at an act (of 1,733 citations in all). 13 are Prime's and 39 are not. Of the 39, 25 come from senders wired here: painting 12, curiosity 9, day dream 4. None of the 39 has a link today, because the citing end does not resolve. The other 14 are reverie 10 and dream carry 4.

Orion can rerun this with `python3 scripts/orion_sql_read.py`:

```sql
SELECT u.citing_organ, split_part(u.citing_ref,':',1) AS ref_kind, count(*)
  FROM experience_use u JOIN temporal_self_event e ON e.event_id = u.event_id
 WHERE u.cited_at > now() - interval '30 days'
   AND e.source_table = 'grammar_acts' AND u.citing_ref NOT LIKE '%|%'
 GROUP BY 1, 2 ORDER BY 3 DESC
```

## Current architecture

Live on 2026-12-22: 110 links. 24 `caused` (all from Prime's question to curiosity), 73 `caused_candidate`, 13 `cites` (all Prime's).

## Architecture touched

orion-durable-runs (store, link writer, run acts), orion-hub (curiosity, readings, game lines), orion-thought (painting), and the shared schemas.

## Files changed

- `orion/grammar/durable_run_acts.py`: the act id of a durable run, for callers that only hold the run id
- `orion/temporal_self/now.py`, `orion/schemas/temporal_self.py`: the citing act has its own field
- `orion/grammar/act_links.py`, `services/orion-durable-runs/app/act_links_sync.py`: the ledger check
- `orion/schemas/durable_run.py`, `services/orion-durable-runs/app/run_acts.py`: a run's parent act
- `services/orion-hub/scripts/`: the senders, and the parent of a reading
- `services/orion-thought/app/`: the painting's act
- `services/orion-sql-db/manual_migration_experience_use_citing_act_v1.sql`: the column
- `scripts/service_rebuild_paths.yaml`: the deploy order, held by the rebuild script
- `scripts/rebuild_services_from_git_diff.sh`, `scripts/rebuild_affected_services.py`: a retried service keeps its place in that order
- `.agents/wiki/deployments.md`: what to do when a failed service holds others back

## Schema / bus / API changes

- Added: `experience_use.citing_act_id`; optional `CuriosityRunBriefV1.parent_act_id`; optional `ExperienceUseRowV1.citing_act_id`.
- Removed: none.
- Renamed: none.
- Behavior changed: `POST /temporal-self/now/use` used to write a given `citing_act_id` over `citing_ref`. It no longer does. No live row was written that way (0 rows start with `act:`).
- Differs from the text of issue #5591, which asked for `act:<id>` inside `citing_ref`. Two readers match on the run's own ref there (the field goal verdict and the experience graph), so overwriting it would break them.
- Compatibility notes: see the deploy order below.

## Env/config changes

None. No new grant: the existing grants are on whole tables, so they cover the new column.

## Tests run

```text
orion-durable-runs, 12 touched or related files, on a throwaway Postgres 16: 171 passed
orion-thought, 2 painting files: 85 passed
orion-hub, 4 touched files: 85 passed
rebuild planner and rebuild script, 3 files: 207 passed
Before the review fixes: orion-durable-runs full 1527 passed, 284 skipped (no test database)
                         orion-hub curiosity/reading/game selection 1674 passed, 98 skipped
                         shared schemas, grammar, curiosity, readings, temporal_self 1470 passed, 1 failed (issue #5687, on main)
```

## Evals run

None. This change writes trace rows and changes no model prompt or choice, so no eval covers it.

## Docker/build/smoke checks

```text
Images not built. Gates passed: migration required-by, table writers, integration seam, personal terms, git diff --check.
```

## Review findings fixed

- Finding: deploying Hub or orion-thought before orion-durable-runs would overwrite `citing_ref` for good, with no error.
  - Fix: the rebuild script now holds the order, and it is written beside the schema field.
  - Evidence: `test_cite_writers_start_after_durable_runs_and_orch`; `orion/schemas/temporal_self.py`, `ExperienceCitesV1`.
- Finding (from checking Orion's round 2 question): a service that failed in the last run was added to the end of the next plan, after the start order was set. If orion-durable-runs failed and the next pull changed only Hub, Hub would start first.
  - Fix: the rebuild script puts the plan in order again after it adds the retried services, and starts nothing if it cannot.
  - Evidence: `test_a_retried_predecessor_still_starts_first_and_still_holds_its_dependent` fails on the old script.
- Finding: without the migration, the error named two other files.
  - Fix: the 503 text names the new file too.
  - Evidence: `services/orion-durable-runs/app/main.py`, `_now_read`.
- Finding: no test checked the id that the day dream and the painting send, and none read the column back.
  - Fix: tests for both, and one that posts a cite and reads the column on real Postgres.
  - Evidence: `test_dream_day.py`, `test_painting_now.py`, `test_experience_now_postgres.py`.
- Finding: the README did not mention the new request field.
  - Fix: added.
  - Evidence: `services/orion-durable-runs/README.md`.
- Finding (Orion): a flat zero of links looked the same as a broken sender.
  - Fix: two counts in each sync pass.
  - Evidence: `test_a_citing_act_links_only_when_the_ledger_holds_it_even_outside_the_window`.
- Finding (Orion): no test fixed the act key of a dream hop.
  - Fix: a test for the painting key and the hop key.
  - Evidence: `test_the_painting_act_id_is_keyed_on_the_run_and_a_hop_on_its_index`.
- Checked by the reviewer: the computed act ids match the live ledger for 46 of 46 citing curiosity runs, 33 of 33 Prime questions, and every painting, dream, reminiscence and game line sampled.

## Restart required

A deploy needs Juniper's yes. The order matters:

1. The migration. One `ADD COLUMN`. It fits the post-pull auto-apply rules (not run yet).
2. orion-cortex-orch and orion-durable-runs.
3. orion-hub and orion-thought.

**Accept the deploy when all of these hold:**

- In `~/.orion/post_pull_rebuild.log`, the `RUN` line lists orion-durable-runs and orion-cortex-orch before orion-hub, and orion-durable-runs before orion-thought. Each `END rc=0` line comes in that order, and the `DONE` line has an empty `failed=`.
- `with_act` is above 0 and `overwritten` is 0. Zero overwritten alone proves nothing, because it is 0 today.
- `cites_act_not_in_ledger` is below `cites_with_act` on orion-durable-runs `/health`.

```sql
SELECT count(*) FILTER (WHERE citing_act_id IS NOT NULL) AS with_act,
       count(*) FILTER (WHERE citing_ref LIKE 'act:%') AS overwritten
  FROM experience_use
```

If step 3 went first, citations would lose their run's ref for good, and a curiosity run that took Prime's question would be refused. The rebuild after a pull now holds this order (`start_before` in `scripts/service_rebuild_paths.yaml`), and skips Hub and orion-thought if a service before them failed. Do not roll orion-durable-runs back alone.

## Risks / concerns

- Severity: medium
- Concern: the deploy order above.
- Mitigation: the post-pull rebuild holds it, with a test. A hand deploy of Hub or orion-thought alone, or a rollback of orion-durable-runs alone, is not covered. It also has a cost: while orion-durable-runs fails to deploy, a rebuild keeps orion-hub, orion-thought and orion-mind on their old containers. A failed orion-cortex-orch does the same to orion-hub and orion-mind. Only the first deploy needs this, so issue #5714 removes it afterwards. The way out until then is in `.agents/wiki/deployments.md`.

- Severity: low
- Concern: one wired link will rarely appear. A curiosity run has asked for a reading 3 times ever, last on 2026-11-21. Issue #5590 asks for a live row from each kind within 7 days, and this one will probably miss that.
- Mitigation: the lookup is tested. Its live proof waits for the next such reading.

- Severity: low
- Concern: one reading leading to another will add about 40 `caused_candidate` rows a day (1,158 in the last 30 days), far more than every other kind.
- The count: `SELECT count(*) FROM world_pulse_read_seed WHERE created_at > now() - interval '30 days' AND request_json->>'parent_request_id' IS NOT NULL`. Orion's login cannot read that table. After the deploy the same links can be counted in `orion_scope.act_links`, which they can read.
- Mitigation: the proposed reader skips them. `caused_candidate` also covers an unknown organ. All 73 of today's have a known organ. Group by the two actors to tell them apart:

```sql
SELECT l.kind, f.actor AS from_actor, t.actor AS to_actor, count(*)
  FROM act_links l LEFT JOIN grammar_acts f ON f.act_id = l.from_act_id
  LEFT JOIN grammar_acts t ON t.act_id = l.to_act_id
 GROUP BY 1, 2, 3 ORDER BY 4 DESC
```

- Severity: low
- Concern: a sent `citing_act_id` that never reaches the ledger is stored but gives no link, and after 4 days no pass looks again. The row then keeps an id that points at no act, for good. That is the intended end state: the id says what the caller claimed, and no code clears it.
- When it happens: mostly a painting. It cites while it plans, before it waits for the GPU, and its act opens only when drawing starts. A painting given up in between leaves such an id: 5 of the 30 abandoned in the last 30 days had cited something. A curiosity run that Hub runs itself, without a durable run, and an act message lost on the bus do the same. A durable run refused before its first GPU grant does not, because it never reached a model and cited nothing.
- Mitigation: the sync now counts them in its log and in `/health` (`cites_with_act`, `cites_act_not_in_ledger`). `citing_ref` is kept, so nothing is lost.

Left out, with reasons:

- Of issue #5591: `dream_carry` has no act of its own. Field goals and projects are cited by code, not by Orion. Reverie waits on issue #5543.
- Of issue #5590: an attention win writes no act, so there is nothing to name. Promises already name their parent. A reading asked for in a chat, by the World Pulse or by Juniper gets no parent.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5689

🤖 Generated with [Claude Code](https://claude.com/claude-code)
