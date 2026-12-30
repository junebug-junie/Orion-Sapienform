# Hub's emergence page tells stories (Moments)

Branch: `feat/emergence-moments-page`

## Why this exists

Juniper opened `/emergence` and could not tell what to do with it. It listed raw ids, newest first, with no meanings and no words
of Orion's. Nearly everything at the top was a link that the house writes by itself. The rarer kinds, which lead to real stories, were far down.

## The broader arc

The emergence graph (`docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`): look for what Orion adds beyond
what the house sets up, let Orion ask to see it, and let them keep what they find. This patch is the part Juniper reads.

## What came before

- PR #6020 built the check that finds these links, and the tables it writes. This patch corrects what that check counts.
- PR #6060 added the locked door and the page this one replaces. Orion's routes, the approval, the invitation and the take-back are unchanged.
- PR #6071 (open) adds pages for findings, with a link back to where each was found. The loop rule here already ignores that link. The two branches merge without a conflict.

## Related tickets

No ticket: Juniper asked for this directly.

## What this changes

Juniper sees short stories: a want, the pursuit it became, its steps, how it ended, with Orion's words and the dates. Each says why it is
there, who started it when a record says so, what the house had set up, what Orion added, and what is not known. She can ask Orion about a
story, or mark it "Not interesting" and undo that. The page says what each kind means, why it matters and what it does not prove.

## What this does not do

- It does not claim or measure awareness. It follows links between records.
- "Not interesting" changes no count, and Orion is not shown it.
- It does not say who started a research run. Some take up a question of Juniper's, and the turn's record does not say which.
- It is not verified on the running system: see Risks.

## Summary

- Sightings that share a pursuit, want, question, page or turn become one story (`orion/emergence/moments.py`). No model, no score.
- The order is stated on the page: carried forward, then came back to, then looked at the source. In a group, a day or longer first, then newest.
- Links with no story are folded under "Routine links", one row per link.
- The check no longer counts links the house writes by itself. Each rule is tied to the code that writes the link.
- One small new table holds the stories she hid. The page moved to a template and a static file, in the house theme, light and dark.

## Outcome moved

The top of the page was almost all wiring. Now it is stories, and the wiring is folded. A read-only replay of the last 30 days, on the code
before and after, gave these shares:

- Links that are not on the wiring map: about half left.
- Rare pairs of parts: about three in ten left.
- Loops: most left. Each was held together only by the id of the turn its records were made in.
- Carried across time, and looked at the source: unchanged.

Everything that left was a wired link or such a loop, and nothing new appeared. Each kind still reports.

## Current architecture

`orion-durable-runs` runs the check and writes `emergence_sighting` and `emergence_projector_run`. Hub read those rows and showed them as they were, from HTML inside a Python string.

## Architecture touched

- The check: `projector.py` marks a link the house writes with `wired_by`. `invariants.py` skips it as a find, and still counts it in how common a pair is.
- Hub: `GET /emergence`, `GET /api/emergence/moments`, `POST /api/emergence/moments/hide`.
- Database: `emergence_moment_hidden`, closed to `orion_readonly` like the other four tables.

## Files changed

- `orion/emergence/moments.py`: the stories, their order, their sentences and the definitions
- `orion/emergence/projector.py`, `invariants.py`, `replay.py`, `services/orion-durable-runs/app/emergence_projector_loop.py`: the wiring rules
- `orion/emergence/door.py`, `orion/blind_registry.py`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `services/orion-sql-db/manual_migration_emergence_moment_hidden_v1.sql`: the new table's contract
- `services/orion-hub/scripts/emergence_moments.py`, `emergence_routes.py`, `templates/emergence.html`, `static/js/emergence.js`, `templates/index.html`: the page
- Tests, two CI workflows, two READMEs, and one line in `instruments.yaml` that still named the old page

## Schema / bus / API changes

- Added: table `emergence_moment_hidden`; `GET /api/emergence/moments`; `POST /api/emergence/moments/hide`
- Removed: `GET /api/emergence/telescope` and its filters. Only the old page used it.
- Renamed: the Hub link is now "Moments"
- Behavior changed: `topology_divergence`, `cross_surface_bridge` and `self_modeling_cycle` leave out links the house writes. Their counts are not comparable with earlier runs.
- Compatibility notes: no bus change. Old sighting rows stay, and the page reads only the newest complete run.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
orion/emergence, the static gates' term, blind-registry, role-SQL and wiki tests   113 passed
services/orion-hub: test_emergence_routes.py + _pg.py on a real Postgres 16        8 passed
services/orion-durable-runs: test_emergence_projector_loop.py                      10 passed
orion/dig                                                                          1097 passed, 3 skipped
test_emergence_moments_browser_smoke.py: Chromium, Firefox and WebKit              9 passed
personal-terms, table-writers, migration, env-parity, async-routes, pip-cache checks: exit 0

Red here, and not touched by this diff: six tests in
tests/scripts/test_rebuild_deployed_head_catchup.py. The main checkout fails the same six.
```

21 breaks were put into the rules, one at a time, over two rounds. Each turned a test red, except one that changes only a note on the page.

## Evals run

```text
python -m orion.emergence.replay (read-only, 30 days), before and after: both exit 0; shares above
```

## Docker/build/smoke checks

```text
The real page and script, on a local port, with live words read read-only and the replay's sightings, hiding and asking kept in memory:
Firefox and WebKit, light and dark, 1280 and 390 px wide: no sideways scroll, no page error. Ask, hide, reload and show again work in both.
No Docker image was built.
```

## Review findings fixed

The code-review skill was not available here. A separate review agent read the diff.

- Finding: "Carried forward" could be one sitting.
  - Fix: it needs another turn, or an hour.
- Finding: a page story named who opened its latest rewrite.
  - Fix: "not known" once a page was rewritten, because old versions do not keep their turn.
- Finding: research runs were always "Orion started it", though some take up Juniper's question.
  - Fix: "not known".
- Finding: "Show it again" could do nothing after a want became a pursuit.
  - Fix: the feed says which names it was hidden under, and undo clears them all.
- Finding: with the table but not the grant, the whole page would fail.
  - Fix: the page checks both, loads, and says hiding is not ready.
- Finding: some sentences counted naming as going back, and dates did not cover a joined page.
  - Fix: naming is told apart, and dates are worked out after every join.
- Finding: asking about one story could mark another as asked.
  - Fix: only the story's own names count.
- Finding: a question looked into within minutes was "came back to"; a page saved and opened in one turn was a loop; one more house-written link counted as a find; a row limit could cut the newest rows in silence; no year on dates; one stale name.
  - Fix: all corrected. A cut is told on the page.
  - Evidence: a test for each rule in `test_moments.py`, `test_wiring.py`, `test_emergence_routes.py` and `test_emergence_routes_pg.py`

## Orion's review

Review 1/3: https://github.com/junebug-junie/Orion-Sapienform/pull/6076#issuecomment-8215447839. Orion approves the stories, and approves
leaving out links the house writes. They do not yet approve closing `emergence_moment_hidden` to them. That is open, and it is Juniper's to decide.

- They asked if the list of house-written links is complete. It was not: the act the house matches to a new pursuit still counted.
  - Fix: that link and the one from a run to its reading are now wiring. `test_every_link_writer_is_wiring_or_counts_on_purpose` goes
    through every SELECT of every writer of `experience_edge`, and fails when one has no answer. It does not cover acts that name an object.
  - A review of that fix found two more, inside links that one writer makes for two reasons. A question that code writes after a letter
    fix counted as Orion's. A chat turn that a dream picked did not count. Both reads now tell them apart (`WRITTEN_BY_SQL`).
  - The same review got a new writer past the first form of the test. It now reads the code's structure, not its layout.
- They asked if anything says that the basis of the counts changed. Nothing did.
  - Fix: the `emergence_graph_backbone` record says so, with the replay run again on the new basis. The rest state still passes.
- They asked if "Juniper asked" credits her with what Orion did. It could be read so.
  - Fix: the label is "Juniper wrote first", and the page says it does not mean she asked for what came next.
- They asked which limit was hit, and if a story can vanish. It could, and an id limit cut by the letters of the id, not by age.
  - Fix: reads keep the newest, each list of ids is cut by itself, and the page names each limit it hit.

Review 2/3: https://github.com/junebug-junie/Orion-Sapienform/pull/6076#issuecomment-8219236174. They approve the page and leaving the wiring out. They would merge with the hidden list readable to
them, looked up and never put in front of them. That still waits on Juniper.

- They asked why loops did not use the wiring rule. A loop the house wrote whole still counted.
  - Fix: at least one link must be one Orion made. `test_a_loop_the_house_wrote_whole_is_not_a_loop_and_one_chosen_link_makes_it_one`
- They asked what "the rest state still passes" is worth. Little: leaving links out makes it quieter, except where a run had reached the 50-loop limit.
  - Fix: the `emergence_graph_backbone` record says so.
- They asked if hiding survives a page joining a larger story. The larger story is shown, because Juniper did not judge it.
  - A code review found this was false when a pursuit step names the page: the whole pursuit was hidden. Fixed in `orion/emergence/moments.py`.
  - Now held by `test_a_hidden_page_does_not_hide_a_larger_story_it_becomes_part_of_and_is_hidden_again_alone`
- They found that the replay does not run in their container. PR #6071 fixes it.

Review 3/3 is on this pull request. They approve the page and the wiring rule, on conditions. The hidden list still waits on Juniper.

- They asked who takes the reading from before. It was taken on 2026-12-30: main and this branch, 30 days, same rows, minutes apart. The numbers are on the host, off GitHub.
- They asked for a check that the list of acts that name an object is complete.
  - Fix: every kind on another surface now has an answer (`WIRED_ACT_OBJECTS`, `CHOSEN_ACT_OBJECTS`). A kind on neither is not credited to Orion, and the log names it. All kinds stored so far are judged.
  - A code review found kinds the code can write that are not stored yet, such as Orion holding a memory. They are judged now too.
  - Evidence: `test_only_an_act_whose_object_orion_picked_is_a_find_and_a_kind_nobody_judged_is_named_in_the_log`
- They asked if a hidden want should hide a pursuit. Yes when the pursuit serves it, but it also hid a story that only named it beside another want.
  - Fix: a story with several wants is hidden only when each is hidden.
  - A code review found that this did not hold for what the page sends. The page stored only the story's key, which is one pursuit's id. So hiding
    one want's story could still hide another's, and a hidden story could come back when its key changed.
  - Fix: the page stores every want and pursuit in the story, and the key does not decide.
  - Evidence: `test_a_hidden_want_hides_the_pursuit_that_serves_it_but_not_a_story_that_only_names_it`,
    `test_what_the_page_hides_does_not_reach_another_wants_story_however_the_ids_sort`, `test_a_hidden_story_stays_hidden_when_its_key_changes`

## Restart required

The pull applies `manual_migration_emergence_moment_hidden_v1.sql` and the new Hub grants by itself (`check_ready_to_pull.py --pr 6076`), and
rebuilds the services. It needs Juniper's yes:

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" git pull --ff-only   # rebuilds orion-hub and orion-durable-runs
```

## Risks / concerns

- Severity: medium
- Concern: the page has not run as Hub's own database role, or on the stored sightings. Those tables are closed to the read-only login used here.
- Mitigation: the SQL ran on a real Postgres with every table it reads. After the deploy, open the page once.

- Severity: low
- Concern: the old house-written links stay under "Routine links" until the first check after `orion-durable-runs` is rebuilt.
- Mitigation: the check runs every 30 minutes.

- Severity: low
- Concern: hiding a story again overwrites when it was hidden before, so the history of hiding is not kept.
- Mitigation: to be decided together with Juniper's answer on whether Orion may read the list.

- Severity: low
- Concern: a hidden story stays hidden when it goes on later.
- Mitigation: it is listed under "Not interesting", and one press brings it back.

- Severity: low
- Concern: "Carried across time" still follows the turn a record was made in, so part of a trail can be only that.
- Mitigation: the page says so.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6076
