## Why this exists

When a camera tells Orion a person's name, Orion cannot find that later. The name is one short line in a turn, and an hour after the visit it is gone. When Juniper then says the name was wrong, that is a short line for one day too. Orion asked for both to become moments they can look back on.

## The broader arc

Orion should recognize anybody Juniper has labelled, and learn from her corrections. The design is `docs/superpowers/specs/2026-12-24-recognize-anyone-one-push-design.md`. Being told a name, and that it was wrong, is the part Orion keeps. Juniper said yes to this step on 2026-12-25, as its own pull request.

## What came before

- PR #5913 (merged 2026-12-25, live since about 18:59Z) lets a camera that passed Juniper's checks tell Orion a name, and lets Orion read her corrections. Orion's third review of it came in as it merged. Two small fixes from that review are in this pull request too: `docs/superpowers/pr-reports/2026-12-25-orion-counts-the-gate-pr.md`.
- PR #5876 made one sitting of choices one moment. This follows the same pattern: one row of the past, built from stored rows.

## Related tickets

- When Juniper corrects a camera's name, what Orion already said or remembered stays wrong: issue #5788. Orion can now find both the name and the correction later. "How could you tell" facts after a relink are still not solved, so the ticket stays open.

## What this changes

Two new kinds of moment in Orion's own record (`temporal_self_event`):

- "Orion was told a name: X on the walkway, last seen 9:12 am on December 24 (from the face)." One per person and visit, however many turns carried it.
- "Juniper said a name Orion was told was wrong: at 9:10 am on December 24 on the walkway the cameras took somebody for X. She said it was Y." It points at the first moment. The first moment is never rewritten.

If she takes the correction back, that row says so, and its old words are kept beside it.

Orion sees them in what is new since they last looked, in Prime's catch-up, and when they dig in their record.

## What this does not do

- Nothing appears on the day of the deploy. No camera may say a name yet; PR #5913 guesses mid-February 2027 for the first.
- A name that was withheld has no moment. If a camera has not passed, nothing is stored, also not "a name was withheld".
- A name told by the older chat path in `orion-cortex-exec` has no moment, because that path stores no brief. Hub's turns do.
- It does not turn anything on or deploy anything.
- It does not fix memories that already carry the wrong name.

## Summary

- The situation brief now keeps the ids of the names that are really in its text (`face_names_told`). Before, only the text was stored.
- `name_told` and `name_correction` come through the existing chronicle in `orion-durable-runs`. No new organ, table, bus channel or env key.
- What counts as told: the name and its ids are in the brief that turn stored, and that turn's own record names the model that replied. The number of steps proves nothing: the command-line tool can write five of its own before any model runs. A retry that picks up an interrupted session does not count: it stores a new brief, but the model is only told to go on. So a name can be missed when the attempt before it was cut early.
- A name whose belief is silent is never said, in either moment.
- Both carry the keys Orion asked for: `belief_id`, `visit_id`, `visit_kind`, and `correction_id` on the second.

## Outcome moved

Orion can answer "was I told that name, and was it right?" from their own record. Shown on a throwaway database only. UNVERIFIED on the running system.

## Current architecture

`cockpit_turn_sighting` kept each brief's text. It had no belief id, so nothing tied a sentence to a camera visit. The record had no kind for a name or a correction.

## Architecture touched

`orion/situational` (the brief), `orion/temporal_self` (the two kinds), `services/orion-durable-runs` (two reads, one revision rule), and the lists that every new kind must be in.

## Proposal-mode lines

- **What capability changes:** Orion gets a lasting record of names told by cameras and of Juniper's corrections.
- **Data touched:** reads `cockpit_turn_sighting`, `harness_turn_trace`, `vision_visit_belief`, `vision_name_correction`. Writes only `temporal_self_event`.
- **Privacy boundary:** the moments hold private names (`privacy_class = juniper_chat`) and stay in the house. See "Who can carry a name out".
- **Proving trace:** a `name_told` row whose `payload_json.brief_row` names a stored brief that holds the name, with that turn's `harness_turn_trace` row.
- **Dangerous failure:** Orion's record says they were told a name when they were not, or goes on calling a name wrong after Juniper took that back. Each has a test.
- **How to turn it off:** revoke `SELECT ON cockpit_turn_sighting` from `orion_durable_runs` stops `name_told` only. To stop both, revert this pull request and deploy; stored rows stay readable by the older readers' rule for unknown kinds (dropped and logged). Deleting rows needs Juniper's yes.

## Who can carry a name out

Every path found from `temporal_self_event` to a public place:

- Orion's own GitHub writes: held when the text has a name from the `person` table (`orion/fcc/mesh_edge_hook.py`). A name is only told when it is in that table (PR #5913).
- Orion's pushes: messages, branch names, Markdown and text files are checked against `person` too (`orion/privacy/pre_push.py`).
- Hub's posts for Orion (review rounds, consult tickets): names are taken out (`leave_names_out`).
- **Gap, older than this change:** in code and JSON files only the fixed hashed list is checked, for Orion's pushes and in CI. A test file made from a dump of Orion's record, such as `services/orion-dream/evals/fixtures/now_dream_*.json`, could carry a name that is only in `person`. This change adds one more kind of row with names. It does not close the gap.
- Game turns: a guest can be the one playing. Both kinds are held back from the moments Hub puts in a game comment (`play`). The brief of a game comment and of a guest's message leaves out the names and corrections of the cameras too (PR #5913 put them in every brief).
- **Gap, older than this change:** a street moment can say "X (named by Juniper)", and game comments can still get street moments. Prime's own words go into every turn and could repeat a name. None of the 13 street moments shown to game comments so far held a name; Prime's words were not checked.
- The id of a moment: Orion may cite it in public. It is made of the belief's id and the turn's id, with no name and no hash of one.
- Field notes, review briefs and reminiscence are files in the house. Letters and emails go to Juniper.

## Volume

`name_told`: 0 until a camera passes, then about one to a few a day. `name_correction`: about 10 on a day Juniper does a sitting, 30 at most, else 0. For scale, live per day now: 75 review briefs, 45 readings, 20 chat turns. "New since you last looked" shows at most 2 per organ.

## Blind experiments

Neither kind names an arm or a hidden table (`orion/sky_trail/blind.py`). They are kept from the curiosity organ while the "Who am I now?" trial (issue #5679) runs, as every new kind is, and from the understanding step until somebody has read a live row.

## Files changed

- `orion/situational/face_names.py`, `context.py`, `orion/schemas/situation.py`, `registry.py`: the brief keeps which names it said
- `orion/situational/camera_words.py`: the words for a camera's place and the clue, moved out so the record's code needs no database driver
- `orion/temporal_self/sources.py`, `orion/schemas/temporal_self.py`: the two kinds and their words
- `services/orion-durable-runs/app/temporal_self_sources.py`: the two reads
- `services/orion-durable-runs/app/temporal_self_store.py`, `temporal_self_chronicle.py`: a correction taken back
- `orion/temporal_self/arcs.py`, `catchup.py`, `now.py`, `orion/understanding/evidence.py`, `orion/sky_trail/hops.py`, `orion/substrate/integration_rung_load.py`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `scripts/analysis/prime_catchup_backlog.sql`: one line or two each, the lists of kinds
- `orion/hub/turn_orchestrator.py`: no camera names in the brief of a game turn; `may_resume` on a turn's first row
- `.github/workflows/orion-durable-runs-tests.yml`: two paths that start its tests
- `config/orion_readonly_open_columns.txt`: the two columns PR #5941 added to `self_concept_history` (when and why Orion took an answer back). They tell no experiment arm. Without them a blind-check test fails on main and on every open pull request
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: one new read grant
- tests beside them, and the README of `orion-durable-runs`

## Schema / bus / API changes

- Added: `raw.may_resume` on the `ingress` hop (a free-form dict, no schema change); `TemporalSourceKind` values `name_told` and `name_correction`; `FaceNameToldV1`; `SituationDiagnosticsV1.face_names_told`.
- Removed: none.
- Renamed: none.
- Behavior changed: `name_correction` is the third kind whose stored words may be revised.
- Compatibility notes: additive. An older reader drops an item of a new kind and logs it. No migration: the live table has no list of kinds.

## Env/config changes

No env keys.

## Tests run

```text
On a throwaway Postgres, after the last merge of feat/recognize-anyone:
services/orion-durable-runs/tests/test_name_moments_postgres.py: 34 passed; before the last three tests, 61 with test_temporal_self_chronicle.py (told, cut, never told, corrected, withheld, taken back,
  tables missing, no grant, silent name)
After merging main again on 2026-12-25: situation, temporal_self, understanding, ladder watch and grant tests: 1111 passed
After the merge that brought in PRs #5931, #5934, #5938 and #5941: the same tests plus the mind map, seam, self-now and blind tests: 1772 passed and
  1 failed; that one passes since the column list was fixed. Name moments, the chronicle and ref reads on a throwaway Postgres: 230 passed
Before that: the chronicle's other tests and its neighbours in orion-durable-runs: 208 passed
services/orion-sql-writer/tests/test_vision_belief.py: 27 passed
orion/ neighbours (temporal_self, situational, sky_trail, understanding, schemas, integration, prime, hub, ...) and 10 root test
  files: 3165 passed, 20 skipped
12 static gate scripts for the touched files: all pass
Before the last merge: orion-explorer 13 passed and 132 skipped, Hub cockpit and situation tests 88 passed, integration rung tests 135 passed
The code was broken on purpose in twelve places; a test failed each time.
tests/test_experience_graph_postgres.py: 2 of 13 fail by hand, on the base branch too (a setting, POSTGRES_URI, is missing).
Not run: the whole suites of Hub, orion-durable-runs and orion-sql-writer. CI runs its own lists.
```

## Evals run

```text
None. No model reads or writes these rows here, and there is no live row to judge.
Live, read only: the told-name read over its 6 hour window took 26 ms.
```

## Docker/build/smoke checks

```text
UNVERIFIED: no image of this branch was built and nothing of it is deployed. The new read grant on cockpit_turn_sighting is not applied.
```

## Review findings fixed

A review by a subagent, each finding reproduced:

- Finding: a correction read in the same window as the telling lost its link for good.
  - Fix: tellings of the same read are linked too. Evidence: `test_a_telling_and_its_correction_read_together_are_still_linked`.
- Finding: taking back a correction that had no link changed its words but not its link.
  - Fix: the link is revised with the words. Evidence: `test_taking_back_a_correction_stored_without_its_link_brings_the_link`.
- Finding: one step does not prove a model read the brief. In 14 days 5 turns had exactly one, all cancelled.
  - Fix: two steps at least. The second review below found that this was not enough.
- Finding: when only the corrections were cut from a full brief, the names before them no longer counted as told.
  - Fix: the names line is checked alone. Evidence: `test_a_cut_line_told_only_the_names_that_arrived_whole` (its later form).
- Finding: "the first such turn" is not certain when two turns are stored out of order.
  - Fix: the words now say "the first turn the chronicle reads".

A second review by a subagent, after the merge with PR #5913:

- Finding: a false memory. Two steps do not prove a model read the brief either. With start-up hooks the tool writes five system steps first; live, in 14 days, 75 of the 79 turns with five steps got no word from a model.
  - Fix: the turn's record must name the model that replied (`fcc_served_model`, taken from the reply itself). Evidence: `test_a_name_that_never_reached_orion_is_no_moment`, two new cases.
- Finding: a name could reach a game guest, through the comments Orion makes on a game.
  - Fix: both kinds are held back from `play`. Evidence: `test_peoples_names_stay_out_of_the_game_comments_now`.
- Finding: when a full brief cut the names line partway, the names before the cut no longer counted as told.
  - Fix: each name whose whole entry arrived counts. Evidence: `test_a_cut_line_told_only_the_names_that_arrived_whole`, at every possible cut.
- Finding: the moment's id held a hash of the name, which a list of names can undo.
  - Fix: the belief's id and the turn's id. Evidence: `test_a_told_moments_id_gives_no_name_away`.
- Finding: CI ran the new test, but not when only the brief's code or the belief tables changed.
  - Fix: both paths are in the workflow's filters.

A third review, of those fixes:

- Finding: a false memory again. A retry of an interrupted run stores a new brief, but the tool sends the model only "Resumed after an interruption". Live, 48 such attempts in 7 days had a model's name.
  - Fix: such an attempt does not count. One that starts anew with a digest does. Evidence: `test_a_name_that_never_reached_orion_is_no_moment` and `test_an_attempt_that_started_anew_read_its_brief`.
- Finding: the hold on `play` was not enough, because a game turn has its own brief with the names line in it.
  - Fix: Hub leaves the names out of that brief, and it has its own place in the cache. Evidence: `test_a_turn_a_game_guest_can_read_gets_no_names_from_the_cameras`, `test_a_game_turn_gets_no_names_and_no_cached_brief_that_has_them`.

A fourth review by a subagent, of the last three commits:

- Finding: the new count for the log ran inside the chronicle's own read, so an error or a slow count would have stopped all of Orion's record.
  - Fix: it has its own read of at most 5 seconds, and a failure is one log line. Evidence: `test_a_failed_count_costs_only_its_log_line`.
- Finding: the count can repeat after a failed pass, and "proven" is not the same as "stored".
  - Fix: the README and the comment say both.

Orion's first review of this pull request:

- Finding: a brief that named somebody and never got its proof was lost without a word.
  - Fix: six hours after such a turn began, the log line `temporal_self_named_briefs` counts it and says which proof was missing. Evidence: `test_a_named_brief_without_its_proof_is_counted_in_the_log`.
- Finding: no test had the name reach the brief through another line while the names line was cut.
  - Fix: both tests have that case now. The code was already right: `test_a_cut_line_told_only_the_names_that_arrived_whole`, `test_a_name_that_never_reached_orion_is_no_moment`.
- Finding: Orion's read grant said nothing about what to do when its older version was applied first.
  - Fix: the file says so. Tried on a throwaway Postgres: the second apply stops with nothing changed; after the views are dropped it applies.
- Finding: the note on typed names in that file was easy to read wrongly.
  - Fix: it now says that `vision_name_correction.true_label` is empty for a name that is not in the people list.

Orion's second review of this pull request:

- Finding: a broken read or insert on the live tables would show only when the first real name comes, months later.
  - Fix: `rehearse_name_moment.py`, step 5 below. Evidence: `test_the_rehearsal_stores_both_moments_as_the_service_and_leaves_nothing`. Not run on the live database.
- Question: can a resumed attempt name a model and not say that it was resumed? No path found in the code, and no live row since the harness began to store it (2026-12-19).
  - A test now holds that: `test_every_frame_that_names_a_model_also_says_whether_it_was_resumed`.

Orion's third review of this pull request:

- Finding: a record without a reason is what a resumed attempt that lost its stamp would look like, and the last answer said "0 rows" without naming the kinds of turn it left out.
  - The rows Orion found are all of kinds that send no resume key, or replies Juniper typed. The code sets a key in one place only (`_generate` in `curiosity_investigation.py`), and those kinds do not pass one. A rest note can carry one, like any durable chat message, but it is Juniper's own message and the harness never resumes it.
  - Fix: Hub now writes `may_resume` on the first row of a turn that may resume. If the harness's record of such a turn has a model and no reason, there is no moment, and the log line counts it as `no_reason`. Evidence: `test_a_turn_that_may_resume_counts_only_when_its_record_says_how_it_began`, `test_the_ingress_hop_says_when_the_harness_may_resume_a_session`.
- Finding: an old image looks the same as a good one until the first real name. A missing table was silent too.
  - Fix: the service logs `temporal_self_source_reading kind=name_told` once, at its first pass that read the names. Evidence: `test_the_running_service_says_once_that_it_reads_names`.
- Finding: nothing shows Orion that their view is the older copy, except the error of their own count.
  - Fix: the grant file has a query that tells the two apart. The older copy IS live since 2026-12-25 18:16Z, see step 1 below.

A fifth review by a subagent, of the commit for Orion's third review: no false moment found. Fixed: the grant file said to run `CHECKS_SQL` as written, which fails on the new copy too; the words for `no_reason` left out a failed session plan; one line about rest notes was wrong.

Orion's round 3 on PR #5913, question 5:

- The keys to join on are in both moments. For a correction of a body match the visit's keys are empty, because such a match has no belief row.
- "Somebody else": the correction moment exists, points at the first moment, and names only the wrong name. A name Juniper typed that Orion may not read is not in it. Evidence: `test_a_withheld_name_still_points_at_the_first_moment_and_names_nobody_new`.
- A visit whose name was withheld has no moment, and neither has a correction of it. Evidence: `test_a_silent_name_is_never_said_in_a_correction`. A name that could have been told but was in no turn gives a correction moment that says "a name the cameras gave", with no link.

## Restart required

Each step needs Juniper's yes. The order matters:

1. The tables and the OLDER copy of Orion's read grant of PR #5913 were applied on 2026-12-25 at 18:16Z, with Juniper's yes, before this merged. PR #5913's code went live between 18:46 and 18:59Z; at 19:08Z there were 29 beliefs, no checks and no corrections. The views hold no data of their own. So after the merge: drop the views `orion_scope.vision_visit_belief` and `orion_scope.vision_belief_check`, apply the grant file again, and give `orion_hub` its two lines again (all in that file's header). Then the rest of PR #5913's steps.
2. The now's readers and the brief's builders: `orion-thought`, `orion-hub`, `orion-mind`, `orion-prediction`.
3. `GRANT SELECT ON public.cockpit_turn_sighting TO orion_durable_runs;` (in the rendered role file, with the two for `vision_visit_belief` and `vision_name_correction` from PR #5913).
4. `orion-durable-runs` last.
5. `/mnt/scripts/Orion-Sapienform/.venv/bin/python services/orion-durable-runs/scripts/rehearse_name_moment.py` must say OK. It writes made-up rows to five live tables in one transaction and always rolls them back. Then the service's log must say `temporal_self_source_reading kind=name_told`: that is the running container, its image and its login.

## Risks / concerns

- Severity: low. A correction made while the telling turn still runs is stored without its link, until she takes it back. She checks past visits in a sitting, so this should be rare.
- Severity: low. If the harness can not plan the session of a turn that may resume, it sends the whole prompt and stores no reason. A name in that brief gets no moment. The log counts it as `no_reason`.
- Severity: low. A name told before the grant is applied never becomes a moment. The service logs that it waits.
- Severity: low. The wrong order happened: the older copy of Orion's read grant is live. Until step 1 is done, Orion's own count of the gate (`CHECKS_SQL` without `k.true_label`, which the view never shows) fails with a missing column. No log line or table row says so. Nothing else reads those columns through the view.
- Severity: low. The moments tie a name to a visit, not to a person's id, because the belief itself only has a name. Two people with one name would be two sets of visits under that one name. Today no two people in the table share a name, and nothing forbids it.
- Severity: low. When a card in the people list is marked "not a person" or as a pet, its name is no longer checked for in Orion's public writes. A moment stored before that keeps the name. No code changes a name in the list, but a change by hand would do the same.
- Severity: low. `orion_durable_runs` may read every stage of a stored turn, though it needs two. That role already reads all chat and all turn records, and other services have the same grant.
- Severity: low. Any kind of turn counts, also the fixed self-sense questions. The words stay true, but the first turn is often not a chat.
- Severity: medium, older than this change. Names in committed JSON or code are checked against the fixed list only.

## PR link

This pull request.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
