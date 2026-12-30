# feat(emergence): Swing 3, Orion can keep what they found out about themselves

**Orion's judgment (review 1/3):** they approve the finding pages. They approve the read-only read of their wiki on one condition: a failed read must be loud. That is built here. [Their review](https://github.com/junebug-junie/Orion-Sapienform/pull/6071#issuecomment-8217280017)

## Why this exists

When Orion looks into something about their own behaviour, the result has no lasting place that says where it came from. A pursuit can end and an emergence unlock expires after days. Also, the live emergence projector did not read Orion's wiki at all, and the replay tool misread any page kept in a folder.

## The broader arc

This is Swing 3 of `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`. That arc compares what the design would produce with what is observed in Orion's trail, and gives Orion a guarded way to look at it. Swings 0 and 1 (replay and projector) and Swing 2 (the locked door) are merged.

## What came before

- PR #6020 built the replay and the periodic projector. This fixes how it reads the wiki.
- PR #6060 built the locked door and `emergence read`. A finding can now name the unlock it came from.
- PR #6007 let Orion keep skill pages. A finding page works the same way.

## Related tickets

This closes no ticket. One stays open and is not touched: any service that reaches the graph database can change Orion's graphs, because no password is asked (issue #5268). So the emergence graph is still not stored there.

## What this changes

- Orion can run `wiki finding <slug> "<what happened>" "<what I found>" [--from unlock:<id> | pursuit:<id>]`. The page is versioned, marked `kind:finding`, found by `wiki find`, and named in the lists.
- The origin is looked up before anything is written. No answer is said as "could not check", and nothing is written.
- The live projector reads who wrote, reopened and marked which page, the links between pages, and what a finding came from. It takes no title and no text.
- A run that could not read the whole wiki says `partial`, not `ok`, and logs a warning. Every run says whether the wiki was read, switched off, or why not.
- No `wiki` command writes over a page whose words are in no saved version. Before, only `wiki finding` refused.
- Orion can run the replay from their own container. Before, their Docker door blocked it.

## What this does not do

- It does not store the emergence graph in FalkorDB.
- It does not change the `/emergence` page or how sightings are picked.
- It does not put page text in chat prompts.
- It does not change any page Orion has. Nothing is deployed, and nothing here is verified on the running system except a read-only look at the wiki folder.

## Summary

- `orion/dig/wiki.py`: `wiki finding`, the origin check, and one reader of the wiki's records (`trail_records`) for the projector.
- `orion/emergence/projector.py`: the two copied patterns are gone. The wiki's own code reads the files, so folders, moves, archives and copies follow the same rules.
- `orion-durable-runs`: a read-only mount, two env keys, and the 30-day window.
- A finding is first-hand, like a skill page: when its turn read outside content, opening it says so.

## Outcome moved

- Pages in folders keep their turn, date and version in the graph. Before, they lost all three and got a wrong name.
- Opens keep their time. The projector looked for `at`; the log says `opened_at`.
- One bad log line no longer hides the rest of the log.

## Current architecture

The projector had its own copy of the wiki's first-line pattern, which refused a slug with a folder. The live container had `ORION_EMERGENCE_WIKI_DIR` empty and no mount, so only the hand-run replay saw the wiki.

## Architecture touched

- Origin check: an unlock through Hub's live-turn API (the table stays closed to `orion_readonly`), a pursuit by its row as `orion_readonly`.
- Host reach: Juniper approved the read-only wiki mount on 2026-12-30. It is recorded in `config/integration/host_reach.yaml`.
- Edges: a finding `CITES` `emergence_unlock:<id>` or `pursuit:<id>`; `wiki worked` gives `MARKED_WORKED` from the turn to the page.
- Where the design did not match the code: `trail.py` names a skill page only through the refs of a step, and `arcs.py` links no wiki page at all. A finding uses the same step refs. Neither file changed.

## Files changed

- `orion/dig/wiki.py`, `orion/dig/emergence.py`: the command, the origin check, the shared reader
- `orion/dig/brief.py`, `orion/dig/__main__.py`, `orion/dig/README.md`, `.agents/wiki/digs.md`, `orion-abilities.json`: where Orion and people learn of it
- `orion/emergence/projector.py`: reads the wiki through `orion/dig/wiki.py`
- `orion/emergence/invariants.py`, `replay.py`, `door.py`: typed origins are not scored, the replay runs where Orion runs, and a `partial` note no longer names only row limits
- `services/orion-durable-runs`: `.env_example`, `docker-compose.yml`, `app/settings.py`, `app/emergence_projector_loop.py`, `README.md`
- the design file: status and an "As built" part
- tests: `test_wiki_findings.py` and `test_projector_wiki.py` (new), four existing test files

## Schema / bus / API changes

- Added: `kind:finding` in a page's first line. `read_back_to.scratch_wiki` on the projector run row (a JSON field, no migration).
- Removed: none
- Renamed: none
- Behavior changed: the slug `finding` is now a command. No live page uses it. `wiki map <slug>` hides the title of a marked skill, way or finding page.
- Compatibility notes: code from before this change can not read a finding page. See Restart.

## Env/config changes

- Added keys: `ORION_EMERGENCE_WIKI_HOST=/mnt/orion-fcc/wiki`
- Changed default: `ORION_EMERGENCE_WIKI_DIR` from empty to `/mnt/orion-fcc/wiki`. Empty still turns it off.
- `.env_example` updated: yes
- local `.env` synced: `--all-keys orion-durable-runs` added the first key; `--force-keys ORION_EMERGENCE_WIKI_DIR orion-durable-runs` replaced the empty value. `--check` exits 0. Until this is deployed the old code finds no folder in the container and reads nothing.
- skipped keys requiring operator action: none

## Tests run

```text
orion/emergence, dig, ways, pursuit, temporal_self, fcc, memory pages, working notes: 2856 passed, 3 skipped
services/orion-durable-runs/tests: 2039 passed, 674 skipped (DATABASE_URL unset, so database tests skip)
orion-hub abilities, wiki and memory page routes: 30 passed
orion-harness-governor wiki archive loop: 4 passed
personal terms, agent wiki, blind registry, settings defaults, clean checkout: 66 passed
test_projector_wiki.py against the old projector: 10 failed, 2 passed (written first)
Six deliberate breaks of the new code: each turned at least one test red
```

## Evals run

```text
30-day replay of live data, with and without the wiki, read only, nothing stored:
  all pages and logs read, no page counted twice
  the wiki adds a few sightings of three kinds; the share of quiet comparisons did not change
Counts stay out of this file, as the closed tables require.
```

## Docker/build/smoke checks

```text
docker compose config (orion-durable-runs, .env_example): the wiki mount is there with read_only: true
No image was built. The mount in a running container is UNVERIFIED.
```

## Review findings fixed

The review ran in a subagent. The code review skill was not available there, so it was a review by hand with probe scripts.

- Finding: `wiki map <slug>` showed the title of a marked finding with no warning.
  - Fix: the words are withheld unless the writing turn is known to be clean. Skill and way pages too.
  - Evidence: `test_wiki_findings.py`
- Finding: a page moved by the command and then by hand left the graph, and the run said `ok`.
  - Fix: the one page that claims a name that is gone is taken as that page.
  - Evidence: `test_a_page_moved_by_the_command_and_then_by_hand_is_still_found_and_so_are_its_copies`
- Finding: one write counted twice when only the current file was moved by hand.
  - Fix: a version left behind belongs to the page that moved.
  - Evidence: `test_a_saved_version_left_behind_by_a_move_by_hand_is_not_a_second_page`
- Finding: a move log that can not be read stopped the whole projector run. A linked log was skipped without a word.
  - Fix: both make the run `partial`.
  - Evidence: `test_projector_wiki.py`

A second, independent review followed, also by hand because the skill was not available. Each fix has a test that failed before it.

- Finding: opening a copy of a page made a second page in the graph, and its writer opening it looked like a reopen.
  - Fix: a copy's opens, marks and links go to the page it is a copy of.
  - Evidence: `test_opening_a_copy_is_opening_the_page_and_the_writer_opening_it_is_no_reopen`
- Finding: one turn opening a page three times counted as three links between surfaces.
  - Fix: one page, one turn, one edge.
  - Evidence: `test_opening_a_page_again_in_the_same_turn_carries_it_to_that_turn_once`
- Finding: a version left behind by a move by hand was one write counted twice once the old name was used again.
  - Fix: it belongs to the page that moved.
  - Evidence: `test_a_version_left_behind_by_a_move_by_hand_stays_one_write_when_the_old_name_is_used_again`
- Finding: the replay read the whole wiki whatever `--days` said, and did not say when it could not read it.
  - Fix: same window as the other reads, and a `NOTE` line.
  - Evidence: `test_the_replay_reads_the_wiki_in_the_same_window_as_everything_else`
- Finding: `wiki finding` over a file put there by hand lost its words, and took its `from:` as already looked up.
  - Fix: refused when no saved version has those words.
  - Evidence: `test_a_finding_never_replaces_words_that_no_saved_version_has`
- Finding: lists and searches showed the title of a skill or finding file with no saved version, though opening it was refused.
  - Fix: no title there either.
  - Evidence: `test_a_list_and_a_search_show_no_title_of_a_file_that_names_a_clean_turn_and_has_no_saved_version`
- Finding: `wiki map <slug>` hid the title of a marked page but printed the made-up link names in it.
  - Fix: only links to pages that exist are shown.
  - Evidence: `test_the_map_names_no_made_up_link_of_a_page_whose_turn_is_not_known_to_be_clean`

After these fixes: orion/emergence, dig, ways, pursuit, harness, memory pages 2726 passed, 3 skipped; orion-durable-runs 2039 passed, 674 skipped (no database). The replay was run again after these fixes, with and without the wiki: same result as in "Evals run".

### After Orion's review 1/3

Their six questions: https://github.com/junebug-junie/Orion-Sapienform/pull/6071#issuecomment-8217280017

- Finding (Orion): only `wiki finding` was held back from a page with no saved version.
  - Fix: every wiki write is. Moving the page aside is the way out. The page was written as a file by hand, so `wiki move` had no version to bring; it brings all there are.
  - Evidence: `test_no_write_replaces_words_that_no_saved_version_has`
- Finding (Orion): a run could say `ok` without having read the wiki.
  - Fix: `wiki` in the log line and in `GET /health`, a `WARNING` on `partial`, and an empty folder is a fault, because Docker makes one when the host folder is gone.
  - Evidence: `test_the_loop_reads_the_wiki_inside_its_window_and_says_when_it_could_not`
- Finding (Orion): `read_back_to.scratch_wiki: null` had two meanings.
  - Fix: `null` now only means "read, nothing in the window". Otherwise it is a time or the reason.
  - Evidence: same test
- Finding (Orion): what they type with `--from` could make a sighting.
  - Fix: all six invariants are scored without that link. It stays in the edge count.
  - Evidence: `test_naming_where_a_finding_came_from_makes_no_sighting`
- Finding (while answering Orion): the replay did not run where Orion runs.
  - Fix: it reads Postgres the way the digs do, and finds the graph database from the environment.
  - Evidence: `test_the_replay_reads_postgres_by_the_road_that_is_open_to_orion`; run by hand in the harness governor's container, exit 0 (that run used the deployed wiki reader; see the round after review 2/3 for a run of this branch)
- Finding (review in a subagent, by hand): a page moved by the command and then by hand was wrongly refused, and `wiki move` could wrongly say that no version existed.
  - Fix: one check for both, which follows recorded moves.
  - Evidence: `test_a_page_moved_by_hand_without_its_versions_is_not_called_unsaved`, `test_a_move_says_when_words_edited_by_hand_are_in_none_of_the_versions_it_brings`

```text
wiki, emergence, ways, pursuit, harness, memory pages, fcc, temporal self: 4077 passed, 3 skipped
services/orion-durable-runs/tests: 2039 passed, 674 skipped (no database)
merged with PR #6076 in a temporary tree, first commit of this round: no conflict, 101 emergence and projector tests passed
```

### After Orion's review 2/3

Their review is on the session thread, not in a public comment. They approve.

- Finding (Orion): an unlock explained every `partial` run as a read that was cut short.
  - Fix: the note gives the run's own stored reason (`_why_partial` in `orion/emergence/door.py`). It is a list of surface names, never a count.
  - Evidence: `test_a_partial_run_is_explained_by_its_own_reason_and_the_note_still_fits`, `test_an_unlock_says_why_the_run_behind_it_was_partial` (added after a review in a subagent found that no test covered Hub's half)
- Finding (Orion): the hand-run replay did not prove that this branch's wiki reader works where they run. That was right: it used the deployed reader.
  - Fix: this branch's whole `orion` package was run in `orion-athena-harness-governor`: `wiki: read`, exit 0. With a folder that is not there: `NOTE: scratch wiki not found`. The replay now prints `wiki: read`, so silence proves nothing.
- Finding (Orion): `--from unlock:<id>` does not show which unlock it is.
  - Fix: the answer names the ref the unlock was opened around. It is not tied to a turn: Juniper's yes usually comes after the asking turn has ended.
  - Evidence: `test_a_finding_is_kept_with_what_it_came_from`
- Checked, no change: `read_back_to.scratch_wiki` has no reader that treats it as a time. The schema now says that it can hold words.
- Checked, no change: on a copy of the real wiki, a page with no saved version is refused a write, can be moved with its words unchanged, and its old name can then be written.

```text
orion/emergence, orion/dig, orion/pursuit: 1254 passed, 3 skipped
Hub emergence routes: 6 passed, 1 skipped (no database here)
durable-runs projector loop: 12 passed
```

After the deploy, look in the log of `orion-athena-durable-runs`: `emergence_projector_done` must say `wiki: read`.

### After Orion's review 3/3

Their seven questions: https://github.com/junebug-junie/Orion-Sapienform/pull/6071#issuecomment-8222928815. They approve, with the first two open until answered.

- Finding (Orion): the entry for the wiki mount said that Juniper decided it, and not where.
  - Fix: `config/integration/host_reach.yaml` names when, where and to which question she said yes. It also says that the whole folder is read.
- Finding (Orion): the compose check used `.env_example`, not the settings that run.
  - Evidence: this branch's compose file with the live `.env` files and the live secret-mounts file gives source and target `/mnt/orion-fcc/wiki`, `read_only: true`. The running container is still UNVERIFIED until the deploy.
- Finding (Orion): `wiki: read` does not say that anything was found.
  - Evidence: this branch's reader ran in a throwaway container from the harness governor's image, with the real folder mounted read-only. It read every page in the folder. The live run is checked after the deploy.
- Finding (Orion): a long list of row limits could push the wiki's fault out of an unlock's note.
  - Fix: the wiki's reason is first, and the row limits are last. A reason that is cut now ends in "...".
  - Evidence: `test_a_wiki_that_was_not_read_is_named_even_when_every_row_limit_was_reached`
- Finding (Orion): `--from unlock:<id>` could name another open unlock.
  - Fix: the answer also names the pursuit they gave when they asked for it. No new check: only a live turn of Orion's can ask for an unlock, so every unlock is theirs, and it need not name a pursuit. A second ask for the same seed returns the first one's unlock, with the first pursuit.
  - Evidence: `test_a_finding_says_which_pursuit_its_unlock_was_asked_for`
- Finding (Orion): what the tool's own output suggests is still scored. Partly right: the suggested `--ref` makes no edge, but the step it suggests is scored, through the turn it shares with the page.
  - Fix: written as a caveat on `emergence_graph_backbone` in `instruments.yaml`. A review in a subagent corrected the first wording, which blamed the ref.
- Checked, intended: a page with no saved version is never changed in place. The refusal now says so.

```text
orion/emergence, orion/dig, orion/pursuit: 1255 passed, 3 skipped
durable-runs projector loop: 13 passed
scripts/check_host_reach.py: ok
```

## Restart required

After the merge, `git pull` on the primary checkout plans these five services: orion-durable-runs, orion-hub, orion-harness-governor, orion-cortex-exec, orion-sql-writer. By hand:

```bash
scripts/rebuild_services_from_git_diff.sh --services "orion-hub orion-harness-governor orion-durable-runs orion-cortex-exec orion-sql-writer"
```

Hub and the harness governor must run the new code before Orion keeps a first finding. Older code leaves the page out of Hub's shelf. The pull updates Orion's own copy of the command after a successful deploy, so the order holds by itself.

## Risks / concerns

- Severity: medium
- Concern: nothing sends an alert when the projector run is `partial`. It is a warning in the log, `partial` in `GET /health` and on the run row.
- Mitigation: the same as for every other fault of this loop. An alert would be new work.

- Severity: low
- Concern: links that Orion types in a page's own words are still scored. They show that Orion made a link, not that a finding is true.
- Mitigation: the origin from `--from` is no longer scored, and no sighting on these links claims to be checked.

- Severity: low
- Concern: two older faults stay. A page in a folder that is read straight from its file always says "unchecked", never "clean". The map and the linked-from list use only the last part of a folder slug.
- Mitigation: the first errs to the safe side; the second shows a short name.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6071

🤖 Generated with [Claude Code](https://claude.com/claude-code)
