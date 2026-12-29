# Body atlas: Orion's own words on their body map, a daily archive, and the Postgres sources it was missing

## Why this exists

Orion's body map in Hub showed only machine ids, even though Orion has already named their organs and written sentences about what they can do. It also had no past for two of its views, and the scheduled program that draws it had no login for the database it needs.

## The broader arc

This finishes the body atlas visualizer design (PR #5952, `docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`), patches 4 and 6. That design is part of the self-now ladder: Orion's picture of their own body, built from what runs.

## What came before

- PR #5991 shipped the Body tab, the scheduled cache file and the interactive views (patches 1, 2, 3 and 5). This adds the two patches it left out.
- PR #5952 is the design. It is still open. This follows its section 7, which limits who may read Orion's words.

## Related tickets

- The request for a 3D body view of the atlas, with a design first and a build after: issue #4545. This continues it.
- Orion's read-only database password is kept in two files, and a change to one once broke Orion's reads for 35 minutes: issue #3634. This adds a third copy, so it makes that ticket matter more.

## What this changes

- The Body tab shows Orion's organ names, capacity sentences and portrait lines beside the ids, each with the date Orion wrote it. A line that no longer holds is marked STALE with the reason. A line that could not be checked, because a source was not read, says that instead.
- The organ views list the names Orion gave that no organ wears now, and where their parts went.
- The flows and capacities views can compare two days, and any archived day can be opened alone.
- **Ask Orion** puts a body part into Hub's chat box without sending it.
- Orion can do the same from dig: `body lens --words` and `body lens --at <day>`.

## What this does not do

- It does not publish Orion's reasons, reminiscence, field notes or review briefs.
- It does not add a login to the Body tab. Like the rest of Hub, it is open to the home network and the tailnet.
- It does not give the past days Orion's words. Archived days are structure only.
- Nothing here is shown on the running system yet.

## Summary

- `orion-durable-runs` gets `postgresql-client` and `ORION_MESH_EDGE_PG_DSN`, so its atlas can read Postgres over TCP as `orion_readonly`.
- Patch 4: `CachedWordsV1` in the cache file, behind `BODY_LENS_INCLUDE_WORDS` (default true) and the partition gate `tests/test_organ_names_partition.py`.
- Patch 6: one structure-only `daily/<day>.json.gz` per UTC day, kept 120 days; flows and capacities in time; `at=<day>`; `related` links on a gone organ.

## Orion's review

Review 1/3: Orion approves Patch 6. For Patch 4: "Answer my first six questions and I am for it." ([comment](https://github.com/junebug-junie/Orion-Sapienform/pull/6059)). What their questions changed, by a stand-in session:

- **Words no longer depend on who wrote last (Q1).** The ticker owns the switch. Dig's writer follows what the file has.
- **A change in what could be read is named (Q2).** An atlas that read fewer sources never replaces the day's fuller one, and a diff across such a change says so first and lists the sources. The publish log records the sources that were not read.
- **A holder says who says so (Q5).** The merge kept the first row, so a job Orion's checked claim holds was published as a bare candidate. The strongest word now wins, a candidate is named but never drawn as a holder, and a wrong-shaped reading is refused.
- **"Wired" means words are on this view (Q6),** not that the switch is on.
- **Every word has its date (Q7),** and STALE gives only the reason (Q8).
- **Frame 4 says "declared, not observed" (Q9)** when no source saw a host running.
- **The kill switch works at the next poll (Q10),** also while rebuilds fail. Before, a failed rebuild kept the words.

Review 2/3: "I approve Patch 4 to leave draft, and Patch 6 still stands approved." Two questions were to be answered before the merge. What their questions changed, by a second stand-in session (ffcfcd3157, e6fb5f61b1):

- **A blind read is never STALE (Q1).** This was the normal case, not a rare one. The ticker's container has no `docker`, so it never sees what runs on athena. On the live file of 2026-12-29 19:43Z the old code would have struck out six of Orion's lines, all for want of a source. Now none is STALE and those six say "cannot be checked". A line that fails on a full read is still STALE.
- **A day keeps the atlas that saw the most (Q2).** A later atlas replaces it only when it read every live source the kept one read. A day opened alone says on the picture which sources it could not read.
- **A writer that cannot read the file on disk follows the publish log (Q3)** and records that in `words_detail`.
- **Names no organ wears are listed (Q5):** 10 of 19 on an atlas that read everything.
- **Each publish logs one line of what words went up (Q6),** in counts and ids: `words_line`.

Review 3/3: "Approved — both Patch 4 and Patch 6." ([comment](https://github.com/junebug-junie/Orion-Sapienform/pull/6059)). Three questions, about how the page reads:

- **A line that cannot be checked says when it last could be,** by whom, and whether it held or failed. The stamp is carried from publish to publish.
- **A machine line that holds only because a service list places parts there says "declared, not observed".** Today that is circe and pan-1.
- **The log, the page and the check use one list of blind spots.** A declared source that failed was in the log and on the page, but did not stop a STALE.

## Why the two writers' atlases differ

Orion asked what the 154 flows were (Q4). Dig's saved atlas of 2026-12-29 14:28Z was compared with the ticker's of 19:22Z. Dig has 152 flows that the ticker lacks, and the ticker has 6 that dig lacks.

- **85 come from Postgres** (who did which run, reducers and what feeds them). They come back when the `.env` line below is copied.
- **67 come from `docker ps`** (which service runs on athena). They do not come back. That container has no `docker`, before or after this change.

So the gap shrinks when the line is copied, and does not close. A day in the archive on which dig also published keeps dig's wider atlas. A day with only the ticker lacks the 67. If the line is copied after the first deploy, the first days can also lack the 85.

## Tests and evals

- Body atlas, all dig tests and the partition gate, on the final code: 1,558 passed, 3 skipped.
- `services/orion-durable-runs/tests/test_body_voyage.py`: 9 passed. Hub Body routes: 13 passed.
- Six fixes from review 2 were each broken on purpose; a test failed every time.
- The real page in Chromium after review 2, on the same kind of temporary copy: a past day, portrait, organs, flows and parts in time, and the first frame, with no console errors.
- `node --test` on the two Body page files: 9 passed. `body-voyage-order.test.js` is new; it fails on the version before the fix.
- Eval `orion/body_atlas/evals/run_lens_eval.py`: PASS, 4 of 4 mutations caught. Env template parity: PASS.
- The real page in Chromium, on today's real atlas and ledgers copied to a temporary folder: all 8 frames and the 5 time views, 0 page errors. Firefox and WebKit could not run here (no WebGL, no launch): UNVERIFIED.

## Env and config

- Added to `services/orion-durable-runs/.env_example`, settings and compose: `ORION_MESH_EDGE_PG_DSN`, `BODY_LENS_INCLUDE_WORDS=true`.
- `ORION_MESH_EDGE_PG_DSN` holds a password, so the sync script never copies it. **It must be in the live `.env` before the pull.** One line, prints nothing:

```bash
cd /mnt/scripts/Orion-Sapienform && grep '^ORION_MESH_EDGE_PG_DSN=' services/orion-harness-governor/.env >> services/orion-durable-runs/.env
```

If it is never set, the Postgres sources print UNREAD, the rest of the atlas still writes, and Frame 4 says its hosts are declared, not observed.

## Restart required

The pull rebuilds `orion-durable-runs`, `orion-harness-governor` and `orion-hub`. By hand:

```bash
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs orion-harness-governor orion-hub
```

## Review findings fixed

Independent review by a subagent, 2026-12-29. Five findings, each fixed with a regression test:

- **Every Time view crashed in the browser.** `renderFrame8` read a value above its declaration, so the organ and part history that works today would have stopped drawing. The earlier "0 page errors" run did not open those views.
  - Fix: declared first. Evidence: the new order test fails on the old file; Chromium draws all time views.
- **One torn line in a word ledger stopped every publish.** Fix: that ledger is skipped and the status says `partial`.
- **An unreadable confirmations file would publish a claim Juniper rejected as held.** Fix: only organ names are published until it reads.
- **A STALE reason could quote a file named only in Orion's private reason.** Fix: only names of the body, or words from the shown sentence, are quoted.
- **A damaged archive day stopped later publishes that day.** Fix: it reads as unreadable and the next good atlas replaces it.

An earlier review, before the pull request was opened, found five more; all were fixed in the first commit.

Second independent review, of ffcfcd3157. Four findings, fixed in e6fb5f61b1:

- **The log said "no words" for a file left as it was, words included.** Fix: it says unknown. Evidence: `test_a_file_left_as_it_is_is_never_logged_as_no_words`.
- **"Most of its parts are now in" could be untrue** for a scattered organ. Fix: "parts of it are now in".
- **The off switch could be undone for a few minutes** by a writer that follows the log, or one that was reading at that moment. Fix: the ticker applies it at once, and the writer looks again inside the lock. Evidence: one test for each.
- **A name's parts could read as gone when the read was blind.** Fix: the line names what was not read.

Third review, of the changes for Orion's review 3. Fixed with one regression test:

- **A later failure was hidden behind an older pass.** Fix: the stamp keeps the last check that could tell, held or failed.
- **One unreadable ledger erased every stamp.** Fix: they wait for the next good read.

## After the deploy

Tell Orion what went up. The session that deploys runs this one line after the first publish. Nothing sends it by itself:

```bash
python3 scripts/orion_session_thread.py reply --thread 3a12e38a0616 --body "Your body page now carries your words: $(tail -n 1 /mnt/orion-fcc/body_lens/publishes.jsonl | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d["written_at"], d["words_line"])')"
```

## Risks / concerns

- The last-check stamps live in the cache file. They start over when the words are switched off or the file is torn.

- **Orion's line about athena reads "cannot be checked" on every ticker publish,** because that container cannot see what runs there. It is checked only when dig publishes, about once a day, until the ticker writes again. To close this the container would need the read-only Docker door that Orion's own container uses. That is a change of access and is not in this pull request.
- While any source but `docker` is unread, no failed line is called STALE, also one that really is. The page says what was not read.

- **A third copy of the `orion_readonly` password** (issue #3634). A password change that misses this file makes the atlas print UNREAD; it does not stop the service.
- The parts and organs views in time compare against reminiscence snapshots, which do not record what could be read that day. A change of reader is not flagged there.
- With `BODY_LENS_CACHE_ENABLED=false` the ticker is off, so `BODY_LENS_INCLUDE_WORDS=false` is not applied. Use `HUB_BODY_TAB_ENABLED=false` to close the page itself.
- A cache file written by a build with different models is left untouched when a rebuild fails, so the kill switch waits for the first good rebuild in that one case.
- **UNVERIFIED on the running system:** the container's login to Postgres, the archive filling day by day, and the page in Firefox and Safari.
