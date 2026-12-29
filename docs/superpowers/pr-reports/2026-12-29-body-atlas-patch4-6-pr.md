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

- The Body tab shows Orion's organ names, capacity sentences and portrait lines beside the ids, each with the date Orion wrote it. A line that no longer holds is marked STALE with the reason.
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

## Tests and evals

- Body atlas, dig, partition gate and schema skew: 547 passed.
- `services/orion-durable-runs/tests/test_body_voyage.py`: 8 passed. Hub Body routes, Inner Sky page and abilities catalog: 32 passed.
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

## Risks / concerns

- **A third copy of the `orion_readonly` password** (issue #3634). A password change that misses this file makes the atlas print UNREAD; it does not stop the service.
- The parts and organs views in time compare against reminiscence snapshots, which do not record what could be read that day. A change of reader is not flagged there.
- With `BODY_LENS_CACHE_ENABLED=false` the ticker is off, so `BODY_LENS_INCLUDE_WORDS=false` is not applied. Use `HUB_BODY_TAB_ENABLED=false` to close the page itself.
- A cache file written by a build with different models is left untouched when a rebuild fails, so the kill switch waits for the first good rebuild in that one case.
- **UNVERIFIED on the running system:** the container's login to Postgres, the archive filling day by day, and the page in Firefox and Safari.
