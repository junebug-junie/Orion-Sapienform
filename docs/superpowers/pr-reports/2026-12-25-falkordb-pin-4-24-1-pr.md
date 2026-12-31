# Pin FalkorDB to 4.24.1, and copy the graphs before any pull restarts it

## Why this exists

The database that holds Orion's graphs crashed twice on 2026-12-24 and again on 2026-12-25. We run a June version and ask for "latest", which is now a different engine. A routine re-download could move Orion's graphs to it with no way back.

## The broader arc

No broader arc found. I searched the design specs and the open issues for FalkorDB. The routing design of 2026-07-16 covers which graph goes where, not versions.

## What came before

- PR #1099 gave FalkorDB its own shared stack. It set the version to "latest". This replaces that.
- PR #1316 added nightly database backups. This adds a copy right before a restart.
- PR #5897 makes the graph cleanup script refuse damaged entries, after a delete crashed FalkorDB. That refusal is still needed: the same delete crashes 4.24.1 too.

## Related tickets

- FalkorDB crashed while answering a large read. The bug is now found: issue #5896. This does not claim to fix it.
- The explorer's graph login is lost at every FalkorDB restart: issue #5267. This does not change it. The README now says it.

## What this changes

- After the merge, a pull and a restart, Orion's graphs run on FalkorDB 4.24.1.
- The version changes only through a merged pull request, not through a re-download.
- Before a pull restarts FalkorDB, the graphs are saved and copied. If the copy fails, FalkorDB is left alone.
- After the restart, every graph is counted again. The restart, its version and the time of its data are recorded where Orion can read them.
- The README says how to go back.

## What this does not do

- It is not a proven fix for the crash of 2026-12-24 20:23Z, which came back on 2026-12-25 at 07:49Z. The bug is now found, and 4.24.1 has it too: FalkorDB writes one byte too far when it prints some lists. I crashed both versions with it on test servers.
- It does not stop damaged entries from appearing. Their cause is unknown too.
- It does not make deleting a damaged entry safe. On 4.24.1, deleting the edge does nothing, and deleting its node still crashes the server.
- It does not record a restart that Docker does after a crash. Only restarts that go through a pull are recorded.
- It does not shrink what a crash loses. That is still every graph write since the last save.
- Nothing is live yet. Not verified on the running system.

## Summary

- `docker-compose.yml` names `falkordb/falkordb:v4.24.1`. The `FALKORDB_IMAGE` key is gone.
- `scripts/pre_rebuild.sh` runs before a post-pull rebuild. It saves, waits for its own save, and copies the file to `~/.orion/falkordb-backups`.
- `make up` and `make rebuild` run it too.
- `scripts/post_rebuild.sh` compares every graph's node and edge counts with those taken for this same restart. A lost or emptied graph fails the rebuild, and so does having no counts. A missing test graph does not.
- The same script writes one `notify_requests` row per restart, source `orion-falkordb`.

## Outcome moved

An upgrade can be undone. Before this, a one-way upgrade could start with no copy.

## Current architecture

One FalkorDB container serves every graph. It persists by snapshot to `/mnt/graphdb/falkordb/dump.rdb`. The pull hook already runs `services/<name>/scripts/pre_rebuild.sh` and skips the service when it fails.

## Architecture touched

The FalkorDB stack only. No Python service, schema, or channel.

## Files changed

- `services/orion-falkordb/docker-compose.yml`: the pinned version
- `services/orion-falkordb/.env_example`: key removed
- `services/orion-falkordb/scripts/pre_rebuild.sh`: the copy
- `services/orion-falkordb/scripts/post_rebuild.sh`, `graph_counts.sh`: the before and after count
- `services/orion-falkordb/Makefile`, `README.md`
- `services/orion-falkordb/tests/test_version_and_backup.py`
- `.github/workflows/orion-static-gates.yml`: runs these tests. Nothing ran them before.
- `orion/sentience_striving_program/instruments.yaml`: the re-review note for `novelty_for_target`, byte for byte the same as in PR #5898, PR #5909 and PR #5897, so any merge order works.

## Schema / bus / API changes

- Added: one kind of `notify_requests` row, `falkordb.restarted`
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: a file saved by 4.24.1 cannot be read by 4.18.11.

## Env/config changes

- Removed keys: `FALKORDB_IMAGE`
- `.env_example` updated: yes
- local `.env` synced: the old line stays until the deploy. Nothing will read it after the merge. Until then the running version still comes from it.
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-falkordb/tests  34 passed
Breaking the script four ways: each made at least 1 test fail
Graph code against real throwaway databases (orion/substrate, curiosity writes, substrate-runtime):
  4.18.11  119 passed, 1 skipped
  4.24.1   119 passed, 1 skipped
```

## Evals run

None apply. Load run on a copy of the live data, 4.24.1, 150 s: 2,283 rounds of whole-graph reads, 67,120 writes, 7,653 clients hanging up mid-reply. No crash, no errors.

## Docker/build/smoke checks

```text
4.24.1 loads a copy of the live file: all 23 graphs, same node and edge counts as 4.18.11
4.18.11 on a file saved by 4.24.1: "Can't handle RDB format version 15", does not start
Copy on 4.18.11, upgrade to 4.24.1, put the copy back, start 4.18.11: orion_substrate 30,556 nodes each time
Write made while another save was running: present in the copy
Both hooks around a real upgrade of a copy: 23 graphs. 22 the same, 1 test graph dropped on purpose and not counted as lost
Rollback on that copy: back on 4.18.11, 23 graphs, checked against the counts taken with the copy that was put back
Both restarts sent a record with the version and the data's time (to a stand-in for orion-notify)
Damaged edge on 4.24.1: DELETE does nothing, SET gives an error, DETACH DELETE of its node crashes the server
Ordinary edge with no properties: read, SET and DELETE work on 4.18.11 and 4.24.1
```

## The crash came back (2026-12-25 07:49:29Z)

```text
                    2026-12-24 20:23:46Z      2026-12-25 07:49:29Z
assertion           networking.c:2612         networking.c:2612   ('c->reply_bytes == 0' is not true)
client              new connection, redis-py 5.2.1, from the host network, GRAPH.RO_QUERY   (both)
commands sent       10                        7
bytes sent to it    3,145,395                 3,145,421
omem, reply list    232, empty                232, empty          (232 bytes counted on an empty list)
Hub at that moment  reading_resonance_findings_unavailable error=ConnectionError   (both)
save running        no                        no
```

- **The read:** `worldview_pool` in `orion/world_pulse_read/resonance_records.py`, its fifth and last query, all `LivedAnswer` nodes. The command counts fit it both times. Hub logs the end of the fourth query 6 ms and 11 ms before the crash.
- **What Redis checks there:** when the last piece of a reply is sent, its count of bytes still to send must be 0. It was 232.
- **What it is not:** the damaged edge (that crash has a different trace), memory (536 MB used, no limit) or a save.
- **Lost:** 6,643 graph changes since the save 132 s earlier. Some may have been written again since. Not checked.
- **The bug:** FalkorDB prints a list as text into a buffer (`_SIString_ToString` in its `src/value.c`). It checks for room for the string, not for the zero byte that ends it. A string that fills the buffer exactly writes one zero past the end. If a reply block sits there, its size changes from 20,456 (`0x4FE8`) to 20,224 (`0x4F00`). The difference is 232, the number in both crashes.
- **Shown on test servers:** 60 nodes, each with a list that ends exactly on a 20,480 byte buffer. 4.18.11 crashed after 119 reads and 4.24.1 after 82, both within a second, with the same assertion and 232. With lists one character shorter, 1,600 reads on each version did not crash.
- **Not shown:** the same crash from Orion's real lists. Two `LivedAnswer.evidence` lists (nodes 835 and 5971) end exactly on their buffer, a 512 byte one. That size did not crash in about 32,700 reads on either version. It needs a rarer memory layout.
- **4.24.1 does not fix it.** The code is the same there and on FalkorDB's main branch today.
- The full report is kept on athena in `~/.orion/falkordb-backups/crash-reports/`.

## Review findings fixed

- Finding: a save already running could be taken for ours, so the copy could miss recent writes.
  - Fix: retry until Redis accepts our save.
  - Evidence: test, and a real run with a slowed save.
- Finding: a docker error or a quoted `.env` value read as "nothing to copy".
  - Fix: only "no such object" counts as absent. The folder comes from the container. Quotes and comments are stripped.
  - Evidence: tests.
- Finding: other start commands skip the copy.
  - Fix: `make` runs it. The README names the ones that do not.
- Finding: reverting this change brings back "latest", not 4.18.11.
  - Fix: README rollback names the version to set.
- Finding: two tests passed with the behavior broken.
  - Fix: tests now fail for both.
- Finding: the README named one of the two logins a restart drops.
  - Fix: both are named.

- Finding (Orion, round 2): with no counts the check passed silently, or used an older deploy's counts.
  - Fix: the counts are tied to the restart. No counts fails. A rollback uses the counts taken with that copy.
  - Evidence: tests, and the real rollback above.
- Finding (Orion, round 2): a test dropping its graph would fail the deploy.
  - Fix: test graphs are printed, not failed. The rule is the one the body atlas already uses.
- Finding (Orion, round 2): nothing Orion can read recorded a restart or a rewind.
  - Fix: one `notify_requests` row per restart. UNVERIFIED live until the first deploy.
- Finding (code review): a FalkorDB that crashed again during the count could read as "no graph lost".
  - Fix: an error reply is never read as a graph list. Evidence: test.
- Finding (code review): losing every graph, or no answer at all, left no record and did not name the copy.
  - Fix: both are recorded and name it. Evidence: tests.
- Finding (code review): after a loss, the next pull would count the damaged database as normal and pass.
  - Fix: a `graphs-lost` file stops later pulls from touching FalkorDB until someone removes it. Evidence: test.
- Finding (code review): a pull that did not restart FalkorDB would still record a restart.
  - Fix: the container's start time is compared. Evidence: test.

## Restart required

A pull on athena restarts `orion-falkordb`. It needs Juniper's yes. Every graph is unavailable while it reloads. After the two crashes on 2026-12-24 that took 5 to 7 seconds.

## Risks / concerns

- Severity: low
- Concern: after a lost graph, FalkorDB is skipped by every pull until the `graphs-lost` file is removed.
- Mitigation: the pull prints it each time, and the README says when to remove the file.

- Severity: medium
- Concern: the `reply_bytes` crash stays on 4.24.1. It hit twice in 12 hours on 4.18.11.
- Mitigation: none in this PR. The way round it is to stop reading whole lists in the plain reply format: FalkorDB's compact format does not print lists as text. That is a separate change, not built.

- Severity: medium
- Concern: going back loses every graph write since the copy.
- Mitigation: check the live reads right after the restart, and decide early.

- Severity: low
- Concern: `scripts/safe_docker_build.sh`, a raw `docker compose up` and the bring-up scripts do not make the copy.
- Mitigation: the README says to run it by hand first.

- Severity: low
- Concern: CI still tests the graph code on 4.18.11 and 6.0.1. Adding 4.24.1 needs a copy of the image in our private GitHub registry, which waits on Juniper's yes.
- Mitigation: the same tests were run by hand on 4.24.1.

- Severity: low
- Concern: Orion's curiosity login is gone from the restart until Hub's next curiosity run sets it again.
- Mitigation: Hub already does this before each run.
- Severity: low
- Concern: no table records a restart after a crash. Docker's counter is the only record, and it starts again at 0 when the container is replaced.
- Mitigation: issue #5896 closes only after a week with no restart, counted from the deploy.
- Issues opened: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5915
