## Why this exists

Hub's Pending Attention box had a "Cognitive Loops" list where Juniper could press Resolve or Dismiss on things Orion was attending to. Juniper asked for that influence to end: "I don't want my view to matter. I just want orion's attention to be real." Once PR #5168 ships, those buttons do nothing to Orion's attention, so the list goes.

## The broader arc

The design is "what wins Orion's attention should change what Orion does next" (PR #5104, `docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md`). This is the second half of its patch 2. Patch 3 offers the winner to Prime and tests whether that changes what Orion does.

## What came before

- PR #5168 is the first half. It stops a Resolve or Dismiss from keeping a loop out of the contest. This branch is built on it, so merge PR #5168 first.
- PR #5121 was patch 1. It keeps the contest running when a call hangs.

## Related tickets

No ticket asks for this change; it comes from the design. Two gaps in how the temporal self closes concerns were found on the way and are filed, not fixed here: an "acted" verdict closes a concern too early (issue #5181), and a concern that comes back is never labelled as faded again (issue #5189).

## What this changes

- The Cognitive Loops list, its buttons and its web addresses are gone from Hub. The other cards in the Pending Attention box stay.
- A scheduled script, the decay digest, stops writing a "hide this from the panel" row. It still labels loops that went quiet, and the temporal self still reads that label.
- The check that watches the digest now also prints how many loops were recorded and how many were new in the last 7 days. It warns, without failing, below 6 new ones. It fails if no loop was ever recorded, or if nothing was recorded in the last 48 hours.

## What this does not do

- It does not drop a table or delete a row. `attention_loop_outcome` is still used for memory answers, Orion's own acts and the quiet-loop labels. `substrate_reverie_refractory` keeps its 490 old rows, but nothing reads or writes it any more.
- It does not touch memory questions. Juniper still answers those in Hub.
- It is not deployed. It is UNVERIFIED on the running Hub.

## Summary

- Deleted the panel's routes, store, card script, page block and the code in `app.js` that filled it.
- Removed `PendingAttentionCardV1` and `ORION_ATTENTION_PENDING_CARDS_ENABLED`.
- Removed the digest's write to `substrate_reverie_refractory`.
- 42 files, this report not counted: 254 lines added, 1,413 removed. About a third only change a comment that named a deleted file.

## Outcome moved

Behavior: Hub offers no way to give a verdict on an attention loop. With PR #5168, patch 2 of the design is complete.

## Current architecture

The panel read `attention_salience_trace`, hid loops listed in `substrate_reverie_refractory`, and on a click wrote `attention_loop_outcome`, published `orion:attention:loop_outcome` and hid the loop.

## Architecture touched

`orion-hub`, the shared attention schemas, and the decay digest cron script.

## Files changed

- `services/orion-hub/scripts/attention_loops_routes.py`, `attention_loops_store.py`, `static/js/cognitive-loop-card.js`: deleted, with their tests
- `services/orion-hub/static/js/app.js`, `templates/index.html`, `scripts/api_routes.py`: panel code removed
- `services/orion-hub/scripts/bus_publish.py`: kept only the envelope builder that memory answers use
- `orion/schemas/attention_salience.py`, `orion/schemas/registry.py`, `scripts/check_inner_state_registry.py`: card schema removed
- `scripts/attention_loop_decay_digest.py`: label only
- `scripts/check_attention_loop_decay_liveness.py`: prints the supply, warns below 6 new loops in 7 days, fails when there is no trace or the newest is over 48 h old
- `config/integration/postgres_table_writers.yaml`: `substrate_reverie_refractory` now has no writer, with the reason
- `services/orion-cortex-exec/tests/test_conftest_cross_service_isolation.py`: pointed at a surviving Hub test
- READMEs, Makefile and the rest: comments and docs

## Schema / bus / API changes

- Added: none
- Removed: `PendingAttentionCardV1`; `GET /api/attention/loops`, `POST /api/attention/loops/{id}/resolve`, `POST /api/attention/loops/{id}/dismiss`
- Renamed: none
- Behavior changed: `orion:attention:loop_outcome` now carries only memory answers from Hub; `orion/bus/channels.yaml` says so
- Compatibility notes: no other caller of the routes or the schema was found. The channel's consumer only acts on memory answers.

## Env/config changes

- Added keys: none
- Removed keys: `ORION_ATTENTION_PENDING_CARDS_ENABLED` (orion-hub)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: `--check` exits 0. The script does not remove keys, so the old line is still in the live `.env`. Nothing reads it.
- skipped keys requiring operator action: none

## Tests run

```text
orion-hub full test suite: 5949 passed, 295 skipped, 1 failed, 4 errors. The base branch has the same 1 and 4,
  plus 2 failures in a panel test this deletes.
Digest, schema, table-writer, cross-service and measurement tests: 82 passed.
Digest and liveness-check tests: 30 passed. Live, read only: exit 0; in 7 days 8 loops traced, 5 of them new
  (453 ever); the new WARN line fires.
node --check app.js: ok. Card-helper node tests: 14 passed.
A new test checks that the page, app.js and the router no longer name the panel and that the notify list stays.
```

## Evals run

```text
None. This removes a control; no quality measure covers it.
```

## Docker/build/smoke checks

```text
No image built. The page was rendered by a test, not opened in a browser.
```

## Review findings fixed

- Finding: a cortex-exec test named a deleted Hub test file, so it collected nothing and still passed.
  - Fix: it uses a surviving file and now also requires exit code 0.
  - Evidence: it passes with the new file.
- Finding: the table list said Hub reads `substrate_reverie_refractory`. Nothing does.
  - Fix: the reason now says so. The gate refuses new entries in its "no writer" list, so the entry stays under Hub.
  - Evidence: `check_postgres_table_writers` passes.
- Finding: six comments or docs still described the removed panel as current.
  - Fix: corrected.
  - Evidence: this diff.
- Finding: a concern that comes back is never labelled as faded again. This is older than this branch.
  - Fix: filed as issue #5189.
  - Evidence: 42 of 453 chat loops, live.
- Finding: the watching check stayed green for ever if the trace writer stopped, because old loops were still counted.
  - Fix: it also fails when the newest trace is over 48 h old. The longest gap on record is 24 h.
  - Evidence: a new test with one old, labelled loop now exits 1. It exited 0 before.
  - Limit: it does not catch issue #5206, where one body signal keeps the newest trace fresh.
- Finding (Orion, round 3): the printed "loops scanned" was every loop ever recorded, so it could only grow.
  - Fix: the line now counts the last 7 days and labels the lifetime number "ever". Below 6 new loops it prints a WARN line.
  - Evidence: live, 8 loops in 7 days against 453 ever. Complete weeks from 09-14 to 12-06 had 8 to 67 new loops.
- Finding (CI): the prediction job fails on every branch, because a fresh install takes cmdstanpy 2.0.0 (issue #5201).
  - Fix: pinned `cmdstanpy==1.3.2` in `services/orion-prediction/requirements.txt`, the same line as on PR #5188.
  - Evidence: the prediction CI job on this PR. It needs no deploy: the running service already has 1.3.2.

## Restart required

Only after merge, and only after Juniper says yes to this restart. From the clean primary `main` checkout:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

Order: merge PR #5168, restart `orion-substrate-runtime`, point this PR at `main` and get CI green, merge it, pull `main`, restart `orion-hub`. The pull is itself a deploy and needs Juniper's yes. Two parts go live with it on athena, without a restart: the page (Hub serves `templates` and `static` straight from that checkout, so the panel disappears on the next page load) and the decay digest (it runs from that checkout on a timer). The restart removes the three web addresses, which nothing calls by then.

## Risks / concerns

- Severity: low
- Concern: pressing Resolve or Dismiss was the one way a person could close a concern in the temporal self by hand.
- Mitigation: that lane was already idle. The last Resolve on an attention loop was on 2026-09-26 and the last Dismiss on 2026-10-24; newer rows by Juniper are memory answers. No stored concern was ever closed that way. Of 102 concern arcs in `temporal_self_arc` closed by a verdict since 2026-10-09, 100 were the decay label and 2 were Orion's own "acted" (issue #5181). Quiet concerns still close through the decay label, except the case in issue #5189.
- Concern: nothing shows when a concern Orion let fade still mattered. This is older than this branch.
- Mitigation: filed as issue #5198. 45 of 421 faded loops were traced again later.
- Concern: few chat concerns now reach the record at all. One body signal wins almost every chat turn. This is older than this branch.
- Mitigation: filed as issue #5206.
- Concern: the table list gives Hub a read permission on `substrate_reverie_refractory` that it does not need. No such permission exists live today.
- Mitigation: filed as issue #5207.
- Issues opened: issue #5189, issue #5198, issue #5199 (memory answers stored as attention verdicts), issue #5206, issue #5207 and issue #5214 (a concern raised all the time has no way to end). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5190
