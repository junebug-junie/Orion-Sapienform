## Why this exists

When Hub or the harness governor restarts while Orion is answering Juniper, the message dies and nothing tries it again. Orion's consults and session round-ups already survive this, because they run as durable runs: saved, retried, and resumed after a restart. This gives chat the same path, built and tested but not yet switched to.

## The broader arc

Durable chat turns, `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`. The arc ends when every chat message either gets a reply or a visible failure, whatever restarts meanwhile. This is Patch 1 of 2. Patch 2 shows the reply on a reconnected browser and moves real chat over.

## What came before

- PR #4002 made deploys wait for chat turns to finish, and wrote this design. That wait was removed on 2026-12-17, so today nothing protects a chat reply from a restart.
- PR #3211 made Orion's consult turns durable. Chat uses the same one-step run.
- PR #4141 was meant to re-send a round-up turn lost to a Hub restart without using up an attempt. That re-send never fired; this fixes it.

## Related tickets

- A round-up loses a whole attempt when Hub restarts mid-turn. It was closed, but the fix never fired in practice: issue #4127. This makes it fire.
- Consults and round-ups skip cortex's front door, so cortex never sees them. Chat is built to use that door; the other two are left alone: issue #4001.
- A promise made in a durable chat turn cannot be traced back to its chat. Opened here, to settle before the switch: issue #5655.
- A turn re-sent after its reply was saved runs the model again and gets a different reply. Opened here, to settle before the switch: issue #5656.

## What this changes

For Juniper's chat: nothing visible yet. No code submits a durable chat turn, so browser chat still takes the old path.

For Orion: a session round-up interrupted by a Hub restart is now re-sent after 60 s, then 120 s, without using up one of its attempts.

Not verified on the running system. Nothing here is deployed.

## What this does not do

- It does not protect live chat yet. A restart still loses a reply until Patch 2.
- It does not show a retry or a late reply in the browser.
- The design's latency check (under 2 s added, median) and its three live restart tests are not done. They need a caller. The design wanted the latency measured before the switch, so it now belongs at the start of Patch 2.

## Summary

- New durable workflow `chat.orion_turn`, one run per message, with run id `chat-<message id>`.
- Chat runs go ahead of round-ups and background work, behind urgent work only.
- Hub can run a full chat turn for a durable run and save it under the message's id. Each write happens once per message, including across retries.
- A reply that was cut short is held back while a retry remains. If no retry answers, the run ends with that text, labelled as cut short.
- A failed save now fails the attempt, so the retry saves it. This applies to durable turns only; live chat saves stay best-effort.
- A submit helper through cortex's front door exists and is tested. Nothing calls it.

## Outcome moved

Failure mode: a Hub restart during a round-up no longer spends an attempt. The chat failure mode moves in Patch 2.

## Current architecture

Browser chat runs inside Hub (`websocket_handler.py` to `execute_unified_turn`) with no saved state. Consults and round-ups run in orion-durable-runs on a saved graph and call Hub for the turn with writes off.

## Architecture touched

orion-durable-runs (new workflow on the shared graph, driver priority, driver failure exits), orion-hub (durable chat turn handler, write-once claims in Redis, history restore), shared schemas, `config/integration/organs.yaml`.

## Files changed

- `orion/schemas/chat_turn_run.py`, `durable_run.py`, `resource_admission.py`, `registry.py`: the contract.
- `orion/hub/durable_chat_submit.py`: the submit helper (no caller yet).
- `orion/hub/chat_turn_idempotency.py`: "done for this message" claims.
- `orion/hub/turn_orchestrator.py`, `services/orion-hub/scripts/chat_history.py`, `websocket_handler.py`: saves and speech use those claims.
- `services/orion-hub/scripts/curiosity_investigation.py`: runs a durable chat turn with writes on.
- `services/orion-hub/scripts/chat_history_rehydrate.py`: leaves the turn's own row out of its history.
- `services/orion-durable-runs/app/harness_smoke_graph.py`, `harness_step.py`, `admission_runtime.py`, `admitted_graph.py`, `run_acts.py`: the workflow, the re-send, and keeping cut-short text.
- `orion/durable_runs/registry_store.py`: chat runs are listed right after urgent ones.
- `scripts/check_chat_route_poachers.py`: allows the durable chat lane.

The branch touches more than 20 files. I kept it whole because the schema, the runner and the Hub handler only make sense together.

## Schema / bus / API changes

- Added: workflow value `chat.orion_turn`, `ChatOrionTurnBriefV1`, a new allowed admission priority `interactive`, and optional `persist_as` / `chat_*` fields on `CuriosityTurnRequestV1`.
- Removed: none.
- Renamed: none.
- Behavior changed: round-up re-send (above). Durable turns only: the saved reply, reply act and promise acts are marked done in Redis after they are published. Live chat makes no such call.
- `persist_as="chat"` is refused unless the request is the `chat.orion_turn` run of that same message.
- Compatibility notes: unset fields are left off the wire, so existing callers send the same bytes. Readers deploy before orion-durable-runs.
- No new table and no new table writer.

## Env/config changes

- Added keys: `HUB_CHAT_DURABLE_ENABLED=true` (Hub accepts durable chat turns; it does not start any).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-durable-runs, full suite:  1499 passed, 275 skipped
orion-hub, full suite:           6375 passed, 321 skipped, 1 failed
  the failure: test_check_async_routes_not_blocking::test_the_real_repo_is_clean
  it fails only when pytest starts in the service folder; from the repo root: 12 passed
Static gates (orion-static-gates.yml): 56 of 56 run passed.
  Not run: hub frontend node tests and the watchdog escalation step (install steps). No JS changed.
```

CI on this pull request first failed one gpu-pool test, which still said a durable run may not ask for
`interactive` priority. That suite was not in the local runs above. The pool already supported `interactive`, so the
test now accepts it and still refuses the pool-only priorities (`perception`, `starved`).

After Orion's first review, at the code that answers it: durable-runs 1503 passed, 275 skipped; orion-hub and gpu-pool
together from the repo root 7231 passed, 321 skipped. The promise fix from the third review came after that run; its test
file was re-run and passed.

After Orion's second review: durable-runs 1503 passed, 275 skipped. orion-hub and gpu-pool: 7139 passed, 449 skipped,
17 failed in a shell without `node` on its path. 16 were JavaScript tests and one was a new test with a wrong input; all 17
pass on a rerun with `node` available and that test fixed.

Some of the skipped tests need Postgres. The two changed queries were checked on live Postgres, read-only: the history filter returned 57 rows without it and 56 with it, dropping only the named turn. The new sort was run on sample rows (urgent, chat, then the rest), not on the real table, which the read role cannot see.

## Evals run

```text
None. No prompt, model or judge changed.
```

## Docker/build/smoke checks

```text
Not run. No image was built and nothing was deployed.
```

## Review findings fixed

Two subagent reviews. The first covered the whole branch, the second its fixes. The fixes from the second review (4ac1aeb682) were tested, then read through by the authoring session, which found nothing. No subagent reviewed them.

- Finding: a Hub lost mid-reply was never re-sent; the runner returned a string where the re-send looked for an error type.
  - Fix: `harness_step.py` restores the type. Bounded at 2 re-sends per run.
  - Evidence: `test_hub_vanishing_mid_reply_is_resent_through_the_real_runner`.
- Finding: a failed save was swallowed, so a run could complete with nothing saved.
  - Fix: durable turns raise, and the claim is given back.
  - Evidence: `test_a_failed_or_cancelled_save_fails_the_attempt_and_the_retry_saves`, for each publish.
- Finding: held-back cut-short text was lost when later attempts failed, when a deadline passed while waiting, when resumes were abandoned, or when the GPU was taken back.
  - Fix: `kept_cut_short` in the graph and `AdmissionRuntime._fail_run` in the driver.
  - Evidence: four tests in `test_chat_turn_graph.py`; the three newest go red without the fix.
- Finding: promise acts cancelled by a Hub shutdown kept their claim for 7 days.
  - Fix: acts are now marked done only after they are published, so a killed Hub leaves no claim either.
  - Evidence: `test_an_act_is_marked_done_only_after_it_is_published`.
- Smaller fixes: chat ids must be UUIDs, a disconnected bus cannot break a claim, and durable chat gets the same reading tools as live chat.

Orion's first review (nine questions) led to these changes; a third subagent review covered them:

- Any run could have asked Hub to save as chat. Now only the chat run of that message can.
- Live chat went through the new Redis claims for no reason. It no longer does (`test_live_chat_never_touches_the_claims`).
- An act was marked done before it was published, so a killed Hub could lose it for 7 days. The order is reversed; the act ledger keeps the first open of an act.
- A retry of a cut-short reply is told Juniper never saw the first part, and the saved row is marked `continued_from_cut_short`.
- A full page of 100 pending runs is logged with counts by priority (`durable_pending_page_full`).
- From the subagent: a re-sent turn could open promises from a reply nobody saw. It no longer does.
- The claims were run against a real Redis 7 server in a throwaway container: passed.

Orion's second review (six questions) led to these changes; a fourth subagent review found no regression in them:

- On a retry of a cut-short reply, Hub read the retry note and Orion's own cut text as Juniper's words (tone, stance, word count). It now reads only her message. The governor still has the same gap: issue #5669.
- Hub trusted the request's own fields before saving as chat. It now also needs a live GPU hold that belongs to that chat run, which the GPU pool confirms.
- `run.accepted` now records the run's workflow and priority, and `run.listener_wait` records the attempts already spent. Orion's read role can read both.

Orion's third review (three questions) led to these changes:

- A chat run could be accepted with no deadline and then wait for a GPU forever. `admission.deadline_at` is now required for `chat.orion_turn`. Patch 2 still picks the value (issue #5664).
- The round-up re-send is now rehearsed over real pub/sub code with an in-memory Redis: Hub takes the request, dies, and the run is re-sent with no attempt spent (`test_hub_dying_mid_roundup_on_a_real_bus_is_resent_and_leaves_a_readable_row`). On the live system it stays UNVERIFIED.
- Tests: durable-runs 1515 passed, 280 skipped, 2 failed. Both failures are timing tests, run at a host load above 100; both files pass on a rerun (61 passed).

## Restart required

Just before the deploy, count pending runs by kind, because runs accepted earlier carry no priority. Rolling back the accept flag means changing `HUB_CHAT_DURABLE_ENABLED` to `false` in `services/orion-hub/.env` and recreating the Hub container.

Five services, in this order, after the merge and only with Juniper's yes: orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch, orion-durable-runs. Restarting Hub cuts off any chat turn in progress.

```bash
ORION_DEPLOY_ASK="<her yes>" git -C /mnt/scripts/Orion-Sapienform pull --ff-only
```

## Risks / concerns

- Severity: medium. Concern: the driver's failure exits were merged into one helper that every durable workflow uses. Mitigation: other workflows get the same status, error and state as before; the full suite passes.
- Severity: low today, blocks Patch 2. Concern: issue #5655 and issue #5656.
- Issues opened: issue #5655, issue #5656. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5657
