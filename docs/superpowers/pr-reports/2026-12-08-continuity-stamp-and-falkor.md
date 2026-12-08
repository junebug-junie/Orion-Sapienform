## Why this exists

After PR #4679 shipped, Orion was still mostly hearing their own voice in the "recent thread" part of the chat prompt. On Juniper's Hub turns that afternoon, about 95% of that thread was Orion's own words. Two things caused it. A second copy of each chat turn, from the FalkorDB graph store, slipped past the new cap and showed Orion's whole old reply. And the record that should have shown this (the authorship stamp) never reached the turn log, because recall sent it back only on debug requests.

## The broader arc

The "cognition walls" design (`docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`), Epic 4: keep Orion from echoing itself. The chat prompt's recent-thread block should be mostly Juniper's words, with Orion's own past lines bounded, and every turn should record who wrote that block.

## What came before

PR #4679 added the authorship rule, the cap on Orion's share of the recent thread, the leak fix that stops Orion's old replies from showing under Juniper's label, and the stamp. This PR closes the two gaps that showed up on the running system after that deploy.

## Related tickets

Issue #4668 asks to measure Orion's own-text share in the separate "RECENT CONVERSATION" block too; this PR does not do that, and it stays open. No ticket was filed for the gaps fixed here; the evidence is in this description.

## What this changes

Once deployed, each Hub chat turn's log will show who wrote the recent-thread block and whether the cap fired. Orion's recent thread will no longer carry a second copy of a past turn with the whole Orion reply in it. The measuring script also flags any line from a source the authorship rule does not cover, so a new source cannot hide.

## What this does not do

It does not change FalkorDB use in any other recall profile. It does not touch the "RECENT CONVERSATION" block (issue #4668). It does not change cortex-exec or the governor. It is not verified on the running system until orion-recall is deployed and the measuring script shows stamped turns.

## Summary

- The recall bus reply now carries the continuity stamp (`continuity_authorship`) on every request, not only diagnostic ones. The full decision payload stays diagnostic-only.
- `chat.continuity.v1` sets `enable_falkor_chat: false`. FalkorDB chat turns copied chat-log rows and rendered untagged with Orion's whole reply. Other profiles keep FalkorDB.
- `measure_continuity_self_echo.py` counts any continuity line from a source other than `sql_chat` as unknown and flags the turn, so a second source cannot hide.
- `service_rebuild_paths.yaml`: a recall profile edit now rebuilds orion-recall (it opens those YAML files itself).
- Follows PR #4679 (Epic 4 self-echo bound), which deployed 2026-12-08 14:37Z.

## Outcome moved

- Live gap 1: 0 of ~103 harness_turn_trace rows after the PR #4679 deploy carried `continuity_authorship`. After this patch the stamp rides the reply the chat path already reads.
- Live gap 2: on Juniper's Hub turns 74e983da, beef7d21 and 4cfbce70, Orion held 0.95 of the continuity thread (45-56 Juniper chars, 1,128 Orion chars). 720 of those Orion chars were a FalkorDB copy of turn 7a687d88 with the whole reply. After this patch those lines never enter continuity; the chat-log copy renders Juniper's words only.

## Current architecture

- orion-recall `worker.handle_recall` attached `debug` only when `options.diagnostic` was set. cortex-exec `executor.py` reads `res.debug.decision.recall_debug.pcr.continuity_authorship`, so on the live path it found nothing.
- `RECALL_FALKOR_IN_CHAT=true` live. `chat.continuity.v1` did not set `enable_falkor_chat`, so the FalkorDB feed joined continuity. In fusion, falkor_chat is not a transcript source (no user-only lean), and its lines carry no author tags (counted unknown, never capped).
- Duplicate check, live data: recall_telemetry for turn 74e983da selected `7a687d88` twice (sql_chat and falkor_chat, same turn id). The FalkorDB adapter reads text back from the same chat_history_log row.

## Architecture touched

- orion-recall bus reply (`recall.query.v1` reply `debug`), recall profile `chat.continuity.v1`, measure script, rebuild-path map.

## Files changed

- `services/orion-recall/app/worker.py`: stamp-only debug when diagnostic is off.
- `orion/recall/profiles/chat.continuity.v1.yaml`: `enable_falkor_chat: false`, with the evidence in a comment.
- `scripts/measure_continuity_self_echo.py`: untagged-source lines count as unknown; `unknown_source_lines`, `turns_with_unknown_lines`.
- `scripts/service_rebuild_paths.yaml`: orion-recall reads `orion/recall/profiles/`.
- `services/orion-recall/tests/test_continuity_stamp_bus_reply.py`: regression tests through `handle_recall`.
- `services/orion-recall/README.md`, `docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md`: the reply shape, the profile change, the live evidence.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the recall reply's optional `debug` is now present on continuity replies with diagnostic off, holding only `decision.{corr_id, profile, recall_debug.pcr.continuity_authorship}`. `RecallReplyV1.debug` is already an optional dict.
- Compatibility notes: the only reader of reply `debug` is cortex-exec `executor.py`. It now also writes empty `source_gating`, `drop_counts`, `selected_summary` and `latency_breakdown_ms` into step debug on those turns (before, the keys were absent). Its readers use `.get(..., {})`; nothing treats debug presence as "diagnostic on".

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest services/orion-recall/tests/test_continuity_stamp_bus_reply.py   5 passed (4 fail on main without the fix)
pytest services/orion-recall/tests        703 passed, 2 failed (old: test_recall_policy_harness, test_recall_vector_amputation; issue #3569)
pytest tests/test_recall_pcr_contract.py  1 passed
pytest services/orion-cortex-exec/tests/test_unified_pcr_phase01.py services/orion-cortex-exec/tests/test_continuity_authorship_hoist.py   5 passed
pytest tests/scripts/test_rebuild_affected_services.py   102 passed
```

## Evals run

```text
pytest services/orion-recall/evals   72 passed
python3 scripts/measure_continuity_self_echo.py --since 2026-12-08T14:37:44Z
  5 Hub turns, 5 with a continuity block, 0 stamped, 3 with unknown lines (the FalkorDB copies)
```

## Docker/build/smoke checks

```text
Not run. Build and deploy are for after merge.
```

## Review findings fixed

- Finding: README and evidence docs were not in the commit.
  - Fix: committed.
  - Evidence: this branch.
- Finding: a profile-only edit would not rebuild orion-recall.
  - Fix: orion-recall listed as a reader of `orion/recall/profiles/`.
  - Evidence: `rebuild_affected_services.py --list-only --paths orion/recall/profiles/chat.continuity.v1.yaml` now lists orion-recall; its test file passes.
- Finding: `turns_with_unknown_lines` missed rebuilt sql_chat lines that match no pattern.
  - Fix: counts rebuilt turns with unknown chars too.
  - Evidence: script diff.
- Finding: the FalkorDB test ran only with diagnostic on.
  - Fix: it now checks the live shape (diagnostic off) first.
  - Evidence: `test_live_continuity_turn_never_fetches_or_renders_falkor`.
- Finding: the test copies cortex-exec's read path.
  - Fix: comment naming the cortex-exec side and its test. No cortex-exec edit, so this PR deploys orion-recall only.
  - Evidence: test docstring.
- Finding (accepted): cortex-exec writes four empty debug fields on continuity turns.
  - Fix: none; readers default to empty already. Listed under Compatibility notes.
  - Evidence: `executor.py` 2934-2944 uses `.get(..., {})`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-recall up -d   # from the clean primary main checkout, after merge
```

The post-pull rebuild list for this diff also names orion-actions, orion-cortex-exec, orion-cortex-orch, orion-hub and orion-thought, because they read recall profiles. Only orion-recall changes behavior.

## Risks / concerns

- Severity: low. Concern: with FalkorDB off, continuity has one chat source; if sql_chat fails, the thread is empty instead of falling back. Mitigation: FalkorDB lines were copies of the same rows, so they added no turns.
- Severity: low. Concern: live proof is UNVERIFIED until deploy. Mitigation: after deploy run `python3 scripts/measure_continuity_self_echo.py --since <deploy UTC>`; expect stamped_turns > 0 and turns_with_unknown_lines 0.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4741

🤖 Generated with [Claude Code](https://claude.com/claude-code)
