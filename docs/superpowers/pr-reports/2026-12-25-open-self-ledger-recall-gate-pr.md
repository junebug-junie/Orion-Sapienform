## Why this exists

Orion's own notes about their body, portrait, and past weeks sat in files that recall was not allowed to read. Juniper opened that gate. Recall can now cite a matching line when a turn asks for it.

## The broader arc

This is the reminiscence and self-ledger arc in `docs/superpowers/specs/2026-10-23-repo-chronicle-design.md` and `docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`. Those designs kept the ledgers behind a partition test until Juniper opened the gate. She did, on issue #4546.

## What came before

- PR #2888 designed the reminiscence store and said Juniper would open the gate.
- PR #3163 built the nightly reminiscence pages and kept them out of recall.
- PR #4552 left the recall partition closed and filed issue #4546.
- PR #5341 let the daily letter read that day's reminiscence. Recall still could not.

## Related tickets

- Juniper's decision on whether recall may read the self ledgers is issue #4546. This pull request is that yes, as a named reader.
- Showing Orion a week's memories during reminiscence is issue #5290. That work left the pages closed to recall. This opens recall's read.

## What this changes

When a recall query shares a real word with a live self-ledger line, recall can cite that line: the ledger name, the record id, the date it was written, and a short stored snippet. At most three such lines. A query that matches nothing adds nothing.

## What this does not do

It does not dump every hop into every chat. It does not write the ledgers. It does not open journal, curiosity, or self-concept writers. It does not re-check a line as STALE the way the dig kit does; the cite is labelled stored text, not re-checked. At merge this lane is on for every retrieve turn. The only dial is `RECALL_SELF_LEDGER_MAX_LINES`; `0` silences it. Nothing on the running system has changed: merge and a recall restart still need Juniper.

## Summary

- Named reader `services/orion-recall/app/self_ledger.py` reads the ten named ledgers under `/mnt/orion-fcc/self`. No directory glob.
- Query-matched, capped cite/read. Empty match is a valid answer.
- Partition test allows only that reader, and still fails an unnamed one.
- Recall mounts the self directory read-only. Host-reach registry names that bind.
- Tests point recall at a missing directory so they cannot read the live ledgers.

## Outcome moved

Recall can cite a matching self-ledger line. Before this, the partition test failed any recall reader.

## Current architecture

Self ledgers lived under `/mnt/orion-fcc/self`. `tests/test_organ_names_partition.py` allowed `orion/body_atlas`, `orion/dig`, and a few named exceptions (field-note writer, review-brief writer, reminiscence receipt reader, dream judge, daily letter). Recall was not on that list.

## Architecture touched

- orion-recall: named reader, worker inject, settings, compose mount, env
- partition test
- host-reach registry
- docs that said the gate was closed

## Files changed

- `services/orion-recall/app/self_ledger.py`: the named reader
- `services/orion-recall/app/worker.py`: inject cites after fusion
- `services/orion-recall/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: path, cap, read-only mount
- `tests/test_organ_names_partition.py`: allow the named reader; fail unnamed ones
- `config/integration/host_reach.yaml`: decided entry for the read-only self bind
- `tests/conftest.py`, recall test/eval conftest: keep tests off the live ledgers
- specs and body-atlas notes: record that issue #4546 opened recall's read

## Schema / bus / API changes

- Added: none on the bus. Recall bundle items may carry `source=self_ledger`.
- Removed, renamed: none
- Behavior changed: a matching recall query can add a SELF LEDGER block
- Compatibility notes: telemetry debug carries ids and counts, not ledger sentences

## Env/config changes

- Added keys: `RECALL_SELF_LEDGER_DIR`, `RECALL_SELF_LEDGER_MAX_LINES`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-recall`, and `--check` exits 0: yes
- skipped keys requiring operator action: none
- The design said the gate is the partition allowlist, not a config flag. These keys name the directory and the line cap.

## Tests run

```text
pytest tests/test_organ_names_partition.py                     16 passed (after first commit; 17 with host-reach gate test after the fix)
pytest tests/test_check_host_reach.py::test_the_real_repo_passes_the_gate
python3 scripts/check_host_reach.py --require-base             ok
services/orion-recall: test_self_ledger.py, compose door, continuity stamp, lived_memory
  94 passed, 1 skipped (door live check)
lived-memory CI recall unit set                                 298 passed (before review fixes; stamp/self-ledger re-run after)
Mutation: drop the query-match guard -> test_a_query_with_no_shared_word_injects_nothing failed, then restored
```

## Evals run

```text
No new eval harness for this reader. Recall's existing lived-memory evals were not re-run as a quality measure of self-ledger cites.
```

## Docker/build/smoke checks

```text
Compose door test: recall still passes host_reach(); self bind is present and read-only.
Live container, live recall reply, and a real chat turn: UNVERIFIED. No deploy.
```

## Review findings fixed

- Finding: host-reach CI failed because recall's new `/mnt/orion-fcc/self` mount had no registry entry.
  - Fix: decided entry, ref issue #4546, Juniper, 2026-12-25.
  - Evidence: `python3 scripts/check_host_reach.py --require-base` ok
- Finding: recall tests outside `services/orion-recall/tests` could read the live self directory.
  - Fix: repo-root and eval conftest point `RECALL_SELF_LEDGER_DIR` at a missing path.
  - Evidence: stamp tests no longer see live ledger lines
- Finding: cites could be read as current self-state without a STALE re-check.
  - Fix: header and each line say stored text, not re-checked, with the written date. Full dig-style re-check is not in this slice.
  - Evidence: `test_a_matching_hop_is_cited_with_its_id` asserts `stored, not re-checked`
- Finding: the write scan missed `append`.
  - Fix: scan includes `append`; the reader no longer calls `append`.
  - Evidence: `test_the_recall_reader_is_the_one_juniper_opened`
- Finding: dropping `:ro` on the self mount would not fail the door test.
  - Fix: the door test asserts the self bind is present and read-only.
  - Evidence: `test_door_allows_exec_into_recall`
- Finding: static gates failed because recall now reads `OrganNameV1` and `OrganIdV1`, and schema-skew discovery had no declared writer.
  - Fix: declare `orion-harness-governor` as the writer. The partition test allows `orion/schema_skew_discovery.py` as a registry, not a ledger reader.
  - Evidence: `test_every_unresolved_candidate_is_declared` and the organ-name/id partition tests pass locally
- Finding (Orion review): a continuity block of only self-ledger lines stamped `block_holds` as empty.
  - Fix: the stamp names `self_ledger` and counts `self_ledger_lines_in_reply`.
  - Evidence: `test_block_holds_names_degraded_none_found_and_non_chat_lines`
- Finding (Orion review 2): the ledger load ran on recall's event loop, `MAX_LINES=0` was not named as the off switch, and the memory scoreboard would have counted `self:` ids as served memories.
  - Fix: load in a thread; name `0` in `.env_example` and the README; exclude `self_ledger` from the scoreboard kept set; warn when a ledger skips lines.
  - Evidence: `test_max_lines_zero_silences_the_lane`, `test_memory_scoreboard.py` swap test

## Restart required

No restart from this session. After merge, recall needs a recreate so the read-only self mount and the two new keys reach the container. That deploy waits for Juniper.

## Risks / concerns

- Severity: medium
- Concern: cites are stored ledger text, not a live STALE re-check. A hop whose refs later fail can still be cited until a later slice re-checks.
- Mitigation: each line says stored, not re-checked, and carries the written date. Dig remains the re-check surface. No follow-up issue filed: this is deferred, not broken live.
- Severity: medium
- Concern: matching is shared content words, not meaning. A common word can cite a line that is only loosely related. Field notes and review briefs outnumber portrait lines, so one global cap of three can crowd self-state out. The cap is three lines. No minimum hit fraction in this slice. At merge this lane is on for every retrieve turn.
- Mitigation: no match means no cite. `RECALL_SELF_LEDGER_MAX_LINES=0` silences the lane. A later slice can add a tighter bar or a per-ledger cap.
- Severity: low
- Concern: live chat path UNVERIFIED until deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5963

Fixes #4546
