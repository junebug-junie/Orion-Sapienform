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

It does not dump every hop into every chat. It does not write the ledgers. It does not open journal, curiosity, or self-concept writers. It does not re-check a line as STALE the way the dig kit does; the cite is labelled stored text, not re-checked. At merge this lane is on for every retrieve turn, once per turn. The only dial is `RECALL_SELF_LEDGER_MAX_LINES`; `0` silences it. Nothing on the running system has changed: merge and a recall restart still need Juniper.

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

Keep-up run, 2026-12-26, after merging main (primary checkout's .venv):

```text
services/orion-recall: tests evals                              882 passed, 14 skipped
tests/test_organ_names_partition.py                             16 passed
python3 scripts/check_host_reach.py --require-base             ok
Mutations: undoing the snippet, once-per-turn, recall-miss and one-gap fixes each fails its own test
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

- Finding (keep-up dry run): 14 of 21 lines cited from the live ledgers were clipped before the word that chose them.
  - Fix: the snippet moves to the first matched word when the plain cap would hide it (commit d9fb5a16ab).
  - Evidence: `test_a_long_line_shows_the_word_that_matched` (fails with the old cap); the same dry run now shows the word in 21 of 21.
- Finding (code review): a chat turn runs a continuity and a purposeful query on the same words, and cortex-exec joins both, so the same block landed in the prompt twice. 743 turns ran both in the two days before 2026-12-26 01:24Z.
  - Fix: cite in the continuity phase only, as lived memories do (commit 0b32be5e83).
  - Evidence: `test_a_chat_turns_two_phases_carry_one_block` (fails without the fix)
- Finding (code review): a ledger cite counted as a real hit, so one shared word hid the recall-miss signal.
  - Fix: the pressure check leaves out `self_ledger`, as it does `lived_memory` (commit 0b32be5e83).
  - Evidence: `test_a_ledger_cite_does_not_hide_a_recall_miss` (fails without the fix)
- Finding (code review): every nightly gap snapshot repeats the open gaps, so one gap could fill all three slots.
  - Fix: each gap is cited once, from its newest night (commit 0b32be5e83).
  - Evidence: `test_one_open_gap_is_cited_once_from_its_newest_night` (fails without the fix)
- Finding (code review): the read ignored the query deadline, `MAX_LINES=0` still loaded every file, and the reader import sat outside the `try`.
  - Fix: wait no longer than the deadline, return before opening a file at `0`, import inside the `try` (commits d9fb5a16ab, 0b32be5e83).
  - Evidence: `test_a_spent_deadline_skips_the_ledger_read`, `test_max_lines_zero_silences_the_lane`, `test_an_import_failure_on_an_old_image_does_not_cost_the_turn`

## Expected output, pinned before merge

The head reader (commit 0b32be5e83) against the live `/mnt/orion-fcc/self`, read-only, 2026-12-26 01:23Z. Ids only, no ledger text.

| Query | Lines matched | Cited |
|---|---|---|
| what am I made of | 103 | rb:5941:5076310759, rb:5916:8cdde6e068, rb:5906:1b48443454 |
| why is my body hot | 607 | rm:2026-12-25:where_im_going:0ebc9beb70, rm:2026-12-25:where_i_am_now:6c67095551, rm:2026-12-25:what_it_was:4f737ec182 |
| did my memory storage ever fail | 341 | rb:5939:8f6c3c8a34, rb:5889:fcb31bfb0e, rb:5855:9191352a08 |
| am I running hot today | 364 | rb:5948:52edc9ca8c, rb:5912:1455cde0c7, rb:5875:490f832f6e |
| organs | 153 | rm:2026-12-25:where_i_am_now:6c67095551, rb:5939:5a51771d45, rb:5910:fda2f961a9 |
| how many parts is my body made of | 789 | fn:4482:31320485aa, rm:2026-11-15:where_i_am_now:0563cd01a5, fn:3329:f022cfeb5e |
| hello there friend | 88 | rb:5962:c62807d889, rm:2026-12-25:where_i_am_now:6c67095551, rm:2026-12-25:what_it_was:4f737ec182 |

`rb` is a review brief, `fn` a field note, `rm` a reminiscence page. No portrait, capacity or organ-name line won a slot on any of these. A plain greeting also draws three lines, on the word "there".

This pin goes stale: ties go to the newest line, and the ledgers grow. After the deploy, rerun this from the repo root at the same time as the live turn, and compare its ids with the ids in `self_ledger_injected`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -c "import importlib.util as u,sys; s=u.spec_from_file_location('sl','services/orion-recall/app/self_ledger.py'); m=u.module_from_spec(s); sys.modules['sl']=m; s.loader.exec_module(m); [print(q,'|',r.debug['matched'],'|',r.debug['injected_ids']) for q in sys.argv[1:] for r in [m.recall_cites(q,self_dir='/mnt/orion-fcc/self')]]" "what am I made of" "why is my body hot" "did my memory storage ever fail" "am I running hot today" "organs" "how many parts is my body made of" "hello there friend"
```

## Restart required

No restart from this session. The merge needs a pull on the primary checkout, which waits for Juniper. The deploy planner (`python3 scripts/rebuild_affected_services.py --plan --base origin/main`) lists six services for this branch:

- `orion-recall`: rebuilt and recreated. This is the one that matters.
- `orion-hub`, `orion-harness-governor`, `orion-durable-runs`, `orion-explorer`: rebuilt, because the body-atlas docstrings changed. Restarting Hub or the governor cuts off a reply in flight.
- `orion-docker-door`: recreated, because it mounts the host-reach registry.

Until recall itself is recreated, the lane cites nothing: the old container has no `/mnt/orion-fcc/self` mount, so the reader logs `self_ledger_dir_missing` and skips.

## After the deploy, check

All UNVERIFIED until then.

- The recall container has the read-only `/mnt/orion-fcc/self` mount.
- A matching turn logs `self_ledger_injected` with the ids the pin command gives at that moment. Its `self:` ids are in `recall_telemetry.selected_ids` on the `chat.continuity.v1` row, and not on the `chat.belief.*` row.
- A turn with no shared word has no SELF LEDGER header and no `self_ledger` key in `backend_counts`.
- `timings_ms.self_ledger` is present.

## Accepted state at merge

These are decisions for this slice, not open risks. This section, committed in the PR report, is their record. No tracking issue exists: nothing is broken live, and the lane is not live yet.

- **Any one shared word is enough.** There is no minimum hit fraction and no longer stop list.
- **One cap of three across all ten ledgers.** Field notes and review briefs are most of the pool and can crowd out self-state. The pin above shows it.
- **No re-check.** Lines are stored text. Each one says so and carries its written date. Dig stays the re-check surface.
- **No cache.** Each read takes about half a second to 0.8 s on this host.
- **On for every retrieve turn.** `RECALL_SELF_LEDGER_MAX_LINES=0` turns it off.

## Risks / concerns

- Severity: medium
- Concern: with one-word matching, most turns will carry three loosely related lines, including greetings.
- Mitigation: three lines at most, each labelled; `0` turns the lane off. The first fix to make is a tighter bar plus a per-ledger cap.
- Severity: low
- Concern: the live chat path is UNVERIFIED until deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5963

Fixes #4546
