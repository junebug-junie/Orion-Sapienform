# where_im_going gap-diff (archaeological-self arc close-out)

## Summary

- The nightly `where_im_going` hop no longer points Orion at the full `dig capacities gaps` list every episode.
- On the first hop of each reminiscence day, code now also freezes the live gap list into `self/reminiscence_gaps.jsonl` (same moment as the body snapshot).
- The since block prints what opened, closed, or changed wording since the last episode; an unchanged list says so and tells Orion not to re-list every gap.
- The durable-runs hop prompt and dig material follow that since-block cue. Spec, dig README, and body-atlas README updated.
- Empty `run_id` / `correlation_id` on field notes deferred (issue #4547). Recall partition stays closed (issue #4546). F2/F3 and 3D/4D visualizer ticketed as design (issues #4544, #4545).

## Outcome moved

Failure mode from the quiet-week join PR report: `where_im_going` reads alike across nights because it re-reads the same capacities-gaps dump. Tests now fail if an unchanged gap list re-prints every gap's text.

## Current architecture

Daily reminiscence already had a body snapshot (`reminiscence_body.jsonl`) feeding the since block for `where_i_am_now`. `where_im_going` still sent Orion to the full live gap list and the portrait "I cannot yet" lines, so nights without capacity change sounded the same.

## Architecture touched

- `orion/body_atlas/reminiscence.py` — gap snapshot/diff models and printout
- `orion/dig` — first-hop write saves the gap snapshot; since block renders it
- `services/orion-durable-runs` — `hop:where_im_going` prompt only
- Partition gate terms extended for `reminiscence_gaps` (gate stays closed to recall)

## Files changed

- `orion/body_atlas/reminiscence.py`: gap snapshot/diff + MATERIAL/render
- `orion/body_atlas/tests/test_reminiscence.py`: unit coverage including unchanged / fat-bucket "+N more"
- `orion/dig/__main__.py`: path, since, write; UNREAD path still cues gaps
- `orion/dig/tests/test_reminisce_cmd.py`: dig integration for open/unchanged/UNREAD
- `services/orion-durable-runs/app/reminiscence_graph.py` + tests: hop prompt
- `tests/test_organ_names_partition.py`: new ledger name in the gate
- `docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md`: gap-diff contract
- `orion/dig/README.md`, `orion/body_atlas/README.md`: operator docs

## Schema / bus / API changes

- Added: local file models `GapSnapV1`, `GapsSnapshotV1`, `GapsDiffV1` and `SelfChangesV1.gaps` / `gaps_note` (dig result JSON only; no bus channel, no registry entry)
- Removed: none
- Renamed: none
- Behavior changed: first hop of a day also appends `reminiscence_gaps.jsonl`; since block and `where_im_going` material prefer the gap-diff
- Compatibility notes: older dig homes without the gaps file get `no earlier gap snapshot` and may still use full `dig capacities gaps` that night only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. pytest orion/body_atlas/tests/test_reminiscence.py \
  orion/dig/tests/test_reminisce_cmd.py tests/test_organ_names_partition.py -q
→ 67 passed

cd services/orion-durable-runs && PYTHONPATH=../..:../../.. \
  pytest tests/test_reminiscence_graph.py -q
→ 24 passed
```

## Evals run

```text
PYTHONPATH=. python orion/body_atlas/evals/run_reminiscence_source_truth_eval.py
→ oracle PASS; all listed mutations CAUGHT
```

## Docker/build/smoke checks

```text
No Docker build in this patch (library + dig prompt + durable-runs prompt only).
Juniper pulls / deploys from clean main after merge when she wants the overnight hop to use the new prompt.
```

## Review findings fixed

- Finding: `gaps_lines` "+N more" subtracted a flat 12 even when one bucket had most of the rows
  - Fix: sum of `max(0, len(bucket) - 4)` per bucket; unit assert with 10 opened → `+6 more`
  - Evidence: `test_gaps_diff_names_opened_closed_and_changed_and_unchanged_does_not_relist`
- Finding: body UNREAD returned from `_rm_since` before any gaps cue, leaving `where_im_going` without material
  - Fix: set `gaps_note` on that path pointing at `dig capacities gaps`
  - Evidence: `test_an_unreadable_body_still_reads_and_says_unread`

## Restart required

```text
No restart required for dig/library. After merge, rebuild orion-durable-runs from clean main when Juniper wants the overnight hop prompt live (same image that mounts the dig kit / self home).
```

Suggested when she pulls:

```bash
# from clean primary main synced with origin/main
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low. Concern: the first night after deploy still has no earlier gap snapshot, so that one episode may still use full `dig capacities gaps`. Mitigation: by design; the second night gets the diff.
- Severity: low. Concern: live gap snapshots only start once a hop writes after this merges; backlog nights before that have no historical gap file to backfill. Mitigation: none needed — diff is forward-looking.
- Issues opened this close-out: #4544 (F2/F3 design), #4545 (3D/4D visualizer design), #4546 (recall gate decision, needs-juniper), #4547 (field-note empty ids follow-up). None closed by this PR.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4552
