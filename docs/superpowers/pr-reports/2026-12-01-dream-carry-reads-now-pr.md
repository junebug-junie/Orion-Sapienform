# dream.carry reads Orion's now (#3972)

## Summary

- A dream.carry run now reads Orion's now once, just before its opening text hop: `GET /temporal-self/now?organ=dream`, stored as an `experience_shown` row with `reader_run_ref = dream_carry:<run_id>`. It reuses the day dream's reader (`app/dream_day_store.py read_now` / `record_cites`); no new client.
- The shown id and the items are kept in the run's checkpoint, so they survive every step between hop 0 and finish (no change to the carry brief).
- Hop 0 alone is shown the items with their `[experience:<id>]` tags and may return a `cites` list. orion-dream keeps only shown ids; durable-runs checks again before posting.
- When the run ends at finish (done, terminal, or past its grace), the cites (possibly none) go to `POST /temporal-self/now/use`, which closes the read. A run whose hop 0 never came back leaves the read open.
- The now unavailable: the carry runs exactly as before. A failed close is recorded, never a failed run. Flag `DREAM_CARRY_NOW_ENABLED` ships on.
- dream.cycle stays a non-reader by design; the reason is written in `config/integration/organs.yaml`.

## Outcome moved

The dream organ's carry runs become readers of Orion's now. Before this patch, only the nightly dream.day read it (live 2026-12-01: `experience_shown` for `reader_organ='dream'` has 16 rows, all `dream_day:%`). After deploy, each carry adds one `dream_carry:%` row, closed at finish, with any cites as `experience_use` rows.

## Current architecture

- dream.carry is a durable run in orion-durable-runs (`app/dream_carry_graph.py`): text hops (orion-dream, `app/carry.py`) alternate with image hops (child reverie.visual runs), then a finish step publishes the dream.
- Neither side read `/temporal-self/now`. The opening prompt used only the sleep's material.
- The dream organ's now cursor (the cut-off of its newest closed, cursor-advancing read) was moved only by dream.day.

## Architecture touched

- Contract: `orion/schemas/dream_carry.py` (`DreamCarryStepRequestV1.now`, `DreamCarryStepResultV1.now_cites`).
- Producer of the read and the close: orion-durable-runs `dream_carry_graph.py` (state keys, `next_hop` read, `finish_dream` close), wired in `admission_runtime.py` behind the flag.
- Consumer: orion-dream `carry.py` (opening prompt, cite parsing, tag stripping).
- Reader reuse: `dream_day_store.read_now` gains `run_ref` and `since` keywords; dream.day's call is unchanged.

## Files changed

- `orion/schemas/dream_carry.py`: two additive fields, each left out of the dump when empty.
- `services/orion-dream/app/carry.py`: now section in the opening prompt, optional `cites` key, `now_cites` on the result, tag stripping on every text hop.
- `services/orion-durable-runs/app/dream_carry_graph.py`: read before hop 0, checkpointed `now_*` keys, close at finish, `now_*` in run detail.
- `services/orion-durable-runs/app/dream_day_store.py`: `read_now(run_ref=, since=)`.
- `services/orion-durable-runs/app/admission_runtime.py`: `_carry_now_deps` (flag, run ref, 24 h `since`).
- `services/orion-durable-runs/app/settings.py`, `.env_example`, `docker-compose.yml`: `DREAM_CARRY_NOW_ENABLED=true`.
- `config/integration/organs.yaml`: dream organ comment: carry reads; dream.cycle exempt with the design reason.
- `services/orion-dream/README.md`, `services/orion-durable-runs/README.md`: the read, the close, the detail keys.
- `services/orion-durable-runs/tests/test_dream_carry_now.py`, `services/orion-dream/tests/test_dream_carry_now.py`: new tests.
- `services/orion-dream/evals/test_dream_carry_now_eval.py` + `evals/fixtures/now_dream_2026-12-01.json`: eval on a real 12-item now.
- `.github/workflows/orion-durable-runs-tests.yml`: runs the orion-dream carry tests and evals (they ran in no workflow before).

## Schema / bus / API changes

- Added: `DreamCarryStepRequestV1.now: list[DreamDayNowItemV1]` (text hop 0 only; validator refuses it elsewhere). `DreamCarryStepResultV1.now_cites: list[str]` (max 3).
- Removed: none.
- Renamed: none.
- Behavior changed: hop 0's prompt lists the now when one was read. Every text hop's passage and image prompt lose any `[experience:...]` tag (image prompt also loses bare `experience:<id>`); a reply that is only tags is a retry.
- Compatibility notes: both models are `extra="forbid"`. A wrap serializer drops `now` / `now_cites` when empty, so a request or result with no now is byte-identical to the old shape (checked on pydantic 2.7.4, the orion-dream pin, and the repo venv). A request *with* `now` sent to an old orion-dream is refused as `invalid_request` (terminal at hop 0, the sleep falls back to its one-paragraph story). **Deploy orion-dream before, or with, orion-durable-runs.** Channels unchanged.

## Env/config changes

- Added keys: `DREAM_CARRY_NOW_ENABLED` (orion-durable-runs, default `true`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (orion-durable-runs).
- local `.env` synced with `python scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`: yes, `+DREAM_CARRY_NOW_ENABLED='true'`. Diverged (left as is, intentional live values): `POSTGRES_URI`, `DURABLE_RUNS_GRAPH_HOST`.
- skipped keys requiring operator action: none.

## Tests run

```text
cd services/orion-durable-runs && PYTHONPATH=<wt>/services/orion-durable-runs:<wt> pytest tests -q
  1129 passed, 158 skipped
  (new: tests/test_dream_carry_now.py, 13 tests: read shown at hop 0 only, shown_id carried to finish,
   finish closes with cites / with zero cites / on a terminal finish, invented cite never posted,
   now endpoint down -> carry completes with 6 hops and no close, failed close never fails the run,
   no read past the deadline, hop 0 never back -> read stays open, flag off reads nothing,
   wired read sends run_ref=dream_carry:<run> and since=, dream.day's read still has no since)
cd services/orion-dream && PYTHONPATH=<wt>/services/orion-dream:<wt> pytest tests evals -q
  337+ passed (new: tests/test_dream_carry_now.py, 12 tests)
Same four orion-dream carry files from repo root (the new CI step): 50 passed
pytest tests/test_check_integration_seam.py orion/temporal_self/tests orion/integration -q: 394 passed
scripts/check_integration_seam.py --require-base: OK
scripts/check_definition_drift.py --gate: PASS
scripts/check_metric_lineage.py --gate: PASS
scripts/check_env_key_single_source.py: OK
scripts/check_env_template_parity.py: PASS
scripts/check_async_routes_not_blocking.py: OK
scripts/check_migration_required_by.py --base origin/main: OK
pydantic 2.7.4 scratch venv: empty now / now_cites absent from model_dump and model_dump_json; round trip OK
Imported module paths confirmed under the worktree.
```

## Evals run

```text
pytest services/orion-dream/evals/test_dream_carry_now_eval.py -q -s
  opening prompt with a 12-item now: 4756 chars (budget 7000)
  every item listed with its tag; cites == the two shown ids used (invented id dropped);
  no tag in any passage, picture prompt or the finished dream; later hops never shown the now
  Material: real sleep dc-981127ddbddf + the real now the dream organ was last shown
  (experience_shown, 2026-12-01 08:07Z, 12 items, labels rebuilt with now_label)
  1 passed
pytest services/orion-dream/evals/test_dream_carry_eval.py -q: 1 passed (unchanged six-hop carry)
```

## Docker/build/smoke checks

```text
No image build run. Import surface checked instead: orion-dream's carry.py imports only
orion.schemas.* (pydantic) plus a local copy of normalize_cite (kept equal by a test), so the
orion-dream image needs no new dependency. No deploy (task rule).
```

## Review findings fixed

- Finding: carry closes moved the shared dream-organ cursor, so a carry before dawn would shrink dream.day's view of the day (live: carries at 19:29Z, 02:15Z, 12:55Z vs day dream reads ~08:05Z).
  - Fix: the carry's read passes an explicit `since` (24 h). The server stores it with `advances_cursor=false`; cites still validate and the close still sets `closed_at`.
  - Evidence: `test_runtime_wiring_follows_the_flag_and_reads_as_an_inspection_read`, `test_the_day_dream_read_still_uses_its_cursor`.
- Finding: a terminal or grace-expired finish left the read open although hop 0 had answered.
  - Fix: `close_now` runs on those branches too.
  - Evidence: `test_a_terminal_finish_still_closes_a_read_hop_zero_answered`.
- Finding: the read ran even for a run already past its deadline (an orphan open row).
  - Fix: read only when routing to hop 0.
  - Evidence: `test_a_carry_already_past_its_deadline_reads_nothing`.
- Finding: tag stripping rewrote whitespace in passages with no tags.
  - Fix: normalize only when a tag matched.
  - Evidence: `test_text_without_tags_is_left_exactly_as_written`.
- Finding: a bare `experience:<id>` could reach the picture prompt.
  - Fix: bare tags are stripped from the image prompt.
  - Evidence: `test_a_bare_tag_never_reaches_the_picture_prompt`.
- Finding: the orion-dream carry tests and evals ran in no CI workflow.
  - Fix: new step in `orion-durable-runs-tests.yml` (already triggered by `services/orion-dream/**`).
  - Evidence: the four files pass from repo root with `PYTHONPATH=<repo>`.
- Finding: the wiring test did not check the run ref.
  - Fix: the test drives the real `read_now` through an httpx MockTransport and asserts `organ`, `run_ref` and `since`.
  - Evidence: same test as the first finding.
- Finding (Orion r1 q1): deploy order was a footgun: a new durable-runs + old orion-dream made hop 0 terminal and the sleep fell back to its story.
  - Fix: hop 0 refused with `invalid_request` naming `now` is asked again without it (log `dream_carry_now_refused_by_orion_dream`, `now_status=refused`, read never closed).
  - Evidence: `test_an_old_orion_dream_refusing_the_now_costs_no_carry` (checks the retried wire dump has no `now`), `test_an_invalid_request_not_about_the_now_still_stops`.
- Finding (Orion r1 q7): a 24 h window lets consecutive carries see the same items.
  - Fix: since = the later of 24 h ago and the dream organ's newest closed read, a carry's or the day dream's (`dream_day_store.last_dream_read`; widened in round 2 so the first carry after deploy does not repeat the morning's day dream).
  - Evidence (SIMULATED, `evals/dream_carry_now_live_read.py`, read-only): 21 real carries of the last 14 days, against the 7 real closed day-dream reads. No carry read exists yet, so each earlier carry's start stands in for its read (assumes every carry closed; 22 of 22 made all 6 hops). Under 24 h: overlap with the previous carry 0.078 mean (max 0.2), with the latest day-dream read 0.068 mean (max 0.263). With the shipped window both are 0.0, but that is guaranteed by construction (candidates need ingested_at > since, and since is the earlier read's cut-off), so it only confirms the arithmetic. The evidence is the 24 h overlap the floor removes and the cost: 0 empty nows under the shipped window; longest label 200.
- Finding (Orion r1 q6): a carried dream can quote now labels.
  - Fix: tests that an echoed label reaches the published dream without its tag, and that no outside-model module reads published dreams.
  - Evidence: `services/orion-dream/tests/test_dream_carry_now.py`.
- Finding (Orion r2 q1): tags the model echoed into its passage counted as cites, so a contract slip the code repairs could become an experience_use row and drop a surprise from Prime's hunger.
  - Fix: only the explicit `cites` key counts; prose tags are stripped and never counted.
  - Evidence: `test_a_tag_echoed_in_prose_alone_is_never_a_cite`; noted on #4120.
- Finding (Orion r2 q4): `advances_cursor=false` had no live check.
  - Fix: added to #4091's check (the next day-dream read's since is the day dream's own cursor).
- Finding (Orion r3 q1): a read that showed nothing was closed and moved the carry floor, and the coverage report counted it as "read and cited nothing".
  - Fix: a zero-item read is `now_status=empty`, never closed; the floor SQL skips empty reads. The coverage report still counts it as unclosed: ticketed as #4191 (that SQL is being rewritten in #4097).
  - Evidence: `test_a_read_that_showed_nothing_is_never_closed`; floor SQL test asserts `cardinality(event_ids) > 0`.
- Finding (Orion r3 q2): a carry could not say how much of its window it saw.
  - Fix: run detail adds `now_candidates` and `now_dropped` ("12 of N shown").
  - Evidence: `test_run_detail_says_how_many_of_how_many_were_shown`; live-read eval: the shipped window holds 1442 candidates on average (max 3254), 12 shown. That everything unshown falls behind the floor is a property of every now reader: #4189.
- Review subagent round 2 (minor): log blamed `now` for any invalid_request (now requires `now` in the reason); eval assumed every carry closed (now uses real closed reads when they exist); the floor SQL is pinned to the two dream readers (day dream and carry) in its test.
- Not fixed (documented): a crash between the GET and the checkpoint re-reads and leaves the first row open. Rare, harmless to any cursor, and dream.day has the same pattern.

## Restart required

```bash
# After merge, from the clean primary main checkout. Either order works (a refused now is retried without it); orion-dream first is cleaner:
scripts/safe_docker_build.sh orion-dream up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low. Concern: deploy order. Mitigated in code: an old orion-dream's refusal is retried without the now, so either order works; that one carry simply goes without the now.
- Severity: low. Concern: carry cites are experience_use rows read by Prime's hunger (a cited surprise leaves the hunger list) and, once output_used acts exist (0 today), by output_used grading. They are model-attested cites, like curiosity's, so they count. Mitigation: #4120 asks for one shared rule for which uses count.
- Severity: low. Concern: a carry whose read stays open (hop 0 never back, or refused) does not move the next carry's window, so the next carry is offered the same items. Intended: that model never saw them. The overlap numbers above are simulated, not live.
- Severity: low. Concern: labels are code-written (`now_label`), but they can quote stored text, including Orion's own prime_thought words and reading_turn URLs. A published dream may echo them. Mitigation: dreams stay off outside-model paths (test), but that module list is hand-written (#4160).
- Severity: low. Concern: live proof is `UNVERIFIED`: nothing is deployed. Fixed-when check after deploy: `SELECT reader_run_ref, shown_at, closed_at FROM experience_shown WHERE reader_run_ref LIKE 'dream_carry:%' ORDER BY shown_at DESC` shows rows with `closed_at` set.
- Issues: Fixes #3972 (code part). Opened #4091 (`verify-live`: live proof after deploy, including the cursor), #4120 (`design`: one shared rule for which experience_use rows count) #4160 (`follow-up`: derive the outside-model module list the privacy tests read), #4189 (`design`: unshown experiences fall behind the cursor) and #4191 (`follow-up`: coverage report counts empty reads). Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4092
