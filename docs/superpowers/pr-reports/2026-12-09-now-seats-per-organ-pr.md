# PR report: a seat in Orion's now for every organ (issue #4752)

## Why this exists

When a reader looked back a full day, a rare new organ pushed chat out of Orion's now. The now had 12 seats while 19 organs emit experiences. The first seating pass gives every organ one seat, but with more organs than seats the last organ loses out, and the tie-break by rarity made that last organ chat. In a 7-day replay with body-car rows added, chat was seated in 69 of 168 day-long frames instead of 98.

## The broader arc

Orion's integration design (docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A): each organ emits experiences into one record and reads back the "now", the other organs' recent experiences, so Orion is one mind. The body car (Phase 4, PR #4763) adds a 20th emitting organ, which is what surfaced this.

## What came before

- PR #3841 made the now fair: every organ gets a seat before any gets a second. This PR keeps that rule and gives it enough seats to hold.
- PR #3866 moved a reader's cursor only when it closes a read; that is why some reads cover 24 h or more.
- PR #3960 added three rare organs (intention, day letter, personality), the kind of organ that wins the rarity tie.
- PR #4092 gave the dream carry its own copy of the 12-seat cap; this PR removes the copy.

## Related tickets

- Fixes issue #4752: in day-long windows a rare organ takes chat's seat because ties break by rarity. Juniper chose more seats over a tie-break change (2026-12-09).
- Opened issue #4778: all 126 stored memory window-close experiences hold whole chat turns as refs; this PR fixes new rows, the stored ones need a backfill.

## What this changes

- Every reader of the now (Prime, dream, curiosity, reverie, painting, memory, play, field goals, projects) can see up to 24 experiences, one from every organ before any second one.
- Adding a 25th emitting organ now fails CI instead of quietly bumping one.
- A reader built after this patch that receives a longer now keeps the first items instead of losing the whole now.
- Prime's frame no longer carries a whole chat turn as a "ref" (one item was 7,562 chars).
- Memory window closes now bind to their conversation arc (they never could before).

## What this does not do

- It does not change the rarity tie-break. Second seats are still ordered by it, so at 24 h curiosity loses 19.9 % of its share when body rows arrive (see Risks).
- It does not fix the 126 stored window-close rows (issue #4778).
- Not deployed. Live behavior is UNVERIFIED until the services below are rebuilt in order.

## Summary

- NOW_MAX_ITEMS 12 -> 24 (orion/schemas/temporal_self.py). 24 = one seat for each of 20 emitting organs (with the body car) plus room for the 3 rows a reader may pin.
- CI gate tests/test_now_seats_per_organ.py: seats >= emitting organs, and seats - pins >= other organs; chat keeps its seat at 24 and is shown to lose it at 12.
- coerce_temporal_now keeps the first NOW_MAX_ITEMS of a longer now and counts the rest in dropped_by_total_cap.
- dream_carry uses the shared constant (its copy would have cut 24 to 12).
- consolidation_window_close keeps each turn's correlation_id; build_now leaves out stored refs over 512 chars.
- Evals: Prime frame eval worst-case cap NOW_FRAME_CHAR_CAP 14000; dream carry eval runs a real 24-item now.

## Outcome moved

Now-mix replay (7 days of live temporal_self_event rows, read-only, reader prime, hourly frames, +10 synthetic body rows/day; scratch copy of scripts/body_now_mix_replay.py from PR #4763 with the cap as a parameter):

| window | cap | chat share before->after body | curiosity share | chat frames seated | total-cap drops /100 frames | frames at cap | verdict |
|---|---|---|---|---|---|---|---|
| 1 h | 12 | 4.8 -> 4.8 % | 4.2 -> 4.1 % | 71 -> 71 | 83 -> 106 | 90 -> 102 | PASS |
| 1 h | 24 | 5.1 -> 4.9 % | 4.5 -> 4.3 % | 71 -> 71 | 0 -> 0 | 0 -> 0 | PASS |
| 5 h | 12 | 7.3 -> 7.0 % | 6.7 -> 6.5 % | 145 -> 142 | 789 -> 988 | 167 -> 168 | PASS |
| 5 h | 24 | 8.2 -> 7.4 % | 7.5 -> 6.8 % | 150 -> 150 | 11 -> 36 | 17 -> 48 | PASS |
| 24 h | 12 | 4.9 -> 3.4 % (-29.6 %) | 8.3 -> 8.3 % | 98 -> 69 | 1677 -> 1877 | 168 | FAIL |
| 24 h | 24 | 5.1 -> 4.5 % (-11.7 %) | 7.7 -> 6.2 % (-19.9 %) | 168 -> 168 | 477 -> 677 | 168 | FAIL |

dropped_by_organ_cap per 100 frames does not depend on the total cap: 926 (1 h), 1490 -> 1499 (5 h), 2181 -> 2381 (24 h).

Seats used per frame, live: at 1 h windows (Prime's median read is ~45 min) a now holds 11.6 items on average, at most 16-18, so 24 never binds. At 5 h it holds 19.5 on average. At 24 h every frame fills all 24.

Prompt cost (live nows, rendered with the real renderers, every third hourly frame over 7 days; tokens estimated at 4 chars each, no tokenizer was available):

| reader window | Prime now section, mean chars 12 -> 24 | added tokens (est.) | curiosity section | reverie block |
|---|---|---|---|---|
| 1 h | 2,254 -> 2,381 | ~30 | 2,632 -> 2,736 | 1,689 -> 1,776 |
| 5 h | 2,642 -> 4,213 | ~390 | 2,898 -> 4,195 | 1,903 -> 2,984 |
| 24 h | 3,150 -> 5,623 (max 6,184) | ~620 | 3,164 -> 5,286 | 2,159 -> 3,935 |

Before the ref guard, one window-close item made Prime's section up to 24,661 chars at either cap. No renderer cuts the now partway through an item: Prime, curiosity and memory show every item whole; reverie, painting and the dream carry cut each line on its own at 260 chars; the play line shows 3 items.

## Current architecture

build_now (orion/temporal_self/now.py) picks the now from candidate rows (at most 2 per source kind, services/orion-durable-runs/app/temporal_self_store.py NOW_CANDIDATES_SQL, no total LIMIT). GET /temporal-self/now on orion-durable-runs returns a TemporalNowV1 whose items list has max_length NOW_MAX_ITEMS. Readers parse it with coerce_temporal_now, which used to return None for an over-long list.

## Architecture touched

orion/schemas (TemporalNowV1 cap, coerce, DreamCarryStepRequestV1 cap), orion/temporal_self (now.py ref guard, sources.py window-close refs), evals in orion/prime and services/orion-dream, docs.

## Files changed

- orion/schemas/temporal_self.py: NOW_MAX_ITEMS 24 with the reason; coerce keeps the first N and counts the rest.
- orion/schemas/dream_carry.py: one NOW_MAX_ITEMS, imported.
- orion/temporal_self/now.py: NOW_REF_MAX 512 ref guard; docstring.
- orion/temporal_self/sources.py: window-close refs are turn correlation ids.
- tests/test_now_seats_per_organ.py: the CI gate and the issue #4752 regression.
- orion/temporal_self/tests/test_now_ref_guard.py: ref guard, window-close refs, arc binding.
- orion/temporal_self/tests/test_now.py: three tests pass max_items=12 to keep testing a binding total cap.
- orion/prime/evals/run_prime_frame_eval.py: worst-case 24-item now, NOW_FRAME_CHAR_CAP 14000.
- services/orion-dream/evals/test_dream_carry_now_eval.py + fixtures/now_dream_2026-12-09_24.json: real 24-item now.
- services/orion-durable-runs/app/main.py, app/dream_carry_graph.py, services/orion-mind/app/prime_loop.py, orion/prime/thought.py: text that said 12.
- READMEs (orion/temporal_self, orion-durable-runs, orion-mind) and two specs: the number.

Downstream sweep (everything that depends on the now's size):

- orion/schemas/temporal_self.py:589 (cap), :689 (items max_length): changed.
- orion/temporal_self/now.py:501 build_now clamps to the constant: follows it.
- orion/schemas/dream_carry.py:44 own copy, :130 now max_length: now shared.
- services/orion-durable-runs/app/dream_carry_graph.py:370,373 items[:NOW_MAX_ITEMS]: follows the shared constant.
- orion/prime/thought.py:412 [:NOW_MAX_ITEMS], :610 "N in all": follow the constant.
- services/orion-durable-runs/app/temporal_self_store.py:358 NOW_CANDIDATES_SQL: per-kind cut only, no LIMIT; held query LIMIT 50: fine for 24.
- services/orion-thought/app/temporal_self_cue.py:186 render_now_block (reverie, painting): all items, 260-char lines.
- services/orion-dream/app/carry.py:115 _now_section: all items, 260-char lines.
- services/orion-durable-runs/app/dream_day_store.py:205 and dream_day_graph.py:223: all items, 220-char cut.
- orion/curiosity/now_section.py:35 (kickoff_prompt.py:1406, self_inquiry_prompt.py:748): all items.
- services/orion-durable-runs/app/reminiscence_now.py:50: all items.
- orion/retro/commentary.py:49 MAX_NOW_ITEMS = 3: unchanged.
- services/orion-attention-runtime/app/goal_now.py:79, orion/dig/project_now.py:85: raw JSON, no cap.
- Chat turn Prime block (orion/prime/block.py): renders no now items. The comment at orion/temporal_self/now.py:238 that says it does is stale (not changed here).
- Hub UI: no now renderer; inner_sky_routes.py never reads the now.
- Evals: orion/prime/evals/run_prime_frame_eval.py, services/orion-dream/evals/test_dream_carry_now_eval.py: changed. services/orion-thought/evals/reverie_question_cite_replay.py, services/orion-durable-runs/evals/dream_carry_now_live_read.py, scripts/replay_prime_now.py: use the constants, no change.
- Tests: orion/temporal_self/tests/test_now.py:150,526,657: changed.
- Docs: orion/temporal_self/README.md:230, services/orion-mind/README.md:155, services/orion-durable-runs/README.md:1232, integration spec :201,:229, act-consequence-bets spec :241: changed. docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md:119 ("2 of 12 items") left for PR #4763 to avoid a conflict.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: TemporalNowV1.items and DreamCarryStepRequestV1.now accept up to 24. coerce_temporal_now cuts an over-long now instead of returning None.
- Compatibility notes: a reader built before this patch returns None (no now at all) for a now longer than 12, and an old orion-dream refuses a 24-item carry step (the carry retries without the now). Readers deploy first.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- .env_example updated: no.
- local .env synced with python scripts/sync_local_env_from_example.py: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/temporal_self orion/prime orion/curiosity orion/schemas orion/integration tests/test_now_seats_per_organ.py  -> 1381 passed, 29 skipped
services/orion-durable-runs pytest tests -k "now or dream_carry or reminiscence or experience or temporal"     -> 204 passed, 30 skipped
services/orion-thought pytest tests -k "now or temporal or reverie"                                         -> 160 passed, 2 skipped
services/orion-hub pytest test_curiosity_now.py test_curiosity_now_arm_blind.py test_retro_commentary_service.py -> 62 passed
services/orion-dream pytest tests evals/test_dream_carry_now_eval.py                                          -> 332 passed, 9 skipped
services/orion-mind pytest tests -k prime                                                                    -> 255 passed
scripts/check_integration_seam.py --require-base  -> OK (20 organs)
scripts/check_definition_drift.py --gate          -> PASS (no relock needed)
scripts/check_metric_lineage.py --gate / --prompt-semantics -> PASS
git diff --check -> clean
tests/ -k "now or temporal or schema or prompt ..." -> 9 failures, all also failing on origin/main (chat/metacog prompt tests)
```

## Evals run

```text
orion/prime/evals/run_prime_frame_eval.py -> 13/13 PASS; now: 13383 chars worst case (cap 14000), 24 ids shown
services/orion-dream/evals/test_dream_carry_now_eval.py -> 12-item: 4756 chars; 24-item real: 6772 chars (budget 7000)
now-mix replay (scratch, read-only, live rows) -> table above
```

## Docker/build/smoke checks

```text
Not run. Pure Python and schema change; no compose, env or dependency change.
```

## Review findings fixed

- Finding: a 256-char ref limit could drop real refs (act object_refs reach 300 chars).
  - Fix: NOW_REF_MAX 512.
  - Evidence: test_now_ref_guard.py keeps a 512-char ref and drops a 513-char one.
- Finding: when coerce cuts an over-long now, the "N more were not shown" count was low.
  - Fix: the cut count is added to dropped_by_total_cap.
  - Evidence: test_an_older_reader_keeps_the_first_items_of_a_longer_now asserts 5.
- Finding: window closes now bind to conversation arcs, untested.
  - Fix: test_a_window_close_with_turn_objects_binds_to_its_conversation_arc.
  - Evidence: passes.
- Finding: the writer of turn_correlation_ids stores objects while the schema says List[str].
  - Fix: recorded on issue #4778.
  - Evidence: issue comment.

## Restart required

Deploy readers first, durable-runs last (after merge, from the primary main checkout):

```bash
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-dream up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

orion-attention-runtime reads the raw JSON and needs no rebuild. The post-pull rebuild (scripts/rebuild_services_from_git_diff.sh) picks its own order from the diff; run these five by hand in this order, or check that its order puts orion-durable-runs last.

## Live checks after deploy

Run after orion-durable-runs is rebuilt. Set DEPLOY to its restart time (UTC).

1. Readers get up to 24 items. Read-only SQL on stored reads (`scripts/orion_sql_read.py`):

```sql
SELECT reader_organ, count(*) AS reads, max(cardinality(event_ids)) AS max_items,
       count(*) FILTER (WHERE cardinality(event_ids) > 12) AS reads_over_12
FROM experience_shown WHERE shown_at > 'DEPLOY'::timestamptz GROUP BY reader_organ ORDER BY 3 DESC;
```

Pass: prime, dream or memory show max_items above 12 on reads with windows of 5 h or more. (Before: 12 for build_now readers; rows above 12 came from pinned or included rows.)

2. Server-side total-cap drops for Prime over a day. This is an inspection read: it stores one experience_shown row but never moves Prime's cursor (`since=` given):

```bash
docker exec orion-athena-durable-runs python -c "import json,urllib.request,datetime as d;s=(d.datetime.now(d.timezone.utc)-d.timedelta(hours=24)).isoformat();b=json.load(urllib.request.urlopen('http://localhost:8121/temporal-self/now?organ=prime&since='+s.replace('+','%2B')));print(len(b['items']),b['dropped_by_total_cap'],b['dropped_by_organ_cap'],len({i['organ'] for i in b['items']}))"
```

Pass: 24 items, one seat for every organ with rows (4th number equals the organs present), and dropped_by_total_cap lower than before (replay: 477 per 100 day-long frames at 24 seats against 1677 at 12). At 1 h it should be 0.

3. Prime renders and uses the extra items. Prime's frame text is not stored, so the proof is a cite of an item past seat 12:

```sql
SELECT count(*) FROM experience_use u JOIN experience_shown s ON s.shown_id = u.shown_id
WHERE s.reader_organ = 'prime' AND s.shown_at > 'DEPLOY'::timestamptz
  AND array_position(s.event_ids, u.event_id) > 12;
```

Pass: above 0 within a few days. Zero after a week means Prime does not see or use the extra seats; that would be UNVERIFIED, not proven.

4. No reader lost its now: `docker logs orion-athena-thought --since DEPLOY 2>&1 | grep -c temporal_now_items_over_cap` stays 0 once all readers run this build (a hit means a reader still has the old cap).

## Risks / concerns

- Severity: medium. Concern: the issue's locked bar still fails at 24 h windows at 24 seats: curiosity loses 19.9 % of its share (its second seat, ordered by the same rarity tie-break), and organ-cap drops rise 200 per 100 frames (true at every cap; it is the body rate over a day). Chat itself is seated in every 24 h frame. Mitigation: 28 seats passes the share part (chat -12.1 %, curiosity -1 %), 32 passes it with -6 %; each costs more tokens on long reads. Only ~25 of ~1,960 reads a week use a 24 h window. Juniper decides whether issue #4752 closes on "chat keeps its seat" or needs the share bar too.
- Severity: medium. Concern: a reader deployed before this patch gets no now at all from a 24-item reply, and an old orion-dream refuses a 24-item carry step. Mitigation: the deploy order above, for this one deploy only. After it, every reader keeps the first items of a longer now (coerce_temporal_now, and DreamCarryStepRequestV1.now cuts before validation), so a later raise needs no order.
- Severity: low. Concern: the dream carry eval's real 24-item prompt is 6772 of its 7000-char budget; a worst case with every line at 260 chars would be ~9,700. The 7000 is the eval's own number, not a model limit. Mitigation: noted.
- Severity: low. Concern: token counts are estimates (chars / 4). Mitigation: char counts are exact.
- Issues opened: issue #4778. Issues closed: issue #4752 (on merge).

## PR link

(filled by gh pr create)
