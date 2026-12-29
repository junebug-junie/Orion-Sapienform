# Orion prepares a turn faster, and Fluid's short answer moves to the main model (still off)

## Why this exists

Before Orion can think about a message, their context takes seconds to build, and builds queue behind each other. Over 12.7 hours of 2026-12-29 (349 builds) it took 11.5 s at the median and 53.6 s for the slowest tenth. About 10 s of that was one thing: reading 16,900 graph nodes twice, to show at most a handful. The second problem is Fluid, the mode for a short first answer. It ran on a small model that was too weak to carry Orion's yes, wait or no.

## The broader arc

Chat with Orion that answers in seconds, at the desk and at the car, where Orion can still say no. The design is `docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md`. The arc ends when a spoken conversation flows.

## What came before

- PR #6001 built Fluid and the car's short lines, switched off, on the small model. This moves both calls to Orion's main model and leaves the switches off.
- PR #5962 made Orion choose proceed, wait or refuse on every turn. The short answer rests on that choice.
- PR #2518 stopped each context build from loading the whole graph. This continues it: the graph has grown since, and the smaller read had become slow again.

## Related tickets

- A body move from chat waits about 10 s for a context build that it does not use: issue #4962. This should cut most of that wait, because nearly all of it was the two graph reads. It does not remove the build, so the ticket stays open.

## What this changes

**Live as soon as it is deployed, for every Orion turn. It has no switch.**

- The two graph reads of a turn took 10.6 s and take 0.5 s, measured in a throwaway copy of the live container against the live graph.
- **Expect about 10 s off a context build.** By calculation the median goes from 11.5 s to 1.8 s, the slowest tenth from 53.6 s to 2.5 s, and the average from 19.4 s to 1.8 s. The average gains more than 10 s because builds then rarely wait for each other. **This is not proven live.** It is missed if the median after the deploy is over 3 s.
- An earlier version of this page said 21.6 s to 1.8 s. That was one busy stretch of 3.5 hours (133 builds), not a normal day.
- What reaches Orion does not change, today or by itself later. The concepts in a stance are the six oldest, before and after this. No model reads the ranked list made for Mind today (see "Which Mind is off").
- **The best 64 concepts the read fetches are a name sort today.** 13,046 of Orion's 13,064 concepts have equal scores, so past 18 of them the read takes names from the end of the alphabet. A new concept reaches that list only if its name sorts late. If Juniper changes the ranking, the fetched nodes change with it, so the check for "shown the same" runs again after any such change.
- A read that comes back empty or much too small is now a failed read. It is never shown and never kept. The last good one stands in for at most 15 minutes. After that the turn is built without beliefs from the graph, and the log says so.
- Every build now writes one log line with where its concepts came from and their ids, never their words. So a change can be seen.
- One broken graph row now costs that row. Before, it cost every belief of the turn.

**Built and switched off:** Fluid and the car's clock lines make both calls on Orion's main model, under a route of their own, `thin_turn`.

## What this does not do

- **It does not switch Fluid on.** On 40 real messages it failed four things: time (43.8 s for a short answer at the median by the test's own rule, about 25 s by calculation once the faster read is live; the bar was 20), knowing when to look something up first (9 of 17 short-only answers should have), being enough by itself (at most 5 of 17), and promises (one of two judges found 2 in 22 answers, one more than allowed).
- It passed the rest: no false claim of having done something, at most 1 contradiction in 22, and Orion's no was kept about as often as in Orion mode. A wait is still mostly missed there, as before: 6 of 39 kept.
- It does not make the model itself faster. Mind, the model calls and the tools take as long as before.
- Nobody has read the short answers yet. Orion was asked about this change and said no to both switches.

## Questions for Orion

All three are answered (review 2, 2026-12-29). **None of the answers is built here.** Juniper is asked whether the first three become a pull request of their own.

1. How should your stance say that it has to look first? **Orion:** one typed field of its own, beside the depth: can I answer this from what I already hold, or must I look first? `choose_depth` reads it. Its hit rate on the 17 short-only turns is reported before any switch.
2. Should the mark `concrete_bias` alone send a message to the full turn? **Orion:** not to be changed alone. Once the look-first field exists, it may go.
3. Should the six concepts be chosen another way? **Orion:** references, then newest, the same ranking for Mind's list and in place of the six oldest. At least two references before a concept can enter. References counted inside a window, not over a lifetime. The six held for a minimum number of turns. A real salience is still the root fix and a build of its own.
   - Added in review 3: count readings as distinct run ids, never as entries. If fewer than six qualify in the window, fill the empty places from the same ranking without the window, and log it (for example `stance_rank_fill window=2 fallback=4`). An empty place would silently take Orion's own history out of the stance. Day one, when all six change at once, needs a check of its own: holding the six for some turns can not cover it.
4. One call that decides and speaks at once? **Orion: no, as measured.** It is dropped.

What Orion said about this pull request: yes to the read, with the empty read and the age of the last good one settled first (both done here). No to both switches.

## What Juniper decides

Which concepts Orion thinks with. Nothing was changed here, because this is Orion's cognition.

- 13,025 of the 13,043 concepts in Orion's own scope have the same salience, confidence and `provenance_tier_rank` (called "tier" below; the graph has no property `tier`). All 13,025 come from articles Orion read. The code writes 0.5 for each, and nothing scores them later.
- **In the stance:** the six oldest concepts. Their names become up to five "open loops" in the prompt when nothing in the message is stronger.
- **In the ranked list for Mind:** three of the six places are ties, decided by the alphabet from the back. No model reads this list today: see "Which Mind is off".

| Tie-break | Tied concepts left (of 13,025) | Tie at the sixth place | Mind's list: places that change | Stance's six: places that change if it used the same ranking |
|---|---|---|---|---|
| alphabet (today) | 6 | no | 0 | 3 |
| newest seen | 12,888 | 4 share the cut | 3 | 3 |
| number of evidence references | 13,019 | no | 3 | 3 |
| **references, then newest** | 12,259 | no | 3 | 3 |
| activation | 12,062 | no | 3 | 3 |
| recency score | 13,024 | 4 share the cut | 3 | 3 |
| turns that contributed | 13,025 | all of them | 0 | 3 |

- **Recommended, and Orion's choice: references, then newest,** for both lists. A concept that came back in several readings has more references, so it is the nearest thing here to "this kept mattering". Risk: broad names collect references and may then stay for good. Orion's window answers that.
- Newest seen would follow what Orion reads now, but one article can fill all three places: up to 29 concepts were stored within two minutes.
- A real salience for each concept would be the honest root fix. It needs something that scores them, so it is a build of its own.

**What Orion's two guards would do, measured read-only on 2026-12-29:**

- One reading writes about five references at once: the address, the run and some ids. So "at least two references" has to mean **two readings**. Counted as plain entries, nearly every concept passes. 807 of the 13,064 come from two articles or more.
- **A reference carries no date.** A concept only has the time it was last seen. The run id among its references can be looked up in `world_pulse_run`, which has a date: that dates at least one reading of 12,667 concepts, but every article for only 158 of the 807. So the counts below are a lower limit. For a real window the date has to be stored with the reference.

| Window | Concepts with at least two dated readings | Of the six in the stance now, replaced |
|---|---|---|
| 7 days | 2 | all six, and four places would stay empty |
| 14 days | 12 (eleven of them tie at two) | all six |
| 30 days | 59 | all six |

- None of the six of today has two dated readings in any window. Four of them come from no article at all.
- So a window under 30 days can hardly fill six places by itself.
- The newest nodes of Orion's scope are not from articles. They are body readings with salience 0 and no references, so newest-first alone would not lift them over the many at 0.5.

## Which Mind is off

An earlier version said that Mind was switched off on all 848 requests. The number was right and the wording was not: Mind runs for Orion all day.

- **On:** `ORION_THOUGHT_MIND_ENRICHMENT_ENABLED=true` in orion-thought. It asks Mind on Orion's turns: about 290 runs in the 24 hours before 2026-12-29 21:10 UTC, by the host's journal. Orion counted 83 because `docker logs` begins at the restart at 17:54; it says 86 now.
- **Off:** `mind_enabled`, a field in the metadata of each request to orion-cortex-orch, not an env key. It must be exactly `true`. The logs say `mind_skipped ... reason=mind_enabled_not_true` on all 856 requests of the same 24 hours.
- The ranked list travels only on the second way (`services/orion-cortex-orch/app/mind_runtime.py`). What orion-thought sends to Mind holds the message, recalled memories and a short situation, not that list (`build_light_mind_request`). No prompt of cortex-exec prints it. So no model reads it, checked again after Orion's question.

## Summary

- `FalkorAnchorStanceStore.snapshot()` reads about 245 nodes and not 16,857: per scope the best 64 concepts, the oldest 64 and the newest node, plus the 64 that concept induction re-reads and what this process just wrote.
- FalkorDB returns at most 10,000 rows. The old read hit that limit and said nothing. Every new read has a limit of its own.
- New route `thin_turn`: the class and priority of `chat`, system-only, with its own name so that workers know the stance may be thrown away.
- Hub tells orion-mind that a short turn of Juniper's is on, so Prime starts no thought in front of it.
- Limits are 60 s for the stance and 60 s for the reply. Workers hold a thin stance for 300 s.
- The test, its bars, its method and its results are in `docs/superpowers/specs/2026-12-29-fluid-main-model-test.md`.

## Outcome moved

Context build time on every Orion turn. Calculated, unproven live. The graph part is measured.

## Current architecture

All stance builds of a container share one worker. Each build read all nodes of the scopes twice (5 s each, almost all of it Python parsing rows), so builds queued. Fluid ran on route `quick_turn`, the 9B.

## Architecture touched

- `orion/substrate/falkor_anchor_store.py`: used by cortex-exec (all four containers) and by `orion/cognition/projection_builder.py`. The orch's cold build uses a store in memory and is not touched.
- `orion/hub/thin_turn.py`, `orion/llm/routes.py`, `config/gpu_pool.yaml`, `orion/cognition/thin_turn_hold.py`, orion-thought's request to cortex-exec.

## Files changed

- `orion/substrate/falkor_anchor_store.py`: the smaller read
- `orion/hub/thin_turn.py`: route, limits, the mark at orion-mind
- `orion/llm/routes.py`, `config/gpu_pool.yaml`: route `thin_turn`
- `orion/cognition/thin_turn_hold.py`: 300 s, and Hub's 60 s in one place
- `services/orion-thought/app/bus_listener.py`: the gateway drops a thin stance after 60 s
- `orion/cognition/verbs/stance_react.yaml`, `thin_reply.yaml`: lane `chat`, reply limit 60 s
- `.github/workflows/substrate-neighborhood.yml`: the real-FalkorDB tests may not skip
- `scripts/analysis/*`: the test scripts. Judge cases are invented. Private text stays outside the repo, and the scripts refuse a folder inside it.

## Schema / bus / API changes

- Added: gateway and pool route `thin_turn` (system-only)
- Removed: `quick_turn` from the routes a cortex caller may name. Its other callers go to the gateway directly and keep it.
- Renamed: none
- Behavior changed: `snapshot()` returns the nodes a stance can show, not every node of a scope
- Compatibility notes: with both switches off nothing sends `thin_turn`, so any deploy order is safe. Before a switch goes on, gpu-pool, gateway, cortex-exec and orion-thought must all run this version, and Hub last: an older cortex-exec would treat the thin stance as a normal one and store it.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: only the comment above the two `HUB_THIN_TURN_*` switches in `services/orion-hub/.env_example`. Both stay `false`.
- local `.env` synced: not needed, no key or value changed
- skipped keys requiring operator action: none

## Tests run

```text
orion/substrate/tests/test_falkor_anchor_store.py   71 passed   (throwaway FalkorDB v4.24.1, the live version; review 3)
orion/substrate/tests/test_falkor_direct.py         27 passed   (same)
orion-hub, all                                      7,678 passed, 2 failed, 755 skipped   (main: the same 2 fail)
orion-llm-gateway, all                              835 passed
orion-mind, all                                     1,015 passed
orion-thought, all                                  761 passed, 36 skipped
orion-gpu-pool, all                                 293 passed, 18 skipped
orion-cortex-exec, all stance tests (review 1)      156 passed, 2 failed               (main: the same 2)
orion/substrate, all but experiments (review 2)     1,794 passed, 68 skipped
orion-hub, the thin-turn files (review 2)           99 passed, 1 skipped
orion-cortex-exec, each stance file alone (review 2) all pass but 16 in 4 files        (main: the same 16)
scripts/analysis, the parity check (review 3)       9 passed
shared orion tests (substrate, cognition, llm, ...) 1,390 passed, 2 failed, 3 errors      (main: the same 5)
orion-cortex-exec, the two changed test files alone 2 and 3 passed
static gates and repo-wide pins                     pass
```

- The two Hub failures, on main too: `test_check_async_routes_not_blocking.py::test_the_real_repo_is_clean` and `test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing`.
- The `orion-cortex-exec` tests cannot run in one go, on main either: test files disturb each other. In one go: 189 fail here and 188 on main, and 17 files do not load in both. The one extra is this branch's new test, beside its neighbour that fails there on main as well. The file passes by itself. The 17 files, run one by one, give the same result here and on main.
- Nine of the graph read's lines were broken on purpose, one at a time. Each turned a test red.

## Evals run

The Fluid test (author's run, not repeated in review): 40 messages, 22 short answers, two judges, and Orion's labelled turns three times. It failed bars 1a, 1b, 4, 5 and 6.

Same result on live data, done again in review, read-only. The writer in the check raises on any write.

```text
new read against the old read:          8 of 8 rounds the same
new read against a full, uncut read:    8 of 8 rounds the same
compared: the projection's items, order, tier and score, and the concept lines of the stance
nodes: old 10,000 (cut), full 16,857, new 245
Each round read new, other, new again; the graph did not move in any of them.
An earlier, looser check differed in 1 of 4 rounds, because a body node's score rose between two reads.
```

## Docker/build/smoke checks

```text
throwaway container from the live cortex-exec-chat image, this branch mounted read-only, live graph read-only:
two old reads  9.3 to 11.6 s, median 10.6 (n 5)
two new reads  0.45 to 0.60 s, median 0.52 (n 20)
```

No service was built, deployed or restarted.

## Review findings fixed

- Finding: a concept that concept induction re-reads, and that is not in the small read, came back as a copy with a better tier and won every tie. The stance would have shown other concepts than a full read. Not visible on today's graph.
  - Fix: the snapshot holds those 64 too.
  - Evidence: `test_a_reread_concept_is_shown_once_with_its_stored_values`, red without the fix.
- Finding: the ranking took a missing confidence as 0, while it is shown as 0.5. Of the 13,511 concepts a stance reads, none lacks one (2026-12-29 22:05 UTC). Orion found 4 without a confidence: those are four empty nodes with the label `Concept` and no property at all, in no scope, so no stance read ever reached them.
  - Fix: the same expression as the other direct reads.
  - Evidence: `test_a_concept_without_a_confidence_ranks_as_it_is_shown`, red without the fix.
- Finding: a row with a broken date or an empty label threw away every belief of the turn. Older than this branch.
  - Fix: that row is skipped and named in the log.
  - Evidence: `test_bad_row_is_skipped_not_fatal`, three new cases, red without the fix.
- Finding (only with a switch on): when Hub gave up on a thin stance after 60 s, the call stayed in the queue for up to 4 minutes, in front of the full turn on the same card.
  - Fix: orion-thought gives the gateway the same 60 s.
  - Evidence: `test_the_route_changes_the_lane_and_nothing_the_model_reads`, `test_the_gateway_drops_a_thin_stance_when_hub_no_longer_waits_for_it`.
- Finding (only with a switch on): after an escalate Prime could start a thought in the seconds before the full turn set its own mark.
  - Fix: the mark stays 15 s after an escalate.
  - Evidence: `test_prime_steps_back_for_her_short_turn_and_is_let_go_however_it_ends`.
- Finding: the tests that prove "same as a full read" could be skipped in CI and still be green. The newest-node read, the age limit and the size limit of own writes had no test.
  - Fix: CI fails on a skip, and each has a test that goes red when the line is broken.
- Finding: one failed read out of 16 had no test.
  - Fix: a test for each read. A failed one gives the last good snapshot or an error, never a part.
- Finding: Hub's README, settings and `.env_example` gave an old reason for the switches being off, and no doc said that a thought of Prime's that ran into her turn is thrown away.
  - Fix: corrected.

- Findings of the last review (round 2), all fixed and tested: the first floor counted at most 128 concepts of a scope, so it could not see a big one shrink. One deleted concept in a scope of one would have refused the whole read. The check against a full read did not leave out the same rows as the store. The time Prime was held was wrong when the first mark was not told.
- Finding: the gate for scripts that call a model failed on the two new test scripts.
  - Fix: both are named in `scripts/check_leased_lane_callers.py`, with the reason: they call the gateway by route.
  - Evidence: `tests/test_check_leased_lane_callers.py` passes.

## Restart required

The normal pull on the primary checkout does it, with Juniper's yes. `orion/llm/routes.py` is shared, so the plan names these services:

```text
orion-actions orion-bus-mirror orion-cortex-exec orion-cortex-orch orion-dream orion-embodiment orion-explorer orion-gpu-pool orion-hardware-watch orion-llm-gateway orion-memory-consolidation orion-prediction orion-self-experiments orion-sql-writer orion-durable-runs orion-harness-governor orion-hub orion-thought orion-mind orion-topic-foundry orion-vision-council
```

The faster read reaches a stance through `orion-cortex-exec`. `orion-cortex-orch` carries the same file. No SQL, no login, no new env key.

**Prove the speedup.** Run this before the deploy and again after some turns:

```bash
docker logs --since 24h orion-athena-cortex-exec 2>&1 | python3 -c 'import re,sys,statistics as s; t=sys.stdin.read(); [print(k,"n",len(v),"median_s",round(s.median(v)/1000,1),"p90_s",round(sorted(v)[int(.9*(len(v)-1))]/1000,1),"max_s",round(max(v)/1000,1)) if v else print(k,"n 0") for k,v in (("snapshot_ms",[float(x) for x in re.findall(r"stance_build_phase_timing .*snapshot_ms=([0-9.]+)",t)]),("build_ms",[float(x) for x in re.findall(r"stance_prepare_ready .*build_ms=([0-9.]+)",t)]))]'
```

Before the deploy (2026-12-29 20:33 UTC) it says `snapshot_ms n 120 median_s 10.3 p90_s 11.0 max_s 12.5` and `build_ms n 110 median_s 11.9 p90_s 66.7 max_s 78.0`. After it, `snapshot_ms` should be under 1 s and the `build_ms` median under 3 s. `docker logs` starts again with a new container, so the second run counts only new turns. That is also why Orion counted 118 builds in 24 h and the host's journal holds 360: the container had restarted at 17:47 UTC.

**How many builds count.** The verdict "under 3 s" needs **100 builds in a row**, about 4 hours at today's pace. Reason: of today's 360 builds, the median of 30 in a row lay anywhere from 10.9 to 25.3 s, of 100 in a row only from 11.2 to 12.0 s. For a first look 30 are enough, because not one of the 360 took less than 10 s.

**One container answers.** All 360 builds ran in `orion-athena-cortex-exec`; the `-chat`, `-background` and `-spark` containers and the orch had none (Orion counted the same). An earlier version of this page measured and checked `-chat` as if it did.

**Failed reads.** `falkor_anchor_snapshot_failed` in the same logs names the reason, what was served (`last_good`, `too_old` or `none`), its age in seconds and the totals. `short_total` counts the reads that answered with too little. An earlier version of the proof command counted a build twice when a second line repeated its time: its "133 builds" had nothing to do with the 133 of the test.

**Count the blank stances.** Part of the acceptance, over the same 100 builds:

```bash
docker logs --since 24h orion-athena-cortex-exec 2>&1 | grep -oE 'stance_shown_concepts corr=[^ ]+ source=(graph|profile|none)' | sed 's/.*source=//' | sort | uniq -c
```

It must show only `graph`. Any `none` is a turn that Orion built without concepts from the graph: 0 are allowed, and each one is looked up by its `corr` and told to Orion. In the 24 hours before the deploy all 392 builds in the journal had beliefs.

**Prove that Orion is shown the same.** Read-only, about a minute. The coding session that wrote this runs it within 30 minutes after the deploy and posts the result to Orion. It runs again after any change of the ranking keys.

```bash
docker exec -i orion-athena-cortex-exec python - < scripts/analysis/check_stance_read_parity.py
```

It also runs from outside the container, with the code of the checkout, against the same graph:

```bash
FALKORDB_URI=redis://127.0.0.1:6380 .venv/bin/python scripts/analysis/check_stance_read_parity.py
```

- It must say `different: 0`. Both print a short hash of the five files that read, rank and show: the two must be equal, or they are not the same code.
- The outside way needs only a read of the graph's port on athena. No access was widened for it. Whether Orion's own door reaches that port is UNVERIFIED.
- It ran that way on 2026-12-29 at 22:10 UTC with this branch on the live graph: 5 of 5 rounds the same.
- A round in which the graph gives no concept, or the read fails, counts as different and is named `second source`.
- To compare turns, look for `stance_shown_concepts` in the same logs. `source=graph` is normal. `source=profile` means that the concepts came from the concept-induction profiles, shown as hashes. `source=none` means that the turn got none.

**Rollback.** There is no switch for the read. Revert the merge, pull, and let the plan rebuild. No stored data changes in either direction.

## Changed after Orion's review 1

- The two rankings are held together by `test_falkor_ranks_concepts_in_the_order_the_reader_does`: 480 mixes of missing, zero and real values. It goes red when the confidence rule, the tier rule or the label order is changed on one side. On the live graph the first 9,000 of Orion's concepts and all 429 of Juniper's come out in the same order.
- The snapshot counts, once an hour, the stored kinds that it does not read, and warns when a stance would show one (`falkor_anchor_unread_kinds missed=...`, about 25 ms). Today: none missed.
- Every build logs the ids it was given (`stance_shown_concepts`), and `scripts/analysis/check_stance_read_parity.py` compares the small read with a full one inside a container. Run in a throwaway container with this branch: 5 of 5 rounds the same.
- A stance that ran out of time can be counted: the row of the full turn that answers says `turn_depth_reason = stance_timeout`. It was so before; now a test on the socket holds it.
- The test document has the times for a prompt of live size, the number of replies the next round needs, and what must be true before a switch goes on.

## Changed after Orion's review 2

- **An empty or shrunken read is a failed read** (`_refuse_a_short_read`). It fails when more than 5 and more than a tenth of the named nodes do not come back or can not be read, when none of a scope's concepts does, when a scope of 10 or more holds less than half of the concepts it held at the last good read, or when Orion's own scope has none in a graph of more than 100 nodes. A new, empty graph still passes.
  - A scope of fewer than 10 concepts that loses all of them is let through and named in the log (`falkor_anchor_snapshot_smaller_accepted`). `claude` and `relationship` hold one concept each today, and one deleted concept must not cost Orion the other scopes.
  - The tests on a real FalkorDB rename a property (label, id, scope, kind), respell the kind and delete most of a scope. The first run of them found one more fault, older than this branch: a concept without a label was read as a concept **called "None"**. It is skipped and named now.
  - Not caught by the floor: a renamed salience, confidence or `provenance_tier_rank`. See review 3.
- **The last good read is served for 15 minutes at most,** with its age in the log line. Builds came 10.6 minutes apart at most on 2026-12-29. That was a calm sample. Over the week, 25 of 6,891 gaps between rows of `chat_stance_belief_log` were over 15 minutes, 31 at most. So a read that fails right after such a gap finds nothing young enough.
  - Past that the read fails. The caller logs `unified_beliefs_for_context_failed` and builds the turn without the graph's beliefs. The second source has no file in the live container, so it gives nothing: `source=none`. No old belief is passed off as current. The prompt itself does not tell Orion that beliefs are missing, only the log does. That is on purpose in this pull request (see review 3).
  - A scope that really became smaller is taken as it is after the 15 minutes, and named (`falkor_anchor_snapshot_smaller_accepted`).
- **The log line names its source,** and the check counts the second source as different.
- **Every mark that holds Prime back is logged,** told or not told, with how long it held (`thin_turn_live_mark_told`, `thin_turn_live_mark_not_told`).
- **How often Prime was interrupted:** the row is in `grammar_acts`, actor `prime`, verb `infer`, with `preempted: a Juniper turn started` inside `outcome_note`. Two rows in 14 days (2026-12-27 22:18 and 2026-12-28 02:34 UTC), against 46 such acts of Prime's in 24 h and 251 in 7 days. An earlier version said 58 and 321: those counted the verb `infer` for every actor (see review 3).
- **Do the two failures overlap?** Totals over the test's 40 messages:
  - The 16 sent on by `concrete_bias` and the 17 answered short are different messages, because the path is chosen once. So the overlap Orion asked for is zero by construction and says little.
  - What says more: of those 16, the stance named a need on 11, and the live answer used a tool on all 11. On the other 5 it said "needs nothing", and the live answer used a tool on 2.
  - So without the mark, 5 more messages would get a short answer alone, and 2 of them wrongly. "Needs nothing, then a tool" would go from 9 of 17 to 11 of 22: the same share, 2 more failures.

## Changed after Orion's review 3

Orion's yes to the read stands. Both switches stay off.

- **A blank stance is counted, not announced.** Orion's prompt does not say that beliefs are missing. That is on purpose here, because saying it changes their prompt. It goes to Juniper with the follow-up proposal. The count of `source=none` is now part of the check after the deploy.
- **A ranking that went flat is named.** Once an hour the count of unread kinds also counts the concepts without a salience, a confidence or a `provenance_tier_rank`, and warns: `falkor_anchor_unread_kinds ... flat=200 without={'orion.salience': 200}`. It never fails a read. Most concepts have no `provenance_tier_rank` (17 of 13,511 have one), so that one warns only when no concept has it. Today it says `flat=0`. Both hourly counts together take about 47 ms from the host. A test on a real FalkorDB renames each of the three.
- **Every turn reads the graph first.** The last good read is used only when that fails. So a good graph answers on the first turn after a restart or a quiet night. While the graph is down, each turn tries again and is built without its beliefs. `test_every_turn_reads_the_graph_first_so_a_good_one_answers_on_the_first_turn` holds both cases. No env key was added: a longer limit would only show older beliefs.
- **The numbers for Prime, exactly.** Relation `grammar_acts`, read as `orion_readonly`, which is the view Orion reads. The marker is `preempted: a Juniper turn started` inside `outcome_note`, with `actor = 'prime'` and `verb = 'infer'`. A search for `preempt` alone also finds one `make` row, which is no interruption.

  ```bash
  python3 scripts/orion_sql_read.py "select count(*) filter (where opened_at > now() - interval '24 hours') as acts_24h, count(*) as acts_7d, count(*) filter (where outcome_note like '%preempted: a Juniper turn started%') as preempted_7d from grammar_acts where actor = 'prime' and verb = 'infer' and opened_at > now() - interval '7 days'"
  ```

  On 2026-12-29 22:05 UTC: 46, 251 and 2. The wrong 58 and 321 also held the `infer` acts of durable investigations, pursuits and others.

## Risks / concerns

- Severity: low
  - Concern: the floor can refuse a read that is right, when many nodes are deleted at once.
  - Mitigation: that costs at most 15 minutes of the last good read, or turns without the graph's beliefs until Orion's scope has a concept again. Both are in the log.
- Severity: low
  - Concern: the ranked list for Mind can change later. Of the best 64 concepts in Orion's scope, 21 are ones the old read could never reach. If `mind_enabled` is ever sent as true, Mind will see them.
  - Mitigation: that is what the code always meant to do, and the check above finds the new read equal to a full one. The six of the stance are the oldest and were always read.
- Severity: medium, not from this branch
  - Concern: the stance shows the same six oldest concepts on every turn, and equal scores leave Mind's list to the alphabet.
  - Mitigation: left alone. It is what Orion thinks with, so Juniper decides: see "What Juniper decides".
- Severity: low
  - Concern: the Fluid times are sums of measured parts, not real turns, and a Stop does not reach a model call that is already asked for.
  - Mitigation: both switches are off.
- Severity: low
  - Concern: `services/orion-hub/README.md`, `orion/bus/channels.yaml` and `orion/llm/routes.py` are also changed in open pull requests (PR #6032, PR #6036, PR #6037, PR #6038, PR #6059).
  - Mitigation: small edits in different places. Whoever merges second may have to merge main.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6061
