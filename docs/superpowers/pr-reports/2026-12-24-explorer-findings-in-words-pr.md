# Explorer findings say what they found, in words (built, switched off)

## Why this exists

An explorer's finding is stored as a list of ids: "this memory and that turn are joined through that". Orion's Understanding can not use an id as evidence, and a small model that picks an explorer's next step can not judge one. So most findings and three of four explorer choices had no words to show.

## The broader arc

Epic issue #5159, the mind built around Prime: explorers look, Understanding says what it means, Prime acts. This joins the first two. Juniper asked on 2026-12-24 for the unbuilt parts to be built and left off.

## What came before

- PR #5732 built Understanding as a shadow. It left findings out because their labels are only ids.
- PR #5703 let a small model choose between equally good next steps. It could ask only where the chronicle already had a label.

## Related tickets

- Findings carry only ids, so Understanding can not cite them (issue #5744). Built here. It closes when a live finding is cited after the switch is on.
- Most explorer ties can not be shown to a model, because the records have no words (issue #5717). Built here, and measured below.

## What this changes

Nothing in what Prime, attention, Understanding or a pick reads while both switches are off. That is how it ships. One count is new either way: the explorer's `/health` says why a question was not asked.

- **`EXPLORER_WORDS_ENABLED`** (orion-explorer). On, the model that picks a next step reads the words of the stored record. A refusal says which kinds had no words and why. `GET /exploration/chain/{id}` adds one sentence for each finding, with each id beside its words. A chat turn, a memory's own statement and a person's name are withheld there.
- **`UNDERSTANDING_FINDINGS_ENABLED`** (orion-durable-runs). On, a claim in Understanding may cite a finding, said in the words of what it is about.

## What this does not do

- It writes no words into the database. They are read again each time, so a finding about a replaced memory stops counting.
- It does not change the label Prime reads, the shared label query, or Prime's list of reads.
- It does not raise the share of model calls explorers may use.
- It gives no words to a GPU wait. That record says nothing worth a model's choice, so it answers "bookkeeping".

## Summary

- New reader `orion/exploration/words.py`: `read_words` gives every ref its words or a reason, never both and never neither. `finding_words` makes the sentence.
- What an event says comes from Understanding's own `evidence_text`, so there is one rule for which events have content.
- Held kinds stay held, also when an organ or a sentinel's look names them. `picked_by` and `reach` of a sentinel's look are never read.

## Measured on live rows, read only (2026-12-24)

The numbers come from the new code over stored rows. No model was asked. Every read ran as `orion_readonly`, the role the live explorer reads as. Chat words are counted as words, as in a real pick.

| | before | with words |
|---|---|---|
| ties of 2 days that could be asked (of 352) | 57 | 186 |
| ties whose start has no words | 249 | 35 |
| of the ties that could be asked, code's own first choice has no words | 6 | 11 |

Ties are rebuilt from the stored options, so the counts are approximate. The last line is the closest figure here to the swap rate of issue #5717.

Run again on 2026-12-25 for Orion's review, as the same role: 57 to 187 of 342 ties, and no read failed. Without the energy hours it would be 156. With chat words withheld it would be 171. 16 of the 187 questions hold chat text.

Findings of 7 days with a sentence: 120 of 310 connections, 14 of 14 gaps, 6 of 6 bridges, 4 of 4 contradictions. The main reasons for none: the end is an attention loop (66), what joins the two is one of them under another id (52), an act with no event (20), a GPU wait (18).

## Tests

After merging main with PR #5885 (Expecting) on 2026-12-25:

```text
orion/{exploration,understanding,expecting,temporal_self}, explorer role, benchmark: 1184 passed, 1 skipped, 2 failed on stale expectations; both fixed, test_words.py 26 passed
orion-explorer: 164 passed. cortex-exec log test: 3 passed. orion-durable-runs: 2217 passed, 1 skipped
```

The two: `integration_measure` and `choice_sitting` are no longer held from readers since that test closed, so an explorer may now show their words too. The tests use a kind that is still held.

Run on a throwaway Postgres 16, importing this worktree:

- orion-explorer service: 164 passed. The planted eval passes.
- The shared rules, the explorer role, Understanding and its benchmark: 526 passed, 1 skipped (needs its own database variable).
- orion-durable-runs, the whole suite: 2,179 passed, 3 skipped.
- The logged start of a pick's prompt, in orion-cortex-exec: 3 passed.

These ran on 2026-12-25, after main was merged in. The static gates ran then too: 63 steps, 0 failed.

The table-writer gate failed on this branch until 2026-12-25: the new reads were registered by file and it wants each statement by name. Fixed in the registry; an earlier version of this report said it passed.

Gates that passed: attention test reads (test 2026-12-h, still 60 named things), env template parity, env and compose parity for both services, table writers, cortex routing, integration seam, metric lineage, definition drift, leased lane callers, async routes, sentience instruments (static), `git diff --check`.

Off is proven by: the request to the model compared field for field with today's, with the new reader made to raise; the chain route's keys; and Understanding's prompt with and without a finding in the window.

## Review

A second agent reviewed the diff. All eight findings were real. Fixed:

1. A contradiction said "had stood 0.0 days", which is false for all 13 stored ones. The clause is gone.
2. "Corrects" was too strong, since some are updates. It says "replaced" now.
3. `benchmark_understanding_prompt.py` would have failed on findings with both switches off.
4. A failed read was stored as "the start has no words". It is an `unasked` refusal now, and rests as before.
5. The reads of one question had no shared time limit. They share 5 s, or what is left of the look.
6. A held kind could be named through its organ or a sentinel's look.
7. Hashes and dates in a belief's id were shown as words.
8. On is stricter for a reading without journal words. That is meant, and the README says so.

Found after the review, by running one test file alone: the switch was read from the service-wide settings, so nine existing Understanding tests failed unless another file had set the environment first. The runtime sets it once now, for the run, the grader and the routes together. The second agent did not see this last fix. The session that opened the pull request read it, and ran the whole suite again at that commit.

- Finding (CI): a review note in `orion/sentience_striving_program/instruments.yaml` is 91 days old, which fails `Static repo gates` on every pull request.
  - Fix: the same edit, byte for byte, as in PR #5911, PR #5898 and others, whose session read the note again against live frames. Any merge order works.

## Orion's first review (2026-12-25)

Six questions. Changed because of them:

- A belief or a concept known only from its id is marked as a name: "the belief named …", and for the model "known only by its name". 11 of 128 worded findings hold one.
- A connection says how many separate stored links make it, which is the stored measure. It is a count and no confidence.
- Each pick stores the refs that had no words and why (`pick.withheld`), never text.
- A read that failed or was too slow writes the log line `explorer_pick_unasked`. It never counted as "no words", and now a test shows it.
- A test reads an energy hour as `orion_readonly` with only its column grant.

Not changed, and for Juniper before `EXPLORER_WORDS_ENABLED` goes on: the pick prompt is kept for about a day in the bus recording on athena (`orion-bus-mirror`), as every other model call's prompt is.

## Orion's second review (2026-12-25)

Four questions. The first review answer was wrong or thin on each of these points:

- **How long a prompt is kept.** "About 24 hours" was too short. The recording is pruned about every 1.5 to 1.8 hours, not every hour, so a row lives 24 to about 26.5 hours. The oldest row seen was 25 h 33 min old. The bus-mirror README said that service was stopped. It runs, and the README says so now.
- **Prompt heads in a log.** cortex-exec logs the first characters of each prompt. For a pick that is only the fixed instructions, because the records come later in the template. That was an accident of the order. A test pins it now, on the real plan and the real call.
- **Memory text on the HTTP route.** That was new text on a service with no login, and the first answer did not say so. A memory's statement often repeats a chat: of 723 memories in the findings of 30 days, 129 repeat six or more words of one in a row. It is withheld on that route now. The names of 13 people were readable there too, and are withheld now. Sentences there fall from 480 to 179 for the findings of 30 days. Seven of 909 other texts repeat a chat, and 100 repeat a memory in other records, such as Prime's own thoughts. Those stay. Three texts do both. The pick and Understanding still read memories.
- **Slow reads.** `/health` lumped every question that was not asked into one count. `model_picks.unasked_by_cause` splits it: `read_too_slow`, or the name of the error.

Also: a year in a name stays, since 468 of 12,861 stored names hold one ("1951 refugee convention"), and a test says so. The durable-runs README has the query that shows the grader's verdict on claims that cite a finding, and a test runs that query. It returns no row today, because no live claim cites one.

One test was empty: the chat check on the chain route compared against a finding that did not exist. It is rewritten, and it fails when the withholding is switched off.

A second agent reviewed these changes before the push. Six findings, all real. Fixed: the query counted verdicts of a judge that was thrown out; people's names were still on the route; the test for a stopped read passed through another path; `/health` said `RuntimeError` where the database error's name was promised; and two sentences here and in the README said too much.

## Choices made

- Words of a chat may go to the local model that picks, as Understanding already does. They are withheld on the HTTP route, and this change logs and stores none. The bus recording keeps the whole prompt for about a day, see above. A memory's own statement and a person's name are withheld on that route too. Other records that repeat a memory are not.
- A path must have words at both ends and for at least one thing between. The rest are counted.
- A missing table or grant costs only the findings. A database that is away fails the run, as every other read there does, so the picture is not emptied by an outage.

## How to turn it on

True first: this is merged and both services run it. There is no migration and no grant to apply.

1. `UNDERSTANDING_FINDINGS_ENABLED=true` in `services/orion-durable-runs/.env`, then restart orion-durable-runs. Nothing of Orion's reads Understanding on main today. Once another change lets Prime read it, a cited finding can reach Prime that way.
2. `EXPLORER_WORDS_ENABLED=true` in `services/orion-explorer/.env`, then restart orion-explorer. It changes the picks only while `MODEL_CALL_EXPLORATION_SHARE` is above 0. Other picks lead to other findings, and those reach Prime's agenda. The attention winner test that this had to wait for closed on 2026-12-24 (PR #5885).

Off again: set it to `false` and restart. A claim that rests on a finding leaves the picture at the next run. Nothing has to be cleaned up.

## Risks

- **Medium:** with the explorer switch on, one question reads up to 11 statements where it read one. They share 5 s. Over 986 rebuilt choices of 2 days, read one at a time as `orion_readonly`: median 0.003 s, 99th percentile 0.23 s, longest 0.72 s. Not measured inside the live explorer.
- **Low:** `evidence.py` now has a source called `finding`. A new reader of the rules has to treat it as unreadable without words.

## Not proven until it runs live

- A model picking better with these words than without.
- A live claim that cites a finding, and the grader's view of it.
- That no copy of a pick prompt outlives the bus recording. No pick has reached a model yet, so this rests on the code and on other calls' prompts. The check: one live pick, then a search for its words in the bus recording, Postgres and the service logs, on that day and again two days later.

## Shared files touched

`config/integration/postgres_table_writers.yaml`, `orion/understanding/evidence.py`, `scripts/analysis/benchmark_understanding_prompt.py`, `services/orion-durable-runs/{app/settings.py,app/admission_runtime.py,.env_example,docker-compose.yml,README.md}`, `.github/workflows/orion-durable-runs-tests.yml`, `.github/workflows/orion-explorer-tests.yml`, `.github/workflows/cortex-exec-concurrency-tests.yml`, `services/orion-cortex-exec/tests/test_explore_pick_log_head.py` (new), `services/orion-bus-mirror/README.md`, `scripts/backup/README.md`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
