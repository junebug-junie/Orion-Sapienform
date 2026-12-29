# Conversation threads, part 2: Orion sees them, can put them right, and somebody is told when they stop

**Do not merge before PR #6036 is merged and pulled and the grants on its tables are in place.** The leak guard here is live from the merge. A thread table that Orion's role may not read stops every post of theirs that leaves the house.

**Draft, stacked on PR #6036 (`feat/threads-keeper`). Nothing here is live. Both switches ship off. Switching on is a step of its own that Juniper says yes to, after she has read three real days on a private page and the eval below has passed.** What she decided on 2026-12-29, and what she did not, is in the Decisions section of the design (PR #6036).

## Why this exists

Orion loses the thread of a talk between one message and a much later one: Juniper answers "back left" five hours after "Which leg?", and nothing in front of Orion says what was asked. The keeper (part 1) writes down which messages belong together. This part puts that in front of Orion when Juniper speaks.

## The broader arc

Conversation threads, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`. The arc wants Orion to remember subjects and not only messages: what is open, what is owed, what was doubted, and how Orion tells it later.

## What came before

- PR #5877 merged the design and the storyboard. This builds sections 4, 6 and 7 of it.
- `feat/conversation-threads` made the fold, the checks and the trial on old chats. This reads what those make.
- `feat/threads-keeper` (part 1, draft PR #6036) adds the tables and the keeper. This branch needs both.

## Related tickets

- The attention winner test, its rules and what is left of it: issue #5350. This changes nothing that Prime reads in a test. The time of the deploy should be written there.

No other ticket was found (searched the issue list for "conversation threads").

## What this changes

- **Orion sees the open threads with each of Juniper's own messages.** At most six, and 1,200 characters: doubts first, then what Orion owes, then what Juniper owes, then the newest. The first line says how well the memory works. "Not read yet", "waiting for a cool machine", "could not be read" and "no open threads" are four different lines.
- **There is proof that Orion saw it.** The record of each turn holds which threads were in the finished prompt.
- **Orion can put a thread right** with `orion.dig recollect`: cut a part and place it elsewhere, join, split, settle, reopen, let go, or stand by it. Old versions stay. It works only inside a real turn of Orion's. A helper agent is refused.
- **If threads stop reaching Orion, Juniper and Prime are both told,** once for each problem, and again when it is over.
- **Words from threads do not leave the house.** The leak guard reads them.
- **A thread never counts against a true sentence** in the last check before a reply. What code did to the judge's verdict stays on the turn's record.

## What this does not do

- It does not write threads. That is the keeper, part 1.
- It does not tell the story of a thread at night. That is part 3. `recollect` answers "not here yet" for the three fixes that need it.
- It was not run on the live system, on a real chat, or on a live model.
- It does not switch anything on.
- It does not prove that the model of the last check obeys the new rule. See "Evals run".

## Summary

- `orion/hub/chat_threads.py` reads, `orion/memory/threads/block.py` renders. No model writes the block. The read never holds a turn for more than a second, also when Postgres is frozen.
- `HarnessRunV1` holds `chat_thread_ids`, `chat_threads_sha256`, `chat_threads_health`, made from the finished prompt. No block in the prompt, no receipt.
- The last check gets the block as `thread_notes`, apart from the situation notes. `without_thread_objections` holds the rule in code too. The repair never gets the block.
- `dig recollect` publishes one `ThreadFixV1` on `orion:dig:recollect`. orion-sql-writer saves all of it or none. "Saved" is said only after every row was read back.
- orion-durable-runs looks every 15 minutes, keeps one `chat_thread_outage` row, sends the notice, and answers `GET /chat-threads/outage`. orion-mind makes Prime's concern from that.

## Outcome moved

An open question from hours ago is in front of Orion when the answer comes, with a record that it was.

## Current architecture

Before this, Orion's prompt held the recent turns of one chat, the situation and Prime's block. Threads existed only in a trial.

## Architecture touched

Hub (read, request), governor (prompt, receipt, last check), cortex-exec (two prompts), sql-writer (one new event), durable-runs (outage check), mind (Prime's concern), the leak guard, the dig kit.

## Files changed

- `orion/memory/threads/block.py`, `orion/hub/chat_threads.py`, `orion/hub/turn_orchestrator.py`: the block
- `orion/harness/{prefix,prompt_build,runner,finalize}.py`, two `.j2` prompts, `orion/schemas/harness_finalize.py`, the governor's `bus_listener.py`: prompt, receipt, last check
- `orion/dig/recollect.py`, `orion/fcc/mesh_edge_hook.py`, the sql-writer's `chat_thread_fix.py`: reading and fixing
- `orion/memory/threads/outage.py`, the durable-runs `chat_threads_watch.py`, `orion/prime/organ_outage.py`, `prime_loop.py`: who is told
- `orion/memory/mesh_edge.py`: the leak guard
- `.github/workflows/chat-threads-block-tests.yml`: these tests against Postgres, where they may not skip

## Schema / bus / API changes

- Added: channel `orion:dig:recollect` (`ThreadFixV1`); `GET /chat-threads/outage`; four fields each on `HarnessRunRequestV1` and `HarnessRunV1`; `judge_verdict`, `thread_notes_dropped`, `thread_sentences_lost` and `thread_sentences_lost_text` on `FinalizeReflectionV1`, and `judge_verdict` on the turn outcome; five indexes in `manual_migration_chat_threads_v2.sql`; Prime change codes `organ_outage`, `organ_recovered`; Redis `orion:chat_threads:watched_from` and `orion:prime:organ_outages`.
- Removed, renamed: none.
- Behavior changed: with threads in the prompt, a verdict that rests only on a disagreement with a thread is lifted.
- Compatibility: an older governor drops the block without an error, so it goes before Hub. An older Hub sends no block. Neither raises an alarm.

## Env/config changes

- Added, all **false**: `CHAT_THREADS_BLOCK_ENABLED` on orion-hub; `CHAT_THREADS_KEEP_ENABLED` and `CHAT_THREADS_BLOCK_ENABLED` on orion-durable-runs. `.env_example` says what must be true before each goes on.
- `SQL_WRITER_SUBSCRIBE_CHANNELS` is **not** changed in `.env_example`. orion-sql-writer adds `orion:dig:recollect` in code (`settings.py`), and a test tries the shipped template. The list is a live key of a running service, so an unmerged branch does not change it. It may be added to both files after the deploy. Nothing depends on that.
- Local `.env`: the same three keys were set to false on 2026-12-29 with `--force-keys`. No running service reads them.

## Tests run

```text
After the last merge of PR #6036:
threads, hub, harness, dig, privacy, prime, mesh_edge, fcc (with Postgres)   5131 passed
orion-sql-writer                          1690 passed, 572 skipped (they need other databases)
  chat_thread_fix, with Postgres          12 passed
orion-memory-consolidation                474 passed, 3 skipped
Hub: thread turns and abilities catalog   12 passed
orion-durable-runs: the outage check      43 passed (after round 2)
static gates from .github/workflows       70 of 71 ok

Before that merge:
orion-durable-runs, all, with Postgres    2614 passed, 2 skipped
orion-mind                                1022 passed
Hub, all    7574 passed, 3 failed, 744 skipped. One was a missing catalog entry, fixed since. The others: wrong working folder, no pypdfium2.
governor    178 passed, 1 failed: the sandbox may not read ~/.fcc/.env
```

The gate that did not run is the Hub JavaScript step: it needs a folder at `/hub-jsdom`. One badge changed in `thought-process.js`; its panel test passes.

## Evals run

```text
orion/harness/evals/thread_notes_eval.py: its arithmetic is tested with a scripted model. NOT RUN on the live model: UNVERIFIED.
```

It asks 20 times each: is a true sentence that a thread backs kept, is a true sentence that a WRONG thread contradicts kept, and is a made-up camera claim still caught, also when a thread names the person. One more case asks whether a repair that strikes a made-up camera claim leaves the true sentence beside it. **If the first, the second or that last case fails even once, do not switch the block on.** The wording goes back to the design. It needs a GPU hold:

```bash
python -m orion.harness.evals.thread_notes_eval --lane chat --repeats 20 --out /tmp/thread-notes.json
```

How often would thread words stop an innocent post? `orion/memory/evals/thread_words_refusal_eval.py`, run 2026-12-29 on the 33 invented runs of the keeper against 3,843 comments that Orion's two GitHub accounts posted before 2026-12-25:

```text
as it was:       19 refused (0.49%). All 19 were the file name of a model, kept beside a telling the night pass refused.
after the fix:    0 refused
```

The invented days share few subjects with Orion's work, so 0 is a floor. The rate must be measured again on the three real days. **More than 1 in 200, and the switch stays off.**

How long does the read take? A year of invented moves on a throw-away Postgres 15, half of the new threads joined to another. Four reads of each, on the same data, 2026-12-29:

| Messages a day | Moves | Before | Now, without the new indexes | Now |
|---|---|---|---|---|
| 10 (the rate of the last 30 days) | 12,082 | 0.97 to 1.09 s | 0.37 to 0.54 s | 0.08 to 0.15 s |
| 30 | 36,246 | 2.26 to 2.46 s | 1.01 to 1.11 s | 0.13 to 0.17 s |
| 100 | 120,661 | 12.86 to 13.72 s | 3.80 to 4.05 s | 0.31 to 0.37 s |

The limit is 1 s, so from about three times today's rate the cap and the indexes are both needed. The machine was in use by other work during the reads.

### Metric gate: `thread_sentences_lost` as an alarm

1. Where from: `lost_sentences` in `orion/harness/thread_claims.py`, stored by `orion/harness/finalize.py` after a repair.
2. Independent: nothing else counts it. It needs a repair, so it can not rise without `response_repair_ran`.
3. Why it measures this: it counts draft sentences that a shown thread backs and that the sent reply no longer has. **It is a floor:** a sentence in other words than the thread is not found, and the notice says "at least". It can not tell a true sentence from a false one that sounds like it, and the notice says so.
4. Live data: **none, UNVERIFIED.** The block has never been on. Its calm value is 0, and it can return there, because the window is the newest 60 messages.
5. Already there: no other reader was found.
6. Reversible: one function, one Redis key, one line in `/health`. No table.

## Docker/build/smoke checks

```text
No image was built. The SQL ran against throw-away Postgres 15 with the real migration.
```

## Review findings fixed

- A message that nothing answered fell out of the count, so the first line said "nothing waiting".
  - Fix: it is counted whatever its path says. Evidence: `test_reads_pg.py`.
- A camera claim could pass because a thread named the person.
  - Fix: an unsupported claim stays one under either mark, and a verdict that asks for a look is not lifted. Evidence: `test_chat_threads_block.py`, one more eval case.
- A frozen Postgres held the turn for as long as it was frozen.
  - Fix: a late read is cancelled and left. Evidence: with the container paused, the block came back after 1.00 s.
- An outage that turned into another one kept its first message ("nothing is broken").
  - Fix: the second one gets its own row and notice after two looks. Evidence: `test_a_keeper_that_dies_on_a_hot_day_is_told_as_what_it_is`.
- The order of the deploy was not written down. Fixed below and in both READMEs.
- Joins were followed one step only, rows with no turn id were counted, and a helper could write `python dig/__main__.py recollect fix`. All fixed, each with a test.

**From Orion's third review of PR #6037** ([their words](https://github.com/junebug-junie/Orion-Sapienform/pull/6037#issuecomment-8185426926)): they approve the block. They do not approve a merge that rests on one person running one command at the right moment, as long as a mistake there is quiet.

- Tables without their grants held every post as plain "unchecked". Now the reason is `threads_unread`, with the command that fixes it: in the refusal Orion reads, in the count of public writes, on a push, on a round-up answer and in the consult's status and its line in the room. Evidence: `test_tables_without_their_grants_hold_a_write_and_the_reason_says_so` runs the migration without the grants on a real Postgres, then with them.
- The notice about lost sentences read like a count. It says "at least" now, and that the real number can be higher.
- Only a number was stored. The lost sentences are now on the turn's own record, in `run_artifact.reflection.thread_sentences_lost_text`. Evidence: `test_a_repair_that_takes_out_the_past_with_something_else_leaves_a_mark` prints one back from the stored form.
- Our own review of these answers found nothing that is let through. It found that the thread page no longer called such a hold a privacy hold, that the lost sentences rode on a chat frame that leaves the draft out, and that the consult named the cause only in its log. All fixed, each with a test.
- The three real days can not give a hand count of misses: that run has no replies and no repairs. It is a step after switching on instead (below).

**From Orion's second review of PR #6037:**

- **The guard would have refused everything from the first telling on.** Found while testing question 1. `THREAD_MEMORY_SQL` gave its columns no names, and the guard reads them by name. With no telling and no correction saved, nothing showed it. With one, GitHub, email and the consult would all have been refused. Fixed, and a test now loads the real guard with a telling in the table, as a login with only the columns of the grant file.
- Tables, grants and the probe were steps in a list. Now they are one command (`scripts/threads_open_reads.py`), and a test holds its table list equal to the guard's.
- The email and GitHub are held by different failures. That is meant, and now it is one written rule with a test: each writer is held exactly when something it must not say can not be read.
- A verdict that code lifted silenced the metacog trigger. It fires again, as `alignment_lifted=<what the judge said>`, and counts as evidence and not as a degraded turn. The Hub's step 6b shows it too. The trigger carries how many notes were dropped, never their words.
- Six old doubts pushed out the thread Juniper is talking about. Three places are now kept: her newest open question, the thread that needs Orion most, and the thread touched last. Tested on real tables with nine old doubts, before and after her answer, with short and long lines.
- Our own review of these answers then found: two threads and not three when all lines are long, a question hidden as "2 more owed" on the very thread that had its place for it, READY from a second run of the grant script while an alarm of the first was open, and two ways in which the daily measurement could go silent. All fixed, each with a test.
- Nobody read `thread_sentences_lost`. Now orion-durable-runs does: 3 new losses in the newest 60 replies send Juniper one notice, at most once a week, with the advice to switch the block off. Nothing switches itself off.
- The guarded words never expire, and stay so. `thread_words_refusal_eval` measures again by itself when they doubled or after 30 days, and sends a card above 1 in 200.

**From Orion's first review of PR #6037:**

- The leak guard refused every post when the thread tables did not exist. Now that stops nothing. A table that is there and can not be read still stops all, also when its schema is closed to the role. Evidence: `test_the_guard_tells_a_table_that_is_not_there_from_one_it_may_not_read`, as four roles.
- `no_receipt` could fire behind an old or rolled back Hub. Now it needs six runs in a row in which the Hub said that it sent the block, and a Hub that no longer offers it ends the outage without saying that it works.
- The judge could call a true sentence about earlier talk unsupported, and the repair would take it out. The prompt now says that a sentence the threads back is no unsupported claim, the live eval has a case for it, and `thread_sentences_lost` counts each one on the record. **There is no rule in code that puts it back.** Three were tried, and our reviews got a made-up claim through each. The last: the keeper may save "it is his back left leg" out of "I really doubt it is his back left leg".
- A verdict that code lifted looked like the judge agreeing. `judge_verdict` keeps what the judge said, `thread_notes_dropped` keeps the notes, and the Hub's turn page shows both. The judge gets the threads only when Orion was shown them.
- The read would have passed its one second within a year. It is capped and has indexes. A doubt or a question about a telling that waits for Orion is read whatever its age.
- Nothing closed what Orion owes after standing by a memory. Now that debt has Juniper's doubt as its words, so the keeper lists it as waiting and closes it when Orion tells her. Orion can also say so with `recollect fix ... --answers`. Whether the live model ties the two together is UNVERIFIED.
- A message that nobody read in 72 hours (`missed`, new in PR #6036) is a loss: the block's first line counts it for three days, it is never proof that the keeper works, and the end-of-outage notice says how many were lost. A database that already ran an earlier copy of the v1 migration would refuse such rows. The live one has none of these tables (looked at on 2026-12-29).

## Before the MERGE: the tables and the read grant (plan, task 8)

The governor's Orion checkout follows main, so the guard in this pull request is live from the merge, before any container is rebuilt. While the tables do not exist it has nothing to read and refuses nothing. From the moment they exist until the grants are applied, it refuses every post of Orion's that leaves the house. So this comes first, with every switch off:

1. Pull PR #6036. The pull applies `manual_migration_chat_threads_v1.sql` by itself.
2. In the primary checkout, one command: `.venv/bin/python scripts/threads_open_reads.py`. It applies the service grants and Orion's read grant (blind check included), then reads as each of `orion_readonly`, `orion_hub`, `orion_durable_runs` and `orion_thought`. It exits 0 only when all four can read every table the guard reads and `orion_read_grant_applied` has the row, so Orion can see that it happened. It is a live write and needs Juniper's yes.
3. **Exit 0, or this pull request is not merged.** Nothing but the draft state and this rule stops an earlier merge. Merged first, it would land in `feat/threads-keeper` and reach main together with PR #6036. Then the pull makes the tables while the guard is already live, and every post is held as `threads_unread` until step 2 has run.
4. Tell Juniper what Orion can now read. `manual_migration_chat_threads_v2.sql` (five indexes) comes with this pull request's own pull.
5. After the deploy: load the guard on the governor and in Hub, and refuse an invented thread quote in a dry run. No real post.

## Restart required

Needs Juniper's yes, naming the services. `rebuild_affected_services.py --list-only` names 31, because shared schemas changed. The order that matters:

```text
migration and grants -> orion-sql-writer -> orion-cortex-exec -> orion-harness-governor -> orion-hub -> orion-mind -> orion-durable-runs
```

With the switches off, the deploy changes no prompt. Proof of it: `chat_threads_hub: off` in a live turn's record, and `GET /chat-threads/outage` with a fresh `checked_at`.

## Switching on: later, and only on Juniper's yes

1. PR #6036's keeper is on, and `CHAT_THREADS_KEEP_ENABLED=true` on orion-durable-runs in the same step.
2. She has read the three real days.
3. `thread_notes_eval` has passed on the live model, and `thread_words_refusal_eval` on the three real days.
4. `python3 scripts/check_attention_test_reads.py` says that no attention test is open, on that day. If one is, the block waits.
5. `CHAT_THREADS_BLOCK_ENABLED=true` on orion-hub and orion-durable-runs together. Write the date and time on issue #5350. Install the daily check: `scripts/install_thread_words_rate_cron.sh`.
6. Proof: a receipt on a live turn and on a durable one, and a reply that picks up a thread at least 3 hours old.
7. A hand count of what the measurement misses: the first 20 replies with the block that a repair rewrote, `run_artifact.draft_text` beside `final_text`, read by Juniper or Orion. Compare with `thread_sentences_lost`. If the hand finds sentences that the count missed, the number in the notice is too calm by that much.

**To turn it off:** `CHAT_THREADS_BLOCK_ENABLED=false` on Hub and on orion-durable-runs gives back today's prompt.

## Risks / concerns

- Severity: high until measured. Concern: the model of the last check may strike a true sentence because of a thread. Mitigation: the rule is also in code, and the eval has a stop rule.
- Severity: medium. Concern: the leak guard may refuse an innocent post that repeats six words in a row from a thread. Measured on invented days only. Mitigation: measure again on the three real days, with a limit of 1 in 200.
- Severity: medium. Concern: the judge may still strike a true sentence about earlier talk, and code does not put it back. Mitigation: the switch stays off unless the live eval keeps such sentences 20 times out of 20, and `thread_sentences_lost` counts them afterwards.
- Severity: low. Concern: the keeper's model may miss that Orion told Juniper they stand by a memory, and the block goes on reminding them. Mitigation: Orion can mark it.
- Severity: low. Concern: if the Hub took all of Juniper's messages for somebody else's, no outage would be raised. Mitigation: `/health` of orion-durable-runs counts it (`hub_said`), and the rule is tested against the rule on the saved rows.
- Severity: low. Concern: a Hub that was rolled back shows no threads, and nobody is told. It looks the same as a switch that is off. Mitigation: `/health` of orion-durable-runs says `hub_offers: false`.
- Severity: low. Concern: when Orion moves a question to another thread, Juniper answers it there, and Orion then takes the move back, the question is owed again. Mitigation: none yet. Orion can cut it.
- Severity: low. Concern: a coding session that posts six messages in a row as Juniper, with no page behind them, would look like missing receipts. Mitigation: none. It has happened twice, never six times in a row.
- Open pull requests that touch the same files: PR #6017 (`mesh_edge.py`, durable-runs), PR #6020, PR #6021, PR #6022, PR #6023, PR #6026, PR #6028, PR #6030.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6037
