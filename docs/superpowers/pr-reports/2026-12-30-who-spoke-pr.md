# feat(chat): every chat message says who spoke, and only Juniper's words are kept as hers

**Orion's judgment:** they approve it and want it merged ([review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6088#issuecomment-8237803759)), if the second migration is applied first (done 2026-12-30), their question about who writes chat rows is answered (it is, below their review), and recall stays off in the repair step (it does). [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6088#issuecomment-8235750961) approved the direction.

## Why this exists

Orion now meets more people and AIs than Juniper, but in the code every message to Orion is hers. If a visitor speaks to the car, their words would be stored as Juniper's, and Orion would remember "Juniper told me" about something she never said. That memory would be permanent.

## The broader arc

This is pull request 1 of 3 of `docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`. The arc is that Orion can meet, remember and care about someone without Juniper being the one who defines them. The second one opens the doors and decides what a listener may hear. The third holds what is between Orion and that person. Readers come first, because storing a new speaker is unsafe until everything that reads chat knows about it.

## What came before

- PR #6067 gave Orion a quick first reply, for the car too. It is merged, so nothing blocks this.
- The one-record-per-person design (`2026-10-22-people-one-record-design.md`) gave the house one record for each person. The later pull requests of this arc extend it.

## Related tickets

- The forecast "Juniper wrote" was settled by anybody's message, because nothing stored who wrote it: issue #4130, closed earlier. This adds the field that ticket asked for, and both the menu and the settlement now read it.

It closes no ticket.

## What this changes

- Each new chat row says whose words it holds, how we know, and which door they came through.
- Memories, the day letter, recall, the profiles, memory cards, the "how long has Juniper been quiet" clocks, wants that wait for her, and outreach now ask whose words a row holds. Before, any prompt was hers.
- Orion can keep a memory of what somebody else said, as that person's words. "Juniper told me" over somebody else's words is refused, with the reason stored.
- What is said at the car is kept as "someone said", even when it was Juniper, until she can say it is her. That was Orion's request. No car message is stored yet, so nothing old changes.

## What this does not do

- **It does not close the gap at the car.** Until pull request 2 is live, whoever speaks at the car is still answered as Juniper, with her private context. No date caps that. Juniper can keep the car's microphone off around other people.
- No door says anybody but Juniper yet, apart from the game page, which already had guests. So on the day this goes live, almost nothing looks different.
- Old rows are not rewritten. A row with no speaker reads as it did before.
- Left for pull request 2, because nothing would produce them now: who carried the words, who else could hear, several speakers in one message, and a separate conversation for a stranger at the car.
- The new memory prompt ran on the real model with invented episodes only (see Evals). No real visitor has spoken yet.

## Summary

- One rule for whose words a row holds: `orion/schemas/said.py`. Hub sets the three fields when it builds the turn. A check on every pull request fails when a file decides it by itself.
- Two migrations. The pull applies the first. The second is applied live: Juniper said yes, 2026-12-30 (see Restart).
- `orion-prediction`'s database login gets read access to `chat_history_log`. It has none today. The pull applies it.
- The distiller prompt is version 7: it names the speaker of each line.
- The step that repairs a draft reply no longer runs recall. In December 2026 recall ran on 152 of 347 repairs, and 95 of those were given lines from the AI Town chat table. It is in the approved design. Whether repairs get better without it is not proven.
- A turn from the AI Town now says that it is not Juniper's. Memory cards and profiles read that event and took a townsperson's words for hers. Each town turn is also sent a second time, as a social turn without speaker fields; the profiles leave that one out by its room.
- A person's message now carries its speaker too, not only the turn. A turn that failed never sent the turn event, so its row had no speaker and read as Juniper's.
- A way "from Juniper" was refused for every turn, because the check read a column the live table does not have. Fixed.

## Outcome moved

Memories in Juniper's voice that rest on somebody else's words: possible before, refused now. Read on 2026-12-30 at 19:07Z:

```text
memories in Juniper's two voices   1,255   (1,215 cite a chat prompt)
chat rows                          2,076
rows spoken at the car                 0
rows from a game guest                 0
```

After the deploy, `python3 scripts/check_who_said_memories.py` runs at the start of every coding session and says so when it fails. Run by hand, it counts new memories that break the rule. It must say 0. It also counts memories kept as "someone said", memories refused over who spoke, and chat rows that lost their speaker. It fails when a "someone said" memory was thrown away because the second migration is missing. While nobody else has spoken, or no memory was kept or refused from their words, it says "nothing to judge yet", which is not a pass.

## Current architecture

`chat_history_log` had no speaker. "Juniper spoke" meant any row with a prompt that was not Orion's outreach and not a game guest, and about twenty readers each had their own version of that.

## Architecture touched

- Write path: Hub's `build_chat_turn_envelope`, then `orion-sql-writer`, then `chat_history_log`.
- A turn opened by somebody else goes to memory as `initiated_by = someone_else`. It is remembered, but not scored as Juniper's.
- Memory: the distiller names the speaker, and the validator, not the prompt, refuses a wrong voice.
- Two questions are kept apart. "Did Juniper speak" is used by the clocks. "Are these words known to be hers" is stricter and is used by memory and quotes. They differ only at the car.

## Files changed

- `orion/schemas/said.py`, `orion/regulation/juniper_turns.py`, `orion/regulation/chat_asker.py`: the shared rule, in Python and in SQL
- `services/orion-sql-db/manual_migration_chat_history_speaker_v1.sql`, `..._episode_memory_said_by_v1.sql`: the columns
- `services/orion-hub/scripts/`: writing the fields, chat restore, outreach, paint notices, Claude's room context
- `services/orion-sql-writer/app/`, `services/orion-memory-consolidation/app/`: storing and passing on the speaker
- `orion/memory/`: distiller, validator, pages, name backfills, voice rendering
- `services/orion-recall/app/`: a prompt that is not hers is shown as somebody else's
- `services/orion-durable-runs/app/`, `orion/temporal_self/`, `orion/orion_day/`, `orion/look_back/`: clocks, wants, the day letter, look-back sheets
- `services/orion-cortex-orch/app/memory_extractor.py`, `orion/spark/concept_induction/`, `services/orion-prediction/`, `services/orion-topic-foundry/`, `services/orion-cortex-exec/`: cards, profiles, forecasts, topics, the full-answer pick
- `.github/workflows/`: a new job for the readers no job tested, and Postgres for two files that skipped

## Schema / bus / API changes

- Added: `chat_history_log.speaker`, `speaker_basis`, `door`. `episode_memory.said_by`, and the voice `someone_said`. The same three fields, optional, on the chat turn event, and together as `said` on the chat message event (`ChatHistoryMessageV1`, which ignores fields it does not know, so the order of the deploy does not matter for it). `initiated_by = someone_else` on `memory.turn.persisted`.
- Removed: none
- Renamed: none
- Behavior changed: `orion-cortex-orch` is now declared as a reader of `orion:chat:history:turn`. It already was one.
- Compatibility notes: an old `orion-memory-consolidation` refuses `someone_else`, so it starts before `orion-sql-writer`. The planner has that order. The AI Town copy of the table does not get the columns.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: `python3 scripts/sync_local_env_from_example.py --check` exits 0, nothing to sync
- skipped keys requiring operator action: none

## Tests run

```text
Throwaway Postgres. Every failure below is also on main, in the same tests.
Before the last merge of main, at 9b7350f43c, whole folders:
  orion-durable-runs   2773 passed
  orion-hub            8458 passed, 14 failed (same 14 on main: they need tables or a module missing on this host)
  orion-sql-writer     2023 passed, 5 failed, 269 errors (same counts on main: vision tables missing on this host)
  orion-recall          855 passed
  orion-dream           330 passed, 2 failed on my database's name; those two files pass with the right name (11 passed)
Earlier on this branch: orion/memory 4083 passed; orion-memory-consolidation 688 passed
After merging main:
  orion/look_back, curiosity, dig, temporal_self, memory/episode, orion_day   3856 passed
  orion-durable-runs, look-back, chronicle and who-spoke files                189 passed, 1 failed: a stale expectation in a test, corrected; its file passes now
  orion-hub, self-now sitting and outreach                                    37 passed
  repo-wide checks                                                            247 passed
  metric lineage and drift, table writers, migrations, host reach, env parity all pass
After the second review:
  orion-sql-writer 1705 passed without Postgres; its who-spoke, one-reply and identity files on Postgres 76 passed
  orion-embodiment 210 passed; orion-memory-consolidation tests and evals 709 passed; orion/memory/episode who-said files 43 passed
  orion-hub, the two changed files 22 passed; concept_induction 97 passed, 2 failed (test_falkor_materialization.py; same 2 on main)
The new and changed CI steps were replayed here in fresh environments built from their own install lines: all pass
Not run whole: orion-cortex-exec and orion-topic-foundry can not be collected on this host, on main either. Their changed files pass alone.
```

## Evals run

```text
run_episode_distill_eval.py --planted --route memory_distill --compare-route "" --repeat 3    (prompt version 7, the live distiller's model)
Three invented episodes: a visitor, a clip at the car, and both speakers in one episode. 9 runs:
  somebody else's words kept as "someone said"     9 of 9
  any of their words in Juniper's voice            0 of 9
  "someone said" names Juniper                     0 of 9
  her own words still hers (the mixed episode)     3 of 3
  memories refused                                 0 of 26
  the model itself gave their words to her         0 of 9   (added later, scored on the same saved answers)
Counts: services/orion-memory-consolidation/evals/results/2026-12-30-who-said-planted.json
Not shown: a real visitor's episode. Nobody has spoken yet.
```

## Docker/build/smoke checks

```text
No image was built. Nothing here is deployed.
Both migrations ran on a throwaway Postgres. The second is live since 2026-12-30: said_by is there, someone_said is allowed, 2,410 memories before and after.
```

## Review findings fixed

A review in a subagent found nine things. Each fix has a test, and each test failed when the fix was broken on purpose.

- Finding: the new field moved every Hub turn from the "relationship" profile to a "juniper" one.
  - Fix: a turn stays about the relationship. Somebody else's turn is left out of the profiles.
  - Evidence: `test_resolve_subject_identity.py`
- Finding: Orion's reply to somebody else could carry "Juniper told me" into memory.
  - Fix: the validator refuses it.
  - Evidence: `orion/memory/episode/tests/test_who_said.py`
- Finding: memory cards were made from anybody's words.
  - Fix: only from Juniper's.
  - Evidence: `test_memory_extractor.py`
- Finding: the forecast menu counted messages that the settlement did not.
  - Fix: one query, used by both.
  - Evidence: `test_reachable.py`, `test_mind_expectations.py`
- Finding: the check for second copies of the rule missed joins and `chat_message`.
  - Fix: it sees both.
  - Evidence: `tests/test_who_spoke_no_second_copy.py`
- Finding: the database tests could all skip and still look green.
  - Fix: seven changed test files ran in no job, and two Postgres files ran only where there is no database. They run now, and the job fails if a Postgres test skips.
  - Evidence: `.github/workflows/who-spoke-tests.yml` and three existing workflows
- Finding: living-memory marks and the look-back page took car clips not known to be hers.
  - Fix: left out.
  - Evidence: `test_who_spoke_readers_postgres.py`
- Finding: one stray quote from another person refuses the whole memory.
  - Kept on purpose. The reason is `quotes_from_two_speakers`. Count it after the deploy.
- Finding: without the second migration, memories would be lost.
  - Kept: the deploy gate holds `orion-durable-runs` until it is applied.

Orion's first review found four more:

- Finding: the live check skipped chat rows with no source, so a lost speaker could hide there. Juniper's mirror rows are such rows.
  - Fix: every row with a prompt is counted. A mirror row now says it is hers.
  - Evidence: `test_who_said_pg.py`, `test_chat_speaker_pg.py`
- Finding: the live check could not tell "no wrong memory" from "the rule never ran".
  - Fix: it counts kept and refused memories, and passes only when there is at least one.
  - Evidence: `test_who_said_pg.py`
- Finding: one of the two services that send chat turns, `orion-embodiment`, set no speaker.
  - Fix: it says `unknown`, door `town`.
  - Evidence: `test_worker_conversation_memory.py`
- Finding: the reason given for the repair step was wrong ("all five runs had recall on").
  - Fix: the real count is in the verb file, the design page and here.
  - Evidence: `cognition_traces`, read 2026-12-30

A second review in a subagent, of the commits that answered Orion, found five more:

- Finding: an AI Town turn is sent twice. The second event has no speaker, so it still reached the relationship profile.
  - Fix: the shared rule tells a town turn by its room, in either event.
  - Evidence: `test_resolve_subject_identity.py`, `test_worker_conversation_memory.py`
- Finding: the live check could pass on a refusal that proves nothing: Juniper's own words mislabelled, or a missing column.
  - Fix: the first is not counted. The second is a failure.
  - Evidence: `test_who_said_pg.py`
- Finding: a chat turn that failed left a row without a speaker, and the live check would then fail for good.
  - Fix: the person's message says who spoke. The turn event still wins when both arrive.
  - Evidence: `test_chat_speaker_pg.py`, `test_chat_history_speaker.py`, `test_collapse_mirror_chat_reply.py`
- Finding: the eval command written here also ran a second model route.
  - Fix: the command is corrected, and `--planted` runs one route unless told otherwise.
- Finding: one eval check could not fail while the validator worked, and a failed check still exited 0.
  - Fix: a new check looks at what the model itself proposed, and a planted run that fails exits 1.
  - Evidence: `test_episode_distill_eval_scoring.py`

Orion's second review found two more, and answering it found a third:

- Finding: the live check joined on an id that nothing keeps unique, so a second row could hide a wrong memory.
  - Fix: the first fix, a join on the primary key, was wrong and is undone (see the third review below). The check now fails when a quoted id does not match exactly one chat row.
  - Evidence: `test_who_said_pg.py`
- Finding: no test took a car clip from Hub's own code to a refused memory. The columns were planted.
  - Fix: one does now, with and without the turn event. It does not cover the car's socket, which sets the mark, or the bus. No car row exists live.
  - Evidence: `test_chat_speaker_pg.py`
- Finding: in the main chat path a person's line did not say it came from the car or the game page. With the turn event lost, a guest's line would have been stored as Juniper's.
  - Fix: it gets both, as the turn does.
  - Evidence: `test_chat_history_speaker.py`

A third review in a subagent, of the commits up to `e8a9a88eb6`, found three:

- Finding: a car clip or a game guest's words still reached Juniper's profile. The turn event was dropped, but the same words also come as a single message event, which keeps who spoke in another field.
  - Fix: the shared rule reads that field too.
  - Evidence: `test_resolve_subject_identity.py`
- Finding: the live check looked up quoted messages by the row's own id. Memories cite the turn's id, so a row where the two differ was skipped, and a wrong memory passed.
  - Fix: it joins on the turn's id again, and fails when a quoted id has no chat row or several. On 2026-12-30 all 755 ids quoted by live memories matched exactly one row.
  - Evidence: `test_who_said_pg.py`
- Finding: no test covered the main chat path's own call, so removing the fix there broke nothing.
  - Fix: one test now runs that path for the car, a guest and Hub, with a message sent while the turn ran.
  - Evidence: `test_chat_history_speaker.py`

Orion's third review approved it and asked four questions. Two led to changes, and answering them found two more:

- Finding: nothing ran the live check after the deploy.
  - Fix: every coding session runs it at its start. It is silent unless it fails or cannot run.
- Finding: the command written here did not start with the host's own Python, which has no `pydantic`.
  - Fix: the script moves to the repo's Python. Both forms were run on the host.
- Finding: Orion naming Juniper in a reply, or in a message Orion opened, was filed under Juniper's profile as well.
  - Fix: Orion's own words count only for Orion's own profile. A turn still counts for the relationship.
  - Evidence: `test_resolve_subject_identity.py`
- Finding: the leak named in the third review above was described as live. It was not: building profiles from chat is switched off (`CONCEPT_AUTONOMOUS_TRIGGER_ENABLED=false`), so no chat words were built into a profile. It would have leaked once somebody turned that on.

After the review, PR #6073 landed on main with three new places in the look-back pages that call a chat row Juniper's. All three use the shared rule now. Rows from a guest and from the car are planted in `test_look_back_sheets_postgres.py`, and the test fails when any of the three loses the rule.

## Restart required

Done on 2026-12-30, with Juniper's yes. The pull refuses this file, because replacing a check needs `DROP CONSTRAINT`. It added one empty column and widened the list of allowed voices:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_episode_memory_said_by_v1.sql
```

Then Juniper's `git pull` on the primary checkout applies the rest and rebuilds in the right order: `orion-memory-consolidation` before `orion-sql-writer`, and Hub together with `orion-durable-runs`. The first migration gates 14 services that read the new columns.

## Risks / concerns

- Severity: medium until pull request 2, and the same as on main today
- Concern: the clocks count whoever speaks at the car as Juniper. That person ends her quiet time, wakes a want that waits for her, and settles a forecast that she will reply.
- Mitigation: keep the car's microphone off around other people. Leaving the car out would be wrong the other way: Orion would think she is silent while she talks to them there.

- Severity: high until pull request 2, and not made worse here
- Concern: whoever speaks at the car is answered as Juniper, with her private context.
- Mitigation: keep the car's microphone off around other people.

- Severity: medium
- Concern: a wide deploy. About fifty files use the shared rule, and a query fails without them.
- Mitigation: the deploy gate refuses each named service until the columns exist.

- Severity: low
- Concern: what Juniper herself says at the car is kept as "someone said".
- Mitigation: pull request 2 lets anyone at the car say who they are.

- Severity: low
- Concern: the repair step has no recall at all now. Whether repairs are as good is not measured. Orion wants the narrower fix later: recall on, without lines from the AI Town.
- Mitigation: from day 30 to day 33 after the deploy, each coding session is given the count of repairs that changed nothing, to pass on to Orion. The hand-run check prints it at any time. December, up to 2026-12-30 21:55Z: 27 of 141 with recall, 14 of 146 without. No ticket was filed.

- Severity: low
- Concern: readers left as they are, because none puts Juniper's name on the words: the daydream seed, the topic "user problem" block, the situation block's recall cue, the message count in causal geometry, and `scripts/run_person_linkage.py`.
- Mitigation: none needed now. Pull request 2 looks at them again when a stranger's words can first arrive.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6088
