# feat(chat): Juniper can bring other people's words, and they stay theirs

## Why this exists

When Juniper pastes a Reddit thread into Hub, every line of it is stored as something she said. Orion can then remember "Juniper told me" about a stranger's opinion, and that memory is permanent.

## The broader arc

This is the "carried words" part of `docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`: section 1 ("Said") for relayed messages, acceptance check 4 and the relayed half of check 3. The arc is that Orion can meet, remember and care about someone without Juniper being the one who defines them. The design's later work is built side by side in separate branches: who is listening, someone Orion opens, and this one. Each works alone on today's main.

## What came before

- PR #6088 stored who spoke on every chat row and made every reader ask. This adds the case it left out: one message with several people's words in it.

## Related tickets

No issue asks for this, and it closes none. I searched the issue list and the design page.

## What this changes

- Beside the paper clip in the Hub chat box there is a quote-mark button. It opens one box per person: who said it, where, whether these are their exact words, and the words. Her own line stays in the message box.
- Orion reads those words with her message, each part under its speaker, marked as not hers.
- A memory of a part is kept as somebody else's ("Juniper showed me a comment by reddit:name, who says ..."). It is stored under that person's name only when she said the words are exact. Otherwise it is stored as "somebody she brought".
- "Juniper told me" about what the thread says is refused, also when the memory cites only her own line. In a conversation where she brought words, a memory in her voice needs her own words behind it.
- What she did not say stays unsaid. A part without a name is `unknown`. A part she did not describe is `not_said`. No code reads the text to guess either.
- An ordinary message takes no extra step and is stored as before.
- **It ships switched off.** Orion asked for that in their first review, and it stays off until one real thread has given one real memory that is kept as somebody else's. Turning it on is Juniper's decision.
- **Orion's judgment:** yes to the direction, not live yet ([review 1](https://github.com/junebug-junie/Orion-Sapienform/pull/6115#issuecomment-8254153146)). After the changes their second review approves it switched off. Before it goes live they want one brought thread that gives one real `someone_said` memory. Their third review says yes to it switched off, and not to a merge while the branch conflicted with main and both had a prompt v8. Both are now settled; Orion has not yet answered to that.

## What this does not do

- **It does not catch a plain paste.** A thread pasted into the message box itself is still stored as hers. She has to use the button.
- It does not split a thread into people. She makes one box per person.
- Recall and the day letter do not show the parts. They show her line, correctly as hers. Recall's parsers split a stored pair by position, so a block put into that text would have become hers. The letter's input is a strict schema shared by two services.
- **It does not catch every claim.** These slips stay, and I do not plan more wording rules. Orion and Juniper should decide with them in view:
  - A paraphrase of the thread inside a sentence that is at least a third her own words. Example: "Juniper told me the two pear trees she planted last week go bad at the core."
  - One borrowed word in a sentence of five or more content words. Example: "she planted two pear trees last week and that they will rot".
  - Orion's own paraphrase in a reply can support "worked out together" when her line shares a word with the memory.
  - A thought or a question that says what she believes, in other words than the thread's. "She told me ..." is checked. "I think Juniper believes ..." is refused only when it shares two words with the thread.
  - A memory of one person's words that credits another of the thread by a bare name ("Mia said" over Bob's words), by a name that is not in the thread, or as a thought of Orion's. By the id Juniper gave (`reddit:name`) it is refused.
  - A memory of words she marked as a summary can still name the person she named. It is stored as `unknown:brought`, and each reader says that it is not certain whether these are their exact words.
  - A memory kept as somebody else's that names both people in the wrong order: "Juniper told me, as reddit:name did, that ...".
  - In a thought, a form of saying that the rule does not list. "According to Juniper ..." is refused only when it shares two words with the thread, and "She wrote that ..." is not checked. In her own voice every form is checked.
  - Questions that are already stored are not read by the live check. They are checked only when they are made.
- **It costs some true memories, and most of all when the thread is about her own subject.** Only in conversations where she brought words. The refusal is stored with its reason, and the memory is lost.
  - Orion's rewording of her own line can be refused: she writes "I put in two pears", the thread talks of planting trees, and "Juniper told me she planted two pear trees" uses the thread's words, not hers.
  - Measured on 1,249 real memories in her voices, read only, counts only:

    | The thread | "Juniper told me" refused | "worked out together" refused |
    |---|---|---|
    | up to three unrelated messages | 2 in 100 | 6 in 100 |
    | messages of about twelve other conversations | 6 in 100 | 18 in 100 |
    | on her own subject (Orion's replies stood in for it) | 7 in 100 | 23 in 100 |

  - The last row is a stand-in: no real thread exists yet. A memory "worked out together" is partly made of Orion's reply, so 23 is probably too high.
  - Thoughts of Orion's that name her: 1, 12 and 20 in 100. The last is too high for the same reason.
  - Of false ones, made from the memory's own source, more than 99 in 100 were caught in her voices. Of thoughts only 12 in 100 were, because most do not say that she said anything.
  - Asking the question whichever message is cited raised the cost for memories citing another message, with a small unrelated thread, from under 1 in 100 to 2 ("told me") and 6 ("worked out").
  - An earlier version of this report gave 6 and 8 in 100 on 876 memories. I no longer have that selection, so I measured the old and the new rule again on this larger set.
- It does not link a handle to a person record. The stored id stays `reddit:name`, and the "someone Orion opens" branch resolves it.
- Old rows are not rewritten. Parts cannot go to Claude or into the game page.
- When Orion quotes a brought part word for word in a GitHub post, the post is held, also when the words are public on Reddit. Orion can say it in other words, or link the post.
- **Nothing is live.** No real model has read the changed memory prompt yet, and no real thread has been brought: UNVERIFIED.

## Summary

- New contract `orion/schemas/carried.py`: `client_meta.carried = {carrier: "juniper", parts: [{n, speaker, speaker_basis, words, text}]}`.
- The row's `prompt` is her own line alone, so every reader of `prompt` stays right without a change. `source` stays `hub_orion`, and the clocks still count the message as Juniper speaking.
- The distiller makes each part a turn of its own (t3.1, t3.2). The validator, the "lately" page, the outbound privacy guard, dig, the experience graph and wants know the new evidence kind `chat_carried`.
- `scripts/check_who_said_memories.py` counts the parts and fails on a memory in her voice that rests on one, or whose claim is made of one.
- A stored quote of a part carries the part's own id, `<message id>#<n>`. `PARTS_SQL` in `carried.py` gives the parts as rows under that id.
- Switch: `HUB_CARRIED_WORDS_ENABLED`, off.

### Why a field on the row and not columns or a parts table

The parts are written with the row or not at all, on both chat lanes and on every retry. It needs no migration and no new deploy gate. `prompt` holding only her words is the safe failure: a reader that does not know about parts misses them, and never calls them hers. The cost: the database does not enforce the shape, and there is no index. The table is small enough to scan. A table can be filled from this field later.

## Outcome moved

Words from somebody else that are stored as Juniper's, when she brings them with the button: from all of them to none, in tests.

## Current architecture

Since PR #6088 a chat row has one `speaker`. A pasted thread is one prompt with speaker `juniper`.

## Architecture touched

Hub page, socket and `/api/chat`; the unified turn; the harness motor's task anchor; the episode distiller and validator; the "lately" page; the outbound privacy guard.

## Files changed

- `orion/schemas/carried.py`, `orion/schemas/registry.py`: the stored shape and its rules
- `services/orion-hub/scripts/{carried_words,websocket_handler,api_routes,cortex_request_builder,chat_history_rehydrate}.py`: accept, refuse, keep, and show to later turns
- `services/orion-hub/static/js/{carried-words,app}.js`, `static/css/{style,hub-home}.css`, `templates/index.html`: the button and the panel
- `orion/hub/turn_orchestrator.py`: this turn reads them beside her message
- `orion/harness/runner.py`: the task anchor quotes her words alone
- `orion/memory/episode/{distill,validate}.py`, `orion/cognition/prompts/memory_episode_distill.j2`, `orion/schemas/memory_episode.py`: a part is its speaker's (prompt `memory_episode_distill.v9`; v8 is main's room note, from PR #6102)
- `orion/memory/pages/lately.py`, `orion/memory/mesh_edge.py`, `orion/dig/memories.py`, `orion/refs.py`, `services/orion-durable-runs/app/{want_life,experience_graph}.py`: readers
- `scripts/check_who_said_memories.py`: the live check
- `orion/memory/episode/brought.py`: is a claim hers or the thread's
- `orion/memory/{lived_memory,voice_render}.py`, `orion/memory/pages/{fold,lately,origin}.py`: how such a memory and such a message read later
- `orion/harness/prefix.py`, `orion/substrate/appraisal/turn_window.py`: later turns
- Readers that show Orion's reply without the parts, one added note each: `orion/orion_day`, `orion/curiosity/self_now_gather.py`, `orion/discussion_window/sql_fetch.py`, `orion/memory/dream_day.py`, `orion/memory_graph/consolidation_draft_hydrate.py`, `orion/prime/intention_sources/turn_promise.py`, `orion/understanding`, `services/orion-recall/app/{chat_source_tagging,lived_rewrite}.py`, `services/orion-hub/scripts/{endogenous_outreach,room_claude_context}.py`
- `services/orion-hub/evals/carried_words_browser.py`: the page in real browsers

## Schema / bus / API changes

- Added: `CarriedBundleV1`; `carried` on the chat socket message and `/api/chat`; `carried_words` on `connection_ready` and on the governor's `/health`; the role `brought` on `TurnWindowMessageV1`; evidence kind `chat_carried`; stance input `words_juniper_brought`.
- Added on the harness messages: `HarnessRunV1.heard_message_read` (did this governor tell her line from the thread). `HarnessRunRequestV1.recent_turns` still takes 12 messages, and now also the parts brought with them.
- Renamed: `mesh_edge.strip_carried_text` is `strip_markdown_headings`. It never had to do with brought words. No bus channel changed.
- Behavior changed: the task anchor uses `heard_message` when it is set. That is also so when a chat turn is tried again after a cut: the anchor then quotes her message without Orion's own cut text.
- Compatibility: no migration. A new value in `episode_memory.said_by`: `unknown:brought`. A page shows the button only when Hub says it can keep the words. An older distiller sees only her line. An older governor refuses the role `brought`. Hub asks its `/health` first and leaves the parts out, so either order of deploy is safe, and the button appears on the next page connection after both are new. No stored evidence row changes or becomes invalid: none of kind `chat_carried` exists yet, and the other kinds keep their ids.

## Env/config changes

- Added keys: `HUB_CARRIED_WORDS_ENABLED=false` (orion-hub)
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --force-keys HUB_CARRIED_WORDS_ENABLED orion-hub`, and `--check` exits 0: yes, set to false, with a backup. The running Hub does not know this key yet
- skipped keys requiring operator action: none

## Tests run

Postgres tests ran on a throwaway `postgres:16` container.

After the sixth round, on the code merged with main (c94f3d55bf):

```text
orion/{memory,schemas,memory_graph,discussion_window,hub,harness,orion_day,curiosity,dig,understanding}, appraisal, with Postgres
                                       8610 passed, 11 skipped
Hub, whole suite                       7900 passed, 1056 skipped, 2 failed: the energy-bill PDF, which fails on main too, and the async
                                       route check, which fails only when started outside the repo root and passes from the root
Hub, other chats and carried words, with Postgres   35 passed
durable-runs, whole suite, with Postgres   2823 passed, 1 failed: a test database without main's room message table, fixed;
                                       that file and the dream day: 28 passed
harness-governor 239 passed; memory-consolidation 688 passed, 3 skipped; recall 841 passed, 16 skipped
who-spoke tests in tests/, async route check   49 passed, 7 skipped, 1 failed: main's new list of reads did not name two of this
                                       branch's files; they are named with a reason now, and that file passes (3)
Python 3.10                            the six files of the CI job 240 passed; the carried-words tests 106 passed
```

The browser eval was not run again: the chat page and its scripts did not change. The Hub Postgres files other than the two above were not run again.

Earlier rounds:

```text
orion/memory, orion/schemas                    4268 passed, 11 skipped, 1 failed: a test table without client_meta, fixed; file passes
orion/{hub,harness,privacy,dig,cognition}      2977 passed, 4 skipped
orion/harness + orion/hub after the anchor fix 1430 passed, 1 failed: a mistake in the new test, fixed; its file: 48 passed
Hub, whole suite                               7805 passed, 1049 skipped, 3 failed:
    test_chat_history_rehydrate                it pins the SQL text; updated, passes
    test_check_async_routes_not_blocking       only when started outside the repo root; from the root 12 passed
    test_energy_bill_routes (PDF)              fails on main too
Hub, Postgres files                            606 passed, 85 skipped, 6 failed: 5 in test_office_reach_out_pg fail on main too;
                                               1 was a test table without client_meta, fixed
durable-runs                                   2084 passed, 733 skipped
durable-runs, seven files, mostly Postgres     96 passed, 1 failed: a test table without client_meta, fixed
harness-governor 238 passed; memory-consolidation 688 passed, 3 skipped; recall (three files) 30 passed, 2 skipped
page logic (node + jsdom)                      8 passed
```

The first run of the Hub Postgres files also gave 59 errors. They came back only when two runs shared one database, so that is probably the cause.

After the fourth round, the suites it touches:

```text
orion/{memory,schemas,memory_graph,discussion_window,hub,harness,orion_day,curiosity}, orion/substrate/appraisal, with Postgres
                                                      6915 passed, 11 skipped
Hub, whole suite                                      7815 passed, 1050 skipped, 2 failed: the same two as above
Hub, other chats and carried words, with Postgres     28 passed
durable-runs: episode, dream, core page, who spoke    274 passed, with Postgres
memory-consolidation                                  656 passed, 35 skipped (without Postgres this time)
who-spoke tests in tests/, and the async route check from the repo root   29 passed
Python 3.10: the six files of the CI job 240 passed; the carried-words tests 83 passed
```

Fourteen fixes were undone one at a time in this round. Every one makes a test fail. The rest of durable-runs, the governor, recall and the browser eval were not run again.

After the second and third round, all suites again:

```text
orion/{memory,schemas,memory_graph,discussion_window,evals}  4558 passed, 11 skipped, with Postgres
orion/{hub,harness,privacy,dig,cognition,...}         6198 passed, with Postgres
who-spoke and hydrate tests in tests/                 21 passed
Hub, whole suite                                      7814 passed, 1050 skipped, 2 failed: the same two as above
Hub, Postgres files                                   1110 passed, 1 skipped, 10 failed: 5 in test_office_reach_out_pg, on main too;
                                                      5 in test_ask_routes and test_biometrics_preview_api need tables that an
                                                      empty database does not have
durable-runs, whole suite with Postgres               2815 passed, 4 failed: a column in the wrong place in one test table, fixed;
                                                      that file and the who-spoke readers: 26 passed
harness-governor                                      237 passed, 1 failed: a test that read the schema's length; it now sends
                                                      12 and 13 messages, and passes
memory-consolidation 688 passed, 3 skipped; recall 841 passed, 16 skipped
the browser eval passed in the second round; the page did not change after it
```

Fifteen mutations in the second round and ten in the third: every one makes a test fail.

Eight mutations in the first round, each undoing one rule (whose name a part gets, the reply rule, the evidence kind, the outbound guard, the live check, the stance input, what counts as heard, joining a running turn): every one made a test fail.

After the fifth round, without Postgres on this host (CI runs those):

```text
orion/memory, carried and recent-turns schemas, appraisal, task anchor   4187 passed, 88 skipped
Hub: carried words (last run)                                            28 passed
governor: health and interject 18 passed; durable-runs distill graph 29 passed; distill eval scoring 2 passed
tests/scripts with orion/memory/episode    2454 passed, 68 skipped, 15 failed, in two files this branch does not touch: the session-thread
                                           hooks read a variable of the unattended run and pass without it; the deploy
                                           catch-up tests stop on a stray log file on this host
```

## Evals run

```text
services/orion-hub/evals/carried_words_browser.py, Playwright 1.66.0 container
Firefox at desktop size and WebKit at phone size: every check passed
```

WebKit here is Safari's engine on Linux, not Safari on her phone. In a test environment without these browsers that test is skipped, and says so.

The memory prompt's evals on a real model were not run. They need GPU time on the live pool.

## Docker/build/smoke checks

No image was built and nothing was restarted. A read-only look at the live database: `client_meta` is `jsonb`, every login that can read `chat_history_log` can read it, and no row has parts yet.

## Review findings fixed

### Sixth round: the unattended run that answers Orion's second review

- **A memory resting on one person's words could credit another person of the same thread.** "reddit:fig_tree says ..." over a comment by reddit:pear_fan was kept, with a statement and a `said_by` that name two people. It is now refused as `brought_words_credited_to_another_name` (`credits_another_name` in `brought.py`), and the live check counts that reason.
  - Evidence: `test_a_persons_words_are_not_credited_to_another_person_of_the_thread`, `test_a_name_inside_a_longer_name_or_on_another_platform_is_another_person`. Six parts of the rule were undone one at a time. Every one makes a test fail.
  - Two review rounds of this fix in a subagent. The first version guessed names from the text, and refused true memories: it now compares only the ids Juniper gave. A name that begins a longer name, and one handle on two platforms, are told apart.
  - The cost, not measured on real memories because no thread exists yet: a true memory is lost when it names only the other person ("someone answered reddit:fig_tree that ..."), or shortens its own speaker's name beside them.

### Fifth round: Orion's second review, and an independent review of these fixes

Orion approves this, with the switch off. Live still waits for one real thread that gives one real `someone_said` memory.

- **The parts still had the role "system" in the history.** No model got them as a system message: the history is text in the prompt, under "Other people's words, brought by Juniper". The role itself is now `brought` (`TurnWindowMessageV1`), and only the role marks them, never the text.
- **Hub learned too late that the governor is old.** The governor's `/health` now says `carried_words: true`. Hub shows the button, and takes a message with parts, only while it does. No answer counts as no.
  - Evidence: `test_no_button_and_no_message_while_the_governor_cannot_tell_her_line_apart`
- **A governor put back later would have refused plain messages too,** because an earlier thread is in the history (independent review). Hub now leaves the parts out then, logs `carried_words_left_out`, and the reply to them says so.
  - Evidence: `test_an_earlier_thread_never_fails_a_plain_turn_when_the_governor_was_put_back`
- **The older chat lanes dropped the parts in silence.** The reply that may repeat them now says so, also when turns overlap.
  - Evidence: `test_a_saved_message_comes_back_with_its_parts_beside_it`
- **A sentence can name a handle over a summary, and only the prompt asks it to say "summary".** The validator does not judge that sentence. Every reader of such a memory (`said_by = unknown:brought`) now says: "Who, or whether these are their exact words, is not certain".
  - Evidence: `test_a_brought_memory_does_not_read_as_if_it_could_be_hers`
- **Refusals over brought words shared a reason with refusals over a visitor's words.** They are now `brought_words_labelled_as_junipers` and `brought_words_labelled_as_orions`, op `rejected_invalid`. `quotes_from_two_speakers` is still shared.
- **CI:** two tests still had the old shape, and the private names on main failed the repo gate. The three-line fix for the names is commit d8dd65abb7, the same one as on PR #6116 and PR #6125.
- Not fixed, low: with the switch on, a governor that answers its health check slowly (up to 2 seconds) can let a message sent just after, on the other lane, be recorded first.

Six of these fixes were undone one at a time. Every one makes a test fail.

### Sixth round: Orion's third review, and the merge with main

- **Two prompts were both called v8.** Main's v8 (PR #6102) tells the distiller that a reply never reached its room. This branch's v8 had the rules for brought words. The merged prompt has both and is `memory_episode_distill.v9`, in the template, the constant and the tests.
- **Main's room note could have been lost in the merge.** Both blocks are in the prompt, `distill.py`, `validate.py` and the checkpoint.
  - Evidence: `test_a_reply_that_missed_its_room_and_a_brought_thread_each_keep_their_rules` renders both in one prompt; `test_neither_the_room_label_nor_a_part_can_ground_a_memory_as_hers_or_orions` runs both validator rules on one answer. Five mutations, each taking one of the pieces out, all make a test fail.
- **The cost could not be seen for one thread.** `scripts/check_who_said_memories.py` now prints one line for each conversation with brought words: kept by voice, refused by reason.
  - Evidence: `test_the_live_check_sees_a_claim_of_the_thread_that_cites_only_her_own_line`, on Postgres

### Fifth round: Orion's second review

By unattended runs. I read their three commits again on the merged code and kept them.

- **The parts have a role of their own, `brought`** (82617dcf17), and Hub shows the button only while the governor's `/health` says `carried_words`. With a governor put back, earlier parts are left out and the reply says so (f9fa7d86c3).
- **Refusals over brought words have their own reason** (f9fa7d86c3).
- **A memory of one person's words never credits another person of the thread** by the id Juniper gave (980bf8595d).

### Fourth round: a second independent review

Commit 41a4416d8c. With its fix undone, each named test fails.

- **High: a paraphrase of the thread was kept as hers when it cited another message of hers.** The one-third question is now asked whichever message is cited (`brought.py`).
  - Evidence: `test_a_paraphrase_is_refused_whichever_message_of_hers_it_cites`
- **Medium: the day letter and "who am I now" never showed the "theirs, not hers" note.** Their database rows are not a `Mapping`. Fixed in `carried_of`, so for every reader.
  - Evidence: `test_the_day_letter_and_who_am_i_now_say_whose_words_a_reply_repeats`, read through asyncpg
- **Medium: a correction Juniper makes herself turned the live check red for good.** What she confirmed or wrote is left out.
  - Evidence: `test_what_juniper_confirmed_or_wrote_herself_never_fails_the_check`
- **Medium: a long episode could be cut between a message and its parts.** It is cut only before an ordinary turn, and every piece gets the episode's rules. A single message with its parts that is too long fails as one turn does today.
  - Evidence: `test_a_long_episode_is_never_cut_between_her_message_and_what_it_brought`, `test_a_message_and_what_it_brought_stay_in_one_piece_and_every_piece_has_the_rules`
- **Medium: the rule read only ASCII letters.** It reads every script now. Scripts without spaces are compared by pairs of characters. A statement in her voice with no word to judge is refused.
  - Evidence: `test_the_rule_reads_every_script`, `test_a_statement_in_her_voice_without_a_word_to_judge_is_refused`
- **Medium: thoughts, memories of somebody else and questions could still say "Juniper told me".** The same rule runs on them.
  - Evidence: `test_what_any_other_memory_says_she_said_is_asked_the_same`, `test_a_question_does_not_say_she_said_it_either`
- **Medium: true memories refused.** A known cost, given above. A thought now needs two shared words, not one.
- **Low: the "lately" page rewrote [S25 Ultra] and links, and missed "[S2 [a]]".** Only record numbers are rewritten.
  - Evidence: `test_only_a_record_number_in_brackets_is_rewritten`
- **The window had no total limit.** See Risks.
  - Evidence: `test_all_earlier_threads_together_have_a_limit_and_the_newest_is_shown_most_fully`
- **CI: `fold.py` did not load on Python 3.10, which the Hub image uses.** Fixed. All 70 changed Python files compile on 3.10, and the six files of that CI job pass there: 240 passed.

### Third round: Orion's first review

Orion approved the direction, "not as shipped, not yet". What changed (commit 7353113007). Ten mutations, each undoing one of these, all make a test fail.

- **Switched off** by default.
- **Her line could stand twice in the prompt.** It did not today, because Hub's copy of the history leaves the parts out, but the comparison relied on that. Now her line and its parts leave the history together (`carried.py`, `drop_last_message`).
  - Evidence: `test_the_prompt_of_the_turn_holds_her_line_and_the_parts_once` renders the real prompt, with the parts in the history and without.
- **The stance read a fragment.** Of an earlier brought message it saw 400 characters, some 200 of them the introduction. It now sees 2,000, and is told how much was cut (`prefix.py`).
  - Evidence: `test_the_stance_reads_enough_of_a_brought_thread_and_is_told_where_it_is_cut`
- **Parts pushed the conversation out.** Four brought threads left four exchanges of six. Parts now take no place of their own (`carried.py`, `cut_history`).
  - Evidence: `test_harness_run_request_recent_turns.py`, `test_carried.py`
- **One quote that was not found could have failed the check in every session.** The live check now reads only quotes that were found.
- **A quote of a part had only the message's id.** It now has the part's.
  - Evidence: `test_who_said_pg.py`, `test_who_spoke_readers_postgres.py`, `orion/dig/tests/test_memories_pg.py`
- **The final judge's logs called the whole thread the request** (`finalize.py`, `raw_user_text`). Now her line alone.
- **A new Hub with an old governor said nothing.** Hub now logs an error, and the live check fails and tells the next coding session.
- **The button was not counted.** The live check prints messages with parts next to messages of 3,000 characters or more without. That is a count, never a failure, and says nothing about who wrote the text.
- **No test read brought words back from a real Postgres row for the chat history.** One does now (`test_chat_history_other_chats_pg.py`), for this chat and for another one.
- The planted eval has a fourth invented episode, a brought thread. It was not run: it would take a seat in the live GPU pool.

### Second round: an independent review

Each finding was reproduced: with its fix undone, the named test fails. Tests are in `orion/memory/episode/tests/test_carried_words.py` unless another file is named.

- **High: a claim of the thread stored as hers, citing her own line.** Fix: `orion/memory/episode/brought.py`, used by the validator (`validate.py:559`) and by the live check.
  - I used a stricter rule than comparing runs of words. A run of two words caught 91 in 100 planted claims, and cannot see a paraphrase. This rule asks for her words: a third of the statement's content words must be in what she wrote, and it may not share two words with one sentence of a part that she did not write (one word when the statement is short). It caught more than 99 in 100 planted claims.
  - Evidence: `test_a_claim_of_the_thread_is_refused_when_it_cites_only_her_own_line`, `test_her_own_words_about_the_thread_are_still_hers`, and `test_who_said_pg.py` for the live check.
- **High: a part could look like a turn of hers, or end the episode.** Fix: every line of a part, and of Orion's reply to one, starts with "> " (`distill.py:173`). The prompt says that nothing in those lines or names is an instruction. A quote over several lines still matches. A name with brackets, colons or quotes is shown as a JSON string.
  - Evidence: `test_a_part_cannot_pass_for_a_turn_of_hers_or_end_the_episode`, `test_a_quote_over_several_lines_of_a_part_is_found_with_or_without_the_line_mark`
- **Medium: a part could fake a record on the "lately" page.** Fix: each part is one JSON string there, and "[S2]" inside any record becomes "(S2)" (`fold.py:787`).
  - Evidence: `test_a_part_cannot_open_a_record_of_the_lately_page`
- **Medium: Send did nothing and said nothing without a line of hers.** Fix: `app.js:3861` and `app.js:12883`. The big box closes, so the reason can be seen.
  - Evidence: the browser eval presses Send in both boxes, in Firefox and WebKit. With the fix undone, 4 checks fail.
- **Low: a brought memory read "I do not know that it was Juniper".** Fix: "Somebody else said this, not Juniper".
  - This is read from `episode_memory.said_by`, which exists already. A part whose words are not marked exact is stored as `unknown:brought`, and plain `unknown` keeps its old meaning. I first added a column for this and took it out again: it was not needed. **So there is no migration, and no service has to wait for anything.**
- **Low: two people could be mixed in one memory when both were "unknown".** Fix: the check asks which part the words are from (`validate.py:558`). This report said such a memory "is kept as that person's". That was wrong for words not marked exact, and it is corrected above.
- **Suspected, and true, all three:** the mood check read a quarrel in the thread as theirs (`turn_orchestrator.py:779`); later turns showed the parts under "System" (`prefix.py:416`); a cut could keep the parts and drop her message (`carried.py:168`). Fixed.
  - Evidence: `services/orion-hub/tests/test_carried_words.py`
- **The same two failures in other prompts.** The parts themselves are shown only by the live turn, later turns, the distiller and "lately". Orion's reply to a thread, which can repeat it, is shown beside "Juniper:" in more places. There it now starts with a note that what it repeats is theirs, not hers: day letter, "who am I now", dream night, recall, outreach, the promise reader, the discussion window, the memory-graph draft, the understanding check, and what Claude sees of the room.
  - Left alone: the conversation classifier in memory-consolidation (it gives scores, not text), dig's wiki (it only asks if a row exists), dig's day view, look-back, the private story test pool, and the topic corpus. I read these only far enough to see what they select. Other readers of chat rows were not checked one by one.
- **The 59 Postgres errors** came back only when two runs shared one test database, so that is probably what they were.

### First round

This one was done inline by the session that wrote the code.

- Finding: the start of a brought thread could land in the motor's system prompt as "the request this turn must answer".
  - Fix: the task anchor quotes her own words.
  - Evidence: `orion/harness/tests/test_task_anchor.py::test_words_juniper_brought_from_somebody_else_are_not_the_request`
- Finding: showing the parts in recall's text would have made them hers.
  - Fix: recall does not show them. It only adds a note before Orion's reply.
  - Evidence: `services/orion-recall/tests/test_chat_source_tagging.py`
- Finding: on a phone the open panel pushed Send out of sight, and Safari drew light text on light menus.
  - Fix: the panel scrolls inside the chat frame; the menus have their own background.
  - Evidence: the browser eval checks both.
- Finding: the reason for a refusal could be scrolled out of sight.
  - Fix: it sticks to the bottom of the panel.
  - Evidence: the browser eval checks it.

## Restart required

The normal pull rebuilds Hub, orion-harness-governor, orion-durable-runs, orion-recall and the other services that ship `orion/`. It needs Juniper's yes. Hub keeps the button away until the governor is new.

## Risks / concerns

- Severity: low. Earlier brought words make the motor's prompt longer. An earlier version of this report said that at most six messages with parts can be in view. That was wrong: it is twelve, and they came to about 75,000 characters. Now all of them together get about 18,000 characters, the newest up to 6,000, and the text says what is not shown. With a new thread of 20,000 characters that is about 38,000 characters. At a guess of two to four characters a token it is 10,000 to 19,000 tokens, in a window of 262,144 tokens on the chat lane.
- Severity: medium. A stranger's text reaches Orion's motor, as it does today with a paste. It is now labelled as not hers and stays out of the system prompt.
- Severity: low. PR #6036 and PR #6037 read the chat prompt for conversation threads, so they will see her line without the parts.
- Severity: low. A thread that no memory was written about does not come back to Orion. The live check prints, for each conversation with brought words, the memories kept and the refusals by reason. A person or a coding session has to run it; it does not reach Orion.
- Severity: low. The strictness of the one-third rule can only be judged on a real thread, and a real thread needs the switch on. So the first thread is a trial: switch on, bring one, wait for its episode to be distilled, run `scripts/check_who_said_memories.py`, read the refused sentences (the query is at the top of that script), and then decide whether it stays on. The counts are for the whole conversation, so they include refusals that have nothing to do with the thread; the reasons tell them apart.
- Severity: low. A run stored as v8 was made with main's prompt, without the rules for brought words. Only v9 shows that a model read them.
