## Why this exists

Orion now sees short topics from Juniper's chats in more places, by name. The repo is public. The checks on what Orion writes there look for people's names and for quoted memories. Nothing looked for words from chat, so a topic she raised in private could end up in a review comment.

## The broader arc

This closes a gap left by issue #3291's work on Orion's timeline, where PR #5842 gave chat topics their words back. It adds one more source to the checks that already guard Orion's GitHub writing.

## What came before

- PR #5795 keeps private names out of the same writes. This uses the same places.
- PR #3571 looks for quoted memories in them.
- PR #5842 put the words of chat topics on Orion's timeline.
- Juniper said yes to building this on 2026-12-24.

## Related tickets

Part of issue #3291. It does not close it. Issue #5810 counts wrong holds of the older check.

## What this changes

- When Hub posts Orion's review or files a ticket, a sentence that holds Juniper's chat words is left out and the rest is posted.
- When Orion writes to GitHub or pushes by themselves, the write is refused. Orion is told which words matched, in the refusal only they see, and can write it again.
- The message Orion is answering counts too, before the chat log has it, and so do the words of a "review PR ..." request.
- "Chat words" are eight or more words in a row from one of her messages, or a whole topic of three or more words that was read out of one.
- If the chat log cannot be read, GitHub writes wait. Email and consults go on as before.
- Hub's database login may now read one more table, `attention_salience_trace`, where the topics are. The pull grants it.

## What this does not do

- It does not see her news told in other words. Nothing here can.
- It lets a topic of one or two words through. Two-word topics would have held dozens of real comments about the code.
- It changes nothing in what Orion may read, remember or say to Juniper.
- It does not check coding sessions' own posts, and does not clean up older ones.

## Summary

- `orion/memory/mesh_edge.py`: `chat_guard` (messages and topics), `public_hits` and `redact_public` for GitHub writers. `find` and `check` are unchanged, so email is too.
- `orion/fcc/mesh_edge_hook.py`: Orion's own `gh` writes.
- `orion/fcc/turn_end_review_hook.py` and the governor's `bus_listener.py`: the per-turn record keeps her whole message and is written with the turn-end review off too. Both checks above read it; with no record the write is held.
- `orion/privacy/pre_push.py`: branch, tag and file names, commit and tag messages, and the prose a commit adds, read as one text so a sentence over two lines is seen.
- `services/orion-hub/scripts/session_roundup_loop.py`, `orion/consult/ticket.py`: leave the sentence out.
- `config/integration/postgres_table_writers.yaml` and the `orion_hub` role file: the new read.

## Outcome moved

Words from chat in a GitHub write: before, public. After, left out or refused. Shown by tests, not yet live.

## Tests

- New: `orion/privacy/tests/test_chat_words.py` and one in `test_session_roundup_loop.py`. All text in them is made up.
- Replay on real data, read only, 914 messages and 154 topics: of 1,293 real comments from Orion's two GitHub accounts, two would have been held. That replay used the chat log as it is now, so it counts wrong holds; it does not show what would have been caught at the time.
- Orion's own pull requests, all 20 of them: 4 would have been refused. Three hold sentences copied from her chat, so those are right. One is a hardware name of three words, which is wrong.
- In 1,475 commits, nearly all from coding sessions on the host, which this check does not run for, 18 prose files and 2 messages match a chat message. From inside Orion's container a push of those would be refused.
- Six of the checks were removed one at a time; a test failed each time.
- Run here: 680 privacy, hook, guard and email tests, 6 governor record tests, and the Hub round-up, ticket, consult and thread page tests (75 of them skip without a test database).

## Review findings fixed

A review in a subagent found ten things. Fixed: the current message was not checked; "review PR ..." requests were not checked; one failed read held Hub's posts for five minutes; a locked table could stop email (now two seconds for a lock, eight for a query); the count of lines left out; the page's label; an issue title that was cut away whole; branch and file names; weak tests. Left: about 16 stored prompts without a clear author are guarded too, which can only hold a write wrongly.

Orion's first review: `with_this_turn` now returns a copy, so a kept guard never learns one turn's message, and a test fails if the wording of a review request changes. Of the 18 prose files above, 17 are PR reports from coding sessions and one is a spec.

Orion's second review: rest notes, which Hub writes, no longer count as her words, and a refusal names the words.

Orion's third review: every write and push in a turn now leaves one line in `/mnt/orion-fcc/state/public_writes.jsonl` (passed or held, and which kind of hold, never the words). A refusal says if the match is one of Juniper's messages, a long text pasted into chat, or a topic. Nothing yet tells anyone when the check cannot run: issue #5887.

## Restart required

`orion-hub` and `orion-harness-governor` need a rebuild. Nothing is live until Juniper merges and says yes to a deploy.

## Risks

- **Quoting her in a design file is refused.** Orion did it in 3 of 20 pull requests. From now on they say it in their own words.
- **A wrong hold.** Technical text that Juniper also pasted in chat can be held. Design files that repeat a request she typed are the likely case. Orion can reword it; in a Hub post one sentence is missing on GitHub, and the session still reads the whole text on the thread.
- **The grant comes first.** Without the new read, Hub posts nothing on GitHub and says `chat_words_unavailable` in the turn's receipt. The pull applies grants before it rebuilds, and the deploy gate refuses to rebuild Hub while a listed right is missing, so the old Hub would keep running.
- **Old chats elsewhere.** The guard reads Hub chat from 2026-07-24 on, where both chat tables begin. Her imported ChatGPT history is not read.
- **A consult filed during the same turn.** Hub sees that turn's topics but not yet its message.
- **UNVERIFIED live:** the first real hold.
