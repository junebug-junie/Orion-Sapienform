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
- When Orion writes to GitHub or pushes by themselves, the write is refused. Orion is told that it holds chat words, never which ones, and can write it again.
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
- `orion/privacy/pre_push.py`: commit and tag messages, and the prose a commit adds, read as one text so a sentence over two lines is seen.
- `services/orion-hub/scripts/session_roundup_loop.py`, `orion/consult/ticket.py`: leave the sentence out.
- `config/integration/postgres_table_writers.yaml` and the `orion_hub` role file: the new read.

## Outcome moved

Words from chat in a GitHub write: before, public. After, left out or refused. Shown by tests, not yet live.

## Tests

- New: `orion/privacy/tests/test_chat_words.py` and one in `test_session_roundup_loop.py`. All text in them is made up.
- Replay on real data, read only, 914 messages and 154 topics: of 1,293 real comments from Orion's two GitHub accounts, two would have been held. Of the last 400 commits' messages and prose, none.
- Run here: 629 privacy, hook, guard and email tests, and 253 Hub round-up, ticket and consult tests.

## Restart required

`orion-hub` and `orion-harness-governor` need a rebuild. Nothing is live until Juniper merges and says yes to a deploy.

## Risks

- **A wrong hold.** Technical text that Juniper also pasted in chat can be held. Orion can reword it; in a Hub post one sentence is missing on GitHub, and the session still reads the whole text on the thread.
- **The grant comes first.** Without the new read, Hub posts nothing on GitHub and says `chat_words_unavailable` in the turn's receipt. The pull applies grants before it rebuilds.
- **UNVERIFIED live:** the first real hold.
