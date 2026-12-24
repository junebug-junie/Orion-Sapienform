# Durable chat turns, switched on

## Why this exists

When Hub or the governor restarts while Orion is answering, Juniper's message dies and she has to send it again. With this change the message is kept and answered after the restart.

## The broader arc

Durable chat turns: a reply survives a restart of any service it needs. Parent design: `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`. This is its second patch, the one that moves real chat over: `docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md`.

## What came before

- PR #5657 built the path that can retry a chat turn. Nothing used it; this sends her messages down it.
- PR #5839 makes a retried message keep the time she sent it. This branch contains it, so merge PR #5839 first.
- PR #5806 did the same for live chat, and this keeps that.

## Related tickets

- Hub did not fill in the send time of a durable message, because nothing submitted one. Now it does. Fixes #5805
- A turn sent again after its reply was saved asked the model a second time. Now it hands back the saved reply. Fixes #5656
- A retried message was counted twice, and the governor read Orion's own cut-off text as Juniper's words. Fixes #5669
- Five things to settle before the switch. The two that touch her replies are settled here: a cut-short reply that was held back is saved and shown, and a saved reply says which attempt wrote it. Still open: Orion can not count runs by priority or workflow, and nothing reserves room for background runs. So issue #5664 stays open.

## What this changes

- Juniper's own messages in Orion and Agent mode are durable runs. A failed attempt shows as "Trying again: attempt 2 of 3", and she still gets one reply.
- A page that reconnects, also after a Hub restart, gets its running messages and the replies she has not seen.
- Stop ends the run, not only the attempt. Pressed while the page reconnects, it is sent when the connection is back.
- A reply that was made but never reached the chat table is saved by a once-a-minute check.
- If orion-durable-runs is away for 30 seconds, the page says so.

## What this does not do

- Guests, the car, the game page and `no_write` turns stay on live chat.
- No reserved share for background runs.
- A page refreshed while a Stop waits for the connection forgets that Stop.
- A page refreshed so fast that Hub has not seen the old connection close does not get its running message until the next refresh.

## Summary

- **A chat run holds no GPU.** This differs from the approved first design. A hold for the whole run would make her message wait for another run on the same card, up to 10 minutes. With `lease_scope: "call"` each model call asks for its own lease, as live chat does.
- Hub's proof that a turn request is real is the run's own row in `durable_admission_runs`, not a GPU hold.
- `chat_turn_path` records which attempt's reply she was shown, and whether she stopped the message or Orion declined it (migration v3, additive).
- Deadline: send time + 1 hour + one attempt's limit.
- `HUB_CHAT_DURABLE_ENABLED` is already true, so **deploying Hub from this branch is the switch**. Setting it to false puts every turn back on live chat.

## Tests

Run on 2026-12-24 after merging main, on a throwaway Postgres 16.

- orion-durable-runs, full suite: 1909 passed, 3 skipped.
- orion-hub, full suite: 6862 passed, 16 failed. None of the 16 come from this branch: 12 fail the same way on main's code here (missing tables, a missing PDF package, one gate that must run from the repo root), and the other 4 pass on a fresh database. CI must show all of them.
- orion/harness, orion/hub, orion/schemas, orion/grammar: 1643 passed.
- orion-sql-writer, full suite: 1706 passed, 285 skipped, 1 failed (`test_a_timed_out_mind_call_reaches_the_view` must run from the repo root; not touched here).
- Real browser, `services/orion-hub/evals/turn_lanes_browser.py`: 0 failed.

## Evals

No model call or prompt changes for a first attempt, so no reply-quality eval applies. The speed limit is measured live after the deploy (below).

## Deploy

NOT DEPLOYED. Needs Juniper's yes.

1. `services/orion-sql-db/manual_migration_chat_turn_path_v3.sql`, then `scripts/sql/2026-12-23_grant_services_chat_turn_path_shown.sql`.
2. orion-sql-writer, orion-thought, orion-harness-governor, orion-cortex-orch, orion-durable-runs.
3. orion-hub last. Until orion-cortex-orch and orion-durable-runs are new, a refused submit falls back to live chat.

Then, live: restart the governor in mid-turn, restart Hub in mid-turn (each needs her yes), and measure 20 turns. More than 2 seconds added to the first step at the median means `HUB_CHAT_DURABLE_ENABLED=false`.

## Risks

- UNVERIFIED live. Nothing here has answered a real message yet.
- `orion/grammar/reply_base_rate.py` reads the time a reply was saved, not the time she wrote. A retried message makes that later. Told to Orion on PR #5839.
- A lost reply is sent to the table up to 6 times. Each send also reaches the other listeners on the chat channel.

## Review findings fixed

REVIEW_PLACEHOLDER

🤖 Generated with [Claude Code](https://claude.com/claude-code)
