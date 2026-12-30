## Why this exists

Saturday evening Juniper said hia on the laptop. Orion went back to a punctuation thread from that same laptop and never mentioned the longer conversation she had on the phone that morning. The phone lines were already stored. The laptop turn never loaded them. The design is `docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md`.

## The broader arc

No broader arc found that already blends her browsers into one turn. I searched `docs/superpowers/specs/` for a cross-session Hub blend, and the issue list for phone and laptop chat continuity. The nearest arc is Hub conversation continuity: the thread the model sees should survive a closed tab. This design extends that from one browser to the browsers she actually used. Prime's catch-up is a different reader. It stays as it is.

## What came before

- PR #1646 rebuilds one browser's history when the tab connects, from that session id only. This design does not change that connect-time restore. The new read happens when she sends a message.
- PR #1839 restores that same one-session history on the HTTP fallback when the socket is down, and only when the client sent almost no thread. This design says the HTTP path blends too, including when the client already sent the laptop thread. That is not built here.
- PR #2725 puts a local time and a gap line on each recent-conversation line. This design keeps that renderer. The header stops saying "this session so far" only when another chat is in the block.
- PR #2734 makes Orion's own reply land in the next turn's history. That stays as it is.
- PR #5045 designs Prime reading the chronicle in time order. It is not built. A chronicle chat row has no message text. This design does not use that read. Juniper asked for the stored chats, blended when she speaks.

## Related tickets

No ticket this change closes or depends on. I searched open and closed issues for chat rehydrate, phone and laptop session, and cross-session Hub continuity. None describe this split. Closed issue #3613 is the short-message recall skip. This design does not follow it. A greeting still does not search memory.

## What this changes

A person reading the repo can see the decision. When she sends a Hub message, that turn reads recent lines from the laptop and the phone together, ordered by time, newest kept, under the caps that already exist. A line from the other browser is marked other chat. The flag defaults off. Nothing on the running system changes in this pull request. It is a design document only.

## What this does not do

It does not build the lookup. It does not add the flag to config. It does not turn anything on. It does not add a cron, merge the two screens, or raise the 8-message cap the stance sees. It does not change how Orion chooses to answer, so it does not by itself make them ask about the phone conversation. It is not verified on the running system.

## Summary

- Adds `docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md`.
- The blend runs when she sends a message, on the websocket path and the HTTP path.
- Connect-time restore stays one browser, because an open tab never re-runs it.
- Browser uuid sessions are kept, plus the tab she is typing in. Named sessions such as outreach, consult, and retro guest pages stay out. A null source on a browser uuid stays in.
- The blend is a copy for that turn. It is not appended to the tab's list. `other_chat` is copied only on the harness path, because `LLMMessage` rejects unknown fields.
- The other browser's lines are marked other chat. The header changes only then.
- The first code patch ships with `HUB_HISTORY_ALL_CHATS_ENABLED` off. This pull request does not add that key.

## Outcome moved

The decision is written down. Before, a laptop tab could not see a newer phone conversation, and the only written alternative was a Prime catch-up that does not carry message text. After this document, the next patch has a read, a mark, a flag, and acceptance checks.

## Current architecture

The model sees the open tab's in-memory list, not the chat table. That list is restored only when it is empty, and only for that browser's session id, inside 48 hours. Hub can hold 12 pairs. The stance sees the last 8 messages. The block is titled as this session. Saturday's hello saw the laptop's comma thread. The phone's lines were in `chat_history_log` under a different session id and were not in the harness.

## Architecture touched

Docs only. No service, contract, config, or runtime seam changes in this pull request. The spec names the seams a later patch would touch.

## Files changed

- `docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-13-hub-cross-chat-blend-pr.md`: this report

## Schema / bus / API changes

- Added: none in this pull request. The spec proposes an optional `other_chat` field on the turn-window message, omitted when false, for the build patch.
- Removed: none
- Renamed: none
- Behavior changed: none on the running system
- Compatibility notes: flag off, when it exists, matches today's one-browser window

## Env/config changes

- Added keys: none. The spec names `HUB_HISTORY_ALL_CHATS_ENABLED` for the build patch. Default off.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no example changed
- skipped keys requiring operator action: none

## Tests run

```text
git diff --check
(no product code; no pytest)
```

## Evals run

```text
No eval harness. This pull request is a design document.
```

## Docker/build/smoke checks

```text
Not run. No runtime change.
```

## Review findings fixed

- Finding: Orion's first review (PR #5081) asked where the mark survives, whether the blend is written onto the tab, how untimed HTTP lines sort, how the row cap and dedup interact, which sessions are in, and what live proof looks like.
  - Fix: the spec now answers those. No product code.
  - Evidence: `docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md`

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: a reader could think the blend is already live. The stance can still refuse to bring the phone topic up after the words are in the block. The 8-message cap can drop the older thread when the other chat is long.
- Mitigation: the spec status is DESIGN. Acceptance check 3 locks the cap. The stance is named out of scope. Live proof stays UNVERIFIED until the flag is on. No issue opened. No issue closed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5081
