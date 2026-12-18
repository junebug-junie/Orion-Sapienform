## Why this exists

When Orion speaks first about a daydream, the message carries a caption and the picture stays off the turn, so neither Juniper nor Orion sees it. This pull request must not merge until the readers pull request is deployed and the running governor's `describe_for_prompt` for source `daydream` returns the painting-organ sentence. An old governor would call that picture something Juniper attached.

## The broader arc

This is the sender half of the design in PR #4061, the spec for a daydream message that carries its picture. That design sits under Orion speaking first from their own day. I searched the issue list for a daydream-outreach epic and the spec folder. No epic ticket. The design itself is PR #4061, still open, grounding issue #4059.

## What came before

- PR #1927 put the newest daydream's caption into Orion's unprompted messages. This patch adds the picture beside that caption when the message is about the daydream.
- PR #3727 lets Orion look at a game screen as percept frames. A daydream frame reuses that path, with origin `daydream` riding beside the percept reference.
- PR #4061 is the design. It says this sender waits until the readers are live.
- PR #5395 teaches the governor sentence, the staged source, and the chronicle's `{sha256, state}` copy. This branch is stacked on that one so the diff here is only the sender. Do not merge this pull request until PR #5395 is deployed and the governor sentence has been checked.

## Related tickets

- Juniper asked for the picture to arrive with the message, not only the caption: issue #4059. Hub still does not draw the image, so this does not close that issue.
- Three design calls were still open when this was built: issue #4232. This patch follows the spec's recommendations, and she can correct them there. Attach only when the message is about the daydream. A faded frame is re-posted once per hash, and that re-post is recorded even when the message is not sent. There is no third patch for "show me the thread."
- A picture that lands on a model that cannot see is only a log line: issue #4233. This patch does not record that swap. The prompt tells Orion to say they could not see the picture.
- Adding a field to a strict message format has no readers-before-sender check: issue #4311. This patch adds no field to AttachmentRefV1.
- Turns that carry a picture never ask for a seat that can see: issue #4312. This patch does not wire that request.
- Orion can read the outreach decision log, which is what the once-ever re-post cap queries: issue #4285. That grant is closed. The query is a seq scan today: issue #5426. A later prune of that table would reset the cap: issue #5427.
- The frame's expiry is a copied 3600 seconds, not a read of the running store: issue #5428.
- The seeing-versus-blind check has not been run: issue #5429.
- The decision row does not record the seat's task type. The stored model label is a served-model string or a route alias, not a profile id: issue #5456.

## What this changes

When a tick is about the daydream and the frame is still in the percept store, the generate that writes the sent text had the picture, and `client_meta.attach` is `{sha256, state}`. When the frame has faded, the permanent reverie file is posted again, once per hash, and the message carries it. A missing file still sends the caption, with state `missing`. The flag `ORION_OUTREACH_DAYDREAM_IMAGE` defaults on. Setting it false leaves the caption-only tick. Re-posting is this code, not a second position of the flag.

## What this does not do

It does not show Juniper the image in Hub. That is the later Hub view. It does not add a send, change how often Orion speaks, or attach a picture to a message about another topic. It does not build the "show me the thread" follow-up. It does not run on the live system. The seeing-versus-blind eval was not run.

## Summary

- A sole daydream topic looks up the frame before the one generate. Among several topics, the first generate has no picture. If the pick is the daydream and the send is already certain, the tick looks once and writes again with the picture.
- A re-post writes `daydream_repost_committed` on the decision log before that generate, so a restart during the wait cannot post the same hash again. The outcome row still carries `attach`.
- Lookup of the percept store, the decision log, and the reverie file runs off Hub's event loop.
- If Juniper speaks during the second generate, the send is dropped and the re-post still counts. A later quiet hour, cap, or arousal hold keeps the first text and leaves the picture off that message.
- Failure to attach never blocks delivery.
- If the turn reports `staged_attachment_count` 0, the outcome and the message say `missing`. The early re-post row is left as it was. The sent row says `picture_generate`: `first`, `rewrite`, or `unseen`.

## Outcome moved

A daydream outreach message can carry the picture Orion looked at, recorded as `{sha256, state}` on the chat row. Juniper's screen still shows the caption until the Hub view is built. Attach does not add an outreach send.

## Current architecture

Outreach speaks the newest daydream as a caption. The picture bytes live in the permanent reverie store and, for an hour after a post, in the percept store. Game commentary already attaches percept frames and stages them for the governor. The chronicle copies no `attach` until the readers are deployed. Choice of topic is parsed from the same generation as the message.

## Architecture touched

- Hub outreach tick: `EndogenousOutreach` in `services/orion-hub/scripts/endogenous_outreach.py`.
- Frame resolver: `services/orion-hub/scripts/daydream_frame.py`.
- Topic carries `artifact_sha256`. Mime and byte count stay empty.
- Flag: `ORION_OUTREACH_DAYDREAM_IMAGE` in Hub settings and `.env_example`. `docker-compose.yml` is unchanged. The existing env file already loads Hub keys.
- Decision log: a new reason string on the existing table. No migration.
- No new organ, bus channel, or field on `AttachmentRefV1`.

## Files changed

- `services/orion-hub/scripts/daydream_frame.py`: resolve one frame. States are off, live, reposted, repost_refused, missing, and faded. A store error is missing and does not post.
- `services/orion-hub/scripts/endogenous_outreach.py`: when to look, the early cap row, the second generate, and `{sha256, state}` on the sent message.
- `services/orion-hub/scripts/outreach_choice.py`: the daydream topic keeps its hash.
- `services/orion-hub/scripts/main.py`: the flag is passed into the tick.
- `services/orion-hub/app/settings.py` and `services/orion-hub/.env_example`: the flag, default true.
- Tests for the resolver and the tick, including the early cap write, a live frame that does not write it, a re-post among topics, and a quiet hour that keeps the first text.

## Schema / bus / API changes

- Added: `client_meta.attach` as `{sha256, state}` on a sent daydream message, and only then. The generate payload's attachment is a percept reference plus sibling keys `origin`, `frames_expire_at`, and `painted_at`. Those siblings are not fields on `AttachmentRefV1`.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: `_generate` forwards `payload_extras` on the agent attempt, the chat fallback, and the chat lane. The outreach call passes one frame. Game commentary can still pass more.
- Compatibility notes: merge the readers first. This branch is based on the readers branch. After that pull request merges, retarget this one to main.

## Env/config changes

- Added keys: `ORION_OUTREACH_DAYDREAM_IMAGE`, default true.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-hub/.env_example`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, then `--check`, exit 0. The pre-push env check on this branch recorded ok. `ORION_BUS_URL` was not written.
- skipped keys requiring operator action: none. Pre-existing diverged keys (weather coordinates, Ogden, retro, explore-talk) were left as they were.

## Tests run

```text
cd services/orion-hub
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_daydream_frame.py \
  tests/test_endogenous_outreach.py \
  tests/test_outreach_choice.py -q
301 passed
```

## Evals run

```text
The paired seeing-versus-blind eval was not run. It needs a live model. UNVERIFIED.
```

## Docker/build/smoke checks

```text
No image build. Not verified inside a container.
```

## Review findings fixed

- Finding: a re-post was written only after a generate that can take minutes, so a restart could post the same hash again.
  - Fix: `record_decision_now` writes `daydream_repost_committed` before that generate. A failed write is logged and does not block the message.
  - Evidence: `test_a_repost_is_committed_before_the_generate_waits` and `test_a_repost_among_topics_is_committed_before_the_rewrite`. `test_a_live_frame_does_not_write_the_repost_cap` checks a live frame writes no cap row.
- Finding: percept, decision-log, and disk reads ran on Hub's event loop.
  - Fix: `_look_daydream` runs the lookup in a thread, and the cap write in another.
  - Evidence: the tick tests still pass with the threaded lookup stubbed at `_look_up_daydream_frame`.
- Finding: any block during the second generate dropped the first text.
  - Fix: Juniper speaking, or a recent chat, drops the send. A later quiet hour, cap, cooldown, or arousal hold keeps the first text and leaves the picture off that message.
  - Evidence: `test_a_later_quiet_hour_keeps_the_first_text`. The speaking-during-rewrite test still expects `juniper_spoke_after_generation`.
- Finding: the look, the re-post, and the second generate were an open ladder in the tick.
  - Fix: `_picture_before_generate`, `_picture_after_pick`, `_look_daydream`, and `_commit_repost`.
  - Evidence: the same tests passed after that split. A later run of the three files was 298 passed.
- Finding: a lookup can say `live` and Hub staging can still drop the frame, and the sent row would still say `live`.
  - Fix: when the turn reports `staged_attachment_count` 0, the outcome frame is `missing`. The early re-post cap row is not rewritten.
  - Evidence: `test_a_frame_staging_dropped_is_recorded_missing`, `test_a_frame_that_staged_stays_live`, and `test_an_unstamped_stage_count_is_not_recorded_live`. A null count is treated as unstaged. Commit `608085b062` and the follow-up on this branch.
- Finding: a failed generate has no `staged_attachment_count`, so an `empty_generation` row could still say `live` or `reposted`. A kept first text said `reposted` with no mark that the picture was not on the message.
  - Fix: an error debug with no positive stage count records `missing`. A sent or dropped message that never carried the file sets `picture_generate` to `not_shown`. The early cap row stays `reposted`. A debug that omits both the count and `error` (a test stub) is left as it was. No live success path omits the key: the success debug always sets it, and null is already `missing`.
  - Evidence: `test_a_failed_generate_does_not_record_a_live_picture`, `test_a_failed_rewrite_still_sends_the_first_text`, `test_a_later_quiet_hour_keeps_the_first_text`, and `test_her_speaking_during_the_rewrite_drops_the_send_and_keeps_the_repost`. The three files above passed, 301.

## Restart required

Not run. Rebuild Hub only after the readers are live and the governor sentence has been checked:

```text
orion-athena-hub
```

The first daydream send after that should have `attach` in its chat_turn payload. Governor and durable-runs restart with the readers, not with this patch.

## Risks / concerns

- Severity: high.
- Concern: merging this before the readers are live makes an old governor call the painting Juniper's upload.
- Mitigation: this pull request is ready. Its base is still the readers branch, so it is not on main. Do not merge it until PR #5395 is deployed and the running governor has said the painting-organ sentence (issue #5420). Rebuilding Hub alone does not update that sentence. The governor image copies `orion/` at build time, and `orion/harness/runner.py` is what the model hears. A check inside Hub that imports `describe_for_prompt` passes on this branch even while that governor image is old.
- Severity: medium.
- Concern: if the early cap write fails after the bytes were posted, a later tick can post that hash again. The warning is `endogenous_outreach_repost_commit_failed`.
- Mitigation: the message still goes. The spec says a failed attach must not block delivery.
- Severity: medium.
- Concern: Juniper still does not see the image. The chat row has the hash. The Hub view is not in this patch.
- Mitigation: issue #4059 stays open.
- Severity: low.
- Concern: issue #4232 was not answered in writing. The three calls above are the ones this code makes.
- Mitigation: correct them on that issue before merge if they are wrong.
- Severity: low.
- Concern: the re-post lookup seq-scans the decision log, the expiry constant can drift from the store, and a future prune would reset the cap.
- Mitigation: issue #5426, issue #5427, and issue #5428. The seeing check is issue #5429. The seat's task type is issue #5456. This patch does not guess it from the served-model string.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5402
