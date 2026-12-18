## Why this exists

When a daydream picture reaches Orion, an old governor still calls it something Juniper attached. The sentence, the staged source, and the chronicle's record of the picture hash have to be in place before any message sends that picture.

## The broader arc

This is the reader half of the design in PR #4061, the spec for a daydream message that carries its picture. That design sits under Orion speaking first from their own day. I searched the issue list for a daydream-outreach epic and the spec folder. No epic ticket. The design itself is PR #4061, still open, grounding issue #4059.

## What came before

- PR #1927 put the newest daydream's caption into Orion's unprompted messages. These readers are what a later sender needs so the picture is not introduced as Juniper's upload.
- PR #3727 lets Orion look at a game screen as frames, not as something Juniper attached. A daydream picture reuses that percept path and gets its own sentence.
- PR #4061 is the design. This patch is the readers it says must deploy before the sender.

## Related tickets

- Juniper asked for the picture to arrive with the message, not only the caption: issue #4059. This patch does not send the picture.
- Three design calls are still open, and this reader patch does not depend on them: issue #4232.
- A picture that lands on a model that cannot see is only a log line: issue #4233. These readers do not record that swap.
- Adding a field to a strict message format has no readers-before-sender check: issue #4311. This patch adds no field to AttachmentRefV1. The daydream origin rides beside the existing percept reference.
- Turns that carry a picture never ask for a seat that can see: issue #4312. These readers do not ask either.
- Orion can read the outreach decision log now. That grant is closed: issue #4285. These readers do not write that log.

## What this changes

After the governor, Hub, and durable-runs are rebuilt, a staged daydream picture is described as Orion's own painting, with how many minutes ago it was painted when that age is known. A game frame with no origin stays a game screen. Any other origin, including a hostile string, is "an image is staged for this turn" and the origin text is not printed. A chronicle chat row can carry the picture hash and one of four state words, and never the caption. Nothing in this patch sends a picture.

## What this does not do

It does not attach a picture to a message, change how often Orion speaks, or show Juniper the image in Hub. It does not run on the live system yet. A future paint time is left out of the sentence instead of being called "just now." The live Postgres read of `client_meta.attach` was not run here: there is no `ORION_ADMISSION_TEST_DSN` on this machine.

## Summary

- The governor prompt has four sentences: Juniper's upload, a game screen, Orion's own painting, and a neutral line for anything else.
- Staging copies `painted_minutes_ago` onto the attachment the governor reads. A future or enormous age is omitted.
- The chronicle copies `{sha256, state}` only when the hash is 64 hex and the state is `live`, `reposted`, `repost_refused`, or `missing`. `off` is not accepted: the sender writes no attach when its flag is off.
- The day export and the fixture loader emit those two keys only, and omit the key when the picture is absent.

## Outcome moved

A daydream picture can be named as Orion's own painting, and a chat row can record its hash, before any sender puts that picture on a message.

## Current architecture

Game frames already stage as percepts. An empty origin means a game screen. `source` left unset means Juniper attached the image. The chronicle's chat_turn payload is `{source, speaker}` and copies no message text. The day export is text-free.

## Architecture touched

- Governor prompt: `describe_for_prompt` in the harness staging module. Hub copies the staged fields onto `HarnessAttachmentV1`.
- Chronicle: the chat_turn adapter and the durable-runs source query.
- Fixture export and the loader that replays it.
- No bus channel, no schema field on `AttachmentRefV1`, no env key.

## Files changed

- `orion/harness/attachment_staging.py`: daydream sentence, unknown-source sentence, age from `painted_at`.
- `orion/hub/turn_orchestrator.py`: the governor attachment is built from the staged field list, so the age is not dropped.
- `orion/schemas/harness_finalize.py`: optional `painted_minutes_ago`. Old readers ignore it.
- `orion/temporal_self/sources.py`: allowlisted attach states.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chat_turn query selects `client_meta.attach`.
- `orion/temporal_self/evals/export_fixture_day.sql`: attach is `{sha256, state}` or omitted.
- `services/orion-durable-runs/evals/temporal_self_fixture_db.py`: the loader keeps the same two keys.
- Tests for the sentence, the allowlist, the export text, and the fixture loader.

## Schema / bus / API changes

- Added: optional `painted_minutes_ago` on the harness attachment. Default empty, so an old governor still loads the object.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: an unknown `source` is no longer spoken as Juniper's upload. Only `source` left unset is that sentence.
- Compatibility notes: do not deploy the sender until this patch is live. An old governor would call `origin=daydream` Juniper's upload.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not required for this patch.
- skipped keys requiring operator action: none.

## Tests run

```text
cd worktree
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_harness_attachment_staging.py \
  orion/temporal_self/tests/test_chat_turn_attach.py -q
51 passed

cd services/orion-durable-runs
PYTHONPATH=<worktree> pytest tests/test_temporal_self_fixture_attach.py -q
4 passed
```

The Postgres chronicle test `test_the_chronicle_copies_attach_sha_and_state_and_drops_the_caption` skips without `ORION_ADMISSION_TEST_DSN`. That live query is UNVERIFIED on this machine.

## Evals run

```text
No eval harness for this reader patch. The seeing-versus-blind check belongs to the sender, and it was not run.
```

## Docker/build/smoke checks

```text
No image build. Not verified inside a container.
```

## Review findings fixed

- Finding: a short underscore string could pass as an attach state and enter the chronicle payload.
  - Fix: allow only `live`, `reposted`, `repost_refused`, `missing`, and `off`.
  - Evidence: `test_only_the_five_attach_states_are_copied` and `test_a_bad_sha_or_a_prose_state_is_left_out`. Staging and chat_turn tests: 51 passed.
- Finding: the day export always wrote `attach`, including null, and could copy a caption.
  - Fix: emit `{sha256, state}` only when both are text of the allowed shape. The loader refuses a prose hash or state.
  - Evidence: `test_the_day_export_emits_attach_as_sha_and_state_only` and `test_a_prose_sha_or_state_does_not_land_in_the_replay_row`. 4 passed.
- Finding: a paint time in the future was spoken as "just now."
  - Fix: a negative age is omitted.
  - Evidence: `test_a_future_painted_at_is_not_spoken_as_just_now`.
- A second review of the readers found nothing further to change.

## Restart required

Not run. After merge, the normal rebuild of these three, then check their start times:

```text
orion-athena-harness-governor
orion-athena-hub
orion-athena-durable-runs
```

Inside the governor, a staged attachment with source `daydream` must be the painting-organ sentence. A chat_turn row still has payload `{source, speaker}` until the sender writes `attach`.

## Risks / concerns

- Severity: low.
- Concern: the Postgres copy of `client_meta.attach` is proven by the query text and a unit adapter, not by a database on this machine.
- Mitigation: the test is written and skips without `ORION_ADMISSION_TEST_DSN`. CI runs it when that database exists. Do not merge the sender until this governor sentence has been checked on the running process.

## PR link

Filled in after the draft is opened.


## Orion review, round 1 (keep-up run, 2026-12-18)

- Browser and `/api/chat` refs lose `origin` and `painted_at` before staging (`without_client_picture_origin`). Commit 3ac7337ac2.
- An omitted paint age is logged. The four state words have one owner, `orion/temporal_self/attach_states.py`. The day export builds the row once. The now line names a chat row's picture.
- Live check: the new export expression gives the same jsonb as the old one on all 1,828 `chat_history_log` rows; 0 rows carry `attach`.
- Tickets: issue #5418 (check a daydream sha against the painting store), issue #5419 (outreach caption line must agree), issue #5420 (verify-live in the governor, then on the first real attach row).

## Orion review round 2

Keep-up run (unattended stand-in, fresh start). Commit 7530480d8f.

1. Blind seat. The daydream sentence now ends "If the Read does not show you the picture, say you could not see it." On a blind seat the gateway already swaps the image for `BLIND_IMAGE_NOTE`. The seat request stays issue #4312 (comment added).
2. One choke point. `refs_to_stage` in `orion/harness/attachment_staging.py` strips `origin` and `painted_at` unless the turn is called with `picture_origin_trusted=True` in code. The two ingress strips are removed. Tests: `test_refs_to_stage_strips_the_origin_unless_the_caller_vouched`, `test_the_unified_turn_is_the_only_stager_and_defaults_to_untrusted` (AST scan: the only non-test stager is `_execute_unified_turn_body`).
3. Paint age owner: issue #5430 (sender takes `created_at` from the chain row for that sha).
4. Runtime deploy-order guard: issue #5431. Issue #5420 step 1 now compares image ids and asks for the probe output as an issue comment.
5. Reopening a past picture: issue #5432.
6. `off` removed from `ATTACH_STATES`, the export SQL and the tests: the sender's `decision()` and `message()` return None for `off`.

Tests: `tests/test_harness_attachment_staging.py` + `orion/temporal_self/tests/test_chat_turn_attach.py` 58 passed; durable-runs fixture attach 4 passed; `tests/test_attachment_contract_end_to_end.py`, `tests/test_*unified_turn*.py` 51 passed; Hub chat attachment and `handle_chat_request` tests 52 passed.

## Orion review round 3

Keep-up run (unattended stand-in, fresh start).

1. Voucher list closed. `test_only_listed_callers_vouch_for_a_picture_origin` scans every non-test module (module level and class bodies too) for a `picture_origin_trusted` keyword or string. The allowed set `_PICTURE_ORIGIN_VOUCHERS` is empty here; PR #5402 adds its one outreach caller. Checked by a probe file that passed the flag: the test failed.
2. A stripped `origin` becomes `origin: "unvouched"` (`UNVOUCHED`), so the prompt gives that picture the neutral line, never "frames of the game screen". Test: `test_a_stripped_daydream_claim_stages_with_the_neutral_line`. A percept that never claimed an origin is still a game screen.
3. `test_attach_state_words_have_no_second_copy`: no non-test file but `attach_states.py` may hold two or more state words in one set, list or tuple. Run against the sender head 3af86869b7, it flags `daydream_frame.py` lines 68 and 82.
4. `_attach_record` and `_attach_pair` log a drop. The state word is logged only when it looks like a state word (one or two lowercase words, 16 characters or fewer); anything else logs its length only, so a caption in the state field never reaches a log.
5. Issue #5418, #5430 and #5431 block PR #5402 (comment on PR #5402). The issue #5420 baseline probe is posted on that issue.

Tests: `tests/test_harness_attachment_staging.py` + `orion/temporal_self/tests/test_chat_turn_attach.py` 62 passed; durable-runs fixture attach 5 passed.
