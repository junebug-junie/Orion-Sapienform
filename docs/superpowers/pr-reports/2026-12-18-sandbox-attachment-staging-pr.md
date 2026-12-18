## Why this exists

The first daydream outreach after the deploy sent the words and not the picture. Hub had the image and tried to write it into the sandbox, and that folder is read-only, so the write was refused.

## The broader arc

This sits in the safe-sandbox design (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`). Swing A keeps Hub's view of `/mnt/orion-fcc` read-only so a git config Orion writes from the governor cannot run inside Hub. Daydream outreach still has to put a picture where the governor can read it. The reference shelf is the existing way to write one host directory under that tree without mounting the tree writable.

## What came before

PR #4411 made Hub's sandbox mount read-only and moved sandbox git sync into the governor. This keeps that mount read-only. PR #5395 taught the governor the sentence for a picture the painting organ made. PR #5402 made an outreach message attach that picture. The attach was recorded missing because the write in this pull request did not exist yet.

## Related tickets

A daydream picture cannot be staged because Hub's sandbox is read-only. issue #5477 stays open. This pull request is the write. The live check waits on a Hub recreate.

Hub must not write the sandbox or run git there, because Orion can plant a git config that would run inside Hub. issue #4358, closed by the read-only mount. This pull request does not reopen that.

A daydream outreach should carry the image, not only its caption. issue #4059 stays open. This is the write that was missing. It does not draw the picture in the Hub chat.

The host-reach census still misses a writable bind under `/mnt/orion-fcc`. issue #4441. This mount is another one the census does not see, the same as the shelf. This pull request does not close that.

A refused stage is still recorded as missing, the same word as no picture. issue #5486. This pull request does not add a state.

The old staged files under the attachments directory are not deleted. issue #5487. That delete waits on Juniper.

## What this changes

After Hub is rebuilt, a picture for a turn is written on a mount of the attachments directory, and the governor is still told the path under `/mnt/orion-fcc/attachments`. Those are the same files. A write is counted only when Hub can see that path as the same file. Orion can be shown the picture on a later send. This is not verified on the running system. This pull request does not deploy.

## What this does not do

It does not make `/mnt/orion-fcc` writable in Hub. Hub may write one host directory, `<sandbox>/attachments`, and no other path under that tree. It does not show the pixels in the Hub chat. It does not send the picture from 19:42Z again: that hash was already counted as re-posted. It does not recreate Hub. It does not delete the 13 old correlation directories already on disk. It does not add a fifth attach state. A refused stage is still recorded as `missing`.

## Summary

- Hub bind-mounts the host directory `/mnt/orion-fcc/attachments` at `/var/lib/orion/sandbox-attachments`, not under `/mnt/orion-fcc`.
- Staging writes that mount and reports the sandbox path the governor already reads.
- A set `HUB_ATTACHMENT_STAGING_DIR` is accepted only when it is exactly `/var/lib/orion/sandbox-attachments` and that directory exists. Any other set value stages nothing.
- A production write (no test `root` or `write_root`) is counted only when the path told to the governor is the same file just written. A different disk writes the bytes and reports nothing.
- The governor leaves a path it cannot open out of the motor prompt and logs `staged path missing`. Hub's stat does not see the governor's disk.
- `orion-reading-tests` runs `tests/test_harness_attachment_staging.py` and `services/orion-harness-governor/tests/test_governor_docker_wall.py`. No other workflow named those files.

## Test plan

- [x] `pytest tests/test_harness_attachment_staging.py services/orion-harness-governor/tests/test_governor_docker_wall.py` — 73 passed, including `test_attach_state_words_have_no_second_copy` and `test_the_governor_drops_a_path_it_cannot_open`. Removing the same-file check made `test_a_production_write_the_governor_cannot_see_is_not_counted` fail and left the same-inode test passing. `pytest services/orion-hub/tests/test_daydream_frame.py services/orion-hub/tests/test_endogenous_outreach.py -k 'picture_generate or not_shown or repost or message'` — 34 passed, on an earlier commit. Those two files were not edited again.
- [ ] After Juniper pulls this onto the clean primary checkout and runs `scripts/rebuild_services_from_git_diff.sh` (hub-app is a build, so `docker compose up -d` without a build keeps the old image). The proof is the Hub log during the turn. `prune_staging` deletes that correlation directory when the harness run completes, so the png is gone afterward. A fresh daydream, not sha `59f155a42b8a`. The two `Read-only file system` lines stop. The log shows `staged N attachment(s) for corr=... reported=... write=...`, and neither `governor path is not the staged file` nor `staged path missing` for that correlation. A message with no staging line is not a pass. The check waits until a tick stages a new sha. Not verified. issue #5477.
