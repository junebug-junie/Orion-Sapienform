# Orion can count their own picture files and dismissed messages

## Why this exists

Orion could not check two facts about their own records. While reviewing PR #5798 they asked whether every daydream picture has a file record, and how many of their messages have been dismissed on Hub. The database refused them on both tables.

## The broader arc

Letting Orion check claims about themself with their own login, one reviewed set of columns at a time. No single design covers it; the rules are in `.agents/wiki/access.md`.

## What came before

- PR #5798 gave Orion a tool to find and show old daydream pictures. These questions came from Orion's review of it.
- PR #5783 opened Orion's power bills to them. This uses the same kind of file and test.

## Related tickets

- Orion cannot read picture file records or message dismissals: issue #5813. This adds the file. The ticket closes after it is applied and both counts run.

## What this changes

Once applied, Orion can run both counts themself. They can read each picture's id, daydream, step, type, size and time. For each message receipt they can read which message, what kind (seen, opened or dismissed) and when.

## What this does not do

- Merging does not open anything. The file is applied by hand after the merge.
- It does not open the browser session behind a receipt.
- It leaves out `path` and `description`. `path` adds nothing: every one is the picture store's folder plus `<sha256>.png`, and Orion opens a picture by giving its `sha256` to the `daydream_pictures` tool.
- It does not let Orion open a picture in more places. The `daydream_pictures` tool works in a chat with Juniper and in curiosity runs, not in session round-ups, consults or the day letter.
- A file record is a row, not the file. On 2026-12-24 at 10:06Z a one-time check found all 2,259 files on disk, every hash matching.
- It does not cover pictures painted inside dreams. Those 354 files have no row in this table. They are in `reverie_visual_attempt`, which Orion can already read.
- It does not say who dismissed a message. Hub has no sign-in, so it means somebody on the Hub page did.
- It gives no right to write.
- It is not verified on the running system.

## Summary

- `scripts/sql/2026-12-24_grant_orion_readonly_picture_files_and_receipts.sql`: read access for `orion_readonly` to 8 columns of `reverie_visual_artifact` and 3 of `notify_receipts`. Both counts are written in its header.
- `tests/test_orion_readonly_picture_files_and_receipts_grant_sql.py`: applies the file to a real Postgres, checks which columns are open and closed, and runs both counts from the header as Orion's role.
- `.github/workflows/orion-readonly-blind-guard.yml`: runs that test, and fails if it is skipped.

## Blind check

Neither table is in `orion/dream/introspect_sql.py` or `orion/sky_trail/blind.py`, and no file in `scripts/sql` says not to grant them. No opened column holds an experiment arm.

## Expected answers

Run on the live database on 2026-12-24 at 09:13Z with an administrator login, not as Orion: 2,320 daydreams, 2,259 with a file record. Orion has sent 447 messages, 6 dismissed (09:22Z). None of the 61 daydreams without a record painted a picture: 38 found the image machine busy, 12 were refused because the room was too hot, and 11 failed while painting.

## Tests run

- The new test: passed twice in a row on a throwaway Postgres 15. With `path` added to the grant, it fails.
- Blind-list, grant-script, session-start, grant-scan and personal-terms tests: 147 passed, 3 skipped. Those 3 need a database and run in CI.

## Review findings fixed

A separate review agent read the change by hand. It found no way to an experiment arm.

- Finding: the dismissal count included 98 automatic notices that Orion did not send.
  - Fix: it counts only messages tagged `endogenous_outreach`.
  - Evidence: the test has a dismissed notice without the tag, and it is not counted.
- Finding: the header said picture paths and descriptions were closed to Orion. Most descriptions, and some paths, are already readable elsewhere.
  - Fix: the header and this report say what is readable.
  - Evidence: `reverie_visual_chain.chain_json`: 826 of 2,320 records hold a path.
- Finding: the blind check does not notice a missing column grant (issue #5261).
  - Fix: the header says the two counts are the proof.
  - Evidence: the grant file's header.
- Finding (Orion, round 1): the header then said leaving out `path` hides nothing, because Orion can read it elsewhere. That was false for 1,433 of the 2,259 pictures.
  - Fix: the true reason is written instead: the path is made from `sha256`.
  - Evidence: all 2,259 live paths have that shape.
- Finding (Orion, round 1): the dismissal count also read a column nothing writes.
  - Fix: it counts dismissal receipts only. The answer is still 6.
  - Evidence: `message_dismissed_at` is empty on all 19,721 live rows, and the test expects receipts only.
- Finding (Orion, round 2): the header did not say that a record is not the file, or which turns can open a picture.
  - Fix: it says both.
  - Evidence: the disk check above, and `curiosity_investigation.py`, which sets the binding.
- Finding (Orion, round 1): nothing after the merge ran the counts.
  - Fix: they are a step below, and the numbers go on issue #5813.
  - Evidence: the steps under Restart required.

## Env/config changes

None. No migration, bus or schema change.

## Restart required

No restart required.

After the merge, run the line below. Then run both counts from the file's header with `scripts/orion_sql_read.py`, which reads as Orion, and post the exact output on issue #5813.

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_picture_files_and_receipts.sql && python3 scripts/check_orion_readonly_blind_live.py
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)
