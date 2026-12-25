# Can a stored reading of Prime be rebuilt and asked again?

**No. Not one of the 41 readings that could be checked came back well enough, so the caption trial cannot run on stored readings.** Checked 2026-12-25, step 4 of
`docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md`. No model was called and nothing was written to a database.

## What was found

| Question | Answer |
|---|---|
| Readings in the last 14 days that Prime's model answered | 296 |
| Sent prompt kept in the stored records (turn records, turn sightings, mind runs, acts, Orion's day, cognition traces) | 0 |
| Sent prompt still in the raw bus log | 41 of the 41 newest |
| Older than that log, so the sent prompt is gone | 255 |
| Rebuilt frame identical to the sent one | 0 of 41 |
| Rebuilt frame well enough | 0 of 41 |
| Share of the frame that comes back word for word | 29% in the middle reading, 12% to 44% |
| Standing instructions the same (by hash) as today's code builds | 25 of 41 |

The raw bus log is `orion-bus-mirror`'s own file. It keeps 24 hours and then deletes. So a reading can be asked again exactly for one day, and never after.

"Well enough" was fixed before the first run: at least 95% of the frame's characters in identical lines, and four sections whole (what changed, the concerns, the last reading, what the organs lived).

## What comes back and what does not

- **Comes back:** the unread stretch of the day (99.8%), the last reading (all 41, from the short Redis list of Prime's readings), the attention line (98%).
- **Comes back in part:** what the organs lived (66.5%). Every item line is right (652 of 652), but for 163 of them the note "about your concern" is lost, and so is the last line that says how many were left out.
- **The words are kept, the lines are not:** Prime's concerns. That same Redis list holds the words of 188 of the 203 concerns shown. How old each was, how it stood against the others and how long was left to decide are not in it. The script did not try to write those lines.
- **Not tried, because the code writes over it:** what changed, the waiting list, how concerns ended, earlier moves, what Prime took on, turns that handed back, open questions. Prime's loop saves these in Redis as they are now, with no history. With the concerns they are 31% of the frame. If they cannot be had, no rebuild reaches 95%. That is read from the code, not measured.
- **Not tried, because it was a live read at that moment:** what Prime's processes were doing (24% of the frame), events worth effort (8.5%), energy, needs and a few small ones. Some of it might be worked out again with a lot of work.

In the sections not tried, the small percentages in `rebuild_check.json` are header lines only. They are marked `"tried": false`.

The camera line itself does come back. A looser rebuild is possible: the day, the organs, the last reading and the words of the concerns. That would be a different, shorter prompt than the one Prime read, so an answer to it would not say what Prime would have done.

## What it means for the trial

`scripts/run_caption_trial.py` was not built, because this check had to say yes first.

A trial is possible only on prompts kept from now on. Prime answers about 21 readings a day (296 in 14 days). If 34 in 47 hold both a list and a caption, as the design counted, that is about 15 a day: roughly two weeks of keeping for the floor of 200, and over three weeks for 350. Keeping them means a folder of Prime's full private prompts for that long. Juniper dropped the trial on 2026-12-25, so no prompts are kept.

## How to run it again

`python3 rebuild_check.py > rebuild_check.json`, on athena, with the repo's Python. It takes 4 to 10 minutes, most of it disk reads. It prints counts only: no prompt text, no thought, no id. The bus log moves on, so a later run looks at other readings.

## Limits

- About one day of readings was compared with what was sent. The older 255 have nothing to be compared with.
- Why 16 of the standing instructions differ from today's code was not checked.
- Lines are compared without their order, on purpose: one read in ten is shown in random order for another test, and this check does not look at which.
