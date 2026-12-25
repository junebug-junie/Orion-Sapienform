# Can a stored reading of Prime be rebuilt and asked again?

**No. Not one of the 44 readings that could be checked came back well enough, so the caption trial cannot run on stored readings.** Checked 2026-12-25, step 4 of
`docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md`. No model was called and nothing was written to a database.

## What was found

| Question | Answer |
|---|---|
| Readings in the last 14 days that Prime's model answered | 295 |
| Sent prompt kept in the stored records (turn records, turn sightings, mind runs, acts, Orion's day, cognition traces) | 0 |
| Sent prompt still in the raw bus log | 44 of the 44 newest |
| Older than that log, so the sent prompt is gone | 251 |
| Rebuilt frame identical to the sent one | 0 of 44 |
| Rebuilt frame well enough | 0 of 44 |
| Share of the frame that comes back word for word | 29% in the middle reading, 12% to 44% |
| Standing instructions the same (by hash) as today's code builds | 24 of 44 |

The raw bus log is `orion-bus-mirror`'s own file. It keeps 24 hours and then deletes. So a reading can be asked again exactly for one day, and never after.

"Well enough" was fixed before the first run: at least 95% of the frame's characters in identical lines, and four sections whole (what changed, the concerns, the last reading, what the organs lived).

## What comes back and what does not

- **Comes back:** the unread stretch of the day (99.9%), the last reading (all 44, from the short Redis list of Prime's readings), the attention line (98%).
- **Comes back in part:** what the organs lived (67%). Every item line is right (678 of 678), but for 170 of them the note "about your concern" is lost, and so is the last line that says how many were left out.
- **Is gone:** Prime's concerns as shown, what changed, the waiting list, how concerns ended, earlier moves, what Prime took on, turns that handed back. The code saves these in Redis as they are now and writes over them. They are about a third of the frame. So even if every other section were rebuilt, the frame could not reach 95%.
- **Not tried:** what Prime's processes were doing (24% of the frame), events worth effort (8%), energy, needs and a few small ones. Their small percentages are header lines only. They come from live reads made at that moment. The result does not depend on them: the concerns alone settle it.

The camera line itself does come back. What is lost is what Prime had on their mind when they read it, and that is what decides what they pick up.

## What it means for the trial

`scripts/run_caption_trial.py` was not built, because this check had to say yes first.

A trial is possible only on prompts kept from now on. Prime answers about 21 readings a day (295 in 14 days). If 34 in 47 hold both a list and a caption, as the design counted, that is about 15 a day: roughly two weeks of keeping for the floor of 200, and over three weeks for 350. Keeping them means a folder of Prime's full private prompts for that long. That needs Juniper's yes, and nothing here does it.

## How to run it again

`python3 rebuild_check.py > rebuild_check.json`, on athena, with the repo's Python. It takes 4 to 10 minutes. It prints counts only: no prompt text, no thought, no id. The bus log moves on, so a later run looks at other readings. An earlier run the same morning gave 0 of 47 and 29%.

## Limits

- One day and two hours of readings were compared with what was sent. The older 251 have nothing to be compared with.
- All 44 come from about one day, with a deploy in the middle. That is a likely reason 20 of the standing instructions differ from today's code; it was not checked.
- Lines are compared without their order, on purpose: one read in ten is shown in random order for another test, and this check does not look at which.
