# Baseline for PR #6074: the game line is told nobody asked for it

Read-only, taken 2026-12-30 19:34 to 19:41 UTC through `scripts/orion_sql_read.py`. The sentence went live when Hub restarted at 2026-12-30 19:02 UTC. No game line has been written since, so its effect is UNVERIFIED. Compare about 2027-01-06. The three queries are in the body of PR #6074.

## 1. Marker, last 30 days (268 rows)

no source key 92, intention_carry 44, reading_finding_outreach 40, retro_commentary 38, curiosity_outreach 35, consult_brief 14, office_reach_out 4, strain_report 1.

The game line fell from 61 to 38 because the 30-day window slid past busy days, not because of the change. Lifetime: 201 marked rows, 201 delivered lines.

## 2. Lines that announce the choice, last 90 days (word search, a tripwire only)

no source key 31, curiosity_outreach 23, intention_carry 3, reading_finding_outreach 3, consult_brief 1, retro_commentary 0.

## 3. Lines against play

"Asked" is delivered + passed + yielded. No line was ever a PASS.

| Week of | Delivered / asked | Play minutes | Delivered per 100 min |
|---|---|---|---|
| 11-23 | 128 / 132 | 1132 | 11.3 |
| 11-30 | 48 / 49 | 302 | 15.9 |
| 12-07 | 0 / 0 | 69 | 0 |
| 12-14 | 17 / 19 | 190 | 8.9 |
| 12-21 | 3 / 4 | 133 | 2.3 |
| 12-28 | 5 / 5 | 101 | 5.0 |

The 7 days before the deploy (12-23 19:02 to 12-30 19:02 UTC), outcome|count:

```
delivered|7
failed|3
no_frames|2
```

Sittings|play minutes in the same 7 days: `5|120`.

The sitting of 2026-12-29 (33 minutes) had 2 looks, no bid and no line. The cause was not found: Hub's log from before the rebuild is gone.

## What each door tells the turn (prompts read, not counted)

| Door | Says the words are unasked? | Where |
|---|---|---|
| Orion's own message (no source key) | yes, first line | `endogenous_outreach.py` build_outreach_prompt |
| Curiosity finding | yes, always; before the fix below also when the question came from Juniper's chat | `orion/curiosity/outreach_prompt.py` |
| Reading finding | yes | `orion/world_pulse_read/finding_prompt.py` |
| Carry: promise, own choice, attention win, project step, project choice | yes | `orion/prime/intention_sources/` |
| Game line | yes, since PR #6074 | `orion/retro/commentary.py` |
| Strain report | **open**: "no" on the running system on 2026-12-31. PR #6106 adds the line. Change this to "yes" only after the words are read in a stored prompt | `strain_report.py` build_strain_report_prompt |
| Carry: check of a merged letter fix | no; says "You took this on" and that the reply goes to Juniper's chat | `orion/chores/letter_verify.py` |
| Carry: chore, letter fix | no; the prompts ask for a pull request, not a chat message | `orion/chores/turn.py`, `letter_chore.py` |
| Office visit | says Juniper asked for these messages (a standing request); the row is still marked unasked | `office_reach_out.py` build_prompt |
| Consult brief | no Orion turn writes it: code renders a block Claude wrote, saved with speaker Orion | `orion/consult/core.py` render_brief |

Not read: email and notice paths outside `chat_history_log` (the daily letter's full prompt, urgent reports, picture notices).

## The false case (as it was on 2026-12-30)

Fixed on the branch `fix/curiosity-says-she-asked`, which carries this file. Before it:

`_maybe_reach_out_inner` knows `door_why == "asked_by_juniper"` and did not pass it to `build_outreach_composition_prompt`, which said "Nobody prompted that" and "She has not asked you anything". Four such messages were delivered: 2026-11-23, 11-29, 12-16 and 12-30. All four chat rows are also marked unasked. The label means that Orion marked the question as Juniper's; in three of the four, her chat message asked for no run.
