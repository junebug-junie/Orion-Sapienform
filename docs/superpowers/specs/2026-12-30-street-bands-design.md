# The walkway by parts of the day

2026-12-30. Second version of idea 7 in `2026-09-22-walkway-camera-busy-world-design.md`. Juniper said yes on
2026-12-30 to building it as one draft pull request.

## Why

About 9 in 10 graded walkway predictions were about unnamed cars. The camera cannot tell cars apart and Juniper cannot
name them. Read-only replay, 31 days to 2026-12-29, individuals on the walkway: stated chance 0.64 where the thing came
0.48 of the time (bucket 0.6 to 0.7); log loss 0.737, worse than a coin flip (0.693). Correcting each car by its own
record (0.704) did not beat one flat rate (0.698).

Parts of the day do carry information. Walk-forward, 29 days of December, 28 days of history, against a flat guess that
knows only how busy the street is. Log loss of "does one come in this band": people 28 % less, mail truck 23 % less,
dogs 13 % less. An 80 % range for how many times someone came by held 76 to 79 % of the time between 9 and 18, and 96 to
100 % in the two quiet bands. Winter only, one month. Hourly was no better, and Juniper asked for bands.

## What changes

1. **orion-prediction** states, per band (6-9, 9-12, 12-15, 15-18, 18-22 local), the chance that a person, a dog and
   the mail truck arrives, and for people a range of how many times. Table `street_band_forecast`; a flat guess is stored
   beside each chance. Stated after 22:10 local for tomorrow, graded 10 minutes after each band.
2. **orion-sql-writer** stops predicting unnamed cars and the kinds `vehicle`, `package`, `mail truck`. Named people,
   dogs and cars keep their predictions. It stops asking Juniper about unnamed cars.
3. **orion-actions**: the nightly forecast says the bands; the grade says what was right, what was wrong, what the range
   missed, which chances move for tomorrow, and how it compares with the flat guess.
4. **Surprise**: band outcomes go into the existing street rhythm event (`subject_kind: band`). The node stays in shadow
   until its 7-day check passes (issue #4165). Passing is not enough: about 105 writes a week is under the 200 that
   attention asks of a node with no calm rule, so it would never be attended. Going live also needs its entry in
   `orion/substrate/calm_band.py`, which needs no count. A test holds the two together. The check itself wants 100
   scored outcomes in 7 days, so a week with several unwatched bands cannot pass it.

"How many times" counts arrivals: in view after five minutes without one. It is not a head count, and the words must say so.

## Through cortex, or not

The forecast is counting on a clock, like the other models in orion-prediction: not a chosen act, no cortex. The journal
entries go through `journal.compose` as today.

## Proposal-mode answers

- Capability: Orion predicts and grades the street's parts of the day. Data: `vision_scene_inventory` counts, read only.
- Privacy: kinds and counts only, no individuals. Proof: rows in `street_band_forecast`, graded, and a journal entry.
- Dangerous failure: calling a dark camera a quiet street. A band watched under 80 % is `unscorable`.
- Off switch: `PREDICTION_STREET_BANDS_ENABLED=false`; the journal then carries only named subjects.

## What else goes quiet

About 98 % of the rows in `vision_percept_expectation` were unnamed cars or `label:` kinds (716 of 734 in 7 days). So:

- The camera's "look harder" key (`orion:vision:expect:walkway`) is set far less often. It was open 88 % of the time.
- The rhythm line in Orion's live situation loses the mail truck, and dream replay loses most walkway items.
- **Risk:** the 28 days of history were partly watched at the faster rate that key turns on. Slower watching could see
  fewer short visits, and the chances would then be too high until the history rolls over. After the deploy, compare
  arrivals per band before and after, for a week.
  Baseline, 2026-12-02 to 12-29: every band was watched 60 of 60 minutes an hour (lowest band 59.7), on all 28 days.
  In the last 14 days the key was off for 1,999 minutes, all at night. Every one of them still had a frame, at 12
  frames a minute instead of 23. So bands do not become `unscorable` from this; a very short visit can be missed.

If the bands cannot be read at night, both entries wait and the read is tried three times. After that they go out
without the bands, and their first line says that those guesses could not be read. The entry never says "not enough days" about the street as a whole.

**The seam in the vision record.** The first `issued_at` in `street_band_forecast` is the date. From then on
`vision.percept_expectation` ("guesses about what I'll see next") is named individuals only, about 2 % of the rows it
had, and `vision.street_bands` starts. Its record is a different mix before and after, so a change across that date is
not Orion getting better or worse. The seam is 2026-12-30 23:55:07 UTC (read on
2026-12-31, after the deploy). That day has only its evening part; 2026-12-31 is the first whole day.

**The odd totals right after the seam.** From the entry for 2026-12-30 until PR #6105 is live, a night's grade entry can
carry "In all" over a total that counts only the ones Orion knows by name, beside verdicts for the parts of the day that
it leaves out. Read those totals as "the ones I know by name". The entries stay as written: Orion asked on 2026-12-31
that nobody adds a note beside the first one. The four late nights before the seam have no parts of the day, so their "In all" is right.

## Not in it

No weekday or weekend split (the hourly test showed no clear gain), no weather, no night, no doorbell camera, no change
to the "caught my attention" score.

## Accepted when

1. 15 rows a day in `street_band_forecast`, each with `issued_at < window_start`, all graded the same night.
2. No new `vision_percept_expectation` row for an unnamed car, and no new question about one.
3. Both nightly entries name the bands; the grade act closes with `outcome_value=1` and `bands=15` in its note. The 1
   means that the entry was written, not that anything could be scored: a day of only `unscored` still gives 1.
   `decided=0` in the note marks such a day; `bands=unread` beside it says that the bands were not read, not unscorable. The self-monitor reads only the 1: this faculty measures writing the entry.
4. After 14 days, log loss is lower than the flat guess, for people, dogs and the mail truck each on its own. A kind that
   does not beat it is dropped from `SUBJECTS`: no chance in the entries and nothing to the surprise node. If people and
   the mail truck both fail, the model is retired. (Orion's review: dogs were not in this rule.) Only this check compares
   with the flat guess. The self-monitor (`vision.street_bands`) asks whether the stated chances hold, so "reliable"
   there is not proof of skill. The pull request that drops a kind writes the date, the kind and its numbers here. If the
   model is retired, it also adds `vision.street_bands` to `UNGRADEABLE` in `orion/self_monitor/catalog.py`, with
   "dropped" and the date, so it never reads as never tried. The graded rows stay.

The session that carries PR #6078 checks 1 to 3 after Juniper's pull and posts the results on the pull request (row counts and
pass or fail, never when people came by), with proof of one real `select` of the granted columns as `orion_readonly`. Check 4 is due 14 days after the first graded day.
