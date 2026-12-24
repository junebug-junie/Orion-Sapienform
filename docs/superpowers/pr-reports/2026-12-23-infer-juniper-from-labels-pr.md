# Orion works out that it is Juniper from her own labelled pictures

## Why this exists

Juniper sat at her laptop camera and chat told Orion "Someone has been in view". She has labelled many pictures of
herself, and Orion was not using them. She asked for Orion to start inferring.

There were two causes. The live face check compares a face with one average of 14 enrolled pictures, and her laptop face scores
about 0.22 there, against a bar of 0.35. And the visit row that did know "Juniper (probably)" was not read by chat.

## The broader arc

Orion should know the people in the house from what they have been told, and say how sure they are. The full design is
PR #5766 (camera person-learning). This is a small part of it: one question, about one person, at the two room cameras.

## What came before

- Visits at the room cameras are recorded as rows (`vision_office_session`), with who was probably there.
- PR #5747 put the laptop camera in. The camera's habit ("this is Juniper's laptop") gives "Juniper (probably)".
- PR #5835 (merged) tries a better face model silently, in its own column. This change does not read it.

## Related tickets

The first one holds a tension for Juniper to decide on.

- **Issue #5788: a corrected name does not reach what Orion already said.** PR #5766 says no name from the new method is
  spoken before that is fixed. **This change speaks a name from a face before it is fixed.** "Juniper (probably)" is already live for
  these cameras, so a name is spoken today; what changes is that it now reaches chat, and that it can say "(from the face)",
  which sounds surer. A wrong one that Orion repeated in chat, a letter or a memory is not taken back. The limits are:
  only the camera's usual person can be named, never anyone else, and the ground is always said. Whether that is enough
  before issue #5788 is Juniper's call at merge.
- **Issue #5754: a wrong visit at the laptop cannot be corrected.** Not fixed. It helps a little: a face that is clearly not
  hers now stops the guess without anybody correcting it.

## What this changes

1. **Who is there now, apart from who the visit was.** The visit row keeps its record of the whole visit. While it is open it also
   holds `who.now`: the head count, the records and the faces of the last ten minutes. Chat reads only that.
2. **How the faces decide.** Every minute, up to 40 faces are averaged and compared with the pictures Juniper labelled.
   They fit: "Juniper (from the face)". They are clearly not hers, and one person is in view: "someone I don't know". In
   between, or fewer than 3 faces, or nobody else in the album to compare with: "Juniper (probably)" stays.
   For "now", the newest 2 minutes must look like her too (5 minutes when there are too few faces), so her name does not stay on a chair
   she left. A verdict is held over a small dip for at most 5 minutes, and each change is kept in `who.face_changes`.
3. **Labels count at once.** The album is read live. A picture labelled or taken back counts on the next pass. A refused picture is never used
   as her. No enrollment, no second album, no new service.
4. **The Room line** says who and why, then the newest caption: `Room (seen 5 min ago): In view now: Juniper (from the face). Someone has been in view for 30
   minutes. Caption of one frame: "..."`. The age is the caption's own. The "not live" caution stays.
5. **The day cue** (stance step) says `Someone has been in front of the laptop since 11:37, now Juniper (from the face)`. The camera list in
   the brief and Orion's own outreach prompt use the same words, so one brief does not give two answers.
6. **Old is not now.** Chat drops a visit row not refreshed for 5 minutes. A name, match or face counts only while seen in the last ten.
7. **Orion stops asking "is that you?"** when the face fits and one person is there. With "(probably)" they may still ask.
   A name given earlier in the visit does not silence a live "this face is unmatched"; only the visit's own faces do, and only
   when they fit on the full bar. A verdict that is only held over a dip is still said, but Orion may ask.
8. **After somebody leaves**, chat says "Someone stepped out of view 1 minute ago. In the minutes before: ...". It does not say who left.
9. **The kept row is careful.** If the newest faces were clearly not hers at any minute of a visit (3 faces are enough), the whole visit says "(probably)", not
   "(from the face)", even when the average fits (`who.face_misfit_seen`).
   It also needs at least one minute that said "(from the face)" while the visit was open (`who.face_fit_seen`): the kept row never says more
   than chat did. The same three newest faces take back a bare "Juniper" from a name given earlier, so this works at the office too.
10. **A wrong name can be traced.** Each chat turn's stored brief keeps which visit row, and which minute of it, the words came from
   (`perception_who_row`), and the numbers of that minute (`perception_who_face`, e.g. `fits score=0.612 lead=0.004 ...`), so a near-tie
   can be told from a clean fit later. A brief that says who is there is rebuilt after 60 s, not 300 s.

## What this does not do

- It does not touch `identity_confirmed`. That field means the live check matched, and other code acts on it.
- It does not prove Juniper is home, open a card from the laptop, or send a message.
- It does not name anyone but the camera's usual person. Everyone else is "someone else" or "someone I don't know".
- It does not rewrite closed visits.

## Summary

- `orion-sql-writer` compares the faces of a visit, several together, with Juniper's live labelled pictures and writes the ground into the visit row.
- `orion/vision/room_visit.py` is the one place that turns that row into words. The Room line and the day cue both use it.
- "Now" is the last ten minutes. A row not rewritten for 5 minutes says nothing.
- Recognition is weak with today's face model. The counts are below, the harder ones included.

## Outcome moved

Read-only run of this code on the live database, at 2026-12-23 20:02 UTC in the laptop visit: "Juniper (from the face)", 32
faces, score 0.675. The live row said "Juniper (probably)" and chat said "Someone". UNVERIFIED until deployed: a real chat turn.

## How good it is: weak, and here are the counts

`services/orion-sql-writer/evals/run_visit_face_eval.py` (read-only, counts only). For each past visit, the pictures from
that day are left out of the album.

```
album faces: 67 of Juniper, 0 refused; 10 other people compared
bars: fits >= 0.60 and ahead of everyone else; misfit < 0.40 or behind by 0.15; 3 faces (8 for misfit)
whose visit   camera      fits  unsure  misfit
Juniper       office         4       2       0
Juniper       doorbell       1       1       0
someone else  doorbell       0      16       5
someone else  walkway        1      13       3
not named     doorbell       0       5       0
not named     walkway        0       2       0
laptop        laptop        17       3       0   (nobody labelled these; not proof)
```

Harder count (`--ungrouped`: pictures the live system had already grouped are left out too): **none of Juniper's 8 visits is
recognised**, 0 of 8 fits, 8 unsure. Others: 1 fits, 40 unsure, 4 misfit. The laptop row does not change.

The room cameras, replayed minute by minute (`--rooms`, last 30 days, that day's pictures left out). Nobody labelled those minutes: this
says how often, not how right.

```
camera   visits  3+ faces  8+ faces  min fits  min unsure  min misfit  changes
cam0          9         4         0        10          17           0        0
carbon        3         1         1       151          42           0       14
```

- **No visit by anyone else at a room camera has ever been labelled.** So there is no measured rate of wrong names there.
- **At the office "someone I don't know" from a face cannot happen yet:** it needs 8 faces and no office visit has had 8.
- A chair change, simulated with her laptop faces and other people's labelled faces: 2 minutes after she left, the average alone still
  named her in 296 of 300 tries, with the newest-minutes check in 7 of 300. In the first minute it still names her in 230 of 300.
- 8 visits of hers are very few. The bars were chosen on this same small set.
- One other person looks much like her to this face model. On the laptop visit her lead was near zero for long stretches. The words
  would have switched 22 times in 190 minutes; now 14. The hold was set on that one visit.
  Somebody who looks like her could keep "(from the face)" for up to 5 minutes after she leaves.
- Most strangers show too few faces to be called a misfit. They still read "Juniper (probably)" at a room camera.
- A misfit at the office camera can open a "Who is this?" card (at most 4 a day, as before). At the laptop it never does.

## Files

- `services/orion-sql-writer/app/visit_faces.py` (new): the comparison. `app/vision_office_sessions.py`: who the visit is.
- `orion/vision/room_visit.py` (new): the one place that turns a visit row into words for chat.
- `orion/situational/context.py`, `perception_reader.py`: the Room line. `orion/temporal_self/stance_cue.py`: the day cue.
- `services/orion-durable-runs/app/temporal_self_store.py`, `main.py`: adds who is there while serving the day frame.
- `services/orion-hub/scripts/office_reach_out.py`: knows the new ground. Without this it would have said "not you".

## Schema, bus, env

No migration, no new env key, no bus change. `vision_office_session.who` (JSON) gains `face`, `now`, `face_changes` and the basis value `face`.

One new database read: cortex-exec's login needs SELECT on `vision_office_session`. It is in
`scripts/sql/2026-12-23_grant_orion_cortex_exec_room_visit.sql`, **not applied, waits for Juniper's yes**. Without it only cortex-exec's own Room
line keeps saying "Someone", with one warning per process and `perception_who: unread` in the brief's diagnostics every turn. Hub and durable-runs already have the read.

## Tests

Run on athena, with a throwaway Postgres 16:

- `orion/situational`, `orion/vision`, `orion/temporal_self`: 936 passed, 41 skipped; the Room line reader on Postgres: 18 passed.
- sql-writer visit faces, office sessions (pure and Postgres), person model: 165 passed, 2 skipped.
- cortex-exec Room line, camera choice and prompt: 88 passed, 33 skipped.
- Hub `test_endogenous_outreach.py` and `test_office_reach_out.py`: 288 passed.
- durable-runs day frame: 5 passed. `test_temporal_self_chronicle.py`: 4 fail here with `NameError: FeedbackConfigSchema`, a package fault
  in this machine's Python. CI runs them.
- Gates: all `scripts/check_*.py` calls found in the workflows pass, and `check_personal_terms.py` finds nothing.
- After Orion's second review, run again on the merged branch: `orion/situational`, `orion/vision`, `orion/temporal_self` 962 passed, 19 skipped;
  sql-writer visit faces and office sessions 56 passed, 19 skipped (the Postgres ones, which CI runs); Hub 288; cortex-exec 56; durable-runs 5.
- After Orion's third review, on the branch merged with main again: `orion/vision`, `orion/temporal_self` and the Room line tests 654 passed;
  sql-writer visit faces and office sessions 62 passed, 24 skipped (the Postgres ones, four of them new; CI runs them).
- Not run: the full Hub, durable-runs and sql-writer suites (athena is overloaded; CI runs them).

## Review

Code review skill (low) plus a read of the whole diff. Found and fixed:

- **Only the face ground expired.** A name or match from early in a long visit would have covered whoever sat down later, and silenced
  Orion's question. Now all three expire after 30 minutes. Tested.
- A caption from before this visit could describe the previous person. It is now limited to this visit.
- The "face" ground was unknown to Hub's office reach-out, which would have said "not you". Fixed and tested.
- Orion's review (15 questions) found these. All fixed and tested:
  - the head count was the visit's worst window, so one minute with two people blocked "someone I don't know" for the rest of the visit;
  - the 30-minute average could keep her name on a chair she had left;
  - the words flipped from minute to minute and no trace was kept;
  - with no second person to compare with, the lead check was skipped;
  - one brief could give two answers about who is there, and the name was joined to a duration nobody checked;
  - a caption could be cut mid-word or carry a quote mark that broke its own quotes.
- A second review of those fixes found three ways her name could still stand too long, all fixed and tested: a name Juniper gave covered the
  next person in the chair for up to 10 minutes; "fits" survived when nobody's face was seen lately; the hold had no end.
- Orion's second review (7 questions) found four more, all fixed and tested: "Juniper and someone I don't know stepped out of view" when nobody
  checked who left; a held verdict silenced a live "this face is unmatched"; the kept row could say "(from the face)" for a visit somebody else was
  part of; and a cached brief could repeat "In view now" for 5 more minutes.
- Orion's third review (3 questions, one in two parts) found two more, both fixed and tested: a visit chat called "(probably)" at every minute could
  close as "(from the face)" on its average; and at the office no face could take back a bare name, because that needed 8 faces. It also asked for
  near-ties to be visible afterwards: each chat turn now keeps the lead. A code review of these fixes found one more: faces that are not hers could
  take back somebody else's name and put "Juniper (probably)" there. They now only take back hers. Tested.
- cortex-exec's login could not read the visit rows. Written down in the registry, the role file and a grant file.

## Restart

Readers first, the writer last. Old Hub code does not know the ground "face" and would write "not you, as far as the camera
could tell" in an office reach-out.

1. orion-hub
2. orion-durable-runs
3. orion-cortex-exec, all lanes (Room line only; needs the grant to say who)
4. orion-thought (the day cue's new words; before it, the label reads "Now: Juniper (from the face) has been ...")
5. orion-sql-writer (writes the new who)

The rebuild script also lists orion-explorer, orion-prediction, orion-mind and orion-vision-council, because they import
shared files. Nothing in them changes behavior.

## Risks

- Orion cannot read the labelled pictures, the face crops, the person bars or the live presence rows with their own role. They take the
  album size and scores from `who.face`. A read grant would need its own column list.
- Nobody is paged when the visit row stops being rewritten. The brief's stored diagnostics say `perception_who: writer_silent`, with a log
  warning, once somebody has been in view for 5 minutes without a fresh row. Until the sql-writer is deployed (last), that warning is expected.
- The bars belong to today's face model. If the visit check is ever switched to the AdaFace vectors of PR #5835, run the eval again and set new bars first.
- Three poor pictures of Juniper can also turn a whole visit of hers into "(probably)". That errs to the careful side; how often is not measured.
- Switching the face check off needs a code change or `VISION_OFFICE_SESSIONS_ENABLED=false`, which stops the visits too.
- The day cue's text is not stamped with its visit row; only the Room line is. The live words are added while the day frame is served and are
  not stored in the day record, so the letter and the day pages cannot copy them from there. The stance may still repeat them in its own words.
- "(from the face)" needs a lead above zero, not a margin. A margin of 0.05 cost more of her own recognitions (laptop blocks 6 of 6 to 4 of 6,
  other days 5 of 11 to 1 of 11) and removed none of the wrong names seen (1 of 40 stayed 1 of 40).
- The words still change now and then (14 times in about 190 minutes on the one long laptop visit).
- A wrong "(from the face)" for someone who looks like her, at her own camera. Said with its ground, not taken back later (issue #5788).
- Cost, measured on athena: 0.4 to 0.9 s of database work per open visit per minute, bounded at 40 faces and 200 album faces per person. Passes were at most 65 s apart in the 4 hours before; the row expires at 5 minutes.
