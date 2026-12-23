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
- PR #5835 (open) tries a better face model silently. This change does not depend on it. They merge cleanly.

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

1. **Who a visit is.** Every minute, up to 40 faces from the visit are averaged and compared with the pictures Juniper labelled.
   They fit: "Juniper (from the face)". They are clearly not hers, and one person is in view: "someone I don't know". In
   between, or fewer than 3 faces: "Juniper (probably)" stays.
2. **Labels count at once.** The album is read live. A picture labelled or taken back counts on the next pass. A refused picture is never used
   as her. No enrollment, no second album, no new service.
3. **The Room line** says who and why, then the newest caption: `Room (seen 5 min ago): Juniper (from the face) has been in view for 30
   minutes. Caption of one frame: "..."`. The age is the caption's own. The "not live" caution stays.
4. **The day cue** (stance step) says `Juniper (from the face) has been in front of the laptop since 11:37`.
5. **Old is not now.** Chat drops a visit row not refreshed for 5 minutes. A name, match or face last seen over 30 minutes ago no longer
   counts. The newest faces decide then, or it is "(probably)" again.
6. **Orion stops asking "is that you?"** when the face fits and one person is there. With "(probably)" they may still ask.
   A name given earlier in the visit does not silence a live "this face is unmatched"; only the visit's own faces do.

## What this does not do

- It does not touch `identity_confirmed`. That field means the live check matched, and other code acts on it.
- It does not prove Juniper is home, open a card from the laptop, or send a message.
- It does not name anyone but the camera's usual person. Everyone else is "someone else" or "someone I don't know".
- It does not rewrite closed visits.

## Summary

- `orion-sql-writer` compares the faces of a visit, several together, with Juniper's live labelled pictures and writes the ground into the visit row.
- `orion/vision/room_visit.py` is the one place that turns that row into words. The Room line and the day cue both use it.
- Old readings expire: 5 minutes for the row, 30 minutes for a look at the person.
- Recognition is weak with today's face model. The counts are below, the harder ones included.

## Outcome moved

Read-only run of this code on the live database, 2026-12-23 20:02 UTC: the current laptop visit reads "Juniper (from the face)", 39
faces, score 0.658. The live row said "Juniper (probably)" and chat said "Someone". UNVERIFIED until deployed: a real chat turn.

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
laptop        laptop         9       1       0   (nobody labelled these; not proof)
```

Harder count (`--ungrouped`: pictures the live system had already grouped are left out too): **none of Juniper's 8 visits is
recognised**, 0 of 8 fits, 8 unsure. Others: 1 fits, 40 unsure, 4 misfit. The laptop row does not change.

- 8 visits of hers are very few. The bars were chosen on this same small set.
- One other person looks much like her to this face model. In the live run she led the next person by only 0.012, so the words can
  switch between "(from the face)" and "(probably)" from one minute to the next.
- Most strangers show too few faces to be called a misfit. They still read "Juniper (probably)" at a room camera.
- A misfit at the office camera can open a "Who is this?" card (at most 4 a day, as before). At the laptop it never does.

## Files

- `services/orion-sql-writer/app/visit_faces.py` (new): the comparison. `app/vision_office_sessions.py`: who the visit is.
- `orion/vision/room_visit.py` (new): the one place that turns a visit row into words for chat.
- `orion/situational/context.py`, `perception_reader.py`: the Room line. `orion/temporal_self/stance_cue.py`: the day cue.
- `services/orion-durable-runs/app/temporal_self_store.py`, `main.py`: adds who is there while serving the day frame.
- `services/orion-hub/scripts/office_reach_out.py`: knows the new ground. Without this it would have said "not you".

## Schema, bus, env

No migration, no new env key, no bus change. `vision_office_session.who` (JSON) gains `face` and the basis value `face`.

One new database read: cortex-exec's login needs SELECT on `vision_office_session`. It is in
`scripts/sql/2026-12-23_grant_orion_cortex_exec_room_visit.sql`, **not applied, waits for Juniper's yes**. Without it only cortex-exec's own Room
line keeps saying "Someone", with one warning per process. Hub and durable-runs already have the read.

## Tests

Run on athena, with a throwaway Postgres 16:

- `orion/situational`, `orion/vision`, `orion/temporal_self`, Hub office reach-out, durable-runs day frame: 1037 passed.
- sql-writer visit faces, office sessions (pure and Postgres), person model: 152 passed.
- cortex-exec Room line and camera choice, database role files: 87 passed.
- Hub tests matching "outreach or temporal_self": 686 passed, 14 skipped (run before the last review fix, which touches no Hub file).
- durable-runs `test_temporal_self_chronicle.py` and `test_personality_loop.py`: 37 passed, 1 skipped, 5 failed. The same 5 fail on main here:
  this machine's Python has no `psycopg`. CI has it.
- Gates: all `scripts/check_*.py` calls found in the workflows pass, and `check_personal_terms.py` finds nothing.
- Not run: the full Hub, durable-runs and sql-writer suites (athena is overloaded; CI runs them).

## Review

Code review skill (low) plus a read of the whole diff. Found and fixed:

- **Only the face ground expired.** A name or match from early in a long visit would have covered whoever sat down later, and silenced
  Orion's question. Now all three expire after 30 minutes. Tested.
- A caption from before this visit could describe the previous person. It is now limited to this visit.
- The "face" ground was unknown to Hub's office reach-out, which would have said "not you". Fixed and tested.
- cortex-exec's login could not read the visit rows. Written down in the registry, the role file and a grant file.

## Restart

Readers first, the writer last. Old Hub code does not know the ground "face" and would write "not you, as far as the camera
could tell" in an office reach-out.

1. orion-hub
2. orion-durable-runs
3. orion-cortex-exec, all lanes (Room line only; needs the grant to say who)
4. orion-thought (only for "have been" when two people are there)
5. orion-sql-writer (writes the new who)

The rebuild script also lists orion-explorer, orion-prediction, orion-mind and orion-vision-council, because they import
shared files. Nothing in them changes behavior.

## Risks

- A wrong "(from the face)" for someone who looks like her, at her own camera. Said with its ground, not taken back later (issue #5788).
- Cost: about half a second of database work per open visit per minute, bounded at 40 faces and 200 album faces per person.
