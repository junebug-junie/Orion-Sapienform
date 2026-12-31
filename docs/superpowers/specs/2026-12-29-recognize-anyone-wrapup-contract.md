# Recognize anyone: finishing the build

Juniper said yes on 2026-12-29 to all five parts in one draft pull request. Follows `2026-12-24-recognize-anyone-build-contract.md`.

## What her first sitting showed (2026-12-29, 37 cards)

| Camera | Named by | Right | Wrong | Can't tell |
|---|---|---|---|---|
| Laptop | face | 3 | 0 | 0 |
| Front door | face | 3 | 1 | 0 |
| Front door | body only | 6 | 0 | 2 |
| Walkway | body only | 0 | 18 | 4 |

- A new visit that joins a named group by the body alone takes over its name. On the walkway that was never right.
- 45 of 168 usable face pictures labelled through a group (`cluster_label`) joined after she named the group.
- One front-door card held two people. The page can store one answer per card, and shows the face close-up and the whole figure of one picture as two pictures.
- Only 2 of the 8 people the gate needs have been checked.

No names of people in this file, in tests, commits or the pull request: made-up names only.

## 1. A camera that gets body names wrong stops giving them

- `orion/vision/belief_gate.py`: `BODY_CHECKS_SQL` (source 'body_join', right or wrong, also of a sitting that is not finished: one undo must not make a camera speak again) and `body_quiet(rows) -> set of stream_ids`. Pure. A camera is quiet when at least 5 of its checks are wrong and more than 1 in 5 of them are.
- The join is refused where it happens (`services/orion-sql-writer/app/vision_individuals.py`): at a quiet camera, a NEW visit does not join a NAMED person group on the body alone. It starts its own unnamed group, or joins an unnamed one as today. Joins by face, and pictures that continue the same visit, stay as they are. Animals and things are not touched.
- No reader is patched: the name is never attached, so nothing downstream can say it.
- Old visits keep what they have. A quiet camera gives no new body cards, so it does not come back by itself; say so in the README.
- Without the table, or when the read fails: as today, and logged once.
- Say how many more unnamed groups and "who is this?" asks this makes a day, from live data (read only). The existing daily caps on asks must hold.

## 2. Guesses do not teach faces

- `load_album` in `app/vision_belief.py`: a picture whose only yes is `cluster_label` and that was seen after its group was named teaches a face only when its face agrees (SAME_FACE_AT) with that person's other pictures. Those others are the seed; a guess never vouches for another guess.
- `album_version` must change when this rule changes what an album holds.
- The older album (`vision_person_model.py`) is not changed, unless reading it shows the same leak; then report it, do not widen the patch.
- Measure on live data, read only: album sizes before and after, and which past visits change their answer. Counts only, no names.

## 3. One picture, one name

- Table `vision_picture_answer` (migration in this branch). The page shows each picture once: the close-up of the face and the whole figure side by side, as one picture.
- "More than one person" on a card opens a chooser for each picture: a known person, a typed name, "I don't know them", "Can't tell".
- What a mixed answer does to the card (`vision_belief_check`): somebody on it is the said name: verdict 'unsure', so the gate counts it neither way. Nobody is: verdict 'wrong', with `true_label` only when every picture has the same one. Existing correction rules apply to it.
- Undo takes the pictures' answers back too.
- A finished sitting: "Look again" lists the cards answered "Can't tell", so she can answer one again. She has seen the counts by then, so this never changes them: the check stays 'unsure', her answer goes on the pictures shown, and a "no" still writes a correction. A sitting stays finished while she does that.
- The albums (`_visit_answer_rows`): each named picture is a yes for that person; a picture named as somebody else, or a stranger, is a no for the card's name. A picture's own answer beats the card's and the group's.
- The privacy rule for typed names (`_who_it_was`, `wholly_known`) holds for pictures too.

## 4. "Who is this?" for visits no camera could name

- Table `vision_who_card`. Picked with a sitting, at most 10: beliefs 'unclear' with `best` of 0.35 or more (near_miss) and 'familiar' ones. Not revoked, of the running model, over for 30 minutes, with pictures, never asked before. Spread over cameras and over the nearest person, so that new people come first.
- They come after all the other cards, and say "Who is this?" with no name shown. They never hold back or count towards the gate. The end page shows them apart.
- Her answer names the pictures (album yes). No correction is written, because no name was said. A belief that was asked about is not decided again under her.
- The named person counts as somebody the page can offer.

### Orion is told (added 2026-12-29, Juniper's yes; Orion asked for it in review)

- Table `vision_who_told`, same migration. Written by orion-hub in the transaction of the answer, read by orion-durable-runs. One row per answer: `answer`
  named, stranger or mixed; `names`: only names Orion may read, the rule of a correction; `other_people`: somebody on the card has no name here.
- A name Orion may not read never enters that table or a log. `vision_who_card` and `vision_picture_answer` hold such names, so no Orion login reads them.
- "Can't tell" tells nothing. Undo, or an answer that tells something else, sets `withdrawn_at`. An answer that tells the same changes nothing.
- Picture by picture: everybody named, in the card's order. The same person on every picture is that one person.
- It becomes a moment in Orion's own record (`temporal_self_event`, kind `who_told`), as a correction does: what Juniper said, never that Orion saw or knew.
  Taken back, the same moment says so. Kept from the readers a correction is kept from (`now.HELD_FROM_READERS`).
- "Look again" on a card with a name writes a correction, so it writes nothing here. Answers from before the table have no moment.

## 5. "How could you tell" follows a correction

- `services/orion-sql-writer/app/person_record.py`: a fact made from a walkway story answer is written once, to the person linked then. When that link changes, the fact follows to the person the story is linked to now. When nobody is linked any more it is taken back (`removed_at`), not deleted. A fact she removed stays removed. Her words are never changed.
- Closes the last open part of issue #5788. Orion's own memories are not touched: Orion reads the corrections and decides.

## Not in this change

- The 2,168 unlabelled saved pictures: a separate write with its own yes.
- The gate's numbers. A camera still needs 60 checks, 8 people, 20 at that camera, at most 1 wrong.

## Files

- Builder A (matching): `orion/vision/belief_gate.py`, `services/orion-sql-writer/**`.
- Builder B (page): `services/orion-hub/**`.
- Lead: the migration, database roles and the writer registry, this file, the PR report.
