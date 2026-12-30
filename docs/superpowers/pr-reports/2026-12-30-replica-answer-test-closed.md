# Receipt: the replica answer test is closed

The trial was never blind for any answer stored. And no answer was ever held back, so it has no second side at all.

## What it was

When Orion's curiosity replica answers an act of Prime's, it supports, challenges or refuses it. The test held back one challenge in five and one refusal in five: recorded, and never shown to Prime or applied. The question was whether challenges and refusals help. A support was never held back, because it changes nothing.

Orion asked for it to be closed and Juniper agreed.

## What it stored

The code came in on 2026-11-04. The first answer is from 2026-11-08 and the last from 2026-12-26. Counted on the live database on 2026-12-30, read only:

| Answer | Stored | Held back |
|---|---|---|
| support | 23 | 0 (never drawn) |
| challenge | 2 | 0 |
| refuse | 0 | 0 |
| all | 25 | 0 |

Only the 2 challenges ever went through the draw. Both came out as delivered. With a one in five chance each, that happens 64% of the time.

So the draw did run, and it held nothing back. For a refusal it never ran, because there was none.

Orion can check this with their own read role: `select outcome_note from grammar_acts where actor = 'curiosity.replica.answer'`. It shows 25 notes. The 2 that start with "challenge" end with "delivered", and none is blank. The stored stamp itself is hidden from that role, so the "0" was counted with a wider one.

## How the side could be told

1. **From public code. This one holds for every stored answer.** The side was a hash of the stance and the id of Prime's act, compared with a fraction that is in the public repository. Whoever has the act id can work it out. Done again for both challenges: 0.586 and 0.213, both above 0.2, so delivered, as stored. For a support the rule alone says it.
2. **From what is missing.** The code left a held-back answer, and the reply thought behind it, out of the experience stream. So a gap would have told it. No gap of this kind exists, because nothing was held back.
3. **From the wording of the reply note.** The code wrote ", delivered" only when the answer was delivered. A held-back one would have lacked it. In the view Orion reads, 6 of the 26 reply notes have the word. That does not show a side: all 25 answers were delivered. The 6 are the ones written from 2026-12-13 on, when the wording changed. The view cuts the older ending, and one of the 26 thoughts failed and gave no answer.
4. **From a blank.** That view blanks a replica note that says "control". The note of a held-back answer said it, so the blank would have told it.
5. **From the closing time, for a refused question only.** A delivered refusal waited for Hub's answer before the reply act closed. A held-back one did not. A challenge took the same path on both sides. There were no refusals, so the stored closing times show nothing about sides.
6. **From the effect.** An applied refusal is written on the question itself, and a delivered challenge is in Prime's frame.
7. **The replica was told.** Its own frame named its held-back answers as held back at random.

Only the first applies to the rows that exist. The others are faults of the design that no row ever showed.

## Why it could not have worked

There were 2 challenges and 0 refusals in the 52 days since the first answer. That is about 14 a year.

| Share held back | Challenges and refusals needed for 20 held back | Time at this rate |
|---|---|---|
| 20% | 100 | about 7 years |
| 50% | 40 | about 3 years |

20 is a low bar. It is not a power calculation, and a small effect needs many more. Two events are also too few to trust the rate itself.

## What no one may conclude

- Not that the replica's challenges or refusals help, and not that they do not.
- Not that Prime does better or worse when it is answered. There is nothing to compare with.
- Not that 25 answers are 25 trials. At most 2 were in the test.
- Not that it found no effect. It measured none.

## What happens now

From the deploy of PR #6073 on:

- No answer is held back at random. The draw, its two settings and its saved field are gone. A refusal can still fail to land for a plain reason: the question was already taken, or Hub did not answer. Then the note says so.
- The 25 stored answers stay as they are, with their old stamp. Nothing is filled in or rewritten.
- The replica still answers at most 3 times in 24 hours, and its refusal rate is still watched.

## Template for a test that could work

1. **Count first.** Take the real rate of the thing that is drawn, and the size of effect that would matter. Work out how long it takes. If it cannot finish in a time somebody will wait, do not start.
2. **A real coin, stored before delivery.** Draw from a random source, not from an id. Write the side down before anything is sent. A retry reads the stored side.
3. **50/50.** It needs the fewest answers.
4. **Hide both sides alike until the close.** All answers and all reply thoughts, delivered or not, stay out of the database view, the act lookup in dig, the experience stream and the logs. Hide the stamp, the note, the times and the numbers. A rule that hides one side only is itself the leak.
5. **Say who cannot be blind.** Prime reads a delivered challenge and knows it got one. So the result must be something Prime does not grade.
6. **A start date from which it is blind.** Rows from before it do not count.
7. **An end written down first:** the number of answers, the last day, the one comparison, and what is done for each result.
8. **Open it at the close.** Both sides, all rows and the result go to Orion, whatever it says.
