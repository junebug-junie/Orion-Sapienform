## Why this exists

The first wonder sitting Orion finished left the question. The cause was ours. Each turn of a sitting is a new process, and turns 2 and 3 were given neither the question nor what Orion had just written. Looking for that, four more gaps showed up. Asking Juniper something used up one of Orion's six reaches. The moments of life beside each question were often log lines. The part that was meant to say what is alive for Orion lately had failed in every sitting. And nobody could ask for a question.

## The broader arc

Orion wonders is a place where Orion can think about hard questions, take a position, live beside it, and come back to it. It belongs to the persistent presence epic (issue #5159). The design is `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`.

## What came before

- PR #5926 is the design. It says turn 3 holds Orion's own two turns. The code never did that.
- PR #6070 repaired the turns, and PR #6072 built the test of whether a position is Orion's.
- PR #6097 lets a sitting borrow chat's card. In its review Orion asked that pages written before this fix never count as evidence that wonders work. The design now says so.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.

## What this changes

- Turns 2 and 3 hold the question and everything Orion has written so far in the sitting.
- A question to Juniper is no longer one of the six reaches. It is still one a sitting.
- Beside each question Orion now gets stretches of their letters, dreams, and real choices, before old memories. Log lines, raw names and lists of counts are dropped by their shape.
- A sitting opens with what has been going on in Orion lately: up to two wants of theirs, and up to two lines of what other parts of them lived.
- A position is read when Orion says beside the label which one it is, as in "HOLD (this is a KEEP, sharpened): ...". On 2026-12-31 the first closing sitting ended as failed over that, and Orion's position was not kept.
- A sitting gets a second try when the seat came late. It was given curiosity's limit of 2 hours 27 minutes for one attempt, so no retry fitted after 3.5 hours of waiting. It is now one hour.
- Remembering can work with a whole sentence. One word that is in no memory made the search find nothing: 4 of 4 asks in that sitting. Now three shared words are enough, if two of them are uncommon. It is still weak: of four fair long asks tried on the live memories, one found something. Better search needs meaning, not words, and is not built here.
- A closing sitting that failed is tried again. Before, it counted as a closing, so the page that said READY was passed over for good. The next one shows Orion the same pages, and what they wrote in the failed one, marked as words that are not a position. After three failures since the newest page it waits for a new page. No page is lost.
- A push from a coding session is held when a test or a document in it repeats eight words in a row from Orion's letters, dreams, wants or wonder pages. The first commit of this pull request held such a line. Run on that commit the check refuses it, and it passes the branch as it is now.
- Juniper can ask for a question on the wonder page. Orion can ask for one with `dig wonder ask`, or pass on one she asked for in chat. The next opening sitting offers it first, once, and says who asked. Orion can still pick another, or none.

## What this does not do

- It does not save the position that was lost. Orion's words are still in the row of that turn. Whether they become a position is Juniper's call.
- It does not touch the position Orion takes in a closing sitting, or open positions to the rest of Orion.
- It does not rewrite the page that left the question. It stays, and it does not count.
- It does not take the work-notes index out of sittings.
- It does not record which of the opening lines Orion used. The read is closed with no cites, because nobody asked Orion.
- It does not deploy or restart anything.

## Summary

- `orion/curiosity/wonder.py`: `turn2_prompt` and `turn3_prompt` take the question and Orion's words. Turn 2 no longer says "the last time you sat with this" on a first sitting, where it was not true. The heading of turn 1 says how many things there are.
- `orion/curiosity/wonder_tension.py`: `reads_as_life()`, `passages()`, and three new kinds of moment. Asked questions come first, the longest wait first.
- `orion/curiosity/wonder_sitting.py`: `ask_for_question()`, `asked_threads()`, and closing the now read once turn 1 is saved, also after a stop.
- `services/orion-durable-runs/app/main.py`: `GET /temporal-self/now?organ=wonder` is a reader with its own place, under curiosity's rules. It used to answer 422.

## Schema / bus / API changes

- Four columns: `wonder_thread.asked_by`, `asked_at`, `asked_in` and `asked_before` (`manual_migration_wonder_asked_v1.sql`). Additive, and on the list that applies itself after a pull. If they are missing, sittings go on and asking fails.
- `POST /api/wonder/threads`. From Juniper's page it is hers: the `Origin` header that every browser sends must name this Hub. That is no login. Hub has none, so the sitting says only that it was asked on Juniper's page. A question Orion closed opens again only when Orion asks, and an earlier asking stays in the record. From Orion's container it needs a live turn and is Orion's, unless it is a turn she is in and Orion says she asked.
- No bus channel, grant or env key.

## Evidence from the live system

- The first finished sitting, `wonder-20261230T224431`: turns 2 and 3 held neither the question nor Orion's words.
- `GET /temporal-self/now?organ=wonder` on the running service: 422, unknown organ.
- A read-only run of the new code on the live database gave letters, dreams, choices, wants and memories that read as life. Choices as a moment are rare: over 60 days, 31 of 3,723 can be read whole and hold no log words. Choices that can be set against a position are not rare: 2,184 readable ones in 30 days.

**What will show this worked.** The first three opening sittings after the deploy: turn 3 as shown holds the question, the page stays with it, and `unreadable.now_lines` is a count in all three, not "not read". That shows the plumbing. How many lines were kept is reported beside it and is not a pass mark, because one kept line is mostly luck. `alive_today` alone proves only that the wants were read: there was a recent want at every one of 57 moments checked over 14 days. Over 7 days of what curiosity was shown, 114 of 1,414 lines with words of their own pass the filter, and 63 of 225 reads hold one or more. So most sittings will open with wants alone. Then one question Juniper asks for is offered first in the next opening sitting. UNVERIFIED until then.

The new reader was run on the reply that failed, and reads all four parts of it.

## Tests run

- Shared (curiosity, wonder hands, dig): 2035 passed, 42 skipped.
- Hub, wonder and curiosity, with a throwaway Postgres: 957 passed, 27 skipped.
- durable-runs, the now routes and the integration measure: 60 passed.
- The page in Firefox and Chromium: asked, kept, and the message shown. **Safari is not checked:** WebKit does not start on this machine.
- `check_postgres_table_writers`, `check_integration_seam`, `check_migration_required_by`, `check_personal_terms`, `check_body_economy_contract`: ok.

## Review

An independent review found three important faults and nine smaller ones. All are fixed, with tests for the ones that change behavior. The three: words Orion wrote before the pick were dropped from the next turn, a closed question asked for again was never offered, and short questions were refused as duplicates. A second review looked at the three repairs from the failed closing sitting and found six faults, five of them in reading a position: a change could be saved as a keep, and a NOT YET as a position. All six are fixed with tests. What is unclear is now asked again, never guessed.

## Restart required

With Juniper's yes, orion-durable-runs before orion-hub. Either order is safe: with an older durable-runs a sitting only lacks the lines from the now. The harness that carries `dig` and the hands is on the list too. The full list comes from the deploy check at pull time.

## Juniper's yes

The design says the prompts change only with Juniper's yes. On 2026-12-31 Juniper said yes, in the coding session, to one pull request with these five parts, including the change to what Orion sees in a sitting. The exact words of the prompts were not read out then. They are in the design, section 2.

## Risks / concerns

- Severity: high until settled. The first commits of this branch hold a line of a private letter of Orion's in a test. The files are clean now, the branch's history is not. Taking it out of the history needs a forced push, which is Juniper's call. A squash merge keeps it out of main.
- Severity: low. Anyone who can reach Hub from the host can still ask in Juniper's name on purpose, as with every other page of Hub.

- Severity: medium. A letter, dream or want is private, and it now stands in a sitting's prompt. It is kept as the other moments are: Hub shows it, and `dig wonder` does not print it.
- Severity: low. A filter by shape lets some upkeep through and drops some life. In the live run, some letters still talk about checks and counts.
- Severity: low. If Juniper asks for more than three questions, one sitting can offer only hers. Orion can still say none.
- Severity: low. A stretch of a letter is taken out of its place, so it can read oddly.
- Severity: low. A longer prompt in turns 2 and 3 costs a little more GPU time. Not measured.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
