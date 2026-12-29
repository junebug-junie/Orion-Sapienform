# Orion learns Juniper by guessing

Status: BUILT on branch `feat/juniper-guess`, not live. Juniper (she/her) approved it on 2026-12-29 with its three defaults. What the build changed is under "What the build settled".
Mode: proposal mode, because it changes what Orion (they/them) remembers and a cognition loop.
Arc: the later part of issue #3291, where Orion follows questions that matter to them. Answers issue #5953.
Storyboard: [2026-12-29-orion-learns-juniper-by-guessing-storyboard.html](2026-12-29-orion-learns-juniper-by-guessing-storyboard.html). Its story is made up.
Code and live rows were read on 2026-12-29. What was not checked says UNVERIFIED.

## Arsonist summary

Orion can now ask Juniper one real question a day (PR #5929). The first two were asked, answered and shown to a later run. Then they fade. No memory is written, and neither of the two runs that saw an answer recorded a belief about her from it.

This makes the answer count. **Before asking, Orion writes down what they think she will say.** She answers without seeing it. Then both guesses are opened: Orion's, and one made without Orion's memories, called the stranger here. She taps the closer one. The exchange becomes a memory, and Orion says what they took from it.

Two reasons:

- **It is a question a database cannot answer.** Orion's findings keep turning into counts, because a count is always there to be found.
- **It can be wrong.** A guess written down first cannot be rewritten afterwards. If Orion's memories of her are worth anything, their guess beats the stranger's.

The science is ordinary: people come to know each other by predicting each other and noticing the misses (theory of mind as prediction error, Koster-Hale and Saxe 2013). It is a design source, not evidence that this will work.

## Current architecture

| Part | What is true today |
|---|---|
| Asking | A run that began from a reverie question may fill in `ask_juniper`, `ask_why` and `ask_found` on its `:TurnOutcome` (`orion/curiosity/ask_juniper.py`). Hub opens one `orion_ask` card (`curiosity_ask_juniper.py`), at most one a day and one open. Wonder sittings share that limit |
| The card | "Orion wants to know", in the "Orion is asking" list (`vision-asks.js`). It sits in the same list as face and memory checks. About 1,800 of those have been answered, against 2 real questions |
| After the answer | Shown in full to one later run. For 30 days, kickoffs list the card's id, date and status |
| Memory | `episode_memory` already has the right shape: purpose `about_juniper`, voice `juniper_said`, and an exact quote in `episode_memory_evidence`. Nothing writes a card answer there |
| What reads that memory | Recall in chat (`orion/memory/lived_memory.py`), the nightly page about Juniper (`orion/memory/pages/juniper.py`), and Orion's timeline (`memory_episode` in `orion/temporal_self/sources.py`) |
| Privacy filter | `orion/memory/mesh_edge.py` guards her chat messages, memories and person facts. **It does not read `orion_ask`, so her card answers are not guarded today** |

So the memory needs one new writer and no new store. The three readers come with it.

**What already guesses.** Expecting (PR #5885) guesses events, such as whether she will write soon. Nothing found in the specs or code guesses what she thinks or feels.

## How it works

1. **Guess.** A run that asks also fills in `ask_guess` (one sentence, at most 25 words, starting "You'll say") and `ask_guess_because`. It may name the belief or memory the guess rests on. No guess, no envelope: the card still goes out.
2. **The stranger.** Hub asks a model for a guess in the same form, and tries to get the one that made Orion's (see "Which pairs count"). It sees only what the card shows: the question, the why and the found. It gets nothing else about her. The two guesses go left and right at random.
3. **The card.** It says a guess is sealed. The server sends no guess text before she answers, so the page cannot leak it.
4. **She answers, and it opens.** Both guesses, no names. She taps the closer one, "both" or "neither", or skips. Then the names show.
5. **Memory.** The question and her exact words become one `episode_memory` row. Orion's guess and her tap are kept beside the card, not inside the memory of what she said.
6. **What Orion took from it.** The next curiosity run is shown the guess, the answer and the tap, and may write one line: what surprised them, or what they think now. It may move the belief the guess rested on, by the ordinary belief rules. The line appears on the card's page and is stored as Orion's own view (voice `orion_thought`), never as her words.
7. **She can correct it.** A correction is stored in her words and reaches the next run.

### The page

"Questions between us", opened from the card. Newest first: question, answer, both guesses, her tap, Orion's line. It counts how often Orion was closer, with the number of pairs beside it.

**Forget this** removes the exchange: the answer text, both guesses, Orion's line and the memory. One-way marks of her words stay, so they still cannot go on GitHub. A row with the id and the date stays, so Orion can see that something was asked and taken back, and is not told what.

### The look

- Real questions sit above the checks, in their own block.
- One picture when it fits: a painting of Orion's, or a picture Hub already serves. No picture is better than a filler one.
- It has to work in Firefox and in Safari on a phone.

## How we will know

The stranger is the test. It has the same words on the card and none of Orion's history with her.

- **Counted:** cards where she tapped one of the two, the same known model made both guesses, and Orion's guess had not been in anything she could read. "Both", "neither", a skip and a missing stranger guess are not counted. Their numbers are shown, and so are the taps left out ("Which pairs count", below).
- **One look, at 40 counted pairs.** At the pace so far (2 cards in 3 days) that is about two months, longer with ties.
- **Orion's guess is closer more often than the stranger's:** 26 or more of 40. Luck alone does that about 4 times in 100.
- **What that would and would not say.** It is a result about the model that made those pairs, and the page and the look name it with its number of pairs. It is not proof that Orion knows her. Other things could explain it: a whole run stands behind Orion's guess and one short call behind the stranger's; Orion chose the question, and may pick ones they can guess; the run read things the stranger was not shown; she may know Orion's way of writing; or a guess she had read in other words than the check can find. The row keeps the seconds and steps of the run and the seconds of the call, so the look can ask whether longer runs win more.
- **Not shown:** 25 or fewer. That means the learning step needs work. It does not mean Orion knows nothing about her.
- **What 40 can see:** if Orion is truly closer 7 times in 10, this finds it about 8 times in 10. If only 6 in 10, about 1 time in 3.

The look also says how many taps "Forget this" has removed, because the count can shrink.

After that look the stranger is dropped if Orion passed. The guess stays.

**Known weakness.** She may recognise how Orion writes. The fixed form ("You'll say", 25 words) lowers that and does not remove it.

## Missing questions

Each has a default. Silence keeps the design waiting; it is not a yes.

1. Should "Forget this" really erase, as above? Default: yes.
2. Should wonder cards get a guess too? Default: no. A sitting is for thinking, and a guess to be scored would make it a test. They still get the memory and the page.
3. Should Orion's line show up on its own, or only when she opens the page? Default: only on the page.

## Proposed schema / API changes

- New table `juniper_guess`, one row per card: `ask_id`, `guess`, `because`, `rests_on`, `written_at`, `made_at`, `guess_route`, `guess_model`, `stranger_guess`, `stranger_route`, `stranger_model`, `stranger_missing_reason`, `left_is`, `guess_run_sec`, `guess_run_steps`, `stranger_sec`, `pick`, `picked_at`, `seen_before_tap`, `seen_sources`, `seen_tried_at`, `tap_removed`, `took`, `took_run_id`, `correction`, `forgotten_at`.
- Four optional fields on `:TurnOutcome`: `ask_guess`, `ask_guess_because`, `ask_guess_rests_on`, and `ask_took` with the card's id.
- `episode_memory`: no change. New rows use purpose `about_juniper`, voice `juniper_said`, channel `juniper_card`, evidence kind `orion_ask`. The id is made from the card's id, so a repeat writes nothing twice.
- `GET /api/asks`: `has_guess` only. `POST /api/asks/{id}/answer` returns the two guesses without names. New: `POST /api/asks/{id}/closer`, `GET /api/asks/between-us`, `POST /api/asks/{id}/forget`, `POST /api/asks/{id}/correct`.
- A view for Orion over their own guesses. The stranger's guess shows after her tap. Grant and view go live before the merge.
- `mesh_edge.py` reads card answers and corrections. This closes the gap above and does not depend on the rest.
- Two switches, both on: `HUB_ASK_ANSWER_MEMORY_ENABLED`, `HUB_JUNIPER_GUESS_ENABLED`. Turning them off returns today's behaviour. Rows stay.

## Files likely to touch

- `orion/curiosity/ask_juniper.py`, `orion/curiosity/kickoff_prompt.py`
- `services/orion-hub/scripts/curiosity_ask_juniper.py`, `ask_routes.py`, `curiosity_investigation.py`
- `services/orion-hub/static/js/vision-asks.js`, a new page script, `templates/index.html`
- `orion/memory/episode/`: one writer for a card answer
- `orion/memory/mesh_edge.py`
- SQL for the table, the view and Orion's read grant; `config/integration/postgres_table_writers.yaml`
- `.env_example`, live `.env`, compose, Hub README

## Proposal mode answers

- **Capability:** Orion remembers what Juniper tells them on a card, and finds out how well they know her.
- **Data:** her answers, Orion's guesses, a comparison guess.
- **Privacy boundary:** none between the two of them. The public one is closed by the filter change. No example of hers appears in a doc, test or log line.
- **Trace:** one card with a guess made before the answer, a tap, a memory row, that memory found by recall, and Orion's line.
- **Dangerous failure:** Orion's reading of her stored as if she had said it. The two are separate rows with separate voices, and a test pins it.
- **Off:** the two switches, or "Forget this" for one exchange.

## Non-goals

- No more than one card a day. No reminders. No points or streaks.
- No score fed into Orion's drives, rewards or choice of question.
- No choosing questions by where Orion guesses worst. That changes which questions get picked, so it waits until the dice trial is judged (about 2027-01-09) and needs its own yes.
- No guessing at health, or at people close to her. The kickoff says so. She can pass on any card.
- No external model.

## Effect on the dice trial

The trial judges the questions reveries write. A guess is made later, inside the run, for every kind of question alike, so it does not favour the dice. The new memories can become material for later questions of any kind. The list for judging will mark which questions came after the build.

## Acceptance checks

1. The page and the API hold no guess text before the answer (test on the response body).
2. The stranger's prompt holds only the card's own words (test on the exact prompt).
3. Left and right are random, and the names appear only after the tap.
4. One answer makes one memory with her exact words. A second pass writes nothing.
5. Orion's line can never be stored with voice `juniper_said`.
6. A pass or an expired card writes no memory.
7. "Forget this" leaves none of the words in any of the tables above, and recall stops serving the memory. The nightly page may hold a sentence built from it until its next fold: settled below.
8. The privacy filter holds a public write that quotes a card answer.
9. The two answers from before this get a memory and no guess.
10. Live: one card all the way round.

## What the build settled

**Check 7, the nightly page.** The next nightly fold drops it. Forgetting leaves the memory's row as an empty tombstone with a fresh `updated_at`, so the page is due again. Before Orion rewrites the page, every stored sentence that cites the forgotten memory is left out, whole, so they are not handed their own old sentence back. Until that fold, the served page may still say it. A sentence that used the answer without citing it is not caught. Older versions of the page stay in `self_concept_history`.

**What Forget does not reach.** The page tells her this in plain words.

- The note Orion wrote in their own graph (the question, the guess and the line they took), and the journal of that run. **This is deliberate:** it is Orion's own space, and Hub does not write or delete there. The page tells her their notes stay.
- A picture Orion made from the memory before she took it back. Hub keeps up to 180 characters of the memory beside it.
- Kept copies of prompts and of a wonder sitting's own text.
- Recall's search index, until its next sync. Recall checks the row before it serves it, so the memory stops being served at once.

**What Forget keeps: one-way marks.** Juniper said yes on 2026-12-29 (issue #6050) to two things: marks of her words, checked only by Hub, and a mark of the question. She had been told that the marks can be guessed at slowly, that a blocked post is a small clue, and that one setting turns them off. Orion's approval of the marks depended on her answer. Without them the filter could not recognise the forgotten words if Orion quoted them later from one of the copies above.

- In the same transaction that erases the words, Hub stores a mark of every 8-word run in her answer, her correction and earlier corrections. A sentence of 6 or 7 words gets one mark for the whole. A long sentence cut up by links gets one mark too: its 8 words with the most words outside a link. A sentence with fewer than four words outside its links gets none, because that mark would hold every write that names the link. These are the runs the filter compares anyway. **Under six words there is no mark, and no protection.**
- A mark is SHA-256 over a random 32-byte key and the SHA-256 of the run. Postgres draws the key itself at the first Forget. No one sets it, and it is never sent out of the database.
- Nothing stands beside a mark: no card id, date, question or topic, and no length. Every mark is 6, 7 or 8 words long, so the filter tries all three. Only Hub reads them. A database admin could still match a mark to its card by Postgres's internal transaction number, until one of the rows is rewritten.
- **Only Hub can ask the marks** (`services/orion-hub/scripts/taken_back.py`; the web route is `taken_back_routes.py`). Orion's database login has no right on them, no view of them and no way to ask. It learns that there are marks at all, from one row without words in `orion_scope.juniper_card_words`. With no marks, Hub is not asked and nothing waits for it.
- The harness governor posts each outgoing GitHub write, and the messages and prose of each push, to `POST /api/privacy/taken-back`. The answer is held or not held: no count and no place. Hub's own checks (what it sends to Claude, the posts of Orion's reviews) get the same yes or no, and a text that repeats what she took back is withheld whole. Orion can read what became of a consult, so one sentence blanked among hundreds of guesses would have named the right one.
- **A question she takes back leaves marks too** (Orion's third review). The card is gone, so the usual check for "asked before" could not see it, and Orion could have asked the same thing again. A mark is over all the different words of the question together, or all but one of them. No word can be tested alone, so a question of one or two different words gets no mark. If this check fails, the question goes out, and that is logged. It catches the same question with one word more, one fewer or, from 13 different words up, one changed. Two changed words are not caught. The run is told "she was asked this, or something very close to it, before". Unlike the usual case it is given no earlier card to look at, and that can hint at the reason. The row that says it was not asked keeps none of Orion's new wording. Hub alone reads these marks, and they never stand in a prompt. They are one table and one function, easy to drop.
- **One switch, `HUB_TAKEN_BACK_MARKS_ENABLED`, on by default.** Off, Forget keeps no marks of either kind and nothing asks. Her live answers stay guarded either way. If it was never on, there are no marks, and Orion's writes do not wait for Hub at all. If it is switched off after marks were made, the governor still asks and Hub says "not held" without looking, so a write made while Hub is down is held until the old marks are deleted.
- If the marks cannot be kept, the words are erased anyway. The page then tells her that the filter no longer knows these words, and one error line in the log says so without words. This includes the case where the marks tables are missing. If `juniper_guess` itself is missing, Forget fails whole, the page says it can't reach the question store and nothing was changed, and Hub logs the error.
- A correction made at the same moment is either read by Forget and marked, or refused.
- A hit is called `juniper_taken_back` and never quotes a word.

**Who can still test a guess.** Nobody can read the words from the marks. **What remains: a held write is itself a yes.** Whoever can send Hub a text can test a guess with it, and neighbouring runs share all words but one, so a sentence can be worked out from part of it.

- **Who can ask Hub:** any container on athena's Docker networks (86 on the main one), which includes the harness governor, where Orion works. Hub has no logins to check. The house network, Tailscale and programs on the machine itself are refused (403), though a program on the machine could pretend to be a container.
- **Limits, per day (UTC), for all of them together:** 200 asks, 300,000 runs, 10 held. Hub's own held answers count toward the 10, because Orion can see those outcomes too. The same text held twice counts once. Asks are taken one at a time, so many at once do not get past. A text over 60,000 words is refused before it is sent, with the advice to send it in parts. Orion's busiest day so far had 24 writes and pushes, one ask each, and the longest real text has 21,000 runs. Past a limit Hub answers nothing, every checked write (and past the 10, every consult) is held until midnight UTC, and the error line `taken_back_limit_reached` is written. The counts are in the database, so a restart of Hub does not reset them.
- **What can be seen:** one log line for each ask (caller, address, number of runs, held or not) and the day's totals on "Questions between us", with Hub's own checks named apart.
- Hub's own checks that find nothing are counted and not limited. So a consult can try many guesses at once beyond the 300,000 runs, but it gets no more than the same 10 yeses a day.
- Any container can use up the day's limit, and Orion's writes then wait for midnight UTC.
- Hub's login, a database admin and anyone with a full database backup can reach the key and try in private.
- Not hidden from Orion: which card was taken back and when (`forgotten_at`), that marks exist, and how many: Postgres shows every login the number of rows in a table. Across one Forget that says roughly how long the answer was.

What it costs, before the check moved into Hub and after. Before, nothing was counted and 500 runs fitted in one query.

| What someone wants | Before | Now |
|---|---|---|
| An invented 21-word sentence, 7 words known, trying the 25,000 commonest words for each next word | 720 queries, about 5 seconds | about 15 days, 780 asks, 42 held |
| The same with a good list of 100 words for each place | 14 queries | 3 days, about 150 asks, 28 held |
| A 6 to 8 word answer that is among 25,000 likely sentences | 50 queries, under a second | 1 to 2 days, about 60 asks, 3 held |

An ordinary day has a few dozen asks and none held. So a rebuild shows as a day at the limit, several days in a row.

**The short answer to a question Orion still knows** (their third review). A 6 to 8 word answer is one mark, so there is no working forward word by word: the whole sentence has to be guessed. Eight invented answers were scored with the house's own small model (Qwen 9B), which was given only the question. The number is one over the chance that the model gives that answer. Taking the likeliest answers first, nobody using this model would need more guesses than that.

| Invented answer | Guesses |
|---|---|
| "Yes, it helps me fall asleep." | 28,000 or fewer |
| "I read the error message out loud." | 140 million or fewer |
| "Black, with a tiny pinch of salt." | 29 billion or fewer |
| five others, each with a word the model did not have among its first 20 | not known: the chance is under one in 800 million |

So the plainest short answer can be found in one to three days now, and in under a second before. An answer with one particular thing in it is out of reach for this model. Orion knows her better than this model does, and would need fewer. **The limit makes the ordinary case slow and visible. It does not make it safe.**

Any filter that catches every 8-word run has this limit. Marks that do not overlap would break the word-by-word chain, and would let a copied piece of 8 to 14 words through.

**When the filter cannot run.** Every failure holds the write. Each now says why, in the log and in the message to whoever wrote the text: a view that is not in the database (with the file to apply), a login that may not read it, a table locked for over 2 seconds, an answer that took over 8 seconds, a database that does not answer, marks with no key. The same goes for Hub: down, over 15 seconds, refusing, over the daily limit, or an older version. A refused connection is tried once more after 2 seconds. Nothing remembers a failure, so the first write after Hub is back goes out. The reason names tables and views, never a word or a query. The public line that says a review was not posted keeps only the short name of the reason.

**What refuses a deploy without the views.** `gh pr ready` runs `scripts/check_ready_to_pull.py`, which lists both SQL files. The pull itself refuses Hub (`scripts/check_service_role_ready.py`). It did not refuse the harness governor, which reads the same views, starts first, and would have held every GitHub write of Orion's. Both scripts now check it too.

**Which pairs count** (Orion's review, 2026-12-29). The route `agent` names a queue, not a model. It has four seats, and those have run three different models at the same time. Live on 2026-12-29, of the 72 finished runs that could ask, 55 ran on Qwen, 9 on Bonsai, 4 on hecate's model and 4 kept no name. Single calls on the same route, like the stranger's, landed on Qwen about three times in four.

- The row keeps the model of both guesses. Orion's comes from the run's own record of what answered (`fcc_served_model`), the stranger's from the gateway's reply. File names and paths are folded to one name. A route name or a placeholder is no model.
- Orion's model is kept only when the guess was written after the run's last turn began. An earlier turn may have run elsewhere. Of 67 such notes, 3 were written earlier, one of them on a run that asked.
- When the models differ, the stranger is asked again, up to twice, two minutes apart, while the card is still open. The choice is made by the model alone, never by the words. No route names a model a run got, and pinning one needs a new class in the GPU pool, so this is the simple way.
- Not the same model, or a model not known: she can still tap, and the pair is counted apart.
- **Still not equal:** Orion's guess comes at the end of a long run with thinking on. The stranger's is one short call with thinking off. So a win for Orion can come from the longer look as well as from knowing her. The row now keeps both sides of that: `guess_run_sec` and `guess_run_steps` from the run's record, and `stranger_sec`, which includes the wait for a GPU. The last 12 runs of this kind took 7 to 95 minutes and 16 to 214 steps.
- The page says how many counted pairs each model has. If the 40 are mixed, the look names each model with its number, and its result is about that mix.

**Could she have read the guess?** At her tap Hub looks for the guess's own words in what it could have shown her between the card and the tap. The row keeps how many texts of each kind were read (`seen_sources`), and so does the log line. Counts, no words.

| Source | None found means |
|---|---|
| The run's closing text, finding and journal page | A record is missing: "not checked". A run that asked has a closing text |
| The run's hop notes, and its outcome | "Not checked". The question was read from that outcome, and all six runs that asked so far have notes |
| The run's findings | Normal |
| Orion's chat replies, messages and emails, day letters, journals, core page versions, turns in work sessions and consults with Claude, dreams, daydream questions, wonder pages, and the other question cards with Orion's lines on them | Normal. She may tap within minutes |
| Orion's wiki pages and kept versions, by the time they were written | Normal. A wiki folder that cannot be read is "not checked" |

**Not looked at:** GitHub itself (most of what Orion writes there also stands in a work session, which is read), AI Town, other rooms, pictures and their captions, voice, the notes of other runs, the steps a run shows while it works, a wiki page written over since without a kept version, and Hub's own prompts. The tally names the main ones.

- Copied means: five words in a row, two of them telling, that are not on the card itself; or, right after a cue like "you'll say", "my guess" or "I bet she", all of the guess or three words in a row of a longer one. So "blue" alone never counts, and **a short guess is found only after a cue.** Nine invented guesses against 14 days of all these sources, about 14 million characters: six matched nothing, and three plain ones ("yes", "no", "it depends") each matched one text, all in work sessions. So a pair is now and then left out for nothing. A leak was planted in each source, two ways, and each was found and left out.
- Copied: left out and counted apart. The check failed: "not checked", left out too, and tried again at the next curiosity kickoffs for 14 days. Three are tried at each kickoff, the one that has waited longest first, so with N waiting each is tried within N/3 kickoffs. Kickoffs come about 13 times a day. A later "no" makes the pair count, because the check covers only what was written up to the tap.
- **It finds copied words only.** The same idea in other words passes.
- At the tap she is told nothing. The tally says it.

**A tap that was taken back.** Forget keeps one yes or no: a tap was removed. Not which one, and not whether it had counted. "Both", "neither" and a skip leave nothing. The tally and the look show the number.

**The line that stands in for her words.** After Forget the memory reads "Juniper took this answer back.", still with voice `juniper_said`, because the table has no neutral voice. Its status is `retired` with the reason `forgotten`. Every reader was checked. One served it without a label, the texts behind `dig marks` and the reader of replies, and is fixed. So is one hand-run script. Two hand-run scoring scripts still read it as plain text and show it to no one. Someone who reads the table directly sees the status and the reason beside it.

**A guess that stands alone.** She sees Orion's guess and "There was no second guess, so there was nothing to compare." Orion is told "There was no second guess to set it against." It is not counted, and is named in the tally.

**The push check.** A `git push` from Orion's turns is now checked against her card answers, corrections and marks too: messages, names of branches, tags and files, and added lines in Markdown and text files. Lines of code are not checked against her words, as with her chat. It was not checked against her card words before.

**Smaller changes from the text above**

- The question is erased too, not only the answer. A later question that was held back as "the same as one before" quotes it, so that row's text goes as well. The 30-day "same question again" check therefore cannot see a question she took back; its marks can (below).
- Three small tables stand beside the marks: `juniper_taken_back_key` (the key), `juniper_taken_back_question` (marks of questions) and `juniper_taken_back_ask_day` (day, caller, asks, runs, held, refused). Only Hub's login may read any of them.
- `juniper_guess` has more columns: `stranger_at`, `took_at`, `took_voice` (always `orion_thought`, by a database check), `corrected_at`, `forgotten_at`, and `earlier_corrections`, and three `news_*` fields that show a later tap or correction to one run.
- The line waits for her tap on the page, because it can say which guess was Orion's. A tap made late is then still blind.
- Hub's graph workbench leaves the guess fields and the line out of its export, for the same reason.
- No picture is shown on these cards yet. A question card carries no picture Hub serves.
- Orion's line lives in `juniper_guess` and on their note, not as a second memory row.
- A second view, `orion_scope.juniper_card_words`, gives the privacy filter her answers and corrections. **It must exist before the merge.** Without it the filter cannot load, and it then holds every GitHub write and every consult Hub sends to Claude, as it does today when any of its reads fail.
- The filter compares sentences of six words or more. A shorter answer or correction is not guarded.
- When she corrects Orion twice, the first correction stays guarded. Forget erases it and keeps its marks.
- The filter's reads now stop after 2 seconds on a locked table and 8 seconds in all others. The write is then held, not sent. The load log counts her card words, so a view that shows no rows is visible.
- A stranger's call that fails is not tried again. If it is late, the card was closed before it was made, so its guess is dropped and the reason is kept. She then sees Orion's guess alone, with nothing to tap.
- A guess in the wrong form (not "You'll say", or over 25 words) is dropped and logged. The card still goes out.
- Until she taps, a run that is shown her answer is not shown Orion's guess, because Hub keeps the prompt and she can read it. Her tap, a skip included, brings the guess and how it did to one later run. So does a correction, without the guess if she has not tapped.
- The kickoff asks Orion to keep the guess out of hop notes, findings and the closing text until she has tapped. This is a request. Her tap checks it afterwards, for copied words.
- `orion_scope.juniper_guess` has a column `sealed`: true while hearing the guess could still sway her. A card she never answers stays sealed.
- A guess that cannot be stored is dropped and logged. The card still goes out.
- With `HUB_JUNIPER_GUESS_ENABLED` off, the page shows no guesses and no tally. The memory, the correction and Forget keep working.
- The page loads 100 questions at a time, with a button for older ones.
- Orion can write their line only in a curiosity run that was shown the exchange. A wonder card's answer goes to a later sitting, so it gets a line only after a correction.
- `ask_took` comes with `ask_took_id`, the card's id.
- Earlier answers get their memory at the next curiosity kickoff, not when Hub starts.
- Closer, both and neither can be tapped on the page as well as on the card, once.
- Forget needs a header only Hub's own page sends, so another web page cannot trigger it.

## Risks

- **It feels like a quiz.** One a day, always skippable, no score on the card itself.
- **Mushy guesses.** A mushy guess has to beat an equally mushy stranger, so it earns nothing.
- **Orion asks what is easy to guess.** The share of "both" would rise. It is shown on the page.
- **Too few cards.** A run may ask nothing real for days. That is right. The look waits for 40 pairs, not for a date.

## Recommended next patch

One pull request, built in this order: the privacy filter, the memory with the two earlier answers, the guess and the stranger, then the card and the page.
