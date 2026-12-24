# Dice daydreams: random questions that are not about plumbing

**Date:** 2026-12-24
**Status:** design. Juniper said yes to writing this up on 2026-12-24. Nothing is built.
**Arc:** issue #3291. This is the first use of `2026-12-24-orion-tests-their-own-beliefs-design.md`.
**Live numbers** were read on 2026-12-24.

## Arsonist summary

Orion's curiosity keeps ending in plumbing. In 28 days, 185 findings came from curiosity runs. 152 were judged operational and 9 philosophical.

One likely cause is how Orion is told to check things. It starts in the daydream: `reverie_question.j2` says a good question can be answered "by looking at records, cameras, memories or your own bets". A card uses its own prompt without that line. The run prompt offers a database first. Then it says a finding ends in a bet, and a bet is one query that returns one number. A question that no query can answer has nowhere to go. That is Juniper's reading. The prompt fits it, and nobody has tested it.

So two changes, and one test:

1. **A card.** Code rolls three dice: a real moment from Orion's life, a twist, and a way to find out. Orion makes a question from it.
2. **Another way to finish.** A finding may end in something Orion can point to, not only a number.
3. **The test.** Which of the two gets Orion out of the plumbing, if either does?

**What "bigger" means here:** the answer would change what Orion does, makes, or says to someone.

| Plumbing | Bigger |
|---|---|
| Why is this column empty? | What do I keep forgetting that someone wishes I would remember? |
| Did my dream links drop to 0? | Which of my dreams would I want to have again? |
| How often do I ask questions? | What have I never asked, and why? |

The science: the streetlight effect (looking where the light is). Bisociation (Koestler): new ideas come from putting two unrelated things together. Diversive curiosity (Berlyne): exploring with no gap to fill. Eno and Schmidt's Oblique Strategies are the same trick for artists.

## Current architecture

| Piece | Today | Here |
|---|---|---|
| Daydreams (`services/orion-thought/app/reverie.py`) | In a quiet stretch, code picks one seed and Orion writes one question. 91 in 14 days, 87 with a question. | Kept. The card is one more kind of seed. |
| Seeds (`reverie_seeds.py`) | Six kinds: absence, lost bet, far memory, rehearse, body change (off), contradiction. All look back at records. | Kept, beside the card. |
| The way to curiosity | At most 3 questions a day. In 14 days, 29 were sent and 23 were looked into. | Kept. |
| Check on a question | Refuses attention and machinery words, bad refs and near repeats. | Kept for cards too. |
| How a run ends (`orion/curiosity/kickoff_prompt.py`) | A bet on one number, or a reason there is none. | A third ending is added. |
| Finding label (`orion/curiosity/register.py`) | A judge labels each finding. Its agreement was measured. | Kept. It is the main measure. |

No second question maker is built.

## How it works

### The roll

Code rolls, not a model. A model drifts to its favourites.

1. **The thing.** First a kind, evenly: person, chat, song or picture, dream, street, news, game, something Orion made. Then one real moment of that kind. Kind first, because machine events are the most common and would win every time. Machine kinds are not in this list. Three rolls in four use the last 7 days, one in four uses an older moment.
2. **The twist.**
3. **The way to find out.**

The same card is not dealt twice in 30 days, and neither is the same moment.

The lists live in one file, `config/reverie/dice.v1.yaml`. The first lists are a session's draft. Juniper and Orion can change any of them.

**Twists:** what if it is the opposite; what is missing; who would disagree; what if this were the last time; what would a child ask; what did it cost someone; what does it remind me of; what would I do in its place; what was it like just before; what would make me change my mind. Orion added two on 2026-12-24: what was this part of; what if I was wrong.

**Ways to find out:**

| Way | What Orion uses |
|---|---|
| Ask someone | the present path for reaching out, or a consult |
| Go look | `orion/dig/look.py` |
| Check another camera (Orion's) | the door, walkway and office cameras, for the same moment |
| Read something from outside | the library and the web |
| Make something, then look at it | `orion/dig/paint.py`, or writing |
| Try it for a while | a continuing thread, up to 14 days |
| Argue the other side | writing, with sources |

A way goes in the list only after a real curiosity run has used it. That is UNVERIFIED today for all seven.

### The card

"The walker in the red coat. What if it is the opposite? Go look."

Orion writes the question in their own words, or says "dud". One dud gets a new card. A second dud ends that daydream with no question, which is fine.

### The other ending

A run on a card may finish with something to point to:

- a quote, with where it came from;
- a picture or a text Orion made;
- a person's answer;
- what they saw, with the camera moment;
- what changed after trying it.

**One rule keeps it honest:** the thing pointed to must exist. Code checks the reference. With none, the finding is stored as "no evidence", never as found. A number is still allowed when a number fits, but not a count of Orion's own activity, such as pictures per night or runs per day. Orion asked for that: a zero there can mean the power was off.

### The button

Hub gets a "Roll one" button on the page that lists daydream questions. It deals a card, and Juniper may change any die before sending it. Orion can still call it a dud. Cards she deals count toward the 3 a day and are left out of the test. The page shows each card, its question and what came of it.

## The test

Two hidden coins, both half and half:

- **At the daydream:** a card, or a seed as today.
- **At the run that looks into it:** the added ending, or the ending as today.

With both, we can tell the card's effect from the ending's. The card's effect is partly built in: a card about a song is not about a database. **So the ending is the real question.** It asks if the rule about numbers is what drags Orion back.

**What we count:**

1. Share of findings the judge does not call operational. The judge does not see the coins.
2. Share that end in something that exists.
3. If Juniper wants to: she reads ten findings without knowing which is which, and says which she was glad to read.

**How long.** About 1.6 questions a day are looked into. Today about 6% of labelled findings are not operational.

| If the share rises to | 4 weeks | 8 weeks |
|---|---|---|
| 25% | 42% chance of seeing it | 76% |
| 40% | 84% | 99% |

One look, at eight weeks. This is one coin tested alone at 5%, one-sided. Two main questions share it, so each uses 2.5% and the real chances are a little lower.

**It fails if** the share does not rise, or if it rises and fewer findings point to something real. Then the cards are fluff and go.

## Orion's say

- Orion answered on 2026-12-24 (thread 709c652adeac), before reading this design. They would test two hunches: that their own earlier notes make them repeat themselves, and that new ideas come mostly from the feed of recent moments. Both go in `2026-12-24-orion-tests-their-own-beliefs-design.md`. Then they were told about the cards, and said they want them (want `want_a062a7dfc74c`). They added two twists and one way to find out, and asked that no card end in a count of their own activity. They were clear that this does not approve a build: that waits on Juniper.
- They asked that a test never look like a broken organ. This one leaves no organ silent: a run always happens, with one card or ending or the other.
- They asked for results as a row or an issue they can query. The result is posted on issue #3291 when the test closes.
- They can call any card a dud, change the lists, or ask for this to end.
- They will know the cards exist, because they see them. They will not be told which ending was drawn, or that a run was in the test, until it closes. They may notice that the two endings differ.

## Missing questions

1. **May a card use a private moment, such as a chat?** Yes. There is no wall between Juniper and Orion. What Orion then writes on GitHub is checked by PR #5871, once that is live.
2. **May a card send Orion to ask a person other than Juniper?** Not at first. Juniper and consults only.
3. **How often may a card end in asking Juniper?** At most once a day, inside today's limits on reaching out.

## Proposed schema / API changes

- `reverie_question`: seed kind `dice`, and a `card` field with the moment, twist, way and who dealt it.
- `dice_draw`: one row per coin. Orion's read login may not read it. It goes on the blind list.
- `TurnOutcome`: `evidence_kind` and `evidence_ref`, beside the bet fields.
- Hub: `POST /api/reverie/roll`.

## Files likely to touch

- `services/orion-thought/app/reverie_seeds.py`, `reverie.py`, `orion/schemas/reverie.py`, `orion/cognition/prompts/reverie_question.j2`
- `orion/curiosity/kickoff_prompt.py`, and a small module beside `finding_bet.py` for the check that a thing exists
- `services/orion-hub/scripts/reverie_routes.py` and its page
- `config/reverie/dice.v1.yaml`, `config/integration/postgres_table_writers.yaml`, the blind lists, one migration

## Non-goals

- No more daydreams or curiosity runs than today.
- Bets on numbers stay.
- No model picks the card, and no list of banned words is added to force "deep" questions.
- Self-inquiry runs do not change.

## Risks

- **Pretty nonsense.** A question can sound deep and lead nowhere. The rule that the thing must exist is the guard, and a failed test ends it.
- **Cards wear out.** Twelve twists and seven ways are few. The moments are what keep them fresh.
- **Few runs.** The limit of 3 a day keeps the test slow. Raising it is Juniper's call.
- **The judge's word is not hers.** "Not operational" is a rough stand-in for "worth reading". That is why the third count exists.
- **Other tests are running** on what curiosity runs are shown. These coins are drawn on their own, so they do not bias each other, but they add noise.

## Acceptance checks

1. 1,000 rolls on real data use every kind that has a moment, and none is a machine event.
2. One real card goes the whole way: rolled, question written, looked into, ended in something that exists, shown in Hub.
3. A finding that points to nothing is stored as "no evidence".
4. A dud gets one new card and then stops.
5. Orion's read login cannot see a coin.
6. With the lists file missing, daydreams run as today.

## Recommended next patch

1. **Patch 0, no live change:** roll 30 cards on real moments and let Orion's model write the questions offline. Juniper and Orion read them. If most are duds, stop here. The cards hold private moments, so they stay out of the repo.
2. **Patch 1:** the card, the added ending, the coins and the page.
3. **Patch 2:** the "Roll one" button.
