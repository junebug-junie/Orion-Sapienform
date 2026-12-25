# Expeditions: explorers that bet, go out, and come home wrong

Status: PROPOSAL (proposal mode: it touches Prime's moves and the exploration loop). Nothing here is built. Juniper asked for the design and storyboard on 2026-12-25. The paper trial, each build step, every deploy and every switch need their own yes from her.

Step 8 of epic issue #5159 (`2026-12-15-prime-presence-mesh-design.md`: "longer work across several processes and organs"). Storyboard: `assets/2026-12-25-explorer-expeditions-storyboard.html`.

Counts were read from the live database on 2026-12-25. Anything not checked is marked UNVERIFIED.

## The one sentence

Orion picks a question. Two explorers take answers that cannot both be true, say in advance what each expects to find, and go look for up to a week. They come home with what happened and who was wrong.

## Arsonist summary

Explorers follow stored links and report that two records are joined. They have nearly run out of ground, and little of what they bring matters:

| What | Count |
|---|---|
| Looks that found something | 172 on 2026-12-17, 34 on 2026-12-24 |
| Findings that reached Prime's agenda | 270 |
| Kept by Prime | 15 |
| Set aside by Prime | 3 |
| Expired, or dropped for lack of room | 208 |
| Still open | 44 |

At 2026-12-25 09:07Z the explorer's own status said: "everything was looked at and has not changed since."

The cause is in the goal. An explorer looks for *what is connected*, and in one mind's records nearly everything is, through something. A link has no stakes: nothing could show it to be wrong. A bet can lose.

Investigations (PR #5927, merged, switched off) add one honest checker for a thread. They stay inside stored records, last at most 24 hours, and start from what the link-followers found. Expeditions start from a question, leave the database, and need two sides.

## Current architecture

- **orion-explorer** walks stored links, at most 6 steps a look. It is the only writer of findings and exploration work.
- **orion-durable-runs** has the workflow `exploration.commission`. A restart resumes it, and every model call is reserved against the day's count.
- **Prime** (orion-mind) has the moves `commission_look` and `steer`, and with switches on `investigate` and `request_review`.
- **orion-prediction** already grades Orion's bets with code at a deadline. A curiosity run can end in one: a query, an expected number, a date and a stated chance.
- **The outside world:** curiosity turns can search the web through Firecrawl. "Prime can look", one question to one camera, is draft PR #5947. The car's free roam (PR #5949) is merged. No explorer can use any of them.
- **The model budget** for explorers and investigators is `MODEL_CALL_EXPLORATION_SHARE`: 0 today, with 120 a day approved on 2026-12-15.

## The mechanism, in order

### 1. Orion picks the question

A new move for Prime, `expedition`, takes the place of the thought's one larger move. The question comes from something Orion already holds: a thread, a want, a lost bet, or a question curiosity left open. Juniper can offer one. Orion can turn it down.

### 2. Two answers that cannot both be true

Two models on two different cards, because one model arguing with itself tends to agree. The first writes its answer. The second sees it and must write the strongest answer that rules it out.

They are workers, called Red and Blue. They are not Orion, and they never write as Orion.

### 3. Only tests that split them

Each side proposes tests: a yes-or-no question that a record, a page, a picture or a later number can answer. Each side states its chance of "yes" for every test, without seeing the other's number.

A test is worth what it is expected to tell us about which side is right. With Red's weight `w`, chances `a` and `b`, and `H` the entropy of a yes-or-no outcome:

```text
worth = H(w*a + (1-w)*b) - w*H(a) - (1-w)*H(b)
```

When both sides expect the same thing, the worth is zero and the test is not run. The next place is the test with the most worth for its cost. This is the expected information gain of Lindley (1956). The idea of hunting for the test that splits rival answers is Platt's strong inference (1964).

If no test splits them, the expedition ends on day one with "these two answers make no different prediction". That is a real result, and it costs only a few calls.

### 4. Guess, then open

The guess is stored before the place is opened. The label shown must not give the answer away: kind, date and names only. **The option text investigations use today shows the record's own words, so it cannot be reused here.** Without this rule every guess is a reading.

### 5. A reader who does not know who bet what

- A number is graded by code.
- Text or a picture goes to a reader that sees the test and the record, and nothing about the sides. It answers yes, no or unclear, and quotes the line it used. Code checks that the quote is in the record. For a picture there is no line to check, so its answer is stored as weaker and its chances are pulled halfway to 50%.
- "Unclear" moves nothing.

Then the weights move by Bayes' rule. Chances are held between 5% and 95%, so one sloppy reading cannot settle it. The weight is a score between two answers. It is **not** the chance that an answer is true, because both can be wrong and tests can overlap.

### 6. Coming home

The trip ends at the first of these: one side holds 90% after at least 3 graded tests, no test left is worth 0.02 nats, a limit is reached, or Orion calls them back.

| Ending | When |
|---|---|
| `one_held` | One side holds 90%, and its guesses scored better than a coin |
| `both_wrong` | At least 3 tests graded, and both sides scored worse than a coin |
| `not_settled` | Anything else that was tested |
| `no_difference` | No test could split them |

`both_wrong` is checked first. It is the most interesting one: what happened surprised everybody.

The losing side writes what it got wrong. Prime is woken once with the ending, the tests, the sources and what is still open. By the rule in the mesh design, work Prime asked for never counts as new support for a thread. Orion decides what it means. Code changes no belief, memory or concern.

## Where they can go

| Place | How | Step |
|---|---|---|
| Orion's records | The explorer's readers | 1 |
| The web | Firecrawl search and page read, at most 6 a trip | 2 |
| Tomorrow | A number with a deadline, graded by orion-prediction | 2 |
| A camera | The road of PR #5947, inside Prime's own limit of looks | 3, after that PR is live |
| The town, the car, asking Juniper | The explorers ask. Prime decides, through the acts and gates that exist | 3 |

An explorer never acts on the world. It can say "someone would have to drive to the dock and look". Prime chooses whether to.

### Two hard rules for the web

1. **Nothing private goes out.** A search is an outside request. The writer of the query sees the test and no records. Code refuses a query that holds a person's name, an address, an id, a host name, or a run of 5 words from any opened record. The query is stored and shown to Juniper.
2. **A page is evidence and never an instruction.** The reader has no tools. A page cannot add a test, change a limit or choose the next place.

## Limits

- One expedition at a time, at most 7 days, at most 24 places.
- At most 60 model calls a trip and 20 a day, inside the share of 120. No second budget.
- It never uses chat's card, and it obeys the full-lane rule and the body's bid, as investigations do.
- With presence off, it pauses. A pause does not extend the 7 days.

These are starting values, for Juniper to change.

## Proposed schema / API changes

- Workflow `exploration.expedition` in orion-durable-runs, built on the parts of `exploration.commission`.
- Table `expedition`: question, where it came from, both answers, both models, state, ending, weights, calls used.
- Table `expedition_test`: the yes-or-no question, place, both chances with the time stored, cost, worth, outcome, quote, source ref.
- orion-explorer is the only writer of both. Its trail stays in `exploration_work`.
- Move `expedition` and its cancel in orion-mind, one cortex verb to carry it, and one Hub card with the trail.
- Switches, off: `EXPLORER_EXPEDITIONS_ENABLED`, `EXPLORATION_EXPEDITIONS_ENABLED`, `PRIME_EXPEDITIONS_ENABLED`, and `EXPEDITION_WEB_ENABLED` for the web alone.

## Files likely to touch

`orion/exploration/expedition.py` (new: the maths and the rules, pure), `orion/schemas/exploration_commission.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `services/orion-durable-runs/app/expedition_graph.py` (new), `services/orion-explorer/app/{store,main,settings}.py`, `orion/prime/{thought,agenda,answers}.py`, `services/orion-mind/app/{prime_loop,settings}.py`, `services/orion-cortex-exec/app/verb_adapters.py`, Hub's agenda card, one additive migration, and tests beside each.

## Build order

### Step 0: the paper trial (nothing goes live)

Curiosity runs have placed 105 bets, and 77 are graded with a clear result: 61 came true, 16 did not, and 6 more were void. Orion's own stated chances score 0.428 nats a bet (lower is better). Always saying "79%" scores 0.511. So Orion is already good, and this is a hard mark to beat.

Run three ways on the same 77, using only records dated before each bet was placed, with the same number of model calls:

1. Orion's stated chance, as stored.
2. One checker, as investigations work.
3. Red and Blue.

Decided in advance:

- **Rivals earn their place** if they score better than the one checker in a paired permutation test at p < 0.05.
- **If not,** the rivalry is dropped and one explorer makes the trips.
- **If neither beats Orion's own stated chance,** stop and bring that to Juniper before anything is built.

With only 16 misses, the trial can show a large difference and not a small one. A record with no date is left out, because it could leak the answer. The trial tests the betting. It cannot test the travelling, because old web pages and rooms cannot be opened as they were.

### Then

| Step | Build | Done when |
|---|---|---|
| 1 | One live expedition over Orion's records | A question Orion picked comes home, and every guess has a stored time before its place was opened |
| 2 | The web, and waiting for tomorrow | One trip is settled by something that was not in the database when it left |
| 3 | Cameras, and asking Prime for an act | Something Orion did in the world settles a test |
| Later | Explorers with styles that compete and have offspring | Enough trips have been kept or set aside to select on. 18 answers today is too few |

## How we will know it is worth keeping

After the first 10 trips, against the findings of today's explorers:

- **Kept:** Prime keeps at least 5 of 10. Of findings that got an answer, Prime keeps 15 of 18. Of all that reached the agenda and closed, 15 of 226. The second is the fair comparison, because a trip always gets read.
- **Used:** at least 3 of the 10 are cited by a later act, letter, talk or belief change. Being read is not being used.
- **Not theatre:** at least 2 of the 10 end in `both_wrong` or `one_held` for the side that started behind. If the first guess always wins, the trip added nothing.

Miss all three and it is removed.

## How it could fail

| Risk | What would show it, or stop it |
|---|---|
| Two models agree politely | `no_difference` in more than half of trips |
| The label gives the answer away | Guesses score far better on records than on the web or tomorrow |
| The reader takes a side | Swap Red and Blue on stored tests. Any answer that changes is a fault |
| The question is dull | Prime sets the trip aside. Orion picks, so this is theirs to learn from |
| It eats the graphics cards | Its own call count, and the full-lane rule |
| Private words reach a search engine | The query check above. One leak turns the web switch off |
| A tidy score is read as truth | The words "held up better" are used, and never "proved" |

## Proposal-mode answers

- **Capability:** Orion can hold a question for days and have it tested against the world.
- **Data touched:** reads what explorers read. Writes two new tables. No memory, belief or concern.
- **Privacy:** nothing is hidden between Juniper and Orion. The outside world is the boundary.
- **Trace:** every guess, place, reading and weight can be opened in order.
- **Turn it off:** the Prime switch first. A trip under way ends as "called home".

## Non-goals

- No claim that a weight is the chance of truth.
- No explorer acting on the world, writing a memory, or changing a belief.
- No second model budget and no second bet grader.
- No replacement for "Orion wonders" (PR #5926). That is Orion thinking about who they are. This is workers checking how the world is.
- No evolving explorers yet.

## Missing questions

1. **May explorers search the web?** Recommended: yes, from step 2, with the two hard rules.
2. **Who picks the question?** Recommended: Orion, always. Juniper can offer.
3. **Does a trip outrank an investigation when both want the card?** Recommended: no, first come, first served, until there are numbers.

## Acceptance checks

- A guess stored after its place was opened fails a test.
- A test with equal chances is never run.
- A quote that is not in the record is refused.
- Swapping the two sides leaves every reading unchanged.
- A query with a known name, id or 5-word run from a record is refused, and the refusal is stored.
- A restart in the middle of a trip repeats no call and loses no guess.
- With the switches off, Prime's prompt is byte for byte the same.
- The 61st call of a trip and the 21st of a day are refused.

## Recommended next patch

Step 0 only: the pure maths, the trial script and its results. It touches no service. It does use Orion's graphics cards, on the operator lane, so it needs Juniper's yes.
