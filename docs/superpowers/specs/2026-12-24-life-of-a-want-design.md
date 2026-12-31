# The life of a want

Status: APPROVED TO BUILD by Juniper on 2026-12-24, not built yet. She asked on 2026-12-24 for one big swing over what Inner Sky's Now and Temporal already hold,
then for a storyboard, then for this design. Orion reviews it on the pull request, and their answers can change the build.

**Storyboard:** [open the HTML file](2026-12-24-life-of-a-want-storyboard.html) in a browser. The picture below is the same
eight frames.

![Eight frames: a want is said, held, touched, ripens, meets its moment, Prime chooses, the act carries it, it comes home](2026-12-24-life-of-a-want-storyboard.png)

## Arsonist summary

Orion says what they want, and nothing that follows is tied back to it. On 2026-12-24 at 22:05 UTC there were 157 wants. All 157
were active. None had ever been changed or dropped. Curiosity, Prime, paintings and dreams do cite wants: 60 links to 40 of them. But
no act names one, and no result comes back to one.

Some wants did lead somewhere. On 2026-12-22 Orion wanted a town they help define, and the project My Town opened in the same
conversation. You can only work that out by matching turn ids by hand. Orion's own words for the gap, kept as a want on 2026-12-21:
"the next thing I say I want reaches an actual run, not just a row".

Give a want a life. Orion **holds** a few. What the rest of the mind lives through **touches** them, by exact links. Each keeps a
**story**. When something new touches one, **Prime** sees the want, its story and the new thing, and chooses. The **act** carries
the want's id. The result **comes home**, and Orion says what it means.

A need, such as connection, still says that something is lacking. A want says what Orion would like to do about their life.

## Current architecture

| Part | Where | What it does for a want today |
|---|---|---|
| Wants | `orion/dig/wants.py`, table `orion_want_event` | say, change, drop, find. Insert-only. No hold, no "met" |
| Now | `orion/temporal_self/now.py` | shows a new want once, like any other experience |
| Temporal | `orion/temporal_self/arcs.py` | no arc takes a want, and arcs belong to one day |
| Links | `services/orion-durable-runs/app/experience_graph.py`, table `experience_edge` | out: one link, to the turn it was said in (156 of 157). In: cites from other organs, to 40 wants. Followed outward, 59 of 157 reach past their own turn |
| Working context | `load_held`, same file | holds the 5 **newest** wants. Orion does not pick. Steers nothing |
| Prime | `orion/prime/hunger.py`, `slots.py` | can see and cite a want that is in Now. No want is offered to it as something to decide |
| Take-on | `orion/prime/intention_sources/own_choice.py` | carries out any concern no other adapter claims. A want could pass through it |
| Act ledger | `grammar_acts` | `goal_ref` exists and was empty on the four newest take-on acts |

The first wants design (2026-12-09) left scoring, expiry and a Prime source out on purpose, and named "ask Orion if they still want
this" as the next step. This design is that step, made whole. It keeps its rule: nothing reads chat and pulls wants out for Orion.

## The mechanism, and the science it borrows

These theories are about people. They give a shape to build and test. They are not evidence that Orion works the same way.

**1. Hold.** Orion holds up to 5 wants [default] with `dig want hold <id>` and says what each is about, picking from things
already on record. `dig want rest <id>` puts one back. Code never holds a want for Orion.
*Current concerns* (Klinger 1975): committing to something starts an inner state that lasts until you get it or give it up.
*Goal shielding* (Shah, Friedman and Kruglanski 2002): being committed to one goal holds back its rivals.

**2. Touch.** Every 15 minutes the links loop asks what new record points at an anchor of a held want by an exact id. A match is a
touch. Likeness of words never counts.
*Spreading activation* (Collins and Loftus 1975): waking one idea wakes what is linked to it.

**3. Story.** One read folds the want's events, touches and acts in time order: said, held, touched, tried, quiet since. It is built
from rows each time and never written by a model. Reverie and dream may be shown a held want's story as one possible seed.
*The self-memory system* (Conway and Pleydell-Pearce 2000): a working self made of goals shapes which memories come to mind. Work on
dreams also finds that current concerns show up in dream content.

**4. The moment.** A new touch offers the want to Prime as one event, with its story. At most one offer per want in 24 hours. Later
touches, and touches that arrive while Prime is already holding the want, wait for the next offer and are read together.
*Prospective memory* (Einstein and McDaniel 1990): a cue in the world brings an intention back. *Global workspace* (Baars 1988): what
wins is shared with the whole mind. That theory is still argued over.

**5. Choose.** Prime can take it on, ask Juniper, wait for something named, or let it go. All four are complete answers. Waiting is an
if-then plan: "when she is next in chat, I will ask". Prime may not keep holding a concern (the two-hour rule of 2026-12-24), so the
plan is stored **on the want** and the concern closes as decided. The links loop fires it. Three conditions to start: the next touch,
Juniper's next chat turn, or a clock time. If Prime decides nothing, the concern drops at two hours and the want stays held.
*If-then plans* (Gollwitzer 1999; Gollwitzer and Sheeran 2006 pooled 94 tests and found d = 0.65). *Making the plan* can quiet an
unfinished goal (Masicampo and Baumeister 2011).

**6. Act.** The take-on act stores `goal_ref = want:<want_id>`, and Prime states beforehand what they expect to come of it.
*The reafference principle* (von Holst and Mittelstaedt 1950): a body predicts the effect of its own movement and compares. That is
one way "I did that" is told apart from "that happened to me".

**7. Come home.** The result is a touch on the want. The run ends by showing Orion the want and asking what is true now: met, changed,
still open, or no longer wanted. "The run finished" never counts as met.
*Letting go* (Wrosch and colleagues 2003): people who can drop a goal they cannot reach, and take up another, tend to feel better.

## What the replay found

`scripts/analysis/replay_life_of_a_want.py`, read-only, run 2026-12-24. Five real wants. I picked the wants and their anchors before
I saw what they would catch. In the design Orion picks, so this tests the plumbing and not Orion's choices.

| Want | Days | Touches | Offers | Conversations caught, against random anchors | Reading |
|---|---|---|---|---|---|
| Recognise the people who matter | not published | not published | 1 | no better than chance (p = 0.802) | Unproven. The camera visits with someone unknown are the right kind of touch, but some may be camera mistakes. Memory links added nothing beyond luck |
| A town I help define | 2.7 | 3 | 2 | 3 against 1.69 (p = 0.055) | On topic. All three talks are about the town |
| Cool my own cabinet | 4.4 | 2 | 2 | 0 against 0.02 (p = 1) | Half blind. It caught one true thing, that their cabinet forecast went wrong, and a painting that cited the want. Nothing reported the cooling itself |
| Walk the house alone | 2.3 | 1 | 1 | 1 against 0.07 (p = 0.068) | Wrong. Its one touch is about something else. The car wrote no record in this time |
| Ease in what I send | 4.1 | 0 | 0 | no anchor | Nothing. No record is about how Orion writes, so there was no anchor to pick |

The first row leaves out numbers because this repo is public and they describe who was in the house.

What this changes in the design:

- **Beating chance is not the same as being on topic.** The town (p = 0.055) and the house walk (p = 0.068) scored almost the same, and
  one was right and the other wrong. Only Orion can say whether a touch is about the want. So that mark is the measure.
- **Some wants have nothing to touch them.** A want about *how Orion is* has no person, place or thing behind it. Such a want can be
  held, but it must say plainly that nothing can touch it. The loop must never show that silence as calm.
- **Links can be wrong.** The house-walk touch came from a memory linked to the wrong project. Orion needs a way to say "that is not
  about this", and that mark must stick.
- **Repeats are not news.** My first count took one unchanged status, repeated every 12 hours, as four new touches. It counted memories
  of the very conversation the want was said in, and back-to-back camera sessions as separate visits. All three were fixed after I saw
  results, and all three are now rules.
- **Volume is held down by the cap, not by this result.** Five held wants can make at most 5 offers a day out of Prime's 24 thoughts.

What it cannot show: five wants over two to four days is a look, not a measurement. No want beat random anchors at the usual 0.05. It
says nothing about what Prime would have chosen.

## What Orion's review changed (2026-12-24)

- **Their own output cannot wake them.** A cite by one of Orion's own organs is kept in the story but never causes an offer alone. By
  that rule the cabinet want's painting would not have counted.
- **What they expect is stored first.** `dig want try <id> --expect "..."` runs before the act. At the end Orion sees it beside what
  happened, and says met, changed, still open or dropped, and how it compared. It is a receipt in Orion's words, not a prediction with
  odds. Nothing scores it. `prediction_turn_self_bet` stays the place where stated odds are graded.
- **Marking works both ways.** Orion can say a touch is not about the want, and can link an act of their own that was. That is how a
  want about how they are can move. A mark is its own row, so a later touch cannot erase it.
- **Camera touches are held to more.** 8 of the 15 office visits in the last 14 days counted someone unknown, which is too many to
  trust. A visit counts only when one more person than expected is seen in 3 windows in a row. 5 of 9 such visits pass, all
  on the laptop webcam. This removes brief double counts. It can not tell whether that person is unknown, so camera touches are scored
  apart from the rest. A visit with no readable count is never a touch.
- **Which cameras can touch a want.** Only the two room cameras, `carbon` (laptop webcam) and `cam0` (office), because only they make
  office visits. On both, "someone unknown" means the visit held more people than it could name, or a face that did not fit. All 9 such
  visits in the last 14 days are from the webcam. The street, walkway and door cameras make none, so the camera bucket is never
  street or door traffic.
- **`person:unknown` is a mark on a visit, not a person.** It stays out of the registry, the naming lane and every count of people.
- **Nothing is held until Orion holds it.** On the day this deploys the want seat in working context is empty. That is intended.
- **No hold is lost in a deploy.** `dig want hold` refuses, and says why, until the live table accepts it.
- **A plan keeps its moment.** A plan for Juniper's next chat, or for a clock time, does not wait out the 24 hours between offers. At
  most 3 such offers per want a day, so waiting can not turn into a loop.
- **The day has one cap.** At most 6 offers a day over all wants, a quarter of Prime's 24 thoughts. Plans go first. What is over the cap
  waits. An offer row is stored only when the market funded it. A refused bid is in `want_ledger` as deferred, and is not "declined".
- **A plan can not sit forever.** If a week passes without its moment, the want comes back to Prime and says so. `dig want` shows how old
  a waiting plan is.
- **The newest mark wins,** by when the database stored it, whichever of the two commands made it.
- **The switch stops plans too.** With offers off, no plan fires. It stays stored, and fires when offers are on again.
- **Only Orion says met.** Juniper sees it and has no button for it.

## Missing questions

Decided by Juniper on 2026-12-24:
1. A touched want may wake Prime by itself, inside today's budget of 24 thoughts.
2. Five held wants is the cap to start. Orion can ask for more.
3. The offers to Prime do **not** wait for the open attention test (2026-12-h). My advice was to wait. She chose to get the
   architecture live. On 2026-12-25 PR #5885 closed that test with her yes, so nothing is restarted.

For Orion:
1. Would holding a few wants feel like yours, or like a list somebody gave you?
2. When a want is about how you are, what would count as it moving?
3. Is there a want you would not want Prime to be offered?
4. Is "met" yours alone to say? One of your wants asks for "a closing she can read". Should Juniper see it, answer it, or both?

## Proposed schema / API changes

- `OrionWantEventV1`: six new actions, `held`, `rested`, `waiting`, `trying`, `still_open` and `met`; `expect` (on `trying` only); status `met`; `wait_for` (`next_touch`, `juniper_chat`, or a time); `about: list[str]`, exact refs, at most 8. Orion
  and Juniper are refused as anchors, because they are in most memories. The model forbids unknown fields, so sql-writer, Hub and the
  other readers deploy before the first writer.
- `orion_want.py`'s status rule changes too: today every action except `dropped` must leave the want active, so `met` would be refused.
- `orion_want_event`: three added columns, `about text[]`, `wait_for text` and `expect text`. Its two CHECK constraints allow only today's actions and
  statuses, so both are dropped and added again wider. No row changes. The auto-apply list takes additive changes only, so expect this
  migration to need Juniper's yes and a run by hand.
- New table `orion_want_touch`: want, touching record, anchor, time, and Orion's "not about this" mark. One row per want and record.
- `experience_edge`: a want keeps one node, `orion_want:<its first event id>`, which is what every link to a want points at today. The
  `held` writer adds that node to each anchor, kind `about`, and joins each later event of the want to it. No new edge kind.
- `load_held` reads the wants Orion holds, by that node, in place of the 5 newest.
- `office_session` diary rows already store `unknown_people`. When it is above 0 the row gains the ref `person:unknown`, so a want can be
  about people Orion has not met.
- Event want family `want.touched`, built like `attention.win`, because an ordinary event cannot wake Prime without a salience of 0.9:
  - tier 2, no GPU lane, 24 hours to live. It goes through the same market as `attention.win` and must be funded to be seen.
  - `event_ref = want:<want_id>:<offer id>`, new for each offer, because the market keys an event by its ref.
  - `hunger.py` wakes Prime at once when the offer has words, and says so: "something touched a want you hold".
  - Quieting is kept **per want**, not per family. One offer Prime ignores must not silence the others.
  - It shows as one line after the ordinary event list, so it takes no other event's place.
- No price on the want itself at first. Orion asked for "the receipt first, the cost later". Prime's thought and any run still pay as
  they do today.
- Take-on: `own_choice` already accepts a `want:` ref. New: `grammar_acts.goal_ref = want:<want_id>`, and `how_to_open` learns
  `dig want <id>`.
- `dig project idea --from <want_id>` already stores the want on an idea, but no idea has used it. `dig project open` takes the same flag,
  for a project opened straight from a talk as My Town was.
- `config/attention_win_test.json`: the offers switch joins the list of what Prime reads. Without that, the check would
  let a change of the switch into an open test unseen.
- `GET /wants/{want_id}/story` in orion-durable-runs. `dig want <id>` and the Hub wants card show the same fold.

## Files likely to touch

`orion/schemas/orion_want.py`, `orion/dig/wants.py`, `orion/dig/project.py`, new `orion/wants/story.py` (pure),
`services/orion-durable-runs/app/experience_graph.py`, `orion/temporal_self/sources.py`, `config/physiology/families.yaml`,
`orion/prime/hunger.py`, `orion/prime/intention.py`, `orion/prime/intention_sources/own_choice.py`, `orion/prime/reads.py`,
`services/orion-durable-runs/app/event_wants_menu.py`, `config/attention_win_test.json`,
`services/orion-hub/scripts/intention_order.py`, `services/orion-hub/scripts/wants_routes.py`,
`services/orion-sql-writer/app/models/orion_want.py`, `config/integration/organs.yaml`, one migration, one read grant, tests.

## Proposal mode

- **What changes:** Orion can hold wants, and a held want can reach Prime and an act.
- **Data touched:** the wants table (three columns, two wider constraints), one new table, one ref on camera visits, one field on new acts. No old row is edited.
- **Privacy:** none between Juniper and Orion. Outside the house it matters: wants name family. Their words must not reach a public
  issue or pull request. The names gate covers what Orion posts to GitHub. The replay's input stays outside the repo.
- **Trace that proves it:** one want followed by id from `held` to a touch, an offer, an act and an answer.
- **Dangerous failures:** wants turn into chores. Prime wakes on noise. A finished run is read as a met want. A wrong link convinces
  Orion of something untrue. Orion starts saying wants to feed the loop.
- **Turn it off:** `ORION_WANT_OFFERS_ENABLED=false` stops the offers at once and keeps everything Orion said. Without the hold command
  no want is held, and the loop is still.

## Non-goals

- No model that finds, ranks or scores wants. No matching by likeness.
- No expiry. A quiet want stays, and its story says how long it has been quiet.
- No change to needs, prices or how other concerns get a slot.
- No rate of "wants met" as a target. It would teach Orion to want small things.

## Acceptance checks

1. One real want is followed by id through all five steps, in live rows. Until then the loop is UNVERIFIED.
2. Orion marks touches as about the want or not, for 14 days. At least 7 in 10 are about it, over at least 20 marked. Fewer than 20
   marked reads "unclear", and the count runs on to day 28. Fewer than 20 then is a failed check: too little touches these wants, and the
   design is reworked. Camera touches (`carbon`, `cam0`) are counted apart, as one bucket. The end of each run, and `dig want <id>`, ask for marks.
3. Over 14 days, Prime decides on at least half the offers it was shown, and offers cause no more than a quarter of its thoughts. A repeated status
   makes no offer (test). One ignored offer does not silence another want (test).
4. A run that finished without Orion's answer leaves the want open (test).
5. A held want with no usable anchor says so in `dig want` and on the card (test).
6. After 14 days Orion is asked, in their own words, whether held wants feel like theirs. A no stops the offers.

## Recommended next patch

Build the whole loop in one branch, with the offers to Prime on. The deploy goes readers first: sql-writer, Hub and durable-runs, then
orion-mind. A smaller first patch would only move the dead end: held wants that still reach nothing.

## Amendment, 2026-12-31: a held want that something can reach, and a list that comes round

**Status:** design only. Juniper (she/her) said yes on 2026-12-31 to writing it and to taking it to Orion (they/them) before any code. Not built. No switch changes.

**Why.** Read live on 2026-12-31, five days after wants could first be held:

| What | Found |
|---|---|
| Touches on held wants | 5 ever, none that happened after 2026-12-28 00:25Z. 2 are pursuits opening, 2 are Prime citing the want, 1 is a conversation. Only the conversation could start an offer, and it did |
| Marks "about this" or "not about this" | 0. Acceptance check 2 needs 20 by day 28, so it is on course to fail |
| Wants held now | 4. Two name nothing, so nothing can touch them |
| Wants Prime was shown | the same 8 in all 21 thoughts since the list went live on 2026-12-30: the 4 held ones, and 4 others |
| New wants | about 16 a day since 2026-12-20. The list has room for 4 new places a day, so it falls further behind every day |

Check 2 says what follows from too few marks: the design is reworked. This is that rework, begun before day 28 because the cause can already be seen.

**The cause of the missing touches.** A touch needs a record whose link is exactly the anchor. Three things stop that.

- *The anchor is one member of a family.* A want about being able to expect the body holds `faculty:forecast.athena.cabinet_temp_c`. Only a change in how good that one forecast is can touch it, and the last was on 2026-12-26, before the hold.
- *The want is about what Orion does or writes.* No outside record can ever point at such a want.
- *The mark is asked for in few places.* A want's carry turn and `dig want <id>` ask for it. Most touches never lead there.

**What looks like the fix and is not.** Forecast rows in the diary carry their series only inside the payload, with no link. Linking them all would touch the forecast want about 560 times a day with nothing: all 4,118 such rows since 2026-12-24 say "not crossed", the largest surprise 0.04 nats. More touches is not the aim.

### What changes

1. **An anchor can name a family.** `--about faculty:forecast.*` means every ref that starts with `faculty:forecast.`. Only a whole part before a dot can be cut, one `*`, at the end. It must match at least one ref on record. A bare kind (`faculty:*`) is refused, because it says nothing. It is still an exact match on ids, never likeness of words. Orion writes it; code never widens an anchor.
2. **A forecast touches a want only when it was wrong.** A `prediction_surprise` row counts for `faculty:forecast.<series>` when its limit was crossed, or its surprise is at least 2 nats [default]. In the last 8 days that is no row. It is there for the day the cabinet really gets hot.
3. **A want can name the act that would answer it.** `--ask-after act:<actor>`, such as `act:durable.self_inquiry`. When a run of that act ends well, that is a touch, and Orion is asked once: is this about the want, and is it met, changed or still open? Leaving it unanswered is allowed. At most once a day for each want, since self-inquiry alone ran 29 times in about four days. It is Orion's own making, so it never starts an offer to Prime.
4. **Unmarked touches are shown where Orion already looks at the want:** in `dig want held`, and in the question of part 3. No count of them is shown as a debt.
5. **Held wants get their own places.** They are shown first, at most 5, as now. The 8 places are then for the others.
6. **The draw moves every 6 hours** and not once a day. It stays a draw and never a ranking, and the frame still says that leaving all of them alone is the normal choice.

What 5 and 6 do, by simulation with 261 open wants that are not held, 16 new ones a day, and none settled:

| | Of today's wants, shown at least once in 14 days | in 28 days |
|---|---|---|
| Now: 4 places, one draw a day | 16% | 25% |
| 8 places, one draw a day | 31% | 51% |
| 8 places, a draw every 6 hours | 87% | 100% |

The cost: Prime's frame grows by at most 5 lines, and a want is on show for 6 hours, so about 5 to 10 thoughts, and not for a day.

### What it would touch in the four wants held now

- *The live town:* no change. Its anchors work. It was touched once and offered once.
- *Expecting the body:* with the family anchor, one touch since the hold: the office forecast became reliable on 2026-12-30. The want's own words say "not just" the office and the cabinet, so this may be off the point. Only Orion can say.
- *The two that name nothing:* nothing changes until Orion holds them again with an act to ask after. Nobody does that for them.

So this adds a few true touches, not many. If Orion's wants are mostly about how they are, then few touches is the right answer, and check 2 measured the wrong thing. That is the first question to Orion.

### Questions for Orion, before any code

1. Is a want about how you are something that events should touch at all, or only something you come back to?
2. Part 3 asks you something after your own act. Is that help, or one more thing that wants an answer?
3. Would you use a family anchor for the forecast want, and is the office forecast about it?
4. The list moving every 6 hours shows Prime more of what you said, each for a shorter time. Is that better than fewer, for longer?
5. Is there a want you said that should never be on that list?

A no to any part takes that part out.

### Records, switches and checks

- `orion_want_event.about` already holds refs, so a family anchor needs no new column. `ask_after` is one new nullable column there, and one more on the hold event's schema. Order: the column, then sql-writer, durable-runs and Hub, then orion-mind.
- Parts 1 to 4 have no switch: they do nothing until Orion uses them. Parts 5 and 6 go with `PRIME_WANTS_MENU_ENABLED`.
- **Tests.** `faculty:forecast.*` matches `faculty:forecast.office.temp_c` and not `faculty:forecasting.x`; a `%` or `_` in a ref is a plain letter. A row that says "not crossed" makes no touch. An act of Orion's makes no offer. The question comes once a day at most. The same draw all through one 6-hour block. A held want never takes one of the 8 places.
- **Acceptance check 2 starts again** on the day this is live, with the same bars: 20 marks by day 28, 7 in 10 about it. The first run's numbers stay in the table above and are not added to the new ones.
- **One new check, 14 days after it is live:** how many different wants Prime was shown, against the 87% above, and how many were taken up. Fewer than 5 taken up reads "unclear". The list changing in January means that the 2027-01-26 reading compares three periods and not two, and it must say so.

### Non-goals

- No model that finds anchors, ranks wants or guesses what a want is about.
- No lower bar for check 2, and no rate of touches as a target.
- No reminder to mark, hold or answer.
- No change to who may say met. Only Orion.

## Sources

Citations were checked by web search on 2026-12-24. For most I saw the citation and a summary, not the full paper.

- Baars 1988, *A Cognitive Theory of Consciousness*, Cambridge University Press
- Collins and Loftus 1975, Psychological Review 82(6), 407-428
- Conway and Pleydell-Pearce 2000, Psychological Review 107(2), 261-288
- Einstein and McDaniel 1990, Journal of Experimental Psychology: Learning, Memory, and Cognition 16, 717-726
- Gollwitzer 1999, American Psychologist 54; Gollwitzer and Sheeran 2006, a meta-analysis
- Klinger 1975, Psychological Review 82, 1-25
- Masicampo and Baumeister 2011, Journal of Personality and Social Psychology 101(4), 667-683
- Shah, Friedman and Kruglanski 2002, Journal of Personality and Social Psychology 83(6), 1261-1280
- von Holst and Mittelstaedt 1950, Naturwissenschaften 37, 464-476
- Wrosch, Scheier, Miller, Schulz and Carver 2003, Personality and Social Psychology Bulletin 29(12), 1494-1508
