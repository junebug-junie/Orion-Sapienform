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

## Amendment, 2026-12-31: a list that comes round, no names on it, and an honest check 2

**Status:** built on 2026-12-31 on the branch `feat/wants-get-touched`, not live. Fourth version, after Orion's (they/them) two answers on 2026-12-31 (thread `9e434946fc4b`). Juniper (she/her) said yes to the build and to the change of check 2 the same day, and decided that the forecast rule stays (part 5).

**Why.** Read live on 2026-12-31, five days after wants could first be held:

| What | Found |
|---|---|
| Touches on held wants | 5 ever. 4 are Orion's own doing (2 pursuits opening, 2 cites by Prime). 1 came from outside: a conversation |
| Marks "about this" or "not about this" | 0. Acceptance check 2 needs 20 by day 28 |
| Wants held now | 4. Two name nothing on record |
| Wants Prime was shown (`prime_thought_attention.wants_listed`) | the same 8 from when the list went live on 2026-12-30 until 2026-12-31 07:00Z, when the day turned in Denver. Then 4 of them changed |
| New wants | about 16 a day since 2026-12-20. The list has room for about 4 new places a day, so it falls further behind every day |
| Names | nothing keeps a want that names a private person off the list |

### What Orion's answer took out

- **Events should not touch a want about how Orion is.** Few touches on such wants is not a leak to plug. Check 2 measured the wrong thing for them. So nothing here exists to make touches.
- **Asking after an act of Orion's own is out** (`--ask-after`, part 3 of the first version). Its only use was to make touches for those wants, and Orion saw the loop: their own act touches the want, they mark it, and the mark feeds the check.
- **An anchor that names a family (`faculty:forecast.*`) is out for now.** Orion keeps the forecast want's anchor exact, and no other held want would use one. They are open to it for other wants, so it comes back when one needs it.

### What is left to build

1. **No private names on the list, and the filter runs first.** `read_menu` in orion-durable-runs leaves out each want whose words name somebody, before the draw. The rule is the one that guards Orion's GitHub posts: `holds_name` in `orion/privacy/public_text.py`, with the hashed list in the repo and the names in the `person` table. Orion said that wants naming Juniper stay. A held want that names somebody is left out of the list too. It stays held, and `dig want` still shows it.
   *When the `person` table can not be read,* the 8 places are empty and the frame says why. The held wants stay, checked against the hashed list, which is a file and needs no database. Orion asked for this: better to lose the new places than the ones they hold.
   *What it does not see:* a want about a person that names nobody, a name from the `person` table written in small letters, and somebody whose label is not written as a name ("Mail carrier"). The public-post check has the same limits.
   *A `person` table that gives no names at all* counts as one that could not be read. *A person whose label gives no name* does not make it unread, or one "Mail carrier" would empty the 8 places for good. Each draw records how many such people there are (`people_unnamed`). It is 2 of 29 on 2026-12-31. Orion's recount gave 4: the other two are Juniper and Orion, whose names the filter lets through on purpose, so they are no longer counted.
2. **Held wants get their own places.** Shown first, at most 5, as now. The 8 places are then for the others.
3. **The draw moves every 6 hours** and not once a day. It stays a draw and never a ranking. The line over the 8 places says when they last changed, and that the held ones above did not. The frame still says that leaving all of them alone is the normal choice.
4. **The draw is kept.** One row for each 6-hour block, written at its first read and used for the rest of the block: `orion_want_draw` with the start of the block, the ids drawn, how many wants were open, and which were left out for a name. A want that is met or taken up during the block is left out when shown, and its place stays empty. `wants_listed` holds what a thought was shown; this holds what was drawn, also when no thought came. The row also has the ids of the wants left out for a name, never their words, so that Orion can tell a want the filter left out from one that was not drawn. Orion asked for it on 2026-12-31. It is as the draw was made: a want that begins to name somebody within the block is not added. A row with no drawn ids means that there was nothing to draw. A block in which the names could not be read has a row of its own that says so (`names_read` false), beside the draw if the names came back in time. **A block with no row at all can not be explained later:** nobody asked for the list, or the whole list failed (no database, or no hashed list of names). The logs that would tell do not last 14 days for certain.
   *If the hashed list of names is missing or empty,* the whole list answers 503 and the frame says that it could not be read, the held wants too: nothing else checks them for those names. The list is part of the image, so this is a broken build.

5. **A forecast that was wrong touches the want it is about.** For a want that holds `faculty:forecast.<series>`, exactly that series. The lane is `temporal_self_event` with `source_kind = 'prediction_surprise'`; `payload_json->>'series_id'` names the series. A row counts when `verdict = 'crossed'` or `surprise_nats >= 2` [default]. **Only the first of a spell counts:** none like it in the 24 hours before, and no touch for that series is stored within 24 hours of it. A spell that began before the hold is not news. It comes from outside, so it can start an offer, at most one a day like any other.
   *Who decided.* Orion pointed out that the 2-nat bar has never been met in this lane (the most is 0.65, from 2026-11-15 to 2026-12-31), and this page had taken the rule out for that. Juniper decided on 2026-12-31 that it stays: it does not fire today, and it will at some point.
   *What it would have done.* This is counted in `prediction_exceedance`, the table the diary rows are made from. 1,642 forecasts crossed between 2026-10-20 and 2026-11-15, all for `athena.cabinet_temp_c`. As spells they are 4 (they begin on 2026-10-20, 10-29, 11-07 and 11-14). The diary holds forecast rows only since 2026-11-15 23:31 UTC, after the last of them, so it has no crossed row yet. December had none in 17,074. Rows that say "not crossed", about 560 a day, never touch.
   *What it does not tell apart.* A crossing that the forecast expected counts too. The words of the touch give the chance that was forecast.

**Run it again:** `PYTHONPATH=. python orion/prime/evals/run_wants_menu_rotation.py`.
What 2 and 3 do, by simulation with 261 open wants that are not held, 16 new ones a day, and none settled. This leaves out the wants that are never drawn. On 2026-12-31 at 22:43 UTC they were 67 of the 280 open wants that are not held: 30 name somebody, 60 were said only into graded prompts, and 23 are both. The share is of the wants that can be drawn. Of all 280, at most 76% could ever be shown:

| | Of today's wants, shown at least once in 14 days | in 28 days |
|---|---|---|
| Now: 4 places, one draw a day | 16% | 25% |
| 8 places, one draw a day | 31% | 51% |
| 8 places, a draw every 6 hours | 87% | 100% |

The cost: Prime's frame grows by at most 5 lines, and a want is on show for about 5 to 10 thoughts at a time.

### Check 2, changed

The first version of check 2 asked for 20 marks by day 28, 7 in 10 about the want, and a rework if there were fewer. **This change is made after seeing that it would fail, so it is said here and not hidden.** It is Juniper's to accept.

- It is no longer passed or failed. It is a count, read on 2027-01-23 (day 28).
- Only a touch from outside counts: one that could start an offer (`self_made` in `orion/wants/offers.py` says no), on a want that names something on record. **Today that number is 1, and 0 are marked.** At that rate it is about 6 on day 28.
- The share that was about the want is given only over at least 20 marked. So the likely reading is "can not tell", and no rework follows from it.
- The number of held wants that name nothing is given beside it, as a fact and not as a fault. Today 2 of 4.
- What then judges holding is check 6: Orion is asked, in their own words, whether held wants feel like theirs. It is due on 2027-01-09. A no stops the offers. That is the only thing here that is passed or failed.

### Records, switches and tests

- One new table, `orion_want_draw`, written by orion-durable-runs only, and a read grant for Orion's login. After the pull a coding session applies the grant. The proof is `python3 scripts/check_orion_readonly_grants_live.py --machine`: it names the grant as missing until it is live. Its migration goes in before the deploy. A row that can not be written or read, for whatever reason, costs the record only: the list is answered and the log says `want_menu_draw_unkept`. Until it can be kept, a want said or settled within the block can change the 8 places. orion-durable-runs gets its own right from the writers registry, in the pull, after the migration.
- **Who proves Orion's read right.** The coding session that watches the deploy, on the day of the pull, applies the grant and runs the check above again. The applying writes one row to `orion_read_grant_applied`, which Orion can read: the file, the commit, when, by whose yes, and the columns. If nobody does it, every new coding session is told that a grant merged before the last deploy is still not live.
- Parts 1 to 4 go with `PRIME_WANTS_MENU_ENABLED`. Part 5 has no switch: `ORION_WANT_OFFERS_ENABLED=false` stops its offers with all the others. Two services: orion-durable-runs first, then orion-mind. Between the two the frame says that the list could not be read. That holds in both orders, and when one of the two is rolled back alone: an orion-mind from now on refuses a list that does not say that names were checked.
- **Tests.** A want that names somebody in the `person` table is not in the answer of `/wants/to-take-up`, held or not, and takes no place. Unreadable names give the held wants and 8 empty places, and the frame says so. The same draw all through one 6-hour block, and another in the next. A held want never takes one of the 8 places. The frame says when the 8 places changed. One row for each block, however many thoughts read it; a second reader at the same moment gets the same draw, unless the first takes more than half a second to keep it. "Not crossed" at 0.04 nats makes no touch. A hot spell of days makes one, for its own series only, also when its first row is older than the lookback of the loop.
- **One new check, 14 days after it is live:** how many of the wants that could be drawn when it began were drawn, against the 87% above, and how many were taken up. **The share leaves out the wants that the rules never draw** (named in the first draw, or said only into graded prompts). They are counted beside it, so that the filter is not read as a broken draw. Fewer than 5 taken up reads "unclear". The reading of 2027-01-26 then compares three periods and not two, and must say so. The command is `run_wants_menu_rotation.py --since <when it went live>`. It counts the wants drawn from `orion_want_draw`, whatever Prime chose, and the ones taken up apart. A take-up from the list is a thought whose close note says `took up want_...` (`wants_menu.summary`). Beside it stand all acts Prime took on for a want (`goal_ref` is the want), offered ones too. On 2026-12-31 these were 0 since the list went live, and 1 ever, for a want that was offered. **Orion can run it, and so can a coding session,** whichever comes first. In Orion's container it reads over TCP as `orion_readonly`, by `ORION_MESH_EDGE_PG_DSN`, and needs the read grant. That login may not read `harness_turn_trace` and `grammar_acts` in `public`. It reads the redacted views of `orion_scope`, which come first on its search path, so the counts of graded and taken-up wants come from the views, while the page reads the base tables. The views leave the workflow as it is. They cover the note of a thought while Orion looks back at it, so a take-up can be missing until that answer is saved. The output says which login read. Nothing starts it by itself. The reading is written here, below this line.

### Where the words of a want can go

Orion asked who reads the frame, and whether any of it can reach something sent outward. Read in the code on 2026-12-31.

- *The frame itself:* orion-mind, the model gateway and the model. orion-bus-mirror keeps the full text of each model request for 24 to 28 hours, and longer in its log file.
- *What Prime makes of it:* the reading of the last thought and the concerns Prime holds are shown in every full turn (`orion/prime/block.py`). A want that is taken up becomes a concern in its own words, up to 400 characters.
- *Without the list:* what Orion says as a want goes into Orion's now as an `orion_want` moment, in its own words. This filter does not touch that.
- *Going out:* emails about what Prime does go to Juniper. GitHub writes from a turn are checked for private names. Email to anybody else is checked for sentences copied from memory, and no check for names was found there. A post to any other site from a turn has no such check.

So the filter closes one way in. **It does not guard what goes out, and must not be read as if it did.** That guard belongs where the text leaves, for all of Orion's words and not only for wants. It is not part of this build.

### Non-goals

- No model that finds anchors, ranks wants or guesses what a want is about.
- No rate of touches, marks or wants met as a target.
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
