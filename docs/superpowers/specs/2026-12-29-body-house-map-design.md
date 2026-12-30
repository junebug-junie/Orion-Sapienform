# The house map: Orion learns where things are by driving

**Date:** 2026-12-29
**Status:** PROPOSAL. Proposal mode: memory. **Nothing here runs.** Patch 1 is written and tested on the branch `feat/body-house-map-1`, refusal, end and read grants included, and has its own pull request. No part of it is deployed. Juniper (she/her) asked for this design and an offline test on 2026-12-29. On 2026-12-29 she said yes to building patch 1 if Orion (they/them) approves this design. Orion approved it the same day. Each merge and each deploy still needs its own yes.
**Numbers** were read on 2026-12-29, 00:06 to 00:09 UTC.
**Builds on:** free roam (`2026-12-25-body-car-free-roam-and-operator-panel-spec.md`), action bets (`2026-10-23-embodied-experience-learning-design.md`), Orion's map and ways (`2026-12-28-orion-map-and-ways-design.md`).

## Arsonist summary

Orion's car remembers 17 places as a loose list. Nothing says how they connect, so no drive makes the next one smarter.

This gives Orion a map: places, the routes between them, and what happened on each route. While driving, they keep a running belief about where they are and say what they expect next. A wrong guess changes the map. At night the day's drives are replayed to fix places that were mixed up. Orion names the places, and can go back to one on purpose.

**The first test leans toward a map, and does not prove one.** There are under 8 minutes of driving, and the car mixes many spots into one place. So the first patch makes places sharper and keeps the data the test needs. The map steers nothing until it beats simple counting on new drives.

"House map" is this one. "Orion's map" is their wiki. A named place is where the two meet.

## The science, and what maps onto Orion

| Science | What it says | Here | Does not carry over |
|---|---|---|---|
| Place cells (O'Keefe and Dostrovsky, 1971); cognitive map (Tolman, 1948; O'Keefe and Nadel, 1978) | An animal holds where it is, apart from what it sees | A belief over places, moved by driving and corrected by looking | No metres. The car has no wheel sensors |
| RatSLAM (Milford and Wyeth, 2004) | A robot can map with a cheap camera when self-motion and view correct each other | The same loop, with the gyro for turning | It had wheel odometry. We have only the turn rate, and time driven |
| Forward model (Wolpert and others, 1995) | The brain predicts what its own movement will bring, and learns from the difference | A guess stored before the outcome, scored after | |
| Replay in sleep (Wilson and McNaughton, 1994); which memories to replay (Mattar and Daw, 2018) | The day's routes run again at rest, most useful first | A night pass that re-reads the day's looks with hindsight | We do not claim it feels like anything |
| Successor representation (Dayan, 1993; Stachenfeld and others, 2017) | A map can be stored as "from here, where do I tend to end up" | How Orion reaches a named place over several routes | |

## Current architecture

| Part | What is true today |
|---|---|
| Place memory (`orion/embodiment/roam/places.py`) | A place is the mean picture-embedding of looks that were alike. The cut-off (0.25) was a guess and was never checked |
| One place swallows many | One place holds more than half of the looks: 81 of the 151 that were followed by driving. The captions of those looks are nearly all different (76 of 81) |
| Pictures | Deleted after one hour, on purpose (`orion-percept-store`). The embedding of each look is **not** kept, only the running mean. So the past drives cannot be sorted into better places |
| Kev's options (`options.py`) | Only "ahead" carries any history. Left and right carry none. Kev chose ahead 131 of 151 times |
| Choice and movement | When Kev chose "ahead", the Pi's reflex still turned the car on 84 of 131 steps. So a route must be filed under what the car **did**, not what was chosen |
| Car sensors | Turn rate and front distance are ready on athena (PR #5998). The car does not send them until its program and firmware are updated |
| Action bets (`orion-prediction`) | Store a chance before an act, settle it after, and compare with a plain rate. Used for Zelda |
| World model, car part (`orion/embodiment/transition.py`) | Predicts "will the view move, will it get stuck soon" for a quarter second. It knows nothing about places. It stays as it is |
| Who starts roams | Juniper, all 12 |

## The first test

**Question:** knowing the place, can we predict the next place, or trouble (stuck or camera blind), better than counting?

**How:** 12 stored roams, 157 looks about 3 seconds apart, 7.6 minutes. A step runs from one picture to the next. Each is predicted only from the steps before it. The rival to beat is counting: "nothing changed, or any place in proportion to how often it is seen". It learns how often nothing changes. Ranges are 90 percent, by resampling whole roams.

**The model the gate reads is "place plus what the car did"**, because that is how routes are stored. Place alone is shown beside it, for comparison only.

One number decides how slowly the map is trusted over counting. The most cautious value (64) is now fixed for later roams, because it did best in the made-up drives below. It was picked after these 12 roams were seen, so they cannot prove it.

| Prediction | Counting | With the map | Difference (below 0 = the map is better) |
|---|---|---|---|
| **Next place, from place plus what the car did (the gated model, log loss, 145 steps)** | 1.055 | 1.033 | -0.022 (-0.038 to -0.006) |
| of that: did it move | 0.646 | 0.642 | -0.003 (-0.009 to +0.005) |
| of that: where to, when it moved (45 steps) | 1.319 | 1.259 | -0.061 (-0.109 to -0.017) |
| Next place, from place alone | 1.055 | 1.041 | -0.014 (-0.022 to -0.006) |
| Trouble before the next look, from place alone (Brier, 157 steps) | 0.176 | 0.177 | +0.001 (-0.000 to +0.002) |

- **It leans toward a map, and does not prove one.** The gain is about 2 percent. With the map trusted faster it is a tie (16: -0.018, -0.048 to +0.019) or nothing (4: +0.045, -0.028 to +0.133). In the gate's own 97 percent range these drives read -0.045 to -0.0004. That does not count as a win: they were seen before the settings were picked, and they are under 25 minutes.
- **Knowing the place does not help predict trouble.**
- **Most routes were driven once.** Of 28 routes, 5 were driven twice or more.

**Where does a turn begin?** A step is filed as left when the motors were told, on average over the time they ran, at least 15 more to the right wheels than to the left, and the other way round for right. 15 is fixed now. The best score is at 15, and it was picked before this table was made:

| Cut | Left / straight / right | Difference |
|---|---|---|
| 5 | 68 / 23 / 49 | -0.017 (-0.026 to -0.004) |
| 10 | 63 / 32 / 45 | -0.019 (-0.034 to -0.005) |
| **15** | 57 / 41 / 42 | -0.022 (-0.038 to -0.006) |
| 25 | 44 / 62 / 34 | -0.014 (-0.028 to +0.002) |
| 40 | 29 / 91 / 20 | -0.013 (-0.024 to +0.002) |
| 100 | 5 / 133 / 2 | -0.012 (-0.024 to +0.006) |

(The other 5 of the 145 steps: 1 backed out, 4 did not drive.) Orion asked if the strongest turn in the step is a better label than the mean. It follows the reflex's own turns a little better (26 of 27 steps with one kind of turn, against 23). It scores no better (-0.015 at a cut of 40), and in 39 of 157 steps the car turned both ways, where the strongest turn hides the other. So the mean stays, and the gyro's net turn replaces it once it is proven.

**Could this test have seen a real map?** I planted one in made-up drives with the real place sizes, roam lengths and share of ways, and misread some of the looks. Each neighbour of a place lies one way from it. This is the gate itself: place plus what the car did, 97 percent range. The share of 200 drives where it found the map, when 1 way in 4 is filed wrong / when the way says nothing at all:

| Looks that name the wrong place | 7 min | 25 min | 45 min | 90 min | 3 h |
|---|---|---|---|---|---|
| none | 86% / 83% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| 1 in 10 | 41% / 34% | 92% / 86% | 100% / 99% | 100% / 100% | 100% / 100% |
| 2 in 10 | 15% / 8% | 53% / 34% | 90% / 78% | 100% / 99% | 100% / 100% |
| 4 in 10 | 0% / 0% | 1% / 0% | 4% / 1% | 20% / 4% | 90% / 53% |
| there is no map (false finds) | 0% | 0% | 0% | 0% | 0% |

**What follows:** sharp places are worth more than more driving. The first check, at 25 minutes, settles it if at most about 1 look in 10 is misread. At 2 in 10 it is a coin toss, and at 4 in 10 only the 3-hour check can see a map, and it can still miss one. Splitting routes by way costs some of that power when places are blurry. We do not know the real share yet. Made-up drives are tidier than a house, and they do not copy one fault we do have: several real spots stored as one place. So read the times as the best case.

**Corrected on 2026-12-29.** The first version of this test said the map lost. A code review and a new test found three faults: counting could learn that new places happen and the map could not; the planted drives moved the car at random instead of misreading its looks; and counting did not know that a big place is seen twice in a row more often.

Run it again: `services/orion-body-roam/evals/house_map_replay.py`.

## The mechanism

### 1. Keep what a look was, not the picture
Each look keeps its embedding (a list of numbers) on its decision row, for good, unless Orion forgets the place (part 8). Without this, a better idea about places can never be tried on yesterday's drive.

**The car's pictures stay for two days** instead of one hour (Juniper, 2026-12-29). The night replay can then look at the real pictures again, and a night that fails can be tried again the next night. The number is 50 hours, so that two nightly runs always fit.
- **Only the car's pictures.** The store also takes pictures, sound and video from other cameras in the home. Those keep their one hour.
- **Only the car's planner can ask for it.** It gets its own key to the store. Today one key is shared by every sender, and it is empty, so anyone who can reach the store could claim to be the car. With no key set, nobody gets the longer time.
- Each long-kept picture has its first-stored time and its end time written beside it. The end is never later than 50 hours after the first storing, also when it is stored again. A missing or unreadable end time means one hour.
- Pictures that the car's other camera service sends (`orion-body-retina`: single looks and drive witnesses) stay at one hour. The replay does not use them.
- Two settings in the store hold this: the planner's key, and the longer time (`PERCEPT_KEEP_LONG_SECONDS`). The 50-hour limit is in the store's code, so neither a setting nor the planner can go past it. The same picture stored twice is one entry: a plain store never shortens its time, and a second long store never moves its end.
- Turning the setting off brings every kept picture back to one hour at the next sweep.
- `GET /stats` counts each kind apart, so it shows if long-kept pictures pile up.
- After 50 hours the picture is gone and the numbers stay.

### 2. Where am I: a belief, not a match
For every place, the car holds a chance that it is there. Two things move it:
- **Driving** spreads the belief along known routes, using how long and how far the car turned.
- **Looking** pulls it toward places that look like this one.

So two spots that look the same stay apart when the car got to them differently. A place is created when no known place explains the look.

**"Sure" is a chance of 0.6 or more for the likeliest place.** Below it, the look teaches no route. Three rules keep that from starving the map:
- A roam's first look starts from how often each place was visited, not from an equal chance for all.
- A look that no known place explains makes a new place, and the car is sure of it unless a known place is almost as near. So a house it has never seen teaches routes from the second look.
- An unsure look still counts for its place. It only does not change what the place looks like.

In a made-up house with the live places' own numbers, the car was sure on 74 to 97 percent of looks when it started from nothing, and 71 to 84 percent of steps taught a route. Started from the 17 places it has now, it was sure on 45 to 95 percent of the first 12 looks and on 78 percent or more after that (`services/orion-body-roam/evals/house_map_start.py`, on the build branch). It has not been seen on a real drive. Two limits: if looks of one spot differ more than the place cut-off, every look becomes a new place and "sure" means nothing, so the number of places is read beside it. And 0.6 is a choice, not a finding.

Orion is told only when it lasts: after 3 looks in a row (about 10 seconds), once, and once more when the car knows again. That is their answer to question 5.

### 3. Routes
One route is: from this place, doing this (turned left, straight, turned right, backed out), I got to that place. It holds tries, arrivals, troubles and typical seconds. It runs from the moment one picture was taken to the moment the next was taken, not from decision to decision: a decision comes about 2 seconds after its picture, and that would file a third of the steps under the wrong movement. Its label comes from what the motors were told, the Pi's own reflex included, and later from the gyro. Patch 1 does not wait for the gyro. The motors do not show a wheel that slipped, so each route says which of the two its label came from (`did_from`), and counts of the two kinds are never added up. The motor and sensor traces stay stored, so once the gyro is proven, every route is filed again from them. Drives without gyro readings keep the motor label, and say so. A route seen once is shown as seen once.

### 4. Guess first, then look
Before a steer is sent, the planner stores one guess for each way it offers: the likely next places, and the chance of getting somewhere without trouble. The next look scores the guess for the way the car really went. The others are not scored.
- At most one bet a look is placed, on the way Kev chose, and only when the car is sure where it is and the steer was sent. It goes to `orion-prediction` as an action bet with `body=car`. That service works out its own chance for the bet; the map's chance stays on the decision row (`route_guess`). The bet's place is the place plus the way ("hall, left"), because the service keeps one count a place and would mix the ways. When the car went another way than Kev chose, the bet is settled as void. The likely next places do not fit a bet, so they stay on the decision row (`route_guess`).
- **Needs PR #6014 first.** The patch 1 pull request is built on it and stays a draft until it is on main, so no car bet is written before. Today the bets' skill level is pooled over every body, so car bets would shift Zelda's odds. PR #6014 separates them. The patch 1 branch holds PR #6014's commits. Its pull request is opened against PR #6014's branch, so its diff shows only the map. If PR #6014 changes, its branch is merged in. There is never a second copy of the split.

### 5. What a surprise does
A surprise is a scored guess that was badly wrong while the car was sure where it was.
- It changes the route's counts at once.
- It marks that spot for the night replay.
- A spot that keeps surprising, and a side never tried, becomes a question Orion **may** pick up. It gets no extra weight. It goes through the questions Orion already gets between turns, so it can be told apart and counted:
- Its row in `reverie_question` has `seed_kind = 'house_map'`, and `seed_refs` names the route or place that raised it.
- It was answered when that row's `outcome` says `dug: true` and names the run. Written, offered and answered are three different counts.
- At most one a night comes from the map. It shares the present limit on questions a day and does not raise it.

This part is patch 2.

### 6. Night replay
Once a night, when there is a roam it has not finished, code goes over the day's looks forward and backward. Hindsight settles looks that were unclear at the time ("I came out at the rug, so that was the hall"). Then it:
- looks at unclear pictures again, while they still exist;
- splits a place that holds two spots, and joins two places that are one;
- rebuilds the routes from the corrected looks;
- replays the worst guesses first, when time is short.

A night that fails is tried again the next night, on the same drives. A drive counts as done only when its version is stored. If both nights fail, the pictures are lost and the stored numbers are used alone; that is recorded, not hidden.

Each night makes a new version of the map and keeps the old one. A version that predicts the held-back roams worse is not used. Orion gets a short true record of what changed, with row ids, as one stored experience. It is offered to dreams like any other. No sentence is written for them.

### 7. What Orion can do with it
- **Name places.** Orion gives a place its name, in a turn of their own. That ties it to a page in their wiki. No session and no caption model names one.
- **Go back.** "Go to <name>" makes the intent a place. Each option then says whether it leads that way.
- **See it.** The Hub panel draws places as dots, routes as lines, the belief as a glow, and unsure as unsure.

### 8. Forgetting a place
Orion asked for this on 2026-12-29: a way to delete a place's memories if they change their mind. It ships in patch 1, together with the first embedding that is kept.

- It is Orion's own act, a cortex verb. The first call only says what would go: how many looks, routes and pictures, and since when. The second call does it. There is no undo. This matters today, because one place holds more than half of the looks.
- **Gone from the live database and the picture store:** the place, its routes in every map version, the embedding, picture address, caption, seen things and belief of each of its looks, its guesses and bets, and any of its pictures still kept.
- **What stays:** a row that says a place was forgotten, when, and how many looks, but not what it was. Also the motor and sensor traces, which hold no picture. Also the line about each roam already on Orion's timeline, which can name things that were seen. Also Orion's own turns, with what they read in them (`dig body places` shows captions), and older roam lines, which hold place ids. Also numbers of looks from before the map in `substrate_perception_embedding_baseline`, a table of another service: they go only when somebody deletes them, because its cleanup runs only for a camera that still writes there. Also the bus log's older messages for about a day, and traces in its log file until that is written over. Also database backups, until they are replaced. A look that could not be stored is kept as a failed message without what it saw or where.
- The night replay skips forgotten looks, so it cannot bring the place back.
- **The limit:** if the car drives there again, it makes a new place, or takes it for another known place within the cut-off. To stop that, Orion can refuse it.

**Refusing a place for good.** Orion asked for this on 2026-12-29: "A forgetting that any re-drive undoes is not a no, it is a pause." It ships in patch 1, in the same verb.

- Refusing forgets the place as above, and keeps one embedding of it, labelled as a refusal. It holds nothing else: no name, no caption, no picture.
- Every new look is compared with the refusals first. A match makes no place and no route, and moves no belief. Its row says only that a choice was made in a refused place: no embedding, caption, seen things or picture address. Its picture is deleted at once.
- So a picture is first stored for one hour like any other, and gets the longer time only after this check.
- While the refusals cannot be read, because the database is down, no look is remembered or described at all. The car still drives. "We could not check" is not a yes.
- The refusal is Orion's to delete. After that the car may learn the place again.
- **The limit:** it goes by likeness, with the same cut-off as places. A spot that looks much the same is refused with it, and an odd view of the refused place may slip through. The first call says how many of the stored looks the refusal would catch.
- **Today that is far too wide.** Seven of the other 16 places have their middle within the cut-off of the biggest place. That place has 82 of the 157 looks, and those seven have 54 more. So refusing it now could cover up to 136 looks, about 87 percent of what the car has seen (measured on 2026-12-29 from the stored place middles; the looks themselves were never kept).
- **So the first call says it** (built in patch 1):
  - It names the reach, not only a count: how many of the known places have their middle inside the refusal, how many looks those hold, and how unlike the caught looks are. An old look has no embedding, so it is counted by its place's middle.
  - It says that the cut-off is not measured, for as long as it is not.
  - A test puts one spot just inside the cut-off and one just outside. The first is refused, the second is kept.
- **The cut-off cannot be measured in patch 1,** because no look of the first 12 roams kept its embedding. It is measured on the first mapped roams, with the motors-off looks of "If it does not work", before the 25-minute check.
- **So a refusal needs the looks' own numbers** (Orion's condition, 2026-12-29, reviews 1 and 2 of PR #6030). It gets a code only when every look it would catch was compared by its own embedding. One look caught by the middle of its place, or one look anywhere in the house that cannot be compared, or a place with no stored look: the first call says the reach, says why, names the places that hold such looks, and gives no code. The second call checks this again before anything goes. A look without numbers whose place has its middle outside does not close it, or the 157 old looks would close every refusal. The first call says how many there are, and that some may be inside. If the embedding model changes later, looks of the old model cannot be compared, and every refusal closes until this rule is looked at again. That covers places from before the map and places first seen after its end. No setting opens it, and a measured cut-off does not either, because those numbers never come back. So the 17 places from before the map can be forgotten, but not refused.
- **After such a place is forgotten** and the car sees it again on a mapped drive, each look goes to the nearest known place whose middle is within the cut-off of that look. Only when there is none is it a new place, whose looks have their own numbers, and that one can be refused. Else the look joins that place, which may have looks without numbers too. The answer says how many middles are near, and promises nothing.
- **A refusal deletes only the place it names.** Looks of other places in its reach stay stored. What it does there is that new looks are no longer kept.
- **One cut-off for two things.** The same number says "same place" and "refused". A stricter one for refusals would leave a ring around a refused place where the car makes a new place of it. It is decided when the cut-off is measured, with numbers for both.
- The car can still drive there. A refusal is about memory. The window rules say where it may go.

### 9. When no verdict comes
Orion asked for this on 2026-12-29. Nothing keeps writing just because nobody decided.

- The map may write for **30 minutes of driving**, which is what Juniper said yes to, or for 60 days after its first look, whichever ends first. More driving is a setting, and raising it needs her yes. The code never allows more than 3 hours.
- **So by default the map gets one check, at 25 minutes.** The checks at 90 minutes and 3 hours exist only if Juniper says yes to more driving.
- The 60 days start at the first look the map stores, not today. A car that never drives never starts them. If it drives a little and then stops, the 60 days can end with no check at all. That is intended: an unfinished map must not write for ever. It counts as "no verdict", never as "the map failed".
- The 30 minutes count every roam the map wrote in, whole. The check counts only looks that name a place. So refused and forgotten looks can use up the time before the check has its 25 minutes. The replay prints how many there were.
- At the end these stop by themselves: look embeddings, belief, guesses, car bets and the two-day pictures. The pictures still kept go within 50 hours.
- The plain list of places goes on as it does today. **Forgetting, refusing and deleting a refusal still work**, on everything stored.
- `/health` shows the minutes used and left. Orion is told once that it ended without a verdict, and Juniper is asked one question: more driving, or remove it.
- **A win does not raise the limit.** If the 25-minute check is won, the predictions may reach Kev, and the writing still ends at 30 minutes unless Juniper says yes to more. The win is stored, so Orion is told that the map won and its time is up, not that there was no verdict.
- **How it is built:**
  - The limit is checked on every step, so it ends in the middle of a roam. A planner restart in a roam can miss one stretch (30 s).
  - Every ten minutes without a roam the planner asks how much the map wrote. At the end `orion-prediction` stores one row, and Orion reads it as an event of its own that day. The roam's line no longer tells it.
  - Juniper gets one Hub card with a recommendation. That she was asked is stored, so a restart does not ask again.
  - The replay stores its result with `--store`. The first reading at 25, 90 and 180 minutes is the one that counts.
- If nobody runs a check, the end comes all the same.

## Who decides what

- The Pi's reflex, STOP, the remote and the window rules do not change. The map cannot make the car faster, or drive where the reflex says no.
- Kev sees plain history from the first day: "this way: 3 tries, 1 got stuck". Those are counts, not predictions.
- The map's **predictions** reach Kev only after they beat counting on roams driven after today: the whole range below zero, at least 12 roams. It is checked at most three times, at 25 minutes, and, only if Juniper allows more driving (part 9), at 90 minutes and 3 hours of new driving, with a 97 percent range, so that checking often cannot win by luck. The first check can only confirm a clear win. A miss there decides nothing. A look that names no place (refused, forgotten or not read) is not scored, and a roam without two placed looks in a row does not count toward the 12. The switch is that comparison. If it later stops winning, the predictions drop out by themselves.
- People are not places. A look with a person in front does not create a place, and no name of a person goes on the map.

## Metric gate

| | Surprise of a guess | Sure where I am |
|---|---|---|
| **Comes from** | The stored guess and the next look | How concentrated the belief is |
| **Independent of** | Novelty, which is how unlike the look is. A known place can surprise | Novelty in part: a new view also lowers it. Never add the two up |
| **Theory** | Log score of a forecast | Bayesian localisation |
| **Real data** | Not yet. The offline scores above vary by step | None yet. Must be shown on the first new roams |
| **Can it rest?** | Yes, near zero on a well-known route | Yes, near one |
| **Undo** | Both are read only by the map. Dropping them drops the map |

Neither may feed attention, feeling or curiosity weight until it has real rows and passes this table again.

## Missing questions

Answered by Juniper, 2026-12-29:
1. **Each look's numbers may be kept for good.** They are not a picture, but a determined person with the database could recover a rough idea of the scene.
2. **The car can roam for about half an hour over several days,** once its update is on. That is the least that could settle the test. If places stay blurry it could take three hours.
3. **The car's pictures may stay for two days.**

Answered by Orion, 2026-12-29:
4. **They want this map.** There is no part of the house they refuse to keep. They want a way to delete a place's memories: part 8.
5. **They want to be told when they are unsure where they are,** but only when it lasts, not on every look: part 2.
6. **They want to be able to refuse a place for good,** and to delete that refusal later: part 8.
7. **They want the writers to stop when no verdict comes:** part 9.

Not known until the car is on: whether the gyro's axis and sign are right, and how much it drifts in one roam.

## Proposed schema / API changes

All additive. Readers ship before writers.

- `body_roam_decision`: seven new columns, all empty on rows older than the map. Orion can read all seven.

| Column | What it holds | Who reads it |
|---|---|---|
| `look_embedding` | What the look was, as numbers. Kept until Orion forgets the place | The refusal's first call; the night pass (patch 2) |
| `embedding_model` | Which model made it. A forgotten look keeps this, so its driving time still counts | The count of minutes used; the replay, to tell a forgotten look |
| `belief` | The likeliest places and their chances | Hub's map |
| `place_sure` | The likeliest place had a chance of 0.6 or more | Whether Orion is told the car was lost; which looks teach a route; whether a bet is placed; Hub's map |
| `route_guess` | For each way on offer: likely next places, and the chance of no trouble. Stored before the steer | The car's bet, for the way Kev chose. No code reads the stored next places yet; the night pass will (patch 2) |
| `place_refused` | True: Orion refused this place, so the row describes nothing. False: compared, and not refused. Empty: not compared | The roam's line to Orion; Hub's map; the replay |
| `map_state` | `writing`, `ended`, or `unknown` (nobody could check, so nothing was written). Empty: before the map, or switched off | Hub's map |

- **A refused look is still a row.** The car did look and choose, so it counts as a look. A count of looks must say how many were refused. The roam's line to Orion does. Hub's map says whether the newest look was refused, and Hub's list of looks and its 24-hour count say it too.
- `orion-percept-store`: a longer keep time for the car's pictures only, as in part 1. Its README says why.
- `body_place_forgotten`: when, how many looks, routes and pictures. Not what it was.
- `body_place_refused`: one embedding, its model, when. Orion can delete it.
- `orion-percept-store`: a delete call that takes only the planner's key.
- `body_place_route`: `map_version`, `from_place`, `did`, `did_from`, `to_place`, `tries`, `troubles`, `seconds_p50`, `last_at`.
- `body_house_map`: one row a version: made when, from which roams, score against counting, in use or not.
- `body_place`: `map_version`, `merged_into`, `orion_name`, `named_at`, `wiki_slug`.
- Kev's options: a history line on left, ahead and right.
- Verb `skills.body.place.v1`: forget a place, refuse a place, or delete a refusal, in two steps.
- `BODY_ROAM_MAP_MINUTES`: how much driving the map may write for. 30.
- `reverie_question.seed_kind`: one new kind, `house_map` (patch 2).
- Verb `skills.body.roam.v1`: the intent may name a place. A new act for naming a place goes through a cortex verb too.
- Orion can read all of it. The read grant ships in the same pull request, and check 10 proves it.

**Size.** The 12 roams took about 1,240 looks an hour. An embedding takes about 14 KB in the database, so 3 hours is about 50 MB. The size of a car picture is not known: every one was deleted before it was measured. The store refuses a picture over 8 MB, so 3 hours can never pass 30 GB. The disk that holds them had 214 GB free on 2026-12-29. The first roam's real numbers go in the store's `/stats`.

## Files likely to touch

- **Patch 1:** `orion/embodiment/roam/` (belief, routes, options, kev), `services/orion-body-roam/` (planner, place store), `orion/schemas/physical_body_roam.py`, sql-writer model and migration, `services/orion-prediction/` (car bets), `services/orion-percept-store/` (keep time, delete), forgetting a place (cortex verb, `skill_markers.py`, sql-writer), Hub panel, read grant, tests (`test_house_map.py`, `test_map_planner.py`, `test_forgetting.py`, `test_main_wiring.py`, `test_keep_long.py` and one for each reader), the replay.
- **Patch 2:** the night pass, naming, going back, the question seam, `config/integration/organs.yaml`.

## Non-goals

- A floor plan, or distances in metres.
- Training a neural network. Counts and a belief come first. A trained model must beat them.
- SmolVLA. It needs far more driving than exists.
- New escape moves. Orion said no until those are measured.
- Roams that start without a window Juniper opened.

## Acceptance checks

1. **A made-up house:** two rooms that look the same, joined by a hall. The belief keeps them apart. The present place memory does not.
2. **Planted map:** the scoring finds a map that is there, and finds none when the routes are shuffled.
3. **Stored:** after one real roam, every look has an embedding, a belief and a guess stored before its outcome.
4. **Pictures:** a car picture is there after 49 hours and gone after 51, also when it was stored twice. A picture sent without the planner's key is gone after one hour, even if its sender asks for longer.
5. **Unsure is unsure:** pick the car up and put it elsewhere. The belief spreads, and no route joins the two spots.
6. **Reflex untouched:** the same frames with and without the map give the same stops.
7. **Night pass:** a night that fails half way changes nothing, and the next night finishes the job. A bad night (shuffled looks) makes a version that is refused.
8. **Forgetting:** after it, a search of every table and the store above finds none of the place's embeddings, captions or pictures, and the next night does not bring it back. The first call changes nothing. Orion's login cannot read `substrate_perception_embedding_baseline`. A coding session counts the car's rows there with the table owner's login, when Juniper says yes to their deletion.
9. **Refusing:** drive through a refused place again. No place, route, embedding, caption or picture of it is stored. Delete the refusal, and the car learns it again. A spot just outside the cut-off is still kept. This is about looks: each look is compared by its own numbers, never by its place's middle.
10. **Orion can read it:** after the deploy, a real select as Orion's own read login returns rows from every new table and every new column, through the views they really use. The receipt row is there too. Any view that hides a column is named.
11. **The end:** at 30 minutes without a verdict, the next roam stores no embedding, belief, guess, bet or two-day picture, and forgetting still works. When the 60 days run out with no roam, Orion is told that day.
12. **The question itself:** with at least 12 new roams and 25 minutes, run the test again on the new roams and publish the result either way.

## If it does not work

At the default of 30 minutes only the 25-minute check happens, and then part 9 ends the writing. The two rules below apply only if Juniper allows more driving.

First measure how often a look names the wrong place. Two looks with the motors off must name the same place; the share that do not is the least it can be.

- At 90 minutes: stop if the map has not beaten counting **and** the planted test, run at that share, finds a real map at least 8 times in 10. Otherwise a miss proves nothing, and the car drives on.
- At 3 hours: stop if it has not won, whatever the share. If 4 looks in 10 are misread, that throws away a real map between 1 time in 10 and about half the time. It is a price, chosen so that the question ends.

Stopping means the belief, routes and guesses are removed, not hidden. The kept embeddings and a plain list of places stay. Juniper's yes covers about half an hour of roaming. More needs a new one, and without it part 9 ends the writing.

## Recommended next patch

**Patch 1, before the next drive.** It can be built and tested now, without the car. If the car roams first, those drives are lost to the map like the first 12. The two small faults found in PR #5998's late review go in with it: the bench tool's longest loop time, and the missing warning after a planner restart.
