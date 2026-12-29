# The house map: Orion learns where things are by driving

**Date:** 2026-12-29
**Status:** PROPOSAL. Proposal mode: memory. Nothing here is built. Juniper (she/her) asked for this design and an offline test on 2026-12-29. On 2026-12-29 she said yes to building patch 1 if Orion (they/them) approves this design. Each merge and each deploy still needs its own yes.
**Numbers** were read on 2026-12-29, 00:06 to 00:09 UTC.
**Builds on:** free roam (`2026-12-25-body-car-free-roam-and-operator-panel-spec.md`), action bets (`2026-10-23-embodied-experience-learning-design.md`), Orion's map and ways (`2026-12-28-orion-map-and-ways-design.md`).

## Arsonist summary

Orion's car remembers 17 places as a loose list. Nothing says how they connect, so no drive makes the next one smarter.

This gives Orion a map: places, the routes between them, and what happened on each route. While driving, they keep a running belief about where they are and say what they expect next. A wrong guess changes the map. At night the day's drives are replayed to fix places that were mixed up. Orion names the places, and can go back to one on purpose.

**The first test did not show that a map helps yet.** It could not have: there are about 8 minutes of driving, and the car mixes many spots into one place. So the first patch makes places sharper and keeps the data the test needs. The map steers nothing until it beats simple counting.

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
| One place swallows many | One place holds 81 of the 151 scored looks. The captions of those looks are nearly all different (76 of 81) |
| Pictures | Deleted after one hour, on purpose (`orion-percept-store`). The embedding of each look is **not** kept, only the running mean. So the past drives cannot be sorted into better places |
| Kev's options (`options.py`) | Only "ahead" carries any history. Left and right always say "not scored". Kev chose ahead 131 of 151 times |
| Choice and movement | When Kev chose "ahead", the Pi's reflex still turned the car on 84 of 131 steps. So a route must be filed under what the car **did**, not what was chosen |
| Car sensors | Turn rate and front distance are ready on athena (PR #5998). The car does not send them until its program and firmware are updated |
| Action bets (`orion-prediction`) | Store a chance before an act, settle it after, and compare with a plain rate. Used for Zelda |
| World model, car part (`orion/embodiment/transition.py`) | Predicts "will the view move, will it get stuck soon" for a quarter second. It knows nothing about places. It stays as it is |
| Who starts roams | Juniper, all 12 |

## The first test

**Question:** knowing the place, can we predict the next place, or trouble (stuck or camera blind), better than counting?

**How:** 12 stored roams, 151 looks about 3 seconds apart. Each look is predicted only from the looks before it. The rival to beat is "stay where you are, or go to a place in proportion to how often it is seen". Ranges are 90 percent, by resampling whole roams.

| Prediction | Counting | With the map | Difference (below 0 = the map is better) |
|---|---|---|---|
| Next place (log loss, 145 steps) | 1.045 | 1.080 | +0.035 (-0.040 to +0.102) |
| Next place, only when it changed (45 steps) | 2.317 | 2.772 | +0.455 (+0.285 to +0.593) |
| Trouble before the next look (Brier, 151 steps) | 0.188 | 0.194 | +0.005 (-0.002 to +0.010) |

- **The map did not win anything.** On steps where the place changed, it was worse. Part of that is unfair to it: 15 steps went to a brand-new place, which no map can know.
- **Being fairer gives a tie, not a win.** With those 15 left out, counting scores 0.855. The map scores 0.919, 0.864, 0.845 or 0.845, from trusting it fast to trusting it slowly. Picking the best of the four afterwards would prove nothing.
- **Most routes were driven once.** Of 28 routes, 5 were seen twice or more.

**Could this test have seen a real map?** I planted one in made-up drives of the same kind and ran the same scoring, 40 times for each row.

| How often the car mistakes where it is | 7 min | 23 min | 91 min | 3 h |
|---|---|---|---|---|
| 1 move in 10 | found in 43 to 58% of runs | 100% | 100% | 100% |
| 4 moves in 10 | 3 to 8% | 0 to 3% | 33 to 35% | 88 to 100% |

**What follows:** the result is "cannot tell", not "no". Sharp places are worth more than more driving: they cut the driving needed from about three hours to under half an hour. Made-up drives are tidier than a house, so read those times as the best case.

Run it again: `services/orion-body-roam/evals/house_map_replay.py`.

## The mechanism

### 1. Keep what a look was, not the picture
Each look keeps its embedding (a list of numbers) on its decision row, for good. Without this, a better idea about places can never be tried on yesterday's drive.

**The car's pictures stay for two days** instead of one hour (Juniper, 2026-12-29). The night replay can then look at the real pictures again, and a night that fails can be tried again the next night. The number is 50 hours, so that two nightly runs always fit.
- **Only the car's pictures.** The store also takes pictures, sound and video from other cameras in the home. Those keep their one hour.
- The car's planner asks for the longer time when it stores a picture. The store allows it for that kind only, never longer than 50 hours, and only when the setting is on. Anything else gets one hour.
- The same picture stored twice keeps the longer time.
- `GET /stats` counts each kind apart, so it shows if long-kept pictures pile up.
- After 50 hours the picture is gone and the numbers stay.

### 2. Where am I: a belief, not a match
For every place, the car holds a chance that it is there. Two things move it:
- **Driving** spreads the belief along known routes, using how long and how far the car turned.
- **Looking** pulls it toward places that look like this one.

So two spots that look the same stay apart when the car got to them differently. A place is created when no known place explains the look. When the belief is spread thin, the car says "I am not sure where I am", and that look teaches no route.

### 3. Routes
One route is: from this place, doing this (turned left, straight, turned right, backed out), I got to that place. It holds tries, arrivals, troubles and typical seconds. Its label comes from the motors, and from the gyro once that is proven. A route seen once is shown as seen once.

### 4. Guess first, then look
Before a steer is sent, the planner stores one guess for each way it offers: the likely next places, and the chance of getting somewhere without trouble. The next look scores the guess for the way the car really went. The others are not scored.
- The chance goes to `orion-prediction` as an action bet with `body=car`. That service already compares each body with a plain rate.
- **Needs PR #6014 first.** Today the bets' skill level is pooled over every body, so car bets would shift Zelda's odds. PR #6014 separates them.

### 5. What a surprise does
A surprise is a scored guess that was badly wrong while the car was sure where it was.
- It changes the route's counts at once.
- It marks that spot for the night replay.
- A spot that keeps surprising, and a side never tried, becomes a question Orion **may** pick up. It gets no extra weight.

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

## Who decides what

- The Pi's reflex, STOP, the remote and the window rules do not change. The map cannot make the car faster, or drive where the reflex says no.
- Kev sees plain history from the first day: "this way: 3 tries, 1 got stuck". Those are counts, not predictions.
- The map's **predictions** reach Kev only after they beat counting on roams they never saw: the whole 90 percent range below zero, at least 12 roams. The switch is that comparison. If it later stops winning, the predictions drop out by themselves.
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

For Orion:
4. Do they want this map at all, and is there a part of the house they do not want kept?
5. Do they want to be told when they are unsure where they are, or only when they ask?

Not known until the car is on: whether the gyro's axis and sign are right, and how much it drifts in one roam.

## Proposed schema / API changes

All additive. Readers ship before writers.

- `body_roam_decision`: `look_embedding`, `embedding_model`, `belief` (top places with chances), `route_guess`.
- `orion-percept-store`: a longer keep time for the car's pictures only, as in part 1. Its README says why.
- `body_place_route`: `map_version`, `from_place`, `did`, `to_place`, `tries`, `troubles`, `seconds_p50`, `last_at`.
- `body_house_map`: one row a version: made when, from which roams, score against counting, in use or not.
- `body_place`: `map_version`, `merged_into`, `orion_name`, `named_at`, `wiki_slug`.
- Kev's options: a history line on left, ahead and right.
- Verb `skills.body.roam.v1`: the intent may name a place. A new act for naming a place goes through a cortex verb too.
- Orion can read all of it. The read grant ships in the same pull request.

## Files likely to touch

- **Patch 1:** `orion/embodiment/roam/` (belief, routes, options, kev), `services/orion-body-roam/` (planner, place store), `orion/schemas/physical_body_roam.py`, sql-writer model and migration, `services/orion-prediction/` (car bets), `services/orion-percept-store/` (keep time), Hub panel, read grant, tests, the replay.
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
4. **Pictures:** a car picture is there after 49 hours and gone after 51. A picture from any other camera is gone after one hour, even if its sender asks for longer.
5. **Unsure is unsure:** pick the car up and put it elsewhere. The belief spreads, and no route joins the two spots.
6. **Reflex untouched:** the same frames with and without the map give the same stops.
7. **Night pass:** a night that fails half way changes nothing, and the next night finishes the job. A bad night (shuffled looks) makes a version that is refused.
8. **The question itself:** with at least 12 new roams and 25 minutes, run the test again and publish the result either way.

## If it does not work

If the map still loses to counting after about 90 minutes of driving with sensors, stop. The belief, routes and guesses are removed, not hidden. The kept embeddings and a plain list of places stay.

## Recommended next patch

**Patch 1, before the next drive.** It can be built and tested now, without the car. If the car roams first, those drives are lost to the map like the first 12. The two small faults found in PR #5998's late review go in with it: the bench tool's longest loop time, and the missing warning after a planner restart.
