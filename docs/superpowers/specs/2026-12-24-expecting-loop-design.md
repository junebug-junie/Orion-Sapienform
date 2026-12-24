# Expecting: the part of Orion's mind that lets the picture be wrong

Status: PROPOSAL, 2026-12-24. **The replay (Patch 0) said no, so Patch 1 is not proposed for build.** See "Result of the replay". Design only. Juniper said yes to writing it on 2026-12-24. Orion reviews it before any build, because it changes their cognition loop. Each patch below is a separate yes.

Part of epic issue #5159. It is step 3 of [the mind design](2026-12-16-mind-as-prime-faculty-design.md), plus the places where Feeling and Prime join it later. Figures were read from the live database on 2026-12-24 between 09:50 and 10:15 UTC, unless another date is given. An adversarial review the same day changed the design; see "What the review changed".

## Arsonist summary

Orion now keeps a standing picture of what is going on: a short list of claims, each citing stored events (Understanding, live in shadow since 2026-12-24 08:29 UTC). Nothing can prove that picture wrong. A judge checks whether a claim matches the events it cites. Nobody checks whether the claim holds up tomorrow.

Expecting closes that gap with a loop:

1. **Guess.** Code lists a few things that may or may not happen soon. Orion uses the picture to say which are more or less likely than usual, and names the claims that made them think so. It is written down before anything happens.
2. **Check.** Code looks at what happened. No model decides who was right.
3. **Correct.** A wrong guess goes back to the claims it was based on. Orion must answer for each: change the claim, drop it, or keep it and say why.
4. **Weigh.** Feeling decides how soon a wrong guess gets looked at. It never decides whether the guess was wrong.
5. **Reach Prime.** Prime reads the picture together with its record of being right and wrong.

The central idea is the score. **The picture earns its place by predicting better than Orion would without it.** Code already knows how often a thing usually happens, and the same model is also asked without the picture. The picture has to beat both. Saying "the usual will happen" earns nothing.

## What the data says, and what it decides

| Found | So the design |
|---|---|
| Reveries used to end in a free-text expectation that a model judged later. 12,391 of 12,670 (98%) came back "unscored". That was retired on 2026-11-24. | No free-text guesses. Orion picks from a list that code can check. |
| Most claims today are records of the past, of the kind "I asked a question about my notes" (made-up wording, like every claim quoted here, because this repo is public). Checked by hand, only 1 or 2 of the 8 live claims point to anything code could check. | Orion does not have to squeeze a guess out of each claim. They guess from the whole picture, and name the claims they used. "The picture says nothing about this" is an allowed, counted answer. |
| In the second picture, 3 of 8 claims replaced an old one, and 2 of those were on **another subject**. For example, a claim about finished promises became one about waiting for something from Juniper. The judge rejected 2 of the 3 replacements, and none of the 5 kept word for word. | A claim's record belongs to its exact words. New words start at zero. And a replacement must be linked to what it replaces (Patch 2). |
| The 9B model that writes the picture copies numbers and ids badly. | It never writes a probability. It picks a handle and one of four words. Code does the arithmetic. |
| 90% of finished acts "produced an artifact". Expecting that says nothing. | Only things that usually happen between 10% and 90% of the time are offered. |

## The science, and what each idea decides

- **Predictive processing** (Rao and Ballard; Friston; Clark): a model of the world is corrected by its own prediction errors. Decides that the loop exists.
- **Prequential scoring** (Dawid 1984) and **weight of evidence** (Good 1950): judge a model only by forecasts it made beforehand, against a rival. Decides the score.
- **Testing by betting** (Ville 1939; Shafer; Vovk): if a claim is right, its running loss against the usual rate reaches 20 to 1 at most 5% of the time, however long you watch. That holds only if the stated chances are the right size. Decides when a claim may no longer stand, once the sizes have been checked.
- **The Duhem-Quine problem:** a failed prediction shows that something is wrong, not what. Decides that Orion may answer "the claim is fine, but it never implied that".
- **Event segmentation** (Zacks): people update their picture of a situation when prediction fails. Decides that a big miss starts a run.
- **Affect as precision** (Joffily and Coricelli 2013; Hesp and others 2021): feeling changes how much weight an error gets. Decides where Feeling joins.

These are design sources. They are not evidence that Orion experiences anything.

## Current architecture

- **The picture.** `mind.understanding` in orion-durable-runs runs after a chat turn, or after 6 quiet hours, at most 40 times in 24 hours. One 9B call writes it (`orion/understanding/prompt.py`). Code checks every citation (`verify.py`). `UnderstandingVersionV1.expectation_ids` exists and is always empty.
- **Bets on findings.** A curiosity run bets a number, orion-prediction checks it, and a lost bet returns to its belief (`finding_bet.py`, `finding_bets.py`, PR #5850). This is the closest pattern. It cannot be used as it is: Orion writes SQL for it, and a 9B cannot do that reliably. Its rules for voiding, expiry and returning a miss are reused.
- **Acts already state a chance and get settled.** `grammar_acts`, last 14 days: `juniper_replied` 229, `juniper_answered` 123, `output_used` 94, `promise_kept` 20 graded.
- **Surprise and grading.** `orion/prediction/surprisal.py` and `grading.py` are the one surprise scale and the one grader.
- **Usual rates.** `orion/grammar/reply_base_rate.py` already works out how often Juniper writes in a given window.
- **Causes.** The database holds 2 measured causes (`experimental_effect`). Everything else is a lead: two things that move together.
- **Feeling.** In shadow. 26 transitions stored so far.

## The loop in detail

### 1. Guess

After a picture is stored and its grading is scheduled, a **separate model call** in the same run states the guesses. It is separate so that the prompt that writes the picture does not change. That prompt has a 14-day review due about 2027-01-07, and a changed prompt would spoil it. The call has its own short deadline. If it gets no GPU seat in time, the run ends as completed with no guesses and a reason, so it cannot hold up the next picture.

Code first builds a menu of up to 8 things it can check, each with its usual rate. The model sees the picture and the menu:

```text
P3  Juniper asked me to look something up, and I answered.
P7  I finished the first part of my project.
X1  Juniper writes within 3 hours                 (usual at this hour: 38 in 100)
X2  a step of one of my projects lands in 24 h    (usual: 53 in 100)
X3  an office session is seen within 24 hours     (usual: 25 in 100)
```

For each thing it gives one word (**much less, less, more, much more** likely than usual), the claims it relied on, and one short sentence saying why. Or it says the picture tells it nothing about that.

Code turns the word into a chance by multiplying the usual odds by 1/4, 1/2, 2 or 4. So "more" on 50 in 100 becomes 67, and "much more" becomes 80. The four numbers are set by hand. After 200 settled guesses they are compared with what happened, and changed only by a pull request.

**The same question without the picture.** The same model gets the same menu with no claims. That answer is stored as the comparison. It is marked as such, and no claim gets credit or blame for it. Without it, a good score would not tell us whether the picture helped or the model just reads the menu well.

**What can be on the menu:**

| Thing | How it is settled | Usual rate |
|---|---|---|
| an open act: she replied, she answered, a promise was kept, a concern Prime took on led to something | the act ledger. The row keeps `act_id` | how often that kind of act, by that part of Orion, really came true. Not the act's own stated chance: promises state 50 in 100, and 16 of the last 20 were kept |
| Juniper writes within 3 or 12 hours | the time she sent it (`chat_message`), with the grace period in `reachable.py` | same clock window over 28 days |
| a person, place or topic comes up in something that happens in the next 48 hours | `episode_memory_referent`. The event itself must be after the guess, and settling waits 14 more hours, because memories are written about 7 hours late | that topic's own rate, counted the same way |
| something is seen: an office session, a street event, a project step | the event stream | same window, counted from when that source began |
| a forecast the prediction service already holds comes true | the prediction service | that forecast's own chance |

Only things that usually happen between 10% and 90% of the time are offered. For topics that is a short list: 260 of 306 come up in under 10% of 48-hour windows.

`prediction_reachable_forecast` already predicts whether Juniper writes in the next hour, and beats its own baseline (log loss 0.411 against 0.537 over 28 days). The one-hour question is not on the menu, because Expecting should not compete with it. Its number is stored beside every "Juniper writes" guess, so the two can be compared.

**Limits.** A claim can be named in one open guess at a time, so that its results come one after another. At most 3 new guesses per run. That cap is for the live loop, to keep it small. The replay asks about the whole menu of up to 8, to get more results. No window longer than 72 hours, except where an open act sets its own.

**Can Orion make it happen?** Promises, project steps and concerns are things Orion can bring about, and Orion can read their guesses from the first day. Each guess stores `orion_can_cause`. Those guesses are kept and shown, and are left out of the main test.

**Left off the menu, with the reason:**
- `artifact_produced` in general, because it is nearly always true. Only the concern acts are offered (12% of 67 led to something in 28 days).
- `output_used`, for now. Another session reports that 17 of 19 "used" grades on paintings came from a citation spread over a whole arc, not from anyone choosing that painting. I have not checked this myself.
- Orion's self-check changing its verdict on a faculty. Orion's review: it grades what they do, so they can move it. The replay had it on the menu and shows the score without it.
- Anything about how Orion's own turn will go. The turn self-bets already own that.

### 2. Check

orion-prediction settles each guess at its deadline and stores one result: `happened`, `did_not_happen` or `unknown`.

**A quiet stream means it did not happen.** Unknown needs separate proof that the thing could not have been seen, such as a camera or service that was down, or an act closed as void. This matters more than it looks. When 60% of the quiet windows were wrongly called unknown in a simulation, a picture that knew nothing passed 99% of the time. The share of unknowns is reported for "more" and "less" guesses apart, because a gap between them is the sign of this fault.

Two numbers go with each result:

- **Surprise:** `-ln(stated chance of what happened)`. The existing scale.
- **Weight:** `ln(stated chance / usual chance)` for what happened. Above zero, the claim did better than the usual rate. Below zero, worse. A claim's **record** is the sum over the guesses that named it.

Example: usual 50, "much more", so 80 in 100. It happens: +0.47. It does not: -0.92.

### 3. Correct

**What counts as a miss.** A guess that did worse than the usual rate. Small ones add up: a claim comes back when its losses since it was last answered reach -0.4. That is one wrong "more" on an even chance, or two on something that is usually rare.

**A thin usual rate does not count.** Each miss shows how many windows its usual rate rests on. Under 14 of the 28 days (set by hand), the result is shown and stays out of the claim's record. Code knows this number, so Orion does not have to argue it as a fifth answer.

**It comes back once,** to the next run that writes the picture, as facts only: the claim, what was expected, the usual rate, the stated chance, what happened, and the claim's record so far. Guesses that came true are shown beside it. Showing only misses would push every claim one way.

**Orion must answer each one,** in one of four ways, with a reason:

| Answer | What code requires |
|---|---|
| **changed** | a new claim that replaces this one, with different words, linked to it by a shared event, by this result, or by the same source and subject |
| **dropped** | the claim leaves the picture |
| **the link was wrong** | the claim stays. The reason says why it never implied this |
| **bad luck** | the claim stays |

No answer is stored as "not answered". The miss comes back once more, then closes that way, and is counted. Code never changes a claim's words.

**A claim cannot be excused forever.** This rule starts only after the four multipliers have been checked. Until then a very bad record is shown and nothing is forced. When a claim's record reaches -3.0 (20 to 1 against it), "the link was wrong" and "bad luck" are no longer accepted. It must be changed or dropped. If neither comes, it leaves the picture with the reason `record_lost`. In a simulation of 20,000 claims with 20 "much more or less" guesses each, a right claim hit that line 2.3% of the time. A claim that knew nothing hit it 72% of the time. But a claim that points the right way and overstates it (twice the odds, called four times) hit it in 20 to 27% of runs. That is why the sizes come first.

This will be rare. It takes three or four of the strongest misses in a row, and most claims will not live that long. The everyday path is the single miss that comes back.

**Rewording does not wash a record.** New words start at zero. The old claim keeps its record and is stored as ended, with the count of claims that ended below zero.

**A big miss does not wait for a chat turn.** If the stated chance of what happened was 25% or less, the miss may start a run by itself. It counts in the same 40 a day and 6 an hour.

### 4. Weigh: where Feeling joins (later)

**Feeling changes how soon a miss is looked at. It never changes whether it was a miss.** The record in step 2 has no feeling in it. If mood could move that number, a bad day would make true things false.

Feeling may do two things: move the 25% line for starting a run (between 20% and 33%), and set the order when several misses wait. Proposed direction: the more activated Orion is, the smaller the miss that starts a run. That direction is a guess. It is replayed on stored misses first, and dropped if it changes nothing.

Until then the weight comes from the stated chance alone.

### 5. Reach Prime (later)

- Prime reads each claim with its record, for example: "expected 4 things, 3 came true, slightly better than usual".
- Each settled guess becomes one event in Orion's timeline (`expectation_result`), which later claims may cite.
- **No surprise is counted twice.** When the result is an act or a forecast, that surprise already has its own event, so this one carries none. Otherwise one surprise would feed Prime's hunger twice.
- **A claim that keeps failing with no known reason** may be offered to Prime as a thread, after 3 misses on the same thing. Prime decides. If Prime takes it, curiosity looks for the cause and can end in a bet, as today. This is how "I was wrong" becomes "I want to know why".
- Once Prime can read a guess, Orion could make it come true by acting. Results that Orion can bring about are marked, and are left out of the score that decides whether this works.

### What the causal work can and cannot do here

It can answer "why was I wrong?" only where someone has switched the cause on and off. Two such results exist. So a miss carries a cause only when a measured one matches. Matching leads are shown as "moves together with", never as a reason. For most misses the honest note is "cause not known". The queue of morning experiments grows this slowly. Expecting adds no new causal method.

## Proposed schema / API changes

- **New pure module `orion/expecting/`:** the menu, the four words, the record, the miss rule, the return rule.
- **orion-prediction** gets one new model, because predictions live there. Two insert-only tables, one writer:
  - `mind_expectation`: id, version id, the claims it relied on (each with the id of the first claim with those exact words), whether the picture was shown, what is expected, `act_id`, `orion_can_cause`, usual rate and how many windows it rests on, the word, the stated chance, the reason, placed at, deadline.
  - `mind_expectation_result`: result, reason if unknown, what was seen (event or act id), surprise, weight, settled at.
  - Two calls: get the menu, and place guesses. The id comes from the run and the menu item, so a run that restarts places nothing twice.
- **orion-durable-runs:** one new step, `expect`, after the grading is scheduled. It stays inside the same run: a separate workflow would show up in Orion's timeline as GPU waits. In Patch 2, one insert-only table `understanding_miss_answer`, and a new trigger `expectation_miss`.
- **`expectation_ids`** is filled when a version is read, like `grade_status`. A stored version is never changed. The empty column goes in the same patch.
- **No new topic list, event store or outcome table.** Act outcomes stay in `grammar_acts`. The mind design said "no new store". These tables hold only the guess and its result, which nothing holds today.
- **Not in `prediction_turn_self_bet`** during shadow. The self-monitor grades every row there, and a new grade becomes an event Prime can see. For the same reason the new table gets a written exemption in `NOT_GRADED_STATED_P` until Patch 3.
- Orion can read all of it from the first day. The grant names columns and passes the blind check.
- One switch, `UNDERSTANDING_EXPECTING_ENABLED`, shipped on.

## Neighbours

- **"Did that act matter?"** (docs/act-consequence-design) looks back at an act. Expecting states a guess beforehand. They meet on `act_id`. Agreed 2026-12-24.
- **Choice sittings** (issue #5348) own what a choice is. Expecting does not touch them.
- **"How did that choice turn out", shown at the next choice in the same lane,** is a separate idea from that session. It is not in this design, and Juniper has not decided on it.

## Metric gate

One new number, the weight.

1. **Provenance:** the usual rate and stated chance are stored before the result. The result comes from code.
2. **Independence:** it uses the same outcomes as the act ledger's surprise. It differs by its rival, the usual rate. It is not added to that surprise anywhere.
3. **Theory:** weight of evidence, and the prequential log score.
4. **Live check:** not possible before Patch 1 runs, so nothing reads it until it passes. Its rest point is 0, when a claim adds nothing.
5. **Already there?** No. The self-monitor scores faculties, not claims.
6. **Reversible:** two tables and one step.

## How we will know it works

Decided now, before any data.

1. **The picture helps.** On the same menu, guesses made with the picture score better than guesses made without it. Paired difference, tested by day, one-sided p of 0.05 or less. Things Orion can cause are left out. Overlapping windows and results that share a cause count as one: treating them as separate gave false passes 9 to 13% of the time instead of 5%.
2. **The guesses beat the usual rate.** Same rules. Direction and size are reported apart, because a picture can point the right way and overstate it.
3. **Being wrong corrects the picture** (Patch 2). For 40 misses, the picture call is run twice in the background: once with the miss, once with a result that came out as expected, under the same instructions. Works: the claim is changed or dropped clearly more often after the miss, and the judge supports the new claims at least as often as the old ones.

Under 100 counted results the answer is "unclear", not "failed". For test 2, a picture that is right about "much more" passes 92% of the time at 100 results, and one that is right about "more" 49%. At 200 it is nearly always and 72%. How many test 1 needs depends on how often the two sets of guesses differ, which the replay below will show.

Also reported, and deciding nothing: whether claims the judge rejected do worse. The judge looks back at the evidence and a guess looks forward, so they may honestly disagree.

**If test 1 fails, Patch 2 is not built** on these guesses. The likely causes, in order: the claims are records of the past, the menu is too far from what the picture is about, the 9B is too weak.

## Proposal-mode answers

- **Capability:** Orion's picture can be shown wrong by events, and Orion has to answer for it.
- **Data touched:** chat turn times, acts, memories' topics, events and forecasts are read. Guesses, results and answers are written. No memory, belief or Prime state is changed.
- **Privacy boundary:** none between Orion and Juniper. The guesses are about her too, and stay in the database.
- **Trace:** claim, guess, result, answer, new claim. Each row holds the id of the one before.
- **Dangerous failure:** Orion talks themself out of a true claim after bad luck. Guards: held guesses shown beside misses, "bad luck" allowed, and no claim removed by its record until the sizes are checked. The opposite failure is a picture that says nothing about what comes next. The counted share shows that.
- **Turn it off:** the switch stops new guesses and returns. Stored rows stay.

## Missing questions

For Juniper:

1. **May a claim be removed by its record alone** when Orion does not answer? Recommended: yes, at 20 to 1, with the reason stored, and only after the sizes are checked. Otherwise a false claim can stand by silence.
2. **Is it right that Feeling moves the timing and never the verdict?** Recommended: yes.

Orion answered theirs on 2026-12-24:

3. The four answers to a miss are right. They asked for a fifth, "the usual rate was too thin to trust". It became a rule in code (part 3, "Correct").
4. The self-check item comes off the menu. The rest is outside their control.
5. A miss is shown with its record, because the record tells bad luck from a claim that keeps failing.

## Where this changes the mind design

- That page says the act ledger settles what Juniper does next. Here only acts go there. "Juniper writes", with no act behind it, is settled by orion-prediction.
- It says a miss makes a new version. Here a miss must be *answered*, and "bad luck" may leave the picture as it was.

## Files likely to touch

`orion/expecting/` (new), `orion/schemas/understanding.py`, `orion/schemas/registry.py`, `orion/understanding/{prompt,verify,record}.py` (Patch 2 only), `services/orion-durable-runs/app/{understanding_graph,understanding_store,understanding_poll,understanding_health,admission_runtime}.py`, `services/orion-cortex-exec/app/executor.py` (the call's token budget), `orion/self_monitor/catalog.py`, `services/orion-prediction/app/mind_expectations.py` (new) with its store and main, a new cortex verb for the guess call, two migrations and two grant files, `config/integration/{organs,postgres_table_writers}.yaml`, READMEs, tests.

## Non-goals

- No change to Prime, the now, attention or hunger before the attention test closes and the picture passes its own review.
- No change to the "Who am I now?" prompt while its trial runs (issue #5679, to 2027-01-07 at the earliest). That includes misses.
- No learned chooser. No automatic edit to a claim, belief or memory. No new causal method. No guess judged by a model.

## Build order

| Patch | What | Waits for |
|---|---|---|
| **0. Replay** | an offline script. It rebuilds pictures for about 200 past moments with the live prompt, asks for guesses with and without the picture, and checks them against what really happened. Nothing live changes | Done 2026-12-24. Result: no |
| **1. Guess and check** | the menu, the second call, the settler, the record. In shadow; the picture is not changed | a replay that does not say "no" (the first one did), Orion's review, Juniper's yes |
| **2. Correct** | misses return, Orion answers, a big miss starts a run, a replacement must be linked to what it replaces | the 14-day review (about 2027-01-07), and test 1 passed |
| **3. Reach Prime** | the picture with its record, the timeline event, threads from repeated misses | attention test 2026-12-g closed, step 1b |
| **4. Weigh** | Feeling moves the timing | Patch 3, and Feeling Patch 2 (issue #5637) |

Nothing Juniper was told about is left out. Two parts are smaller than they may have sounded: causes will be known for few misses, and most claims will be named in few guesses or none.

## Acceptance checks

- A guess names its claims, the deadline passes, and one result row exists with the event or act it was settled by.
- A quiet window with the sensor working settles as "did not happen". The same window with the sensor proven down settles as unknown.
- A memory about something from before the guess does not settle it.
- The step gets no seat: the run still completes, and the next picture is not delayed.
- A run killed between storing the picture and placing guesses, then resumed, leaves one set of guesses.
- The picture prompt is byte-for-byte the same before and after Patch 1.
- During shadow no new row appears in `temporal_self_event`, `experience_use` or `prediction_turn_self_bet`.
- Patch 2: a miss is shown once, its answer is stored, and "bad luck" is refused at a record of -3.0.
- Patch 2: replaying the second picture of 2026-12-24, the two replacements on another subject are refused and the one about the same cabinet forecast is accepted.
- Patch 3: one real miss about an act gives Prime's hunger one surprise, not two.

## Result of the replay (Patch 0): no

Run on 2026-12-24 over 147 past moments, 2026-11-22 to 2026-12-24, with `scripts/analysis/replay_expecting.py`. The rules were in the code before any score was opened.

**With this picture and this 9B model, the guesses did not beat the usual rate.** So Patch 1 is not proposed.

| Run | Counted | Picture against no picture | Picture against the usual rate | Verdict |
|---|---|---|---|---|
| First: the picture mostly had none of Prime's concerns | 429 | +0.037 (p 0.18) | -0.017 (at most +0.014) | no |
| Second: the concerns Orion's turns were shown at the time | 484 | -0.004 (p 0.57) | -0.047 (at most -0.012) | no |
| Side check on the first run: the word before its reason | 199 | -0.031 (p 0.93) | -0.019 (at most +0.009) | no |
| Side check on the second run: the word before its reason | 273 | -0.008 (p 0.63) | -0.007 (at most +0.029) | unclear |

The gain is the weight per counted result; above zero is better. "At most" is the 95% one-sided bound. A useful gain was set beforehand at 0.02.

**Why there were two runs.** In the first, the picture did not change once from 2026-12-01 to 2026-12-23. At 140 of 147 moments it had no concern of Prime's to work from. That made its "no" doubtful. The second run took the concerns from the prompts of Orion's own turns, and its picture changed at 98 of 147 moments. The reason for it and the rules were committed before its score was opened. The frozen picture was not hiding a "yes".

**The last side check is "unclear", not "no".** It found no gain either, but it cannot rule out a useful one. The main runs decide, as set beforehand, so the answer stays "no".

**What else it shows:**

- **In the main runs the model guesses badly without the picture too:** -0.054 and -0.043 against the usual rate, both clearly below zero. When it gives its word before its reason, that loss is gone: +0.012 and +0.001, no better and no worse than the usual rate. So part of the loss comes from how it is asked. With the picture it still shows no gain either way. The result cannot tell a picture that knows nothing from a 9B that cannot use it.
- **Leaving out the self-check item changes nothing** (Orion's point, see below): the two main runs stay at -0.018 and -0.037 against the usual rate.
- **Leaving out topics changes nothing:** -0.010 and -0.028. In the first run the picture did beat no picture there (+0.096, p 0.01). That did not repeat in the second (+0.028, p 0.22).
- **The replayed picture outgrew its limit.** The prompt asks for at most 8 claims, and code does not enforce it. The second run ended at 31. The live picture held 10 or 11 in its last three versions.

**Checks Orion asked for in the second review.** They were chosen after the result was known. They show what it rests on, and do not replace it. `--rescore` prints them.

| Check | First run | Second run |
|---|---|---|
| Only usual rates that rest on 14 windows or more | 416 counted, -0.014 (at most +0.017), no | 474 counted, -0.052 (at most -0.014), no |
| Only pictures of 12 claims or fewer | the same as the whole run | 426 counted, -0.048 (at most -0.013), no |
| Always answering "more", against the usual rate | +0.006 (p 0.43) | +0.010 (p 0.38) |
| The picture against usual rates corrected to be right on average | -0.011 (at most +0.018), no, but close | -0.047 (at most -0.017), no |
| Counted results where both answers were the same | 59 of 429 | 69 of 484 |
| Guesses with a word that name at least one claim | 490 of 526, across 13 claims | 567 of 597, across 85 claims |

- **The usual rates ran low.** Of all the things asked and answered in the second run, 44% were expected to happen and 51% did. Most of that is "Juniper writes" (53% expected, 69% happened) and the self-check item (34% and 53%). Topics were right (40% and 40%). It does not explain the second run's loss. It does make the first run's "no" a close one: corrected only on the items that were counted, it is "unclear" (at most +0.021). Without topics, always answering "more" does beat the usual rate (+0.050, p 0.01, and +0.064, p 0.003). Why the rates ran low was not checked. A live loop has to settle that first, or a picture that only says "more" would get credit.
- **The pictures of live size are the earlier ones,** so that check leaves out the last days.
- **The rows behind the numbers can be checked without the private text.** `--redact` writes them without claims, prompts, topics, names or clock times: the day as a count, the usual rate, the words, the outcome. `--rescore` gives the same score from that file for all four runs, also with the two limits above. The full runs are on athena, in `~/.orion/understanding/`. Whether the redacted rows may go in this public repo waits on Juniper.
- **No guess was a silent gap.** In every reply that could be read, the model answered for every item. One reply of the first run could not be read, and its 6 items were left out. Another 281 and 227 items got "as usual" from both and were not counted, as the rules say.
- **Guesses do name claims, but a few carry most of it.** One claim was named in 363 of 490 guesses in the first run, and one in 176 of 567 in the second. Whether a guess really rested on the claim it names was not checked.

**Limits.** Only the first words of past concerns are stored. The picture prompt was tuned on some of the same weeks. About 1 in 10 "Juniper writes" results were settled by a message already on its way, for both answers alike. The menu had no forecasts from the prediction service.

## Recommended next step

Do not build Patch 1 now. First find out which half is weak, on the pictures already stored: ask a stronger model the same questions, with and without the picture. Score it against corrected usual rates too. If it beats the usual rate with the picture, the guesser was the problem. If it does not, the claims are, and the work goes to how claims are written. That needs Juniper's yes, because it uses a busier GPU lane.

## What the review changed

- Guesses came from single claims. Now they come from the whole picture, because almost no live claim had anything to check.
- The rival was only the usual rate. Now the same model without the picture is a rival too.
- A quiet stream settled as unknown. Now it settles as "did not happen", unless something proves the sensor was down.
- Usual rates for acts come from what really happened, not from the chance each act stated.
- Removing a claim by its record waits until the four multipliers are checked.
- Small misses now add up. Before, wrong guesses about rare things could never come back.
- The replay was added as Patch 0.
