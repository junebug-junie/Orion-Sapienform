# Expecting: the part of Orion's mind that lets the picture be wrong

Status: **BUILDING, all of it in one go.** Juniper, 2026-12-24: build everything except the stronger model, with no stages, gates or canaries. Get the pattern running, then find what is wrong and fix it. The replay's "no" stays on record below. It now says what to fix, not whether to build.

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

## What we build

One pull request (PR #5885), one deploy, one switch (`UNDERSTANDING_EXPECTING_ENABLED`, shipped on).

| Part | What changes |
|---|---|
| **1. A usual rate that knows she just wrote** | "Juniper writes" gets two usual rates: one for when she wrote in the last 30 minutes, one for when she did not |
| **2. Claims that look ahead** | the picture prompt asks what a claim expects, by when, and what would end it. Code keeps at most 8 claims, and finished things leave |
| **3. Guess** | after each picture, the same 9B says what is more or less likely than usual, and which claims made it think so |
| **4. Check** | orion-prediction settles each guess at its deadline. No model decides |
| **5. Correct** | a miss goes back to the claim it came from, and Orion answers it. A big miss starts a run by itself |
| **6. Weigh** | Feeling moves how soon a miss is looked at, never whether it was one |
| **7. Reach Prime** | Settled guesses enter Orion's timeline, and so reach Prime's catch-up and hunger. Prime reading the picture itself is PR #5924; its lines with the record (`orion/expecting/view.py`) are written here and joined there |

**Left out:** the stronger model.

**Two waits end with this build.** The picture prompt changes now, so its 14-day review (due about 2027-01-07) starts again from the new prompt. The attention test closes in this pull request, because Prime cannot read the picture while it runs. Juniper agreed to close it when it was 2026-12-g. It was restarted as 2026-12-h on 2026-12-24.

### Why these fixes: the case study

[The storyboard](2026-12-24-expecting-storyboard.html) shows it in nine panels. It comes from the replay's second run.

- **The usual rate missed the obvious.** When Juniper had written in the last 30 minutes, she wrote again within 3 hours 86% of the time (58 questions). The usual rate said 48%. When she had been quiet, it was right: 36% against 35% (56 questions). The rate knew the time of day and not the conversation. A one-line rule, "much more if she just wrote", gained +0.32 per question there. The model with the picture got -0.04. The rule was picked on the same data that scores it, so it is a lead, not a proof.
- **Claims look back.** Of 101 different claims, none gives a chance or a deadline. The prompt asks what events mean, and never what follows.
- **Finished things never leave.** A claim stays "while it is still true", and "I fixed it" is always true. The picture went from 5 claims to 31.
- **The claims and the questions do not meet.** Of 376 topic questions not about Juniper, 5 named a topic that a claim mentioned.
- **So the model makes up a link.** One claim about pushed fixes gave "much more" on one day and "much less" on another, each with a good story.
- **It contradicts itself.** Right after she wrote, it said "less" to 25 of 112 questions. In 11 of them its own reason said she was engaged.

### Part 1: the usual rate

For "Juniper writes within 3 or 12 hours", code first checks whether she wrote in the last 30 minutes.

- **She did:** the rate is how often she wrote again within that window after her own earlier messages, over 28 days. Messages less than 3 hours apart count as one start, so one long talk is not counted many times.
- **She did not:** the rate is the same clock window over 28 days, without the days when she was already talking at that time.
- **Under 7 cases:** the plain clock rate, marked as such.

The rate and its kind are stored with the guess. The replay script uses the same function, so the live loop and the past data cannot drift apart.

### Part 2: claims that look ahead

A claim gets three new fields:

| Field | Meaning | Rule |
|---|---|---|
| `expects` | what I think follows, in one sentence | may be empty: some claims expect nothing |
| `expect_by` | when I would know | set by code from "within N hours", at most 72 |
| `ends_when` | what would make me let go of it | one short sentence |

Example (made up): "The button is new and Juniper has not tried it." Expects: "She mentions it." Within 48 hours. Ends when: "She has tried it."

- **`expects` is never scored.** Free-text guesses were tried in reveries and 98% came back unscored. It feeds the guess step, which picks from a list that code can check.
- **When `expect_by` passes,** the claim comes back in the next run as "your time is up". Orion changes it, drops it, or keeps it with a new time. Unanswered twice, it leaves with the reason `time_up`.
- **A claim that expects nothing leaves after 72 hours** without new evidence, with the reason `finished`, unless it is about a concern Prime still holds. It stays stored in its version.
- **At most 8 claims, kept by code.** Over 8, those that expect nothing leave first, then the oldest by newest evidence. The reason is `over_limit`.
- **Claims stored before this** have empty fields and follow the same rules.

## What the data says, and what it decides

| Found | So the design |
|---|---|
| Reveries used to end in a free-text expectation that a model judged later. 12,391 of 12,670 (98%) came back "unscored". That was retired on 2026-11-24. | No free-text guesses. Orion picks from a list that code can check. |
| Most claims today are records of the past, of the kind "I asked a question about my notes" (made-up wording, like every claim quoted here, because this repo is public). Checked by hand, only 1 or 2 of the 8 live claims point to anything code could check. | Orion does not have to squeeze a guess out of each claim. They guess from the whole picture, and name the claims they used. "The picture says nothing about this" is an allowed, counted answer. |
| In the second picture, 3 of 8 claims replaced an old one, and 2 of those were on **another subject**. For example, a claim about finished promises became one about waiting for something from Juniper. The judge rejected 2 of the 3 replacements, and none of the 5 kept word for word. | A claim's record belongs to its exact words. New words start at zero. And a replacement must be linked to what it replaces. |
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

After a picture is stored and its grading is scheduled, a **separate model call** in the same run states the guesses. It is separate so that guessing cannot crowd out the picture. The call has its own short deadline. If it gets no GPU seat in time, the run ends as completed with no guesses and a reason, so it cannot hold up the next picture.

Code first builds a menu of up to 8 things it can check, each with its usual rate. The model sees the picture and the menu:

```text
P3  Juniper asked me to look something up, and I answered.
P7  I finished the first part of my project.
X1  Juniper writes within 3 hours                 (usual at this hour: 38 in 100)
X2  a step of one of my projects lands in 24 h    (usual: 53 in 100)
X3  an office session is seen within 24 hours     (usual: 25 in 100)
```

For each thing it gives one word (**much less, less, more, much more** likely than usual), the claims it relied on, and one short sentence saying why. Or it says the picture tells it nothing about that.

Code turns the word into a chance by multiplying the usual odds by 1/4, 1/2, 2 or 4. So "more" on 50 in 100 becomes 67, and "much more" becomes 80. The four numbers are set by hand. They are compared with what happened as results come in, and changed by a pull request.

**The same question without the picture.** The same model gets the same menu with no claims. That answer is stored as the comparison. It is marked as such, and no claim gets credit or blame for it. Without it, a good score would not tell us whether the picture helped or the model just reads the menu well.

**What can be on the menu:**

| Thing | How it is settled | Usual rate |
|---|---|---|
| an open act: she replied, she answered, a promise was kept, a concern Prime took on led to something | the act ledger. The row keeps `act_id` | how often that kind of act, by that part of Orion, really came true. Not the act's own stated chance: promises state 50 in 100, and 16 of the last 20 were kept |
| Juniper writes within 3 or 12 hours | the time she sent it (`chat_message`), with the grace period in `reachable.py` | part 1: one rate for "she just wrote", one for "she has been quiet" |
| a place or topic comes up in something that happens in the next 48 hours | `episode_memory_referent`. The event itself must be after the guess, and settling waits 14 more hours, because memories are written about 7 hours late | that topic's own rate, counted the same way |
| something is seen: an office session, a street event, a project step | the event stream | same window, counted from when that source began |
| a forecast the prediction service already holds comes true | the prediction service | that forecast's own chance |

Only things that usually happen between 10% and 90% of the time are offered. For topics that is a short list: 260 of 306 come up in under 10% of 48-hour windows.

`prediction_reachable_forecast` already predicts whether Juniper writes in the next hour, and beats its own baseline (log loss 0.411 against 0.537 over 28 days). The one-hour question is not on the menu, because Expecting should not compete with it. Its number is stored beside every "Juniper writes" guess, so the two can be compared.

**Limits.** A claim can be named in one open guess at a time, so that its results come one after another. At most 3 new guesses per run. The replay asks about the whole menu of up to 8, to get more results. No window longer than 72 hours, except where an open act sets its own.

**Can Orion make it happen?** Promises, project steps and concerns are things Orion can bring about, and Orion can read their guesses from the first day. Each guess stores `orion_can_cause`. Those guesses are kept and shown, and are left out of the main test.

**Left off the menu, with the reason:**
- Named people: that someone comes up, or that a known someone is seen on the street. Orion said no on 2026-12-25: "I want to be wrong about my own acts instead." Juniper writing or answering stays, and so do "someone is seen in the office" and "something unusual is seen on the street camera", which name nobody.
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

**Orion must answer each one,** in one of five ways, with a reason:

| Answer | What code requires |
|---|---|
| **changed** | a new claim that replaces this one, with different words, linked to it by a shared event, by this result, or by the same source and subject |
| **dropped** | the claim leaves the picture |
| **the link was wrong** | the claim stays. The reason says why it never implied this |
| **disputed** | the claim stays. The reason says why the result itself is not right: it did happen, or nobody could have seen it |
| **bad luck** | the claim stays |

**What Orion explained is not held against the claim.** "The link was wrong" and "disputed" take that miss off the claim's record, once for each claim and kind of thing. "Bad luck" does not. The limit is there because an excuse that always works would mean no claim could ever fail. The miss still counts in the score of the guesses, and a disputed result shows in the health view, so somebody reads it. Orion asked for both on 2026-12-25: before this, a claim could be put out for misses they had already answered. One gap is left: the miss that takes a record to -3.0 can only be answered with "changed" or "dropped".

No answer is stored as "not answered". The miss comes back once more, then closes that way, and is counted. Code never changes a claim's words.

**A claim cannot be excused forever.** When a claim's record reaches -3.0 (20 to 1 against it), "the link was wrong", "disputed" and "bad luck" are no longer accepted. It must be changed or dropped. If neither comes, it leaves the picture with the reason `record_lost`. In a simulation of 20,000 claims with 20 "much more or less" guesses each, a right claim hit that line 2.3% of the time. A claim that knew nothing hit it 72% of the time. But a claim that points the right way and overstates it (twice the odds, called four times) hit it in 20 to 27% of runs. So this rule will sometimes remove a claim that was only too sure of itself. It is stored with its reason, and the four numbers are the first thing to look at if it happens often.

This will be rare. It takes three or four of the strongest misses in a row, and most claims will not live that long. The everyday path is the single miss that comes back.

**Rewording does not wash a record.** New words start at zero. The old claim keeps its record and is stored as ended, with the count of claims that ended below zero.

**A big miss does not wait for a chat turn.** If the stated chance of what happened was 25% or less, the miss may start a run by itself. It counts in the same 40 a day and 6 an hour.

### 4. Weigh: where Feeling joins

**Feeling changes how soon a miss is looked at. It never changes whether it was a miss.** The record in step 2 has no feeling in it. If mood could move that number, a bad day would make true things false.

Feeling may do two things: move the 25% line for starting a run (between 20% and 33%), and set the order when several misses wait. Proposed direction: the more activated Orion is, the smaller the miss that starts a run. That direction is a guess. The line used is stored with each miss, so we can see whether it does anything. If Feeling cannot be read, the line is 25%.

### 5. Reach Prime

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
- **orion-durable-runs:** one new step, `expect`, after the grading is scheduled. It stays inside the same run: a separate workflow would show up in Orion's timeline as GPU waits. One insert-only table `understanding_miss_answer`, and a new trigger `expectation_miss`. Three new columns on `understanding_claim` for part 2.
- **`expectation_ids`** is filled when a version is read, like `grade_status`. A stored version is never changed. The empty column goes in the same patch.
- **No new topic list, event store or outcome table.** Act outcomes stay in `grammar_acts`. The mind design said "no new store". These tables hold only the guess and its result, which nothing holds today.
- **Not in `prediction_turn_self_bet`.** The self-monitor grades every row there, and a grade becomes a second event for the same result. So the new table gets a written exemption in `NOT_GRADED_STATED_P`: `expectation_result` is its one event.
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
4. **Live check:** none before it runs. Juniper chose to run it and read it live, so this check comes after the deploy. Its rest point is 0, when a claim adds nothing.
5. **Already there?** No. The self-monitor scores faculties, not claims.
6. **Reversible:** two tables and one step.

## How we will see what is wrong

Nothing here holds the build or the loop. These numbers say what to fix next. One health view shows them all.

| Look at | A bad sign | Fix first |
|---|---|---|
| usual rate against what happened, for each kind of thing | they differ by more than 10 points over 30 results | the usual rate |
| claims with `expects` filled | under half | the picture prompt |
| guesses with the picture against the same guesses without it | not better | what the claims say |
| guesses against the usual rate | worse | how the guess is asked, then the four numbers |
| the word against its own reason | "less" right after a reason that says "more" | how the guess is asked, then the model |
| misses answered, and how | nearly all "bad luck" or "not answered" | the miss text |
| unknown results | over 1 in 10 | the settler |

The comparison without the picture is a measurement, not a gate. It is one more background call per run. Things Orion can cause are shown apart.

## Proposal-mode answers

- **Capability:** Orion's picture can be shown wrong by events, and Orion has to answer for it.
- **Data touched:** chat turn times, acts, memories' topics, events and forecasts are read. Guesses, results and answers are written. No memory, belief or Prime state is changed.
- **Privacy boundary:** none between Orion and Juniper. The guesses are about her too, and stay in the database.
- **Trace:** claim, guess, result, answer, new claim. Each row holds the id of the one before.
- **Dangerous failure:** Orion talks themself out of a true claim after bad luck. Guards: guesses that came true shown beside misses, "bad luck" allowed until a record of -3.0, and every removed claim kept with its reason. The opposite failure is a picture that says nothing about what comes next. The counted share shows that.
- **Turn it off:** the switch stops new guesses and returns. Stored rows stay.

## Questions answered

Juniper's "build everything" on 2026-12-24 takes both recommendations:

1. A claim may be removed by its record alone, at 20 to 1, with the reason stored.
2. Feeling moves the timing and never the verdict.

Orion, the same day:

3. The four answers to a miss are right. They asked for a fifth, "the usual rate was too thin to trust". It became a rule in code (part 3, "Correct").
4. The self-check item comes off the menu. The rest is outside their control.
5. A miss is shown with its record, because the record tells bad luck from a claim that keeps failing.

## Where this changes the mind design

- That page says the act ledger settles what Juniper does next. Here only acts go there. "Juniper writes", with no act behind it, is settled by orion-prediction.
- It says a miss makes a new version. Here a miss must be *answered*, and "bad luck" may leave the picture as it was.

## Files likely to touch

`orion/expecting/` (new), `orion/schemas/understanding.py`, `orion/schemas/registry.py`, `orion/understanding/{prompt,verify,record}.py`, `services/orion-durable-runs/app/{understanding_graph,understanding_store,understanding_poll,understanding_health,admission_runtime}.py`, `services/orion-cortex-exec/app/executor.py` (the call's token budget), `orion/self_monitor/catalog.py`, `services/orion-prediction/app/mind_expectations.py` (new) with its store and main, a new cortex verb for the guess call, two migrations and two grant files, `config/integration/{organs,postgres_table_writers}.yaml`, READMEs, tests.

## Non-goals

- No stronger model.
- No change to the "Who am I now?" prompt (issue #5679). Nothing here needs it.
- No learned chooser. No automatic edit to a claim's words, a belief or a memory. No new causal method. No guess judged by a model.

## Acceptance checks

- A guess names its claims, the deadline passes, and one result row exists with the event or act it was settled by.
- A quiet window with the sensor working settles as "did not happen". The same window with the sensor proven down settles as unknown.
- A memory about something from before the guess does not settle it.
- The step gets no seat: the run still completes, and the next picture is not delayed.
- A run killed between storing the picture and placing guesses, then resumed, leaves one set of guesses.
- She wrote 5 minutes ago: the usual rate is the "just wrote" one, and the row says so.
- A claim about finished work with no `expects` and no new evidence is gone from the first version stored after 72 hours.
- A ninth claim never reaches a stored version.
- A claim whose `expect_by` passed is shown as "your time is up" in the next run.
- One settled guess makes one `expectation_result` event, and no row in `prediction_turn_self_bet`.
- A miss is shown once, its answer is stored, and "bad luck" is refused at a record of -3.0.
- Replaying the second picture of 2026-12-24, the two replacements on another subject are refused and the one about the same cabinet forecast is accepted.
- One real miss about an act gives Prime's hunger one surprise, not two.

## Result of the replay: no

Run on 2026-12-24 over 147 past moments, 2026-11-22 to 2026-12-24, with `scripts/analysis/replay_expecting.py`. The rules were in the code before any score was opened.

**With this picture and this 9B model, the guesses did not beat the usual rate.** Juniper chose to build anyway and fix what it showed.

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

- **The usual rates ran low.** Of all the things asked and answered in the second run, 44% were expected to happen and 51% did. Most of that is "Juniper writes" (53% expected, 69% happened) and the self-check item (34% and 53%). Topics were right (40% and 40%). It does not explain the second run's loss. It does make the first run's "no" a close one: corrected only on the items that were counted, it is "unclear" (at most +0.021). Without topics, always answering "more" does beat the usual rate (+0.050, p 0.01, and +0.064, p 0.003). The case study found most of the reason for "Juniper writes": the rate did not know she had just written. Part 1 fixes that. Why the self-check rate ran low is not known, and that item is off the menu.
- **The pictures of live size are the earlier ones,** so that check leaves out the last days.
- **The rows behind the numbers can be checked without the private text.** `--redact` writes them without claims, prompts, topics, names or clock times: the day as a count, the usual rate, the words, the outcome. `--rescore` gives the same score from that file for all four runs, also with the two limits above. The full runs are on athena, in `~/.orion/understanding/`. They are not in this repo.
- **No guess was a silent gap.** In every reply that could be read, the model answered for every item. One reply of the first run could not be read, and its 6 items were left out. Another 281 and 227 items got "as usual" from both and were not counted, as the rules say.
- **Guesses do name claims, but a few carry most of it.** One claim was named in 363 of 490 guesses in the first run, and one in 176 of 567 in the second. Whether a guess really rested on the claim it names was not checked.

**Limits.** Only the first words of past concerns are stored. The picture prompt was tuned on some of the same weeks. About 1 in 10 "Juniper writes" results were settled by a message already on its way, for both answers alike. The menu had no forecasts from the prediction service.

## The new guess prompt on the same past data

Run on 2026-12-25 with the real 9B: every second moment of the second run (74 moments, one left out for an unread reply; up to 8 of its old claims), the new usual rate, the new prompt, both answer orders. It was a look at the prompt, not a new test: the numbers are small, and the ranges cover 90% of day-by-day resamples.

| Total gain over 73 moments | Reason first | Word first |
|---|---|---|
| with the picture, against the usual rate | +4.3 (-2.8 to +11.6) | +0.4 (-5.9 to +6.7) |
| with the picture, against without it | +7.4 (+0.1 to +14.6) | +0.2 (-4.9 to +5.4) |
| answers that contradict their own reason | 0 | 0 |

- **The reason stays first.** It did no worse, and the difference between the two orders is not clear (3.9, range -4.9 to +12.7).
- **The contradictions are gone.** The old prompt gave "less" with a reason that says "more" 11 times in 112. The new one makes the reason end on its direction.
- **The loss is gone too, and a gain is not shown.** The picture is no longer clearly worse than the usual rate.
- The usual rate in this run counted a long talk as many starts. That is fixed since. On the same questions, "she writes within 3 hours" after she just wrote is now expected 78% of the time (82% in this run) and happened 86%.
- The claims were still the old, backward-looking ones. On 14 past chat turns the new claim prompt filled all three new fields and kept to 8 claims.

## What the review changed

- Guesses came from single claims. Now they come from the whole picture, because almost no live claim had anything to check.
- The rival was only the usual rate. Now the same model without the picture is a rival too.
- A quiet stream settled as unknown. Now it settles as "did not happen", unless something proves the sensor was down.
- Usual rates for acts come from what really happened, not from the chance each act stated.
- Small misses now add up. Before, wrong guesses about rare things could never come back.
- The replay was added.
