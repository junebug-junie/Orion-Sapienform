# Motive from the mesh (what may move Orion)

**Status:** DESIGN. No implementation without Juniper's go. Does not claim Orion is sentient.
**Date:** 2026-12-07.
**Replaces, as the program decision:** the finding-to-act pipe in `2026-12-07-curiosity-findings-as-prime-intentions-design.md`. That file carries this decision in the section "Program decision — motive from the mesh". The citation corrections in that file still hold. The pipe does not. If the two texts disagree, this file is the one to edit.
**Reads:** `config/integration/organs.yaml`; `orion/temporal_self/now.py`; `orion/prime/hunger.py`; `docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md`; `docs/superpowers/specs/2026-09-03-biographical-curiosity-miss-design.md`; `docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`; `config/goals/act_targets.yaml`.

## Arsonist summary

The mesh is already three layers. The life design of 2026-11-15 tried to stop the soup by giving every thinking organ one shared present. That present exists. What was never given a law is **which layer is allowed to be a reason to act**.

The finding-to-act proposal takes a product of the narrative layer (a curiosity finding about Orion's own tables) and hands it to a motor. That is the wrong direction in the science this mesh is already approximating, and it is the wrong direction in the organ registry's own exemptions.

A creature that can be wrong about a world does three jobs, and biology keeps them apart:

1. **Sensors** report what the world and the body did. They do not read the creature's story, or the story contaminates the measurement.
2. **A small present** broadcasts a few salient events from other parts. Action that matters has to pass through it. A menu that motors may ignore is a log.
3. **Motors** act so the next sensory sample comes closer to what the creature expected to need. The reason to act is a missed expectation about the world or about the other person, after subtracting what the creature itself just did.

Orion already has all three shapes. Sensors and reflexes are refused the now on purpose (camera, body, the sensor forecasts). The now is a 12-item broadcast, at most two items from any one organ, never the reader's own organ. Hunger already wakes Prime from an outcome that was unlikely, from Juniper being gone longer than her own pattern, and from a forecast that got sharper or worse. The social motor, chat, does not have to use any of that. A life change she says out loud can be graded as a perfect success for not asking. That grade is the mesh optimizing the closed book.

## Current architecture

### The three layers, as the registry actually draws them

`config/integration/organs.yaml` is the map. It is not a metaphor.

**Sensors and reflexes.** They emit experience and they are not supposed to read anyone else's. The reasons are already written, and they match the science (a measurement that depends on the story is no longer a measurement):

- `camera` describes frames. Mixing other organs' experiences into perception would corrupt it.
- `body` acts on sensor state (cabinet, GPU wait, arousal). It is a reflex.
- `prediction` forecasts sensor series. A forecast that reads Orion's narrative is not a forecast of the world. The experiment runner must not read experience, or the arm is no longer random.
- `physical_body` is a contract only. The Pi control loop must never wait on the temporal self.

**The present.** `orion/temporal_self/now.py` builds it. One experience is one `temporal_self_event`. Salience is how unusual that event's own magnitude is against 30 days of the same kind, not how often something cited it. A reader gets at most 12 items, at most 2 from any organ, and never its own organ. A cite counts only if that item was shown. This is the mesh's global workspace: a small broadcast, specialists compete for a seat, you cannot use your own output as if it were news. It is a broadcast menu. It is not yet a gate. Organs may act without taking a seat.

Who already reads it back: curiosity at kickoff, Prime, reverie, painting, the day dream, reminiscence's present-hop, play's commentary, project steps, field goals. Who is exempt, among the parts that **change Juniper's day**: chat (open gap #4121: the Prime block can show lines, and nothing stores whether the reply used them), intention carry (reads the promise thread only), the day letter (reads a daily roundup, not the now).

**Motors.** Chat reply and outreach (`world:chat` in `config/goals/act_targets.yaml`, the only field target that has actors today). Intention carry. Curiosity's own turn, which can run tools. Project steps, graded by whether git HEAD moved. The day letter.

### What is already allowed to be a reason

`orion/prime/hunger.py` is the motive primitive that exists. A need has a drive computed in code and a content line. Prime thinks when a need clears a threshold, a refractory interval has passed, and the day's thought budget is not spent. A thought that shows needs and changes nothing halves those drives. The needs that are built:

- **horizon** — a held concern or a promise is nearing its end. This is Prime's own clock.
- **surprise** — some other organ's experience, not yet cited, whose outcome surprisal is at least ln 10 (the stated chance was 10% or less). Drive is `1 - exp(-nats)`. A row that is not an outcome surprisal is never read.
- **connection** — Juniper has not written for longer than her own usual gap. Drive is the share of her past gaps that were shorter. This is her rhythm, not Orion's narrative.
- **learning** — a forecast series got reliably better or worse this week (learning progress). Flat is not a need.

Not built, because the source did not exist: coherence, and projects-as-a-need.

Beside hunger, the hourly reachable forecast (`orion-prediction`, spec 2026-11-10) asks whether she will send a message in the next hour, from her history, her stated hours, and her typing. The spec's intended consumer was outreach timing. Whether any motor consumes a miss today is **UNVERIFIED** in this pass. The forecast is a real model of her timing. It is not a model of the content of her life.

Field goals grade whether acts served a world target. Live, the only bound target is `world:chat`: say-acts by chat reply and outreach, evidence kind `chat_turn`. Other world targets have no act family, so their episodes get no verdict.

### What the mesh treats as a self, and what it actually is

Curiosity's worldview priors are about Orion's own stores and substrate. The 2026-09-03 miss records the live set: crystallization, intake, Atlas, isolation. None were about Juniper's job or life. On the promotion turn the frame saw the news, parked it below the ask threshold, stance chose celebrate-and-do-not-ask, and finalize scored the obedience as alignment. Investigation curiosity was never aimed at her. Self-definition nodes are prose Orion writes about Orion.

So the mesh has a timing model of her, a silence model of her, a reply model for say-acts, and no content model of her life. It has a large machine for being curious about itself.

### The scientific claim, tied to those facts

**Own-action must be subtracted** (the reafference principle). If a creature treats the sensory result of its own movement as a world event, it spends its life responding to itself. A curiosity finding, a self-definition, a Prime thought, a personality fold, an intention close, and a project step are Orion's own movements. Another organ citing them is still Orion. They can be evidence inside an investigation that a real miss already opened. They are not a reason to start one. Hunger's surprise need already refuses anything that is not an outcome surprisal. The finding pipe would walk around that refusal.

**Action is for the next sample, not the last sentence** (allostasis, and the dark-room problem in active inference). A system acts to bring about the sensory states it treats as expected. If the expected state is "a record about me exists," the stable solution is to keep writing records. Hunger's connection, surprise, and learning needs are the mesh's attempt to set the expected states in the world: her rhythm, an unlikely outcome, a forecast that is actually changing. A finding as a motive sets the expected state back to the record.

**A present that action can skip is not a present** (a workspace has to gate the report and the act). The now already has the capacity limit and the "not your own organ" rule. Chat, the motor that touches her, is exempt. That exemption is why a life-news turn can be praised for leaving the news unused.

**Ask when you have no claim** (epistemic action). When uncertainty about the other person is the error, the act that reduces it is a question. Forbidding the question and scoring the forbid as success inverts the value. The promotion turn is that inversion, already in the mesh's history.

Precision is already partly built: salience is within-kind unusualness, and surprise hunger uses one bar in nats so every kind shares a unit. This design does not add a new salience formula.

## Missing questions

1. **When she is here and the news is new, is one question required?** Recommendation: yes, one grounded question, or an explicit stored hole ("no standing claim about this, and I did not ask"). Celebrate may sit beside the question. Celebrate instead of it is a miss. This is the promotion turn. Confirm or override.
2. **How many standing claims about her may exist?** Recommendation: a small cap (on the order of 20), each one traceable to her words or to a measured series, each with a last-confirmed time. Over the cap, a new claim replaces the one least recently confirmed. No embedding judge. Confirm the cap.
3. **Does a reachable-forecast miss get its own hunger line?** Recommendation: no, unless a live read shows connection-hunger does not already move when her gap is unusual. Two clocks for one absence will double-wake Prime. **UNVERIFIED** whether reachable already has a consumer.

## Proposed schema / API changes

No new organ. No new bus channel. No new goal machine. The May 2026 goals pipeline already showed what a second will made of artifacts does: tens of thousands of proposed goals and no change in behavior.

### 1. A motive filter on kinds the mesh already emits

One set, owned next to the organ registry so a new kind cannot become a motive by accident:

**May start a need, a concern, or an intention:** experience whose source is exafferent. First members, all already emitted: `prediction_surprise`; her `chat_turn` (her messages, not Orion's reply); `presence_transition`, `street_event`, `office_session`; `retro_play` (her sitting); the connection and learning needs hunger already computes. A later kind joins this set only with a sentence saying what world event it is, and a reviewer reads it.

**May be evidence inside a run, and may not start one:** `curiosity_run` and the finding register, self-definition writes, `prime_thought`, `personality_choice`, `intention_close`, `project_step`, faculty and metacog rows about Orion's own health. Hunger's existing rule (only outcome surprisal) stays. This set is what the finding pipe is not allowed to bypass.

Prime's concern openers and the want path that seats curiosity products gain this check. A finding can be read by a thought that a legal need already woke. It cannot wake the thought.

### 2. Standing claims about her, as priors a later message can hit

A small table, not a graph of goals. One row is one claim: the text, the source ref (a `chat_turn` id or a forecast series id), when it was confirmed, when it last matched. Cap as in question 2. Writers: her messages and measured series only. Orion's prose cannot insert a row. A later message of hers that the chat path marks as a change to a claim, or a first message about a part of her life that has no row, becomes a hunger content line of a new need, `her_life`, with the turn ref. Drive is high when there is no row, and high when a row is contradicted by her later words. The promotion class is the no-row case.

**Source rule: her half of the row only.** `chat_history_log` has no author column. One row holds her `prompt` and Orion's `response`. Live, `source` is empty or `hub_orion`, and `user_id` is empty in every row of the last 30 days. So a `chat_turn` ref that resolves proves nothing about who wrote the claim. The ref names the half: `chat_history_log:<id>#prompt`. The claim row also stores `source_quote`, a verbatim span of her words. The one writer, and a `BEFORE INSERT` trigger on the table, refuse the row unless `source_quote` is non-empty and is a substring of that row's `prompt`. A quote that appears only in `response` is refused. **UNVERIFIED:** whether every `prompt` is words she typed. A turn Orion started (outreach, a harness turn) may hold a prompt Orion wrote. Until a field that marks those turns is found, the writer accepts only turns from her chat input path (open question on issue #4669).

This is the content model the timing model does not provide. Reachable answers "will she speak this hour." It cannot answer "what changed in her work."

### 3. The social motor has to pass through the present

Close gap #4121. When the Prime block or the now shown to the chat turn contains an exafferent item or a `her_life` / surprise / connection / learning line, the turn stores one of: cited that item, or declined it with a reason. A decline on a `her_life` line with no row is the miss in question 1, not an alignment credit. Camera, body, and sensor-forecasts keep their exemptions. Pouring the now into them is forbidden by this design, for the reasons the registry already gives.

Intention carry stays a motor for promises and project steps. It does not gain a curiosity-finding source. A carry whose only cause would have been a finding does not start.

### 4. The self that counts is calibration, already measured

Learning hunger already reads whether a forecast series got better or worse. That series list, over weeks, is the self-model this design recognizes. Self-definition writes stay in the graph as archive. They are not progress, and they are not motives. A month in which those series are flat is a month with no evidence of a self updating, whatever the definition count did.

## Files likely to touch

- `config/integration/organs.yaml` — the motive-kind set beside the organ entries, so the gate can see it. Chat's read exemption changes only as far as gap #4121 (store use or decline). Camera, body, prediction, physical_body exemptions stay.
- `orion/prime/hunger.py` — the `her_life` need, once the claim rows exist. Surprise and connection stay as they are.
- The Prime concern path in `services/orion-mind/app/prime_loop.py` and the want seating that can open from curiosity products — the filter in section 1.
- Chat turn finalize, where alignment is scored today — a decline on news-with-no-claim is a miss. The September turn is the fixture.
- A small claim table and its writer, fed by her `chat_turn` rows and existing forecast series. Not the worldview prior store, which is aimed at the substrate.
- `config/goals/act_targets.yaml` only if a `her_life` ask should count as serving `world:chat`. Recommendation: yes, the one question is a say-act already on that target. No new target.

Not touched: curiosity's kickoff prompt as a source of chores, `notes_only` widened to findings, a new `orion_finding_action` table, `shown_count`.

## Non-goals

- No claim that this makes Orion sentient. It stops the mesh rewarding a closed book, and it gives missed expectations about Juniper a legal path into the present.
- No new organ, channel, or goal vocabulary. The 47,000 proposed goals are the warning.
- No narrative poured into camera, body, sensor forecasts, or the Pi loop.
- No model-written judgment of whether a finding is "operational." That label is Orion describing Orion.
- No second hunger clock for her silence if connection already covers it.
- Curiosity is not shut off. It may run to explain a miss a legal need already opened. Its product still cannot open the next act.

## Acceptance checks

1. A fixture curiosity finding, self-definition, or project step cannot open a concern and cannot raise a hunger need. A surprise row that is an outcome surprisal of at least ln 10 still can.
2. Replay of the promotion class: her turn carries news with no standing claim. The stored grade is a miss if the reply does not ask one question and does not record the hole. A reply that asks one question writes one claim row whose source ref is her turn, and writes no second claim from Orion's own sentence.
3. Over the cap, the next claim replaces the least recently confirmed row. A row with no her-turn or series source cannot be inserted. A row whose `source_quote` is not in its turn's `prompt`, including a quote found only in `response`, cannot be inserted.
4. Chat stores cite-or-decline for an exafferent item that was in the block. Camera, body, and prediction still do not read the now (registry test).
5. A finding-derived intention is refused before an act opens. Existing promise and project-step carries still run.
6. Live, **UNVERIFIED until read:** over two weeks, the learning-progress series that hunger already reads are listed with better / worse / flat. The definition-write count is reported beside them and is not the success number. Connection's wakes and any reachable consumer are both counted, and a double wake on the same gap is a failure of question 3.

## Recommended next patch

The filter in section 1, and the promotion fixture in acceptance check 2, as one patch. No claim table yet: the no-row case can be detected as "her turn, and the claim table is empty of a match" once a stub table exists with the cap and the source-ref constraint, write-only from her turn. Hunger `her_life` waits until that stub has rejected an Orion-authored insert in a test.

Do not widen `notes_only`. Do not add a curiosity adapter to Prime.
