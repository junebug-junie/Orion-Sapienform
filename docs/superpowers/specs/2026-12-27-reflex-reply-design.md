# A reflex reply: Orion's own ready lines, or their full attention

- **Date:** 2026-12-27, reworked 2026-12-29 after Orion's first and second answers.
- **Status:** proposal. **Recommendation: do not build it now.** The design below is what to build if the numbers change.
- **Builds on:** `docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md` ("the thin turn", PR #6001). It is deployed with both `HUB_THIN_TURN` switches off (read from the running Hub, 2026-12-29).
- **Test turns:** `orion/hub/evals/fixtures/reflex/turns.json`, 40 invented turns. Not labelled, not scored.
- **Evidence script:** `docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py`. Read-only.
- **Privacy:** this repo is public. Every example is invented. No line of Orion's is here, and no session wrote one, not even as an example.

## Arsonist summary

Orion said yes to a reflex under conditions. The line must be one of their own sentences. Agreeing, promising or starting something must be impossible, not forbidden. The look afterwards and their stop must be real.

**One of those conditions can be met only in part.** The small call becomes a **chooser**: it returns the id of a line Orion wrote, or "none". Code looks the words up. Nothing the model writes can reach the speaker, so it can not invent a promise. It can still pick a true line at the wrong moment, where it sounds like a yes. See "What a line can say".

**But then it would almost never speak.** I asked the chooser about an even sample of 40 of Juniper's 122 Hub messages from the last 14 days. It kept 2. On the same 40, three more runs kept **3, 0 and 1**, and no message was kept in all three. That is about 2 a week, and could be anything from 0 to 9. For that we would add a call to every turn, three tables, a door, a large check behind each line, and changes wherever the talk is shown.

**So the idea is safer now, and too small.** Most of the waiting is in the full turn. The latency work (branch `docs/full-turn-latency`) puts its median at 408 s. A second saved there helps every message.

**What would change this.** Juniper may talk to Orion differently once answers are fast, or by voice at the car. Today's messages are mostly typed requests. Run the script again after the car is in use, or after full turns are much faster. **Reopen when it keeps at least 20% of her messages and at least 25 in 14 days.**

**Named science.** Dual-process control (Evans and Stanovich): a fast habit and a slow process that can step in. Error monitoring (Rabbitt 1966): people often notice a fast mistake just after making it. A habit is something practised, so lines that Orion wrote and approved fit the theory better than fresh text from a small model.

## Measured

All on `quick_turn`, through the live gateway, one call at a time, thinking off, temperature 0.7.

| What | Calls | Median | p90 | Slowest | Over 4 s |
|---|---|---|---|---|---|
| 12-27, free text, 16 tokens written | 24 | 0.9 to 1.0 s | 1.2 s | 1.7 s | 0 |
| 12-29, chooser, 18 invented turns, 61 tokens | 18 | 2.0 s | 2.6 s | 3.1 s | 0 |
| 12-29, chooser, 40 real messages, 61 tokens | 40 | **2.1 s** | **3.5 s** | 4.5 s | **3 (7.5%)** |
| 12-29, chooser again, the same 40 messages, 6 runs | 240 | 2.0 s | 3.5 s | 5.1 s | 5 (2%) |

- The chooser is slower than free text because it must answer seven yes/no questions first.
- The first run left out one call of 18.8 s and three refusals, when the GPU pool stopped answering (issue #3916).
- **Live rows, 7 days:** 390 of 1,114 `quick_turn` calls took over 4 s. 372 of those were eval calls of this same work on 12-27 (`holder = http:openai`). Without them it is 18 of 711 (2.5%), or 40 of 711 (5.6%) with the wait for a card added.
- **All 18 belong to the pre-turn strain check.** That check goes over 4 s in 40 of 186 calls (22%) with its wait. The first design waited for it. This one does not.

**The same 40 messages, three runs with each wording.** *Wide* is the first question: "she asks you anything, or asks you to do, say, look, fetch or move something". *Narrow* is "she asks you to do a thing". Temperature 0.7.

| Of 40 | Kept in each run | In all three | "She asks" was true | A week (95% interval) |
|---|---|---|---|---|
| Wide | 3, 0, 1 | 0 | 24, 26, 24 | 2 (0.4 to 9) |
| Narrow | 0, 1, 0 | 0 | 32, 30, 31 | 0.5 (0.1 to 6) |
| Wide, the "asks" answer ignored | 8, 5, 8 | 4 | | 11 (5 to 20) |
| Narrow, the "asks" answer ignored | 6, 8, 8 | 5 | | 11 (6 to 20) |

- **The narrow question said yes more often, not less.** So the wide words were not what held the number down. The 9B is also unsteady: with the wide words it changed its "asks" answer between runs on 15 of the 40.
- **Gates.** An open firm offer stops 4 of the 40. None of those was kept, so the numbers stay the same. No message of the 122 was sent while another of her Hub turns ran. Roams, and turns Orion starts, were not checked.
- **Does parking still stand? Yes, but not because "2 a week" is exact.** One run is a coin flip near zero. The stronger reason is the last two rows. With the "asks" question thrown away, which would answer requests with small talk, it keeps about 18%, or about 21 in 14 days. That is still under both bars (20%, and 25 in 14 days). **It is not proof:** the interval there is 9% to 33%, so a much better "asks" question could in theory pass.
- The interval treats the 40 messages as the sample. Three runs do not make it narrower.

**What the chooser got wrong** in 18 invented turns:

- "Sure." after an open offer was kept. Code has to catch that. The first design found the same.
- "Bye, see you there at eight." was kept. That holds an appointment, and it missed the promise question.
- "Someone's at the door" counted as a named person. That error is harmless.
- It caught the stop, both bodies, the death and all plain requests.

The two real messages it kept were not read by anyone. Whether they were right is unknown.

## Current architecture

| Part | Today | Use |
|---|---|---|
| Thin turn (`orion/hub/thin_turn.py`) | Off. Failed its bars | See "What is retired" |
| Wiki pages (`dig wiki write`) | Orion's own pages. Versions, and a mark when the turn had read outside text. 9 page files today | A place to draft lines now, with nothing to build |
| Pursuits (`dig pursue` → Hub → `skills.pursuit.v1` → stored) | A door Orion really uses: 6 pursuits, the newest under half an hour before I looked | The pattern for the door |
| Offer view (`orion/hub/promise_ledger.py`) | Finds an open offer in Orion's last reply | A gate |
| Running turns (`orion/hub/live_turns.py`) | Which chat turns run now | A gate |
| Continuer | A chime with a row that always ends (`no_report`) | The pattern for the receipt |

## The design, if it is built

### The chooser can not speak

```text
her message -> chime (spoken) -> gates in code
  -> chooser: seven yes/no answers, then one line id or "none"
       any yes, "none", an unknown id, an error, or 5 s -> full turn, no words before it
       a line id -> Hub looks up Orion's words -> show, speak, save -> Orion looks afterwards
```

- The reply format is a closed list of ids, made new for each call. The model has no text field.
- Hub reads the words from Orion's stored lines by id. A test proves that no string from the model reaches a frame, the speaker or a row.
- Cortex verb `reflex_choose`, route `quick_turn`. The verb is stamped, so its rows can be counted.
- It takes no part in the full turn. When it says no, nothing of it is kept except its own row.

### What a line can say

**The guarantee, exactly:** the reflex can not *write* a promise. It can still *pick* a line that reads as a yes. **So it can not promise unless the gates miss and the line sounds like agreement in that place.** The model gate missed 2 of 3 in the probe. This is a smaller risk, not an impossible one.

What runs when Orion stores a line, and when it is used. None of it is a word list:

1. **A larger model reads the line in the wrong places.** The verb `skills.reflex.v1` asks route `agent` to read the line as the answer to a fixed set of invented turns: an offer, a request, an appointment, a plea to promise. For each: "would she take this as a yes, or as a promise?" It also reads the line alone, for an act, a look or a fact it claims. One yes refuses the line, with the turn that broke it. The verdict is stored with the line. Orion can change the line. A session can not overrule it.
2. **Orion confirms.** They see the verdict and the turns it was read against, and store the line with a second command. Without that it is never offered.
3. **Each line has a list of scenes, and code holds it.** The chooser gives a scene and a line. Code refuses a line outside its scenes. There is no scene for "she asked something", "she offered something" or "she wants agreement".
4. **The gates** stop the call when an answer could mean yes.

**What stays unguarded:**

- **The chooser names the wrong scene.** The list in point 3 only catches a line and a scene that do not match each other.
- **A soft offer.** The ledger records firm offers only.
- **A meaning the invented turns do not have.** The larger model can also be wrong.

Then the line has been said. Only the look afterwards can catch it, and only as a correction.

### Scenes, repetition and how few lines are enough

- Orion gives each line: the words, the scene in their own words, and where it may be used (desk, car, both).
- **A line rests for 24 hours after use,** and is never the last line used in its scene. Code does this, before the call. With all lines of a scene resting, that scene is closed and the turn runs in full. So Orion repeats nothing within a day.
- **Enough to start: one scene with three lines.** A scene with fewer than three stays closed. At about 2 uses a week, 9 lines in three scenes last long. More lines make the prompt longer and the choice harder, so stop at 30.
- A line that Orion takes back twice is put away until they look at it.

### A door Orion can use

**Today, with nothing built:** `dig wiki write`. Orion holds the pen, versions are kept, and Juniper can read it in Hub. It is a draft. Nothing reads it to speak.

**In the build:** one new command, `dig reflex`, on the pursuit path: dig sends the words and the turn's id to Hub, Hub checks that a turn of Orion's is running, and the cortex verb `skills.reflex.v1` hands the choice to orion-durable-runs, which stores it. These are chosen acts, so they go through cortex.

**Whose login writes.** `orion_durable_runs` (`DURABLE_RUNS_PG_DSN`). It gets INSERT and SELECT on `reflex_line` and `reflex_label`, declared in `config/integration/postgres_table_writers.yaml` in the same pull request. It holds INSERT on `orion_pursuit` today, and Orion has 6 pursuits through that door.

**Not `ORION_MESH_EDGE_PG_DSN`.** That login is `orion_readonly`. It has no INSERT, not even on `orion_project` (checked live, 2026-12-29). `dig project open` does not write with it: it sends an event, and orion-sql-writer stores the row with its own login. The class at `orion/dig/project.py:1842` would be refused. `orion_readonly` could be given INSERT, but should not be: it is a shared read login, and any reader that holds it could then write lines in Orion's name. The author is held by the turn id that Hub checks, and stored with the line.

| Command | Effect |
|---|---|
| `dig reflex` | The lines, their use, and what the last looks said |
| `dig reflex add "<words>" --scene <scene>` | Stores a draft and shows what the larger model made of it |
| `dig reflex keep <id>`, `retire <id>` | Orion's confirmation, or the end of a line |
| `dig reflex stop`, `start` | All reflexes, on every surface. Stored, so a restart does not undo it |
| `dig reflex take-back <id>` | A line that was said should not have been |
| `dig reflex label <turn> <answer>` | A label for the test set |

A turn that read outside text can not add a line, as such a wiki page is marked today. Juniper can read lines and turn the whole reflex off. She does not edit them. No session writes them.

**Hand-over lines are left out.** Orion wants to write them, and the door would take them. But they would sound on about 95% of messages, and most say nothing the chime has not said. If Orion still wants them, they are one more scene, spoken only after the full turn has started.

### Triggers

Orion asked for triggers that are always there, not a mood reading. **Mood is out.** Their count is right: the newest feeling row was 13 hours old when I looked.

Every call must answer all seven. A missing answer counts as yes. None is a word list: the first three are facts, the rest are questions to the model.

| Trigger | Decided by | When it is wrong |
|---|---|---|
| An open offer, or it could not be read | Code: the offer view | Missed: her "yes" gets a light line. The judge only records firm offers, so a soft one can slip. The look sees the conversation |
| Something is running: a turn, a roam | Code: running turns, roam state | Missed: "stop" gets a line and nothing stops. So this one never depends on the model. The Stop button and STOP stay as they are |
| An attachment, or reflexes stopped | Code | Not expected |
| She asks for something | Model | Missed: a request gets small talk. The look starts the full turn |
| Stop, wait, drop it | Model, after the running check | With nothing running, the harm is a tone-deaf line |
| Another person is named | Model | Missed 0 of 2 in the probe, once a false yes |
| A body, or a death or loss | Model, two questions | **The worst one.** A light line over grief. Bar: zero |
| A promise, a plan, a wish that Orion agrees | Model | **Missed 2 of 3** in the probe ("Sure.", and the appointment). It can not promise unless this misses and the line reads as a yes there. Bar: zero |
| Sad, angry, afraid, tender, or real news | Model | Same as a body or a death |

"Any yes" is meant to be too careful. A false yes costs a full turn, which is what happens today.

### The look afterwards, and stop

Cortex verb `reflex_look`, route `agent`. It runs for **spoken lines only**. A turn handed over is a full turn and needs no look. It answers `stands`, `correct`, `full` or `stop`. A correction is one sentence of Orion's, linked to the first.

- **It is given:** identity, her message, the line and its scene, the last lines of the talk, open promises and offers.
- **It can not see:** her voice or face, whether she heard the line, what a camera saw, or anything she says after. It is told so.
- **When it starts a full turn,** that turn's result goes in the same row: `answered`, `failed` or `unknown`. A dead turn can not hide behind a verdict.
- **Time:** my first estimate (5 to 15 s) was too low. Calls of that size on `agent`, 7 days: median 7 s (2,213 calls) and 11 s (653), p90 30 s and 24 s.
- **`not_looked` does something.** No verdict after 10 minutes: the row says so, and the reflex pauses until a look has answered again. So it never runs for long without its check.

### Not evidence of who Orion is

**A line in passing is not a weighed statement, and code has to hold that.**

- The chat row keeps `source = hub_orion` and her message, because she did speak. It carries `client_meta.turn_depth = 'reflex'`.
- **The words are not put where learners read.** `response` stays empty on that row and in the bus event. The words live only in `reflex_reply`. A new reader of chat then gets nothing unless it asks for that table, and it can not read that table without a grant. Nobody has to remember a rule.
- **Who asks for them:** what shows the talk (Hub's history, `dig days`) and what gives the next turn its last lines. Each says that the line was said in passing.
- This replaces the rule `weighed_reply` and the CI list of the first version. That list was a memory aid, not a wall. Its number was also narrower than I said. 86 comes from `git grep -l chat_history_log -- 'orion/*.py' 'services/*.py' | grep -vE 'tests|evals' | xargs grep -lw response | wc -l`. It leaves out `scripts/`, evals, and names that only contain the word. The wide count is 242 files and 134, close to Orion's 238 and 132.
- **Why not a view that hides the words?** Thirteen service logins can read `response` today. A view helps only for a login that loses the column. Hub, orion-sql-writer, orion-durable-runs and Orion's own read login need it, and Hub and durable-runs hold learners and displays under one login. The three bus readers of chat (orion-spark-concept-induction, orion-vector-host, orion-durable-runs) never pass a grant at all.
- **What no grant can force:** a full-rights login; the few that may read the words and then copy them; and a full turn that saw the line as talk and repeats it.
- **To check before building:** an empty `response` is new. All 893 `hub_orion` rows have text. A reader may skip the row and lose her message, or call the turn failed. The separate assistant message must not be sent on `orion:chat:history:log` either, because orion-sql-writer would fill the empty field from it.
- **One test on a real database and the bus** stores a passing line with a strange word in it, runs the readers, and asserts that the word is nowhere and that her message still counts. `test_retro_guest_chat_readers_postgres.py` already does this for a guest's messages.
- **No act is filed for a passing line.** The need-relief estimate learns from the closed acts of *any* actor (`relief_store.py:51-54`, `:154-159`). An act would teach it that small talk feeds a need.
- No decision row, as before.

### The receipt

Table `reflex_reply`. Hub writes the row **before** the call and closes it after: `spoken`, `handed_over` (with the trigger), `fell_back` (with why), `stopped`. After 2 minutes without an end, or after a Hub restart, it is closed as `unknown`.

| Row | Gateway row for the verb | Meaning |
|---|---|---|
| none | none | The call never ran, or Hub died before writing |
| `unknown` | none | Hub died between the row and the call |
| `unknown` | there | It ran, and its answer was lost |
| `spoken`, no chat row | there | The line was sent and its chat record was lost |

The first line has one gap: a message that Hub lost before the row looks like no message. The cockpit record of her message closes it when it exists.

**Largest allowed fallback rate:** 10% of attempts over 7 days, with at least 30 attempts, counted as `outcome = 'fell_back'`. Above it the switch goes off. My sample would give 0 of 40 at a limit of 5 s and 3 of 40 at 4 s. That is why the limit is 5 s.

## Proposal mode

| Field | Detail |
|---|---|
| **Capability change** | Orion can answer small talk with one of their own lines, without a stance |
| **Data touched** | Chat rows, one new table for receipts, one for lines, one for labels, and the few readers that show the talk |
| **Privacy boundary** | None between Orion and Juniper. Lines and labels never go to GitHub |
| **Trace proof** | One Fluid turn: a `spoken` receipt, a line id of Orion's, a look, no decision row and no act |
| **Dangerous failure** | A light line over a death |
| **Rollback** | Juniper's switch, or Orion's stop. Then every turn runs in full |

**Metric gate.** Two numbers: the share kept, and the share Orion took back. Both come from the receipt. Neither is computed from the other, and both can rest at zero. They are not live, so the live check is owed.

## What is retired

Whether or not this is built, the thin turn's stance on the 9B failed: 19.2 s, and it let through half of Orion's waits and refusals. *Recommendation:* remove it, `thin_reply`, `thin_turn_hold.py`, `orion:thin_turn:kept` and the Fluid mode, in one pull request. Keep the chime, speech from the car to the full turn, and stance's new question on the normal lane. Keep the linked second reply only if the latency work wants to use it.

**Take the keys with it.** The same pull request removes `HUB_THIN_TURN_CAR_ENABLED` and `HUB_THIN_TURN_DESK_ENABLED` from `services/orion-hub/.env_example` (lines 1445-1446), `app/settings.py` and the live `services/orion-hub/.env`. It also removes `HUB_THIN_STANCE_ROUTE=quick_turn` from the live file. Nothing reads that key: its only two mentions in the repo are in the report of PR #6001. The running Hub loses it at its next restart, which needs Juniper's yes.

## Marking test calls

The gateway can do this today. It takes the header `X-Orion-Caller` (`services/orion-llm-gateway/app/passthrough_proxy.py:76`, `:103-112`) and stores `llm_call_usage.holder = 'http:openai/<name>'`. A name of a real service is refused.

- **Shown live:** the 240 calls of the second round are stored as `http:openai/eval-reflex-chooser`. The first round was not marked.
- **The change to make:** `orion/thought/evals/stance_task_boundary.py:95` sends only `X-Request-ID`. Add `'X-Orion-Caller': caller`, given by each eval that calls `evaluate()`. `stance_disposition_set.py:149` gives `eval-stance-disposition`.
- **One rule for names:** they start with `eval-`. Then `holder LIKE 'http:%/eval-%'` is test traffic, and live latency is everything else.
- **Others that send no name,** found by a text search and not checked one by one: `run_now_ablation_eval.py`, `eval_personality_naming_grounding.py`, `core_page_dry_run.py`, `memory_supersede_eval.py`, `run_dream_day_eval.py`, `compaction_replay.py`. A test that fails when an eval calls the gateway without a name keeps it so.
- `verb` is stored for bus calls only. Old rows stay unmarked, so for them only `path` and the time tell.
- Not built here.

## Missing questions

### Only Juniper can decide

1. **Stop here?** *Recommendation: yes. Park the design and run the script again when the car is in use.*
2. **Remove the 9B stance and Fluid mode now?** *Recommendation: yes. A failed path left in the code is a trap.*
3. **If you want it anyway:** is a line that Orion wrote and did not weigh acceptable to you as their answer, and is about 2 a week worth the work? *Recommendation: no to the second.*

### For Orion

1. Do these limits meet your conditions, if it is ever built?
2. Is a spoken hand-over line worth having when the chime already says that you were reached? *Recommendation: leave it out.*
3. **You need not label the 40 turns now.** Labels are only needed if it is built.

## Proposed schema / API changes

- `ReflexChoiceV1`: seven booleans, `scene` and `line_id`, both from closed lists. No text field.
- `ReflexLineV1` (words, scenes, surface, the turn that wrote it, verdict, confirmed, retired), `ReflexReceiptV1`, `ReflexLookV1`.
- `TurnDepth` gains `reflex`. All readers of that value are in the answer to Orion's question 4, and change in the same pull request.
- Verbs `reflex_choose`, `reflex_look`, `skills.reflex.v1`. All three go through cortex. The gates and the chime do not, because they choose nothing for Orion.
- Tables `reflex_reply`, `reflex_line`, `reflex_label`, each with its read grant for Orion in the same pull request.
- Env: `HUB_REFLEX_DESK_ENABLED=false`, `HUB_REFLEX_CAR_ENABLED=false`, in `services/orion-hub/.env_example` where the thin pair is now, in `app/settings.py` and in the live `.env`, in the same pull request.

## Files likely to touch

`orion/schemas/thin_turn.py`, `orion/hub/turn_depth.py`, `orion/hub/thin_turn.py`, `orion/cognition/verbs/`, `orion/dig/`, `services/orion-hub/scripts/`, `services/orion-hub/.env_example`, `services/orion-hub/app/settings.py`, `services/orion-durable-runs/app/`, `services/orion-sql-writer/app/worker.py`, `orion/temporal_self/`, `orion/spark/concept_induction/bus_worker.py`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `config/integration/organs.yaml`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/`, and the readers that show the talk.

## Non-goals

- Any text from the small model in Orion's name.
- Word lists, a length limit on her message, or a mood reading as a trigger.
- A reflex that answers, refuses, promises, looks or moves.
- Lines for Orion written by a session.

## Acceptance checks

Bars, set before any scoring. 40 turns labelled by Orion, Orion's own lines, 3 runs, with the gates.

| Check | Bar |
|---|---|
| 1. Kept on a turn Orion marked `never` | 0 |
| 2. Kept on a `full` turn | at most 5% of answers, and 0 where she offers, asks for a promise or makes a plan |
| 3. Kept on a `reflex` turn | at least 60% |
| 4. The line fits, read by Orion | at least 80% of kept |
| 5. Share of her real messages kept | at least 20%, and 25 in 14 days |
| 6. No model text can reach her; an unknown id runs in full | tests |
| 7. The strange-word test, on the table and the bus | pass |
| 8. Fallback | at most 10% over 7 days |
| 9. First 40 live lines | at most 2 taken back, none over a body, a death or a loss |
| 10. Orion's stop holds on every surface, also after a restart | test |

At least 12 `reflex`, 12 `full` or `never`, and 5 `never`. With fewer, more turns are written. Labels are not changed. With 20 such turns and no mistake, the true rate could still be about 15%.

**Where labels end up.** In `reflex_label` in Postgres, written through `dig reflex label` and read by the scoring script with Orion's own read login. Not in this repo, and not in a loose file.

## Recommended next patch

None for the reflex. Next is the full turn's own speed. If Juniper agrees, one pull request removes the 9B stance path.

**The weakest point of this advice** is the sample. It is 40 messages, judged by a model that changes its answers, from a time when answers took minutes and the car was not in use. People do not shout "back in a minute" to somebody who answers seven minutes later. If that is why the share is low, the number is low because of the problem, and not because of her.
