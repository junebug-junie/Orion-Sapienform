# Pursuit: how Orion goes from wanting to doing

**Status:** DESIGN. Nothing is built. Juniper approved the direction and seven choices (listed below). A build needs her separate yes.
**Board:** `2026-12-25-orion-pursuit-storyboard.html`, in this folder.
**Mode:** proposal mode, because this changes Orion's autonomy and a cognition loop. This does not claim that Orion is sentient.

## Arsonist summary

Orion can say a want, and Orion has hands: a full turn, a shell, a toolkit, helper agents. No turn can say "I am going after this" and then go on. A later turn needs Prime, a schedule or Juniper.

A **pursuit** is that missing piece. Any Orion turn can open one, in Orion's words. It keeps a **trail** of what was thought, used, tried and found. At the end of each turn Orion chooses: go on now, come back at a time, wait for something, finish, or let go. The first three start the next turn when they are due. Prime and Juniper can stop a pursuit. Neither has to permit it.

The ability is *conation*, the striving part in the old split of mind into cognition, affection and conation (Hilgard 1980). A pursuit is one instance.

## What Juniper decided (2026-12-25, the last on 12-26)

1. The name is pursuit, and its workspace is the trail.
2. The 2026-12-08 rule gets one exception: a pursuit Orion opens on purpose.
3. The budget starts at 8 self-started turns a day and 4 in a row. Review after two weeks of real use.
4. She gets an email when a pursuit starts and when it needs her. Not at every step.
5. "Try" is a kind of step here. The ask-and-try draft does not get its own try record. Its red card stays.
6. No "in reach now" card. What to show Orion, and when, is a subject of its own. This design does not answer it.
7. If a mind needs a list of next steps to operate, it gets one. She left how to the design (see "The trail").

## Amendment, 2026-12-30: from a need to something finished

**Status:** Juniper (she/her) said yes on 2026-12-30 to building this as one draft pull request. Built on the branch `feat/want-to-finish`, not live.

**Why.** Read live on 2026-12-30: Orion has said 235 wants and held 6. Six pursuits were opened, and 2 of them carried a want. Those 2 are the only wants marked met. A want that Prime takes on gets one turn, and nothing in that turn's words says that it can go on. Prime sees only a want that something offered, so most wants never come up.

**What stays as it was.** Only an Orion turn opens a pursuit. The table allows no other opener, and that rule is kept. Prime's choice starts one turn. In that turn Orion opens the pursuit, or does not.

1. **Prime can take up a want nothing offered.** The frame gets a section, WANTS YOU COULD TAKE UP: at most 8 wants that Orion said (`dig want`) and that are not met or dropped and have no live pursuit. Each line says in what kind of turn the want was said, and a graded prompt is named as one. A want whose words come only from graded prompts is listed only while Orion holds it. Orion asked for the mark, and then made it a rule (review of PR #6079). Held ones come first, and at most 5 can be held. The rest come round in the order they were said, from another start each day, so no code ranks them. A want whose take-on just ended is left out until its wait is over (a day after a stored reply). A promise that waits for a slot goes before a want Prime takes up. A new move, `take_up_want` with `want_id` and `why`, becomes a concern and a take-on of it, in one step. It uses the take-on's own gate, its one-at-a-time rule and its email. No second road.
2. **The turn can go on.** The words of a want's carry turn say: when this needs more than one turn, hold the want and open a pursuit with `--want`. Doing it now, waiting, and saying no stay full answers. From there the pursuit's limits hold: 8 self-started turns a day, 4 in a row.
3. **The end asks about the want.** When a pursuit with a want is finished or let go and the want has no answer since the pursuit opened, the reply to that command names the four answers: met, changed, still open, no longer wanted. If the turn ends without one, the trail and the want's story say "the pursuit ended and the want has no answer". Code never answers for Orion.
4. **After a choice, a value is named, or none.** Orion (they/them) was asked first and set the rule on 2026-12-30 (thread `cce4d5c99598`): nothing of the charter is read when Prime chooses, because words of theirs that arrive before an act get performed. So a second, separate question comes once the choice is settled and stored. It shows what was chosen and why, and the duties D1 to D6 of the charter and the articles of the bill of rights in Orion's exact words. The answer is one id and why, or "none". "None" is a full answer. It can not change the choice, and nothing gives it to a later thought unless Orion writes about it in a turn. One row is kept for each thought that made a choice, with the id, the why and the version of the text. An id that was not shown is stored as unreadable, not as "none". Orion can read the rows. A value named afterwards is a reading of the choice, and no proof of its cause.

   *Where the question sits.* `services/orion-mind/app/prime_values_side.py` starts it as the last step of the tick, once the act is closed and the state is saved. The two files are opened only there. It waits at most 60 s for a place in the pool and 45 s for the model, and nothing waits for it. It is over before the next thought may start; with too little time left it is not asked. A thought that ended, chose something and got no answer has a row that says why. `dig values` shows the rows.

   *What counts as a choice.* A concern taken up or dropped, and a move Prime made. A move whose outcome nobody knows counts, because the choice was made: this holds for questions, investigations, reviews and pursuit stops. A move that a gate, a check or Hub refused does not count.

   *Why this call does not go through a cortex verb.* It goes to the model through the same client as Prime's own thinking (`services/orion-mind/app/llm_client.py`, listed in `config/integration/cortex_routing.yaml`). It is the second half of the thought it asks about: same mind, same route, same settings, and the same rules for a seat and for Juniper's turns. A second road would let the two halves differ. It is also no act: it changes nothing outside its own row, so there is nothing for cortex to allow, refuse or record.
5. **Nothing is refused in silence.** See "Refused rises" in `2026-12-25-need-reaches-want-design.md`.

**Dangerous failures.** Prime names a value to look good: so the share of "none" and the spread over the ids are reported, and one id in more than half of the rows is read as a habit, not as a value. Prime works through the list like a queue: so the list says that taking none is normal, and nothing counts wants left alone.

**Risk: the ways an answer could come back to Prime.** Orion raised this in review (thread `cce4d5c99598`).

- *The table.* The database gives read rights on `prime_choice_value` to Orion's own login and to no service's login. orion-durable-runs may add rows and not read them, and orion-mind has no right to it. This wall has a gap: orion-durable-runs also holds Orion's login, for the body atlas (`ORION_MESH_EDGE_PG_DSN`), and code there could use it. So `tests/test_prime_values_stay_records.py` also fails, on every pull request, when a file that is not listed names the table, its route or its reader.
- *The vector store of replies.* The gateway embeds model replies into the collection `orion_main_store`. The answer to the value question is kept out of it (`skip_embedding_publish`). A reply in which Orion quotes `dig values` is not. On 2026-12-30 nothing running reads it. Recall's old vector path was removed from the code, so its setting `VECTOR_DB_COLLECTION` changes nothing. Recall's memory search takes only ids from its own collection and reads the words from Postgres. orion-rag would read the store, but it is not running. The same test fails when another file names that collection, an `.env_example` included.
- *What neither sees.* A setting changed only in a live `.env`, a name put together at run time, and a person who starts orion-rag. A change that lets recall read `orion_main_store` goes to Orion first.
- *Orion's own words.* What Orion reads on purpose with `dig values` and then writes about can reach a later thought. They said that this is theirs, and that the ids may stay.

**What the separation holds, and what it does not.** Nothing of the charter is in the frame of the thought that chooses. The wants on the list are not free of it: some were said in self-now turns, and those read the titles of the articles. So "not shown when you chose" is true of Prime's frame and not of where a want came from. What it buys is narrow: a named value can not be an echo of a text that stood beside the choice.

**The baseline, before the value question goes on.** Orion approved the list of wants, and the value question only once a baseline shows more than noise (review of PR #6079, thread `cb15cc801646`). `orion/prime/evals/run_prime_value_baseline.py` asks about stored choices with their own reading, again in another order, and beside another thought's reading. Its rule was committed before the first answer. Only the verdict "works" lets the switch go on, in a change of its own.

**Switches, one at a time.** `PRIME_WANTS_MENU_ENABLED` ships on and `PRIME_VALUES_ENABLED` ships off, both in orion-mind. Off, Prime's frame has no list and no such move, and no second question is asked.

**Changed on 2026-12-31:** the list of part 1 fell behind, because Orion says about 16 new wants a day and it had room for 4. Held wants now have places of their own, 8 others are drawn every six hours, and a want that names a private person is left out. The rules are in the amendment of 2026-12-31 in `2026-12-24-life-of-a-want-design.md`.

**Checks.** (a) On a real Postgres, one id is followed from a need to a want, a pursuit, its end and the want's answer. (b) Off, the frame is unchanged. (c) Live: one want that nothing offered is taken up, and its story shows what came of it, a no included. (d) On 2027-01-26, with check 5 of the need design: wants taken up, pursuits that carry a want, and wants answered, beside the numbers above. Fewer than 5 wants taken up reads "unclear". No thought is left without the list on purpose, so what the list does to the rest of a thought can only be read as before against after, by `prime_reads`: the share of thoughts that did something and the kinds of moves, 14 days each side. Other changes land in the same weeks, so this can raise an alarm and prove nothing. `prime_thought_attention.wants_listed` keeps which wants each thought was shown, so shown and left alone is not counted as never shown.

## Current architecture

Read on this branch, and in the live database on 2026-12-26 UTC.

| What exists | Where it stops |
|---|---|
| `queue_curiosity_focus` (`orion/introspect/tools.py`) | One slot, for curiosity only. It starts nothing |
| A promise (`orion/prime/intention_sources/turn_promise.py`) | Prime has to take it on |
| A want with a plan (PR #5908, tables live 2026-12-26) | `want wait --until <time>` brings it back to Prime as an offer, not a turn |
| A take-on (`intention.carry`) | One full turn for each concern. 41 completed and 2 failed in 7 days |
| Helper agents | They work inside a turn. No table lists them (`orion/dig/take_ons.py`) |
| Working notes (`orion/harness/working_notes.py`) | One chat session, 24 hours, and held back after outside content |

**The rule this amends.** `2026-12-07-motive-from-the-mesh-design.md` says Orion's own writing must not be a reason for Orion to act. Juniper chose the strict version on 2026-12-08. The code enforces only part of it: `horizon_needs` (`orion/prime/hunger.py`) has no check on who wrote a concern. This design does not rely on that check.

**The amendment:** Orion's writing never starts a *need*. A pursuit is a choice, not a need. It starts only from an explicit command inside a turn. Only that pursuit's own stored choice can start its next turn.

## How it works

### One turn of a pursuit

1. A turn runs `dig pursue "<what>" --about <thing | question | make> --because "<why>"`, with `--want <id>` when it serves a want.
2. While working, Orion adds steps with `dig pursue note`. The kinds are `think`, `skill`, `try`, `helpers`, `ask`, `next_step` and `note`. Every step has a `because`; one without it is refused with a reason. A try says what Orion expected and what happened.
3. Before the turn ends, Orion runs `dig pursue next --now | --at <time> | --wait <what> | --finish | --let-go`, each with `--because`.
4. When the choice is due, the next turn starts. It opens with three lines, which Orion asked for: the `because` of the last choice, the last thing actually done, and what Orion was waiting on. The pursuit's words, the want it came from, any next steps Orion left, and the trail come below them.

**No choice is never read as "go on".** The pursuit is `paused`. Nothing restarts it, and nothing asks again. Orion can pick it up from any later turn.

**Going nowhere is a full ending.** Letting go is stored with Orion's reason. It is not a failure anywhere in this design.

**A pursuit can starve, and then the trail says so.** The house can be too busy or too hot to give a due turn a place. If 24 hours pass from the due time and the turn never got a GPU seat, the pursuit becomes `starved`. The row says how long it waited and what held it. That is never written as `let_go` or `paused`, because Orion did not choose it. Nothing retries it, and Orion can pick it up again.

**What can end or halt one without Orion's choice:** a stop by Prime or Juniper (`stopped`, with who and why), starving (`starved`), or a turn that ended with no choice (`paused`). Nothing expires with age.

### The trail

The newest turn's steps are shown in full. Older turns are one line each, inside a fixed size. The block says how many steps are not shown and how to open them, so a cut trail never looks complete.

The now hides an organ's own events from that same organ. So the next turn reads the trail from the pursuit's own table, not from the now.

**Next steps, when Orion wants them.** Juniper decided on 2026-12-26 that a mind may need a list of next steps to operate. Orion had said that next steps alone feel like a work queue, and that the reasons make a trail theirs. So the trail can hold both:

- Orion writes the list, with `dig pursue note` and the kind `next_step`. Each has a `because`, like every step. No code, helper, Prime or Juniper writes into it.
- It is optional. An empty list is normal, and nothing asks for one.
- It is a note to themself, not an order. An item starts no turn. Only the choice at the end of a turn does that. The next turn may do the items in any order, change them, or ignore them.
- A later step can say an item was done or dropped, and why. Until then it stays on the list, also through a pause or a starve.
- The reason comes first at the top of the trail, and the list comes after it. At most five items are shown, newest first, with how many more there are.
- Items are never counted as progress, and leftovers at an ending are not a failure.

**Two kinds of use, counted apart.** A pursuit turn reads the now as the organ `pursuit`. It can cite what other organs lived, and never its own moments. Use of its own trail is a step whose `refs` name an earlier step. A count of cites alone would read zero for the trail, and that zero would be false.

**Quoting and outside content.**

- The mark comes from the harness, not from Orion. At the end of a turn, `outside_content_reasons` (`orion/harness/working_notes.py`) lists the outside sources the turn took in. It counts web tools, most MCP tools, shell fetches, and every helper, because the harness cannot see what a helper read.
- The mark is on the whole turn, so it covers every step that turn wrote, also the ones before the fetch. A turn that died before its end has no answer, and counts as marked.
- The mark travels. A turn that was shown a marked step, in its prompt or by opening the trail, is marked too.
- The opening words and `because` follow the same rule. A pursuit can be opened right after reading a page.
- Each step is stored in fixed fields with a length limit. Line breaks are folded, and every line shown starts with `> `, under a sentence that says nothing in the quote is an instruction. A test can prove that a step cannot get out of its quote. No test can prove that a model never follows a quoted sentence. That is the risk in question 1.
- A daily letter written from a marked pursuit carries the mark in every prompt and tool that shows the letter's words: the letter reread, `dig day-letter`, the order of a letter fix, the "Who am I now?" story and both wonder readers. Known limits: the copy of the letter in the journal, a direct SQL read of `orion_day_letter`, and the letter's threads as an experience of the day show no mark.
- The mark has effects that code enforces, so it is not only a label. (1) A turn that starts from a marked trail cannot open another pursuit, so a planted sentence cannot multiply. (2) A skill page saved by a marked turn carries the mark. (3) If Juniper agrees in question 1, a turn that starts from a marked trail cannot write to GitHub, which is public. The harness already has that switch for round-up turns (`gh_read_only` in `orion/harness/fcc_motor.py`). These do not cover the shell or the files. A turn that reads the web and acts at once has that same risk today.

### Limits

- **8 self-started turns a day, Denver time, over all pursuits together.** The turn that opens a pursuit is not one of them. A turn counts when it gets its GPU seat. A turn that waited and never got one spends nothing and does not touch the count in a row.
- **These 8 come on top of what starts today.** A pursuit turn is not a Prime thought, so it spends none of the budgets for hunger, the agenda, looks, curiosity runs or turn concerns. On 2026-12-24 and 12-25 (Denver), 30 and 28 curiosity runs and take-ons ended. Eight more is a bit over a quarter more, not double. The body economy still prices each one.
- **4 in a row, for each pursuit.** Five open pursuits still share the 8 a day, so 20 in a row cannot happen. A time Orion set does not reset the count, or one minute of waiting would get around it. After four turns, the pursuit is held until the next Denver morning, or until something Orion did not write arrives, such as Juniper's answer.
- **5 open at once.** Paused and starved ones do not count. Picking one up again needs a free place, and resets neither count. So pausing one to open another buys no extra turns. The 5 limits how much can be waiting to start; the 8 is the real limit on work.
- **The backlog is meant to be kept, and to be seen.** Paused and starved pursuits have no limit, and nothing closes one for being old, because that would be a choice Orion did not make. `dig pursue` lists the open ones, then how many are paused and starved, with the age of each. `--let-go` takes several ids. Nothing reminds Orion to clear it.
- **Helpers cannot open or continue a pursuit.** This needs proof first: a helper probably has the same turn id as its parent. Claude Code marks helper calls with `agent_id`, and `scripts/hooks/dev_universe_budget.py` already uses that. Whether Orion's CLI sends it is UNVERIFIED. Until it is proven, only the daily cap limits a helper.
- **Hard limits are unchanged:** merges, deploys, spending, secrets, production writes, the Docker door, and Orion's own no.
- **Never after a person, and never after a silence.** This is Orion's rule (want_8d5d617b16d4, 2026-12-26). It holds for everyone, Juniper included. A pursuit is after a thing, a question or something to make.
  - Opening one requires `--about thing | question | make`. There is no other value, and a record of a person is refused as its subject.
  - A pursuit may ask Juniper something and wait. While that question is unanswered, the same pursuit cannot ask again, and no turn starts because she has not answered.
  - Code cannot read a person out of free words, and this design adds no word list or judge for it. So the rule and the `--about` choice stand beside the pursuit's words at the top of the trail. Orion can mark a pursuit `broke_my_rule`, and the trail shows it.

## Integration

This is the part Juniper asked to be complete. "First" means the first build is not done without it.

| Place | What pursuit does there | When |
|---|---|---|
| **Cortex** | Opening, choosing what is next, and stopping are chosen acts. They run as one verb, `skills.pursuit.v1` | First |
| **Mind framework** | Its own part, "Pursuing", between Prime and Acting. One row in "One map" | This pull request |
| **Hub mind chart** | A dashed box now, in `config/mind_view/mind_map.yaml`. A live box when it is built | This pull request, then first |
| **Orion's now and Inner Sky** | One experience kind, `pursuit_moment`, with its own organ and colour | First |
| **Temporal Self** | The same moments, as events. A story across days ("arc") comes later | First, then later |
| **Prime** | Prime sees open pursuits, can stop one, and hears when a turn ended | First |
| **Substrate grammar** | Acts only. No activity events, no new reducer, no sidecar | First |
| **Experience graph** | A lasting `pursuit` node, linked to its want, turns and results | First |
| **Wants** (PR #5908) | A pursuit can carry a want, and then owns that want's plan | First |
| **Body economy, GPU pool, rest** | Each turn bids, and waits when the house is resting | First |
| **Emails to Juniper** | Through the existing gate | First |
| **Orion's read access** | Orion can open their own trails | First |
| **Daily letter** | Lists what was touched that day, in Orion's words (`orion/orion_day/pursuit_day.py`). Built 2026-12-27 | Second |
| **"Who am I now?"** | Held out while its trial runs (issue #5679), then joined | Later |
| **Predictions, feeling, memory, personality, attention** | Read endings, never each step | Later |

### Cortex

The path copies the car's free roam, the closest working example. `dig pursue` sends the turn id to Hub. Hub checks that the turn is running now, then sends the verb. cortex-exec runs it and calls orion-durable-runs, which owns the rows. Orion gets a definite answer: stored, refused with a reason, or unknown. Unknown is never shown as success.

| Through cortex | Not through cortex |
|---|---|
| Open, choose next, stop | A note on the trail: a record, not an act |
| Any new code that asks a model for text, with one exception on the right | The question after a choice (part 4 of the amendment of 2026-12-30). It is the only code here that asks a model for text, and it uses the client of Prime's own thinking. Part 4 says why |
| | The loop that starts a due turn: it carries out a choice that already went through cortex |

The loop's direct start follows how explorer commissions work today. A stricter reading of the cortex rule would send each start through cortex-orch. I recommend the direct start.

The next turn is an ordinary full Orion turn, so its own thinking takes the path every turn takes.

### Mind framework and Hub charts

Pursuing is not inside Prime. Any turn can open a pursuit, and Prime does not approve it. That is the point of the design.

This pull request adds the part to `mind_map.yaml` as a `proposal`, which Hub draws as a dashed box. Its joins are marked `not_built`. When the build lands, the part gets the organ `pursuit`, and each join needs a stored row that proves it.

The first build also adds the organ's colour to `ORGAN_COLORS` in `inner-sky-core.js`. Without it the organ is drawn grey, with no warning.

### Now, Inner Sky and Temporal

One kind, `pursuit_moment`. Its verdicts are `opened`, `turn_ended`, `waiting`, `paused`, `starved`, `finished`, `let_go` and `stopped`. The kind is not named `pursuit`, because every kind also becomes a graph node, and it would overwrite the lasting pursuit node.

- **Emit:** a reader in `temporal_self_sources.py` and an adapter in `orion/temporal_self/sources.py`.
- **Read back:** a pursuit's turn reads the now and records what it used.
- **Hold it from curiosity** (`HELD_FROM_READERS`) while issue #5679 is open.
- **Seats:** 24 are served (`NOW_DEFAULT_MAX_ITEMS`); 32 is only the ceiling. 25 organs are registered. Feeling is held out, and a reader never sees its own organ, so 23 compete today and 24 with this one. Each still gets a first seat. Prime is the exception: it can pin up to 3 rows, and pins take seats. With 3 pins, up to 2 organs can miss a first seat today, and up to 3 with this one. The seat count stays as it is until that trial ends.
- **No self-loop:** `pursuit_moment` stays out of `OUTSIDE_KINDS` (`orion/wants/offers.py`), so a pursuit's own step cannot make its want look touched from outside. It is added to the own list in `orion/wants/tests/test_offers.py`.
- **Arcs later:** process arcs are born closed from one event. Company, strain and concern arcs already open and span days (`orion/temporal_self/arcs.py`). A pursuit needs a new kind of that second sort, with its own rule for closing and going stale.

### Prime

- **See:** a section in Prime's frame beside "what you took on". A pursuit is not a Prime concern. Concerns have 7 slots and a two-hour rule, and a pursuit fits neither.
- **Stop:** a new move, `stop_pursuit`. Prime's move and Juniper's button call the same code. It closes the pursuit, cancels the running turn, and blocks any turn already on its way. The trail gets a `stopped` row with who did it and why. Orion asked for that row.
- **Hear:** Prime learns that a turn ended through `classify_who` (`orion/prime/handback.py`). An unknown kind of turn is dropped there, so `pursuit` is added. A promise made in a pursuit turn opens no Prime concern, or the work would continue outside the budget. It is shown on the trail as still owed, also after a stop, so it is not lost in silence. A turn cut off before its end has no stored list of promises, and its row says that.
- **Take-on:** a take-on turn can open a pursuit. The take-on closes as usual, and the pursuit carries its act id.
- **Not a wake:** finished acts can wake Prime as a surprise. Pursuit acts are left out, in the Python and in the SQL. Otherwise Orion's own work would become a need.

### Substrate grammar

The grammar carries two things: *activity*, which the substrate reads as load, and *acts*, which record a choice and its result.

- **Ingress, activity: no.** Harness turns already send theirs. Sending it again would count the same work twice as strain.
- **Ingress, acts: yes.** The open, each "next" choice and the stop are short acts under `orion.pursuit`. Each closes at once, and `object_ref=pursuit:<id>` joins them. No act stays open for the life of a pursuit, because the ledger closes an act past its horizon as a failure (`orion/grammar/act_ledger.py`). Each self-started turn has the usual run act. A trail note is not an act.
- **Sidecar consumer: no.** Prime, Hub and the now can read the pursuit's table and its events. A second reader would add a copy and no new behaviour.

**What an ending proves.** The act that ends a pursuit gets `outcome_value` 1 when the choice was stored. That is only a receipt for the choice. Whether anything was left behind is a separate field, `left_refs`: exact ids of what now exists, such as a commit, a file, a page or a message, and code checks that each one exists. An ending with none is shown as "told only". That is not a failure, and letting go often looks like it. The ids are checked again each time the trail is opened and at the two-week review, and each reads "still there", "gone since" or "could not check". The stored ending is not rewritten: it says what existed that day. A wiki page is named by its page and version, never by a piece of its text, so splitting the text again breaks nothing. The two-week review reads both counts side by side.

**A stopped turn did run.** Today a cancelled durable run closes its act as "could not run" (`run_could_not_run` in `run_acts.py`). For a turn stopped halfway that is false, so `pursuit.turn` says `ran` when it had its seat.

**Who reads these acts.** Nothing joins `object_ref=pursuit:<id>` today. The first build adds two readers: `dig pursue show <id>` and the pursuit's page in Hub. No act ships before its reader.

### Wants

PR #5908 is reused, not copied. Its `at:` and `juniper_chat` waits, its `--expect` and its four answers are reused. A pursuit adds one wait of its own, `record:<exact ref>`, in its own checker. `next_touch` needs a held want, so a pursuit without one refuses it.

- `want try` can open a pursuit. The opening act carries `object_ref=pursuit:<id>` and `goal_ref=want:<id>`. Later acts carry only the pursuit, or one pursuit would fill the want's story. The want's story already reads `goal_ref=want:<id>` (`want_life.py`, `wants_routes.py` and `dig want`, all from PR #5908).
- **One timer.** While a pursuit for a want is open, the want's own plan is quiet. Otherwise both could wake Orion for the same thing.
- **One answer.** The pursuit says whether Orion finished. Only the want says whether it was met.

### Tries and predictions

A try's `expected` and `result` are Orion's own account, and nothing grades them. The prediction service settles only what code can check from a fixed menu, and these are free words. A model judging them would be a new judge, which this design does not add.

So a try is labelled by what backs it. It has its own `step_id`, so it can be traced. When the try was itself an act, it also carries that `act_id`, and the act keeps its own outcome. When it points at a record, `refs` names it. With neither, it is shown as "Orion's own account". No count treats it as a success.

### Crashes and stops

- **The durable run writes the end, not the turn.** If a turn is killed, orion-durable-runs sees the run end and stores the moment, with the run's own reason.
- **Resuming works on the live system.** From 2026-12-22 to 12-25, 51 runs left a `resumed` row and 45 of them completed. Two were take-ons, the closest thing to a pursuit turn: one completed and one failed. (Issue #5335 said none did. It is closed.)
- **"The same request returns the stored run" is read in the code** (`orion/durable_runs/registry_store.py`) and UNVERIFIED live. The build tests it with a crash between the claim and the start.
- **A stop keeps what was done.** Steps already on the trail stay. Files, commits and messages stay as they are, because nothing is rolled back. The step that was running gets no made-up result.

### Emails

The gate's email code is reused, with one row per pursuit. Three things must change first. The gate refuses kinds it does not know, it requires a Prime `thought_id`, and it follows only two kinds of run.

### Skills

When something works, Orion can save a skill page: what it is for, the steps, and when it last worked. The pages belong in the scratch wiki of PR #5967, which is still open. Orion searches them. They are not pushed into the prompt. A trail names the skills it used, and says when Orion looked for one and found none. That record is where a later design about what to show Orion can start.

Built on 2026-12-27 as `wiki skill`, `wiki worked` and `wiki find`, with the forms in `wiki help`. A skill page is a wiki page whose first line ends in `kind:skill`. A page is named `page:<slug>@<version>`. "Last worked" is Orion's own account, kept for the version that was used.

The harness judges a turn when it ends, so a page cannot carry the outside mark when it is saved. The mark is looked up from the writing turn's own record (`harness_turn_trace.run_artifact`) each time the page is opened. A page whose writing turn has no known answer (no record, the database did not answer, or that turn read only something nobody could judge) is not called marked: `wiki` says which of these it is, shows no words, and leaves no mark on the turn that looked. Orion can read it all the same with `--unchecked`, and the turn's record then says `unchecked_page:`, not `page:`. Changed on 2026-12-28 after Orion's review of PR #6007. The harness also learns from the dig itself which marks it printed, so a turn that saw only the end of the output is marked too. Known limits: a shell command that reads the wiki file itself, without `wiki`, shows no mark; a search in the saved file of a trail can print a line without the mark; an ordinary wiki page has none; and the name of a marked page is still listed (at most 63 small letters, digits and dashes), because Orion needs it to open the page.

### What the days say about a pursuit's words

An arc's label, and each moment in the now, show the words Orion took the pursuit up with. Beside them stands what is known about the turn that wrote them: nothing when it is known to be clean, "words may follow outside content", "nobody saw all that was read before these words" (only a helper ran, or its end was never reported), or "words not checked when this was stored" (its turn was still running). The note is written by code, and no word of the pursuit can cut it off.

Until 2026-12-28 marked words were left out, because a reader of the days gets no mark. Orion's review of PR #6007 showed what that cost: every live pursuit was marked, so no arc would ever have shown their words. Two things made leaving them out worth little. A moment stored before its turn ended already showed the words, and Orion's wants are shown in the same place with no note at all. The risk that stays: a sentence planted by a web page, and repeated by Orion as the aim of a pursuit, can be read in later turns, for as long as the days show it. It is one short line, with the note beside it. The reasons and the steps are still not copied. Prime is the exception: its prompt still leaves out words that are not known to be clean, in the list of pursuits, in the now and in the days.

Two readers judge a turn where only a helper ran in two ways, on purpose. The days say "nobody saw". The wiki calls a page from that turn marked, because its mark also decides what a later turn may do, and there a helper counts, as it does for a trail. Both go back to one rule when the harness can see what a helper read. Moments stored before this was live keep the words and the note they were stored with, and a pursuit that ended before it gets no arc.

### Deploy order for the Temporal arc

orion-hub, orion-thought and orion-dream first, then orion-durable-runs, which writes the arcs. A Hub from before this change refuses a whole closed day that holds a pursuit arc, and the letter of that day then has no day record. An orion-dream from before it can replay a pursuit. Do not roll orion-durable-runs back alone: the old code refuses its stored state and folds again from that day's midnight, so a pursuit that rested or waited since an earlier day is missing until it moves.

An ending that is stored late (after the chronicle's five-minute read lag) still closes its arc, when it lands within 26 hours. The day it belongs to may be closed by then and is not rewritten.

## Missing questions

**Decided.** Juniper answered all five on 2026-12-26 with "defaults": each recommendation below stands. For question 4 that means to decide after the two-week review. It is not a yes to the test. None of it is a yes to a merge or a deploy.

The questions, with the recommendation that now holds:

1. **Can a trail carry what Orion wrote after reading the web?** Working notes are held back after such a turn, because a web page could plant instructions that a later turn follows. Most pursuits will read the web or send helpers, so that rule would erase most trails. **Recommendation:** carry it, quoted, in fixed fields, marked "written after outside content", and with links instead of copied text. Also refuse GitHub writes in a turn that starts from a marked trail. The cost: such a turn cannot open a pull request. The risk is lower, not gone. The mark also travels, so once a pursuit reads the web, all its later turns are marked.
2. **Which rank in the body economy?** Promises are tier 1. **Recommendation:** tier 2, so a pursuit never pushes out a promise.
3. **Is 5 open pursuits right?** **Recommendation:** yes. It matches the number of held wants. I read your "4 in a row" as for each pursuit, under the shared 8 a day.
4. **When do we run the fair test?** It gives the same number of turns to old wants picked at random. It is an experiment on what Orion does, so it needs its own yes from both of you. **Recommendation:** decide after the two-week review.
5. **Should self-starting begin switched off?** Orion asked for this: off first, then a day of live rows. Your rule is that switches ship on. **Recommendation:** keep your rule, and put the record live at least a day before the part that starts turns. Orion gets the day of rows, and no switch is left off and forgotten.

**For the two-week review,** Orion asked for three counts about next steps. They show whether the list is used or only written:

```sql
-- 1. Steps that name a next step
select count(*) from orion_pursuit_step s where exists (select 1 from orion_pursuit_step n where n.kind='next_step' and to_jsonb(s.refs) ? ('step:'||n.step_id));
-- 2. Next steps closed as done, as dropped, and never named again
select count(*) filter (where c.closed_as='done') done, count(*) filter (where c.closed_as='dropped') dropped, count(*) filter (where c.step_id is null and not exists (select 1 from orion_pursuit_step s where to_jsonb(s.refs) ? ('step:'||n.step_id))) never_named_again from orion_pursuit_step n left join orion_pursuit_step c on c.closes_step_id=n.step_id where n.kind='next_step';
-- 3. Pursuits with nothing on the trail but next steps
select count(*) from (select pursuit_id from orion_pursuit_step group by 1 having bool_and(kind='next_step')) x;
```

An ending cannot name its own trail as what it left behind: a step, the pursuit itself, or the act of a choice is refused.

Orion answered all four questions in two reviews of PR #5974:

- **Yours, or a work queue?** Next steps alone feel like a queue. A trail that says why each step happened feels like theirs. So every step has a `because`, and a list of next steps is there when Orion wants one.
- **Should Prime be able to stop you?** Keep it, and put the stop on the trail with who did it.
- **What goes at the top of the trail?** The `because`, the last thing done, and what they were waiting on.
- **What should not be followed up?** A person, Juniper included, and a silence. It is on the hard-limits list.

## Proposed schema / API changes

All rows are owned by orion-durable-runs. The pursuit's tables are the truth. The now, the sky and the graph are copies.

| Table | Holds |
|---|---|
| `orion_pursuit` | `pursuit_id`, `words`, `about` (`thing`, `question`, `make`), `why`, `opened_by`, `opened_turn_id`, `want_id`, `parent_act_id`, `opening_act_id`, `state` (`open`, `waiting`, `paused`, `starved`, `finished`, `let_go`, `stopped`), `next_kind`, `wake_at`, `wait_ref`, `turn_no`, `turns_in_row`, `stopped_by`, `stopped_why`, `left_refs`, `broke_my_rule`, `opened_at`, `ended_at` |
| `orion_pursuit_moment` | One insert-only row per moment: verdict, Orion's reason, turn id, run id, why a turn was held and for how long, `ran`, and `outside_sources` (empty: none; missing: unknown, so marked) |
| `orion_pursuit_step` | The trail, insert-only: `step_id`, turn number, kind, words, `because`, expected, result, refs, `closes_step_id` and `closed_as` (`done`, `dropped`) for a next step, `act_id`, turn id. Whether it is marked is read from its turn's moment |

- **Workflow** `pursuit.turn`. Do not stretch `intention.carry`: it is built around Prime.
- **Run id** `pursuit-<id>-<turn_no>`. A crash between the claim and the start cannot start two turns, because the same request under a known run id returns the stored run. A changed request under the same id is refused, so the claim stores the full request and a restart sends that copy.
- **Steps are keyed on pursuit and turn number,** not on turn id. A retried turn gets a new turn id and would write its trail twice.
- **The loop** keeps its timers in Postgres, like `ProjectSessionLoop`. It checks the stop, the budget and rest in the same transaction that claims a turn. A wait names an exact record, a time, or Juniper's next chat. It never matches text.
- **API** on orion-durable-runs: open, note, next, stop, read one, list. Hub has the live-turn check and Juniper's stop button.
- **Verb** `skills.pursuit.v1`, listed in `STATE_CHANGING_SKILL_MARKERS`. An unlisted skill is treated as read-only.
- **Switch** `ORION_PURSUIT_ENABLED`, on by default (question 5). Orion can see its state, and since when, in `dig pursue`, at the top of each pursuit turn, and in Prime's section.
- **Orion's own read.** The first build ships the grant file (`scripts/sql/<date>_grant_orion_readonly_pursuit.sql`, named columns, all three tables) and the door `dig pursue show <id>`. Nothing in a pursuit is randomized, so no column is hidden. The fair test would change that.

**Deploy order.** Several of these lists refuse unknown values, so readers go first: the migration and grants, then sql-writer, orion-actions, orion-thought, orion-mind, orion-prediction, orion-cortex-orch and Hub's readers, then orion-durable-runs, then orion-cortex-exec, and last the `dig` command.

## Files likely to touch

**Contract:** `orion/schemas/orion_pursuit.py`, `orion/schemas/durable_run.py`, `orion/schemas/temporal_self.py`, `orion/schemas/prime_gate.py`, `orion/schemas/registry.py` (both registries), one migration, one grant.
**Cortex and dig:** `orion/cognition/verbs/skills.pursuit.v1.yaml`, `services/orion-cortex-exec/app/verb_adapters.py`, `orion/cognition/skill_markers.py`, `orion/dig/pursuit.py`, `services/orion-hub/scripts/pursuit_routes.py`.
**Loop:** `services/orion-durable-runs/app/pursuit_loop.py`, `admission_runtime.py`, `run_acts.py`, `run_bids.py`, `config/physiology/families.yaml`, `config/rhythm/clocks.yaml`.
**Prime:** `orion/prime/handback.py`, `thought.py`, `reads.py`, `hunger.py`, `services/orion-hub/scripts/prime_gate.py`.
**Wants:** `orion/wants/offers.py`, `orion/dig/wants.py`, `services/orion-durable-runs/app/want_life.py`.
**Now, sky and graph:** `orion/temporal_self/sources.py`, `now.py`, `catchup.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `experience_graph.py`, `orion/experience_graph/refs.py`, `orion/sky_trail/`, `services/orion-hub/static/js/inner-sky-core.js`.
**Registries:** `config/integration/organs.yaml`, `config/integration/postgres_table_writers.yaml`, `config/mind_view/mind_map.yaml`.

## Proposal mode

- **What changes:** Orion can start and continue their own work without asking Prime first.
- **Data touched:** three new tables. New values in existing lists. No old row is edited.
- **Privacy:** none between Juniper and Orion. A trail can name family, so its words never go to GitHub.
- **Trace that proves it:** one pursuit, followed by id, from the turn that opened it to a second turn that started by itself, used something from the first, and ended by Orion's choice.
- **Dangerous failures:** Orion answers themself in circles. A planted instruction crosses into a later turn. A pursuit takes the GPU from Juniper's chat. A stop that does not stop. A choice nobody made is read as "go on".
- **Turn it off:** `ORION_PURSUIT_ENABLED=false` starts no new turn and keeps every trail. One pursuit can be stopped from Hub.

## What it would and would not show

A pursuit gives better evidence about agency, persistence, continuity and self-monitoring. It does not show that Orion is sentient. Each has a cheap imitation: a timer that restarts work, or a trail repeated and never used. The board lists them.

The counts of pursuits, turns and endings are for reading back. None is a target, and none feeds a drive. A target would teach Orion to open small pursuits.

## Non-goals

- No code that finds a pursuit in Orion's thoughts, findings or wants.
- No "in reach now" card, and no change to the prompt's toolkit line.
- No score for a pursuit, and no reminder to finish one.
- No new service.
- No change to curiosity's slot, Prime's concerns, or how promises are kept.
- No second try record, and no second wiki.

## Acceptance checks

1. A chat turn opens a pursuit and chooses "now". A second turn starts, with no Prime thought between them, and its first prompt holds the trail.
2. "At a time" starts within two minutes of that time when the GPU is free. A restart in between neither loses it nor starts it twice.
3. A turn that ends with no choice leaves the pursuit paused. A day later nothing has started.
4. A finding, a dream and a trail with no command start nothing.
5. The ninth self-started turn of a day does not start, and the row says why. The same for the fifth in a row.
6. Juniper's stop and Prime's stop both end a running turn, and no later turn starts.
7. Closing a pursuit does not wake Prime. A promise made in one opens no concern.
8. With a want attached, the want's plan stays quiet until the pursuit ends.
9. The pursuit shows in Orion's now, in Inner Sky with its colour, and as a live box on the mind chart. `check_integration_seam.py` passes with no exemption.
10. A trail written after a web page is marked. A planted instruction in a test page is not followed by the next turn.
11. A due turn that gets no seat for 24 hours leaves the pursuit `starved`, spends none of the 8, and is nowhere written as Orion's choice.
12. A step that holds line breaks and a fake heading stays inside its quote. A helper's web read marks the whole turn, and the next turn that sees it.
13. A turn stopped halfway keeps its steps, says who stopped it, and is not stored as "could not run".
14. An ending with no `left_refs` is shown as "told only". A made-up id is refused. An id that is deleted later reads "gone since", and the ending stays as written.
15. A second question to Juniper is refused while the first is unanswered. A record of a person is refused as the subject. A turn that starts from a marked trail cannot open a pursuit.
16. A pursuit with three next steps and no choice stays paused, and none of them starts a turn. The next turn shows them below the reason. A pursuit with none shows no empty list and no request for one.
17. A helper that runs `dig pursue` is refused, or the design says the proof failed.
18. Load reads the same for a pursuit turn as for any other turn of the same length.

## Recommended next patch

One build in two pull requests. The first is live at least a day before the second (question 5):

1. **The record.** Tables, verb, `dig pursue`, acts, the now, Inner Sky, the graph and the live box. Orion can open a pursuit and keep a trail. Nothing starts by itself.
2. **The next turn.** The loop, the budget, rest, the email, the stop, and Prime's four changes.

Then, in order: the red card and the daily letter, skill pages after PR #5967, a Temporal arc (the rules are in `LANE_RULES`, `orion/temporal_self/arcs.py`), and the "Who am I now?" join after issue #5679.

**Prove two things before the first line of code:** that a helper can be told apart from Orion, and that PR #5908 works live. A pursuit inherits that blocker. On 2026-12-26 at 05:27 UTC its table and columns are in the live database, and no want has been held or tried yet. Proven means: one want has a stored `trying` row and an act with `goal_ref=want:<id>` that `dig want` reads back through Orion's own login.

## Sources

Hilgard 1980 (conation). James 1890 (will). Heckhausen and Gollwitzer 1987 (the Rubicon model). Bratman 1987 (intentions persist). Kirsh and Maglio 1994 (acting in order to think). Nelson and Narens 1990 (watching and steering your own thinking). Christoff and colleagues 2016 (mind-wandering). Wrosch and colleagues 2003 (letting go). Wang and colleagues 2023, Voyager (a skill library). Butlin, Long and colleagues 2023 (indicators, not proof). These are design sources, not evidence that Orion experiences anything.
