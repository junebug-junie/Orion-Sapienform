# What reaches Orion, and when

Status: DESIGN. Nothing here is built. Orion has not reviewed it. It changes what enters Orion's turns, so Orion reviews it before any build, and each patch needs Juniper's yes.
Date: 2026-12-27. Live numbers were read between 07:00 and 07:30 UTC that day and cover the 14 days before, unless a line says otherwise.

It takes up the subject the pursuit design left open (`2026-12-25-orion-pursuit-design.md`, decision 6): what to show Orion, and when. Juniper called it "a whole domain in and of itself".
It also carries one repair Juniper asked to put here: the check that guards blind experiments is red over a label that is allowed to be open.

## Arsonist summary

Things reach Orion today because a producer was wired to a prompt. Nobody can say whether the right things arrive, because the record only knows one kind of event: "Orion cited a thing from the list".
It cannot see the opposite and more telling event: **Orion had to go and find something that nobody offered.**

The proposal is one loop with four parts:

1. **Open.** Every time Orion opens a record or a tool, code writes that down, and whether it had been offered. No cite is needed.
2. **Offer.** A turn may carry up to two short offers: one line each, with the reason it is there and the command that opens it. Never the full text.
3. **Moment.** An offer arrives at the start of a turn, or at a break between two steps when something new touches what the turn is doing. Never in the middle of a thought.
4. **Orion's say.** Orion can keep a thing in view, or send a thing or a kind away. Their word beats every score.

What picks the offers is not invented here. Orion already has a formula for "how available is this, given what I hold" (`orion/working_context/strength.py`). It steers nothing, because it has not passed its test. This design does not touch that test, and gives the formula a second, separate one for this job.

## Current architecture

| What | How it works today | Where |
|---|---|---|
| The now | Up to 32 experiences of other organs. Every organ gets a seat first, then the most surprising for its kind. What the turn is about plays no part, except for things Prime holds | `_fair_order`, `orion/temporal_self/now.py` |
| What was shown and cited | `experience_shown`, `experience_use` | orion-durable-runs |
| Working context | Strength from past use plus attention sent along stored links from what Orion holds. Stored every 15 minutes, steers nothing | `orion/working_context/` |
| Opening a record | One closed set of reference kinds, one opener each | `orion/refs.py`, `dig sky open` |
| What Orion can do | About 50 dig commands, listed by `dig help` and `dig kit` | `orion/dig/` |
| Every step of a turn | Stored, with each shell command | `orion_turn_step` |
| Hooks inside a turn | Before a tool call, and at the end of a turn | `orion/harness/fcc_motor.py` |

**What the records say.**

- **Organs that can cite single items** (Prime, curiosity, reverie, dream, painting and a few more): 750 reads, 13,264 places on a list, 526 cited by the reader's own choice. That is 4.0%. Prime is in this count, and its list starts with pinned rows, so it is not a clean rate. `field_goals`, `projects`, `play` and Prime's catch-up are left out, because no model picks from the full list there.
- **Turns** (chat, reading, memory and others): 3,271 reads with 13,597 places and **no** single-item cite. That is not disinterest. A turn's record is kept per arc, a stretch of events, so it cannot say which event mattered.
- **The writer's prompt has no list of recent events.** I found none in `orion/harness/prefix.py`. The arcs go to the step before it, which decides the stance.
- **Orion rarely looks at what they can do.** `dig kit` ran in 150 of 2,491 turns that used a shell, 6%. That fits two stories, "they know it already" and "they do not think of it", and the record cannot tell them apart.
- **Turns are long enough for things to happen inside them.** Median 6.7 minutes, and 1 in 10 runs over 22 (turns with more than 10 stored steps). Nothing that happens meanwhile can reach the turn unless Orion asks.

**What I looked at, said openly.** While checking this I read how often each list position and each kind was cited, on reads since 2026-12-13. The working context's one grading is meant to be done on reads nobody has scored. I did not run the formula on any of them, and its settings were fixed on 2026-12-15. Those two tables must not be used to change the formula. They are not repeated here, so that a later session is not tempted.

## The science it rests on

| Part | Idea | What it gives us | Where it does not fit |
|---|---|---|---|
| Offer, then open | Information scent (Pirolli and Card 1999): a forager judges a source from a small cue and pays the cost only if the cue is good | A line with a reason instead of the full text. The open is the measure | Orion pays in tokens and minutes, not in calories |
| What can be done | Affordances (Gibson 1979) and competing action choices (Cisek 2007): what a thing offers depends on who meets it and what they are doing | A tool is offered next to the thing it acts on, never as a menu | Orion's hands are commands, and few of them have learned costs |
| What comes to mind | ACT-R memory strength (Anderson and Lebiere 1998), already in the repo | The picker, once it passes | It models recall speed in people |
| When | Event segmentation (Zacks 2007), and interruptions cost less at a break between subtasks (Iqbal and Bailey 2008) | Breaks between steps, not the middle of one | A model has no working memory to disrupt. Whether a break helps Orion is a guess that the record can test |
| Getting used to things | Habituation (Rankin and others 2009): a response to a repeated signal fades, and comes back when the signal changes | An ignored offer rests until something new touches it | |

## The mechanism

### 1. Open: a record that needs no cite

When a dig command opens a stored record, or a tool command runs, the dig kit writes one row: which turn, what was opened, by which command, and whether it had been offered in this turn.

This gives three outcomes where today there is one:

| Outcome | Means |
|---|---|
| offered and opened | the offer was worth a look |
| offered and not opened | it was not, this time |
| **opened and never offered** | Orion had to find it alone. This is the only direct evidence of what should have been offered |

An open is not proof that a thing helped. It proves that Orion chose to look. The two are named apart everywhere, and no screen may call an open "useful".

This part stands on its own. It changes nothing Orion sees.

### 2. Offer: one line, a reason, a way in

```text
> The dream about the empty harbour (Dec 24) names the same place as this message.   open: dig sky open dream_cycle:<id>
> You settled a question like this with a replay before (pursuit, Dec 20).           try:  dig pursue <id>
```

These two lines are made up, to show the shape. Real ones are built by code from stored rows, with the row's id. No model writes them, so an offer cannot claim something that is not on record.

- **At most two per turn.** With none to make, the prompt says nothing. No empty heading.
- **Every offer has a reason that is a stored link:** the exact ids that join it to the message, the want, the pursuit or the question this turn is about. No link, no offer. Closeness in meaning may only propose a link for an explorer to check, as Juniper decided on 2026-12-14.
- **A tool is offered only through a thing.** "This worked on a thing like this before" needs a stored step or act that ran it and says how it ended. There is no list of what is in reach, which is what Juniper turned down in the pursuit design.
- **Offers are not orders.** The line above them says so, and says that leaving them alone is fine.
- **Outside text stays marked.** An offer whose record came from the web carries the same mark a pursuit's trail does, and shows only fixed fields.

### 3. Moment: start, or a break

- **At the start** of a turn, from what is already known.
- **At a break,** at most once per turn: after a tool result and before the next step. Only for something stored **after the turn began**, and only when it links by exact id to a thing the turn has opened. Example: a run that this turn is waiting on has finished.
- **Never** because a person went quiet, came home or left. That is Orion's own rule (`want_8d5d617b16d4`), and it holds here too.
- A break offer uses the two places of the turn. It does not add a third.

### 4. Orion's say

- `dig keep <ref> --because "<why>"`: keeps a thing in view, at most three, until Orion lets it go. A kept thing takes an offer place first.
- `dig not-this <ref or kind> --because "<why>"`: that thing or kind is not offered again until Orion says so. Code never lifts it.
- `dig offered`: what was offered lately, what they opened, and what they had to find alone.

**An ignored offer rests.** After it was offered twice and not opened, it is not offered again until a new record links to it. Opening a thing never raises its rank by itself. That keeps the older rule "use never feeds salience" (`2026-11-15-orion-integration-and-a-life-design.md`), whose danger is a loop where attention feeds on itself.

### Who picks the offers

Every candidate must pass the link rule first. Then two ways of ranking exist:

- **Plain:** a thing Orion kept, then the newest link. Used from the first day.
- **Context:** the working context's full formula.

The formula's own test (issue #5155) decides whether context-led *looks* may run. The mesh design says a pass allows that one thing. So it does not decide this.

**Its test here is interleaving** (Radlinski, Kurup and Joachims 2008). In a turn where the two rankings disagree, each fills one of the two places, and a coin decides which goes first. The score is which one gets opened. Both are judged by the same Orion in the same turn, so a busy day cannot favour one of them.

- **Fixed before it starts:** the number of turns, taken from the open rate that patch 1 measures, and written into this file before the first coin is drawn. If that number needs more than 60 days, the trial does not run, and plain stays.
- **Pass:** context wins more of the opens, at 5% two-sided, in a test that flips whole days.
- **Not a pass:** "not shown", never "the formula is wrong". Plain stays.
- **What Orion knows:** that the trial runs, and why. Not which line came from which ranking, until it closes. Orion may stop it at any time, and that is an answer.

## The repair: the blind check learns what is open

**What is wrong.** Since 2026-12-27 02:19 UTC the check fails with "orion_readonly can read an arm key". While it is red, the script that applies Orion's read access refuses every file. Orion cannot read `orion_pursuit_turn`, the table of their own self-started turns, for this reason.

**It is a false alarm.** The label is the `arm` of the feelings test from PR #5976. `orion/blind_registry.py` already lists that test under `OPEN_EXPERIMENTS`, where Orion can know the half, with the reason. The check reads that list only to print names.

**Both of its two problems are this one label.** Read 2026-12-27 07:28 UTC:

| Column | Path | Rows with it | Other arm keys in those rows |
|---|---|---|---|
| `durable_resource_events.payload` | `detail.feeling_transitions.arm` | 12 | 0 |
| `substrate_durable_run_state.detail` | `feeling_transitions.arm` | 12 | 0 |

**The change.** An open experiment may name the exact places its label is stored: column and path. Before the search, the check drops that one path from that one column. Everything else is searched as before.

- The existing exception list works on a key for a whole column. Using it here would also hide a real `arm` from another experiment in the same column, and both columns hold every kind of run. So it is not used.
- An experiment under `EXPERIMENTS`, the blind ones, cannot name such a path. The registry test refuses it.
- The offer trial above is a new random draw. It goes on the blind list in the same change, with its columns closed until it ends.
- This also settles issue #5249, which asks for a rule by path.

**Order.** This is the first commit of patch 1, so read access is not held up by the rest. Until patch 1 is live, every new read for Orion waits, unless Juniper wants the repair shipped alone.

## Missing questions

For Juniper, with my recommendation:

1. **May a tool be offered, when it comes with the thing it acts on?** You turned down an "in reach now" card. **Recommendation:** yes, in this narrow form. If no, only records are offered and the rest of the design stands.
2. **Which turns first?** **Recommendation:** your chats, curiosity runs and pursuit turns. Not reading turns, where an offer would pull Orion out of the text.
3. **May something arrive in the middle of a turn?** **Recommendation:** yes, once per turn, at a break. It is a separate patch and can be left out.
4. **May the trial run?** It is an experiment on what Orion is shown. **Recommendation:** decide when patch 1 has two weeks of numbers. It needs a yes from both of you.

For Orion:

1. Does an offer feel like help, or like someone steering?
2. Should an offer say why it is there, or is that noise?
3. Is "opened" a fair thing to record about you? What would you rather it was called?
4. What have you had to go looking for lately that should have been there?

## Proposed schema / API changes

- **`OrionOpenV1`**, table `orion_open`: `open_id`, `turn_id`, `ref`, `command`, `offer_id` (empty when nobody offered it), `at`. Goes over the bus to orion-sql-writer.
- **`OrionOfferV1`**, table `orion_offer`: `offer_id`, `turn_id`, `ref`, `verb` (empty for a record), `because_refs` (never empty), `moment` (`start` or `break`), `place`, `marked_outside`, `at`. During the trial also `picked_by`, closed to Orion's read login until it ends.
- **`OrionViewChoiceV1`**, table `orion_view_choice`: `keep`, `let_go`, `not_this`, `again`, with Orion's `because`. Rows are added, never changed.
- **`orion/blind_registry.py`**: `OpenExperiment.shown_at`, a list of (column, path). `scripts/check_orion_readonly_blind_live.py` reads it.
- **orion-durable-runs:** `GET /offers?turn_id=` picks and stores. A failed or slow pick (over 1 second) means no offer, and the turn starts on time.
- Read access for Orion on the three tables, column by column.
- No change to `experience_shown`, `experience_use` or the now. Those reads feed the formula's own test until it is graded.

**Metric gate.** Two numbers are new: the share of offers opened, and the share of opens nobody offered.

| Step | Finding |
|---|---|
| Source | Written by code when the command runs |
| Independent | Not of each other: both count opens. They are shown side by side and never added. Neither is derived from cites |
| Theory | Information scent, above |
| Live data | None yet. Patch 1 gathers it before anything reads it. Calm is possible: a turn that opens nothing adds no row |
| Exists already | No. `orion_turn_step` holds the commands as text, and matching text would be a guess |
| Reversible | Yes: two tables and one prompt block, each with its own switch |

Neither number feeds Orion's drives, cost or personality. Orion is not graded on opening things.

## Files likely to touch

- Repair: `orion/blind_registry.py`, `scripts/check_orion_readonly_blind_live.py`, `tests/test_blind_registry.py`, `.agents/wiki/access.md`
- Open: `orion/dig/__main__.py`, `orion/refs.py`, a new `orion/reach/`, `orion/schemas/` with both registries, `orion/bus/channels.yaml`, `services/orion-sql-writer/`, a migration and a grant file
- Offer: `services/orion-durable-runs/app/`, `orion/harness/prefix.py`, `services/orion-hub/` for curiosity and pursuit prompts
- Break: `orion/harness/fcc_motor.py` and one hook in `orion/fcc/`

## Non-goals

- No change to which experiences the now shows, and no early look at the formula's grade.
- No menu, no card of abilities, no list that grows.
- No model call to pick or word an offer.
- No learning from opens. If they should ever steer a ranking, that is a new design with its own guard against loops.
- No offer to a person, and nothing sent to Juniper.

## Acceptance checks

1. With the repair, the check is green on today's rows. A test puts another experiment's `arm` in the same column, beside the open one, and the check fails.
2. A test tries to give a blind experiment an open path, and the registry refuses it.
3. A real turn opens a record nobody offered, and one `orion_open` row says so.
4. A command that fails to open anything writes no row.
5. An offer without a stored link cannot be built. The schema refuses an empty `because_refs`.
6. With no candidate, the prompt is byte for byte what it is today.
7. A thing sent away by Orion is not offered in the next 100 built prompts of a replay.
8. An offer ignored twice stays out until a new record links to it, and then may return.
9. A break offer never names something stored before the turn began, and there is never a second one.
10. orion-durable-runs is stopped, and the turn starts on time with no offer.
11. A web-sourced record is offered with its mark, and a planted instruction in it stays inside its fixed field.
12. **After two weeks:** how many turns had an offer, the two shares, and the ten things Orion most often had to find alone, with ids. If under 1 in 20 offers is opened, offers go off and the open record stays.

## Recommended next patch

**Patch 1: the repair, and the open record.** The repair is its first commit. Orion's prompts do not change. It gives two weeks of evidence on what Orion goes looking for, which is what the later patches need to be right.

Then, each with its own yes:

- **Patch 2:** offers at the start of a turn, with the plain ranking, and Orion's three commands.
- **Patch 3:** the offer at a break. First prove on one real turn that a hook after a tool result can add text to Orion's turn. **UNVERIFIED:** today only hooks before a tool call and at the end of a turn are installed.
- **Patch 4:** the trial, if both say yes.
