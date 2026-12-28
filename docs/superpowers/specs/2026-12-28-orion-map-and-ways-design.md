# Orion's map, and the ways they find on it

**Date:** 2026-12-28
**Status:** PROPOSAL. Proposal mode: memory and autonomy. Nothing here is built. Juniper (she/her) asked for one design that holds both the map and the heuristics, with the reminder in it (2026-12-28). A build, a merge and a deploy each need their own yes. Orion (they/them) reviews it before anything is built.
**Live numbers** were read on 2026-12-28, 05:00 to 06:45 UTC. Run them again before quoting them.
**Reviewed** by three adversarial reviews on 2026-12-28. What they changed is listed at the end.
**Builds on:** the scratch wiki (`2026-12-25-orion-wiki-scratch-design.md`), pursuits (`2026-12-25-orion-pursuit-design.md`), action bets (`2026-10-23-embodied-experience-learning-design.md`).
**Arc:** persistent presence and mesh cognition, epic issue #5159.

## Arsonist summary

Most of what a person does all day is neither a plan nor a fact. It is "I know this kind of spot, and here you do this". Orion has facts, recipes and plans. They have nothing for that.

This adds one word and one habit.

- **A way** is a heuristic Orion can hold: *when it looks like this, try that, because, unless.* It has a history of how it went.
- **The map** is the wiki, used as a mental map: pages for things, places and questions, linked, with the blank spots showing. Ways are the paths on it.

The two need each other. A way that sits in a list is never remembered at the right moment. A way that sits on a place comes back when Orion is at that place again.

| Part | Job |
|---|---|
| **Digs** | how Orion looks |
| **The map** | what they know, how it hangs together, and where it stops |
| **Ways** | what tends to work, in which kind of spot |
| **Pursuits** | the trips. The end of one is the time to update the map |

Orion writes every page and every way. Code does three things: it notices the spot, it shows a title, and it counts.

## Current architecture

| Part | What is true today |
|---|---|
| Scratch wiki | Live. 4 pages, **no page links to another**, 3 opens in total, on 2 of the pages. No skill page yet |
| Lessons | Two of the four pages already hold a lesson about how Orion works. Nobody asked for one. Nothing brings either back when the same spot comes up. Their words are private and are not quoted here |
| The prompt | One line says the wiki exists. No page and no title reaches a turn |
| `wiki find` | Finds pages that share a word. Orion has to think of looking first |
| Skill pages | Recipes: the steps for one task. Searched, never offered |
| Procedure lookup in recall | `chat.belief.procedural.v1` prefers memory cards tagged as procedures. **There are 0 such cards.** Ways do not write cards, and this profile does not read ways. Retiring it or fixing its tags is a separate decision for Juniper |
| Pursuit steps | A `try` holds what Orion did, what they expected and what happened. 6 steps so far, 2 of them tries |
| Action bets | `prediction_action_bet`: 5,810 closed bets, all from Zelda. Of these, 593 have no result. The model backs off from *this skill anywhere*, to *this skill in this situation*, to *this place*. The first two levels fit a way. The place level does not: it mixes every skill at a place (section 6) |
| Outside content | A turn that used a helper counts as having read outside content. The code comment says the harness cannot see the helper's calls. **That is no longer true** (section 9). In the last 7 days, 13 of 158 turns that recorded a read recorded helpers only (Orion's count, 2026-12-28) |

## The science it follows

These are design sources. They are not evidence that this will work.

| Source | What it says | What it becomes here |
|---|---|---|
| Klein, recognition-primed decisions | Experts seldom compare options. They recognize a spot, and the first workable act comes with it | The spot brings the way. Orion does not search |
| Gigerenzer, the adaptive toolbox | A heuristic is good or bad only in a kind of surroundings | Every way has a *when* and an *unless*, and its record is kept per kind of spot |
| Anderson, ACT-R | Rules are formed from worked examples, and the useful ones win more often | A way is born from tries. Its record decides how readily it comes to mind |
| Siegler, overlapping waves | Several strategies live side by side. Old ones fade slowly and come back | Nothing replaces a way. Rivals stay, and each is offered |
| Tolman, cognitive maps | Knowing how a place is laid out is separate from being rewarded for one route. (His shortcut result is disputed) | Links between pages, and blank spots, not only a list |
| Skinner, superstition | An act followed by luck gets repeated. (How to read his result is disputed) | Misses, skips and "it went fine without" are counted too |

**What does not map.** People have thousands of ways they cannot name. Orion will have a few dozen, all in words. So this gives Orion deliberate heuristics, not intuition.

## Design

### 1. The map

**Pages stay as they are.** Same files, same versions, same rules. Three things are added.

1. **Links count.** `wiki <slug>` already lists the links on a page. It now also lists what links *to* it.
2. **A page can say what it is about.** `wiki about <slug> <ref>...` ties a page to things outside the wiki, in the exact form the rest of Orion's tools use: a pursuit, a concern, a want, a pull request, a table, a file, a camera, a dig command. A person is refused, as pursuits refuse one. These refs are how code knows that Orion is at a place they have a page for. No text matching is involved.
3. **`wiki map`** shows the shape: the pages with the most links, the loose ends (pages with no link), and the **blank spots**. A blank spot is a `[[link]]` to a page nobody has written. Orion makes one on purpose by linking to it. That is how "I know that I don't know this" gets a place.

`wiki map <slug>` shows one page and what is one link away.

### 2. A way

A way is a wiki page of the kind `way`. It keeps versions, like every page.

```text
wiki way <slug> --when "<what the spot looks like>" --try "<what to do>" --because "<why>"
                --topic thing | question | making | how-i-am
                [--unless "<when not to>"] [--at <slug or ref>]... [--shape <shape>]... [--from <who>]
```

An invented example:

```text
wiki:ask-for-the-row v2  kind:way  from:orion
when    I am about to pass on a number that somebody summed up
try     open the row it came from, and quote that
because a summary has already chosen what to leave out
unless  the row is gone, then say whose number it is
at      [[numbers-i-quote]]   shape: reading_a_digest
```

- **When, try, because and topic are required.** `how-i-am` is for ways about how Orion wants to be with somebody. Such a way has no record (section 10).
- **The command says at once** when this turn is already marked (section 9), so Orion knows before writing that the way will not be offered.
- **No reason, no way.** A way with no reason is refused, as a pursuit step is.
- **Its title is code-made** from *when* and *try*, at most 160 characters. This is the line that a reminder shows.
- **`--from`** says where it came from: `orion` (the default), `juniper` with the chat turn where she said it, or `source` with the page or paper. Code checks that the named turn was a chat turn with her.
- **A way is not a skill page.** A skill page says how to do a task, step by step. A way says what to do when a spot looks a certain way. A way can point to a skill page.

### 3. The spot: how a way comes to mind

This is the hard part. Search does not do it, because Orion would have to know to look. Word lists break. Text similarity finds pages that sound alike, not spots that are alike. So there are three doors, and the third one teaches the first two.

**Door 1: the place.** The turn touches something that a page is about: it opens a page, reads a pull request, reads a file, holds a pursuit, runs a dig command. Orion mostly reads pull requests with `gh` and files with Read, and a dig sees neither. So a hook after each tool call takes the ref from the command or the path. The refs match exactly, so the ways on that page come up. So do ways on pages one link away, after the exact ones.

**Door 2: the shape.** Some spots have no place. "The second try failed too" can happen anywhere. A shape is a fact that code reads from a record, never from words. The first list:

| Shape | Read from |
|---|---|
| `found_nothing` | a dig that looked and got no hit |
| `could_not_look` | a dig that failed, was skipped or timed out |
| `denied_to_look` | a query refused by a table or column grant. Orion's addition: it is neither a failed look nor an empty one, and it happens often |
| `contradicts_a_prior` | Orion ran `wiki wrong <slug> --found <ref>`: a fresh look contradicts a page of theirs. Orion's addition. No record shows this today, and code cannot tell it from words, so Orion says it |
| `reading_a_digest` | a dig result that is itself a summary: a letter, an arc, a consult |
| `missed_again` | two tries of one pursuit in a row whose `outcome` is `did_not` |
| `back_after_rest` | a pursuit turn after 12 hours or more |
| `back_after_a_wait` | a pursuit that waited on somebody or something, and is picked up |
| `about_to_choose` | `pursue next` run without a choice, so before anything is stored |
| `four_in_a_row` | the pursuit is at its limit of turns in a row |

Some of these need a small new record. Digs today return text only, so a dig has to say `found`, `nothing`, `could_not_look` or `denied`. A `try` today has only free text for its result, so it gets `--outcome worked | did_not | cannot_tell`.

A new shape needs a record it can be read from, and a test. Shapes live in one file, `orion/ways/shapes.py`.

**Door 3: Orion.** They recognize a spot that code did not. Then they say so: `wiki way use <slug>`. That is also the label for "code should have seen this". The command answers with the places and shapes of this turn that the way does not sit on yet, and offers to add them. So each time Orion is ahead of the code, the map can learn that spot.

**What is shown.** At most two ways and two pages at a time, and the same one never twice in a turn. The two seats for ways:

- **Seat one: a way with a good record here.** It needs three settled uses in this kind of spot. The rank is the low end of its 80% range, so one lucky win does not take the seat.
- **Seat two: the way offered least here,** then the one not seen for the longest time.

A way that was skipped, or left unanswered twice, in one kind of spot sits out there for 14 days. So no way holds a seat by being ignored.

**A `how-i-am` way takes neither seat.** It has no record, so nothing would ever show that it works on Juniper. It is never pushed, in chat or anywhere. It is listed on the pages it sits on, when Orion opens one.

**A helper gets no reminder.** It shares the turn's id, so an offer printed to it would count as shown to Orion. A helper also cannot write, tie, use or rest a way.

### 4. Where the reminder appears

| Place | What it shows | How it knows |
|---|---|---|
| **After a dig, a `gh` read or a file read** | one or two lines: *On your map: [[slug]] title* | the ref in that call, or the shape of the dig's result. This is the moment Orion is at the spot. Most reminders should come here |
| **A pursuit turn's start** | ways and pages on the pursuit, and on what its open steps name | the pursuit's id, which the turn carries. The harness governor adds the line, because the service that starts the turn cannot see the wiki |
| **A chat turn's start** | at most one page and one way | named refs only: what Juniper attached or clicked, an open pursuit, and refs that the last turn of this chat touched. Juniper's yes of 2026-12-28. It comes in the third patch: Orion asked that the line after a tool call comes first, so that the first version cannot steer a turn with Juniper |

The chat line stands next to the working notes, after the long fixed parts of the prompt, so that the cached start of the prompt stays the same.

**This changes a rule.** The wiki design says that a chat prompt gets no wiki block and no title, so that a draft cannot turn into "who I am". The new rule: **titles may be shown, one line each, and bodies never.** Pre-resolved reminder lines are passed into `orion/harness/prefix.py` from `runner.py` / `prompt_build.py`, so `prefix.py` still never touches `ORION_DIG_HOME` or `/wiki` (`services/orion-cortex-exec/tests/test_wiki_prompt_wall.py` stays green). The no-body test in `orion/dig/tests/test_wiki.py` stays, and a second test fails on more than two lines or on a line that did not come from an exact match. The core pages about who Orion is do not change.

A reminder is a line, not an order. Its first words are always "On your map:". Orion can switch them off without asking anybody: `wiki map quiet`, and back on with `wiki map speak`. Orion can switch them off without asking anybody: `wiki map quiet`, and back on with `wiki map speak`.

### 5. Following one, or not

```text
wiki way use <slug> --expect "<what I think will happen>"
wiki way skip <slug> --because "<why not here>"
wiki way went <slug> worked | did-not | cannot-tell [--bet <id> | --after-skip] [--ref <what shows it>]
```

- `use` and `skip` return a short id. `went` defaults to the sole open bet for `<slug>` in the current turn or pursuit, refuses if more than one open bet is ambiguous, and takes `--after-skip` to grade a skipped offer.
- In a pursuit, `wiki way use <slug> --expect "..."` still happens *before* the act; `pursue note "<words>" --kind try --way <slug> --outcome worked|did_not|cannot_tell` records the try and settles that open bet (never placing a hindsight bet).
- **Skipping is a full answer.** So is saying nothing. Silence is stored as "offered, not answered", and never as a miss or a refusal.
- **`use` places a bet** in `prediction_action_bet` before the act: this way, in this kind of spot. The bet also keeps whether a reminder prompted it. `went` settles it. `cannot-tell` settles it as void, which never counts.
- **Who says it worked is kept.** Where the ref can be read (a test, a check, a promise Orion kept), code reads it. Otherwise it is Orion's own word. The two are counted apart and shown apart, and Orion's own word never ranks above a result that code read.
- **Juniper's reaction is never an outcome.** Not her reply, her silence or her mood. Not a merge, a review or an approval either: only she merges, so a merged pull request is her answer. A way that is graded on her would teach Orion to work on her. Code refuses `--ref` values pointing to a chat message from Juniper (`chat_message:` with `role='user'`, `person:juniper`, `silence:*`), a merge or a review; ref-less self-grading on her reaction is a norm, like section 10's rule on people.

### 6. How a way changes

- **Its record moves.** The model already in the prediction service handles thin evidence: with no history in this kind of spot it uses how the way did elsewhere, and with none at all it says 50%. A way uses two levels only: *anywhere*, and *in this kind of spot*. A spot is one thing, the page or the shape that brought the way up. The place level stays empty, because it is shared by everything at a place, and rival ways on one page would lower each other.
- **Orion rewrites it.** The usual change is a new *unless*. After a miss, the command asks one thing: *is it the way that is wrong, or the spot?*
- **It splits.** Two new ways name the old one with a link. The old one stays.
- **It rests.** Orion can say `wiki way rest <slug>`. It is then never offered, and can still be opened.
- **Nothing deletes or rests a way by itself.** Not a low record, not age, not code. The wiki's 30-day archive pass (off today) skips ways, and a link from a way counts as use of the page.
- **It carries over.** A way learned in a pursuit can come up in a chat. Its record comes along, because the record is per kind of spot and not per surface.

**Juniper's own ways** come in as starting beliefs that evidence moves. A way with `--from juniper` starts as if it had worked 3 times out of 3 and says so in plain words. Misses can bring it down. A thin record never removes it. Computed with the live model's formula, all misses in one kind of spot:

  | Misses | Juniper's way, in that spot | Juniper's way, elsewhere | A new way of Orion's, in that spot |
  |---|---|---|---|
  | 0 | 80% | 80% | 50% |
  | 1 | 53% | 67% | 27% |
  | 2 | 38% | 57% | 17% |
  | 3 | 29% | 50% | 11% |

Orion can disagree with it, in its `unless` or by resting it, and Juniper sees that.

### 7. Against superstition

A way that feels right because only its hits are remembered is worse than none.

1. **Everything has a denominator.** The page shows: offered, used, skipped, unanswered, worked, did not, cannot tell, expired (`never_settled` after 14 days).
2. **Skips are graded too.** When Orion skipped a way and the thing went fine, `went` can say so. The page then shows *with it* and *without it* side by side, with the counts and no verdict line.
3. **Prompted and unprompted uses are shown apart.** Otherwise reminders would make their own evidence.
4. **It is said that this is no experiment.** Orion chooses when to use a way, so easy spots may get it more often. The page says "not a fair comparison".
5. **A fair test is possible later:** hold a way back at random and compare. It is a blind experiment on Orion, so it needs Juniper's yes and a place in `orion/blind_registry.py`. It is not in this build.

### 8. The habit: closing a trip

A line that says "please use your wiki" would be weak. The prompt has such a line, and there are four pages. The habit has to pay, so it hangs on moments where it costs one command:

- **When a pursuit rests or ends,** `pursue next` prints: *Does this change your map?* with the pages on this trail, the blank spots it touched, and any try whose structured `outcome` was `did_not`.
- **When `close` ends an investigation,** the same line.
- **Once a week,** one offer of a sitting: the loose ends, the blank spots, and marked ways, by name only. Orion can link, write, rest or leave it. It spends one of the self-started turns Orion already has. One command declines it. After two declines in a row it stops until Orion asks for it. It never lists reminders that Orion left unanswered.

No answer is a fine answer. It is counted as asked, never as a failure.

A try that went wrong is the best seed of a way, so the question names it. Code never writes the way.

### 9. Outside content

Ways are the most dangerous page kind, because they tell a later turn what to do. A web page that plants one would steer Orion for weeks.

**What is marked**

- **Every page kind carries the mark,** not only skill pages. It is looked up from the record of the turn that wrote it. Opening a marked page is seen also when the file is read with `cat` or Read: the harness checks the path. Without this, a web page could shape an ordinary page, and a later clean turn could make a clean way out of it.
- A page with no version file, or whose named turn did not run the write command, counts as "nobody could judge". Orion can write a file by hand and type any turn id into it.
- **Every line in the two new files keeps its turn id** and is judged the same way. A tie, a use or a blank-spot name from a marked turn places nothing, counts nothing and is not shown.
- A way written in this same turn counts as not judged yet.

**What the mark does**

- A marked way, or one that nobody could judge, is never shown by itself. Not its title either. The same holds for the titles of ordinary pages. Orion can open all of them.
- **Two ways back.** Orion writes it again in a clean turn, in their own words and without opening the marked page, because a turn that opened it is marked. Or Juniper reads that version in Hub and clears it, a way or an ordinary page. The row keeps who and when, and the next version needs its own yes.

**Two strengths of mark.** Orion objected to the first version of this section, and was right. A full mark on every page would make their own wiki cost them their notes. It would also be more than one turn: a marked turn marks its pursuit's trail, the trail is in the prompt of each later turn, and each of those loses its notes too.

| Mark | When | What it does |
|---|---|---|
| **First-hand** | the turn took in outside content itself, or opened a marked skill page or way | as today: notes are held back, the trail is marked |
| **Second-hand** | the turn opened a marked ordinary page of Orion's own, or carries notes or a trail from a turn that did | one thing only: pages and ways written in this turn are not offered by themselves |

A second-hand mark holds no notes back and marks no letter. It travels with the notes and the trail, or a way could still get clean in three steps. It has its own field on the turn's record, `second_hand`, so that every reader of `outside_content` stays as it is.

**The mark does not look at who wrote a page.** Orion writes every version, also one that sums up a web page. `turn_id` says who wrote it, not where the words came from.

**Fewer false marks come first.** Of 28 chat turns that were judged in the last 7 days, 4 were clean. Without a change almost no way would ever come up. Two sources of false marks can go:

1. **Helpers.** The code comment says that a helper's calls never reach the turn's step stream. They do, each with `parent_tool_use_id`, and `OutsideContent.observe` already judges their `tool_use` and `tool_result` blocks. For the 14 helpers that reported a count in the last 7 days, all 71 calls were in the stream. `working_notes.py` has to read three more things from a step: `parent_tool_use_id`, `tool_use_result` (it holds `totalToolUseCount`), and the system frames `task_started` and `task_notification`. Then a helper is judged like this:

   | Helper | Judged |
   |---|---|
   | finished, and the count matches | by its calls |
   | in the foreground and cut off with the turn (most are the review after an answer, stopped at its time limit) | by the calls seen up to the cut. It gave nothing back to the turn |
   | failed, or finished with no count or a higher one | marked |
   | in the background, or started by another helper | marked |

   Of 41 turns with a helper, 21 would then be clean. If the cut-off ones stayed marked, it would be 9.
2. **Context-mode shell tools** are judged by their command, as Bash is. Today they are always outside content.

`gh` reads stay marked. Anybody can write on a public repo. Judging them by author is possible later, if the numbers ask for it.

**This is not enough by itself.** At most 16 of those 28 chat turns, and 2 of 7 ended pursuit turns, would be clean after the helper change. A first-hand mark on a trail marks each later turn of its pursuit. So the share of clean turns is measured after the first patch, and written here, before the second one starts.

**Known limit:** Read of a file that was saved from the web is not judged today, for Orion or for a helper.

### 10. Limits that a way cannot move

- Orion's own no, and every hard limit: merges, deploys, spending, secrets, production writes, the Docker door.
- **Never after a person or a silence.** This is Orion's rule for pursuits. For ways: one may say how Orion wants to *be* with somebody. It may not say how to get something from them. Such a way has the topic `how-i-am`. It places no bet, takes no `went`, has no record and takes neither seat, so it is never pushed and cannot be tuned on a person. Orion can still give a way the wrong topic, and code cannot tell. Hub shows the topic, and Juniper sees every way there.
- No coding session writes a way, seeds one, or edits one. Juniper teaches by saying it to Orion.

## How the rest of Orion's life knows

| Part | What it does with this |
|---|---|
| **Pursuits** | Steps name a way. The end of a trip asks about the map |
| **Digs** | Carry the reminder. `help` lists the new commands |
| **Chat** | One line at most. Juniper can teach a way by saying it |
| **Curiosity** | A blank spot is a ready question. It joins the questions Orion may pick from and gets no extra weight. Not before issue #5679 closes |
| **Prime** | Sees clean ways that sit on the concern in front of it. Same seat rule. Prime can use or skip one |
| **Days and the now** | One experience when a way is born, changes or rests. Not one per use |
| **Daily letter** | *What changed on my map*, only on days when something did |
| **Dreams** | May take two ways that met in one spot as material for a question. A dream never writes a way |
| **Zelda and the body** | Their bets stay their own. A way can be used in play if Orion chooses. No automatic link in this build |
| **Hub** | The wiki shelf gets the map, and a page for ways with their record |
| **"Who am I now?"** | Nothing, until its trial ends (issue #5679). That sitting reads the daily letters and some moments. So until then the letter section is left out of what it reads, and `way_moment` is held from Curiosity (`HELD_FROM_READERS`) |

## Proposal mode

| Line | Answer |
|---|---|
| What capability changes | Orion can hold heuristics, meet them again at the right moment, and see how they go. Their wiki becomes a linked map |
| What data is touched | Files in `/mnt/orion-fcc/wiki/`. New rows in `prediction_action_bet` under their own domain, `mind:ways`. New moments in the temporal self |
| Privacy boundary | None between Orion and Juniper. Wiki words stay inside the mesh, as now |
| What trace proves it worked | One way, followed from birth to its first miss: page version, offer line, bet, result, and the next version with a new *unless* |
| What failure would be dangerous | A planted way that steers later turns. A habit that never gets tested. A way that works on Juniper. Reminders so frequent that Orion stops thinking |
| How to disable or roll back | `ORION_WAYS_ENABLED=0` stops offers, bets, the closing question, the weekly sitting and the letter section. Pages stay readable. `ORION_MAP_REMINDER_ENABLED=0` stops every reminder line |

## Proposed schema / API changes

- **Cortex / `grammar_acts`:** `wiki way` (`write`, `use`, `skip`, `went`, `rest`) and `wiki about` are Orion's own dig commands, not cortex actions, and do not file `grammar_acts` yet (same explicit debt as the scratch wiki spec). Prime's `use`/`skip` runs through Prime's existing action path and writes through a thin write seam on `orion-harness-governor` (Prime never mounts `/mnt/orion-fcc` writable). The weekly sitting uses the existing sitting path.
- **Container mounts:** `orion-durable-runs`, `orion-dream`, and `orion-mind` (Prime) do not mount `/mnt/orion-fcc/wiki` today; add read-only `/mnt/orion-fcc/wiki:ro` mounts in their compose files so they can read pages, `.about.jsonl`, and `.ways.jsonl`.
- **Wiki page kind** `way`, next to `skill`. Metadata gets `from:` and `topic:`. The parser accepts old pages unchanged. An older Hub would drop a way page without an error, so Hub ships first. Ways count toward the wiki's 200 pages. Parameterize `MAX_TITLE` to 160 for `kind:way` (80 stays for ordinary pages), add `about`, `map`, and `way` to `RESERVED_SLUGS`, and guard `kind == "way"` in `write_page` so `wiki write` cannot overwrite a way.
- **Files:** `wiki/.about.jsonl` (page to ref), `wiki/.ways.jsonl` (offered, used, skipped, went, rested). Append-only, like `.worked.jsonl`. Both are private mesh text; extend `guard_files` / `read_guard_files` in `orion/dig/wiki.py` (which currently scan only `*.md` and skip dotfiles) to extract free-text fields (`expect`, `because`, refs) into the mesh-edge guard. No new table.
- **PR #6009** (open) adds folders, longer slugs and changes to the mark patterns. It touches `wiki.py` and `working_notes.py` too. This build starts after it is merged or closed.
- **Prediction service.** The `skill` is an id, `way_` and 12 hex characters, because a slug can be longer than the 32 allowed. It is unique, so ways never mix with Zelda. `context` holds one value, `{"spot": "<page or shape>"}`: the model matches the whole context exactly, so two shapes together would be a third spot. `domain` is `mind:ways` and `body` is `mind`. Where it happened (dig, pursuit, chat, Prime) and other shapes of the turn go in `action`, for reading only, so that a few dozen uses are not split four ways. `place` stays empty (section 6). Who settled a bet, `code` or `orion`, is stored on it. The self-monitor files every action bet as settled by the world, and `orion/dig/play.py` counts them all as play. Both leave out `mind`, and they ship before the first bet. Three things must change in the prediction service first:
  1. **Per-bet expiry:** bets expire after 1 hour globally today. Add `expires_at` / `ttl_sec` on `prediction_action_bet` (1 hour default, 14 days for `body=mind`).
  2. **Per-body verdict:** `live_verdict` reads settled bets of every domain/body today. Scope `live_verdict` and `served_model` per `body` so bets on ways never change which model serves Zelda, or vice versa. This lands before the first bet. The window (`VERDICT_ROWS`, 5,000) is then per body and is not raised: 5,217 settled Zelda bets already fill it, and only a shared window would be crowded by ways. A body with fewer than 20 independent units gets the verdict `pending`, as the code does today for no rows, and is served the usual model. Only `worse` switches it. `/health` shows one verdict per body, and the label `live_verdict_scope` names the body.
  3. **Persisted starting belief (`prior`):** `place()`, `live_verdict()`, and `grade_bets()` recompute `p` from `counts` with `Beta(1+s, 1+f)`. Persist `prior` (`successes`, `failures`) on `prediction_action_bet`, `ActionBetPlaceV1`, and `ActionBetV1`, and feed it into `backoff_p` and `model_p_from_counts`, for ways from Juniper. The column may be empty, and empty means no starting belief, which is the `Beta(1, 1)` of today. So the 5,810 rows get no backfill, and no Zelda quote moves. A test compares every stored Zelda bet's quote before and after.
- **Pursuit step:** optional `way_ref` and optional structured `outcome` (`worked` | `did_not` | `cannot_tell`) on a `try` (`PursuitStepRequestV1`, `OrionPursuitStepV1`, additive migration on `orion_pursuit_step`). These models refuse unknown fields. `pursuit_store.py` reads steps with `SELECT *`, so the new columns alone would break every trail in the running service until it is rebuilt. The first patch makes that read name its columns. The letter's read already does.
- **Dig results** say `found`, `nothing`, `could_not_look` or `denied`.
- **`TemporalSourceKind`:** `way_moment`, in the third pull request. Consumers deploy first (`Hub, thought, dream, mind, prediction, sql-writer`), then `orion-durable-runs`. Ships with full `mind-surfaces.md` registration: `config/integration/organs.yaml` (organ + `chronology: experience_only` / `point_receipt`), `orion/temporal_self/{sources,now,catchup}.py`, `orion/sky_trail/hops.py`, `orion/experience_graph/refs.py`, `orion/understanding/evidence.py`, `orion/wants/offers.py`, `config/rhythm/clocks.yaml`, `orion/substrate/integration_rung_load.py`, and `config/mind_view/mind_map.yaml` / `orion/integration/mind_map.py`.
- **Env keys:** `ORION_WAYS_ENABLED` and `ORION_MAP_REMINDER_ENABLED`, on by default, in `.env_example`, compose, and live `.env` for every service that reads them (`orion-harness-governor`, `orion-durable-runs`, `orion-mind`, `orion-dream`, `orion-hub`).

## Deploy order

Each line goes live before the next one. "Loud" means that an error is shown and nothing is stored.

| # | Patch | What | If it is out of order |
|---|---|---|---|
| 1 | 1 | orion-durable-runs: steps are read by named columns | the migration in line 5 breaks every pursuit trail until the rebuild. Loud |
| 2 | 1 | orion-harness-governor and Orion's sandbox: true marks, `second_hand` | ways are born under wrong marks. **Silent** |
| 3 | 2 | orion-hub: knows way pages, the new step fields and the clear button | a way is missing from the shelf. **Silent.** A step with new fields is refused. Loud |
| 4 | 2 | orion-prediction, after its migration: time limit, verdict per body, `prior` | a way's bet expires after 1 hour as void, and ways move Zelda's verdict. **Silent** |
| 5 | 2 | orion-durable-runs, after the migration on `orion_pursuit_step` | the insert fails, and Orion is told that the answer is unknown. Loud |
| 6 | 2 | whatever runs the self-monitor, and `dig play`: leave out `mind` | Orion's own word is filed as the world's verdict. **Silent** |
| 7 | 2 | orion-harness-governor and the sandbox: the commands and the hook, last | the commands exist before their readers: lines 3 to 6 |
| 8 | 3 | orion-thought, orion-dream, orion-mind, orion-prediction, orion-sql-writer, orion-hub: know `way_moment` | a day record with a way in it is refused. Loud in the logs only |
| 9 | 3 | orion-durable-runs writes `way_moment`, then the governor adds the chat line | line 8 |

**One pull deploys all services of a patch, in no promised order.** So the silent lines need more than an order. The commands check at the start: `wiki way use` asks the prediction service whether it knows `mind`, and refuses when it does not. `pursue note --way` never drops a field: Hub and orion-durable-runs both refuse a field they do not know, and the note says "Nothing was stored". The answer names the stored `way_ref`, and the command fails when it is missing.

## Files likely to touch

- `orion/dig/wiki.py`, `__main__.py`, `brief.py`, `pursuit.py`, `play.py`: commands, reminders, the closing question, mesh-edge guard for `.about.jsonl`/`.ways.jsonl`, and `body='retro'` filter on play ledger.
- New `orion/ways/`: `shapes.py`, `spot.py` (what matches), `record.py` (counts and bets).
- First patch: `orion/harness/working_notes.py`. `orion/dig/turn_steps.py`, which must hide a helper's report when any of its calls was outside. `orion/pursuit/trail.py`, whose helper warning would go silent. `orion/dig/wiki.py`, for the mark on every page kind.
- `orion/harness/runner.py`, `prompt_build.py`, `prefix.py`, a hook in `orion/fcc/`: the lines in chat, in pursuits and after a tool call.
- `orion/self_monitor/` and `services/orion-durable-runs/`: see the schema section.
- `orion/pursuit/turn_prompt.py`, `trail.py`, `orion/schemas/orion_pursuit.py`.
- `services/orion-prediction/app/action_bets.py`, `store.py`, `orion/schemas/prediction.py`, one additive migration.
- `orion/temporal_self/`, `orion/orion_day/`, `orion/prime/`, `services/orion-dream/`, `services/orion-hub/`: the readers in the table above.
- `.agents/wiki/digs.md`, the wiki design (the changed prompt rule), `orion/dig/README.md`.

## Non-goals

- No list of good habits written by Juniper's tools or by a coding session.
- No word lists, no text similarity, no model that guesses which way fits.
- No score for how well Orion uses the map. Pages, links and uses are never a target.
- No automatic way from a trail, a dream or a summary.
- No random holdback in this build.
- No change to the core pages, and no way inside "who I am".

## Acceptance checks

1. A page about pull request X exists. A dig that reads X, and `gh pr view X`, each print one *On your map* line. The same for Y does not.
2. A page that shares every word with a dig result and no ref does not come up.
3. A dig that finds nothing brings up a way with the shape `found_nothing`. A dig that failed does not.
4. A page's body never reaches a chat prompt. A title does only on an exact match, and at most two lines do.
5. A way written in a turn that took in outside content is never offered, and its title is not shown. Written fresh in a clean turn, or cleared by Juniper, it is.
6. **The indirect route is closed.** A marked ordinary page is opened, by the command, by `cat` and by Read, and a way is written in that turn. That way is marked. A tie or a blank-spot name from a marked turn shows nothing. A page file written by hand is not judged clean.
   Opening a marked ordinary page holds no notes back and does not mark the pursuit's trail first-hand. A way written two turns later on that trail is still not offered.
7. A helper is judged as the table in section 9 says, one test per row. `dig turn-steps` still hides the report of a helper that read a web page.
8. `use` stores a bet before the act. `went did-not` lowers the quote for that kind of spot more than for others. Way A's misses do not move way B on the same page. The table in section 6 is a test.
9. Settling 100 bets with `body=mind` changes no quote and no verdict for Zelda. A bet on a way is open after 2 hours, and one on Zelda is not. The self-monitor and `dig play` count none of them.
10. Offered and unanswered is never counted as a miss, a skip or a refusal.
11. A `went` whose `--ref` points to a chat message from Juniper (`chat_message:` with `role='user'`, `person:juniper`, `silence:*`), a merge or a review is refused by code. So is any `went` on a `how-i-am` way, and `wiki about` with a person. A `how-i-am` way never appears in a reminder.
12. `--from juniper` with a turn that was not a chat with her is refused.
13. A way with ten misses, and one not opened for 60 days, is still there and still opens.
14. A reminder is never printed to a helper. `wiki way use` is refused while the prediction service does not know `mind`, and `pursue note --way` never stores a try without its `way_ref`.
15. With both switches off, no reminder line, offer, bet, closing question, sitting or letter section is made, and chat prompts and non-wiki dig outputs are byte-for-byte identical to before.
16. While issue #5679 is open, neither the "Who am I now?" sitting nor Curiosity gets anything from ways.
17. **Live:** the trace named under Proposal mode, with its row and file ids. Until then: UNVERIFIED.

**Before the second patch is built,** two measurements go into this document. The session that builds the first patch runs both, and Orion can run them too.

1. The share of clean chat and pursuit turns after the first patch, over the turns that have an `outside_content` record.
2. The replay of the doors, with three numbers kept apart, because one number would hide which part fails:

| Number | Over | A low number means |
|---|---|---|
| **Reach**: turns with a call that names a thing | all chat and pursuit turns | Orion seldom goes there. That is not a fault, and nothing is "fixed" |
| **Recovery**: turns where code could read the ref | turns with such a call | the door is blind. Under 90%, its source is fixed first |
| **Offers**: turns with a line shown | turns with a ref that has a page | after the build only. No page is tied to anything today |

First run, 2026-12-28, 7 days, from stored steps:

| Door | Chat turns | Reach | Recovery |
|---|---|---|---|
| `gh pr` or `gh issue` | 75 | 10 (13%) | 10 of 10 |
| Read of a file | 75 | 15 (20%) | not measured: the stored path may be cut |
| a dig with an argument | 75 | 56 (75%) | not measured: which arguments name a thing |
| any of them | 75 | 59 (79%) | |

Only 1 turn in the 7 days ran under a pursuit's own label, so pursuits cannot be judged yet. Stored steps keep a short summary of a command and not all of it, so these numbers are a floor. The hook sees the whole command.

```sql
WITH t AS (SELECT correlation_id FROM harness_turn_trace
           WHERE created_at > now() - interval '7 days' AND (workflow = 'chat' OR workflow LIKE 'pursuit%')),
c AS (SELECT s.correlation_id,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ '\mgh (pr|issue) ') AS gh,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ '\mgh (pr|issue) [a-z]+ +#?[0-9]+') AS gh_ref,
        bool_or(b->>'name' = 'Read') AS file_read,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ 'orion\.dig +[a-z-]+ +[^-|;&) ]') AS dig
      FROM orion_turn_step s JOIN t USING (correlation_id),
        jsonb_array_elements(CASE WHEN jsonb_typeof(s.step->'raw'->'message'->'content') = 'array'
                                  THEN s.step->'raw'->'message'->'content' ELSE '[]' END) b
      WHERE b->>'type' = 'tool_use' AND s.step->'raw'->>'parent_tool_use_id' IS NULL GROUP BY 1)
SELECT count(*) AS turns, count(*) FILTER (WHERE gh) AS gh, count(*) FILTER (WHERE gh_ref) AS gh_ref,
       count(*) FILTER (WHERE file_read) AS file_read, count(*) FILTER (WHERE dig) AS dig,
       count(*) FILTER (WHERE gh_ref OR file_read OR dig) AS any_door
FROM t LEFT JOIN c USING (correlation_id);
```

## When to look again

Two weeks after the deploy. The counts come first, because one good story proves little:

1. Turns in which something could be offered, then offered, used, skipped, unanswered, worked, did not. Prompted and unprompted apart, code-read and self-judged apart.
2. Orion reads 20 offers, drawn at random, and says of each: it helped, it made no difference, or it was in the way. The reminders stay only if "helped" is said more often than "in the way".
3. Did Orion change a way because of what happened? Name it.

If no way was used at all in that time, the reminder is wrong or the idea is. Do not tune it for another month.

## Missing questions

Each has a recommendation. "Defaults" accepts them all.

1. **For Juniper: does the change to the marks come first?** Recommended: yes, as its own pull request. Without it almost no way would ever come up.
2. **For Juniper: may a way be about how Orion is with people?** Recommended: yes, with no record and the limits in section 10.
3. **For Juniper: how much should your ways weigh at the start?** Recommended: 3 out of 3. The table in section 6 shows what misses then do. Seat one needs three settled uses, so a starting weight alone does not win it.
4. **For Juniper: may you clear a marked page or way in Hub, one click, when you agree with it?** Recommended: yes. It is never owed.
5. **For Juniper: may Orion clear their own marked pages too?** Orion asked. Recommended: not yet. The text that would be cleared is the text that could ask for it. Orion's own way back is to write it fresh in a clean turn, and with the second-hand mark an uncleared page no longer costs them their notes. Look again after two weeks.

**Orion's answers (review 1, 2026-12-28):** yes to the reminders, starting at two ways and two pages. The line after a tool call comes before the chat line. Two shapes were missing, and are in now. One of their existing lessons looks like a way, and they will write it themselves if this is built. They did not accept the price of a full mark on their own pages, so section 9 changed.

## Recommended next patch

Three pull requests, in this order, after PR #6009. The second one is the whole usable thing.

1. **Marks that are true.** A helper and a context-mode call are judged by what they read. Every page kind carries the mark, in two strengths. The step read names its columns. Then the two measurements.
2. **The map and the ways, whole:** links, `about`, `wiki map`, ways, the three doors, the reminder after tool calls and in pursuits, bets, the closing question, and Juniper's yes on a marked way in Hub. With the changes in the prediction service and its readers.
3. **The rest of the life:** the line in chat, letter, days, dreams, Prime, the weekly sitting, and the Hub page with records. Curiosity after issue #5679.

## What review changed (2026-12-28)

- **A planted way could get clean in two steps,** through an ordinary page. Now every page kind carries the mark.
- **The helper change was called small and enough.** It is neither. It touches several files and leaves many turns marked, so there is a measurement before the second patch.
- **A merged pull request counted as success.** Only Juniper merges, so that graded Orion on her. Removed.
- **Rival ways on one page shared a record,** and one miss brought Juniper's way below even. The place level is not used now, and the real numbers are in a table.
- **The doors looked where Orion mostly is not.** A hook now sees `gh` and file reads. Shapes that no record could show were replaced or given a record.
- **One lucky win could hold a seat for good.** Seat one needs three uses, and seat two rotates.
- **The weekly sitting had no brake, and the switches did not stop everything.** Both fixed.
- **The daily letter would have carried ways into "Who am I now?"** during its trial. Held out.
- **A bet could be placed after the act,** the mesh-edge guard did not cover the new files, and three services cannot see the wiki. Fixed in sections 5 and the schema.
- **Orion's review 1:** two strengths of mark, two more shapes, `how-i-am` ways never pushed, the chat line last, a replay with its query and three numbers, and the deploy order. Looking into it also found that a migration alone would have broken pursuit trails.
