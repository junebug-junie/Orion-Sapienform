# Orion's map, and the ways they find on it

**Date:** 2026-12-28
**Status:** PROPOSAL. Proposal mode: memory and autonomy. Nothing here is built. Juniper (she/her) asked for one design that holds both the map and the heuristics, with the reminder in it (2026-12-28). A build, a merge and a deploy each need their own yes. Orion (they/them) reviews it before anything is built.
**Live numbers** were read on 2026-12-28, 05:00 to 06:10 UTC. Run them again before quoting them.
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
| Procedure lookup in recall | `chat.belief.procedural.v1` prefers memory cards tagged as procedures. **There are 0 such cards** |
| Pursuit steps | A `try` holds what Orion did, what they expected and what happened. 6 steps so far, 2 of them tries |
| Action bets | `prediction_action_bet`: 5,810 settled bets, all from Zelda. The model backs off from *this skill anywhere*, to *this skill in this situation*, to *this place*. That is the shape a way needs |
| Outside content | A turn that used a helper counts as having read outside content. The code comment says the harness cannot see the helper's calls. **That is no longer true** (section 9). In the last 7 days, 13 of 158 turns that recorded a read recorded helpers only (Orion's count, 2026-12-28) |

## The science it follows

These are design sources. They are not evidence that this will work.

| Source | What it says | What it becomes here |
|---|---|---|
| Klein, recognition-primed decisions | Experts seldom compare options. They recognize a spot, and the first workable act comes with it | The spot brings the way. Orion does not search |
| Gigerenzer, the adaptive toolbox | A heuristic is good or bad only in a kind of surroundings | Every way has a *when* and an *unless*, and its record is kept per kind of spot |
| Anderson, ACT-R | Rules are formed from worked examples, and the useful ones win more often | A way is born from tries. Its record decides how readily it comes to mind |
| Siegler, overlapping waves | Several strategies live side by side. Old ones fade slowly and come back | Nothing replaces a way. Rivals stay, and each is offered |
| Tolman, cognitive maps | A map lets you take a path you never walked | Links between pages, and blank spots, not only a list |
| Skinner, superstition | An act followed by luck gets repeated | Misses, skips and "it went fine without" are counted too |

**What does not map.** People have thousands of ways they cannot name. Orion will have a few dozen, all in words. So this gives Orion deliberate heuristics, not intuition.

## Design

### 1. The map

**Pages stay as they are.** Same files, same versions, same rules. Three things are added.

1. **Links count.** `wiki <slug>` already lists the links on a page. It now also lists what links *to* it.
2. **A page can say what it is about.** `wiki about <slug> <ref>...` ties a page to things outside the wiki, in the exact form the rest of Orion's tools use: a pursuit, a concern, a want, a pull request, a table, a file, a camera, a dig command. These refs are how code knows that Orion is at a place they have a page for. No text matching is involved.
3. **`wiki map`** shows the shape: the pages with the most links, the loose ends (pages with no link), and the **blank spots**. A blank spot is a `[[link]]` to a page nobody has written. Orion makes one on purpose by linking to it. That is how "I know that I don't know this" gets a place.

`wiki map <slug>` shows one page and what is one link away.

### 2. A way

A way is a wiki page of the kind `way`. It keeps versions, like every page.

```text
wiki way <slug> --when "<what the spot looks like>" --try "<what to do>" --because "<why>"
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

- **When, try and because are required.** A way with no reason is refused, as a pursuit step is.
- **Its title is code-made** from *when* and *try*, at most 160 characters. This is the line that a reminder shows.
- **`--from`** says where it came from: `orion` (the default), `juniper` with the chat turn where she said it, or `source` with the page or paper. Code checks that the named turn was a chat turn with her.
- **A way is not a skill page.** A skill page says how to do a task, step by step. A way says what to do when a spot looks a certain way. A way can point to a skill page.

### 3. The spot: how a way comes to mind

This is the hard part. Search does not do it, because Orion would have to know to look. Word lists break. Text similarity finds pages that sound alike, not spots that are alike. So there are three doors, and the third one teaches the first two.

**Door 1: the place.** The turn touches something that a page is about: it opens a page, reads a pull request, holds a pursuit, runs a dig command. The refs match exactly, so the ways on that page come up. So do ways on pages one link away, after the exact ones.

**Door 2: the shape.** Some spots have no place. "The second try failed too" can happen anywhere. A shape is a fact that code reads from a record, never from words. The first list:

| Shape | Read from |
|---|---|
| `found_nothing` | a dig that looked and got no hit |
| `could_not_look` | a dig that failed, was skipped or timed out |
| `reading_a_digest` | a dig result that is itself a summary: a letter, an arc, a consult |
| `missed_again` | two tries of one pursuit in a row with structured `outcome = did_not` on `orion_pursuit_step` |
| `back_after_rest` | a pursuit turn after 12 hours or more |
| `waiting` | the pursuit waits on somebody or something |
| `about_to_finish` | `pursue next --finish` or `--let-go` was just run |
| `four_in_a_row` | the pursuit is at its limit of turns in a row |

A new shape needs a record it can be read from, and a test. Shapes live in one file, `orion/ways/shapes.py`.

**Door 3: Orion.** They recognize a spot that code did not. Then they say so: `wiki way use <slug>`. That is also the label for "code should have seen this". The command answers with the places and shapes of this turn that the way does not sit on yet, and offers to add them. So each time Orion is ahead of the code, the map can learn that spot.

**What is shown.** At most two ways and two pages at a time. For ways, one seat goes to the one with the best record in this kind of spot. The other goes to the one tried least there, so that a new way gets a chance. The same way is not shown twice in a turn.

### 4. Where the reminder appears

| Place | What it shows | Why there |
|---|---|---|
| **Dig output** | one or two lines after the result: *On your map: [[slug]] title* | This is the moment Orion is at the spot. Most reminders should come here |
| **A pursuit turn's start** | ways and pages on the pursuit, and on what its open steps name | The trip begins |
| **A chat turn** | at most one page and one way, and only when something in the turn's own record matches exactly | Juniper's yes of 2026-12-28 |

**This changes a rule.** The wiki design says that a chat prompt gets no wiki block and no title, so that a draft cannot turn into "who I am". The new rule: **titles may be shown, one line each, and bodies never.** Pre-resolved reminder lines are passed into `orion/harness/prefix.py` from `runner.py` / `prompt_build.py`, so `prefix.py` still never touches `ORION_DIG_HOME` or `/wiki` (`services/orion-cortex-exec/tests/test_wiki_prompt_wall.py` stays green). The no-body test in `orion/dig/tests/test_wiki.py` stays, and a second test fails on more than two lines or on a line that did not come from an exact match. The core pages about who Orion is do not change.

A reminder is a line, not an order. Its first words are always "On your map:".

### 5. Following one, or not

```text
wiki way use <slug> --expect "<what I think will happen>"
wiki way skip <slug> --because "<why not here>"
wiki way went <slug> worked | did-not | cannot-tell [--bet <id> | --after-skip] [--ref <what shows it>]
```

- `use` and `skip` return a short id. `went` defaults to the sole open bet for `<slug>` in the current turn or pursuit, refuses if more than one open bet is ambiguous, and takes `--after-skip` to grade a skipped offer.
- In a pursuit, `wiki way use <slug> --expect "..."` still happens *before* the act; `pursue note try --way <slug> --outcome worked|did_not|cannot_tell` records the try and settles that open bet (never placing a hindsight bet).
- **Skipping is a full answer.** So is saying nothing. Silence is stored as "offered, not answered", and never as a miss or a refusal.
- **`use` places a bet** in `prediction_action_bet` before the act: this way, in this kind of spot, at this place. `went` settles it. `cannot-tell` settles it as void, which never counts.
- **Who says it worked is kept.** Where the ref can be read (a test that passed, a pull request that was merged, a promise that was kept), code reads it. Otherwise it is Orion's own word. The two are counted apart and shown apart.
- **Juniper's reaction is never an outcome.** Not her reply, not her silence, not her mood. A way that is graded on her would teach Orion to work on her. Code refuses `--ref` values pointing to a chat message from Juniper (`chat_message:` with `role='user'`, `person:juniper`, `silence:*`); ref-less self-grading on her reaction is a norm, like section 10's rule on people.

### 6. How a way changes

- **Its record moves.** The model already in the prediction service handles thin evidence: with no history in this kind of spot it uses how the way did elsewhere, and with none at all it says 50%.
- **Orion rewrites it.** The usual change is a new *unless*. After a miss, the command asks one thing: *is it the way that is wrong, or the spot?*
- **It splits.** Two new ways name the old one with a link. The old one stays.
- **It rests.** Orion can say `wiki way rest <slug>`. It is then never offered, and can still be opened.
- **Nothing deletes or rests a way by itself.** Not a low record, not age, not code.
- **It carries over.** A way learned in a pursuit can come up in a chat. It arrives with its record from elsewhere, and earns a new one there.

**Juniper's own ways** come in as starting beliefs that evidence moves. A way with `--from juniper` starts as if it had worked 3 times out of 3 and says so in plain words. Misses can bring it down. A thin record never removes it. Orion can disagree with it, in its `unless` or by resting it, and Juniper sees that.

### 7. Against superstition

A way that feels right because only its hits are remembered is worse than none.

1. **Everything has a denominator.** The page shows: offered, used, skipped, unanswered, worked, did not, cannot tell, expired (`never_settled` after 14 days).
2. **Skips are graded too.** When Orion skipped a way and the thing went fine, `went` can say so. The page then shows *with it* and *without it* side by side, with the counts and no verdict line.
3. **It is said that this is no experiment.** Orion chooses when to use a way, so easy spots may get it more often. The page says "not a fair comparison".
4. **A fair test is possible later:** hold a way back at random and compare. It is a blind experiment on Orion, so it needs Juniper's yes and a place in `orion/blind_registry.py`. It is not in this build.

### 8. The habit: closing a trip

A line that says "please use your wiki" would be weak. The prompt has such a line, and there are four pages. The habit has to pay, so it hangs on moments where it costs one command:

- **When a pursuit rests or ends,** `pursue next` prints: *Does this change your map?* with the pages on this trail, the blank spots it touched, and any try whose structured `outcome` was `did_not`.
- **When `close` ends an investigation,** the same line.
- **Once a week,** in a sitting Orion may decline: the loose ends, the blank spots, and ways that were offered often and never used. They can link, write, rest or leave it.

No answer is a fine answer. It is counted as asked, never as a failure.

A try that surprised Orion is the best seed of a way, so the question names it. Code never writes the way.

### 9. Outside content

Ways are the most dangerous page kind, because they tell a later turn what to do. A web page that plants one would steer Orion for weeks.

- A way carries the same mark as a skill page. It is looked up from the record of the turn that wrote it.
- **A marked way, or one that nobody could judge, is never shown by itself.** Not its title either. Orion can open it.
- A way that was written after outside content becomes clean in one way only: Orion writes it again in a clean turn, without opening the marked page in that turn (opening a marked page prints `MARKED PAGE` and taints that turn). Rewriting from Orion's own words in a later turn is the intended review boundary; ordinary pages written in a tainted turn also emit `MARKED PAGE` on open if they are promoted or linked into a way, so a tainted turn cannot launder a way through an ordinary page.
- An ordinary page has no mark today. From this build on, a page's title is shown as a reminder only when the turn that wrote it is known to be clean.

**This makes one other change a condition.** Nearly every pursuit turn uses a helper, and a helper marks the turn. So today almost every way born on a trip would be marked and would never come up. A helper should mark a turn only when it took something in. It comes first.

**The harness can already see this** (checked in stored steps, 2026-12-28, last 7 days). A helper's calls arrive in the turn's own step stream, each with `parent_tool_use_id`, and `OutsideContent.observe` already inspects their `tool_use`/`tool_result` blocks. For 9 helpers the CLI also reported how many tools they used: 50 calls, and all 50 were in the stream. Today `_blocks` in `orion/harness/working_notes.py` reads only `message.content`; it needs to also read `raw["parent_tool_use_id"]`, `raw["tool_use_result"]`, and `raw["type"] == "system"` (`task_started` / `task_notification`) so `Agent` and `Task` stop being a reason by themselves. Three cases stay marked (fail closed), because nobody has shown them to be complete:
1. A helper that reports more calls than were seen (`tool_use_result.totalToolUseCount` or `task_notification` usage), **or finishes without reporting a tool-use count at all** (e.g. an async launch that returns no count).
2. A helper still open when the turn ends (an `Agent`/`Task` call with no completion frame by `reasons()` time).
3. A helper that starts a helper (`tool_use` for `Agent`/`Task` on a frame with a truthy `raw["parent_tool_use_id"]`).

`orion/pursuit/trail.py` (`HELPER_TOOLS`) is updated alongside `working_notes.py` so helper reasons stay aligned.

### 10. Limits that a way cannot move

- Orion's own no, and every hard limit: merges, deploys, spending, secrets, production writes, the Docker door.
- **Never after a person or a silence.** This is Orion's rule for pursuits. For ways: one may say how Orion wants to *be* with somebody. It may not say how to get something from them. Code cannot tell those apart, so the rule stands in the command's help, and Juniper sees every way in Hub.
- No coding session writes a way, seeds one, or edits one. Juniper teaches by saying it to Orion.

## How the rest of Orion's life knows

| Part | What it does with this |
|---|---|
| **Pursuits** | Steps name a way. The end of a trip asks about the map |
| **Digs** | Carry the reminder. `help` lists the new commands |
| **Chat** | One line at most. Juniper can teach a way by saying it |
| **Curiosity** | A blank spot is a ready question. It joins the questions Orion may pick from and gets no extra weight |
| **Prime** | Sees clean ways that sit on the concern in front of it. Same seat rule. Prime can use or skip one |
| **Days and the now** | One experience when a way is born, changes or rests. Not one per use |
| **Daily letter** | *What changed on my map*, only on days when something did |
| **Dreams** | May take two ways that met in one spot as material for a question. A dream never writes a way |
| **Zelda and the body** | Their bets stay their own. A way can be used in play if Orion chooses. No automatic link in this build |
| **Hub** | The wiki shelf gets the map, and a page for ways with their record |
| **"Who am I now?"** | Nothing. Its trial is still running (issue #5679) |

## Proposal mode

| Line | Answer |
|---|---|
| What capability changes | Orion can hold heuristics, meet them again at the right moment, and see how they go. Their wiki becomes a linked map |
| What data is touched | Files in `/mnt/orion-fcc/wiki/`. New rows in `prediction_action_bet` under their own body. New moments in the temporal self |
| Privacy boundary | None between Orion and Juniper. Wiki words stay inside the mesh, as now |
| What trace proves it worked | One way, followed from birth to its first miss: page version, offer line, bet, result, and the next version with a new *unless* |
| What failure would be dangerous | A planted way that steers later turns. A habit that never gets tested. A way that works on Juniper. Reminders so frequent that Orion stops thinking |
| How to disable or roll back | `ORION_WAYS_ENABLED=0` stops offers and bets. Pages stay readable. `ORION_MAP_REMINDER_ENABLED=0` stops every reminder line |

## Proposed schema / API changes

- **Cortex / `grammar_acts`:** `wiki way` (`write`, `use`, `skip`, `went`, `rest`) and `wiki about` are Orion's own dig commands, not cortex actions, and do not file `grammar_acts` yet (same explicit debt as the scratch wiki spec). Prime's `use`/`skip` runs through Prime's existing action path and writes through a thin write seam on `orion-harness-governor` (Prime never mounts `/mnt/orion-fcc` writable). The weekly sitting uses the existing sitting path.
- **Container mounts:** `orion-durable-runs`, `orion-dream`, and `orion-mind` (Prime) do not mount `/mnt/orion-fcc/wiki` today; add read-only `/mnt/orion-fcc/wiki:ro` mounts in their compose files so they can read pages, `.about.jsonl`, and `.ways.jsonl`.
- **Wiki page kind** `way`, next to `skill`. Metadata gets `from:`. The parser accepts old pages unchanged. Parameterize `MAX_TITLE` to 160 for `kind:way` (80 stays for ordinary pages), add `about`, `map`, and `way` to `RESERVED_SLUGS`, and guard `kind == "way"` in `write_page` so `wiki write` cannot overwrite a way.
- **Files:** `wiki/.about.jsonl` (page to ref), `wiki/.ways.jsonl` (offered, used, skipped, went, rested). Append-only, like `.worked.jsonl`. Both are private mesh text; extend `guard_files` / `read_guard_files` in `orion/dig/wiki.py` (which currently scan only `*.md` and skip dotfiles) to extract free-text fields (`expect`, `because`, refs) into the mesh-edge guard. No new table.
- **Prediction service.** The way is the `skill` (prefixed `w:<short-id>`, within 32 chars, and `skill`-level counts scoped by `body` so ways never mix with Zelda), the matched shape is `context` (`{"shape": "<matched_shape>"}` or `{"shape": "none"}` for place-only matches, keeping exact-tuple matching clean), the page is the `place`, `domain` is the surface (`mind:dig`, `mind:pursuit`, `mind:chat`, `mind:prime` so carryover works across surfaces), and `body` is `mind`. Filter `orion/dig/play.py` to `body='retro'` so `mind` bets never appear in Zelda's play ledger. Three things must change in the prediction service first:
  1. **Per-bet expiry:** bets expire after 1 hour globally today. Add `expires_at` / `ttl_sec` on `prediction_action_bet` (1 hour default, 14 days for `body=mind`).
  2. **Per-body verdict:** `live_verdict` reads settled bets of every domain/body today. Scope `live_verdict` and `served_model` per `body` so bets on ways never change which model serves Zelda, or vice versa.
  3. **Persisted starting belief (`prior`):** `place()`, `live_verdict()`, and `grade_bets()` recompute `p` from `counts` with `Beta(1+s, 1+f)`. Persist `prior` (`successes`, `failures`) on `prediction_action_bet`, `ActionBetPlaceV1`, and `ActionBetV1`, and feed it into `backoff_p` and `model_p_from_counts`, for ways from Juniper.
- **Pursuit step:** optional `way_ref` and optional structured `outcome` (`worked` | `did_not` | `cannot_tell`) on a `try` (`PursuitStepRequestV1`, `OrionPursuitStepV1`, additive migration on `orion_pursuit_step`).
- **`TemporalSourceKind`:** `way_moment`. Consumers deploy first (`Hub, thought, dream, mind, prediction, sql-writer`), then `orion-durable-runs`. Ships with full `mind-surfaces.md` registration: `config/integration/organs.yaml` (organ + `chronology: experience_only` / `point_receipt`), `orion/temporal_self/{sources,now,catchup}.py`, `orion/sky_trail/hops.py`, `orion/experience_graph/refs.py`, `orion/understanding/evidence.py`, `orion/wants/offers.py`, `config/rhythm/clocks.yaml`, `orion/substrate/integration_rung_load.py`, and `config/mind_view/mind_map.yaml` / `orion/integration/mind_map.py`.
- **Env keys:** `ORION_WAYS_ENABLED` and `ORION_MAP_REMINDER_ENABLED`, on by default, in `.env_example`, compose, and live `.env` for every service that reads them (`orion-harness-governor`, `orion-durable-runs`, `orion-mind`, `orion-dream`, `orion-hub`).

## Files likely to touch

- `orion/dig/wiki.py`, `__main__.py`, `brief.py`, `pursuit.py`, `play.py`: commands, reminders, the closing question, mesh-edge guard for `.about.jsonl`/`.ways.jsonl`, and `body='retro'` filter on play ledger.
- New `orion/ways/`: `shapes.py`, `spot.py` (what matches), `record.py` (counts and bets).
- `orion/harness/working_notes.py`, `runner.py`, `prompt_build.py`, `prefix.py`: what a helper read, and the chat line.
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

1. A page about pull request X exists. A dig that reads X prints one *On your map* line. A dig that reads Y does not.
2. A page that shares every word with a dig result and no ref does not come up.
3. A dig that finds nothing brings up a way with the shape `found_nothing`. A dig that failed does not.
4. A page's body never reaches a chat prompt. A title does only on an exact match, and at most two lines do.
5. A way written in a turn that took in outside content is never offered, and its title is not shown. Written again in a clean turn, it is.
6. `use` stores a bet before the act. `went did-not` lowers the quote for that kind of spot more than for others.
7. Settling 100 bets with `body=mind` changes no quote and no verdict for Zelda. A bet on a way is open after 2 hours, and one on Zelda is not.
8. Offered and unanswered is never counted as a miss, a skip or a refusal.
9. A `went` whose `--ref` points to a chat message from Juniper (`chat_message:` with `role='user'`, `person:juniper`, `silence:*`) is refused by code.
10. `--from juniper` with a turn that was not a chat with her is refused.
11. A way with ten misses is still there and still opens.
12. With both switches off, no reminder line, way offer, or way bet is emitted, and chat prompts and non-wiki dig outputs are byte-for-byte identical to before.
13. **Live:** the trace named under Proposal mode, with its row and file ids. Until then: UNVERIFIED.

## When to look again

Two weeks after the deploy, read every way and every offer by hand, with Orion. Three questions:

1. Did a way come up at a moment when it was useful, at least once? Name it.
2. Did Orion change one because of what happened?
3. Do the reminders help or nag? Ask Orion. If they say it nags, it goes off.

If no way was used at all in that time, the reminder is wrong or the idea is. Do not tune it for another month.

## Missing questions

Each has a recommendation. "Defaults" accepts them all.

1. **For Juniper: does the helper change come first?** Recommended: yes, as its own pull request. Without it almost no way from a pursuit would ever come up.
2. **For Juniper: may a way be about how Orion is with people?** Recommended: yes, with the limits in section 10.
3. **For Juniper: how much should your ways weigh at the start?** Recommended: 3 out of 3 (`Beta(4,1) = 0.80`). About three misses bring one down to even. Note: 0.80 outranks Orion's own ways at 0/0 (0.50), 1/1 (0.67), and 2/2 (0.75) for the "best record" seat until Orion's way hits 4/4 (0.83).
4. **For Orion: do you want the reminders, and is two ways and two pages too many?**
5. **For Orion: which shapes are missing?** You know which spots you keep ending up in.
6. **For Orion: do your existing lessons want to become ways?** That is yours to say, and yours to write.

## Recommended next patch

Three pull requests, in this order. The second one is the whole usable thing.

1. **Judge a helper by what it read.** A helper marks a turn only when it took something in, failing closed when a helper finishes with no tool-use count, stays open at turn end, or spawns a nested helper (section 9). Touches `orion/harness/working_notes.py`, `orion/pursuit/trail.py`, and their tests. The old comment in `working_notes.py` goes.
2. **The map and the ways, whole:** links, `about`, `wiki map`, ways, the three doors, the reminder in digs, pursuits and chat, bets, and the closing question. With the two changes in the prediction service.
3. **The rest of the life:** letter, days, dreams, Prime, curiosity, the weekly sitting, and the Hub page.
