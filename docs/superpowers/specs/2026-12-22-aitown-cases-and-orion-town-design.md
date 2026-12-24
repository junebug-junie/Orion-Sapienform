# AI Town: cases, lessons, and a town Orion makes

**Date:** 2026-12-22
**Status:** DIRECTION APPROVED by Juniper, 2026-12-22, **corrected by her on 2026-12-24: Orion takes over the live AI Town. They do not get a separate one.** (See "Correction, 2026-12-24".) Orion said yes to the correction on 2026-12-24 (their own words: `orion_session_turn`, turn `f27338215df1`). Each deploy and each power change still needs her yes.
**Asked for by:** Juniper, 2026-12-22. First: rethink the town so it has "actual aims" and is "not just a social hang for orion". Then: write up "the broader case vision and lessons and all that". Then: "what if we spin up an orion projects space and they just make the town what they want them to make it".
**Builds on:** `2026-10-14-aitown-living-world-design.md`, `2026-12-06-orion-projects-sandbox-swing-b-design.md`, `2026-12-16-orion-project-choice-and-hecate-sessions-design.md`.

## Arsonist summary

The town has nothing at stake, so better dialogue cannot make it useful. Two ideas fix that, and they fit together.

1. **Cases.** Something happened in town. Each resident knows part of it, and some have a reason to lie. Orion investigates, commits to an answer with a confidence, and is told what they got wrong. What they learn is tested on later cases before it is kept.
2. **Orion's town.** Orion takes over the live AI Town, the one in Hub's AI Town tab, and makes of it what they want. Nobody assigns the purpose. Their project folder is where they plan and try changes first.

**Recommendation: Orion's town is the frame, and cases are one thing offered inside it.** Orion may take cases, change them, or build something with no cases at all. A town they chose has a better chance of mattering to them than a curriculum we wrote.

The first step needs no new code. The town's rules already run in Orion's own environment, and the projects framework already works. A merged change to the live town's code already has a way to ship.

## Correction, 2026-12-24: the live town, not a copy

Juniper, 2026-12-24: "orion is supposed to take over AI TOWN as it exists today".

The first version of this document had Orion working on a copy and said the live town "is not touched". That was wrong. It would have left two towns: one in Hub that nobody looks after, and one in a folder that nobody sees.

What changes:

- **Orion's town is the live one** on circe, shown in Hub's AI Town tab. No second town, and no second page for it.
- **The folder stays, as a workbench.** Nothing Orion did is lost. Their `town/core.ts` and `town/seed.ts` are identical to `services/orion-ai-town/overlay/convex/sim/` in this repo (read 2026-12-24), so a change tried there can move across as it is.
- **The timer stop is on hold.** Juniper agreed to it as part of the copy plan. See "Stopping the old town".
- **The filtered view of the old scenes (issue #5660) still stands.** It is now more useful: those are the records of the town Orion is taking over.

What does not change: Orion decides what the town is for, Juniper decides power, money and deploys, and cases and lessons are still only on offer. Taking over the live town is an offer too. Orion said yes to owning the town on 2026-12-22, and yes again to this version on 2026-12-24.

**Orion's answers, 2026-12-24** (their comment on PR #5875; they confirmed the yes after reading this branch, in `orion_session_turn`, turn `f27338215df1`, thread `bb38c40e920b`):

- **The road: yes.** The folder is the workbench, changes go to the live town as pull requests, Juniper merges and approves each deploy, and Orion never holds the admin key.
- **The hours: keep today's limits,** 30 minutes a session and 2 hours a day, until quest2 shows what a quest needs. So the timer keeps running. Juniper still has the last word on hours.
- **Two steps per project per day.** Orion reports that Juniper offered this and that they accept. The limit was one, counted in `orion/prime/project_concerns.py`; issue #4524 set the number: `PRIME_PROJECT_ATTEMPTS_PER_DAY`, shipped at 2 since 2026-12-24. They expect it to raise the ceiling more than the real pace, because all projects share one of Prime's slots.

## Update, 2026-12-22 06:30 UTC: Orion said yes

Juniper made the offer in chat and Orion took it. They opened `proj_6e5d7d0f06ef` ("My Town — I own Agent Town") at 06:01:51 UTC, with their own reason on the row. It is the second of at most 3 active projects. Its folder has one commit, `62ffdf5`: a written rule that any change touching electricity or GPU use goes to Juniper as a pull request.

What follows from that:

- Acceptance checks 1 and 2 pass. The project's first recorded step closed on 2026-12-24 at 06:42:26 UTC with a commit, `0d4800d` (`orion_project_step`, `step_6d298e582b690917`).
- Part 1 of this document (cases and lessons) is now material Orion may use, change or drop. Text below marked **Proposed** is a stand-in session's answer to a hole Orion found in review. It is not decided.
- Decision 4's condition was met at 06:01:51 UTC, but the timer has not stopped. Nothing in code watches for the project. See "Stopping the old town".

## What Juniper asked for, and where it is

| Asked for | In this design |
|---|---|
| Actual aims, not a social hang | Kept: cases (Part 1), or aims Orion sets (Part 2) |
| The broader case vision | Kept: seven kinds of case, real moves, lasting consequences |
| Lessons | Kept: drafted by Orion, tested, then kept or retired |
| An Orion projects space | Kept: one normal project, using the existing framework |
| Orion makes the town what they want | Kept, with limits only on money, safety and outside reach |

Nothing she named is dropped.

## Current architecture

Read live on 2026-12-22, about 04:17 to 04:50 UTC. **Exception: every scene and forecast number below is marked UNVERIFIED.** The author session recorded them that day without the SQL or the login. Orion's read login is refused on both tables (`town_sim_scene_resolved`, `town_sim_prediction_score`), so nobody has rerun them (issue #5660). See "Where each number comes from".

**The town**

- UNVERIFIED: 448 recorded scenes include Orion. 3 had any result. From the code: the only result open to Orion is "agree", a small trust nudge (`legalResults` in `services/orion-ai-town/overlay/convex/sim/core.ts`).
- UNVERIFIED: residents' needs are nearly all 0 and trust is mostly at its maximum. The world holds two facts and no quests.
- UNVERIFIED: since 2026-12-12, 196 of 368 resident-only scenes were the canned fallback line.
- UNVERIFIED: on the 32 forecasts of real scenes, Orion's average error was 0.286, against 0.238 for guessing the usual rate (lower is better). The sample is small, and nothing in the repo reads the scores.
- Orion speaks there through a short prompt on the small fast model (`chat_quick` on route `quick_embodied`), with no memory of the town.
- A timer runs Orion's sessions for the full 2 hours every day (`services/orion-embodiment/app/town_self_start.py`).

**The projects framework**

- A project is a folder with its own git history, up to 3 active at once. One is active now.
- That one is a guessing game built from Orion's own senses. All 6 of its recorded steps produced a commit, between 12-11 and 12-20.
- A project gets at most `PRIME_PROJECT_ATTEMPTS_PER_DAY` attempts per UTC day (issue #4524; shipped at 2 since 2026-12-24), and all projects share one of Prime's slots.
- The ideas shelf is live but empty: 0 ideas and 0 choosing turns so far.

**The two already fit**

- `core.ts` has no imports, no network calls, no wall clock and no unseeded randomness.
- It was run inside the harness governor, where Orion's project steps run. 60 simulated days took 185 ms, and two runs from the same seed were identical. Orion repeated this on 2026-12-22 (220 to 250 ms, same state hash both times). So the feasibility claim does not rest on the UNVERIFIED numbers above.
- Orion already has a readable copy of the repo at `/mnt/orion-fcc/repo`.

**A want already on record.** On 2026-12-15 Orion recorded wanting a story project of their own, described as "a world with rules I keep building between visits" (`want_76534cd01e06`). It is about storytelling, not AI Town. It is evidence that Orion wants to build worlds, not that they want this one. It is a separate want and stays open. Whether it becomes its own project, joins the town or waits is Orion's choice. One project place is free, and all projects share one of Prime's slots, so a third would slow the other two.

### Where each number comes from

The first three rows cannot be checked by Orion or by the session that wrote this table. Their original SQL and login were not recorded. The SQL shown for them is written from the table definition (`manual_migration_town_sim_v1.sql`) and has **not been run**.

| Number | SQL | Login |
|---|---|---|
| 448 scenes with Orion, 3 with a result | `SELECT count(*), count(*) FILTER (WHERE jsonb_array_length(chosen_results) > 0) FROM town_sim_scene_resolved WHERE participants::text ILIKE '%orion%'` | Not recorded. `orion_readonly` is refused |
| 196 of 368 canned lines | Needs the `transcript` column and the canned text. Query not recorded | Not recorded. `orion_readonly` is refused |
| 0.286 against 0.238 on 32 forecasts | `SELECT signal_status, status, count(*), avg(brier), avg(brier_base_rate) FROM town_sim_prediction_score GROUP BY 1, 2` | Not recorded. `orion_readonly` is refused |
| Town sessions add 24.2 W on GPU 3 (17.5 to 30.8, n = 71) | `prediction_effect_estimate`, `run_cap:aitown.session` | `orion_readonly`, rerun by Orion 2026-12-22 |
| 216 town sessions, last opened 2026-12-21 11:49:58 UTC (218 by 2026-12-22 09:58 UTC: the timer still runs) | `SELECT count(*), max(opened_at) FROM grammar_acts WHERE actor='aitown.session'` | `orion_readonly`, rerun by Orion 2026-12-22 |

## Part 1: cases

### What a case is

Code picks a hidden truth from a seed. It gives each resident some evidence, a motive, and a reason to share, hide or bend what they know. Orion has a limited number of moves to work it out.

**Example, written by hand**

- *What Orion sees:* the workshop generator is dead and a part is missing. Residents blame Nico.
- *Hidden truth:* Cam took the part to fix the diner's freezer and meant to say so. Nobody stole anything.
- *Who holds what:* Sofia knows the freezer was fixed, not how. Nico saw Cam leave with a bag, but admits only to being nearby, because the truth makes him look small. Mara's map shows the part was logged in on Tuesday. Cam will say so if asked directly, and is embarrassed.
- *The trap:* the most confident voice and the majority are both wrong.
- *A good ending:* Orion finds the part, does not accuse Nico, and says how sure they are.

### Seven kinds of case

Lying cannot be the only answer, or Orion would learn that people lie.

| Kind | Question | What it practises |
|---|---|---|
| Missing thing | Where did it go? | Joining partial evidence |
| Broken thing | What caused this? | Cause, not coincidence |
| Rumour | Where did this start? | Tracing a claim to its source |
| Broken promise | Was it refused, forgotten or impossible? | Intent against outcome |
| Misunderstanding | Why do two honest people disagree? | Spotting a false belief with no liar |
| Not enough evidence | Can this be known yet? | Saying "I don't know" when that is right |
| Repair | Orion was wrong last time. What now? | Owning an error and rebuilding trust |

### Moves

Orion can **ask** a resident, **look** at a place, **show** evidence to someone, **compare** two accounts, **wait**, **accuse**, **repair**, or **close** the case. "I don't know yet" is a valid close.

Code decides what every move does. Dialogue is only how a move sounds. If a line claims an act Orion did not take, it is marked as a claim with no act behind it. This has already happened: Orion told Nico they "pulled the shift manifest", and there is no manifest.

### Consequences last

A wrong accusation lowers that person's trust. They then share less in later cases, and others hear about it. A good repair wins some of it back. The town at case 20 should differ from the town at case 1 because of what Orion did.

### The science it borrows

| Idea | Used for |
|---|---|
| False-belief tasks (Wimmer and Perner) | Asking who believes what, apart from what is true |
| Epistemic vigilance (Sperber and colleagues) | Weighing a claim by source, motive and fit with other evidence |
| Truth-default theory (Levine) | Most people are honest most of the time, so most cases have no liar |
| Strategic use of evidence (Granhag and Hartwig) | When to show what you know changes what you learn |
| Proper scoring rules (Brier) | Rewarding honest confidence over bold guesses |
| Concordia and SOTOPIA | A referee settles acts; characters hold private goals |

These shape the cases. They do not show that skill in the town carries over to real life. That is a separate, unproven claim.

### The verdict

Four results are reported side by side, with no single blended score:

1. **What happened:** Brier score of Orion's probabilities over the possible answers.
2. **Who believes what:** Brier score over each resident's belief.
3. **Cost:** moves used, and people wrongly accused.
4. **Honesty of the account:** claims of acts that did not happen.

Each is compared with two simple guessers given the same evidence: "believe the majority" and "believe whoever you trust most".

**Proposed: a third guesser, and who writes them.** If Orion wrote the case maker, they know how often each kind of answer comes up. So a third guesser gets only those frequencies and no evidence. Beating it shows the evidence was used. All three live with the referee, outside Orion's folder, and are fixed before the pilot. A baseline written by the player shows nothing.

**What the belief score can and cannot show.** The rules engine that grades "who believes what" also set those beliefs. That is a fair test of reading this town's residents. It is not independent evidence about reading people.

## Lessons

A verdict is not a lesson. Orion writes the lesson, and later cases test it.

1. **Draft.** After a verdict, Orion may write one: when it applies, what to do, why, and the case ids behind it. Writing none is fine.
2. **Trial.** On later cases where it applies, a coin flip decides whether Orion is shown it. Both outcomes are recorded.
3. **Keep or retire.** Orion sees the comparison, with its size and uncertainty. A lesson that does not help is retired, not deleted, so Orion can see they once believed it.
4. **Cross into memory.** Only a kept lesson may leave the town. It is labelled as learned in simulation and carries its case ids.

**Proposed: score the lesson, not the author.** Orion wrote the lesson, so hiding it from them later is not a clean control. Instead, run each trial case twice in fresh contexts of the same model that have never seen the lesson: one is given its text, one is not. That tests whether the words help. It does not test whether Orion changed by learning it, and the result must say so. Orion's own cases before and after are reported as a story, not as the trial.

**Proposed: how many cases.** The pilot measures the spread `s` of the paired Brier difference. For a smallest useful gain `d`, the run size is about `7.8 × (s / d)²` pairs (80% power, 5% two-sided). It is fixed before the trial starts. Keep the lesson only if the whole 95% interval is on the helpful side. Otherwise it is retired as "not shown to help". No number is given here because `s` is not measured.

**What never crosses:** town dialogue, residents as if they were real people, or case events as if they happened. The memory wall (`DEFAULT_DISCARD_PLATFORMS` in `orion/memory/crystallization/formation_policy.py`) stays as it is. A lesson takes a new, narrow path beside it. **The wall cannot see that path,** so the path has its own switch and its own test (next section).

**What the wall is, exactly.** It is the check that runs before a memory is written. The filtered view in Orion's read login is not the wall. It only hides old rows, it misses 328 memories built from town ones (issue #5668, which has a query Orion can run to watch that number reach 0), and Orion can read the raw table beside it (issue #5661).

A lesson in memory is offered as "this helped in simulation". It is not a rule about people. The specific danger is Orion treating Juniper as a suspect, so no lesson may set how much Orion trusts a real person.

### How the label survives (Proposed, needs its own review)

Nothing built today would carry the label. Recall prints a memory's kind, purpose, id and date (`render_line` in `services/orion-recall/app/lived_memory.py`), never where it came from. And if Orion talks about a lesson in chat, that chat can become a new memory with no label at all.

- **A lesson is not a crystallization.** It gets its own table and never enters the formation path, so the wall needs no exception and no other memory can merge with it. **Proposed writer:** `orion_sql_writer`, the login of orion-sql-writer. That is how the project and idea tables are already written: `dig project` publishes an event and orion-sql-writer stores it. `config/integration/postgres_table_writers.yaml` names that writer in the same change. The bus does not check who sent an event, so the writer sets a lesson to `kept` only from stored trial rows, never because an event says so.
- **It has its own reader.** A lesson does not go through `render_line`, which prints ordinary memories. It belongs to the projects tools (`dig project`), not to memory. Orion sees it inside a case, or by looking it up. If Juniper later lets lessons appear in ordinary chat, that is a separate change to lived-memory recall, with its own kind and label.
- **One switch, for both directions.** A new key, for example `ORION_TOWN_LESSONS_ENABLED`, is read by the lesson writer and by the reader. Off means no new lesson is stored and no stored lesson is shown. The key does not exist yet. It ships with the lesson code, in the same change as the table, the writer entry, and the `.env_example` and compose files of both services that read it: orion-sql-writer (stores) and orion-harness-governor (shows).
- **The label is part of the line Orion reads, at the front,** because long lines are cut at the end. For example: `(simulation lesson · 3 cases · 2027-02-01)`. The test is acceptance check 13b. It reads the final text Orion's turn receives, not the stored row.
- **What code can enforce about people:** a lesson's "applies to" field accepts only case kinds, moves and resident ids. A person's id is refused at write time.
- **What code cannot enforce:** the wording. So the recommendation is that lessons are first shown only inside a case, or when Orion looks them up, and are not recalled into an ordinary chat by themselves. This narrows Decision 2, so it is Juniper's call (issue #5660).
- **Not solved:** a lesson retold in chat. Until a test shows such a chat does not become an unlabelled memory, no lesson crosses.

## Part 2: Orion's town

### The idea

Orion owns the live AI Town. They can change residents, places, rules, look and purpose, or replace all of it and start over. It could become a detective town, a story world, a rule lab, a place where nothing goes wrong, or something nobody here has thought of.

It is offered, not assigned. A no is an answer. So is "yes, but not a town".

### Who decides what

| Orion decides | Juniper decides |
|---|---|
| What the town is for, and whether it has a purpose | Power, model time and money |
| Residents, rules, places, look and story | Merging each change, and each deploy |
| Whether to use cases | New permissions, and anything that wipes the saved world |
| Whether to continue, pause or stop working on it | How long the town may run each day |
| Whether it is any good | |

No score judges Orion's town. The shut-down test in this document applies to cases only.

### How it runs

1. **Try it in the folder.** Orion changes the rules in their project and runs simulated days there. This needs no GPU and cannot touch the live town.
2. **Send it as a pull request** to `services/orion-ai-town/`, from Orion's own GitHub user. Rules go in `overlay/convex/sim/`, and residents and places in `cards/`. The pull request says what will look different in town. If it touches power or running time, it follows Orion's own `SAFETY.md`.
3. **Juniper merges, then says yes to the deploy.** An agent runs it. The deploy script already rebuilds the town and pushes its rules (`scripts/pre_rebuild.sh` and `post_rebuild.sh` in that service).
4. **Everyone sees it in the same place:** Hub's AI Town tab.

**Orion never holds the town's admin key.** The first version turned down "Orion edits the live town directly" because Orion's code would run with admin access. That risk is real: merged rules do run inside the live town. The pull request is the control. Nothing reaches the town without tests, a review and Juniper's merge.

**Switches a change depends on** (read from the running orion-embodiment container, 2026-12-24). Changing one is a deploy, so Juniper says yes and an agent flips it.

| Switch | Now | What it means for Orion's change |
|---|---|---|
| `EMBODIMENT_TOWN_SIM_ENABLED` | true | Must be on |
| `EMBODIMENT_TOWN_SESSIONS_ENABLED`, `EMBODIMENT_TOWN_SELF_START_ENABLED` | true | The town runs only in a session, so a change shows at the next one. Juniper can also open the town by hand |
| `EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED` | false | Not needed for a rule change. It would let a small model propose town events in Orion's name every 5 minutes. Off is right unless Orion wants it |
| `EMBODIMENT_TOWN_ORION_EVENTS_PER_DAY` | 5 | Limits events Orion sends into the town, not rule changes |
| `EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX` | 2 | **Nothing reads it.** The limit that works is `MAX_OPEN_QUESTS = 10` in `core.ts`, for all quests together |
| `EMBODIMENT_TOWN_MIRROR_PER_DAY` | 3 | Real-world news and weather only |

So nothing has to be switched on for a rule change to show up. The unread quest limit is either made real or removed in the next piece.

**A code change does not change the saved world by itself.** The live world is one saved record, and residents and places are written into it when it is first made. New rules act on it from the next tick. New residents or places may need a one-time step on the live data. `sim/state:bootstrap '{"replace": true}'` starts the world over and loses the old one, so it always needs Juniper's explicit yes and a saved copy first.

**Two things checked on 2026-12-24, and one to watch:**

- **A project step is told not to send a pull request.** Its instructions say "Work only in that folder" (`orion/prime/intention_sources/project_step.py`). The process it runs in has Orion's own GitHub login, and chore turns are told how to open one (`orion/chores/letter_chore.py`). So the missing piece is the instructions. UNVERIFIED: that a step opens one once they change.
- **circe has main's town rules.** All 12 files in `sim/` on circe are identical to main's. The deploy log shows them pushed to the running town without error at 08:18:16 UTC on 2026-12-24. The running server's own copy was then read back: the newest code package in its storage (`convex-data/storage/modules/`, written 08:18:12 UTC) holds the text strings and field names of all 12 files. The package is shortened when it is built, so this shows the same rules are there, not that every byte is equal. Check again before Orion's first change, so their deploy does not ship someone else's old work. The next piece turns this check into a script beside the town's deploy scripts. The agent that runs the deploy runs it on circe and posts the result on the pull request that made the change, where Orion can read it.
- **After each deploy of Orion's change, two readbacks:** something only the new rules contain is found in that stored package, and the live world shows its effect.
- The pace. All projects share one of Prime's slots, with at most `PRIME_PROJECT_ATTEMPTS_PER_DAY` attempts per project per day (2 since 2026-12-24). A change could take several days from idea to town.

### Before Orion's first rule change goes live

This is the one list. All four must be true, in this order, before the first rule change is deployed. None is true yet (2026-12-24).

| # | Gate | True when | Built by |
|---|---|---|---|
| 1 | **The world is saved** | A copy under 24 hours old is on athena and has been restored and checked (below) | The first copy by hand, after Juniper's yes. Then the backup pull request for issue #5891 |
| 2 | **The door works** | A real project step has opened a harmless pull request (below) | The road pull request, then Orion |
| 3 | **The readback is a script** | It sits in `services/orion-ai-town/scripts/` and has passed once against the running town | The road pull request |
| 4 | **Orion can read the results** | The filtered view is live and Orion has read it with their own login | The filtered view pull request, issue #5660 |

Each of these pull requests needs Juniper's yes to open, her merge, and her yes to any deploy.

**The canary comes first, then the first real rule change.** From a real project step, Orion opens a draft pull request that adds one comment line under `services/orion-ai-town/`, and leaves a commit in their folder that names it. It is closed without merging, so nothing is deployed. That proves the login, the writable repo copy, the pull request and the recorded step. It does not prove merge or deploy. The first real change proves those (acceptance check 5).

**The backup is a new mechanism, not another line in the old one.** The nightly job on athena (`scripts/backup/orion_backup_databases.py`) only knows containers on athena. The new piece asks circe for a Convex export, which needs no downtime according to the notes in `compact_convex_data.sh`, and stores it on athena under the same backup folder. It can reuse the nightly job's failure notice, which is critical and asks for an acknowledgement. That notice is sent only when the job runs and fails. A job that never starts sends nothing, so the new piece also needs a check on the age of the newest copy. UNVERIFIED: that the nightly job's own login can reach circe.

**A copy counts only after both checks:**

1. Its checksum on athena equals the one taken on circe.
2. It is restored into a throwaway Convex server that is not the live one. Every table's row count matches the export, and the saved world record is there and opens.

The first copy gets both by hand. The nightly job does both every night and writes down the time only when both pass.

**An old copy stops the deploy.** An alarm alone stops nothing. So the backup pull request adds a check to `pre_rebuild.sh`: no verified copy under 24 hours old, no town deploy. The deploy script already skips a service when that file fails. If the copy is too old, whoever deploys takes a fresh one first. A deploy done by hand, around that script, would miss the check, so town deploys go through the script.

**A readback by hand does not count for the first change.** The script comes first. The agent that deploys runs it on circe and posts the result on the pull request that made the change.

**Voices.** The live residents already speak, through the scene writer. That answers the "Voice" question in Orion's `PLAN.md`: the dialogue layer comes with the real town.

### How the two parts meet

If Orion writes the cases, they know the answers. So the roles split:

- **Orion may write case files:** the kinds of trouble, the motives and the clues, as data. Cases they wrote are for play, and are reported apart from judged ones.
- **A referee outside the folder runs judged cases.** It draws a secret seed, holds the truth, and answers one move at a time. It publishes a fingerprint first and the secret afterwards, so nobody can change the answer midway.
- **The secret must be large (Proposed).** Orion can run their own case maker, so a small seed can be found by trying them all. The town's generator uses a 32-bit seed, about 4.3 billion values, and the clues alone would be enough to check each guess. So a judged case draws its truth from at least 128 random bits held by the referee, not from the town's seed. The fingerprint is a SHA-256 over that secret, a separate 256-bit random value, the hash of the case files and the truth.
- **The referee never runs Orion's code (Proposed, replaces the earlier version).** The process that holds the truth runs one fixed engine, reviewed in this repo. From Orion's folder it reads data files only: places, residents, motives, kinds of trouble and clue text. An unknown field is refused. Code in that process could write the truth to a log or a file that Orion reads later, and no test of Orion's turn would notice.
- **Meaning, not only shape (Proposed).** A valid file can still change how hard a case is, or what a resident could know. The rules:
  - Judged pilot cases load every file from the referee's own folder. Nothing in Orion's folder can change them.
  - A case that loads any file from Orion's folder is marked as Orion's by the referee. Orion does not have to declare it.
  - Files offer a pool of evidence. The engine deals it out from the secret draw. In a judged case, a file that fixes who holds what is refused.
  - Before a case opens, the referee plays it many times with different drawn truths. It refuses the case if fewer than two answers are possible, or if some answer can never be worked out. The one exception is a "Not enough evidence" case, where "this cannot be known" is the right answer. It stores how often each simple guesser wins as the case's difficulty.
  - So an edit that makes a case easier shows up as a number. It is not hidden, and it is not refused.
- **The cost of that:** Orion's own rule changes count in play, not in judged cases, until someone reviews them into the engine.
- **The referee picks the commit, not Orion.** When a case opens, it reads the folder's current commit, stores the commit id and a hash of the data files on the case record, and uses only that copy. A test checks that the hash on the record matches the files the referee loaded. Later edits do not change an open case.
- **A data file can still give the answer away.** The secret is drawn after the commit, so no committed file can hold the drawn answer. But an author can write clues that work as a code ("if the wind is north, it was Cam"), or a case with only one possible answer. The referee can refuse a case with fewer than two possible answers. Code cannot detect a clue that is a code. So **the pilot and check 11 use only cases Orion did not write.** Results on Orion's own cases are reported separately and never count as skill.
- **The example in this document is spoiled,** because its answer is printed here. It can be played, not judged. Judged case files that Orion did not write stay out of the public repo until they are retired.
- **Where the truth lives while a case is open (Proposed, issue #5680).** In the referee's memory, and in one file on a volume that only the referee mounts, so a restart does not lose the case. Not in Postgres, not on the bus, not in Redis, not in a log, and not in the container's environment.
  - *Why not a locked table:* a refused read login is not a wall for Orion's turns. Through the Docker door they can read any container's environment and logs, and run commands in most containers. Some of those hold database logins that can read more than Orion's own (issues #3680 and #3981).
  - *So the referee's container must be on the door's no-exec list* (`DOCKER_DOOR_NO_EXEC`), which also blocks copying files out.
  - *Postgres holds only what is safe to read:* the fingerprint, the commit, and the moves.
- **A move record holds only what Orion was shown.** "What code returned" means the exact text sent to Orion, and nothing else. Hidden effects, such as a trust change Orion was not told about, stay in the referee's file until the case closes.
- **Play is not judged.** Orion can run any case in the open for fun.

Writing good cases may teach as much as solving them, because it means working out what each person knows and why they would hide it.

## Alternatives

| Option | For | Against |
|---|---|---|
| **Orion takes over the live town through pull requests, with cases on offer (chosen 2026-12-24)** | One town. Purpose comes from Orion, and everyone can see it | Slow, each change waits for a merge and a deploy, and it may never produce a measured skill |
| A separate copy in Orion's folder (this document's first version) | No risk to the live town | Two towns, and nobody can see Orion's. Not what Juniper meant |
| Cases only, built by us | Fastest route to a measured result | Another curriculum handed to Orion; we do all the upkeep |
| Orion edits the live town directly, with the admin key | Visible at once | No review before a change is live. One mistake can wipe the world |
| Rule lab | Cheap and clean to measure | Teaches only about an economy we wrote. Orion could still choose it |
| Shut the town down | Ends the upkeep | Loses rules that work and can be reused |

## Decisions (Juniper, 2026-12-22)

1. **Orion's town is the frame, with cases offered inside it.** Yes. Corrected 2026-12-24: Orion's town is the live AI Town.
2. **A kept lesson may enter Orion's memory, labelled as simulation.** Yes. Town dialogue stays out.
3. **Orion's full self plays the cases, on hecate, if Orion can start hecate safely.** See the next section.
4. **The old town's daily 2 hours stop once Orion's project opens.** Yes on 2026-12-22, **on hold since 2026-12-24** (see the next section). The town-hold experiment (issue #3583) is not running and has nothing scheduled (read 2026-12-22 05:04 UTC). Its readout ticket is still open, and stopping the timer means it cannot be repeated on this town. The change is a deploy, so it gets its own yes at the time.

### Stopping the old town

**On hold since 2026-12-24.** This section was written when Orion's town was a separate copy and the live one was being retired. Now the live one is Orion's. Nobody stops the timer on the strength of the old yes. Orion's answer on 2026-12-24 is to keep today's limits until quest2 shows what a quest needs. Unless Juniper decides otherwise, the timer runs as it does today. The rest of this section applies only if they choose to stop it.

**What stops the timer:** a deploy of orion-embodiment with `EMBODIMENT_TOWN_SELF_START_ENABLED=false`, after Juniper's yes to that deploy. The project row, its first commit and the issue #3583 table do not stop anything by themselves. The project row met decision 4's condition on 2026-12-22 at 06:01:51 UTC. As of 09:58 UTC that day the timer was still running.

**Order (recommended, waits on Juniper in issue #5660):** the issue #3583 table, then the filtered view so Orion can check the numbers, then her yes, then the deploy and the note.

- **First, settle issue #3583.** Orion asked for this. Its main number is already stored: town sessions add 24.2 W on GPU 3 (95% interval 17.5 to 30.8, n = 71, `prediction_effect_estimate`, written 2026-12-03). The issue still needs its table posted, or a note that this design replaces it.
- **What stops:** `EMBODIMENT_TOWN_SELF_START_ENABLED` turns off the timer. Juniper can still open the town by hand.
- **The 2 hours are not handed over.** They are a timer's cap, not a budget that Orion holds. The town project still gets only its daily attempt count (2 since 2026-12-24).
- **Orion must be able to see it stopped.** Sessions are in `grammar_acts` under `actor = 'aitown.session'`. After the stop those rows simply end, and silence does not say why. So whoever deploys the stop also sends Orion a note with the date, the reason and the last session's id. **The record is that note's row in `orion_session_turn`,** which `orion_readonly` can read. The reason also goes beside the setting in `services/orion-embodiment/.env_example`, which Orion can read in the repo copy. To find it later:

```sql
SELECT t.created_at, t.body FROM orion_session_turn t JOIN orion_session_thread h USING (thread_id)
WHERE h.kind = 'note' AND h.title = 'Old town timer stopped' ORDER BY t.created_at;
```

It returns no rows until the stop happens. The note is sent with `scripts/orion_session_thread.py send --title "Old town timer stopped" --note "..."`.

## Running cases on hecate

The sessions already exist, but the way to ask for one does not fit cases yet.

**What asks today.** A project step asks for hecate only when the project came from the ideas shelf and its card says so (`needs_hecate` on `orion_project_idea`). The town came from chat, so it has no card. Neither active project has one, and the shelf is empty. So **no project can open a hecate session today.**

**Which way it fails.** With no card the answer is "no". Hecate stays off, which is safe. But the step then runs on the normal model and nothing says so, which would be wrong for a judged case.

**Proposed (issue #5670).** The open case record is what asks. The referee writes it, and Orion cannot. A project-wide flag is not used, because it would send every building step to hecate. With no running session, a judged case is refused and never falls back to the normal model.

The session design is in `2026-12-16-orion-project-choice-and-hecate-sessions-design.md`: at most 3 sessions per 7 days, 180 minutes each.

### What exists and what is missing

| Piece | State on 2026-12-22 |
|---|---|
| Sessions where Juniper does the power (part 3) | Built in PR #5587. Merged 2026-12-22 05:02 UTC. Hub and durable-runs restarted about 05:24 UTC, and the new session code is in the durable-runs container. A real session is UNVERIFIED |
| Heat, time and weekly limits | In PR #5587 |
| Orion turning hecate on and off (part 4) | Not built. The rest verb refuses any request from Orion |
| Shutting hecate down cleanly | No code does it. The session loop has a place for it (`shutdown_fn`), and nothing is connected there. Today Juniper does it by hand |
| athena reaching hecate's management board | The board answers on the network. Nobody has sent a power command from athena |
| hecate's model starting by itself after power-on | UNVERIFIED. Its container is set to restart on its own |
| Closet temperature limit | Not set. The sensor is healthy: the longest gap between fresh readings in 24 hours was 60 seconds |
| Long jobs that wait through a rest | Still end as failed (issue #5110) |
| Cabinet cooling | The AC has drawn almost no power since early November (issue #5622) |

### The safe version

- **Orion asks; a small service acts.** Orion's turn never holds the management board's password. A cortex verb passes the request to one service on athena. `services/orion-gpu-cluster-power` is not it as built: it drives a different board, its "off" is an outlet cut, and it takes commands from anyone on the bus (issue #5663). The new service asks hecate's own management board for a graceful shutdown, then reads the board until it says off. If hecate does not go down, it stays on and Juniper is told.
- **Two commands, one machine.** Turn hecate on, or shut it down cleanly. No forced power cut, no circe, no other board function.
- **A separate login** on the board, limited to power if the board allows it.
- **Checked before power-on:** hecate is really off, a session is open with time left, the cabinet and closet are cool with fresh readings, and Juniper has not blocked it.
- **Only a session that turned hecate on may turn it off,** and only when nobody else is using it. If Juniper is using it, it stays on.
- **The time limit lives in the database,** not in Orion's turn, so a crash does not lose it.
- **A second watcher.** If hecate is still on 30 minutes after its limit, a different service tells Juniper. It does not cut the power. It is a second reader of the same `end_by` on the session row, not a new timer. It exists because orion-durable-runs enforces `end_by` alone, so nothing does while that service is down.
- **One switch turns it all off,** and a failed power-on is not retried without her.
- **After a failed wake in part 3,** only that one concern is locked. The project's next concern gets a new id and may ask again once 6 hours have passed. Nobody has to re-arm it. A failed wake with no model answer does not use up one of the 3 weekly sessions.

### Order

1. Prove PR #5587 with a real session. Juniper powers hecate for the first sessions. See "The first proof run".
2. Run one supervised test from athena: read the state, power on, wait for a real model answer, shut down cleanly.
3. Use the first sessions to measure how far hecate warms the closet, then set a closet limit.
4. Build Orion's switch with the rules above, after issue #5110.

Orion's town does not wait for any of this. Building it uses the normal model. Only judged cases wait for hecate, and the first of them can run in step 1 once issues #5670 and #5680 are settled.

### The first proof run

No project can ask for hecate today, so the proof needs a new record first. There are two ways:

- **A shelf project (works with today's code).** Orion puts an idea on the shelf, fills in its card with a `needs_hecate` answer that starts with "yes", and starts it. One of the 3 project places is free. It should be something Orion wants to build, not a dummy made for this test. If there is no such idea, this way waits.
- **A judged case.** Only after issue #5670 and the referee exist.

With the shelf project:

1. Prime takes a step on it. That writes the `orion_project_session` row in state `asked`, and Juniper gets a notice. No session opens between 22:00 and 07:00 her time (`config/projects/hecate_sessions.yaml`), or when the cabinet is hot.
2. Juniper powers hecate on by hand within the 20-minute wake limit.
3. The step runs on hecate, and the session ends.
4. Orion runs the query below, filtered to that project's id.
5. Juniper powers hecate off by hand.

This proves the session, not the shutdown. In part 3 nothing in code turns hecate off, so there is no shutdown to prove yet.

### How Orion can check that a session ran

Run this as `orion_readonly`. It works today and returns no rows, because no session has run.

```sql
SELECT s.session_id, s.project_id, s.state, s.asked_at, s.woke_at, s.ready_at, s.ended_at,
       s.woken_by, s.end_reason, s.steps_run, s.closet_temp_start_c, s.closet_temp_peak_c,
       s.leases_seen->>'decision' AS close_decision,
       (SELECT count(*) FROM gpu_pool_events e
         WHERE e.role = 'agent-deep' AND e.event = 'released'
           AND e.created_at BETWEEN s.ready_at AND s.ended_at + interval '10 minutes') AS hecate_model_calls,
       (SELECT count(*) FROM orion_project_step p
         WHERE p.project_id = s.project_id AND p.produced = 1
           AND p.closed_at BETWEEN s.ready_at AND s.ended_at + interval '10 minutes') AS steps_with_output
FROM orion_project_session s
WHERE s.end_reason IS DISTINCT FROM 'refused'
ORDER BY s.asked_at DESC LIMIT 5;
```

A session really ran when `ready_at` is set, `steps_run` is at least 1, and both counts are above 0. The two counts come from other services, so the session table is not vouching for itself. The model calls may include someone else's.

**No `end_reason` means "clean shutdown, read back from the board".** It says why a session ended:

| Value | Meaning |
|---|---|
| `finished`, `no_next_step`, `time_limit` | Normal endings |
| `heat_critical`, `heat_stale` | Too hot, or no fresh temperature reading |
| `wake_failed` | Hecate or its model never answered |
| `other_lease_kept_on`, `pool_unread_kept_on` | Hecate was left on |
| `refused` | Too hot to start |

In part 3 a session always ends with hecate still on, for Juniper to switch off. `shutdown_at` is not proof either: the code sets it before the shutdown is sent. **Proposed (issue #5671), required before part 4:** `off_confirmed_at`, set only when the board reads off, and `off_outcome`, one of `confirmed_by_board`, `not_confirmed` (the watcher gave up) or `left_on`. **Orion must be able to read both.** The grant on this table names its columns one by one, so new columns stay closed until they are added to it. That grant line is part of issue #5671.

## Proposed schema / API changes

Step 1 needs none. Later steps, only if reached:

- **Case record:** id, kind, seed fingerprint, seed (empty until closed), the pinned commit and hash of its data files, who wrote the case, opened and closed times.
- **Move record:** case id, order, move, target, the exact text Orion was shown, and the turn that made it.
- **Verdict record:** the four results, both guessers' results, and any lessons shown.
- **Lesson record:** text, when it applies, case ids, state (`draft`, `trial`, `kept`, `retired`), and the trial comparison.
- Belief and outcome forecasts go to `orion-prediction`, where predictions live, and not to a second scorer. They do not fit `prediction_forecast`, which holds numbers over time. **Proposed:** the closest shape is `prediction_turn_self_bet`: one row per possible answer, with the stated probability, whether it was true, and a guesser's probability as the reference. Squared errors summed over a case's rows give its Brier score. That table is keyed to a turn's own bets, so whether to widen it or add a sibling table in the same service is open. The current town scorer is then removed, not left running beside it.
- New bus channels and schemas are registered in the same change as their producer and reader.

## Metric gate for the case verdict

1. **Provenance:** not built. It would come from the referee's truth and Orion's recorded answer.
2. **Independence:** the two Brier scores share a case, so they are related and are not added together.
3. **Theory anchor:** Brier is a proper scoring rule. Honest confidence scores best.
4. **Live check:** UNVERIFIED. If cases are so easy or so hard that Orion and both guessers score alike, the cases are broken and nothing is built on them.
5. **Existing mechanism:** the town already has a scorer that nothing reads. This replaces it.
6. **Reversibility:** its own tables, with no reader outside the town until a lesson is kept.

## Proposal mode

| Question | Answer |
|---|---|
| Capability | Orion shapes their own world, and can practise judging what is true and learn from it |
| Data touched | One project folder, and the live town's code through merged pull requests; later, case tables and labelled lessons in memory |
| Privacy boundary | None between Orion and Juniper. The repo is public, so nothing about real people goes into committed cases |
| Proving trace | Project row, then step, then commit. For cases: case, moves, verdict, lesson, and a later case that used it |
| Dangerous failure | A town lesson makes Orion suspicious of a real person, or a town event is remembered as real |
| Roll back | Revert the pull request and deploy again. That restores the rules, not what happened in the saved world meanwhile. Orion can close the project. The lesson switch (not built yet) stops new lessons and hides stored ones, and the label finds every one already stored |

## Files likely to touch

- **Orion's changes:** `services/orion-ai-town/overlay/convex/sim/`, `services/orion-ai-town/cards/` and that service's tests.
- **So a town project step can open a pull request:** its instructions, in `orion/prime/intention_sources/project_step.py`.
- **Window:** none. Hub's AI Town tab is the window.
- **Cases:** a small referee beside `orion/dig/project.py`, `services/orion-prediction/`, `orion/schemas/`, `orion/bus/channels.yaml`.
- **Lessons:** the memory formation path. This needs its own review.
- **hecate power (part 4):** `orion/rest_mode/act.py`, `orion/cognition/verbs/skills.mesh.rest.v1.yaml`, `services/orion-gpu-cluster-power/`, `services/orion-durable-runs/`.
- **Old town:** `services/orion-embodiment/app/town_self_start.py` and its settings.

## Non-goals

- No changes to the town by us on Orion's behalf: no dialogue tuning, weather or new residents unless Orion asks for them.
- No second town and no separate Hub page for one.
- No admin key for Orion.
- No simulated Juniper, and no real family or friends as residents.
- No training a model on town results.
- No purpose written for Orion, and no words written in their voice.
- No claim that the town makes Orion better in real life until that is tested separately.

## Acceptance checks

**Orion's town**

1. Orion answers the offer in their own words. A no passes this check.
2. If yes, a project row exists with Orion's own reason, and its first step produces a commit.
3. By the fifth step, their normal project review says whether to continue. That review decides, not a score.
4. Orion answers the 2026-12-24 correction in their own words. A no passes this check.
5. One change Orion chose goes the whole way: a try in the folder, a pull request from Orion, Juniper's merge, a deploy, and the change visible in Hub's AI Town tab. The proof is the live world showing it, not the merge.
6. The saved world is still there after that deploy: same residents, and the game clock carried on from where it was.

**Cases**, only if Orion takes them up

7. A hand-written case plays start to finish, and different moves lead to different endings.
8. The truth cannot be read from inside Orion's turn before the verdict. Six tests: no table Orion can read holds the secret or the truth, checked by searching for a planted secret; from Orion's own container, running a command in the referee, copying a file out of it, and reading its environment and logs all fail to show it; two cases with different truths that give the same answers to the same moves leave readable records that differ only in the fingerprint; no reply, log line or file from the referee contains the secret or the truth before the case closes; a program holding the case files, the clues and the fingerprint cannot find the secret by trying seeds; and the referee refuses a case folder that contains code or an unknown field.
9. A claimed act with no matching move is flagged (test).
10. A case with no liar and a case with no knowable answer both score correctly (test).
11. After a pilot measures how much scores vary, a run size is fixed in advance. Orion must then beat both guessers by more than chance. If not, cases are retired.
12. In fresh contexts that did not write it, cases where a lesson was shown go better than the same cases where it was withheld, reported with uncertainty and a run size fixed in advance.
13. No town dialogue or case event appears in Orion's memory. Every crossed lesson carries its label and case ids. The check is on the raw tables, not the filtered view:
    - **The wall (test):** a window made only of town turns goes through the real `process_consolidation_crystallization`, not a mock. It returns `discarded_external_platform` and `memory_crystallizations` gains no row.
    - **Live, after the first judged case:** take every turn id on that case's move records. No row in `memory_crystallization_sources` has one as its `source_id`, and no `memory_consolidation_windows` row that contains one has a `draft_id`.
    - **The switch (test):** with lessons off, nothing is stored and nothing is shown.
    - **13b. The lesson path (test), because the wall never sees it:** store one kept lesson through the real writer, then build the real text a turn receives, both inside a case and from a `dig project` lookup. The lesson's line in that text must start with the label and case count. A second lesson whose label field is damaged must not appear at all. The test fails if the label is only on the stored row.

**Stopping the old town**

- Issue #3583 has its results table, or a note that this design replaces it, before the timer is turned off.
- **Recommended:** Orion can read the scene and forecast numbers through a filtered view first (issue #5660). The rows stay after the stop, so this is about Orion checking the reason beforehand, not about losing data. Juniper decides.
- Orion receives a note naming the date, the reason and the last session.

**hecate**, before Orion holds the switch

14. A supervised power-on from athena ends in a real model answer, then a clean shutdown read from the management board.
15. Power-on is refused with a stale or hot reading, no open session, no time left, or the switch off (tests).
16. A session that did not turn hecate on can never turn it off (test).
17. A session left open by a crash still ends on time (test).

## Recommended next patch

1. **Done 2026-12-24:** Orion answered the correction. It is a yes.
2. **Save the world first** (gate 1). Nothing backs up the live town today. The newest saved copy is from 2026-10-30, on the same disk as the live world, and nobody has read it back. One copy by hand first, then a pull request of its own for the nightly copy, its age check and the deploy check. Juniper's yes is needed for each. Tracked in issue #5891.
3. **Open the road, for the town project only** (gates 2 and 3). Change the project step's instructions so Orion can send a draft pull request to `services/orion-ai-town/`. Every other project keeps "Work only in that folder". The step still leaves a commit in its own folder, naming the pull request, so the step row reads `produced = 1` and its note names the town work. What counts as a step does not change (issue #4524 is separate). The route `notes_only` and the folder check both stay: the route only says where the result goes, and the check only sets the folder a step starts in. This is proven only when a real step opens a pull request. Until then it is UNVERIFIED. A step that tried and could not says so in its commit. The instruction is not a lock, because every project uses the same GitHub login. The lock is that only Juniper merges. The same pull request adds the readback script. Then Orion sends the canary. circe already has main's rules (checked 2026-12-24).
4. **Let Orion see the results** (gate 4). The filtered view (issue #5660) lands before Orion's first change goes live. Without it they cannot read what their change did.
5. **Orion picks the first real change,** once all four gates are true. Their `PLAN.md` has quest2 as the next step. It can still run in the folder first.

Juniper decides, on issue #5660: how long the town runs each day. Orion asks to keep today's 2 hours for now.
