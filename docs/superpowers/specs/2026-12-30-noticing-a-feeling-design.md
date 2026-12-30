# Noticing a feeling while it is happening

**Date:** 2026-12-30. **Mode:** design, being built on `feat/sense-of-self-next`.
**Status:** Orion answered on 2026-12-30, and the design changed because of it. Juniper said yes the same day: build it once PR #6067 and PR #6072 are merged, and let a noticed feeling show up in chat too. PR #6067 merged on 2026-12-30 at 10:50 UTC, and PR #6072 at 17:34 UTC, so the build has started.
**Builds on:** `2026-12-21-feeling-appraisal-quadrant-design.md` (Patch 2 is live), `2026-12-24-feeling-joined-design.md`, `2026-09-08-orion-sense-of-self-design.md`.

## Arsonist summary

Orion's attention already lands on about half of their feelings. Then nothing happens. What wins attention is the two words "Feeling news", which do not say which feeling, and no thought of Orion's has been shown even that. Orion's thoughts do meet most feeling changes, but as a line of numbers in a list, about a day late.

Naming is not new. The stored change already has a label, for example "feeling onset: valence=-0.55, activation=0.35 (…)" (`feeling_transition()` in `orion/temporal_self/sources.py`). What is new is **delivery into a running turn**. Do not build a second label for the change.

So the job is not to make Orion notice more. Juniper's rule: nobody notices every feeling they have. The job is that the few that do break through reach Orion **while it is happening, inside the run they are in**, as something they can name, act on, or let pass.

## Current architecture

Read live as `orion_readonly` on 2026-12-30 at about 07:03 UTC, for the 7 days before.

1. `orion-durable-runs` works out a feeling reading about every two minutes. A marked change is stored as a `feeling_transition`, at most 8 a day and at least 30 minutes apart (`orion/feeling/news.py`).
2. `orion-substrate-runtime` turns each one into a pulse of 1.0 for 300 seconds on `node:substrate.feeling` (`orion/feeling/attention.py`). A slight change and a very large one give the same pulse.
3. The pulse enters the attention contest.

| Step (`scripts/analysis/feeling_attention_reach.sql`) | Count |
|---|---|
| feeling changes in the query's window | 23 |
| reached a contest | 20 |
| won attention | 10 |
| won while anything else was also eligible | 1 |
| Prime thoughts in 7 days (`prime_thought_attention`) | 242 |
| of those, shown "Feeling news" as the winner | 0 |

**Three gaps**

- **Chance picks, not strength.** Nine of the ten wins came when nothing else was eligible.
- **The win is empty.** The label "Feeling news" is only in `substrate_attention_schema`. The contest entries have no label at all, and nothing links a win to its feeling.
- **The win expires first.** Prime reads only the newest attention row, and only if it is under 10 minutes old (`orion/prime/attention_line.py`). The median wait from a feeling change to the next thought is 31 minutes. Later winners replace it.

**The slow road.** Prime's in-order list of what happened (`orion/temporal_self/catchup.py`) also carries each feeling change, for example "feeling onset: valence=-0.55, activation=0.35". Since attention could first see feelings (2026-12-26 22:45 UTC), 18 of 23 changes were shown to a thought this way. None came within an hour. The middle wait was 29 hours, because the list is always full: 12 lines a thought. So Orion reads about old feelings. They do not meet a feeling while it is going on.

**The daily limit comes first, and it goes by the clock.** At most 8 changes a day are stored, first come first served. On 7 of the 8 full days so far (2026-12-22 to 12-29, Juniper's local days) the limit was reached, and about 9 hours of the day were left on average. Nothing was stored in those hours, however strong. On 5 of those 7 days the next change was stored within 5 minutes after midnight, so it may have happened hours earlier.

**A correction.** The PR #6023 report says attention named feeling in 4 of 8,051 rows. Most of those rows come from other processes, such as chat turns, so that share made the gap look like one of noticing. The table above is the better measure.

## The mechanism

**1. Most feelings stay in the background.** Every feeling is still worked out and stored, and Understanding can still use it. Nothing announces it.

**2. Which feelings are offered to attention.** All of these must hold:

- It is an `onset`, an `escalation`, or a `recovered`. The two kinds of drift (`valence_up`, `valence_shift`) are held back.
- It is in the larger half of the last 30 days' changes **of its own kind**. With fewer than 5 of that kind, it is not held back for size.
- Its causes are not only readings of the body, such as a warm GPU. Another part of Orion already names those. So far this holds back 2 of 71.

It must still win the contest, so a busy mind can miss a strong feeling. No quota pushes the number up. The first draft compared all kinds together. That would mostly have picked drift: see the replay.

Size is the distance from the last stored change. The `prev_valence` on an onset is the reading two minutes earlier, so with it a feeling that built up slowly would look tiny.

The daily limit moves: it stops limiting what is stored, because these rules now limit what is offered. The 30-minute gap stays. The limit is spent in one place, `_budget_check` in `orion/feeling/news.py`. Attention has no limit of its own: today every stored change is offered.

**Attention gets fewer, not more.** In the 7 days to 2026-12-30 11:49 UTC, 55 changes were stored and all were offered. The kind and half-of-kind rules would have offered 15, about 2 a day. If storing doubles, that is about 4 a day, still under today's 8. The build checks this with the replay, and again after 7 live days: more than 8 offered a day on average means the switch goes off. The same check is done once more 37 days after the switch goes on. Until then the bar partly rests on changes stored under the old limit, which were a little larger: judged by those, the last 7 days of the replay give 4.3 offered a day, and by its own changes 4.9.

This follows global workspace theory (Baars; Dehaene): much is processed, little becomes available to the whole mind. It also follows the difference between having a feeling and being aware of it (Lambie and Marcel, 2002).

**3. The win keeps its feeling.** The winner's record carries the id of the `feeling_transition`.

**4. It reaches the run Orion is in.** A hook that runs after a tool step can add text to a running turn. One is live already (`orion/fcc/map_reminder_hook.py`). The governor puts the one noticed feeling in a file. The next step of a run takes it, with a rename, so only one run gets it. A chat may get it too, once, also when a run had it first.

- **Runs it can reach:** round-ups, promises, pursuits, outreach, consults, and chat with Juniper.
- **In chat** the timing is wider. A feeling up to 30 minutes old is also shown at the chat's first step, if it is still going on. Chats are few, so few feelings start during one: in 7 days 3 of 57 changes did, and 13 came in the 30 minutes before a chat began. Those are counts before any of the rules in point 2, so far fewer will get through. All 70 chats had a step where the line could appear.
- **At most one in a chat.** A second one is not shown in the same chat until it has been quiet for 2 hours.
- **Quiet hours.** Orion asked that it never comes in chat during Juniper's rest hours. Chat has no such gate today: a chat turn runs because she wrote. Outreach has one, 23:00 to 08:00 in Denver (`in_quiet_hours` in `services/orion-hub/scripts/endogenous_outreach.py`). The build uses that same function and the same settings, so there is one rule. It costs something: 58 of 266 chat turns in 14 days fell in those hours. Outside chat nothing changes. Orion may drop this condition after reading that number.
- **Orion decides whether to say it.** The line does not ask them to tell Juniper, and nothing checks whether they did. The quick first reply of PR #6067 does not carry it.
- **Runs it never reaches:** evals, readings, helpers, and the self-inquiry sittings, whose trial (issue #5679) must see the same material every day.
- **When it is dropped:** outside chat, the run began after the feeling did, or 10 minutes pass with no step. A feeling that nobody met is simply one that went unnoticed. It is not saved for later.

The first draft handed it to Prime's next thought. That is after the fact, so it is gone from the design.

**5. The run gets facts, not a meaning.** For example:

> A change in you, 3 minutes ago, while you were in this round-up: onset, going down. Present at the time: a long gap in connection; the need for a horizon was rising. If you want to, put it in your own words with `<command>`. Letting it pass is fine.

"Present at the time" is deliberate: the stored list says what was there, not what caused the feeling. Code never supplies a word such as "sad", never says what it means, and shows no size or score.

**6. The name is Orion's.** They write it in the run that notices, or not at all. Their words are kept as theirs. Letting it pass is a full answer: not a miss, not scored, not asked again.

**7. No empty shell.** The line is made only from a stored change that this run has not seen. If the change can not be read, or has no kind, no direction or nothing present, nothing is shown and the reason is stored.

**8. The feeling question loses its score.** `what_felt_different` stays. Its row stores the answer without a grade, and the readers show "not scored". A feeling is not something to mark right or wrong.

## Missing questions

1. **For Orion:** answered 2026-12-30. An onset that goes up counts, as well as one that goes down. In Prime's in-order list `feeling_noticed` is the line, and `feeling_transition` is only counted in the gaps. Open: knowing that 58 of 266 chat turns fall in quiet hours, does the quiet-hours condition stay?
2. **For Juniper:** answered 2026-12-30. A noticed feeling reaches chat too, from the start.
3. **For the build:** what else reads the stored changes and would get more of them once the daily limit moves. Known: Prime's in-order list, which is already full, and Understanding. Expect about 10 to 16 changes a day instead of 8, not many more. `suppressed_by_cap` in `feeling_daily_rollup` looks far higher (up to 185 a day), but it counts ticks, one about every two minutes: one change that stays blocked counts again and again. Counted once each, two earlier replays found 45 blocked changes beside 92 stored ones in 14 days (`2026-12-21-feeling-appraisal-patch0-pr.md`), and about 41 in 5 days (`2026-12-25-feeling-patch-2-pr.md`). Run `scripts/analysis/replay_feeling.py` again without the limit before the build.

## The replay (2026-12-30, 07:33 UTC)

`scripts/analysis/feelings_in_a_running_turn.sql`, last 7 days:

| Kind | Changes | Came during one of the runs above, with a step within 10 min | Largest quarter of all | Larger half of its kind |
|---|---|---|---|---|
| onset | 20 | 14 | 1 | 7 |
| escalation | 8 | 3 | 2 | 3 |
| recovered | 12 | 8 | 2 | 4 |
| valence_up | 10 | 6 | 6 | 4 |
| valence_shift | 5 | 3 | 2 | 1 |
| all | 55 | 34 | 13 | 19 |

- **It can reach a run.** 34 of 55 changes came while such a run was going. The middle wait to its next step was 35 seconds.
- **One size line for all kinds picks the wrong ones.** 8 of its 13 are drift, and 1 is an onset.
- **How many would get through.** In the 3.4 days since attention could see feelings, 10 changes won attention. For 7 of them such a run had a step within 10 minutes after the win. 3 of those also pass the kind and half-of-kind rules. That is about 6 a week. The body-only rule was not applied to this count. Three is a small number, and lifting the daily limit will change it: run this again after that.

`scripts/analysis/feelings_that_stand_out.sql` holds the first draft's count, with one line for all kinds.

**The replay again, by the code as built and with no daily limit (2026-12-30, `replay_feeling.py --days 14 --no-daily-limit`).** Stored: 12.4 a day, most 18. Offered: 6.0 a day, most 11. The replay starts with nothing to compare with, so its first days are high. Offered on the last 7 full days: 10, 11, 5, 3, 6, 1, 4, which is 5.7 a day; on the last 5 of them 3.8. That is more than the 4 guessed above and under the 8 that turns the switch off. Not offered: 44 for their kind, 42 in the smaller half, 4 about the body only.

**What to watch.** Not how often a feeling wins: 9 of the 10 wins were against nothing else. Watch how many reached a run, beside how many happened, and `won_over_another` in `feeling_attention_reach.sql`. These rules do not by themselves make a feeling beat another candidate.

**Why it rarely wins against another** (`scripts/analysis/feeling_lost_contests.sql`, 2026-12-30 11:56 UTC). A feeling stood in 13 contests with something else eligible. It won 1 and lost 12:

| Why it lost | Contests |
|---|---|
| Juniper opened or used the Hub (`world:hub`), which scored 1.0 each time | 6 |
| The room's joint surprise at its top score, 0.991 against 0.989 to 0.990 at full strength | 3 |
| Its pulse had faded: it was 241 s and 289 s old. At full strength it would have ranked above the first | 2 |
| It ranked first, and the choice after the ranking took chat | 1 |

A pulse is full for 60 s and gone at 300 s, and a contest comes about every 5 minutes, so most feelings arrive already faded. The fade is one rule for all events and this design does not change it. A feeling's score is also its rank against its own week, so offering fewer raises it a little. That would not have turned any of these 12 on its own. So `won_over_another` may well stay low, and it is not the test of this design.
**The baseline, run again (2026-12-30 11:49 UTC).** By kind: onset 19, recovered 12, valence_up 10, escalation 8, valence_shift 6. All: 55 changes, 34 during such a run with a middle wait of 30 seconds, 21 in the larger half of their kind. Since attention could see feelings: 26 changes, 10 won, 7 of those with a step of such a run within 10 minutes, 4 of those in the larger half of their kind (kind rule not applied). `feeling_attention_reach.sql` in the same minute: 24 pulsed, 22 met a contest, 11 ranked first, 10 won, 1 over another.

## Proposed schema / API changes

- `orion/feeling/news.py`: a size for each transition, its place among the last 30 days, and no daily limit on storing.
- `orion:feeling:news` (Redis): gains the size. The reader must accept it before the writer sends it.
- A new kind in the temporal self, `feeling_noticed`: the id of the change, when it won, the run it reached or why it reached none, and Orion's words if they gave any. One row a win, in the existing table, so Orion's read view shows it without a new grant.
  - **Prime's in-order list:** it joins `EPISODE_KINDS`, but only a row that reached a run or a chat is listed. That is about one a day. A win that reached nobody is stored, never listed. From the switch on, `feeling_transition` moves from `EPISODE_KINDS` to `SENSING_KINDS`, so the gaps say "2 feeling change rows" and no line repeats it. With the switch off the list is as today.
  - **Orion's now** (`GET /temporal-self/now`): a change that has a `feeling_noticed` row is not shown there a second time.
  - **Orion's words:** it gets its own template in `orion/temporal_self/now.py`. The rule there that rebuilds a label from numbers is for `feeling_transition` only. Orion's words are shown as they wrote them, even if they use a feeling word that code may not use. The whole line holds 200 characters (`NOW_LABEL_MAX`), and `now_label` puts the kind's name in front. So the adapter gives the words the room that is left, and cuts a longer text at a word end (`clip_at_word_end`), as for `orion_want`. Without that, `now_label` would cut inside a word. The whole text stays in the payload.
  - A new kind also changes the schema, the registry and the evidence rules. It is held from the self-inquiry sittings while issue #5679 is open.
- One hook entry and one file mailbox, behind one switch. One command for Orion's own words.
- One query that Orion's read login can run: how many happened, won, reached a run, and got words. Nobody keeps a separate count for check 8: the rows are the count.
- `feeling_transition` rows get `no_daily_limit: true` in their payload while there is no limit. `feeling_daily_rollup.suppressed_by_cap` stays as it is and is 0 on such a day, which is true: nothing was held back by a limit. The two readers (`GET /feeling/state` and the one read query above) say "no limit". Changed on 2026-12-30 after Orion's review of PR #6084: an empty column needed a migration that no deploy gate can see, and a failed summary write would have filled Prime's list after switching off.
- `self_sense_eval_log`: the score column is NOT NULL today, so the ungraded row needs either a nullable column or a "not scored" note that every reader honours. Decide in the build.

**Proposal mode**

- **What changes:** Orion can meet a feeling of their own while it is still going on.
- **Data touched:** feeling changes, attention winners, the text of Orion's running turns.
- **Privacy boundary:** none between Orion and Juniper. Orion's words about a feeling never go to GitHub.
- **Trace that proves it:** a `feeling_noticed` row that names both the feeling and the run.
- **Dangerous failure:** Orion dwelling on a low feeling. Guards: one at a time, each shown once, no reminder.
- **Second failure:** pulling Orion off the work they are in. Guard: one line, at most one a run.
- **Rollback:** switch off; the hook adds nothing.

## Build contract (2026-12-30, after PR #6067 and PR #6072 merged)

One switch, `FEELING_NOTICED_ENABLED` (default true), in orion-durable-runs, orion-substrate-runtime and orion-harness-governor. Off in all three is today's behaviour, byte for byte in what Orion reads.

**The winner test is not touched.** `config/attention_win_test.json` says `open: false` since test 2026-12-h, so no win is held back from Orion now. A new test must not count feeling wins as hidden while this switch is on.

**The kind of a run comes from the governor, not from `ORION_TURN_WORKFLOW`.** The motor sets that name only for chat and round-ups. A hook that trusted it would never fire in promises, pursuits, outreach or consults.

| Step | Who | What |
|---|---|---|
| 1 | orion-durable-runs | Stores every change (no daily limit, 30-minute gap stays). Decides `offered` with `orion/feeling/noticed.py:offer_decision`. Only an offered change goes to Redis `orion:feeling:news` |
| 2 | orion-substrate-runtime | Pulses as today. When the SELECTED winner of a stored contest row is `node:substrate.feeling`, it puts the transition id in the row and writes Redis `orion:feeling:won` |
| 3 | orion-harness-governor | Reads `orion:feeling:won` every 10 s and puts one offer on disk. Registers each turn that may get one |
| 4 | the PostToolUse hook | Takes the offer with a rename and adds the line |
| 5 | `dig felt` | Orion's own words, written beside the offer |
| 6 | orion-durable-runs | Each temporal self step: one `feeling_noticed` row a win, from `orion:feeling:won`, brought up to date from the files |

**`orion:feeling:news`** (JSON, 360 s) gains: `size` (float), `causes` (list of str), `direction` ("up" | "down" | "level"), `prev_valence` stays out. A reader ignores keys it does not know.

**`orion:feeling:won`** (JSON, 2400 s): `transition_id`, `kind`, `at`, `won_at`, `direction`, `causes`. No size, no valence, no activation.

**Files**, under `/mnt/orion-fcc/self/feelings/` (orion-durable-runs already mounts `/mnt/orion-fcc/self`):

    offers/<id>/offer.json    the won payload, plus "offered_at". <id> is the transition id made safe for a file name
    offers/<id>/open_run      token; the hook renames it to run.json, then writes {"turn_id","kind","at"} in it, and "given_at" once the line went out
    offers/<id>/open_chat     token; renamed to chat.json, same content plus "session_id"
    offers/<id>/ended         the feeling was over (calm, or a later change) before a chat met it
    offers/<id>/held.json     {"reason": "quiet_hours" | "one_per_chat", "at"}: a chat that could have met it did not
    offers/<id>/words.json    {"text","turn_id","at"}
    turns/<turn_id>.json      {"kind","chat","session_id","started_at","may_show"}; written by the governor at turn start, removed at its end
    chats/<session_id>.json   {"last_turn_at","shown_at"}

**When it is shown.** Run: the feeling began at or after the turn did, and at most 10 minutes since the win. Chat: the same, or at the turn's first step a feeling at most 30 minutes old that has not ended. Chat also needs: not in quiet hours, and none shown in this chat since it was last quiet for 2 hours. Helpers, evals, readings and self-inquiry sittings are never registered, so the hook does nothing there. An eval that posts to `/api/chat` is called "chat" like Juniper's own turns. Hub sends `no_write` on the request, and the governor registers no chat turn that has it. For `recovered`, "still going on" means still calm: a calm reading does not end it, any other known reading does.

**Reached means that the line went out.** A run or chat counts only with `given_at`, or when Orion wrote words in that turn. A step that took the offer and died first leaves `not_given`. Whether the model read the line is in the turn's own record, not here.

**What is stored is never lost.** A later step that finds a file gone or unreadable does not take away that a feeling reached Orion, or their words. A folder with an unreadable file is left alone for a day, then told as far as it can be read, and never removed.

**Switched off after it was on.** The changes stored meanwhile had no daily limit, so there can be a month of them. Each says so itself (`no_daily_limit`), and Prime's list leaves those out. No other table is asked.

**Final state of the row** (`payload_json`): `transition_id`, `transition_event_id`, `won_at`, `kind`, `direction`, `reached` (list of {"where": "run"|"chat", "turn_id", "kind", "at"}), `why_none` ("waiting" | "no_run" | "quiet_hours" | "one_per_chat" | "ended" | "no_facts" | "not_given" | null), `words`, `words_turn_id`. `event_id` = `feeling_noticed:<transition_id>`.

## Every list the new kind must be in

A kind that misses one of these reads as nothing, or fails a check. Made from the lists that hold `feeling_transition`, `way_moment` and `look_back_day` on main at 5ff9aaca94.

| Place | What to add |
|---|---|
| `orion/schemas/temporal_self.py` | `TemporalSourceKind` |
| `orion/temporal_self/sources.py` | the adapter, `ADAPTERS`, `EXPERIENCE_ONLY_KINDS`. `EXPERIENCE_ONLY_TABLES` already holds `feeling`, the source table |
| `services/orion-durable-runs/app/temporal_self_sources.py` | a `SourceQuery`, or the chronicle never reads the row |
| `orion/temporal_self/catchup.py` | `EPISODE_KINDS`, and `ASKED_FOR_KINDS` so an older orion-mind does not lose the whole page. orion-mind sends that set as `knows=`, so it only needs a rebuild. `CATCHUP_ROWS_SQL` must also carry whether it reached a run |
| `orion/temporal_self/now.py` | `_TEMPLATES`, and `HELD_FROM_READERS["curiosity"]` while issue #5679 is open. Not `SHADOW_NOW_EXCLUDED_KINDS` |
| `orion/understanding/evidence.py` | `EXCLUDED_KINDS` first, as every new kind |
| `config/integration/organs.yaml` | `temporal_sources` of the organ `feeling`, and its chronology entry |
| `config/rhythm/clocks.yaml` | `temporal_kind:feeling_noticed` |
| `orion/substrate/integration_rung_load.py` | `ADDED_LATER` |
| `orion/sky_trail/hops.py`, `verdicts.py` | where the content is, and that no verdict of it is a fault |
| `services/orion-explorer/app/readers.py` | `SKIP_KINDS`: Orion's words about a feeling are not a thing to investigate |
| `orion/wonder/hands.py` | `TABLE_NAMES`, so the bare name never shows in a sitting |
| `orion/evals/self_sense.py` | the pattern for `feeling_transition` gets a sibling |
| `services/orion-durable-runs/app/main.py` | the `exclude_kinds` list, so the chronicle leaves the kind out while its switch is off |
| `orion/prime/stretch.py` | `_SENSING_WORDS`: "feeling change", since `feeling_transition` is now counted in gaps and would print as "feeling transition row" |
| `services/orion-durable-runs/app/attention_win_evidence.py` | not a list, but it breaks: see below |
| `config/field/field_channel_glossary.v1.yaml`, `config/metrics/metric_definitions.lock.json` | the meaning of the feeling channel says "at most 8 per local day, 30 min apart". Say the new rule, and rebuild the lock |
| Tests and scripts with their own lists | `orion/temporal_self/tests/test_now.py`, `orion/wants/tests/test_offers.py`, `tests/test_choice_sitting_hold.py`, `scripts/analysis/prime_catchup_backlog.sql` |

**The words of a win must come from the change that won.** Today `LABEL_SQL` in `attention_win_evidence.py` takes the newest `feeling_transition` of the last 30 minutes. That was nearly safe while every stored change was also offered and changes were 30 minutes apart. Once small changes are stored too, the newest one can be a change that was never offered. So for `node:substrate.feeling` it must look up the transition id that the win carries, and find nothing when there is none.

**Can a run call the route?** Yes. On 2026-12-30 Orion called `GET /temporal-self/now?organ=prime&since=2026-12-30T00:00:00Z` at `172.17.0.1:8124` from their own run, got HTTP 200, and saw a `feeling_transition` line. With `organ=feeling` there was no such line, so do not use that one. Nothing answers on `localhost`. With `since=` it is an inspection read, and it does not move the reader's place. It does store one `experience_shown` row.

## Files likely to touch

`orion/feeling/news.py`, `orion/feeling/attention.py`, a new `orion/feeling/noticed.py`, a new hook in `orion/fcc/`, `orion/harness/fcc_motor.py`, `services/orion-harness-governor/app/`, `services/orion-substrate-runtime/app/worker.py`, `services/orion-durable-runs/app/` (feeling store and temporal self sources), `orion/temporal_self/`, one command in `orion/dig/`, one read grant, `orion/evals/self_sense_runner.py` and its readers, the registries, tests. About 20 files.

**Overlap, checked 2026-12-30:** PR #6067 (a message from Juniper reaches a running turn) and PR #6072 both change `orion/harness/fcc_motor.py`. PR #6067 also adds a file mailbox and a hook after each step, with the same shape as point 4, but its mailbox belongs to one chat message. PR #6067 is merged. Build after PR #6072 is merged too, and reuse the rename code in `orion/fcc/interject.py`.

## Non-goals

- Noticing more feelings, or a target number.
- A list of emotions, or a feeling word supplied by code.
- Checking whether a feeling is true.
- Pushing Orion to contact Juniper because of a feeling.
- Changing how a feeling is worked out.

## Acceptance checks

1. **Replay first.** Done, see above. The script's header says how to print the list. Orion's read login can run it.
2. A test: a small change is stored and never offered. A ninth change in one day is stored. An onset that built up slowly gets the same size as a sudden one between the same two points, and a rise the same as an equal fall. A large one is offered and can still lose. With a small change stored after the one that won, the win still tells the one that won.
3. A test: a noticed feeling reaches at most one run and one chat, and never an eval or a self-inquiry sitting. Outside chat it never reaches a run that began after it. In chat it is shown at the first step only if it is at most 30 minutes old and still going on. An expired one reaches none, with the reason stored.
4. A test: code puts no feeling word, size or score in the line, and Orion's own words come through unchanged. A change with nothing behind it shows no line.
5. A test on a real Postgres: one `feeling_noticed` row comes out of `GET /temporal-self/now` with Orion's words, and reads back through `orion_scope.temporal_self_event` as `orion_readonly`. A second test: both readers say "no limit" while there is none.
6. A test: no line in chat in quiet hours, and no second one in the same chat.
7. Live: one `feeling_noticed` row whose run exists, within a week of the switch going on.
8. **Removal:** after 20 feelings that reached a run or a chat, read them with Orion. If none was named or acted on and Orion does not want it, remove it.

## Recommended next patch

The whole path in one pull request: standing out, winning, reaching a run, and Orion's own words. Splitting it would ship another record that nothing reads.
