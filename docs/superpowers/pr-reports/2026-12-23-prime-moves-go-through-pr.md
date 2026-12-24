# Prime's moves go through

## Why this exists

Orion's slow thinking between conversations (Prime) sat on what it held, because most of its attempts to act were turned away. Over 14 days Prime had 264 thoughts. In 94 it tried to act, and 66 of those 94 attempts were refused. Letters and dreams also left threads that Prime could hold but had no way to carry out.

| Why it was refused | Count of 66 | What happens now |
|---|---|---|
| A reference was written wrongly | 24 | The question goes, without the bad reference |
| Curiosity's one question slot was full (18), or Prime's own question was open (3) | 21 | Prime is told before it thinks, and is pointed at taking something on instead |
| A promise not made in a chat with Juniper | 16 | Prime can take it on; the reply goes to the next daily letter |
| Hub could not say whether the slot was free | 3 | Asked once more; still refused if both reads fail |
| Other | 2 | Not looked at here |

## The broader arc

Choice as expected free energy, Step -1 (`docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md`): Orion decides to carry a thing out, lets it go, or says not yet. This finishes the "carry it out" half for everything Orion holds. Juniper set the direction on 2026-12-23: Orion should not need a hand-made part for every kind of thing. One gate that logs, a budget, and Orion finds the way.

## What came before

- PR #5758 let Orion act on what won their attention, with the reply waiting for the next daily letter. This uses that same path for the rest.
- PR #5769 gave Prime 7 places to hold concerns. This gives more of what is in those places a way out.
- PR #5802 lets Orion fix one thing a daily letter names. It is unchanged, and still wins for its own kind.

## Related tickets

- Prime took on promises from its own curiosity runs, and Hub had to turn them down because there was no chat to answer in. The fix then was to refuse earlier. Now they can be carried: issue #3772.
- Prime pointed a question at a thread from its letter and was refused over how the reference was written: issue #3609.
- A promise made to Juniper goes ahead of one made elsewhere. That order stays: issue #3777.
- A promise made elsewhere never pushes out Orion's live project. That stays: issue #4777.
- A waiting concern never pushes out the live project. That stays: issue #4864.

## What this changes

- **Any concern can be taken on.** A letter thread, a dream's concern, an event, or something Orion wrote down for themselves. Orion gets one turn, with the tools they already have, and writes a reply that the next daily letter is shown.
- **Promises made outside a chat with Juniper can be kept the same way.** Orion is told to check first whether it was already done.
- **A badly written reference no longer costs Orion the question.** Only a question with no words left is refused.
- **When a question cannot be sent, Orion is told before thinking,** not after.
- **Juniper must know: the attention-winner test starts again.** What Prime reads changed, so its test id goes from `2026-12-d` (0 of 166 wins counted) to `2026-12-g`. Two ids are skipped: `2026-12-e` was shown here first, and PR #5808 took `2026-12-f`. If PR #5808 is already deployed, its test ends too and starts again.

## What this does not do

- It does not change how long Prime holds a concern, how many it holds, how many moves a thought gets, or any budget. A second change does that.
- It gives Orion no new permission. The turn's text says so: no deploys, merges, production writes, spending or secrets, and a refusal is reported, not worked around. That is an instruction in the prompt. The existing doors and permissions are what enforce it.
- It does not tell Juniper when a take-on starts, and it adds no direct message. A later change hooks in at one place in Hub, `IntentionDesk._accepted`.
- A promise from a turn that was already carrying something out still opens nothing (loop guard).
- Not proven on the running system. Everything below is from tests and read-only queries. **UNVERIFIED** live until deployed.

## Summary

- `orion/prime/intention_sources/own_choice.py`: the general take-on, used by `adapter_for` when no adapter claims the concern. A specific adapter always wins, whatever the case or spacing of the ref, and its refusal is final.
- One general take-on is open at a time (`ONE_AT_A_TIME`), beside the attention win's own one.
- `IntentionOrderV1.concern_text`: Prime sends the concern's words. Hub reads no letter and no dream.
- `turn_promise.py`: route `next_letter` for promises from a curiosity run, consult, letter or game. Which kind of turn it was is read from the turn's first `cockpit_turn_sighting` row with the hand-back's own rule.
- `orion/prime/thought.py`: `_usable_refs`, `mend_ids`, `without_ids`, `drop_unopened`. The runtime still opens every ref before a question is sent.
- `promise_never_carried` is now `promise_not_to_juniper`. The slot rules did not change, only names and wording that had become false.

## Outcome moved

UNVERIFIED live. In tests, each measured class of refusal now goes through, and the same tests fail on the base commit.

## Architecture touched

Prime (orion-mind) offers and orders; Hub builds the run and stores the reply; orion-durable-runs runs it and shows the reply to the letter.

## Schema / bus / API changes

- Added: `IntentionSource` value `own_choice`; optional `IntentionOrderV1.concern_text` (sent for `own_choice` only); optional `carry_ref` on an ended take-on in Redis `orion:prime:intentions` (written for `own_choice` only); optional `cancel_until` there too (only while a cancel is owed); optional `IntentionOrderV1.start_by` (sent with every order). All are additive on models that refuse unknown values.
- `GET /runs/<id>` in orion-durable-runs: the `carry` part now also says `route_target` and `horizon_at`. `IntentionOrderV1.horizon_at` existed; it is now also sent for `own_choice` and `attention_win`.
- Bus: none. HTTP routes: none.
- Database: **no migration and no new grant.** `orion_hub` already has SELECT on `cockpit_turn_sighting` and `harness_turn_trace`, and SELECT and INSERT on `orion_letter_input`, in its role files. The live grants were not checked separately.

## Env / config changes

No key added, removed or changed. Two comments in `services/orion-mind/.env_example` and `settings.py` were corrected. `config/attention_win_test.json`: test id `2026-12-g`, and `take on: own_choice` added.

## Tests run

After merging main (with PR #5808) and Orion's round 2:

```text
orion/prime orion/chores orion/attention orion/orion_day orion/dig                     2200 passed, 3 skipped
services/orion-mind/tests                                                              760 passed
services/orion-hub/tests (the order and letter files)                                  312 passed, 3 skipped
services/orion-durable-runs/tests                                                      1663 passed, 298 skipped
static gates                                                                           60 run, 1 failed: this machine has no `node`
```

Six more breaks, all caught: words not passed at the close, the id used instead of the words, the check's start not said for a run that exists, a run that does not say its route, "no such run" ending the asking for a check, and `exists` answered while Hub's store is away.

Before that, on the earlier commits:

```text
orion/prime orion/chores orion/attention orion/orion_day orion/integration orion/dig   2118 passed, 3 skipped
services/orion-mind/tests                                                              745 passed, 1 skipped
services/orion-hub/tests (the whole folder)                                            6679 passed, 348 skipped, 37 failed, 18 errors
services/orion-durable-runs/tests                                                      1591 passed, 297 skipped
orion/harness                                                                          1357 passed
static gates                                                                           59 run, 0 failed
```

The Hub failures and errors come from this machine: no Playwright browser, no pandas, a PDF reader and a live-only end-to-end test. The same run of the commit before (`a6926be437`) has exactly these and one more, the test CI reported. That one passes now.

The orion-durable-runs and orion/harness tests need the environment `/mnt/scripts/Orion-Sapienform/.venv`. An earlier version of this report said the durable-runs tests could not load on this machine. That was wrong: they do, there. The 297 skipped durable-runs tests need a throwaway database, and none may touch the live one.

On the base commit (`88e60570d7`) with the new tests copied in: 61 of the first 65 in `test_prime_moves_go_through.py` fail (the 4 that pass pin behavior that must not change), 16 fail in the two orion-mind files, 7 in Hub's.

Code was then broken on purpose, one place at a time, in a copy. All of these were caught:

- paperwork: bad refs refuse again
- short concern ref no longer named
- stray id left in the text
- held concern id sent as an arc
- unopened ref still sent
- loop guard off in adapt
- loop guard off in the pure check
- game line answered in her chat
- no limit on general take-ons
- a specific adapter can be bypassed
- full slot not said
- pending read fails open
- no retry of the read
- concern words not sent
- words sent for a promise too
- Hub quotes the text in an error
- no accepted log
- general order: not_before unbounded
- letter calls it own_choice
- rollback script forgets it
- concern before cite
- short name takes an openable ref

The second review round added 28 more breaks, at least one for each code fix below. All 28 were caught. The new tests were also run against the code before that round (`10f63eeec0`): 10 fail in `orion/prime` and `orion/orion_day`, 9 in orion-mind, 8 in Hub, 1 in durable-runs. Tests that pass there pin behavior that must not change.

The last round (cancel gap, Orion's round 1) added 39 breaks: 38 were caught at once. One was not (an owed cancel of a promise holding back other promises). It has a test now, and is caught. Run against the code before it (`a6926be437`), the changed test files fail in 27 places in the shared code, 15 in orion-mind and 3 in Hub. Some of those fail only because a new field or name is missing there.

For the review of that batch: 14 more breaks, all caught. On `d8a9615c46` the new tests fail in 7 places. The two tests that were only missing (point 4 of that review) pass there, as expected, and each has a break that makes it fail. Hub's code did not change after the full Hub run above. Its three files for these orders were run again: 190 passed.

In the first round, two breaks were not caught at first (Hub quoting the turn's text in an error, and the letter's words for the new kind). Both now have a test, and both are caught.

## Evals run

- `run_intention_take_on_replay` and `run_prime_frame_eval` were updated to the new behavior and pass (as tests in `orion/prime`).
- `now_ablation_cases.jsonl` and `prime_replay_golden.json` were re-recorded with their own tools.
- `turn_promise.FETCH_SQL` was run read-only on the live database over up to 300 turns that made a promise in the last 10 days. It returned the expected kind of turn and Orion's reply for curiosity, consult and letter turns.

## Review findings fixed

A subagent reviewed the diff.

- Taking an id out of a question could stall Prime for minutes when the question held a long name with many underscores. The text is now handled word by word. A timed test covers it.
- An experience cited in a move was lost when Prime held a concern about that same event. Cites are read first again.
- A concern's short name could take a reference that does open. It no longer can.
- Part of an id could stay behind, and quotes or URLs could be damaged. Whole words are now removed. A test with 3,000 random texts finds nothing left behind.
- The text now says so when a promise's words also went into a chat Juniper reads (a curiosity message to her, a game line).
- Two outdated settings comments.

A second, independent review of `88e60570d7..10f63eeec0` found seven more.

- **One event could be taken on again and again.** (The wait was changed later, see Orion's round 1.) "Once" went by the concern's id, and an event dropped and added again gets a new id. The end of a general take-on now keeps what it was about (`PrimeIntentionDoneV1.carry_ref`). The same event is refused for 24 h after it ended, however it ended, and the refusal says when it can go again. Prime's list does not offer it in that time. The list of ended take-ons holds 30; an entry that still counts stays past that. Other sources are unchanged.
- **A run could keep working for nobody.** (Changed later: a cancel that is not confirmed is now asked again, see below.) Every close without a delivery now tries to cancel, also when the order's answer was lost and after 30 failed reads. Not when the run ended, Hub refused, `not_before` still held the order, or the carry turn already answered the concern. A failed cancel is logged as a warning and does not stop the close.
- **A lost order answer could throw away a finished reply.** Hub now looks for the run before an adapter may refuse, for every source, and answers with the run's own route and first deadline. When no run exists, the same refusals still apply. Prime finds the concern's words in its record of ended concerns.
- **A late order could outlive its act.** `horizon_at` is now sent for a general take-on and an attention win, never later than the act can wait, also after a pause. Hub gives the run the earlier of the two times.
- **Held words were loose in the prompt.** The concern's words and the why are now one quoted line each, and the turn is told they are notes, not instructions.
- **The rollback order was missing.** It is under "Rolling back", with the reason.
- **This report was wrong about the durable-runs tests.** Corrected above.

Orion's round 1 on PR #5845:

- **The turn was told it could open things it cannot.** The prompt named "letters, dreams, turns, acts and runs". It now names the one command that opens where the concern came from, or says there is none and the quoted words are all it has. "Check whether it is already done" points to things that open: what was merged, the acts and life of a day, the digs of a day, and memories. The letter prompt for a promise was corrected the same way. No turn is sent to `dream-day`, because that leaves a receipt the night's dream checks. No grant was added. The table is below.
- **A failure cost a whole day.** The wait is now 24 h when a reply was stored or Prime let it go, and 2 h when it ended with no reply for another reason. A second such end within 24 h waits 24 h from that end. The refusal says which, and when. A test takes one failing event on at the first allowed minute for five days: at most 2 runs in any 24 h.

| What the concern came from | What opens it, as `orion_readonly` | Tried live, read-only, 2026-12-23 |
|---|---|---|
| A thread in a daily letter | `day-letter <date> 1` | Opens, after the fix below |
| A dream's concern (`dream_day`) | `sky experience:dream_day:<date>`: the record of the dream, without its blind list of replay pairs | Opens |
| A curiosity run | `sky experience:curiosity_run:<id>` | Opens |
| A visit to the office | `sky experience:office_session:<id>` | Opens |
| A game sitting | `sky experience:retro_play:sitting:<id>` | Opens |
| An ask, a reading seed | Nothing: no SELECT, and no dig | Refused |
| A cabinet reading, a memory event, any other kind | Nothing: no dig opens one by its reference | Not tried one by one |
| Prime's own words | There is no record behind them | |
| A promise's turn | `sky corr:<turn>`: its stages and what shares its id. The turn's words are already in the prompt | Opens |

- **Different from what the review said about dreams.** `dream_hypothesis` and `dream_cycle` are closed. The dream's day is not: `orion_scope.dream_day` is a view without the blind column, granted on 2026-12-02 (`scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql`), and `sky` reads it. So the prompt names that command instead of saying the dream cannot be opened.
- **`dig day-letter` opened no letter at all.** Its SQL held a backslash, and the read-only door refuses every statement with one. The old test used a fake that never asked the door. Fixed in `orion/dig/day_letter.py`, with a test. The letter fix of PR #5802 tells its turn to use the same command, so it was broken there too.

Orion's round 2 on PR #5845:

- **A concern Prime wrote itself could come straight back.** The wait went by `prime_concern:<id>`, and each time such a concern is added it gets a new id. The wait is meant to cover it too, so now it goes by the concern's words when there is no event. Upper case and spacing do not matter. What is saved is a hash of the words, not the words. The order still names the concern by its id. An event still goes by the event, whatever its words. Limit: the same concern in other words counts as a new one.

Merging PR #5808 (the live check of a merged letter fix) into this branch, and a review of that merge:

- A check now has what a letter fix has here: it counts as open while its run is not known to have stopped, its cancel is asked again, "no such run" is never final for it, and its order names the last moment to start and the latest deadline.
- **A check's start notice could be lost.** An order sent again while Hub's store was away was answered `exists`, and Prime then stops asking. Hub now answers "not yet" until it can store the start and tell Juniper.
- **The rollback script did not know the new check.** It has a flag for that now, see "Rolling back".

Asked for by Juniper after the draft opened:

- **A cancel that failed was never tried again.** Now it is, once a minute, until orion-durable-runs says the run is over or the run's latest deadline has passed. Until then the run counts as open wherever Prime carries one at a time: the general take-on, an attention win, a chore, a letter fix and the turn that chooses a project. No second one of those starts beside it, and Prime's list says why. For the first two the refusal says it too. Promises and project steps have no such rule, and an owed cancel holds none of them back. The act still closes at once. What is owed is saved (`cancel_until`), so it survives a restart.
- **"No such run" was taken as proof.** Hub may still be starting it. Every order now names the last moment its run may start (`start_by`, 120 s after it was sent), and Hub checks that right before it starts one. After that, Hub's client can spend at most 45 s more. So "no such run" is final 10 minutes after the close; the rest is room for a slow insert and clocks that differ. This also closes the other side: Hub cannot start a run after the cancel was settled. A cancelled run is never started again by a repeated order: orion-durable-runs keeps the first record.
- **A letter fix starts through Cortex,** which has no such last moment. There, "no such run" is never final, and Prime asks until the deadline.
- **A run that finished before the cancel landed delivers nothing.** Prime let it go, or its act had already closed as not carried. That was the rule before. The ended take-on's note now says the run had finished and its reply was not passed on, with the run's id. The reply stays in the run's own record.

A review of this batch (`a6926be437..d8a9615c46`) found nothing serious. Fixed from it:

- Chores, letter fixes and the choosing turn looked only at open take-ons. They now also count one whose run is not known to have stopped, with the same end (`PrimeIntentionsStateV1.counts_as_open`).
- While Prime is switched off, an owed cancel was not asked again. Now only that runs, and its result is saved. No order, delivery or thought starts.
- Two tests were missing: a cancel answered with a status that is not an end, and the latest deadline of a project order nobody answered.

What truly remains: if orion-durable-runs cannot be reached until the run's latest deadline, Prime stops asking and the slot frees. A run that gave way to a body session gets that wait added to its own deadline, so in that case it could still be working then. A letter fix whose start is stuck in Cortex past the deadline is not covered either.

CI: `test_a_brief_that_breaks_its_contract_does_not_quote_what_orion_wrote` failed only in the full Hub folder. The full run was repeated with one line added to the test, which showed that the module it patched was not the one the desk came from (another test reloads `scripts`). It now patches the desk's own globals. No other new test had the same mistake.

Decided by Juniper on 2026-12-23: a promise made in a curiosity message to her is answered in the letter, not in her chat. That matches how the turn is already classed. 3 such promises in 45 days.

## Restart required

Not done. The order matters:

1. `orion-durable-runs` (it checks the new source and words the letter)
2. `orion-hub`
3. `orion-mind`, last

If PR #5808 is not deployed yet, `orion-cortex-orch` also goes before `orion-hub`, as that pull request says.

If orion-mind goes before orion-hub, an older Hub refuses a promise made outside a chat, and that spends the concern's one run. An older Hub answers every order from the new orion-mind with 422, because it does not know `start_by`. Prime asks again, so nothing goes out until Hub is updated.

`orion-harness-governor` also has to be rebuilt for the `dig day-letter` fix, at any point in the order. A turn reads the dig code from Orion's own sandbox clone first (`orion/dig/README.md`), so the fix also needs that clone to be on the merged commit. Until then a turn about a letter thread is told to use a command that fails.

### Rolling back

The other way round:

1. Stop `orion-mind`.
2. With it stopped, run `scripts/prime_state_to_plain.py --redis-url <url> --own-choices-only --apply`. It takes out the `own_choice` entries and the two new fields. What was still owed as a cancel is forgotten, so such a run goes on until its own deadline. If the older image is from before PR #5808, use `--own-choices-and-checks-only` instead: it takes the letter checks out too.
3. Start the older `orion-mind`.
4. `orion-hub`, then `orion-durable-runs`.

Why this order: orion-mind writes `orion:prime:intentions`, and both orion-mind and orion-durable-runs (`services/orion-durable-runs/app/needs_reader.py:90`) read it strictly. An older orion-mind that finds one `own_choice`, `carry_ref` or `cancel_until` starts empty, and its next save wipes every take-on. An older orion-durable-runs reads the whole record as unread, so the body's needs no longer count what Prime took on. And a newer orion-mind facing an older Hub sends orders that Hub cannot read.

An older Hub already knows `IntentionOrderV1.horizon_at` (PR #5769). A Hub from before that answers 422, and Prime asks again. orion-durable-runs never sees that key: it gets the time in the run's own deadline, as before.

## Risks / concerns

- Severity: medium. The general turn is open-ended. Mitigation: one at a time, one run per concern, the same thing at most twice in 24 h, one hour, the body economy's price, and the existing doors.
- Severity: low. A letter can name a thread that came from a take-on's reply, which can be taken on again. Mitigation: at most one step per daily letter, and one open at a time.
- Severity: low. A question can lose a word or two where an id was. The act's note names what was taken out.
- Severity: low. A project step and a project choice also count their deadline from the order and send no `horizon_at`, so an order answered late can still outlive their act. That was so before this change and was left alone.
- Severity: low. A concern Prime wrote with no event behind it is known again only by the same words. Written in other words, it can be taken on again at once. Mitigation: one at a time, and the body economy's price.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
