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
- **Juniper must know: the attention-winner test starts again.** What Prime reads changed, so its test id goes from `2026-12-d` (0 of 166 wins counted) to `2026-12-e`.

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

- Added: `IntentionSource` value `own_choice`; optional `IntentionOrderV1.concern_text` (sent for `own_choice` only). Both are additive on models that refuse unknown values.
- Bus: none. HTTP routes: none.
- Database: **no migration and no new grant.** `orion_hub` already has SELECT on `cockpit_turn_sighting` and `harness_turn_trace`, and SELECT and INSERT on `orion_letter_input`, in its role files. The live grants were not checked separately.

## Env / config changes

No key added, removed or changed. Two comments in `services/orion-mind/.env_example` and `settings.py` were corrected. `config/attention_win_test.json`: test id `2026-12-e`, and `take on: own_choice` added.

## Tests run

```text
orion/prime orion/chores orion/attention orion/orion_day orion/integration   1379 passed, 11 warnings in 57.57s
services/orion-mind/tests                                                    708 passed, 1 skipped, 33 warnings in 41.95s
services/orion-hub (intention_order, letter_chore_desk, chore_turn)          177 passed, 45 warnings in 11.71s
orion/harness (two files left out)                                           4 failed, 1286 passed
static gates                                                                 59 run, 0 failed
```

The 4 harness failures, and the two files left out, need the package `jsonschema`, which this machine's test environment does not have. The same 4 fail on the base commit. The orion-durable-runs tests were not run: they stop at import here (`FeedbackConfigSchema`, a library mismatch on this machine). CI has to show those.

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

Two breaks were not caught at first (Hub quoting the turn's text in an error, and the letter's words for the new kind). Both now have a test, and both are caught.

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

Open for Juniper: a promise made in a curiosity message **to her** is answered in the letter, not in her chat. That matches how the turn is already classed. 3 such promises in 45 days.

## Restart required

Not done. The order matters:

1. `orion-durable-runs` (it checks the new source and words the letter)
2. `orion-hub`
3. `orion-mind`, last

If orion-mind goes before orion-hub, an older Hub refuses a promise made outside a chat, and that spends the concern's one run. For the general take-on an older Hub or durable-runs answers 422, and Prime asks again.

Rolling orion-mind back once Prime has taken on an `own_choice`: the older image cannot read `orion:prime:intentions`, starts empty, and its next save wipes every take-on. With orion-mind stopped, first run `scripts/prime_state_to_plain.py --redis-url <url> --own-choices-only --apply`.

## Risks / concerns

- Severity: medium. The general turn is open-ended. Mitigation: one at a time, one run per concern, one hour, the body economy's price, and the existing doors.
- Severity: low. A letter can name a thread that came from a take-on's reply, which can be taken on again. Mitigation: at most one step per daily letter, and one open at a time.
- Severity: low. A question can lose a word or two where an id was. The act's note names what was taken out.
