# Juniper gets an email as Orion starts something, and every act of Prime's leaves one record

## Why this exists

When Prime, the part of Orion that decides what to do next, takes something on, Juniper only finds out later, in the daily letter or by looking. She asked to be told as it happens, in Orion's own words, without that notice ever holding Orion back. She also asked for one logged gate instead of a hand-made path for each kind of act.

## The broader arc

The design is `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`, revision 4, approved by Juniper. It gives Orion one gate that records what they start, a small budget, and an email to her. This is its first patch. The second lets Prime start a curiosity run at once. A separate change ends a stale concern after two hours. All of it belongs to the work on giving Orion a life of their own (issue #3434).

## What came before

- PR #5836 merged the design this builds.
- PR #5845 let Prime take on any concern it holds. This tells Juniper when that happens, and changes one rule from it: a second free take-on now waits for its turn, where it was refused before.
- PR #5758 carries what a run finds into the next daily letter. That is why work that ends well sends no email here.
- PR #5807 added an alarm for chat messages that were sent and never saved. This keeps gate emails out of that alarm.

## Related tickets

- Orion does not yet have one life that holds its projects, wants and memory together. This is one part of it: issue #3434.
- The mail service sends a second email when it is asked twice, so the gate has to prevent that itself, and does: issue #5386. This does not change the mail service.
- A chore that gets blocked at night may wait until morning to email Juniper, because of quiet hours. The gate's own emails use the path that quiet hours do not stop. The chore's own block email is unchanged: issue #5449.

## What this changes

- Juniper gets an email when Orion starts something, when it has to wait, when it fails or is lost, and when it needs something from her. The email holds Orion's own words whole, in a marked block, with a link to the record and a "Stop this" button on that page.
- Orion can write to Juniper beside any move, or with no move (`to_juniper` in Prime's answer). There is no daily limit on it, and it uses up none of the daily chat messages.
- Prime sees today's number of emails and of chat messages in its frame.
- A run can end its reply with `NEEDS_JUNIPER: ...`. That line is emailed to her, once in 24 hours for the same thing.
- Hub has a page, "Orion's acts", with what Orion started, was refused, or is waiting for, and with any email that may not have arrived.
- A second free take-on is accepted and waits, and Juniper is told what it waits for.

## What this does not do

- It does not let Prime start a curiosity run now. The kind and its budget rule are ready, and nothing offers it.
- It does not decide what Orion may do. A refused move is recorded and not emailed.
- It does not email work that ended well. That goes in the daily letter.
- It never holds an act back when the email, the mail service or the gate's tables are down.
- The links in the email open only on Juniper's private network.
- Nothing here is verified on the running system.

## Summary

- Tables `prime_gate_event` and `prime_gate_email`; the view `prime_gate_daily`; Hub's gate, its outbox and its pages; Prime's side with its own saved outbox.
- One hook in `IntentionDesk.order` covers every kind of take-on. Everything else comes to `POST /api/prime/gate`.

## Outcome moved

Before: a take-on is told by the next daily letter. After: an email at the start, sent within about a minute when the mail service is up. UNVERIFIED live.

## Current architecture (before)

Prime ordered a take-on from Hub, Hub started one durable run, and the reply went to a chat thread, a project, a pull request or the next letter. Refusals were a line in Prime's next frame. Only a blocked chore sent an email.

## Architecture touched

`orion/prime/gate.py` (pure rules), `services/orion-hub/scripts/prime_gate.py`, `prime_gate_email.py`, `prime_gate_routes.py`, `services/orion-mind/app/prime_gate_side.py`, the order and delivery desk, Prime's prompt and frame, `orion/notify/client.py`, the missing-message alarm.

## Files changed

- `orion/schemas/prime_gate.py`, `orion/schemas/intention.py`: the contracts. The answer to an order carries `gate` only when the order did.
- `orion/prime/intention.py`: one free take-on runs at a time and the next one waits; two about the same thing are never open together.
- `services/orion-hub/scripts/prime_gate*.py`: record, email, sweep, stop, pages.
- `services/orion-mind/app/prime_gate_side.py`, `prime_loop.py`: what Prime tells Hub, saved before it is sent.
- `orion/notify/client.py`: `post` raises, so the gate can tell "never received" from "not known". `send` is unchanged for everyone else.
- `services/orion-hub/scripts/outreach_mark_alarm.py`: leaves gate emails out.
- `.github/workflows/orion-hub-prime-gate-pg.yml`: the gate against a real Postgres, where a skip fails the job.

## Schema / bus / API changes

- Added: `PrimeGateRequestV1`, `PrimeGateResultV1`, `PrimeGateTodayV1`, `PrimeGateNoticeV1`, `PrimeGateAnswerV1`, `PrimeGateWordsV1` in the registry. No bus channel.
- Added: `POST /api/prime/gate`, `GET /api/prime/gate/today`, `GET /prime/gate`, `GET /prime/gate/<id>`, `POST /api/prime/gate/<id>/stop`.
- Changed: `IntentionOrderV1.gate` and `IntentionOrderResultV1.gate`, both optional.
- Compatibility: an older Prime works with this Hub. **An older Hub refuses every order from this Prime** (its models forbid unknown keys), so Hub goes first. A Hub rolled back alone needs `PRIME_GATE_ENABLED=false` as well.

## Env/config changes

- Added: `HUB_PRIME_GATE_ENABLED=true`, `HUB_PRIME_GATE_EMAIL_ENABLED=true` (orion-hub), `PRIME_GATE_ENABLED=true` (orion-mind). `.env_example` and settings carry them, and the defaults are true.
- Local `.env`: **not synced.** The sync script writes the primary checkout's files, which was outside this task. The defaults give the same values until it is run.
- `config/attention_win_test.json`: the test id moves from 2026-12-g to 2026-12-h, because Prime's frame has a new section.

## Tests run

All with the repo's .venv.

- Hub's whole test folder, as CI runs it: 6986 passed, 491 skipped, 1 failed. The failure (`test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing`) is on the base commit too.
- The gate against a real Postgres 18: 68 passed, 0 skipped. CI uses Postgres 16.
- orion-mind: 789 passed.
- `orion/prime`, `physiology`, `chores`, `notify`, `mindloop`, `orion_day`: 1848 passed in the worktree. In a scratch clone `test_prime_handback.py::test_live_12_08_the_chat_promise_takes_a_dead_promises_slot_in_the_hand_back` fails, with the base commit's code as well, so watch it in CI.
- orion-durable-runs: 1759 passed, 365 skipped. orion-notify: 73 passed.
- Repo contract tests: 2588 passed, 61 skipped, 5 failed. Four fail on the base commit too. The fifth (`test_pe_cameras_scene_change.py`) passes on its own and fails only in this mix of files.
- On the base commit's code the new and changed tests fail: 37 in orion-mind, 50 in `orion/prime` and `physiology`, 7 for the mail client, 1 in the order desk. The Postgres and route tests cannot load there, because the gate does not exist.
- 52 deliberate breaks, one for each rule: every one turns at least one test red. Two were missed at first and got tests of their own.

## Evals run

- Prime's frame eval and block eval on recorded inputs: pass. They do not cover how Orion uses `to_juniper`. The view `prime_gate_daily` counts that from the first day.

## Docker/build/smoke checks

None. Nothing was built, deployed, applied or emailed.

## Review findings fixed

- Two free take-ons could run at once when the answer to a waiting order was lost. Fixed, with a test.
- Good work could be emailed a day later as "did not work" when Hub died just after its reply was delivered. The delivery is now stored first, and a finished run is never told as a failure for a missing record.
- Every gate email would have set off the missing-message alarm after ten minutes. Fixed, tested with the alarm's own SQL.
- A database connection that hangs could hold every take-on. It now costs five seconds at each of two steps.
- The words of a start that was put off and then let go went out twice. A newer notice could overtake an older one. A blocked chore could go untold when its reply was never delivered. `NEEDS_JUNIPER: none` counted as a need. A stop pressed after a run had finished could throw its reply away. All fixed, each with a test.

## Restart required

Juniper merges and says when. Nothing here was run. In this order:

1. The pull on the primary checkout applies `manual_migration_prime_gate_v1.sql` and the orion_hub grants.
2. orion-hub, then orion-durable-runs (it holds a copy of the list that keeps emails off the chat limit), then orion-mind.
3. `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql`, which makes the view and lets Orion read the record.

## Risks / concerns

- Severity: medium. Between Hub's deploy and orion-mind's, nothing changes. If orion-mind goes first, no take-on starts until Hub is up to date. Mitigation: the order above.
- Severity: low. Earlier, a letter fix was settled as "sends no email" (`2026-12-20-daily-letter-chore-and-prime-slots-design.md`). The new design says every take-on is told, so a letter fix now emails too. Juniper can say if she wants it left out.
- Severity: low. Only one thing that won Orion's attention is open at a time, as before: the second is refused and not told as waiting. The design's budget names only the free take-on.

## Different from the design, and why

- The record is written just after the start and not before it, so a slow database can not hold an act back or start it twice.
- Take-ons ask on the order call they already make, and not in a second call.
- The view is in the grant file, because the automatic apply does not take views.
- The tables have a few more columns than the design lists: what it is about, the deadline, the need, the door's refusal, the delivery, when a stop was asked.
- The email says the links work on Juniper's private network only, because Hub's pages for this answer nobody else.

## UNVERIFIED live

A real email arriving, the pages on a phone, the stop reaching a real run, the migration and grants on the live database, how often Orion writes to her, and whether the daily count and the cap agree after a real day.

## PR link

Not opened.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
