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
- Local `.env`: synced. The three keys were added to the live files with the sync script; nothing reads them until the deploy.
- `config/attention_win_test.json`: the test id moves from 2026-12-g to 2026-12-h, because Prime's frame has a new section.

## Tests run

All with the repo's .venv.

- Hub's whole test folder, as CI runs it: 6992 passed, 501 skipped, 1 failed. The failure (`test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing`) is on the base commit too.
- The gate against a real Postgres 18: 78 passed, 0 skipped. CI uses Postgres 16.
- orion-mind: 791 passed.
- `orion/prime`, `physiology`, `chores`, `notify`, `mindloop`, `orion_day`: 1856 passed in the worktree. In a scratch clone `test_prime_handback.py::test_live_12_08_the_chat_promise_takes_a_dead_promises_slot_in_the_hand_back` fails, with the base commit's code as well, so watch it in CI.
- The static gates in CI that touch this change: all 21 pass.
- Not run again after the second review, because it changed nothing they cover: orion-durable-runs 1759 passed, 365 skipped; orion-notify 73 passed; and the next line.
- Repo contract tests: 2588 passed, 61 skipped, 5 failed. Four fail on the base commit too. The fifth (`test_pe_cameras_scene_change.py`) passes on its own and fails only in this mix of files.
- On the base commit's code the new and changed tests failed, counted before the second review: 37 in orion-mind, 50 in `orion/prime` and `physiology`, 7 for the mail client, 1 in the order desk. The Postgres and route tests cannot load there, because the gate does not exist.
- 71 deliberate breaks, one for each rule, 19 of them for the second review: every one turns at least one test red. Five were missed at first and got tests of their own.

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

A second independent review found seven more. Each is fixed, and each fix has a test that fails without it.

- With a steady flow of more than 20 emails an hour, the held ones could wait until they were too old to send. They now go first. The test runs a full day at 30 an hour: nothing expires, each message goes once, none later than two hours.
- Half an emoji in Orion's words broke the save and the insert, so nothing was told and the request came back for ever. It is now replaced by a mark, everywhere in Prime's answer. Three requests that Hub can never store no longer hold back the ones behind them.
- A reply that was only sent to the chat closed the act as done. It now stays open until the chat has it. If that never happens by the deadline, the act ends as "did not work", as it does for Prime.
- "Did not work" could arrive before "starting" when the first email was waiting for a retry. The later email now carries both, with Orion's words, and the earlier one is not sent.
- A blocked chore could be mailed by the chore and by the gate when storing its event kept failing. The gate now hears as soon as the chore's own email is accepted.
- An order answered too late, after Prime let the act go, made a record and two emails. It now makes no record.
- This report said that nothing changes between the two deploys. Corrected below.
- Found on the way: a stop that could not reach a run was given up after an hour when the act had been closed meanwhile. It is now asked again for 24 hours.

## Restart required

Juniper merges and says when. Nothing here was run. In this order:

1. The pull on the primary checkout applies `manual_migration_prime_gate_v1.sql` and the orion_hub grants.
2. orion-hub, then orion-durable-runs (it holds a copy of the list that keeps emails off the chat limit), then orion-mind.
3. `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql`, which makes the view and lets Orion read the record.

## Risks / concerns

- Severity: medium. Hub mails about take-ons as soon as Hub is deployed, also those of the older orion-mind. Those emails carry the reason Orion gave for the act, because the older one can not write to Juniper yet. If orion-mind goes first, no take-on starts until Hub is up to date. Mitigation: the order above.
- Severity: low. Earlier, a letter fix was settled as "sends no email" (`2026-12-20-daily-letter-chore-and-prime-slots-design.md`). The new design says every take-on is told, so a letter fix now emails too. Juniper can say if she wants it left out.
- Severity: low. Only one thing that won Orion's attention is open at a time, as before: the second is refused and not told as waiting. The design's budget names only the free take-on.
- Severity: low. There is no daily limit on Orion's own emails, only 20 separate ones an hour, after which they are combined. Juniper decided there is no limit. `prime_gate_daily` shows the real number from the first day.
- Severity: low. Orion can read the record and the emails with a query. Three things are missing: a `temporal_self_event` kind for the gate's steps, what Orion told Juniper in the daily letter's material, and one `dig` command. None of the four pull requests of this work carries them.
- Severity: low. If Redis lost Prime's saved state, a take-on that was waiting would not resume. Its record would then end as "it never started" one hour after its deadline.

- Severity: low. The bus Redis that keeps what Orion took on has no memory limit today, but its rule is `allkeys-lru`. If someone sets a limit, Redis may drop that key, and a waiting take-on would then end as "it never started" (that end is emailed). Mitigation: keep the limit at 0, or change the rule first.
- Severity: low. A mail server that never answers ("timed out") leaves the email unclear and it is not sent again, because the same error can come after the server took it. Mitigation: the next email that gets through says so, Hub's page lists it, and Orion's frame counts it.

## Orion's round 2

- A run that finished, whose chat reply was never confirmed as saved, is told as "Orion (not confirmed)" and "may have worked". A lost run is told as "Orion (lost track)". Before, both said "did not work".
- Orion's frame says how many emails Hub cannot say arrived, when there are any.
- Tests after this change: the two gate files on Postgres 101 passed, `orion/prime` 1045 passed.

## Orion's round 3

- An email that was not sent because gate emails are switched off has its own status, `switched_off`. It is no longer counted or listed as one that may not have arrived.
- A run whose reply was never confirmed as saved has its own state, `not_confirmed`. Before, the email knew it by the exact words of the reason.
- Orion's frame counts the same 14 days as Juniper's page, and says how many of them are from today and yesterday.
- Tests after this change: the two gate files on Postgres 102 passed, `orion/prime` 1045 passed.

## Different from the design, and why

- The record is written just after the start and not before it, so a slow database can not hold an act back or start it twice.
- Take-ons ask on the order call they already make, and not in a second call.
- The view is in the grant file, because the automatic apply does not take views.
- The tables have a few more columns than the design lists: what it is about, the deadline, the need, the door's refusal, the delivery, when a stop was asked.
- The email says the links work on Juniper's private network only, because Hub's pages for this answer nobody else.

## UNVERIFIED live

A real email arriving, the pages on a phone, the stop reaching a real run, the migration and grants on the live database, how often Orion writes to her, and whether the daily count and the cap agree after a real day.

## PR link

PR #5882, a draft: https://github.com/junebug-junie/Orion-Sapienform/pull/5882

🤖 Generated with [Claude Code](https://claude.com/claude-code)
