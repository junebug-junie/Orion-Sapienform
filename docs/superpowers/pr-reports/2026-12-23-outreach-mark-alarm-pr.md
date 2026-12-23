## Why this exists

If Hub ever stops marking the messages Orion starts, nobody would notice. The forecast of when Juniper is reachable would then count those hours as her coming on her own, and the number meant for timing outreach would go wrong without an error.

## The broader arc

The reachable forecast, which outreach timing is meant to use later (`docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`, `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md`). This alarm has to exist before the first timer ships.

## What came before

PR #4539 added the clean number, which leaves out hours Orion's own messages touched and depends on this mark. Orion's second review of it asked for this alarm.

## Related tickets

- Tell someone when Hub stops marking Orion's outreach, before anything times outreach on it: issue #5765. It stays open until the alarm has run live.
- Chat messages carry the reply's end time, so the forecast learns the wrong hours: issue #5797. A separate fix for the same forecast.

## What this changes

Juniper gets one notice when a message Orion sent her has no "Orion started this" mark in the saved chat, or is not saved at all. The two are separate notices, each at most once a day, also across Hub restarts. If the check itself fails for 6 hours, she gets a notice about that, at most once a day.

## What this does not do

- It cannot see a message whose send was never recorded: carry replies (`record_in_thread`) and the consult brief.
- It cannot see a mark lost only on `chat_message`, which Hub may not read. orion-sql-writer writes both tables from one envelope.
- It does not know when orion-notify accepts a notice and then loses it.
- It does not repair a lost mark.

## Summary

- `outreach_mark_alarm.py` checks every 5 minutes that each sent message (`outreach = true`) of the last 3 days, older than 10 minutes, has a chat row with Orion's words and `client_meta.unsolicited = true`.
- It starts from the send record, so a stretch where Orion chose to be quiet raises nothing.
- `EndogenousOutreach.start()` starts it even with the outreach tick off, because readings, curiosity and the office door send through the same object.
- What she was already told is read from `notify_requests`, so a restart does not repeat it.

## Outcome moved

A lost mark went from silent to a notice within about 15 minutes. Live baseline, read-only, 60 days to 2026-12-23: 703 sends, 0 without a mark.

## Tests run

```text
the workflow's three files, in its order, on a throwaway Postgres 16: 19 passed (12 are this alarm's)
after Orion's first review: this alarm's file, 14 passed on a throwaway Postgres 16
after the second: 15 passed
after the third: 18 passed
```

12 deliberate breaks of the alarm (a loop that dies, a stop that does not stop, a window shorter than the quiet time, a wrong notify argument and others): each one is caught.

## Evals run

None. The alarm has no rate or threshold to tune: one miss is already a fault.

## Env/config changes

None. No schema, channel or grant change: `orion_hub` can already read `notify_requests` (checked live).

## Review findings fixed

The code review skill was not available to the reviewing subagent, so it reviewed by hand and with mutations. No blockers.

- Finding: "at most one a day" was false across restarts, because it was kept only in memory.
  - Fix: it reads the saved notices.
  - Evidence: `test_a_restart_does_not_tell_her_again`.
- Finding: several behaviours had no test, such as the loop surviving an error.
  - Fix: seven new tests, and the fake notify client has the real one's signature.
  - Evidence: the 12 breaks above.
- Finding: a check that stays broken was only in the log.
  - Fix: one notice. See the third review for its timing.
  - Evidence: `test_a_check_that_stays_broken_is_told_once`.
- Finding: one lost message was worded as a broken mark.
  - Fix: its own wording.
  - Evidence: `test_one_lost_message_is_not_told_as_a_broken_mark`.
- Finding: orion-notify can accept a notice and lose it.
  - Not fixed. Sending again until the notice is saved would repeat it every pass while orion-sql-writer is down, which is also when messages go unsaved.

## Orion's first review

- Finding: one notice about unsaved messages could hide a lost mark for a day.
  - Fix: a lost mark and a missing row are separate notices, each with its own 24 hours.
  - Evidence: `test_a_saving_outage_does_not_hide_a_lost_mark_even_across_a_restart`.
- Finding: sends with no correlation id shared one key, so only the first would be told. 0 of 703 live sends lack one.
  - Fix: such a send is named by its decision id.
  - Evidence: `test_sends_with_no_id_are_told_one_by_one_by_their_decision`.
- Finding: the notice told Juniper not to time outreach on the forecast, but nothing does that yet.
  - Fix: it now says the number is not safe for timing outreach until this is fixed.
- Question: the forecast reads `chat_message`, the alarm reads `chat_history_log`. Do they agree?
  - Checked live, 2026-12-23 11:00 UTC forecast: it had read 986 marked messages in 120 days, and `chat_history_log` holds 986. Both put the newest 5.79 h before.

Six more deliberate breaks, one for each new part: each one is caught.

## Orion's second review

- Finding: a mark on Juniper's half of a row would have counted, though the forecast reads it on Orion's half only.
  - Fix: the marked row must hold Orion's words. Evidence: `test_a_mark_on_her_words_or_a_new_word_for_sent_does_not_hide_a_miss`.
- Finding: a door that names its reason something other than `sent` would go unwatched.
  - Fix: the check reads `outreach = true` alone. Live, all 956 such rows in 120 days say `sent`. Same test.
- Finding: with the decision log switched off, the alarm went blind and only logged it.
  - Fix: it counts as the check failing, so she is told. Evidence: `test_a_switched_off_send_record_is_told_once_as_not_checking`.
- Finding: finding past notices leaned on the `source_service` column.
  - Fix: it goes by the notice's own reason only.
- Not checked: a match per message between `chat_message` and `chat_history_log`. The read-only role cannot see the needed columns: issue #5824.

## Orion's third review

- Finding: a healthy pass left no trace, so "the alarm is running" could not be checked.
  - Fix: the log says `outreach_mark_check_ran sends=N unmarked=N` on the first pass and every 6 hours. Evidence: `test_a_pass_that_finds_nothing_says_it_ran`.
- Finding: an alarm that failed to start would have taken outreach, and everything Hub starts after it, down with it.
  - Fix: its start is guarded and logged as `outreach_mark_alarm_start_failed`. Evidence: `test_an_alarm_that_cannot_start_does_not_stop_outreach`.
- Finding: the "cannot check" notice was kept in memory only. It needed 24 hours without a restart, so frequent restarts could have stopped it from ever being sent.
  - Fix: 6 hours, and at most once a day from the saved notices. Evidence: `test_a_restart_does_not_repeat_the_cannot_check_notice_the_same_day`.
- Finding: a send is recorded after the publish is tried, not after it is confirmed.
  - Fix: a notice about a missing row says the message may not have reached her.
- Known gap, now counted: 43 of 745 marked messages in 60 days have no send record (25 carry replies, 18 consult briefs). Issue #5826.

Five more deliberate breaks: each one is caught.

## Restart required

orion-hub. Needs Juniper's yes. NOT DEPLOYED.

## Risks / concerns

- Low: with chat history publishing switched off, every send is reported as unsaved. That is true, and the forecast is blind then too.
- Owed after the deploy: the log shows `outreach_mark_check_ran` with a real number of sends, and no notice arrives while every send has its mark. UNVERIFIED until then.
