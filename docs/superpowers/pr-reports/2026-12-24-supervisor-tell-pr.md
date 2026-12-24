## Why this exists

Juniper has about 30 Claude terminal windows open, and had to search them to tell one session "your pull request is merged, awaiting deploy". Now she tells one window, the Prime seat, and it tells the one session that owns the pull request.

## The broader arc

The Claude Prime universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): a map of all Claude sessions, plus one supervising seat that coordinates them. This adds the seat's first real job, and is the last section of that design.

## What came before

- PR #4192 built the read-only map of sessions. The new search reads that map.
- PR #4807 added handoffs, parked side ideas and the Prime seat, and the first way to type into a session. This makes that typing safe.
- PR #4896 and PR #4983 fixed handoffs that started two successors or got stuck. The search follows those handoffs.

## Related tickets

- Follows: nobody has yet proven the control plane, the handoff note and the Prime seat on the running system. A real Prime start after this merge would answer part of it: issue #4826.

## What this changes

This only affects coding tools. Juniper can say "PR 5769 merged, awaiting deploy" to the Prime window, and the owning session gets that one line. No other session is read, asked or woken. When the owner is not certain, nothing is sent and she sees the candidates. Prime is also no longer woken for every parked side idea, which was 421 of its first 487 alerts.

## What this does not do

- Prime does not notice a merge by itself. Juniper still says it.
- A passed-on "merged" is not a yes to a deploy. Juniper's yes to a deploy counts through Prime only when Prime quotes her exact words and they name the service (her decision, 2026-12-24). This is a written rule for the sessions; no code checks it.
- It cannot type into a session outside tmux, or into one that ended. It says so and prints how to reopen it.
- It is not live. A real Prime seat has never run.

## Summary

- `scripts/universe find "<PR or words>"` names the owning session, with no model call.
- `scripts/universe tell "<PR or words>" "<text>"` types one line to that session, and only when there is exactly one and no doubt.
- Typing never lands in a dialog or on a draft, sends only exactly its own text, and checks that it was sent. An unclear result is reported and not repeated.
- The map records when a session last touched each pull request.
- Parked side ideas wait in Prime's digest and no longer cost a model turn.
- Also fixed, because it failed CI here: two windows that resume the same ended session could both start Claude on Ubuntu 26.04.

## Outcome moved

Checked against GitHub with `evals/run_find_eval.py` (2026-12-24, the 60 newest pull requests): 51 named the session that made the last commit or one its handoffs lead to, 0 named another session, and 9 asked.

## Current architecture

The control plane could type a line and Enter in one tmux call into any session. It did not look at the screen first. Nothing could say which session owns a pull request.

## Architecture touched

The dev-universe control plane (user unit `orion-dev-universe-control`), its command line, and the map builder (user unit `orion-dev-universe`). No Orion service, bus channel or database.

## Files changed

- `orion/dev_universe/control/find.py`: who owns this work (new)
- `orion/dev_universe/control/server.py`: guarded typing, repeat guard, a separate lock for typing, Prime's instructions
- `orion/dev_universe/control/cli.py`: `find` and `tell`
- `orion/dev_universe/snapshot.py`: `pr_touched`, `last_work_at`
- `orion/dev_universe/evals/run_find_eval.py`: does it name the session that really made the commits (new)
- `scripts/claude_tmux.bash`: the resume lock is a file that bash creates itself, not `mkdir`
- `orion/dev_universe/live.py`: the state of a session that waits on a dialog
- `orion/dev_universe/README.md`, the design spec, `.agents/wiki/juniper.md`: how it works, and what a passed-on line means
- `orion/dev_universe/tests/`: tests for all of it

## Schema / bus / API changes

- Added: `pr_touched`, `last_work_at`, `pr_link_hours` on snapshot sessions (parser version 8); `handoff_at`, `pr_touched`, `last_work_at`, `helper`, `map_built_at`, `map_links_ok` on `GET /sessions`; `repeat` and `delivered: null` on a message answer.
- Removed / renamed: none.
- Behavior changed: a message to a session with an open dialog or a draft is refused with 409.
- Compatibility notes: until the map server restarts and rebuilds the map, it has no link counts, so `tell` asks for every pull request number and every search by words. Exact names still work. (Until the follow-up commit, a search by words could send to the wrong session on such a map.)

## Env/config changes

None.

## Tests run

```text
pytest orion/dev_universe/tests orion/dev_economics/tests
481 passed
pytest tests/scripts/test_deploy_permission_gate.py
194 passed
```

## Evals run

```text
python orion/dev_universe/evals/run_find_eval.py
60 newest pull requests: 51 right, 0 wrong, 9 ask. touch_share 0.104. Exit 0.
Real Claude Code 2.1.357 in a throwaway config, 80x24 and 92x24: messages of 20, 300, 500, 650, 780, 900 and
3,500 characters all arrived whole. A draft, a draft with a blank first row, shell mode and a menu were refused.
Words typed at the same moment were neither sent nor erased.
```

## Docker/build/smoke checks

```text
No container is touched. UNVERIFIED: tell through the running control plane, and a real Prime seat.
```

## Review findings fixed

Five review rounds by a subagent (10, 11, 3, 4 and 2 findings). All are fixed. The ones that mattered:

- Finding: naming two pull requests hid a doubt about one of them, so a window that only helped could be told alone.
  - Fix: when either may have more than one owner, it asks.
  - Evidence: `test_a_window_that_only_helped_last_does_not_take_the_pr_from_the_one_that_opened_it`.
- Finding: an owner between the first and the last session to touch a pull request was left out.
  - Fix: every live session that touched it and did not hand it on is named. It costs no extra asks on the 60 newest.
  - Evidence: `test_an_owner_between_the_first_and_the_last_to_touch_the_pr_is_named_too`.
- Finding: the guard against a changed transcript format judged 14 days of rows, so it would fire more than a day late.
  - Fix: it judges the newest 100 rows. On real rows it would fire after about 2 hours, 10 at most.
  - Evidence: `test_a_map_where_most_of_the_newest_links_count_as_touches_says_so`.
- Finding: when no new map came, an old one was trusted, and an exact address waited for a map it does not need.
  - Fix: it asks when the map stayed old. An exact address does not wait.
  - Evidence: `test_an_old_map_that_no_new_one_replaces_is_not_trusted_but_an_exact_name_is_and_does_not_wait`.

- Finding: following every handoff picked an idle session for 13 of 60 pull requests.
  - Fix: the owner is the session that touched the pull request last.
  - Evidence: the count above.
- Finding: at 80 columns a session's message never arrived, and messages of 500 to 780 characters were always refused.
  - Fix: the whole box is read, also when it wraps or scrolls.
  - Evidence: `test_every_length_arrives_at_every_width`, and the real windows above.
- Finding: words typed at the same moment were sent along with the message.
  - Fix: the box must hold exactly the message before Enter.
  - Evidence: `test_words_typed_after_ours_are_never_sent_or_erased`, and the real windows.
- Finding: a failure at Enter read as "not sent", so a retry sent it twice.
  - Fix: the box tells whether it was sent. An unclear send is remembered.
  - Evidence: `test_the_box_and_not_tmux_tells_whether_enter_worked`, `test_a_window_that_is_slow_to_act_on_enter_still_counts_as_sent`.
- Finding: when the last session to touch a pull request had ended, an older one was picked silently, and an extra word could do the same.
  - Fix: it asks, with the reason.
  - Evidence: `test_an_older_session_is_only_shown_when_the_last_one_to_touch_the_pr_cannot_be_told`.
- Finding: 436 of 475 "last touch" times were Claude Code writing the same link again.
  - Fix: those copies are skipped.
  - Evidence: `test_a_pr_link_that_claude_code_writes_again_is_not_a_touch`.

CI also found an older fault in the terminal wrapper, not made by this change. Its resume lock was `mkdir`, and the `mkdir` in Ubuntu 26.04 (uutils 0.10.0) let two processes both win in 157 of 1,500 tries. GNU `mkdir` on athena: 0 of 1,500, so nothing here was hit. The bash lock: 0 of 1,500 on both. Evidence: `test_overlapping_resume_claim_starts_claude_once`, which now fails with the old lock every time.

Orion's third review (6 points) also changed the code: no touch at all now asks instead of sending (26 of 60 would have gone out on no evidence if every link were misread as a copy), one busy session is enough to notice that links stopped, and the accuracy check no longer mixes up commits with the same first words. Orion's second review (10 points) also changed the code: only the Prime seat's own token can type a "[from prime]" line, the link check no longer calls silence or an old control plane fine, and the accuracy check fails when `tell` asks too often. Orion's first review (13 points) also changed the code: an accuracy check against GitHub, helper windows, a map refresh before each search, a repeat guard that survives a restart, a 700-character limit, and the full text in the log.

## Restart required

After the merge, from the primary checkout on main, with Juniper's yes. It restarts the map server and the control plane, and open map terminals close:

```bash
/mnt/scripts/Orion-Sapienform/orion/dev_universe/systemd/install.sh
```

New shells get the wrapper fix after `scripts/install_claude_tmux.sh`. That is not urgent, because athena has GNU `mkdir`.

Then the first Prime seat: `scripts/universe --actor juniper prime start`.

## Risks / concerns

- Severity: medium
- Concern: the input box is read off the screen, so a new Claude Code version can change it.
- Mitigation: an unknown screen reads as "no box", and nothing is typed.
- Severity: medium
- Concern: the rule for a passed-on deploy yes is written, not enforced. The log shows what was typed, not that Juniper said it.
- Mitigation: a session must find the command id in the log and put it, with her words, in `ORION_DEPLOY_ASK`. The deploy gate still asks her yes or no in that window. Every local session runs as the same user and could read the seat's token, so the token stops mistakes and not lies.
- Severity: low
- Concern: who touched a pull request last is read from Claude Code's transcript rows, and that format can change.
- Mitigation: when more than 0.4 of the newest 100 link rows count as a touch (0.104 overall today), or link rows stop, `tell` asks instead of sending.
- Severity: low
- Concern: a window that once linked a pull request keeps `tell` asking about it until that window is closed (9 of 60 ask today, 6 of them because several sessions are named).
- Mitigation: Juniper picks the session by its exact name. The eval fails when fewer than 70% get one name.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
