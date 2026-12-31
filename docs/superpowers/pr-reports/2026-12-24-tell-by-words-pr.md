## Why this exists

When Juniper asked the Prime window to pass a line on by words ("letter chore") and not by pull request number, it could type that line into the wrong Claude session without asking. An independent review found this after PR #5855 was merged.

## The broader arc

The Claude Prime universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): a map of all Claude sessions, plus one supervising seat that passes Juniper's news to the one session that owns the work.

## What came before

- PR #5855 added the search and the guarded typing. Its last commit but one stopped the trust check for searches by words. This puts the check back.

## Related tickets

- Follows: nobody has yet proven the control plane, the handoff note and the Prime seat on the running system. The first real message from Prime is part of that proof: issue #4826.

## What this changes

This only affects coding tools. When the map of sessions cannot be trusted, a search by words now sends nothing and shows the candidates, as a search by pull request number already did. An exact session name still sends.

## What this does not do

- It does not change who is chosen when the map is good.
- It sets no limit on how often a search by words may ask. It measures that for the first time.
- A session that was moved to the background has a new id and no tmux pane. It still cannot be told, and the search says it is unsure.

## Summary

- `tell` by words asks when `map_links_ok` is not true. Before, only pull request numbers did.
- `find()` returns `exact` in place of `by_pr`: only an exact address skips the check.
- A live session that handed off but has no work time in the map is named beside its successor, also when the map as a whole is trusted.
- A refusal now says "Ask Juniper which one it is", not "To send anyway".
- The accuracy check also searches by the workstream's name, and fails when one of those sends is wrong or when there is none.
- A `tell` that asks leaves a `tell_asked` line in `log.jsonl`.
- The README now says when the stopped-links rule really fires: 4 hours counted from the start of the hour of the newest link.

## Outcome moved

On the old-format map of 2026-12-24, 24 of 83 live workstream names gave one session where new data gives two or three (counted by the reviewer). Those would have been sent without asking. Now they ask. No `tell` had been sent at all by 2026-12-24 09:26 UTC (0 `message_delivered` lines in `log.jsonl`), so nobody got a wrong line.

## Current architecture

A search by words matches the titles of pull requests a session linked, and follows handoffs by `last_work_at`. Both come from the map. An old map has no `last_work_at`, so a session that went on working after its handoff was not seen.

## Architecture touched

The dev-universe control plane: its command line, and one new event kind in its server. No Orion service, bus channel or database.

## Files changed

- `orion/dev_universe/control/cli.py`: the check covers every search that is not an exact address
- `orion/dev_universe/control/find.py`: `exact` in place of `by_pr`; a lost work time names both sessions
- `orion/dev_universe/evals/run_find_eval.py`: searches by words
- `orion/dev_universe/tests/test_control_server.py`: a trusted map with one lost work time, through the real `sessions_view()`
- `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: when nothing is sent, Prime asks and does not choose
- `orion/dev_universe/tests/test_control_find.py`: one new test, and one that had locked in the unsafe behavior
- `orion/dev_universe/README.md`, `docs/superpowers/pr-reports/2026-12-24-supervisor-tell-pr.md`: corrected text

## Schema / bus / API changes

- Added: `POST /events` takes the kind `tell_asked` (query, why, named).
- Compatibility notes: a control plane with old code refuses that kind. The command line ignores the refusal, so nothing is counted until the control plane restarts, and nothing else changes. `by_pr` was internal, and nothing else read it.

## Env/config changes

- None.

## Tests run

```text
pytest -q orion/dev_universe/tests orion/dev_economics/tests   489 passed
With the trust check switched off, 3 tests in test_control_find.py fail, among them the new one where only a guest still has a link.
```

## Evals run

```text
python -m orion.dev_universe.evals.run_find_eval   60 pull requests: 51 right, 0 wrong, 9 ask
                                                  39 workstream names: 26 right, 0 wrong, 10 several, 3 nobody live
```

## Docker/build/smoke checks

```text
No container is touched. This branch's command line against the live control plane, with sending blocked, for the 85
live workstream names:
  flag as it is (true)      57 would send, 28 ask
  flag forced to false       0 would send, 85 ask; an exact name still resolves
```

## Review findings fixed

- Finding: words were sent on an old map, to a successor, while the first session still worked.
  - Fix: every search that is not an exact address asks when the map cannot be trusted.
  - Evidence: `test_words_on_an_old_map_do_not_send_to_a_successor_while_the_first_session_still_works`
- Finding: words also depend on pull request links, so a changed link format could leave only a guest session.
  - Fix: the same check.
  - Evidence: `test_when_links_may_be_written_in_a_new_way_the_owner_is_not_trusted`
- Finding (Orion): the trust flag is about the whole map, so one session could lack a work time unseen.
  - Fix: such a session is named beside its successor.
  - Evidence: `test_a_trusted_map_that_lost_one_sessions_work_time_still_names_both`
- Finding (Orion): the refusal told the seat how to get around it.
  - Fix: it now says to ask Juniper.
  - Evidence: `orion/dev_universe/control/cli.py`, `pick_one`
- Finding (Orion): a wrong send by words was printed and still passed.
  - Fix: the check `words_none_wrong_ok` (no wrong send) and `words_some_right_ok` (at least one right one).
  - Evidence: `orion/dev_universe/evals/run_find_eval.py`
- Finding (Orion): asks were not counted.
  - Fix: the `tell_asked` line.
  - Evidence: `test_a_tell_that_asks_is_counted_and_an_old_control_plane_changes_nothing`, `test_a_tell_that_asked_is_logged`
- Finding (second independent review): after `/clear` the seat's asks were refused by the control plane and not counted.
  - Fix: the seat sends no session id.
  - Evidence: `test_a_tell_that_asked_is_logged`
- Finding: a broken or slow log request could hide or hold back the list of candidates.
  - Fix: every failure there is ignored, and it waits at most 5 seconds.
  - Evidence: `test_a_tell_that_asks_is_counted_and_an_old_control_plane_changes_nothing`
- Finding: a test said to prove the trust check passed without it.
  - Fix: a test that only the trust check can pass.
  - Evidence: `test_words_do_not_send_to_a_guest_when_the_owners_link_is_missing`
- Finding: the README gave the wrong start for the 4-hour rule.
  - Fix: the text.
  - Evidence: `orion/dev_universe/README.md`

## Restart required

```text
The fix needs no restart: the command line runs from the primary checkout, so the next pull there is enough.
The count of asks starts after orion/dev_universe/systemd/install.sh, which restarts orion-dev-universe and
orion-dev-universe-control (open map terminals close, Claude sessions keep running). It needs Juniper's yes and can wait.
```

## Risks / concerns

- Severity: low
- Concern: if Claude Code changes its link format, every search by words asks until the parser is fixed.
- Mitigation: that is the intent. An exact session name still works, and the message says why.

- Severity: low
- Concern: searches by words ask 13 times in 39 (16 an hour before). If that is a burden, the seat may stop using them.
- Mitigation: Juniper's normal line holds a pull request number, which asks 9 times in 60. When it asks, she sees the names.

- Severity: low
- Concern: until the control plane restarts, asks are not in `log.jsonl`.
- Mitigation: they are in the seat's transcript.

- Severity: low
- Concern: the accuracy check is run by hand on athena. Nothing forces it after a change.
- Mitigation: the README says when to run it. The unit tests in CI cover the rules, not the accuracy on real sessions.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5862

🤖 Generated with [Claude Code](https://claude.com/claude-code)
