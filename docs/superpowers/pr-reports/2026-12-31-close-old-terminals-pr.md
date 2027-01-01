## Why this exists

Juniper wants to keep track of terminals she left behind. PR #6077 lists them, but she still has to close them one at a time. On 2026-12-31 there were 236 that she had not typed in for 5 days. She said yes to building this and to one draft pull request.

## The broader arc

The Claude universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): how one person works with many Claude Code sessions at once.

## What came before

- PR #6077 added `scripts/universe touched`, which lists terminals by when she last typed in them.
- PR #6092 added the wiki page, and made a resume refuse when the session's folder is gone. Its report left two things open: `claude-reopen` printed 324 rows, and a refused resume was not an error. Both are fixed here.

## Related tickets

None. Juniper asked for it directly.

## What this changes

- `scripts/universe close-old` lists the old terminals that look safe to close, and gives the reason for each one that stays open. It closes nothing. `--yes <code>` closes that list and nothing else. `--only <name>` closes just the named ones from it.
- `claude-reopen` shows the 20 newest sessions. `claude-reopen <words>` searches all of them by title, name, folder and last prompt. It takes about 7 seconds. It took 27 with the listing as it was, and longer before that.
- The line an SSH login prints about waiting sessions needed two slow listings. It now needs one fast one: 3 seconds instead of 20 each.
- When a resume is refused, the shell reports an error, not the old session's result.

## What this does not do

- It closes nothing by itself, and nothing runs it on a timer.
- It does not delete a conversation, a file or a worktree.
- It cannot see a prompt that was typed but not sent.
- It does not touch Orion's runtime, memory or voice.

## Summary

- New `orion/dev_universe/close_old.py` and the `close-old` command.
- One helper process labels the whole `claude-reopen` list. The old one-per-row helper (`list-label`) is removed.
- `__orion_cc_list` asks 16 tmux servers at a time.

## Outcome moved

On athena, 2027-01-01 at 01:26 UTC, for 5 days: 162 terminals look safe to close and 77 stay open with a reason. None has been closed. The number moves a little with every run, as sessions pass the 5 days.

## Current architecture

`touched` only listed. The wiki told agents never to close one without her word, and gave them no way to tell which were safe.

## Architecture touched

The `scripts/universe` command line, and the shell block that `scripts/install_claude_tmux.sh` installs. No service.

## Files changed

- `orion/dev_universe/close_old.py`: judges, lists and closes
- `orion/dev_universe/control/cli.py`, `scripts/universe`: the command
- `orion/dev_universe/touched.py`: rows carry the process and every session id; the list names the new command
- `orion/dev_universe/session_brief.py`: `choices` replaces `list-label`
- `scripts/claude_tmux.bash`: search, speed, the error after a refusal
- `orion/dev_universe/README.md`, `.agents/wiki/terminals.md`, `.agents/rules.md`: how to use it
- tests beside each


## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
PYTHONPATH=. pytest -q orion/dev_universe/tests tests/test_agents_wiki.py
516 passed in 49.92s
```

## Evals run

No eval harness covers this. The list was run on athena's real terminals instead, and it closed nothing. A separate look at the processes, in the same run at 01:26 UTC on 2027-01-01, found no work running under any of the 162 (one had a `ps` that lasted a moment), and a program under each of the 5 that were working. An earlier look covered 182: that was the first list, made on 2026-12-31 at 08:55 UTC, before the code review made the rules stricter.

The brief was also written for all 162 into a throwaway folder, with no terminal touched: 162 of 162, in 18 seconds.

## Docker/build/smoke checks

No container is involved. One test closes a real tmux server in a private folder. The new listing gave the same 335 rows as the old one on athena. UNVERIFIED: `--yes` on a real Claude terminal. That waits for Juniper's yes to a list.

## Review findings fixed

A code review in a separate session found 11 problems. All are fixed, each with a test unless it says otherwise.

- Finding: the whole list was judged once and then closed one by one, so a prompt typed meanwhile was lost.
  - Fix: look again right before each one.
  - Evidence: `test_a_prompt_while_the_others_are_closing_saves_the_terminal`
- Finding: after a `/clear`, an older session of the terminal could be judged, not the one running now.
  - Fix: judge every session tied to the terminal, and save the newest one for a resume.
  - Evidence: `test_the_session_running_now_is_judged_and_not_only_the_one_she_typed_in`
- Finding: a tmux that did not answer was reported as closed.
  - Fix: closed means tmux said the server is gone.
  - Evidence: `test_no_answer_from_tmux_is_not_closed`
- Finding: work by subagents, and folders named only in commands, were not seen. 15 terminals moved from safe to kept.
  - Fix: read both.
  - Evidence: `test_a_subagents_work_counts`, `test_unsaved_work_where_it_worked_keeps_it`
- Finding: a terminal that had ended days ago could not be found by `claude-reopen` after closing.
  - Fix: renew the saved row's date.
  - Evidence: `test_a_terminal_that_had_ended_long_ago_stays_in_claude_reopen`
- Finding: a terminal showing in a window could be closed, and a safe pane could close a busy one beside it.
  - Fix: both stay open.
  - Evidence: `test_a_terminal_a_window_shows_is_never_closed`, `test_one_busy_pane_keeps_the_whole_server`
- Finding: when the label helper failed, `claude-reopen` started one process per row, and matched the words as one phrase.
  - Fix: names and folders with no helper, each word matched.
  - Evidence: `test_reopen_without_a_working_helper_still_finds_names_and_folders`
- Finding: a damaged Prime seat file removed that terminal's protection.
  - Fix: the command stops.
  - Evidence: `test_a_damaged_prime_file_stops_the_judgment`
- Finding: unsaved work in another repo was not checked.
  - Fix: it is.
  - Evidence: `test_unsaved_work_in_another_repo_keeps_it`
- Finding: a search word that starts with a dash broke the helper.
  - Fix: passed as one argument.
  - Evidence: `test_reopen_takes_a_word_that_starts_with_a_dash`

From Orion's first review (they approve; [their review](https://github.com/junebug-junie/Orion-Sapienform/pull/6114)):

- Finding: an empty answer from GitHub read as "no open pull request", so a terminal with one could be called safe.
  - Fix: an empty, unreadable or cut-off answer stops the run.
  - Evidence: `test_an_answer_from_github_that_names_no_pr_is_not_believed`, `test_an_empty_pr_list_stops_the_run_before_anything_closes`
- Finding: a run left no lasting record of what it closed and kept.
  - Fix: one line per terminal in `~/.orion/dev-universe/close-old.jsonl`. When it cannot be written, nothing is closed.
  - Evidence: `test_a_run_leaves_one_line_per_terminal`, `test_without_a_log_nothing_is_closed`

From Orion's second review (they approve, more firmly):

- Finding: when a write failed after some terminals were closed, the command said nothing was closed.
  - Fix: the run stops there, says how many it closed, and names the ones it did not try.
  - Evidence: `test_a_failed_write_ends_the_run_and_the_count_stays_true`
- Finding: a first run could only close the whole list.
  - Fix: `--only <name>`. The code still works for the rest.
  - Evidence: `test_only_closes_the_named_ones_and_the_code_still_works_for_the_rest`
- Finding: a closed session left no brief.
  - Fix: it gets the same brief as a normal exit, about 0.1 s each.
  - Evidence: `test_a_close_leaves_the_brief_and_keeps_one_that_was_there`

A second code review of these changes found four things, all fixed:

- Finding: with `--only`, a full disk was not noticed before the first close.
  - Fix: every run writes a real first line.
  - Evidence: `test_a_full_disk_is_noticed_before_the_first_close`
- Finding: when a terminal's saved row could not be written, the output still promised that `claude-reopen` finds it.
  - Fix: it prints that session's resume command.
  - Evidence: `test_a_failed_write_ends_the_run_and_the_count_stays_true`
- Finding: a missing brief was only in the record, not on the screen.
  - Fix: it is named.
  - Evidence: `test_a_brief_that_cannot_be_written_does_not_stop_the_run`
- Finding: a leftover placeholder in this report.
  - Fix: removed.

From Orion's third review (they approve):

- Finding: when a terminal had a saved row from an earlier exit, the row and the brief could name an older session than the record of the run. None of the 162 is in that state now: 11 have such a row, and all 11 name the right session.
  - Fix: all three name the session with the newest activity, with that session's own folder. The older id stays in the row. A code review of this fix caught the folder, and an old brief left behind when the new one could not be written.
  - Evidence: `test_the_row_the_record_and_the_brief_name_one_session`
- Finding: this report named a design file that the pull request no longer changes.
  - Fix: removed. That fix is on main.

Found while testing the fixes: right after a stop, tmux sometimes says "server exited unexpectedly" (11 of 300 under load), which read as not closed. It is asked again now: `test_a_server_that_is_still_stopping_is_asked_again`.

## Restart required

No restart required. After the pull, once, on athena:

```bash
scripts/install_claude_tmux.sh
```

The session that does the pull, with Juniper's yes, runs it right after, from the primary checkout.

It backs up `~/.bashrc` first. Between the pull and that run, `claude-reopen` in shells with the old functions shows only names and folders: no titles, last prompts or open pull requests. A shell that was open before the install stays that way until it is closed.

## Risks / concerns

- Severity: medium
- Concern: a terminal she still wants is called safe. A half-typed prompt is invisible to it.
- Mitigation: it needs her yes to a list she has seen, looks again before each close, and keeps the conversation.

- Severity: low
- Concern: 10 of the 162 worked in a folder that is gone now (checked 2027-01-01 at 01:54 UTC), so `claude-reopen` refuses to resume them after a close.
- Mitigation: the transcript stays. Making the folder again lets Claude resume it.

- Severity: low
- Concern: a brief can be nearly empty. Of the 162, 8 are not in the map's snapshot, so their brief has no first or last prompt. 4 of those already have a brief from their own exit, which is kept.
- Mitigation: the transcript stays, and the session id is in the record of the run.

- Severity: low
- Concern: Orion cannot read the record of a run. It is a file on the host, outside their containers.
- Mitigation: the session that closes a list posts the totals on this pull request.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6114

🤖 Generated with [Claude Code](https://claude.com/claude-code)
