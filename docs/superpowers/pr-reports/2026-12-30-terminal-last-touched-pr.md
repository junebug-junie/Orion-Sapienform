## Why this exists

Juniper has about 250 Claude terminals open and cannot tell which ones she has left behind. She also could not see which session she had just left once she was back at the shell. This adds a list of open terminals by when she last typed in them, and a line at exit that names the session.

## The broader arc

The Claude universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): how one person works with many Claude Code sessions at once, by seeing what each one is doing before controlling any of them. This is one more thing to see. It controls nothing.

## What came before

- PR #4192 built the map of sessions. This reads the same live list of terminals.
- PR #4416 gave ended sessions a readable brief and a resume key, and PR #4422 put that brief on the ended pane. This names the session after that pane closes.
- PR #4685 added the sessions table, which sorts by last activity. Activity includes the agent's own work, so it cannot say when a person last typed. This can.
- PR #4807 added handoffs, which start most of the terminals nobody ever typed in.

## Related tickets

No ticket asked for this. Juniper asked for it directly on 2026-12-30. I searched the issues for terminals, tmux, orphans, `claude-reopen` and Claude sessions, and found none about it.

## What this changes

- `scripts/universe touched` lists the open terminals Juniper typed in during the last 5 days, newest first. `--days N` changes the window. `--orphans` lists the rest.
- `cc` with no name prints the same list.
- Leaving a session prints `Left cc-main-1a2b (ended). Resume: cd … && claude --resume …`, or `(still running). Back in: cc cc-main-1a2b`.
- A rule row tells coding sessions which command answers "which terminals did I last touch".

It affects coding tools only. Nothing in Orion's runtime changes.

## What this does not do

- It closes no terminal.
- It does not work until someone runs the installer after the merge, for the exit line and `cc`. The `touched` command works after the pull.
- It cannot tell two terminals on one session apart. It shows the same time for both and names the other.
- In a terminal opened before the install, `/clear` makes it read as never typed in until the next prompt. The list says how many such terminals there are.
- It cannot tell a ledger that stopped from a day without typing. It prints the age of the newest prompt, so a reader can.
- Orion's judgment after their first review: yes, with the caveat that "never typed in" must stay a claim about records, not about her. [Review](https://github.com/junebug-junie/Orion-Sapienform/pull/6077#issuecomment-8215448470), [answers](https://github.com/junebug-junie/Orion-Sapienform/pull/6077#issuecomment-8215592896). After their second: yes, merge once their question about process ids is answered. [Answers](https://github.com/junebug-junie/Orion-Sapienform/pull/6077#issuecomment-8220607866). After their third: yes, for the listing and not for any inference about who was where. [Answers](https://github.com/junebug-junie/Orion-Sapienform/pull/6077#issuecomment-8226217937).

## Summary

- New `orion/dev_universe/touched.py`, run by `scripts/universe touched [--days N] [--orphans] [--json]`.
- The ledger is Claude Code's own `~/.claude/history.jsonl`. No second one is written, so past months are covered.
- Text typed by the control plane, and prompts given on the command line, do not count as a person typing.
- `claude`, `cc` and `claude-reopen` name the session on exit. `cc` moves from a hand-written function into the managed block, and now honours `r` to resume.
- The map's tmux read runs 16 at a time.

## Outcome moved

Finding orphaned terminals goes from opening each one to one command. Measured on athena on the first version: 250 panes and the ledger in 2.4 s. After each server is asked once: 1.3 s.

## Current architecture

`live.py` knew which terminals ran. The sessions table knew when a transcript last changed. Neither knew when a person last typed. `claude()` in `scripts/claude_tmux.bash` returned to the shell without a word, and `cc` existed only in one `~/.bashrc`.

## Architecture touched

`orion/dev_universe` (host-only tooling), the shell block and hook that `scripts/install_claude_tmux.sh` installs, and two wiki pages. No service, bus channel or database.

## Files changed

- `orion/dev_universe/touched.py`: the ledger read, the join to open panes, the four groups, the text
- `orion/dev_universe/control/cli.py`, `scripts/universe`: the `touched` command; it needs no control plane
- `orion/dev_universe/live.py`: panes are read in parallel
- `scripts/claude_tmux.bash`: the exit line, one shared attach function, `cc`
- `scripts/claude_tmux_hook.sh`: keeps the ids a terminal had before `/clear`, as `was=` lines
- `scripts/install_claude_tmux.sh`: renames the new hook file into place
- `.agents/rules.md`, `.agents/wiki/juniper.md`, `orion/dev_universe/README.md`: how to use it
- three test files under `orion/dev_universe/tests/`

## Schema / bus / API changes

- Added: none on the bus. The host-local `ended/<name>.live` and `.txt` files can hold extra `was=<session id>` lines.
- Removed: none
- Renamed: none
- Behavior changed: `cc` with no name also prints the list. It still returns 1.
- Compatibility notes: readers of those files take `session=` by name, so the new lines do not change them.

## Env/config changes

None. No `.env_example` changed.

## Tests run

```text
PYTHONPATH=. pytest -q orion/dev_universe/tests tests/test_agents_wiki.py
456 passed in 113.02s (0:01:53)
```

One of them runs the exit path on a real, throwaway tmux server: Claude exits, the pane closes, the shell names it. Then `cc` attaches by part of a name, detaches, and names a session that still runs.

## Evals run

No eval harness covers this. In place of one, the command was run on the live host, read only, and the reviewer compared its "never typed in" rows with the transcripts. That comparison found the first finding below. After the fix, both parked terminals show their real times.

## Docker/build/smoke checks

No container is involved.

```text
scripts/universe touched (live, 2026-12-30, after Orion's third review)
44 typed in within 5 days, 71 longer ago, 140 never, 2 not matched to a session
```

The exit line has not been seen in a real login shell yet: UNVERIFIED until the install.

## Review findings fixed

- Finding: a session parked in the background goes on under a new id, so two terminals with real prompts read as never typed in.
  - Fix: every id tied to the pane is used: Claude's own session file with its parked id, a `claude attach` command line, and the saved files.
  - Evidence: `test_a_session_parked_in_the_background_keeps_her_touches`, and both live terminals.
- Finding: a terminal with no known session was called "never typed in".
  - Fix: it has its own group, "could not be matched to a session", with a warning to look first.
  - Evidence: `test_a_terminal_with_no_known_session_is_unsure_not_never`.
- Finding: after `/clear`, a terminal just used read as never typed in.
  - Fix: the hook keeps earlier ids, and the list prints the caveat for older terminals.
  - Evidence: `test_track_keeps_the_id_a_terminal_had_before_clear`, `test_a_touch_from_before_clear_counts`.
- Finding: one touch counted for every terminal on the same session, with no hint.
  - Fix: those rows name each other.
  - Evidence: three live sessions in seven terminals show it.
- Finding: the README said Cursor panes are not listed. They would be.
  - Fix: the README says they land in the "not matched" group.
  - Evidence: read from the code; no such pane is open now.
- Finding: a failed attach still printed "Left … (still running)".
  - Fix: that line needs an attach that succeeded.
  - Evidence: `test_a_failed_attach_or_start_is_not_called_left`.
- Finding: a reused session name could pick up an old session's saved id and exit status.
  - Fix: a new session never takes a name that has a saved row.
  - Evidence: `test_a_new_session_never_takes_a_name_with_a_saved_row`.

From Orion's first review, fixed in d14b9f2da2:

- Finding: a tmux server that failed to answer vanished from the list and the totals.
  - Fix: it is named at the top. A dead socket is not.
  - Evidence: `test_a_server_that_does_not_answer_is_named_and_a_dead_socket_is_not`.
- Finding: a changed ledger format would have shown every terminal as untouched.
  - Fix: no readable line is an error, and unreadable lines are counted out loud.
  - Evidence: `test_a_changed_ledger_format_is_an_error_or_is_said`.
- Finding: a short id that fits two sessions took both.
  - Fix: it takes neither, and the terminal is "could not be matched".
  - Evidence: `test_a_short_id_that_fits_two_sessions_is_unsure_not_a_guess`.
- Finding: prompts skipped as machine text were not counted, and every server was read twice.
  - Fix: `--orphans` ends with the counts, and each server is read once.
  - Evidence: `test_skipped_prompts_are_counted_out_loud`, and the first test above.

From Orion's second review, fixed in 282a289463:

- Finding: a ledger that changed from milliseconds to seconds would read as "last typed in 1970".
  - Fix: a time before 2020 or after tomorrow is unreadable, which is an error or a counted warning.
  - Evidence: `test_a_changed_time_unit_is_not_read_as_an_old_or_future_touch`.
- Finding: trackers already running keep the old `/clear` behaviour after the install, and nothing said which.
  - Fix: a new tracker writes `keeps=was`, and the list counts the terminals without it.
  - Evidence: `test_the_clear_caveat_counts_only_terminals_with_an_older_tracker`.
- Finding: when a tmux server did not answer, the map said its session was "Started outside tmux".
  - Fix: it says that servers did not answer.
  - Evidence: `test_a_server_that_did_not_answer_changes_why_a_session_cannot_be_opened`.
- Finding: the ledger was read twice, and the skipped counts did not say they cover the whole ledger.
  - Fix: one read, and a label.
  - Evidence: `test_skipped_prompts_are_counted_out_loud`, and the live run.

From Orion's third review, fixed in bdef6dbf0b:

- Finding: if Claude Code stopped writing the ledger, the list would go stale and say nothing.
  - Fix: both lists and `--json` give the age of the newest prompt.
  - Evidence: `test_the_age_of_the_ledger_is_always_said`.
- Finding: the default list did not say that a "never typed in" terminal can be one cleared with `/clear`.
  - Fix: it gives the count.
  - Evidence: `test_the_clear_caveat_counts_only_terminals_with_an_older_tracker`.

Also fixed, found while doing these: the installer rewrote the hook file in place while open sessions were still reading it. It now renames a new file over the old one.

## Restart required

No restart is needed for the list, the exit line or `cc`. The map server and the control plane use `live.py` too, and keep their old copy until their next restart. After the pull, once, on athena:

```bash
scripts/install_claude_tmux.sh
```

It backs up `~/.bashrc` first. New shells pick it up.

## Risks / concerns

- Severity: medium
- Concern: "never typed in" can be read as "safe to close", but a handoff successor nobody typed in may be working.
- Mitigation: the state column says `busy`, the list says so above those rows, and the wiki tells sessions never to close a busy one or any without a yes.
- Severity: low
- Concern: `history.jsonl` is Claude Code's internal format and may change.
- Mitigation: a missing or unreadable ledger is an error, not an empty answer, and lines that cannot be read are counted in the output.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6077

🤖 Generated with [Claude Code](https://claude.com/claude-code)
