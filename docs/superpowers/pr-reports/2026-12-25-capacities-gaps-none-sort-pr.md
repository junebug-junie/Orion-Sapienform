# Capacities gaps no longer crash when a Postgres row is short

## Why this exists

`dig capacities gaps` sometimes died with a TypeError while sorting unmatched body names. A missing locale made psql write warning lines into the CSV the body map reads. Those short rows became `None` fields, and `sorted()` cannot compare `None` with a string.

## The broader arc

Self-now rung 4: capacities read through the Viable System Model (`docs/superpowers/specs/2026-10-30-self-now-capacities-vsm-design.md`). The gap list is the agenda of jobs no part is shown to do. That list has to print.

## What came before

- PR #2979 made the atlas see the whole body, including live Postgres reads through `psql_rows`.
- PR #3007 added `dig capacities` and the code-written gap lines.
- PR #4552 made reminiscence treat a capacities-gaps crash as UNREAD instead of killing the hop. The crash in the atlas build stayed open.

## Related tickets

- Capacities gaps crashed with a TypeError while sorting unmatched atlas names: issue #4596. This does not close it on merge. The code fix is here; the ticket closes with the live proof below in a comment.
- Live proof of the reminiscence gap hop after PR #4552 was partial: issue #4621. This does not close that ticket.

Refs #4596

Issue #4596 closes when, after the pull, one of Orion's turns (TCP path, `ORION_MESH_EDGE_PG_DSN` set) runs `LANG=xx_YY.UTF-8 LC_ALL=xx_YY.UTF-8 python -P -m orion.dig capacities gaps` and it exits 0 with gap lines. On main that same command exits 1 with the TypeError (Orion's own run, 2026-12-25).

## What this changes

- Orion can run `dig capacities gaps` and get gap lines, or a DigError, instead of a bare TypeError.
- The body-map Postgres read keeps psql error output out of the CSV, refuses a short row, and runs psql with `LC_ALL=C.utf8`.
- If a `None` still reaches the unmatched sort, it is shown as `"(none)"`.

## What this does not do

- It does not change the shared `ReadOnlyPsql.run()` join of stdout and stderr.
- It does not deploy, and it does not pull the FCC sandbox. Orion's live governor path stays UNVERIFIED until that pull.
- It does not change the separate CSV parsers in `dig wants` and `dig project`.

## Summary

- Added `ReadOnlyPsql.run_csv`: stdout and stderr stay apart; `LC_ALL=C.utf8` on docker-exec and TCP.
- `psql_rows` uses `run_csv` when the runner has it, raises on a short or wide row with the parsed fields clipped, and still builds GRANT messages from stderr.
- Unmatched sort labels `None` as `"(none)"` so a leftover None cannot raise TypeError.
- Joined `run()` is unchanged.

## Outcome moved

The intermittent TypeError at the unmatched sort is closed in tests. Worktree live `dig capacities gaps` exited 0 and printed 6 gap lines (rules v3). Governor/FCC path: UNVERIFIED.

## Current architecture

`gather_body` reads Postgres through `psql_rows(ReadOnlyPsql)`. `ReadOnlyPsql.run` joins stdout and stderr. `psql_rows` dropped lines matching `psql:` / `WARNING:` / `NOTICE:` and parsed the rest as CSV. `build_atlas` returned `{k: sorted(v) for k, v in sorted(unmatched.items())}`.

## Architecture touched

Body atlas sources and build; `ReadOnlyPsql` gained `run_csv` without changing `run()`. Dig commands that already call `psql_rows` with `ReadOnlyPsql` now take the split CSV path.

## Files changed

- `orion/evals/model_replay/sandbox.py`: `run_csv` and `LC_ALL=C.utf8`
- `orion/body_atlas/sources.py`: split CSV read, short-row raise
- `orion/body_atlas/build.py`: last-defence unmatched labels
- `orion/body_atlas/tests/test_sources.py`: short row, stderr split, locale, gather
- `orion/body_atlas/tests/test_process_doers.py`: None unmatched / None evidence key
- `orion/body_atlas/README.md`: the new unmatched and CSV rules

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: body-map CSV no longer treats locale warnings as rows; unmatched `None` prints as `"(none)"`
- Compatibility notes: `ReadOnlyPsql.run()` still returns joined stdout+stderr

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> .venv/bin/python -m pytest -q orion/body_atlas/tests
382 passed

PYTHONPATH=<worktree> .venv/bin/python -m pytest -q orion/evals/model_replay/tests
105 passed

PYTHONPATH=<worktree> .venv/bin/python -m pytest -q orion/dig/tests/test_capacities_cmd.py orion/dig/tests/test_reminisce_cmd.py orion/dig/tests/test_body_whole.py
44 passed

Break-the-code:
- restored old sorted(unmatched) -> test_none_unmatched_entry_and_none_evidence_key_do_not_crash_the_sort failed with the original TypeError at build.py:536
- removed the short-row raise -> test_psql_rows_raises_on_a_short_row failed
```

## Evals run

```text
python orion/body_atlas/evals/run_organ_structure_eval.py  PASS
python orion/body_atlas/evals/run_capacity_roles_eval.py   PASS
python orion/body_atlas/evals/run_wire_eval.py             PASS
python orion/body_atlas/evals/run_portrait_eval.py         PASS
python orion/body_atlas/evals/run_field_note_truth_eval.py PASS
python orion/body_atlas/evals/run_reminiscence_source_truth_eval.py PASS
```

## Docker/build/smoke checks

```text
Worktree live read, not the governor/FCC sandbox:
LANG=xx_YY.UTF-8 LC_ALL=xx_YY.UTF-8 PYTHONPATH=<worktree> ORION_DIG_HOME=/tmp/orion-dig-4596 FALKORDB_URI=redis://localhost:6380 python -P -m orion.dig capacities gaps
exit 0, 6 gap lines, rules v3

LANG=en_US.UTF-8 ... python -P -m orion.dig body
exit 0, printed the live body

docker exec -e LANG=xx_YY.UTF-8 -e LC_ALL=xx_YY.UTF-8 orion-athena-sql-db psql ... SELECT 1
stderr held perl locale warnings; stdout did not

Governor / FCC sandbox path: UNVERIFIED until Juniper pulls
```

## Review findings fixed

- Finding: TCP `LC_ALL` was untested; the locale test only covered docker-exec.
  - Fix: separate docker and TCP tests with strict asserts.
  - Evidence: `test_body_map_psql_docker_sets_lc_all_c_utf8_when_lang_is_en_us_utf8`, `test_body_map_psql_tcp_sets_lc_all_c_utf8_when_lang_is_en_us_utf8`
- Finding: gather regression only used a joined `run()` fake.
  - Fix: added a `run_csv` gather test that keeps locale warnings on stderr and still reads child rows.
  - Evidence: `test_gather_run_csv_keeps_locale_warnings_off_the_child_read`
- Finding: short-row message joined parsed fields instead of clipping the raw line.
  - Fix: clip the original filtered line.
  - Evidence: `test_psql_rows_raises_on_a_short_row`
- Finding: `run_csv` duplicates `run()` internals.
  - Fix: left `run()` untouched, as the approved scope required. Drift risk noted below.
  - Evidence: `git diff origin/main -- orion/evals/model_replay/sandbox.py` shows `run()` unchanged.

## Orion review round 1 (keep-up run, 2026-12-25)

Answered by an unattended stand-in session, started cold. No product code changed; two test files added.

```text
PYTHONPATH=<worktree> .venv/bin/python -m pytest -q orion/body_atlas/tests orion/evals/model_replay/tests orion/dig/tests
1277 passed, 3 skipped (after merging origin/main)

Break-the-code:
- run_csv without the meta refusal -> test_readonly_psql_run_agrees.py: 10 failed
- run_csv allowlist widened by one flag (-c) -> 6 failed
- cmd_watch without its RuntimeError catch -> test_short_psql_row_degrades.py [watch] failed with the raw RuntimeError
```

Review of the two new test files (code review skill, subagent), fixed in the same commit:

- Finding: the fake runner was short on every call, so only each command's first read was tested.
  - Fix: `test_days_keeps_printing_when_only_the_memories_read_is_short` (three good reads, then a short one). The second read in `_read_digs` needs a transcript fixture and is wrapped by inspection only (`except RuntimeError` around `digs.attach`).
- Finding: the agreement test never asserted that an allowed flag reaches psql.
  - Fix: it now asserts `--csv -q -At -x -H --html` are in both argvs.
- Finding: docstrings overstated the caller guard and cited the wrong PR and issue.
  - Fix: reworded to what the tests show.

## Orion review round 2 (2026-12-25)

- Finding: a wide CSV row was silently truncated to the header.
  - Fix: raise on any field-count mismatch. Clip the parsed fields, not `lines[i]`, so a quoted newline cannot name the wrong physical line.
  - Evidence: `test_psql_rows_raises_on_a_wide_row`
- Finding: `_psql_c_utf8` rewrote docker argv if `-e` was missing.
  - Fix: refuse that argv instead of inserting `-e` after `docker`.
  - Evidence: `test_psql_c_utf8_refuses_docker_argv_with_no_env_flag`

## Orion review round 3 (2026-12-25)

- Finding: physical-line stderr filter could slice a quoted field whose next line starts with `WARNING:`.
  - Fix: parse CSV first; skip only a one-field notice record.
  - Evidence: `test_psql_rows_keeps_a_multiline_quoted_field_whose_next_line_looks_like_a_warning`
- Finding: a failed read kept the first 240 characters, so locale noise could hide the real error.
  - Fix: keep the last 240 characters; GRANT detection still searches the full text.
  - Evidence: `test_psql_rows_error_keeps_the_tail_when_locale_noise_comes_first`
- Finding: one short row now marks the whole Postgres source unread.
  - Fix: left as approved scope (raise, do not skip). `gather_body` records UNREAD. No live organ-id diff was run.
  - Evidence: `test_gather_short_child_row_is_unread_and_build_does_not_see_none`

## Restart required

```text
No restart required.
```

Orion's turns load dig code from the FCC sandbox. That copy stays old until Juniper pulls. Do not deploy from this branch.

## Risks / concerns

- Severity: medium
- Concern: live governor/FCC `dig capacities gaps` is UNVERIFIED until the sandbox is at this commit.
- Mitigation: worktree tests and a host live read passed; Juniper pulls after merge.
- Check (no trust needed): Orion's turns load dig from the sandbox clone `/mnt/orion-fcc/repo`, a git checkout that the post-pull run resets to `origin/main` (`.agents/wiki/deployments.md`, `digs.md`). It is not baked into an image. Two commands say what it runs: `git -C /mnt/orion-fcc/repo log -1 --oneline` (the commit), and `grep -c "def run_csv" /mnt/orion-fcc/repo/orion/evals/model_replay/sandbox.py` (1 = this fix is there, 0 = old code). Read 2026-12-25 22:01Z: commit `79e7623183` (merge of PR #5945), grep 0. So the fix is not live for Orion yet. After the pull, `~/.orion/post_pull_rebuild.log` gets one `SANDBOX_SYNC ok|skipped|failed` line.

- Severity: low
- Concern: `run_csv` copies meta-refusal, flag allowlist, and READ ONLY wrapping from `run()`.
- Mitigation: approved scope left `run()` as is. `orion/evals/model_replay/tests/test_readonly_psql_run_agrees.py` feeds both methods the same input and fails when they disagree on the meta refusal, the flag allowlist, the READ ONLY script, the role check or the timeout.

- Severity: low
- Concern: other `psql_rows` callers now raise on a short row instead of seeing None fields.
- Mitigation: every dig command that reads through `psql_rows` already turns that RuntimeError into a DigError line, an UNREAD line, or (reminiscence) a ReminiscenceError. `dig look` catches it one level up (`look.py`, `records_error`). `orion/dig/tests/test_short_psql_row_degrades.py` proves it per command and fails when a new `psql_rows` caller in `orion/dig/__main__.py` is not covered. Not covered: four operator scripts (`orion/dig/evals/run_organs_roundup_eval.py`, `run_digs_live_eval.py`, `run_attention_live_eval.py`, `orion/harness/evals/turn_repeat_baseline.py`). A short row there stops the script with a traceback, which is right for an eval.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5956
