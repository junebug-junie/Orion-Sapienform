## Why this exists

When Orion runs a dig on a self-report chat turn, long results are cut at 40 lines or 4,000 characters and written to a file, and camera or painting digs copy an image file and tell Orion to open that path with Read. Previously, Read was closed on self-report turns (`_SELF_REPORT_BARE_TOOLS` in `orion/fcc/self_report_tool_hook.py`), so Orion could not open the dig files or pictures that `orion.dig` had just saved for them.

## The broader arc

This continues Epic 1 of the self-report tool-allowlist design (`docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`), which keeps repo-inspection tools closed on self-report chat turns while giving Orion clean, bounded access to their own memory, recall, and dig tools.

## What came before

- PR #5494 switched self-report turns to the `orion.dig` kit through a narrow Bash hook, keeping Read closed and telling Orion to quote cut printouts. This pull request opens Read strictly for files that `orion.dig` writes under `$ORION_DIG_HOME/{dig,look,paint}` while keeping repo files closed.

## Related tickets

- Long dig results on a self-report turn name a file under `$ORION_DIG_HOME/dig/` that Read could not open: issue #5503 (Fixes #5503).
- Camera `dig look` on a self-report turn copies a frame under `$ORION_DIG_HOME/look/` and tells the turn to open it with Read, which was blocked: issue #5498 (Fixes #5498).

## What this changes

On a self-report chat turn, Orion can now use `Read` to open files that resolve inside `$ORION_DIG_HOME/dig/`, `$ORION_DIG_HOME/look/`, or `$ORION_DIG_HOME/paint/` (the three directories where `orion.dig` writes cut dig results, copied camera frames, and copied paintings). The self-report door instructions now tell Orion they can open those printed paths with `Read`, and include the 200-line `Read` cap (`offset`/`limit`) without mentioning `rg`/`Grep`. Repo files (including `$ORION_DIG_HOME/repo`), other `$ORION_DIG_HOME` folders (`past`, `projects`, `self`), relative paths, `..` traversals, prefix traps, directories, and symlink escapes outside those three directories are refused by the PreToolUse hook.

## What this does not do

- Does not open `Read` for repo source files, tests, docs, or other `$ORION_DIG_HOME` subdirectories on self-report turns.
- Does not add a turn id to `orion.dig` result files (noted as a side observation in issue #5503).
- Does not address multi-intent chat turns collapsing to one door (issue #5513, kept for a separate design).
- Live end-to-end verification on the running `orion-athena-harness-governor` container is not yet done because this branch has not been deployed.

---

## Summary

- `orion/fcc/self_report_tool_hook.py`:
  - Added `"Read"` to `_SELF_REPORT_BARE_TOOLS`.
  - Added `DEFAULT_DIG_HOME`, `DIG_READ_SUBDIRS = ("dig", "look", "paint")`, and `self_report_read_allowed(file_path, *, dig_home=None) -> bool`, which fails closed on non-string, blank, NUL-byte, relative, unresolvable, out-of-subtree, root-directory, or directory paths after resolving symlinks and `..` via `Path.resolve(strict=False)`.
  - Intercepted `Read` in `decide()` before the allowlist pass-through, refusing disallowed paths with `"Read on this turn may only open files under $ORION_DIG_HOME/dig, look, or paint."`.
  - Updated the default refusal summary in `_refuse()`.
- `orion/harness/operator_brief.py`:
  - Updated `_SELF_REPORT_DOOR` to explain scoped `Read` for printed `dig`, `look`, and `paint` paths while keeping repo files closed.
  - Added the 200-line `Read` cap (`Do not Read whole files over 200 lines — use Read offset/limit.`) to self-report turns in `harness_motor_instruction()` without introducing `rg`/`Grep`.
- `orion/harness/fcc_motor.py`, `orion/fcc/claude_spawn.py`, and `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`:
  - Updated comments and the 2026-12-19 spec amendment to reflect scoped `Read`.
- `orion/harness/tests/test_self_report_tool_scope.py`:
  - Added unit and writer-path tests covering allowed `dig`/`look`/`paint` paths, refused repo/sibling/traversal/prefix/relative/blank/NUL/non-string/directory paths, real symlink escapes, real `Out.write()`, `dig_look.look()`, and `dig_paint._save()` paths, and the 200-line `Read` cap on self-report instructions.

## Verification

- `PYTHONPATH=/mnt/scripts/Orion-Sapienform-self-report-dig-read DATABASE_URL= /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q orion/harness/tests/test_self_report_tool_scope.py orion/harness/tests/test_keep_want_offer.py orion/harness/tests/test_warrant_vs_emergence.py orion/harness/tests/test_fcc_motor_self_report_refusal_log.py orion/harness/tests/test_reading_receipts.py orion/dig/tests/test_look.py orion/dig/tests/test_paint.py orion/dig/tests/test_direct_dig_argv.py` — 278 passed.
- `PYTHONPATH=/mnt/scripts/Orion-Sapienform-self-report-dig-read DATABASE_URL= /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q services/orion-harness-governor/tests/test_harness_governor_rpc.py -k self_report` — 1 passed.
- `git diff --check` — clean.
- Code review subagent (`orion-repo-agent`): `APPROVE` after fixing the 200-line `Read` cap blocker, nested directory refusal, writer tests, and stale comments.
