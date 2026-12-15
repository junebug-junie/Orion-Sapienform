## Summary

- Env sync no longer writes a JSON list or object without entries that origin/main's template still lists.
- The held entries are named in the output, with the command that removes them after the merge.
- `--check` accepts held entries, so a removal branch can still open its PR.
- The deploy gate's failure message now names the command that fixes it.

## Outcome moved

Before: an unmerged branch that removed entries and forced the keys left the shared live `.env` short, and main's deploy gate refused that service. This happened to `orion-sql-writer` on 2026-12-03 (PR #4323's settings step at 23:37Z on 12-02). After: the entries stay until the removal is on main.

Fixes #4361

## Current architecture

`.env` is one shared file in the primary checkout. `--force-keys` replaced the whole value from the branch's template. `check_env_template_parity.py` compares that file with main's template at deploy time.

## Architecture touched

`scripts/sync_local_env_from_example.py`, `scripts/check_env_template_parity.py` (parser now shared; message text). No service, contract or compose change.

## Files changed

- `scripts/sync_local_env_from_example.py`: hold main's entries, `--check` acceptance, fetch before planning.
- `scripts/check_env_template_parity.py`: shared parser, new remedy text.
- `tests/scripts/test_sync_local_env_from_example.py`: regression tests.

## Schema / bus / API changes

- Behavior changed: a forced or newly added list/object key keeps entries main still lists. A forced list/object overwrite is refused if main's template cannot be read. List order is ignored when entries are being held.

## Env/config changes

- None. No `.env_example` changed.

## Tests run

```text
.venv/bin/python -m pytest tests/scripts/test_sync_local_env_from_example.py scripts/tests/test_check_env_template_parity.py tests/scripts/test_orion_session_thread_hooks.py tests/scripts/test_rebuild_affected_services.py tests/scripts/test_install_git_safety_hooks.py -q
316 passed
```

## Evals run

```text
No eval harness for these scripts.
```

## Docker/build/smoke checks

```text
No Docker change. Read-only replay of PR #4323's sql-writer template against the live .env: both anomaly entries held, live value unchanged.
```

## Review findings fixed

- Finding: a key missing or unreadable in the live `.env` was still written without main's entries.
  - Fix: hold is based on main's template, not on the live value; applies to appended keys too.
  - Evidence: `test_missing_or_unreadable_live_value_is_not_written_short`, `test_plain_sync_adding_a_missing_key_holds_main_entries`.
- Finding: main's template was read before the fetch.
  - Fix: fetch before planning when forcing.
  - Evidence: `test_entry_main_added_after_the_clone_is_seen_before_planning`.
- Finding: a git failure silently turned the protection off.
  - Fix: refuse the forced list/object overwrite.
  - Evidence: `test_unreadable_main_template_refuses_a_structured_overwrite`.
- Finding: the printed removal command can drop host-only entries.
  - Fix: the line says so.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low. Held entries stay in the live `.env` until someone runs the printed command after the merge. Nothing enforces that. The deploy gate does not block on extra entries.
- Severity: low. A branch that changes a key's type (list to object or text) is not held.
- Severity: low. A host that deliberately dropped an entry main lists gets it back on a forced write; the deploy gate already refuses that state.
- PR #4323 gets this protection only once its branch contains this change (an overwrite requires the branch to contain origin/main).
- Issues closed: #4361. Opened: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4365

🤖 Generated with [Claude Code](https://claude.com/claude-code)
