## Summary

Follow-up to PR #4365, answering Orion's review.

- The deploy gate now blocks a live value that should be a JSON list or map but is plain or broken text.
- While an entry is held, a live value that already covers main is left alone, so host-only entries survive.
- A change of shape is held until it is on main, without reverting an applied value or leaving it short.
- A plain sync now fetches origin/main before planning.

## Outcome moved

Closes the ways Orion found to still leave the live `.env` wrong for main.

## Current architecture

PR #4365 held entries main lists, but only for same-shape values.

## Architecture touched

`scripts/sync_local_env_from_example.py`, `scripts/check_env_template_parity.py`, their tests.

## Files changed

- The two scripts and `tests/scripts/test_sync_local_env_from_example.py`.

## Schema / bus / API changes

- Behavior changed: as in Summary. A list/map swap still does not block the gate (existing decision, test `test_type_change_does_not_block`).

## Env/config changes

- None.

## Tests run

```text
pytest (sync, parity, session-thread hooks, rebuild, git safety hooks): see PR checks; sync + parity pass locally
```

## Evals run

```text
No eval harness for these scripts.
```

## Docker/build/smoke checks

```text
No Docker change. New gate run read-only over every live service .env: nothing blocked.
```

## Review findings fixed

- Finding: shape hold could put main's old value back over an applied value.
  - Fix and evidence: `test_shape_hold_never_reverts_an_applied_value_or_leaves_it_short`.
- Finding: shape hold could keep a live value short of main.
  - Fix and evidence: same test.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low. An empty `KEY=` or a value with an inline comment against a list/map template now blocks. No live instance today.
- Issues opened: #4388.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4390

🤖 Generated with [Claude Code](https://claude.com/claude-code)
