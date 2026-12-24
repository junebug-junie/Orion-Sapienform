## Why this exists

Hub is down. It has crashed on every start since the deploy at 21:24 UTC on 2026-12-24. Juniper asked for this pull request.

## The broader arc

Keeping Hub, Juniper's way to talk with Orion, running.

## What came before

- PR #5882 (merged) added the page that shows what Orion did. One line in it cannot be read by Python 3.10, which Hub's image runs. CI runs Python 3.12, which accepts it.

## Related tickets

No ticket covers this. Hub went down at the 21:24 UTC deploy on 2026-12-24, and Juniper asked for the fix directly.

## What this changes

- Hub starts again.
- A test finds lines like this one in CI, for Hub's code and the shared `orion/` code.

## What this does not do

- It does not change what the page shows.
- It does not move Hub to a newer Python.
- **UNVERIFIED live** until it is merged and deployed.

## Summary

- `prime_gate_routes.py`: the stop link is built on its own line, so the f-string no longer reuses its own quotes.
- `test_python310_fstrings.py`: reads the files and reports any string inside an f-string that uses the same quote.

## Outcome moved

Hub goes from crashing at every start to starting. Checked in its image, not live.

## Current architecture

Hub's image is Ubuntu 22.04 with Python 3.10.12. Its tests run on 3.12.

## Architecture touched

Hub only.

## Files changed

- `services/orion-hub/scripts/prime_gate_routes.py`: the fix
- `services/orion-hub/tests/test_python310_fstrings.py`: the test

## Schema / bus / API changes

- None

## Env/config changes

- None

## Tests run

```text
test_python310_fstrings.py: failed on the old line (prime_gate_routes.py:93), 2 passed with the fix
test_prime_gate_routes.py: 25 passed
```

## Evals run

```text
None. No model behavior changes.
```

## Docker/build/smoke checks

```text
In Hub's live image, Python 3.10.12, no network:
- compiled services/orion-hub and orion: 3697 files, 0 bad (1 bad before the fix)
- import scripts.main with Hub's real settings: ok, 463 routes
No new image was built.
```

## Review findings fixed

- No code review was run before opening, because Hub is down.

## Restart required

```bash
git pull   # in the primary checkout on athena; rebuilds orion-hub, and anything else merged since 56949bfea8
```

## Risks / concerns

- Severity: low
  - Concern: the test knows about reused quotes only. Other syntax that 3.10 cannot read, such as a backslash inside an f-string's braces, would pass it.
  - Mitigation: none here. Running the tests on the image's own Python would close it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5900

🤖 Generated with [Claude Code](https://claude.com/claude-code)
