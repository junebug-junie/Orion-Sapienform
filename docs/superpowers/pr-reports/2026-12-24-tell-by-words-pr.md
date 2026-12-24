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
- It does not measure how often a search by words is right. The accuracy check covers pull request numbers only.
- A session that was moved to the background has a new id and no tmux pane. It still cannot be told, and the search says it is unsure.

## Summary

- `tell` by words asks when `map_links_ok` is not true. Before, only pull request numbers did.
- `find()` returns `exact` in place of `by_pr`: only an exact address skips the check.
- The README now says when the stopped-links rule really fires: 4 hours counted from the start of the hour of the newest link.

## Outcome moved

On the old-format map of 2026-12-24, 24 of 83 live workstream names gave one session where new data gives two or three (counted by the reviewer). Those would have been sent without asking. Now they ask.

## Current architecture

A search by words matches the titles of pull requests a session linked, and follows handoffs by `last_work_at`. Both come from the map. An old map has no `last_work_at`, so a session that went on working after its handoff was not seen.

## Architecture touched

The command line of the dev-universe control plane. No Orion service, bus channel or database.

## Files changed

- `orion/dev_universe/control/cli.py`: the check covers every search that is not an exact address
- `orion/dev_universe/control/find.py`: `exact` in place of `by_pr`
- `orion/dev_universe/tests/test_control_find.py`: one new test, and one that had locked in the unsafe behavior
- `orion/dev_universe/README.md`, `docs/superpowers/pr-reports/2026-12-24-supervisor-tell-pr.md`: corrected text

## Schema / bus / API changes

- None. `by_pr` was internal, and nothing else read it.

## Env/config changes

- None.

## Tests run

```text
pytest -q orion/dev_universe/tests orion/dev_economics/tests   482 passed
With the check switched off, 3 tests fail, the new one among them.
```

## Evals run

```text
python -m orion.dev_universe.evals.run_find_eval   60 pull requests: 51 right, 0 wrong, 9 ask (numbers only, not words)
```

## Docker/build/smoke checks

```text
No container is touched. Not run against the live control plane: the live map is good now, so the case does not occur there.
```

## Review findings fixed

- Finding: words were sent on an old map, to a successor, while the first session still worked.
  - Fix: every search that is not an exact address asks when the map cannot be trusted.
  - Evidence: `test_words_on_an_old_map_do_not_send_to_a_successor_while_the_first_session_still_works`
- Finding: words also depend on pull request links, so a changed link format could leave only a guest session.
  - Fix: the same check.
  - Evidence: `test_when_links_may_be_written_in_a_new_way_the_owner_is_not_trusted`
- Finding: the README gave the wrong start for the 4-hour rule.
  - Fix: the text.
  - Evidence: `orion/dev_universe/README.md`

## Restart required

```text
No restart required. The command line runs from the primary checkout, so the next pull there is enough.
```

## Risks / concerns

- Severity: low
- Concern: if Claude Code changes its link format, every search by words asks until the parser is fixed.
- Mitigation: that is the intent. An exact session name still works, and the message says why.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5862

🤖 Generated with [Claude Code](https://claude.com/claude-code)
