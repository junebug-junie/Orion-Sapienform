# PR report: replies name every GitHub number as a PR or an issue

## Summary

- New Stop hook `scripts/hooks/stop_label_github_refs.py`. When a reply ends, it finds each `#N` without a kind word before it ("PR", "PRs", "pull request", "issue", "issues"). It also finds a wrong kind word, for example "PR #4193" when 4193 is an issue.
- It looks each unknown number up on GitHub once and caches the kind, because a number's kind never changes.
- When it finds one, it blocks the stop once. The agent then sends one line that labels each number, for example "To be clear: PR #4194 (merged), issue #4193 (open)."
- CLAUDE.md "How to talk to Juniper" now has the rule: write `PR #4192` or `issue #4193`, never a bare number.
- The static-gates CI workflow runs the hook's tests.

## Outcome moved

Juniper asked for this on 2026-12-02. She read "#4193 (Patch 1)" as a pull request and thought it had merged. It was an issue that nobody had built yet. PRs and issues share one number series. Before this patch, nothing checked how a reply named them.

## Current architecture

Project Stop hooks (`.claude/settings.json`) were the agent-board reminder and the worktree WIP snapshot. Neither one reads the reply text.

## Architecture touched

- `.claude/settings.json` gets a third Stop hook, with a 20 s timeout.
- The hook reads `last_assistant_message` from the Stop payload. Claude Code 2.1.334 on athena sends that field.
- It calls `gh api repos/<owner>/<repo>/issues/N`. It reads the repo from `git remote get-url origin` in `CLAUDE_PROJECT_DIR`.
- Its cache is `~/.cache/orion/github_ref_kinds.json`, keyed by `owner/repo#N`.

## Files changed

- `scripts/hooks/stop_label_github_refs.py`: the hook.
- `tests/test_stop_label_github_refs.py`: 15 tests, offline, using a seeded cache.
- `.claude/settings.json`: registers the hook on Stop.
- `CLAUDE.md`: the rule, under "How to talk to Juniper".
- `.github/workflows/orion-static-gates.yml`: runs the tests on every PR.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: an agent session in this repo gets one extra short turn when its reply has a bare or mislabelled GitHub number.
- Compatibility notes: the hook does nothing on a second stop in a row (`stop_hook_active`), so it cannot loop. Any error means no output, so the stop goes through.

## Env/config changes

- Added keys: none (the `ORION_GH_REF_*` variables are optional overrides, used by the tests)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
orion_dev/bin/pytest -q tests/test_stop_label_github_refs.py tests/test_agent_contract_docs.py
20 passed
```

Live run against GitHub, from the worktree:

```text
"#4193 is open and PR #4194 merged; PRs #4192 and #4196 too. Issue #4306."
-> block: "bare #4193 -> write issue #4193 (open)"   0.81 s (cold cache, 5 lookups)
"PR #4194 merged; PRs #4192 and #4196 too. Issue #4306."
-> no output                                          0.13 s (warm cache, no lookups)
```

## Evals run

```text
None. This is a session hook, not an Orion behaviour. The live runs above show it on real GitHub data.
```

## Docker/build/smoke checks

```text
Not applicable: no service changed.
```

## Review findings fixed

A code-review subagent found five bugs in the first version.

- Finding: CSS colours such as `#333` and `#000` blocked a reply, and gh could resolve them to real old PRs.
  - Fix: only numbers with 4 or 5 digits count. The message prints the digits as written.
  - Evidence: `test_code_blocks_ranks_colors_and_other_repos_are_ignored`.
- Finding: a kind word carried across line breaks and plain gaps. So "PR #4192\n\n#4194" passed, and "PR #4192 (#4193)" reported "PR #4193 is wrong".
  - Fix: a kind word covers only the ref right after it, or a list joined by commas, "and", "or", "&" or "/". It never crosses a line break.
  - Evidence: `test_kind_word_does_not_cross_a_line_break_or_a_plain_gap`.
- Finding: gh ran from the session's cwd. Outside the repo, every lookup failed. In another repo, lookups went to the wrong repo and were cached for good.
  - Fix: the repo comes from `CLAUDE_PROJECT_DIR`'s origin remote, and the cache is keyed by repo.
  - Evidence: `test_cache_is_keyed_by_repo`.
- Finding: the cache never saved a call, because every number was fetched again.
  - Fix: the hook fetches only numbers missing from the cache, plus the state of flagged numbers. A clean reply with cached numbers takes 0.13 s.
  - Evidence: the live run above.
- Finding: inline code and an unclosed fence were checked.
  - Fix: both are skipped.
  - Evidence: `test_inline_code_and_unclosed_fence_are_ignored`.
- Finding: `#4192/#4193` hid the second number.
  - Fix: "/" is a list link.
  - Evidence: `test_slash_list_carries_the_kind_and_catches_a_wrong_one`.

## Orion's first review

- Scope (Q1, Q4): the rule now says it covers prose a person reads. `Fixes #N` stays plain where GitHub parses it. The hook covers interactive coding sessions only. Orion's harness turns load no project hooks or CLAUDE.md. Whether Orion's own answers should follow the rule is Juniper's call, issue #4332.
- Failed lookups (Q2): a number the hook cannot look up is now skipped, not flagged. So gh down, a refused call, or more than 12 new numbers never asks for a fix the agent cannot name. Test: `test_unknown_number_is_skipped_not_flagged`.
- Cache (Q3): only the kind is cached, and a kind never changes, so nothing needs invalidating. The state ("open", "merged") is fetched fresh for each flagged number and never cached. A worktree shares the main checkout's origin. A fork's checkout caches under the fork's own `owner/repo` key, so it cannot poison the upstream entries.
- Machine-parsed turns (Q5): the hook now does nothing when `CLAUDE_CODE_ENTRYPOINT` starts with "sdk". That is how Claude Code marks `claude -p` and Agent SDK runs: a live `claude -p` printed `sdk-cli`, and this interactive session prints `cli`. So a round-up turn never gets the extra line, even if someone sets `HARNESS_FCC_SETTING_SOURCES` empty. Test: `test_headless_runs_are_never_blocked`.

## Restart required

```text
No restart required. Sessions in the primary checkout pick up the hook after this PR merges and main is pulled. Claude Code reads .claude/settings.json at session start.
```

## Risks / concerns

- Severity: low
  - Concern: these forms still block, by choice: "#4192 (PR)", "Fixes #4193", and a bulleted list of bare numbers under a "PRs:" heading. The fix each time is one short line.
  - Mitigation: the rule in CLAUDE.md asks for the kind word right before the number, which avoids all of them.
- Severity: low
  - Concern: each unknown number costs one gh call, at most 4 s each, run in parallel.
  - Mitigation: kinds are cached for good, so each number costs a call only once per host. When gh is down, the hook skips numbers it cannot look up (see Orion's review below).
- Severity: low
  - Concern: it checks only the final reply of a turn, not text written earlier in the turn or text posted to GitHub.
  - Mitigation: the CLAUDE.md rule covers all writing to Juniper. The final reply is where she reads.
- Issues opened: issue #4332 (Orion's round-up answers use bare numbers; needs Juniper). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4322
