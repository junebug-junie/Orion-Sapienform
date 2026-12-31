## Summary

- `CLAUDE.md` shrinks from 57.6 KB to 34.6 KB (about 40% less loaded every turn).
- Ten procedure blocks moved word for word into `docs/agent-contract/`: backfill protocol, Docker post-pull details, PR template, completion statuses, subagent preamble, confusion protocol, touched-file checklist, git hook and worktree lore plus agent board, design-mode template, graphify incident details.
- Every section heading stays, so "section 14" style references in scripts still resolve. Each stub keeps the rule and links the doc.

## Outcome moved

Less context loaded per turn. No rule was dropped or reworded, except two lines of stub prose.

## Tests run

```text
git diff --check: clean. Code fences balanced in CLAUDE.md (54) and every moved doc.
No test or script reads CLAUDE.md content (one comment mention only).
```

## Evals run

None apply (docs only).

## Env/config changes

None.

## Restart required

No restart required.

## Risks / concerns

- Severity: low. Agents must open a doc for the long form. Stubs carry the hard rules (deploy only from clean main, snapshot before backfill, one status per task).
- Not touched: the user-global `~/.claude/CLAUDE.md` and memory index (MEMORY.md is over its size limit separately).
