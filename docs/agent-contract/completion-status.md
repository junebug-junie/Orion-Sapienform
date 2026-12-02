# Completion status definitions (CLAUDE.md section 19)

Moved verbatim out of `CLAUDE.md` (which loads every turn). Read on demand.

End every task with exactly one status.

### DONE

Use only when:

- implementation is complete
- tests passed
- evals passed or eval gap is explicitly handled
- review ran
- material review findings are fixed
- branch is committed
- branch is pushed
- PR report is provided
- restart commands are listed

### DONE_WITH_CONCERNS

Use when the task is complete but material concerns remain.

Include:

```markdown
## Concerns

- Severity:
- Issue:
- Impact:
- Proposed follow-up:
```

### BLOCKED

Use when work cannot continue.

Include:

```markdown
## Blocker

## What I tried

## Evidence

## Needed to unblock
```

### NEEDS_CONTEXT

Use when missing information is required before continuing.

Include:

```markdown
## Needed context

## Why it matters

## Exact question
```

Never say “partially done.”
