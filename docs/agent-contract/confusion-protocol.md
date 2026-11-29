# Confusion protocol (CLAUDE.md section 15)

Moved verbatim out of `CLAUDE.md` (which loads every turn). Read on demand.

Stop and ask Juniper when there is high-stakes ambiguity.

Examples:

- two plausible architectures with real trade-offs
- destructive operation with unclear scope
- production-touching action
- request contradicts an existing Orion pattern
- missing context would materially change the patch

When stopping, provide:

```markdown
## Ambiguity

## Option A

## Option B

## Recommendation

## Exact question for Juniper
```

Do not use the confusion protocol for routine implementation details, obvious fixes, or small reversible choices.
