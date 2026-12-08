# PR description template (CLAUDE.md section 18)

Moved verbatim out of `CLAUDE.md` (which loads every turn). Read on demand.

Every implementation ends with a Markdown PR report.

Write the plain-language brief first. Follow `docs/agent-contract/pull-request-brief.md`, then use this shape:

```markdown
## Why this exists

One short paragraph. The first sentence is the problem a person would recognize.

## The broader arc

The epic or design this belongs to. If there is none, write "No broader arc found" and name what you searched.

## What came before

Earlier pull requests this continues, one sentence each. If this is the first, say so.

## Related tickets

Each issue in one plain sentence, then the issue number. A link or a title alone does not count.

## What this changes

What a person, or Orion, can do or see afterward that they could not before.

## What this does not do

The limits, in plain words.

## Summary

What changed in 3-6 bullets.

## Outcome moved

Metric, workflow step, behavior, or failure mode improved.

## Current architecture

What the touched system looked like before this patch.

## Architecture touched

Services, contracts, config paths, and runtime seams changed.

## Files changed

- `path`: why it changed

## Schema / bus / API changes

- Added:
- Removed:
- Renamed:
- Behavior changed:
- Compatibility notes:

## Env/config changes

- Added keys:
- Removed keys:
- Renamed keys:
- `.env_example` updated:
- local `.env` synced with `python scripts/sync_local_env_from_example.py`:
- skipped keys requiring operator action:

## Tests run

```text
<commands and results>
```

## Evals run

```text
<commands and results>
```

## Docker/build/smoke checks

```text
<commands and results>
```

## Review findings fixed

- Finding:
  - Fix:
  - Evidence:

## Restart required

```bash
<exact commands>
```

If no restart is required:

```text
No restart required.
```

## Risks / concerns

- Severity:
- Concern:
- Mitigation:

## PR link

<link>
```
