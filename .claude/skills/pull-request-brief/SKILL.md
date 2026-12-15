---
name: pull-request-brief
description: Writes the plain-language brief at the top of a pull request before the technical report. Use when opening a pull request, writing a PR description or PR report, or running gh pr create.
---

# Plain-language pull request brief

Before `gh pr create`, read [docs/agent-contract/pull-request-brief.md](../../../docs/agent-contract/pull-request-brief.md) and follow it.

Look up the arc, the earlier pull requests, and each related ticket. Write the six headings in that file, in that order, then the technical report starting at `## Summary`. A link or a title alone does not count as a ticket. If you cannot tell what a ticket means after reading it, say so.

The client hook refuses a create that skips a part. The refusal names `docs/agent-contract/pull-request-brief.md`.
