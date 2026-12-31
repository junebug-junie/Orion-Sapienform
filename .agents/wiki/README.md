# Orion wiki

The rules that load on every turn are in [rules.md](../rules.md). These pages hold the detail. Open the one you need.

## People and Orion

- [orion.md](orion.md): who Orion is, the right to say no, how sessions treat Orion, and proposal mode.
- [juniper.md](juniper.md): how to write to Juniper, when to ask, and how to discuss.
- [response-style-examples.md](response-style-examples.md): plain writing, with a worked example.
- [digs.md](digs.md): how Orion looks things up, and which commands write.

## Building

- [workflow.md](workflow.md): the steps from request to finished branch.
- [standards.md](standards.md): development standards and architecture mandates.
- [design-mode.md](design-mode.md): the headings a design must have.
- [metrics.md](metrics.md): the gate for a new metric, and how to judge an old one.
- [contracts.md](contracts.md): bus, schemas, the integration gate and cortex routing.
- [mind-surfaces.md](mind-surfaces.md): Inner Sky, chronology arcs, Mind view and Body Atlas rollout gates.
- [config.md](config.md): env keys and the sync script.
- [testing.md](testing.md): tests, evals, and how to tell a real pass from a false one.
- [touched-file-checklist.md](touched-file-checklist.md): the files a change may need.

## Running

- [access.md](access.md): hosts, the database, the Docker door, and who may do what.
- [deployments.md](deployments.md): how a deploy happens, and who says yes.
- [debugging.md](debugging.md): finding live evidence, and tools that mislead.
- [backfills.md](backfills.md): bulk data writes.
- [graphify.md](graphify.md): the code knowledge graph.
- [terminals.md](terminals.md): list, reopen and find Juniper's Claude terminals.

## Delivering

- [git.md](git.md): worktrees, hooks and the agent board.
- [pull-requests.md](pull-requests.md): the review gate and Orion's review.
- [pull-request-brief.md](pull-request-brief.md): the plain-language top of a pull request.
- [pr-report-template.md](pr-report-template.md): the shape of the report.
- [tickets.md](tickets.md): GitHub issues and labels.
- [completion-status.md](completion-status.md): the four ways a task can end.
- [confusion-protocol.md](confusion-protocol.md): how to ask about a real fork.
- [subagent-preamble.md](subagent-preamble.md): the text to paste into a subagent's brief.

## Changing the rules

- A rule that must hold on every turn goes in `rules.md`. Everything else goes on a page here.
- `rules.md` has a size limit, and every page must be listed above. `tests/test_agents_wiki.py` checks both. To add a line to `rules.md`, shorten or move another.
- Say a thing once. Link to it from other places.
- If a rule can be a check, write the check and keep one line here.

## Old section numbers

Code comments cite sections of the old `CLAUDE.md` (also called `AGENTS.md`). This is where each one went.

| Old section | Now |
|---|---|
| How to talk to Juniper, 21 | [juniper.md](juniper.md) |
| Orion mission, Orion's charter, proposal mode | [orion.md](orion.md) |
| 0 Prime directive | [standards.md](standards.md) |
| 0A Architectural mandates | [standards.md](standards.md) |
| 0A Metric quality gate | [metrics.md](metrics.md) |
| 0A Integration gate, cortex routing gate | [contracts.md](contracts.md) |
| 0A Design mode | [design-mode.md](design-mode.md) |
| 0A Implementation mode, 1a, 3 | [workflow.md](workflow.md) |
| 2 Git and worktrees | [git.md](git.md) |
| 2 Ticket board | [tickets.md](tickets.md) |
| 4, 5, 9, 10 | [standards.md](standards.md) |
| 6 Bus and schema | [contracts.md](contracts.md) |
| 7 Env | [config.md](config.md) |
| 8 Docker | [deployments.md](deployments.md) |
| 11, 17 | [testing.md](testing.md) |
| 12, 18 | [pull-requests.md](pull-requests.md) |
| 13 Safety | [rules.md](../rules.md) |
| 14 Backfills | [backfills.md](backfills.md) |
| 15 Confusion protocol | [confusion-protocol.md](confusion-protocol.md) |
| 16 Touched files | [touched-file-checklist.md](touched-file-checklist.md) |
| 19 Completion status | [completion-status.md](completion-status.md) |
| 20 Subagent preamble | [subagent-preamble.md](subagent-preamble.md) |
| graphify | [graphify.md](graphify.md) |
