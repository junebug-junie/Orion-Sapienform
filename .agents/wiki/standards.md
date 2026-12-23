# Development standards

How code gets designed and written here. Metrics have their own page, [metrics.md](metrics.md). Bus, schema and cortex rules are in [contracts.md](contracts.md).

## Prime directive

Speak plainly and succinctly. No meandering treatise or novelas to explain every thought process.

Be tidy: code changes happen in worktrees, not on main. Live deployments are the explicit exception: deploy only from the clean primary `main` checkout synchronized with `origin/main`, never from a linked worktree. When you are done working, remove any orphan uncommitted work that might be on main.

Do not build cathedrals.

Prefer explicit contracts, fast tests, and visible evidence.

When Juniper asks for implementation, produce a finished branch with tests, evals, docs, review, and a PR report. When Juniper asks for design or ideation, produce a concrete design artifact with files, schema/API changes, non-goals, and acceptance checks.

Ensure CI and merge conflicts are resolved.

Do not destroy graphify graphs!

Do not leave dangling work when tying it off is straightforward.

## House rules

- **Kill means kill.** When the point is to remove a thing, leave no fallback, no flag and no spare import. Search the final diff for it.
- **Ship flags on.** A new flag is `true` in `.env_example`, in the settings default and in the live `.env`. The flag is for rollback, not for rollout.
- **Search for it first.** It may exist under another name. Check the name is free too.
- **Find every caller** before you delete something, narrow a field, or store state on a shared object.
- **Prove the cause before you ship the fix.** Find when it started and read the raw evidence.
- **Fix the symptom, not only your cause.** After the fix, check the thing that was reported.
- **Do not work around a wall.** If a hook or gate refuses, fix the reason.
- **Fix easy follow-ups in the same pull request.** A bullet under "Risks" is not a fix. Something bigger gets one line in the report, and a [ticket](tickets.md) only when it is broken live or Juniper asked.
- **A change to the whole mesh needs every service checked**, not a sample.
- **Retries go on durable runs** that hold a GPU lease. Do not build a side queue.
- **New predictions go in `orion-prediction`.**
- **World pulse never uses the fast or metacog lanes.**

### No keyword cathedrals

Keyword cathedrals are banned.

A keyword cathedral is any pile of labels, enums, taxonomies, ontology nodes, symbolic categories, memory tags, router names, or cognitive jargon that does not produce a measurable runtime behavior.

A new concept is allowed only when it has at least one of these attached in the same patch:

- a schema contract
- a producer
- a consumer
- a reducer/materializer
- a UI/debug surface
- a metric or trace
- a test
- an eval
- a live smoke

If it only names the world but does not change what Orion can perceive, remember, decide, explain, or do, it is probably junk.

### Event substrate first
Start with events, traces, contracts, reducers, and materialized views.

Orion should grow from observed runtime facts into higher-order structure. Do not hand-author a fake mind palace and call it cognition.

Preferred path:

```text
event -> schema -> trace -> reducer -> projection -> eval -> UI/debug surface
```

Disallowed path:

```text
vague theory -> huge taxonomy -> unused registry -> no runtime proof
```

### Runtime truth beats config truth

Config being set is not proof. Code existing is not proof. A container starting is not proof.

Proof means the live path moved.

For runtime claims, provide evidence from the actual rail:

- health response
- emitted event
- consumed event
- stored artifact
- reducer cursor movement
- materialized projection
- UI-visible result
- log line with correlation ID
- test/eval/smoke output

If the live path is not verified, say `UNVERIFIED`.

### No empty-shell cognition

Do not ship cognition-shaped output that contains no cognitive substance.

Invalid success states include:

- empty semantic projections
- placeholder memory cards
- fallback text masquerading as generated cognition
- `raw_len=0` or `final_len=0` treated as success
- schema-valid payloads with meaningless content
- reducers alive but cursors stale
- UI panels rendered with no real backing artifact

If Orion says it reasoned, remembered, perceived, reflected, or decided, there must be inspectable evidence for that claim.

### Deterministic gates over repeated yelling

If Juniper has to repeat a rule twice, turn it into a script, test, check, hook, or make target.

The right fix for forgotten env sync is not a louder prompt. The right fix is a failing gate.

The right fix for stale schema registration is not a reminder. The right fix is a registry check.

The right fix for broken bus channels is not hope. The right fix is a contract smoke.

### Thin seams, not ornamental layers

Every new layer must justify itself by making the system easier to test, inspect, route, replace, or reason about.

Do not add a service, abstraction, registry, planner, memory type, or agent role unless it removes ambiguity or creates a useful boundary.

Good seams:

- isolate failure
- expose state
- simplify a caller
- create a typed contract
- make a workflow parallel-safe
- make a test possible

Bad seams:

- rename existing behavior
- hide state
- add ceremony
- require more prompts to understand
- create another place for config to drift

### Context window discipline

Do not dump the repo into the model. Load the contract, the relevant files, failing tests, logs, and examples. Leave noise out.

If a task goes sideways, inspect the context that was used before blaming the model.

## Deterministic work and judgment

Use code for deterministic work.

If the same input should produce the same correct output every time, write or use a script. Do not do it by model judgment.

Deterministic examples:

- env parity checks
- schema registry checks
- channel existence checks
- JSON/YAML transforms
- date math
- file discovery
- CSV parsing
- test fixture generation
- import graph checks
- Docker compose validation
- PR report assembly

Latent examples:

- naming
- design critique
- failure-mode analysis
- prose
- ambiguous architecture trade-offs
- review reasoning

When a latent failure repeats, turn it into deterministic code, a test, an eval, or a skill.

## Service boundaries

Orion is services-first.

Default layout:

```text
services/<service_name>/
  README.md
  .env_example
  docker-compose.yml
  requirements.txt
  settings.py
  app/
  tests/
  evals/
```

A change should live inside one service unless it is explicitly a contract change.

Do not reach into another service’s internals.

Acceptable cross-service seams:

- `orion/bus/channels.yaml`
- `orion/schemas/registry.py`
- shared schema models
- documented HTTP APIs
- documented Redis stream payloads
- explicit package interfaces

If two agents work in separate services, they should not collide except at a contract boundary.

If a task requires multiple services, split the work by contract:

1. contract patch
2. producer patch
3. consumer patch
4. tests/evals patch
5. docs/smoke patch

## Frontend, templates and static assets

For templates or frontend JavaScript, check all three:

1. Rendered template.
2. Linked static asset path.
3. UI test, smoke, or focused interaction check covering the changed behavior.

Inspect:

```bash
rg "<template-name>|<static-file>|<route-name>" services/<service_name>
```

Common failure modes to check:

- template references stale JS path
- JS file exists but is not loaded
- route renders but interaction is not wired
- CSS/JS cache hides the change
- UI smoke covers page load only, not the changed interaction

Do not call frontend work done just because the server starts.

Check what is drawn on the page, not only the data sent to it.

## Dependencies

If code imports a new package, update the correct dependency file.

Check as needed:

```text
services/<service_name>/requirements.txt
services/<service_name>/pyproject.toml
services/<service_name>/Dockerfile
services/<service_name>/README.md
```

Then verify importability with the service’s normal test command.

Do not add a dependency for a trivial standard-library task.

Use vanilla libraries first.
