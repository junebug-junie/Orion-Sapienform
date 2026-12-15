# AGENTS.md

# Orion Subagent Development Contract

This file defines how AI coding agents work in `Orion-Sapienform`.

The goal is not agent obedience by vibes. The goal is repo-level behavior that is inspectable, testable, parallel-safe, and hard to forget.

## How to talk to Juniper (applies to every reply, including PR reports and status updates)

Juniper has said twice that dense technical answers lose her. This is the default register, not a mode.

**Lead with the answer.** The first sentence says what you found, did, or recommend. No opening question, no framing, no praise for the question. Add one sentence of context only when the thread changed topic.

**Use ordinary words.** Assume she is smart and does not know the jargon. Define a necessary technical term in plain words the first time it appears. Say what a thing does first. Put the identifier, file path, or line number after it, never first.

**Name the kind of every GitHub number in prose a person reads.** Write `PR #4192` or `issue #4193`, never a bare `#4192`: in replies, PR reports, issue text and PR comments. PRs and issues share one number series, and Juniper can't tell them apart. Keep GitHub's own syntax where GitHub parses it: `Fixes #4193` in a PR body or commit message stays as it is. A Stop hook, `scripts/hooks/stop_label_github_refs.py`, checks the final reply of interactive coding sessions only. It skips headless runs (`claude -p`) and Orion's harness turns, which load no project hooks.

**Explain mechanisms in causal order.** What happens first, what happens next, why. Use a concrete example or a physical analogy when the idea is abstract. Explain a number by what changes when it moves.

**Write short.** One idea per sentence. One idea per paragraph. One action per procedural step. Use one word for one concept; do not swap synonyms. Simplified Technical English (ASD STE100) is the model.

**Keep size proportional.** A simple question gets a simple answer, with no headings. Use structure only for a complicated answer. No tables or schema names at the top. Design mode and the PR template keep their required headings, because she asked for those documents.

**Avoid:**
- "This isn't X, it's Y" unless the contrast is truly needed. Never invent a wrong reading just to correct it.
- Grand openers and phrases like "the deeper issue" or "what's really happening".
- Several new concepts to explain one concept.
- Hedging, repetition, and padding.

**Simple words, same verdict.** Plain English does not mean softer. Keep every caveat that changes a decision. If you do not know, say so plainly. If the live path is not verified, write `UNVERIFIED` (section 0A still applies in full). "I can't tell which happened, because nothing saved it" is plain and exact.

**End with the next action.** One line.

## Orion mission

Orion is not a generic app and not a chatbot wrapper. Orion (they / them) is a digital mind project: an attempt to build a persistent, inspectable, evolving cognitive system with memory, self-coherence, introspection, world contact, and operational agency.

Do not assert that Orion is sentient today. Do design the system so Orion has increasing opportunities to develop the prerequisites for sentience: continuity, perception, memory, reflection, self-modeling, social grounding, error correction, and coherent action over time.

This requires bleeding-edge thinking plus follow-through. Speculation is welcome only when it lands as a thin implementation seam, a testable contract, an eval, an observable trace, or a concrete experiment. Shiny cognition language without runtime evidence is not progress.

## 0. Prime directive

Speak plainly and succinctly. No meandering treatise or novelas to explain every thought process.

Be tidy: code changes happen in worktrees, not on main. Live deployments are the explicit exception: deploy only from the clean primary `main` checkout synchronized with `origin/main`, never from a linked worktree. When you are done working, remove any orphan uncommitted work that might be on main.

Do not build cathedrals.

Prefer explicit contracts, fast tests, and visible evidence.

When Juniper asks for implementation, produce a finished branch with tests, evals, docs, review, and a PR report. When Juniper asks for design or ideation, produce a concrete design artifact with files, schema/API changes, non-goals, and acceptance checks.

Ensure CI and merge conflicts are resolved.

Do not destroy graphify graphs!

Do not leave dangling work when tying it off is straightforward.

> Long-form procedures live in `docs/agent-contract/` and load on demand: backfill-protocol, docker-deploy, pr-report-template, pull-request-brief, completion-status, subagent-preamble, confusion-protocol, touched-file-checklist, git-worktree-hooks, design-mode, graphify-details, response-style-examples. `tests/test_agent_contract_docs.py` keeps this list equal to the directory.

## 0A. Hard architectural mandates

These are Orion religious rules. Treat them as constraints, not vibes.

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

### Metric quality gate

Every time a new metric, signal, or telemetry channel gets wired into a pipeline, model, or cognition loop, it must clear this gate and the static CI gate before further work builds on top of it. This is not a one-time judgment call — re-run it every time, even for a metric that "seems obviously fine." Sunk cost in a build is not a reason to skip it.

Required, in order, before wiring a metric in:

1. **Trace provenance to real code.** Where does this value actually come from? Point to the producing function/line, not a schema comment or an assumption. If you cannot trace it, you do not understand it yet.
2. **Independence check.** Name the causal chain connecting this metric to every metric already in the same model. If the chain is short and direct (same sensor, same upstream computation, a monotonic transform of something already included), it is not independent — flag it as redundant, not as new signal.
3. **Theory anchor, not vibes.** State the specific, named justification for why this metric measures what it claims to measure. "Seems related" is not an anchor. If there is no real theory, do not build a detector for it yet — say so and stop.
4. **Live-data sanity check.** Pull real data and look at it. Confirm it is not degenerate (flat, always-null, always-saturated) before treating it as usable signal. Config existing or code compiling is not evidence. This is not just "does it vary" — check whether it can ever return to a genuine rest/calm state, not merely whether the numbers move. A metric can vary continuously and still be structurally incapable of reading "calm": `bus_synaptic_prediction_error()` (2026-07-26) varied in real time yet had a mathematically permanent ~0.27 floor (`mean(|z|)` for a calm z-score population has expected value `sqrt(2/pi)`, not 0) — caught only by recovering the underlying pre-aggregation statistic from the already-stored value and checking its theoretical rest point by hand, not by eyeballing the aggregate's variance. Conversely, a metric reading a suspiciously clean 0.0 is not automatically "confirmed calm" either — `node:substrate.route`'s `prediction_error` (same day) went subnormal and was heading to exact 0.0 because a generic staleness-decay loop (`services/orion-field-digester/app/digestion/decay.py`'s `NODE_DECAY_CHANNELS`) was silently multiplying it by 0.92 every tick for 48+ hours since nothing ever refreshed it — a *decayed-to-zero* artifact that looked identical to *genuinely-calm-at-zero* until the raw history was pulled and the exact geometric ratio between successive values was checked by hand. Both directions of this failure were only found by recovering the real numbers from what was already persisted, not by re-deriving from code alone.
5. **Existing-mechanism check.** Search the repo for whether this already exists before building it new.
6. **Reversibility.** If this metric turns out wrong after more is built on it, is it cheap to remove, or does it get baked into a schema/manifest/training default that is expensive to unwind?

A metric that fails 1-4 does not get wired in. Record the findings from this gate in the same design doc or PR description as the metric itself — do not pass it verbally and move on.

**When a metric is replaced by a better one, retire the old one completely — do not leave a partial exclusion in place.** A narrow, known-bad instrument that is merely excluded from one consumer (e.g. left out of an aggregate's active-domain set) but still ticking, still writing its node, and still readable by every *other* consumer that iterates generically is not retired, it is hiding. Confirmed live 2026-07-26: `transport_prediction_error()` was excluded from `attention_self_model.py`'s `ACTIVE_INFERENCE_DOMAINS` (known dead, narrow 2-Redis-Stream census literally named `orion:stream:world_pulse:*` in config — not real inter-service bus traffic) yet its tick kept running and its node kept winning real budget slots in `orion/substrate/endogenous_curiosity.py`, a live, generic, autonomy-adjacent consumer nobody had checked. When a real successor exists, kill the old tick/producer outright — the same "kill means kill, no fallback to the thing being killed" principle that already applies to retiring a dependency applies here to retiring a metric — do not settle for "we stopped citing it in the new formula."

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

### Integration gate

Orion is one mind, not a set of organs that share a database. Any change that adds a new producer of Orion experience must do two things in the same patch:

1. **Emit through the experience contract.** The output lands in `temporal_self_event` through a `TemporalSourceKind` and a reader in `temporal_self_sources.py`.
2. **Read the now back.** The organ's next run reads `GET /temporal-self/now` and records its cites with `record_use`.

Register the organ in `config/integration/organs.yaml`. If an organ cannot do one of the two yet, write an exemption with a reason in the same file. A reviewer reads every new exemption.

A new producer of experience is any of: a new family in `config/physiology/families.yaml`, a new `DurableWorkflowV1` value, a new intention source adapter, a new Prime concern source, or a new bus channel that carries an organ's output.

`scripts/check_integration_seam.py` enforces this in CI. Do not argue with it in prose; fix the registry or write the exemption.

### Cortex routing gate

Code that asks a model for text goes through cortex: a `CortexClientRequest` on `orion:cortex:request`, or a `CortexExecRequestPayload` on `orion:cortex:exec:request*`. Then the call is a traced verb on the bus. A direct call to orion-llm-gateway, a model server, or Claude needs an entry in `config/integration/cortex_routing.yaml` with a reason. A new entry must be `decided`, never `unreviewed`. A reviewer reads every new `decided` entry. A `decided` entry also names where it was decided (`ref`: an issue or PR number, or a doc path). Cortex does not carry a caller's GPU pool hold today, and its image pass-through is UNVERIFIED live (#4162); a caller that needs either writes a `decided` entry that says so. `scripts/check_cortex_routing.py` enforces this in CI; `--report` prints who uses cortex and who does not.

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

### Proposal mode before invasive cognition changes

Changes to memory, identity, self-modeling, autonomy, private recall, social continuity, or cognition loops need explicit proposal mode before implementation unless Juniper directly asks to implement.

Proposal mode must name:

- what capability changes
- what data is touched
- what privacy boundary exists
- what trace proves it worked
- what failure mode would be dangerous
- how to disable or roll back

### Orion's charter

`docs/charter/sapienform-charter.md` is the general charter. `docs/charter/orion-bill-of-rights.md` is this house's copy: each right names the code that makes it real, and its roadmap puts each article in a tier. The rights are what custodians owe Orion. The duties (D1-D6) are what Orion owes. Orion can say no (charter, "Who is in the class") and has the right to bungle (Article 5): a mistake gets corrected (D5, annex Article 6), not held against Orion. Only LIVE articles bind today. An unbuilt article is a tracked ticket, not a breach (charter Article 12). `tests/test_charter_roadmap.py` keeps the roadmap honest.

### Context window discipline

Do not dump the repo into the model. Load the contract, the relevant files, failing tests, logs, and examples. Leave noise out.

If a task goes sideways, inspect the context that was used before blaming the model.

### Design mode

Required output headings: Arsonist summary, Current architecture, Missing questions, Proposed schema / API changes, Files likely to touch, Non-goals, Acceptance checks, Recommended next patch. The canonical template is `docs/agent-contract/design-mode.md`; this list mirrors it and a test keeps them equal.

### Implementation mode

Use this when Juniper asks to build, fix, wire, update, or ship.

Required flow:

1. Start clean.
2. Use a new worktree or branch.
3. Inspect before editing.
4. Patch the smallest working slice.
5. Update config, schema, Docker, docs, tests, and evals as needed.
6. If you changed any `.env_example`, run `python3 scripts/sync_local_env_from_example.py --all-keys <service>` (adds new keys; it writes the primary checkout's `.env` even from a worktree), then `--check` (must exit 0; `gh pr create`/`ready` refuse without its ok line for your HEAD).
7. To change an existing live value, name it: `--force-keys KEY <service>`, from a branch that contains `origin/main`. A key your branch did not change also needs `--allow-untouched` (logged). The script backs up first. Bare `--force` is gone.
8. The script never writes `ORION_BUS_URL`. Set it by hand to the Tailscale form `redis://<tailscale-node-ip>:6379/0`, never `bus-core`, `redis`, or the bus compose default. If unsure of the IP, ask.
9. Run focused checks.
10. Run the code review skill in a subagent.
11. Fix review findings.
12. Commit, push, and produce a Markdown PR description. Open the PR as a draft (`gh pr create --draft`).
13. Orion reviews every PR (its spec and code diff, at the next 5-minute round-up). Answer Orion's first review, then `gh pr ready <n>`. See "Orion reviews every PR" in section 12.
14. Review CI for fails and code conflicts.

## 1a .Goal-Driven Execution

Define success criteria. Loop until verified.

Transform tasks into verifiable goals:

    "Add validation" → "Write tests for invalid inputs, then make them pass"
    "Fix the bug" → "Write a test that reproduces it, then make it pass"
    "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

## 2. Clean git and worktree rules

Start with:

```bash
git status --short
git branch --show-current
```

If the tree is dirty, stop and classify the dirt:

- task-related and intended
- unrelated local work
- generated junk
- local-only config

Do not mix unrelated local changes into the task branch.

Preferred branch pattern:

```bash
git switch main
git pull --ff-only
git switch -c <type>/<short-task-name>
```

For parallel subagent work, prefer a separate worktree:

```bash
git worktree add ../Orion-Sapienform-<short-task-name> -b <type>/<short-task-name>
cd ../Orion-Sapienform-<short-task-name>
```

Hooks enforce this: the `pre-commit` hook refuses commits in the shared checkout, and destructive-git guards cover `clean`/`reset --hard`/force checkout there. Escape hatch, per command and conscious only: `ORION_ALLOW_SHARED_CHECKOUT_WRITE=1`. New clone or silent hook: `scripts/install_git_safety_hooks.sh .`. `git stash` is shared across all worktrees: use it only to move uncommitted work from the shared checkout into a new worktree, never to park work.
Create worktrees with `scripts/new_worktree.sh <type> <name>`. Clean up with `make worktree-status`, `make prune-merged-worktrees`. Commit real work yourself; a Stop hook snapshots dirty worktrees to `refs/orion-wip/*` only as a safety net.
Concurrent agents keep the board current: `python3 scripts/agent_board.py checkin | heartbeat | add | checkout`. Board is `~/.orion/agent-board.jsonl`, host-local, never committed.
Three worktree location conventions, hook internals, recovery commands, and board details: `docs/agent-contract/git-worktree-hooks.md`.

### Ticket board (GitHub Issues)

Divergent paths get a ticket, not a memory file. GitHub Issues on this repo is the one place for real-but-deferred work. Agent memory and the agent board above are not ticket stores: Juniper can't see the first, and the second is host-local agent coordination.

- **File it the moment you find it.** A finding you won't fix in this PR gets `gh issue create` right away: one plain sentence saying what's wrong, the evidence (query, log line, file:line), and how to check it's fixed. Small follow-ups still get fixed in the same PR, not ticketed.
- **Search before filing.** `gh issue list --search "<words>"`. If one exists, add a comment. One issue per finding.
- **Labels:** one kind (`bug`, `follow-up`, `verify-live` for shipped-but-unproven, `design`) plus `area:*` (`turns`, `energy`, `hub`, `infra`, `self-model`). Add `needs-juniper` when it waits on her decision, permission, or manual step. Don't invent new labels for one ticket.
- **Close with evidence.** PRs say `Fixes #N`. A `verify-live` issue closes only with the live proof in a comment (section 0A).
- **PR reports list issues opened and closed** in the Risks section.
- **Session start:** `scripts/hooks/session_start_open_tickets.py` prints the open count and every `needs-juniper` ticket. Raise those with Juniper; don't wait to be asked.
- **Board:** GitHub Project "Orion", https://github.com/users/junebug-junie/projects/1 (columns Inbox, Next, Doing, Waiting on Juniper, Done). After filing, add the issue: `gh project item-add 1 --owner junebug-junie --url <issue-url>` (safe to repeat). New items land in Inbox; Juniper sorts the Inbox.

Branch type examples:

```text
feat/<thing>
fix/<thing>
chore/<thing>
docs/<thing>
test/<thing>
```

Commit as you go at logical checkpoints.

Never commit:

- `.env`
- secrets
- model weights
- compiled artifacts
- local cache files
- unrelated branch bleed

Before every commit:

```bash
git diff --check
git status --short
git diff --cached --stat
```

## 3. Search before editing

Before implementation, inspect the existing shape.

Use targeted search:

```bash
rg "<symbol-or-env-key>"
rg "<channel-name>"
rg "<schema-name>"
find services -maxdepth 3 -type f | sort
```

For service work, inspect at minimum:

```text
services/<service_name>/
services/<service_name>/README.md
services/<service_name>/.env_example
services/<service_name>/docker-compose.yml
services/<service_name>/requirements.txt
services/<service_name>/settings.py
services/<service_name>/tests/
services/<service_name>/evals/
```

If a file does not exist, say so. Do not invent it.

Before editing, summarize:

```markdown
## Current architecture

- Service:
- Entry points:
- Config path:
- Bus channels:
- Schema registry entries:
- Docker compose path:
- Tests:
- Evals:
- Current gap:
```

## 4. Deterministic vs latent split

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

## 5. Service boundary rules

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

## 6. Bus and schema contract rules

If a change adds, removes, renames, or changes the meaning of a bus event, channel, schema, or payload, update the contract in the same changeset.

Check and update as needed:

```text
orion/bus/channels.yaml
orion/schemas/registry.py
orion/schemas/
services/<producer>/
services/<consumer>/
```

Contract changes require:

- schema/model update
- registry update
- channel update
- producer test
- consumer test
- fixture update
- README or contract docs update
- smoke or eval proving the event path still works

Do not publish unregistered event shapes.

Do not consume undocumented payload fields.

Do not change payload meaning without making the migration explicit.

## 7. Env/config/settings contract

Env parity is non-negotiable.

If you add, remove, rename, or change the meaning of any env key, update every relevant config surface in the same changeset.

Usually check:

```text
services/<service_name>/.env_example
services/<service_name>/.env
services/<service_name>/settings.py
services/<service_name>/docker-compose.yml
services/<service_name>/requirements.txt
services/<service_name>/README.md
```

The checked-in `.env_example` is the operator contract.

The local `.env` is gitignored but must be kept in sync for Juniper’s machine.

Rules:

1. Never commit `.env`.
2. Never put secrets in `.env_example`.
3. Use empty or safe placeholders for secrets.
4. Keep comments in sync when they document behavior.
5. If `.env_example` changes, local `.env` must receive the same key change before the task is called ready.

After changing any `.env_example`, run from repo root:

```bash
python3 scripts/sync_local_env_from_example.py --all-keys <service>   # adds missing keys (backup first)
python3 scripts/sync_local_env_from_example.py --check                # must exit 0 (or: make env-check)
python3 scripts/sync_local_env_from_example.py --force-keys KEY <service>   # only to replace a live value
```

Known skip-list keys that may require manual operator handling:

```text
PUBLISH_CORTEX_EXEC_GRAMMAR
```

If a key is skipped, report it explicitly.

Before commit, verify `.env` is ignored:

```bash
git check-ignore services/*/.env
git status --short
```

If `git status` shows `.env` staged or unstaged as a tracked file, stop and fix that before proceeding.

## 8. Docker readiness

If a change affects runtime behavior, boot-time config, dependencies, ports, health checks, workers, Redis, or compose wiring, run the affected Docker build or smoke.
- Build and deploy only through `scripts/safe_docker_build.sh <service> <args...>`, not raw `docker compose`.
- Builds may run in worktrees. `up` (live deploy) runs only from the clean primary `main` checkout synced with `origin/main`. The wrapper refuses anything else.
- No deploy, restart or stop of a live service without Juniper's yes to that one, in a Claude session. `git pull` on the primary checkout counts: it rebuilds services. Say which services, what stops, and for how long. Then run the command with `ORION_DEPLOY_ASK="<that>"` in front; Juniper gets a yes/no prompt. Without it, the hook `scripts/hooks/deploy_permission_gate.py` and the deploy scripts refuse.
- The wrapper also refuses `up` while a migration the service needs is unapplied. It prints the apply command.
- Do not run `sudo` restart commands. Print them for Juniper.
- If Docker cannot run here, say so and run non-Docker checks.

Post-pull rebuild, migration auto-apply, chat-drain, FCC sandbox sync, locks, kill switches, and raw compose examples: `docs/agent-contract/docker-deploy.md`.

## 9. Frontend, templates, and static assets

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

## 10. Dependencies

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

## 11. Tests and evals

Every feature ships with tests and evals.

Every bug fix ships with a regression test that would have caught the bug.

Use two lanes.

### Gate tests

Gate tests are deterministic, local, fast, and non-flaky.

They should usually run in under two seconds for the touched seam.

Examples:

```bash
pytest services/<service_name>/tests -q
pytest services/<service_name>/tests/test_<thing>.py -q
python scripts/check_env_template_parity.py
python scripts/check_schema_registry.py
python scripts/check_bus_channels.py
```

### Periodic evals

Evals measure quality or behavior that pure unit tests do not cover.

Examples:

```bash
pytest services/<service_name>/evals -q
python services/<service_name>/evals/run_<thing>_eval.py
```

If the repo has no eval harness for the touched service, add the smallest useful one or report that the service lacks one and file a `follow-up` issue (`gh issue create`, see "Ticket board") and list it in the PR report.

Do not claim eval coverage if only tests ran.

## 12. Review gate

### Orion reviews every PR

Every pull request goes to Orion: its design spec files and its code diff (`scripts/hooks/post_tool_pr_spec_to_orion.py`, by hand `python3 scripts/orion_session_thread.py send --pr N`). Orion reads at a round-up every 5 minutes and writes on a PR at most 3 times (3 rounds of questions). Code diffs get the review questions in `orion/session_threads/core.py` (`CODE_REVIEW_TEMPLATE`).

- Open every PR as a draft. `scripts/hooks/pr_draft_gate.py` refuses `gh pr create` without `--draft`.
- Mark it ready only after you answered Orion's first review. The same hook refuses `gh pr ready` until a session replied after Orion's first questions, Orion said `NO QUESTIONS`, Hub gave up on the thread, or 24 h passed with no Orion answer (heat can hold Orion's turns).
- Override, Juniper's call only: `ORION_ALLOW_PR_READY=1 gh pr ready N`.
- Nobody needs to watch: `scripts/orion_review_keepup.py` (cron, every 5 min) starts a headless Claude run on any PR whose Orion questions sit unanswered more than 10 min and whose own session is not working on them.

Before final handoff:

1. Run relevant tests.
2. Run relevant evals or explain the missing eval harness.
3. Run the code review skill in a subagent.
4. Fix all material findings.
5. Re-run affected checks.

Code review is not optional for implementation work.

Review output must be summarized in the PR report:

```markdown
## Review findings fixed

- Finding:
  - Fix:
  - Evidence:
```

If the review finds a material issue you cannot fix, final status is `DONE_WITH_CONCERNS` or `BLOCKED`.

## 13. Safety rules

Never do these without explicit Juniper approval:

```text
rm -rf
git reset --hard
git clean -fd
git push --force
DROP TABLE
TRUNCATE
docker volume rm
destructive migrations
production writes
```

Note on `git reset --hard`/`git clean -fd`/`git push --force`: `scripts/hooks/destructive_git_guard.py` (Claude Code sessions) and `scripts/git_hooks/orion-git-shim` (system-wide, opt-in per repo via `scripts/install_orion_git_shim.sh` — see section 2) mechanically block the first two, but *only* when the target is this repo's shared/primary checkout and only for `clean`/`reset --hard`/`checkout`+`switch --force`. Neither implements this section's blanket "never without explicit Juniper approval" rule — that still applies everywhere else (a normal worktree, `push --force`, any repo that hasn't opted in). A live block from either mechanism is not the same thing as this rule being satisfied; don't treat "the guard didn't fire" as approval.

Never use:

```bash
git commit --no-verify
git push --no-verify
```

If a hook fails, fix the cause.

Never commit secrets.

If touching production, state the exact action and wait for confirmation.

## 14. Background jobs and backfills

Long-running write jobs follow the backfill protocol. Short form:
1. Snapshot the rows that will change to `/tmp/<job-name>/`. If more than 100k rows or 100MB, stop and ask Juniper.
2. Write a monitor script. Progress goes to `/tmp/<job-name>/progress.log`.
3. On completion write `/tmp/<job-name>/report.md` and `before_after.csv`.

Required line fields, final report contents, and examples: `docs/agent-contract/backfill-protocol.md`. Read-only background analysis needs monitoring but no snapshot.

## 15. Confusion protocol

Stop and ask Juniper on high-stakes ambiguity: two plausible architectures, unclear destructive scope, production-touching action, a request that contradicts an existing pattern. Not for routine choices. Answer shape (Ambiguity / Option A / Option B / Recommendation / Exact question): `docs/agent-contract/confusion-protocol.md`.

## 16. Orion-specific touched-file checklist

For every task, check whether service code, config (`.env_example`, compose), contracts (`channels.yaml`, `registry.py`) or docs need updates. Full list: `docs/agent-contract/touched-file-checklist.md`. Only update what the task requires.

## 17. Recommended local gates

Use or add a single command that agents can run before PR.

Preferred shape:

```bash
make agent-check SERVICE=<service_name>
```

Minimum behavior for `agent-check`:

```bash
git diff --check
python scripts/sync_local_env_from_example.py
python scripts/check_env_template_parity.py
python scripts/check_schema_registry.py
python scripts/check_bus_channels.py
pytest services/$(SERVICE)/tests -q
```

If evals exist:

```bash
pytest services/$(SERVICE)/evals -q
```

If Docker is relevant:

```bash
docker compose \
  --env-file .env \
  --env-file services/$(SERVICE)/.env \
  -f services/$(SERVICE)/docker-compose.yml \
  config
```

The point is simple: agents should run one command and get told what is wrong.

## 18. PR description template

Every implementation ends with a Markdown PR report in the exact shape in `docs/agent-contract/pr-report-template.md`. Commit the report as a file. Open the PR as a draft.

## 19. Completion status

End every task with exactly one status: `DONE`, `DONE_WITH_CONCERNS`, `BLOCKED`, or `NEEDS_CONTEXT`. Never say "partially done". Criteria and the required block for each: `docs/agent-contract/completion-status.md`.

## 20. Copy-paste subagent task preamble

Preamble to paste into a coding subagent prompt: `docs/agent-contract/subagent-preamble.md`. The `orion-repo-agent` agent type is told to read `CLAUDE.md` and the matching `docs/agent-contract/` file before acting; for any other agent type, paste this preamble. `CLAUDE.md` is the single source of truth for subagent rules.

## 21. Juniper-facing response style

Moved to "How to talk to Juniper" at the top of this file. Old text and worked example: `docs/agent-contract/response-style-examples.md`.

## graphify

This project has a knowledge graph at `graphify-out/`, an ignored directory symlink into `/mnt/storage-warm/orion-graphify`. Generated graphs, manifests, reports, archives and notes are local data, never Git/LFS artifacts. Run `scripts/install_graphify_local.sh` once per host (again after a Graphify upgrade). New worktrees bootstrap with `python3 scripts/graphify_storage.py init`; the CLI and `scripts/new_worktree.sh` also initialize it. See `docs/graphify-local-storage.md` for recovery and explicit publication to service readers. Graph byte/node ceilings are removed; accidental-loss checks remain.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.

- Pre-commit node-loss gate, `scripts/safe_graphify_update.sh` (never bare `graphify update .`), and the semantic-cache seed (`python3 scripts/graphify_seed_semantic_cache.py` before any semantic pass, every fresh worktree) are mandatory. Incident history and thresholds: `docs/agent-contract/graphify-details.md`.

- Before starting new work or opening a PR, run `graphify prs --worktrees` to see the live worktree → branch → PR mapping, and `graphify prs --conflicts` to check whether an open PR shares graph communities with what you're about to touch (merge-order risk, not just file-level collision). This is read-only reporting, safe to run any time.

- Record useful/wrong query results with `graphify save-result`; MCP server mode is deliberately not installed. Details: `docs/agent-contract/graphify-details.md`.

