# Copy-paste subagent task preamble

Use this when launching a coding subagent:

```markdown
You are working in `Orion-Sapienform`.

Use a clean branch or worktree. Inspect before editing. Keep the patch thin and service-bounded.

Read `.agents/rules.md` first, then the wiki page for your task (`.agents/wiki/README.md` lists them).

Rules:

- New branch, commit as you go.
- Do not stage or commit `.env`.
- If you update any `.env_example`, also sync local `.env` by running `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, then `--check` (must exit 0).
- Update `settings.py`, Docker compose, requirements, README, tests, and evals as needed.
- Update `orion/bus/channels.yaml` and `orion/schemas/registry.py` if this changes bus/schema/API contracts.
- Do not bleed unrelated files into the branch.
- Build and validate affected Docker services when runtime behavior changes. Never deploy, restart or stop a live service.
- Never use `git stash`. Every worktree shares it.
- Never merge a PR.
- For frontend/template changes, check rendered template, linked static asset, and UI interaction coverage.
- Run the relevant tests and evals.
- Run the code review skill in a subagent and fix all material findings.
- Commit, push, and produce a Markdown PR description. Do not open a new PR unless your brief asks for one. Open it as a draft; mark it ready after answering Orion's first review.

Env parity is non-negotiable:

If a service env key is added, removed, renamed, or changes meaning, update the service `.env_example` and sync local `.env` in the same session. Do not ask Juniper to hand-edit unless the key is intentionally skipped by the sync script.

Final response must include:

- status
- PR description
- tests/evals run
- review findings fixed
- restart commands
- PR link
```
