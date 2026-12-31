# Cortex routing audit + gate

## Summary

- Audit of who uses cortex-orch / cortex-exec and who calls a model directly, in code and in live traffic: `docs/reports/2026-12-01-cortex-routing-audit.md`.
- Finding: only 19% of the gateway's 47,061 calls in the last 7 days came through cortex-exec. 48% came from 9 services calling the gateway on the bus themselves. 24% are Claude Code chat turns (FCC), which is a decision.
- New CI gate `scripts/check_cortex_routing.py`. A runtime file that builds a direct model call (gateway bus request, model HTTP path, Claude CLI or SDK) fails CI unless it goes through cortex or has an entry in `config/integration/cortex_routing.yaml` with a reason.
- New entries must be `decided`. The 21 existing callers nobody decided on are seeded as `unreviewed`; that status cannot be used for new code. Stale entries fail, so the list shrinks as callers move to cortex.
- Wired into `orion-static-gates`, `make check-cortex-routing`, and CLAUDE.md ("Cortex routing gate").

## Outcome moved

Before: nobody could say which services used cortex. A new direct model call landed silently. After: `--report` answers the question from code, the audit answers it from live traffic, and a new direct call fails CI until someone routes it or writes the decision.

## Current architecture

Cortex-orch receives `CortexClientRequest` on `orion:cortex:request` and dispatches verbs to cortex-exec, which calls orion-llm-gateway. Many services also publish `llm.chat.request` straight to `orion:exec:request:LLMGatewayService`, and FCC chat reaches the gateway's Anthropic passthrough. The gateway records every call in `llm_call_usage` (tokens, route, holder), but only cortex-exec calls carry a verb.

## Architecture touched

No runtime code. A static check, its registry, CI, Makefile, CLAUDE.md, and docs.

## Files changed

- `scripts/check_cortex_routing.py`: the gate and the `--report` audit (AST scan, registry rules, merge-base ratchet).
- `config/integration/cortex_routing.yaml`: zones (the rail and model servers) and 24 bypass entries (3 decided FCC, 21 unreviewed).
- `tests/test_check_cortex_routing.py`: 44 test items from 34 test functions (two are parametrized) (detector shapes, false positives, every gate rule, merge-base loading in a temp git repo, the real tree green).
- `docs/reports/2026-12-01-cortex-routing-audit.md`: the audit, with live `llm_call_usage` numbers and a recommendation per caller.
- `.github/workflows/orion-static-gates.yml`: new step (gate with `--require-base`, plus its tests).
- `Makefile`: `check-cortex-routing` target.
- `CLAUDE.md`: "Cortex routing gate" rule under the Integration gate.
- `scripts/check_leased_lane_callers.py`: lists the new gate as an owner. It names inference paths in its own detector, which the lane gate read as a model call (first CI run).
- `scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql`: lets Orion's read role read `llm_call_usage` and `compression_artifacts`. Applied by hand after Juniper's yes (#4164).

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none at runtime
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
.venv/bin/python -m pytest tests/test_check_cortex_routing.py -q -p no:cacheprovider   -> 44 passed (run from the worktree root with the primary checkout's /mnt/scripts/Orion-Sapienform/.venv)
.venv/bin/python scripts/check_cortex_routing.py                    -> ok (24 direct model callers, all registered; seeding)
.venv/bin/python scripts/check_cortex_routing.py --require-base     -> exit 0
.venv/bin/python scripts/check_integration_seam.py                  -> OK
.venv/bin/python -m pytest tests/test_agent_contract_docs.py -q     -> passed
```

## Evals run

```text
No eval: this is a static gate. The live evidence is the llm_call_usage query in the audit doc
(7 days, grouped by holder and path), run 2026-12-01.
```

## Docker/build/smoke checks

```text
Not applicable: no service code, image or compose change.
```

## Review findings fixed

- Finding: an existing entry could gain a new rail, or flip to decided, with no failure and nothing shown to a reviewer.
  - Fix: a gained rail must be `decided` and is printed; turning `decided` is printed.
  - Evidence: `test_existing_entry_gaining_a_rail_must_be_decided`, `test_turning_decided_is_shown_to_the_reviewer`.
- Finding: Claude detection missed `import subprocess as sp`, `from subprocess import Popen`, and shell strings; and it fired on any file that both spawned a process and contained the word claude.
  - Fix: spawns resolve aliases and imported names; claude must be the argv's command word (or a `*_claude_argv` helper, as the warm pool uses).
  - Evidence: `test_claude_rail_shapes` (7 shapes), `test_not_a_model_call` (label next to a git spawn).
- Finding: `/completion` matched any path ending in it.
  - Fix: llama.cpp native paths count only as the bare path or a URL tail.
  - Evidence: `test_not_a_model_call` (`/goals/completion`).
- Finding: any git error reading the base registry was treated as "seeding", which skips the new-entry rule.
  - Fix: `git cat-file -e` separates "file absent" (seeding) from "cannot read" (no base, fails under `--require-base`).
  - Evidence: `test_load_base_registry_seeding_then_real_base`.
- Finding: an unparsable file was silently skipped.
  - Fix: it fails the gate.
  - Evidence: `test_unparsable_file_fails`.
- Finding: the gateway also accepts `legacy.message`. Not adopted: it is the bus's generic kind and flagged 11 unrelated listeners. A call using it is still seen by its reply channel. Written in the script.
- Finding: the doc overclaimed ("any file", "10 services"); reuse of a listed client and top-level `scripts/` are not seen.
  - Fix: doc corrected; both listed under "What it does not see", with the live `holder` census as the backstop.

- Finding (Orion review 1): the ratchet was never proven red against a real merge base; CI on this PR runs in seeding.
  - Fix: end-to-end tests run `main(--require-base)` in a temp git repo whose main already has the registry.
  - Evidence: `test_cli_goes_red_on_a_new_unreviewed_bypass_against_a_real_base`, `test_cli_without_a_merge_base_fails_under_require_base`.
- Finding (Orion review 1): a `decided` entry pointed at nothing; who decided and where was not checkable.
  - Fix: a decided entry needs `ref`: `#N` or a repo path that exists. The three FCC entries cite #4140.
  - Evidence: `test_decided_entry_needs_a_ref_that_resolves`.
- Finding (Orion review 1): the 4,331 unnamed calls were a guess.
  - Fix: checked live. About 550 a day are AI Town (running on circe, route `quick_background`); the rest are operator-script bursts on `memory_distill`. Audit updated.
- Finding (Orion review 1): Orion's read role cannot read `llm_call_usage`.
  - Fix: grant file added; applying it waits on Juniper (#4164).

- Finding (Orion review 2): zones had no ratchet; a new or wider zone could hide model calls with nothing shown to a reviewer.
  - Fix: a zone new since the merge base must be `{reason, ref}` with a ref that resolves, and is printed for review.
  - Evidence: `test_new_or_widened_zone_needs_a_ref_and_is_printed`.
- Finding (Orion review 2): the FCC entries cited #4140, the PR that asserts the decision.
  - Fix: they cite `docs/superpowers/specs/2026-07-09-phi-cognitive-motor-unification-design.md`, which records the unified turn (harness-governor, FCC) as Juniper's primary motor. `#N` refs are checked for shape only, not existence (CI stays offline).
- Finding (Orion review 2): audit numbers were not checkable without database access.
  - Fix: raw query output pasted next to the query, with its run time.

- Finding (Orion review 3): the audit offered `llm_call_usage.holder` as the live census for callers the gate cannot see. On the HTTP doors `holder` is a fixed label (`http:openai`, `http:anthropic`), so it names no caller there.
  - Fix: audit and the gate's docstring corrected: `holder` names bus callers only. The gateway change that records the HTTP caller is #4260.
  - Evidence: `services/orion-llm-gateway/app/pool_placement.py:63-64`, `passthrough_proxy.py:71`, `main.py:573`.
- Finding (Orion review 3): the census numbers are a snapshot that goes stale.
  - Fix: the audit says so and points to the query; a view Orion can read is #4261.
- Finding (Orion review 3): test counts disagreed (35, 38, 39).
  - Fix: one count, 44 items from 34 functions, with the exact command.
- Finding (Orion review 3): a decided `ref` could be any existing path (README.md passed); no who or when.
  - Fix: a decided entry needs `decided_by` and `decided_on` (a real date, not in the future); a path ref must name the entry's file (a zone's ref must name its prefix). The FCC entries now cite the PRs Juniper merged that shipped each file: #817 (unified turn; its spec, section 2, decides "fcc is the universal motor"), #2514 (warm pool), #812 (Hub agent-claude).
  - Evidence: `test_decided_entry_needs_a_ref_that_resolves`, `test_decided_entry_needs_who_and_when`, `test_real_decided_entries_carry_who_when_and_a_ref`.
- Finding (code review of the review-3 fix): a ref could be the registry or the audit (both name every entry), a zone prefix matched as a substring (`services/orion-hu` inside `services/orion-hub/...`), and a `../` ref could leave the repo; new zones needed no who or when.
  - Fix: refs to the registry, the audit, or the file itself are refused; the subject must appear as a whole path; the ref must resolve inside the repo; a new zone needs `decided_by` and `decided_on` too.
  - Evidence: `test_ref_cannot_be_a_listing_the_file_itself_or_outside_the_repo`, `test_zone_ref_must_name_the_prefix_as_a_whole_path`, `test_unquoted_yaml_date_is_read_as_a_date`, `test_new_or_widened_zone_needs_a_ref_and_is_printed`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low. Concern: a new file that reuses a listed client is not flagged (22 such files today). Mitigation: documented; the gateway's `holder` column shows any new calling service live.
- Severity: low. Concern: cortex-exec is a zone, so its ~3,900 weekly calls with no verb are never flagged (#4163).
- Severity: low. Concern: cortex does not carry a caller's GPU hold, and its image pass-through is UNVERIFIED live; CLAUDE.md says such callers write a decided entry (#4162).
- Severity: low. Concern: renaming a listed file makes a new entry that must be `decided`. Mitigation: the safe direction; the reviewer sees it.
- Issues opened: #4139 (graph-compression summaries can never succeed; none live), #4162 (order, owner and date for the 21 unreviewed callers), #4163 (cortex-exec calls with no verb), #4164 (grant Orion's read role), #4260 (gateway records the HTTP caller), #4261 (keep the traffic census current).
- Issues closed: none.
- Needs Juniper: which `unreviewed` callers to mark `decided` (audit recommends the room companion and the Graphiti trial), and which to migrate first.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4140

🤖 Generated with [Claude Code](https://claude.com/claude-code)
