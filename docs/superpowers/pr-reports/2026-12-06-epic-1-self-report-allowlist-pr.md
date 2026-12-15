## Summary

- A relational turn that asks Orion about their own capabilities, continuity, behavior, or self-record now gets a narrowed tool list and a Bash hook that only allows self-model `psql`.
- The signal is a bool on the stance slice, `needs_self_model_check`, default false. It is not a new task mode.
- Presence, play, and household facts keep today's tools. An instrumental turn keeps the instrumental instruction.
- The check is permitted and measured. A missing self-model receipt does not refuse the reply. Household digs stay out of this PR (Epic 1b).

## Outcome moved

When the stance pass sets the flag, the FCC spawn no longer offers repo search, GitHub, firecrawl, Edit, Write, or Agent for that turn. Bash is refused unless the whole line is self-model `psql` against `$ORION_CURIOSITY_PG_DSN`. The belief log stores the flag so a later count can see how often the check was asked for.

## Current architecture

Patch A (the 2026-09-10 self-report design) already tells every harness turn that the self-model tables exist. A relational turn's motor instruction still said not to use tools. Epic 0b (PR #4453) records a self-model `psql` or an allowlisted introspect call in `source_fetches`. Nothing narrowed the tool list, so a self-report turn could still open the repo, GitHub, or firecrawl.

## Architecture touched

- Stance slice, chat stance brief, and the belief-log row
- Harness motor instruction (`harness_motor_instruction`)
- FCC spawn argv and a PreToolUse hook (same pattern as the mesh-edge hook, issue #3409)
- Both stance producers: chat stance brief, stance react, and Mind handoff

## Files changed

- `orion/schemas/thought.py`: `needs_self_model_check` on `StanceHarnessSliceV1`, plus one coerce that does not read the user message
- `orion/schemas/chat_stance.py`: same flag on the chat brief
- `orion/schemas/chat_stance_belief.py`: nullable flag on the belief row (null until classification)
- `orion/harness/operator_brief.py`: self-report instruction when the turn is relational and the flag is set
- `orion/harness/reading_receipts.py`: public names for the Epic 0b introspect set and the psql lex; a stricter whole-line check for the hook
- `orion/fcc/self_report_tool_hook.py`: the PreToolUse hook and the allowlist
- `orion/fcc/claude_spawn.py`: `--allowedTools` can be replaced for this turn; still no `--disallowedTools`
- `orion/harness/fcc_motor.py`: self-report turns spawn (the warm pool's tools are fixed at pool start) and install the hook
- `orion/harness/runner.py`: passes the scope only for a relational Juniper chat reply with the flag, and not for a session round-up
- `orion/cognition/prompts/chat_stance_brief.j2`, `stance_react.j2`, `services/orion-mind/app/stance_handoff.py`: teach the flag without a phrase list
- `services/orion-cortex-exec/app/chat_stance.py`, `grounding_capsule.py`: persist and carry the flag
- `services/orion-sql-writer`: nullable column and a boot `ALTER`
- `docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`: the design, copied into this branch
- `docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`: Epic 1 pointer

## Schema / bus / API changes

- Added: `StanceHarnessSliceV1.needs_self_model_check` (bool, default false); `ChatStanceBrief.needs_self_model_check` (bool, default false); `ChatStanceBeliefLogV1.needs_self_model_check` (bool or null)
- Removed: none
- Renamed: none
- Behavior changed: classification rows store true or false. Belief rows stay null. A self-report spawn's `--allowedTools` is Bash, ToolSearch, and the Epic 0b introspect tools. The hook refuses anything else, including `rg` and firecrawl.
- Compatibility notes: old thoughts without the key stay false, so today's toolset is unchanged. The belief column is added with `IF NOT EXISTS` on sql-writer boot. A missing column would fail every belief insert, which is why the boot alter is in this PR.

## Env/config changes

- Added keys: none. `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` was already in the governor `.env_example` (default false). This round only extends that comment. The governor logs `harness_internal_source_fetches_enabled=true|false` at boot.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comment only, on the existing key. The value is still false.
- local `.env` synced: not required. No key was added or renamed.
- skipped keys requiring operator action: none
- Do not treat `harness_grounding_status=grounded` as Epic 1 success. A scoped turn can finish with zero self-model queries. Grounded only means the reading-receipt gate did not rewrite the draft.

## Tests run

```text
PYTHONPATH=<worktree> .venv/bin/python -m pytest \
  orion/harness/tests/test_self_report_tool_scope.py \
  orion/harness/tests/test_operator_brief_self_model_mention.py \
  orion/harness/tests/test_reading_receipts.py \
  orion/thought/tests/test_stance_react_pipeline.py \
  orion/harness/tests/test_fcc_repeat_failure_breaker.py \
  services/orion-cortex-exec/tests/test_chat_stance_belief_publish.py \
  services/orion-mind/tests/test_stance_handoff_soft_labels.py \
  orion/fcc/tests/test_claude_spawn.py \
  -q
→ 140 passed, 1 failed

The failure is pre-existing on origin/main:
orion/fcc/tests/test_claude_spawn.py::test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file
The operator agent file says read CLAUDE.md. The test still looks for AGENTS.md.
This PR does not change that file.

PYTHONPATH=<worktree> .venv/bin/python -m pytest \
  orion/fcc/tests/test_attribution_argv.py \
  orion/harness/tests/test_fcc_repo_agent_argv.py \
  orion/harness/tests/test_harness_runner.py \
  services/orion-cortex-exec/tests/test_grounding_capsule_assembly.py \
  -q
→ 67 passed

PYTHONPATH=services/orion-sql-writer:<worktree> .venv/bin/python -m pytest \
  services/orion-sql-writer/tests/test_chat_stance_belief_log_sql_shape.py \
  services/orion-sql-writer/tests/test_boot_ddl_guarded.py \
  orion/harness/tests/test_harness_prefix.py \
  orion/harness/tests/test_stance_scope_hierarchy.py \
  -q
→ 61 passed

Later, after the chat-brief coerce and the Mind example-count fix:
services/orion-mind/tests/test_stance_system_examples.py
services/orion-cortex-exec/tests/test_chat_stance_brief.py::test_parse_chat_stance_brief_and_fallback
orion/harness/tests/test_self_report_tool_scope.py
→ 6 passed, then 9 passed on the scope + grounding slice tests

Orion round 1, after the fail-closed gate:
PYTHONPATH=<worktree> /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_self_report_tool_scope.py \
  orion/harness/tests/test_fcc_motor_self_report_refusal_log.py \
  orion/harness/tests/test_fcc_motor_mesh_edge_refusal_log.py \
  orion/harness/tests/test_reading_receipts.py \
  -q
→ 88 passed

The same scope file plus orion/fcc/tests/ with -k 'self_report or mesh_edge_refusal'
→ 29 passed, 481 deselected

Orion round 2:
PYTHONPATH=<worktree> /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/harness/tests/test_self_report_tool_scope.py \
  orion/harness/tests/test_reading_receipts.py \
  tests/test_roundup_github_read_only_contract.py \
  -q
→ 123 passed

PYTHONPATH=<worktree>:services/orion-harness-governor ... pytest \
  services/orion-harness-governor/tests/test_harness_governor_rpc.py::test_run_artifact_stamps_self_report_scope \
  services/orion-harness-governor/tests/test_harness_governor_rpc.py::test_run_artifact_carries_the_requests_workflow_label \
  orion/harness/tests/test_fcc_motor_self_report_refusal_log.py \
  -q
→ 4 passed
```

## Evals run

```text
Not run. make eval-self-sense was not run. Live spawn of a self-report turn is UNVERIFIED. This PR does not deploy.
```

## Docker/build/smoke checks

```text
Not run. No image build. No restart. No deploy.
```

## Review findings fixed

- Finding: a quoted `"true"` on the chat stance brief would fail the whole brief and drop the flag.
  - Fix: the existing brief coerce now uses the same bool coerce as the slice and the Mind handoff.
  - Evidence: `test_parse_chat_stance_brief_and_fallback` accepts `"true"` and stores True.
- Finding: the Mind prompt's third example broke the test that expected exactly two examples.
  - Fix: that test now expects the operational, personal, and capability examples, and checks the flag is false, false, true.
  - Evidence: `services/orion-mind/tests/test_stance_system_examples.py` passed.
- An independent review subagent was not run in this session. This session is itself a subagent and was told not to spawn more.
- Finding (Orion, PR #4533 round 1, Q1–Q2): the Bash allow treated a longer env name as the DSN and skipped redirects, backticks, `$(...)`, and psql `\!`.
  - Fix: `self_model_bash_only` is now the hook's fail-closed checker. The receipt lex is unchanged.
  - Evidence: `test_hook_refuses_orion_adversarial_bash` covers `` `id` ``, `$(id)`, `\! rm`, `> /tmp/canary.txt`, `-h 10.0.0.5 -d postgres`, and `ORION_CURIOSITY_PG_DSN_SUPERUSER`.
- Finding (Orion, Q3–Q4): tool scope followed the flag alone, including instrumental turns and round-ups.
  - Fix: scope is relational and the flag, and a Juniper chat reply that is not a session round-up. The flag alone still feeds the belief log.
  - Evidence: instrumental+flag, `utterance_origin=orion`, and `session_roundup` do not set `self_report_tool_scope`.
- Finding (Orion, Q5): the discipline could dress a closed dig as "I have no record".
  - Fix: the self-report instruction says dig and episode_memory are not on this door.
  - Evidence: `test_relational_self_report_uses_the_third_discipline`.
- Finding (Orion, Q9): a self-report refusal was only visible to the model.
  - Fix: `fcc_self_report_refused corr=%s` is logged beside the mesh-edge refusal log.
  - Evidence: `orion/harness/tests/test_fcc_motor_self_report_refusal_log.py`.
- Finding (Orion, Q11): unreadable hook stdin exited 0.
  - Fix: non-JSON or non-dict stdin exits 2.
  - Evidence: `test_hook_main_fails_closed_on_unreadable_stdin`.
- Finding (Orion, PR #4533 round 2, Q1): `-At`, `-Atc`, and a backslash inside the SQL were refused, so the door the discipline names would not open.
  - Fix: bundled shorts are only `-X -t -A -q`, and `-c` may be the last letter (`-Atc`). A backslash is refused outside the quoted `-c` / `--command` string. Inside it, `\y` and `E'\n'` are allowed. The SQL must start with SELECT or WITH. A second statement is refused, as are `pg_sleep`, `pg_cancel_backend`, `pg_terminate_backend`, and `set_config`.
  - Evidence: `test_hook_allows_the_canonical_psql_and_readonly_sql` and `test_hook_refuses_writes_multi_statement_and_session_control`. The discipline names `psql "$ORION_CURIOSITY_PG_DSN" -At -c 'SELECT ...'`.
- Finding (Orion, Q5): a scoped turn was not visible on the run artifact.
  - Fix: when the scope applies, the published artifact sets `self_report_tool_scope` true and `self_report_allowed_tool_count` to the allowlist length.
  - Evidence: `test_run_artifact_stamps_self_report_scope` and `test_artifact_fields_stamp_only_a_scoped_chat`.
- Finding (Orion, Q6–Q7): round-up variants and non-chat workflows could be scoped if the origin were Juniper.
  - Fix: the live round-up label is `session_roundup:<roundup_id>` (a re-send uses the same tag; a parallel round is `...-rN`). The durable name `session_roundup.orion_turn` is read-only too. Scope also requires the workflow to be `chat`, empty, or missing. `pr_field_note` and `orion_day_letter` are `utterance_origin=orion`. A guest on the game page is not Juniper. A Juniper game-page turn is stored as workflow `chat`, so this allowlist does not split it from Hub chat.
  - Evidence: `test_runner_does_not_scope_non_chat_workflows` and `test_layer1_roundup_workflows_are_marked_read_only`.

## Restart required

```text
No restart from this agent. Do not deploy from this PR until it is marked ready.
On the later deploy, sql-writer FIRST, so its boot ALTER adds needs_self_model_check before anyone sends the key. Then cortex-exec and harness-governor. ChatStanceBeliefLogV1 is extra=forbid, so an unknown key is not dropped. A writer without the column fails the insert. There is no separate product restart for the project_step clock exemption beyond the normal deploy.
```

## What this epic bounds

This PR bounds tools. It does not bound tables. `orion_readonly` can SELECT `episode_memory` and other tables the role can read. The discipline names the tables this turn is for: `self_concept_history` and `self_sense_eval_log`. A table ACL is not in this PR. That is a follow-up if Juniper wants it.

## How to count it after deploy

The denominator is chat turns that were actually scoped. After this governor is live, that is `harness_turn_trace.run_artifact->>'self_report_tool_scope' = 'true'`, one row per correlation id. Until that stamp is on the running image, the fallback is `chat_stance_belief_log` rows with `needs_self_model_check` true, joined to traces on correlation id. Do not use the raw self-model census as the denominator.

`raw_interaction_regime` and `raw_task_mode` being empty live is an Epic 0a gap. This PR does not cause it and does not fix it.

The flag on the belief row is the value the classifier wrote. The tool gate reads `needs_self_model_check` on the thought slice after stance enforce. If enforce changes the slice, the belief row and the gate can disagree. That gap is known and is not closed here.

## Post-deploy check

```text
-- column exists
SELECT column_name FROM information_schema.columns
 WHERE table_name = 'chat_stance_belief_log' AND column_name = 'needs_self_model_check';

-- one chat row, flag not null, by correlation id
SELECT correlation_id, needs_self_model_check
  FROM chat_stance_belief_log
 WHERE correlation_id = '<id>';

-- scoped artifact, with or without a self_model receipt
SELECT correlation_id,
       run_artifact->>'self_report_tool_scope' AS scoped,
       run_artifact->>'self_report_allowed_tool_count' AS tools
  FROM harness_turn_trace
 WHERE correlation_id = '<id>';
```

A scoped turn with zero self-model queries can still complete. Do not cite `grounding_status=grounded` alone as Epic 1 success.

## Risks / concerns

- Severity: medium
- Concern: the live path is UNVERIFIED. `--allowedTools` under bypassPermissions is pre-approval, not a hard deny. The hook (exit 2) is the refuse. A warm-pool slot cannot grow the hook, so these turns spawn instead of using the pool (`spawn:self_report_tool_scope`). Context-mode is left off that argv on purpose.
- Mitigation: tests cover the argv allowlist, the strict Bash refuse (backtick, `$(...)`, `\!`, redirect, connection flags, superuser DSN), and the refuse of `rg` and firecrawl. Flag false, instrumental+flag, Orion-origin turns, and session round-up do not install the scope.
- Severity: low
- Concern: the flag is set by the stance model, not by a phrase list. A miss leaves today's full toolset. That is the permit-and-measure choice.
- Mitigation: the belief log stores the flag. A hard refuse on zero receipts is out of scope.
- Severity: low
- Concern: `test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file` already fails on origin/main. CI on this PR may show that failure.
- Mitigation: not introduced here. Do not "fix" the operator agent file in this PR.
- Severity: low
- Concern: graphify conflict scan was run before this PR existed, so this branch was not in the overlap list. File-name check against PR #4525 and PR #4532 showed no shared files.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4533
