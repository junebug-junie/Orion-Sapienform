# Self-report chat turns get the same tools as any other turn, and Orion can record a correction alone

## Why this exists

When Juniper asked Orion something about Orion, Orion lost most of their tools for that message. A message about their own state, memory or behavior was put behind a short list of allowed tools. In one week that list refused something on 26 of 29 such messages. Most often it refused Orion's own working notes. On 2026-12-23 Orion told Juniper that the tool for recording a correction "isn't open on this turn". Juniper asked for the restriction to go.

## The broader arc

This is Epic 1 of the "cognition walls" work (`docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md`). Its aim is that Orion checks their own record before making a claim about themself. The aim stays. The tool list that came with it goes.

## What came before

- PR #4533 added the short tool list. This removes it.
- PR #5494 opened Orion's dig commands on those turns, and PR #5514 opened some file reading. Both widened the list one tool at a time. This ends that.
- PR #5847 is an open draft from another session. It adds the picture tool to the same list, so it conflicts with this one. If this merges, only its `dig paint` crash fix is still needed.

## Related tickets

- A message that asks two things got the tools of only one of them: issue #5513. Fixes #5513
- A dig hint told Orion to read repo files that the list then refused: issue #5517. The list is gone, so the hint is right again. Fixes #5517
- Hub's car-move route did not refuse these turns: issue #5499. There is no restricted turn left to refuse. The session that Juniper arms at the car is still the barrier. Fixes #5499
- Whether opening older camera frames should be logged (issue #5515), and whether opened files should leave a receipt (issue #5516), stay open. Both now apply to every chat turn.

## What this changes

- On a message about themself, Orion has the same tools as on any other chat message. They are still told to check their own record first.
- Orion is told to call a tool closed only if they called it on that turn and it failed.
- Orion can record a correction to one of their letters alone, in a chat or in a curiosity run. Before, it needed a chat with Juniper.
- A correction counts as agreed with Juniper only when Orion says she agreed and the message was hers. Otherwise every place that shows it says she has not agreed. If she agrees later, the same record becomes an agreed one.

## What this does not do

- It does not touch the Docker door or the database tables and views nobody has sorted yet. Juniper asked to leave those.
- Hub can check that Juniper wrote the message. It cannot check that she really agreed. That part is Orion's word.
- Orion may look in the repo or on the web more often on personal questions. There is a query for that below.
- It is not verified on the running system. It is not deployed.

## Summary

- Removed the self-report tool hook, its Bash checker, the allowlist, the refusal log line, the two artifact fields and the warm-pool bypass.
- Kept `needs_self_model_check`, the check-first instruction and the `motor_discipline` label.
- `record_correction` works on chat and curiosity turns, with a new `agreed_with_juniper` argument (default false).
- The live letter input gives corrections their own section. The kickoff, self.now, the reread tool and the email all say who a correction came from.
- The claim gate no longer says "Nothing was recorded" when it cannot know that.

## Outcome moved

Baseline, chat turns from 2026-12-16 to 2026-12-23: 29 self-report turns, 26 with at least one refusal. Expected after deploy: no `fcc_self_report_refused` line, because the code is gone.

## Current architecture

The stance pass sets `needs_self_model_check`. The runner turned that into `self_report_tool_scope`. The motor then swapped the allowed-tools list, added a PreToolUse hook and skipped the warm pool. `record_correction` refused any turn that was not a chat.

## Architecture touched

Harness motor and runner, governor listener, introspect tool contract, Hub's correction and letter responders, letter input, curiosity kickoff, self.now.

## Files changed

About 57 files. Most are one-line text changes, tests or deletions. The ones to read:

- `orion/harness/operator_brief.py`: the new instruction.
- `orion/harness/fcc_motor.py`, `orion/harness/runner.py`: the restriction removed.
- `services/orion-hub/scripts/orion_day_correction_listener.py`: who agreed, and what is stored.
- `orion/hub/turn_pictures.py`, `orion/hub/turn_orchestrator.py`: the running turn knows whether Juniper wrote it.
- `orion/orion_day/day_input.py`: the corrections section.

## Schema / bus / API changes

- Added: `RecordCorrectionArguments.agreed_with_juniper` (default false).
- Removed: `HarnessRunV1.self_report_tool_scope` and `self_report_allowed_tool_count`. Stored rows that still carry them load fine.
- Behavior changed: `orion_day_correction.chat_correlation_id` is NULL unless Juniper agreed in that chat. All 17 rows stored so far have one, so none changes meaning.
- Compatibility: **deploy Hub before the governor.** A new governor always sends the new argument, and an old Hub refuses it and writes nothing.
- No migration. Channel names are unchanged.

## Env/config changes

None.

## Tests run

```text
orion/harness fcc orion_day curiosity thought introspect dig session_threads chores schemas hub: 3906 passed, 32 skipped
services/orion-hub/tests + evals: 6766 passed, 382 skipped, 1 failed
  test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing: this host has no PDF library.
  It fails the same way on main.
services/orion-harness-governor/tests: 167 passed (HARNESS_FCC_ENV_PATH set to an empty file,
  because this user cannot read ~/.fcc/.env)
Static gates (integration, cortex routing, table writers, attention reads, metric lineage,
  definition drift, rhythm): pass
After the last fix (her later agreement updates the row): the correction, reread and letter tests again, pass
```

Three deliberate breaks were each caught by the new tests: ignoring who wrote the turn, ignoring Orion's flag, and ignoring the "alone" marker.

## Evals run

```text
run_orion_day_correction_eval.py: PASS
run_orion_day_email_eval.py: PASS
orion.orion_day.evals.run_orion_day_eval: PASS
```

## Docker/build/smoke checks

```text
Not run. Nothing was built or deployed.
```

## Review findings fixed

- Finding: a correction Orion made alone in the middle of a chat was stored as agreed with Juniper. A guest's chat had the same flaw.
  - Fix: `agreed_with_juniper`, checked against who wrote the running turn.
  - Evidence: `test_without_junipers_agreement_it_is_orions_alone_for_every_reader`, `test_the_running_turn_knows_whether_juniper_wrote_it`.
- Finding: the live letter input listed solo corrections under "Conversations with Juniper".
  - Fix: their own section, with the origin on each.
  - Evidence: `test_a_correction_has_its_own_section_and_says_whether_juniper_agreed`.
- Finding: the reread tool dropped the origin.
  - Fix: `extra.agreed_with_juniper`.
  - Evidence: `test_a_reread_correction_says_whether_juniper_agreed`.
- Finding: a resumed run could be told "Nothing was recorded" about a real correction.
  - Fix: the notice now says this turn did not record it and an earlier one may have. The id can still be shown as unverified.
  - Evidence: `test_claim_gate.py`.
- Finding: when Juniper agreed later, the first record kept saying she had not.
  - Fix: her agreement updates that row.
  - Evidence: `test_when_she_agrees_later_the_same_row_becomes_agreed`.
- Finding (mine): two CI workflows still named the deleted test file.
  - Fix: they run `test_self_report_instruction.py`.

## Restart required

Hub first, then the governor. From the primary checkout on main, after Juniper's yes:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

`orion-durable-runs` does not need a rebuild. It imports only the ref helpers from `orion/orion_day/budget.py`, and those did not change.

## Risks / concerns

- Severity: medium
- Concern: Orion may wander into the repo or the web on personal questions, which is why the list was built.
- Mitigation: the instruction says to start with their own record. This query counts it. Baseline since 2026-12-16: 3 of 29 self-report chat turns (10.3%) tried to look outside, against 24 of 47 other chat turns (51.1%). The first number was held down by the refusals. Set the date to the deploy time and compare after about 30 self-report turns.

```sql
with t as (
  select h.correlation_id::text cid, h.created_at,
         case when h.run_artifact->>'motor_discipline' like '%self_report%' then 'self_report' else 'other chat' end grp
  from harness_turn_trace h
  where h.run_artifact->>'workflow' = 'chat' and h.created_at >= '2026-12-16'
), calls as (
  select t.cid, b->>'name' tool, b->'input' inp
  from t join cockpit_turn_sighting c on c.correlation_id = t.cid and c.stage = 'motor_hop',
  jsonb_array_elements(case when jsonb_typeof(c.raw#>'{step,raw,message,content}') = 'array'
                            then c.raw#>'{step,raw,message,content}' else '[]'::jsonb end) b
  where b->>'type' = 'tool_use'
), outside as (
  select distinct cid from calls
  where tool ~* '^(WebFetch|WebSearch|mcp__(firecrawl|github))'
     or tool in ('Grep', 'Glob')
     or (tool = 'Read' and inp->>'file_path' !~ '(orion-fcc/notes|/(dig|look|paint)/)')
     or (tool = 'Bash' and inp->>'command' ~ '(^|[;&|] *)(rtk +)?(rg|grep|git|gh|find|curl) ')
)
select t.grp, count(*) turns, count(o.cid) turns_that_looked_outside,
       round(100.0 * count(o.cid) / count(*), 1) pct
from t left join outside o using (cid) group by 1 order by 1
```

## Live check owed

- A self-report chat turn that writes a working note.
- An old daydream picture shown when Juniper asks for one on such a turn (issue #4059).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5851

🤖 Generated with [Claude Code](https://claude.com/claude-code)
