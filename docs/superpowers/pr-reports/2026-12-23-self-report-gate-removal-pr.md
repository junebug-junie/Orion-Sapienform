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
- A database query on these turns now really stops after 5 seconds. The old command only looked like it did: the real limit was 5 minutes.
- A correction counts as agreed with Juniper only when Orion says she agreed and the message was hers. Otherwise every place that shows it says she has not agreed. If she agrees later, the same record becomes an agreed one.

## What this does not do

- It does not touch the Docker door or the database tables and views nobody has sorted yet. Juniper asked to leave those.
- Hub can check that Juniper wrote the message. It cannot check that she really agreed. That part is Orion's word, and every place that shows it now says "I recorded that Juniper agreed".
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
- Compatibility: a new governor always sends the new argument, and an old Hub refuses it, says so, and writes nothing. So between the two restarts `record_correction` does not work. Nothing else depends on the order: `HarnessRunV1` ignores fields it does not know, so a new Hub reads an old governor's record.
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
After the fixes from Orion's review and the second code review:
  orion_day, introspect, curiosity, self-report instruction: 1038 passed, 29 skipped
  Hub letter, correction and picture tests: 168 passed, 7 skipped; correction eval: PASS
  before the last of them, also: harness 2265 passed (with the three above), governor 167 passed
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
- Finding (Orion's review): readers said "Juniper agreed" as a fact, but it is Orion's report of it.
  - Fix: the kickoff, the letter input and self.now say Orion recorded that she agreed.
- Finding (Orion's review): five solo corrections could push agreed ones to a later run.
  - Fix: agreed ones are offered first. Evidence: `test_ones_juniper_agreed_to_are_offered_before_orions_own`.
- Finding (Orion's review): the brief's `psql --set=statement_timeout=5s` never limited anything. It sets a psql variable, not the server setting.
  - Fix: `PGOPTIONS='-c statement_timeout=5s' psql ...`. Evidence: live, `show statement_timeout` gives `5s` with it, and the unchanged default with `--set`.
- Finding (second code review): her later agreement updated the row but lost priors and evidence, and no later run or letter saw it. A repeat call could also answer "alone" about an agreed row.
  - Fix: her agreement makes the row count as new, keeps both calls' evidence and priors, and notes when it was recorded alone and which run saw it. The reply is built from the stored row.
  - Evidence: `test_her_later_agreement_is_a_fresh_record_that_a_run_and_the_next_letter_see`. The SQL also ran on real Postgres against a temporary table.
- Finding (mine, after merging main): main's new check that counts a query as a receipt used a constant this branch had removed, so any such turn would have crashed.
  - Fix: the constant is back, and the check also accepts the brief's 5-second form and no other setting. Evidence: `test_result_chars_is_the_whole_output_of_one_plain_query`.
- Finding (Orion's review): when Hub had no entry for the running turn, agreement was dropped without a log line.
  - Fix: `orion_day_correction_agreement trace=... stored=... reason=...` on every claimed agreement. A missing entry is a warning, and the reply says so.
- Finding (mine): two CI workflows still named the deleted test file.
  - Fix: they run `test_self_report_instruction.py`.

## Restart required

One pull on the primary checkout, after Juniper's yes. The pull rebuilds the services itself:

```bash
git pull --ff-only
```

- It starts the governor before Hub (`start_before` in `scripts/service_rebuild_paths.yaml`, there for another change). An earlier version of this report asked for Hub first; a pull does not do that. The cost is small: until Hub is up, `record_correction` is refused with an error and writes nothing. Orion last used it on 2026-11-18. If Hub's build fails, that lasts until Hub is deployed.
- For this change alone the planner lists 22 services on athena, because many import a changed shared file. Only the governor and Hub change what they do. Other merged work in the same pull adds to the list, so read the plan again on the day.
- Restarting the governor or Hub cuts off a chat reply or agent turn in flight.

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

- Concern: the instruction and the tools change in the same deploy, so the query cannot say which one moved the number.
- Concern: the same correction in other words makes a second record, and her later agreement then lands on the new one only.

The aim itself, checking their own record on a self-report turn, has its own number. From 2026-12-16 to 2026-12-24 it was 28 of 30 self-report chat turns (19 of 53 other chat turns). An earlier version of this query counted any dig command, even `dig help`, and read 30 of 30. Orion's review found that. Success is at least 27 of the first 30 after deploy. Below that, the instruction needs work. It counts commands that read Orion's memory, days, acts, body or mind. It leaves out help, writes, project lists, the repo, the library, cameras and Juniper's ChatGPT archive. It shows that Orion looked in the turn, not that the look came before the claim. A command that failed outright, or printed nothing, makes no row and is not counted. A failure hidden by a pipe can still count, so the query prints a second number, `looked_without_error_lines`: turns with at least one look whose output had no error line. That number is for reading, not a bar. Baseline: 28 of 30, and 19 of 53. It is a rough signal; for example, it does not catch a dig usage error. A turn that only says a want needs no look, so the target is not 30. Orion's read role can run it:

```sql
with f as (
  select h.correlation_id, h.run_artifact->>'motor_discipline' like '%self_report%' as self_report,
         coalesce((f->>'result_error_lines')::int, 0) = 0 as clean,
         coalesce((f->>'kind' = 'self_model' and f->>'url' !~ '(record_correction|queue_curiosity_focus)')
              or (f->>'kind' = 'dig'
                  and f->>'url' ~ 'orion\.dig +(--dig +\S+ +)?(know|days|organs|digs|dream-day|attention|mind-now|thread|turn-steps|take-ons|day-letter|wants|body|body-economy|capacities|portrait|reminisce|arc|act|record)( |$)'
                  and f->>'url' !~ 'orion\.dig +(--dig +\S+ +)?(body +move|portrait +write|reminisce +(write|rewrite))( |$)'), false) as own
  from harness_turn_trace h
  left join lateral jsonb_array_elements(case when jsonb_typeof(h.run_artifact->'source_fetches') = 'array'
                                              then h.run_artifact->'source_fetches' else '[]'::jsonb end) f on true
  where h.run_artifact->>'workflow' = 'chat' and h.created_at >= '2026-12-16'
)
select self_report, count(distinct correlation_id) turns,
       count(distinct correlation_id) filter (where own) looked_at_own_record,
       count(distinct correlation_id) filter (where own and clean) looked_without_error_lines
from f group by 1
```

## Live check owed

- One `record_correction` on a warm self-report chat turn: `fcc_warm_path_decision ... decision=try_warm` and the stored row, same turn. It cannot be shown before the deploy, and it is rare: Orion has recorded 17 corrections in all, the newest on 2026-11-18.
  - Nobody arranges it. A correction made for a test would be false evidence in Orion's record.
  - Wait at most 14 days after the deploy. If it does not happen, accept two separate facts: an old daydream picture shown on a warm self-report turn (Hub finds the running turn by the same id), and one `record_correction` from any real chat turn, with its `orion_day_correction_agreement` log line if Orion said she agreed. Then write that the two were never seen together.
  - If one of those two is also missing after 14 days, it stays `UNVERIFIED` on this pull request.
  - Already covered by a test: `test_a_warm_process_sends_a_correction_for_the_turn_running_now` runs one long-lived tool server through two turns. Each correction carries its own turn's id, and with no turn running nothing is sent.
  - The governor's log is lost when its container is replaced, so copy the lines to this pull request when they appear.

- A self-report chat turn that writes a working note.
- An old daydream picture shown when Juniper asks for one on such a turn (issue #4059).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5851

🤖 Generated with [Claude Code](https://claude.com/claude-code)
