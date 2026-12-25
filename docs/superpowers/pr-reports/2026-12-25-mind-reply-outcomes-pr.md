## Why this exists

Orion writes a picture of how things stand, and Orion answers Juniper. Until now nothing put the two side by side: which picture stood when a reply was written, and whether Juniper wrote again after it.

## The broader arc

The mind design (issue #5159). This is its step 4: read what came of a reply. Juniper asked for every unbuilt part to be built with its switch off. This part is built off.

## What came before

- The Understanding shadow (Step 1a, `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`) writes the picture. This reads its versions.
- The act ledger already opens an act for each chat reply and closes it when Juniper writes again, or after half an hour. This only reads those acts.
- PR #5885 is the design of step 3 (Expecting). Its replay found the weakness named below. Step 3 is not in this change.

## Related tickets

- Follows: the epic for Orion's presence and mind, which holds the steps of this design: issue #5159.

## What this changes

Nothing while the switch is off. Turned on, each finished chat reply gets one row: which picture stood, whether Juniper wrote again within half an hour, and how often she writes in that half hour of the day anyway. The next picture is shown one line of that, as context that no claim can cite.

## What this does not do

- It does not say whether a reply was good. The act-consequence design (branch `docs/act-consequence-design`) advises against a general measure of whether acts mattered, so none is built.
- **The usual rate is weak, and it favours the replies.** It knows only the time of day. Juniper writes far more often when she wrote a moment ago, and a reply always follows a message of hers. In the replay of PR #5885 this rate said 48% where 86% happened. Every reply will look better than usual until the rate of PR #5885 replaces it.
- No reply is shown the picture today. A row says which picture stood, not what the reply was made from.
- A version's time is when its run read the world, plus the model's time. A wait for the GPU in between is not known, so a reply written during that wait can be given a picture that was not finished yet.
- It does not touch the act ledger or its stated chances. Prime's hunger reads those.

## Summary

- New switch `UNDERSTANDING_REPLY_OUTCOMES_ENABLED`, default `false`.
- New loop `app/understanding_replies.py` in orion-durable-runs, every 60 s: one `understanding_reply` row per closed act of a chat reply. "expired" and void acts are `unknown`, never a miss.
- One line in the next picture's prompt, in the "How things stand now" section that already existed and was always empty.
- `GET /understanding/replies?days=14`: counts per result and the mean gap to the usual rate, and the last 50 rows.
- The usual rate sits in one function, `usual_rate()`. `usual_rule` is stored on each row, so rows of an old and a new rate are never averaged together.

## Outcome moved

None yet. It is off.

## Current architecture

The shadow stored versions and showed them to nobody. The act ledger stored whether Juniper wrote again. Nothing joined them.

## Architecture touched

orion-durable-runs only: the Understanding shadow's loops, its gather step and its routes. One new Postgres table. No new service, model call, bus channel or chronicle event.

## Files changed

- `services/orion-durable-runs/app/understanding_replies.py`: the loop, the line and the report (new)
- `services/orion-durable-runs/app/understanding_store.py`: `gather_run` takes the line, or nothing
- `services/orion-durable-runs/app/understanding_shadow.py`, `admission_runtime.py`, `main.py`: started only when switched on, and the route
- `services/orion-durable-runs/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`
- `services/orion-sql-db/manual_migration_understanding_reply_v1.sql`: the table (new)
- `config/integration/postgres_table_writers.yaml`, `config/integration/organs.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: who writes it
- `scripts/sql/2026-12-25_grant_orion_readonly_understanding_reply.sql`: what Orion may read of it (new)
- `.github/workflows/orion-durable-runs-tests.yml`: runs the new tests
- tests in `services/orion-durable-runs/tests/` and `orion/understanding/tests/`

## Schema / bus / API changes

- Added: table `understanding_reply`; `GET /understanding/replies` (503 while off).
- Removed / renamed: none.
- Behavior changed: none while off.

## Env/config changes

- Added key: `UNDERSTANDING_REPLY_OUTCOMES_ENABLED=false`. The live `.env` has it, set to `false`.

## Tests run

```text
services/orion-durable-runs, on a throwaway Postgres 16: test_understanding_replies_postgres, _run_postgres, _poll_postgres, _shadow_postgres,
_health, _grade_postgres, test_admission_runtime_postgres
117 passed
orion/understanding
302 passed (one compares the prompt with the prompt.py of main, by hash)
the whole services/orion-durable-runs suite, run again by the session that opened the pull request
2181 passed, 3 skipped
Static gates of CI (table writers, role files, migrations, env templates, integration seam, personal terms and others)
352 passed, and scripts/check_attention_test_reads.py: ok, same experiment id
```

## Evals run

None. The replay was not run again, and no live model was called.

## Docker/build/smoke checks

UNVERIFIED on the running system. Tests ran on a throwaway Postgres with a fake model.

## Review findings fixed

One review by a subagent: three low findings, all fixed, and no blocking one.

- Finding: a reply was given a picture whose last claim an earlier look had already ended.
  - Fix: a version with no claim left by then does not count as a picture.
  - Evidence: `test_a_reply_after_a_look_that_ended_every_claim_had_no_picture`.
- Finding: the report said how often the next look changed the picture. Her new message starts that look by itself, so "she wrote" would seem to change the picture.
  - Fix: that number is removed.
  - Evidence: `REPORT_SQL`.
- Finding: when the line for the prompt could not be read, the loop's next good pass hid the error.
  - Fix: it has its own field in `/understanding/health`.
  - Evidence: `test_a_missing_table_costs_the_line_and_not_the_picture`.

Found while building: rows are picked for the prompt by when they were written, because one that closed just before a picture would otherwise be in no picture's line.

## Restart required

orion-durable-runs, once, after the merge and with Juniper's yes. While the switch is off that restart changes nothing.

**To turn it on**, in this order:

1. The migration `manual_migration_understanding_reply_v1.sql` is applied, and orion_durable_runs has its rights on the table.
2. Better first: the usual rate of PR #5885 is in `usual_rate()`, with a new `USUAL_RULE` name.
3. `UNDERSTANDING_SHADOW_ENABLED` is `true`, as today. Set `UNDERSTANDING_REPLY_OUTCOMES_ENABLED=true` and restart orion-durable-runs. It changes the picture's prompt, so the shadow's own review should be over (about 2027-01-07).
4. For Orion's own read: `python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_understanding_reply.sql`.

**To turn it off:** set it to `false` and restart. The rows stay.

## Risks / concerns

- Severity: medium, only when on
- Concern: the clock rate makes every reply look better than usual, and the picture's model reads that number.
- Mitigation: the line says that it is counted by the time of day alone. The switch's comment says to replace the rate first.
- Severity: low
- Concern: other work changes the same lines of `understanding_store.py`, `understanding_shadow.py` and `admission_runtime.py` (step 3 is paused on `feat/mind-expecting-loop`).
- Mitigation: the changes here are small, and each is one optional argument.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
