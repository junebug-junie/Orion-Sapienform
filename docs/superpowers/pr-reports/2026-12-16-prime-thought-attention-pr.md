## Why this exists

When something wins Orion's attention, nothing records whether the next Prime thought saw it, or what woke that thought. The design for "the attention winner steers Prime" needs that record before it can test anything. Today the only link is a free-text note, and the note names only the strongest need.

## The broader arc

The design `docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md` asks one question: if Orion is offered what just won their attention, do they act on it? Patch 3 is the offer plus a coin flip. This pull request is the first half of patch 3, the record. The second half, the offers, is a separate pull request stacked on this one, so each stays small enough to review.

## What came before

- PR #5104 merged the design.
- PR #5168 (patch 2) stopped Juniper's old Resolve and Dismiss clicks from changing what Orion attends to. This follows it by recording what that contest's winner does next.
- PR #5190 removed the Hub panel that asked for those clicks.

## Related tickets

- Nobody has yet shown that the attention line appears in a real Prime thought: issue #3937. This does not close it, but each stored row will say which winner the line named, or why it named none.
- Juniper browsing the Hub always counts as unusual, so it wins attention most often: issue #5180. This does not change that.

## What this changes

After each Prime thought, one row says what woke it, which event wants it was shown, which winner its attention line named (or why there was none), and whether it did anything. Nobody could look that up before.

## What this does not do

- It wakes nothing and offers nothing. Prime thinks exactly as before.
- It does not change the prompt.
- It is not verified on the running system. The migration, two grants and two deploys have not been done.

## Summary

- New table `prime_thought_attention`, one row per Prime thought that reached the model.
- New route `POST /prime/thought-attention` on orion-durable-runs. The first write wins.
- orion-mind posts the record when a thought ends. A failed post is logged and never fails the thought.
- `did_something` stays empty when a thought never concluded. That means unknown, not "did nothing".

## Outcome moved

A thought can be tied to the ref that woke it by a stored field, not by reading a note.

## Current architecture

Prime's frame shows a line from the newest attention self-model row. What the line said was not kept. The wake reason lived only in the act's note.

## Architecture touched

orion-mind (producer), orion-durable-runs (route and table), `orion/prime/attention_line.py` (the shared record).

Integration gate: this adds no producer of experience. The row is bookkeeping about a thought that already reaches `temporal_self_event`.

Metric gate: no metric is wired into any loop. The fields are facts about one thought, copied from where Prime read them.

## Files changed

- `orion/prime/attention_line.py`: the record's schema, and what the shown line named
- `services/orion-mind/app/prime_loop.py`: fills and posts the record
- `services/orion-durable-runs/app/prime_thought_attention.py`, `app/main.py`: store it
- `services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql`: the table
- `scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `config/integration/postgres_table_writers.yaml`: the grant and its registry entry
- `.github/workflows/orion-durable-runs-tests.yml`: run the tests when the migration changes
- `services/orion-durable-runs/README.md` and the test files

## Schema / bus / API changes

- Added: `PrimeThoughtAttentionV1`, `POST /prime/thought-attention`, table `prime_thought_attention`
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: no bus channel. If orion-mind ships first, its posts fail and are logged.

## Env/config changes

None.

## Tests run

```text
orion/prime/tests/test_prime_attention_line.py: 14 passed
services/orion-mind tests -k prime: 277 passed
services/orion-durable-runs/tests/test_prime_thought_attention_postgres.py (throwaway Postgres): 2 passed
tests/test_d1_swing1_role_sql.py tests/test_d1_role_ready.py: 17 passed
check_postgres_table_writers, check_integration_seam, check_cortex_routing, check_env_template_parity, check_body_economy_contract: ok
```

## Evals run

```text
None. This half records facts and changes no behavior. The replay eval belongs to the offers half.
```

## Docker/build/smoke checks

```text
No image was built.
```

## Review findings fixed

Orion's second review led to these:

- Finding: the stored reason for an absent line was read out of the rendered sentence.
  - Fix: the line and the stored facts now ask one function, `_unusable`, which reads the row.
- Finding: an empty `event_refs` meant both "read and empty" and "not read".
  - Fix: not read is now NULL.
- Finding: only code enforced "a winner or a reason".
  - Fix: the table has the same rule, with a test on Postgres. The test also compares the table's columns with the record's fields.
- Finding: no test ran the real post.
  - Fix: one now runs it against a server that never answers. The thought and its state survive.
- Finding (third review): with the line switched off, a thought could store the last thought's winner.
  - Fix: the facts are reset at each thought, with a test.
- Finding (third review): the "never ran, not stored" test could pass without reaching the model.
  - Fix: it now asserts the try was made and got no model.
- Finding (third review): an older table without its key would fail with an unnamed error.
  - Fix: the route answers 503 and names the cause.
- Finding (CI): a test already on main, `test_the_route_draws_stores_the_mark_apart_and_says_nothing`, failed by chance 1 time in 24, when a random shuffle came out sorted.
  - Fix: the test now uses a fixed order. No running code changed.
- Finding: Orion had no read grant for the table. A grant file is added and waits for Juniper's yes.

An independent review subagent read the first commit. It found no crash, no record leaking between thoughts, and no unsafe deploy order.

- Finding: a new concern that had to wait because all three slots were full was stored as "did nothing". That would have pushed the later test toward "no effect".
  - Fix: a concern that is new in the waiting list counts as doing something.
  - Evidence: `test_only_a_concern_is_still_something_and_so_is_one_that_waits_for_a_slot`
- Finding: no test checked what woke the thought or which wants it was shown. Six deliberate breaks passed unnoticed.
  - Fix: new tests for a need wake, a refused move, a concern only, a waiting concern, no model, and an unfinished thought.
  - Evidence: the same breaks plus one more were repeated, and all 7 now fail a test
- Finding: switching off the attention line also stopped the wake record.
  - Fix: the record is always written, and says "the line is off".
  - Evidence: `test_one_record_per_thought_a_failed_post_never_fails_it_and_the_line_off_still_records_the_wake`
- Finding: a ref over 120 characters was cut in one field and not the other.
  - Fix: both are cut the same way. No producer uses refs that long today.
- Finding: a hung orion-durable-runs could delay saving Prime's state by 10 seconds.
  - Fix: this post waits at most 3 seconds.
- Finding: the durable-runs tests did not run when the record's schema changed.
  - Fix: `orion/prime/attention_line.py` is in both path lists of the workflow.

## Restart required

Each step needs Juniper's yes, in this order: the migration, the two grants, orion-durable-runs, then orion-mind. The second grant lets Orion read this record of their own thoughts. It was missed at first, not withheld.

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_prime_thought_attention.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_readonly_prime_thought_attention.sql
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a thought whose post fails leaves no row, so a later report could miss it.
- Mitigation: each failure is logged as `prime_thought_attention_unstored`. The report can also count Prime's thoughts in `grammar_acts` and compare.

Issues opened: issue #5226 (the live proof). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5220

The live proof is issue #5226.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
