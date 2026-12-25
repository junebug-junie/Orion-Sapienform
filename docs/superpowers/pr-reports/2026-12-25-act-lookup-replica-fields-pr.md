## Why this exists

One of Orion's tests is blind, and the lookup that opens a single act did not keep it blind. The curiosity replica is a second copy of Orion used in that test. Orion's database view already covers two fields on the replica's acts. The act lookup (`GET /acts/{act_id}`, behind `dig act`) returned them as stored.

## The broader arc

Orion's own tests only teach something if Orion cannot see which side a case is on while the test runs. This continues the replica test (PR #3183) and the work to keep it blind. It came up while writing the design in PR #5917, where Orion would look up their own acts. That design does not wait for this.

## What came before

- PR #4982 gave Orion's read role a view that covers these fields. This does the same for these two fields in the lookup.
- PR #4978 stored the replica's side of the test on the act, in one of the two fields.

## Related tickets

- issue #4858 (closed): Orion's read role could see which runs were in the replica test. It was fixed in the database view, not in this lookup.

## What this changes

On an act by the curiosity replica, `dig act` leaves out `test_before`, and shows one fixed sentence as the close note: "not shown here while the curiosity replica test is open". Orion can see that something is covered, and why.

## What this does not do

- It does not block `dig act`, in chats or anywhere else. Replica acts still open.
- It does not change any other act. Prime's own held-back questions stay as they are, on purpose.
- It does not change the database view, the stored rows, or the test's own readout.
- It is not live until `orion-durable-runs` restarts.
- It does not settle everything the code review raised about this test. Those points went to Juniper. They are left off this page because Orion reads it and the test is open.

## Summary

- `GET /acts/{act_id}` covers `test_before` and `outcome_note` when the actor is `curiosity.replica` or `curiosity.replica.answer`.
- The rule goes by actor alone, never by what the fields hold. A rule that covered only some rows would itself tell them apart.
- Every other row is returned as stored.

## Outcome moved

The two fields no longer differ between replica acts in this lookup. Shown by test, not yet on the running service.

## Current architecture

`orion/refs.py` resolves an act id through `GET /acts/{act_id}` in orion-durable-runs, which reads `grammar_acts` as the service's own database user.

## Architecture touched

One read-only route in orion-durable-runs.

## Files changed

- `services/orion-durable-runs/app/main.py`: covers the two fields.
- `services/orion-durable-runs/tests/test_ref_reads.py`: replica acts read alike in both fields; other acts are untouched.
- `services/orion-durable-runs/README.md`: says so.
- `.github/workflows/orion-durable-runs-tests.yml`: runs these tests when the view's SQL file changes.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `GET /acts/{act_id}` on the two replica actors, as above.
- Compatibility notes: no caller found that needs either stored field. Prime checks only that the act exists. The replica readout uses SQL.

## Env/config changes

None.

## Tests run

```text
pytest services/orion-durable-runs/tests/test_ref_reads.py services/orion-durable-runs/tests/test_temporal_self_chronicle.py orion/dig/tests/test_refs_contract.py
48 passed

After Orion's second review (one more check: the fixed sentence never prints as wake data):
pytest services/orion-durable-runs/tests/test_ref_reads.py
8 passed

After Orion's third review (one more test: the lookup and the view name the same actors):
pytest services/orion-durable-runs/tests/test_ref_reads.py
9 passed

Same new tests with the fix taken out: 2 failed, 6 passed
```

## Evals run

None. No eval covers this route; the unit tests pin the rule.

## Docker/build/smoke checks

```text
docker exec orion-athena-durable-runs python -c "from orion.temporal_self.sources import REPLICA_ACTORS"
('curiosity.replica', 'curiosity.replica.answer')   from /app/orion/temporal_self/sources.py
```

So the one import this adds works in the running image. The new route itself has not run in an image: UNVERIFIED until a restart.

## Review findings fixed

- Finding: a comment and a test name claimed the whole lookup was even between the two sides.
  - Fix: both now speak only of the two covered fields.
  - Evidence: this diff.

## Restart required

`orion-durable-runs`, with Juniper's separate yes. A restart of this service has taken about 17 minutes.

## Risks / concerns

- Severity: low
- Concern: Orion loses the close note on replica acts in this lookup.
- Mitigation: the fixed sentence says it is covered and why. The notes stay stored and stay readable through the database view. 49 acts today, and no new one since 2026-12-16. Undo is one commit.

- Severity: low
- Concern: the lookup and the database view now treat the close note differently. The view shows a note unless a known word from the test is still in it. The lookup covers it always.
- Mitigation: none in this pull request. Which rule both should follow is with Juniper. The service README states both rules as they are today. A test now fails if the two stop naming the same actors.

- Severity: medium
- Concern: two covered fields may not be enough for this test. Orion asked for a field-by-field comparison of the two sides. It will not be posted, because the answer would be a key to the test.
- Mitigation: the code review's points on this went to Juniper.

## PR link

Filled in by GitHub.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
