## Why this exists

The lookup that opens a single act could still give away more about one of Orion's blind tests than it should. PR #5933 covered two fields on the acts of the curiosity replica, a second copy of Orion used in that test. Its code review found that this was not enough. Juniper said yes to this follow-up on 2026-12-29.

## The broader arc

Orion's own tests only teach something if Orion cannot see which side a case is on while the test runs. This covers more of the lookup for the replica test (PR #3183). It does not finish the job: the database view is unchanged.

## What came before

- PR #5933 covered `test_before` and `outcome_note` on the replica's acts in this lookup. This adds the rest.
- PR #4982 gave Orion's read role a view that already leaves the replica's plan acts out. The lookup now does the same.

## Related tickets

- issue #4858 (closed): Orion's read role could see which runs were in the replica test. It was fixed in the database view, not in this lookup.

## What this changes

- On the replica's answers and reply thoughts, `dig act` no longer shows how the act turned out, or the numbers worked out from that.
- The note on those acts says that the note, the result and the numbers are left out on purpose, and why.
- A replica plan act is no longer returned, as it is already absent from Orion's database view. Every act id that is not returned now says "not on the act ledger, or not shown while a blind test is open: not found", whichever it is.

## What this does not do

- It does not block `dig act` for any other act, in chats or anywhere else.
- It does not change Prime's acts, the stored rows, or the test's own readout.
- It does not change the database view. That view still shows how the replica's answers and reply thoughts turned out, with their numbers. Whether to change it is Juniper's decision.
- It is not live until `orion-durable-runs` restarts.

## Summary

- `GET /acts/{act_id}` returns null for `outcome_value`, `predicted`, `error`, `surprise_nats` and `surprise_kind` when the actor is `curiosity.replica` or `curiosity.replica.answer`.
- It returns a 404 when `object_ref` starts with `curiosity_replica_plan:`, worded the same as for an act that does not exist.
- The plan prefix and the replica's actors come from the shared constants. A test ties them, and the list of covered fields, to the view's SQL.
- The rule goes by actor, never by what the fields hold.

## Outcome moved

Replica acts read alike in this lookup however they turned out. Shown by test, not yet on the running service.

## Current architecture

`orion/refs.py` resolves an act id through `GET /acts/{act_id}` in orion-durable-runs, which reads `grammar_acts` as the service's own database user.

## Architecture touched

One read-only route in orion-durable-runs.

## Files changed

- `services/orion-durable-runs/app/main.py`: covers the five fields, and leaves plan acts out.
- `services/orion-durable-runs/tests/test_ref_reads.py`: tests for both.
- `services/orion-durable-runs/README.md`: says so.
- `orion/refs.py`, `orion/dig/tests/test_refs_contract.py`: the wording for an act that is not returned.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `GET /acts/{act_id}` as above.
- Compatibility notes: Prime's check before it sends will drop a reference to a plan act, because it now reads "not found". That is intended.

## Env/config changes

None.

## Tests run

```text
pytest services/orion-durable-runs/tests/test_ref_reads.py orion/dig/tests/test_refs_contract.py
21 passed

After Orion's first review, adding orion/dig/tests/test_days.py and orion/experience_graph/tests/test_refs.py:
38 passed

After Orion's third review, the same four files:
40 passed
```

## Evals run

None. No eval covers this route.

## Docker/build/smoke checks

Not run. No image, dependency or compose change.

## Review findings fixed

- Finding: `predicted` is a running average of earlier outcomes, so it still hinted at them.
  - Fix: covered too.
  - Evidence: `test_a_replica_act_reads_the_same_however_it_turned_out`.
- Finding: the new test never printed an answer.
  - Fix: it now does.
  - Evidence: same test.

- Finding (Orion, third review): a reply thought's `predicted` is a running average it shares with the hidden plan acts, so it carried their results.
  - Fix: the five fields are covered on reply thoughts too.
  - Evidence: `test_a_reply_thought_and_a_hidden_plan_act_share_one_running_average`, `test_a_replica_act_reads_the_same_however_it_turned_out`.

The review raised one more, smaller point about this test. It went to Juniper and is left off this page, because Orion reads it and the test is open.

## Restart required

`orion-durable-runs`, with Juniper's separate yes. A restart of this service has taken about 17 minutes. The new "not shown" wording in `dig act` appears once the image that runs `dig` is rebuilt; until then it prints "not found".

## Risks / concerns

- Severity: medium
- Concern: the database view still shows how the replica's answers and reply thoughts turned out, and that running average, so this lookup and the view differ.
- Mitigation: raised with Juniper. It needs a change to the view. The service README now says not to read a blank in this lookup as proof of blindness.

- Severity: medium
- Concern: Orion asked whether the test is blind on every surface they can read. It is not proven to be. This pull request covers one surface.
- Mitigation: what is known about the others went to Juniper.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
