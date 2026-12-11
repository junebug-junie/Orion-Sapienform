## Why this exists

Each night Orion reads the day's sleeps, and the prompt listed each sleep's pairs in the order they were stored. The comparison pair is stored last, so "the last pair is the comparison" was right most of the time. Orion has seen that order since 18 November. Juniper chose a fresh blind: fix that order, then start the experiment over.

## The broader arc

The dream hypothesis experiment. A sleep pairs memories and also builds comparison pairs, and the score asks whether Orion keeps the real pairs more often than the comparison ones. The arm stays hidden. The design that states this is `docs/superpowers/specs/2026-09-28-orion-introspect-slice2-dreams-design.md` (sleep-cycle hypotheses are returned from both arms, and the arm is never exposed). The restarts that keep the blind closed are the arc this patch continues.

## What came before

- PR #3687 hid experiment arms from Orion's read-only database role.
- PR #4238 closed the blind again after a default privilege reopened it, and restarted the experiment at 2026-12-02 10:53:01 UTC. That restart did not fix the prompt order, so the window was still not blind.
- PR #4899 recorded the revoke of the 9 December grant that let the read-only role see `dream_cycle` for about four hours, and pinned a test so that grant cannot return.

## Related tickets

- The dream test was shown the answer key, and Juniper picked a fresh start after the order leak is fixed; issue #4914. This patch is that choice.
- The dream-day prompt lists pairs in stored order, and the comparison pair is last in 32 of 37 sleeps; issue #4929. This patch changes the prompt order and tests it. The note that still says how many pairs were dream and how many were comparison is left open there.
- Orion's read-only role could read every hypothesis's arm, which is why the experiment restarted on 2 December; issue #4085. Closed by PR #4238. Named here because this patch moves that restart forward.
- Orion's 9 December notes that compare the dream arm to the control are still readable. Whether they stay is issue #5001. This patch does not delete them. A second register row, from 19 November, is on that same issue.
- A same-kind pair, or a pair with no time, can only be the comparison arm, and the prompt prints the ref kind. That is issue #5012. This patch does not change how pairs are built.
- `GET /api/dream/cycles/{id}` and `POST /dreams/cycle/run` still return the arm. That is issue #5013. This patch does not change those routes.
- The offer trusts `RESTARTED_AT`. Nothing records which prompt built a dream-day. That is issue #5017. This patch does not add a version stamp.

## What this changes

- The nightly dream-day prompt orders a sleep's pairs by a hash of the sleep id, the two memory refs, the outcome, and the answer. The arm is not an input, and stored position is not kept. The same sleep always prints the same order.
- The prompt does not print the arm label. Hypotheses under a sleep are printed in id order, not in the order they were stored.
- Hypotheses made before 2026-12-11 09:21 UTC are not offered to Orion and are not scored. Older rows stay in the table. Priors formed from them are counted apart, as before.

## What this does not do

- It does not delete old sleeps or old hypotheses.
- It does not change the order rows are stored in. Storage stays dream pairs, then the comparison pair.
- It does not remove the sleep note that says the counts (`pairs dream=3 control=1`). That sentence does not say which pair is which. issue #4929 still owns the decision about labels written in plain sentences.
- It is not verified on the running system. The prompt and the offer gate change when orion-durable-runs and orion-hub are running this code.

## Summary

- `prompt_pair_order` hashes the cycle id, the two refs, the outcome, and the answer, then the prompt shows that order, and only then cuts to six pairs.
- Hypotheses in that prompt are sorted by hypothesis id.
- `RESTARTED_AT` moves from 2026-12-02 10:53:01 UTC to 2026-12-11 09:21:00 UTC. Juniper chose the fresh blind at 07:48 UTC (issue #4914, option c). A dream-day on the old prompt finished at 09:20:52 UTC, so the clock is 09:21:00 UTC, after that finish.
- A comment on the sleep writer says stored order names the arm and must not be printed.

## Outcome moved

The dream-day prompt no longer tells Orion which pair was the comparison by putting it last. The scorecard and the offer gate ignore hypotheses made during the leaked window.

## Current architecture

A sleep writes dream pairs, then comparison pairs, into `dream_cycle.cycle_json.pair_answers`. The dream-day prompt printed that list in stored order, up to six pairs, with the two refs and the outcome, and without the arm label. Curiosity offers hypotheses made after `RESTARTED_AT`, with the arm hidden and the list sorted by id. The scorecard scores only those.

## Architecture touched

- `services/orion-durable-runs` builds the dream-day prompt.
- `orion/dream/hypotheses.py` is the offer gate and the scorecard. Hub imports it.
- `services/orion-dream` only gained a comment. Its stored order is unchanged.

## Files changed

- `services/orion-durable-runs/app/dream_day_graph.py`: prompt pair order.
- `services/orion-durable-runs/tests/test_dream_day.py`: order does not follow the arm or the stored position, and the prompt does not print the arm label.
- `orion/dream/hypotheses.py`: the fresh-blind clock.
- `tests/test_dream_hypotheses.py`: the offer-gate test names the new restart.
- `services/orion-dream/app/cycle.py`: comment that stored order must not be printed.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the dream-day prompt's pair order, and which hypotheses are offered and scored.
- Compatibility notes: old rows stay. A hypothesis created before 2026-12-11 09:21 UTC is no longer offered. One already offered stays offered, and the scorecard does not count it.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree>/services/orion-durable-runs:<worktree> \
  .venv/bin/python -m pytest services/orion-durable-runs/tests/test_dream_day.py -q
51 passed

PYTHONPATH=<worktree> .venv/bin/python -m pytest tests/test_dream_hypotheses.py -q
20 passed

PYTHONPATH=<worktree> .venv/bin/python -m pytest services/orion-hub/tests/test_dream_routes.py::test_scorecard_reuses_scoring_and_refuses_unavailable_graph -q
1 passed
The scorecard fixture is born one hour after RESTARTED_AT. A fixed 2026-12-03 birth fell behind the new clock and the contract check failed.
```

## Evals run

```text
No eval harness covers prompt pair order. The gate tests above are the check.
```

## Docker/build/smoke checks

```text
Not run. No image or compose change. The column check the live blind gate uses
(has_column_privilege on dream_cycle and dream_hypothesis arm, ref_a, ref_b, cycle_json)
returned no rows: Orion's read-only role cannot read those columns.
```

## Review findings fixed

- Finding: cutting the stored list to six pairs before reordering would keep the dream pairs and drop the comparison pair when a sleep has more than six.
  - Fix: order the full list, then cut.
  - Evidence: the comment in `material_lines`, and the order test uses a four-pair sleep whose printed order is the hash order.
- Finding: Orion's review of PR #4985. The 07:48 clock was already behind dream-day-2026-12-10, which finished at 2026-12-11 09:20:52 UTC on the old prompt.
  - Fix: `RESTARTED_AT` is 2026-12-11 09:21:00 UTC.
  - Evidence: live query the same morning. That run's `generated_at` is 09:20:52.11037Z. Sleep `dc-e42e627f6bef` at 08:26Z wrote 0 hypotheses. `dream_hypothesis` max `created_at` is still 2026-12-06 17:44:08Z. Re-checked immediately before the follow-up commit.
- Finding: the same prompt printed hypotheses in stored order, and that order is dream then control.
  - Fix: `material_lines` sorts by hypothesis id before it prints.
  - Evidence: `test_dream_day_prompt_sorts_hypotheses_by_id_not_stored_arm_order`.
- Finding: missing or duplicate refs made the hash tie, and a stable sort put the comparison pair last again.
  - Fix: the hash also includes the outcome and the answer. It does not include the stored index or the arm.
  - Evidence: `test_prompt_pair_order_does_not_restore_stored_order_when_refs_are_missing`.
- Finding: the comment said the clock was one minute after 09:20:52 UTC. 09:21:00 UTC is eight seconds later, and the offer-gate test did not pin the clock.
  - Fix: the comment and this report say the clock is 09:21:00 UTC, after that finish. The offer-gate test requires `RESTARTED_AT` at or after that instant.
  - Evidence: `test_the_experiment_restart_gates_the_offer`.

## Restart required

After this merges to main, from the clean primary checkout:

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build orion-durable-runs
scripts/safe_docker_build.sh orion-hub up -d --build orion-hub
```

Hub serves the offer gate. Durable-runs serves the prompt. A dream cycle stored before both are running this code was still shown in stored order. If that happens, move `RESTARTED_AT` past that cycle before the next offer.

## Risks / concerns

- Severity: medium
- Concern: the fresh window is not real until both services are running this code. The clock is 2026-12-11 09:21:00 UTC, after dream-day-2026-12-10 finished at 09:20:52 UTC on the old prompt. A later sleep shown on the old prompt would sit inside the window.
- Mitigation: no new dream hypothesis has been written since 2026-12-06. Deploy before the next sleep, or move the clock if a sleep lands first.
- Severity: low
- Concern: the sleep note still says the pair counts (`pairs dream=N control=N`). It does not say which pair is which.
- Mitigation: left on issue #4929. Not part of the order fix.
- Severity: low
- Concern: Orion's 9 December reading of the arms is still in `curiosity_finding_register` and in a completed-run note. This patch fences the offer and the score only.
- Mitigation: issue #5001. This patch does not delete those notes.
- Severity: medium
- Concern: the prompt still prints ref ids. A same-kind pair, or a pair with no time, can only be the comparison arm (`dream_pairs` vs `control_pairs`).
- Mitigation: issue #5012. Pairing stays as it is in this patch.
- Severity: medium
- Concern: two HTTP handlers still return the arm, with no auth check in the handler.
- Mitigation: issue #5013. Orion could not open Hub from their container. Reachability by Orion's tools is unverified.
- Severity: medium
- Concern: the offer trusts the clock. A dream-day on the old prompt after 09:21 UTC would sit inside the window until someone moves the clock.
- Mitigation: issue #5017. Rebuild after merge, from the clean primary checkout. Do not deploy this branch.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4985
