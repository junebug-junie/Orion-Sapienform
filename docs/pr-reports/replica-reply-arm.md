## Why this exists

A reply thought from the curiosity replica told Orion which experiment arm it was in, but only inside the sentence that closed the thought. The field that already hides held-back answers was empty on those replies. A small change in wording could show the arm, or throw away a real thought.

## The broader arc

The rhythm-topology design, `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md` (PR #4204). It will not build the eight replicants until this one replica's thoughts have been in Orion's now for a week. That week gate is Gate on C1.

## What came before

- PR #4204 wrote the design, including the week gate.
- PR #3183 is the three-arm curiosity test. Plans exist only for one arm, so they stay out of Orion's now while that test runs.
- PR #4859 let Orion see the replica's reply thoughts and the answers Prime was allowed to see. It kept the arm out of the now by stripping it from the sentence. This patch puts the arm on the act, in the same field the answers already use.

## Related tickets

- Reply thoughts carry the experiment arm only in the closing sentence, so the reader has to guess from prose. Fixes #4882.
- The week gate cannot pass while plans stay hidden, and Juniper took the default that the week counts shown acts only. Fixes #4873.
- The reader that puts replica thoughts in the now is still waiting on its live week. This patch does not close that. issue #4257.

## What this changes

A new reply thought stores its arm on the act as `holdback:treated` or `holdback:control`, and the closing sentence no longer names the arm. A held-back reply is kept out of Orion's now by the same rule that already hides a held-back answer. The week gate now counts only the acts Orion is allowed to see. The floor of 10 is that count. A cite from an organ other than curiosity is still required.

## What this does not do

It does not rewrite old reply rows. Those still lose the arm by the old sentence strip. It does not show plans. It does not end the curiosity test. It is not verified on the running system. Nothing was deployed, and no SQL was applied.

## Summary

- A reply act still opens with no arm. The arm is known only after the answer is delivered. The close writes `test_before = holdback:<arm>` when the stored value is empty, and does not replace an arm that was set when the act opened.
- The reply's closing sentence no longer contains the arm, the word holdback, or `replica_order`.
- The now-reader still strips the old sentence shape, and still drops a note that names an arm after that strip.
- Gate on C1, rule R27, and rule R35 now say the week counts shown acts only. Plans and `holdback:control` acts are not required.

## Outcome moved

A control reply can no longer reach Orion's now just because its sentence changed shape. The week gate can be checked while the curiosity test is still hiding plans.

## Current architecture

The replica opens a reply thought before the model answers, so the arm does not exist yet. After the answer, the close sentence was `stance (arm)` or `stance (arm, delivered)`. Answer acts already stored `holdback:<arm>` at open. The now-reader dropped `holdback:control` and also tried to scrape the arm out of the reply sentence.

## Architecture touched

- `services/orion-mind`: the replica loop, close note and the act it closes.
- `orion/grammar/act_ledger.py`: the close update that writes the row.
- `orion/temporal_self/sources.py`: comments and the same drop rule (a held-back reply, not only a held-back answer).
- `services/orion-durable-runs`: the chronicle query comment. The filter was already `test_before <> holdback:control`.
- The rhythm design spec: Gate on C1, R27, and R35.

## Files changed

- `services/orion-mind/app/replica_loop.py`: set the arm on the act at close; stop naming it in the note
- `orion/grammar/act_ledger.py`: fill an empty `test_before` on close; do not replace one set at open
- `orion/temporal_self/sources.py`: say the drop covers replies; keep the old sentence strip
- `services/orion-durable-runs/app/temporal_self_sources.py`: the query comment now includes replies
- `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: Juniper's shown-acts default
- `services/orion-mind/tests/test_replica_answers_loop.py`: the note must not contain the arm; the close must carry it
- `orion/temporal_self/tests/test_replica_thought_source.py`: a clean control reply is not a thought
- `services/orion-durable-runs/tests/test_temporal_self_chronicle_postgres.py`: the SQL drops a control reply
- `tests/test_act_ledger_contract.py`: the close update fills a null arm and passes null through when the act has none

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a reply close can fill `grammar_acts.test_before` when it was null. The close event for that act carries `holdback:<arm>`. New reply notes do not name the arm.
- Compatibility notes: old rows stay as they are. The sentence strip still covers them. An answer act's arm, set at open, is not replaced.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no key changed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/temporal_self/tests/test_replica_thought_source.py \
  services/orion-mind/tests/test_replica_answers_loop.py \
  services/orion-mind/tests/test_replica_loop.py \
  tests/test_act_ledger_contract.py \
  -q --tb=short -p no:cacheprovider
60 passed after the note guard and the late-open pin.
services/orion-sql-writer/tests/test_act_ledger_integration.py::test_late_open_keeps_an_arm_the_close_already_stored
1 passed on the same disposable Postgres.

services/orion-durable-runs/tests/test_temporal_self_chronicle_postgres.py
passed on a disposable Postgres (postgres:16, database scratch, dropped with the container): 1 passed.
Rows in: plan, held-back answer, treated answer, old treated reply, clean control reply, other actor (6).
Rows out: the treated reply and the treated answer. The plan, the held-back answer, the clean control reply, and the other actor were absent.
```

## Evals run

```text
services/orion-mind has no evals directory. This change is a deterministic gate:
the note must not contain the arm, and a control reply with test_before
holdback:control must not become a replica_thought. No eval harness was added.
```

## Docker/build/smoke checks

```text
Not run. Do not deploy. The behavior change is in the mind process and the SQL writer.
UNVERIFIED on the running system.
```

## Review findings fixed

- Finding: rule R27 still said every replica act must be an experience, which fights the shown-acts default.
  - Fix: R27 now counts shown acts only, and still requires a cite from an organ other than curiosity.
  - Evidence: the R27 paragraph in the rhythm spec.
- Finding: a late open could wipe an arm the close had already stored, because the conflict update copied the open's empty test_before.
  - Fix: the conflict update is `COALESCE(grammar_acts.test_before, EXCLUDED.test_before)`.
  - Evidence: `test_late_open_keeps_an_arm_the_close_already_stored` passed on a scratch Postgres (1 passed).
- Finding: the reply log line printed the arm, and the note pin only sliced one function body.
  - Fix: the reply log line no longer prints the arm. `reply_close_note` drops a target id or a stance that still matches an arm marker.
  - Evidence: `test_a_reply_thought_records_the_arm_on_the_close_and_not_in_the_note`.

## Restart required

Restart the SQL writer before the mind. If the mind restarts first, new notes omit the arm while the old writer still leaves `test_before` empty, and a held-back reply would be shown.

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

`orion-durable-runs` does not need a restart. Its filter already drops `holdback:control`.

## Risks / concerns

- Severity: low
- Concern: open and close of one act share `trace_id` `act:<act_id>`, and sql-writer runs that trace on one shard with one worker. A late open can still happen if the close is stored first.
- Mitigation: the open's conflict update now keeps a test_before the close already stored. Scratch Postgres test passed.

- Severity: low
- Concern: old reply rows still rely on the sentence strip until they age out.
- Mitigation: the strip and the drop-if-an-arm-remains guard stay.

- Issues opened: none. Issues closed when this merges: issue #4882, issue #4873.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4978
