## Why this exists

A replica reply stored which experiment arm it was on inside the sentence Orion reads. A small change in that sentence could show Orion the arm, or throw away a real thought. The answer acts already keep the arm in a column named `test_before`. The reply acts did not.

## The broader arc

This is the rhythm-topology arc, design pull request #4204: one map of Orion's clocks, then one graph of experience, then replicants. The replica's own thoughts have to land in Orion's experience log first (issue #4257). Pull request #4859 did that, and hid plans and held-back answers so the curiosity test stays blind.

## What came before

Pull request #4859 taught the experience log to read a closed replica reply, and to strip an arm word out of the note. This follows that by putting the arm on the act itself, so the note no longer has to carry it. The week gate in the same design now counts only the thoughts Orion is allowed to see, which is the default Juniper took on 2026-12-11.

## Related tickets

A reply thought's closing sentence was the only place the holdback arm lived, so the reader depended on a text pattern. Issue #4882.

The replicant week gate could not pass while plans stay hidden, and Juniper had not chosen whether to count only shown thoughts or to wait. Issue #4873.

The experience kind those thoughts use is still waiting on a full week and a cite from an organ other than curiosity. Issue #4257.

The three-arm curiosity test is why plans stay out of the log. Issue #3183.

## What this changes

A new reply thought records `holdback:treated` or `holdback:control` on the act when it closes. The sentence in the experience log no longer says which arm it was. A held-back reply is left out of the log the same way a held-back answer already was. The week gate counts shown acts only. Plans and held-back acts are not required. The floor of ten is that smaller set. A cite from an organ other than curiosity is still required.

## What this does not do

It does not rewrite reply notes already stored. The old strip still cleans those. It does not deploy. It does not finish the one-week check. It does not show plans. The service log line for a reply still names the arm, for the operator. That line is not the experience log.

## Summary

- A reply act still opens with no arm, because the arm is not known until the answer is delivered.
- On close, a null `test_before` is filled with `holdback:<arm>`. A value set at open, which answer acts already have, is left alone.
- The close note no longer contains the arm, the word holdback, or replica_order.
- The experience reader drops `holdback:control` for a reply as well as an answer, and still strips old notes.
- The design's Gate on C1 records the shown-acts rule.

## Outcome moved

A wording change in the reply note can no longer leak the holdback arm into Orion's now, and can no longer be the only thing keeping a held-back reply out.

## Current architecture

The reply act is opened before the model answers. The arm is chosen when the answer is delivered. The close used to write that arm into the note. The experience reader stripped a known suffix and dropped the thought if an arm word survived.

## Architecture touched

- `services/orion-mind`: the replica reply close.
- `orion/grammar/act_ledger.py`: the close update that stores the arm. orion-sql-writer runs this on the live path.
- `orion/temporal_self`: the reader that drops a held-back reply. orion-durable-runs already filtered `holdback:control` in SQL.
- The rhythm-topology design spec: the week-gate sentence.

## Files changed

- `services/orion-mind/app/replica_loop.py`: put the arm on the act at close, and take it out of the note.
- `orion/grammar/act_ledger.py`: fill a null `test_before` on close.
- `orion/temporal_self/sources.py`: say that a held-back reply is dropped the same way as a held-back answer.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the same sentence on the SQL comment. The SQL already filtered `holdback:control`.
- `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: the week counts shown acts only.
- Tests for the note, the close, and the reader.

## Schema / bus / API changes

- Added: nothing.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: a reply close can fill `grammar_acts.test_before` when it was null. The reply close note no longer names the arm.
- Compatibility notes: old rows keep their old notes. The strip still handles them. An answer act's `test_before` is not overwritten.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/temporal_self/tests/test_replica_thought_source.py \
  services/orion-mind/tests/test_replica_answers_loop.py \
  services/orion-mind/tests/test_replica_loop.py \
  tests/test_act_ledger_contract.py \
  -q --tb=line -p no:cacheprovider
84 passed in 3.82s
```

The Postgres chronicle test was updated and not run here. `ORION_ADMISSION_TEST_DSN` is unset locally. CI provides that database.

## Evals run

```text
No eval harness for this seam. The gate tests above cover the note, the column, and the reader.
```

## Docker/build/smoke checks

```text
Not run. No image was built. Live behavior is unverified until orion-mind and orion-sql-writer are rebuilt from this commit.
```

## Review findings fixed

- Finding: none material. A review of commit a010d62bde returned no material findings.
- Nit fixed: requirement R27 still said every replica act must be an experience, while Gate on C1 counts shown acts only. R27 now says the same shown-acts rule.
- Nit left: if a reply's open were applied after its close had created the row, the open still carries a null arm and the conflict update could clear `test_before`. On the live path the open is published first, on one ordered lane. Not changed.

## Restart required

From the clean primary checkout, after this merges:

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 scripts/safe_docker_build.sh orion-mind up -d --build
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

orion-durable-runs does not need a rebuild for this commit. Its SQL already dropped `holdback:control`.

## Risks / concerns

- Severity: low.
- Concern: reply notes already in `grammar_acts` still name the arm. Orion's read-only account can still read those raw rows until the filtered view in the companion change lands.
- Mitigation: the experience reader still strips the old suffix. The filtered view is a separate pull request and is not applied here.
- Severity: low.
- Concern: this is not deployed. New replies keep the old note until orion-mind and orion-sql-writer restart on this commit.
- Mitigation: the restart commands above.

## PR link

Filled in after the draft pull request is opened.
