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

A new reply thought stores its arm on the act as `holdback:treated` or `holdback:control`, and the closing sentence no longer names the arm. A held-back reply is kept out of Orion's now by the same rule that already hides a held-back answer. A reply with no stored arm is shown only when the sentence is an old treated note. A clean sentence with an empty stamp stays out, so restart order cannot show a held-back reply. The week gate now counts only the acts Orion is allowed to see. The floor of 10 is that count. A cite from an organ other than curiosity is still required.

## What this does not do

It does not rewrite old reply rows. Those still lose the arm by the old sentence strip. It does not show plans. It does not end the curiosity test. It is not verified on the running system. Nothing was deployed, and no SQL was applied.

## Summary

- A reply act still opens with no arm. The arm is known only after the answer is delivered. The close writes `test_before = holdback:<arm>` when the stored value is empty, and does not replace an arm that was set when the act opened.
- The reply's closing sentence no longer contains the arm, the word holdback, or `replica_order`.
- The now-reader still strips the old sentence shape, and still drops a note that names an arm after that strip.
- Gate on C1, rule R27, and rule R35 now say the week counts shown acts only. Plans and `holdback:control` acts are not required.

## Outcome moved

A control reply can no longer reach Orion's now just because its sentence changed shape. The week gate can be counted while plans stay hidden. It cannot be checked on the current week. It starts when this code is deployed on the SQL writer, durable-runs, and the mind. About 6 acts a week are shown, so the floor of 10 may take longer than seven days.

## Current architecture

The replica opens a reply thought before the model answers, so the arm does not exist yet. After the answer, the close sentence was `stance (arm)` or `stance (arm, delivered)`. Answer acts already stored `holdback:<arm>` at open. The now-reader dropped `holdback:control` and also tried to scrape the arm out of the reply sentence.

## Architecture touched

- `services/orion-mind`: the replica loop, close note and the act it closes.
- `orion/grammar/act_ledger.py`: the close update that writes the row.
- `orion/temporal_self/sources.py`: the same drop rule, plus a reply with no stored treated arm is shown only when the sentence is an old treated note.
- `services/orion-durable-runs`: the chronicle query drops that same unstamped reply.
- The rhythm design spec: Gate on C1, R27, and R35.

## Files changed

- `services/orion-mind/app/replica_loop.py`: set the arm on the act at close; stop naming it in the note and in the answer log
- `orion/grammar/act_ledger.py`: fill an empty `test_before` on close; do not replace one set at open
- `orion/temporal_self/sources.py`: drop a reply that has no stored treated arm unless the sentence is an old treated note
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chronicle query does the same drop
- `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: Juniper's shown-acts default
- `services/orion-mind/tests/test_replica_answers_loop.py`: the note must not contain the arm; the close must carry it
- `orion/temporal_self/tests/test_replica_thought_source.py`: a clean control reply is not a thought
- `services/orion-durable-runs/tests/test_temporal_self_chronicle_postgres.py`: the SQL drops a control reply
- `tests/test_act_ledger_contract.py`: the close update fills a null arm and passes null through when the act has none

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a reply close can fill `grammar_acts.test_before` when it was null. The close event for that act carries `holdback:<arm>`. New reply notes do not name the arm. A reply with an empty stamp is not a `replica_thought` unless the note is an old treated sentence.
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
99 passed after the joined-note guard and the narrower unstamped drop (that run includes the mind-loop tests).
services/orion-sql-writer/tests/test_act_ledger_integration.py::test_late_open_keeps_an_arm_the_close_already_stored
1 passed on a disposable Postgres (postgres:16, database scratch, port 55433).

services/orion-durable-runs/tests/test_temporal_self_chronicle_postgres.py
passed on that same disposable Postgres, then the container was removed: 1 passed.
Rows in: plan, held-back answer, treated answer, old treated reply, clean control reply, stamped clean reply, unstamped finished reply, old control sentence, failed reply, no-answer reply, other actor (11).
Rows out: the old treated reply, the stamped clean reply, the failed reply, the no-answer reply, and the treated answer. The plan, both held-back replies, the unstamped finished reply, the held-back answer, and the other actor were absent.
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
- Finding: the answer log still printed `arm=%s` and the delivery note, and a Bash turn can read `docker logs orion-mind`.
  - Fix: that line no longer prints the arm or the note.
  - Evidence: `test_a_new_reply_note_does_not_name_the_arm_and_old_notes_still_strip` pins the log format string.
- Finding: a new mind with an old writer would store a clean note and a null stamp, and the chronicle would show a held-back reply.
  - Fix: a reply is shown only with `holdback:treated`, or with a null stamp and an old ` (treated)` sentence. A clean note with a null stamp is dropped, in the SQL and in the Python reader.
  - Evidence: chronicle test, 11 rows in, 5 out. The unstamped finished reply was absent. The failed reply and the no-answer reply were present.
- Finding: if the note cannot be cleaned, the fallback `answered Prime` would still count toward the floor of 10.
  - Fix: the fallback is an empty note. An empty note is not a replica thought.
  - Evidence: `reply_close_note("focus", "f1", stance="control", delivered=True)` returns `""`.
- Finding: the stored note is the wake sentence plus the conclusion, so an empty conclusion was still a non-empty note, and the wake sentence puts the target id back.
  - Fix: a reply whose conclusion is empty, or whose joined sentence still names an arm, is stored with an empty note.
  - Evidence: `test_a_reply_thought_records_the_arm_on_the_close_and_not_in_the_note` checks the joined string.
- Finding: a reply that failed, or that made no answer, has an empty stamp. The first unstamped filter hid those thoughts too.
  - Fix: only a finished stance with an empty stamp is hidden. A failure and "no answer made" stay.
  - Evidence: chronicle test includes both, and both are in the rows that come out.

## Restart required

Restart the SQL writer and durable-runs before the mind. Either one alone stops a held-back reply from being shown. Both together also keep a new treated reply visible. If only durable-runs is new, a treated reply with a clean note and an empty stamp stays hidden until the writer stores the arm.

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: low
- Concern: open and close of one act share `trace_id` `act:<act_id>`, and sql-writer runs that trace on one shard with one worker. A late open can still happen if the close is stored first.
- Mitigation: the open's conflict update now keeps a test_before the close already stored. Scratch Postgres test passed.

- Severity: low
- Concern: old reply rows still rely on the sentence strip until they age out.
- Mitigation: the strip and the drop-if-an-arm-remains guard stay.

- Issues opened: issue #5008 (verify after deploy that new reply acts store an arm). Issues closed when this merges: issue #4882, issue #4873. Issue #4257 stays open.
- The floor of 10 shown acts is unchanged. Live volume is about 6 shown acts a week, so a calendar week may not reach 10. The gate waits until a week contains 10 shown acts. That is the default Juniper took.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4978
