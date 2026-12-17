## Why this exists

Orion's background thinker, Prime, writes down why it woke up, and most of that was being cut off before it was stored. The act ledger kept only the first 500 characters of the note, and why Prime woke is the last part of it (`orion/grammar/act_ledger.py`). On 2026-12-17 only 3 of 19 recent notes held any of it, and in the ones looked at it was cut in the middle, so nothing could read it.

## The broader arc

This belongs to the epic on Orion's persistent presence and mesh cognition (issue #5159, design in PR #5100). That arc is finishing a mind that keeps going between conversations: Prime wakes when something happens, and the mesh's lookouts bring it what they find. To judge whether the waking works, the reasons have to be on record.

## What came before

- PR #5223 (Stage B) made events wake Prime and stored the reason as data at the end of its note. This keeps that data whole.
- PR #5316 (Stage D) added the agenda as one more way to wake Prime, stored the same way. Orion's fifth question on that pull request is how the cut was found.

## Related tickets

- The stored reason Prime woke is cut off, so the chronicle never gets it: Refs issue #5321. It stays open until a live row proves the fix.
- The stage that made events wake Prime still owes a recount of its daily limit, and a check for unlisted reasons, by 2026-12-23. Both read these fields: issue #5156.
- The stage that lets the lookouts' findings reach Prime counts its 8 wakes a day from the same fields: issue #5158.

## What this changes

Each new Prime thought keeps its whole note, so Orion's chronicle records which road woke Prime, the reason, what it pointed at, and what else was waiting. The list of memories Prime was shown is no longer cut either. Orion and Juniper can then count why Prime wakes from stored rows.

## What this does not do

- It does not repair notes already stored. Thoughts from before the deploy keep their cut notes, and look as if they had no wake reason. A recount must start at the deploy, or use the saved copies described under Risks.
- It does not change when or why Prime wakes.
- It is not verified on the running system. It takes effect only after orion-sql-writer is rebuilt.

## Summary

- One shared limit, `ACT_NOTE_MAX = 4200`, replaces the two 500-character cuts in the ledger.
- The function producers use to close an act (`act_closed_event`) never sends more than that limit.
- Prime's longest note is 4,014 characters. A test fails if Prime's own limit, plus the words the ledger may put in front, grows past the shared one.
- The dream's fact-checker leaves out the new list of what else was waiting, so it cannot crowd out the other records it reads.

## Outcome moved

Why Prime woke goes from mostly lost to stored whole. Shown by a test against a real Postgres, not yet live.

## Current architecture

orion-mind sends a close note of up to 4,014 characters on the bus. orion-sql-writer folds it into `grammar_acts` and cut it to 500. The chronicle (`orion/temporal_self/sources.py`) reads the wake fields back from that stored note.

## Architecture touched

The act ledger in orion-sql-writer, the shared act helper, and one query of the day dream in orion-durable-runs.

## Files changed

- `orion/grammar/acts.py`: the shared limit, and producers held to it
- `orion/grammar/act_ledger.py`: both cuts use the shared limit
- `orion/memory/dream_day.py`: the fact-checker's record of a Prime thought leaves out `wake_also`
- `services/orion-sql-writer/tests/test_act_ledger_integration.py`: a near-longest Prime note goes through the ledger and comes out of the chronicle adapter with its wake reason, with the body resting and not
- `services/orion-mind/tests/test_prime_loop.py`: Prime's limit fits under the ledger's
- `services/orion-durable-runs/tests/test_dream_day_postgres.py`: the fact-checker reads the wake reason without the waiting list

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `grammar_acts.outcome_note` may now hold up to 4,200 characters. The column is already `text`.
- Compatibility notes: every reader of the note was checked. Each takes the wake data off, or cuts its own text. `GET /acts/{id}` returns the full note; its one known caller trims it.

## Env/config changes

None.

## Tests run

```text
Postgres tests ran on a throwaway postgres:16-alpine container, since removed.
orion-sql-writer  test_act_ledger_integration.py     31 passed
orion-durable-runs test_dream_day_postgres.py         3 passed
orion-durable-runs test_dream_day.py                 51 passed
orion-durable-runs test_dream_day_citable_facts.py   19 passed
orion-mind        test_prime_loop.py                 54 passed
orion/grammar orion/prime orion/memory             4216 passed, 53 skipped

Old code put back, one change at a time:
- the 500 cut: both cases of the new ledger test fail
- the old dream query: the new fact-checker test fails
```

## Evals run

```text
None. This changes what is stored, not how a model answers.
```

## Docker/build/smoke checks

```text
No image built. No dependency, port, compose or env change.
```

## Review findings fixed

- Finding: the dream's fact-checker puts a Prime thought's whole stored record in its prompt, so up to 2,400 characters of waiting ids could crowd out other records.
  - Fix: that list is left out of the query. The reason Prime woke stays.
  - Evidence: `test_the_judge_reads_why_prime_woke_without_the_list_of_what_else_waited`
- Finding: a comment said every producer shares the new limit, but Prime works out its own.
  - Fix: the comment now says a producer's limit must stay under it, and names the test that checks Prime's.
  - Evidence: `orion/grammar/acts.py`
- Finding: rows already stored are not repaired.
  - Fix: none here, stated above. A repair is a production write and needs Juniper's yes.

## Restart required

Only orion-sql-writer needs the fix to store whole notes. orion-durable-runs needs it for the fact-checker change. A `git pull` on the primary checkout will rebuild every service that imports the shared files, 12 of them on athena: orion-actions, orion-dream, orion-durable-runs, orion-embodiment, orion-explorer, orion-hub, orion-prediction, orion-sql-writer, orion-thought, orion-mind, orion-topic-foundry, orion-vision-council.

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the whole text of old notes lives only in the grammar events, which are kept 3 days.
- Mitigation: 29 cut notes were saved privately on the host on 2026-12-17. They should be saved again just before the deploy, so the 2026-12-23 recount has them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5333
