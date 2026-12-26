## Why this exists

In a quiet stretch, a rehearse daydream used to mix two things: Juniper's last chat turn, and the list of promises Orion still owes. Prime also opens a concern for the promises a turn makes and can carry them out, so the same promise was worked on from two directions. All 8 live rehearse questions that named a promise were about one Prime also took on: 7 after Prime's try had closed, 1 before it began. What is lost is a second look at whether a promise was really kept. Juniper chose to keep the last turn and drop the promise list.

## The broader arc

Reveries that ask: quiet-time daydreams start from real material and leave one question for curiosity (`docs/superpowers/specs/2026-11-18-reverie-questions-design.md`). The spec names the integration epic as issue #3434. Later work on the same questions sits under issue #3291.

## What came before

- PR #3736 wrote the design: a reverie leaves a question, and rehearse is one of the seeds.
- PR #3814 shipped the quiet gate and the first three seeds.
- PR #4558 shipped rehearse as last turn plus open promises, and sent those questions to the focus slot.
- PR #5929 added a 14-day dice canary on the same reverie worker. This change keeps that dice path and only narrows rehearse.

## Related tickets

- Rehearse was mixing Juniper's last turn with open promises, which can re-ask the same owed check-ins. Juniper chose last turn only. This pull request implements that choice: issue #4598.
- Body-change questions stay on the anatomy shelf. That decision is recorded on issue #4588 and is not recoded here.
- Thought still has no git and no sandbox repo mount, so body-change stays off. Those parked tickets are issue #4586 and issue #4589.
- The contradiction seed still has no opposition bar. That quality follow-up stays open as issue #4604.

## What this changes

When a quiet-stretch rehearse runs, Orion is shown Juniper's last turn only. Open promises are no longer loaded for that seed. A last turn still makes a seed. No last turn means no rehearse seed, even if promises are open.

## What this does not do

- It does not turn body-change on, mount git, or deploy.
- It does not invent a new self-question family, and it does not recode body-change.
- It does not add a disagreement detector for contradiction.
- It is not verified on the running thought service. That needs a merge and a deploy Juniper has not been asked for.
- It does not stop a promise thread that is already open. If its dig says continue, the next question still uses the stored promise text.

## Summary

- `rehearse_seeds` takes Juniper's last turn only. The promises argument is gone.
- `rehearse_reader` runs one query, her last turn.
- Tests run the reader against a fake database with a promise open. They fail if a promise read comes back through either database engine, whichever function makes it.
- Design spec, thought README, `.env_example` comment, and `SEED_WORDS` now say last turn only.

## Outcome moved

Rehearse no longer asks about promises Prime may already be carrying out. The quiet-stretch seed is Juniper's last turn.

## Current architecture

`rehearse_reader` loaded Juniper's last turn and `fetch_promise_view`. `rehearse_seeds` built one seed from either or both. Prime opens a concern for the promises a turn made (`orion/prime/handback.py`) and can take it on (`orion/prime/intention_sources/turn_promise.py`), which writes a `prime` / `make` act and a reply. The stance cue (`THOUGHT_OPEN_PROMISES_CUE_ENABLED`) is off, and motor turns are never shown the open-promise list. An earlier version of this report said they were.

## Architecture touched

orion-thought reverie seeds and reader. No bus, schema, or env key change.

## Files changed

- `services/orion-thought/app/reverie_seeds.py`: last-turn-only builder
- `services/orion-thought/app/reverie.py`: reader stops loading promises
- `services/orion-thought/tests/test_reverie_questions.py`: tests for the narrow
- `orion/reverie/questions.py`: seed words for rehearse
- `docs/superpowers/specs/2026-11-18-reverie-questions-design.md`: contract
- `services/orion-thought/README.md`: seed list
- `services/orion-thought/.env_example`: comment only

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: rehearse material is Juniper's last turn; promise refs are no longer attached
- Compatibility notes: spent-ref key `chat_turn:{corr}` is unchanged. Old `promise:{act_id}` rehearse refs will simply not be produced.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comment only, no key change
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exits 0; no keys added or changed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-thought && PYTHONPATH=<worktree> DATABASE_URL= pytest tests evals -q
778 passed, 36 skipped

On 2026-12-25 the two reader tests were rewritten to run against a fake database with a promise open.
With the promise load put back by hand, both failed:
- test_rehearse_reader_reads_only_her_last_turn (extra SQL ran)
- test_rehearse_reader_empty_without_last_turn_even_if_promises_exist (a seed came from the promise)
```

## Evals run

```text
Included in the thought pytest run above (evals/). No separate live eval.
```

## Docker/build/smoke checks

```text
Not run. No deploy. Live path UNVERIFIED.
```

## Review findings fixed

- Finding: branch sat behind main after PR #5929 merged; thought README conflicted.
  - Fix: rebased onto origin/main and kept both the dice lines and the narrowed rehearse lines.
  - Evidence: rebase succeeded; README seed list has dice, rehearse, body_change, contradiction.
- Finding: SEED_WORDS and the new material lead-in were untested.
  - Fix: tests now assert `SEED_WORDS["rehearse"] == "Juniper's last turn"` and `"Juniper's last turn is below"` in the material.
  - Evidence: `test_reverie_questions.py` 68 passed after the pin.

- Finding (Orion's first review): the report named an owed-promise path that is off, and the reader test checked source text.
  - Fix: the path is now named (Prime's concerns), and the tests check the SQL the reader runs.
  - Evidence: both tests fail when the promise load is put back.
- Finding (code review subagent, by hand because the skill was not available to it): the new words said Prime covers every promise, and hid that most overlaps came after Prime's try had closed.
  - Fix: both are now stated here, in the spec and in the code comment.
  - Evidence: `grammar_acts`, `prime` / `make` rows matched by `turn_concern_id`.
- Finding (Orion's second review): the Risks line used a historical 28, mixed take-on counts, and did not say whether a refused question spends the turn.
  - Fix: Risks now use the live open-without-take-on count (0), put 61/33/28 on promise acts, and say a code-refused row spends the ref.
  - Evidence: live SQL on `grammar_acts`, `prime_gate_event`, and `reverie_question`; `test_a_code_refused_row_still_spends_its_seed_ref`.

## Restart required

```text
No restart in this pull request. After merge, thought needs the normal rebuild for the new reader to run. That deploy waits on Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: live rehearse still uses the old mix until thought is rebuilt.
- Mitigation: UNVERIFIED until deploy. Flag `ORION_REVERIE_REHEARSE_ENABLED` is unchanged.
- Concern: a promise that opens with no Prime take-on loses rehearse's second look until its 72 h horizon or until it closes. Live on 2026-12-26 that open-without-take-on count is 0. The one open promise (`act_afe6c82b27c9e570acc0e13c`) has a take-on (`act_ddb70c0f66b88a6f713e98b5`). History, per promise act: 61 acts on 52 turns; 33 acts sit on a turn whose concern was taken on; 28 do not. All 28 are closed, so the old loader (`closed_at IS NULL`, `horizon_at > now()`) was not showing them either. 4 of those 28 ended not kept. Take-on acts are a different count: 36 lifetime, 31 in 30 days; 29 match a promise-turn concern and 7 do not. Juniper chose this narrow.
- Concern: for those 28, this PR does not rest on Prime's 2-hour close words. `grammar_acts` has no `prime_concern:<turn concern id>` row for any of the 28, and `prime_gate_event` has 0 `promise_left` rows. Neither zero is a failure: a concern opened by a turn never places a bet, so it never gets that row (`_flush_concern_acts`, `services/orion-mind/app/prime_loop.py`), and all 28 had closed by 2026-12-23 19:28Z, before the first `prime_gate_event` row (2026-12-24 21:53Z). So the notice has had no such promise to act on yet. The Hub notice that a chat promise never leaves in silence is still UNVERIFIED. `PRIME_GATE_ENABLED=true` and `PRIME_CONCERN_DECIDE_ENABLED=true` in the running `orion-mind` container.
- Concern: a very short last turn is thin material ("wassup" gave a weak question on 2026-12-22). There is no length floor. A code-refused first question still writes a `reverie_question` row, so its `chat_turn` ref is spent for 14 days. A lane refusal writes no row and does not spend the ref.
- Concern: up to 3 promise threads are still open from before. One that is dug and says continue can ask again from its stored promise text.
- Issues opened: none
- Issues closed: none until merge. This PR body says Fixes #4598.

Fixes #4598

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5960
