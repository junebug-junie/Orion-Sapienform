# PR: reverie questions cite the experience they grew from

## Summary

Fixes #4114. Fixes #4116. Fixes #4118.

- The reverie now read (`GET /temporal-self/now?organ=reverie`) now holds the seed's refs (`held=`, the exact-id match the server already has from #3783). Rows about the seed's material rank first and come back marked.
- Code (`check_question`) cites a shown row the server matched to a ref the ACCEPTED question names. Model-named cites still count only when shown. No accepted question, no seed-grounded cite. Cap stays 3.
- The rendered now marks matched lines `(about: <ref>)`, and the prompt says what that mark means.
- New read-only replay `services/orion-thought/evals/reverie_question_cite_replay.py` re-cites recent live rows with today's code.
- Answers the rate finding on #3429 (does not close it).

## Outcome moved

Reverie reads that close with a cite, replayed over the last 8 days of live rows (56 reads): **5 before, 14 after** (16 in the first revision; the faculty hold was dropped after Orion's review). Loss: 11 of 56 reads would lose shown rows to held seats, 14 rows total, spread over 10 kinds (action_outcome 3, reading_turn 3, one each of 8 others).

- far_memory: 4 -> 13 of 27 (the `memory_episode` row of the memory the reverie turns over, and dream days that name it)
- lost_bet: 0 -> 0 of 15 (faculty hold dropped: no experience links to the bet's bin; #4115)
- absence: 1 -> 1 of 14 (no experience carries the expectation id; filed #4089)

## Current architecture

Root cause, from live rows and code:

1. Reverie picks a seed, then reads the now with no `held`. The server shows the most salient rows of other organs since the cursor (gpu waits, cabinet temperature forecasts, attention rows). It knew nothing about the seed.
2. The model sees that block as "background only; an empty list is fine" and cites a row only when one happens to bear on the material.
3. Every read was closed correctly (`experience_shown.closed_at` set; `record_use` posted with `cites=[]`). The post path was never broken: the now simply rarely held the seed's own experience. Example: `reverie_question 45adc977` turned over `episode_memory:d7bfe389...`; the row `memory_episode:d7bfe389...` existed in the last 24 h but was not among the 12 rows shown.

## Architecture touched

- orion-thought reverie (`app/reverie.py`, `app/temporal_self_cue.py`, settings, prompt). No server change: `held` and `held_refs` already exist on orion-durable-runs.

## Files changed

- `services/orion-thought/app/reverie.py`: `seed_held_refs`, `seed_refs_by_event`, `seed_grounded_cites`, `merge_cites`; `NowCue.seed_refs_by_event`; `check_question(now_seed_refs=..., open_texts=None)`; the poll passes the seed refs to the now read; log `seed_grounded=`.
- `services/orion-thought/app/temporal_self_cue.py`: `fetch_now_bounded(held=...)` sends repeated `held`; `render_now_block` marks `(about: <ref>)`.
- `services/orion-thought/app/settings.py`, `.env_example`: `ORION_REVERIE_NOW_HELD_ENABLED=true`.
- `orion/cognition/prompts/reverie_question.j2`: one sentence on the marker.
- `config/integration/organs.yaml`, `services/orion-thought/README.md`: comments.
- `services/orion-thought/tests/test_reverie_question_cites.py` (new), `tests/test_reverie_questions.py`, `tests/test_reverie_threads.py`: tests.
- `services/orion-thought/evals/reverie_question_cite_replay.py`, `evals/test_reverie_question_cite_replay.py` (new): replay and its fixture eval.

## Schema / bus / API changes

- Added: none (uses the existing `held` query param and `TemporalNowItemV1.held_refs`).
- Removed: none
- Renamed: none
- Behavior changed: reverie's now read holds the seed refs; held rows rank first in reverie's now (at most 3, the server's `NOW_MAX_HELD`). Accepted questions store and post seed-grounded cites.
- Compatibility notes: `ReverieDeps.now_cue` takes a third argument (seed refs). Only reverie uses it.

## Env/config changes

- Added keys: `ORION_REVERIE_NOW_HELD_ENABLED` (default `true`; `false` = the old read, model-named cites only)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-thought)
- local `.env` synced with `python scripts/sync_local_env_from_example.py --all-keys orion-thought`: yes, `+ORION_REVERIE_NOW_HELD_ENABLED='true'`. Diverged list: empty.
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-thought && PYTHONPATH=<worktree>:<worktree>/services/orion-thought .venv/bin/python -m pytest tests evals -q
663 passed, 31 skipped
(imported app.reverie and orion.temporal_self.now confirmed from the worktree)

New tests: a question built from a shown now item cites it; an id not shown is rejected; a question with no
grounding (no match, a match on a ref it does not name, none_reason, ref_not_in_seed, machinery_words,
open questions unreadable) produces no seed-grounded cite; the poll holds the seed refs and stores + posts
the grounded cite; the read sends repeated held params and maps held_refs back (MockTransport); switch off
sends no held.

python scripts/check_integration_seam.py   OK
python scripts/check_env_template_parity.py PASS
python scripts/check_env_key_single_source.py OK
python scripts/check_verb_physiology.py    OK
python scripts/check_metric_lineage.py     exit 0
```

## Evals run

```text
python services/orion-thought/evals/reverie_question_cite_replay.py --days 8   (read-only, live Postgres)
reverie reads=56 cited_before=5 cited_after=16
  absence: reads=14 asked=13 cited_before=1 cited_after=1
  far_memory: reads=27 asked=17 cited_before=4 cited_after=13
  lost_bet: reads=15 asked=8 cited_before=0 cited_after=2

pytest services/orion-thought/evals/test_reverie_question_cite_replay.py  (fixture rows)  passed
pytest services/orion-thought/evals/test_reverie_question_check_eval.py   accuracy=1.00
```

Replay is an upper bound on held seats: it applies the server's 3-seat and per-organ caps but not competition with ordinary rows.

## Docker/build/smoke checks

```text
Not run. No deploy (task rule). Live path UNVERIFIED until orion-thought is rebuilt: look for
reverie_now ... about_seed=N and reverie_now_use ... seed_grounded=N in orion-thought logs, and
experience_use rows with citing_organ='reverie' for memory_episode:/dream_day:/faculty_status_changed: ids.
```

## Review findings fixed

Orion's round 2 (thread 2f12a9e3ecc7), commits 8f6208603 and the follow-up:

- Finding: the 3-slot cap dropped a cite the model named in favour of a code cite, silently.
  - Fix: the model's cites first, code's fill what is left; a dropped code cite is logged `reverie_seed_cites_capped`.
  - Evidence: `test_the_models_cites_come_first_and_code_cites_fill_what_is_left`.
- Finding: the sky trail, dig organs and Inner Sky would show a code cite as reverie's own.
  - Fix: one mark and helpers in `orion/schemas/temporal_self.py` (`SEED_CITE_MARK`, `CODE_CITE_MARKS`, `split_citing_ref`, `sql_model_cite`); every reader splits "via seed"; the coverage rate, cites-made and reads split count model cites only, with a separate via-seed line (Fixes #4118). Prime hunger ignores code cites (Fixes #4114).
  - Evidence: tests in `orion/sky_trail/tests/test_resolve.py`, `orion/dig/tests/test_organs.py`, `services/orion-hub/tests/test_inner_sky_routes.py`, `inner-sky-core.test.js`, `tests/test_report_integration_coverage.py`, and real-Postgres `services/orion-durable-runs/tests/test_seed_cites_postgres.py`.
- Finding: an import fault in the image looked like "the now is unavailable".
  - Fix: the read path no longer imports `orion.temporal_self.now` (`NOW_MAX_HELD_REFS` moved to the schema); an ImportError reads `import_error:<module>` at warning; `reverie_now` logs `held=off|n about_seed=n`.
  - Evidence: `test_the_held_now_read_does_not_import_the_servers_now_module`, `test_an_import_failure_reads_as_import_error_not_as_the_server`.
- Finding: the Postgres guards were string checks.
  - Fix: real-Postgres tests assert the consequence (act stays open; surprise stays in hunger; held rows by each id column, Fixes #4116); both guards were removed by hand and the tests failed (mutants killed).
- Finding (review subagent): the Inner Sky page would break on a cached older core script; #4097 composes only if both filters survive its merge.
  - Fix: script tags bumped to v=3 (test pins it); `CODE_CITE_MARKS` is where #4097's "|arc:" mark goes, so one helper excludes both.

Orion's first review (thread 2f12a9e3ecc7), round 2 commit:

- Finding: the row could not tell a code-written cite from a model cite.
  - Fix: `ReverieQuestionV1.seed_cites` (additive, in question_json) and code-written cites posted with citing_ref `reverie_question:<id>|seed:<ref>`.
  - Evidence: `test_the_close_posts_model_cites_then_code_cites_with_a_seed_mark`.
- Finding: the prompt promised free cites for naming refs.
  - Fix: sentence removed; test asserts it stays out.
- Finding: a code cite could grade an output_used act.
  - Fix: `DUE_OUTPUT_USED_SQL` ignores `|seed:` uses; Postgres test in orion-sql-writer; cross-check test of the mark.
- Finding: faculty hold matched any status change.
  - Fix: dropped (#4115).
- Finding: "near_duplicate" reused for unreadable open questions; default open_texts=() skipped the check silently.
  - Fix: new refusal `open_texts_unreadable`; `open_texts` is now required.
- Finding: replay HELD_SQL a hand copy; no loss measured.
  - Fix: test pins its WHERE clause to the server's NOW_HELD_SQL; replay counts dropped rows by kind; `--live-seed-cites` for post-deploy.
- Finding (review subagent, round 2): a question that failed to save still posted its code cites; an unmapped code cite was dropped silently.
  - Fix: persist failure posts only the model's cites (test `test_a_failed_persist_posts_only_the_models_cites`); unmapped cites are logged and the log counts what was posted.

- Finding: refused questions (machinery_words, near_duplicate, open questions unreadable) still got seed-grounded cites.
  - Fix: seed-grounded cites are added only on the accepted path; the "open questions unreadable" refusal moved into `check_question` (`open_texts=None`); the replay counts only accepted rows.
  - Evidence: new assertions in `test_a_question_with_no_grounding_produces_no_cite` and replay fixture row q5.
- Finding: `faculty:<faculty>` matches any status change of that faculty in 24 h, and the server's tail-id rule can match a bare faculty name.
  - Fix: documented as accepted looseness in `seed_held_refs` (same faculty's track record; no bare-name rows live on 12-01).
  - Evidence: reviewer's live check.
- Finding: no test for a faculty name containing `:`.
  - Fix: assertion added (`body.retro:zelda.engage`).
  - Evidence: `test_seed_held_refs_hold_each_ref_and_a_lost_bets_faculty`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-thought up -d   # from the clean primary main checkout after merge
```

## Risks / concerns

- Severity: low
- Concern: held rows take up to 3 of reverie's 12 now seats, so a few unrelated salient rows drop out of reverie's view on reads with a match.
- Mitigation: `ORION_REVERIE_NOW_HELD_ENABLED=false` restores the old read.
- Concern: live path UNVERIFIED (not deployed).
- Issues opened: #4089 (absence seeds cannot ground a cite), #4114 (hunger should ignore |seed: after #4097), #4115 (lost-bet grounding), #4116 (NOW_HELD_SQL Postgres test), #4117 (verify-live: >= 40% of accepted far_memory questions carry a |seed: cite over 7 days), #4118 (coverage counts |seed: cites as uses today).
- Severity: low
- Concern: until that ticket, the integration coverage report, the dig organs page and Inner Sky count code-written cites like model cites.
- Mitigation: they are marked (`|seed:`) so the split is one SQL condition; `ORION_REVERIE_NOW_HELD_ENABLED=false` stops them. Issues closed: none. Answers the rate finding on #3429 (left open).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4090
