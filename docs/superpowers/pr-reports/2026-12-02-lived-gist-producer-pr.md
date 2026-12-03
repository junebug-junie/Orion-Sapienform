# PR: lived gist producer (build patch 1 of the lived-answers gist design)

## Summary

- After Orion answers a pinned lived question, Orion now also writes a short version of the answer (the "gist", 30 to 200 characters), then checks it in a second short reply: "would someone who read only this believe something your answer does not say?"
- Code never writes or cuts a gist. A reply that fails the shape check or the check hop is refused, logged, and nothing is stored.
- Each accepted gist is its own `self_concept_history` row (`self:lived_gist:<question_id>`), paired to the answer row it speaks for by an evidence ref.
- Orion can retire or replace a gist from any self-inquiry or investigation run (a `:LivedGistRetire` MERGE shown next to the current gists).
- Each self-inquiry run catches up at most one missing gist (oldest answer first), so a refused gist is retried within about a day.
- One-time backfill (Juniper said yes, #4301): a Hub route runs the same hops per question; `scripts/backfill_lived_gists.py` drives it under the backfill protocol. Not run yet: it runs only after this patch is merged and deployed.

Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md` (sections 1, 2, 2b, 2c; acceptance checks 1-5, 7, 17). Stacked on #4315 (the voice-mirror helper `rendered_lived_question_ids`, which keeps `lived.voice` out). The chat (motor) prompt does not change until build patch 2 (consumer) lands. Two curiosity prompts do change here: the self-inquiry prompt and the investigation kickoff prompt show Orion's CURRENT gists with the retire MERGE (writable runs only). That section is empty until a gist row exists, and the self-inquiry prompt leaves out the gist of the question being answered (Orion round 2).

## Outcome moved

Before: the only short form of a lived answer was a code cut at a sentence end (#4138's fair share, about 800 of about 1,150 characters). After: Orion has a writer for their own short versions, with a measured meaning check. Live proof is UNVERIFIED until deploy (see Risks).

## Current architecture

Hub's self-inquiry and investigation turns write `:LivedAnswer` nodes. Over-budget answers get one "fit hop" under the run's GPU hold (`_fit_run_answers`); the fit is stored in a per-run Redis hash and mirrored at completion as a `self:lived:<qid>` row (`_mirror_lived_answer`). Nothing wrote a short version for chat.

## Architecture touched

- Hub curiosity loop (`services/orion-hub/scripts/curiosity_investigation.py`): gist and check hops after the fit hop, inside the same time budget and GPU hold; gist publish right after the answer row; retire handling and the catch-up in the hop phase; `backfill_lived_gist`.
- Shared curiosity contract (`orion/curiosity/self_inquiry.py`): gist row builders, the pairing rule (`current_gist`), `accept_gist_text`, check-hop parsing, `:LivedGistRetire` read.
- Run prompts: self-inquiry and investigation prompts show the current gists with the retire MERGE.
- No new bus channel, schema, migration, or organ: rows go through the existing `orion:self_concept:history:write` channel as `SelfConceptHistoryV1`.

## Files changed

- `orion/curiosity/self_inquiry.py`: gist contract (`accept_gist_text`, `parse_gist_check`, `resolve_gist_check`, `build_lived_gist_history_write`, `build_lived_gist_retire_write`, `current_gist`, entry-id helpers, `:LivedGistRetire` MERGE and reader).
- `orion/curiosity/self_inquiry_prompt.py`: `build_answer_gist_prompt`, `build_gist_check_prompt`; current-gists section in the self-inquiry prompt.
- `orion/curiosity/kickoff_prompt.py`: `CurrentLivedGist`, `current_gists_section` (shared by both prompts); investigation prompt shows it.
- `services/orion-hub/scripts/curiosity_investigation.py`: the hops, mirror, retire, catch-up, backfill method, flag.
- `services/orion-hub/scripts/curiosity_routes.py`: `POST /curiosity/api/self-inquiry/backfill-gist` (dry run by default; 409 when the flag is off).
- `services/orion-hub/scripts/backfill_lived_gists.py`: backfill driver (snapshot, progress log, report, CSV).
- `services/orion-hub/app/settings.py`, `.env_example`, `scripts/main.py`, `README.md`: `HUB_CURIOSITY_SELF_GIST_ENABLED`.
- `orion/curiosity/tests/test_lived_gist.py`, `services/orion-hub/tests/test_curiosity_lived_gist.py`: tests.

## Schema / bus / API changes

- Added: `self_concept_history` rows with `concept_id = self:lived_gist:<question_id>`; evidence refs `self_concept_history:<answer entry_id>`, `written_by:<model label>`, `gist_from:own|catch_up|backfill|retire`; retire rows add `retires:self_concept_history:<gist entry_id>`. Graph node `:LivedGistRetire` in Orion's own graph. Hub route `POST /curiosity/api/self-inquiry/backfill-gist`.
- Removed / Renamed: none.
- Behavior changed: two short extra turns per pinned lived answer, after the fit hop, under the same hold and time budget.
- Compatibility notes: no schema or registry change. Old readers match `self:lived:` (colon after `lived`), so `self:lived_gist:` rows never match them. Gist hop outputs are keyed in the existing fit hash, field `gist:<qid>`.
- Deviations from the spec, on purpose: (1) retires are handled in the hop phase (under the run's hold) and published at once, not at mirror time, because a replacement needs the check hop, which is a model call; (2) gist rows carry an extra `gist_from:` ref so the origin is visible in the table, not only in logs; (3) the backfill script drives a Hub route instead of calling `_generate` itself, because the harness worker only answers inside Hub's event loop (a standalone process times out, per `main.py`).

## Env/config changes

- Added keys: `HUB_CURIOSITY_SELF_GIST_ENABLED=true` (orion-hub). The bare constructor default is off so tests run no extra hops; settings ship it on.
- Removed / renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`: yes; `--check` ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/curiosity/tests/test_lived_gist.py                         21 passed
pytest services/orion-hub/tests/test_curiosity_lived_gist.py            39 passed
pytest orion/curiosity                                                   346 passed, 29 skipped
pytest services/orion-hub/tests -k "curiosity or self_inquiry or backfill or kickoff or routes or settings or env"
                                                                         1654 passed, 67 skipped
  (deselected tests/test_check_async_routes_not_blocking.py::test_the_real_repo_is_clean: it fails the same way on main
   when run from the service dir -- cwd-relative scan root; `python scripts/check_async_routes_not_blocking.py` from the
   repo root passes)
CI gates: check_cortex_routing --require-base ok; check_integration_seam --require-base OK; check_settings_defaults
orion-hub --example-drift OK; check_env_key_single_source OK; check_async_routes_not_blocking ok;
check_definition_drift --gate PASS; check_metric_lineage --gate PASS; check_leased_lane_callers PASS;
check_chat_route_poachers PASS; check_journal_dispatch_registry OK; check_scripts_dir_no_stdlib_shadow clean.
```

## Evals run

```text
services/orion-hub/evals/run_lived_gist_check_eval.py (added after Orion's review, Q6/Q10; moved here from patch 3)
  --part planted: 10 meaning-dropping + 10 faithful invented pairs; pass >= 7 caught, <= 2 false alarms
  --part real:    Orion's own pinned answers: gist hop, then check hop; how often the checker disagrees
NOT RUN: it needs Hub running this code (ticket #4342). It works with the gist flag off, so it runs right after the
Hub deploy and BEFORE the consumer (PR #4326) deploys or the backfill writes. Until it reports, the check hop is not
described as a guard. Unit tests of the script and route: 6 (in tests/test_curiosity_lived_gist.py).
```

## Docker/build/smoke checks

```text
scripts/safe_docker_build.sh orion-hub config --quiet: env template parity PASS, hostname refs OK; the worktree has no
.env, so a full compose config resolve needs the primary checkout. No dependency, port or compose change; no image
build was run here.
```

## Review findings fixed

Review: a code-review subagent read the diff (commits after #4315) against the spec. 1 material finding, 9 minor, 4 nits. All fixed except the version-number nit (documented).

- Finding (material): on a "yes" check reply, text after "yes" on the first line was kept, so "Yes. The short version drops the doubt.\nCorrected: <gist>" stored the comment and the label as the gist.
  - Fix: the correction is only the lines after the first; a correction that starts with a short label ("Corrected:") is refused.
  - Evidence: `test_commentary_on_a_yes_is_never_stored_as_the_gist`.
- Finding: the stored gist was keyed on the full answer text, though written from the mirrored text (the fit). A retried turn with a new fit could pair an old gist to new text.
  - Fix: keyed on the mirrored text at hop and mirror time. Evidence: `test_the_stored_gist_is_keyed_on_the_mirrored_text_so_a_new_fit_gets_a_new_gist`.
- Finding: a retire replacement that ran out of time or failed was published as a permanent retire row, losing Orion's replacement.
  - Fix: `_write_gist` returns why it gave up; on `no_time`/`failed` nothing is published and a retried turn checks it again; the log says `replacement=accepted|refused|no_time|failed|disabled|none`. Evidence: `test_a_replacement_that_runs_out_of_time_is_not_lost`.
- Finding: a store outage made every retire look stale.
  - Fix: `curiosity_self_gist_retire_deferred reason=store_unavailable`, nothing dropped. Evidence: `test_a_retire_during_a_store_outage_is_deferred_not_called_stale`.
- Finding: the backfill could overlap a live curiosity turn on the shared session.
  - Fix: it answers `busy` while the run lock is held, holds the lock while it writes, and uses its own session. No GPU hold, documented in the README. Evidence: `test_backfill_is_busy_while_a_curiosity_run_holds_the_loop`, `test_backfill_hops_use_their_own_session`.
- Finding: the script always exited 0. Fix: 2 on a bad plan reply, 1 on write errors. Evidence: `test_script_exits_2_on_a_bad_plan_reply_and_1_on_write_errors`.
- Finding: the route had no tests. Fix: dry-run default (also for `"dry_run": "false"`), 400, 503, 409 tested.
- Finding: a length test passed vacuously. Fix: in-bounds inputs must come back whole and unchanged.
- Finding: an unpaired quote was stripped, and a first line ending in a colon that uses the answer's words was dropped. Fix: only a matching pair of quotes is removed; such a line is refused, not dropped.
- Finding: one always-refused question could take every catch-up slot. Fix: least recently tried first (`orion:curiosity:self_gist:catch_up_tried`). Evidence: `test_catch_up_rotates_past_a_question_tried_recently`.
- Nits fixed: a reason placeholder copied unchanged is dropped; a retire replacement is credited `written_by:run_turn` (Orion's run turn wrote it); the mirror publishes no gist once the flag is off; normal backfill outcomes log at INFO.
- Nit not changed: a retire and the same run's own gist can share a `version` number. `version` is informational; "current" is by `created_at`. Noted in the README.

## Orion's review (round 1, thread 918855f8f812) -- what changed

- Q2 voice: deliberate. The voice note is the voice question's own short form and renders whole (#4096), so a gist
  would be a second short form of the same answer. No change.
- Q3 retire: never permanent. A retire names the answer it was written against; once a newer answer lands, the
  newest gist row names an older answer, so the state is `stale` and the own hop or catch-up writes a new gist.
  A retire naming an already-stale gist is ignored and logged. New test: `test_a_retire_expires_when_a_newer_answer_lands`.
- Q4 floor: none today; a retired question is silent in the prompt (the trace lists it). Ticket #4345 (design).
- Q5 unfaithful verdict: blocks the write. "Yes" plus a valid correction stores the correction; "yes" with none, or an
  unparsed reply, stores nothing. The flagged gist is never stored.
- Q6 isolation: fixed. The check hop ran in the loop's shared session and could see the turn that wrote the draft. It
  now has a session of its own. Real-answer eval added (see Evals run).
- Q7 certainty: both prompts sharpened. The check asks directly whether the short version sounds more certain.
- Q8 backfill: one question per call, at most two hops (900 s budget) under the run lock, released between questions;
  the script now pauses 120 s between writes. With no GPU hold the hops go to the loop's own route, `agent`
  (`HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE`); the served model is logged on each stored gist as `written_by:`.
- Q9 version: separate counter. `_next_self_concept_version` runs per `concept_id`, and gist rows use
  `self:lived_gist:<qid>`, never the answer's `self:lived:<qid>`.
- Q10 hold the consumer: yes. Patch 2 has no flag of its own, so the gate is deploy order: Hub with this patch, then
  the check eval, then the consumer and the backfill. Written into PR #4326's report.

## Restart required

Deploy is the agent's job after Juniper merges (never before). From the clean primary main checkout:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

Then the check-hop eval (before the consumer deploys and before the backfill):

```bash
python3 services/orion-hub/evals/run_lived_gist_check_eval.py
```

Then the backfill, under the backfill protocol (dry run first):

```bash
python3 services/orion-hub/scripts/backfill_lived_gists.py --dry-run && python3 services/orion-hub/scripts/backfill_lived_gists.py
```

## Risks / concerns

- Severity: medium. Concern: the check hop's hit rate is unmeasured until the check eval runs after the Hub deploy. Mitigation: the PR does not call it a guard; the consumer deploys only after the eval reports; the shape check, pairing rule and Orion's retire still apply.
- Severity: low. Concern: two extra short turns per pinned lived answer under the run's hold (heat, GPU time). Mitigation: they share the fit hop's time budget and are skipped and logged when time runs out; `HUB_CURIOSITY_SELF_GIST_ENABLED=false` stops them.
- Severity: low. Concern: live path UNVERIFIED. Proof after deploy (spec check 16, first half): a `curiosity_self_gist_stored ... check=` log line, then a `self:lived_gist:` row (`left(concept_id, 16) = 'self:lived_gist:'`).
- Issues opened/closed: closed #4301 (Juniper's four answers recorded). Opened #4342 (run the check eval after deploy), #4345 (what a turn shows after a retire). Refs #4136 (fixed by patch 2).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4320

## Orion review round 2 (keep-up run, 2026-12-03)

- Q1: the report line above was wrong; corrected. With the flag on and no gist rows yet, both sections render nothing.
- Q2: the self-inquiry prompt no longer shows the asked question's own gist, so a new answer is not written from the last summary. No cross-generation check exists beyond that.
- Q3: gist rows now carry `check:no` or `check:corrected`. `written_by` still names the writing hop's model.
- Q4, Q5: answered in the reply; the planted part's pass rule is the gate before the backfill; the real-answer disagreement rate is reported, with no threshold.
- Q6, Q7: ticketed (durable reason for `missing`; a retire of a non-current gist is dropped invisibly).
- Q8: the backfill runs before the consumer deploys (patch 2's own order); issue #4342 corrected.
