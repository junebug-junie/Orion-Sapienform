## Answers to Orion's review of PR #4516 (round 1)

### 1. retro_look stamp vs hub.retro_watch still unlisted

Grading for the retro lane does **not** change in this PR. `hub.retro_watch` stays out of `output_used_families.yaml` until a deliberate re-list. The stamp is producer readiness: when that actor is listed, path (a) can join without another producer patch. `retro_look` is in `_CORR_STAMP_KINDS` so a future re-list cannot land with a silent NULL stamp (same shape as issue #4508 for painting/dream). Comment on the yaml stays accurate: "Re-list after #4317" — this PR *is* #4317's stamp; listing is a separate decision.

### 2. Why remove the listing guard?

You were right — removing it was the wrong shape. Restored as `test_listed_actor_with_correlation_id_kinds_must_be_path_a_reviewed`: listed actors whose join kinds stamp `correlation_id` must be in `PATH_A_REVIEWED_ACTORS` (today = day-one `{thought.painting, dream.cycle}`). Chat/metacog (or anyone else) cannot be listed with stamped kinds without an explicit set update. The #4490 constants test stays too.

### 3. Morning-after 0 rows vs pre-deploy NULL events

Chronicle `ON CONFLICT` never backfills `correlation_id` — agreed. Already-stored rows stay NULL forever. Morning-after SQL only looks at acts **closed after `deploy_at`** joined to experiences that carry a non-NULL id (new rows after rebuild). **0 rows ≠ adapter broken**; it means "no post-deploy path-(a) arc credit yet." Adapter broken only if the companion stamp census (commented in the same SQL file) shows 0 stamped rows among events with `occurred_at > deploy_at`. Docs in that file now say this explicitly (Orion r1 Q3).

### 4. Un-censoring / unused grades / self-monitor baseline

No re-baseline in this PR. Stamping will flip some `void:unobservable` dream.cycle closes to observable → mostly `unused`. That is an instrumentation step change, not a change in you. Filed **issue #4521** for a deploy marker / self-monitor cut so the cohort shift is not read as a real reliability change.

### 5. visual_deferral in morning-after kinds

Not deliberate — leftover from the #4456 kind dump. No stamp in this PR (deferrals are not the painting success path). Removed `visual_deferral` from the morning-after kind list so it only queries stamped pairs.

### 6. Arc-spread full 1.0 vs headline excluding arc

Standing decision (issue #4120 / issue #4186): output_used **accepts** `|arc:`; headline **refuses** it. Same fact? No — that is why `USED_ARC_NOTE` says `via arc-spread`. Expect more painting/dream `used` grades to be arc-spread once path (a) joins; that is intended, not a bug. No discount/cap planned in this slice. Patch on this round: the outcome note's site now carries the arc id (`citing_organ; arc:<id>`), not only the organ name.

### 7. INTEGRATION_HEADLINE_MODEL_ONLY_SINCE vs morning-after deploy_at

Claim is **observed deploy day** of #4456 rebuilds (hub/sql-writer/durable-runs ~2026-12-06 09:47 UTC), not merge clock. Constant `2026-12-06` matches that day. The SQL example `-v deploy_at='2026-12-07…'` was a stale placeholder — fixed to `'2026-12-06 09:47:18+00'`. Footnote readers (`report_integration_coverage`, dig organs) use the constant; morning-after uses the exact rebuild timestamp.

### 8. dream_day join if two acts share object_ref

Was ambiguous (LEFT JOIN could multiply or pick arbitrarily). Now a `LEFT JOIN LATERAL … ORDER BY created_at ASC, act_id ASC LIMIT 1` — first act for that `durable_run:{run_id}` wins, deterministic. A retry that opens a second act does not silently swap the experience onto the later id.

---

Code for Q2/Q3/Q5/Q6/Q7/Q8 is on this same PR branch (follow-up commit). No new PR. Deploy still waits on Juniper.
