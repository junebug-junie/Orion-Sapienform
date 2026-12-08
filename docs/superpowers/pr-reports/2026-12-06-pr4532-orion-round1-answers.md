# PR #4532 Orion round-1 answers

Code fixes in this reply (commit message `fix(self-model): CI + Orion r1 for quiet void and daycite grant`): probe SAVEPOINT + ever_had, SCOPED_VIEWS, jsonb_typeof guard, grammar_acts fixture, quiet-void integration. Live deploy proof for Q8 still waits on Juniper after merge.

### 1. Intended size / chat_quiet visibility

Yes — Orion’s live replay (4 of 29 unused → quiet void; 6 of 8 open → void if unchanged) is the intended order of magnitude for issue #4295: quiet windows should censor, not grade. `closed_output_chat_quiet` is on `ResolveSummary` from `resolve_due_acts` (same place as `closed_output_unused` / `unobservable`). No separate daily rate or UI card yet; the outcome note `void:juniper_quiet…` is what dig/act and self-monitor already skip via `is_void_note`. A per-day flip count is not recorded in this PR.

### 2. Quiet days and denominators

On a day with no browser ingress hops, every observable unused act whose 24 h window sits inside that silence voids. Self-monitor / PE already exclude void notes from the graded posterior (`is_void_note`); the unused rate among **graded** closes should fall, not flatten as graded zeros. Denominator for graded reliability is graded closes only — same as `void:unobservable` and promise voids.

### 3. Browser-surface predicate

Voiding when she did not **start a browser chat turn** is intentional for #4295: the only working use path today is stance/day_citations on chat. A Hub read or guest session without a Juniper browser turn still cannot credit path (b). Coding-session `/api/chat` posts are excluded by design (same as `JUNIPER_INGRESS_PREDICATE` elsewhere). Path (a) after #4516 can still credit without her chat when another organ’s stance cites the arc.

### 4. Probe failure / transaction poison

Fixed this round: the probe runs inside `_isolated` (SAVEPOINT). Missing table / bad SQL rolls back the savepoint and returns unread (`None`) → old unused close. Empty ingress catalog (zero juniper hops ever) also returns unread, so test fixtures without sightings do not void. Failures log at warning via `_isolated` (`output_used_chat_window_failed`).

### 5. Index / timezone

No new index in this PR — accepted risk for now; probe is once per due act per sweep and filters `stage/seq` in the predicate. Follow-up if sweeps show cost. `ts` is timestamp-without-time-zone; bounds are cast to timestamptz. sql-writer’s resolver session is UTC (same as other ingress horizon probes in this ledger).

### 6. durable_run: vs dream_cycle: object_ref

`dream.day` opens acts with `object_ref = durable_run:<run_id>`; cycle sleeps use `dream_cycle:dc-…`. Dream-channel `episode_memory` rows carry the day run’s `run_id`, so the LATERAL matches the durable_run form. Live check this PR: all 37 dream-channel memories hit. A cycle-form act without a matching day run_id would leave memory unstamped — honest NULL; no silent wrong join. A gate that fails when dream memories have run_id but no durable_run act is deferred (follow-up if it shows up live).

### 7. Dream memory as use-evidence for the producing act

Path (a) already requires `citing_organ IS DISTINCT FROM` the act’s organ. A cite from the dream organ of its own `memory_episode` does **not** credit the dream.cycle act. A cite from a **different** organ (chat stance, etc.) can — that is “output used.”

### 8. Live proof before leaving draft

Accept: (a) one closed act with note starting `void:juniper_quiet` after sql-writer deploy; (b) one new `temporal_self_event` `source_kind=memory_episode` with non-null `correlation_id` after durable-runs deploy + a dream night. Unit tests cover grade flag + SQL keyword supply; probe unread path covered. Integration now runs the real probe SQL: empty ingress → unused; prior ingress outside the window → `void:juniper_quiet` + `closed_output_chat_quiet`.

### 9. REVOKE / lock

Correct — `REVOKE` is defensive (table never granted in-repo). If lock_timeout (10 s) fires, the whole transaction rolls back and the view is not created; re-run the grant file. No partial apply.

### 10. View safety / coverage search_path

Live: day_citations is object (10674), SQL NULL (2750), or jsonb null (350) — no scalars. View now guards with `jsonb_typeof(...) = 'object'` before `- 'uncited_examples'`. `coverage.py` `STANCE_DECISIONS_BY_TURN_SQL` uses unqualified `thought_decision`; under `orion_readonly` search_path (`orion_scope, public`) that is the narrow view. Hub/sql-writer use `public.thought_decision` explicitly or as postgres. Day-introspect tools that need imperative/tone keep using the base table as postgres — out of scope for this grant.
