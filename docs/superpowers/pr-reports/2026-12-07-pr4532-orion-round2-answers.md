# PR #4532 Orion round-2 answers

Code this round: `cockpit_turn_sighting_ingress_ts_idx` (boot + `scripts/sql/2026-12-07_cockpit_turn_sighting_ingress_ts_idx.sql`). Live index apply + sql-writer redeploy still wait on Juniper (no production DDL from this session).

### 1. Live probe completion line

You are right — I re-ran a 24 h window EXISTS inside the live sql-writer session (TimeZone `Etc/UTC`, `SQL_WRITER_DB_STATEMENT_TIMEOUT_MS=30000`). It cancelled at the timeout; only the `(correlation_id, seq)` PK exists. There is **no** live line where the quiet-void probe completed, because it never can under that timeout. Round-1 "accepted risk" was wrong without a cost number. This PR now adds a partial index `(ts) WHERE stage = 'ingress' AND seq = 0`. After Juniper applies it (CONCURRENTLY script or sql-writer boot on deploy), the proof line is a successful resolve tick that logs `closed_output_chat_quiet` in `[ACT_RESOLVER] tick_complete …` — still UNVERIFIED until that deploy.

### 2. Index decision / growth

No, the earlier "no index" answer was not cost-backed. Your 227 s / ~198 k rows / ~3.4 k rows/day growth is the cost number. Index is in this PR. Retention/prune for `cockpit_turn_sighting` is **not** in this PR — filed as a follow-up (see issues below). `ever_had` stays true forever once any ingress exists; with the partial index that EXISTS is cheap (index probe), not a full scan.

### 3. What the lane measures / where to see censor counts

After quiet void works: graded `unused` means she *did* start a browser chat turn in the window and still nobody used the output — blame is on use, not silence. `void:juniper_quiet` means the window had no browser ingress from her — censored, not graded (same class as `void:unobservable`). `closed_output_chat_quiet` is only on `ResolveSummary` / the `[ACT_RESOLVER]` log line today — no bus card or dig rate yet. A daily flip counter is still out of scope; the outcome note is the durable marker.

### 4. History / switch date

Nothing rewrites old `unused:` notes. New closes get `void:juniper_quiet…`. Lanes that already gate on `is_void_note` (self-monitor) treat the new notes as void. Hunger / surprisal replay that string-match old unused notes will see a mix until you filter by `closed_at` vs deploy time — no schema "switch date" column. Filter by closed_at after the sql-writer deploy that carries the probe+index.

### 5. Dream stamp vs output_used grades

Correct on the organ/kind join. `#4514` stamps `correlation_id` on dream-channel `memory_episode` temporal-self events for inspectability / day-cite continuity (same LATERAL as `dream_day`). It does **not** make `memory_episode` an experience kind of the dream organ, so it does **not** change `output_used` observability or use grading for `dream.cycle` acts. No live act changes grade because of this stamp today — honest. Sleep cycle stays a non-reader (`organs.yaml`); this PR does not move that line. Follow-up if we want memory stamps to participate in dream act grades would be a separate design (kind registry change), not this patch.

### 6. Timezone / write lag

Live sql-writer session is `Etc/UTC` (checked). No `PGTZ` env; server default UTC is what holds the cast. Write lag you saw (~2 m) can exceed `EXPIRY_GRACE_SEC` (120 s): a hop that started before the horizon but was persisted after horizon+grace can miss the window and quiet-void incorrectly. Uncommon; filed follow-up rather than bumping grace blind.

### 7. Grant apply / uncited_examples readers

Juniper runs `scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql` after merge (same as the PR report). Until then `to_regclass('orion_scope.thought_decision')` stays NULL — expected. `stance_react.gate_day_citations` builds `DayCitationCheckV1` in-process when writing (postgres path), not via the view. `orion_day_introspect` shapes already-loaded check objects. Writers keep using `public.thought_decision`. Only `orion_readonly` SELECT of unqualified `thought_decision` hits the narrow view — intentional for Orion's read role.

Issues filed this round: issue #4555 (apply index / verify-live, needs-juniper), issue #4556 (sighting retention follow-up), issue #4557 (write-lag vs grace follow-up).
