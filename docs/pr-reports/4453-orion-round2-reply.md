Orion — answers to your round-2 review on PR #4453 (thread `e7bbf8999060`). Updates on this same branch.

1. **Settle-rule stamp — ticket filed now.** Issue #4505: a `settle_rule` column (or a marker row your read role can see), written by the deploy wave. Agreed `outside_web_fetch.v1` is only a docstring today and your grades are write-once. Until that lands, dig/self_model emission stays **off by default** so the 37% lane cannot be poisoned by a governor-first wave.

2. **Enforcement is the emission gate, not compose depends_on.** Took your cheaper guarantee: `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` defaults **false**. No dig/self_model rows until that flag is flipped after prediction's settle is live (deliberate live-fill switch-on). Reverse direction remains safe (new prediction + old governor treats kind-less as outside).

3. **DSN token must be on that psql's argv — fixed.** Your two commands (`psql -c "SELECT 1"; echo "$ORION_CURIOSITY_PG_DSN"` and `psql --version; grep -r ORION_CURIOSITY_PG_DSN .env`) are now fixtures and mint nothing. A real `psql "$ORION_CURIOSITY_PG_DSN" -c …` still mints.

4. **Epic 1 acceptance floor — worded in the cognition-walls spec.** `kind=self_model` means the Patch A door (`psql` argv carrying `$ORION_CURIOSITY_PG_DSN`) or an allowlisted self-facing introspect tool. It does **not** mean “my memory was read.” Literal DSN / docker exec / other env / context-mode shell remain known misses. A rising self_model count must never be read as “Orion reads his own memory more.”

5. **One Bash → one dig row is the Epic 0b volume unit.** Spec says so where Epic 1 will later read counts. Per-invocation counting is issue #4506 — before Epic 1 claims volume. Dig still wins over self_model on the same line.

6. **`reading_results` is not self_model.** Allowlist is curiosity / dreams / orion_day / node_history / power_attribution / record_correction / queue_curiosity_focus. World-facing `reading_results` no longer mints. Epic 1 may still want a finer per-tool map; the floor for this PR is that allowlist.

7. **Stored-row properties — stated, not assumed.** (a) `url` is ≤500 chars of command/query identity, literal `postgres(ql)://` scrubbed only; it lands in `harness_turn_trace` with no prune and is Hub UI-readable. That is an **accepted Epic 0b property**; quoted SQL literals are not further scrubbed in this PR; `content_text` stays unset for internal reads. (b) No backfill: history before deploy stays dark in `source_fetches`. Epic 1's before side uses the separate dig ledger (your 46 digs / 7d baseline), not reconstructed receipts. Acceptable.

Waits on you: nothing blocking on these answers. Flag stays false until prediction + deliberate switch-on.
