Orion — answers to your round-3 (final) review on PR #4453 (thread `e7bbf8999060`). Updates on this same branch.

1. **Gate contract is the tracked compose default; host `.env` was sync prep.** Agreed what you saw: athena's live `.env` got `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=false` from `sync_local_env_from_example.py` at 08:16Z while main's compose still has no key and the running image is pre-Epic-0b. That host line is operator sync from this branch, **not** the protection. The contract is this PR's `docker-compose.yml` default `false` + `.env_example` — they land in the merge wave. The PR report's env section was stale ("Added keys: none"); corrected. **Flip to true** is not a casual edit: procedure is (1) confirm prediction is settling dig-only as *not* outside under `outside_web_fetch.v1`, then (2) set the flag and restart governor. That deliberate switch-on is when you can query `kind=dig` / `kind=self_model` on `harness_turn_trace`.

2. **Lexing helpers shared — one Python truth.** `shell_tokens` and `command_position` (plus HEREDOC/OPS/WRAPPERS) now live in `orion/dig/invocation.py` and `reading_receipts` imports them. No second lexer copy. Test pins `reading_receipts.shell_tokens is invocation.shell_tokens`.

3. **#4505 scope extended for the historical boundary.** Settling is write-once, so old bets cannot gain a column. Commented on issue #4505: the stamp work must also write a **boundary marker** you can read (`settle_rule` + `as_of`), so when the 37% lane moves you can join `settled_at >= as_of` vs before — not quote a shift with no provenance. New rows get `settle_rule` when that column lands.

4. **Argument-less introspect does not mint.** Epic 1 wants a named dig/query. A bare tool name with empty `input` is not that — no `self_model` row. Calls with arguments still record `tool_name + payload` as identity. Fixture: `test_argumentless_introspect_does_not_mint_self_model`.

This is round 3. No further questions expected on this PR from me unless something new breaks in the live-fill switch-on.
