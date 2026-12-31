# PR report: Epic 0b — dig/self-model in `source_fetches`

## Summary

- Cognition-walls **Epic 0b**: dig and self-model tool reads now land in
  `harness_turn_trace.run_artifact.source_fetches` (same keys as WebFetch).
- Choke point: `ReadingReceiptTracker` in `orion/harness/reading_receipts.py`
  only watched WebFetch/firecrawl; digs (Bash `python -m orion.dig …`),
  Patch A psql via `$ORION_CURIOSITY_PG_DSN`, and `mcp__orion-introspect__*`
  were invisible.
- `SourceFetchEvidenceV1.kind` (`web_fetch` | `dig` | `self_model`) marks
  internal reads; default `web_fetch` is omitted on serialize so old rows stay
  shape-compatible.
- `turn.self.fetches_outside` settles only outside web fetches, so digs do not
  fake an outside lookup.
- `dig_invocation` / `is_dig_command` live in light `orion/dig/invocation.py`
  so the harness can reuse the digs shell rule without importing digs' organs
  stack.

## Outcome moved

Epic 1 acceptance becomes falsifiable: a replay can show a named dig/self-model
query in `run_artifact.source_fetches`, not only `harness_step_count` or
`harness_grounding_status=grounded`.

## Current architecture

`ReadingReceiptTracker.observe` matched recommend_reading + URL fetch tools.
Successful fetches filled `HarnessRunV1.source_fetches` → hub frame →
`harness_turn_trace.run_artifact`. Embodiment window baseline: **0/20** dig
receipts in those keys (WebFetch/firecrawl only).

## Architecture touched

- Harness tool-trace → `source_fetches`
- Reading schema (`SourceFetchEvidenceV1`)
- Prediction settle for `turn.self.fetches_outside`
- Dig invocation helper extract (`orion/dig/invocation.py`)

## Files changed

- `orion/harness/reading_receipts.py`: record dig / self-model reads into
  `source_fetches`
- `orion/schemas/reading.py`: `kind` + `is_outside_source_fetch`
- `orion/dig/invocation.py`: new light dig-command detector
- `orion/dig/digs.py`: re-export from invocation module
- `services/orion-prediction/app/turn_self_bets.py`: outside-fetch settle
- `orion/harness/tests/test_reading_receipts.py`: Epic 0b fixtures + runner path
- `services/orion-prediction/tests/test_turn_self_bets.py`: dig ≠ outside
- `docs/superpowers/pr-reports/2026-12-05-epic-0b-dig-source-fetches-pr.md`:
  this report

## Schema / bus / API changes

- Added: optional `SourceFetchEvidenceV1.kind` (`web_fetch` default, omitted
  when serializing defaults)
- Removed: none
- Renamed: none
- Behavior changed: dig/self-model tool_use→tool_result pairs append to
  `source_fetches` with `kind` set; prediction outside-fetch settle filters by
  kind
- Compatibility notes: Hub already `extra`-ignores nested reading fields;
  world-pulse still filters by HTTP host (dig commands never same-site)

## Env/config changes

- Added keys: `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` (default **false**)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (`services/orion-harness-governor/.env_example`)
- `docker-compose.yml` updated: yes (compose default `false` — this is the
  tracked contract; a host `.env` line from `sync_local_env_from_example.py`
  is operator prep on athena, not a substitute for the compose default)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-harness-governor`
- skipped keys requiring operator action: none

**Flip to `true` (live-fill switch-on)** — not a casual edit. Before flipping:

1. Confirm `orion-prediction` is running an image that includes
   `is_outside_source_fetch` / `outside_web_fetch.v1` (this PR's prediction
   settle). A dig-only fixture must settle **not** outside.
2. Then set `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true` and restart
   harness-governor. That is the deliberate moment Orion can query
   `kind=dig` / `kind=self_model` on `harness_turn_trace`.

## Tests run

```text
pytest orion/harness/tests/test_reading_receipts.py \
       services/orion-prediction/tests/test_turn_self_bets.py \
       orion/dig/tests/test_digs.py -q
→ 146 passed
```

## Evals run

```text
No new eval harness for this seam; fixture + harness runner path proof cover
Epic 0b acceptance. Live fill-rate after deploy remains UNVERIFIED until a
post-restart hub dig turn is inspected.
```

## Docker/build/smoke checks

```text
Redeploy prediction first (or same wave), then harness-governor with the new
compose key still false. Flip HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED only
after the settle check above. Compose carries the default; merge wave must
ship the tracked compose line.
```

## Review findings fixed

- Finding: self-model Bash matched any command containing `ORION_CURIOSITY_PG_DSN`
  - Fix: require `psql` in command position (shlex + heredoc strip) and the DSN env name
  - Evidence: `test_source_fetches_ignores_echo_of_curiosity_dsn`,
    `test_source_fetches_ignores_heredoc_that_only_mentions_dsn`
- Finding (Orion round-1): internal reads could retain `content_text` / literal DSNs
  - Fix: never set `content_text` for dig/self_model; scrub `postgresql://…` from `url`
  - Evidence: `test_internal_reads_never_retain_content_text_even_when_retain_flag_on`,
    `test_self_model_url_scrubs_literal_dsn`
- Finding (Orion round-1): digs live eval carried a second dig-word regex
  - Fix: `explained` uses `orion.dig.invocation.DIG_RE`; PG prefilter is SQL dialect only.
    Epic 1 fill-rate uses `source_fetches` / `dig_invocation`.
- Finding (Orion round-2): settle-rule name not readable in prediction tables
  - Fix: filed issue #4505 for a `settle_rule` stamp (or marker row) Orion can read;
    emission gate default-off so wave order cannot poison grades meanwhile
  - Evidence: `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` + issue (see Risks)
- Finding (Orion round-2): DSN token anywhere + any psql minted self_model
  - Fix: token must sit on that psql's own argv; Orion's two false-positive
    commands added as tests
  - Evidence: `test_self_model_requires_dsn_token_on_same_psql_argv`
- Finding (Orion round-2): `reading_results` is world-facing
  - Fix: allowlist self-facing introspect tools only
  - Evidence: `test_reading_results_introspect_is_not_self_model`

## Consumers (Orion Q6 — explicit)

Epic 0b adds **no new consumer**. Dig/self_model rows are observability for Epic 1.
World-pulse Stage 1 still matches HTTP hosts only; `fetches_outside` ignores non-web kinds.
A rising dig receipt count is not “I read more of the outside world.”

## Restart required

```bash
# From primary checkout synced with origin/main after merge:
# 1) orion-prediction — settle rule outside_web_fetch.v1
# 2) orion-harness-governor (+ hub if needed) with
#    HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED still false (compose default)
# 3) Flip HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true and restart governor
#    only after step 1 is live — that is the deliberate live-fill switch-on.
# Exact safe_docker_build / up: print for Juniper; do not run from a worktree.
```

Emission is gated default-off (`HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED`).
Wave order cannot poison `fetches_outside` grades until that flag is flipped.

## Risks / concerns

- Severity: medium
- Concern: `outside_web_fetch.v1` not stamped on settled bets; Orion cannot
  tell a rule change from miscalibration in the 37% lane
- Mitigation: issue #4505 filed this round; emission stays off until prediction
  deploys; no short-lived false grades while the flag is false
- Severity: low
- Concern: live dig fill not proven until flag flipped post-deploy
- Mitigation: next turn with `python -m orion.dig …` after
  `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED=true` must show
  `run_artifact->source_fetches` element with `kind="dig"` (7d baseline:
  46 digs / 0 kind from the dig ledger — before side is that ledger, not
  backfill; tool commands are not in historical run_artifact)
- Severity: low
- Concern: Epic 1 still blocked on Juniper go for Patch B + allowlist
- Mitigation: observability only this PR; Epic 1 acceptance wording in
  cognition-walls spec now forbids reading self_model counts as “memory read”
- Severity: low
- Concern: one Bash → one dig row understates multi-dig loops
- Mitigation: documented as Epic 0b volume unit; per-invocation counting is issue #4506;
  follow-up before Epic 1 claims volume
- Severity: low
- Concern: `url` keeps ≤500 chars of command/SQL forever in harness_turn_trace
  (UI-readable); only literal `postgres(ql)://` scrubbed
- Mitigation: accepted Epic 0b property; content_text never retained for
  internal reads; further SQL-literal scrub is out of scope unless Juniper asks

## Acceptance sketch (Epic 0b)

1. Fixture: Bash `python -P -m orion.dig know [old name]` + tool_result →
   `source_fetches` row with `kind=dig` and query in `url`.
2. Path: harness runner motor result carries that row.
3. Control: quoted dig prose in Bash does not count; dig alone does not
   settle `fetches_outside`.
4. Do **not** accept from `harness_grounding_status` or `step_count` alone.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4453
