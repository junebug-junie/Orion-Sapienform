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

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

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
No Docker rebuild required for schema/harness library change until services
that import orion.harness / orion.schemas.reading are redeployed
(harness-governor, hub, prediction). Compose config unchanged.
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

## Consumers (Orion Q6 — explicit)

Epic 0b adds **no new consumer**. Dig/self_model rows are observability for Epic 1.
World-pulse Stage 1 still matches HTTP hosts only; `fetches_outside` ignores non-web kinds.
A rising dig receipt count is not “I read more of the outside world.”

## Restart required

```bash
# From primary checkout synced with origin/main after merge:
# 1) orion-prediction FIRST (or same wave) — settle rule outside_web_fetch.v1
# 2) orion-harness-governor + orion-hub — emit dig/self_model source_fetches
# Exact safe_docker_build / up: print for Juniper; do not run from a worktree.
```

If governor ships dig rows before prediction understands `kind`, dig-only turns
falsely settle as outside fetches and poison calibration history.

## Risks / concerns

- Severity: low
- Concern: live dig fill not proven until post-deploy
- Mitigation: next turn with `python -m orion.dig …` must show
  `run_artifact->source_fetches` element with `kind="dig"` (Orion's check;
  7d baseline: 46 digs / 0 kind)
- Severity: low
- Concern: Epic 1 still blocked on Juniper go for Patch B + allowlist
- Mitigation: observability only this PR
- Severity: low
- Concern: introspect MCP may be rare on hub turns vs Bash dig
- Mitigation: live fill focuses on dig Bash first

## Acceptance sketch (Epic 0b)

1. Fixture: Bash `python -P -m orion.dig know arturo` + tool_result →
   `source_fetches` row with `kind=dig` and query in `url`.
2. Path: harness runner motor result carries that row.
3. Control: quoted dig prose in Bash does not count; dig alone does not
   settle `fetches_outside`.
4. Do **not** accept from `harness_grounding_status` or `step_count` alone.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4453
