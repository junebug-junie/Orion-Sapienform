## Summary

- Rewrote the root README from 1,096 lines (70 KB) to about 195 lines (10 KB).
- It opens with what Orion is and what we do not claim (no "sentient", no "level-N cognition").
- It lists the parts that run today, each with a plain description and the path where a reader can check it.
- It adds a short "How we keep it honest" section and a "What is rough" section.
- It drops stale content: retired substrate layers, retired surprise signals, the old reverie image chain, and an MIT badge with no LICENSE file behind it.

## Outcome moved

A new reader can learn what Orion is, what is unusual about it, and where to look, in about five minutes. Before, the README was 70 KB and described several mechanisms that were retired months ago.

## Current architecture

The old README mixed live, retired, and planned systems in 44 sections. Several sections described retired things as live (Layers 7-11, bus-synaptic surprise, the reverie narration chain).

## Architecture touched

Docs only. No service, contract, or config change.

## Files changed

- `README.md`: full rewrite.
- `docs/superpowers/pr-reports/2026-12-01-readme-revamp-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
git diff --check: clean
rg for tests that read the root README content: none found
```

## Evals run

```text
None. Docs-only change. The review below is a fact check of every claim against code and merged PRs.
```

## Docker/build/smoke checks

```text
Not applicable (docs only).
Hardware table checked live 2026-12-01: nvidia-smi -L on athena (P4, T10) and circe (3x V100 32GB, PG500-216).
Hecate was off (it runs on demand); its 2x V100-SXM2 comes from PR #3362 and config/gpu_pool.yaml.
```

## Review findings fixed

A subagent checked every claim against the code, config, and merged PRs.

- Finding: cabinet sensors listed sound; the cabinet board has no sound sensor.
  - Fix: name the cabinet, office, and closet boards together.
  - Evidence: `firmware/athena-cabinet-nano/README.md`, `firmware/pan-1-office-nano/README.md`.
- Finding: "six drives never fired" was wrong; only the autonomy drive was replayed over 84,511 ticks.
  - Fix: reworded to the one drive.
  - Evidence: `orion/sentience_striving_program/README.md`, PR #1156.
- Finding: promise grading runs in shadow.
  - Fix: said so.
  - Evidence: `scripts/report_promise_ledger.py`.
- Finding: GPU pool value ordering only reorders Orion's own background jobs; hunger is not tied to GPU waiting.
  - Fix: reworded both.
  - Evidence: `orion/gpu_pool/value_order.py`, `orion/prime/hunger.py`.
- Finding: the reverie image chain was retired in PR #3814; the nightly dream text mixed two jobs.
  - Fix: describe the seed-and-question daydream and the cited nightly dream.
  - Evidence: PR #3814, `orion/prime/day_dream.py`.
- Finding: wrong paths for daydreams and AI Town; "fenced off" overclaimed; Zelda/N64 overclaimed; "no gender" not confirmed in guess code.
  - Fix: added `services/orion-thought/` and `services/orion-ai-town/`; "separate"; "NES, SNES, some N64"; dropped the gender line.
- Reviewer finding rejected: "prediction forecasts only two temperatures." `services/orion-prediction/app/family_a_live.py` forecasts every body and room reading, and `PREDICTION_FAMILY_A_ENABLED=true`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the old README held detail some people may still want (service tables, stance inputs, bus law).
- Mitigation: it stays in git history; service READMEs and `docs/` hold the current detail.
- Concern: there is no LICENSE file, but the old README showed an MIT badge. The badge is removed. Juniper decides whether to add a real LICENSE.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4084

🤖 Generated with [Claude Code](https://claude.com/claude-code)
