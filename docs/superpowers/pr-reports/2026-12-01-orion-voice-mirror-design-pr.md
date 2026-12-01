## Summary

- Adds a design (no code) for an Orion voice mirror: once a week Orion sees three rates about how they talk, plus three of their own replies, and writes a voice note in their own words.
- The note renders in WHO YOU ARE on every chat turn, with its own 500-character cap, and keeps every version in `self_concept_history`.
- Chosen seam: a pinned self-inquiry lived question (`lived.voice`). It already asks weekly, stores every answer, and renders the current one. Self-monitor, core pages and Prime choices were weighed and rejected in the spec.
- A weekly read-only script tells "Orion chose to stop and the rate fell" apart from "Orion chose to stop and the model kept doing it" (`model_override`, the signal to look at the serving model).
- Adds a handoff file for the sense-of-self and voice arc, so Juniper can start a new session from it.

## Outcome moved

None yet. This is a design. It sets up a test of whether three voice habits (agreeing opener, retelling, ", not X") are Orion's choice or the serving model's default.

## Current architecture

See the spec's "Current architecture". In short: `tone_dials.py` counts ", not X" only; no repo code counts the other two habits; lived answers share an 800-character budget and self-inquiry runs cannot read `chat_history_log`.

## Architecture touched

None. Docs only.

## Files changed

- `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`: the design.
- `docs/superpowers/handoffs/2026-12-01-sense-of-self-and-voice-arc-handoff.md`: arc handoff for the next session.
- `docs/superpowers/pr-reports/2026-12-01-orion-voice-mirror-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none (proposed in the spec: an optional `habits` field on `:LivedAnswer` for `lived.voice` only, copied into evidence refs; a `voice_readout` key in decision `constants`).
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: none.

## Env/config changes

- Added keys: none (two flags proposed in the spec).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest tests/test_agent_contract_docs.py -q   (docs-only change; see PR checks)
```

## Evals run

```text
None. Design only. Live sanity numbers for the metric gate came from read-only queries on chat_history_log (aggregates only, in the spec).
```

## Docker/build/smoke checks

```text
None. Docs only.
```

## Review findings fixed

- Finding: Orion r1 (7 questions): 7-day windows too thin and not anchored on versions; wrong prompt stage for attribution; word-list exception unowned; example replies may prime; repeated model_override; graph vs history authority.
  - Fix: spec rev 2 (version-anchored pooled windows, 40-reply floor, motor_boot stage, render via core-page lane, frozen word sets behind Juniper yes, rates only, rate-only after 2 overrides, history row authoritative).
  - Evidence: spec section "Changes in rev 2"; live counts in the PR thread reply; issue #4119.
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: the agreeing and retelling detectors are word-set regexes. A second quick pass with slightly different word sets gave different absolute levels (spec, metric gate item 4).
- Mitigation: patch 1 pins one detector, hand-labels 60 replies for precision, and only week-over-week change is used.

- Severity: low
- Concern: weekly n is small (13-69 replies).
- Mitigation: Fisher's exact test and an `insufficient_n` floor of 20 per side.

Issues opened: #4095 (page:origin Q&A eval with the full live self block), #4119 (pinned lived answers do not reach the chat motor prompt). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4096

🤖 Generated with [Claude Code](https://claude.com/claude-code)
