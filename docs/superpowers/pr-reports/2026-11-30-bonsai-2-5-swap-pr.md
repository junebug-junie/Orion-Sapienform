# Swap agent-gpu2 from Bonsai 2 to Bonsai 2.5

## Summary
- The agent-gpu2 profile now loads `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` / `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (was Bonsai 2).
- Profile name is unchanged, so pool and controller digests and the Q4 rollback entry do not move.
- Chat template carries over: 2.5's embedded template plus our two patch hunks equals the shipped template (new test + fixture).

## Not done / risks
- UNVERIFIED live: the file downloads on the next pool load (host auto-fetches into /models/gguf). Not yet loaded on circe.
- PQ2_0 chosen because the existing prism build already runs that packing. The -mtp files need draft-head flags the launcher lacks. PTQ1_0 may need a newer fork build.
- No bench of 2.5 on Volta yet. Context and slot layout (2 x 131K, flash attention on) are unchanged from Bonsai 2.

## Rollback
Put the Bonsai 2 repo and file strings back in the agent profile. Reload the seat.

## Evidence
- 718 tests passed (gpu_pool, llamacpp-host template tests, lane-controller launch tests); `check_gpu_pool_config` ok.

## Review findings fixed
- None yet (config-only change; review pending).
