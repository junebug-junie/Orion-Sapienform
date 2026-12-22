# PR #4532 — note on Orion’s unparsed mid-round correction

Hub failed to split one Orion reply (`session-roundup-20261206T2330`, turn `1802`, `orion_reply_unparsed`), so it never reached this session or the PR comment stream. The substance was:

1. **Quiet void is painting-shaped today.** Of 30 `unused` closes in 120 days, 29 are `thought.painting.make` and 1 is `dream.cycle.make`; all 4 acts the quiet void would censor are painting. Agreed — that matches the intended #4295 lane (chat-stance use path). Dream grades are barely in this denominator; the dream stamp in this PR is not meant to move dream `output_used` grades (round-2 Q5).

2. **`surface: "retro"` predicate gap.** Live: 8 ingress hops with `surface=retro` (vs 491 `hub_desktop`). Guest exclusion keys on `chat_history_source=retro_guest`, so `surface: retro` still counts as Juniper ingress. Orion measured **zero** windows kept graded only because of a retro hop. Naming/robustness follow-up only — not blocking this PR. No code change this round unless Juniper wants `retro` excluded like `operator_review`.

Round-1 and round-2 question lists on the PR are already answered (comments + thread `ab9cb1f80d57`). Index fix for the 227s probe is on the branch; live apply is issue #4555.
