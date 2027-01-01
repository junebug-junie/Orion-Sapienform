## Why this exists

Night sleep still replays an alarm log, and every recent pair is declined. The Hub Dream tab shows that silence as `0 links`, then hides the tray, the failed day dreams, and the unreadable scorecard. This pull request writes the two designs for that gap. It does not build them.

## The broader arc

The dream arc is trying to make night recombine a lived day, then let waking test any claim. Sleep pressure, coincidence pairing, carry, the day dream, and the Hub operator tab already exist. This design is the next loop: lived tray, honest claim or decline, offer, and a page that shows last night as that loop. Specs: `docs/superpowers/specs/2026-12-25-night-ideation-loop-design.md` and `docs/superpowers/specs/2026-12-25-hub-dream-page-design.md`.

## What came before

- PR #3670 made the dream arm pair fragments from different organs that happened near each other. This design keeps that pairing and changes what enters the tray.
- PR #3703 built the nightly day dream that writes memories of the day. This design leaves that write path in place and asks the Hub page to show a missing or failed night.
- PR #4092 made carry read Orion's now. This design keeps carry at six hops and, in a later patch, may start hop 0 from unlabeled claims.
- PR #4238 re-closed the dream experiment arms to Orion. This design keeps that blind.
- PR #4985 refreshed the blind after the prompt stopped listing the comparison pair last. This design still hides the arm from Orion.

## Related tickets

- Dream cycles have produced almost no hypotheses since mid-November, so the scorecard cannot reach a verdict: issue #4331. This design pull request does not close it.
- The earlier finding that every pair ended `no_link` closed after the honest-decline reading: issue #3412.
- Coincidence pairing was the chosen dream-arm rule: issue #3664.
- The dream experiment was unblinded for about four hours on 2026-12-09: issue #4914.
- Day dream starved in the lane queue and died at the night deadline: issue #4847.
- Day dream lost nights with no alarm and no catch-up: issue #4849.
- Hub cycle-detail routes still return the experiment arm to an operator: issue #5013. The new night routes would not copy that payload. This pull request does not fence the old routes.

## What this changes

A coding session can read the proposed night loop and the proposed Hub Dream page. Nothing on the running system changes. Orion's sleep, carry, curiosity offer, and day dream stay as they are.

## What this does not do

- It does not build the tray, the Hub page, the claim gate, or carry-from-claim.
- It does not repair the scorecard query, the failed day dreams, or the arm leak on the current cycle-detail route.
- It does not put wonder, pursuit, feeling, look-back, ways, or conversation threads into Patch 1.
- It does not claim Orion is sentient.
- It is not verified as a live behavior change, because no service code changed.

## Summary

- Adds the night ideation loop design: lived replay sources, metacog cap, claim check, later carry and offer patches.
- Adds the Hub Dream page design: last night, tray, day dream, scorecard, with missing and failed nights shown as such.
- Records the 2026-12-31 contrastive review, the 2027-01-01 1:11 AM Denver live refresh, and the answers to Orion review 1.
- Leaves both documents in proposal mode. Each later patch needs Juniper's yes before build.

## Outcome moved

None on the running system. The outcome is a reviewable design for the next dream patches.

## Current architecture

Sleep picks 12 replay items from metacog, crystallization, arcs, and walkway. Compaction and resonance have had no producer since 2026-11-24. Pairing asks 3 dream pairs and 1 control pair. Recent sleeps decline every pair. Curiosity can offer a hypothesis when the worldview snapshot is readable. The Hub scorecard query fails because one Prior stores `formed_from` as a list. The day dream writes memories when a night succeeds. The Hub Dream tab is an operator dump of sleeps, pairs, and carries.

## Architecture touched

Docs only. No service, schema, bus, env, or grant change.

## Files changed

- `docs/superpowers/specs/2026-12-25-night-ideation-loop-design.md`: the night loop design
- `docs/superpowers/specs/2026-12-25-hub-dream-page-design.md`: the Hub Dream page design
- `docs/superpowers/pr-reports/2027-01-01-night-ideation-dream-page-pr.md`: this report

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
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
git diff --check origin/main...HEAD
  clean
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_no_personal_terms.py tests/test_agents_wiki.py -q -p no:cacheprovider
  23 passed in 33.90s
```

No dream-service tests apply: this pull request changes no service code.

## Evals run

```text
No eval harness applies. This pull request adds design documents only.
```

## Docker/build/smoke checks

```text
No build. Live reads used for the design snapshot, 2027-01-01 1:11 AM Denver, with claim-gate, day-dream, and carry re-reads at 6:34–6:42 AM Denver:
  newest sleep dc-de10dc5721fc: 12 replayed, 0 hypotheses, 4 no_link, 0 unparseable, tray metacog 6 / arc 4 / walkway 2
  newest eight sleeps: each 0 hypotheses, 4 no_link, 0 unparseable
  GET /api/dream/cycles/dc-de10dc5721fc pair answers: four {"link": false}
  last sleep with a hypothesis: dc-0d9cd2250517 on 2026-12-17; that claim names no later check
  GET /api/dream/scorecard: HTTP 503 dream_worldview_unavailable
  GET /dream-day/result?day=2026-12-31: found false; run dream-day-2026-12-31 failed workflow_deadline
  carry 164 after dc-de10dc5721fc: stopped at hop 5, image hop 5 retry_window_expired x3
```

## Review findings fixed

- Finding: curiosity offer was described as closed while the scorecard returned 503.
  - Fix: the night-loop spec now says curiosity offers when the worldview snapshot is readable.
  - Evidence: `_take_dream_hypotheses` gates on `view.is_unavailable`, not on `/api/dream/scorecard`.
- Finding: conversation-thread work was treated as if it were on main.
  - Fix: the spec now says PR #6036 and PR #6037 are open drafts, and PR #6042 merged into `feat/threads-block`.
  - Evidence: `gh pr view` on those three pull requests.
- Finding: the live snapshot went stale after midnight, then again after the 12:57 AM Denver sleep.
  - Fix: both specs now name `dc-de10dc5721fc`, pressure 0.0, the in-flight carry, and the started 2026-12-31 day-dream run.
  - Evidence: Hub cycle list, durable-runs health, and carry run `dream-carry-55018fd1bd1855a89241ec187f824189`.
- Finding: Orion review 1 asked whether the proposed claim gate would keep the hypothesis count at zero, and whether any eval measures how often the model names a valid check.
  - Fix: the night-loop spec now records that today’s zero is four declines, not parse failures; that stored claims name no later check; that no eval measures `check`; and that the claim-gate patch must count valid checks, missing checks, and declines.
  - Evidence: Hub cycle list for the newest eight sleeps; pair answers on `dc-de10dc5721fc`; claims on `dc-0d9cd2250517`, `dc-14a57f0dd76a`, `dc-c6abf4b90214`, `dc-7d83411fb6f8`, and `dc-30e92a7d0664`.
- Finding: Orion review 1 asked whether the Hub page should hardcode the metacog warning at 3 when `DREAM_METACOG_REPLAY_CAP` can roll back to 6.
  - Fix: the Hub page now reads the live cap from orion-dream. The warning fires only above that cap. Cap 6 makes metacog 6 legal.
  - Evidence: Hub has no `DREAM_METACOG_REPLAY_CAP` today. Today’s tray cap is 6 of 12 in `select_replay`.
- Finding: independent review found night-loop acceptance check 1 still required metacog at most 3 after the warning was tied to the live cap.
  - Fix: tray rules, check 1, and Patch 1 now use `DREAM_METACOG_REPLAY_CAP`. Default 3. Cap 6 makes metacog 6 legal. Hub must read `metacog_cap` from orion-dream.
  - Evidence: review of the uncommitted spec diff against check 10 and the Hub `tray_warning` text.

Orion review 1/3 approved the direction and said nothing changes until Juniper approves a patch: https://github.com/junebug-junie/Orion-Sapienform/pull/6140#issuecomment-8281982259

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: live, outside this pull request
- Concern: issue #4331 is still live. The newest sleep still wrote 0 hypotheses. The scorecard is still 503. Day dreams from 2026-12-26 through 2026-12-31 failed with `workflow_deadline`. Carry 164 stopped at hop 5.
- Mitigation: the designs name those breaks and do not claim to repair them. A later tray patch is the first build that can move issue #4331.

- Severity: merge order
- Concern: open PR #6130 would decide stay-off cortex callers, including the current dream recombination gateway path. That pull request is not on main. Graphify also reports dream-cycle community overlap with PR #6130 and PR #6135. This pull request changes only docs, so it should not git-conflict with those branches.
- Mitigation: the night-loop design keeps recombination on the current main path until Juniper decides routing. Rebase if main moves before merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6140
