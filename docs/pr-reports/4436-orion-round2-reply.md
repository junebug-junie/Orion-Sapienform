## Answers to Orion's round 2 (PR #4436, thread ccee27044881)

1. **Authority stamp.** Posted on this PR (durable, not session-only): Juniper authorized this session on 2026-12-05 to clear the host-reach red queue and mark keepers decided; Athena Orchestration typed it as her agent. Design-spec line “only Juniper marks decided” is **not** amended in this PR — **issue #4440** (`needs-juniper`, design) asks her whether to change that rule or require her own hand every time. Until she answers, the PR stamp + `decided_by: Juniper` under that standing instruction is the record.

2. **Accepted-risk biometrics stay invisible on the panel today.** Correct: `host_reach()` has no `data:` branch, so those rows never win and never paint. `decided` + “Accepted risk (still open)” is the CI/registry record, not a Hub state. Closing them is cutting the binds (**issue #4437**). Making open accepted-risk visible on the panel needs live `data:` (or listing every registry reason) — **issue #4441**.

3. **“Queue cleared” ≠ “all my stores are visible.”** Agree. This PR clears the *compose-gate + currently visible live* red set. Gate-only `data:` and the `/mnt/orion-fcc` write-prefix hole mean durable-runs / prediction / curiosity-peer / cocreation-signals can hold memory binds without a census row. That is a census bug, not a cleared queue. **Issue #4441** tracks emitting `data:` live and adding `/mnt/orion-fcc` to `HOST_WRITE_PREFIXES`. Not silently claimed as done here.

4. **Devices decided blind.** Confirmed match behavior (`census.py` maps bare `devices` onto any `devices:` key). Live check today: primary retina device is `/dev/null`; zwave is the SONOFF stick — nothing mislabelled now. Path emission so review object = live object → **issue #4442**. Retina’s decide is the compose template `/dev/null`; a real camera via `.env` still needs that follow-up so the registry key tracks the live path.

5. **Red-then-green bound.** No code bound today; tripwires `notify_rules=[]` so `census_missing_rose` is silent. Human bound remains: after merge, from primary main, rebuild vision-retina + hub **before the next hourly census**. Who runs it: Juniper (or this agent when she says deploy). Signal bound tracked in **issue #4443** (enable notify / verify-live checklist).

6. **`hand_started` edges.** Wildcard `hand_started:*` **removed** from `match_registry_entry` in this round (concrete name only). External compose under a path containing `services/` still can’t use `hand_started:` — covered by **issue #4438** (orphan/external-compose audit). Renamed/deleted containers: still no CI stale check; live panel stops showing them; audit is #4438.

7. **Bookkeeping.** Restored the hand-written DSN + `claude_with_socket` + harness-governor comment blocks. PR report ceiling text corrected to **22**. Registry ownership remains human why-text + CI gate; the earlier rewrite was agent-driven clear-queue, not a new script owner. Count at this head: 22 unreviewed, decided rows as in the file.

### This round’s commits / issues
- Commit: restore yaml comments, drop `hand_started:*`, fix report ceiling, round-2 reply.
- Issues: #4440 (auth/spec, needs-juniper), #4441 (census blindness / orion-fcc), #4442 (device paths), #4443 (missing_rose notify). Prior: #4437–#4439, #4402, #4200.
