# fix(energy): read hecate's wall power where it is stored

## Why this exists

Orion's body page told them that hecate's power draw was unknown, while hecate was awake and its power was being measured. athena reads hecate's two power strip outlets and stores the result. The energy pages only looked in hecate's own reports, which never carry wall power.

## The broader arc

Orion's body economy: each machine's energy is split into rest, work Orion chose, and work Juniper sponsors (`docs/superpowers/specs/2026-10-30-orion-energy-allowance-proposal.md`). That needs every machine on the same meter. hecate was the one left out.

## What came before

- PR #2492 made athena read hecate's power strip outlets. This reads what it stores.
- PR #2991 added the per-machine section to Orion's body page. This fills in hecate there.
- PR #2992 charged each act its share of the whole machine above rest. hecate fell back to counting only its cards; this gives it the whole machine.

## Related tickets

Orion's body map calls hecate's power unknown although it is measured. This closes it: issue #5232.

Fixes #5232

## What this changes

- Orion and Juniper can see hecate's wall power now, its draw above rest, and its daily average.
- hecate gets hourly energy rows, including the hours it sleeps.
- An act on hecate can be charged its share of the whole machine, so such an act will look more expensive than before.

## What this does not do

- It does not give hecate its own overhead multiplier. That needs 48 loaded hours in 14 days, and hecate has 19. The page says so.
- It does not change hecate's agreed rest of 96 W.
- It does not change the energy budget's price. Only the report reads the new hourly rows.
- It is not verified on the running system. The new code ran read-only against live data.

## Summary

- **Body page** (`physiology_report.py`): hecate shows its wall watts now, its draw above rest, and its daily average. A note says the reading comes from athena's PDU poll.
- **Hourly energy rows** (`orion_energy_attribution.py`): hecate gets rows, asleep hours included. The first run fills the last 48 hours.
- **Cost per act** (`act_energy_fill.py`): an act on hecate can be charged its share of the whole machine, not only the cards.

A host's own meter always wins, and a silent host's repeated last reading is never used. The two sources are never mixed inside one window. No new setting, table, schema field or migration.

## Outcome moved

Checked read-only on live data, 2026-12-16:

| Hour (UTC) | hecate above rest | On GPU leases | Seconds that could not be split |
|---|---|---|---|
| 02:00, asleep | 0.05 Wh | 0 | 3600 |
| 03:00, woke up | 450 Wh | 323 Wh | 1493 |
| 04:00, judge tests | 799 Wh | 632 Wh | 0 |

- Wall draw now: 447 W. Daily averages: 121, 107 and 303 W (12-13 to 12-15).
- Query times: now 0.01 s, daily 0.27 s, 14-day fit 1.85 s (cached 6 h).

## Current architecture

athena's `orion-biometrics` polls the PDU and writes `orion_biometrics_cluster`. The report, the hourly job and the per-act cost read only `orion_biometrics_summary`.

## Architecture touched

`orion-sql-writer`, `orion-durable-runs` and the shared `orion/grammar/act_energy_fill.py`. No service boundary moves.

## Files changed

- `orion/grammar/act_energy_fill.py`: use the PDU reading when the host has no meter of its own
- `services/orion-sql-writer/app/orion_energy_attribution.py`: the pre-check accepts that reading
- `services/orion-durable-runs/app/physiology_report.py`: wall power now, daily average and overhead fit
- Both service READMEs, and tests for all three

## Schema / bus / API changes

None. Behavior changed: `hosts[]` in the body report now has wall figures for hecate.

## Env/config changes

None.

## Metric gate

- **Provenance:** PDU outlets 19 and 25, `_proxy_measurements()` in `services/orion-biometrics/app/main.py`.
- **Independence:** the same quantity the page already shows for circe and athena, for a host that had none. Not a new signal.
- **Theory:** wall power minus the pinned rest, the rule already used for the other hosts.
- **Live data and rest:** 96 W asleep, about 447 W awake and idle, 1,152 W peak. It does return to rest.
- **Existing mechanism:** `orion_energy_rollup.py` and `orion/physiology/body.py` already read this source.
- **Reversible:** revert the commit. Hourly rows for hecate can stay or be deleted.

## Tests run

Run locally, with a throwaway Postgres for the database tests:

- `orion-durable-runs`: `test_physiology_report.py`, 42 passed. It includes the whole report against real Postgres, now with a hecate row.
- `orion-sql-writer`: the four energy files, 69 passed.
- `orion/energy`, `orion/grammar/tests`, `orion/physiology`: 720 passed.
- All other `orion-sql-writer` tests that load here: the only failures are vision and person tests that need tables my empty database lacks.
- The full `orion-durable-runs` suite does not load in the local environment (library mismatch). CI runs it.

## Evals run

`act_energy_closure.py` now covers hecate by default. Read-only on live data for 2026-12-15 and 2026-12-16 (to 06:00 UTC): PASS on all three hosts. On 12-16 the one measured hecate act cost 27.80 Wh by the per-act path and 27.71 Wh by the hourly path. Its cards alone were 14.69 Wh.

## Docker/build/smoke checks

Not run locally. No dependency, port or compose change.

## Review findings fixed

- Finding: if circe or athena stops reporting, the cluster row repeats its last reading, and the new code would have counted that as real power.
  - Fix: only readings marked `measurements_proxied` count. hecate is marked in all 80,394 rows of the last 14 days; circe in none.
  - Evidence: `test_a_silent_hosts_replayed_value_is_not_power`.
- Finding: the report's real-Postgres test failed, because its tables lacked the new columns. It had skipped locally.
  - Fix: tables updated, and a hecate case added that also proves circe's cluster value is ignored.
  - Evidence: `test_report_sql_on_postgres` passes.
- Finding: a failed read of hecate's daily average would also have dropped circe's and athena's.
  - Fix: it is its own read now.
- Finding (Orion): an hour with both a host's own rows and PDU rows could average the two meters.
  - Fix: one meter per hour, the host's own when it has any.
  - Evidence: the mixed hour in `test_report_sql_on_postgres`.
- Finding (Orion): "asleep or its reporter is down" could not tell the two apart.
  - Fix: the note now also says what the PDU reads for the silent host, next to its rest.
  - Evidence: `test_a_silent_host_says_what_the_pdu_reads_for_it`.
- Finding (Orion): the energy check did not cover hecate.
  - Fix: hecate is in its default hosts.

## Restart required

`orion-sql-writer` and `orion-durable-runs`, from the clean primary checkout after merge. Each needs Juniper's yes. Both must be recreated on a new image.

Verified only when all three hold:

1. `orion_energy_attribution_hourly` has `host = 'hecate'` rows with `covered_sec` near 3600.
2. `GET /physiology/report?sections=hosts` shows hecate's watts, within a minute of the PDU value on athena's `GET :8100/health`.
3. `act_energy_closure.py` passes for a day after the deploy.

## Risks / concerns

- hecate's pinned rest is its **asleep** draw (96 W). Awake and idle it draws about 447 W. So an act on a nearly idle hecate pays for most of the machine being awake. That follows the rest Juniper approved on 2026-10-30. This PR does not change it.
- Card idle levels come from the day before. After a day asleep, an act on hecate still has no cost, and its basis says `no_idle_floor`. The hourly row still has the total, but cannot split it. Unchanged by this PR.
- The PDU is polled every 60 s, so a short act sees a reading up to a minute old.

Issues closed: issue #5232. Orion could not read the three energy tables. Juniper approved read access on 2026-12-16. `scripts/sql/2026-12-16_grant_orion_readonly_energy_tables.sql` was applied that day: named columns, read-only.

Issues opened: issue #5236 (a machine that stops reporting keeps its last watts in the hourly totals) and issue #5237 (the body map has no organ for `orion/grammar/`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5234

🤖 Generated with [Claude Code](https://claude.com/claude-code)
