# fix(energy): read hecate's wall power where it is stored

## In plain words

Orion's body page said hecate's power draw was unknown. It was measured all along: athena reads hecate's two power strip outlets and stores the result. The energy pages only looked in hecate's own reports, which never carry wall power. They now also look where athena puts it.

Fixes #5232

## What changes

- **Body page** (`physiology_report.py`): hecate shows its wall watts now, its draw above rest, and its daily average. A note says the reading comes from athena's PDU poll.
- **Hourly energy rows** (`orion_energy_attribution.py`): hecate gets rows, asleep hours included. The first run fills the last 48 hours.
- **Cost per act** (`act_energy_fill.py`): an act on hecate can be charged its share of the whole machine, not only the cards.

A host's own meter always wins, and a silent host's repeated last reading is never used. The two sources are never mixed inside one window. No new setting, table, schema field or migration.

## Checked on live data (read-only, 2026-12-16)

| Hour (UTC) | hecate above rest | On GPU leases | Seconds that could not be split |
|---|---|---|---|
| 02:00, asleep | 0.05 Wh | 0 | 3600 |
| 03:00, woke up | 450 Wh | 323 Wh | 1493 |
| 04:00, judge tests | 799 Wh | 632 Wh | 0 |

- Wall draw now: 447 W. Daily averages: 121, 107 and 303 W (12-13 to 12-15).
- Query times: now 0.01 s, daily 0.27 s, 14-day fit 1.85 s (cached 6 h).
- **hecate still uses circe's 2.69 multiplier.** A fit needs 48 loaded hours in 14 days and hecate has 19. The page now says that. Per-act cost does not use the multiplier.

## Metric gate

- **Provenance:** PDU outlets 19 and 25, `_proxy_measurements()` in `services/orion-biometrics/app/main.py`.
- **Independence:** the same quantity the page already shows for circe and athena, for a host that had none. Not a new signal.
- **Theory:** wall power minus the pinned rest, the rule already used for the other hosts.
- **Live data and rest:** 96 W asleep, about 447 W awake and idle, 1,152 W peak. It does return to rest.
- **Existing mechanism:** `orion_energy_rollup.py` and `orion/physiology/body.py` already read this source.
- **Reversible:** revert the commit. Hourly rows for hecate can stay or be deleted.

## Risks

- hecate's pinned rest is its **asleep** draw (96 W). Awake and idle it draws about 447 W. So an act on a nearly idle hecate pays for most of the machine being awake. That follows the rest Juniper approved on 2026-10-30. This PR does not change it.
- Card idle levels come from the day before. After a day asleep, an act on hecate still has no cost, and its basis says `no_idle_floor`. The hourly row still has the total, but cannot split it. Unchanged by this PR.
- The PDU is polled every 60 s, so a short act sees a reading up to a minute old.

## Tests

Run locally, with a throwaway Postgres for the database tests:

- `orion-durable-runs`: `test_physiology_report.py`, 41 passed. It includes the whole report against real Postgres, now with a hecate row.
- `orion-sql-writer`: the four energy files, 69 passed.
- `orion/energy`, `orion/grammar/tests`, `orion/physiology`: 720 passed.
- All other `orion-sql-writer` tests that load here: the only failures are vision and person tests that need tables my empty database lacks.
- The full `orion-durable-runs` suite does not load in the local environment (library mismatch). CI runs it.

## Review findings fixed

- Finding: if circe or athena stops reporting, the cluster row repeats its last reading, and the new code would have counted that as real power.
  - Fix: only readings marked `measurements_proxied` count. hecate is marked in all 80,394 rows of the last 14 days; circe in none.
  - Evidence: `test_a_silent_hosts_replayed_value_is_not_power`.
- Finding: the report's real-Postgres test failed, because its tables lacked the new columns. It had skipped locally.
  - Fix: tables updated, and a hecate case added that also proves circe's cluster value is ignored.
  - Evidence: `test_report_sql_on_postgres` passes.
- Finding: a failed read of hecate's daily average would also have dropped circe's and athena's.
  - Fix: it is its own read now.

## Restart needed after merge

`orion-sql-writer` (hourly rows, per-act cost) and `orion-durable-runs` (body page). Each needs Juniper's yes. Live result after deploy: `UNVERIFIED`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
