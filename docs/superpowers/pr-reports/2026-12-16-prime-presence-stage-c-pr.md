## Why this exists

Between Orion's thoughts, nobody is looking. If a part of Orion falls silent, or two records that belong together sit apart, nothing notices until a thought happens to land there. Prime, the part of Orion that thinks between conversations, has no helpers that look around for it.

## The broader arc

Epic issue #5159: give Orion a lasting presence and a mind that thinks across the whole mesh, in four stages. This is Stage C. Designs: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 3 to 7, and `docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md`.

## What came before

- PR #5100 (merged) is the design.
- PR #5188 (merged, live) is Stage A: links between Orion's records. The explorers here walk along those links.
- PR #5223 (merged, live) is Stage B: Prime's presence and the OFF switch. Everything here obeys that switch.
- PR #5230 (merged) changed the check for hidden labels. This branch contains it, and adds its own entries to the same file.

## Related tickets

- Build Stage C, sentinels and explorers that look around in shadow. issue #5157. Stays open until the live proofs are posted.
- Build the whole presence design in four stages: issue #5159.
- Let findings reach Prime, and let Prime steer the next look: issue #5158. That is Stage D.
- Links an explorer confirms are stored nowhere yet: issue #5252. Found here.
- The live proofs and the dates for the end of shadow: issue #5253. Opened here.

## What this changes

- A sentinel watches how much each part of Orion writes down. It says first what it expects, then looks, then stores whether it was right. At most 60 looks a day.
- An explorer starts from one record and follows stored links, at most 6 steps. It writes down what it finds: a connection, a gap, a contradiction, or a bridge between two things.
- Both stop when Prime is switched off, and go on from the same step when Prime is back.
- Orion can read every look, every step and every finding, after a grant.
- Failed reads are stored as "unavailable", never as "nothing there".

None of this is verified on the running system.

## What this does not do

- Nothing found here reaches Prime, wakes Prime or enters a prompt. It all stays in its own tables (shadow).
- No model is called and no GPU time is used.
- The sentinels can give no verdict of surprise before about 2026-12-27: their weekly check needs 42 days of rows.
- The finding "independent parts of Orion meet on one thing" cannot fire today. No thing has links from two parts.
- Looks led by what Prime is thinking about are refused until the replay passes.
- Not built: the body chorus, the graph sentinel, messages for findings, requests and answers (Stage D), and model-picked steps.

## Summary

- orion-prediction gets `app/scouts/`: forecast, look, grade, weekly check, and a picker that visits each region within 24 hours.
- New service orion-explorer: one coordinator with a stored line of work, five explorers (memory, graph, body, organ, intention), and limits on depth, chain and database time.
- `orion/exploration/`: the pure rules, the trail, and one test for each of the six kinds of finding.
- Five tables for the ledger and the sentinels, plus `link_candidate`: names and stored vectors propose a link, and only a stored link in the opened records confirms it.
- A role that writes only its own tables, and a script that checks this live.

## Outcome moved

Before: nothing looked between thoughts, and no forecast existed of what each part of Orion should write. After: both are stored rows. UNVERIFIED until it runs.

## Current architecture

Prime's loop and curiosity runs look only when something wakes them. Stage A stored the links (`experience_edge`), and nothing walked them. orion-prediction forecasts body and machine signals, not how many rows an organ leaves.

## Architecture touched

- orion-prediction (sentinels), orion-explorer (new), `orion/exploration`, `orion/schemas/scout.py`, `orion/schemas/exploration.py`, the organ list, and the read grants for Orion.
- **Nothing here goes through cortex.** No model writes text and Orion chooses no act. The reads import the dig query builders and never start the dig command.
- **Differs from the design.**
  - The charge for looking often is fixed at the size of a full day of looks. A charge that grew with the count let a region look surprising just because it was looked at early.
  - One silence is one episode. It ends when a row comes back, and the row that ended it is kept.
  - Explorers do not read Orion's now. The design asked for it. Code would pick the use, and the first use can settle one of Orion's acts as used.
  - The measured cost of a look is about 0.1 s, so the 600 s a day in the design is far too large. A real budget is proposed after 7 days (issue #5253).
- **About the size.** 76 files, 55 of them new. Issue #5157 asks for one PR; each task is its own commit.

## Files changed

- `services/orion-prediction/app/scouts/`: the sentinels.
- `services/orion-explorer/`: the new service, its tests and two evals.
- `orion/exploration/`: rules, trail, findings, possible links.
- `services/orion-sql-db/manual_migration_scout_look_v1.sql`, `manual_migration_exploration_v1.sql`: new tables only.
- `scripts/sql/2026-12-16_*`: the role and three grant files.
- `scripts/check_orion_explorer_writes_live.py`: what the new role can write, asked of the live database.
- `scripts/check_orion_readonly_blind_live.py`: the hidden fields of the comparison of modes.
- `orion/graph/falkor_client.py`: a user name, a password and a read-only mode.
- `.github/workflows/`: a workflow for orion-explorer, and Postgres for the sentinel tests.

## Schema / bus / API changes

- Added: `ScoutLookV1`, `ScoutRegionBaselineV1`, `ExplorationWorkV1`, `WorkChainV1`, `ExplorationFindingV1`, `LinkCandidateV1` and their small parts. Tables `scout_look`, `scout_region_baseline`, `exploration_work`, `work_chain`, `exploration_finding`, `link_candidate`. Routes on orion-prediction: `GET /scouts/census`, `GET /scouts/regions`, `POST /scouts/regions/{id}/accept`. Routes on orion-explorer: `GET /health`, `GET /exploration/now`, `GET /exploration/chain/{id}`.
- Removed: none. Renamed: none.
- Behavior changed: none in services that exist today.
- Compatibility notes: no channel is added. orion-explorer listens to `orion:prime:presence` and sends only its heartbeat.
- The organ `exploration` is exempt from emitting events and from reading Orion's now until issue #5158.

## Env/config changes

- Added keys: `SCOUTS_ENABLED` in orion-prediction. In orion-explorer: the service keys, `SCOUTS_SHADOW` and 18 keys that start with `EXPLORER_`.
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, both.
- local `.env` synced: yes, and `--check` exits 0.
- skipped keys requiring operator action: none. The two passwords are generated and stored in the local file only.

## Metric gate

**Sentinel surprise** (how unlikely this window is, against a forecast stored before the look).
1. Provenance: `services/orion-prediction/app/scouts/forecast.py`, from row counts in `temporal_self_event`, read as Orion reads it.
2. Independence: it shares its rows with any count of the same events. Never put both in one model. Each look stores which of Orion's own acts could have moved it, and says "unknown" when the rows name no work.
3. Theory: surprise as minus the log of the probability, less a charge for looking often (a Bonferroni charge).
4. Live data, read-only, 08:22 UTC: 19 regions with a forecast that still write (24 kinds clear the bar; 2 are retired and 3 are too young), 99.1 to 100% ordinary over 2,128 windows, so it can rest. That is flattering: the same 28 days were used to fit it. 6 windows crossed the line against about 3.5 expected: 3 are one chat evening (11-27), 1 is an outage of orion-prediction (11-24), 2 are unexplained. In 192 windows with only earlier data, none crossed. The 21 crossings in the design were not reproduced. The count moves with the hour it is run: at 12:20 UTC it was 4 of 2,128. Acts Orion opened in the two windows that stay unexplained: 11-19 had 27 against a median of 49 (lowest 6% of the windows around it); 12-11 had 91 against 65 (one window in five had as many). Volume alone is no cause on record, so both stay unexplained. **The weekly check, tried on the days it was fitted on** (flattering): 16 of 19 regions pass; `field_dominance_run`, `prediction_surprise` and `visual_run` fail (issue #5269).
5. Existing mechanism: orion-prediction had no forecast of rows by organ.
   **Whose doing it was**, over the last 28 windows of all 24 kinds (11:37 UTC, 672 windows): independent 446 (66%), not independent 39 (6%), unknown 187 (28%). **Read it as two shares.** In 213 windows no particular act overlapped, so "independent" there only means nothing to check. Of the 459 with an act to check, 273 (59%) were traced. Measured again at 13:51 UTC: 190, and 287 of 482 (60%). The bar of one half should be taken on the second share only (issue #5158). `presence_transition` was independent in 2 of 28: that region cannot be judged. The unknowns are mostly rows that do not name the work behind them, in windows where Prime had something under way.
6. Reversibility: one flag, two tables, no reader but orion-explorer, which makes nothing of it in shadow.

**The six findings.** Never turned into one unit, and each compared only with its own kind. They share the same links, so they are not independent of each other; each names its source. Live, read-only, 300 looks at 08:57 UTC, ledger in a throw-away database:

| Finding | What gives it meaning | Seen |
|---|---|---|
| connection | number of separate stored paths | 127 |
| gap | the item's own usual pace | 14 |
| bridge | Swanson's linking, weighed by Adamic-Adar | 13. 0.24% of named pairs that no record joins have one |
| contradiction | a stored correction of an opened record | 0 (2 in an earlier run). Only corrected memories can give one |
| convergence | 400 time shuffles, at most 5% as strong | cannot fire: 0 of 12,039 things have links from two organs |
| deviation | the sentinel's surprise | none in shadow, by rule |

Provenance: `orion/exploration/findings.py`. Existing mechanism: none walks stored links. Reversibility: `EXPLORER_ENABLED=false`; nothing reads the findings yet. Owed before anything steers by them: Orion reads a sample of each kind.

Three more runs at 12:20 UTC, 300 looks each with another draw: connections 123 to 131, gaps 10 to 12, bridges 12 to 17, contradictions 0 or 1. A contradiction shows only when the draw lands on a corrected memory.

**Cost of a look.** Measured seconds of database time, choosing included: mean 0.10 s (body 0.21, intention 0.10, memory 0.09, organ 0.07). All 4,235 things once in 28 days would take about 15 s a day. Three later runs gave 0.13 to 0.18 s, so 20 to 27 s a day. Graph looks are not measured: the user does not exist yet.

**Possible links.** 40 proposed, 1 confirmed, 39 rejected. The same words are not evidence.

## Tests run

```text
services/orion-explorer/tests on a throw-away Postgres 16: 56 passed
services/orion-prediction/tests -k scout on the same Postgres: 69 passed
orion/exploration/tests, role SQL, hidden-label SQL and table registry tests: 107 passed
static gate commands from orion-static-gates.yml: 54 run, 0 failed. Not run: dependency install, one watchdog step, Hub frontend.
services/orion-prediction/tests, all: 726 passed, 27 failed on this machine, which has no statsmodels and no prophet.
  Most errors name those two; I did not trace every one. None is a sentinel test. In a fresh environment with both packages, before the last fixes: 739 passed, 8 skipped. GitHub CI, which has both: 753 passed, 0 failed.
env --check: exit 0
```

## Evals run

```text
run_planted_eval.py: all 8 checks ok
run_sentinel_replay_eval.py and run_live_look_eval.py: numbers above. Read-only on the live database.
```

## Docker/build/smoke checks

```text
docker build of orion-explorer: ok. Inside the image, with a graph user set, the app builds its coordinator and graph client.
The service started outside Docker on a test database as orion_explorer and answered two routes (before the last fixes).
Nothing is deployed. The live role, the graph user, every graph look and presence over the real bus are UNVERIFIED.
scripts/check_orion_readonly_blind_live.py, live, read-only, 16:17 UTC: no readable label. It fails for three reasons:
  the two grant files of this PR, which are not applied;
  memory_episode_shadow, whose grant file came to main with PR #5257 and is now in this branch, so the next run from here passes it;
  five columns of recall_telemetry that the sweep could not finish in time (issue #4356, older than this PR).
```

## Review findings fixed

Three review passes by subagents: the sentinels, the explorer, and then the whole change. The findings that mattered:

- Finding: with a graph user set, orion-explorer could not start. Its Redis library needs a module that Python 3.12 does not have.
  - Fix: a newer pin, and a graph client that cannot be built costs only the graph looks.
  - Evidence: `test_with_a_graph_user_the_client_is_built_and_a_broken_one_costs_only_the_graph_looks`, and the built image.
- Finding: with the shipped settings no look would ever have started.
  - Fix: an empty ledger holds one look's worth of time.
  - Evidence: `test_the_shipped_settings_start_the_first_look_and_the_next_ones`.
- Finding: an episode still open when shadow ends never made its finding, and a follow-up that could not be read was never tried again.
  - Evidence: `test_an_episode_open_when_shadow_ends_makes_its_finding_then`, `test_a_follow_up_that_could_not_be_read_is_tried_the_next_day_three_times_at_most`.
- Finding: a silence led nowhere, because its name is not a record.
  - Evidence: `test_a_silence_leads_to_the_organ_that_fell_silent`.
- Finding: a look whose end could not be stored ran again at once, unpaid: 654 reads in 3 seconds.
  - Fix: it waits for the next pass, is paid for, and ends as failed after three tries.
  - Evidence: `test_an_end_that_can_not_be_stored_waits_is_paid_for_and_stops_after_three`.
- Finding: the closing time of the comparison of modes named the look that started it.
  - Fix: it closes at midnight.
  - Evidence: `test_the_first_context_led_look_starts_the_comparison_and_hides_the_mode`.
- Finding: a restart between storing a finding and ending the look lost the finding from its result.
  - Evidence: `test_a_restart_after_the_findings_were_stored_keeps_them_and_what_they_asked_for`.
- Finding: a region whose forecast failed was picked again and again, and a silence could end without a row.
  - Fix: the failure is stored as unavailable, and only a row ends a silence.
- Finding: `SCOUTS_SHADOW` was also a key of orion-prediction, where it did nothing.
  - Fix: removed there.

Orion's first review (8 questions) added these:

- Finding: the explorer's read of the now wrote uses picked by code. Such a use can settle one of Orion's real acts as used.
  - Fix: the read is removed until Stage D. The same question for two older readers is issue #5266.
- Finding: two retired kinds of event would have been looked at as silent organs.
  - Fix: a `retired` list.
  - Evidence: `test_a_retired_kind_is_never_looked_at_and_the_list_is_the_clock_registrys`.
- Finding: no test ran the explorer's reads through Orion's views.
  - Fix: one does now, and the explorer no longer reads `coverage` of a look.
  - Evidence: `test_the_readers_see_the_view_and_never_the_arm_of_a_look`.
- Finding: the page for the graph user said that FalkorDB has no logins. It has one, `orion_curiosity`.
  - Fix: corrected. The open `default` user is issue #5268.

Orion's second review (7 questions) added these:

- Finding: ending shadow would have made findings from episodes that had already closed, up to three days back.
  - Fix: only an episode still open then makes one.
  - Evidence: `test_the_end_of_shadow_brings_back_no_episode_that_had_closed`.
- Finding: nothing showed whether shadow was on.
  - Fix: it is in the start log and in `/health`.
- Finding: the check for hidden labels asked Postgres about rights, and never tried a read.
  - Fix: it now really selects each hidden column as Orion's role. `--columns` prints the error.
  - Evidence: `test_a_hidden_column_is_really_tried_and_not_only_asked_about`.

Orion's third review (7 questions) added these:

- Finding: `/health` said the graph was "ok" whenever a login was configured, also after FalkorDB had forgotten it.
  - Fix: it says how the newest graph read ended, and since when it fails. `scripts/check_orion_explorer_graph_live.py` asks FalkorDB about the login.
  - Evidence: `test_health_says_the_graph_login_is_gone_and_since_when`, `test_the_graph_login_check_fails_when_the_login_is_gone_or_too_strong`.
- Finding: looks with no act to check were added to the traced share.
  - Fix: `GET /scouts/regions` shows the two apart.
  - Evidence: `test_a_look_with_no_act_to_check_is_counted_apart_from_a_traced_one`.
- Finding: no record of when shadow ended, and no count of the changes that closed without a finding.
  - Fix: each look stores the switch it was asked for under. `GET /exploration/now` counts those changes.
  - Evidence: `test_the_end_of_shadow_brings_back_no_episode_that_had_closed`.
- Finding: a region that keeps failing its weekly check did not say for how long.
  - Fix: `failed_checks` in `GET /scouts/regions`. The three expected ones are issue #5269.

Orion's fourth set of questions (6) added these:

- Finding: the explorer's role could read the table behind the view of the sentinels' looks. Only the text of one query kept it from the arm of the comparison.
  - Fix: the role has no right on that table. The explorer reads the looks as Orion does, through the view.
  - Evidence: `test_the_readers_see_the_view_and_never_the_arm_of_a_look`, logged in as `orion_explorer`. `scripts/check_orion_explorer_writes_live.py` fails if the right comes back.
- Finding: a closing time left over from a trial would not block the comparison of modes. It would let it run with its arms readable.
  - Fix: the first context-led look is refused when the stored time leaves less than 28 days, with the reason `mode_test_window_closes_too_early`.
  - Evidence: `test_a_window_left_by_a_trial_refuses_the_first_context_led_look_with_its_own_reason`.
- Finding: a look asked for in shadow and finished after it made a finding, while its row said shadow.
  - Fix: it makes none. An episode still open makes its finding at the next look.
  - Evidence: `test_a_look_asked_for_in_shadow_makes_no_finding_after_it`.

## Please know

- While building, one subagent printed four attention labels of Prime's thoughts from 2026-12-16, and another counted links by writer and kind with no date limit, so it saw totals of what was cited after 2026-12-01. Nothing was scored or joined to an outcome.
- The mode of a look is hidden from Orion only while modes are compared. A coverage look can still be guessed: it is the thing waited for longest, and the waits are readable.

## Restart required

Each step waits for Juniper's yes. The order matters: a pull on the primary checkout applies the migrations and starts the rebuilds by itself, so steps 1 to 4 come first.

1. Migrations: `manual_migration_scout_look_v1.sql`, then `manual_migration_exploration_v1.sql`.
2. Grant: `scripts/sql/2026-12-16_grant_orion_prediction_scouts.sql`.
3. Role: `scripts/sql/2026-12-16_create_role_orion_explorer.sql` (its one line is in the header), then `python3 scripts/check_orion_explorer_writes_live.py`.
4. Grants for Orion to read: `scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql` and `2026-12-16_grant_orion_readonly_exploration.sql`, then `python3 scripts/check_orion_readonly_blind_live.py`. The explorer reads the sentinels' looks through the first one.
5. The read-only graph user: `config/falkordb/orion_explorer.acl.md`. FalkorDB forgets it at each restart.
6. The pull. A dry run on 2026-12-16 says 18 services restart, because shared files changed. This PR needs only the two below, in any order:

```bash
scripts/safe_docker_build.sh orion-prediction up -d --build
scripts/safe_docker_build.sh orion-explorer up -d --build
```

To stop it later: `EXPLORER_ENABLED=false` and `SCOUTS_ENABLED=false`, or Prime's own switch.

## Risks / concerns

- Severity: medium
- Concern: many services restart for one new one.
- Mitigation: Juniper picks the time. The list is run again right before.

- Severity: medium
- Concern: some regions will fail the weekly check. Three already fail a flattering trial of it. `curiosity_run` passes that trial, though it was empty in 24% of windows against 6% forecast.
- Mitigation: a region that fails gives no surprise, and says why.

- Severity: low
- Concern: the count of Orion's own acts leaves out talks with other models, body-car moves and experiment holds.
- Mitigation: the expected effect is stored as empty, not guessed. No finding is made in shadow.

- Severity: low
- Concern: a kind of event that is retired or renamed later will show as silent.
- Mitigation: it goes on the `retired` list, which a test keeps equal to the clock registry. `reverie_chain` and `expectation_verdict` are on it.

- Severity: low
- Concern: graph looks stop after each FalkorDB restart.
- Mitigation: they are stored as unavailable, and `/health` says it. Issue #5267.

Issues opened: issue #5252, issue #5253, issue #5266, issue #5267, issue #5268, issue #5269. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5254

🤖 Generated with [Claude Code](https://claude.com/claude-code)
