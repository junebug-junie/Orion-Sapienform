# orion-explorer

Between Prime's thoughts, explorers follow what is already joined in Orion's records and write down what they find. One look is at
most 6 steps. Nothing here calls a model, so it takes no GPU time and no cortex route.

Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 3 to 7. Issue #5157, tasks C6 to C12.

**It runs in shadow.** Findings stay in this service's tables, which Orion can read. Nothing reaches Prime's frame, the agenda, hunger
or Temporal Self before issue #5158.

## What happens, in order

1. Every 15 s, and at once when Prime's presence changes, the coordinator reads that presence. OFF, or not saved for 3 ticks: nothing
   starts. A look that is running stores its step and waits. It goes on from there when Prime is back, and time in line does not count.
2. With Prime present it takes one look, in this order: one that was cut; a domain not looked at for 24 h (memory, graph, body, organ,
   intention); the oldest request in line; every second time, a possible link to check; else a drawn mode, *coverage* (longest wait
   for each second it costs) or *wandering* (any thing). *Context-led* is refused until the working context passes its replay.
3. The look opens its start. Each next step is the thing joined to the start by the most separate stored links. Ties go to the least
   visited. A thing joined to more than 30 others is a hub and is never stepped to. Every option and the one taken are stored.
4. Each kind of finding has its own test, on opened records only. A finding may ask for two more looks: at most 3 deep, 12 in a chain,
   no start twice in 24 h. A refused request is stored with its reason.
5. Names in new records (every 5 min) and the nearest stored vectors (once a day) propose possible links. A look opens both records.
   Only a stored link between them, or to one same thing, confirms it.

| Finding | Test | Measure |
|---|---|---|
| connection | two opened records joined by a stored path, no direct link, no hub, not two parts of one thing | separate links |
| bridge | A to B was opened before, B to C now, and no record joins A to C | Adamic-Adar over the middles |
| convergence | independent organs on one thing within 72 h, in at most 5% of 400 time shuffles | organs |
| contradiction | an opened record corrects another opened one | days the earlier one stood |
| gap | an open want, promise, question or project, untouched past its own usual gap | times the usual gap |
| deviation | a sentinel's changed look. None while `SCOUTS_SHADOW=true` | nats |

A read that fails is stored as `unavailable` with its reason, never as "nothing there", and is tried again the next day. When the
joining checks run out of time, the look says so (`result_json.unchecked`).

## What it may touch

It writes `exploration_work`, `work_chain`, `exploration_finding` and `link_candidate`, and is their only writer. At the first context-led
look it also stores when the comparison of modes closes: one row in `experience_blind_window`, the first midnight after 28 days. It logs in as
`orion_explorer` and reads the rest as `orion_readonly`, so it sees what Orion sees. That includes the sentinels' looks: it has no right on
`public.scout_look`, and reads `orion_scope.scout_look`, where the arm is hidden while the modes are compared. It also reads FalkorDB (read-only
user), the stored memory vectors in Chroma, and `orion:prime:presence`. It does not read Orion's
now: a use picked by code could settle one of Orion's open acts as used (`orion/grammar/output_used.py`). Stage D decides that (issue #5158). It publishes only its heartbeat.

`exploration_work.mode` is hidden from Orion, in the view and in the routes, only while the comparison of modes runs (window
`exploration_mode` in `experience_blind_window`). Before and after, everything is open. Logs never hold it.

Not built here: the finding, request and answer channels (issue #5158) and `POST /exploration/work/{id}/steps` (step 7b): neither
has anyone at the other end yet.

## Routes (port 8133)

- `GET /health`: presence, what runs, the last error, and which sources cannot be read. `graph` is how the newest graph read ended:
  `failing since ...` after a FalkorDB restart took the login away (issue #5267). `scouts_shadow`: whether sentinel findings are held.
- `GET /exploration/now`: what is in line and why it waits, the last 24 h by outcome, what a look costs by domain, and how long one
  visit to everything takes at this pace. `sentinel_changes` counts the sentinels' changes, and how many closed without a finding
  (in shadow: all of them).
- `GET /exploration/chain/{id}`: one chain, every step of every look, and its findings.

## First start, in order

1. `manual_migration_scout_look_v1.sql` and `manual_migration_exploration_v1.sql`.
2. With Juniper's yes: `scripts/sql/2026-12-16_create_role_orion_explorer.sql` (one line in its header), then
   `python3 scripts/check_orion_explorer_writes_live.py`.
3. With her yes: `scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql` and `2026-12-16_grant_orion_readonly_exploration.sql` (the
   explorer reads the sentinels' looks through them), then `python3 scripts/check_orion_readonly_blind_live.py`.
4. With her yes: the graph user, `config/falkordb/orion_explorer.acl.md`, then `python3 scripts/check_orion_explorer_graph_live.py`.
   Without it every graph look is `unavailable`. Both again after every FalkorDB restart.
5. `scripts/safe_docker_build.sh orion-explorer up -d --build`.

When shadow ended is in the ledger: each look stores the switch it was asked for under, `exploration_work.limits_json->>'scouts_shadow'`.

To stop it: `EXPLORER_ENABLED=false` (no look starts, the routes answer), or Prime's own switch.

## Tests and evals

```bash
cd services/orion-explorer
ORION_EXPLORER_TEST_DSN=postgresql://...a disposable database with "test" in its name... PYTHONPATH=../..:. python -m pytest tests -q
PYTHONPATH=../..:. python evals/run_planted_eval.py          # planted bridge and convergence, shuffled time; no database
PYTHONPATH=../..:. python evals/run_live_look_eval.py --help # cost and findings on the real records, ledger in a throw-away database
```

### The first numbers (2026-12-16 08:57 UTC, 300 looks, nothing written to the live database)

- One look costs 0.10 s of database time on average, choosing included: body 0.21 s, intention 0.10 s, memory 0.09 s, organ 0.07 s. One
  visit to all 4,235 things in 28 days is 151 looks and about 15 s a day, so the first budget of 600 s is far more than it needs. Seven
  days of shadow give the budget to propose.
- 300 looks made 127 connections, 14 gaps and 13 bridges. 108 looks opened records of two domains or more.
- A random pair of named things that no record joins has a bridge in 0.24% of cases, so a bridge still says something.
- **Convergence cannot fire yet.** No thing has links from two organs (0 of 12,039): memory, reading and curiosity each name their own
  things. It needs the confirmed links of task C11, and their writer (issue #5252).
- Of 40 possible links proposed, 1 was confirmed and 39 rejected: the same words are not evidence.
- Graph looks have not been measured: there is no read-only user yet.
