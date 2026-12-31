# orion-explorer

Between Prime's thoughts, explorers follow what is already joined in Orion's records and write down what they find. One look is at
most 6 steps. Code picks the next step. When several are equally good, and Prime is at rest or gathering (never while Prime thinks) with a body that is `engaged` or `idle`, it may ask orion-durable-runs
(`POST /exploration/pick`, `EXPLORER_PICK_URL`) for one small model call: at most 8 options that code lists, or stop. The step stores the options
shown, what code would have taken (`code_took`), what the model took, and the reason when there was no answer; code's step then stands,
and no tie is asked about for 5 minutes. When the start has no words, nothing is asked for the rest of that look. `EXPLORER_WORDS_ENABLED` (ships `false`): on, the model reads the words of the stored record itself (`orion/exploration/words.py`), so an energy hour, a chat turn, an organ or a named belief can be shown too, a refusal names the kinds that had no words and why, and `GET /exploration/chain/{id}` adds `finding_words`: each finding in one sentence with each ref beside its words, or the reason it has none. What was said in a chat, and what a memory says, are withheld on that route (`private_chat`, `private_memory`), and so is a person's name (`private_name`), because the route asks for no login and its port is published on every address of the host: any machine that reaches athena can read it. Other records can still repeat a memory or a chat; a few do. A belief or a concept has no row that is read: its id is its name, and both readers say so (`known only by its name`, `the belief named`). Each step's `pick.withheld` in `exploration_work.steps_json` keeps the refs that had no words and why, never text. A read that failed or was too slow is `unasked:`, not `start_wordless:` (or `look_time_spent:` when the look's own time ran out), and is logged as `explorer_pick_unasked`. It is stricter too: a reading with no journal words, and a dream cycle whose label is only its trigger, are not shown. Off, only the labels of `orion/exploration/labels.py` are used. `/health` `model_picks` counts each outcome since boot, and `refused_by_reason` splits the refusals: `start_wordless`, `no_labels` (fewer than two options have words), `exploration_share_zero`, `paced`, `unasked` and the others. `look_time_spent`: the look had used up its own database time, so no words were read, or they were not read in what was left; the reason says how many seconds that was. `unasked_by_cause` splits `unasked`: `read_too_slow` (the words were not read in the full 5 s, or 10 s with the switch off), or the name of the error (`UndefinedTable`). It counts with the switch off too. After a refusal other than `start_wordless`, `no_labels` and `look_time_spent` no tie is asked about for 5 minutes, so the counts are no count of all ties: compare shares. `not_asked` counts the ties nobody was asked about because of Prime's state, by the whole reason: `prime: wake`, `prime: body strained`. A stop ends the look only when every tied option was shown. `overridden` says why a look did not do what the model answered: options it was not shown, or a direction that came later. How many a day is
`MODEL_CALL_EXPLORATION_SHARE` on orion-durable-runs, 0 until Juniper raises it.

A start whose **graph look failed while the graph login was gone** owes that look (issue #6025; the login loss was issue #5267). It went
twice: 2026-12-19 20:33Z to 12-22 20:33Z, and 12-24 03:32Z to 12-29 03:33Z. 200 graph looks failed that way, from 84 starts. The daily rules can bring such a start up again,
without a guarantee. So there is a debt pass, before the 24 h rule: one owed graph look at most every 2 h, oldest failure first, each
start tried again a day after its last try. It goes by the agenda like the daily look does: a start that an answer rules out is not looked
at. It leaves alone a start that any rule looked at in the last 24 h.
A start stops owing in two ways, and each is a stored row. A graph look opened it. Or it was written off: one `refused` row whose reason starts
with `untested_on_purpose:`, after 3 debt looks that failed, or when the agenda ruled it out for 21 days, counted from the newest answer about it or from the
failure if that is later. The reason holds the time of that answer. At most one write-off every 2 h. Time alone ends nothing. Only what came after a start's newest login failure counts, so a second outage makes a new debt, also for a start that
was written off before. A debt look is stored as `mode = 'request'` and `asked_by = 'graph_debt:<start>'`, so it counts in no comparison of modes.
While `/health`'s `graph` line is not `ok`, nothing of this runs: a look would only fail on the login again. `/health` `graph_debt` has
`owing`, `free_now`, `ruled_out` (by the agenda), `to_write_off`, `written_off` (receipts since the beginning), and what the repair takes from the other rules:
`debt_looks_24h` (with the looks they asked for) of `all_looks_24h`. `other_graph_failures_24h` counts graph looks that failed for a reason the debt does not know: when it
rises while `owing` stays 0, a lost login may read differently now (`OUTAGE_REASONS` in `orion/exploration/rules.py`). The ledger part is read once an hour. `graph_debt_error` says why nothing runs. The digs command `mind-now` counts the starts that were
written off and are unlooked still, and names the newest 3. It has no switch of its own: `EXPLORER_ENABLED=false` stops every look, this one too.

Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 3 to 9. Issue #5157, tasks C6 to C12, and issue #5158, tasks D2 and D7.

What it finds is stored here and read by orion-mind, which keeps Prime's work agenda. What Prime answers comes back on that agenda, and
the next step goes by it. A sentinel's change still makes no finding while `SCOUTS_SHADOW=true`.

## What happens, in order

1. Every 15 s (every 2 min while the database time is used up or Prime is OFF), and at once when Prime's presence or agenda changes, the coordinator reads that presence. OFF, or not saved for 3 ticks: nothing
   starts. A look that is running stores its step and waits. It goes on from there when Prime is back, and time in line does not count.
2. With Prime present it takes one look, in this order: one Prime asked for; one that was cut; a thing an answer says to look at first; a graph look still owed from a lost login (at most every 2 h); a domain not looked at for 24 h (memory, graph, body, organ,
   intention); the oldest request in line; every second time, a possible link to check; else a drawn mode, *coverage* (longest wait
   for each second it costs) or *wandering* (any thing). *Context-led* is refused until the working context passes its replay.
3. The look opens its start. Each next step is the thing joined to the start by the most separate stored links. Ties go to the least
   visited. A thing joined to more than 30 others is a hub and is never stepped to. Every option and the one taken are stored.
4. Each kind of finding has its own test, on opened records only. A finding may ask for two more looks: at most 3 deep, 12 in a chain,
   no start twice in 24 h. A refused request is stored with its reason.
5. Names in new records (every 5 min) and the nearest stored vectors (once a day) propose possible links. A look opens both records.
   Only a stored link between them, or to one same thing, confirms it.

## What Prime's answers do

The saved agenda (Redis `orion:prime:agenda`, written only by orion-mind) is read again before every step, and before each choice of a
start. The rules are in `orion/exploration/direction.py`.

- **Not here.** The thing is out of the options of every later look from that start, until a newer record names it. A thought of Prime's
  or a finding is no such record.
- **Here first.** It is taken first, once. A start chosen this way is stored as a request with `asked_by = agenda_direction:<id>`. Its
  chain is marked `started_by_prime` when the answer was Prime's, so what it finds can not support itself. A thing no look can start from
  (a project step, a chat turn) is looked at from the thread's own start: that look carries the same `agenda_direction:<id>`, its `why`
  names the thing, and its first step goes there. One such look for each answer, on top of the one from a preferred start. When an
  answer names such a thing and it is not opened, the log says why once (`direction_no_look direction=… why=…`), and `/health` counts
  the answers in `agenda.directions_no_look`. No look opened: `not_openable` (also a ref in another form than a look stores, as
  `promise:` for `act:`), `no_thread_start`, `thread_start_not_free`, `ruled_out`, `look_refused`, `set_aside_since` (the thread was
  set aside after the wish: Prime's set-aside takes back Prime's wish, Juniper's takes back anyone's). The look opened and did not get
  there: `look_failed`, `look_ended_without_it`. It is not made again. When the thing is opened, `agenda.directions_met` says by what:
  `own_look` (the look this answer opened) or `another_look` (some other look had it first, which proves nothing about this path),
  and the log has `direction_met direction=… by=… work=…`. A look from a preferred start that
  went to the thing counts as `own_look` too. `agenda.directions_named` is how many such answers the last pass looked at: 0 means this
  path had nothing to do. All three are `null` when no agenda could ever be read. Both log lines are
  told once a process and carry `boot=`, so a repeat after a restart is not a new case. A preferred start that stays busy is not counted here: it is
  taken when it is free. `thread_start_not_free` can stay up to a day after an ordinary look opened the thing, until the start is free
  and the look ledger is read again.
- **Only these domains.** A named thing belongs to memory and to the graph.
- **Stop.** The look ends as `stopped` with Prime's reason. It keeps what it found and asks for nothing more. What its chain has in line
  ends at its first step.
- **A look Prime asked for** is stored once, as `asked_by = prime_request:<id>` in a chain marked `started_by_prime`. It is a
  repeat, and refused, only when a look from the same start was already asked for within 24 h. A look the explorers chose never stands in
  its way: while one from the same start waits or runs, the new one waits on the agenda and is taken when that one has ended
  (`asked_looks_waiting` in `/health`). "Here first" follows the same rule. An asked-for look does count against a later automatic one. Its end is in `looks` of the findings route.
- **Set aside.** What only that finding rests on no longer counts as visited when two options tie. It is stored on the work that found it
  (`exploration_work.result_json->'set_aside'`), because the agenda forgets. The place itself stays held down like any place just visited.

When the agenda can not be read, the last one that was read stays in force and `/health` says so (`agenda.error`, `agenda.read_at`). Until one
was read (`agenda.known` false) no look starts. A look Prime asked for that can not be stored shows as `asked_look_error`, and the others go on. A key that was never written means that there is no answer yet.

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
now: a use picked by code could settle one of Orion's open acts as used (`orion/grammar/output_used.py`). Issue #5266 holds that question. It also reads `orion:prime:agenda`. It publishes
its heartbeat, and `orion:exploration:finding` after a finding is stored: ids only, and a lost one costs orion-mind the wait for its next read.

`exploration_work.mode` is hidden from Orion, in the view and in the routes, only while the comparison of modes runs (window
`exploration_mode` in `experience_blind_window`). Before and after, everything is open. Logs never hold it.

## Investigations Prime asks for (issue #5159, step 7b; ships OFF)

`EXPLORER_INVESTIGATIONS_ENABLED`, `app/investigations.py`. This service keeps the record of an investigation and opens its records; the run itself, and its model calls, are in
orion-durable-runs ("Work Prime commissions" in its README), which alone calls these routes:

- `POST /exploration/investigations` opens one row of `exploration_work` with `kind = 'investigator'`. The same request gives the same row. An investigation that goes on from an earlier one stands in
  its chain and names it as `parent_id`.
- `POST /exploration/investigations/{work_id}/steps` opens one record that was among the options shown. A step stored already is not done again.
- `POST /exploration/investigations/{work_id}/end` stores the answer. It is refused when it cites a record the run did not open.
- `GET /exploration/evidence` gives findings and what they rest on in words, for a review.

Off, the routes answer 503 and no row is written. An investigation makes no finding and asks for no look.

## Routes (port 8133)

- `GET /health`: presence, what runs, the last error, and which sources cannot be read. `graph` is how the newest graph read ended:
  `failing since ...` after a FalkorDB restart took the login away (issue #5267). `scouts_shadow`: whether sentinel findings are held.
- `GET /exploration/now`: what is in line and why it waits, the last 24 h by outcome, what a look costs by domain, and how long one
  visit to everything takes at this pace. `direction_looks` counts every look an answer's direction opened, ever: `looks`, `by_state`,
  and the `findings` of their chains. `sentinel_changes` counts the sentinels' changes, and how many closed without a finding
  (in shadow: all of them).
- `GET /exploration/findings?since=<iso with a zone>&limit=<1 to 500, default 200>`: what was found after `since`, oldest first, as
  `AgendaFindingsPageV1` (`orion/schemas/agenda.py`). `more`: ask again with the last `found_at`. `regions` and `looks` are null when they
  could not be read. If a finding's links or sources can not be read the answer is 503, never an empty list.
- `GET /exploration/chain/{id}`: one chain, every step of every look, and its findings. For a person or an agent who asks by hand: nothing in this
  repo calls it.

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
PYTHONPATH=../..:. python evals/run_agenda_replay_eval.py    # the stored findings through the agenda's rules; reads the live rows, writes nothing
PYTHONPATH=../..:. python evals/run_live_look_eval.py --help # cost and findings on the real records, ledger in a throw-away database
```

### The first numbers (2026-12-16 08:57 UTC, 300 looks, nothing written to the live database)

- One look costs 0.10 s of database time on average, choosing included: body 0.21 s, intention 0.10 s, memory 0.09 s, organ 0.07 s. One
  visit to all 4,235 things in 28 days is 151 looks and about 15 s a day, so the first budget of 600 s looked like far more than it needs.
  That left out the passes that start nothing. On 2026-12-29 the looks used 29 s and choosing used 589 s. Since 2026-12-30 the budget is
  1200 s, and a pass comes every 2 min while no time is left. Unused time is kept for one hour's worth, so a restart starts no flood.
- 300 looks made 127 connections, 14 gaps and 13 bridges. 108 looks opened records of two domains or more.
- A random pair of named things that no record joins has a bridge in 0.24% of cases, so a bridge still says something.
- **Convergence cannot fire yet.** No thing has links from two organs (0 of 12,039): memory, reading and curiosity each name their own
  things. It needs the confirmed links of task C11, and their writer (issue #5252).
- Of 40 possible links proposed, 1 was confirmed and 39 rejected: the same words are not evidence.
- Graph looks have not been measured: there is no read-only user yet.
