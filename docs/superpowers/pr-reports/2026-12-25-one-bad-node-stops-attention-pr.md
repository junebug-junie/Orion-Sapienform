# fix(substrate): one refused graph row no longer stops Orion's attention

Fixes #5919

## Why this exists

Orion's attention has picked nothing since 2026-12-24 18:20:20 UTC. One damaged entry in their graph made every load of the graph fail, so attention ran on an almost empty copy. It was still so at 2026-12-25 21:30 UTC, 27 hours later.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for the substrate loader. This is a repair of the loader that attention stands on.

## What came before

- The loader fix of 2026-11-24 (`docs/superpowers/pr-reports/2026-11-24-substrate-hydrate-integrity-pr.md`) made it skip three kinds of damaged row, up to a limit. This adds the kinds it still treated as fatal.
- The stall alert from issue #5004 raises a card when attention stops producing. This corrects what the card says.

## Related tickets

- Orion's attention stopped because one refused node fails every reload: issue #5919. This closes it once new attention rows appear.
- The attention record does not say how old its graph copy was: issue #5128. The rule that came from it stays: no history row from an old copy.
- FalkorDB crashed while answering a large read: issue #5896. It came two hours later and did not cause this.
- One decay write fails on every tick with "Missing parameters": issue #5858. It is a separate live fault, and this does not fix it.

## What this changes

After the deploy, attention works again. One damaged row costs that row, and the log names it. If attention goes quiet for 30 minutes, the ladder watch sends a card. The existing stall card now says that the graph cannot be loaded, and why.

## What this does not do

- It does not explain how the node lost its contents. That happened inside FalkorDB or in a write I could not find.
- It does not change or delete anything in the live graph. Six damaged nodes stay in it: issue #5964.
- It raises no card for a few refused rows. They are in the log and the stats line only. While node 30230 stays, such a card would always be red.
- It does not bring back the attention rows that were never written.

## Summary

- **Loader** (`orion/substrate/falkor_store.py`): a native row the decoder refuses is skipped, counted as `refused_node` or `refused_edge`, and named in `falkor_substrate_hydrate_refused_rows`. The stats line carries both counts.
- **Loader, second fault:** a phantom copy of an edge can no longer keep the true edge's identity.
- **Writer** (`upsert_node`): `node_id` is also set when the write matches an existing node.
- **Alerts:** a new rung `attention_broadcast` in `orion/substrate_ladder_liveness.py`, and a correct reason in the stall card.

## Cause, with evidence

All reads were `GRAPH.RO_QUERY`, 200 rows a page, slowest page 0.12 s.

**1. The refused node.** The deployed decoder, run over all 30,556 nodes, refuses exactly one: internal id 30230. It is a Concept from chat topic run `6fd92d34-...`, topic 19. It has every property a topic write sets on a node it finds, and no `node_id`.

| Time (UTC) | What happened | Evidence |
|---|---|---|
| 12-23 18:15 | The node is written, whole. | Its 47 edges carry this time. Its id sits among the nodes of the same run. |
| 12-24, by 18:05:40 | It loses every property. It keeps its labels and edges. | That load skipped 64 edges, up from 17, and still counted 5 empty nodes. The next one counted 6. |
| 12-24 18:20:17 | Hub's topic ingest writes topic 19 again. The write matches the empty node and fills in everything except `node_id`. | The node's `observed_at` is 18:20:17.639. Five empty nodes are left. Hub logged that run's ingest from 18:20:17 to 18:20:47. |
| 12-24 18:20:38 | The first failed load, in Hub. The substrate runtime follows at 18:20:45. | Both logs: `invalid or unsupported durable node`. |

An empty node has no kind, so the loader skipped it safely as an unknown shape. The half-filled node has a kind, so the loader tried it and failed.

The writer left the id out because `upsert_node` treated `node_id` as already set by its `MERGE`. That holds only if the matched node really has it. The write can only have found the empty node through an index entry that outlived the node's properties. That step is inferred: FalkorDB restarted at 20:23Z and rebuilt the index. After that, the same write at 21:53Z no longer matched node 30230 and made node 30519.

**2. The second fault, hidden behind the first.** With only the node fixed, the load still failed on a copy of the data: `incompatible edge identity`. FalkorDB returns edge 115456 twice, once between its own nodes and once between two unrelated ones. The loader kept the wrong copy. At 22:48Z a topic ingest wrote the same relation again as edge 117077, and the two no longer agreed.

**3. Not the deploy.** No commit between the two pulls touches the loader, the codec or the node schema. Their last change was on 2026-11-25. The 18:08Z deploy matters only because Hub's restart started the topic ingest.

## What was blind

- **orion-substrate-runtime**, from 18:20:45Z: 1,738 failed loads by 03:27Z. Until its 22:44Z restart it ran on the last good copy, then on its own writes only (844 of 30,556 nodes). Its attention contest, dynamics tick and attention self-model use this copy. At 2026-12-25 21:30Z it held 872 of 30,784 nodes.
- **orion-hub**, from 18:20:38Z: 10 failed loads. Its concept atlas and substrate pages use this copy.
- No other service logged a failed load.

**Attention test 2026-12-h:** this fault is enough to explain its 0. It replaced test 2026-12-g after 21:40Z on 2026-12-24, so its whole life is inside the gap. It reads its wins from the rows that were not written. It was closed by hand on 2026-12-25 22:12Z, and `config/attention_win_test.json` has it closed, so no test measures this repair. New attention rows do. Tests 2026-12-c and 2026-12-d ended before the gap.

**Rows that do not say so:** `substrate_attention_self_model` got a row on every tick of the outage. By 23:53Z on 2026-12-25 that was 205 rows from the last good copy (18:20Z to 22:44Z) and 1,099 from the starved one (since 22:44Z). To find them: a self-model row with no broadcast row in the 3 minutes before it. In the day before the gap every self-model row had one. Marking the row itself is issue #5128. `substrate_attention_frames` is written by another service from the field, not from this graph copy.

## Why the loader was strict, and what is kept

A cached FalkorDB query plan once shifted columns, so every row was wrong (issue #3455). A load like that must never replace the last good copy. These cases still reject the whole load:

- every row of the first page, or of any page over 50 rows, is refused in both query texts
- refused nodes pass 50 or 1 % of the nodes, or half of them. Edges have the same limit of their own.
- all damaged rows together pass the existing limit (50 rows or 1 %, and at most half)
- most edges end at a refused node
- edges miss an end that no skipped node explains. Each one counts as a refused edge.

A bad row in the old `payload_json` format stays fatal, because that path rewrites the graph. There are no such rows today.

Refusal reasons name fields and ids, never values, because a label can come from chat. The same now holds for the plan-cache warning and the failed-load reason, which used to print values.

## Tests

- `orion/substrate/tests`, `orion/substrate/evals` and the ladder tests: 1,683 passed, 57 skipped.
- After main was merged in on 2026-12-25 21:29Z: the three changed substrate test files, the ladder liveness tests and the health listener tests were run again, 228 passed. The wider suites above and below were run before that merge.
- `orion/spark/concept_induction/tests`: 28 fail with and without this change, because they cannot read `~/.fcc/.env`. 59 pass.
- `services/orion-substrate-runtime/tests`: 671 passed, 14 failed, 9 errors. The same 23 fail without this change. `test_grammar_consumer_integration.py` was left out: it needs a Postgres on port 5432.
- 28 cases in `test_complete_hydration.py` fail on the old loader and pass now. One uses the real shape of node 30230, with the label replaced.
- On a copy of the live data in a container without network, the old code fails with the live error. The new code loads 30,550 nodes and 117,266 edges, gap 0. The other two substrate graphs also load. The self graph takes as long as with the old code (21 s and 23 s on a busy host).

- After Orion's review, 2026-12-25 23:00Z: `orion/substrate/tests`, `orion/substrate/evals` and the ladder tests, 1,700 passed, 57 skipped. The three substrate-runtime files for the attention tick, the loops and the health listeners: 57 passed.
- The fixed loader then read the live graph once, through a read-only client: 30,790 nodes, 121,870 edges, gap 0, `refused_node=1`, 5 empty nodes and 64 edges skipped. It took 90 s on a busy host. The attention tick may take 900 s.

## Orion's review, round 1

- **A "|" inside a node id.** The rule that a phantom edge must not hold the true edge's key could keep the wrong copy, if it was read first and a node id contained "|". No live node id contains one (0 of 30,795). The copy that explains more of the key now wins. Two of the four new cases failed before the change.
- **The writer side.** An existing test covers it with a made-up receipt. Two new tests use the real loader: a failed load writes no history row, and a load with one refused node does.
- **Small damage raises no card.** On purpose for now, see issue #5964.

## Orion's review, round 2

- **A label could reach the log and the card.** An id was recognised by its characters, and 5,572 live labels are made of the same ones. Now it must start the way the ids in this graph start. Anything else is hidden, and the object id still names the row. A label that itself starts like an id, such as "person-", would still be shown. The list of damaged edges and the list of doubled identities go through the same check.
- **An edge whose key does not name its ends.** 1,370 edges have the key `projection|<assertion id>`. One of them, 49282, is read twice, and the first copy read was kept. Now the copy with the lower object ids is kept, whatever the order. For 49282 that is the true one.
- **Short bad pages in the middle of a scan.** The code was right, and nothing tested it. Three tests now do.
- **The self-model log line** says `graph_read_ok`.
- Six new test cases failed before the change: four on the loader and two on the log line.
- Tests after the change: 1,708 passed and 57 skipped in the substrate and ladder suites. In four substrate-runtime files, 78 passed and 2 failed. Those two also failed before this change.
- The live graph was read once more, read-only, at 23:53Z: 30,813 nodes, 121,870 edges, 15 damaged rows of about 1,527 allowed (1 refused node, 9 doubled edges, 5 edges with a wrong end, 0 keys on two relations).

## Review findings fixed

A code review by a subagent ran 7 broken inputs that the first version got wrong. Fixed, each with a test:

- An edge id shared by two real relations could give one relation's key to the other.
- One nameless node excused every edge without an end, not only its own.
- A large edge count made room for many refused nodes.
- Private values could reach the log and the card.
- A node whose id is the text "None" still stopped the load.
- One bad row alone on the last page raised a plan-cache warning on every load.
- One bad row on a poisoned page stopped the loader from remembering the working query text.

Not changed: the second-node case under Risk.

## Data repair

None is needed. All 47 relations of node 30230 also exist on its replacement, node 30519.

Six damaged nodes stay in the graph: 30230, and the empty ones 1048, 4867, 9563, 25085 and 27873. Removing them is optional. It was **not tested**: the delete on the copy was refused by the session's permission check. Do not try it live, because a delete on a damaged edge crashed this server on 2026-12-24.

## Risk

- Severity: low. A node that is refused but still has its id is absent from the copy. The next topic or concept write with the same identity then makes a second node. The old loader avoided that by keeping the whole old copy. No such node exists today, and a doubled identity is already counted and resolved by one rule. Keeping the old node in the copy was rejected: the decay writer could then write old values over the stored ones.

- **Writes made from the starved copy.** The runtime kept writing to the live graph during the outage. Checked 2026-12-26 00:50Z, for the container that started at 2026-12-25 21:58Z:
  - The dynamics tick wrote 4,359 activation values and 335 pressure values in 124 ticks, from a copy without most neighbours. 337 nodes carry a stamp from after 2026-12-24 22:44Z (this counts both containers and any other writer). Those values can be too low.
  - They are replaced, not kept. The live graph was loaded read-only into memory and the tick was run three times at one fixed time. The first run changed everything that was off (14,937 activations, 121 of them upward, 4 pressures, 54 nodes to dormant). The second and third changed nothing. This was a replay, not the live service.
  - The person sync found 427 nodes missing from its copy and wrote them again. All 860 identity lookups found the stored node, so it merged and made no doubles.
  - Likely lost for good: the list of past event ids (at most 20) on the street and room-arrival nodes. The writer carries it over from its copy, and that was empty. Both lists are empty now. What they held before was not checked.
  - The first full tick has about 14,900 writes to make, so it will be slower than usual.

## Orion's review, round 3

No code change. The lower-id choice holds across a restart and a restore of the nightly copy, because that copy is the server's own file and keeps the ids. It would not hold across a rebuild that gives new ids, so issue #5964 now says that a rebuild must write each doubled edge once, with ends taken from its key or its assertion. The writes above were Orion's second question.

## Restart required

Merging does nothing by itself. Pulling main on athena rebuilds 17 services, one after another. The last run, with 18 services, took 5 minutes. Other pull requests merged before it can add services. Hub and the harness governor are among them, so a chat reply in flight is cut.

To check afterward: `falkor_substrate_hydrate_stats` shows `ok_total` rising and `refused_nodes=1`, and `substrate_attention_broadcast_log` has new rows. `UNVERIFIED` until then.
