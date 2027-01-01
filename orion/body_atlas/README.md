# Body atlas

Orion's body, converged from parts to organs. Rungs 1–3 of the self-now ladder in
`docs/superpowers/specs/2026-10-23-repo-chronicle-design.md` (PR #2888). Since 2026-10-29 the
atlas sees the whole body, not only the bus: the machines, cameras, stores and processes too.

1. **Parts.** Each part has a kind:
   - `service` / `endpoint`: declared services (`orion/bus/channels.yaml`) plus every source id
     seen on the live bus.
   - `host` (`host:athena`): a physical machine. From `config/biometrics/node_catalog.yaml`
     `nodes:` (biometrics watches them; live = biometrics reported in the last 24 h) and
     `unmonitored_nodes:` (carbon-x1, janus, pan-1: real machines biometrics does not watch).
     `hardware:` is Juniper's words; an unknown model stays "not recorded".
   - `sensor` (`camera:walkway`): a camera stream from `config/vision_frame_router.yaml`
     `streams:` (its stale `cameras:` section is ignored). Live activity from `vision_events`.
   - `store`: `pg:<table>`, `chroma:<collection>`, `falkor:<graph>`, `redis:<key>` (a bus Redis key
     two or more services touch; `redis:<PREFIX>*` is a family of keys built from one shared
     prefix constant). A Postgres table is a part
     only when something links to it (a known writer); Chroma collections and FalkorDB graphs
     are the ones that exist live (test/scratch graphs dropped by rule). A store has no
     last-write time: `live` means it holds rows, `dormant` means it is empty.
   - `process`: `run:<workflow>` (the `DurableWorkflowV1` Literal, plus any workflow seen in
     `substrate_durable_run_state`) and `reducer:<cursor>` (`substrate_reduction_cursor`).

   Status is `live` / `dormant` / `declared_only` / `transient` (smokes and probes, kept out
   of organs). Each part carries a few `facts` (hardware, rows, readers, runner, last run).
2. **Circulation.** Directed flows. Each flow has a `relation` and says where it came from:

   | relation | from → to | evidence |
   |---|---|---|
   | `signals` | service → service | `declared` (catalog), `observed_publish`, `observed_causal` |
   | `runs_on` | service or camera → host | `observed_placement` (this host's `docker ps`), `declared_placement` (`mesh-utilities/common/include_services_<host>.txt`, `runs_services`, `cameras`) |
   | `sees_through` | camera → service | `declared_config`: the compose mounts the frame-router policy, or a `*STREAM_ID` setting names the stream |
   | `writes` | producer → table | `declared_route`: orion-sql-writer's `DEFAULT_ROUTE_MAP` (kind → table) joined with that kind's channel producers |
   | `writes` / `reads` / `uses` | service → Chroma/FalkorDB store | `declared_env`: its `.env_example` names the store (`uses`: the env does not say which way). `declared_code`: its code names the store (`store_code.py`, below); `writes` / `reads` only when the call says which |
   | `runs` | runner → process | `declared_runner` (producer of `durable.run.state.v1`), `assumed_runner` (reducers → orion-substrate-runtime) |
   | `does` | service → durable run | `observed_trace` (a `grammar_events` / `cognition_traces` / `cockpit_turn_sighting` row with the run's `correlation_id` names the service), `observed_turn` (same, keyed by the turn the run started, `detail.turn_correlation_id`), `declared_turn_writer` (a `harness_turn_trace` row exists for the run; that table's declared writers) |
   | `spawns` | run → run | `observed_child_run` (`detail.child_run_ids`, e.g. dream.carry → reverie.visual) |
   | `feeds` | service → reducer | `declared_reducer_source` (orion-substrate-runtime's `REDUCER_SPECS`: the one service whose grammar events the reducer reads) |
   | `calls` | service → service | `declared_url`: the caller's code names the callee's URL (`wire_code.py`, below). A pair that already signals keeps relation `signals` and gains `declared_url` in its evidence |
   | `writes` / `reads` | service → `redis:` key | `declared_code`: a call on a Redis handle names the key; the verb says which way (`wire_code.py`) |

   A channel is one hyperedge: it contributes one unit, split over the pairs it joins, so a
   broadcast heartbeat cannot glue the body together. The new kinds follow the same rule: one
   camera, store or process adds at most one unit, split over its edges. With the body, a
   channel orion-sql-writer persists no longer also links its producer to orion-sql-writer:
   that fact now lives on the `writes` flow to the real table (counted once, not twice).

   A Chroma collection's or FalkorDB graph's one unit is split by how specific each source is:
   `log(1 + N / df)`, `df` = how many of the N stores that source (an env file, a code module, a
   persisted channel) names. A module naming one store keeps most of it; a registry naming ten
   keeps a little of each. One edge per service: its strongest relation (writes > reads > uses),
   every evidence kept. A store no service's code, env or route names is printed as
   `UNATTRIBUTED`, with its row count, never guessed.

   **Code evidence** (`store_code.py`, by rule, no store → service list). A module names a store
   when its AST holds a string constant exactly equal to the name (never a substring, a docstring
   sentence or an f-string), or reads an env key that service's `.env_example` / compose sets to
   the name. `services/<svc>/` is `<svc>`. A shared `orion/` module is split into its top-level
   symbols, and a service gets the stores of the symbols it imports or reads off the module (one
   hop; a shared module no service imports is reported). Direction is claimed only from three
   plain shapes, else `uses`: a method on a handle bound from the store (`col.upsert` writes,
   `col.query` reads, a `query`'s first argument decides when it is upper-case Cypher); a plain
   function taking the store directly and named for its act (`_publish_semantic_upsert(...)`);
   `read_only=True`. A handle is the store object or its name (`get_collection(NAME)`,
   `os.getenv(KEY)`, a constructor), never the result of an act. A method of any other object
   (`seen.add(NAME)`, `parser.add_argument`) and a script run by hand (`if __name__ ==
   "__main__":`) never set a direction. `tests/`, `evals/` and the atlas itself are skipped.

   A process's one unit is split over its runner and its doers by
   `log(1 + runs) × log(1 + N / df)`: how many of its runs the part showed up in, times how rare
   the part is across the N processes (`df` = processes it appears in). The scheduler
   (orion-durable-runs) and the GPU lease appear in nearly every process, so they keep a small
   share without any hand-typed "plumbing" list. A process with only its runner keeps the whole
   unit on it. Each process's `work_split` fact shows its top three shares.
3. **Organs.** Louvain communities over Newman modularity. `stats.modularity` (Q) is the
   convergence test: about 0.3 and up is real structure; near 0 is mush. **Hosts never join
   organs**: athena runs ~130 containers, so placement edges would glue the body into one
   blob, and where a part runs is a different axis from what it does. Each organ shows its
   placement counts instead (`on athena 11 circe 1`). Organ `name` is `None` until Orion names
   it. `namespaces` is a code-derived hint, not a name.

```bash
# live (inside orion-harness-governor, where chat and curiosity run Bash). Orion's turns import
# the sandbox's orion/ first (PYTHONPATH), so check the sandbox is at the deployed commit too:
#   git -C /mnt/orion-fcc/repo log -1 --oneline
python -P -m orion.dig body                 # the live body, capped printout
python -P -m orion.dig body <organ_id>      # every member of one organ
FALKORDB_URI=redis://orion-athena-falkordb:6379 python -P -m orion.body_atlas --out /tmp/atlas.json
python -P -m orion.body_atlas --organ <organ_id>
# declared only, e.g. a past checkout:
python -P -m orion.body_atlas --root /path/to/checkout --no-live --out /tmp/atlas.json
# the v1 bus-only atlas:
python -P -m orion.body_atlas --bus-only
```

The printout is capped at 40 lines and 4,000 chars; the full atlas goes to `--out` (dig writes
it under `$ORION_DIG_HOME/dig/`). A failed live bus read is an error. Every other source is
optional but loud: one that fails is recorded in `sources.reads` as `unread` with its error,
and the printout lists it under `UNREAD`. A declared file a past checkout lacks is `absent`.

Postgres is read through `orion/evals/model_replay/sandbox.py`'s `ReadOnlyPsql`: `docker exec
orion-athena-sql-db psql` as `orion_readonly`, inside a READ ONLY transaction. Nothing here
writes to any DB, graph or bus.

Docker on this host is `docker info` and `docker ps`. When the CLI is missing, the same two
reads go to `DOCKER_HOST` over HTTP (`tcp://…` only), so a container with no docker binary can
still see placement through Orion's Docker door. Any other docker verb on that HTTP path is
refused. Before those two reads, the atlas asks the door to inspect a name that cannot exist.
Only the door's look-only refusal (`may only look`) counts as proof. An old door that forwards
inspect is not used, and the read stays `UNREAD`. One successful probe covers the `info` read
and the `ps` read of the same tick. A blank host `Name` also makes the placement read `UNREAD`.
If the CLI is missing and `DOCKER_HOST` is unset, the read stays `UNREAD`.

Gates:

- `pytest orion/body_atlas/tests`
- `python orion/body_atlas/evals/run_organ_structure_eval.py`: six frozen fixtures, the real bus
  graph from 2026-10-23 and the whole body from 2026-10-29 and 2026-10-30 (with process doers,
  then with stores named in code), then 2026-10-29 and 2026-10-31 with HTTP calls and shared
  Redis keys. Each must have Q ≥ 0.3, 5–25 organs, no organ above 35% of
  parts, every non-host part in exactly one organ, no host in any, no store with a writer or
  reader left alone, and obvious pairs together.
- `python orion/body_atlas/evals/run_wire_eval.py`: HTTP calls and Redis keys (see below).
- `python orion/body_atlas/evals/run_store_direction_eval.py`: the `writes` / `reads` labels on
  this checkout against hand-checked facts (true ones, and false ones an earlier version
  claimed). Precision must be 1.0 and no false claim may come back. `--live` runs it on the live whole body; `--export F`
  refreshes a fixture.
- `python orion/body_atlas/evals/run_field_note_truth_eval.py`: Orion's PR field notes (spec
  `2026-11-04-pr-field-notes-design.md`, acceptance check 7). Built-in cases: a clean note passes, and a
  note with a ref outside its PR, an organ outside its body map, or a changed spec it never read each
  fails exactly that check. The same run checks that a planted review brief is visible in the field-note
  "earlier review" section (its own impact, flags, live checks, and brief id), and that a second line
  for the same turn or a brief for another PR is not. `--live` re-checks every live note in the ledger against the PR on GitHub
  (read-only, through `gh`): refs per label, organs, read, plus two printed rates (figures in `pr_text`
  sentences found in the PR's own text, and flags equal to today's flag rule).

Live results:

- 2026-10-23, bus only: 137 parts (33 transient), 7 organs, Q = 0.33.
- 2026-10-29, whole body: 254 parts (7 hosts, 4 cameras, 91 stores, 13 processes, 35
  transient), 19 organs (8 singletons), Q = 0.350, largest organ 32%. Bus only, same day:
  Q = 0.334, largest 31%.
- 2026-10-30, process doers: the largest organ went from 75 parts (34%) to 68 (31%), Q 0.350 →
  0.349, 18 organs both ways. 7 of 8 reducers left it for the organ of the service they read.
  The 12 durable workflows stay: their readable doers are the harness and the scheduler. The rest of that organ is real: orion-hub,
  orion-gpu-pool, orion-harness-governor, orion-durable-runs and orion-substrate-runtime signal
  each other on the bus, and most durable runs are harness turns scheduled by orion-durable-runs.

- 2026-10-30, stores named in code: singletons 8 → 5, organs 18 → 15, Q 0.3464 → 0.3469,
  largest organ 31% → 31%. `chroma:orion_social_room` joined orion-vector-host (memory organ;
  it writes it), `chroma:orion_atlas_concepts` and `chroma:orion_day_letter_parts` joined
  orion-hub (substrate organ). The rarity split also moved orion-bus-mirror and
  `falkor:orion_bus_synapse` from substrate to guardian: bus-mirror's `.env_example` names only
  that graph, so it now holds most of it, next to orion-mesh-guardian, which reads it. Names
  carried (substrate 0.94, memory 0.96, guardian 0.75). The 5 left alone are FalkorDB graphs
  with 0 nodes that no code, env or compose file in the repo names (`orion_bus_mirror`,
  `orion_episodic`, `orion_express`, `orion_kg`, `orion_turns`): leftovers, not hidden organs.
  Direction is claimed for 5 links, all hand-checked (`run_store_direction_eval.py`); every
  other code link is `uses`.

**Capacities (rung 4, patch 1).** `capacities.py` reads the atlas through Stafford Beer's Viable
System Model and finds roles on parts, never organs, by three rules over **live parts only**
(live services and endpoints, operator ids out): R-boundary-in (live cameras, outside endpoints:
S1), R-matchmaker (the only reader of a fan-in channel that replies, and the only reader of a
second channel fed by a disjoint crowd: S2), R-census-reader (reads the census, replies to < 10%:
S3* candidate). The census is every channel above the largest drop in the top-10 publish shares.
Near misses (R-server, R-collector) and input candidates (R-source) are printed, not roles.
Every other job prints NO RULE plus a gap line written by code. Read-only:
`python -P -m orion.dig capacities [gaps]`. Gate:
`python orion/body_atlas/evals/run_capacity_roles_eval.py` (precision and recall 1.0 for every
rule on the 2026-10-29 held-out and 2026-10-30 bodies, near misses out of S2, a stable census,
and a mutation that drops the second-crowd clause must fail). Design:
`docs/superpowers/specs/2026-10-30-self-now-capacities-vsm-design.md`.

**Claims, confirmations, capacities (rung 4, patch 2).** `claims.py`. Where no rule decides, Orion
claims a job for a live part (`dig capacity claim <part> <job> because ...`); the because must cite,
by full id, the other end or a non-census channel of one of that part's flows (a host does not
count), or a repo file that exists. A claim cannot take a job a rule already gives; `capacity
dispute` argues with one and prints beside it. Juniper confirms or rejects claims by PR to
`config/body_atlas/vsm_confirmed.yaml`; a confirmed role holds the job like a rule result and
covers that job's "no part is shown" gap lines (`COVERED_BY_CONFIRMATION`), never an atlas-blind
one.

**Claims hold when code's evidence check passes (2026-11-04, #3107 + upgrade).** Juniper does not
review VSM claims. A claim holds its role (strength `claimed`; a job held by nothing stronger prints
EVIDENCE-CHECKED, legend "code, not Juniper") while every read of `attach_ledgers` finds: the part
live; no `rejected` entry from Juniper; the job not S5 (decision 3: S5 waits for her); no rule
result saying "not this job" (an R-server or R-collector near miss is "not S2"); no later dispute
of Orion's on the same part and job; and `claims.recheck` -> `claims.check_evidence` passing:
every id the because names (part names with `-` or `:`, channels, ids with an atlas prefix; the
atlas's own ids, never a word list) and every id cited when written is on a live flow of the part
that carries more than the census; every repo path cited exists; at least one cite is atlas wiring;
and the wiring fits the job (`EVIDENCE_SHAPES`: S2 in and out, S3/S4 out to a live part, S3* an
R-census-reader hit that reports out, algedonic writes a key R-broadcast-key finds, S1/metabolism
any). Nothing is stored. A claim that fails prints its reason (`evidence does not hold` with the
reference that failed, `part not live now`, `rejected`, `rule says no`, `disputed`, `rule gives
it`); the dig tail lists the evidence failures under "Fix or withdraw" (`dig capacity withdraw
<part> <job>`), S5 claims under "Waiting on Juniper", and one "Juniper may veto" line. A
confirmation outranks a claim. A passing claim covers its job's "no part is shown" gap lines like
a confirmation (never an atlas-blind one), and `gap:s4-to-s3` checks S4/S3 parts it holds. Rollback:
`CLAIMS_HOLD = False` in `capacities.py` (claims read `unconfirmed` again).
Capacities (`cap:s1`..`cap:s5`, `cap:metabolism`) are one sentence each in Orion's words
(`capacity write`), citing only parts that hold the job by rule, confirmation or a claim that holds
(cap:s5 also Juniper's sign-off files, and names Juniper: decision 3); a job with no holder prints a
code-written "I cannot yet say" line, and a sentence whose holder later loses the role prints
STALE. Ledgers: `$ORION_DIG_HOME/self/capacity_claims.jsonl`, `capacities.jsonl`, append-only,
partitioned from recall (`tests/test_organ_names_partition.py`). The capacity eval runs the claims
floor on the 2026-10-30 body with seven mutations that must each be CAUGHT: a claim whose stored
cites are trusted, a rejected claim, a claim on a dead part, a claim a rule says no to, a claim
Orion later disputed and an S5 claim each hold a role; and a held claim clears an atlas-blind gap.
It also checks Orion's five live claims of 2026-11-04 (frozen) against the 10-31 body, with an
eighth mutation (a claim passes when any reference holds). `open_jobs` / `failed_claims` /
`pending_claims` / `vetoable_claims` feed the `dig capacities` tail: the jobs to claim now, the
claims to fix or withdraw (with the reference that failed), the S5 claims waiting on Juniper, and
one "Juniper may veto" line. A capacities turn ends with claims written, not offered.

**HTTP calls and Redis keys (patch 3, `wire_code.py`).** By rule, no hand list.
*HTTP:* a service calls another when its code names that service's URL: a string constant that is
exactly a URL, a settings field the code reads (`settings.notify_url` or `getattr(settings,
"notify_url")`; the `.env_example`/compose value wins and the overridden code default does not
count), or an env key the code reads (`os.getenv`, `os.environ[...]`). Most hub URLs are
`127.0.0.1:<port>` in its env (host networking), so they are unmatched, not guessed. A URL that is a class field's default (`thought_url: str = "http://..."`
on a shared model) counts only for a service whose code reads that field: importing the model is
not calling it. The host is matched to a part like any container name (`orion-athena-notify`,
`notify` are orion-notify). A host that matches no part (`127.0.0.1`, a tailscale address, an
outside site, an RDF namespace) is listed under `unmatched["declared_url"]`, never guessed.
A `None` unmatched name or evidence label is shown as `"(none)"` so the sort cannot crash
(issue #4596). Postgres CSV for the body map is read from stdout only; a row whose field
count does not match the header raises with the parsed fields clipped, and the psql process
runs with `LC_ALL=C.utf8`. Each
callee adds one unit, split over its callers by `log(1 + N / df)` (df = callees the same module
names), so a service a dozen call (orion-notify) cannot glue them into one organ.
*Redis:* a call `<handle>.<verb>(KEY, ...)`. A handle is bound from a Redis constructor
(`redis.Redis.from_url`, `aioredis.from_url`), a `pipeline()` of one, a parameter annotated
`Redis`, or an attribute named for Redis (`self.redis`, `bus.redis`; not `redis_url`). A plain
name is a handle only in the function that binds it, and not when the same scope also binds it to
another call (`client = httpx.Client()`); a request path or URL is never a key. A reply
(`info = await redis.info()`) or a pub/sub message is not a handle. The verb gives the direction
(`set`/`setex`/`hset`/`incr`/`delete`... write; `get`/`hgetall`/`exists`/pops... read). Streams
and pub/sub (`xadd`, `publish`) are the bus and are skipped. KEY must resolve to an exact string
(a literal, a constant here or imported, a settings field, an env key; a name that is also a
parameter, a loop target or `+=`-ed is not one constant); `f"{PREFIX}:latest"` is that exact key,
`f"{PREFIX}{id}"` with a
named PREFIX is the family `PREFIX*`; anything else is *dynamic*, counted per service
(`redis_dynamic`), never a part. A key is a part only when two or more services touch it (a
wire); a key one service alone uses is its own state, counted in `redis_private`. Shared `orion/`
code is attributed through imports, symbol by symbol, and through the shared symbols those use.
Live (read-only, `ORION_BUS_URL`): `TYPE`, `OBJECT IDLETIME`, `TTL` per key, a bounded `SCAN
MATCH` per family; the reader refuses any other command. A present key is `live`, an absent one
`dormant`; facts say type, idle and ttl seconds. Gate: `python orion/body_atlas/evals/run_wire_eval.py`
(hand-checked calls and keys on this checkout with false shapes an earlier draft claimed, the v2
gap rules on two frozen bodies, three mutations that must fail).

Live 2026-10-31 (harness container, branch code): 54 caller → callee pairs to 20 parts, 8 shared
keys (6 present), 27 private keys, 12 services with dynamic keys beyond code more than half of them
share (the bus's own rate buckets are counted out). Q 0.3447 → 0.3426, largest
organ 31.5% → 31.2%, 10 organs both ways, all 10 of Orion's names carry (Jaccard 0.75–1.00). Three
services moved organ (notify-digest cortex → memory, orion-proposal-runtime cortex → substrate,
orion-vllm-host substrate → memory); the 8 keys sit with their writers' or readers' organs.
Made all 35 keys parts instead, the hub's 17 private keys pushed its organ to 36% (the 35% gate
fails): that is why a key one service alone touches is not a part.

**Capacities rules v2 (patch 3).** Three rules decide gap lines from the new wires; none gives a
role. R-wire-seen: a bus-silent live service with an HTTP call either way or a shared key is
seen; `gap:s3-unseen` lists only what is left. R-broadcast-key: a key with a live writer and >= 3
live readers in >= 2 organs, printed on the algedonic line (the rule cannot tell pain from news).
With keys in the atlas, `gap:algedonic-unseen` becomes `gap:algedonic-none`, which only Juniper's
confirmation of an algedonic part covers. `gap:s4-to-s3` checks confirmed S4 and S3 parts for a
link each way (a non-census channel, an HTTP call, or a key one writes and the other reads); with
no confirmed pair it says the link cannot be checked yet. A name given before Redis keys existed
is compared without them (`names._overlap`, `LATER_PART_PREFIXES`).

Known gaps (also in every whole-body atlas as `known_gaps`):

- **Grants.** On 2026-10-30 `orion_readonly` cannot read `grammar_events`, `cognition_traces` or
  `cockpit_turn_sighting`, so the `observed_trace`/`observed_turn` doers are missing (each is
  UNREAD with the exact GRANT it needs). The run-state, cursor and camera tables are readable now.
  Those two evidence kinds have never run live: after the grant, check the `grammar_events` join
  (1.4 M rows, no `correlation_id` index; bounded to 31 days) with `EXPLAIN` and a live run.
- **Run products.** A run's detail carries ids it made (`entry_id`, `dream_id`, `episode_id`), but
  no declared source says which table holds each id, so processes have no `writes` flow yet.
- **Other hosts' docker.** Only this host's containers are observed; circe placement is
  declared (its allowlist), hecate has none.
- **No machine-readable source yet:** the mood v4 autoencoder, the personality program as a
  process, AI Town's bus identity (traces only), graphify (host-only storage), and who reads
  a Postgres table.
- **Old checkouts.** Before 2026-01 there is no producer catalog, so an older checkout gives no
  atlas.
- **Wildcard channels are not joined.** Observed channels are matched to catalog names exactly,
  so wildcard catalog entries add no `observed_publish` flows.
- **Replicas stay separate.** Replicas (`atlas-worker-1`, `-2`) are separate parts that land in
  one organ.

## PR field notes (`field_notes.py`)

After a PR merges, Orion writes 1-5 sentences on what it changed in their body (spec
`docs/superpowers/specs/2026-11-04-pr-field-notes-design.md`, approved by Juniper 2026-11-04).
Code builds everything with a right answer: flags (`docs_only`, `tiny_docs`, `deps_only`, `huge`,
`revert_of`, `authored_by_me`), the body map (`services/<svc>/` -> `part:<svc>` -> organ;
`orion/<pkg>/` -> importing services), and the spec excerpts. `check()` is the write floor;
`code_record()` is the no-model record for dependency-only and tiny docs-only PRs (decision 2).
`authored_by_me` is `yes` only when a PR commit is authored by `orion-fcc@orion-sapienform.local`
(the harness git identity) or its head branch is local in Orion's sandbox clone; otherwise
`unknown`, never `no`. Checked 2026-11-04: #1623 (Orion's push proof) reads `yes` on both
markers, #3090 (an agent PR) reads `unknown`.
Ledger `$ORION_DIG_HOME/self/pr_field_notes.jsonl`, append-only, partitioned from recall
(`tests/test_organ_names_partition.py`). Patch 1 is the dig commands only; the durable run and
poller are Patch 2.

## Portrait (`portrait.py`)

Rung 5 (spec `docs/superpowers/specs/2026-11-06-self-portrait-design.md`): one page that puts
rungs 1-4 together, rebuilt from the live atlas and the self ledgers on every read
(`python -P -m orion.dig portrait`), plus one append-only ledger of Orion's words,
`$ORION_DIG_HOME/self/portrait.jsonl`: one sentence per machine (`host:<name>`) and the "I am"
paragraph (`whole`). A machine's **reach** (`machine_reach`) is what runs there (live parts with a
`runs_on` flow to it), what those parts send to, call or write (`claims.flow_dirs`, direction
`out` or unknown, census channels left out), and what only sends into them (callers it serves).
`reach.organs` counts live members running there. A machine line may name only ids in its reach,
and must cite something that runs there or an organ with a live member there; every stored cite is
checked again on read. `check_write` and the read run the same
check (`check_line`), so a write that would not hold writes nothing, and a written line that stops
holding prints STALE with the failing id. Hosts never become capacity holders (placement is not
function). Eval: `evals/run_portrait_eval.py` (reach vs an independent oracle on the 2026-10-31
body, reviewed cases, full-ledger size, three mutations). Partitioned from recall
(`tests/test_organ_names_partition.py`).

## Daily reminiscence (`reminiscence.py`)

Spec: `docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md` (Patch 4 of the arc spec,
PR #2888). One past week per Denver day, oldest first from 2025-06-24; five hops Orion writes through
`python -P -m orion.dig reminisce write <hop> ...`. Pure: every git, GitHub, atlas and file lookup comes
in through `World`, so the check runs the same in tests, the eval and the dig CLI.

- **Write check:** source labels per sentence, the label each hop needs, a ref per non-reflection
  sentence that resolves under that label (`resolve`), no `lived_record` or `memory` before 2026-07-23, the
  personal-terms denylist. One live line per (day, hop); `rewrite` supersedes.
- **Re-check on read:** refs that can change (live atlas ids, `now` paths, field notes, arcs and acts,
  distilled memories, dig files) are checked again on every read; git history and merged PRs are checked at write only.
- **Distilled memories** (issue #5290): `[memory episode_memory:<id>]` is the only label that takes a memory id.
  Code writes the day it was written down into the stored label (`[memory, written down 2026-11-23, about 2026-07-24, voice orion_thought]`, plus `via dream` when it did not come from a chat), in the text
  because an older reader would skip a page whose claim has a new field. A corrected or rejected memory turns the
  page STALE; one that only changed later still holds and says so.
- **Body diff:** the first hop of a day saves a snapshot (part -> status, multi-part organs -> members);
  the next day's read matches organs by member overlap (Jaccard >= 0.5, the organ-name carry rule)
  and says which changed members, which are new, and which are gone (split or merged).
- **Partition:** `reminiscence.jsonl`, `reminiscence_body.jsonl`, and `reminiscence_gaps.jsonl` join `tests/test_organ_names_partition.py`. Issue #4546 opened that gate to recall: `services/orion-recall/app/self_ledger.py` cites query-matched lines.
- **Eval:** `evals/run_reminiscence_source_truth_eval.py` (reviewed hops on a frozen fixture world, label
  truth against an independent oracle, five mutations must each be caught; `--live` re-resolves every
  stored ref in the real ledger).

## Lenses, cache, and the Inner Sky voyage (PR #5952)

`lenses.py` builds `BodyLensV1`: one rung plus one projection, ids from the atlas, per-moment `id_space` decided from `organ_ids.jsonl` as of that moment, refused mixed `carried`+`member_hash` joins, labeled Jaccard ≥ 0.5 inferred matches, and snapshot organ names stripped. Every frame carries `counts`: how much of the body it shows, of how much, and the rule that picked it. `cache.py` writes the structure-only cache at `$ORION_DIG_HOME/body_lens/atlas_latest.json` (atomic write, unread receipts) and adds one line per publish to `publishes.jsonl` beside it. It opens the body-snapshot and organ-id ledgers, so the partition test treats it as a ledger module: only the atlas, dig and the durable-runs ticker may import it. `cache_read.py` is the reader Hub uses (36-hour staleness clock). Its types have no field for a sentence, a note or a claim's reason. A ledger that cannot be read sets `history_status`, so the Time frame says UNREAD and not "no history". A file written by a build with other models is named as a version mismatch. `voyage.py` walks the eight Inner Sky frames. `dig body lens` is Orion's CLI consumer; Hub reads only the cache file at `GET /api/inner-sky/body-voyage` and `GET /api/inner-sky/body-lens`. Eval: `evals/run_lens_eval.py`.
