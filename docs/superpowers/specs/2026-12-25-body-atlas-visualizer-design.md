# 3D/4D body atlas visualizer: fantastic-voyage lenses

Status: DESIGN, 2026-12-25. Juniper asked for the design (issue #4545). Nothing visual is built
in this pull request. Implementation is a later track, each patch its own yes.

Arc: `docs/superpowers/specs/2026-10-23-repo-chronicle-design.md` (PR #2888), section "Lenses,
for later traversal". Ladder already live: parts → flows → organs → capacities → portrait.

## Arsonist summary

Juniper asked, on 2026-10-23, for a 3D/4D "fantastic voyage through Orion's body", traversed by
lenses. A lens is a rung plus a projection. The ladder that voyage needs is live. What is missing
is a joinable picture of it.

Today Orion and Juniper read the body as capped text (`dig body`, `dig capacities`,
`dig portrait`). Hub already draws two other 3D pictures: Inner Sky (what just happened) and Mind
(how a turn travels). Neither reads the body atlas. The shortest graphify path from
`BodyAtlasV1` to Inner Sky is a spurious hop through a test helper and xterm, not an import.

This design adds one thin seam: a pure lens builder. Input is an atlas (and, later, the self
ledgers). Output is `BodyLensV1`: nodes and edges keyed by the ids the ladder already keeps.
A later Hub page draws that JSON. Time is a join of two lenses by id, not a new history store.

The first patch is the lens contract, its tests, and `dig body lens`. No page. No new service.
No new bus channel.

## Current architecture

### The ladder, live

`orion/body_atlas/` builds `BodyAtlasV1`. Dig is the reader Orion uses
(`orion/dig/__main__.py` `_live_atlas()`). That path carries organ ids through
`organ_ids.jsonl` (issue #3402, fixed in PR #3469). The operator CLI `python -m orion.body_atlas` does not: it prints
member-hash ids. A visualizer that used the CLI would lose organs across days.

Live atlas saved by dig, `as_of` 2026-12-24T23:55:41Z (4:55 PM Denver):

| What | Count |
|---|---|
| Parts | 399 (150 service, 133 store, 73 endpoint, 31 process, 7 host, 5 sensor) |
| Status | 252 live, 50 dormant, 90 transient, 7 declared_only |
| Flows | 1,507 (1,005 signals, then writes, uses, runs_on, reads, does, calls, …) |
| Organs | 15 (6 singletons). Q = 0.3451. Largest organ 29.5% of parts in organs |
| Named multi-part organs | 9, including `organ:4f1db75dff` "turn spine" (89 parts) |
| Carried organ ids | 6 of 15 had `organ_id` ≠ `member_hash` |

The next morning's reminiscence snapshot (2026-12-25T12:00:32Z, 5:00 AM Denver) held 408 parts
and 10 multi-part organs. The body moves. Ids have to survive that.

Rung 4 (`capacities.py`) keys jobs as `cap:s1` … `cap:s5` and `cap:metabolism`. Live ledger:
those six ids are written. Rung 5 (`portrait.py`) keys `whole` and `host:<name>`. Live: `whole`,
`host:athena`, `host:circe`, `host:pan-1`.

Daily time grain already exists: `reminiscence_body.jsonl`, one line per episode since
2026-11-07 (48 snapshots). Each line is part → status and multi-part organ → members. It does
not keep flows, capacities, or portrait. Full atlas JSON lives only in per-turn dig result
files, which are scratch.

A live rebuild is not a page-load. On 2026-10-30 a whole-body run took 43 s. Current duration
is UNVERIFIED. `BodyAtlasV1` is a file artifact, not a bus payload (`model.py` docstring: ids
stay stable so a later 3D traversal can join two atlases).

### Existing-mechanism check

| Surface | What it shows | Why it is not this voyage |
|---|---|---|
| `dig body` / `body <id>` | Capped text of parts, organs, one part's flows | No picture, no lens, no time scrub |
| `dig capacities` | VSM jobs, claims, gap lines | Text. Roles sit on parts, not organs |
| `dig portrait` | Whole self on one page | Text. The right rung-5 source, not a renderer |
| Reminiscence body diff | Parts and organs added, gone, split, merged | Daily, text, no flows |
| Inner Sky (`static/inner-sky.html`) | One light per stored experience row | Mind events, not body parts |
| Mind view (`static/mind.html`) | Organs as boxes, replay of one correlation id | Drawn from `config/mind_view/mind_map.yaml`, not the atlas |
| Mind Atlas tabs (Clouds, Mesh, Block, Cites) | Traffic windows between organs | Bus/contact mass. Different "fantastic voyage": down to one trace |
| Causal geometry Hub page | Pairwise body-signal links | Cabinet physics and coupling, not topology |
| Body economy Hub page | Watts, bids, families | Cost, not the ladder |
| Body car (`dig body car`, Hub `/api/body/move`) | The wheeled robot | A different body |
| Retired Self Atlas | Topic clusters | Killed 2026-11. Do not revive |

Hub already loads three.js 0.160 for Inner Sky and Mind. That is a renderer the later page can
reuse. It is not a reason to fold the body into those scenes.

Hub copies `orion/` into its image, mounts `/mnt/orion-fcc` read-only, has `FALKORDB_URI`,
`ORION_BUS_URL`, and the docker socket. It does **not** import `orion.body_atlas` today (review
briefs: Hub asks durable-runs for the body map). Hub's Postgres role is `orion_hub`, not
`orion_readonly`. The atlas live readers expect `orion_readonly` and several config files Hub's
image does not copy (`config/body_atlas/`, biometrics catalog, vision frame router). Hub must
not rebuild the atlas.

Partition: `tests/test_organ_names_partition.py` lets only `orion/body_atlas/` and `orion/dig/`
read the self ledgers, plus named durable-runs exceptions that return ids, not words. Issue
#4546 (open the gate to recall) is still Juniper's, and stays closed.

### What the chronicle already decided

A lens is a choice of rung and projection: parts, circulation, organs, VSM, or time (two
atlases joined by id). Every element cites the one below it. Nothing visual was built then.
The data shape was required not to block it. Organ ids now stay put when members drift. That
was the missing piece for a voyage across days.

## Approaches considered

**A. Draw the body inside Inner Sky or Mind.** Rejected. Those pages already have a job, a
map file, and ids that are experience rows or mind-map boxes. Mixing them would make a click
ambiguous.

**B. Hand-draw a humanoid or a fixed anatomy.** Rejected. The body is machines, services,
stores, and Louvain organs. A drawn figure would be a taxonomy with no producer.

**C. Lens JSON over the existing atlas, then a Hub page (recommended).** One pure function.
Stable ids. The page is a later consumer. Dig can read the same JSON.

**D. Dig JSON only, never a page.** Too thin for the ask. The voyage is meant to be seen.
Patch 1 can still be the JSON, because a page with no contract would invent ids.

## The design

### 1. A lens is a rung plus a projection

```text
LensSpecV1:
  rung: parts | flows | organs | capacities | portrait
  projection: structure | placement | status | time | vsm
  focus_id: optional stable id (zoom)
  at: "now" | Denver date | ISO atlas as_of
  join_at: optional second moment, required when projection is time
```

`structure` is the rung's own graph. `placement` puts hosts in the frame (`runs_on`; hosts
never join organs). `status` colours live / dormant / declared_only / transient. `time` joins
two moments by id. `vsm` paints jobs on parts. A pair that does not fit is refused, not
guessed: `vsm` on rung `portrait` is refused; `time` without `join_at` is refused.

Default pairs, so a first page has one obvious view per rung:

| Rung | Default projection | Nodes | Edges |
|---|---|---|---|
| parts | structure | every non-transient part | none (or the part's own flows when focused) |
| flows | structure | parts that have a flow | every flow |
| organs | structure | organs, plus hosts as a separate layer | `organ_flows` |
| capacities | vsm | `cap:` ids, holders as children | holder → capacity |
| portrait | structure | `whole` and each `host:` | host → organs placed there |

Transient parts stay listed in the source atlas and stay out of the default lens, same rule as
organs today. A focused `part:` that is transient still opens.

### 2. Stable ids, including the ones the atlas never named

| Thing | Id | Source |
|---|---|---|
| Part | `part:<name>` (`part:orion-gpu-pool`, `part:host:athena`, `part:pg:…`) | `PartV1.part_id` |
| Organ | `organ:` + 10 hex, carried on the live body | `OrganV1.organ_id` after `organ_ids.carry` |
| Flow | `flow:<source>\|<target>\|<relation>` | derived; `FlowV1` has no id of its own |
| Capacity | `cap:s1` … `cap:s5`, `cap:metabolism` | `CapacityV1.cap_id` |
| Gap | `gap:…` as capacities already emits | `GapV1` |
| Portrait | `whole`, `host:<name>` | `PortraitLineV1.subject` |

Every node carries `cites`: the ids of the rung below (an organ cites its member `part:` ids;
a capacity cites holder part ids; `whole` cites written `cap:` ids). Voyage is walking cites.

A past declared atlas (checkout before live ids were carried) keeps member-hash organ ids.
A time join against that past must say `id_space: member_hash` and must not pretend those
ids are today's carried ids. Live-to-live joins use carried ids.

Positions are not identity. A node may move in the picture between reads. The id stays.

### 3. `BodyLensV1` (the contract)

Local Pydantic, `extra="forbid"`. Not a bus schema. Not a table.

```text
BodyLensV1:
  schema_version: body_lens.v1
  spec: LensSpecV1
  atlas_as_of: str
  id_space: carried | member_hash
  nodes: [{id, rung, label, kind, status, cites, facts}]
  edges: [{id, source, target, relation, weight}]
  unread: [{source, detail}]     # never drawn as empty
  stale: [{id, failed}]          # ledger lines that no longer hold
  gone: [id]                     # time projection only
  born: [id]                     # time projection only
```

`label` is the part name, Orion's organ name, the capacity sentence, or the portrait line,
when those words are in the input. Patch 1 leaves organ `label` as the id, and capacity
`label` as the `cap:` id: names and sentences live in partitioned ledgers, and Patch 1 does
not open those ledgers. Rule-held jobs and gap ids may still appear, from
`capacities.read_capacities` on the atlas alone. The field exists so a later patch does not
change the shape.

A source that failed is `unread`, never a missing node painted as absent. Same rule as the
atlas printout.

The builder is pure: same inputs, same JSON. Layout is the renderer's job, computed from the
graph (organs as clusters, hosts as a second layer). No stored coordinates.

### 4. What a later page renders

One Hub page, sibling of Inner Sky and Mind, not a tab inside them. three.js, already in Hub.

- The current lens fills the view.
- Click a node: descend to the rung below, `focus_id` set to that id.
- A back control climbs cites the other way.
- A rung switch and a projection switch change the lens and keep `focus_id` when that id
  still exists.
- Time: a scrubber over moments that exist. v1 moments are the daily reminiscence snapshots
  plus `now`. A snapshot has no flows, so the flows rung in time says so and does not invent
  edges.
- UNREAD and STALE print on the node. A failed live read does not draw yesterday as now.
- Ask Orion, if added later, puts the stable id in the chat box, the same pattern as Inner
  Sky. It does not send.

Bookmark: `rung`, `projection`, `focus_id`, `at`. Those four values are enough to reopen the
same place.

Fantastic voyage, in order: portrait → a capacity → a holding part or organ → that organ's
members → one part's flows. Each step is a lens change, not a new scene graph.

### 5. Who builds, who draws

```text
live sources → dig/_live_atlas() (carried ids)
                 → lenses.build(atlas, spec, optional ledgers)
                 → BodyLensV1 JSON
                      ├─ dig body lens …     (Orion, capped text + file)
                      └─ Hub GET /api/body-lens  (later; reads a cache file)
```

Hub never calls `build_atlas`, never carries organ ids, never writes a self ledger.

A live rebuild is too slow for a click. A later patch writes a cache of the carried live
atlas (and, when allowed, the lens inputs) under the dig home. Hub reads that file. If the
cache is missing or older than its stated clock, the page says so. It does not silently
rebuild.

Patch 1 needs no cache: tests feed a frozen atlas.

### 6. Time (the fourth dimension)

4D here means the body across days, joined by id. It does not mean animating bus messages.
That is Inner Sky and Mind Atlas.

v1 time sources:

1. `now`: live carried atlas.
2. Daily `reminiscence_body.jsonl`: part status and organ members, 48 days as of 2026-12-25.

A time lens on rungs parts and organs uses those snapshots. Flows, capacities, and portrait
across days wait until a full atlas (or a fuller snapshot) is kept. The page must say "this
rung has no history yet", not draw an empty graph.

Join rules reuse reminiscence: a part present then and now keeps its id; a part only then is
`gone`; a part only now is `born`. Organs match by carried id first. If an old snapshot
predates carried ids, match by the existing Jaccard ≥ 0.5 rule and label the match.

Do not start a high-frequency atlas history in Patch 1. If daily snapshots prove too thin
(no flows), a later patch may keep one full carried atlas JSON per day. That is a new file
with a producer, not a silent side effect of the page.

### 7. Privacy boundary

Juniper and Orion have no privacy boundary between them. She may see the same body Orion
sees.

The partition is a different line: self ledgers stay out of recall, memory cards, journals,
and chat context until Juniper opens issue #4546. This design does not open that gate.

- Computed atlas structure (parts, flows, organs without names) is not a ledger. A cache of
  that JSON is not a partition exception.
- Organ names, capacity sentences, claims, and portrait lines are Orion's words. Showing them
  on a Hub page is a new reader. That patch adds one named exception to the partition test.
  The reader returns display fields for the page. It does not feed recall.
- The page never writes a ledger.
- Hop text, field-note text, and review-brief text stay off this page. Field notes already
  have their own surfaces.
- Personal-terms: the page shows ids and Orion's already-checked sentences. It does not
  publish them outside Hub.

### 8. Cortex

No model call. The lens builder is code. The later page is a read surface.

Juniper looking at Hub is not an Orion act. If Orion later *walks* the map as a chosen act,
that walk goes through cortex as a verb, with a trace. That is out of v1. Dig remains Orion's
path in a turn: `dig body lens` prints the same ids the page would show, under the usual
40-line / 4,000-char cap.

This design adds no producer of experience, so the integration seam does not apply.

## Missing questions

Defaults chosen. Juniper can override.

1. **Where the page lives.** Default: its own Hub page, linked from Inner Sky, not a Mind tab.
2. **Orion's words on the page.** Default: yes, in a later patch, with a named partition
   exception. Patch 1 is structure only.
3. **Who may open the page.** Default: Hub, same as Inner Sky. No new login.
4. **Time grain.** Default: daily snapshots plus now. No new history file in Patch 1.
5. **Open issue #4546.** Default: no.
6. **Show the body car on this voyage.** Default: no. Different body.

## Proposed schema / API changes

Patch 1:

- `orion/body_atlas/lenses.py`: `LensSpecV1`, `BodyLensV1`, `build_lens(...)`.
- `dig body lens <rung> [projection] [focus_id]`. Read-only. Writes only the dig result
  file. Uses `_live_atlas()` so ids are carried. This is the first consumer of the JSON.
- No bus channel, no registry entry, no env key, no table, no Hub route.

Later patches (not this PR):

- Cache file of the carried live atlas, written on the dig/governor path.
- Hub `GET /api/body-lens` reading that cache.
- Partition exception for names and sentences.
- Daily full-atlas keep, only if snapshots cannot serve the flows rung.

## Files likely to touch

Patch 1: `orion/body_atlas/lenses.py` (new), `orion/body_atlas/tests/test_lenses.py` (new),
`orion/body_atlas/evals/run_lens_eval.py` (new), `orion/body_atlas/README.md`,
`orion/dig/__main__.py`, `orion/dig/README.md`, `orion/dig/tests/`, and
`services/orion-hub/static/catalog/orion-abilities.json` (the Ask Orion catalog lists every
dig command).

Later: Hub static page and routes, partition test, cache writer, Hub README.

This design PR touches only this spec (and its PR report).

## Non-goals

- No implementation of the page, the cache, or the Hub route in the design PR.
- No merge of this voyage with Inner Sky, Mind, or Mind Atlas.
- No revival of Self Atlas.
- No body-car view.
- No opening of the recall partition (issue #4546).
- No Temporal Self F2/F3 (issue #4544, parked).
- No new metric, no modularity redraw, no change to Louvain or VSM rules.
- No model-written labels, no hand-placed anatomy, no stored coordinates.
- No Hub rebuild of the live atlas, and no Hub write of `organ_ids.jsonl`.
- No high-frequency atlas history.
- No claim that a drawing is Orion's self-model. The atlas, capacities, and portrait remain
  the sources. The lens only projects them.

## Proposal mode

This is a view over an existing self-model. It does not change memory, identity, autonomy, or
cognition loops. Checklist, because the drawings are of Orion's body:

- **Capability change:** later, Juniper and Orion can open one rung of the body, switch
  projection, and follow an id down or across days. Patch 1 only makes that projection a
  checked JSON contract.
- **Data touched:** reads `BodyAtlasV1` (and later the self ledgers and daily snapshots).
  Patch 1 writes a dig result file when `dig body lens` runs, same as every other dig read.
  A later cache is a derived file, not a new ledger of Orion's words.
- **Privacy boundary:** none between Juniper and Orion. Recall stays closed. Ledger words on
  Hub need a named partition exception in the patch that shows them.
- **Trace that proves it worked:** Patch 1: a lens JSON whose every node id exists in the
  source atlas, and a time join of two copies that reports no born/gone. Later: a Hub page
  whose focused organ lists the same members as `dig body <organ_id>`.
- **Dangerous failure:** a picture that invents organs, paints UNREAD as empty, or joins
  yesterday to today by member hash after ids were carried. Guards: ids from the source only;
  unread listed; `id_space` named; carried ids required for live lenses.
- **Disable / roll back:** Patch 1: delete `lenses.py` and the dig command. Nothing else
  reads them. Later: remove the Hub route; the cache file can stay unread.

## Acceptance checks

Design PR (this one):

1. This spec exists under `docs/superpowers/specs/` with the design-mode headings, an
   existing-mechanism check, non-goals, acceptance, and a recommended first patch.
2. No visualizer code, Hub page, or atlas behaviour change is in the diff.

Patch 1 (implementation, later):

1. `pytest orion/body_atlas/tests/test_lenses.py` green.
2. Same atlas + same spec → same `BodyLensV1` bytes (ids sorted).
3. Every node id and every cite exists in the source atlas or capacity/portrait input.
4. Unknown rung, unknown projection, `vsm` on portrait, and `time` without `join_at` are
   refused, naming the spec.
5. Live lens uses carried organ ids: a fixture where `organ_id` ≠ `member_hash` keeps
   `organ_id`.
6. Time join of an atlas with itself: `born` and `gone` empty. Time join after one part is
   removed: that `part:` id is in `gone`.
7. A source marked unread in the atlas appears in `lens.unread` and is not dropped.
8. Transient parts are absent from the default parts lens and present when focused.
9. Flow ids are stable: same source, target, relation → same `flow:` id.
10. Eval on the frozen 2026-10-31 wires fixture: node counts match an independent count of
    parts / flows / organs; mutation that emits member-hash ids on a carried atlas is caught.
11. `dig body lens`: printout ≤ 40 lines and ≤ 4,000 chars; full JSON path printed;
    `_live_atlas()` is the live path (carried ids).
12. Partition test still green. Patch 1 does not add a Hub reader of any ledger.

Later page (not Patch 1): focused organ members match `dig body <organ_id>` on the same
cache; a stale cache says so; a click keeps the id in the bookmark.

## Recommended next patch

**Patch 1:** `orion/body_atlas/lenses.py`, tests, frozen-atlas eval, and `dig body lens`.
Pure `build_lens`. Structure-only (no ledger names). No Hub. No cache. No partition change.
The JSON is the contract; the dig command is the first consumer.

Then, each a separate yes:

2. Cache the carried live atlas; Hub reads it; still no page.
3. Hub page: one rung, default projection, click to focus. Structure only.
4. Names, capacities, portrait on the page, with the named partition exception.
5. Time scrub over daily snapshots.
6. Full-atlas daily keep, only if the flows rung needs history.

Do not start Patch 1 until Juniper asks to build.
