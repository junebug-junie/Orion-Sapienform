# Inner Sky: click it, keep it, ask Orion about it

Date: 2026-11-29 · Status: design (proposal) · Service: orion-hub (+ `orion/dig`, a new pure package)

## Arsonist summary

Today the Inner Sky shows that things happen, but you cannot ask what any one of them *is*. Hover gives a
one-line label like `durable-runs:reading-6f66… waited 669877 ms for a GPU [granted]`, and the trail
stops there.

The trail does not have to stop. Every experience row already names the row it came from
(`temporal_self_event.source_table` + `source_ref`), and many carry a `correlation_id`. That one
back-pointer is enough to walk to the real story. Done by hand for the line above (2026-11-29, live):

> At 4:30 PM a background **reading run** got the agent GPU (gpu1 on circe) after waiting **11 min 10 s**.
> The run was Orion reading the paper `arxiv.org/pdf/2611.12197`, asked for by **world pulse** at 2:50 PM.
> "Granted" means it worked; nothing failed. It waited because foreground work had the card first:
> Hub's Claude calls (`http:anthropic`, system priority, one held it 16 min) and another reading run
> (15.5 min). Background work waits behind system work by design.

Hops: `temporal_self_event` → `gpu_pool_events` (by `source_ref`) → holder
`durable-runs:reading-<id>` → `reading_durable_turn.run_id` → the seed's URL and `requested_by`; and
`gpu_pool_events` `released` rows inside the wait window → who held the card.

This design turns that by-hand walk into four small primitives that work for **every kind of thing on
the sky**, now and later:

1. **Sky ref**: one string id for anything you can click.
2. **Trail resolver**: given a ref, return a **dossier**: what it is, in plain words; whether it is a
   problem, and why; and the next hops. One resolver registry, shared by Hub and `dig`.
3. **Pocket**: clicks are kept for a while in a small tray. Nothing is sent anywhere until you choose.
4. **Ask Orion**: one button puts a pocketed dossier into the chat box as visible, editable text, with
   its ref. Orion reads it, and can open the ref further with `dig sky <ref>`.

The Hub states facts deterministically. Orion does the explaining, in chat. No model writes the dossier.

## Current architecture

- Page: `services/orion-hub/static/inner-sky.html` + `static/js/inner-sky.js` (three.js), embedded as an
  iframe in the Hub drawer (`templates/index.html:364`, `static/js/hub-ekg-drawer.js` already uses
  `postMessage` with an origin check).
- Routes: `scripts/inner_sky_routes.py`: `GET /api/inner-sky/events` (rows of `temporal_self_event` and
  `experience_use`) and `GET /api/inner-sky/state` (services + bus-synapse links from FalkorDB, focus
  arc from durable-runs `/temporal-self/frame`). `scripts/inner_sky_verdicts.py` maps a row's own verdict
  to red / amber / normal.
- What the page keeps per event: `id, t, organ, kind, label, salience, verdict, severity`. It drops
  `source_table, source_ref, correlation_id, subject_ref, related_refs, payload_json`.
- Interaction: hover only (`hover()` in `inner-sky.js`), on organs, the core and services. Comets, the
  feed lines and links have no hit target. No click handler on the scene.
- Chat: the composer (`static/js/app.js`, `chatInput`) takes text plus image attachments
  (`AttachmentRefV1`, binary refs only, `extra="forbid"`).
- Orion's kit: `python -P -m orion.dig` has `arc|act <id>`, `turn-steps`, `organs`, `days`. Nothing opens
  one experience or one correlation id.
- Live coverage (7 days): 32 experience kinds. Every row has `source_table` + `source_ref`.
  `correlation_id` is filled for `attention_row`, `metacog_observation`, `gpu_wait` (1234 of 1253),
  `reading_turn`, `chat_turn`, `attention_loop_raised`, `reverie_question`, `expectation_verdict`, and
  some `prime_thought`. `subject_ref` is filled for most run/arc-shaped kinds.
- Links (bus synapse edges) are aggregates: count, last hop, latency z-score. They store **no per-message
  correlation ids**.

## Missing questions

Answered by investigation, not asked:

- *Is there a corr-id-like thing for everything?* Yes for experiences and cites (`event_id`, and
  behind it `source_table:source_ref`). For organs, services and links, the id is the name; their dossier
  lists recent experiences instead of one row.
- *Can Orion run the same walk?* Mostly, yes (corrected after Orion's review, 2026-11-30). `orion_readonly`
  has no SELECT on `public.temporal_self_event`. But its search_path (`orion_scope, public`) finds the view
  `orion_scope.temporal_self_event` first. That view has SELECT, all 16 columns the dossier needs, and every
  row (80,500 rows, 33 kinds at check time). It hides `payload_json.arm` except on self-inquiry curiosity
  runs: the blind-experiment mask. Per-hop grants, checked live: `gpu_pool_events`,
  `cockpit_turn_sighting`, `experience_use`, `durable_run_workflow` readable; `reading_durable_turn`,
  `temporal_self_arc`, `substrate_action_outcomes` **not** readable. So `dig sky` can open the GPU-wait
  example, but its "which reading run" hop comes back as a gap until that grant exists (#4033).

For Juniper (each has a recommendation; nothing below blocks Patch 1):

1. **Grant `orion_readonly` SELECT on `reading_durable_turn` and `temporal_self_arc` (#4033), and on
   `substrate_action_outcomes` (#4012)?** Recommend yes, as `orion_scope` views if a column needs masking.
   `temporal_self_event` needs no grant (see above).
2. **Ask Orion: fill the chat box, or send at once?** Recommend fill. You see and edit the block first.
3. **Does asking count as Orion using that experience (`record_use`, a gold arc on the sky)?** Recommend:
   only when Orion's turn opens it with `dig sky`, so the arc means "Orion looked", not "Juniper pasted".

## Proposed schema / API changes

### 1. Sky ref (string grammar, no table)

```text
experience:<event_id>          experience:gpu_wait:006ff733dece4f9186431049a51e0b80
cite:<use_id>                  one experience_use row (gold arc)
corr:<correlation_id>          everything that shares one correlation id
organ:<organ_name>             a part of Orion on the ring
service:<service_id>           an outer star
link:<from>-><to>              a bus synapse edge
arc:<arc_id>                   a temporal_self_arc (the focus banner)
```

`experience:<event_id>` is already the citation form Orion uses (`[experience:gpu_wait:c3f7]` in dream
day), so a pasted ref is something Orion can already cite. Parsing lives in one function,
`parse_sky_ref()`. It splits on the **first** colon only: every stored `event_id` holds colons itself
(for example `body_binding:attention:juniper:<ts>:keepalive:<ts>`, up to 140 characters). An unknown
prefix is a 400, never a guess. The parser test runs on one real `event_id` per kind, exported from live
data as a fixture, not only on the `gpu_wait` example.

### 2. Dossier: `SkyDossierV1` (`orion/schemas/sky_dossier.py`, registered)

```text
ref            str             the sky ref asked for
title          str             "Reading run waited 11 min for a GPU"
plain          str             2-4 deterministic sentences (template per kind; facts only)
at             float           epoch of the thing (occurred_at / last hop / last spoke)
status         {severity: red|amber|normal|unknown,
                rule: str,     which verdict rule fired (from inner_sky_verdicts)
                detail: str|null}   the source row's own reason/detail text, clipped
facts          [{name, value, source}]    each fact names its table.column
trail          [{ref|null, relation, label, source}]   next hops: "requested by", "held the card",
                                           "same correlation", "part of arc", ...
row            {table, key, fields}       the source row, clipped (no blobs > 2 KB)
dig            str             "dig sky experience:gpu_wait:006ff733…"
gaps           [str]           hops the resolver tried and could not make, and why
```

`gaps` is a required key with one invariant, checked in the model's validator: **if `trail` has no hop
beyond the row itself, `gaps` is non-empty**, at every severity. A dossier that cannot walk a hop says so
("no correlation id on this row", "no read grant on <table>", "past retention"). It never shows an empty
trail as if nothing were there. A unit test runs `GENERIC_HOP` on a row with no correlation id and no
source row, and asserts the gaps entry.

A stale ref is a normal case. Events are pruned after 30 days and arcs after 90
(`TEMPORAL_SELF_EVENT_RETENTION_DAYS`, `TEMPORAL_SELF_ARC_RETENTION_DAYS` in orion-durable-runs). A pasted
`> sky:` block lives in chat history far longer than the 24 h pocket. A pruned ref returns 200 with
`status.severity = unknown`, an empty trail and `gaps = ["past retention: experience rows are kept 30
days"]`. The route returns 404 only for a ref whose id has no known shape. `dig sky` prints the same gaps
dossier and exits 0.

### 3. Trail resolver registry (`orion/sky_trail/`, pure + one DB port)

```text
resolve(ref, db) -> SkyDossierV1
RESOLVERS: dict[ref_kind, fn]                     experience, cite, corr, organ, service, link, arc
HOPS: dict[source_table, fn(row, db) -> trail]    per-source-table walks, e.g. gpu_pool_events
GENERIC_HOP                                      fallback: source row by (table, ref) + corr siblings
```

- `db` is a small port: `query(sql, params) -> rows`. Hub passes its SQLAlchemy engine; `dig` passes
  `ReadOnlyPsql`.
- **One relation for both callers.** Every resolver query names its relation with a schema. Experiences
  come from `orion_scope.temporal_self_event` for Hub and `dig` alike. An unqualified name would read the
  table from Hub (role `postgres`) and the view from `dig` (role `orion_readonly`): two objects. The Hub
  dossier would then carry the unmasked `arm`, and a Hub dossier gets pasted into chat. It must never hold
  what the blind-arm mask hides from Orion. One test greps the resolver SQL for unqualified relation names.
  Another asserts a Hub dossier for a non-self-inquiry `curiosity_run` has no `arm`.
- **A hop the role cannot read is a gap, not an error.** `permission denied` on a hop table becomes a
  `gaps` entry naming the table ("no read grant on reading_durable_turn"). The live eval prints, per hop
  table, `has_table_privilege('orion_readonly', ...)`, so the Hub/`dig` difference is visible.
- **Extending to a new kind of thing on the sky** = add one entry. A new experience kind with no `HOPS`
  entry still gets the generic dossier (row + same-correlation siblings). A CI test makes this explicit.
  It enumerates the real adapter registries: `ADAPTERS` in `orion/temporal_self/sources.py` and
  `HISTORY_ADAPTERS` in `orion/temporal_self/history_sources.py` (an earlier draft named a `READERS`
  symbol that does not exist). Each kind must have a `HOPS` entry, keyed by its source table, **or** be
  listed in `GENERIC_OK` with a one-line reason. The test first asserts both registries are non-empty, so a
  renamed registry fails the test instead of passing over nothing.
- Plain sentences reuse `now_label` for the core phrase and add per-kind templates for the rest. No model.

First hand-written hops, ranked by 7-day volume and by how often a row is red/amber:

| source table | hop |
|---|---|
| `gpu_pool_events` | holder → durable run (`reading_durable_turn`, `durable_run_workflow`); who held the role's cards during the wait; grant/denial reason |
| `attention_*` | loop → its source refs; same-correlation chat turn |
| `metacog_observation` | the triggering turn by correlation; the observation's own reason |
| chat / reading turn | `cockpit_turn_sighting` stages for that correlation (the per-stage turn record) |
| `prediction_*`, `action_outcome` | the prediction or act it scored; `dig act <id>` hint |
| faculty / arcs | `temporal_self_arc` by subject_ref |

### 4. Routes (Hub, read-only)

- `GET /api/inner-sky/explain?ref=<sky ref>` → `SkyDossierV1`. 400 bad ref, 404 not found, 503 no DB.
  Read-only, like the rest of the router. Does **not** call `/temporal-self/now` (that call writes an
  `experience_shown` row; the existing test pinning this stays).
- `/api/inner-sky/events` rows gain `ref` (`experience:<event_id>`) and `corr` (nullable). Additive; the
  only reader is this page.

### 5. Pocket (client only)

- `localStorage` key `orion.sky.pocket.v1`: up to 12 items, each `{ref, title, at, severity, pinned_at}`,
  dropped after 24 h. Only refs and titles are stored; the dossier is fetched fresh when used.
- The iframe posts `{type: "inner-sky:pocket", item}` to the Hub window (same-origin check, as
  `hub-ekg-drawer.js` already does). The Hub owns the tray, shown as small chips above the composer.

### 6. Ask Orion (chat insert)

- Pressing **Ask Orion** on a pocket chip fetches the dossier and inserts a block into the chat box. The
  first line carries the date the dossier was read, so a later reader knows the summary is a snapshot:

```text
> sky: experience:gpu_wait:006ff733dece4f9186431049a51e0b80 · 4:30 PM · normal (granted) · read 2026-11-29
> A background reading run waited 11 min 10 s for the agent GPU, then got it.
> Trail: reading arxiv.org/pdf/2611.12197 (asked by world pulse) · card held by http:anthropic 16 min
> Open further: dig sky experience:gpu_wait:006ff733dece4f9186431049a51e0b80
```

- It is plain message text. No new bus field, no `AttachmentRefV1` change (that model is binary-only and
  `extra="forbid"`; widening it is a consumer-first migration for no gain).
- The chat turn's tool note gains one line: "Lines starting `> sky:` are things Juniper clicked on the
  Inner Sky. `dig sky <ref>` opens one."

### 7. `dig sky <ref>` (Orion's archaeology)

- Same `resolve()`, through `ReadOnlyPsql`. Prints the dossier in `MAX_LINES`; full JSON to the dig file.
- `dig sky corr <id>` lists every experience and turn stage with that correlation id, in time order.
- Every hop it prints is a ref, so Orion can keep walking (`dig sky experience:…`, `dig act …`,
  `dig arc …`).
- Records `record_use(citing_organ="chat", event_id)` for experiences it opens inside a chat turn (see
  question 3).

### UI on the sky

- **Click** pins a selection: comets (screen-space hit test, like `hover()`), feed lines (the easiest
  target, they don't move), organs, services, links (nearest point on the segment), the focus banner.
- A side card shows the dossier: title, plain text, status with the rule that fired, facts, trail (each
  hop clickable), and buttons **Pocket**, **Ask Orion**, **Copy ref**.
- Red and amber items show the `status.detail` line first: that is the "what failed and why" answer.
- Replay mode works the same; refs are stable ids, not screen positions.

## Files likely to touch

```text
orion/sky_trail/__init__.py, refs.py, resolve.py, hops.py     new: grammar, registry, hops
orion/sky_trail/tests/                                       unit + ADAPTERS coverage test
orion/schemas/sky_dossier.py, orion/schemas/registry.py      SkyDossierV1
services/orion-hub/scripts/inner_sky_routes.py               /explain; ref + corr on events
services/orion-hub/static/inner-sky.html, static/js/inner-sky.js     click, side card, postMessage
services/orion-hub/static/js/inner-sky-core.js (+ .test.js)  pocket store (pure), hit tests
services/orion-hub/static/js/sky-pocket.js (new), templates/index.html, static/js/app.js   tray + insert
services/orion-hub/tests/test_inner_sky_explain.py           route tests
services/orion-hub/evals/run_sky_dossier_eval.py             live empty-shell eval
orion/dig/__main__.py, orion/dig/sky.py                      dig sky (Patch 3)
orion/harness/... chat tool note                             one line (Patch 3)
services/orion-hub/README.md, orion/dig/README.md            docs
```

No env keys. No bus channels. No migration. Grants for unreadable hop tables: #4033, #4012.

## Non-goals

- No model-written explanation on the Hub side. Orion explains, in chat, on request.
- No writes from the sky page or `/explain`. No `experience_shown` from looking.
- No per-message tracing of bus links. Links store no message ids; the link dossier says so and lists the
  slow-hop numbers and the experiences of the services at each end.
- No new experience kind. Clicking is not Orion's experience; Orion opening a ref with `dig sky` is, and
  that already has a contract (`record_use`).
- No cross-session sharing of the pocket. It is one browser's scratch tray.

## Acceptance checks

1. `GET /api/inner-sky/explain?ref=experience:gpu_wait:006ff733dece4f9186431049a51e0b80` returns a dossier
   whose trail names the reading seed URL and `requested_by=world_pulse`, and whose status is
   `normal` with rule `granted`.
2. A red `metacog_observation` dossier shows a non-empty `status.detail` taken from its source row.
3. Coverage test: every kind in `ADAPTERS` and `HISTORY_ADAPTERS` is in `HOPS` or `GENERIC_OK`; both
   registries are non-empty; adding a fake adapter fails the test.
4. Eval `run_sky_dossier_eval.py` on live data: 200 events from the last 24 h plus 50 that are 25-30 days
   old (the end about to be pruned), stratified by kind. FAIL if any dossier has an empty `plain`; if any
   dossier breaks the gaps invariant, at any severity; or if a red/amber dossier has no `status.detail` and
   no `gaps` entry saying why. Report, per kind, the share whose trail has at least one hop beyond the row,
   as `hopped/sampled` (denominator printed). Run as the Hub's role and as `orion_readonly`; print the
   per-hop-table grant.
4a. A ref past retention returns 200 with `severity = unknown` and a "past retention" gap, from the route
   and from `dig sky` (unit test with a fake db that returns no row).
4b. `parse_sky_ref` round-trips one real `event_id` per kind (fixture from live data).
4c. Resolver SQL names every relation with a schema; a Hub dossier for a non-self-inquiry `curiosity_run`
   has no `arm`.
5. Browser smoke: click a feed line → side card shows the dossier → Pocket → chip appears above the Hub
   composer → Ask Orion → the `> sky:` block is in the chat box, not sent.
6. Pocket: 13th item drops the oldest; a 25-hour-old item is gone on reload.
7. Patch 3: in a chat turn, Orion runs `dig sky <ref>` and the turn's `cockpit_turn_sighting` shows it;
   an `experience_use` row with `citing_organ='chat'` exists for that event.

## Recommended next patch

**Patch 1: the resolver and the route, no UI.** `orion/sky_trail/` with the ref grammar, `SkyDossierV1`,
the generic hop, the `gpu_pool_events` hop (the worked example above), the coverage test, and
`GET /api/inner-sky/explain`, plus the live eval. Acceptance checks 1-4. It is useful on its own
(`curl` a ref), and it fixes the contract before any UI builds on it.

Then: Patch 2 (click, side card, pocket, Ask Orion insert; checks 5-6), Patch 3 (`dig sky`; it can ship
before the grant decisions, with unreadable hops shown as gaps; check 7), then hand-written hops for the remaining kinds in volume order.
