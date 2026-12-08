# Cortex routing audit, 2026-12-01

Slice 1 (2026-12-07, Juniper said yes): room-companion `claude_session.py` and the Graphiti trial client are `decided` on issue #4162. Topic-foundry's LLM client and memory-consolidation classify now call cortex (`topic_foundry_extract`, `memory_turn_classify`). Recall, mind, durable-runs, and vision-council stay unreviewed on that issue. The tables below are the 2026-12-01 census; they are not rewritten.

Juniper asked two things: who uses cortex-orch / cortex-exec and who does not, and a check that stops new code from going around cortex without a reason. This file is the audit. The check is `scripts/check_cortex_routing.py` with its registry `config/integration/cortex_routing.yaml`.

## The short answer

Most of Orion's thinking does not go through cortex.

The 2026-12-01 snapshot, over the 7 days before that date: the model gateway answered 47,061 calls. Only 8,861 of them (19%) came from cortex-exec. Of those, only 4,878 carried a verb name.

That window moves every day. The post-pull `CENSUS_VIEW` step keeps the current census: the view `public.cortex_routing_census_7d` (issue #4261, `scripts/sql/2026-12-07_cortex_routing_census_7d.sql`). Reading it recomputes the same grouping. Orion, as `orion_readonly`:

```sql
SELECT holder, path, calls, calls_with_verb, tokens,
       call_share, cortex_exec_call_share, window_start, window_end,
       calls_missing_tokens, token_share
FROM cortex_routing_census_7d
ORDER BY calls DESC;
```

`cortex_exec_call_share` is the same on every row: calls whose `holder` is `cortex-exec`, divided by all calls in the window. That is the "19%" number, recomputed. It does not include `cortex-orch`. Those calls stay on their own row. `calls_with_verb` counts rows whose `verb` is not empty and not null. `tokens` is `sum(coalesce(prompt_tokens, 0) + coalesce(completion_tokens, 0))`. A null side counts as 0, so the row stays in the sum. The 2026-12-01 "83% of all tokens" line used `prompt_tokens + completion_tokens` with no coalesce, which drops a row when either side is null. So `tokens` is a lower bound: a null side adds 0, not its real count. `token_share` is that row's `tokens` divided by all `tokens` in the window, with the same coalesce. It recomputes the "83% of all tokens" line: `http:anthropic` was 82.7% on 2026-12-08 with the coalesce (82.4% without it). `calls_missing_tokens` counts rows where either token column is null. A `tokens` of 0 with `calls_missing_tokens` of 0 was measured as zero. A `tokens` of 0 with `calls_missing_tokens` equal to `calls` means no token figure was stored. A small count is normal: on 2026-12-08, 692 of 54,420 calls (1.3%) had a null side, 288 on `http:anthropic` and 47 on `cortex-exec`, and no group had `tokens` 0 with real calls. So `calls_missing_tokens` guards against a recorder that stops metering; it is not a fault signal at that base rate. `token_share` is a share of metered tokens, not of cost. Read it with two rules. First: if every row's `token_share` is null, `sum(tokens)` over the window is 0, so no call in the window stored a token figure, and `calls_missing_tokens` equals `calls` on every row. That is the recorder signal: look at metering before you read any token number. `call_share` stays valid then, because it does not use tokens. Second: a row with `calls_missing_tokens` above 0 holds a lower bound, and every row's `token_share` is divided by a total that is short by those unmetered calls. Quote `calls_missing_tokens` next to any `token_share` you quote. The view keeps those rows, because dropping them would also drop their metered tokens and their calls. What a normal `http:anthropic` `token_share` looks like: over the 7-day windows ending 2026-11-15 to 2026-12-08 (one per day, at 03:12Z), it stayed between 0.77 and 0.85, and was 0.8271 on 2026-12-08. That one row holds most of the tokens, so a small change there moves every other row's `token_share`. `call_share` is that row's calls divided by all calls in the window. `window_start` is `now() - interval '7 days'` and `window_end` is `now()`, the same clock the counts used. Copy both with any share you quote. The row filter is `recorded_at > window_start AND recorded_at <= window_end`.

What a normal `cortex_exec_call_share` looks like: computed back over the windows ending 2026-11-15 to 2026-12-08 (one per day), it stayed between 0.165 and 0.215, and was 0.1907 at 2026-12-08T03:12Z. Single days ranged 0.13 to 0.25. That is an observed range, not a target. Zero rows, a share of 0 or null, or a share outside 0.10 to 0.30 means look at the recorder before reading it as a routing change. An empty view is valid SQL, so check `count(*) > 0` first.

`holder` on a bus call is whatever `source.name` the caller put on its envelope. A service that renames itself shows up as a new holder and its old row drops away, with no change in behavior. Compare row names across windows before calling a new holder a new caller (issue #4641 is about the same split on HTTP names).

CREATE VIEW and GRANT stay off the migration auto-apply allowlist: a view body is a SELECT, and `scripts/apply_post_pull_migrations.py` refuses SELECT. The sky-trail `READONLY_VIEW` step applies `orion_scope.substrate_action_outcomes` only (`scripts/check_orion_readonly_view_live.py`). It does not apply this file. A separate post-pull step, `CENSUS_VIEW`, runs `scripts/check_cortex_census_view_live.py --deploy` after every deploy run on the host that has sql-db (issue #4639). When `to_regclass('public.cortex_routing_census_7d')` is null, or `orion_readonly` cannot SELECT the view, that step applies the SQL file below and checks again. It logs one `CENSUS_VIEW ok|applied|failed|skipped` line. Two failures in a row show up at session start (`scripts/check_rebuild_log.py`). Kill switch `ORION_POST_PULL_CENSUS_VIEW=0`. The view reads `llm_call_usage` with the caller's rights, so the table grant from issue #4164 has to already be in place (`scripts/sql/2026-12-02_grant_orion_readonly_llm_call_usage.sql`). The step does not apply that file. When the base-table grant is missing it logs `CENSUS_VIEW failed reason=base_grant_missing`, names the file, and changes nothing. A plain run of `python3 scripts/check_cortex_census_view_live.py` (read-only, as `orion_readonly`, through `scripts/orion_sql_read.py`) prints one dated line. The view share and the hand count come from one statement, so both use the same `now()`. Exit 1 means missing, empty or mismatch. Exit 2 means the read failed, for example permission denied. Checked live 2026-12-08T05:06:11Z, and that line is posted on issue #4639: `ok 2026-12-08T05:06:11Z as orion_readonly: to_regclass not null, rows=14, calls=55624, cortex_exec_call_share=0.190403 hand_count=0.190403 match=yes`. The step runs this command when the view is missing:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-07_cortex_routing_census_7d.sql
```

Snapshot of 2026-12-01, kept so the narrative below still has its numbers:

- 11,488 calls (24%) were Claude Code chat turns (FCC). That route is a decision, not drift. It is also 83% of all tokens.
- 22,381 calls (48%) came from 9 services that call the gateway on the bus themselves.
- 4,331 calls (9%) came over the gateway's OpenAI-style HTTP door with no caller name. Checked 2026-12-02: about 550 a day are AI Town (its containers run on circe, and its route is `quick_background`, set in `services/orion-ai-town/scripts/wire_llm_gateway.sh`; Node code, which the check cannot read). The rest come in bursts on the `memory_distill` route (2,051 on 11-24, 454 on 12-01): operator scripts such as `scripts/memory_supersede_pass.py`, which `scripts/check_leased_lane_callers.py` covers.

## What "going through cortex" buys

A call through cortex becomes a traced verb. The bus carries a verb request and result, a cortex result, cortex-exec grammar atoms, and an rpc_health hop timing.

A direct call is not invisible. The gateway writes one row per call to `llm_call_usage` (tokens, time, route, the correlation id if the caller sent one, and in `holder` the calling service for bus calls only; on the HTTP doors, as of this audit, `holder` is a fixed label, `http:openai` or `http:anthropic`, that names no caller). What a direct call loses is the "why": no verb says what Orion was doing, and no result event says what came back. After #4260 a client that sends `X-Orion-Caller` is named in `holder`; a client that does not send it still shares the door label.

## Live traffic per caller (7 days)

Current rows come from `cortex_routing_census_7d` (query in the short answer). The table and the raw block below are snapshots from 2026-12-01 and 2026-12-02. They are not a second source.

The view groups `llm_call_usage` by `holder` and `path`. For a bus call, `holder` is the `source.name` the caller put on its envelope (`services/orion-llm-gateway/app/main.py`, `holder = typed_req.source.name`). For an HTTP call it is the door's fixed label (`HOLDER_OPENAI`, `HOLDER_ANTHROPIC` in `services/orion-llm-gateway/app/pool_placement.py`); only an operator eval can override it, with the `x-orion-operator-holder` header. So the two `http:` rows below are doors, not callers; the names in the first column come from the 2026-12-01 investigation, not from the table. Decision, ref: #4260: a client may send `X-Orion-Caller` and the holder becomes `<door>/<name>`; no header still keeps the door label. The rows below are the snapshot from before that.

| Caller | Path | Calls | With a verb name | Million tokens |
|---|---|---|---|---|
| Claude Code chat (FCC) | HTTP, Anthropic style | 11,488 | 0 | 536.8 |
| cortex-exec | bus, through cortex | 8,861 | 4,878 | 73.5 |
| orion-recall | bus, direct | 5,514 | 0 | 1.7 |
| orion-mind | bus, direct | 5,169 | 0 | 18.1 |
| unnamed (AI Town, plus operator scripts) | HTTP, OpenAI style | 4,331 | 0 | 5.2 |
| orion-topic-foundry | bus, direct | 4,035 | 0 | 2.3 |
| vision-council | bus, direct | 3,771 | 0 | 7.8 |
| Hub retro planner | bus, direct | 1,363 | 0 | 2.1 |
| orion-memory-consolidation | bus, direct | 802 | 0 | 0.4 |
| cortex-orch | bus, direct (inside cortex, outside any verb) | 744 | 0 | 0.6 |
| Hub retro watch | bus, direct | 362 | 0 | 0.4 |
| Hub (other) | bus, direct | 273 | 0 | 0.1 |
| orion-durable-runs | bus, direct | 263 | 0 | 1.4 |
| dream | bus, direct | 85 | 0 | 0.0 |

The query the view recomputes: `select holder, path, count(*), count(*) filter (where verb <> ''), sum(prompt_tokens+completion_tokens) from llm_call_usage where recorded_at > now() - interval '7 days' group by 1,2`. The view keeps that grouping. It counts a null token side as 0, it counts those rows in `calls_missing_tokens`, and it also requires `recorded_at <= now()`. It adds `call_share`, `cortex_exec_call_share`, `window_start`, and `window_end`. It does not filter `recorder`. The ledger's own "totals over time" rule is `recorder = 'gateway'`; `harness_relay` is retired, so the two match while only gateway rows are written.

Raw output of that query (plus `order by 3 desc`), rerun 2026-12-02T09:36Z as postgres, kept so a reader can see what the window looked like then. The table above is the 2026-12-01 run; by the next morning recall had fallen from 5,514 to 2,606. Columns: holder | path | calls | with a verb | tokens. Today's numbers are the view, not this block.

```text
http:anthropic|http_anthropic|11868|0|566827577
cortex-exec|bus_rpc|8711|4878|76515495
orion-mind|bus_rpc|5156|0|18884337
http:openai|http_openai|4437|0|5314225
orion-topic-foundry|bus_rpc|3989|0|2286505
vision-council|bus_rpc|3840|0|7903017
orion-recall|bus_rpc|2606|0|903907
orion-hub-retro|bus_rpc|1305|0|2025788
orion-memory-consolidation|bus_rpc|765|0|380944
cortex-orch|bus_rpc|712|0|588560
orion-hub-retro-watch|bus_rpc|356|0|426762
orion-durable-runs|bus_rpc|259|0|1768934
hub|bus_rpc|249|0|133020
dream|bus_rpc|72|0|39904
```

`orion_readonly` can read `llm_call_usage` (issue #4164, applied). The same role can read `cortex_routing_census_7d`. The view uses the caller's rights, so it keeps working only while that table grant stays.

Two things this shows that the code alone does not:

1. Even cortex-exec sends 3,983 calls a week with no verb name (its side calls, for example the pre-turn appraisal and the current-turn signals). They are on the rail but carry less trace than a verb step.
2. Several registered direct callers made zero calls this week: agent-council, the memory crystallizer's concept-relation resolver, juniper-affective-state (container not running), and graph-compression (broken, #4139).

## Who uses what, in code

Generated by `python3 scripts/check_cortex_routing.py --report`. "Uses cortex" counts files that name a cortex channel, a cortex contract class, or import a cortex client. Contract and catalog code (`orion/schemas`, `orion/core`, `orion/signals`) is left out of that count.

| Where | Verdict | Uses cortex (files) | Direct model calls (files) |
|---|---|---|---|
| orion-actions | cortex only | 4 | 0 |
| orion-agent-council | bypass only | 0 | 1 |
| orion-cortex-exec | the rail itself | 5 | 0 |
| orion-cortex-gateway | cortex only | 3 | 0 |
| orion-cortex-orch | mixed | 9 | 2 |
| orion-dream | mixed | 2 | 1 |
| orion-durable-runs | mixed | 2 | 2 |
| orion-embodiment | cortex only | 1 | 0 |
| orion-graph-compression | bypass only | 0 | 1 |
| orion-graphiti-adapter | bypass only | 0 | 1 |
| orion-hardware-watch | cortex only | 1 | 0 |
| orion-harness-governor | cortex only | 2 | 0 |
| orion-hub | mixed | 13 | 5 |
| orion-juniper-affective-state | bypass only | 0 | 1 |
| orion-llama-cola-host | the rail itself | 0 | 0 |
| orion-llamacpp-host | the rail itself | 0 | 0 |
| orion-llamacpp-neural-host | the rail itself | 0 | 0 |
| orion-llm-gateway | the rail itself | 0 | 0 |
| orion-memory-consolidation | mixed | 1 | 1 |
| orion-mind | bypass only | 0 | 1 |
| orion-recall | bypass only | 0 | 1 |
| orion-room-companion | bypass only | 0 | 1 |
| orion-thought | cortex only | 5 | 0 |
| orion-topic-foundry | bypass only | 0 | 1 |
| orion-vision-council | mixed | 1 | 2 |
| orion-vllm-host | the rail itself | 0 | 0 |
| orion/autonomy | cortex only | 1 | 0 |
| orion/cognition | cortex only | 2 | 0 |
| orion/curiosity | cortex only | 1 | 0 |
| orion/harness | bypass only | 0 | 2 |
| orion/journaler | cortex only | 1 | 0 |
| orion/memory | bypass only | 0 | 1 |
| orion/memory_graph | cortex only | 1 | 0 |
| orion/spark | cortex only | 2 | 0 |

Direct model calls, by file:

| File | Rails | Status | Reason |
|---|---|---|---|
| services/orion-agent-council/app/llm_client.py | bus_gateway | unreviewed | Agent council's own gateway client. |
| services/orion-cortex-orch/app/decision_router.py | bus_gateway | unreviewed | Auto-depth router: a 5 s classifier that picks a verb before any verb runs. Off by default (AUTO_ROUTER_LLM_ENABLED=false). |
| services/orion-cortex-orch/app/memory_extractor.py | bus_gateway | unreviewed | Memory annotation call made from inside cortex-orch, outside any verb, so no verb trace. |
| services/orion-dream/app/llm.py | bus_gateway | unreviewed | Dream cycle REM recombination: one short background-lane call per replay pair (channels.yaml, 2026-09-25). |
| services/orion-durable-runs/app/core_page_fold.py | bus_gateway | unreviewed | Nightly core memory page fold. Runs inside a durable run, which carries its own GPU pool hold. |
| services/orion-durable-runs/app/runner.py | bus_gateway | unreviewed | memory.episode_distill calls the gateway under the run's GPU pool hold (channels.yaml, 2026-10-02). |
| services/orion-graph-compression/app/summarizer.py | bus_gateway | unreviewed | Region summaries. Broken: it sends kind chat.request.v1, which the gateway refuses, and compression_artifacts is empty live (2026-12-01). #4139. |
| services/orion-graphiti-adapter/scripts/graphiti_trial_clients.py | http_model | unreviewed | Graphiti engine trial (operator script): OpenAI client on the gateway passthrough with a pool hold. Not live cognition. |
| services/orion-hub/scripts/concept_relation_classifier.py | bus_gateway | unreviewed | Typed concept-relation edge classifier in the Hub. |
| services/orion-hub/scripts/curiosity_finding_register.py | bus_gateway | unreviewed | Labels each finished curiosity turn's finding and novelty. |
| services/orion-hub/scripts/fcc_claude_bridge.py | claude | decided | Hub agent-claude mode spawns FCC turns; fcc_motor.py is adapted from it. Same FCC decision. |
| services/orion-hub/scripts/retro_planner.py | bus_gateway | unreviewed | Retro game tactical choice. |
| services/orion-hub/scripts/retro_watch.py | bus_gateway | unreviewed | Orion watches the game screen while a person plays. |
| services/orion-juniper-affective-state/app/vision_backend.py | bus_gateway | unreviewed | VL read of Juniper's affect from clip frames (channels.yaml, 2026-08-26). |
| services/orion-memory-consolidation/app/classify.py | bus_gateway | unreviewed | Memory consolidation classifier. |
| services/orion-mind/app/llm_client.py | bus_gateway | unreviewed | orion-mind's model calls. Mind runs are started by cortex-orch (mind_runtime.py), but the calls inside skip cortex-exec. |
| services/orion-recall/app/lived_rewrite.py | bus_gateway | unreviewed | Lived-memory query rewrite: one quick_turn call per chat turn (#3534). Latency-sensitive. |
| services/orion-room-companion/app/claude_session.py | claude | unreviewed | The social-room Claude companion runs 'claude -p' and speaks as itself, not as Orion. Audit recommends decided (it is not Orion's cognition); needs Juniper's yes. |
| services/orion-topic-foundry/app/services/llm_client.py | bus_gateway | unreviewed | Topic foundry's own gateway client. |
| services/orion-vision-council/app/foveal_probe.py | bus_gateway | unreviewed | Manually triggered foveal caption probe. |
| services/orion-vision-council/app/main.py | bus_gateway | unreviewed | Vision council's raw model call (_call_llm_raw). |
| orion/harness/fcc_motor.py | claude | decided | Unified chat turns run Claude Code (FCC) under the harness governor. Juniper's decision (2026-12-01). The gateway still records each call with the turn's correlation id. |
| orion/harness/fcc_warm_pool.py | claude | decided | Warm Claude Code processes for the same FCC chat turns. Same decision as fcc_motor.py. |
| orion/memory/crystallization/concept_relation.py | bus_gateway | unreviewed | Concept-relation resolver for memory crystallization. |
## What I recommend for each direct caller

Move to cortex first. These are background work with real volume and no tight latency budget:

- orion-topic-foundry (4,035 calls a week).
- orion-memory-consolidation classify (802).
- The Hub's concept-relation classifier and curiosity finding register, and the crystallizer's concept-relation resolver.
- dream REM recombination (85).

These need a design decision before they move:

- orion-recall lived rewrite (5,514). One call on every chat turn. Routing it through orch and exec adds two bus hops to each turn.
- orion-mind (5,169). cortex-orch already starts the mind run, but the calls inside it skip cortex-exec. A cheaper middle step: have mind set `options.verb` on each call, so the gateway row at least names what it was for.
- vision-council (3,771). Its calls carry images. Cortex carries image attachments in code (`orion/schemas/cortex/contracts.py` `attachments`; cortex-exec `_attachments_from_ctx`). UNVERIFIED live.
- orion-durable-runs (263). The run already holds a GPU pool hold and passes it to the gateway. Cortex does not carry a caller's hold: nothing in cortex-orch, cortex-exec or the cortex schemas names one (code search, 2026-12-02). So these stay off cortex until it does (#4162).
- Hub retro planner and retro watch (1,725). Game timing.
- cortex-orch's auto-depth router and memory extractor (744). They run inside cortex but before or outside any verb.

Mark these decided (needs Juniper's yes):

- The social-room Claude companion. It speaks as Claude, not as Orion, so it is not Orion's cognition.
- The Graphiti trial client. An operator trial script, not live cognition.

Broken: graph-compression's summarizer can never get an answer, and it has never written a summary (#4139).

## How the check works

The trigger is the act, not the service. A service that never asks a model for text is never touched. A runtime file that builds a direct model call fails CI until either:

1. the call goes through cortex (a `CortexClientRequest` on `orion:cortex:request`, or a `CortexExecRequestPayload` on `orion:cortex:exec:request*`), or
2. the file gets an entry in `config/integration/cortex_routing.yaml` with status `decided` and a reason. CI prints each new decided entry so a reviewer reads it.

The 21 callers this audit found that nobody decided on are entered as `unreviewed`. That status is allowed only for entries that already existed on main. A new entry cannot use it, and an existing entry that gains a new kind of model call must become `decided`. When a caller moves onto cortex, its entry goes stale and the check fails until the entry is deleted. So the list of files can only shrink, or grow by a written decision.

What it reads: Python string constants and names, by AST (docstrings and comments never count), in `orion/` and `services/*/`, minus tests and evals (evals have `scripts/check_leased_lane_callers.py`).

What it does not see:

- A new file that reuses a client file already on the list. Only the file that builds the request is listed. Today 22 files import a listed client (for example the four topic-foundry modules that use its `llm_client.py`, and the Hub's `main.py` reaching the gateway through `curiosity_finding_register`). curiosity-peer reaches Claude by asking room-companion on the bus. For a bus caller, the live census is the gateway's `llm_call_usage.holder` column, rolled up for Orion in `cortex_routing_census_7d`: a new service shows up there under its own name. For an HTTP caller there is no live census today: `holder` is the fixed door label, so a new HTTP caller (a new AI Town container, a new script on the OpenAI door) joins the `http:openai` row unseen. Correction 2026-12-02 (Orion, review 3): an earlier version of this file said `holder` covered both. Decision 2026-12-07 (Juniper, ref: #4260): record a client header, not one API key per caller. `X-Orion-Caller: <name>` is stored as `<door>/<name>` (`http:openai/ai-town`). No valid header keeps the door label. Operator evals keep `X-Orion-Operator-Holder`. A client that does not send the header (AI Town's upstream clone, as of this decision) still shares the door row.
- Top-level `scripts/` (four direct callers today). `scripts/check_leased_lane_callers.py` already gates those.
- Code that is not Python. AI Town is Node; its gateway calls are most of the 4,331 unnamed HTTP calls. The gateway records which HTTP caller sent a call only when that client sends `X-Orion-Caller` (see the bullet above). AI Town does not send it yet, so a change in AI Town's traffic is still not visible per caller.
- Top-level `scripts/` (operator tools run by hand). This is a scope choice, not a decision about cortex. `scripts/check_leased_lane_callers.py` covers them, and its rule is about GPU holds and lanes, not tracing. So the `memory_distill` bursts (for example `scripts/memory_supersede_pass.py`, run by hand; no timer or cron found) have no cortex status anywhere. Whether such passes should run as cortex verbs is open in #4162.
- cortex-exec's own calls. It is a zone, so the check never flags it. About 3,900 of its calls a week carry no verb name (metacog 2,108, agent 1,646). Tracked in #4163.
- A path or envelope kind built from pieces at runtime.
- Perception models that are not text generation through the gateway (whisper, embeddings, the vision host's own captioner).
