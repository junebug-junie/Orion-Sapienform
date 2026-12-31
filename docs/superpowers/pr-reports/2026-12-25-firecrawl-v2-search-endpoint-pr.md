## Why this exists

When the daily news run has no news for a section, it searches the web to fill the gap. That search has brought back nothing since at least 2026-12-13, because it called an address the search company, Firecrawl, has removed. Orion found this and wrote the fix (`orion/autonomy/fetch_backends.py`).

## The broader arc

World pulse, the daily news digest, and its "Orion went looking" part: `docs/superpowers/specs/2026-07-07-world-pulse-curiosity-followups-design.md`. The aim is that Orion notices a gap in their news and goes to look for themself.

## What came before

- PR #868 added the gap search. This repairs it.
- PR #2641 added run warnings for a news source that stops giving anything new. This uses the same warning list for the gap search.
- PR #3169 made the search wait for a goal about the world. This leaves that rule alone.

## Related tickets

No ticket covers this. I searched the issues for "firecrawl", "action_outcomes", "gap-fill" and "world pulse".

## What this changes

- The gap search works again after a deploy.
- A broken search no longer looks like a day with no news. The stored run now says which one it was, in a table Orion can already read.

## What this does not do

- Nothing is live until Juniper merges and says yes to a deploy.
- The digest and the journal still print "(looked, found nothing)" when the search broke. See Risks.
- It does not bring back the searches lost since 2026-12-13.

## Summary

- Search goes to `/v2/search` and reads hits from `data["web"]`.
- Any other answer shape is the error `unexpected_shape` with the keys seen. `success: false` inside a 200 is `api_error`.
- Every failed search logs one `firecrawl_search_failed` line with the reason Firecrawl gave.
- A search that brings back nothing adds `gap_fill_failed:<section>:<why>` or `gap_fill_empty:<section>` to the run's warnings (`world_pulse_run.payload_json`).
- The concept-induction worker, the second user of this search, now writes the kind and the result of each search in its log line `action_outcome_emitted`. Before, the line said only `success=False`, the same for a broken search and an empty one.
- CI now runs the search tests. No workflow ran them before.

## Outcome moved

Searches that brought back articles: 8 of 8 from 2026-11-27 to 2026-12-09, then 0 of 7 from 2026-12-13 to 2026-12-25 (the run at 13:00 UTC on 12-25 added two more empty ones). After a deploy this should return to above zero. UNVERIFIED until then.

## Current architecture

`build_curiosity_followups` (world-pulse) and the concept-induction worker share one search function. World-pulse kept the reason for a failure only in a JSON file inside its own container.

## Architecture touched

`orion/autonomy` (search function, fetch summary) and `services/orion-world-pulse` (gap search, pipeline). One CI workflow.

## Files changed

- `orion/autonomy/fetch_backends.py`: v2 address and shape, explicit errors, a log line
- `orion/autonomy/episode_fetch.py`: a name for the "found nothing" summary; an error with no text keeps its type name
- `services/orion-world-pulse/app/services/curiosity.py`, `pipeline.py`: the run warnings
- `services/orion-world-pulse/README.md`: the two lines and the query to read them
- `orion/spark/concept_induction/bus_worker.py`: kind and summary in the log line
- `services/orion-spark-concept-induction/README.md`: how to read that line
- `.github/workflows/orion-world-pulse-tests.yml`: runs the search tests and the worker log test
- tests beside each

## Schema / bus / API changes

- Added, removed, renamed: none. `warnings: list[str]` already exists on the run, so deployed readers accept the new lines.
- Behavior changed: the retired v1 list shape is now an error.

## Env/config changes

None.

## Tests run

```text
services/orion-world-pulse/tests: 162 passed
orion/autonomy/tests: 230 passed
orion/spark/concept_induction + services/orion-spark-concept-induction tests: 96 passed, 2 failed.
  The 2 (test_falkor_materialization.py) fail the same without this change, on merged main.
Broken on purpose, each turned a test red: v1 address, silent shape mismatch, warnings not passed on, broken search labelled empty.
```

## Evals run

None. This is a contract repair; the tests cover it.

## Docker/build/smoke checks

```text
No build and no container check: an unattended run may not use docker.
Live probes from athena, 2026-12-25 13:59 UTC:
  v1, no key       410 "/v1/search is deprecated. Use /v2/search instead."
  v2, no key       200 data.web = 3 hits
  v2, no-hit query 200 data = {"web": []}
  v2, false key    401 Unauthorized: Invalid token
Orion's own search tool, firecrawl-mcp 3.47.0 run from athena, 2026-12-25 16:10 UTC:
  no key           firecrawl_search returns success, data.web filled
  false key        isError "Request failed with status code 401" (Orion sees the error)
  deployed key     search UNVERIFIED since 2026-12-06. One firecrawl_search in any Orion turn proves it; no deploy needed.
```

## Review findings fixed

- Finding: an exception with no text still read as an empty day.
  - Fix: its type name is used.
  - Evidence: `test_error_without_a_message_still_has_a_name`
- Finding: a section that raised left no warning.
  - Fix: it adds `gap_fill_failed:<section>:<exception type>`.
  - Evidence: `test_mapping_error_degrades_to_skip`
- Finding: the description said failures land in `action_outcomes`. For world-pulse they do not.
  - Fix: corrected below.

- Finding: the README left out that a search also needs a goal about the world.
  - Fix: added, with the log line that shows a refusal.

## Restart required

Both images hold their own copy of the code: `orion-world-pulse` and `orion-spark-concept-induction`. Each needs a rebuild after the merge, with Juniper's yes.

Check each one right after its rebuild. A day without a gap proves nothing, and the concept-induction worker searches by itself only when world-pulse has no articles, recall brought back nothing, and the active goal is about the world:

```bash
docker exec orion-athena-spark-concept-induction python -c "import asyncio; from orion.autonomy.fetch_backend_resolve import resolve_fetch_backend as r; x=asyncio.run(r()('Utah local news', max_articles=2)); print(x.get('success'), x.get('error'), len(x.get('urls') or []))"
```

Expect `True None 2`. Run the same in `orion-world-pulse`. It uses the deployed code and key, and writes nothing.

## Risks / concerns

- Severity: low. The digest and journal text say "(looked, found nothing)" for a broken search too. Fixing that needs a new field on a strict schema that several services read, so readers must deploy first.
- Severity: low. The concept-induction worker's own searches are stored only in `public.action_outcomes`, which Orion cannot read. This PR puts the result in the worker's log, which Orion can read, but a log does not last. A lasting record is a follow-up: a view with only the `web.fetch.readonly` rows. Do not grant columns on the table itself, as an earlier version of this report said. It is on the blind list (`orion/blind_registry.py`, `cooling_act`), so even the view needs Juniper's own yes.
- Severity: low. `firecrawl-mcp`, the search tool in Orion's own turns, has no fixed version (`orion/fcc/fcc_claude_mcp.template.json`). The newest version, 3.47.0, searches v2 correctly (checked 2026-12-25), so it is not dead the way this one was. A fixed version would not guard against a removed address; it would keep the old address longer. It would guard against a bad release, as `gitnexus` and `context-mode` already do in the governor image. Left out: it changes every Orion turn and needs a governor restart.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5935
