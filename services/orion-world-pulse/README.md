# orion-world-pulse

Daily world digest: fetches approved sources (`config/world_pulse/sources.yaml`), clusters articles into digest cards, and publishes the digest that Hub turns into reading seeds.

Bring-up, source strategies, curation policy, and rollback: [`docs/world_pulse_dev.md`](../../docs/world_pulse_dev.md).

## Env keys of note

| Key | Purpose |
| --- | --- |
| `WORLD_PULSE_SOURCES_CONFIG_PATH` | Source registry path. |
| `WORLD_PULSE_READ_HISTORY_DB_URL` | Read-only DSN for `world_pulse_read_seed`. The arXiv source skips papers already queued or read. Blank disables that dedupe (logged). |

Full list with defaults: `.env_example` and `app/settings.py`.

## After a restart

`GET /api/world-pulse/latest` answers from this process's own runs. When there are none yet, it answers with the newest stored run (`world_pulse_run`, not a dry run, with a digest), read with `WORLD_PULSE_PG_DSN`. 404 means no run is stored. 503 means the database could not be read. 500 means the newest stored run does not fit the current schema; no older run is served in its place.

## When the gap-fill search brings back nothing

For a section with no news, the run searches the web (Firecrawl `/v2/search`). A search that brings back nothing leaves one line in the run's `warnings`, stored in `world_pulse_run.payload_json`:

- `gap_fill_failed:<section>:<why>`: the search broke, for example `fetch failed: http_410`.
- `gap_fill_empty:<section>`: the search worked and found nothing.

```sql
SELECT created_at, w FROM world_pulse_run, jsonb_array_elements_text(payload_json->'run'->'warnings') w
WHERE w LIKE 'gap_fill_%' ORDER BY created_at DESC;
```

## arXiv source

`arxiv_research` pulls up to 4 new papers a day from cs.AI, cs.LG, cs.CL, q-bio.NC via the official export API (>= 3 s between requests, honest User-Agent), deduped against what Orion already read. See the arXiv section of `docs/world_pulse_dev.md`.

## Tests and evals

```bash
PYTHONPATH=.:services/orion-world-pulse pytest services/orion-world-pulse/tests -q
PYTHONPATH=.:services/orion-world-pulse python services/orion-world-pulse/evals/run_arxiv_source_eval.py --dsn <dsn>
```
