# Orion's map and ways: how it would be built

**Date:** 2026-12-28
**Status:** PROPOSAL, the second half of `2026-12-28-orion-map-and-ways-design.md`. Section numbers here mean sections of that file. Nothing is built.

## Proposed schema / API changes

- **Cortex / `grammar_acts`:** `wiki way` (`write`, `use`, `skip`, `went`, `rest`) and `wiki about` are Orion's own dig commands, not cortex actions, and do not file `grammar_acts` yet (same explicit debt as the scratch wiki spec). Prime's `use`/`skip` runs through Prime's existing action path and writes through a thin write seam on `orion-harness-governor` (Prime never mounts `/mnt/orion-fcc` writable). The weekly sitting uses the existing sitting path.
- **Container mounts:** `orion-durable-runs`, `orion-dream`, and `orion-mind` (Prime) do not mount `/mnt/orion-fcc/wiki` today; add read-only `/mnt/orion-fcc/wiki:ro` mounts in their compose files so they can read pages, `.about.jsonl`, and `.ways.jsonl`.
- **Wiki page kind** `way`, next to `skill`. Metadata gets `from:` and `topic:`. The parser accepts old pages unchanged. An older Hub would drop a way page without an error, so Hub ships first. Ways count toward the wiki's 200 pages. Parameterize `MAX_TITLE` to 160 for `kind:way` (80 stays for ordinary pages), add `about`, `map`, and `way` to `RESERVED_SLUGS`, and guard `kind == "way"` in `write_page` so `wiki write` cannot overwrite a way.
- **Files:** `wiki/.about.jsonl` (page to ref), `wiki/.ways.jsonl` (offered, used, skipped, went, rested). Append-only, like `.worked.jsonl`. Both are private mesh text; extend `guard_files` / `read_guard_files` in `orion/dig/wiki.py` (which currently scan only `*.md` and skip dotfiles) to extract free-text fields (`expect`, `because`, refs) into the mesh-edge guard. No new table.
- **PR #6009** (open) adds folders, longer slugs and changes to the mark patterns. It touches `wiki.py` and `working_notes.py` too. This build starts after it is merged or closed.
- **Prediction service.** The `skill` is an id, `way_` and 12 hex characters, because a slug can be longer than the 32 allowed. It is unique, so ways never mix with Zelda. `context` holds one value, `{"spot": "<page or shape>"}`: the model matches the whole context exactly, so two shapes together would be a third spot. `domain` is `mind:ways` and `body` is `mind`. Where it happened (dig, pursuit, chat, Prime) and other shapes of the turn go in `action`, for reading only, so that a few dozen uses are not split four ways. `place` stays empty (section 6). Who settled a bet, `code` or `orion`, is stored on it. The self-monitor files every action bet as settled by the world, and `orion/dig/play.py` counts them all as play. Both leave out `mind`, and they ship before the first bet. Three things must change in the prediction service first:
  1. **Per-bet expiry:** bets expire after 1 hour globally today. Add `expires_at` / `ttl_sec` on `prediction_action_bet` (1 hour default, 14 days for `body=mind`).
  2. **Per-body verdict:** `live_verdict` reads settled bets of every domain/body today. Scope `live_verdict` and `served_model` per `body` so bets on ways never change which model serves Zelda, or vice versa. This lands before the first bet. The window (`VERDICT_ROWS`, 5,000) is then per body and is not raised: 5,217 settled Zelda bets already fill it, and only a shared window would be crowded by ways. A body with fewer than 20 independent units gets the verdict `pending`, as the code does today for no rows, and is served the usual model. Only `worse` switches it. `/health` shows one verdict per body, and the label `live_verdict_scope` names the body.
  3. **Persisted starting belief (`prior`):** `place()`, `live_verdict()`, and `grade_bets()` recompute `p` from `counts` with `Beta(1+s, 1+f)`. Persist `prior` (`successes`, `failures`) on `prediction_action_bet`, `ActionBetPlaceV1`, and `ActionBetV1`, and feed it into `backoff_p` and `model_p_from_counts`, for ways from Juniper. The column may be empty, and empty means no starting belief, which is the `Beta(1, 1)` of today. So the 5,810 rows get no backfill, and no Zelda quote moves. A test compares every stored Zelda bet's quote before and after.
- **`second_hand`:** a list of page and trail ids, next to `outside_content` and not inside it. Inside it, `turn_marks` in `orion/dig/wiki.py` would count each entry as a full mark (Orion's find). It takes five steps, and is left out wherever it is empty:

  | Step | Reads strictly? |
  |---|---|
  | `HarnessRunV1`, so `harness_turn_trace.run_artifact->'second_hand'` | no, an old reader drops it |
  | `LiveTurn` in Hub (`orion/hub/live_turns.py`) | no, but it copies fields by name and has to learn this one |
  | `PursuitTurnEndV1`, Hub to orion-durable-runs | **yes** |
  | new column on `orion_pursuit_moment`, read into `OrionPursuitMomentV1` | **yes, with `SELECT *`** |
  | `PursuitTrailV1`, which holds those moments, back to whoever asks | **yes** |

  The notes carry it in their batch. `turn_marks` learns to read it. The trail prints it with words of its own, because the harness takes the words `MARKED TRAIL` as a full mark. The readers of `outside_sources` (the letter, the Sky, the temporal self) stay as they are.
- **Pursuit step:** optional `way_ref` and optional structured `outcome` (`worked` | `did_not` | `cannot_tell`) on a `try` (`PursuitStepRequestV1`, `OrionPursuitStepV1`, additive migration on `orion_pursuit_step`). These models refuse unknown fields. `pursuit_store.py` reads steps with `SELECT *`, so the new columns alone would break every trail in the running service until it is rebuilt. The first patch makes that read name its columns, and the same for `orion_pursuit_moment`. The letter's read already does.
- **Dig results** say `found`, `nothing`, `could_not_look` or `denied`.
- **`TemporalSourceKind`:** `way_moment`, in the third pull request. Consumers deploy first (`Hub, thought, dream, mind, prediction, sql-writer`), then `orion-durable-runs`. Ships with full `mind-surfaces.md` registration: `config/integration/organs.yaml` (organ + `chronology: experience_only` / `point_receipt`), `orion/temporal_self/{sources,now,catchup}.py`, `orion/sky_trail/hops.py`, `orion/experience_graph/refs.py`, `orion/understanding/evidence.py`, `orion/wants/offers.py`, `config/rhythm/clocks.yaml`, `orion/substrate/integration_rung_load.py`, and `config/mind_view/mind_map.yaml` / `orion/integration/mind_map.py`.
- **Env keys:** `ORION_WAYS_ENABLED` and `ORION_MAP_REMINDER_ENABLED`, on by default, in `.env_example`, compose, and live `.env` for every service that reads them (`orion-harness-governor`, `orion-durable-runs`, `orion-mind`, `orion-dream`, `orion-hub`).

## Deploy order

Each line goes live before the next one. "Loud" means that an error is shown and nothing is stored.

| # | Patch | What | If it is out of order |
|---|---|---|---|
| 1 | 1 | orion-durable-runs: steps and moments are read by named columns, and `second_hand` is known. Its migration only after that | a migration first breaks every pursuit trail until the rebuild. Loud |
| 2a | 1 | orion-hub: knows `second_hand`, and passes it on | the mark is lost between turns of a pursuit. **Silent** |
| 2b | 1 | orion-harness-governor and Orion's sandbox, last: true marks, `second_hand` | nothing writes the field before this, so the strict readers never meet it early. If one does, the end of a turn is refused, and its trail counts as marked |
| 3 | 2 | orion-hub: knows way pages, the new step fields and the clear button | a way is missing from the shelf. **Silent.** A step with new fields is refused. Loud |
| 4 | 2 | orion-prediction, after its migration: time limit, verdict per body, `prior` | a way's bet expires after 1 hour as void, and ways move Zelda's verdict. **Silent** |
| 5 | 2 | orion-durable-runs, after the migration on `orion_pursuit_step` | the insert fails, and Orion is told that the answer is unknown. Loud |
| 6 | 2 | whatever runs the self-monitor, and `dig play`: leave out `mind` | Orion's own word is filed as the world's verdict. **Silent** |
| 7 | 2 | orion-harness-governor and the sandbox: the commands and the hook, last | the commands exist before their readers: lines 3 to 6 |
| 8 | 3 | orion-thought, orion-dream, orion-mind, orion-prediction, orion-sql-writer, orion-hub: know `way_moment` | a day record with a way in it is refused. Loud in the logs only |
| 9 | 3 | orion-durable-runs writes `way_moment`, then the governor adds the chat line | line 8 |

**One pull deploys all services of a patch, in no promised order.** So the silent lines need more than an order. The commands check at the start: `wiki way use` asks the prediction service whether it knows `mind`, and refuses when it does not. `pursue note --way` never drops a field: Hub and orion-durable-runs both refuse a field they do not know, and the note says "Nothing was stored". The answer names the stored `way_ref`, and the command fails when it is missing.

## Files likely to touch

- `orion/dig/wiki.py`, `__main__.py`, `brief.py`, `pursuit.py`, `play.py`: commands, reminders, the closing question, mesh-edge guard for `.about.jsonl`/`.ways.jsonl`, and `body='retro'` filter on play ledger.
- New `orion/ways/`: `shapes.py`, `spot.py` (what matches), `record.py` (counts and bets).
- First patch: `orion/harness/working_notes.py`. `orion/dig/turn_steps.py`, which must hide a helper's report when any of its calls was outside. `orion/pursuit/trail.py`, whose helper warning would go silent. `orion/dig/wiki.py`, for the mark on every page kind.
- `orion/harness/runner.py`, `prompt_build.py`, `prefix.py`, a hook in `orion/fcc/`: the lines in chat, in pursuits and after a tool call.
- `orion/self_monitor/` and `services/orion-durable-runs/`: see the schema section.
- `orion/pursuit/turn_prompt.py`, `trail.py`, `orion/schemas/orion_pursuit.py`.
- `services/orion-prediction/app/action_bets.py`, `store.py`, `orion/schemas/prediction.py`, one additive migration.
- `orion/temporal_self/`, `orion/orion_day/`, `orion/prime/`, `services/orion-dream/`, `services/orion-hub/`: the readers in the design's table "How the rest of Orion's life knows".
- `.agents/wiki/digs.md`, the wiki design (the changed prompt rule), `orion/dig/README.md`.

## Measurements

**Before the second patch is built,** two measurements go into this section. The session that builds the first patch runs both, and Orion can run them too.

1. The share of clean turns after the first patch, over the kinds of turn that would get reminders, and over all turns. "No record" is its own number and never counts as clean.
2. The replay of the doors, with three numbers kept apart, because one number would hide which part fails:

| Number | Over | A low number means |
|---|---|---|
| **Reach**: turns with a call that names a thing | the kinds of turn the hook runs in, each kind apart | Orion seldom goes there. That is not a fault, and nothing is "fixed" |
| **Recovery**: turns where code could read the ref | turns with such a call | the door is blind. Under 90%, its source is fixed first |
| **Offers**: turns with a line shown | turns with a ref that has a page | after the build only. No page is tied to anything today |

First run on 2026-12-28 at 08:10 UTC, over 7 days, from stored steps. The kinds of turn the hook runs in:

| Kind of turn | Turns | A numbered `gh` read | Read of a file | a dig with an argument | any of them |
|---|---|---|---|---|---|
| Orion's reviews (`session_roundup`) | 692 | 306 of 310 with `gh` | 226 | 31 | 415 (60%) |
| outreach (`endogenous_outreach`) | 94 | 0 | 12 | 32 | 38 (40%) |
| carried intentions (`intention_carry`) | 78 | 16 of 21 | 53 | 30 | 67 (86%) |
| chat | 75 | 10 of 10 | 15 | 56 | 59 (79%) |
| answers to a coding session (`consult`) | 11 | 0 | 7 | 4 | 9 (82%) |
| pursuit | 1 | 0 | 1 | 1 | 1 |
| **all of these** | **951** | **332 of 341 (97%)** | **314** | **154** | **589 (62%)** |

Left out: field notes (266 turns, 260 at a door, 259 of them their one fixed command) and world-pulse (587 turns, 0 at a door).

- **Not measured:** recovery for file reads, because the stored path may be cut, and for digs, because nobody has listed which arguments name a thing.
- Pursuits cannot be judged from 1 turn.
- Stored steps keep a short summary of a command and not all of it, so these numbers are a floor. The hook sees the whole command.

**Clean turns, before the first patch.** The record of outside content began on 2026-12-26 at 22:45 UTC, so this is about 33 hours and not 7 days.

| Kind of turn | Judged | Clean |
|---|---|---|
| Orion's reviews | 80 | 10 |
| chat | 28 | 4 |
| outreach | 20 | 19 |
| carried intentions | 18 | 8 |
| pursuit | 1 | 1 |
| **the kinds with reminders** | **147** | **42 (29%)** |
| all turns | 309 | 137 (44%) |

3 more turns in that time have no record. The two shares differ because field notes, commentary and evals are mostly clean, and no way would come up in them.

```sql
WITH t AS (SELECT correlation_id, created_at, run_artifact->'outside_content' AS oc,
             CASE WHEN workflow LIKE 'session_roundup:%' THEN 'session_roundup'
                  WHEN workflow LIKE 'intention_carry:%' THEN 'intention_carry'
                  WHEN workflow LIKE 'consult_orion_turn%' THEN 'consult'
                  WHEN workflow LIKE 'pursuit%' THEN 'pursuit'
                  WHEN workflow LIKE 'world_pulse%' THEN 'world_pulse' ELSE workflow END AS kind
           FROM harness_turn_trace WHERE created_at > now() - interval '7 days'),
c AS (SELECT s.correlation_id,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ '\mgh (pr|issue) ') AS gh,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ '\mgh (pr|issue) [a-z]+ +#?[0-9]+') AS gh_ref,
        bool_or(b->>'name' = 'Read') AS file_read,
        bool_or(b->>'name' = 'Bash' AND s.summary ~ 'orion\.dig +[a-z-]+ +[^-|;&) ]') AS dig
      FROM orion_turn_step s JOIN t USING (correlation_id),
        jsonb_array_elements(CASE WHEN jsonb_typeof(s.step->'raw'->'message'->'content') = 'array'
                                  THEN s.step->'raw'->'message'->'content' ELSE '[]' END) b
      WHERE b->>'type' = 'tool_use' AND s.step->'raw'->>'parent_tool_use_id' IS NULL GROUP BY 1)
SELECT kind, count(*) AS turns, count(*) FILTER (WHERE gh) AS gh, count(*) FILTER (WHERE gh_ref) AS gh_ref,
       count(*) FILTER (WHERE file_read) AS file_read, count(*) FILTER (WHERE dig) AS dig,
       count(*) FILTER (WHERE gh_ref OR file_read OR dig) AS any_door,
       count(*) FILTER (WHERE jsonb_typeof(oc) = 'array') AS judged,
       count(*) FILTER (WHERE jsonb_typeof(oc) = 'array' AND jsonb_array_length(oc) = 0) AS clean,
       count(*) FILTER (WHERE jsonb_typeof(oc) IS DISTINCT FROM 'array' AND created_at > '2026-12-26 22:45') AS no_record
FROM t LEFT JOIN c USING (correlation_id) GROUP BY ROLLUP (kind) ORDER BY turns DESC;
```
