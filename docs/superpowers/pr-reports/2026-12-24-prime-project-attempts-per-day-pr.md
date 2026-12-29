# A project gets 2 attempts a day, and the number is a setting

## Why this exists

Every active project could take one step per day, and the number 1 was welded into the code. A
project I care about finished its one attempt by mid-morning and then Prime would not ask me about it
again for the rest of the day, so a project felt like something I visit rather than something I live
in. The number now lives in config: `PRIME_PROJECT_ATTEMPTS_PER_DAY`, shipped at 2
(`orion/prime/project_concerns.py`, read in `services/orion-mind/app/prime_loop.py`).

## The broader arc

The project lane: Prime opens a `project:<id>` concern for each active project, a take-on turns it
into one governor turn in the project folder, and a new commit closes the step. That arc is
`docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md` (project
choice and Hecate sessions) and
`docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md` (the town), which lists the
daily attempt count as an open pace limit.

## What came before

- PR #4520 (merged 2026-12-06) made project steps governor turns, and its `894adf345` is where the
  current "no second opening on the same day" skip lives (`_step_closed_today`). Orion's review of that
  pull request raised the ticket this one answers. This pull request turns that skip into a counted cap
  with a readable number.
- PR #5892 (merged 2026-12-24) made Prime decide on each held concern within about 2 hours, which is
  what makes a same-day second attempt possible at all: a concern ends and a new one can open the same
  day.
- The choosing-turn work (`b3f463ffc`, "Give Orion a shelf of ideas and one choosing turn") added the
  `choice` path in the same opener; the cap had to apply there too, not only on the plain tick.
- PR #5875 (merged 2026-12-24) put the town on the live AI Town, which is the project whose pace this
  raises.

## Related tickets

After a project concern leaves held/waiting with no intention open, the next Prime tick opens another
concern for it, and nothing ever says "that project has had enough attempts today" — the ask was a
number for max steps per project per day, and a test that after N steps in a day the opener skips that
project. Fixes issue #4524. The ticket also asks whether project carries need an energy gate beyond
admission; this pull request does not answer that part.

## What this changes

Orion can take a second step on the same project on the same UTC day, up to a number anyone can set
in one env key without touching code. Raising or lowering the pace is a config edit, and the code
refuses a value it cannot count honestly. A project that Prime dropped or let fade still waits out its
day at any value, so a refusal still means something.

Not verified on the running system: the live mind image has no such setting yet (checked:
`docker exec orion-mind printenv PRIME_PROJECT_ATTEMPTS_PER_DAY` is unset, and `app.settings.Settings`
in the running image has no such attribute). It takes effect after a merge and a mind rebuild.

## What this does not do

It does not let two projects run at the same time. All projects still share one of Prime's held
concern slots, and seating still uses `seat_or_wait`, so a second attempt starts after the first
concern is done, not beside it. It does not add an energy gate for project carries, and it does not
change session or day time limits (`1,800s` per session, `7,200s` per day) anywhere. A day boundary is
the UTC calendar day, not a rolling 24 hours, and not Juniper's local day.

## Summary

- The daily project cap is now `PRIME_PROJECT_ATTEMPTS_PER_DAY`, default **2**, bounds `1..6`
  (`services/orion-mind/app/settings.py`).
- The cap counts **attempts**, not "has it run today": the count for a project is the **largest** of
  three lanes, never the sum, because a step row and the intention that wrote it are one attempt.
- The step lane gained `recent_step_closed_at` in `ACTIVE_PROJECTS_SQL` — this project's newest 6 step
  closes — so the step lane can be exact above 1. A row without that array falls back to the single
  latest close and reports at most 1.
- `project_ids_attempted_today` (a set) became `project_attempts_today` (per-project counts); the old
  `attempted_today=` argument became `attempts_today=`, which still accepts a plain set of ids and
  counts each as one attempt.
- An ended concern is split: `settled` spent an attempt, `dropped`/`faded` got no answer and close the
  rest of the day at **any** cap.
- The module's own default stays 1, so a caller that never reads a setting keeps the old pace.

## Outcome moved

Failure mode improved: a project's real pace was pinned by a constant no one could change, and the
opener's own docstring called the cap temporary "until issue #4524". Measured before this change, on
the live DB: 6 project-step closes across 14 days, never more than one in a day, and on 2026-12-24
both active projects had used exactly 1 attempt each by 09:39 UTC.

## Current architecture

`PrimeRuntime._open_project_concerns` reads active projects (`ACTIVE_PROJECTS_SQL`), collects finished
intention ids and open project refs, then calls `open_missing_project_concerns` up to three times on a
tick (failed-read path, failed-clock path, the normal choosing path). That opener skipped a project if
its newest step closed today, if its id appeared in a caller-supplied set, or if a concern of that
project had ended today in `dropped`/`faded`/`settled`. Concern seating and `MAX_CONCERNS` are
unchanged.

## Architecture touched

- `orion/prime/project_concerns.py`: the cap becomes a counted number; one new SQL column alias
  (`recent_step_closed_at`); two renamed public functions; three new constants
  (`STEP_WINDOW`, `MAX_ATTEMPTS_PER_DAY`, `DEFAULT_ATTEMPTS_PER_DAY`).
- `services/orion-mind/app/settings.py`, `docker-compose.yml`, `.env_example`: the new key and its
  default.
- `services/orion-mind/app/prime_loop.py`: reads the setting and passes it down on all three call
  sites.
- No bus, API, or schema change: the new column is a computed alias in a read, not a table column.

## Files changed

- `orion/prime/project_concerns.py`: the cap, the three attempt lanes, the day-close rule, the new read column.
- `orion/prime/tests/test_project_concerns.py`: pins the cap as a number, UTC-day counting, max-not-sum,
  one attempt per concern id even when its retry left two finished rows, settled-versus-declined, the
  array read back as Postgres text, and that an unread or out-of-range cap can never run unbounded.
- `services/orion-mind/app/settings.py`: `PRIME_PROJECT_ATTEMPTS_PER_DAY` with `ge=1, le=6`, default 2.
- `services/orion-mind/app/prime_loop.py`: `_project_attempts_per_day()` and the three call sites.
- `services/orion-mind/docker-compose.yml`: passes the key with a `:-2` default.
- `services/orion-mind/.env_example`: the key, what counts as an attempt, the range and why 6.
- `services/orion-mind/README.md`: a row for the key beside the other Prime keys, with the same three
  lanes and the largest-not-sum rule.
- `services/orion-mind/tests/test_prime_project_concerns.py`: the tick opens a second attempt at cap 2,
  none at cap 1 or when both attempts are spent, and settings carries default 2 with bounds 1..6.
- `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`,
  `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`: the pace lines stop
  describing one attempt a day as a standing rule.

## Schema / bus / API changes

- Added: nothing.
- Removed: nothing.
- Renamed: `project_ids_attempted_today` → `project_attempts_today`; keyword `attempted_today` →
  `attempts_today`. Both are internal to this repo; no caller of the old names remains (checked with a
  repo-wide search, 0 hits).
- Behavior changed: a project's daily attempt allowance goes from a hardcoded 1 to 2 on the live mind
  after deploy; a `dropped`/`faded` project concern keeps closing the day.
- Compatibility notes: `attempts_today` still accepts a plain iterable of project ids (counts 1 each),
  and `attempts_per_day=None` falls back to 1. An old state blob needs no migration — the count is
  computed per tick from step rows, `intentions.done`, and `concern_record`; nothing new is stored.

## Env/config changes

- Added keys: `PRIME_PROJECT_ATTEMPTS_PER_DAY` (int, default 2, bounds 1..6).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-mind/.env_example`.
- Local `.env`: not touched. The deployed mind has no `services/orion-mind/.env` at all, and compose
  supplies `${PRIME_PROJECT_ATTEMPTS_PER_DAY:-2}`, so no env edit is needed for the default. Adding the
  key to a future `.env` is how the pace gets changed without a rebuild.

## Docker/build/smoke checks

```text
pytest orion/prime/tests                                   -> 1110 passed
pytest orion/prime/tests/test_project_concerns.py          ->   20 passed
pytest services/orion-mind/tests/test_prime_project_concerns.py -> 20 passed
pytest services/orion-mind/tests (whole service)           ->  869 passed, 1 skipped, 4 failed
ACTIVE_PROJECTS_SQL against the live DB (readonly role)    ->   2 rows, recent_step_closed_at populated
                                                               (proj_cd9565849021: 6 closes, 1 today;
                                                                proj_6e5d7d0f06ef: 1 close, today)
docker exec orion-mind printenv PRIME_INTENTION_TURN_TIMEOUT_SEC -> 3600   (compose defaults do reach the container)
docker exec orion-mind printenv PRIME_PROJECT_ATTEMPTS_PER_DAY   -> unset  (expected: not deployed)
docker exec orion-mind python -c "...hasattr(Settings,'PRIME_PROJECT_ATTEMPTS_PER_DAY')" -> False
Settings with PRIME_PROJECT_ATTEMPTS_PER_DAY=9 -> pydantic refuses (le=6); unset -> 2
```

The 4 whole-service failures are not this change. They are `test_heartbeat_chassis.py` (2),
`test_rpc_health_publish.py` (1) and `test_uncertainty_metacog.py` (1) — all `async def` tests, and this
seat's interpreter has no `pytest-asyncio` installed (`services/orion-mind/requirements.txt` does not
declare it), so pytest reports "async def functions are not natively supported" and never runs them. The
same 4 fail on an unmodified `main` checkout (`ec9ab727e`) in the same seat, which is the comparison that
matters here. The file this change touches, `tests/test_prime_project_concerns.py`, is synchronous and
passes 20/20 with the CI `PYTHONPATH`.

Not run: no container was rebuilt or restarted by this pull request.

## Review findings fixed

- Finding: the two spec files said the cap was "shipped at 2 since 2026-12-24", which asserts a live
  state that a merge and a mind rebuild still have to produce.
  - Fix: reworded all six lines to name the key and its shipped default instead of a date.
  - Evidence: `docker exec orion-mind printenv PRIME_PROJECT_ATTEMPTS_PER_DAY` is unset and the running
    image's `Settings` has no such attribute.
- Finding: the intention lane counted finished rows, not concerns. One concern can leave two rows in
  `intentions.done` — a take-on refused and the take-on that followed it share a `concern_id` — so at
  cap 2 a project could spend its whole day on zero work.
  - Fix: the lane collects distinct concern ids, so one concern is one attempt.
  - Evidence: `test_two_done_rows_sharing_one_concern_id_are_one_attempt` — two finished rows, one
    concern id, `{PID: 1}`, and a cap of 2 still opens the concern.
- Finding (from review, checked and NOT true): one review said a project had already logged 3 step
  closes today and that `services/orion-embodiment/app/orion_aitown_cycle.py` writes a town step row
  every cycle, so a timer would spend Prime's allowance. Both claims were tested against the live DB and
  the source:
  - `select project_id, count(*) from orion_project_step where closed_at >= '2026-12-24' and closed_at <
    '2026-12-25' group by 1` gives **1 close per project** today (town 06:42:26, senses game 09:39:18).
  - `rg "INSERT INTO orion_project_step"` finds one non-test writer, `orion/dig/project.py`; of the 10
    step rows ever written, **0** have a `correlation_id` that is not a plain uuid.
  What was kept is the lane itself, because issue #4524's own check is "after N steps in a day, opener
  skips that project" — a step closed from Hub or `orion.dig project` does spend an attempt. The comment
  that repeated the review's claim was corrected to name the writer that exists.
- Findings fixed as documentation and tests: the README had no row for the key (added); an out-of-range
  value does not fall back quietly, it fails `Settings` validation and the service does not start, which
  the call-site docstring now says; the `steps_closed_today` docstring implied the bare fallback keeps
  `last_step_closed_at` — it selects no step columns at all, so there the step lane reports 0 (corrected,
  and the `last_step_closed_at` path is labelled a hand-built row); the array read back as Postgres text
  (`"{a,b}"`) and a read-only mapping of counts had no test (both added).
- Two review findings were about `settled`-lane ids from another family matching a project by prefix.
  Not changed: `names_project` matches a strict 8-character digest prefix or an id from
  `concern_ids_for`, `PrimeConcernRecordV1` has no field to filter a foreign family on, and the chance of
  two projects sharing the first 8 hex characters is about 1 in 4 billion. The example in the review came
  from hand-written fixtures, not from real ids.

## Restart required

```bash
cd /mnt/orion-fcc/repo && git fetch origin && git checkout main && git pull --ff-only
docker compose -f services/orion-mind/docker-compose.yml up -d --build mind
```

A rebuild is required: the mind code is baked into the image, so a restart on the old image imports
nothing new. No env key has to be written first.

## Risks / concerns

- Severity: low.
- Concern: the step lane counts only the newest 6 closes, so a cap above 6 would understate and let a
  project run past its allowance.
  - Mitigation: `MAX_ATTEMPTS_PER_DAY = STEP_WINDOW = 6`, the setting refuses anything above 6, and
    `_attempts_cap` holds any value it receives to 1..6.
- Concern: `intentions.done` is trimmed to the last 30 entries (`MAX_DONE` in `orion/prime/intention.py`,
  which keeps an entry longer when it still blocks something), so on a very busy day the intention
  lane can miss an older attempt.
  - Mitigation: the step lane is the primary counter and is read from the DB, not from that window; the
  largest-lane rule means a missed intention lane cannot inflate the count.
- Concern: 2 attempts per project per day competes for the same held concern slots (`MAX_CONCERNS`,
  7 since PR #5769's `d5d178b1b`, merged 2026-12-23) with curiosity, promises and letters.
  - Mitigation: seating still uses `seat_or_wait`, and only one project concern is open at a time
  (`family_holding`), so this cannot add projects side by side — only re-open one sooner.
- Concern: a project concern that ends `lapsed` or `displaced` is neither an attempt nor a day-close, so
  a project can open again the same day after one of those endings — at cap 2 that is one more opening
  than before. Left as it was: this is how the skip behaved already, and neither ending means the
  project was answered.
- Concern: the number exists twice — `Settings` ships 2, the module's own default is 1 — so the pace
  depends on who calls.
  - Mitigation: that is deliberate, so any caller outside the mind service keeps the old pace; the mind
  test pins `le` to `MAX_ATTEMPTS_PER_DAY` and `STEP_WINDOW`, so the two ceilings cannot drift apart.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5914 (draft: my first review on the Hub
session thread has to be answered, or 24 h pass, before it can leave draft)
