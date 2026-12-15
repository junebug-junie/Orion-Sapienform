# Rhythm Layer A1 — Clock Registry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship Layer A1 from `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: every Orion loop has a registry entry, a CI gate fails on unregistered loops, measured and configured periods both show, and `GET /rhythm/clocks` serves them from orion-durable-runs.

**Architecture:** Config-first registry (`config/rhythm/clocks.yaml`) loaded by `orion/rhythm/`. A daily reducer writes `rhythm_clock_measure` rows (R10/R23/R24). Static CI (`scripts/check_rhythm_registry.py`, alias of the design's `check_clock_registry`) enumerates `_TICK_SEC`/`_INTERVAL_SEC`/`_PERIOD_SEC`-style env keys and every `TemporalSourceKind`, requiring a clock entry or an exemption. Durable-runs exposes the registry + latest measures.

**Tech Stack:** Python 3, Pydantic/YAML, Postgres (manual migration + grant file), FastAPI on orion-durable-runs, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md` (R10–R12, R17, R20/R29, R23–R24; Layer A1; Acceptance A1).
- Clock id form: `<service>.<loop>` (R12). Band is a registry value, not recomputed (R23).
- Organ names come only from `config/integration/organs.yaml` (R17).
- Grants ship as `scripts/sql/<date>_grant_orion_readonly_rhythm.sql`, never GRANT inside the migration (R20/R29).
- Bracketed defaults in Missing questions apply. Retire list is out of scope (#4255).
- Work only in this worktree. Commit at each task checkpoint. Do not push unless asked (orchestrator pushes).
- No keyword cathedrals: every new concept has schema + producer/consumer + test in the same patch.
- Graphify before broad search: `graphify query "…"`.

## File map

| Path | Role |
|---|---|
| `config/rhythm/clocks.yaml` | Registry: clocks + exemptions |
| `orion/rhythm/__init__.py` | Public loaders |
| `orion/rhythm/registry.py` | Parse/validate YAML |
| `orion/rhythm/measure.py` | Pure measure math (rate period, median gap, spread, daily shape) |
| `orion/rhythm/store.py` | Postgres read/write for `rhythm_clock_measure` |
| `orion/schemas/rhythm.py` | Pydantic measure + API models |
| `orion/schemas/registry.py` | Register schema |
| `services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql` | Table |
| `scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql` | Readonly grant |
| `scripts/check_rhythm_registry.py` | CI gate |
| `tests/test_check_rhythm_registry.py` | Gate tests |
| `orion/rhythm/tests/test_registry.py` | Loader tests |
| `orion/rhythm/tests/test_measure.py` | Measure math tests |
| `services/orion-durable-runs/app/rhythm_routes.py` | GET handlers |
| `services/orion-durable-runs/app/main.py` | Mount routes |
| `services/orion-durable-runs/app/rhythm_measure_loop.py` | Daily reducer tick |
| `.github/workflows/orion-static-gates.yml` | Wire gate |
| `Makefile` | `check-rhythm-registry` target |

---

### Task 1: Registry YAML + loader

**Files:**
- Create: `config/rhythm/clocks.yaml`
- Create: `orion/rhythm/__init__.py`, `orion/rhythm/registry.py`
- Create: `orion/rhythm/tests/test_registry.py`

**Interfaces:**
- Produces: `load_clock_registry(root: Path | None = None) -> ClockRegistry`
- `ClockRegistry.clocks: dict[str, ClockEntry]` keyed by clock id
- `ClockEntry` fields: `id`, `organ`, `band` (`0`..`5`), `configured_sec: float | None`, `configured_from: str` (env key or `const:NAME`), `source: MeasureSource`, optional `notes`
- `MeasureSource`: `table`, `time_column`, `tick_key: str | None`, `filter_sql: str | None` (and/or `temporal_source_kind: str | None`)
- `ClockRegistry.exemptions`: map of env-key or `temporal_kind:<name>` → reason string

- [ ] **Step 1: Write failing loader test**

```python
# orion/rhythm/tests/test_registry.py
from pathlib import Path
from orion.rhythm.registry import load_clock_registry

def test_load_ships_prime_and_six_bands(repo_root: Path):
    reg = load_clock_registry(repo_root)
    assert "orion-mind.prime_tick" in reg.clocks
    bands = {c.band for c in reg.clocks.values()}
    assert bands == {0, 1, 2, 3, 4, 5}
    prime = reg.clocks["orion-mind.prime_tick"]
    assert prime.organ == "prime"
    assert prime.configured_from  # env or const
```

- [ ] **Step 2: Run test — expect ImportError / missing module**

Run: `pytest orion/rhythm/tests/test_registry.py -q`

- [ ] **Step 3: Implement registry + YAML**

Seed `config/rhythm/clocks.yaml` from the design census (bands 0–5). Include at least:

- Band 0: field digester, attention frames, vision inventory, heartbeat, metacog tick, outreach, prime tick, replica tick
- Band 1: attention rows, action outcomes, physiology, vision percepts, prediction, etc.
- Band 2–5: chat/reading/prime thought, reverie/painting/consolidation/dream, day clocks, character half-lives

Every entry must name a real `organ` from `config/integration/organs.yaml`. For measured source prefer `temporal_self_event` + `source_kind` when the kind exists; otherwise a named service table. Mark UNVERIFIED sources in `notes` when the design said so.

Exempt infrastructure heartbeats that are not mind clocks (e.g. generic `HEARTBEAT_INTERVAL_SEC` on non-cognitive services) with an explicit reason under `exemptions:`.

```python
# orion/rhythm/registry.py — sketch
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class MeasureSource:
    table: str
    time_column: str
    tick_key: str | None = None
    filter_sql: str | None = None
    temporal_source_kind: str | None = None

@dataclass(frozen=True)
class ClockEntry:
    id: str
    organ: str
    band: int
    configured_sec: float | None
    configured_from: str
    source: MeasureSource
    notes: str = ""

@dataclass(frozen=True)
class ClockRegistry:
    clocks: dict[str, ClockEntry]
    exemptions: dict[str, str]

def load_clock_registry(root: Path | None = None) -> ClockRegistry:
    root = root or Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "config/rhythm/clocks.yaml").read_text())
    # validate organs against config/integration/organs.yaml; raise on unknown
    ...
```

- [ ] **Step 4: Run test — expect PASS**

- [ ] **Step 5: Commit**

```bash
git add config/rhythm/clocks.yaml orion/rhythm/
git commit -m "feat(rhythm): clock registry YAML and loader (Layer A1)"
```

---

### Task 2: CI gate `scripts/check_rhythm_registry.py`

**Files:**
- Create: `scripts/check_rhythm_registry.py`
- Create: `tests/test_check_rhythm_registry.py`
- Modify: `.github/workflows/orion-static-gates.yml` (next to `check_integration_seam`)
- Modify: `Makefile` (add `check-rhythm-registry`)

**Interfaces:**
- Consumes: `load_clock_registry`, `TemporalSourceKind` from `orion.schemas.temporal_self`
- Produces: exit 0 / nonzero with messages naming missing clock or stale exemption
- Enumerate env keys in tracked `services/*/.env_example` matching `(TICK|INTERVAL|PERIOD|POLL_INTERVAL)_SEC(ONDS)?$` (case-sensitive as in files)
- Each key must map to a clock's `configured_from` or an `exemptions` entry
- Each `TemporalSourceKind` value must appear as some clock's `source.temporal_source_kind` or as exemption `temporal_kind:<name>`
- Unknown exemption keys (env gone / kind gone) fail as stale

- [ ] **Step 1: Write failing tests**

```python
# tests/test_check_rhythm_registry.py
def test_gate_passes_on_repo_root():
    from scripts.check_rhythm_registry import check
    assert check() == []

def test_gate_fails_when_env_key_unregistered(tmp_path, monkeypatch):
    # copy minimal registry missing a planted KEY; assert message names KEY
    ...
```

- [ ] **Step 2: Run — expect fail (module missing)**

- [ ] **Step 3: Implement gate + wire CI/Makefile**

Pattern after `scripts/check_integration_seam.py` (argparse, `--json`, repo root discovery).

- [ ] **Step 4: Run gate green on this branch; pytest pass**

- [ ] **Step 5: Commit**

```bash
git commit -m "feat(rhythm): CI gate for clock registry (Layer A1)"
```

---

### Task 3: Measure schema, migration, grant, pure math

**Files:**
- Create: `orion/schemas/rhythm.py`
- Modify: `orion/schemas/registry.py`
- Create: `services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql`
- Create: `scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql`
- Create: `orion/rhythm/measure.py`
- Create: `orion/rhythm/tests/test_measure.py`

**Interfaces:**
- `RhythmClockMeasureV1` fields per design: `clock_id`, `window_start`, `window_end`, `window_length_sec`, `tick_count`, `rate_period_sec`, `median_tick_gap_sec`, `spread`, `active_day_share`, `hourly_tick_shares` (24 floats, Denver), `last_event_phase` (nullable), `load_holds_ge_10m`, `burst: bool`
- `collapse_to_ticks(timestamps, tick_key_values) -> list[datetime]`
- `measure_ticks(ticks, window_start, window_end) -> MeasureResult` implementing R10 (null + burst when <2 ticks or median gap 0)

- [ ] **Step 1: Failing measure tests** (burst flag, rate period = window/ticks, spread CV)

- [ ] **Step 2: Implement math + schema + migration + grant**

Migration creates `rhythm_clock_measure` with PK `(clock_id, window_end)` and indexes for latest-by-clock. Grant file: `GRANT SELECT ON rhythm_clock_measure TO orion_readonly;` (match existing grant file style).

- [ ] **Step 3: Register schema; `python scripts/check_schema_registry.py` passes**

- [ ] **Step 4: Commit**

```bash
git commit -m "feat(rhythm): rhythm_clock_measure schema, migration, measure math"
```

---

### Task 4: Store + daily reducer + GET /rhythm/clocks

**Files:**
- Create: `orion/rhythm/store.py`
- Create: `services/orion-durable-runs/app/rhythm_routes.py`
- Create: `services/orion-durable-runs/app/rhythm_measure_loop.py`
- Modify: `services/orion-durable-runs/app/main.py` (include routes; schedule daily measure if a loop hook exists — prefer appending to an existing admissions/tick chassis rather than a new service)
- Create: `services/orion-durable-runs/tests/test_rhythm_routes.py`
- Env: only if a new interval key is required; then update `.env_example` + settings + `sync_local_env_from_example.py --all-keys orion-durable-runs`

**Interfaces:**
- `GET /rhythm/clocks` → `{clocks: [...registry entries...], measures: {clock_id: latest measure | null}}`
- `GET /rhythm/clocks/{clock_id}` → one entry + measure history (last N windows, default 14)
- Reducer: for each registry clock, query source table over trailing 14-day window (R24), write one measure row. Load holds: count from `gpu_pool_events` (or the live table the design's R33 SQL uses) waits ≥10 minutes overlapping the window — if table absent in tests, write `load_holds_ge_10m=null` with note.

- [ ] **Step 1: Failing route test with TestClient + fake store**

- [ ] **Step 2: Implement store, routes, wire main**

- [ ] **Step 3: pytest durable-runs rhythm tests pass**

- [ ] **Step 4: Commit**

```bash
git commit -m "feat(rhythm): GET /rhythm/clocks and daily measure reducer"
```

---

### Task 5: Acceptance A1 fixture + PR report

**Files:**
- Create: `orion/rhythm/tests/test_acceptance_a1.py`
- Create: `docs/superpowers/pr-reports/2026-12-05-rhythm-layer-a1-pr.md`

Acceptance (from spec):
- every loop in the census has an entry
- CI fails on an unregistered loop (planted mutation test)
- measured and configured periods both shown in API payload shape
- the six slow-running loops from the design are listed with notes naming configured vs live (attention broadcast, endogenous curiosity, reverie, prediction, substrate dynamics, and the field-decay vs biometrics mismatch as a note on digester)

- [x] **Step 1: Write acceptance tests**

- [x] **Step 2: Run full A1 suite green**

Root `tests/` is a package. The durable-runs `tests/` directory has the same name, so pytest's default import mode cannot collect both in one command. `--import-mode=importlib` is the run that collects.

```bash
pytest orion/rhythm/tests tests/test_check_rhythm_registry.py services/orion-durable-runs/tests/test_rhythm_routes.py services/orion-durable-runs/tests/test_rhythm_measure_loop.py -q --import-mode=importlib
python3 scripts/check_rhythm_registry.py
python3 scripts/check_sentience_instruments.py --static-only
```

`scripts/check_schema_registry.py` is not in this tree. Schema registration is covered by `orion/rhythm/tests/test_measure.py`.

- [x] **Step 3: Write PR report from `docs/agent-contract/pr-report-template.md`**

- [x] **Step 4: Commit**

```bash
git commit -m "test(rhythm): A1 acceptance fixtures and PR report"
```

---

## Out of scope this plan (follow-on PRs)

- **A2** experience graph (`experience_edge`, ref resolvers, backfill)
- **A3** causal geometry Layer 1 on mind acts
- **A4** act-link table + silent-organ acts
- Body economy / cortex GPU hold / Retro row repairs
- Layers B and C (instruments, replicants, ignition, governor)

## Spec coverage self-check

| Spec item | Task |
|---|---|
| `config/rhythm/clocks.yaml` | 1 |
| CI fails unregistered loop | 2 |
| `rhythm_clock_measure` + R10/R23/R24 fields | 3 |
| Grant file not in migration | 3 |
| `GET /rhythm/clocks` on durable-runs | 4 |
| Acceptance A1 | 5 |
| Six slow loops called out | 5 / YAML notes |
