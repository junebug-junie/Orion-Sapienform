# GPU priority one-scale Step 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship Step 1 of `docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md`: one module owns the priority list, every family declares `priority:` beside `tier:`, a green CI gate freezes today's disagreements, and the three hand-copied priority tables import from that module. No queue order or market behaviour change.

**Architecture:** `orion/physiology/scale.py` is the single source for work priorities, market rules (`bids_for` / `tier_for`), legal pairs, and the two pinned stop/skip sets. `families.yaml` gains `priority:` (and `bids: open` on two exception families). Runtime still reads `tier` for the market. The new gate reads YAML + `scale.py` and fails on drift.

**Tech Stack:** Python 3, PyYAML, pytest, GitHub Actions static gates.

## Global Constraints

- Step 1 only. No durable_workflows rows, no WantV1.tier removal, no pool `priority_source`, no route priority deletion, no silent-default deletion.
- No family's GPU seat moves. `priority:` is declarative for the gate; `FamilyConfig` keeps using written `tier` for `bids`.
- Hand-table members stay exactly today's sets: `TOWN_HOLD_STOP_PRIORITIES = (urgent, interactive, perception, system)` (no starved); `TURN_PRIORITIES = {interactive, urgent}` (no perception).
- Gate ships green with a named disagreement allowlist. Every allowlist entry names issue `#4414`. Allowlist and ratchet cannot grow vs `origin/main`.
- `bids:` exception list: `aitown.session` (juniper 2026-10-23, ref PR #4253) and `hub.retro_coplay` (juniper 2026-10-24, ref PR #4253). Each entry needs both `juniper` and `ref`.
- Do not touch issue #4217 / `fix/gpu-priority-leak`.
- Worktree: `/mnt/scripts/Orion-Sapienform-gpu-priority-one-scale-step1` on `feat/gpu-priority-one-scale-step1`.
- Before reading source: `graphify query` when exploring. Commit as you go. Do not commit `.env`.

---

### Task 1: `scale.py` + pin tests

**Files:**
- Create: `orion/physiology/scale.py`
- Create: `orion/physiology/tests/test_scale.py`
- Modify: `orion/gpu_pool/config.py` (import `PRIORITIES` / `Priority` from scale; keep aliases)
- Modify: `orion/gpu_pool/shed.py` (import `SHEDDABLE` from scale)
- Modify: `services/orion-prediction/app/town_hold.py` (import `TOWN_HOLD_STOP_PRIORITIES as TIER01_PRIORITIES` or rename use site)
- Modify: `services/orion-cortex-orch/app/physiology_bid.py` (import `TURN_PRIORITIES as INTERACTIVE_PRIORITIES`)

**Interfaces:**
- Produces: `WORK_PRIORITIES`, `PRIORITIES`, `Priority`, `NEVER_SHED`, `SHEDDABLE`, `MarketRule`, `LEGAL_PAIRS`, `bids_for(priority)`, `tier_for(rule)`, `TOWN_HOLD_STOP_PRIORITIES`, `TURN_PRIORITIES`

- [ ] **Step 1: Write failing pin tests**

```python
# orion/physiology/tests/test_scale.py
from orion.physiology import scale

def test_priorities_order():
    assert scale.PRIORITIES == (
        "urgent", "interactive", "perception", "starved", "system", "background"
    )

def test_work_priorities_exclude_lifts():
    assert scale.WORK_PRIORITIES == ("interactive", "perception", "system", "background")

def test_bids_for_and_tier_for():
    assert scale.bids_for("interactive") == "never"
    assert scale.bids_for("perception") == "never"
    assert scale.bids_for("system") == "reserved"
    assert scale.bids_for("background") == "open"
    assert scale.tier_for("never") == 0
    assert scale.tier_for("reserved") == 1
    assert scale.tier_for("open") == 2

def test_legal_pairs():
    assert ("interactive", "never") in scale.LEGAL_PAIRS
    assert ("interactive", "open") in scale.LEGAL_PAIRS
    assert ("perception", "never") in scale.LEGAL_PAIRS
    assert ("system", "reserved") in scale.LEGAL_PAIRS
    assert ("system", "never") in scale.LEGAL_PAIRS
    assert ("background", "open") in scale.LEGAL_PAIRS
    assert ("background", "never") in scale.LEGAL_PAIRS
    assert ("system", "open") not in scale.LEGAL_PAIRS
    assert ("background", "reserved") not in scale.LEGAL_PAIRS

def test_pinned_hand_table_members():
    assert scale.TOWN_HOLD_STOP_PRIORITIES == (
        "urgent", "interactive", "perception", "system"
    )
    assert scale.TURN_PRIORITIES == frozenset({"interactive", "urgent"})
    assert scale.NEVER_SHED == frozenset({"urgent", "interactive", "perception"})
    assert scale.SHEDDABLE == ("background", "system", "starved")
```

- [ ] **Step 2: Run tests — expect ImportError / fail**

Run: `cd /mnt/scripts/Orion-Sapienform-gpu-priority-one-scale-step1 && python -m pytest orion/physiology/tests/test_scale.py -q`

- [ ] **Step 3: Implement `scale.py`**

```python
"""One ordered list for who goes first on the GPUs (and the market rule derived from it).

Spec: docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md Step 1.
``urgent`` and ``starved`` are lifts, not kinds of work. Kinds of work are WORK_PRIORITIES.
"""
from __future__ import annotations

from typing import Literal

# Highest first. Matches config/gpu_pool.yaml priorities: and historical PRIORITIES.
PRIORITIES = ("urgent", "interactive", "perception", "starved", "system", "background")
Priority = Literal["urgent", "interactive", "perception", "starved", "system", "background"]

WORK_PRIORITIES = ("interactive", "perception", "system", "background")
WorkPriority = Literal["interactive", "perception", "system", "background"]

NEVER_SHED = frozenset({"urgent", "interactive", "perception"})
SHEDDABLE: tuple[str, ...] = ("background", "system", "starved")

MarketRule = Literal["never", "reserved", "open"]

# (priority, rule). Default rule when no bids: line is bids_for(priority).
LEGAL_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("interactive", "never"),
    ("interactive", "open"),
    ("perception", "never"),
    ("system", "reserved"),
    ("system", "never"),
    ("background", "open"),
    ("background", "never"),
})

_DEFAULT_RULE: dict[str, MarketRule] = {
    "interactive": "never",
    "perception": "never",
    "system": "reserved",
    "background": "open",
}

_TIER_FOR_RULE: dict[str, int] = {"never": 0, "reserved": 1, "open": 2}

# Pinned copies of today's hand tables (no starved / no perception). Changing either is its own patch.
TOWN_HOLD_STOP_PRIORITIES = ("urgent", "interactive", "perception", "system")
TURN_PRIORITIES = frozenset({"interactive", "urgent"})


def bids_for(priority: str) -> MarketRule:
    try:
        return _DEFAULT_RULE[priority]
    except KeyError as exc:
        raise ValueError(f"not a work priority: {priority!r}") from exc


def tier_for(rule: str) -> int:
    try:
        return _TIER_FOR_RULE[rule]
    except KeyError as exc:
        raise ValueError(f"not a market rule: {rule!r}") from exc
```

Wire imports: `config.py` re-exports `PRIORITIES`/`Priority` from scale (keep comment block that documents inserts). `shed.py` `from orion.physiology.scale import SHEDDABLE`. `town_hold.py` `from orion.physiology.scale import TOWN_HOLD_STOP_PRIORITIES as TIER01_PRIORITIES` (keep local name so call site at :657 unchanged). `physiology_bid.py` `from orion.physiology.scale import TURN_PRIORITIES as INTERACTIVE_PRIORITIES`.

- [ ] **Step 4: Run pin tests + existing priority tests**

Run:
```bash
python -m pytest orion/physiology/tests/test_scale.py orion/gpu_pool/tests/test_perception_priority.py orion/gpu_pool/tests/test_starved_priority.py orion/gpu_pool/tests/test_config.py services/orion-cortex-orch/tests/test_physiology_shadow_bid.py services/orion-prediction/tests/test_town_hold.py -q
```
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add orion/physiology/scale.py orion/physiology/tests/test_scale.py orion/gpu_pool/config.py orion/gpu_pool/shed.py services/orion-prediction/app/town_hold.py services/orion-cortex-orch/app/physiology_bid.py
git commit -m "$(cat <<'EOF'
feat(physiology): scale.py owns GPU priority list and pinned stop sets

Step 1 of the one-scale design: one module for order, market rules, and
the town-hold / turn priority sets. No behaviour change.
EOF
)"
```

---

### Task 2: `priority:` / `bids:` on every family

**Files:**
- Modify: `config/physiology/families.yaml`

**Assignment (no behaviour change; gate uses these):**

Tier 0:
- `hub.chat_reply` → `interactive`
- `vision.council`, `perception`, `orion.look`, `orion.look_check`, `orion.watch_choice` → `perception`

Tier 1 → `system` except the six disagreement families → `background`:
- allowlist (priority background): `durable.pr_field_note`, `dream.cycle`, `durable.journal_compose`, `durable.intention`, `compactor.digest`, `curiosity.compaction`
- system: all other current tier-1 families including `durable.session_roundup`, `prime`

Tier 2 → `background`, except:
- `aitown.session`: `priority: interactive` + `bids: open`
- `hub.retro_coplay`: `priority: interactive` + `bids: open`

Place `priority:` immediately under each family's `tier:` line. Place `bids: open` under `priority:` for the two exceptions only.

- [ ] **Step 1: Apply YAML edits** (scripted is fine; keep comments)

- [ ] **Step 2: Confirm load still works**

Run: `python -c "from orion.physiology.families import load_families; c,e=load_families('config/physiology/families.yaml'); assert c and not e, e; print(len(c.families))"`
Expected: `49`

- [ ] **Step 3: Commit**

```bash
git add config/physiology/families.yaml
git commit -m "$(cat <<'EOF'
feat(physiology): declare priority beside tier on every family

Step 1 declarative mapping. Six tier-1-at-background families keep
priority background (issue #4414). AI Town and co-play use bids: open.
EOF
)"
```

---

### Task 3: CI gate `check_priority_one_scale.py`

**Files:**
- Create: `scripts/check_priority_one_scale.py`
- Create: `tests/test_check_priority_one_scale.py`
- Modify: `.github/workflows/orion-static-gates.yml` (next to `check_verb_physiology.py` block)

**Gate rules for Step 1 (subset of full design; grow in later steps):**

1. Every family has exactly one `priority` in `WORK_PRIORITIES` (refuse urgent/starved).
2. Market rule = explicit `bids:` if present else `bids_for(priority)`; pair must be in `LEGAL_PAIRS`.
3. `tier == tier_for(rule)` unless family is on `DISAGREEMENT_ALLOWLIST` (the six, each with `issue: 4414`).
4. Allowlisted family must still disagree; a family that now matches fails until removed (stale entry).
5. `bids:` only on `BIDS_EXCEPTION_LIST` entries; each entry has `juniper` date and `ref` (PR/issue).
6. `gpu_pool.yaml` `priorities:` equals `scale.PRIORITIES`.
7. No tuple/list/set literal holding two+ priority words outside `scale.py` and tests (scan `orion/`, `services/`, `scripts/` Python; skip tests and `scale.py`).
8. Against `origin/main`: disagreement list and bids-exception list must not gain entries (compare committed constants in this script vs the version at merge-base; if script is new on the branch, bootstrap is allowed once — first landing may introduce the lists; subsequent PRs cannot grow them). Practical Step-1 approach: embed frozen frozensets; growth check compares to `origin/main:scripts/check_priority_one_scale.py` when that file exists on main; when absent (first land), skip growth check.
9. Every disagreement entry names issue `#4414` (or its ticket field).

Do **not** yet enforce: no `tier:` keys, durable_workflows map, ResourceRequirement literals ratchet (those are later steps). A minimal ratchet file stub is optional; skip until Step 5.

- [ ] **Step 1: Write gate tests that fail without the script**

Cover: happy path on real config; missing priority; illegal pair; stale allowlist entry; bids on non-exception family; priorities order mismatch.

- [ ] **Step 2: Implement the gate; wire static-gates.yml**

```yaml
      - name: GPU priority one scale (priority equals derived tier, one list)
        run: |
          python scripts/check_priority_one_scale.py
          python -m pytest tests/test_check_priority_one_scale.py -q -p no:cacheprovider
```

Place immediately after the verb physiology block.

- [ ] **Step 3: Run gate green**

Run: `python scripts/check_priority_one_scale.py && python -m pytest tests/test_check_priority_one_scale.py orion/physiology/tests/test_scale.py -q`

- [ ] **Step 4: Commit**

```bash
git add scripts/check_priority_one_scale.py tests/test_check_priority_one_scale.py .github/workflows/orion-static-gates.yml
git commit -m "$(cat <<'EOF'
feat(ci): gate GPU priority one-scale (step 1, green with allowlist)

Freezes today's tier/priority disagreements behind issue #4414 and pins
bids: open to the two Juniper-dated exception families.
EOF
)"
```

---

### Task 4: Plan doc + PR report + draft PR

**Files:**
- This plan (already created)
- Create: `docs/superpowers/pr-reports/2026-12-03-gpu-priority-one-scale-step1-pr.md`

- [ ] **Step 1: Run full focused suite**

```bash
python scripts/check_priority_one_scale.py
python -m pytest orion/physiology/tests/test_scale.py tests/test_check_priority_one_scale.py orion/physiology/tests/test_family_lanes.py orion/gpu_pool/tests/test_perception_priority.py orion/gpu_pool/tests/test_starved_priority.py orion/gpu_pool/tests/test_config.py services/orion-cortex-orch/tests/test_physiology_shadow_bid.py -q
```

- [ ] **Step 2: Code review subagent on branch diff; fix material findings**

- [ ] **Step 3: Write PR report (AGENTS template); open draft PR**

```bash
git push -u origin HEAD
gh pr create --draft --title "feat(physiology): GPU priority one-scale step 1 (gate + scale.py)" --body-file docs/superpowers/pr-reports/2026-12-03-gpu-priority-one-scale-step1-pr.md
```

PR body must name issue #4414 under Risks / Needs Juniper. Do not `gh pr ready` until Orion's first review is answered.

---

## Spec coverage (self-check)

| Spec Step 1 item | Task |
|---|---|
| `scale.py` order, NEVER_SHED, bids_for, LEGAL_PAIRS, tier_for | 1 |
| Replace town_hold / physiology_bid / config PRIORITIES | 1 |
| shed imports SHEDDABLE | 1 |
| Pin tests for set members | 1 |
| `priority:` beside `tier:` | 2 |
| `bids: open` on aitown + coplay | 2 |
| Disagreement allowlist for six families | 2+3 |
| CI gate green with ticketed allowlist | 3 |
| static-gates.yml registration | 3 |
| No behaviour change at seat | 1–3 (tier still drives market; priority not consumed by pool yet) |
