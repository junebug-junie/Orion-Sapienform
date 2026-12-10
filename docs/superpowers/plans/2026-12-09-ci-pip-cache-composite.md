# CI pip cache composite — Implementation Plan

Revised the same day after Orion's review on PR #4902. The spec is the contract: pull requests restore and do not save, fat wheels are cache off, and the gate parses YAML. The steps below are the first cut.

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Every GitHub Actions Python job uses a shared composite with `cache: pip`, enforced by a gate test.

**Architecture:** One composite under `.github/actions/setup-orion-python/`; a one-shot migration of `.github/workflows/*.yml`; a deterministic gate next to `tests/test_ci_service_image_sources.py`.

**Tech Stack:** GitHub Actions composite actions, PyYAML/pytest for the gate, text rewrite for workflow migration (preserve comments).

---

### Task 1: Composite + failing gate

**Files:**
- Create: `.github/actions/setup-orion-python/action.yml`
- Create: `tests/test_ci_pip_cache_composite.py`

**Steps:** Write the composite and a gate that expects zero direct `actions/setup-python` uses. Run the gate (expect fail). Then migrate.

### Task 2: Migrate workflows

**Files:**
- Modify: every `.github/workflows/*.yml` that uses setup-python
- Optionally keep: `scripts/migrate_ci_pip_cache_composite.py` if useful for re-runs; otherwise one-shot in the patch

**Steps:** Replace each setup-python step with the composite; set `cache-dependency-path` from that job’s `-r` installs; preserve python-version.

### Task 3: Wire static gates + verify

**Files:**
- Modify: `.github/workflows/orion-static-gates.yml`

**Steps:** Add `tests/test_ci_pip_cache_composite.py` next to the service-image gate. Run the gate green. Commit and open draft PR.
