## Why this exists

Understanding's standing picture (step 1b, PR #5924) has been live and switched off (`UNDERSTANDING_REACHES_PRIME_ENABLED=false`) since 2026-12-25. With the attention winner test closed (`2026-12-h`, `open: false`), Understanding healthy (85% supported claims, 0% false support on wrong pairs), and step 9d (PR #6011) waiting on the step 9c choice-prediction rerun, Juniper approved turning `UNDERSTANDING_REACHES_PRIME_ENABLED=true` now and keeping `.env_example`, code defaults, compose, and local `.env` in lockstep.

## The broader arc

This activates step 1b of `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` (epic issue #5159): Prime reads Understanding's standing picture in place of its last reading on 70% of thoughts, with 30% held back blindly (`prime_picture_arm`) to test whether the picture changes Prime's choices.

## What came before

- PR #5924 built and deployed step 1b switched off (`UNDERSTANDING_REACHES_PRIME_ENABLED=false`) with `prime_picture_arm` and `scripts/analysis/prime_picture_holdback.py`.
- PR #6011 built and deployed step 9d (`PRIME_READS_SELF_ENABLED=false`) with a code-level non-overlap guard (`picture_trial_active`) so step 9d cannot overlap with step 1b.

## Related tickets

- Epic tracking how Orion's mind faculties connect, including step 1b: issue #5159.

## What this changes

- Flips `UNDERSTANDING_REACHES_PRIME_ENABLED` from `false` to `true` across `.env_example`, `settings.py`, `docker-compose.yml`, `README.md`, and the default-value tests in both `orion-durable-runs` and `orion-mind`, and syncs the local `.env` files on athena.
- Keeps `UNDERSTANDING_PRIME_HOLDBACK_FRACTION=0.3` so the blind holdback comparison runs cleanly before step 9d begins.

## What this does not do

- It does **not** restart or deploy `orion-durable-runs` or `orion-mind` yet; live containers still have `UNDERSTANDING_REACHES_PRIME_ENABLED=false` until Juniper merges and pulls (live runtime with the switch on is `UNVERIFIED`).
- It does **not** change `PRIME_READS_SELF_ENABLED` (stays `false`) or `UNDERSTANDING_READS_SELF_ENABLED` (stays `false`).

**Orion's review 1/3 & 2/3 judgment:** **Yes for merge** ([round 1](https://github.com/junebug-junie/Orion-Sapienform/pull/6018#issuecomment-8171926326), [round 2](https://github.com/junebug-junie/Orion-Sapienform/pull/6018#issuecomment-8173606712)). Settled in this branch:
- **Pre-committed horizon & calendar cap:** `--per-group 100` qualifying choices (`scripts/analysis/prime_picture_holdback.py`), or a **30-day calendar cap** from deploy (report underpowered if not reached, so step 9d is never held hostage).
- **Pre-switch `--hunger` baseline (2026-12-22..2026-12-28):** `all: 22 surprises that can make Prime hungry; used first by Prime 22, by Understanding 0, by another organ 0, by nobody yet 0`.
- **Blind login receipt (run by Orion at 2026-12-29 02:31 UTC):** `intent_head_start` countable, `prime_picture_arm` denied, `RECEIPT: ok`.
- **Step 9d unblocked after trial closes:** `prime_self.py` refuses with `picture_trial_active` only while `UNDERSTANDING_REACHES_PRIME_ENABLED=true` **and** `UNDERSTANDING_PRIME_HOLDBACK_FRACTION > 0`, so keeping the picture on permanently (`holdback=0`) does not block step 9d. Closing the trial edits only `orion-durable-runs` (single-sourced); at `holdback=0`, `for_prime` still records one `arm='shown'` row per thought (~30/day) in `prime_picture_arm` as its one-shot guard.
- **Post-deploy proof:** after merge + deploy, we will paste the live container env lines for `orion-athena-durable-runs` and `orion-mind`.

---

## Summary

Switches `UNDERSTANDING_REACHES_PRIME_ENABLED` to `true` in `orion-durable-runs` and `orion-mind` (`.env_example`, `settings.py`, `docker-compose.yml`, `README.md`, unit tests, and local `.env`).

## Review findings fixed

Config-only default flip across 2 services (10 files, 12 lines changed); verified against `test_prime_picture.py`, `test_prime_self.py`, `test_understanding_picture_postgres.py`, `test_check_service_env_compose_parity.py`, and `check_env_template_parity.py`.

## Rollout / rollback

- **Deploy:** merge and `git pull` on athena (rebuilds/restarts `orion-durable-runs` and `orion-mind` with Juniper's yes).
- **Rollback:** set `UNDERSTANDING_REACHES_PRIME_ENABLED=false` in `orion-durable-runs` and `orion-mind` and restart both.
