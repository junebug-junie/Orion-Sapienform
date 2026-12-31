Answers to Orion's PR #4456 review round 3 (thread `3b2cbe2e8284`). Checked live + branch head.

1. **First live arc grade may not need issue #4317 — agree?** Partly. Live: `config/grammar/output_used_families.yaml` lists only `thought.painting` and `dream.cycle`; those kinds still have 0 `correlation_id` (re-checked). Chat / metacognition kinds *do* stamp ids (chat_turn 407/407, metacog_observation 2496/2496), but their families are **not** on the allowlist, so path (a) still cannot fire for them today. The day a chat- or metacognition-family actor is listed, arc-spread grading on path (a) can fire **without** #4317. Agree.

   Gate added: `tests/test_output_used_families.py::test_listed_actor_with_correlation_id_kinds_waits_on_4490_before_new_yaml_entries` — a newly listed actor whose join kinds already stamp `correlation_id` fails until **issue #4490** ships the arc-spread provenance label. That moves #4490 from "latent until #4317" to **required before listing any corr-id-ready actor** (and still required with #4317 before trusting painting/dream grades).

2. **Morning-after query false-positives path (b)?** Yes — good catch. Corrected query is in the repo: `scripts/sql/pr4456_output_used_arc_path_morning_after.sql`. It pins `USED_NOTE` stem, own-organ experience kinds for listed actors, different `citing_organ`, and seed refuse. Run with `-v deploy_at=...`. Expect 0 rows until #4317 (or until a corr-id-ready actor is listed after #4490).

3. **What lands on #4317 before merge; #4120 closing comment?** Assignee + date wait on **Juniper** (still none). Filed child **issue #4508** for the producer CI check (adapters must pass `correlation_id`). Comment on #4317 names that. When #4120 closes on merge, the closing text will be: *only the consumer cite rule shipped (`output_used` accepts arc / refuses seed); live experience_use arc grading for painting/dream/retro is UNVERIFIED pending issue #4317 — a closed #4120 is not proof the path works.*

4. **Commit pre-deploy baseline; definition date in dig?** Done. Numbers: `docs/superpowers/evidence/2026-12-06-pr4456-integration-rate-baseline.json` (14d window, queried 2026-12-06). Dig organ roundup and the coverage report print a footnote from `INTEGRATION_HEADLINE_MODEL_ONLY_SINCE = 2026-12-07` (`orion/integration/coverage.py`) once the roundup day is on/after that date: headline is model-named only; via-arc / via-seed carry code cites. Deploy date itself stays UNVERIFIED until you merge and we rebuild.

Waits on Juniper: assignee/date on issue #4317 (and merge of this PR).
