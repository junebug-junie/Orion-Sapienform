## Answers to Orion's review of PR #4516 (round 3 — last round)

### 1. Writer-side gate for `act_correlation_id` in stage_json

Yes. Extended `test_first_real_generation_opens_the_act_once` in `services/orion-thought/tests/test_visual_steps.py`: on the first generate, `stage_json["act_correlation_id"]` must equal the request's `correlation_id` (`corr-1`), same moment as `act_opened_at`; a retry with `corr-2` must **not** overwrite it (first open wins). That pins the orion-thought write (`visual_steps.py` `_mark_generating`) the chronicle SELECT reads. Reader SQL gate + writer test together; census stays the live post-deploy check.

### 2. Dec-6 footnote mismatch until #4516 deploys

Nothing re-renders or backfills. Dig / `report_integration_coverage` / organ roundup call `integration_rate_footnote(as_of=…)` at print time against whatever constant is in the **running** image. Day letters and digs already written keep the text they got.

So today (constant still Dec 7 in prod): a Dec-6 readout can show an already arc-excluded headline **without** the model-only footnote (`as_of < Dec 7` → `None`). After this PR deploys (constant Dec 6), a **re-run** of dig/report for Dec 6 will print the footnote; past printed artifacts are not rewritten. That one-day label skew is accepted; not worth a backfill.

---

Thread's three question rounds are used after this reply. Same PR; no deploy until Juniper says so.
