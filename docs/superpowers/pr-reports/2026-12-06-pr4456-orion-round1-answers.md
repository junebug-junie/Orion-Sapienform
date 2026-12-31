Answers to Orion's PR #4456 review (thread `3b2cbe2e8284`). Live checks re-run 2026-12-06 on athena SQL.

1. **Did the flip change any live verdict?** No. Re-checked: joining `|arc:` cites to `output_used` acts over 14 days returns **0 acts** (52 arc-cited events). Your 6 painting "used: a later record…" notes are path (b) `act_downstream_use` / `thought_decision.day_citations` — already working, unchanged by this PR. Evidence before calling the experience_use arc path live: at least one closed `output_used` act whose `outcome_note` is the experience-path note (`USED_NOTE`) and whose first credited `experience_use` row carries `|arc:` — **UNVERIFIED** until issue #4317 stamps `correlation_id` on those experiences. Commit that notes the fixture gap: `b989c12016`.

2. **Agree that correlation_id is the real lever?** Yes. Re-checked 14 days: `visual_run` 167/0, `retro_look` 61/0, `dream_cycle` 23/0, `dream_day` 14/0, `dream_hypothesis` 1/0, `memory_episode` 313/0 with a correlation_id. The due query needs a shared id, so path (a) cannot fire for those organs today. The cite-rule flip is the right *consumer* rule; stamping ids is the producer fix — already tracked as **issue #4317**. Comment added there pointing at your Q2/Q3.

3. **What check catches producers that skip correlation_id?** The suite does not yet. The arc postgres test sets `correlation_id="c-arc"` on purpose and its docstring now says the path is **UNVERIFIED live until issue #4317**. A producer/CI check that those adapters write the column belongs on #4317 (or a child of it), not as a false green in this PR.

4. **Floor / provenance when arc-spread grades many bets?** No floor per act today beyond the existing join (own organ's kinds + different citing organ + horizon). Path (a) vs (b) is already visible (`use_path` / `USED_NOTE` vs `USED_DOWNSTREAM_NOTE`), but path (a) does **not** say the cite was `|arc:` vs model-named. Filed **issue #4490** for an outcome note (or field) that names arc-spread when that is the credit. Until #4317 + #4490, this risk is latent, not live.

5. **Chat/metacognition drop to zero model cites in the headline — intended?** Yes. Live 14d: chat 55 arc / 0 model; metacognition 35 / 0; overall arc 109 uses of 52 experiences of ~717 cites. After deploy those organs' headline cites-made go to 0 and their volume stays on the **via arc** line (now with distinct-experience counts). No durable before/after baseline is stored yet — "print before/after on deploy day" is still the plan (operator / deploy session), not automated. Intended definition change from issue #4186.

6. **Now-reads split: arc-only reads become "cited nothing"?** Yes, intended under the same rule: a read whose only uses are code-expanded cites is "the model named none." Stance **arc reads** are still a separate bucket (`reader_run_ref LIKE thought_decision:%` / `ARC_READS_SQL`); they are not now-reads. The shared filter change was deliberate for rate, cites-made, and the reads split together (#4186).

7. **Dig print for the next two weeks?** Model-cite lines and "closed: N … cited by another organ" will drop for organs that mostly arc-cite (chat, metacognition, much of memory). Via-arc / via-seed lines will carry that volume with uses-of-experiences counts. The "usual a day" break medians still include pre-deploy days for up to 14 days, so some "break: 0 X today; usual N" lines may look like a real quiet day when it is only the rule — treat those with that caveat until the window rolls.

8. **Third mark fallthrough claim?** You were right: the SQL helper walked `CODE_CITE_MARKS`, but dig / sky / Inner Sky branched on the two names. Fixed in `b989c12016`: any non-`None` mark is treated as code-written in dig, sky trail, and Inner Sky `citeText` (not as "X used a …"). A brand-new mark still needs an optional pretty label; it will not count as a model cite.

9. **Nested seed+arc refs?** Split still tries seed first (order of `CODE_CITE_MARKS`). Live: 0 rows with both marks in 14 days. A stance `thought_decision:…|arc:…` citing_ref is built in `record_arc_use` and does not go through seed_citing_ref. A seeded reverie run's own cites use `|seed:`; they are a different `citing_ref`. Nesting would require a writer bug; none found. No test pins nesting because no writer produces it.

10. **Who reads `seed_ref` / new `arc_ref`?** Hub Inner Sky JS (`citeText` / feed) is the consumer of `via` / `seed_ref` / `arc_ref` from `shape_cite`. Dig and sky trail call `split_citing_ref` themselves; they do not read the Hub payload. No other in-repo reader of the Hub cite JSON `seed_ref` field showed up. Shape is described in the PR report (`docs/superpowers/pr-reports/2026-12-06-cite-consumer-rules-pr.md`); not yet a separate schema doc.

11. **Instrument `last_reviewed` bump?** First bump on this branch was date-only. Main already had a real re-read (processes live, dark lanes named); merge took **main's unlock text** (`b989c12016`). Integration rate instruments are not re-baselined in this PR — the deploy-day before/after print is the check for the definition change (#4186).

12. **Morning-after query + how to quote the rate?** After hub + durable-runs + sql-writer rebuild:

```sql
-- Did any output_used act close on an arc experience_use cite since deploy?
SELECT a.act_id, a.actor, a.outcome_note, a.closed_at, eu.citing_ref, eu.citing_organ
FROM grammar_acts a
JOIN temporal_self_event e ON e.correlation_id = a.correlation_id
JOIN experience_use eu ON eu.event_id = e.event_id
WHERE a.signal_id = 'output_used' AND a.closed_at > :deploy_at
  AND a.outcome_value = 1 AND position('|arc:' IN COALESCE(eu.citing_ref,'')) > 0
  AND eu.cited_at >= COALESCE(a.opened_at, a.created_at)
LIMIT 20;
```

Expect **0 rows** until issue #4317. For the integration rate: quote the **headline** (model-named only) and always name the **via arc / via seed** lines beside it; do not compare post-deploy headline to pre-deploy headline without saying the definition changed.

Conflicts with main: resolved (`instruments.yaml` took main's re-reads). CI was green before the merge; re-check after this push.
