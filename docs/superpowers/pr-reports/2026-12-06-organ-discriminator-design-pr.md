## Why this exists

Orion's measure of "one system or separate parts" needs parts to cut between, and today nobody can say when a pattern in Orion's activity counts as a real part. The last test showed the strongest pattern is not one: it looks steady on average but falls apart on its weakest day, and most of it is one service ticking on a timer. This document proposes four checks a pattern must pass before it may be called an organ.

## The broader arc

The integration measure (Φ), tracked in issue #3296: fit a model of how Orion's state moves forward, cut Orion into parts every possible way, and see how much the weakest cut loses. That arc needs stable organs to cut between. Until a data-found pattern passes, the five heartbeat seats stand in as preview organs. This proposal is the gate that decides when that can change.

## What came before

- PR #4470 re-ran the slow stability test on 20 days of history and settled that the top pattern ("rank 1") is not an organ. This proposal turns that one-off verdict into a repeatable gate.
- PR #4473 re-ran the trained-network test on the five heartbeat seats; the whole-versus-parts result did not beat chance. That is why nothing here feeds a live measure.
- PR #4518 ranks which channels lead which others. It is a separate layer and does not decide what an organ is.
- Orion reviewed this proposal twice on this PR. Round 1 fixed four loose pass rules. Round 2 (2026-12-09) found that the "remove the clock" check did nothing on real data; revision 3 fixes that and seven other points.

## Related tickets

- The design of the integration measure, which needs stable organs and stays a structural measurement, not a claim about consciousness: issue #3296.
- The request to re-run the stability test once 24 days of bus history existed; it is closed and produced the "rank 1 is not an organ" result this builds on: issue #3931.
- Keep a 5-minute record per heartbeat seat so the network test has 14 or more days of rows; this proposal borrowed its 14-day floor: issue #3886.
- Juniper's yes or no on the six defaults in this proposal; nothing is built before that: issue #4927.
- A bug found while checking Orion's review: the existing leave-one-out check cannot drop a merged channel group: issue #4926.
- Hub handed Orion the first commit's text on a later review round; this PR added the evidence there: issue #4021.

## What this changes

Nothing runs differently. After this merges, there is an agreed, written rule for "is this pattern an organ", with three possible answers: organ, not an organ, or could not measure. The next patch (O1) can then be built against it and give a real verdict on its first run.

## What this does not do

- It adds no code, no live signal, no Hub panel and no label.
- It does not call any pattern an organ. On today's data nothing passes even the first check.
- It does not replace the five heartbeat seats or switch on the live integration measure.
- What the new checks do to real data is not verified: no code exists yet to run them.
- It says nothing about sentience.

## Summary

- Proposal-mode design for a real organ discriminator (cadence residual + stability/min + half-span + leave-one-out).
- Rank 1 remains NOT an organ; Φ keeps heartbeat seats until the gate passes.

## Outcome moved

Design artifact only. No runtime change.

## Current architecture

Mode stability + min clause already in `whole_body_structure.py` / replay; still insufficient alone (cadence base rate ~85%).

## Architecture touched

None (docs).

## Files changed

- `docs/superpowers/specs/2026-12-06-organ-discriminator-design.md`
- `docs/superpowers/pr-reports/2026-12-06-organ-discriminator-design-pr.md`

## Schema / bus / API changes

- none (proposed offline helpers only; no live schema in O1)

## Env/config changes

- none

## Tests run

```text
docs only

Evidence commands for the rev 3 facts (2026-12-09, read role orion_readonly):

python3 scripts/orion_sql_read.py "SELECT count(*) AS buckets, count(*) FILTER (WHERE n_active > 0) AS buckets_any_active, min(n_active) AS min_active, percentile_cont(0.05) WITHIN GROUP (ORDER BY n_active) AS p05, percentile_cont(0.5) WITHIN GROUP (ORDER BY n_active) AS p50, max(n_active) AS max_active FROM (SELECT (SELECT count(*) FROM jsonb_each_text(channel_counts::jsonb) e WHERE e.value::numeric > 0) AS n_active FROM bus_traffic_rollup_5m WHERE NOT partial AND bucket_start >= '2026-11-16T04:00:00Z' AND bucket_start < '2026-12-06T09:00:00Z') s"
-> 5711|5711|46|61|96|147

python3 scripts/orion_sql_read.py "SELECT min(bucket_start) AS first, max(bucket_start) AS last, count(*) AS n, count(*) FILTER (WHERE NOT partial) AS n_full, round(extract(epoch from max(bucket_start)-min(bucket_start))/86400.0,1) AS span_days FROM bus_traffic_rollup_5m"
-> 2026-11-13 04:00:00+00|2026-12-09 20:30:00+00|7636|7508|26.7

Stored r3 numbers: docs/superpowers/evidence/2026-12-06-mode-stability-rerun/stability.json
(whole_body.by_block_length, body_only.by_block_length, merged_copies, half_span_merge_rank1).
Publisher of three rank-1 channels: services/orion-equilibrium-service/app/service.py:905-906, :958.
```

## Evals run

```text
none
```

## Docker/build/smoke checks

```text
none
```

## Review findings fixed

- Finding: Check C said A′ **or** energy, while calling A′ the hard gate. Fix: A′ only; energy report-only.
- Finding: Acceptance 2 “can pass” was vacuous. Fix: hard assert `organ=True` on injected mode.
- Finding: Check D “rank r” ambiguous. Fix: same mode by loading match, not numerical rank.
- Finding: Check B k and intersection strength unset. Fix: top-4 names, intersection size ≥ 2.

Orion's second review (2026-12-09), fixed in rev 3 of the spec:

- Finding: the tick was a yes/no "any survivor published" flag. It is constant on live data, so check C did nothing. Fix: the tick is the shared level of all columns (missing question 5). Evidence: 5,711 of 5,711 buckets active.
- Finding: C could not show an effect, because nothing real passes A. Fix: planted clock and planted organ on the real r3 matrix, as hard assertions (acceptance check 3).
- Finding: after tick removal a mostly-tick channel would be rescaled to full strength. Fix: a column that keeps less than half its variance is dropped from the A′ fit; two dropped top-4 columns fail C.
- Finding: "residualize before PCA" would change every other replay number. Fix: the residualized fit is separate and lives only inside `organ_gate` (missing question 2).
- Finding: no way to say "could not measure". Fix: each check and each mode has three states; A, A′ and D are pinned to the 2d lane with 5 or more pairs.
- Finding: check D read numerical rank 1 and dropped one channel of a publisher family. Fix: anchored match to the reference mode, and the whole publisher family is dropped (missing question 6). Evidence: three of rank 1's top-4 channels come from `orion-equilibrium-service`.
- Finding: acceptance check 4 waited for 14 days that r3 already had (20.2). Fix: span rule stated, O1 runs both windows on its first day.
- Finding: missing question 1 allowed a Hub "candidate modes" label; acceptance said no consumer. Fix: no partial label anywhere; the verdict lives in committed evidence JSON keyed per rank.

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** low. **Concern:** defaults on the six missing questions need Juniper OK before O1 code. **Mitigation:** proposal PR; no implementation until sign-off.
- **Severity:** low. **Concern:** what check C does to the real rank 1 is UNVERIFIED until O1 runs; the spec makes an inert result read "not measurable". **Mitigation:** acceptance checks 3 and 4.
- **Issues opened:** issue #4927 (Juniper's yes on the six defaults, needs-juniper); issue #4926 (leave-one-out never drops a merged column, bug).
- **Issues updated:** issue #4021 (Hub attached the first commit's spec text on a later round).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4519

## Rev 4 (2026-12-10): Orion's third review

Keep-up run, standing in for the author session. Spec changes only, no code.

- Multi-producer channels: D drops one **service** at a time, with every column that service lists.
- `orion:spark:signal` has two producers in code (`orion-equilibrium-service`, `orion-biometrics` `app/main.py:598`). Rev 3 said one.
- Tick null defined (independent circular shifts, 20 draws). A′ partners matched on the kept column set.
- Planted controls pinned: clock ×1.73 on 4 columns, sparse organ ×1.0 on 4, broad zero-sum organ ×0.7 on 28, broad same-sign as report only.
- Known bias written down: C removes broad same-sign modes by construction.
- Every gate run commits its evidence JSON with window bounds.

Evidence commands:

- Bus rollup span: `python3 scripts/orion_sql_read.py "SELECT min(bucket_start), max(bucket_start), count(*) FROM bus_traffic_rollup_5m"` -> `2026-11-13 04:00:00+00|2026-12-10 01:40:00+00|7698`.
- Top-4 producer count per rank (r3 evidence + `channels.yaml`), result 2, 1, 4, 3, 4, 2, 4, 3:

```python
import json,yaml,sys
d=json.load(open('docs/superpowers/evidence/2026-12-06-mode-stability-rerun/stability.json'))
reg=yaml.safe_load(open('orion/bus/channels.yaml'))
ch=reg.get('channels',reg)
items = ch if isinstance(ch,list) else [dict(name=k,**v) for k,v in ch.items()]
prod={c['name']:c.get('producer_services') for c in items}
groups=d['whole_body']['merged_copies']['groups']
print('mode0 keys', list(d['whole_body']['modes'][0].keys()))
print('groups sample', groups[:2])
def members(colname):
  if colname=='bus:orion:signals:*': return [colname]
  for g in groups:
    if isinstance(g,dict):
      if g.get('name')==colname: return g.get('members',[colname])
    elif isinstance(g,list) and colname in g: return g
  return [colname]
for m in d['whole_body']['modes']:
  import re
  top=[re.sub(r'(\(\+\d+ copies\))?\([+-][0-9.]+\)$','',c) for c in m['top_channels']]
  out=[]
  single=0
  for c in top:
    mem=members(c)
    ps=[]
    for x in mem:
      if x.startswith('bus:'):
        ps.append((x, prod.get(x[4:],'UNREGISTERED')))
      else:
        ps.append((x,'level'))
    fams=set()
    ok=True
    for x,p in ps:
      if p=='level': fams.add(x)
      elif p in ('UNREGISTERED',None) or p==['*'] or len(p)!=1: ok=False
      else: fams.add(p[0])
    if ok and len(fams)==1: single+=1
    out.append((c,ps))
  print('rank',m.get('rank'),'single-family top4 =',single,'/4')
  for o in out: print('   ',o)
```

Issues: opened issue #4940 (bus rollup retention not pinned). Defaults still wait on Juniper in issue #4927.
