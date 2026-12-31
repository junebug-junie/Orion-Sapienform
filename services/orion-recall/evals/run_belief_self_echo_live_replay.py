#!/usr/bin/env python3
"""Read-only live replay of the belief bound on real text (Orion r1 q2 on PR #4786).

Takes every belief recall of one UTC day from recall_telemetry (profile chat.belief.*, a FalkorDB
chat turn among its selected_ids), reads those chat_history_log rows, and runs them through
pcr_fuse_belief_candidates twice, bound on and bound off, at the live belief budget (128 words).
Two shapes, because recall_telemetry does not say which turns were entity-injected: every row as a
recency turn (whole row) and every row as an injected turn (word window, query words as terms).
Prints counts only. Writes the sentences the cap removed to --dropped (default /tmp/...), which
holds chat text: read it, never commit it. Queries go through scripts/orion_sql_read.py
(orion_readonly, one SELECT, READ ONLY transaction).

  python3 services/orion-recall/evals/run_belief_self_echo_live_replay.py --day 2026-12-08
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RECALL_ROOT = _HERE.parent
_REPO = _RECALL_ROOT.parents[1]
for p in (str(_RECALL_ROOT), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)
from app import continuity_authorship as ca
from app import belief_authorship as ba
from app.chat_source_tagging import render_quoted_chat_text
from app.fusion import ENTITY_INJECTED_TAG, pcr_fuse_belief_candidates
from app.profiles import get_profile

ap = argparse.ArgumentParser()
ap.add_argument('--day', required=True)
ap.add_argument('--dropped', default='/tmp/belief_bound_live_replay_dropped.json')
args = ap.parse_args()
day = date.fromisoformat(args.day)
nxt = day + timedelta(days=1)


def _q(sql):
    out = subprocess.run([sys.executable, str(_REPO / 'scripts' / 'orion_sql_read.py'), sql],
                         check=True, capture_output=True, text=True).stdout.strip()
    return json.loads(out) if out else None


win = f"created_at >= '{day}' and created_at < '{nxt}'"
calls = _q("select json_agg(json_build_object('c',corr_id,'q',query,'ids',selected_ids)) from recall_telemetry "
           f"where profile like 'chat.belief.%' and {win} and (backend_counts->>'falkor_chat')::int > 0") or []
rows = {r['id']: r for r in (_q(
    "select json_agg(json_build_object('id',id::text,'p',prompt,'r',response,'m',client_meta,"
    "'t',extract(epoch from created_at))) from chat_history_log where id::text in (select "
    f"jsonb_array_elements_text(selected_ids) from recall_telemetry where profile like 'chat.belief.%' and {win})"
) or [])}
census = ca.author_census([c['ids'] for c in calls], rows)
SENT = re.compile(r'[^.!?]+[.!?]')
def cands(ids, terms, injected):
    out = []
    for i in ids:
        r = rows.get(i)
        if not r: continue
        p, resp, m = r['p'] or '', r['r'] or '', r['m']
        out.append({'id': i, 'source': 'falkor_chat', 'source_ref': 'falkordb', 'uri': i,
            'text': render_quoted_chat_text(p, resp, m)[:1800], 'ts': r['t'], 'score': 0.5,
            'tags': ['falkor','chat','chatturn'] + ([ENTITY_INJECTED_TAG] if injected else [])
                    + ca.author_tags(*ca.row_line_author(p, resp, m)) + ca.reply_author_tags(m),
            'meta': {'pair_user_chars': len(f'ExactUserText: "{p}"'), 'entity_terms': terms}})
    return out
res = {}
dropped_samples = []
for mode in ('recency', 'injected'):
    tot = {'calls': 0, 'lines_on': 0, 'lines_off': 0, 'orion_on': 0, 'orion_off': 0, 'user_on': 0, 'user_off': 0,
           'fired': 0, 'unknown_on': 0, 'empty': 0, 'cut_lines': 0}
    for c in calls:
        terms = [w for w in re.findall(r'[A-Za-z]{5,}', c['q'] or '')][:6]
        cs = cands(c['ids'] or [], terms, mode == 'injected')
        if not cs: continue
        tot['calls'] += 1
        st = {}
        for on in (True, False):
            prof = dict(get_profile('chat.belief.open_loop.v1')); prof['render_budget_tokens'] = 128
            prof['belief_self_echo_bound_enabled'] = on
            b, _ = pcr_fuse_belief_candidates(candidates=[dict(x, meta=dict(x['meta'])) for x in cs], profile=prof,
                retrieval_intent='open_loop', query_text=c['q'] or '',
                entity_boost_map={x['id']: 1.0 for x in cs} if mode == 'injected' else None)
            s = (b.stats.diagnostic or {}).get('belief_authorship') or {}
            st[on] = (s, b)
            k = 'on' if on else 'off'
            tot['lines_'+k] += s.get('rendered_chat_lines', 0)
            tot['orion_'+k] += s.get('orion_reply_chars', 0) + s.get('orion_unprompted_chars', 0)
            tot['user_'+k] += s.get('user_chars', 0)
        s_on, b_on = st[True]
        tot['fired'] += 1 if s_on.get('bound_fired') else 0
        tot['unknown_on'] += s_on.get('unknown_chars', 0)
        tot['empty'] += s_on.get('empty_chat_lines', 0)
        tot['cut_lines'] += s_on.get('orion_lines_clamped', 0)
        tot['rendered_over'] = tot.get('rendered_over', 0) + (1 if s_on.get('rendered_over_allowance') else 0)
        tot['from_' + str(s_on.get('allowance_from'))] = tot.get('from_' + str(s_on.get('allowance_from')), 0) + 1
        if s_on.get('bound_fired') and mode == 'recency':
            off_items = {it.id: it for it in st[False][1].items}
            for it in b_on.items:
                if it.id in s_on.get('orion_cut_line_ids', []):
                    full = ba.split_chat_line(off_items[it.id].snippet)[1]
                    kept = ba.split_chat_line(it.snippet)[1].rstrip(' …')
                    rest = full[len(kept):] if full.startswith(kept) else full
                    dropped_samples.append({'id': it.id, 'kept': kept, 'dropped_sentences': SENT.findall(rest)[:12]})
    res[mode] = tot
json.dump(dropped_samples, open(args.dropped, 'w'), indent=1)
print(json.dumps(res, indent=1)); print('dropped samples', len(dropped_samples))
print('author census', json.dumps(census, indent=1))
