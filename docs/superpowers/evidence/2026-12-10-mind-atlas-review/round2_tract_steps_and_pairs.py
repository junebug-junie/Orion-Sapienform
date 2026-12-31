
import sqlite3, json, collections
from datetime import datetime
W=set(json.load(open('/tmp/cids.json')))
c=sqlite3.connect('file:/data/bus_mirror.sqlite?mode=ro',uri=True,timeout=10).cursor()
mx=c.execute('SELECT rowid FROM bus_events ORDER BY rowid DESC LIMIT 1').fetchone()[0]
lo=mx-700000
big=0; n=0; bigW=0
pairs=collections.defaultdict(set)
ch={}
for rid,ts,chan,ln,cid,src in c.execute("SELECT rowid,timestamp,channel,length(envelope_json),CASE WHEN length(envelope_json)<200000 THEN json_extract(envelope_json,'$.correlation_id') END, CASE WHEN length(envelope_json)<200000 THEN json_extract(envelope_json,'$.source.name') END FROM bus_events WHERE rowid>=? ORDER BY rowid",(lo,)):
    n+=1
    if ln>=200000:
        big+=1; continue
    t=datetime.fromisoformat(ts).timestamp()
    if src: pairs[int(t//300)].add((src,chan))
    if not cid or not src: continue
    e=ch.get(cid)
    if e is None: ch[cid]=[t,t,src,chan,0,[1],1]  # last_t,first_t,last_src,last_chan,realhops,segs(step counts),orgsteps
    else:
        if t-e[0]>120: e[5].append(0)
        e[0]=t
        if (src,chan)!=(e[2],e[3]): e[5][-1]+=1
        if src!=e[2]: e[4]+=1
        e[2]=src; e[3]=chan
multi=[e for e in ch.values() if e[4]>=1]
segs=[len(e[5]) for e in multi]
steps=sorted(s for e in multi for s in e[5])
def p(a,q): return a[int(q*(len(a)-1))] if a else None
pc=sorted(len(v) for v in pairs.values())
print(json.dumps({'rows':n,'rows_ge_200k':big,'share_dropped':round(big/n,5),
 'pairs_per_bucket_max':pc[-1] if pc else None,'pairs_per_bucket_p50':p(pc,.5),'buckets':len(pc),
 'ids_multi':len(multi),'segments':sum(segs),'segments_per_id':round(sum(segs)/len(multi),4),'ids_with_gt1_segment':sum(1 for s in segs if s>1),
 'steps_organ_channel_p50_p90_p99_max':[p(steps,.5),p(steps,.9),p(steps,.99),steps[-1]], 'segments_over_200_steps':sum(1 for s in steps if s>200)}))
