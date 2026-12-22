
import sqlite3, json, collections
from datetime import datetime
c=sqlite3.connect('file:/data/bus_mirror.sqlite?mode=ro',uri=True,timeout=10).cursor()
mx=c.execute('SELECT rowid FROM bus_events ORDER BY rowid DESC LIMIT 1').fetchone()[0]
lo=mx-700000
rows=c.execute("SELECT timestamp, json_extract(envelope_json,'$.correlation_id'), json_extract(envelope_json,'$.source.name') FROM bus_events WHERE rowid>=? AND length(envelope_json)<200000 ORDER BY rowid ASC",(lo,))
ch={}; first=last=None; n=0
DOORS={'http:anthropic','http:openai','llm-gateway'}
for ts,cid,src in rows:
    n+=1
    if first is None: first=ts
    last=ts
    if not cid or not src: continue
    e=ch.get(cid)
    if e is None: ch[cid]=[ts,ts,[src]]
    else:
        e[1]=ts
        if e[2][-1]!=src: e[2].append(src)
steps=collections.Counter(); multi=0; mx_steps=0; durs=[]
door={}
for cid,(t0,t1,s) in ch.items():
    k=len(s)-1
    if k>=1:
        multi+=1; steps[min(k,1000)]+=1; mx_steps=max(mx_steps,k)
        durs.append((datetime.fromisoformat(t1)-datetime.fromisoformat(t0)).total_seconds())
    if 'http:anthropic' in s:
        nd=[x for x in s if x not in DOORS]
        door[cid]=[s[0], nd[0] if nd else None]
durs.sort()
def pct(p): return round(durs[int(p*(len(durs)-1))],1) if durs else None
big=sorted(steps.items())
print(json.dumps({'n':n,'first':first,'last':last,'cids':len(ch),'multi':multi,'max_steps':mx_steps,
 'steps_dist':big[:12],'steps_ge_20':sum(v for k,v in big if k>=20),'steps_ge_40':sum(v for k,v in big if k>=40),'steps_ge_200':sum(v for k,v in big if k>=200),
 'dur_p50_p90_p99_max':[pct(.5),pct(.9),pct(.99),pct(1)],'door':door}))
