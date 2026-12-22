
import sqlite3, json
W=set(json.load(open("/tmp/cids.json")))  # correlation ids of http_anthropic llm_call_usage rows in the window
c=sqlite3.connect('file:/data/bus_mirror.sqlite?mode=ro',uri=True,timeout=10).cursor()
mx=c.execute('SELECT rowid FROM bus_events ORDER BY rowid DESC LIMIT 1').fetchone()[0]
rows=c.execute("SELECT json_extract(envelope_json,'$.correlation_id'), json_extract(envelope_json,'$.source.name'), channel FROM bus_events WHERE rowid>=? AND length(envelope_json)<200000 ORDER BY rowid ASC",(mx-720000,))
out={}
for cid,src,chn in rows:
    if cid in W:
        s=out.setdefault(cid,[])
        if not s or s[-1][0]!=src: s.append([src,chn])
print(json.dumps(out))
