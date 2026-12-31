
import sys, json, collections, datetime as dt
sys.path.insert(0, '/mnt/scripts/Orion-Sapienform-mind-atlas-design')
from orion.body_atlas.organs import louvain, modularity
rows=[]
for line in open(sys.argv[1]):
    b,h=line.rstrip('\n').split('\t',1)
    rows.append((dt.datetime.fromisoformat(b.replace(' ','T')), json.loads(h)))
def windows(sec):
    w=collections.OrderedDict()
    for b,h in rows:
        k=int(b.timestamp()//sec)
        g=w.setdefault(k, collections.defaultdict(float))
        for e in h:
            a,c=e['from_organ'],e['to_organ']
            if a==c: continue
            key=tuple(sorted((a,c))); g[key]+=e['count']
    return w
def comms(g):
    adj=collections.defaultdict(dict)
    for (a,c),w in g.items():
        adj[a][c]=adj[a].get(c,0)+w; adj[c][a]=adj[c].get(a,0)+w
    adj=dict(adj)
    if not adj: return {}, {}, 0
    p=louvain(adj); q=modularity(adj,p)
    s={n:sum(adj[n].values()) for n in adj}
    cs=collections.defaultdict(dict)
    for n,c in p.items(): cs[c][n]=s[n]
    return dict(cs), s, q
def wj(a,b):
    ks=set(a)|set(b)
    num=sum(min(a.get(k,0),b.get(k,0)) for k in ks); den=sum(max(a.get(k,0),b.get(k,0)) for k in ks)
    return num/den if den else 0

def build(rs):
    g=collections.defaultdict(float)
    for b,h in rs:
        for e in h:
            a,c=e['from_organ'],e['to_organ']
            if a!=c: g[tuple(sorted((a,c)))]+=e['count']
    return g
def norm(cs,s):
    tot=sum(s.values()) or 1
    return {c:{n:v/tot for n,v in m.items()} for c,m in cs.items()}
def events(prev,cs):
    e=collections.Counter()
    par={c:[p for p,pm in prev.items() if wj(pm,m)>=0.3] for c,m in cs.items()}
    kid=collections.defaultdict(list)
    for c,ps in par.items():
        for p in ps: kid[p].append(c)
    for c,ps in par.items():
        if not ps: e['born']+=1
        elif len(ps)>1: e['merged']+=1
    for p in prev:
        ks=kid.get(p,[])
        if not ks: e['died']+=1
        elif len(ks)>1: e['split']+=1
    return e
out={}
for name,sec in (('1h',3600),('6h',21600),('1d',86400)):
    grp=collections.defaultdict(list)
    for b,h in rows: grp[int(b.timestamp()//sec)].append((b,h))
    tot=collections.Counter(); n=0
    for k,rs in grp.items():
        a=[r for i,r in enumerate(rs) if i%2==0]; b=[r for i,r in enumerate(rs) if i%2==1]
        if not a or not b: continue
        ca,sa,_=comms(build(a)); cb,sb,_=comms(build(b))
        tot.update(events(norm(ca,sa),norm(cb,sb))); n+=1
    out[name]={'pairs':n,'events':dict(tot),'per_pair':round(sum(tot.values())/max(n,1),2)}
print(json.dumps(out))
