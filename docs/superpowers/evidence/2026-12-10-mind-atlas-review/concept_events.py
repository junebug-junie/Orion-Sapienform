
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
out={}
for name,sec in (('1h',3600),('6h',21600),('1d',86400)):
    w=windows(sec); prev=None; ev=collections.Counter(); per=[]; qs=[]; ncom=[]; small_ev=0
    for k,g in w.items():
        cs,s,q=comms(g); qs.append(q); ncom.append(len(cs))
        # normalise member weights to shares within window so volume swings do not read as change
        tot=sum(s.values()) or 1
        cs={c:{n:v/tot for n,v in m.items()} for c,m in cs.items()}
        e=collections.Counter()
        if prev is not None:
            par={c:[p for p,pm in prev.items() if wj(pm,m)>=0.3] for c,m in cs.items()}
            kid=collections.defaultdict(list)
            for c,ps in par.items():
                for p in ps: kid[p].append(c)
            for c,ps in par.items():
                if not ps: e['born']+=1; small_ev+= len(cs[c])<=2
                elif len(ps)>1: e['merged']+=1; small_ev+= len(cs[c])<=2
            for p in prev:
                ks=kid.get(p,[])
                if not ks: e['died']+=1; small_ev+= len(prev[p])<=2
                elif len(ks)>1: e['split']+=1
            ev.update(e); per.append(sum(e.values()))
        prev=cs
    n=len(per) or 1
    out[name]={'windows':len(w),'events':dict(ev),'events_per_window_mean':round(sum(per)/n,2),
      'windows_with_split_or_merge':None,'zero_event_windows':sum(1 for x in per if x==0),
      'events_on_concepts_of_size_le2':small_ev,'concepts_per_window_median':sorted(ncom)[len(ncom)//2],
      'Q_min_med_max':[round(min(qs),3),round(sorted(qs)[len(qs)//2],3),round(max(qs),3)]}
print(json.dumps(out,indent=1))
