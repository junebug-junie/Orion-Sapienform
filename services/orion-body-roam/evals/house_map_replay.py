"""Does a map of routes predict the car's next place better than counting? An offline test on stored roams.

Read-only. It scores each look only from the looks before it. Design:
docs/superpowers/specs/2026-12-29-body-house-map-design.md, section "The first test".

Export the rows first (one JSON object a line), then run it on that folder with a Python that has numpy:
  dec.jsonl: select row_to_json(t) from (select * from body_roam_decision order by decided_at) t
  seg.jsonl: select row_to_json(t) from (select * from embodied_roam_segment order by started_at) t
  python services/orion-body-roam/evals/house_map_replay.py <folder>
Keep the export out of the repo: the captions describe a private home, and nothing here prints them.
"""
import json,sys,math,re
from collections import defaultdict,Counter
from datetime import datetime
import numpy as np
S=sys.argv[1]; K=4.0
rd=lambda f:[json.loads(l) for l in open(S+'/'+f) if l.strip()]
ts=lambda s:datetime.fromisoformat(s).timestamp()
D=rd('dec.jsonl'); G=rd('seg.jsonl')
bad=defaultdict(list); motion=defaultdict(list); end={}
for g in G:
    t0=ts(g['started_at'])
    for e in g['events']:
        if e[1] in('stuck','blind'): bad[g['roam_id']].append((t0+e[0]/1000,e[1]))
    for r in g['trace']: motion[g['roam_id']].append((t0+r[0]/1000,r[1],r[2],r[4]))
    end[g['roam_id']]=max(end.get(g['roam_id'],0),ts(g['ended_at']))
R=defaultdict(list)
for d in D: R[d['roam_id']].append(d)
order=sorted(R,key=lambda r:R[r][0]['decided_at'])
steps=[]
for r in order:
    L=R[r]
    for i,d in enumerate(L):
        a=ts(d['decided_at']); nxt=L[i+1] if i+1<len(L) else None
        b=ts(nxt['decided_at']) if nxt else end[r]
        if b<=a: continue
        o={x['option_id']:x for x in d['options']}
        m=[x for x in motion[r] if a<=x[0]<b]
        turn=np.mean([x[1]-x[2] for x in m]) if m else 0.0
        things=tuple(sorted(set(o.get('ahead',{}).get('things') or [])))
        tr=any(a<t<=b for t,_ in bad[r]); 
        steps.append(dict(roam=r,t=a,place=d['place_id'],act=d['chosen'] or 'none',free=o.get('ahead',{}).get('free'),nov=o.get('ahead',{}).get('novelty'),
          things=things,cap=d['caption'],prev=L[i-1]['place_id'] if i else None,nplace=nxt['place_id'] if nxt else None,trouble=tr,dt=b-a,turn=('L' if turn<-15 else 'R' if turn>15 else 'S'),prevtr=(any(ts(L[i-1]['decided_at'])<t<=a for t,_ in bad[r]) if i else False)))
print('steps',len(steps),'with next',sum(s['nplace'] is not None for s in steps),'trouble',sum(s['trouble'] for s in steps),'dt median',np.median([s['dt'] for s in steps]))
print('stay share',np.mean([s['nplace']==s['place'] for s in steps if s['nplace']]))
wood=[s for s in steps if s['place']==Counter(x['place'] for x in steps).most_common(1)[0][0]]
print('biggest place: looks',len(wood),'distinct captions',len(set(s['cap'] for s in wood)),'novelty pct10/50/90',np.percentile([s['nov'] for s in wood if s['nov'] is not None],[10,50,90]))
# ---- prequential next place
def shrink(row,prior,k=K):
    n=sum(row.values()); return lambda x:(row.get(x,0)+k*prior(x))/(n+k)
def run_next(keyfns):
    marg=Counter(); stay=[1,1]; tabs=[defaultdict(Counter) for _ in keyfns]; seen=set(); out=[]
    for s in steps:
        if s['nplace'] is None: seen.add(s['place']); continue
        seen.add(s['place']); y=s['nplace'] if s['nplace'] in seen else 'NEW'
        N=len(seen)+1; tot=sum(marg.values())
        m=lambda x:(marg.get(x,0)+1/N)/(tot+1)
        ps=stay[0]/sum(stay); cur=s['place']; mc=1-m(cur)
        base=lambda x:ps if x==cur else (1-ps)*m(x)/mc
        rows=[('marginal',m(y)),('stay_or_marginal',base(y))]
        p=base
        for name,fn in keyfns: 
            pass
        for (name,fns),tab in zip(keyfns,tabs):
            q=base
            for j,fn in enumerate(fns): q=shrink(tab[(j,fn(s))],q)
            rows.append((name,q(y)))
        out.append((s['roam'],dict((n,-math.log(max(v,1e-9))) for n,v in rows),s['place']!=s['nplace']))
        marg[y]+=1; stay[0 if y==cur else 1]+=1; seen.add(s['nplace'])
        for (name,fns),tab in zip(keyfns,tabs):
            for j,fn in enumerate(fns): tab[(j,fn(s))][s['nplace']]+=1
    return out
def report(out,base,label):
    names=list(out[0][1]); roams=sorted(set(o[0] for o in out)); rng=np.random.default_rng(0)
    print('==',label,'n',len(out),'roams',len(roams))
    for n in names:
        per={r:[o[1][n]-o[1][base] for o in out if o[0]==r] for r in roams}
        bs=[]
        for _ in range(4000):
            c=rng.choice(len(roams),len(roams)); v=sum((per[roams[i]] for i in c),[]); bs.append(np.mean(v))
        print('  %-26s mean loss %.3f  diff vs %s %+.3f  90%%[%+.3f,%+.3f]'%(n,np.mean([o[1][n] for o in out]),base,np.mean([o[1][n]-o[1][base] for o in out]),*np.percentile(bs,[5,95])))
P=lambda s:s['place']
nx=run_next([('map_place',[P]),('map_place_act',[P,lambda s:(s['place'],s['act'])]),('map_place_turned*',[P,lambda s:(s['place'],s['turn'])]),('map_place_prev',[P,lambda s:(s['place'],s['prev'])]),('map_place_things',[P,lambda s:(s['place'],s['things'])])])
report(nx,'stay_or_marginal','next place, all steps (log loss; * = uses the turn really driven, known only after)')
report([o for o in nx if o[2]],'stay_or_marginal','next place, only when the place changed')
# ---- prequential trouble
def run_tr(models):
    n=[1.,1.]; tabs=[defaultdict(lambda:[0.,0.]) for _ in models]; out=[]
    for s in steps:
        y=int(s['trouble']); p0=n[1]/sum(n); row={'rate':p0}
        for (name,fns),tab in zip(models,tabs):
            q=p0
            for j,fn in enumerate(fns): c=tab[(j,fn(s))]; q=(c[1]+K*q)/(sum(c)+K)
            row[name]=q
        out.append((s['roam'],{k:(v-y)**2 for k,v in row.items()},y)); n[y]+=1
        for (name,fns),tab in zip(models,tabs):
            for j,fn in enumerate(fns): tab[(j,fn(s))][y]+=1
    return out
fb=lambda s:'none' if s['free'] is None else int(min(.999,s['free'])*4)
tr=run_tr([('free',[fb]),('place',[P]),('place_act',[P,lambda s:(s['place'],s['act'])]),('free_place',[fb,lambda s:(fb(s),s['place'])]),('just_in_trouble',[lambda s:s['prevtr']]),('trouble_place',[lambda s:s['prevtr'],lambda s:(s['prevtr'],s['place'])]),('things',[lambda s:s['things']])])
report(tr,'rate','trouble (stuck or blind) before the next look (Brier)')
print('trouble by place:'); c=defaultdict(lambda:[0,0])
for s in steps: c[s['place']][0]+=1; c[s['place']][1]+=s['trouble']
for k,v in sorted(c.items(),key=lambda x:-x[1][0])[:9]: print('  ',k[-6:],v)
ch=Counter(); 
for s in steps:
    if s['nplace'] and s['nplace']!=s['place']: ch[(s['place'][-4:],s['nplace'][-4:])]+=1
print('routes',len(ch),'seen twice or more',sum(v>1 for v in ch.values()),ch.most_common(8)); print('turn really driven by choice',Counter((s['act'],s['turn']) for s in steps))

# ---- brand-new places left out, and a positive control: would this test see a map that is really there?
def score(steps,K,order2=False,skip_new=True):
    marg=Counter(); stay=[1,1]; tab=defaultdict(Counter); ta=defaultdict(Counter); seen=set(); out=[]
    for s in steps:
        cur,nx,ac=s; seen.add(cur); known=nx in seen; N=len(seen); tot=sum(marg[x] for x in seen)
        m=lambda x:(marg[x]+1/N)/(tot+1)
        if known and N>1:
            ps=stay[0]/sum(stay); base=lambda x:ps if x==cur else (1-ps)*m(x)/(1-m(cur))
            n=sum(tab[cur].values()); q=lambda x:(tab[cur][x]+K*base(x))/(n+K)
            n2=sum(ta[(cur,ac)].values()); q2=(ta[(cur,ac)][nx]+K*q(nx))/(n2+K)
            out.append((-math.log(base(nx)),-math.log(q(nx)),-math.log(q2),cur!=nx))
        if known: marg[nx]+=1; stay[0 if nx==cur else 1]+=1
        tab[cur][nx]+=1; ta[(cur,ac)][nx]+=1; seen.add(nx)
    return np.array(out,float)
real=[(s['place'],s['nplace'],s['turn']) for s in steps if s['nplace']]
for k in (1,4,16,64):
    o=score(real,k); c=o[:,3]==1
    print('real K',k,'n',len(o),'stay/count %.3f place map %.3f map+turn driven %.3f | changed only %.3f %.3f %.3f'%(*o[:,:3].mean(0),*o[c][:,:3].mean(0)))
print('--- positive control: a real map exists. Share of runs where the map beats counting (90% interval, blocks of 12 looks)')
def sim(n,P,rng,noise):
    nb=[rng.choice([j for j in range(P) if j!=i],3,replace=False) for i in range(P)]; cur=0; o=[]
    w=rng.dirichlet(np.ones(P)*1.0)
    for _ in range(n):
        a=rng.integers(3)
        if rng.random()<.69: nx=cur
        else: nx=nb[cur][a] if rng.random()>noise else rng.integers(P)
        o.append((cur,int(nx),int(a))); cur=int(nx)
    return o
for P in (17,40):
  for noise in (0.1,0.4):
    for n in (145,450,900,1800,3600):
        w1=w2=0; T=40
        for t in range(T):
            rng=np.random.default_rng(1000*P+t); o=score(sim(n,P,rng,noise),4)
            for j in (1,2):
                d=o[:,j]-o[:,0]; bl=[d[i:i+12].mean() for i in range(0,len(d)-11,12)]
                b=[np.mean(rng.choice(bl,len(bl))) for _ in range(400)]
                if np.percentile(b,95)<0:
                    if j==1:w1+=1
                    else:w2+=1
        print('places',P,'wrong-view share',noise,'looks',n,'~minutes',round(n*3.03/60),'map wins',w1/T,'map+turn wins',w2/T)
