
import sys, json, collections, datetime as dt
sys.path.insert(0, '/mnt/scripts/Orion-Sapienform-mind-atlas-design')
exec(open('docs/superpowers/evidence/2026-12-10-mind-atlas-review/concept_noise_floor.py').read().split('out={}')[0])
def run(sec):
    w=collections.OrderedDict()
    for b,h in rows: w.setdefault(int(b.timestamp()//sec), []).append((b,h))
    obs=collections.Counter(); prev=None; nw=0
    for k,rs in w.items():
        cs,s,_=comms(build(rs)); cs=norm(cs,s); nw+=1
        if prev is not None: obs.update(events(prev,cs))
        prev=cs
    fl=collections.Counter(); n=0
    for k,rs in w.items():
        a=rs[0::2]; b=rs[1::2]
        if not a or not b: continue
        ca,sa,_=comms(build(a)); cb,sb,_=comms(build(b)); fl.update(events(norm(ca,sa),norm(cb,sb))); n+=1
    return {'windows':nw,'observed':dict(obs),'floor':dict(fl),'floor_pairs':n,
            'split_merge_obs':obs['split']+obs['merged'],'split_merge_floor':fl['split']+fl['merged'],
            'born_died_obs':obs['born']+obs['died'],'born_died_floor':fl['born']+fl['died']}
print(json.dumps({'first':str(rows[0][0]),'last':str(rows[-1][0]),'1h':run(3600),'6h':run(21600)}))
