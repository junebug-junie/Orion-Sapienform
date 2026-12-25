#!/usr/bin/env python3
"""Can clothes carry a name for one day? For each labelled visit: is the closest other visit of the same day the same person?

READ ONLY. DSN=postgresql://orion_sql_writer:... python3 evals/face_model_trial/outfit.py   (from services/orion-sql-writer, on athena)
Pairs already in one group are left out: the live grouping made them with the body picture. Prints counts, no names.

2026-12-24, 1,320 visits of 25 people. Best body match at 0.93 or more: 218 right, 112 wrong. OSNet at 0.89 or more: 85 right, 48 wrong.
With a clear lead over the next person the strongest 5% are still 39 right, 7 wrong. So clothes name nobody (app/vision_belief.py).
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4]), str(HERE.parent)]
from collections import defaultdict
from zoneinfo import ZoneInfo
from sqlalchemy import create_engine,text
import export as ex
from app import vision_person_model as pm
tz=ZoneInfo('America/Denver')
with create_engine(os.environ['DSN']).connect() as c:
    c.execute(text('SET TRANSACTION READ ONLY'))
    person,_=ex.album_people(ex.labels(c,tz),pm.not_a_person_names(c))
    ids=list(person); rows=[]
    for i in range(0,len(ids),1000):
        rows+=c.execute(text("SELECT crop_id,stream_id,observed_at,individual_id,osnet_embedding,embedding,box_xyxy[4]-box_xyxy[2] FROM vision_crop_observation WHERE crop_id=ANY(:i) AND osnet_embedding IS NOT NULL"),dict(i=ids[i:i+1000])).fetchall()
code={n:i for i,n in enumerate(sorted(set(person.values())))}
print('rows',len(rows))
un=lambda v:v/np.linalg.norm(v)
for name,col in (('osnet',4),('siglip',5)):
    g=defaultdict(list)
    for r in rows:
        if r[col] is not None: g[(code[person[r[0]]],r[3],r[2].astimezone(tz).date(),r[1])].append(un(np.array(r[col],float)))
    K=list(g); M=np.stack([un(np.mean(g[k],0)) for k in K]); S=M@M.T
    near=[]
    for i,a in enumerate(K):
        c=[(S[i,j],b[0]) for j,b in enumerate(K) if j!=i and b[2]==a[2] and b[1]!=a[1]]
        if c:
            c.sort(reverse=True); top=c[0]; other=next((x[0] for x in c if x[1]!=top[1]),0); near.append((top[0],top[1]==a[0],top[0]-other))
    n=len(near); print(name,'visits',len(K),'with a same-day other',n,'people',len({k[0] for k in K}))
    for q in (50,75,90,95,98):
        t=np.percentile([x[0] for x in near],q); s=[x for x in near if x[0]>=t]; m=[x for x in s if x[2]>=.05]
        print('  top',100-q,'% bar',round(float(t),2),'right',sum(x[1] for x in s),'wrong',sum(not x[1] for x in s),'| with lead .05 right',sum(x[1] for x in m),'wrong',sum(not x[1] for x in m))
