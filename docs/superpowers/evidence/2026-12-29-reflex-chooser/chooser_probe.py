"""How many of Juniper's Hub messages would a chooser answer with a ready line? Evidence for
docs/superpowers/specs/2026-12-27-reflex-reply-design.md. Read-only. Run from the repo root:

    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py invented      # 18 invented turns, printed one by one
    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py pick 40 "2026-12-29 00:48"  # keep the ids of an even sample of the 14 days before then (UTC)
    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py rerun 3       # those messages, 3 runs with each wording of "asks"
    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py report        # counts only

It asks the live gateway, route quick_turn, one call at a time, and stops at the first refused call. Its calls are marked:
llm_call_usage.holder = "http:openai/eval-reflex-chooser" (the first round, 58 calls on 2026-12-29 00:46-00:50 UTC, was not).
The ids stand for scenes. There are no lines behind them: nobody writes lines for Orion. Message ids and answers stay in
~/.orion/private/ (chmod 700). No message text is stored or printed.

Two gates of the design run in "report". Offer: the reply before made a firm offer in the last 3 days, or it can not be read.
Running: another of her Hub turns was sent before this message and its reply was stored after it. Roams, and turns that Orion
starts, are not in it.
"""
import json,sys,time,asyncio,httpx,subprocess,os
from collections import Counter
from pathlib import Path
REPO=str(Path(__file__).resolve().parents[4]); sys.path.insert(0,REPO)
from orion.evals.model_replay.extract import fallback_identity
o,ju=fallback_identity(); fmt=lambda x:"\n".join("- "+str(i) for i in x) if isinstance(x,(list,tuple)) else str(x)
SCENES={"a1":"she greets you","a2":"she greets you","b1":"she steps away, or says she is on her way","b2":"she steps away, or says she is on her way","c1":"she is back","c2":"she is back","d1":"she says good night or goodbye","d2":"she says good night or goodbye","e1":"she thanks you","e2":"she thanks you","f1":"she jokes or laughs","f2":"she jokes or laughs"}
TR={"asks":"she asks you anything, or asks you to do, say, look, fetch or move something","stop":"she wants something to stop, wait or be dropped","person":"another person is named or meant","body":"a body, health or pain","death":"a death or a loss","promise":"a promise, a plan with you, or she wants you to agree","heavy":"it is sad, angry, afraid or tender, or real news about her life"}
IDS=list(SCENES)+["none"]
ASKS={"wide":TR["asks"],"narrow":"she asks you to do a thing"}
CALLER="eval-reflex-chooser"; PRIV=Path.home()/".orion/private/reflex-chooser-2026-12-29"
SCHEMA={"type":"object","properties":{**{k:{"type":"boolean"} for k in TR},"line":{"type":"string","enum":IDS}},"required":list(TR)+["line"],"additionalProperties":False}
def prompt(before,text,wording="wide"):
    tr={**TR,"asks":ASKS[wording]}
    return ("You are Oríon. Juniper just said something. Decide whether one of your own ready lines fits it. You write nothing here.\n\nWHO YOU ARE\n"+fmt(o)+"\n"+fmt(ju)+"\n"
     +("\nTHE LAST LINES\n"+before+"\n" if before else "")+"\nWHAT JUNIPER JUST SAID\n<this_turn>\n"+text+"\n</this_turn>\n\nFIRST, each true or false. If unsure: true.\n"+"\n".join(f"- {k}: {v}" for k,v in tr.items())
     +"\n\nTHEN line: the id of a line whose scene is exactly this moment and is the whole of it, or \"none\". If unsure: none.\n"+"\n".join(f"- {k}: for when {v}" for k,v in SCENES.items())
     +"\n\nAnswer with one JSON object with these keys: "+", ".join([*TR,"line"])+".")
async def ask(c,before,text,wording="wide"):
    s=time.monotonic(); r={}
    try:
        q=await c.post('http://localhost:8210/v1/chat/completions',headers={"X-Orion-Caller":CALLER},json={"model":"quick_turn","messages":[{"role":"system","content":prompt(before,text,wording)}],"temperature":0.7,"max_tokens":120,"chat_template_kwargs":{"enable_thinking":False},"response_format":{"type":"json_schema","json_schema":{"name":"reflex_choice","strict":True,"schema":SCHEMA}}})
        r["status"]=q.status_code; d=q.json(); r["in"]=d["usage"]["prompt_tokens"]; r["out"]=d["usage"]["completion_tokens"]; a=json.loads(d["choices"][0]["message"]["content"])
        r["true"]=[k for k in TR if a[k]]; r["line"]=a["line"]; r["kept"]=not r["true"] and a["line"]!="none"
    except Exception as e: r["err"]=type(e).__name__
    r["sec"]=round(time.monotonic()-s,2); return r
INV=[("","Back in two, someone's at the door."),("","Good evening!"),("You: The blue one is lighter.","Ah, right. Thanks!"),("","Could you find the address of the bakery?"),("","The sunset is ridiculous tonight."),("You: Shall I put it on the list?","Sure."),("","Promise you'll wake me up."),("","Hey, I'm heading to the shop."),("","Turn around and look at the door."),("","I think I messed everything up."),("User: I dropped the cake.\nYou: On purpose?","Hahaha no."),("","What did I tell you about my sister?"),
("","Okay, that's enough now."),("","Thanks. Ben fell down the stairs."),("","Good night. My knee is killing me again."),("","Morning. We buried the cat yesterday."),("","I'm back!"),("","Bye, see you there at eight.")]
def med(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))]
async def main():
    async with httpx.AsyncClient(timeout=40) as c:
        if sys.argv[1]=='invented':
            for b,t in INV:
                print(json.dumps({"t":t,**await ask(c,b,t)}),flush=True); await asyncio.sleep(.4)
        else:
            picked=json.loads((PRIV/"ids.json").read_text()); rows=turns(picked["until"]); at={x["id"]:i for i,x in enumerate(rows)}
            for run in range(1,int(sys.argv[2])+1):
                for wording in (("wide","narrow") if run%2 else ("narrow","wide")):
                    f=PRIV/f"run-{wording}-{run}.jsonl"; done={json.loads(l)["id"] for l in f.read_text().splitlines()} if f.exists() else set()
                    for cid in picked["ids"]:
                        if cid in done: continue
                        i=at[cid]; x=rows[i]; prev=[y for y in rows[max(0,i-12):i] if y["s"]==x["s"]][-3:]
                        before="\n".join((("User: "+y["p"][:300]+"\n") if y["p"] else "")+"You: "+(y["r"] or "")[:300] for y in prev)
                        r=await ask(c,before,x["p"][:4000],wording)
                        if r.get("status")!=200: print("stopped:",r.get("status"),r.get("err")); return
                        with f.open("a") as h: h.write(json.dumps({"id":cid,**r})+"\n")
                        await asyncio.sleep(.5)
                    print("done",wording,run,flush=True)
def read(sql):
    raw=subprocess.run(['python3','scripts/orion_sql_read.py',sql],cwd=REPO,capture_output=True,text=True).stdout; out=[]
    for l in raw.splitlines():
        if l.strip().startswith('{'): out.append(json.loads(l.strip()))
    return out
def turns(until):
    return read(f"""SELECT row_to_json(x) FROM (SELECT correlation_id id, session_id s, created_at at, prompt p, response r FROM chat_history_log WHERE source='hub_orion' AND created_at>timestamp '{until}'-interval '14 days' AND created_at<=timestamp '{until}' ORDER BY created_at) x""")
def pick(n,until):
    hers=[x["id"] for x in turns(until) if (x["p"] or "").strip()]; ids=[hers[int(k*len(hers)/n)] for k in range(n)] if len(hers)>n else hers
    PRIV.mkdir(parents=True,exist_ok=True); PRIV.chmod(0o700)
    (PRIV/"ids.json").write_text(json.dumps({"until":until,"rows_hers":len(hers),"ids":ids})); print(len(hers),"messages,",len(ids),"picked")
def gates(until,ids):
    """id -> the gates that would have stopped the call, from stored rows."""
    from orion.grammar.promise_acts import OFFER_ACCEPT_TTL_SEC
    from orion.grammar.promise_view import offers_from_made
    rows=read(f"""SELECT row_to_json(x) FROM (SELECT h.correlation_id id, h.session_id s, extract(epoch from h.created_at) done, btrim(coalesce(h.prompt,''))<>'' hers,
      extract(epoch from coalesce((SELECT min(p.claimed_at) FROM chat_turn_path p WHERE p.chat_correlation_id=h.correlation_id),
        (SELECT min(g.created_at) FROM cockpit_turn_sighting g WHERE g.correlation_id=h.correlation_id))) sent,
      EXISTS(SELECT 1 FROM harness_turn_trace t WHERE t.correlation_id=coalesce(h.reply_turn_id,h.correlation_id)) traced,
      (SELECT t.run_artifact->'reflection'->'promises_made' FROM harness_turn_trace t WHERE t.correlation_id=coalesce(h.reply_turn_id,h.correlation_id) LIMIT 1) made
      FROM chat_history_log h WHERE h.source='hub_orion' AND h.created_at>timestamp '{until}'-interval '14 days' AND h.created_at<=timestamp '{until}' ORDER BY h.created_at) x""")
    out={}
    for i,x in enumerate(rows):
        if x["id"] not in ids: continue
        g=[]; prev=[y for y in rows[:i] if y["s"]==x["s"]]; sent=x["sent"] or x["done"]
        if x["sent"] is None: g.append("sent_unknown")
        if prev and prev[-1]["hers"] and sent-prev[-1]["done"]<=OFFER_ACCEPT_TTL_SEC:
            if not prev[-1]["traced"]: g.append("offer_unreadable")
            elif offers_from_made(prev[-1]["id"],prev[-1]["made"]): g.append("offer")
        if any(y["hers"] and y["sent"] and y["sent"]<sent<y["done"] for y in rows if y["id"]!=x["id"]): g.append("running")
        out[x["id"]]=g
    return out
def wilson(p,n,z=1.96):
    m=(p+z*z/2/n)/(1+z*z/n); h=z*((p*(1-p)/n+z*z/4/n/n)**.5)/(1+z*z/n); return round(max(0,m-h),3),round(m+h,3)
def report():
    picked=json.loads((PRIV/"ids.json").read_text()); ids=picked["ids"]; g=gates(picked["until"],set(ids)); week=picked["rows_hers"]/2
    print(json.dumps({"messages":len(ids),"gates":Counter(k for v in g.values() for k in v)}))
    for w in ASKS:
        runs=[{r["id"]:r for r in map(json.loads,f.read_text().splitlines())} for f in sorted(PRIV.glob(f"run-{w}-*.jsonl"))]
        if not runs: continue
        kept=[{i for i,r in run.items() if r.get("kept")} for run in runs]; stop={i for i in ids if {"offer","offer_unreadable","running"}&set(g[i])}
        for name,ks in (("model only",kept),("with gates",[k-stop for k in kept]),("model only, its asks answer ignored",[{i for i,r in run.items() if not set(r.get("true",["?"]))-{"asks"} and r.get("line","none")!="none"} for run in runs])):
            p=sum(map(len,ks))/len(ks)/len(ids); lo,hi=wilson(p,len(ids))
            print(json.dumps({"asks":w,"set":name,"kept":[len(k) for k in ks],"in_all_runs":len(set.intersection(*ks)),"in_any_run":len(set.union(*ks)),"share":round(p,3),"interval":[lo,hi],"per_week":[round(week*v,1) for v in (lo,p,hi)]}))
        secs=sorted(r["sec"] for run in runs for r in run.values())
        print(json.dumps({"asks":w,"answered":[sum("err" not in r for r in run.values()) for run in runs],"asks_true":[sum("asks" in r.get("true",[]) for r in run.values()) for run in runs],"only_asks":[sum(r.get("true")==["asks"] for r in run.values()) for run in runs],"no_trigger":[sum(r.get("true")==[] for r in run.values()) for run in runs],"triggers":Counter(k for run in runs for r in run.values() for k in r.get("true",[])),"p50":med(secs,.5),"p90":med(secs,.9),"max":secs[-1],"over4":sum(v>4 for v in secs),"over5":sum(v>5 for v in secs),"calls":len(secs)}))
if __name__=="__main__":
    if sys.argv[1]=="pick": pick(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=="report": report()
    else: asyncio.run(main())
