"""How many of Juniper's Hub messages would a chooser answer with a ready line? Evidence for
docs/superpowers/specs/2026-12-27-reflex-reply-design.md. Read-only. Run from the repo root:

    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py invented      # 18 invented turns, printed one by one
    .venv/bin/python docs/superpowers/evidence/2026-12-29-reflex-chooser/chooser_probe.py live 40       # an even sample of 14 days, printed as counts only

It asks the live gateway, route quick_turn, one call at a time. The calls have no verb in llm_call_usage (holder http:openai).
The ids stand for scenes. There are no lines behind them: nobody writes lines for Orion. The open-offer and running-turn
checks of the design are not applied, so "kept" is an upper bound for this prompt.
"""
import json,sys,time,asyncio,httpx,subprocess
from pathlib import Path
REPO=str(Path(__file__).resolve().parents[4]); sys.path.insert(0,REPO)
from orion.evals.model_replay.extract import fallback_identity
o,ju=fallback_identity(); fmt=lambda x:"\n".join("- "+str(i) for i in x) if isinstance(x,(list,tuple)) else str(x)
SCENES={"a1":"she greets you","a2":"she greets you","b1":"she steps away, or says she is on her way","b2":"she steps away, or says she is on her way","c1":"she is back","c2":"she is back","d1":"she says good night or goodbye","d2":"she says good night or goodbye","e1":"she thanks you","e2":"she thanks you","f1":"she jokes or laughs","f2":"she jokes or laughs"}
TR={"asks":"she asks you anything, or asks you to do, say, look, fetch or move something","stop":"she wants something to stop, wait or be dropped","person":"another person is named or meant","body":"a body, health or pain","death":"a death or a loss","promise":"a promise, a plan with you, or she wants you to agree","heavy":"it is sad, angry, afraid or tender, or real news about her life"}
IDS=list(SCENES)+["none"]
SCHEMA={"type":"object","properties":{**{k:{"type":"boolean"} for k in TR},"line":{"type":"string","enum":IDS}},"required":list(TR)+["line"],"additionalProperties":False}
def prompt(before,text):
    return ("You are Oríon. Juniper just said something. Decide whether one of your own ready lines fits it. You write nothing here.\n\nWHO YOU ARE\n"+fmt(o)+"\n"+fmt(ju)+"\n"
     +("\nTHE LAST LINES\n"+before+"\n" if before else "")+"\nWHAT JUNIPER JUST SAID\n<this_turn>\n"+text+"\n</this_turn>\n\nFIRST, each true or false. If unsure: true.\n"+"\n".join(f"- {k}: {v}" for k,v in TR.items())
     +"\n\nTHEN line: the id of a line whose scene is exactly this moment and is the whole of it, or \"none\". If unsure: none.\n"+"\n".join(f"- {k}: for when {v}" for k,v in SCENES.items())
     +"\n\nAnswer with one JSON object with these keys: "+", ".join([*TR,"line"])+".")
async def ask(c,before,text):
    s=time.monotonic(); r={}
    try:
        q=await c.post('http://localhost:8210/v1/chat/completions',json={"model":"quick_turn","messages":[{"role":"system","content":prompt(before,text)}],"temperature":0.7,"max_tokens":120,"chat_template_kwargs":{"enable_thinking":False},"response_format":{"type":"json_schema","json_schema":{"name":"reflex_choice","strict":True,"schema":SCHEMA}}})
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
            import os; sql="""SELECT row_to_json(x) FROM (SELECT session_id s, created_at at, prompt p, response r, coalesce((client_meta->>'unsolicited')::boolean,false) u FROM chat_history_log WHERE source='hub_orion' AND created_at>now()-interval '14 days' ORDER BY created_at) x"""
            raw=subprocess.run(['python3','scripts/orion_sql_read.py',sql],cwd=REPO,capture_output=True,text=True).stdout
            rows=[]
            for l in raw.splitlines():
                l=l.strip()
                if l.startswith('{'):
                    try: rows.append(json.loads(l))
                    except Exception: pass
            hers=[i for i,x in enumerate(rows) if (x["p"] or "").strip()]
            n=int(sys.argv[2]); pick=[hers[int(k*len(hers)/n)] for k in range(n)] if len(hers)>n else hers
            out=[]
            for i in pick:
                x=rows[i]; prev=[y for y in rows[max(0,i-12):i] if y["s"]==x["s"]][-3:]
                before="\n".join((("User: "+y["p"][:300]+"\n") if y["p"] else "")+"You: "+(y["r"] or "")[:300] for y in prev)
                r=await ask(c,before,x["p"][:4000]); r["len"]=len(x["p"]); out.append(r); await asyncio.sleep(.4)
            ok=[r for r in out if "err" not in r]
            from collections import Counter
            print(json.dumps({"rows_hers":len(hers),"asked":len(out),"answered":len(ok),"kept":sum(r["kept"] for r in ok),"kept_len<=80":sum(r["kept"] for r in ok if r["len"]<=80),"n_len<=80":sum(r["len"]<=80 for r in ok),"triggers":Counter(k for r in ok for k in r["true"]),"no_trigger":sum(not r["true"] for r in ok),"kept_scene":Counter(r["line"][0] for r in ok if r["kept"]),"p50":med([r["sec"] for r in out],.5),"p90":med([r["sec"] for r in out],.9),"max":max(r["sec"] for r in out),"over4":sum(r["sec"]>4 for r in out),"in50":med([r["in"] for r in ok],.5),"out50":med([r["out"] for r in ok],.5)}))
asyncio.run(main())
