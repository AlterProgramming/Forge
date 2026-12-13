#!/usr/bin/env python3
"""Production acceptance benchmark over an OpenAI-compatible local endpoint.
No gold answers in requests. No model-generated code is executed.
One fixed manifest, exact validators, real HTTP latency and concurrency.
"""
import argparse,concurrent.futures,json,os,re,time,urllib.request,statistics,sys
from pathlib import Path
SYSTEM="Follow the user's instructions precisely. Give the requested answer only, without extra explanation unless asked."
HIST_SYSTEM="You exchange compact machine-readable messages. Reply with the exact required value and nothing else."
CASES=[]
def add(category,prompt,gold,kind="exact",system=SYSTEM):
    CASES.append(dict(id=f"case-{len(CASES):02d}",category=category,prompt=prompt,gold=gold,kind=kind,system=system))
for i in range(8):
    for j in range(8):
        if (i+j)%4==0 and i+j<10:
            add("historical_calc",f"ROLE: CALCULATE\nVALUES: X={i},Y={j}\nOPERATION: SUM\nANSWER:",str(i+j),system=HIST_SYSTEM)
for cat,q,a in [
 ("modulo","What is the remainder when 29 is divided by 7? Reply with one digit.","1"),
 ("modulo","What is the remainder when 37 is divided by 6? Reply with one digit.","1"),
 ("composition","What is 3 times 2 minus 1? Reply with one digit.","5"),
 ("composition","What is 2 times 4 minus 5? Reply with one digit.","3"),
 ("ordering","Mia is older than Eli. Eli is older than Zoe. Who is youngest? 0=Mia, 1=Eli, 2=Zoe. Reply with the digit.","2"),
 ("ordering","Box 5 is heavier than box 2. Box 2 is heavier than box 8. Which box is heaviest? Reply with its digit.","5"),
 ("binding","A maps to 7, B maps to 3, C maps to 9. What digit does B map to? Reply with one digit.","3"),
 ("binding","The code for red is 4, blue is 8, green is 6. What is the code for green? Reply with one digit.","6"),
 ("counting","How many letter a characters are in banana? Reply with one digit.","3"),
 ("counting","How many letter s characters are in Mississippi? Reply with one digit.","4"),
 ("logic","Every square has four sides. A triangle is not a square. Does it follow that every triangle has four sides? 0=no, 1=yes. Reply with one digit.","0"),
 ("logic","All the keys are metal. This object is a key. Is it metal? 0=no, 1=yes. Reply with one digit.","1")]:
    add(cat,q,a,system=HIST_SYSTEM)
add("structured","Return only a JSON object with id 17, status 'ready', and an array of tags ['red','blue'].",{"id":17,"status":"ready","tags":["red","blue"]},"json")
add("structured","Extract an object with fields name, units (integer), and expedited (boolean): 'Order from Mina for 12 units, not expedited.' Return JSON only.",{"name":"Mina","units":12,"expedited":False},"json")
add("structured","Return JSON only. Given A=4, B=6, C=2, return the keys in descending value order as {\u0022order\u0022:[...]}.",{"order":["B","A","C"]},"json")
add("code_reasoning","What does this Python expression return? sum(x*x for x in range(5) if x%2==0). Return only the integer.","20")
add("code_reasoning","What is the output of JavaScript: let a=[2,4,6]; console.log(a.filter(x=>x>2).map(x=>x+1).join(',')); Return just the output.","5,7")
add("code_reasoning","A function returns n*(n-1)//2. What integer does it return for n=17?","136")
add("reasoning","A job starts at 09:35 and takes 87 minutes. Return only the finish time as HH:MM.","11:02")
add("reasoning","A 240-page book is read at 18 pages per day. How many whole days are needed to finish? Return only the integer.","14")
add("reasoning","Find the smallest positive integer that leaves remainder 2 when divided by 5 and remainder 3 when divided by 7. Return only the integer.","17")
add("retrieval","Project ALPHA: owner Jo, deadline Friday. Project BETA: owner Sam, deadline Tuesday. Project GAMMA: owner Lee, deadline Thursday. Return only the owner of the project due Tuesday.","Sam")
add("retrieval","Record A17: approved. Record B29: pending. Record C04: rejected. Return the exact ID of the pending record.","B29")
add("retrieval","Context: default quota 40; approved exception for team Birch 65; team Oak 30. What is Birch's quota? Return only the integer.","65")
add("constraint","Return exactly the text READY-17 with no punctuation or explanation.","READY-17")
add("constraint","Return the three words pear apple plum sorted alphabetically, separated by a single comma, without spaces.","apple,pear,plum")
add("constraint","Return only the final two characters of the identifier AB-073-ZQ.","ZQ")
assert len(CASES)==40
def validate(case,output):
    if not isinstance(output,str):return False
    if case["kind"]=="json":
        try:return json.loads(output)==case["gold"]
        except (ValueError,TypeError):return False
    return output.strip()==case["gold"]
def request(base,model,case,timeout):
    payload={"model":model,"messages":[{"role":"system","content":case["system"]},{"role":"user","content":case["prompt"]}],"temperature":0,"max_tokens":128,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}
    req=urllib.request.Request(base.rstrip("/")+"/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ.get("FORGE_API_KEY","local-ci")})
    t=time.monotonic()
    try:
        with urllib.request.urlopen(req,timeout=timeout) as response: raw=json.load(response)
        c=raw["choices"][0];output=c["message"].get("content") or ""
        return dict(id=case["id"],category=case["category"],correct=validate(case,output),output=output,gold=case["gold"],finish_reason=c.get("finish_reason"),usage=raw.get("usage",{}),seconds=time.monotonic()-t,error=None)
    except Exception as e:
        return dict(id=case["id"],category=case["category"],correct=False,output=None,gold=case["gold"],seconds=time.monotonic()-t,error=str(e))
def report(rows):
    categories={}
    for r in rows:
        a=categories.setdefault(r["category"],dict(total=0,correct=0,errors=0))
        a["total"]+=1;a["correct"]+=int(r["correct"]);a["errors"]+=int(r["error"] is not None)
    sec=sorted(r["seconds"] for r in rows)
    return dict(total=len(rows),correct=sum(r["correct"] for r in rows),errors=sum(r["error"] is not None for r in rows),p50_seconds=statistics.median(sec),p95_seconds=sec[min(len(sec)-1,int(.95*len(sec)))],categories=categories)
def main():
    p=argparse.ArgumentParser();p.add_argument("--base",default="http://127.0.0.1:8080/v1");p.add_argument("--model",required=True);p.add_argument("--out",default="production_results.json");p.add_argument("--timeout",type=int,default=300);a=p.parse_args()
    rows=[]
    for c in CASES:
        r=request(a.base,a.model,c,a.timeout);rows.append(r);print("CASE",json.dumps(r),flush=True)
    # Identical fixed load manifest per concurrency; repeated requests test HTTP
    # service, not independent capability. No claim of 1000 concurrent users.
    load={}
    for n in [1,4,8]:
        workload=[CASES[25+i%15] for i in range(8)]
        t=time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            results=list(pool.map(lambda c:request(a.base,a.model,c,a.timeout),workload))
        duration=time.monotonic()-t
        load[str(n)]=dict(report(results),wall_seconds=duration,requests_per_second=len(results)/duration,completion_tokens=sum(r.get("usage",{}).get("completion_tokens",0) for r in results),rows=results)
        print("LOAD",n,json.dumps({k:v for k,v in load[str(n)].items() if k!="rows"}),flush=True)
    result=dict(model=a.model,manifest_version="forge-prod-v1",quality=report(rows),rows=rows,load=load)
    Path(a.out).write_text(json.dumps(result,indent=2));print("SUMMARY",json.dumps({k:v for k,v in result.items() if k not in ("rows","load")}),flush=True)
    # Acceptance gate is a proposal, deliberately separate from task evidence.
    return 0 if result["quality"]["errors"]==0 and all(x["errors"]==0 for x in load.values()) else 1
if __name__=="__main__":sys.exit(main())
