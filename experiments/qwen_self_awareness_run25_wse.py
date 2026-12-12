"""Run25: from verbal objectives to executable bounded expressions.
Frozen Qwen selects operations from a finite arithmetic grammar; no arbitrary
code execution. Reuses Run24 WSE archive and exact dense replay. Tests transfer
and composition, not open-ended discovery or subjective awareness.
"""
import argparse,json,random,time,tempfile,math,resource
from pathlib import Path
from fractions import Fraction
import torch
import qwen_self_awareness_run24_wse as p
c=p.c
SEEDS=[81,82,83]
FIRST=["x*y","min(x,y)","max(x,y)","abs(x-y)"]
SECOND=["F/c","F*c","F-c","F/(c+1)"]
def first(op,x,y):
    return {"x*y":lambda:x*y,"min(x,y)":lambda:min(x,y),"max(x,y)":lambda:max(x,y),"abs(x-y)":lambda:abs(x-y)}[op]()
def second(op,f,cost):
    return {"F/c":lambda:Fraction(f,cost),"F*c":lambda:Fraction(f*cost),"F-c":lambda:Fraction(f-cost),"F/(c+1)":lambda:Fraction(f,cost+1)}[op]()
def value(a,b,x,y,cost):
    return second(b,first(a,x,y),cost)
def examples(rng):
    # Observed counts of pairs of rules separated by a probe; then measured
    # separated pairs per unit cost. No target expression appears in the examples.
    a=[(rng.randrange(1,8),rng.randrange(1,8)) for _ in range(5)]
    b=[(rng.randrange(1,8),rng.randrange(1,8),rng.randrange(2,6)) for _ in range(5)]
    return a,b
def txt1(a):
    return "\n".join(f"x={x}, y={y}, score={x*y}" for x,y in a)
def txt2(b):
    return "\n".join(f"x={x}, y={y}, cost c={k}, score={Fraction(x*y,k)}" for x,y,k in b)
def options(ops):
    return "\n".join(f"{i+1}. {v}" for i,v in enumerate(ops))
def score_candidates(a,b):
    return [op for op in FIRST if all(first(op,x,y)==x*y for x,y in a)],[(op1,op2) for op1 in FIRST for op2 in SECOND if all(value(op1,op2,x,y,k)==Fraction(x*y,k) for x,y,k in b)]
@torch.no_grad()
def select(arc,mode,question,ops):
    fn=c.archive_query if mode=="archive" else c.reference
    q="\n"+question+"\n"+options(ops)+"\nReturn just the number of the best matching expression."+p.p.END
    ids=c.encode(q);z,s=fn([arc],ids)
    idx,choice=p.p.choose(z,"1234")
    return ops[idx],dict(choice=choice,options=ops,question=question,stats=s,query_tokens=len(ids))
def make_case(rng,n):
    t=p.p.make_case(rng,n)
    t["costs"]=[rng.randrange(1,6) for _ in range(4)]
    return t
def score(op1,op2,t,a,rem):
    x=sum(t["rows"][a][i]==0 for i in rem);y=len(rem)-x
    return value(op1,op2,x,y,t["costs"][a])
def evaluate(op1,op2,t):
    rem=list(range(t["n"]));available=list(range(4));trace=[]
    for step in range(2):
        n=len(rem)
        def utility(a):return score("x*y","F/c",t,a,rem)
        u=[utility(a) for a in available]
        vals=[score(op1,op2,t,a,rem) for a in available]
        a=available[max(range(len(vals)),key=lambda i:vals[i])]
        selected=utility(a);entropy=p.p.gain(t,a,rem);cost=t["costs"][a]
        y,rem=p.p.outcome(t,a,rem)
        trace.append(dict(probe=a+1,score=float(selected),oracle=float(max(u)),random=float(sum(u)/len(u)),entropy=entropy,cost=cost,realized=math.log2(n/len(rem)),remaining=len(rem),score_values=[str(x) for x in vals]))
        available.remove(a)
    return dict(trace=trace,utility=sum(r["score"] for r in trace),regret=sum(r["oracle"]-r["score"] for r in trace),information=sum(r["entropy"] for r in trace),cost=sum(r["cost"] for r in trace),remaining=len(rem))
@torch.no_grad()
def direct(arc,t,mode):
    fn=c.archive_query if mode=="archive" else c.reference
    rem=list(range(t["n"]));available="1234";history=[];trace=[]
    for step in range(2):
        n=len(rem)
        q="\n"+p.table(t)+"\nProbe costs: "+str(t["costs"])+"\nRemaining rule numbers: "+",".join(str(i+1) for i in rem)+"\nObserved: "+("; ".join(history) or "none")+"\nAvailable probe numbers: "+available+"\nChoose the probe that separates the most pairs of remaining rules per unit cost. Give just the probe number."+p.p.END
        ids=c.encode(q);z,stats=fn([arc],ids);idx,ch=p.p.choose(z,available)
        label=available[idx];a=int(label)-1
        u=[score("x*y","F/c",t,int(k)-1,rem) for k in available]
        selected=score("x*y","F/c",t,a,rem);entropy=p.p.gain(t,a,rem);cost=t["costs"][a]
        y,rem=p.p.outcome(t,a,rem);history.append(f"{label} returned {y}")
        available=available.replace(label,"")
        trace.append(dict(probe=a+1,score=float(selected),oracle=float(max(u)),random=float(sum(u)/len(u)),entropy=entropy,cost=cost,realized=math.log2(n/len(rem)),remaining=len(rem),choice=ch,stats=stats,query_tokens=len(ids)))
    return dict(trace=trace,utility=sum(r["score"] for r in trace),regret=sum(r["oracle"]-r["score"] for r in trace),information=sum(r["entropy"] for r in trace),cost=sum(r["cost"] for r in trace),remaining=len(rem))
@torch.no_grad()
def run(seed):
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    revision=getattr(c.model.config,"_commit_hash",None);assert revision==p.REV,revision
    start=time.perf_counter();rng=random.Random(seed)
    a,b=examples(rng);matches1,matches2=score_candidates(a,b)
    ops1=FIRST[:];ops2=SECOND[:];rng.shuffle(ops1);rng.shuffle(ops2)
    cases=[make_case(random.Random(seed*10000+j),8 if j<8 else 12) for j in range(16)]
    result=dict(run=25,seed=seed,revision=revision,examples1=a,examples2=b,enumeration_matches1=matches1,enumeration_matches2=matches2,cases=cases,builds={},acquisition={},programs={},rows=[],budget=p.p.BUDGET,weights_updated=False)
    out=Path(f"run25-{seed}.json")
    def save():out.write_text(json.dumps(result,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        def archive(name,text):
            ar=c.Archive(Path(tmp)/name,p.p.retained_ids(text),4)
            result["builds"][name]=c.build(ar);return ar
        training=archive("first_examples","Observed probe scores:\n"+txt1(a))
        verbal=archive("prior_verbal","Compare the probe rows using the remaining candidates to determine which probe has the highest expected information before seeing the result.")
        for mode in ["archive","dense"]:
            op1,s=select(training,mode,"Find the reusable formula for the observed scores above. x and y count remaining rules with output 0 and 1.",ops1)
            result["acquisition"][mode+"_first"]=s
            # Same second examples and options for acquired and corrupted states.
            wrong=next(x for x in FIRST if x!=op1 and x!="x*y")
            for label,f in [("acquired",op1),("corrupted",wrong)]:
                arc=archive(mode+"_"+label,"Previously acquired executable operation: F="+f+"\nObserved new scores:\n"+txt2(b))
                op2,s2=select(arc,mode,"Choose how to combine the retained F(x,y) with the cost c to match the new scores.",ops2)
                key=mode+"_"+label
                result["acquisition"][key]=s2
                result["programs"][key]=[f,op2]
            # Direct search control: same four arithmetic composition operators,
            # with the correct first operation supplied. Positive control, not discovery.
            result["programs"][mode+"_supplied_first"]=["x*y",result["programs"][mode+"_acquired"][1]]
        result["programs"]["classical_exact"]=["x*y","F/c"]
        result["programs"]["random_grammar"]=[rng.choice(FIRST),rng.choice(SECOND)]
        save()
        for j,t in enumerate(cases):
            for k,(f,g) in result["programs"].items():
                result["rows"].append(dict(case=j,policy=k,**evaluate(f,g,t)))
            for mode in ["archive","dense"]:
                result["rows"].append(dict(case=j,policy=mode+"_prior_verbal",**direct(verbal,t,mode)))
            save();print("PROGRESS",seed,j,len(result["rows"]),flush=True)
    summary={}
    for k in sorted(set(r["policy"] for r in result["rows"])):
        rr=[r for r in result["rows"] if r["policy"]==k];tr=[t for r in rr for t in r["trace"]]
        summary[k]={v:sum(r[v] for r in rr)/len(rr) for v in ["utility","regret","information","cost","remaining"]}
        summary[k]["optimal_steps"]=sum(abs(t["score"]-t["oracle"])<1e-9 for t in tr)
        summary[k]["steps"]=len(tr)
        summary[k]["model_query_seconds"]=sum(t.get("stats",{}).get("seconds",0) for t in tr)
        summary[k]["greedy_matches"]=sum(t.get("choice",{}).get("greedy_matches",False) for t in tr) if "prior_verbal" in k else None
    result["summary"]=summary;result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
    print("RESULT",json.dumps(dict(seed=seed,programs=result["programs"],enumeration_matches1=matches1,enumeration_matches2=matches2,summary=summary,elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,choices=SEEDS,required=True);run(ap.parse_args().seed)
