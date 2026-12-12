"""Run26: candidate-specific feedback and downstream acquisition.
Frozen Qwen; inherited 4-bit WSE and dense replay; matched two-attempt controls.
Test functional revision, not phenomenal consciousness. No arbitrary execution.
"""
import argparse,json,random,time,tempfile,resource
from pathlib import Path
from itertools import product
import torch
import qwen_self_awareness_run25_wse as prev
c=prev.c
p=prev.p.p
SEEDS=[91,92,93]
FIRST=prev.FIRST
SECOND=prev.SECOND
BUDGET=p.BUDGET
def f(op,x,y):return prev.first(op,x,y)
def g(op,fval,cost):return prev.second(op,fval,cost)
def val(a,b,x,y,k):return g(b,f(a,x,y),k)
def fmt1(samples,target):
    return "; ".join(f"x={x},y={y},observed={f(target,x,y)}" for x,y in samples)
def fmt2(samples,a,b):
    return "; ".join(f"x={x},y={y},c={k},observed={val(a,b,x,y,k)}" for x,y,k in samples)
def make(seed,i):
    r=random.Random(seed*10000+i)
    target=FIRST[i]
    target2=SECOND[(i+seed)%4]
    pool=list(product(range(1,8),repeat=2));r.shuffle(pool)
    for j in range(0,len(pool)-3):
        train=pool[j:j+3]
        if [a for a in FIRST if all(f(a,x,y)==f(target,x,y) for x,y in train)]==[target]:break
    else:raise RuntimeError("no identifying first examples")
    feedback_pool=[xy for xy in pool if xy not in train]
    pool2=list(product(range(8,12),range(8,12),range(2,6)));r.shuffle(pool2)
    for j in range(len(pool2)-3):
        compose=pool2[j:j+3]
        if [b for b in SECOND if all(val(target,b,x,y,k)==val(target,target2,x,y,k) for x,y,k in compose)]==[target2]:break
    else:raise RuntimeError("no identifying composition examples")
    hold=r.sample(list(product(range(13,20),range(13,20),range(6,10))),24)
    order1=FIRST[:];order2=FIRST[:];order3=SECOND[:]
    for a in (order1,order2,order3):r.shuffle(a)
    return dict(target=target,target2=target2,train=train,feedback_pool=feedback_pool,compose=compose,hold=hold,order1=order1,order2=order2,order3=order3)
@torch.no_grad()
def run(seed):
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    revision=getattr(c.model.config,"_commit_hash",None);assert revision==prev.p.REV,revision
    start=time.perf_counter()
    cases=[make(seed,i) for i in range(4)]
    result=dict(run=26,seed=seed,revision=revision,cases=cases,rows=[],builds=[],budget=BUDGET,weights_updated=False)
    out=Path(f"run26-{seed}.json")
    def save():out.write_text(json.dumps(result,indent=2))
    def ask(folder,name,record,mode,question,opts):
        rawlen=len(c.encode(record))
        overhead=len(c.encode(p.HEADER+"Retained record:\n"))+len(c.encode("\nEnd retained record.\n"))
        assert rawlen+overhead<=BUDGET,(name,rawlen,overhead)
        ids=p.retained_ids(record)
        arc=c.Archive(Path(folder)/name,ids,4)
        build=c.build(arc)
        op,s=prev.select(arc,mode,question,opts)
        result["builds"].append(dict(name=name,mode=mode,record=record,raw_tokens=rawlen,retained_tokens=len(ids),**build))
        return op,s
    for i,t in enumerate(cases):
        with tempfile.TemporaryDirectory() as folder:
            a,b=t["target"],t["target2"]
            for mode in ["archive","dense"]:
                prefix=f"{i}-{mode}-"
                examples=fmt1(t["train"],a)
                question="Which formula exactly matches the observed examples? Choose a number."
                initial,init_stats=ask(folder,prefix+"initial","Observed scores: "+examples,mode,question,t["order1"])
                # Same additional actual example for true and masked feedback.
                # A deterministic external environment selects a falsifier, if one exists.
                x,y=next(((x,y) for x,y in t["feedback_pool"] if f(initial,x,y)!=f(a,x,y)),t["feedback_pool"][0])
                actual=f(a,x,y);pred=f(initial,x,y)
                record="Original examples: "+examples+f". Previous formula: {initial}. New observed example: x={x},y={y},observed={actual}."
                options=t["order2"]
                revisions={}
                for condition,extra in [("counterexample",f" Previous formula predicts {pred}."),("masked_prediction"," Previous formula prediction not shown.")]:
                    op,s=ask(folder,prefix+condition,record+extra,mode,question,options)
                    revisions[condition]=(op,s)
                # Equal number of model calls for both revised policies. The original
                # one-attempt baseline is cheaper, not advertised as equal compute.
                for condition,(op,rs) in {"initial_only":(initial,None),**revisions}.items():
                    record2=f"Retained executable formula F={op}. New observed scores: "+fmt2(t["compose"],a,b)
                    op2,ss=ask(folder,prefix+condition+"-compose",record2,mode,"Which transformation of retained F and cost c exactly matches the new observations?",t["order3"])
                    held=[val(op,op2,xh,yh,k)==val(a,b,xh,yh,k) for xh,yh,k in t["hold"]]
                    result["rows"].append(dict(case=i,mode=mode,policy=condition,target=[a,b],initial=initial,selected=[op,op2],feedback=dict(x=x,y=y,actual=actual,predicted=pred),initial_stats=init_stats,revision_stats=rs,composition_stats=ss,first_exact=op==a,second_exact=op2==b,program_exact=[op,op2]==[a,b],holdout_correct=sum(held),holdout_n=len(held)))
                save()
        print("PROGRESS",seed,i,len(result["rows"]),flush=True)
    summary={}
    for mode in ["archive","dense"]:
        for condition in ["initial_only","counterexample","masked_prediction"]:
            rr=[r for r in result["rows"] if r["mode"]==mode and r["policy"]==condition]
            summary[mode+"_"+condition]=dict(n=len(rr),first_exact=sum(r["first_exact"] for r in rr),second_exact=sum(r["second_exact"] for r in rr),program_exact=sum(r["program_exact"] for r in rr),holdout_correct=sum(r["holdout_correct"] for r in rr),holdout_n=sum(r["holdout_n"] for r in rr),rescued=sum(r["initial"]!=r["target"][0] and r["first_exact"] for r in rr),damaged=sum(r["initial"]==r["target"][0] and not r["first_exact"] for r in rr),revision_greedy_matches=sum(r["revision_stats"]["choice"]["greedy_matches"] for r in rr if r["revision_stats"] is not None))
    result["summary"]=summary;result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
    print("RESULT",json.dumps(dict(seed=seed,summary=summary,elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--seed",type=int,choices=SEEDS,required=True);run(a.parse_args().seed)
