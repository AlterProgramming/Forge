"""Run27: crossed wave of feedback provenance and acquisition readout.
16 independent passes; paired tasks across passes; frozen pinned Qwen.
Retains Run26 WSE archive and dense replay. Bounded expression interpreter only.
"""
import argparse,json,math,random,time,tempfile,resource
from pathlib import Path
import torch
import qwen_self_awareness_run26_wse as r
c=r.c;p=r.p
METHODS=["single","rotate4","verify4","pair4"]
FEEDBACK=["observation","own_prediction","other_prediction","all_predictions"]
SEEDS=[101,102,103,104]
def pick(arc,mode,question,opts,method):
    fn=c.archive_query if mode=="archive" else c.reference
    scores={k:0. for k in opts};calls=[]
    def query(q,labels):
        ids=c.encode("\n"+q+"\nReturn just the number of the selected answer."+p.END)
        z,s=fn([arc],ids)
        tids=[c.encode(k) for k in labels];assert all(len(t)==1 for t in tids)
        tids=[t[0] for t in tids]
        v=z[tids].float();lp=v.log_softmax(0)
        calls.append(dict(question=q,labels=labels,logprobs=lp.tolist(),greedy=c.tok.decode([int(z.argmax())]),greedy_allowed=int(z.argmax()) in tids,query_tokens=len(ids),stats=s))
        return lp.tolist()
    if method in ("single","rotate4"):
        for k in range(1 if method=="single" else 4):
            order=opts[k:]+opts[:k]
            q=question+"\n"+"\n".join(f"{i+1}. {x}" for i,x in enumerate(order))
            lp=query(q,"1234")
            for x,v in zip(order,lp):scores[x]+=v
    elif method=="verify4":
        for k,x in enumerate(opts):
            labels=["Yes","No"] if k%2==0 else ["No","Yes"]
            q=question+"\nCandidate: "+x+"\nDoes this candidate match every observation?\n1. "+labels[0]+"\n2. "+labels[1]
            lp=query(q,"12");scores[x]=lp[labels.index("Yes")]-lp[labels.index("No")]
    else:
        for k,x in enumerate(opts):
            y=opts[(k+1)%4]
            order=[x,y] if k%2==0 else [y,x]
            lp=query(question+"\n1. "+order[0]+"\n2. "+order[1],"12")
            margin=lp[0]-lp[1];scores[order[0]]+=margin;scores[order[1]]-=margin
    chosen=max(opts,key=lambda x:scores[x])
    return chosen,dict(scores=scores,calls=calls,query_seconds=sum(q["stats"]["seconds"] for q in calls),query_tokens=sum(q["query_tokens"] for q in calls))
@torch.no_grad()
def run(pid):
    method=METHODS[(pid-1)%4];feedback=FEEDBACK[(pid-1)//4]
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    revision=getattr(c.model.config,"_commit_hash",None);assert revision==r.prev.p.REV,revision
    start=time.perf_counter()
    cases=[dict(seed=seed,index=i,**r.make(seed,i)) for seed in SEEDS for i in range(4)]
    result=dict(run=27,pass_id=pid,method=method,feedback=feedback,seeds=SEEDS,revision=revision,budget=p.BUDGET,cases=cases,rows=[],builds=[],weights_updated=False)
    out=Path(f"run27-pass-{pid:02d}.json")
    def save():out.write_text(json.dumps(result,indent=2))
    def ask(folder,name,record,mode,question,opts):
        n=len(c.encode(record));overhead=len(c.encode(p.HEADER+"Retained record:\n"))+len(c.encode("\nEnd retained record.\n"))
        assert n+overhead<=p.BUDGET,(name,n,overhead)
        arc=c.Archive(Path(folder)/name,p.retained_ids(record),4)
        build=c.build(arc)
        result["builds"].append(dict(name=name,mode=mode,record=record,raw_tokens=n,**build))
        return pick(arc,mode,question,opts,method)
    for i,t in enumerate(cases):
        with tempfile.TemporaryDirectory() as folder:
            a,b=t["target"],t["target2"];examples=r.fmt1(t["train"],a)
            for mode in ["archive","dense"]:
                prefix=f"{i}-{mode}-"
                q="Which expression matches all observed scores?"
                initial,s0=ask(folder,prefix+"initial","Observed: "+examples,mode,q,t["order1"])
                x,y=next(((x,y) for x,y in t["feedback_pool"] if r.f(initial,x,y)!=r.f(a,x,y)),t["feedback_pool"][0])
                actual=r.f(a,x,y);pred=r.f(initial,x,y)
                alternatives=[op for op in r.FIRST if op!=initial]
                other=random.Random(t["seed"]*1000+t["index"]).choice(alternatives)
                other_pred=r.f(other,x,y)
                record=examples+f". Prior={initial}. New x={x},y={y},observed={actual}."
                if feedback=="own_prediction":record+=f" Prior prediction={pred}."
                elif feedback=="other_prediction":record+=f" Other formula prediction={other_pred}."
                elif feedback=="all_predictions":record+=" Predictions: "+",".join(f"{op}:{r.f(op,x,y)}" for op in r.FIRST)+"."
                revised,s1=ask(folder,prefix+"revise",record,mode,q,t["order2"])
                # Evaluate downstream acquisition after both original and revised state,
                # rather than assuming first-stage correctness automatically yields transfer.
                for stage,op in [("initial",initial),("revised",revised)]:
                    text=f"Retained F={op}. Observed: "+r.fmt2(t["compose"],a,b)
                    op2,s2=ask(folder,prefix+stage+"-compose",text,mode,"Which expression transforms F and c to match all observed scores?",t["order3"])
                    held=[r.val(op,op2,xh,yh,k)==r.val(a,b,xh,yh,k) for xh,yh,k in t["hold"]]
                    result["rows"].append(dict(case=i,mode=mode,stage=stage,target=[a,b],initial=initial,selected=[op,op2],first_exact=op==a,second_exact=op2==b,program_exact=[op,op2]==[a,b],holdout_correct=sum(held),holdout_n=len(held),feedback=dict(x=x,y=y,actual=actual,own_prediction=pred,other=other,other_prediction=other_pred),initial_stats=s0,revision_stats=s1 if stage=="revised" else None,composition_stats=s2))
            save()
        print("PROGRESS",pid,i,len(result["rows"]),flush=True)
    summary={}
    for mode in ["archive","dense"]:
        for stage in ["initial","revised"]:
            rr=[v for v in result["rows"] if v["mode"]==mode and v["stage"]==stage]
            ss=[s for v in rr for s in (v["initial_stats"],v["revision_stats"],v["composition_stats"]) if s]
            summary[mode+"_"+stage]=dict(n=len(rr),first_exact=sum(v["first_exact"] for v in rr),second_exact=sum(v["second_exact"] for v in rr),program_exact=sum(v["program_exact"] for v in rr),holdout_correct=sum(v["holdout_correct"] for v in rr),holdout_n=sum(v["holdout_n"] for v in rr),rescued=sum(v["initial"]!=v["target"][0] and v["first_exact"] for v in rr),damaged=sum(v["initial"]==v["target"][0] and not v["first_exact"] for v in rr),policy_queries=sum(len(s["calls"]) for s in ss),policy_query_tokens=sum(s["query_tokens"] for s in ss),policy_query_seconds=sum(s["query_seconds"] for s in ss),greedy_allowed=sum(q["greedy_allowed"] for s in ss for q in s["calls"]))
    result["summary"]=summary;result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
    print("RESULT",json.dumps(dict(pass_id=pid,method=method,feedback=feedback,summary=summary,elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(a.parse_args().pass_id)
