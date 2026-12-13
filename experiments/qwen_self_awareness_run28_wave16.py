"""Run28: separate observation matching, state update, and downstream composition.
Sixteen independent seeds; inherited WSE with equal 256-token records and dense
replay. Only four bounded mask operators, no arbitrary code execution.
External exact masks are a supplied computational resource, not self-discovery.
"""
import argparse,json,random,time,tempfile,resource
from pathlib import Path
from functools import reduce
import torch
import qwen_self_awareness_run27_repair as prev
r=prev.r;c=r.c;p=r.p
p.BUDGET=256
OPS=["AND (intersection)","OR (union)","XOR (symmetric difference)","REPLACE (new mask)"]
SEEDS=list(range(111,127))
def update(op,a,b):
    return [{"AND":a&b,"OR":a|b,"XOR":a^b,"REPLACE":b}[op.split()[0]]][0]
def bits(x):return format(x,"04b")
def encode_mask(flags):return sum(int(v)<<(3-i) for i,v in enumerate(flags))
def apply(op,ms):return reduce(lambda a,b:update(op,a,b),ms,15)
def unique(mask,opts):
    idx=[i for i in range(4) if mask&(1<<(3-i))]
    return opts[idx[0]] if len(idx)==1 else None
def mask_for(pred,obs):
    return encode_mask([all(a==b for a,b in zip(row,obs)) for row in pred])
def exact_groups(pred,obs):
    return [mask_for([v[:1] for v in pred],obs[:1]),mask_for([v[1:] for v in pred],obs[1:])]
def text_table(opts,pred,obs):
    return "Observed outputs: "+",".join(map(str,obs))+". Candidate predictions: "+"; ".join(op+" -> "+",".join(map(str,row)) for op,row in zip(opts,pred))+"."
def transfer_cases(seed):
    rng=random.Random(seed+45000);out=[]
    for _ in range(16):
        target=rng.randrange(4);others=[i for i in range(4) if i!=target]
        rng.shuffle(others)
        a=encode_mask([i in [target,others[0]] for i in range(4)])
        b=encode_mask([i in [target,others[1]] for i in range(4)])
        out.append(dict(first=a,second=b,target=encode_mask([i==target for i in range(4)])))
    return out
@torch.no_grad()
def run(seed):
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    rev=getattr(c.model.config,"_commit_hash",None);assert rev==r.prev.p.REV,rev
    start=time.perf_counter();rng=random.Random(seed)
    pairs=[(3,5),(6,3),(10,12),(15,6)]
    rng.shuffle(pairs)
    assert len({tuple(update(op,a,b) for a,b in pairs) for op in OPS})==4
    cases=[r.make(seed,i) for i in range(4)]
    transfers=transfer_cases(seed)
    result=dict(run=28,seed=seed,revision=rev,budget=p.BUDGET,training_masks=pairs,cases=cases,transfer_cases=transfers,acquisitions={},transfers={},rows=[],builds=[],calls=[],weights_updated=False)
    out=Path(f"run28-{seed}.json")
    def save():out.write_text(json.dumps(result,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        counter=0
        def build(record):
            nonlocal counter
            counter+=1
            n=len(c.encode(record));overhead=len(c.encode(p.HEADER+"Retained record:\n"))+len(c.encode("\nEnd retained record.\n"))
            assert n+overhead<=p.BUDGET,(counter,n,overhead)
            a=c.Archive(Path(tmp)/str(counter),p.retained_ids(record),4)
            st=c.build(a);result["builds"].append(dict(id=counter,raw_tokens=n,record=record,stats=st))
            return a,counter
        def pick(record,mode,question,opts,method="single"):
            arc,bid=build(record)
            chosen,s=prev.pick(arc,mode,question,opts,method)
            result["calls"].append(dict(build_id=bid,mode=mode,chosen=chosen,detail=s))
            return chosen
        def neural_mask(pred,obs,mode):
            # Per-candidate judgments isolate numerical matching from update.
            rec="Observed outputs: "+",".join(map(str,obs))+"."
            arc,bid=build(rec)
            fn=c.archive_query if mode=="archive" else c.reference
            flags=[]
            for i,row in enumerate(pred):
                yesfirst=(i+seed)%2==0
                labels=["Yes","No"] if yesfirst else ["No","Yes"]
                q="\nCandidate predicted outputs: "+",".join(map(str,row))+". Are all predicted outputs exactly equal to the observed outputs in order?\n1. "+labels[0]+"\n2. "+labels[1]+"\nReturn only the number."+p.END
                ids=c.encode(q);z,stats=fn([arc],ids)
                ix,ch=p.choose(z,"12");flags.append(labels[ix]=="Yes")
                result["calls"].append(dict(build_id=bid,mode=mode,chosen=labels[ix],candidate=i,detail=dict(choice=ch,stats=stats,query_tokens=len(ids))))
            return encode_mask(flags)
        for mode in ["archive","dense"]:
            learned={}
            # Alternative-rule acquisition controls: identical inputs, different
            # demonstrated transitions. Correctness cannot follow from guessing AND alone.
            for target in OPS:
                text="Mask transitions (old, evidence -> new): "+"; ".join(f"{bits(a)},{bits(b)} -> {bits(update(target,a,b))}" for a,b in pairs)+"."
                opts=OPS[:];random.Random(seed+OPS.index(target)*100).shuffle(opts)
                learned[target]=pick(text,mode,"Which rule produces the observed new masks? A 1 denotes an included candidate.",opts,"rotate4")
            op=learned[OPS[0]]
            result["acquisitions"][mode]=learned
            result["transfers"][mode]=dict(learned_correct=sum(apply(op,[t["first"],t["second"]])==t["target"] for t in transfers),classical_correct=sum(apply(OPS[0],[t["first"],t["second"]])==t["target"] for t in transfers),corrupted_correct=sum(apply(OPS[1],[t["first"],t["second"]])==t["target"] for t in transfers),n=len(transfers))
            for i,t in enumerate(cases):
                a,b=t["target"],t["target2"];opts1=t["order1"];opts2=t["order3"]
                obs1=[r.f(a,x,y) for x,y in t["train"]]
                pred1=[[r.f(v,x,y) for x,y in t["train"]] for v in opts1]
                masks1=exact_groups(pred1,obs1)
                neural=[neural_mask([v[:1] for v in pred1],obs1[:1],mode),neural_mask([v[1:] for v in pred1],obs1[1:],mode)]
                firsts={
                    "prior_raw":pick("Observed: "+r.fmt1(t["train"],a),mode,"Which expression matches every observed score?",opts1),
                    "prediction_table":pick(text_table(opts1,pred1,obs1),mode,"Which candidate matches all observed outputs?",opts1),
                    "learned_exact_evidence":unique(apply(op,masks1),opts1),
                    "learned_neural_evidence":unique(apply(op,neural),opts1),
                    "classical_exact":unique(apply(OPS[0],masks1),opts1),
                    "corrupted_update":unique(apply(OPS[1],masks1),opts1),
                    "shuffled_evidence":unique(apply(op,[masks1[0],((masks1[1]<<1)|(masks1[1]>>3))&15]),opts1)
                }
                for policy,f in firsts.items():
                    g=None;masks2=None
                    if f is not None:
                        obs2=[r.val(a,b,x,y,k) for x,y,k in t["compose"]]
                        pred2=[[r.val(f,v,x,y,k) for x,y,k in t["compose"]] for v in opts2]
                        masks2=exact_groups(pred2,obs2)
                        if policy=="prior_raw":
                            g=pick(f"Retained F={f}. Observed: "+r.fmt2(t["compose"],a,b),mode,"Which expression transforms F and c to match the observations?",opts2)
                        elif policy=="prediction_table":
                            g=pick(text_table(opts2,pred2,obs2),mode,"Which transformation matches all observed outputs?",opts2)
                        else:
                            updater=OPS[0] if policy=="classical_exact" else OPS[1] if policy=="corrupted_update" else op
                            # Same acquired updater reused at a second computational level.
                            g=unique(apply(updater,masks2),opts2)
                    correct=sum(r.val(f,g,x,y,k)==r.val(a,b,x,y,k) for x,y,k in t["hold"]) if f is not None and g is not None else 0
                    result["rows"].append(dict(case=i,mode=mode,policy=policy,target=[a,b],selected=[f,g],first_exact=f==a,program_exact=[f,g]==[a,b],covered=f is not None and g is not None,holdout_correct=correct,holdout_n=len(t["hold"]),exact_masks=masks1,neural_masks=neural,composition_masks=masks2,learned_rule=op))
                save()
                print("PROGRESS",seed,mode,i,len(result["rows"]),flush=True)
    summary={}
    for mode in ["archive","dense"]:
        for policy in sorted(firsts):
            rr=[v for v in result["rows"] if v["mode"]==mode and v["policy"]==policy]
            summary[mode+"_"+policy]=dict(n=len(rr),first_exact=sum(v["first_exact"] for v in rr),program_exact=sum(v["program_exact"] for v in rr),coverage=sum(v["covered"] for v in rr),holdout_correct=sum(v["holdout_correct"] for v in rr),holdout_n=sum(v["holdout_n"] for v in rr))
    result["summary"]=summary;result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
    print("RESULT",json.dumps(dict(seed=seed,acquisitions=result["acquisitions"],transfers=result["transfers"],summary=summary,elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--seed",type=int,choices=SEEDS,required=True);run(a.parse_args().seed)
