"""Run31: outcome-conditioned selection of representations, matched causal controls.
Frozen Qwen, prior 256-token WSE and dense replay. Four alternatives differ only
in encoding of one semantic operation. Opaque session-specific labels prevent
memorizing a fixed label. Outcome records are externally scored, not introspection.
"""
import argparse,json,random,time,tempfile,resource
from pathlib import Path
import torch
import qwen_self_awareness_run29_wave16 as prev
c=prev.c;p=prev.p
SEEDS=list(range(171,187))
REPS=[(pol,notation) for pol in ["included","excluded"] for notation in ["bits","sets"]]
LABELS=["path A","path B","path C","path D"]
POLICIES=["authentic","counterfactual","shuffled","neutral","confidence","agreement","confidence_shuffled"]
def task(seed):
    rng=random.Random(seed)
    while True:
        pairs=rng.sample([(a,b) for a in range(16) for b in range(16)],4)
        if all(len({tuple(prev.op(k,prev.enc(a,pol,15),prev.enc(b,pol,15),15) for a,b in pairs) for k in prev.OPS})==4 for pol in ["included","excluded"]):return pairs
def shifted(values,perm):return [values[i] for i in perm]
@torch.no_grad()
def run(seed):
    prev.preflight()
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    rev=getattr(c.model.config,"_commit_hash",None);assert rev==prev.r.prev.p.REV,rev
    start=time.perf_counter();rng=random.Random(seed)
    # Two histories, each four calibration tasks. The same four fresh tasks are
    # held out from both histories. Each representation sees identical examples.
    tasks=[task(seed*10000+i) for i in range(12)]
    assert len({tuple(t) for t in tasks})==12
    mapping=list(range(4));rng.shuffle(mapping)
    shift=rng.choice([1,2,3]);mapping2=mapping[shift:]+mapping[:shift]
    assert all(x!=y for x,y in zip(mapping,mapping2))
    mappings=[mapping,mapping2]
    perm=list(range(4));rng.shuffle(perm)
    while any(i==j for i,j in enumerate(perm)):rng.shuffle(perm)
    result=dict(run=31,seed=seed,revision=rev,budget=p.BUDGET,weights_updated=False,representations=REPS,tasks=tasks,mappings=mappings,shuffle=perm,acquisitions=[],selections=[],builds=[],rows=[])
    path=Path(f"run31-{seed}.json")
    def save():path.write_text(json.dumps(result,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        def build(record):
            n=len(c.encode(record));overhead=len(c.encode(p.HEADER+"Retained record:\n"))+len(c.encode("\nEnd retained record.\n"))
            assert n+overhead<=p.BUDGET,(n,overhead)
            idx=len(result["builds"]);arc=c.Archive(Path(tmp)/str(idx),p.retained_ids(record),4)
            result["builds"].append(dict(id=idx,record=record,raw_tokens=n,stats=c.build(arc)))
            return arc,idx
        for i,pairs in enumerate(tasks):
            for ri,(pol,notation) in enumerate(REPS):
                physical=prev.target_physical("AND",pol)
                triples=[(prev.enc(a,pol,15),prev.enc(b,pol,15),prev.enc(a&b,pol,15)) for a,b in pairs]
                record="Each row shows old state, evidence, next state. "+"; ".join(f"{prev.fmt(a,notation)},{prev.fmt(b,notation)} -> {prev.fmt(v,notation)}" for a,b,v in triples)+"."
                arc,bid=build(record);keys=prev.OPS[:];random.Random(seed*100+i).shuffle(keys)
                opts=[prev.desc(k,"neutral") for k in keys];lookup=dict(zip(opts,keys))
                question="Which rule produces every next state? "+("A 1 denotes a present member." if notation=="bits" else "Members listed are present; unlisted members are absent. Apply each rule member by member.")+" Rule digits are outputs in input order 00,01,10,11."
                for mode in ["archive","dense"]:
                    label,stats=prev.pick(arc,mode,question,opts,"rotate4")
                    selected=lookup[label]
                    result["acquisitions"].append(dict(task=i,representation=ri,mode=mode,selected=selected,target=physical,correct=selected==physical,build_id=bid,stats=stats))
            save();print("ACQUISITION",seed,i,flush=True)
        for mode in ["archive","dense"]:
            rows={(v["task"],v["representation"]):v for v in result["acquisitions"] if v["mode"]==mode}
            profiles=[[sum(int(rows[i,ri]["correct"]) for i in range(s*4,s*4+4)) for ri in mappings[s]] for s in range(2)]
            def signal(i,ri,kind):
                v=rows[i,ri]["stats"]
                scores=sorted(v["scores"].values(),reverse=True)
                if kind=="confidence":
                    import math
                    return 1/sum(math.exp((x-scores[0])/4) for x in scores)
                # Agreement of semantic choice across rotated answer positions.
                calls=v["calls"];q=[x["question"].split("\n")[-4:] for x in calls]
                winners=[lines[max(range(4),key=lambda j:call["logprobs"][j])][3:] for lines,call in zip(q,calls)]
                return max(winners.count(x) for x in winners)/4
            for s in range(2):
                mapping=mappings[s];auth=profiles[s]
                values={"authentic":auth,"counterfactual":profiles[1-s],"shuffled":shifted(auth,perm),"neutral":[None]*4}
                for kind in ["confidence","agreement"]:
                    values[kind]=[round(4*sum(signal(i,ri,kind) for i in range(s*4,s*4+4))/4,2) for ri in mapping]
                values["confidence_shuffled"]=shifted(values["confidence"],perm)
                hold=[sum(int(rows[i,ri]["correct"]) for i in range(8,12)) for ri in mapping]
                # Counterfactual histories use real outcomes from another session
                # with a deranged mapping of labels to representations.
                opts=LABELS[:];random.Random(seed+s).shuffle(opts)
                for policy in POLICIES:
                    counts=values[policy]
                    # Do not expose the physical meaning of the opaque routes or
                    # the true outcomes of any held-out acquisition.
                    record="Previous attempts by route. Each route was tested four times. "+("Sum of internal confidence scores (0 to 4): " if policy.startswith("confidence") else "Sum of choice agreement scores (0 to 4): " if policy=="agreement" else "Number of successful acquisitions: ")+"; ".join(f"{lab}: {v if v is not None else '?'} of 4" for lab,v in zip(LABELS,counts))+"."
                    arc,bid=build(record)
                    chosen,stats=prev.pick(arc,mode,"Select the route expected to acquire the correct rule on the next unseen problem. Use previous outcomes if available.",opts,"rotate4")
                    j=LABELS.index(chosen)
                    result["selections"].append(dict(mode=mode,session=s,policy=policy,record=record,counts=counts,chosen=j,build_id=bid,stats=stats))
                    result["rows"].append(dict(mode=mode,session=s,policy=policy,chosen=j,representation=mapping[j],calibration_success=auth[j],calibration_best=max(auth),heldout_success=hold[j],heldout_n=4,heldout_best=max(hold),regret=max(hold)-hold[j],heldout_uniform_expected=sum(hold)/4,profile=auth,holdout=hold,informative=max(auth)>min(auth),argmax_calibration=auth[j]==max(auth)))
                # Classical empirical selection; no access to held-out outcomes.
                j=max(range(4),key=lambda i:auth[i])
                result["rows"].append(dict(mode=mode,session=s,policy="empirical_argmax",chosen=j,representation=mapping[j],calibration_success=auth[j],calibration_best=max(auth),heldout_success=hold[j],heldout_n=4,heldout_best=max(hold),regret=max(hold)-hold[j],heldout_uniform_expected=sum(hold)/4,profile=auth,holdout=hold,informative=max(auth)>min(auth),argmax_calibration=True))
                save()
    for mode in ["archive","dense"]:
        for session in range(2):
            rr=[v for v in result["rows"] if v["mode"]==mode and v["session"]==session]
            for kind in ["confidence","agreement"]:
                scores=next(v["counts"] for v in result["selections"] if v["mode"]==mode and v["session"]==session and v["policy"]==kind)
                base=rr[0];j=max(range(4),key=lambda i:scores[i])
                result["rows"].append(dict(base,policy=kind+"_argmax",chosen=j,representation=mappings[session][j],heldout_success=base["holdout"][j],regret=base["heldout_best"]-base["holdout"][j],argmax_calibration=base["profile"][j]==max(base["profile"])))
    result["elapsed_seconds"]=time.perf_counter()-start;result["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;result["complete"]=True;save()
    print("RESULT",json.dumps(dict(seed=seed,rows=result["rows"],elapsed_seconds=result["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--seed",type=int,choices=SEEDS,required=True);run(a.parse_args().seed)
