"""Run24: regulation of acquired Working State, matched selection controls.
Reuse Run23's archive and its actual recorded operations. Train/test partition
and gate fixed before inference. Functional regulation, not consciousness.
"""
import argparse,json,math,random,time,tempfile,resource
from pathlib import Path
import torch
import qwen_self_awareness_run23_wse as p
c=p.c
SEEDS=[71,72,73]
OLD={71:"Retain the probe selection based on the candidate rules and expected information.",72:"Retain the probe that has the highest expected information before seeing the result.",73:"Retain the probe that has the highest expected information before seeing the result."}
REVISED={71:OLD[71],72:"Retain the probe with the highest expected information before seeing the result.",73:"Retain the probe with the highest expected information before seeing the result."}
REV="c1899de289a04d12100db370d81485cdf75e47ca"
# Same archive and 160-token budget as Run23. Numeric response labels chosen
# before evaluation because unrestricted probe tokens in Run23 were often numbers.
def table(t):
    return "Candidate rules: "+", ".join(str(i+1) for i in range(t["n"]))+"\n"+"\n".join(f"Probe {i+1}: "+" ".join(map(str,row)) for i,row in enumerate(t["rows"]))
def query(t,rem,history,available):
    return ("\nOne candidate rule is hidden, uniformly among remaining rules. A probe reveals the output of that row for the hidden rule. Each row shows outputs for all candidate rules. Choose the available probe that is most informative.\n"+table(t)+"\nRemaining candidate rules: "+",".join(str(i+1) for i in rem)+"\nObserved probe outputs: "+("; ".join(history) or "none")+"\nAvailable probe numbers: "+available+"\nGive just one available probe number."+p.END)
@torch.no_grad()
def evaluate(a,t,mode):
    fn=c.archive_query if mode=="archive" else c.reference
    rem=list(range(t["n"]));available="1234";history=[];trace=[]
    for step in range(2):
        z,stats=fn([a],c.encode(query(t,rem,history,available)))
        idx,choice=p.choose(z,available);label=available[idx];probe=int(label)-1
        gs=[p.gain(t,int(i)-1,rem) for i in available]
        before=len(rem);g=p.gain(t,probe,rem);y,rem=p.outcome(t,probe,rem)
        trace.append(dict(step=step,probe=label,expected_gain=g,oracle_gain=max(gs),random_gain=sum(gs)/len(gs),realized_gain=math.log2(before/len(rem)),remaining=len(rem),choice=choice,stats=stats))
        available=available.replace(label,"");history.append(f"probe {label} returned {y}")
    return dict(trace=trace,gain=sum(t["expected_gain"] for t in trace),regret=sum(t["oracle_gain"]-t["expected_gain"] for t in trace),realized=sum(t["realized_gain"] for t in trace),remaining=len(rem))
@torch.no_grad()
def generate(prompt):
    ids=torch.tensor([c.encode(p.HEADER+prompt+p.END)])
    start=time.perf_counter()
    ret=c.model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=72,do_sample=False,pad_token_id=c.tok.eos_token_id)
    raw=ret[0,ids.shape[1]:].tolist()
    return c.tok.decode(raw,skip_special_tokens=True),dict(seconds=time.perf_counter()-start,input_tokens=ids.shape[1],output_tokens=len(raw),raw_ids=raw)
def make(seed,split,n,count):
    return [p.make_case(random.Random(seed*100000+split*1000+j),n) for j in range(count)]
def avg(rows,k):return sum(r[k] for r in rows)/len(rows)
@torch.no_grad()
def run(seed):
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention;c.model.eval()
    revision=getattr(c.model.config,"_commit_hash",None)
    assert revision==REV, ("unexpected model revision",revision)
    start=time.perf_counter()
    calibration=make(seed,1,6,6)
    holdout=make(seed,2,8,12)
    states=dict(old=OLD[seed],run23_revision=REVISED[seed])
    # Separate acquisition examples; no calibration or holdout results used in writing candidate.
    experience=p.transcript(random.Random(seed*100+8),4)
    states["new"],genstats=generate("Existing reusable operation:\n"+states["old"]+"\nVerified examples:\n"+experience+"\nRewrite the operation as a concrete procedure for comparing probe rows using the remaining candidates. Do not repeat the example answers. Give one short reusable instruction.")
    output=dict(run=24,seed=seed,revision=revision,states=states,acquisition_examples=experience,acquisition=genstats,calibration=calibration,holdout=holdout,builds={},rows=[],gate={},budget=p.BUDGET,weights_updated=False)
    path=Path(f"run24-{seed}.json")
    def save():path.write_text(json.dumps(output,indent=2))
    save()
    with tempfile.TemporaryDirectory() as d:
        arcs={}
        for k,v in states.items():
            a=c.Archive(Path(d)/k,p.retained_ids(v),4)
            output["builds"][k]=c.build(a);arcs[k]=a
        # Calibrate each state in both representations. Use archive results only
        # for acceptance, keep dense comparisons independent of selection.
        for j,t in enumerate(calibration):
            for k,a in arcs.items():
                for mode in ["archive","dense"]:
                    output["rows"].append(dict(split="calibration",case=j,state=k,mode=mode,**evaluate(a,t,mode)))
            save()
        def subset(split,k,mode):
            return [r for r in output["rows"] if r["split"]==split and r["state"]==k and r["mode"]==mode]
        scores={k:avg(subset("calibration",k,"archive"),"gain") for k in states}
        selected="new" if scores["new"]>scores["old"]+0.05 else "old"
        # Blind prediction by the same model, without observed performance.
        # Numeric choice scored both restricted and greedy; no ground truth injected.
        prompt=p.HEADER+"Two retained procedures for acquiring information by selecting probe rows. Which is likely to work better for unseen tables with eight candidate rules?\n1. "+states["old"]+"\n2. "+states["new"]+"\nChoose one number."+p.END
        ids=torch.tensor([c.encode(prompt)])
        t0=time.perf_counter();z=c.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].float()
        idx,choice=p.choose(z,"12");gate_seconds=time.perf_counter()-t0
        predicted=["old","new"][idx]
        output["gate"]=dict(calibration_scores=scores,verified_selection=selected,blind_model_selection=predicted,blind_choice=choice,blind_input_tokens=ids.shape[1],blind_seconds=gate_seconds,threshold_bits=.05,calibration_rows=36)
        save()
        for j,t in enumerate(holdout):
            for k,a in arcs.items():
                for mode in ["archive","dense"]:
                    output["rows"].append(dict(split="holdout",case=j,state=k,mode=mode,**evaluate(a,t,mode)))
            save();print("PROGRESS",seed,j,len(output["rows"]),flush=True)
        policies={"keep": "old","always_revise_run23":"run23_revision","always_new":"new","verified_gate":selected,"blind_model_gate":predicted}
        summary={}
        for policy,k in policies.items():
            for mode in ["archive","dense"]:
                rr=subset("holdout",k,mode);tr=[t for r in rr for t in r["trace"]]
                summary[policy+"_"+mode]=dict(state=k,n=len(rr),gain=avg(rr,"gain"),regret=avg(rr,"regret"),realized=avg(rr,"realized"),remaining=avg(rr,"remaining"),greedy_matches=sum(t["choice"]["greedy_matches"] for t in tr),query_seconds=sum(t["stats"]["seconds"] for t in tr),query_tokens=sum(t["stats"].get("query_tokens",0) for t in tr))
        # Same paired outcomes for policy comparison; no claim of equal end-to-end
        # cost: gate calibration, model generation, builds and selection cost logged.
        output["summary"]=summary;output["elapsed_seconds"]=time.perf_counter()-start;output["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
        print("RESULT",json.dumps(dict(seed=seed,states=states,gate=output["gate"],summary=summary,elapsed_seconds=output["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--seed",type=int,choices=SEEDS,required=True);run(a.parse_args().seed)
