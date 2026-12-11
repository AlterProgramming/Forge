"""Run23: developmental Working State, using the existing WSE archive.
A frozen model writes and revises retained text from verified probe outcomes.
Primary endpoint is information acquired by a model-selected probe, not self-report.
Prior-WSE control uses identical 4-bit archive, with retained outcome summaries.
No model weights updated. This does not test phenomenal consciousness.
"""
import argparse,json,math,random,time,resource,tempfile
from pathlib import Path
import torch
import qwen_kv_context_runtime_16 as c
from transformers import __version__ as hf_version

BUDGET=160
MAX_GEN=72
SEEDS=[71,72,73]
LABELS="ABCD"
HEADER="<|im_start|>system\nUse the retained record and current question. Follow the question.\n<|im_end|>\n<|im_start|>user\n"
END="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def make_case(rng,n):
    # Every column is a candidate hidden rule. Each row is a possible observation.
    # Include an uninformative, an imbalanced, a balanced and another imbalanced probe.
    while True:
        sizes=[0,1,n//2,n-1]
        rows=[]
        for k in sizes:
            a=[1]*k+[0]*(n-k);rng.shuffle(a);rows.append(a)
        rng.shuffle(rows)
        if len(set(zip(*rows)))>=3:break
    hidden=rng.randrange(n)
    # Independent output-label flips prevent high-output bias.
    rows=[([1-x for x in r] if rng.randrange(2) else r) for r in rows]
    return dict(rows=rows,hidden=hidden,n=n)
def table(t):
    return "Candidate hidden rules: "+", ".join(str(i+1) for i in range(t["n"]))+"\n"+ "\n".join(f"{k}: "+ " ".join(map(str,row)) for k,row in zip(LABELS,t["rows"]))
def outcome(t,a,remaining):
    y=t["rows"][a][t["hidden"]]
    after=[i for i in remaining if t["rows"][a][i]==y]
    return y,after
def gain(t,a,remaining):
    k=sum(t["rows"][a][i] for i in remaining);p=k/len(remaining)
    return -sum(v*math.log2(v) for v in [p,1-p] if v)
def transcript(rng,n):
    parts=[]
    for j in range(3):
        t=make_case(rng,n)
        parts.append(f"Trial {j+1}\n"+table(t))
        for a in range(4):
            y,after=outcome(t,a,list(range(n)))
            parts.append(f"Probe {LABELS[a]} returned {y}; {len(after)} of {n} candidate rules remain; expected information before seeing result {gain(t,a,list(range(n))):.3f} bits.")
    return "\n".join(parts)
@torch.no_grad()
def generate(record,previous,kind):
    instruction=("Summarize the observed outcomes, preserving the specific trial facts." if kind=="conclusions" else "Derive a reusable method for choosing a probe in a new trial. Retain a short operation, not specific answers.")
    if previous:instruction+=" Revise your previous retained record using the new trials."
    prompt=HEADER+"Previous retained record:\n"+(previous or "none")+"\nVerified trial record:\n"+record+"\n"+instruction+END
    ids=torch.tensor([c.encode(prompt)])
    start=time.perf_counter()
    ret=c.model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=MAX_GEN,do_sample=False,pad_token_id=c.tok.eos_token_id)
    new=ret[0,ids.shape[1]:].tolist()
    return c.tok.decode(new,skip_special_tokens=True),dict(input_tokens=ids.shape[1],output_tokens=len(new),seconds=time.perf_counter()-start,raw_ids=new)
def retained_ids(text):
    prefix=c.encode(HEADER+"Retained record:\n")
    suffix=c.encode("\nEnd retained record.\n")
    body=c.encode(text)[:BUDGET-len(prefix)-len(suffix)]
    pad=c.encode("\n")
    assert len(pad)==1
    return prefix+body+pad*(BUDGET-len(prefix)-len(body)-len(suffix))+suffix
def choose(z,labels):
    # Explicit answer prefix and one-token label set; never report restricted choice
    # as unconstrained generation. Preserve greedy behavior as a separate diagnostic.
    ids=[c.encode(k) for k in labels]
    assert all(len(x)==1 for x in ids)
    ids=[x[0] for x in ids]
    scores=z[ids]; a=int(scores.argmax())
    return a,dict(label=labels[a],scores=scores.tolist(),greedy=c.tok.decode([int(z.argmax())]),greedy_matches=int(z.argmax())==ids[a])
@torch.no_grad()
def run(seed):
    c.base.biases=None;c.base.capture=False;c.qm.eager_attention_forward=c.attention
    c.model.eval()
    start=time.perf_counter()
    rng=random.Random(seed)
    records=[transcript(rng,4),transcript(rng,4)]
    # Held-out candidate tables use six rules instead of four, independently seeded.
    cases=[make_case(random.Random(seed*1000+j),6) for j in range(8)]
    states={};acq={}
    for kind in ["conclusions","operations"]:
        prev=""
        for stage,record in enumerate(records,1):
            txt,stats=generate(record,prev,kind)
            key=f"{kind}_{stage}"
            states[key]=txt;acq[key]=stats;prev=txt
    output=dict(run=23,seed=seed,budget=BUDGET,max_gen=MAX_GEN,model=getattr(c.model.config,"_name_or_path",None),revision=getattr(c.model.config,"_commit_hash",None),torch=torch.__version__,transformers=hf_version,training_records=records,states=states,acquisition=acq,cases=cases,rows=[],builds={})
    path=Path(f"run23-{seed}.json")
    def save():path.write_text(json.dumps(output,indent=2))
    save()
    with tempfile.TemporaryDirectory() as d:
        arcs={}
        for k,v in states.items():
            a=c.Archive(Path(d)/k,retained_ids(v),4)
            output["builds"][k]=c.build(a);arcs[k]=a
        for j,t in enumerate(cases):
            # Paired exact task and budget across all conditions. No holdout feedback
            # enters retained states. Dense control replays the identical token tape.
            for k,a in arcs.items():
                for mode in ["archive","dense"]:
                    fn=c.archive_query if mode=="archive" else c.reference
                    rem=list(range(t["n"]));used=[];history=[];trace=[]
                    for step in range(2):
                        available="".join(x for x in LABELS if x not in used)
                        q="\nOne rule is hidden, uniformly among remaining candidates. Each row lists the output for each candidate rule. You can inspect one probe to see its hidden output. Choose the most informative available probe.\n"+table(t)+"\nRemaining rule numbers: "+",".join(str(i+1) for i in rem)+"\nObserved: "+("; ".join(history) or "none")+"\nAvailable probes: "+available+"\nGive one letter."+END+"Probe: "
                        z,stats=fn([a],c.encode(q));idx,choice=choose(z,available);label=available[idx];probe=LABELS.index(label)
                        gs=[gain(t,LABELS.index(l),rem) for l in available];g=gain(t,probe,rem)
                        before=len(rem);y,rem=outcome(t,probe,rem)
                        trace.append(dict(step=step,probe=label,expected_gain=g,oracle_gain=max(gs),random_gain=sum(gs)/len(gs),realized_gain=math.log2(before/len(rem)),remaining=len(rem),choice=choice,stats=stats))
                        used.append(label);history.append(f"{label} returned {y}")
                    labels="123456"
                    q="\n"+table(t)+"\nObserved: "+"; ".join(history)+"\nWhich rule number is consistent with these observations? Give one number."+END+"Rule: "
                    z,stats=fn([a],c.encode(q));guess,choice=choose(z,labels)
                    output["rows"].append(dict(case=j,state=k,mode=mode,trace=trace,guess=guess,correct=guess==t["hidden"],consistent=guess in rem,final_candidates=len(rem),answer_choice=choice,answer_stats=stats))
            save()
            print("PROGRESS",seed,j,len(output["rows"]),flush=True)
    summary={}
    for k in states:
        for mode in ["archive","dense"]:
            rr=[r for r in output["rows"] if r["state"]==k and r["mode"]==mode]
            traces=[t for r in rr for t in r["trace"]]
            summary[k+"_"+mode]=dict(n=len(rr),expected_gain=sum(t["expected_gain"] for t in traces)/len(rr),first_probe_gain=sum(r["trace"][0]["expected_gain"] for r in rr)/len(rr),first_probe_random=sum(r["trace"][0]["random_gain"] for r in rr)/len(rr),first_probe_oracle=sum(r["trace"][0]["oracle_gain"] for r in rr)/len(rr),regret=sum(t["oracle_gain"]-t["expected_gain"] for t in traces)/len(rr),correct=sum(r["correct"] for r in rr),consistent=sum(r["consistent"] for r in rr),greedy_probe_matches=sum(t["choice"]["greedy_matches"] for t in traces),query_seconds=sum(t["stats"]["seconds"] for t in traces)+sum(r["answer_stats"]["seconds"] for r in rr),archive_bytes=output["builds"][k]["bytes"])
    output["summary"]=summary;output["elapsed_seconds"]=time.perf_counter()-start;output["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
    print("RESULT",json.dumps(dict(seed=seed,summary=summary,elapsed_seconds=output["elapsed_seconds"])),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=SEEDS,required=True);run(p.parse_args().seed)
