import json, math, time, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
torch.manual_seed(42)
threshold=.01
pulse=.20
active_ticks=128
total_ticks=192
cooldown=4
name="Qwen/Qwen3-0.6B"
model=AutoModelForCausalLM.from_pretrained(name,revision="c1899de289a04d12100db370d81485cdf75e47ca",torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(name,revision="c1899de289a04d12100db370d81485cdf75e47ca")
def enc(s): return tok(s,add_special_tokens=False).input_ids
def one(s):
    ids=enc(str(s))
    assert len(ids)==1,(s,ids)
    return ids
def prompt(a,b): return enc("A = ")+one(a)+enc("\nB = ")+one(b)+enc("\nA + B =")
pairs=[(a,b) for a in (1,2,3,4) for b in (1,2)]+[(a,b) for a in (1,2,3,4) for b in (3,4)]
N=len(pairs)
# Wrong donor is a matched permutation of the same digit set.
wrong=[((a+1)%4+1,b) for a,b in pairs]
ids=torch.tensor([prompt(a,"?") for a,b in pairs+wrong]+[prompt("?",b) for a,b in pairs+pairs])
oracle_ids=torch.tensor([prompt(a,b) for a,b in pairs])
digits={str(i): sorted(set(enc(str(i))[-1:] + enc(" "+str(i))[-1:])) for i in range(1,9)}
def digitmass(p,d): return float(p[digits[str(d)]].sum())
def score(p,truth,alternative):
    v=digitmass(p,truth);w=digitmass(p,alternative)
    return dict(prob=v,wrong_prob=w,log_margin=math.log(max(v,1e-30))-math.log(max(w,1e-30)),top_digit=max(digits,key=lambda d:digitmass(p,d)))
@torch.inference_mode()
def main():
    t0=time.perf_counter()
    core=model.model
    layer=core.layers[14]
    h=model(ids,use_cache=False,output_hidden_states=True).hidden_states[14].float()
    h=h.reshape(2,2*N,h.shape[-2],h.shape[-1])
    B,T,D=h.shape[1:]
    pos=torch.arange(T).unsqueeze(0).expand(2*B,-1)
    mask=torch.full((2*B,1,T,T),float("-inf")).triu(1)
    pe=core.rotary_emb(h.reshape(2*B,T,D),pos)
    target=h.square().mean().sqrt()
    def norm(x): return x*target/x.square().mean(dim=(-2,-1),keepdim=True).sqrt().clamp_min(1e-12)
    h=norm(h)
    def apply(x):
        y=layer(x.reshape(2*B,T,D),attention_mask=mask,position_ids=pos,use_cache=False,position_embeddings=pe)
        return norm((y[0] if isinstance(y,tuple) else y).reshape(2,B,T,D))
    def read(x):
        def inject(mod,args,kwargs):
            v=x.reshape(2*B,T,D)
            if args:return (v,*args[1:]),kwargs
            return args,{**kwargs,"hidden_states":v}
        hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
        try: return model(ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float().softmax(-1).reshape(2,B,-1)
        finally:hook.remove()
    oracle=model(oracle_ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float().softmax(-1)
    oracle_rows=[score(oracle[i],a+b,wrong[i][0]+b) for i,(a,b) in enumerate(pairs)]
    print("ORACLE",json.dumps(oracle_rows),flush=True)
    from pathlib import Path
    from statistics import mean
    old=json.loads(Path("original/adaptive_report.json").read_text())
    assert old["revision"]==model.config._commit_hash
    assert old["pairs"]==[list(x) for x in pairs]
    events=torch.tensor(old["arms"]["adaptive"]["events"],dtype=torch.bool).T
    idx=pairs.index((2,1)); assert idx==2
    mode=os.environ["MODE"]
    original=next(x for x in old["arms"]["adaptive"]["records"] if x["tick"]==64)["rows"][idx]["correct_donor"]["prob"]
    import hashlib, gzip
    from itertools import combinations
    root=Path("provenance");root.mkdir(exist_ok=True)
    run_id="forge-49350091590"
    events=torch.cat([events,torch.zeros((192-events.shape[0],N),dtype=torch.bool)],0)
    def rms(x):return float(x.square().mean().sqrt()/target)
    def pointer(i,condition,t,src,dst):
        return f"{run_id}/c{i:02d}/{condition}/t{t:06d}/r{src}-r{dst}"
    def bundle(i,condition,t):
        return f"{run_id}/c{i:02d}/{condition}/t{t:06d}/bundle"
    def step(s,e):
        return apply((1-e)*s+e*s.flip(0))
    def coeff(t):
        return torch.cat([events[t-1],events[t-1]]).float()[None,:,None,None].expand(2,-1,-1,-1).clone()*pulse
    def metrics(p,i):
        a,b=pairs[i];y=a+b;w=wrong[i][0]+b
        v=digitmass(p,y);alt=digitmass(p,w);dm=sum(digitmass(p,k) for k in range(1,9))
        return dict(p=v,conditional=v/max(dm,1e-30),margin=math.log(max(v,1e-30)/max(alt,1e-30)),
            digit_mass=dm,rank=int((p>p[digits[str(y)]].max()).sum())+1,
            top=tok.decode([int(p.argmax())]))
    def log(tag,x):print(tag,json.dumps(x,allow_nan=False),flush=True)
    def append(f,x):f.write(json.dumps(x,allow_nan=False)+"\n")
    def sha(path):
        digest=hashlib.sha256()
        with open(path,"rb") as f:
            for block in iter(lambda:f.read(1<<20),b""):digest.update(block)
        return digest.hexdigest()
    manifest=dict(schema=1,run_id=run_id,model=name,revision=model.config._commit_hash,
        originating_artifact=16791406149,layer=14,mode=mode,shape=list(h.shape),pairs=pairs,
        intervention_semantics="remove only specified directed coefficient(s), retain other exchange times; controlled fixed-schedule causal effect",
        numerical_metric="RMS(original-counterfactual)/initial state RMS",
        functional_metric="original minus counterfactual target-vs-alternative log margin and log target probability; negative means suppression under intervention",
        edge_metric="difference in actual later directed mixing increment; not proof of independent computational identity",
        trace_coverage="every tick for selected exact replays; readout at scheduled checkpoints; registry includes all exchanges on correct and wrong branches",
        restrictions=["frozen Qwen one-layer recurrence; no learned pointer or added model parameters",
                      "nonlinear effects not assumed additive; registry is not a unique decomposition",
                      "weak original readout; suppression and facilitation are relative to specified metric",
                      "fixed schedule cannot identify effects mediated by changed future adaptive firing",
                      "finite horizons; not observing literal disappearance or universal nonparticipation"])
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    registry_count=0
    snapshots={};base_read={}
    check=set(range(0,193,8))|{1,5,9,13,21,32,53,62,63,64,65,66,70,96,128,192}
    check|={t+1 for t in range(128) if bool(events[t,idx])}
    s=h.clone()
    with gzip.open(root/"registry.jsonl.gz","wt") as registry:
        for t in range(193):
            if t:
                for i in range(N):
                    if not bool(events[t-1,i]):continue
                    for condition,lane in (("correct",i),("wrong",N+i)):
                        for dst in (0,1):
                            src=1-dst
                            row=dict(id=pointer(i,condition,t,src,dst),bundle=bundle(i,condition,t),
                                tick=t,case=i,condition=condition,source=src,destination=dst,coefficient=pulse,
                                operands=pairs[i] if condition=="correct" else wrong[i],
                                message_rms=rms(pulse*(s[src,lane]-s[dst,lane])),
                                checkpoint_tick=((t-1)//16)*16)
                            append(registry,row);registry_count+=1
                s=step(s,coeff(t))
            snapshots[t]=s.clone()
            if t in check:
                p=read(s)
                base_read[t]=[[metrics(p[r,i],i) for i in range(N)] for r in (0,1)]
            if mode=="registry" and t%16==0:
                path=root/f"checkpoint_{t:06d}.pt";torch.save(s,path)
                with open(root/"checkpoints.jsonl","a") as f:append(f,dict(tick=t,file=path.name,sha256=sha(path)))
    expected_count=int(events.sum())*4
    assert registry_count==expected_count
    observed=base_read[64][1][idx]["p"]
    gate=.8<=observed/original<=1.25
    log("PROVENANCE_BASELINE",dict(registry=registry_count,bundles=registry_count//2,
        reproduced=observed,expected=original,gate=gate,mode=mode))
    if not gate:raise RuntimeError("original trajectory failed reproduction")
    if mode=="registry":
        (root/"baseline.json").write_text(json.dumps(base_read))
        log("PROVENANCE_COMPLETE",dict(mode=mode,registry=registry_count,checkpoints=13,seconds=time.perf_counter()-t0))
        return
    # Descriptor holds a case and one or more (tick,destination) interventions.
    # One paired event has two directed edges; we do not conflate their effects.
    def descriptor(i,ts,label):
        return dict(case=i,removed=[list(x) for x in ts],id=label)
    ticks=[t for t in range(1,129) if bool(events[t-1,idx])]
    tasks=[]
    if mode.startswith("spike_"):
        g=int(mode.split("_")[1])
        for t in ticks[g::4]:
            tasks.extend([descriptor(idx,[(t,dst)],pointer(idx,"correct",t,1-dst,dst)) for dst in (0,1)])
            tasks.append(descriptor(idx,[(t,0),(t,1)],bundle(idx,"correct",t)))
    elif mode.startswith("cases_"):
        g=int(mode.split("_")[1])
        for i in [i for i in range(N) if i!=idx][g::3]:
            for t in (1,5,9,13):
                if not bool(events[t-1,i]):continue
                tasks.append(descriptor(i,[(t,0),(t,1)],bundle(i,"correct",t)))
    elif mode=="genealogy":
        for t,u in combinations([x for x in ticks if x<=13],2):
            for rem in ((t,),(u,),(t,u)):
                label=f"{run_id}/c{idx:02d}/factorial/"+",".join(str(x) for x in rem)
                if any(x["id"]==label for x in tasks):continue
                tasks.append(descriptor(idx,[(x,d) for x in rem for d in (0,1)],label))
    else:raise ValueError(mode)
    # Exact finite intervention, batched in original shape. Recurrent trajectories
    # are independent across batch slots; the original full tensor is the reference.
    # Include a copied no-intervention lane to validate slot transplantation.
    results={}
    with gzip.open(root/"traces.jsonl.gz","wt") as traces,gzip.open(root/"edges.jsonl.gz","wt") as edges:
        for offset in range(0,len(tasks),N-1):
            v=tasks[offset:offset+N-1]
            validation=descriptor(idx,[],f"validation/{offset}")
            v=[validation]+v
            q=h.clone()
            for j,r in enumerate(v):q[:,j]=h[:,r["case"]]
            for t in range(193):
                if t:
                    e=coeff(t)
                    for j,r in enumerate(v):
                        i=r["case"]
                        for dst in (0,1):
                            e[dst,j]=pulse*float(events[t-1,i])
                            if [t,dst] in r["removed"]:e[dst,j]=0
                        # Edges quantify how deleting the earlier event changes
                        # the actual mixing increment of a later unremoved event.
                        if r["removed"] and t>min(x[0] for x in r["removed"]) and bool(events[t-1,i]):
                            for dst in (0,1):
                                if [t,dst] in r["removed"]:continue
                                src=1-dst
                                natural=pulse*(snapshots[t-1][src,i]-snapshots[t-1][dst,i])
                                altered=pulse*(q[src,j]-q[dst,j])
                                append(edges,dict(ancestor=r["id"],descendant=pointer(i,"correct",t,src,dst),
                                    tick=t,delta_message_rms=rms(natural-altered),natural_message_rms=rms(natural)))
                    q=step(q,e)
                # compare trajectory in validation lane to original reference
                validation_error=rms(q[:,0]-snapshots[t][:,idx])
                if validation_error>1e-4:raise RuntimeError(f"replay slot mismatch {t}: {validation_error}")
                p=read(q) if t in check else None
                for j,r in enumerate(v[1:],1):
                    i=r["case"]
                    if t<min(x[0] for x in r["removed"]):continue
                    delta=snapshots[t][:,i]-q[:,j]
                    row=dict(id=r["id"],tick=t,case=i,removed=r["removed"],
                        state_rms=[rms(delta[d]) for d in (0,1)])
                    if p is not None:
                        obs=[metrics(p[d,j],i) for d in (0,1)]
                        natural=[base_read[t][d][i] for d in (0,1)]
                        row.update(original=natural,counterfactual=obs,
                            log_margin_effect=[natural[d]["margin"]-obs[d]["margin"] for d in (0,1)],
                            log_probability_effect=[math.log(max(natural[d]["p"],1e-30)/max(obs[d]["p"],1e-30)) for d in (0,1)])
                        if t in (5,32,64,96,128,192):log("POINTER",row)
                        if t==64:results[r["id"]]=row
                    append(traces,row)
    if mode=="genealogy":
        def fkey(tup):return f"{run_id}/c{idx:02d}/factorial/"+",".join(str(x) for x in tup)
        out=[]
        for t,u in combinations([x for x in ticks if x<=13],2):
            n=base_read[64][1][idx]["margin"]
            x=results[fkey((t,))]["counterfactual"][1]["margin"]
            y=results[fkey((u,))]["counterfactual"][1]["margin"]
            z=results[fkey((t,u))]["counterfactual"][1]["margin"]
            item=dict(t=t,u=u,tick=64,joint_nonadditivity=n-x-y+z,both_present=n,first_removed=x,second_removed=y,both_removed=z)
            out.append(item);log("GENEALOGY",item)
        (root/"genealogy.json").write_text(json.dumps(out,indent=2))
    if mode.startswith("spike_") and bundle(idx,"correct",5) in results:
        b=results[bundle(idx,"correct",5)]["counterfactual"][1]["p"]
        assert b<observed/1000,("tick-5 control failed",b,observed)
        log("KNOWN_CONTROL",dict(tick=5,original=observed,removed=b,ratio=observed/max(b,1e-30)))
    log("PROVENANCE_COMPLETE",dict(mode=mode,registry=registry_count,traced=len(tasks),seconds=time.perf_counter()-t0))
main()
