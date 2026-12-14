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
    def step(s,t,ev):
        fire=ev[t-1]
        e=torch.cat([fire,fire]).float()[None,:,None,None]*pulse
        return apply((1-e)*s+e*s.flip(0))
    def detail(prob):
        m=sum(digitmass(prob,d) for d in range(1,9))
        p=digitmass(prob,3)
        return dict(p=p,conditional=p/max(m,1e-30),digit_mass=m,
            top_digit=max(digits,key=lambda k:digitmass(prob,int(k))),
            top_token=tok.decode([int(prob.argmax())]),rank=int((prob>prob[digits["3"]].max()).sum())+1)
    def rms(x):return float(x.square().mean().sqrt())
    def sim(x,y):return float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))
    def get(s,i=idx):return s[:,i].clone()
    def evaluate(s,i=idx):return detail(read(s)[1,i])
    ablated=events.clone();ablated[4,idx]=False
    s=h.clone();z=h.clone()
    states={};lineage=[]
    ages=(5,9,13,21,32,40,48,53,56,60,64,65,70,80,96)
    for t in range(97):
        if t:s=step(s,t,events);z=step(z,t,ablated)
        if t>=5:
            g=get(s);a=get(z);wg=get(s,N+idx);wa=get(z,N+idx)
            delta=g-a;wrong_delta=wg-wa
            row=dict(tick=t,delta_rms=rms(delta)/float(target),donor_delta_rms=rms(delta[0])/float(target),
                recipient_delta_rms=rms(delta[1])/float(target),wrong_delta_rms=rms(wrong_delta)/float(target),
                correct_wrong_cos=sim(delta,wrong_delta))
            lineage.append(row)
            if t in ages:
                states[t]=(s.clone(),z.clone())
                row.update(correct=evaluate(s),ablated=evaluate(z))
                print("LINEAGE",json.dumps(row),flush=True)
    expected=original;actual=evaluate(states[64][0])["p"];base=evaluate(states[64][1])["p"]
    gate=.8<=actual/expected<=1.25 and base<actual/1000
    print("REPRODUCTION",json.dumps(dict(original=expected,reproduced=actual,ablated=base,gate=gate)),flush=True)
    report=dict(mode=mode,revision=model.config._commit_hash,original=expected,reproduced=actual,ablated=base,gate=gate,lineage=lineage,records=[],
        limitations=["one post-selected trajectory; same original frozen readout; no claim of generalization",
        "paired trajectory delta includes all downstream consequences of removing tick 5, not an independently identified semantic feature",
        "full exact delta with original future schedule is a positive control, mathematically reconstructing the original state",
        "no-message continuation isolates autonomous development but does not match the original schedule",
        "wrong-donor and random vectors matched by per-region RMS; wrong-content directions may share nonsemantic components"])
    def save():Path("rescue_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    if not gate:return
    ages_to_run={"early":[5,9,13,21],"middle":[32,40,48,53],"late":[56,60,64],"deletion":[9,21,40,53,60],"compact":[9,21,40,53,60],"sufficiency":[5,9,13,21,53]}[mode]
    horizon_set={48,53,56,60,62,64,65,68,70,80,96}
    # Each variant changes only the target case. Batch the variants in otherwise independent case slots.
    # Identical sequence lengths and original full-batch shape retain the baseline computation.
    def run_variants(age,variants,base_state,restore_events,kind):
        for offset in range(0,len(variants),N):
            group=variants[offset:offset+N];q=base_state.clone()
            schedule=restore_events.clone()
            for j,(label,init) in enumerate(group):
                q[:,j]=init
                schedule[:,j]=restore_events[:,idx]
            rows={label:[] for label,_ in group}
            for t in range(age,97):
                if t>age:q=step(q,t,schedule)
                if t==age or t in horizon_set:
                    probs=read(q)
                    for j,(label,_) in enumerate(group):
                        rows[label].append(dict(tick=t,**detail(probs[1,j])))
            for label,init in group:
                rec=dict(age=age,kind=kind,arm=label,initial_rms=rms(init-get(base_state))/float(target),records=rows[label])
                report["records"].append(rec)
                print("RESCUE",json.dumps(rec),flush=True)
            save()
    def match(v,d):return v*d.square().mean(dim=(-2,-1),keepdim=True).sqrt()/v.square().mean(dim=(-2,-1),keepdim=True).sqrt().clamp_min(1e-12)
    for age in ages_to_run:
        g,a=states[age];gs=get(g);bs=get(a);d=gs-bs;wd=get(g,N+idx)-get(a,N+idx)
        if mode in ("early","middle","late"):
            rng=torch.Generator().manual_seed(1700+age)
            rnd=match(torch.randn(d.shape,generator=rng),d)
            wrong_match=match(wd,d)
            variants=[("ablated",bs),("full_positive_control",gs),("delta_0.10",bs+.1*d),("delta_0.25",bs+.25*d),
                ("delta_0.50",bs+.5*d),("delta_0.75",bs+.75*d),("recipient_only",torch.stack([bs[0],gs[1]])),
                ("donor_only",torch.stack([gs[0],bs[1]])),("wrong_equal_rms",bs+wrong_match),("random_equal_rms",bs+rnd),
                ("sign_reverse",bs-d)]
            run_variants(age,variants,a,events,"original_future_schedule")
            # Same full rescue and no-rescue baselines, but cut all future exchanges for this case.
            silent=events.clone();silent[age:,idx]=False
            run_variants(age,[("ablated",bs),("full_positive_control",gs),("delta_0.50",bs+.5*d),
                ("recipient_only",torch.stack([bs[0],gs[1]])),("wrong_equal_rms",bs+wrong_match),("random_equal_rms",bs+rnd)],a,silent,"no_future_exchange")
        elif mode=="deletion":
            rng=torch.Generator().manual_seed(2700+age)
            random=match(torch.randn(d.shape,generator=rng),d)
            variants=[("original",gs),("delete_full",gs-d),("delete_0.25",gs-.25*d),("delete_0.50",gs-.5*d),
                ("delete_recipient",torch.stack([gs[0],bs[1]])),("delete_donor",torch.stack([bs[0],gs[1]])),
                ("random_equal_rms",gs-random),("wrong_equal_rms",gs-match(wd,d))]
            run_variants(age,variants,g,events,"reverse_ablation")
        elif mode=="compact":
            # Feature-level sparsification chosen from delta magnitude alone, never output.
            variants=[("ablated",bs),("full_positive_control",gs)]
            for frac in (.001,.01,.05,.10,.25):
                k=max(1,math.ceil(frac*d.numel()))
                flat=d.flatten();sel=flat.abs().topk(k).indices
                part=torch.zeros_like(flat);part[sel]=flat[sel];part=part.reshape_as(d)
                variants.append((f"top_{frac}",bs+part))
                rng=torch.Generator().manual_seed(3700+age+int(frac*1000))
                sel2=torch.randperm(flat.numel(),generator=rng)[:k]
                randpart=torch.zeros_like(flat);randpart[sel2]=flat[sel2]
                variants.append((f"random_support_{frac}",bs+randpart.reshape_as(d)))
                # norm-matched random support values from the actual delta; not equal energy by default.
                randpart=randpart.reshape_as(d)
                variants.append((f"random_support_normmatch_{frac}",bs+match(randpart,part)))
            run_variants(age,variants,a,events,"sparse_coordinate_rescue")
        else:
            silent=events.clone();silent[age:,idx]=False
            run_variants(age,[("original_state",gs),("ablated_state",bs),("recipient_only",torch.stack([bs[0],gs[1]])),
                ("donor_only",torch.stack([gs[0],bs[1]]))],a,silent,"early_interaction_sufficiency")
    print("RESCUE_COMPLETE",json.dumps(dict(mode=mode,arms=len(report["records"]),seconds=time.perf_counter()-t0)),flush=True)
main()
