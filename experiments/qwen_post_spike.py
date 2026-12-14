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
    ages=(5,9,13,21,32,40,48,53,56,60,64,65,70,80,96,112,128,160,192)
    events=torch.cat([events,torch.zeros((192-events.shape[0],N),dtype=torch.bool)],0)
    ablated=events.clone();ablated[4,idx]=False
    for t in range(193):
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
    def save():Path("post_spike_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    if not gate:return
    def match(v,d):
        return v*d.square().mean(dim=(-2,-1),keepdim=True).sqrt()/v.square().mean(dim=(-2,-1),keepdim=True).sqrt().clamp_min(1e-12)
    def diff(age,wrong=False):
        g,a=states[age]
        i=idx+N if wrong else idx
        return get(g,i)-get(a,i)
    def select(d,fraction):
        flat=d.flatten()
        ix=flat.abs().topk(max(1,math.ceil(fraction*flat.numel()))).indices
        out=torch.zeros_like(flat);out[ix]=flat[ix]
        return out.reshape_as(d)
    def run_batch(age,variants,base_state,schedule,end,kind,source_age):
        for offset in range(0,len(variants),N):
            group=variants[offset:offset+N];q=base_state.clone();ev=schedule.clone()
            for j,(label,init) in enumerate(group):
                q[:,j]=init
                ev[:,j]=schedule[:,idx]
            rows={label:[] for label,_ in group}
            checkpoints={age,end,64,age+1,age+4,age+8,age+16,age+32,age+48,age+64,age+96,age+128}
            for t in range(age,end+1):
                if t>age:q=step(q,t,ev)
                if t in checkpoints:
                    p=read(q)
                    for j,(label,_) in enumerate(group):
                        rows[label].append(dict(tick=t,**detail(p[1,j])))
            for label,init in group:
                rec=dict(kind=kind,source_age=source_age,destination_age=age,arm=label,
                    initial_rms=rms(init-get(base_state))/float(target),records=rows[label])
                report["records"].append(rec)
                print("POST_SPIKE",json.dumps(rec),flush=True)
            save()
    post_ages=(80,96,112,128,160,192)
    if mode.startswith("rewind"):
        age=int(mode.split("_")[1])
        g,a=states[age];base=get(a);ref=diff(age)
        # Only recipient receives a delta; stop every future exchange. Same age
        # recipient reconstruction is the known positive control, not a discovery.
        ref=ref[1]
        def add(v):return torch.stack([base[0],base[1]+v])
        silent=torch.zeros_like(events)
        positive=[("ablated",base),("same_age_positive",add(ref))]
        run_batch(age,positive,a,silent,96,"rewind_baselines",age)
        for src_age in (64,)+post_ages:
            d=diff(src_age)[1];w=diff(src_age,True)[1]
            # Match the actual delta to same-age recipient RMS; never optimize by answer.
            d=match(d,ref);w=match(w,ref)
            rand=[match(torch.randn(d.shape,generator=torch.Generator().manual_seed(seed)),ref) for seed in (17,53,91)]
            variants=[("late_delta_full",add(d)),("late_delta_half",add(.5*d)),("late_delta_quarter",add(.25*d)),
                ("late_delta_top25",add(select(d,.25))),("negative_delta",add(-d)),
                ("wrong_equal_rms",add(w))]+[(f"random_{seed}",add(v)) for seed,v in zip((17,53,91),rand)]
            run_batch(age,variants,a,silent,96,"cross_age_reactivation",src_age)
    elif mode.startswith("future"):
        # A late state continues forward on its own, not moved to an earlier time.
        age=int(mode.split("_")[1])
        g,a=states[age];gs=get(g);bs=get(a);d=diff(age)[1];w=match(diff(age,True)[1],d)
        random=[match(torch.randn(d.shape,generator=torch.Generator().manual_seed(seed)),d) for seed in (17,53,91)]
        def put(b,v):return torch.stack([b[0],b[1]+v])
        variants=[("original",gs),("ablated",bs),("recipient_restored",put(bs,d)),
            ("recipient_deleted",put(gs,-d)),("recipient_half_deleted",put(gs,-.5*d)),
            ("recipient_amplified_1.5",put(gs,.5*d)),("recipient_amplified_2",put(gs,d)),
            ("sparse_top25_restored",put(bs,select(d,.25))),("wrong_restored",put(bs,w)),
            ("wrong_subtracted",put(gs,-w))]+[(f"random_restored_{seed}",put(bs,v)) for seed,v in zip((17,53,91),random)]
        # Pad schedule only for indexing; all entries are zero.
        end=age+128
        silent=torch.zeros((end,N),dtype=torch.bool)
        run_batch(age,variants,a,silent,end,"late_autonomous_continuation",age)
    elif mode=="relay":
        # New downstream native prompt, separate from original weak readout.
        # Calibrate actual native operand-change patch at identical sites before
        # interpreting the transferred late delta. Native oracle and patch gate
        # are distinct. No fitted adapter or recurrent transformation in relay.
        def fprompt(a,b):return enc(f"5 + 2 = 7\n4 + 5 = 9\n{a} + {b} = ")
        cs=(1,2,3,4)
        digits9={d:sorted({x for prefix in (""," ","\n") for x in enc(prefix+str(d))[-1:] if tok.decode([x]).strip()==str(d)}) for d in range(10)}
        assert all(digits9.values())
        def pred(p,c):
            y=3+c;alt=5+c
            v=float(p[digits9[y]].sum());w=float(p[digits9[alt]].sum())
            return dict(c=c,target=y,p=v,alternative=w,margin=math.log(max(v,1e-30)/max(w,1e-30)),
                top=tok.decode([int(p.argmax())]),correct=tok.decode([int(p.argmax())]).strip()==str(y),
                conditional=v/max(sum(float(p[ix].sum()) for ix in digits9.values()),1e-30))
        def native(inp,state=None):
            hook=None
            if state is not None:
                def inject(mod,args,kwargs):
                    if args:return (state,*args[1:]),kwargs
                    return args,{**kwargs,"hidden_states":state}
                hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
            try:return model(input_ids=inp,use_cache=False,logits_to_keep=1).logits[:,-1].float().softmax(-1)
            finally:
                if hook is not None:hook.remove()
        rids=torch.tensor([fprompt(0,c) for c in cs])
        gids=torch.tensor([fprompt(3,c) for c in cs])
        wids=torch.tensor([fprompt(5,c) for c in cs])
        def hid(x):return model(input_ids=x,use_cache=False,output_hidden_states=True,logits_to_keep=1).hidden_states[14].float()
        b=hid(rids);g=hid(gids);w=hid(wids)
        native_rows=[pred(p,c) for p,c in zip(native(gids),cs)]
        direct_rows=[pred(p,c) for p,c in zip(native(rids,g),cs)]
        gate=all(x["correct"] and x["p"]>=.1 for x in native_rows+direct_rows)
        report["relay_native_gate"]=gate
        print("RELAY_NATIVE",json.dumps(dict(gate=gate,native=native_rows,full_patch=direct_rows)),flush=True)
        save()
        if not gate:return
        sites={"last":1,"last4":min(4,T),"suffix":min(T,b.shape[1])}
        for site,length in sites.items():
            def patch(delta,scale=1.):
                x=b.clone();x[:,-length:]+=scale*delta
                return x
            native_delta=g[:,-length:]-b[:,-length:]
            wrong_native=w[:,-length:]-b[:,-length:]
            matched=[]
            for label,state in [("blocked",b),("native_correct",patch(native_delta)),("native_wrong",patch(wrong_native))]:
                rr=[pred(p,c) for p,c in zip(native(rids,state),cs)]
                matched.append(dict(arm=label,rows=rr))
            local_gate=sum(x["correct"] for x in matched[1]["rows"])>=3 and sum(x["p"] for x in matched[1]["rows"])/len(cs)>=.10
            print("RELAY_SITE",json.dumps(dict(site=site,gate=local_gate,controls=matched)),flush=True)
            report["records"].append(dict(kind="relay_site",site=site,gate=local_gate,controls=matched))
            for age in (32,53,64)+post_ages:
                d=diff(age)[1,-length:];wd=diff(age,True)[1,-length:]
                # Normalize to actual native operand difference per downstream prompt.
                r=d.unsqueeze(0).expand_as(native_delta);wr=wd.unsqueeze(0).expand_as(native_delta)
                v=match(r,native_delta);wv=match(wr,native_delta)
                variants=[("source_delta",v),("wrong_delta",wv),("negative_delta",-v)]
                for seed in (17,53,91):
                    noise=torch.randn(d.shape,generator=torch.Generator().manual_seed(seed))
                    variants.append((f"random_{seed}",match(noise.unsqueeze(0).expand_as(native_delta),native_delta)))
                for scale in (.25,.5,1.):
                    for label,delta in variants:
                        rr=[pred(p,c) for p,c in zip(native(rids,patch(delta,scale)),cs)]
                        rec=dict(kind="calibrated_relay",site=site,site_gate=local_gate,source_age=age,scale=scale,arm=label,rows=rr)
                        report["records"].append(rec);print("RELAY_POST",json.dumps(rec),flush=True)
                save()
    print("POST_COMPLETE",json.dumps(dict(mode=mode,arms=len(report["records"]),seconds=time.perf_counter()-t0)),flush=True)
main()
