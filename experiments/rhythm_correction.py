"""Inter-model corrective feedback, causal and label-blind.
Same 36-region dynamics, fixed pretrained weights, inherited 463M source.
Controls: no feedback, peer feedback, scrambled peer feedback (matched norm).
Peer digit evidence uses a shared 10-coordinate interface, not generated tokens.
"""
import argparse,hashlib,json,time,resource
from pathlib import Path
import torch
from qwen_463m_36region import Ring,load_small,model,tok,layer,runtime,weights,trace,P,cp,adapter_sha
from rhythm_commitment import evaluate
CASES=[
("modulo","What is the remainder when 43 is divided by 8? Reply with one digit.",3),
("modulo","What is the remainder when 58 is divided by 9? Reply with one digit.",4),
("composition","Multiply 3 by 3, then subtract 2. Reply with one digit.",7),
("composition","Subtract 4 from 8, then double the result. Reply with one digit.",8),
("ordering","Box 1 is lighter than box 9. Box 9 is lighter than box 6. Which box is heaviest? Reply with its digit.",6),
("ordering","Room 4 is warmer than room 7. Room 7 is warmer than room 2. Which is coldest? Reply with its digit.",2),
("binding","Code A is 5, B is 9, C is 2. What is code A? Reply with one digit.",5),
("binding","P maps to 6, Q maps to 0, R maps to 1. What digit does Q map to? Reply with one digit.",0),
("counting","How many letter e characters occur in the word evergreen? Reply with one digit.",4),
("counting","How many letter a characters occur in the word abracadabra? Reply with one digit.",5),
("logic","All tulips are plants. Some plants are blue. Must every tulip be blue? 0=no, 1=yes. Reply with the digit.",0),
("logic","All copper coins are metal. This coin is copper. Is it metal? 0=no, 1=yes. Reply with the digit.",1),
]
assert len(CASES)==12
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
TOPO=[[k//3*3+(k%3-1)%3,k//3*3+(k%3+1)%3,(k+3)%6] for k in range(6)]
GAIN=.15
def digit_directions(r):
    # Obtain local hidden-to-output sensitivity using the prompt alone.
    # All ten digits are treated identically; no label enters the Jacobian.
    ids=r.ids
    r.ids=ids[:1]
    try:
        with torch.enable_grad():
            h=r.h0[:1].detach().clone().requires_grad_(True)
            z=r.read(h)[0,r.digit_ids]
            rows=[]
            for d in range(10):
                grad=torch.autograd.grad(z[d],h,retain_graph=d<9)[0]
                rows.append(grad[0,-1].detach())
        J=torch.stack(rows)
        J=J-J.mean(0,keepdim=True)
        J=J/J.norm(dim=1,keepdim=True).clamp_min(1e-8)
        assert torch.isfinite(J).all()
        return J
    finally:r.ids=ids
def evidence(r,z):
    # Absolute probability: do not mistake tiny digit mass for confidence.
    return z.softmax(-1)[:,r.digit_ids].detach()
def peer_signal(k,old,public):
    neighbors=TOPO[k]
    peer=torch.stack([old[n] for n in neighbors]).mean(0)
    delta=peer-old[k]
    # Remove common-mode mass; only competing answer evidence is passed.
    delta=delta-delta.mean(-1,keepdim=True)
    return delta*public[:,None]
def readout(frames):
    # Predeclared gold-blind integration. Equal weight to each backbone,
    # average absolute digit evidence, retain baseline as one of four windows.
    means=[f.mean(dim=(0,1)) for f in frames]
    windows=[means[0],torch.stack(means[1:36]).mean(0),
             torch.stack(means[36:71]).mean(0),torch.stack(means[71:106]).mean(0)]
    total=torch.stack(windows).mean(0)
    pred=int(total.argmax())
    # Unrestricted top-1 availability of the chosen digit is checked by diagnostics.
    return dict(digit=pred,scores=total.tolist(),window_choices=[int(w.argmax()) for w in windows])
@torch.no_grad()
def main(shard):
    out=Path("correction_results");out.mkdir(exist_ok=True)
    start=time.perf_counter()
    rings=[Ring(model,tok,layer,"Qwen/Qwen3-0.6B",1001),load_small("HuggingFaceTB/SmolLM2-135M-Instruct",1002),load_small("HuggingFaceTB/SmolLM2-360M-Instruct",1003),load_small("Qwen/Qwen2.5-0.5B-Instruct",1004),load_small("HuggingFaceTB/SmolLM-135M-Instruct",1005),load_small("HuggingFaceTB/SmolLM-360M-Instruct",1006)]
    category,prompt,target=CASES[shard]
    for r in rings:r.initialize(prompt)
    Js=[digit_directions(r) for r in rings]
    print("JACOBIAN_READY",shard,[list(j.shape) for j in Js],flush=True)
    r=rings[0];x=torch.tanh((r.h0[0,-1]@P)/r.scale)
    states,active,isolated,counts=trace(x,False)
    baseline=[r.score(r.z,target) for r in rings]
    base_ev=torch.stack([evidence(r,r.z) for r in rings])
    result=dict(shard=shard,category=category,prompt=prompt,target=target,checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,models=[r.name for r in rings],baseline=baseline,arms={})
    for mode in ("original","aligned","scrambled"):
        for r in rings:r.s=torch.zeros_like(r.h0)
        old=base_ev.clone()
        frames=[old.clone()];rows=[];norms=[];transitions=[]
        for t in range(105):
            public=active[t]&~isolated[t]
            messages=[r.message(public) for r in rings]
            g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
            correction=[]
            for k,r in enumerate(rings):
                d=peer_signal(k,old,public)
                v=d@Js[k]
                if mode=="scrambled":
                    sh=torch.roll(d,shifts=3,dims=-1)@Js[k]
                    v=sh*(v.norm(dim=-1,keepdim=True)/sh.norm(dim=-1,keepdim=True).clamp_min(1e-8))
                if mode=="original":v=torch.zeros_like(v)
                # Same scalar budget in aligned/scrambled arms. RMS of injected
                # correction is bounded by GAIN * hidden RMS * rhythmic gate.
                v=v/v.norm(dim=-1,keepdim=True).clamp_min(1e-8)
                amp=d.norm(dim=-1,keepdim=True).clamp_max(1.)*GAIN*r.scale*(g[:,None]/.1)
                v=v*amp*(r.d**.5)*public[:,None]
                correction.append(v)
            for k,r in enumerate(rings):
                incoming=sum(messages[n] for n in TOPO[k])/len(TOPO[k])
                r.update(states[t],active[t],isolated[t],g,incoming)
                r.s[:,-1]+=correction[k]
            z=[r.read(r.h0+.05*r.s) for r in rings]
            new=torch.stack([evidence(r,a) for r,a in zip(rings,z)])
            norms.append([float(v.square().mean().sqrt()) for v in correction])
            # Target-free immediate direction agreement with peer contrast.
            transitions.append([float(((new[k]-old[k])*peer_signal(k,old,public)).sum()) for k in range(6)])
            old=new;frames.append(new.clone())
            rows.append([r.score(a,target) for r,a in zip(rings,z)])
            if (t+1)%21==0:print("PROGRESS",shard,mode,t+1,flush=True)
        final=readout(frames)
        final["correct"]=final["digit"]==target
        decision=evaluate(baseline,rows,target)
        any_digit=any(any(rank==1 for rank in g["digit_rank"]) for row in rows for g in row)
        # Count every wrong->right and right->wrong transition, not just favorable peaks.
        ranks=torch.tensor([[g["rank"] for g in row] for row in rows])
        init=torch.tensor([g["rank"] for g in baseline])[None]
        hit=torch.cat([init,ranks],0).eq(1)
        gained=int((~hit[:-1]&hit[1:]).sum());lost=int((hit[:-1]&~hit[1:]).sum())
        result["arms"][mode]=dict(ticks=rows,feedback_rms=norms,peer_response=transitions,decision=decision,integrated=final,any_digit=any_digit,gained=gained,lost=lost,correct_region_ticks=int(hit[1:].sum()))
        result["seconds"]=time.perf_counter()-start
        result["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        (out/"case.json").write_text(json.dumps(result,allow_nan=False))
        print("CORRECTION_CASE",json.dumps(dict(shard=shard,category=category,target=target,mode=mode,initial_oracle=decision["initial_oracle"],anytick_oracle=decision["oracle_anytick"],any_digit=any_digit,commit=decision["correct"]["commit"],baseline=decision["baselines"],integrated=final,gained=gained,lost=lost,correct_region_ticks=int(hit[1:].sum()),peer_response_mean=sum(sum(a) for a in transitions)/(105*6),feedback_rms_mean=sum(sum(a) for a in norms)/(105*6))),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);a=p.parse_args()
    assert 0<=a.shard<len(CASES)
    main(a.shard)
