"""Pulse-response test of runtime memory in the inherited 36-region system.
Frozen weights, fixed source trajectory, matched initial state and computation.
Live, replay-clamped, and return-clamped arms use the same baseline trajectory.
No answer-dependent intervention, no new model component, no optimization.
"""
import argparse,json,time
from pathlib import Path
import torch
from rhythm_cooperation_lifetime import (Ring,load_small,model,tok,layer,runtime,weights,P,
    source_lifetime,CASES,MODELS,TOPO)

def copy_states(rings):
    return [r.s.clone() for r in rings]

def messages(rings,states,public):
    for r,s in zip(rings,states):r.s=s
    m=[r.message(public) for r in rings]
    return [sum(m[n] for n in TOPO[k])/len(TOPO[k]) for k in range(6)]

def step(rings,states,src,active,isolated,g,incoming):
    for r,s in zip(rings,states):r.s=s
    for k,r in enumerate(rings):r.update(src,active,isolated,g,incoming[k])
    return [r.s for r in rings]

def rms(a):
    return float(a.float().square().mean().sqrt())

def dist(rings,a,b):
    return [rms((x-y)/r.scale) for r,x,y in zip(rings,a,b)]

def local_dist(rings,a,b):
    return [[rms((x[j]-y[j])/r.scale) for j in range(6)] for r,x,y in zip(rings,a,b)]

def js(a,b):
    p=a.float().softmax(-1);q=b.float().softmax(-1);m=(p+q)*.5
    return float((.5*(p*(p.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum(-1)+
                  .5*(q*(q.clamp_min(1e-30).log()-m.clamp_min(1e-30).log())).sum(-1)).mean())

@torch.no_grad()
def main(shard):
    started=time.perf_counter()
    out=Path("local_memory_results");out.mkdir(exist_ok=True)
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    prompt=CASES[shard][1]
    for r in rings:r.initialize(prompt)
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    chunks,source_final=source_lifetime(x,6)
    sender=0 if shard%2==0 else 3
    local=0
    gen=torch.Generator().manual_seed(7100+shard)
    direction=torch.randn(rings[sender].d,generator=gen)
    direction=direction/direction.square().mean().sqrt()
    pulse=.05*float(rings[sender].scale)
    warm=210; horizon=420
    states={"base":copy_states(rings)}
    rows=[]
    for idx in range(warm+horizon):
        c,t=divmod(idx,105)
        src,active,isolated=tuple(a[t] for a in chunks[c])
        public=active&~isolated
        g=weights["gates"][(int(runtime["clock"])+idx)%105].reshape(6).float()
        if idx==warm:
            for mode in ("live","replay","return_clamp"):
                states[mode]=[s.clone() for s in states["base"]]
                states[mode][sender][local,-1]+=direction.to(states[mode][sender])*pulse
            initial=dist(rings,states["live"],states["base"])
            assert initial[sender]>0 and all(v==0 for k,v in enumerate(initial) if k!=sender)
            print("PULSE",json.dumps(dict(shard=shard,sender=sender,local=local,initial=initial)),flush=True)
        baseline_in=messages(rings,states["base"],public)
        nexts={}
        for mode,ss in states.items():
            if mode=="base" or mode=="replay":incoming=baseline_in
            else:
                incoming=messages(rings,ss,public)
                if mode=="return_clamp":incoming[sender]=baseline_in[sender]
            nexts[mode]=step(rings,ss,src,active,isolated,g,incoming)
        states=nexts
        if idx>=warm:
            row={"tick":idx+1,"lag":idx+1-warm,"public":public.int().tolist(),"arms":{}}
            for mode in ("live","replay","return_clamp"):
                row["arms"][mode]={"ring_delta":dist(rings,states[mode],states["base"]),
                                   "local_delta":local_dist(rings,states[mode],states["base"])}
            # Replay makes communication independent of the pulse; other rings should match.
            assert max(v for k,v in enumerate(row["arms"]["replay"]["ring_delta"]) if k!=sender)<1e-6
            rows.append(row)
            if row["lag"] in (1,5,10,25,50,105,210,315,420):
                print("PULSE_RESPONSE",json.dumps(dict(shard=shard,sender=sender,**row)),flush=True)
                (out/"trace.json").write_text(json.dumps(rows,allow_nan=False))
    z0=[r.read(r.h0+.05*s) for r,s in zip(rings,states["base"])]
    divergence={mode:[js(a,r.read(r.h0+.05*s)) for a,r,s in zip(z0,rings,states[mode])]
                for mode in ("live","replay","return_clamp")}
    result=dict(shard=shard,sender=sender,local=local,prompt=prompt,pulse_over_scale=.05,
        warmup=warm,horizon=horizon,topology=TOPO,source_clock=int(source_final["clock"]),
        output_js=divergence,initial_ring_delta=initial,seconds=time.perf_counter()-started)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PULSE_COMPLETE",json.dumps(result),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);a=p.parse_args();main(a.shard)
