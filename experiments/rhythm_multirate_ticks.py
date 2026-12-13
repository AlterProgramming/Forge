"""Multi-rate clock / model invocation benchmark.
Native clock always executes real transitions, independently of expensive LM calls.
This is a NEW schedule, not an exact acceleration of the dense 36-region recurrence.
All pretrained cores remain resident; layer placement is independently profiled.
No held-out answer enters the layer choice or scheduler.
"""
import argparse,copy,inspect,json,time,resource,statistics
from pathlib import Path
import numpy as np
import torch
import rhythm_persistent_tick_session as ps
from rhythm_persistent_tick_session import (Ring,load_small,model,tok,layer,runtime,weights,P,MODELS,TOPO,
    setup,bind_context,native_step,clone_states,restore_states,suffix_read,logits_pool,decoder)
# Extend the verified native adapter to expose existing routing and delay
# decisions without recomputing or modifying the native transition.
src=inspect.getsource(ps.native_step)
old="tape=a[13];return (torch.from_numpy(tape[8][33:].copy()),torch.from_numpy(tape[10].copy()),torch.from_numpy(tape[11].copy())),nxt"
new="tape=a[13];return (torch.from_numpy(tape[8][33:].copy()),torch.from_numpy(tape[10].copy()),torch.from_numpy(tape[11].copy()),tape[6].copy(),tape[4].copy()),nxt"
assert src.count(old)==1
ns=dict(vars(ps));exec(compile(src.replace(old,new),"<native-events>","exec"),ns)
events=ns["native_step"]

def layer_profile(r,prompt,source,active,isolated,g):
    core,_=decoder(r);N=len(core.layers)
    candidates=sorted(set([N//4,N//2,3*N//4]))
    setup(r,prompt)
    rows=[]
    for idx in candidates:
        r.layer=core.layers[idx];bind_context(r,"",False)
        base=r.s.clone();zero=torch.zeros((6,16))
        # Warm and then time the actual block, using the existing update rule.
        r.update(source,active,isolated,g,zero)
        timings=[]
        for _ in range(3):
            r.s=base.clone();t0=time.perf_counter()
            r.update(source,active,isolated,g,zero);timings.append(time.perf_counter()-t0)
        h=r.h0+.05*r.s
        t0=time.perf_counter();z=suffix_read(r,h);read_time=time.perf_counter()-t0
        check=ps.compare_logits(r.read(h),z)
        p0=r.z.softmax(-1);p1=z.softmax(-1)
        tv=float((p0-p1).abs().sum(-1).mean()/2)
        rows.append(dict(layer=idx,layer_count=N,relative_depth=idx/N,update_seconds=statistics.median(timings),suffix_seconds=read_time,distribution_change=tv,readout_exact=check["bitwise"]))
    # Resource policy only, not a semantic quality claim: independently select
    # the measured cheapest block+amortized readout with nonzero effect.
    valid=[a for a in rows if a["distribution_change"]>1e-6 and a["readout_exact"]]
    chosen=min(valid or rows,key=lambda a:a["update_seconds"]+a["suffix_seconds"]/15)
    r.layer=core.layers[chosen["layer"]];bind_context(r,"",False)
    return dict(model=r.name,selected=chosen,candidates=rows)

def summary(rings,target):
    zs,m=logits_pool(rings,True)
    target_p=[float(z.softmax(-1)[:,int(r.digit_ids[target])].mean()) for r,z in zip(rings,zs)]
    region_hits=sum(int((z.argmax(-1)==r.digit_ids[target]).sum()) for r,z in zip(rings,zs))
    return dict(choice=m["choice"],margin=m["margin"],target_p=target_p,mean_target_p=sum(target_p)/6,correct_region_top1=region_hits,correct=m["choice"].strip()==str(target),readout_seconds=m["seconds"])

def run(rings,initial,x,target,mode,blocks,stride):
    restore_states(rings,initial)
    st=copy.deepcopy(runtime);calls=0;regional=0;native_time=0.;lm_time=0.;routing_time=0.
    history=[[] for _ in rings];last=[-1]*6
    sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in rings]
    windows=[];selected=[0]*6;edges=np.zeros((6,6),np.int64)
    started=time.perf_counter()
    for b in range(blocks):
        t0=time.perf_counter()
        (states,active,isolated,route,delays),st_next=events(x,st,105)
        native_time+=time.perf_counter()-t0
        for t in range(105):
            tick=b*105+t;public=active[t]&~isolated[t]
            if mode!="dense" and (tick+1)%stride:continue
            if mode=="native_only":continue
            t0=time.perf_counter()
            if mode=="dense":receivers=list(range(6))
            elif mode=="round_robin":receivers=[(calls)%6]
            else:
                # Native requests determine priority; age prevents starvation.
                # This is a receiver-controlled candidate using learned arithmetic
                # route choices, not a learned language-specific scheduler.
                receivers=[max(range(6),key=lambda k:(int(public[k]),tick-last[k]+stride*int(1<=route[t,k]<=3),-k))]
            incoming={}
            for k in receivers:
                if mode!="routed":
                    incoming[k]=sum(sent[j]*public[:,None] for j in TOPO[k])/len(TOPO[k])
                    for j in TOPO[k]:edges[k,j]+=1
                else:
                    c=int(route[t,k])
                    if 1<=c<=3:
                        j=(k+c+1)%6
                        incoming[k]=sent[j]*public[:,None];edges[k,j]+=1
                    elif c==0:
                        # Reuse the already-computed native delay selections.
                        msgs=[]
                        for d,j in enumerate(((k-1)%6,(k+1)%6)):
                            lag=max(0,min(32,t+32-int(delays[t,k,d])))
                            older=[v for tt,v in history[j] if tt<=tick-lag]
                            if lag==0:v=sent[j]
                            elif older:v=older[-1]
                            else:v=torch.zeros_like(sent[j])
                            msgs.append(v*public[:,None]);edges[k,j]+=1
                        incoming[k]=sum(msgs)/2
                    else:incoming[k]=torch.zeros_like(sent[k])
            routing_time+=time.perf_counter()-t0
            g=weights["gates"][(int(st["clock"])+t)%105].reshape(6).float()
            t0=time.perf_counter()
            # All messages above come from the pre-event states.
            for k in receivers:
                rings[k].update(states[t],active[t],isolated[t],g,incoming[k])
                calls+=1;regional+=6;selected[k]+=1;last[k]=tick
            lm_time+=time.perf_counter()-t0
            t0=time.perf_counter()
            for k in receivers:
                sent[k]=rings[k].message(torch.ones(6,dtype=torch.bool))
                history[k].append((tick,sent[k]))
                history[k]=[(tt,v) for tt,v in history[k] if tt>=tick-40]
            routing_time+=time.perf_counter()-t0
        st=st_next
        # Equal temporal readout cadence; separate its wall cost from tick cost.
        m=summary(rings,target) if mode!="native_only" else {}
        m.update(window=b+1,actual_native_ticks=int(st["clock"])-int(runtime["clock"]),layer_invocations=calls,regional_updates=regional,elapsed_seconds=time.perf_counter()-started)
        windows.append(m)
        print("MULTIRATE_WINDOW",json.dumps(dict(mode=mode,**m)),flush=True)
    sec=time.perf_counter()-started
    tick_sec=native_time+lm_time+routing_time
    return dict(mode=mode,native_ticks=blocks*105,layer_invocations=calls,regional_updates=regional,selected_per_model=selected,communication_edges=edges.tolist(),native_seconds=native_time,layer_seconds=lm_time,routing_seconds=routing_time,readout_seconds=sum(w.get("readout_seconds",0) for w in windows),wall_seconds=sec,native_ticks_per_wall_second=blocks*105/sec,native_ticks_per_compute_second=blocks*105/max(tick_sec,1e-9),actual_layer_calls_per_second=calls/max(tick_sec,1e-9),regional_updates_per_second=regional/max(tick_sec,1e-9),windows=windows,final_clock=int(st["clock"]))

@torch.no_grad()
def main(shard,blocks,stride):
    torch.set_num_threads(2)
    out=Path("multirate_results");out.mkdir(exist_ok=True)
    prompt,target=[("What is the remainder when 73 is divided by 8? Reply with one digit.",1),("Subtract 3 from 15, then divide by 4. Reply with one digit.",3)][shard]
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    for r in rings:setup(r,prompt);bind_context(r,"",False)
    x0=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    tape,old=native_step(x0,copy.deepcopy(runtime),105)
    (s,a,i,c,h),new=events(x0,copy.deepcopy(runtime),105)
    assert all(torch.equal(z,w) for z,w in zip(tape,(s,a,i)))
    for k in list(ps.CARRY.values())+["span_xx"]:assert torch.equal(old[k],new[k]),k
    t=next(t for t in range(105) if bool(a[t].all()))
    g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
    start=time.perf_counter()
    profiles=[]
    for r in rings:
        profile=layer_profile(r,prompt,s[t],a[t],i[t],g);profiles.append(profile)
        print("LAYER_PROFILE",json.dumps(profile),flush=True)
    profile_sec=time.perf_counter()-start
    initial=clone_states(rings)
    # Fixed native input for causal comparison. The native lifetime does not
    # require language calls; language states do not feed back in this pilot.
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    report=dict(shard=shard,prompt=prompt,profiles=profiles,profile_seconds=profile_sec,source_tape_exact=True,stride=stride,initial_clock=int(runtime["clock"]),context_positions=[r.ids.shape[1] for r in rings],results=[],limitations=["new multirate schedule, not exact dense recurrence","native-only ticks are not language-model ticks","native route is learned on arithmetic, language mapping untrained","layer choices by measured resource cost and nonzero effect, not semantic suitability","fixed prompt and fixed native input; no bidirectional language feedback or token carry tested here","no accuracy-driven layer selection; held-out scores are diagnostics"])
    for mode,n in (("native_only",blocks),("dense",blocks),("round_robin",blocks),("routed",blocks)):
        row=run(rings,initial,x,target,mode,n,stride)
        report["results"].append(row);report["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("MULTIRATE_CASE",json.dumps({k:v for k,v in row.items() if k!="windows"}),flush=True)
    print("MULTIRATE_COMPLETE",json.dumps(dict(shard=shard,profiles=profiles,profile_seconds=profile_sec)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--blocks",type=int,default=8);p.add_argument("--stride",type=int,default=7);a=p.parse_args();main(a.shard,a.blocks,a.stride)
