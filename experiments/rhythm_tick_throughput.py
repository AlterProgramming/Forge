"""Throughput-only comparison of persistent 36-region tick kernels.
Keep the exact session, weights, native source tape, projections and clock.
Test CPU scheduling, inactive-ring skip, SDPA and BF16 as separate candidates.
No change to model count, carry rule, tick count or recurrence coefficients.
"""
import argparse,contextlib,copy,json,math,os,platform,resource,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from rhythm_persistent_tick_session import (
    Ring,load_small,model,tok,layer,runtime,weights,P,MODELS,TOPO,
    setup,bind_context,native_step,clone_states,restore_states,
    suffix_read,logits_pool
)

def tick_inputs(rings,tape,start,n):
    states,active,isolated=tape
    return [(states[t],active[t],isolated[t],weights["gates"][(start+t)%105].reshape(6).float()) for t in range(n)]

def execute(rings,inputs,variant,workers=0):
    # Read messages for all rings before updating any ring; parallelism cannot
    # change the communication order or permit asynchronous reads.
    def one(k,source,active,isolated,g,incoming):
        with torch.no_grad(), torch.autocast("cpu",dtype=torch.bfloat16,enabled=variant=="bf16",cache_enabled=True):
            rings[k].update(source,active,isolated,g,incoming)
    pool=ThreadPoolExecutor(max_workers=workers) if workers else None
    try:
        t0=time.perf_counter()
        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=variant=="bf16",cache_enabled=True):
            for source,active,isolated,g in inputs:
                public=active&~isolated
                msgs=[r.message(public) for r in rings]
                incoming=[sum(msgs[j] for j in TOPO[k])/len(TOPO[k]) for k in range(6)]
                if variant!="reference" and not bool(active.any()):
                    # Every output state is identical to its previous state.
                    continue
                if pool:
                    jobs=[pool.submit(one,k,source,active,isolated,g,incoming[k]) for k in range(6)]
                    for f in jobs:f.result()
                else:
                    for k,r in enumerate(rings):r.update(source,active,isolated,g,incoming[k])
        return time.perf_counter()-t0
    finally:
        if pool:pool.shutdown()

def set_attention(rings,impl):
    for r in rings:
        r.model.config._attn_implementation=impl

def compare(a,b):
    rows=[]
    for x,y in zip(a,b):
        d=(x-y).float()
        rows.append(dict(bitwise=bool(torch.equal(x,y)),max_abs=float(d.abs().max()),relative_rms=float(d.square().mean().sqrt()/x.float().square().mean().sqrt().clamp_min(1e-8)),finite=bool(torch.isfinite(y).all())))
    return rows

def compare_outputs(a,b):
    rows=[]
    for x,y in zip(a,b):
        d=x.float()-y.float()
        rows.append(dict(bitwise=bool(torch.equal(x,y)),max_abs=float(d.abs().max()),top1_equal=int((x.argmax(-1)==y.argmax(-1)).sum()),total_variation=float((x.float().softmax(-1)-y.float().softmax(-1)).abs().sum(-1).mean()/2),finite=bool(torch.isfinite(y).all())))
    return rows

@torch.no_grad()
def main(shard,ticks):
    torch.set_num_threads(2)
    out=Path("tick_throughput_results");out.mkdir(exist_ok=True)
    cpu=open("/proc/cpuinfo").read().splitlines()
    flags=next((s.split(":",1)[1].strip().split() for s in cpu if s.startswith("flags")),[])
    cpus=len(os.sched_getaffinity(0))
    print("CPU",json.dumps(dict(model=next((s.split(":",1)[1].strip() for s in cpu if s.startswith("model name")),None),logical_cpus=cpus,avx2="avx2" in flags,avx512_bf16="avx512_bf16" in flags,amx_bf16="amx_bf16" in flags)),flush=True)
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    prompt="Solve 17+26 and explain your calculation."
    if shard:prompt+=" Consider the same calculation as grouping tens and ones."*12
    for r in rings:setup(r,prompt);bind_context(r,"",False)
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    # Begin at an actual carried state, not an artificially zeroed trajectory.
    tape,st=native_step(x,copy.deepcopy(runtime),21)
    execute(rings,tick_inputs(rings,tape,int(runtime["clock"]),21),"reference")
    pre=clone_states(rings)
    for r in rings:bind_context(r,"The",True)
    initial=clone_states(rings)
    x=torch.tanh((rings[0].h0[0,-1]@P)/rings[0].scale)
    tape,end=native_step(x,st,ticks)
    inputs=tick_inputs(rings,tape,int(st["clock"]),ticks)
    # Different runs use identical starting state, native tape and clock.
    variants=[("reference",2,0,"eager"),("serial1",1,0,"eager"),("serial4",min(4,cpus),0,"eager"),("parallel2",1,min(2,cpus),"eager"),("parallel4",1,min(4,cpus),"eager"),("sdpa2",2,0,"sdpa"),("sdpa_parallel4",1,min(4,cpus),"sdpa"),("bf16",2,0,"eager")]
    report=dict(shard=shard,ticks=ticks,regional_updates=ticks*36,context_positions=[r.ids.shape[1] for r in rings],native_clock_start=int(st["clock"]),native_clock_end=int(end["clock"]),cpu_count=cpus,results=[],limitations=["CPU hosted throughput; not GPU or production benchmark","BF16 and SDPA candidates may change floating-point behavior","timing excludes model loading and initial context binding; includes synchronous messaging","all measured variants preserve regional and native starting states","full logits evaluated separately from timed tick updates"])
    ref_states=None;ref_logits=None;ref_choice=None;base_time=None
    for name,threads,workers,attn in variants:
        if name=="bf16" and not any(f in flags for f in ("avx512_bf16","amx_bf16")):
            print("SKIP_BF16 no native BF16 instruction support",flush=True)
            continue
        try:
            torch.set_num_threads(threads);set_attention(rings,attn)
            restore_states(rings,initial)
            execute(rings,inputs[:min(3,ticks)],name,workers)
            timings=[]
            for repeat in range(3):
                restore_states(rings,initial)
                timings.append(execute(rings,inputs,name,workers))
            final=clone_states(rings)
            # Evaluate using the already verified FP32 eager suffix path.
            set_attention(rings,"eager");torch.set_num_threads(2)
            zs,read=logits_pool(rings,True)
            sec=sorted(timings)[1]
            if ref_states is None:
                ref_states=final;ref_logits=zs;ref_choice=read["choice"];base_time=sec
            sd=compare(ref_states,final);ld=compare_outputs(ref_logits,zs)
            exact=all(q["bitwise"] for q in sd+ld)
            row=dict(variant=name,threads=threads,workers=workers,attention=attn,times=timings,median_seconds=sec,global_ticks_per_second=ticks/sec,regional_ticks_per_second=36*ticks/sec,speedup=base_time/sec,state_checks=sd,logit_checks=ld,exact=exact,choice=read["choice"],choice_equal=read["choice"]==ref_choice,readout_seconds=read["seconds"],peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        except Exception as e:
            row=dict(variant=name,error=repr(e))
            if name=="reference":raise
        report["results"].append(row)
        print("THROUGHPUT",json.dumps(row,allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("THROUGHPUT_COMPLETE",json.dumps(dict(shard=shard,context_positions=report["context_positions"],variants=len(report["results"]))),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--ticks",type=int,default=42);a=p.parse_args();main(a.shard,a.ticks)
