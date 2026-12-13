"""Complete mathematical attempts using the measured WSE accelerator.
Identical problem, token budget, precision, frozen model weights, readout and
native lifetime across arms. Answer keys used only after free generation.
"""
import argparse,hashlib,json,time,resource,types
from pathlib import Path
import torch
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,pool
from rhythm_whole_system import EOS
from rhythm_persistent_tick_session import native_step
from standard_math import SUFFIX,grade,check

def static_advance(sess,n):
    # Execute actual native transitions without invoking regional transformers.
    start=time.perf_counter()
    for _ in range(n//105):
        before=sess.ticks
        _,sess.st=native_step(sess.x,sess.st,105)
        assert sess.ticks==before+105
    sess.native_seconds+=time.perf_counter()-start

@torch.no_grad()
def main(shard,arm,precision,manifest,budget,ticks,stride,wall_cap):
    assert ticks%105==0 and 105%stride==0
    torch.set_num_threads(2);check()
    root=Path(manifest);m=json.loads((root/"manifest.json").read_text())
    name,index=[("math500",431),("gsm8k",1101)][shard]
    path=root/(name+".jsonl")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m[name]["sha256"]
    row=[json.loads(l) for l in path.read_text().splitlines()][index]
    out=Path("accelerated_math_results");out.mkdir(exist_ok=True)
    # Same setup and greedy pooling as previously measured accelerator.
    sess=Session(row["problem"]+SUFFIX,"round_robin" if arm=="round_robin" else "routed",stride)
    mode="tail_"+precision
    reset(sess,mode)
    if arm=="disconnected":
        for r in sess.rings:
            original=r.update
            def disconnected(source,active,isolated,g,msg,original=original):
                return original(source,active,isolated,g,torch.zeros_like(msg))
            r.update=disconnected
    started=time.perf_counter();trace=[];finish="running"
    prefill_seconds=sess.bind_seconds
    def save(final=False):
        status=sess.status();status["seconds"]=time.perf_counter()-started
        status["native_ticks_per_wall_second"]=sess.ticks/max(status["seconds"],1e-9)
        result=dict(dataset=name,index=index,id=row["id"],arm=arm,precision=precision,
            problem=row["problem"],gold=row["gold"],output=sess.out,finish_reason=finish,
            terminated=finish=="eos",max_tokens=budget,ticks_per_token=ticks,
            stride=stride,prefill_seconds=prefill_seconds,layer_indices=sess.layer_indices,
            communication_edges=sess.edges.tolist() if arm not in ("static","disconnected") else [[0]*6 for _ in range(6)],
            **status,trace=trace,
            limitations=["historical regional positions frozen; not dense recurrence",
              "greedy shared-token readout; not official benchmark sampling protocol",
              "static control has zero regional invocations; disconnected preserves invocation schedule",
              "single problem per dataset, not a benchmark score",
              "no answer-dependent intervention or early termination",
              "checkpoint contains state; restart of accelerated cache not validated"])
        if final:result.update(grade(sess.out,row["gold"]))
        tmp=out/"report.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/"report.json")
        (out/"output.txt").write_text(sess.out)
        if final:print("WSE_MATH_CASE",json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)
    print("WSE_MATH_START",json.dumps(dict(dataset=name,index=index,arm=arm,precision=precision,budget=budget,ticks=ticks,stride=stride,prefill_seconds=prefill_seconds)),flush=True)
    for i in range(budget):
        if time.perf_counter()-started>=wall_cap:finish="wall_time";break
        t0=time.perf_counter()
        if arm=="static":static_advance(sess,ticks)
        else:sess.advance(ticks)
        _,decision=pool(sess,mode)
        emitted=sess.emit(decision)
        record=dict(step=i,token=decision["choice"],margin=decision["margin"],
                    top=decision["top"],native_ticks=sess.ticks,layer_calls=sess.calls,
                    seconds=time.perf_counter()-t0,elapsed=time.perf_counter()-started)
        trace.append(record);print("WSE_MATH_EMIT",json.dumps(record),flush=True)
        if not emitted:finish="eos";break
        if sess.emissions%16==0:save()
        if sess.emissions%128==0:sess.checkpoint(out/"session.pt")
    else:finish="length"
    sess.checkpoint(out/"session.pt");save(True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True)
    p.add_argument("--arm",choices=["routed","round_robin","disconnected","static"],required=True)
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16")
    p.add_argument("--manifest",required=True);p.add_argument("--budget",type=int,default=2048)
    p.add_argument("--ticks",type=int,default=525);p.add_argument("--stride",type=int,default=105)
    p.add_argument("--wall-cap",type=int,default=12600)
    a=p.parse_args();main(a.shard,a.arm,a.precision,a.manifest,a.budget,a.ticks,a.stride,a.wall_cap)
