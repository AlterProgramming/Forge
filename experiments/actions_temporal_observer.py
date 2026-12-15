"""Temporal and candidate-path batching on immutable actual captured observations.
Same-runner paired reference; full ranks, scores, greedy paths must agree exactly.
No changes to model weights, precision, tick dynamics, or snapshot schedule.
"""
import argparse,copy,json,time,platform,hashlib,os,statistics
from pathlib import Path
import torch
import rhythm_answer_availability as src
import rhythm_wse_accelerator as acc
import rhythm_persistent_tick_session as ps
from actions_probe_batch_qualification import Candidate,assemble,compare
from actions_observation_replay import PROMPT

class Temporal:
    def __init__(self,pr,chunk):
        self.pr=pr;self.chunk=chunk;self.caches={1:pr.cache}
        self.next_ids={path:sorted({p[len(path)] for p in pr.paths.values() if len(p)>len(path) and p[:len(path)]==path}) for path in pr.nodes}
        self.by_length={}
        for path in pr.nodes:self.by_length.setdefault(len(path),[]).append(path)
    def evaluate(self,states):
        pr=self.pr;r=pr.r
        lp=[{} for s in states];greedy=[{} for s in states];first=[{} for s in states]
        for length,paths in self.by_length.items():
            pairs=[(i,p) for i in range(len(states)) for p in paths]
            for j in range(0,len(pairs),self.chunk):
                group=pairs[j:j+self.chunk];n=len(group)
                if n not in self.caches:
                    cache=copy.deepcopy(pr.cache);cache.batch_repeat_interleave(n);self.caches[n]=cache
                cache=self.caches[n]
                h=torch.cat([pr.h[p][:,pr.start:]+.05*states[i] for i,p in group],0)
                try:
                    for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,pr.start,cache)
                    z=r.head(r.norm(h.to(next(r.norm.parameters()).dtype))[:,-1:,:])[:,-1,:].float()
                    assert torch.isfinite(z).all()
                    l=z.log_softmax(-1)
                    for k,(i,p) in enumerate(group):
                        ids=self.next_ids[p]
                        lp[i][p]=dict(zip(ids,l[k,ids].tolist()))
                        greedy[i][p]=int(z[k].argmax())
                        if not p:
                            ordered=z[k].sort().values
                            ranks=(z[k].numel()-torch.searchsorted(ordered,z[k,ids],right=True)+1).tolist()
                            first[i]=dict(zip(ids,ranks))
                finally:acc.crop(cache,pr.start)
        return [assemble(pr,a,b,c) for a,b,c in zip(lp,greedy,first)]

def timed(fn):
    t=time.perf_counter();v=fn();return v,time.perf_counter()-t

def checks(ref,out):
    cc=[compare(a,b) for a,b in zip(ref,out)]
    return dict(exact=len(ref)==len(out) and all(c["exact"] for c in cc),
        max_abs_logp=max(c["max_abs_logp"] for c in cc),
        full_order_equal=all(c["full_order_equal"] for c in cc),
        first_ranks_equal=all(c["first_ranks_equal"] for c in cc),
        greedy_equal=all(c["greedy_equal"] for c in cc))

@torch.inference_mode()
def main(region):
    torch.set_num_threads(2)
    data=torch.load("observation_capture/states.pt",map_location="cpu",weights_only=True)
    assert data["prompt"]==PROMPT and list(data["models"])==list(ps.MODELS)
    assert data["source_clock"]==int(ps.runtime["clock"])
    assert len(data["snapshots"])==13
    r=ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001) if region==0 else ps.load_small(ps.MODELS[region],1001+region)
    r.index=region;src.bind_one(r,PROMPT)
    states=[s["states"][region] for s in data["snapshots"]]
    assert all(s.shape==r.s[:,-1:].shape and s.dtype==r.s.dtype for s in states)
    out=Path("temporal_evidence");out.mkdir(exist_ok=True)
    rows=[]
    meta=dict(region=region,model=r.name,torch_version=torch.__version__,cpu_capability=torch.backends.cpu.get_cpu_capability(),
        mkldnn=torch.backends.mkldnn.enabled,platform=platform.platform(),threads=torch.get_num_threads(),
        cpu_model=next((l.strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),"unknown"),
        snapshot_ticks=[s["tick"] for s in data["snapshots"]])
    (out/"host.json").write_text(json.dumps(meta,indent=2));print("TEMPORAL_HOST",json.dumps(meta),flush=True)
    for slot,text in enumerate(src.SLOTS):
        pr=src.NumericProbe(r,text)
        # Tune on early, middle and late states, not just the zero state.
        sample=[states[i] for i in (0,6,12)]
        ref,ts=timed(lambda:[pr.evaluate(s) for s in sample])
        choices=[]
        for size in (4,8,16,32):
            c=Temporal(pr,size)
            try:
                c.evaluate(sample[:1])
                val,dt=timed(lambda:c.evaluate(sample))
                row=dict(region=region,slot=slot,stage="tune",chunk=size,seconds=dt,reference_seconds=ts,**checks(ref,val))
                rows.append(row);print("TEMPORAL_ROW",json.dumps(row),flush=True)
                if row["exact"]:choices.append((dt,size))
            except Exception as e:
                rows.append(dict(region=region,slot=slot,stage="tune",chunk=size,error=repr(e)))
                import traceback;traceback.print_exc()
            finally:del c
        # Full 13-snapshot evaluation with the accepted path and best temporal candidate.
        reference,tref=timed(lambda:[pr.evaluate(s) for s in states])
        b=Candidate(pr,4);b.evaluate(states[0])
        baseline,tbase=timed(lambda:[b.evaluate(s) for s in states])
        row=dict(region=region,slot=slot,stage="full_batch4",count=len(states),seconds=tbase,reference_seconds=tref,**checks(reference,baseline))
        rows.append(row);print("TEMPORAL_ROW",json.dumps(row),flush=True);del b
        if choices:
            _,size=min(choices)
            c=Temporal(pr,size);c.evaluate(states[:1])
            result,dt=timed(lambda:c.evaluate(states))
            row=dict(region=region,slot=slot,stage="full_temporal",chunk=size,count=len(states),seconds=dt,reference_seconds=tref,**checks(reference,result))
            rows.append(row);print("TEMPORAL_ROW",json.dumps(row),flush=True)
            del c
        (out/"rows.json").write_text(json.dumps(rows,indent=2))
        del pr
    full=[r for r in rows if r["stage"]=="full_temporal"]
    base=[r for r in rows if r["stage"]=="full_batch4"]
    complete=len(full)==3 and all(r["exact"] for r in full)
    summary=dict(region=region,model=r.name,full_temporal_exact=complete,full_batch4_exact=len(base)==3 and all(r["exact"] for r in base),
        reference_seconds=sum(r["reference_seconds"] for r in base),batch4_seconds=sum(r["seconds"] for r in base),
        temporal_seconds=sum(r["seconds"] for r in full) if complete else None,observations=13,slots=3)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print("TEMPORAL_SUMMARY",json.dumps(summary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--region",type=int,choices=range(6),required=True);main(p.parse_args().region)
