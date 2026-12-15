"""Compare independent answer-probe evaluators on the actual six-region system.
No recurrence, parameters, prompt, candidate grid, or measured state is changed.
Run reference and candidate on identical states on the same hosted runner.
"""
import copy, json, math, statistics, time
from pathlib import Path
import torch
import rhythm_answer_availability as src
import rhythm_wse_accelerator as acc
import rhythm_persistent_tick_session as ps

OUT=Path("probe_batch_evidence")
OUT.mkdir(exist_ok=True)

def assemble(pr,lp,greedy,first_rank):
    scores={n:sum(lp[p[:j]][v] for j,v in enumerate(p)) for n,p in pr.paths.items()}
    ordering=sorted(scores,key=lambda n:(-scores[n],n))
    return dict(logp=scores,top=ordering[:5],winner=ordering[0],
        greedy_prefix=[n for n,p in pr.paths.items() if all(greedy[p[:j]]==v for j,v in enumerate(p))],
        first_rank=first_rank)

class Candidate:
    def __init__(self,pr,chunk):
        self.pr=pr
        self.chunk=chunk
        self.next_ids={path:sorted({p[len(path)] for p in pr.paths.values()
                         if len(p)>len(path) and p[:len(path)]==path}) for path in pr.nodes}
        self.groups=[]
        for length in sorted({len(p) for p in pr.nodes}):
            same=[p for p in pr.nodes if len(p)==length]
            self.groups.extend(same[i:i+chunk] for i in range(0,len(same),chunk))
        self.caches={1:pr.cache}
    def evaluate(self,state):
        pr=self.pr;r=pr.r;lp={};greedy={};first_rank={}
        for group in self.groups:
            batch=len(group)
            if batch not in self.caches:
                cache=copy.deepcopy(pr.cache)
                cache.batch_repeat_interleave(batch)
                self.caches[batch]=cache
            cache=self.caches[batch]
            h=torch.cat([pr.h[path][:,pr.start:] for path in group],dim=0)+.05*state
            try:
                for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,pr.start,cache)
                zz=r.head(r.norm(h.to(next(r.norm.parameters()).dtype))[:,-1:,:])[:,-1,:].float()
                assert torch.isfinite(zz).all()
                ll=zz.log_softmax(-1)
                for i,path in enumerate(group):
                    z=zz[i]; l=ll[i]; ids=self.next_ids[path]
                    vals=l[ids].tolist()
                    lp[path]=dict(zip(ids,vals))
                    greedy[path]=int(z.argmax())
                    if not path:
                        # Exact strict greater-than count, including ties.
                        sz=z.sort().values
                        ranks=(z.numel()-torch.searchsorted(sz,z[ids],right=True)+1).tolist()
                        first_rank=dict(zip(ids,ranks))
            finally:acc.crop(cache,pr.start)
        return assemble(pr,lp,greedy,first_rank)

def compare(a,b):
    delta=max(abs(a["logp"][k]-b["logp"][k]) for k in a["logp"])
    order=lambda x:sorted(x["logp"],key=lambda k:(-x["logp"][k],k))
    return dict(max_abs_logp=delta,exact=a==b,full_order_equal=order(a)==order(b),
                top5_equal=a["top"]==b["top"],winner_equal=a["winner"]==b["winner"],
                greedy_equal=a["greedy_prefix"]==b["greedy_prefix"],
                first_ranks_equal=a["first_rank"]==b["first_rank"])

def timed(fn,state):
    t=time.perf_counter();v=fn(state);return v,time.perf_counter()-t

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    prompt="Amber, Micah, and Ahito ran 52 miles in total. Amber ran 8 miles. Micah ran 3.5 times what Amber ran. How many miles did Ahito run? Explain your reasoning."
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001)]+[ps.load_small(n,1001+k) for k,n in enumerate(ps.MODELS[1:],1)]
    for k,r in enumerate(rings):
        r.index=k;src.bind_one(r,prompt)
    # Generate live states with the existing local computation, no gold input.
    x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
    xx=x.clone()
    states=[[torch.zeros_like(r.s[:,-1:]) for r in rings]]
    clock=int(ps.runtime["clock"])
    for t in range(21):
        pre=[src.message(r) for r in rings];nexts={}
        for k,p in enumerate(src.PERIODS):
            if (t+1)%p:continue
            r=rings[k];g=ps.weights["gates"][(clock+t)%105,k,0,0].float()
            nexts[k]=src.contribution(r,[pre[(k-1)%6],pre[(k+1)%6],torch.zeros(16)],xx,x,g,True)
        for k,v in nexts.items():rings[k].s[:,-1:]=v
    states.append([r.s[:,-1:].clone() for r in rings])
    rows=[]
    for k,r in enumerate(rings):
        for slot_index,slot in enumerate(src.SLOTS):
            pr=src.NumericProbe(r,slot)
            for mode,chunk in (("vector_rank",1),("batch4",4)):
                try:
                    candidate=Candidate(pr,chunk)
                    # Warm each candidate cache before the measured comparison.
                    candidate.evaluate(states[0][k])
                    for state_index,state_set in enumerate(states):
                        state=state_set[k]
                        # AB/BA alternating to avoid systematically favoring either path.
                        if (k+slot_index+state_index)%2:
                            b,tb=timed(candidate.evaluate,state);a,ta=timed(pr.evaluate,state)
                        else:
                            a,ta=timed(pr.evaluate,state);b,tb=timed(candidate.evaluate,state)
                        row=dict(region=k,model=r.name,slot=slot_index,state=state_index,mode=mode,
                            nodes=len(pr.nodes),reference_seconds=ta,candidate_seconds=tb,**compare(a,b))
                        rows.append(row);print("PROBE_ROW",json.dumps(row),flush=True)
                        (OUT/"rows.json").write_text(json.dumps(rows,indent=2))
                except Exception as e:
                    rows.append(dict(region=k,slot=slot_index,mode=mode,error=repr(e)))
                    import traceback;traceback.print_exc()
                    print("PROBE_ERROR",repr(e),flush=True)
                finally:
                    if "candidate" in locals():del candidate
    summary={}
    for mode in ("vector_rank","batch4"):
        rr=[r for r in rows if r["mode"]==mode];ok=[r for r in rr if "error" not in r]
        ref=sum(r["reference_seconds"] for r in ok);can=sum(r["candidate_seconds"] for r in ok)
        complete=len(ok)==36
        exact=complete and all(r["exact"] for r in ok)
        summary[mode]=dict(complete=complete,rows=len(ok),errors=[r for r in rr if "error" in r],
            exact=exact,full_order_equal=complete and all(r["full_order_equal"] for r in ok),
            first_ranks_equal=complete and all(r["first_ranks_equal"] for r in ok),
            max_abs_logp=max((r["max_abs_logp"] for r in ok),default=None),
            reference_seconds=ref,candidate_seconds=can,speedup=ref/can if can else None,
            retain_candidate=exact and can<ref)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print("PROBE_BENCHMARK",json.dumps(summary),flush=True)
    assert any(v["complete"] for v in summary.values()),"No candidate completed"
if __name__=="__main__":main()
