"""Six actual LM regions, frequency-driven state transitions, inherited ordinary
router/generator/delay laws. No shadow six-region recurrence and no weight updates.
Fixed-prompt probes isolate computation before longer generation experiments.
"""
import argparse, copy, json, math, random, time, resource, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import rhythm_wse_accelerator as acc
import rhythm_persistent_tick_session as ps
from rhythm_whole_system import setup, add_evidence, pick, EOS
from transformers import DynamicCache
# Same candidate grid for all three quantities; no gold enters generation.
NUMBERS=list(range(10,60))
SLOTS=["\nMicah ran this many miles:", "\nAmber and Micah together ran this many miles:", "\nAhito ran this many miles:"]
GOLD=[28,36,16]  # Evaluation only, never used in constructing candidates or running a model.
class NumericProbe:
    """Independent, fixed answer-slot context. Only the copied current terminal
    state is transferred. No recurrence or writes to the production caches."""
    def __init__(self,r,slot):
        self.r=r;self.base=r.prefix+slot
        self.base_ids=r.tok.encode(self.base,add_special_tokens=False)
        self.paths={}
        # Canonical continuation tokenization, not a guessed single token.
        for sep in (" ",""):
            paths={}
            for n in NUMBERS:
                ids=r.tok.encode(self.base+sep+str(n),add_special_tokens=False)
                if ids[:len(self.base_ids)]!=self.base_ids or len(ids)==len(self.base_ids):break
                paths[n]=tuple(ids[len(self.base_ids):])
            if len(paths)==len(NUMBERS) and len(set(paths.values()))==len(NUMBERS):
                self.paths=paths;self.sep=sep;break
        assert self.paths, (r.name,slot,"no stable numeric continuation")
        self.nodes=sorted({path[:j] for path in self.paths.values() for j in range(len(path))},key=lambda p:(len(p),p))
        self.h={}
        self.start=len(self.base_ids)-1
        for path in self.nodes:
            saved={}
            def stop(mod,args,kw):
                saved["h"]=(args[0] if args else kw["hidden_states"]).detach()
                raise acc.Boundary()
            hook=r.layer.register_forward_pre_hook(stop,with_kwargs=True)
            try:
                try:r._core(input_ids=torch.tensor([self.base_ids+list(path)]),use_cache=False)
                except acc.Boundary:pass
            finally:hook.remove()
            assert "h" in saved
            self.h[path]=saved["h"].float()
        self.cache=DynamicCache()
        h=self.h[()][:,:self.start]
        for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,0,self.cache)
        self.baseline=self.evaluate(torch.zeros_like(r.s[:,-1:]))
    def evaluate(self,state):
        r=self.r; lp={}; greedy={}; first_rank={}
        for path in self.nodes:
            h=self.h[path][:,self.start:].clone()+.05*state
            try:
                for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,self.start,self.cache)
                z=r.head(r.norm(h.to(next(r.norm.parameters()).dtype))[:,-1:,:])[:,-1,:].float()[0]
                assert torch.isfinite(z).all()
                l=z.log_softmax(-1)
                next_ids={p[len(path)] for p in self.paths.values() if len(p)>len(path) and p[:len(path)]==path}
                lp[path]={j:float(l[j]) for j in next_ids}
                greedy[path]=int(z.argmax())
                if not path:first_rank={j:1+int((z>z[j]).sum()) for j in next_ids}
            finally:acc.crop(self.cache,self.start)
        scores={n:sum(lp[p[:j]][v] for j,v in enumerate(p)) for n,p in self.paths.items()}
        ordering=sorted(scores,key=lambda n:(-scores[n],n))
        return dict(logp=scores,top=ordering[:5],winner=ordering[0],
                    greedy_prefix=[n for n,p in self.paths.items() if all(greedy[p[:j]]==v for j,v in enumerate(p))],
                    first_rank=first_rank)
def numeric_snapshot(rings,probes,tick,offset,index):
    out=[]
    for j,slot in enumerate(SLOTS):
        rows=[]
        for k,r in enumerate(rings):
            pr=probes[k][j]
            ev=pr.evaluate(r.s[:,-1:].clone());base=pr.baseline
            target=GOLD[j];order=sorted(ev["logp"],key=lambda n:(-ev["logp"][n],n))
            b_order=sorted(base["logp"],key=lambda n:(-base["logp"][n],n))
            rows.append(dict(region=k,model=r.name,target=target,
                p=math.exp(ev["logp"][target]),baseline_p=math.exp(base["logp"][target]),
                logp_gain=ev["logp"][target]-base["logp"][target],
                rank=order.index(target)+1,baseline_rank=b_order.index(target)+1,
                winner=ev["winner"],baseline_winner=base["winner"],
                target_greedy_prefix=target in ev["greedy_prefix"],
                baseline_greedy_prefix=target in base["greedy_prefix"],
                greedy_prefix=ev["greedy_prefix"],
                first_token_rank=ev["first_rank"][pr.paths[target][0]],
                target_token_count=len(pr.paths[target]),
                candidates={str(n):math.exp(v) for n,v in ev["logp"].items()},
                baseline_candidates={str(n):math.exp(v) for n,v in base["logp"].items()}))
        # Equal-weight mixture of complete canonical sequence scores, not normalized grid softmax.
        pooled={n:sum(r["candidates"][str(n)] for r in rows)/6 for n in NUMBERS}
        pooled0={n:sum(r["baseline_candidates"][str(n)] for r in rows)/6 for n in NUMBERS}
        order=sorted(pooled,key=lambda n:(-pooled[n],n));order0=sorted(pooled0,key=lambda n:(-pooled0[n],n))
        out.append(dict(slot=j,target=target,models=rows,pooled_p=pooled[target],pooled_rank=order.index(target)+1,
                        pooled_winner=order[0],baseline_p=pooled0[target],baseline_rank=order0.index(target)+1,
                        baseline_winner=order0[0]))
    rec=dict(tick=tick,offset=offset,token_index=index,quantities=out)
    with (OUT/"numeric_probe.jsonl").open("a") as f:f.write(json.dumps(rec,allow_nan=False)+"\n")
    # Compact log, full 50-way distributions retained in artifact.
    print("NUMERIC_PROBE",json.dumps(dict(tick=tick,offset=offset,token_index=index,quantities=[
        dict(**{k:v for k,v in x.items() if k!="models"},models=[{k:v for k,v in row.items() if k not in ("candidates","baseline_candidates")} for row in x["models"]]) for x in out]),allow_nan=False),flush=True)
    return rec


PERIODS = [3,5,7,3,5,7]
OUT = Path("answer_availability_results")
OUT.mkdir(exist_ok=True)
def rms(x):
    return x.square().mean().sqrt()
def bounded(x):
    # Preserve sign and directional variation, cap RMS without tanh saturation.
    return x/rms(x).clamp_min(1.)
def linear(x, name):
    return F.linear(x, ps.weights[name+".weight"], ps.weights[name+".bias"])
def bind_one(r, prompt):
    setup(r,prompt)
    core,_ = ps.decoder(r)
    r.layer = core.layers[3*len(core.layers)//4]
    r.model.to(torch.bfloat16).eval().requires_grad_(False)
    acc.shared_bind(r,"",False)
    r.h0 = r.h0[:1].contiguous()
    r.s = torch.zeros_like(r.h0)
    r.ids = r.ids[:1].contiguous()
    # Separate input slots in a fixed orthogonal basis. No trained parameters.
    gen = torch.Generator().manual_seed(1900+r.index)
    q = torch.linalg.qr(torch.randn(r.d,58,generator=gen)).Q
    r.ports = [q[:,16*j:16*(j+1)].T.contiguous() for j in range(3)]
    r.input_map = ps.P.T.contiguous() if r.index==0 else q[:,48:].T.contiguous()
    h = r.h0
    raw = acc.cached_layers(r,h,"rec_bank",[r.layer]).float()-h[:,-1:]
    r.reference = raw/rms(raw).clamp_min(1e-6)*r.scale
    assert r.s.shape[0]==1 and all(not p.requires_grad for p in r.model.parameters())
def rebind_one(r, continuation):
    acc.shared_bind(r,continuation,True)
    r.h0=r.h0[:1].contiguous()
    r.s=r.s[:1].contiguous()
    r.ids=r.ids[:1].contiguous()
    if hasattr(r,"reference_bank"):
        cache,n=r.reference_bank
        n=min(n,r._common,r.ids.shape[1]-1)
        acc.crop(cache,n)
        r.reference_bank=(cache,n)
    raw=acc.cached_layers(r,r.h0,"reference_bank",[r.layer]).float()-r.h0[:,-1:]
    r.reference=raw/rms(raw).clamp_min(1e-6)*r.scale
    assert r.s.shape[0]==1
def message(r,s=None):
    s=r.s[:,-1:] if s is None else s
    return bounded((s.reshape(-1)@r.send)/r.scale)
def summary4(r):
    return 4*bounded((r.s[0,-1]@r.bridge.T)/r.scale)
def contribution(r, incoming, xx, x, g, relative, cache=True):
    s=r.s[:,-1:]
    scale = torch.maximum(r.scale,rms(s)) if relative else r.scale
    inject = sum((m@p)*math.sqrt(r.d/16) for m,p in zip(incoming,r.ports))
    gen = ((xx-x)@r.input_map)*math.sqrt(r.d/10)
    h = r.h0+r.s
    h[:,-1:] += .05*scale*inject.reshape(1,1,-1)+.05*r.scale*gen.reshape(1,1,-1)
    o = (acc.cached_layers(r,h,"rec_bank",[r.layer]) if cache else acc.block(r,r.layer,h,0)[:,-1:]).float()
    d = o-h[:,-1:]
    d = d/rms(d).clamp_min(1e-6)*r.scale
    return .99*s+g*(d-r.reference)
def observe(rings, baseline=None):
    pool={}; ac={}; pscores=[]; probs=[]; per_model=[]
    for r in rings:
        z=acc.cached_read(r,r.h0+.05*r.s)
        assert torch.isfinite(z).all()
        p=z.softmax(-1).squeeze(0)
        probs.append(p)
        v,ix=p.topk(8)
        pscores.append(dict(model=r.name,top=[[r.tok.decode([int(j)]),float(i)] for i,j in zip(v,ix)],
                            entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
                            state_rms_over_anchor=float(rms(r.s[:,-1:])/r.scale),
                            tv_from_tick0=None if baseline is None else float((p-baseline[len(probs)-1]).abs().sum()/2)))
        add_evidence(pool,r,z,1/6,rings[3].tok,ac)
        mp={};add_evidence(mp,r,z,1.,rings[3].tok,ac);per_model.append(mp)
    choice,score,margin,top=pick(pool)
    return dict(choice=choice,score=score,margin=margin,top=top,models=pscores,pooled_candidates=pool,model_candidates=per_model),probs

def schedule(arm,n):
    assert n>0
    rng=random.Random(601)
    if arm=="sparse":
        return [{(i//105)%6} if (i+1)%105==0 else set() for i in range(n)]
    if arm=="shuffled":
        result=[set() for _ in range(((n+104)//105)*105)]
        for b in range(0,n,105):
            for k,p in enumerate(PERIODS):
                for j in rng.sample(range(105),105//p):
                    result[b+j].add(k)
        return result[:n]
    return [{k for k,p in enumerate(PERIODS) if (i+1)%p==0} for i in range(n)]

@torch.inference_mode()
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--arm",choices=["rhythmic","shuffled","isolated","sparse","fixed_gain"],required=True)
    pa.add_argument("--shard",type=int,required=True)
    pa.add_argument("--ticks-per-token",type=int,choices=[35,105],default=105)
    pa.add_argument("--tokens",type=int,default=24)
    pa.add_argument("--wall-cap",type=float,default=180)
    a=pa.parse_args()
    torch.set_num_threads(2)
    prompt=["Find the range of (arccos x)^2 + (arcsin x)^2. Explain your reasoning.",
            "Amber, Micah, and Ahito ran 52 miles in total. Amber ran 8 miles. Micah ran 3.5 times what Amber ran. How many miles did Ahito run? Explain your reasoning."][a.shard]
    load=time.perf_counter()
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001)]+[ps.load_small(n,1001+k) for k,n in enumerate(ps.MODELS[1:],1)]
    for k,r in enumerate(rings):
        r.index=k;bind_one(r,prompt)
    assert a.shard==1, "This first numeric probe is for the GSM8K case"
    probes=[[NumericProbe(r,slot) for slot in SLOTS] for r in rings]
    setup_seconds=time.perf_counter()-load
    # Carry inherited generator, delay calibration and absolute phase; do not
    # claim the new LM hidden states themselves inherit the old 463M lifetime.
    st=ps.runtime
    clock=int(st["clock"])
    age=st["age"].reshape(6,2).float().clone()
    avg=st["avg"].reshape(6).float().clone().clamp_min(1e-6)
    gh=st["h"].reshape(48).float().clone()
    x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
    xx=x.clone()
    zero=torch.zeros(16)
    hist=[[zero.clone() for _ in range(33)] for r in rings]
    old=[message(r) for r in rings]
    edges=torch.zeros(6,6,dtype=torch.long)
    actual=[0]*6; readouts=[]; timings=[]; causal=[]; checked=set()
    relative=a.arm!="fixed_gain"
    connected=a.arm!="isolated"
    sched=schedule(a.arm,a.ticks_per_token*a.tokens)
    assert a.tokens>=2
    continuation="";emissions=[];matrix=[];token_index=0;finished="running"
    offsets=[0,7,21,35] if a.ticks_per_token==35 else [0,7,21,35,70,105]
    # Tick-zero and actual terminal-cache equivalence on this fixed prefix.
    base,baseline=observe(rings);base.update(tick=0,offset=0,token_index=0,layer_calls=0);readouts.append(base)
    cache_checks=[]
    for k,r in enumerate(rings):
        g=ps.weights["gates"][clock%105,k,0,0].float()
        t0=time.perf_counter();v=contribution(r,[zero]*3,xx,x,g,relative,True);cached=time.perf_counter()-t0
        t0=time.perf_counter();w=contribution(r,[zero]*3,xx,x,g,relative,False);dense=time.perf_counter()-t0
        cache_checks.append(dict(model=r.name,cached_seconds=cached,dense_seconds=dense,
                                 relative_state_error=float(rms(v-w)/r.scale)))
    start=time.perf_counter();layer_seconds=0.;counterfactual_calls=0;done=0;feedback=[]
    probe_seconds=0.;probe_count=0
    def measure(tick,offset,index):
        nonlocal probe_seconds,probe_count
        t0=time.perf_counter();numeric_snapshot(rings,probes,tick,offset,index)
        probe_seconds+=time.perf_counter()-t0;probe_count+=1
    measure(0,0,0)
    def report():
        return dict(arm=a.arm,shard=a.shard,prompt=prompt,periods=PERIODS,source_clock=clock,
                    native_ticks=done,layer_calls=sum(actual),per_region_calls=actual,
                    tokens_requested=a.tokens,ticks_per_token=a.ticks_per_token,emitted_tokens=len(emissions),output=continuation,finish_reason=finished,emissions=emissions,matrix=matrix,
                    scheduled_calls=sum(len(s) for s in sched[:done]),counterfactual_layer_calls=counterfactual_calls,
                    setup_seconds=setup_seconds,seconds=time.perf_counter()-start,layer_seconds=layer_seconds,
                    probe_seconds=probe_seconds,probe_count=probe_count,
                    actual_calls_per_second=sum(actual)/max(time.perf_counter()-start,1e-9),
                    communication_edges=edges.tolist(),cache_checks=cache_checks,
                    readouts=readouts,causal_probes=causal,feedback_rms=feedback,
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    limitations=["ordinary six-region paths only; optional oracle/memory access and blackout disabled",
                        "random fixed heterogeneous ports, semantic alignment not established",
                        "frequency schedule is new, original native kernel used continuous gated updates",
                        "one mutable terminal state per frozen backbone; prior token states frozen",
                        "isolated arm suppresses direct ports and shared LM-state generator feedback",
                        "greedy free generation; approximate common-token pooling; no external verification",
                        "all models use BF16; cache equivalence is measured, not assumed",
                        "numeric probe uses independent fixed answer slots and canonical 10..59 sequences; no termination scored",
                        "numeric score is not unrestricted free answer correctness; prompt alone may solve problem",
                        "state transfer only from current terminal position; no probe feedback into generation"])
    def save():
        result=report()
        tmp=OUT/"report.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(OUT/"report.json")
        print("MATRIX_STATUS",json.dumps({k:v for k,v in result.items() if k not in ("readouts","causal_probes","cache_checks","feedback_rms","matrix","emissions")},allow_nan=False),flush=True)
    save()
    for t,eligible in enumerate(sched):
        if time.perf_counter()-start>=a.wall_cap:
            finished="wall_time";break
        # All computations at this tick see the same pre-tick state/messages.
        pre=[message(r) for r in rings]
        public=torch.stack([summary4(r) for r in rings])
        if not connected:public.zero_()
        if (clock+t)%11==0:
            inp=torch.zeros(37);inp[:10]=x;inp[10:34]=public.reshape(-1)/4;inp[34]=1
            hh=torch.tanh(linear(torch.tanh(linear(inp,"generator.core.0")),"generator.core.2"))
            gh=.5*gh+.5*hh
            xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
            feedback.append(dict(tick=t+1,rms=float(rms(xx-x))))
        nexts={};sender=torch.zeros(6,2)
        activity=torch.zeros(6)
        for k in sorted(eligible):
            r=rings[k]; left=(k-1)%6;right=(k+1)%6
            # Original ordinary router: state and three phase features,
            # optional remote route in addition to two delayed neighbors.
            feat=torch.cat((public[k]/4,torch.tensor([2*((clock+t)%p)/(p-1)-1 for p in (3,5,7)])))
            choice=int((feat@ps.weights["A"][k]+ps.weights["ab"][k])[:4].argmax())
            dl,dr=[int(round(float(v))) for v in age[k]]
            dl=max(0,min(32,dl));dr=max(0,min(32,dr))
            def delayed(j,lag):
                return pre[j] if lag==0 else hist[j][-lag]
            incoming=[delayed(left,dl),delayed(right,dr),pre[(k+choice+1)%6] if choice else zero]
            if connected:
                for j in [left,right]+([(k+choice+1)%6] if choice else []):edges[k,j]+=1
            else:incoming=[zero]*3
            g=ps.weights["gates"][(clock+t)%105,k,0,0].float()
            t0=time.perf_counter()
            nxt=contribution(r,incoming,xx,x,g,relative)
            layer_seconds+=time.perf_counter()-t0
            assert torch.isfinite(nxt).all()
            nexts[k]=nxt
            actual[k]+=1
            activity[k]=rms(nxt-r.s[:,-1:])/r.scale
            if connected and k not in checked and any(float(rms(v))>1e-4 for v in incoming):
                no=contribution(r,[zero]*3,xx,x,g,relative)
                swap=contribution(r,[incoming[1],incoming[0],incoming[2]],xx,x,g,relative)
                counterfactual_calls+=2
                causal.append(dict(tick=t+1,receiver=k,route=choice,delays=[dl,dr],
                    incoming_rms=[float(rms(v)) for v in incoming],
                    state_difference_no_message=float(rms(nxt-no)/r.scale),
                    outgoing_difference_no_message=float(rms(message(r,nxt)-message(r,no))),
                    state_difference_swapped_neighbors=float(rms(nxt-swap)/r.scale)))
                checked.add(k)
            for d,(j,lag) in enumerate(((left,dl),(right,dr))):
                lag2=lag-1 if lag==32 else lag+1
                sender[k,d]=rms(delayed(j,lag)-delayed(j,lag2))
        # Commit together, including states held between scheduled computations.
        for k,nxt in nexts.items():rings[k].s[:,-1:]=nxt
        avg=.99*avg+.01*activity
        for k in eligible:
            norm=activity[k]/(avg[k]+1e-6)
            for d,j in enumerate(((k-1)%6,(k+1)%6)):
                v=sender[k,d]/(avg[j]+1e-6)
                age[k,d]=(age[k,d]+(v-norm)/(v+norm+1e-6)).clamp(0,32)
        for k in range(6):
            hist[k].append(pre[k].clone());hist[k]=hist[k][-33:]
        done=t+1
        offset=(t%a.ticks_per_token)+1
        if offset in offsets[1:]:
            row,_=observe(rings,baseline)
            row.update(tick=done,offset=offset,token_index=token_index,layer_calls=sum(actual))
            readouts.append(row)
            # Dense first interval, then sparse checkpoints across ordinary expression.
            if token_index==0 or (offset==a.ticks_per_token and token_index in (1,3,7,11,15,19,23)):
                measure(done,offset,token_index)
        if offset==a.ticks_per_token:
            chosen=row["choice"]
            window=readouts[-len(offsets):]
            assert [v["offset"] for v in window]==offsets
            for v in window:
                p=v["pooled_candidates"]
                already=sum(prob for k,prob in p.items() if k.strip().lower()=="already")
                rec=dict(token_index=token_index,offset=v["offset"],absolute_tick=v["tick"],
                    winner=v["choice"],winner_score=v["score"],emitted_candidate=chosen,
                    emitted_score=p.get(chosen,0.),emitted_rank=next((j+1 for j,(k,_) in enumerate(sorted(p.items(),key=lambda q:(-q[1],q[0]))) if k==chosen),None),
                    already_score=already,already_per_model=[sum(prob for k,prob in mp.items() if k.strip().lower()=="already") for mp in v["model_candidates"]],
                    emitted_per_model=[mp.get(chosen,0.) for mp in v["model_candidates"]],
                    model_top=[m["top"][0] for m in v["models"]],pooled_top=v["top"],
                    entropy=[m["entropy"] for m in v["models"]])
                matrix.append(rec)
            emissions.append(dict(index=token_index,token=chosen,score=row["score"],tick=done))
            print("TOKEN_MATRIX_ROW",json.dumps(dict(index=token_index,token=chosen,observations=matrix[-len(offsets):]),allow_nan=False),flush=True)
            if chosen==EOS:finished="eos";save();break
            continuation+=chosen
            token_index+=1
            if token_index==a.tokens:finished="length";save();break
            for r in rings:rebind_one(r,continuation)
            x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
            xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
            base,baseline=observe(rings)
            base.update(tick=done,offset=0,token_index=token_index,layer_calls=sum(actual))
            readouts.append(base);save()
    save()
    import csv
    with (OUT/"token_matrix.csv").open("w",newline="") as f:
        fields=["token_index","offset","absolute_tick","winner","winner_score","emitted_candidate","emitted_score","emitted_rank","already_score","already_per_model","emitted_per_model","model_top","pooled_top","entropy"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for rec in matrix:writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in rec.items()})
    torch.save(dict(states=[r.s for r in rings],messages=[message(r) for r in rings],generator=gh,age=age,avg=avg,
                    ticks=done,source_clock=clock,model_names=ps.MODELS),OUT/"final.pt")
    print("ANSWER_RESULT",json.dumps({k:v for k,v in report().items() if k not in ("readouts","matrix","causal_probes","feedback_rms")},allow_nan=False),flush=True)
if __name__=="__main__":main()
