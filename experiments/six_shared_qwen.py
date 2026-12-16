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
from standard_math import grade, SUFFIX
# Candidates defined independently of the live trajectory. Gold only labels
# results; no candidate text, scores or diagnostic caches enter generation.
TASKS=[
    dict(prompt="Find the range of (arccos x)^2 + (arcsin x)^2. Explain your reasoning.",
         cue="\nThe exact range, using pi for the mathematical constant, is:",
         candidates=[f"[pi^2/{a}, {b}*pi^2/{c}]" for a in (4,8,16) for b,c in ((1,4),(1,2),(5,4),(9,4))],
         gold="[pi^2/8, 5*pi^2/4]"),
    dict(prompt="Evaluate the definite integral of 7*x from x=0 to x=pi/3. Give an exact answer and explain your reasoning.",
         cue="\nThe exact value, using pi for the mathematical constant, is:",
         candidates=[f"{a}*pi^2/{b}" for a in (5,7,11) for b in (3,9,18,36)],
         gold="7*pi^2/18"),
    dict(prompt="A circular sector has radius 5 and central angle 7*pi/12 radians. Find its exact area and explain your reasoning.",
         cue="\nThe exact area, using pi for the mathematical constant, is:",
         candidates=[f"{a}*pi/{b}" for a in (35,175,245) for b in (12,24,48,72)],
         gold="175*pi/24")
]
FRAGMENTS=[
    ["[","pi","^","2","/","8",",","5","4","]"],
    ["7","pi","^","2","/","18"],
    ["175","pi","/","24"]
]
ALIASES={"pi":["pi","π","\\pi"],"^":["^","**"],"/":["/","\\frac"]}
ACTIVE_FRAGMENTS=[]
SIGNATURE=["already","early","relationships","relationship","possess","detection","pieces","theirs"]
CONTROLS=["proof","faith","general","level","cultures","mice","solid","abruptly","distance","between",
          "area","radius","angle","integral","range","sector","value","answer",
          "later","before","objects","association","retain","recognition","parts","yours",
          "garden","window","music","forest","paper","stone","river","table"]
def lexical_ids(r):
    ids={}
    for w in SIGNATURE+CONTROLS:
        v=set()
        for form in (w,w.capitalize()):
            for sep in (""," ","\n"):
                z=r.tok.encode(sep+form,add_special_tokens=False)
                if len(z)==1 and r.tok.decode(z,clean_up_tokenization_spaces=False).strip().lower()==w:
                    v.add(z[0])
        ids[w]=sorted(v)
    return ids
def lexical_read(r,z):
    if not hasattr(r,"signature_ids"):r.signature_ids=lexical_ids(r)
    z=z.float().reshape(-1);p=z.softmax(-1)
    return {w:(float(p[ids].sum()) if ids else None) for w,ids in r.signature_ids.items()}
RAW=[]
def raw_components(r,z):
    # Unconditioned next-token evidence in the live expression context.
    # A fragment with no exact one-token spelling is unavailable, not zero.
    if not hasattr(r,"fragment_ids"):
        r.fragment_ids={}
        for part in ACTIVE_FRAGMENTS:
            ids=set()
            for word in ALIASES.get(part,[part]):
                for sep in (""," ","\n"):
                    ss=sep+word
                    v=r.tok.encode(ss,add_special_tokens=False)
                    if len(v)==1 and r.tok.decode(v,clean_up_tokenization_spaces=False).strip()==word:
                        ids.add(v[0])
            r.fragment_ids[part]=sorted(ids)
    z=z.float().reshape(-1);p=z.softmax(-1);out={}
    for part,ids in r.fragment_ids.items():
        if not ids:
            out[part]=None;continue
        j=max(ids,key=lambda i:float(z[i]))
        out[part]=dict(p=float(p[ids].sum()),best_p=float(p[j]),rank=1+int((z>z[j]).sum()),
                       spelling=r.tok.decode([j],clean_up_tokenization_spaces=False))
    return out
def decoded_cuts(r,path):
    # Exact ASCII continuation offsets; no guessed alignment across tokenizers.
    text=r.tok.decode(path,clean_up_tokenization_spaces=False).strip()
    cuts=[0]
    for j in range(1,len(path)+1):
        v=r.tok.decode(path[:j],clean_up_tokenization_spaces=False).lstrip()
        if not text.startswith(v):return text,None
        cuts.append(len(v))
    return text,cuts if cuts[-1]==len(text) else None
def distributed_scores(probes,evaluations,task):
    # Partition at shared tokenizer boundaries; each block is assigned to
    # exactly one region. Evaluate ALL candidate expressions with same rule.
    out=[]
    for ci,candidate in enumerate(task["candidates"]):
        cuts=[]
        for pr in probes:
            text,b=decoded_cuts(pr.r,pr.paths[ci])
            if text!=candidate or b is None:break
            cuts.append(b)
        if len(cuts)!=len(probes):continue
        common=sorted(set.intersection(*[set(x) for x in cuts]))
        blocks=[];composite=0.;base_composite=0.
        for a,b in zip(common,common[1:]):
            cur=[];base=[]
            for k,pr in enumerate(probes):
                # Include any leading whitespace token in first block.
                i=0 if a==0 else cuts[k].index(a)
                j=max(j for j,v in enumerate(cuts[k]) if v==b)
                cur.append(sum(evaluations[k]["token_logs"][ci][i:j]))
                base.append(sum(pr.baseline["token_logs"][ci][i:j]))
            winner=max(range(6),key=lambda k:cur[k]);winner0=max(range(6),key=lambda k:base[k])
            composite+=cur[winner];base_composite+=base[winner0]
            blocks.append(dict(fragment=candidate[a:b],region=winner,baseline_region=winner0,
                               logp=cur,baseline_logp=base))
        best=max(ev["logs"][ci] for ev in evaluations)
        best0=max(pr.baseline["logs"][ci] for pr in probes)
        out.append(dict(candidate=candidate,logp=composite,baseline_logp=base_composite,
                         best_single_logp=best,baseline_best_single_logp=best0,
                         complement_gain=composite-best,baseline_complement_gain=base_composite-best0,
                         distinct_regions=len({b["region"] for b in blocks}),blocks=blocks))
    return out
class SymbolicProbe:
    """Batched canonical sequence likelihoods with a private immutable cache.
    Transfer current terminal difference only into the first answer slot.
    Score later candidate tokens autoregressively with teacher forcing.
    """
    def __init__(self,r,task):
        self.r=r
        self.candidates=task["candidates"]
        base=r.prefix+task["cue"]
        self.base_ids=r.tok.encode(base,add_special_tokens=False)
        for sep in (" ","\n",""):
            allids=[r.tok.encode(base+sep+c,add_special_tokens=False) for c in self.candidates]
            if all(ids[:len(self.base_ids)]==self.base_ids and len(ids)>len(self.base_ids) for ids in allids):
                self.paths=[ids[len(self.base_ids):] for ids in allids]
                if len({tuple(p) for p in self.paths})==len(self.paths):break
        else:raise ValueError(("unstable candidate tokenization",r.name))
        self.sep=sep;self.start=len(self.base_ids)-1
        self.maxlen=max(map(len,self.paths))
        # Each row includes a candidate's entire prefix excluding its last token.
        # Future right padding cannot affect earlier positions in causal attention.
        pad=r.tok.eos_token_id
        if pad is None:pad=0
        ids=torch.tensor([self.base_ids+p[:-1]+[pad]*(self.maxlen-len(p)) for p in self.paths])
        saved={}
        def stop(mod,args,kw):
            saved["h"]=(args[0] if args else kw["hidden_states"]).detach()
            raise acc.Boundary()
        hook=r.layer.register_forward_pre_hook(stop,with_kwargs=True)
        try:
            try:r._core(input_ids=ids,use_cache=False)
            except acc.Boundary:pass
        finally:hook.remove()
        assert "h" in saved
        self.h=saved["h"][:,self.start:].float()
        self.cache=DynamicCache()
        h=saved["h"][:,:self.start]
        for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,0,self.cache)
        self.mask=torch.arange(self.maxlen)[None,:]<torch.tensor([len(p) for p in self.paths])[:,None]
        self.target=torch.tensor([p+[0]*(self.maxlen-len(p)) for p in self.paths])
        self.baseline=self.evaluate(torch.zeros_like(r.s[:,-1:]))
    def evaluate(self,state):
        r=self.r
        h=self.h.clone()
        h[:,:1]+=.05*state
        try:
            for b in r._core.layers[r._idx:]:h=acc.block(r,b,h,self.start,self.cache)
            v=r.norm(h.to(next(r.norm.parameters()).dtype))
            # Process the vocabulary head in position slices to cap memory.
            lp=[];greedy=[]
            for j in range(self.maxlen):
                z=r.head(v[:,j:j+1]).float().squeeze(1)
                assert torch.isfinite(z).all()
                lp.append(z.gather(1,self.target[:,j:j+1]).squeeze(1)-z.logsumexp(-1))
                greedy.append(z.argmax(-1)==self.target[:,j])
            L=torch.stack(lp,1)
            logs=(L*self.mask).sum(1).tolist()
            G=(torch.stack(greedy,1)|~self.mask).all(1).tolist()
            return dict(logs=logs,greedy=G,token_logs=[L[i,:len(p)].tolist() for i,p in enumerate(self.paths)])
        finally:acc.crop(self.cache,self.start)
def symbolic_snapshot(rings,probes,task,tick,offset,index,expression):
    gold=task["candidates"].index(task["gold"]);rows=[];evaluations=[]
    for k,(r,pr) in enumerate(zip(rings,probes)):
        ev=pr.evaluate(r.s[:,-1:].clone());b=pr.baseline;evaluations.append(ev)
        order=sorted(range(len(ev["logs"])),key=lambda i:-ev["logs"][i])
        border=sorted(range(len(b["logs"])),key=lambda i:-b["logs"][i])
        rows.append(dict(region=k,model=r.name,p=math.exp(ev["logs"][gold]),
                         baseline_p=math.exp(b["logs"][gold]),
                         logp_gain=ev["logs"][gold]-b["logs"][gold],
                         rank=order.index(gold)+1,baseline_rank=border.index(gold)+1,
                         winner=task["candidates"][order[0]],baseline_winner=task["candidates"][border[0]],
                         greedy_prefix=ev["greedy"][gold],baseline_greedy_prefix=b["greedy"][gold],
                         candidate_token_count=len(pr.paths[gold]),
                         candidates={c:math.exp(v) for c,v in zip(task["candidates"],ev["logs"])},
                         baseline_candidates={c:math.exp(v) for c,v in zip(task["candidates"],b["logs"])}))
    p={c:sum(r["candidates"][c] for r in rows)/6 for c in task["candidates"]}
    p0={c:sum(r["baseline_candidates"][c] for r in rows)/6 for c in task["candidates"]}
    order=sorted(p,key=lambda c:-p[c]);order0=sorted(p0,key=lambda c:-p0[c])
    rec=dict(tick=tick,offset=offset,token_index=index,expression=expression,gold=task["gold"],
             pooled_p=p[task["gold"]],baseline_p=p0[task["gold"]],
             pooled_rank=order.index(task["gold"])+1,baseline_rank=order0.index(task["gold"])+1,
             pooled_winner=order[0],baseline_winner=order0[0],models=rows)
    d=distributed_scores(probes,evaluations,task)
    if len(d)==len(task["candidates"]):
        target=next(x for x in d if x["candidate"]==task["gold"])
        order=sorted(d,key=lambda x:-x["logp"]);order0=sorted(d,key=lambda x:-x["baseline_logp"])
        summary=dict(rank=1+order.index(target),baseline_rank=1+order0.index(target),
                     winner=order[0]["candidate"],baseline_winner=order0[0]["candidate"],
                     logp=target["logp"],baseline_logp=target["baseline_logp"],
                     complement_gain=target["complement_gain"],baseline_complement_gain=target["baseline_complement_gain"],
                     distinct_regions=target["distinct_regions"],
                     blocks=[dict(fragment=b["fragment"],region=b["region"],baseline_region=b["baseline_region"],
                                  p=math.exp(b["logp"][b["region"]])) for b in target["blocks"]])
    else:summary=dict(unavailable="tokenizer alignment failed",aligned_candidates=len(d))
    rec["distributed"]=summary
    with (OUT/"distributed_probe.jsonl").open("a") as f:f.write(json.dumps(dict(tick=tick,token_index=index,candidates=d,summary=summary),allow_nan=False)+"\n")
    with (OUT/"symbolic_probe.jsonl").open("a") as f:f.write(json.dumps(rec,allow_nan=False)+"\n")
    print("PI_PROBE",json.dumps(dict(**{k:v for k,v in rec.items() if k!="models"},
          models=[{k:v for k,v in row.items() if k not in ("candidates","baseline_candidates")} for row in rows]),allow_nan=False),flush=True)
    return rec


PERIODS = [3,5,7,3,5,7]
OUT = Path("message_signature_results")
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
    pool={}; ac={}; pscores=[]; probs=[]; per_model=[]; raw=[]; lexical=[]
    for r in rings:
        z=acc.cached_read(r,r.h0+.05*r.s)
        assert torch.isfinite(z).all()
        raw.append(raw_components(r,z));lexical.append(lexical_read(r,z))
        p=z.softmax(-1).squeeze(0)
        probs.append(p)
        v,ix=p.topk(8)
        pscores.append(dict(model=r.name,top=[[r.tok.decode([int(j)]),float(i)] for i,j in zip(v,ix)],
                            entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
                            state_rms_over_anchor=float(rms(r.s[:,-1:])/r.scale),
                            tv_from_tick0=None if baseline is None else float((p-baseline[len(probs)-1]).abs().sum()/2)))
        add_evidence(pool,r,z,1/6,FILTER_TOKENIZER,ac)
        mp={};add_evidence(mp,r,z,1.,FILTER_TOKENIZER,ac);per_model.append(mp)
    choice,score,margin,top=pick(pool)
    return dict(choice=choice,score=score,margin=margin,top=top,models=pscores,pooled_candidates=pool,model_candidates=per_model,raw_components=raw,lexical=lexical),probs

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
    pa.add_argument("--arm",choices=["rhythmic","slow","adaptive","adaptive_leak","static"],required=True)
    pa.add_argument("--shard",type=int,required=True)
    pa.add_argument("--ticks-per-token",type=int,choices=[35,105],default=105)
    pa.add_argument("--tokens",type=int,default=24)
    pa.add_argument("--wall-cap",type=float,default=180)
    pa.add_argument("--start",choices=["replay","resume"],required=True)
    pa.add_argument("--message",choices=["intact","zero","negate","rotate"],required=True)
    pa.add_argument("--context",choices=["fixed","free"],required=True)
    pa.add_argument("--intervene-after",type=int,default=420)
    pa.add_argument("--output",required=True)
    pa.add_argument("--manifest",required=True)
    pa.add_argument("--dataset",choices=["math500","gsm8k"],required=True)
    pa.add_argument("--owner",choices=["pooled","r1","r6","span16"],required=True)
    a=pa.parse_args()
    global OUT
    OUT=Path(a.output);OUT.mkdir(parents=True,exist_ok=True)
    assert a.start=="replay" and a.arm in ("rhythmic","slow","adaptive","adaptive_leak","static") and a.ticks_per_token==105 and a.context=="free"
    torch.set_num_threads(2)
    global ACTIVE_FRAGMENTS
    root=Path(a.manifest);manifest=json.loads((root/"manifest.json").read_text())
    p=root/(a.dataset+".jsonl")
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[a.dataset]["sha256"]
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    assert len(rows)==manifest[a.dataset]["count"]
    order=list(range(len(rows)));random.Random(20261215).shuffle(order)
    case_index=order[a.shard];case=rows[case_index]
    prompt=case["problem"]+SUFFIX
    task={"gold":case["gold"],"candidates":[]};ACTIVE_FRAGMENTS=["pi","^","/"]
    load=time.perf_counter()
    # Keep the original lexical filter without loading the other backbone.
    from transformers import AutoTokenizer
    global FILTER_TOKENIZER
    FILTER_TOKENIZER=AutoTokenizer.from_pretrained(ps.MODELS[3])
    assert ps.MODELS[0]=="Qwen/Qwen3-0.6B"
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001+k) for k in range(6)]
    for k,r in enumerate(rings):
        r.index=k;bind_one(r,prompt)
    assert len({id(r.model) for r in rings})==1
    assert len({r.s.data_ptr() for r in rings})==6
    assert len({id(r._prefix_cache) for r in rings})==6
    assert all(torch.equal(r.ids,rings[0].ids) for r in rings)
    identity=dict(models=[r.name for r in rings],shared_weights=True,states=6,
                  revision=getattr(ps.model.config,'_commit_hash',None),
                  filter_model=ps.MODELS[3],message=a.message,adapter=ps.adapter_sha)
    print("SIX_QWEN_READY",json.dumps(identity),flush=True)
    probes=[] # Symbolic analysis deferred to saved snapshots.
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
    original={"emissions":[]} # fresh run; no original answer text enters this test
    prior=None
    origin=0; prior_text=""; original_prefix_match=None
    if a.start=="resume":
        assert int(prior["ticks"])==2520 and prior["model_names"]==ps.MODELS
        assert original["arm"]=="rhythmic" and original["shard"]==2
        origin=int(prior["ticks"]);clock=int(prior["source_clock"])+origin
        prior_text=original["output"]
        before="".join(v["token"] for v in original["emissions"][:-1])
        for k,r in enumerate(rings):
            rebind_one(r,before)
            assert r.s.shape==prior["states"][k].shape,(r.s.shape,prior["states"][k].shape)
            r.s=prior["states"][k].clone()
            for name in ("rec_bank","reference_bank","read_bank"):
                if hasattr(r,name):delattr(r,name)
            rebind_one(r,prior_text)
        age=prior["age"].clone();avg=prior["avg"].clone();gh=prior["generator"].clone()
        x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
        xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
        # Exact delayed history was not saved; approximate with held messages.
        hist=[[m.clone() for _ in range(33)] for m in prior["messages"]]
    old=[message(r) for r in rings]
    edges=torch.zeros(6,6,dtype=torch.long)
    actual=[0]*6; readouts=[]; timings=[]; causal=[]; checked=set()
    relative=a.arm!="fixed_gain"
    connected=a.arm!="static"
    adaptive=a.arm in ("adaptive","adaptive_leak")
    import os
    cap=int(os.environ["PERIOD_CAP"])
    options=[3,5,7,11,17,31,61,127,257,509,1021,2039,4093]
    assert cap in (257,1021,4093)
    ladder=[v for v in options if v<=cap]
    periods=list(PERIODS) if a.arm!="slow" else [61]*6
    due=periods.copy()
    mode=os.environ['RING_MODE']
    order={'original':[0,1,2,3,4,5],'grouped':[0,2,4,1,3,5],'mirror':[0,5,4,3,2,1],'live':list(range(6))}[mode]
    tape=None if mode=='live' else json.loads(Path('experiments/ring_schedule.json').read_text())[a.dataset+str(cap)]
    if tape:assert tape['case']==case['id'] and len(tape['periods'])%3==0
    def neighbor(k,d):
        return order[(order.index(k)+d)%6] if tape and t>=tape['at'] else (k+d)%6
    peak_g=ps.weights["gates"].reshape(105,6).max(dim=0).values
    rhythm_log=[];impact_log=[];impact=[0.0]*6;impact_count=[0]*6
    last_credit_epoch=[-1]*6;last_calls=[0]*6;stable=[0]*6
    sched=range(a.ticks_per_token*a.tokens)
    def local_reference():
        refs=[]
        for r in rings:
            h=r.h0+.05*r.s
            h[:,-1:]=r.h0[:,-1:]
            refs.append(acc.cached_read(r,h).softmax(-1).squeeze(0))
        return refs
    anchor=local_reference() if adaptive else None
    previous=None
    assert a.tokens>=2
    continuation=prior_text;emissions=[];matrix=[];token_index=0;finished="running"
    snapshots=[]
    offsets=[0,7,21,35] if a.ticks_per_token==35 else [0,7,21,35,70,105]
    # Tick-zero and actual terminal-cache equivalence on this fixed prefix.
    base,baseline=observe(rings);base.update(tick=origin,offset=0,token_index=0,layer_calls=0);readouts.append(base)
    def save_raw(row):
        rec=dict(tick=row["tick"],offset=row["offset"],token_index=row["token_index"],winner=row["choice"],regions=row["raw_components"],lexical=row["lexical"],top=[m["top"] for m in row["models"]])
        with (OUT/"raw_component_matrix.jsonl").open("a") as f:f.write(json.dumps(rec,allow_nan=False)+"\n")
        # Native fragment observations retained in artifact.
    save_raw(base)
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
        t0=time.perf_counter()
        snapshots.append(dict(tick=tick,offset=offset,token_index=index,expression=continuation,
                    terminal_states=[r.s[:,-1:].clone() for r in rings]))
        probe_seconds+=time.perf_counter()-t0;probe_count+=1
    measure(origin,0,0)
    def report():
        return dict(identity=identity,period_ladder=ladder,adapter_sha=ps.adapter_sha,arm=a.arm,shard=a.shard,prompt=prompt,periods=PERIODS,source_clock=clock,
                    native_ticks=origin+done,new_ticks=done,start_tick=origin,start_mode=a.start,
                    dataset=a.dataset,expression_owner=a.owner,case_index=case_index,case_id=case["id"],subject=case.get("subject"),level=case.get("level"),dataset_revision=manifest[a.dataset]["revision"],signature=SIGNATURE,controls=CONTROLS,
                    layer_calls=sum(actual),per_region_calls=actual,final_periods=periods,rhythm_log=rhythm_log,impact_log=impact_log,
                    tokens_requested=a.tokens,ticks_per_token=a.ticks_per_token,emitted_tokens=len(emissions),output=continuation,finish_reason=finished,emissions=emissions,matrix=matrix,
                    scheduled_calls=sum(actual),counterfactual_layer_calls=counterfactual_calls,
                    setup_seconds=setup_seconds,seconds=time.perf_counter()-start,layer_seconds=layer_seconds,
                    probe_seconds=probe_seconds,probe_count=probe_count,gold=task["gold"],candidate_count=len(task["candidates"]),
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
                        "symbolic probe transfers only the current terminal difference to a fixed answer cue",
                        "complete canonical candidate likelihood, not normalized multiple-choice probability; termination not scored",
                        "no candidate or diagnostic output fed into live generation",
                        "resume is approximate: old artifact lacks delayed message history and attention caches",
                        "replay begins at zero with free generation; compare exact first 24 emitted tokens",
                        "symbolic answer snapshots saved, not evaluated inside live run"])
    def save():
        result=report()
        tmp=OUT/"report.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(OUT/"report.json")
        print("SCHEDULE",len(emissions),periods,finished,flush=True)
    save()
    for t in sched:
        eligible=set() if a.arm=="static" else {k for k in range(6) if t+1>=due[k]}
        for k in eligible:due[k]=t+1+periods[k]
        if a.arm=="adaptive_leak":
            # Separate recovery arm: inactive terminal difference relaxes.
            for k,r in enumerate(rings):
                if k not in eligible:r.s[:,-1:]*=.995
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
            r=rings[k]; left=neighbor(k,-1);right=neighbor(k,1)
            # Original ordinary router: state and three phase features,
            # optional remote route in addition to two delayed neighbors.
            feat=torch.cat((public[k]/4,torch.tensor([2*((clock+t)%p)/(p-1)-1 for p in (3,5,7)])))
            choice=int((feat@ps.weights["A"][k]+ps.weights["ab"][k])[:4].argmax())
            dl,dr=[int(round(float(v))) for v in age[k]]
            dl=max(0,min(32,dl));dr=max(0,min(32,dr))
            def delayed(j,lag):
                return pre[j] if lag==0 else hist[j][-lag]
            incoming=[delayed(left,dl),delayed(right,dr),pre[neighbor(k,choice+1)] if choice else zero]
            if connected:
                for j in [left,right]+([neighbor(k,choice+1)] if choice else []):edges[k,j]+=1
            else:incoming=[zero]*3
            # Keep native schedule, routing, update count and generator law.
            # Only receiver port content is manipulated, after a common prefix.
            if t>=a.intervene_after:
                if a.message=="zero":incoming=[torch.zeros_like(m) for m in incoming]
                elif a.message=="negate":incoming=[-m for m in incoming]
                elif a.message=="rotate":incoming=[torch.roll(m,shifts=5,dims=-1) for m in incoming]
            g=peak_g[k].float()
            t0=time.perf_counter()
            nxt=contribution(r,incoming,xx,x,g,relative)
            layer_seconds+=time.perf_counter()-t0
            assert torch.isfinite(nxt).all()
            nexts[k]=nxt
            actual[k]+=1
            activity[k]=rms(nxt-r.s[:,-1:])/r.scale
            if connected and last_credit_epoch[k]!=t//105:
                # Sample one real directed edge; causal response, not correctness.
                port=(t//105+k)%2
                src=(left,right)[port]
                removed=list(incoming);removed[port]=zero
                alt=contribution(r,removed,xx,x,g,relative)
                counterfactual_calls+=1
                effect=float(rms(nxt-alt)/r.scale)
                impact[src]=.8*impact[src]+.2*effect
                impact_count[src]+=1
                last_credit_epoch[k]=t//105
                impact_log.append(dict(tick=t+1,sender=src,receiver=k,effect=effect,period=periods[src]))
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
            for d,j in enumerate((neighbor(k,-1),neighbor(k,1))):
                v=sender[k,d]/(avg[j]+1e-6)
                age[k,d]=(age[k,d]+(v-norm)/(v+norm+1e-6)).clamp(0,32)
        for k in range(6):
            hist[k].append(pre[k].clone());hist[k]=hist[k][-33:]
        done=t+1
        offset=(t%a.ticks_per_token)+1
        if offset in offsets[1:]:
            row,current=observe(rings,baseline)
            if adaptive and offset in (35,70,105):
                for k in range(6):
                    drift=float((current[k]-anchor[k]).abs().sum()/2)
                    novelty=None if previous is None else float((current[k]-previous[k]).abs().sum()/2)
                    updates=actual[k]-last_calls[k]
                    old=periods[k];idx=ladder.index(old)
                    stable[k]=stable[k]+1 if drift<.15 and novelty is not None and novelty<.025 else 0
                    reason="hold"
                    if updates and drift>.35:
                        idx=min(len(ladder)-1,idx+1);reason="excessive_readout_drift"
                    elif updates and stable[k]>=2 and impact[k]<.002:
                        idx=min(len(ladder)-1,idx+1);reason="settled_low_impact"
                    elif drift<.15 and impact[k]>.008 and novelty is not None and novelty>.025:
                        idx=max(0,idx-1);reason="bounded_causal_impact"
                    frame=(t+1)//35-1
                    if tape and frame<len(tape['periods']):
                        assert actual[k]==tape['calls'][frame][k]
                        idx=ladder.index(tape['periods'][frame][k]);reason='replayed'
                    periods[k]=ladder[idx]
                    if old!=periods[k]:
                        last=due[k]-old
                        due[k]=max(t+2,last+periods[k])
                        stable[k]=0
                    rhythm_log.append(dict(tick=t+1,token=token_index,region=k,period=periods[k],
                        previous_period=old,drift=drift,novelty=novelty,causal_credit=impact[k],
                        samples=impact_count[k],updates=updates,reason=reason))
                    last_calls[k]=actual[k]
                previous=current
            row.update(tick=origin+done,offset=offset,token_index=token_index,layer_calls=sum(actual))
            readouts.append(row);save_raw(row)
            if offset==a.ticks_per_token and (token_index<24 or (token_index+1)%8==0):
                measure(origin+done,offset,token_index)
        if offset==a.ticks_per_token:
            owner=None if a.owner=="pooled" else (0 if a.owner=="r1" else (5 if a.owner=="r6" else (token_index//16)%6))
            chosen,chosen_score=(row["choice"],row["score"]) if owner is None else pick(row["model_candidates"][owner])[:2]
            # Only ownership of the output changes; recurrent computation, context
            # binding, and the existing common-token filter remain identical.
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
            emissions.append(dict(index=token_index,token=chosen,score=chosen_score,owner=owner,tick=origin+done,pooled_alternative=row["choice"]))
            if original["emissions"] and a.start=="replay" and token_index==23:
                original_prefix_match=sum(x["token"]==y["token"] for x,y in zip(emissions,original["emissions"]))
                print("REPLAY_MATCH",original_prefix_match,flush=True)

            if chosen==EOS and a.context=="free":finished="eos";save();break
            if a.context=="free":continuation+=chosen
            token_index+=1
            if token_index==a.tokens:finished="length";save();break
            if a.context=="free":
                for r in rings:rebind_one(r,continuation)
            x=torch.tanh((rings[0].h0[0,-1]@ps.P)/rings[0].scale)
            xx=(x+.5*torch.tanh(linear(gh,"generator.x"))).clamp(-1,1)
            base,baseline=observe(rings)
            if adaptive:anchor=local_reference();previous=baseline
            base.update(tick=origin+done,offset=0,token_index=token_index,layer_calls=sum(actual))
            readouts.append(base);save_raw(base)
            assert len({r.s.data_ptr() for r in rings})==6
            if token_index%64==0:save()
    save()
    import csv
    with (OUT/"token_matrix.csv").open("w",newline="") as f:
        fields=["token_index","offset","absolute_tick","winner","winner_score","emitted_candidate","emitted_score","emitted_rank","already_score","already_per_model","emitted_per_model","model_top","pooled_top","entropy"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for rec in matrix:writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in rec.items()})
    torch.save(dict(states=[r.s for r in rings],messages=[message(r) for r in rings],generator=gh,age=age,avg=avg,
                    ticks=origin+done,source_clock=clock-origin,model_names=identity["models"],
                    history=torch.stack([torch.stack(h) for h in hist]),periods=periods,next_due=due,credit=impact,expression=continuation,
                    emissions=emissions,terminal_input=x,modulated_input=xx),OUT/"final.pt")
    torch.save(snapshots,OUT/"symbolic_state_snapshots.pt")
    result=report()
    result.update(grade(continuation,case["gold"]))
    result["terminated"]=finished=="eos"
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    result["period_changes"]=sum(v["period"]!=v["previous_period"] for v in rhythm_log)
    result["quiet_observations"]=sum(v["period"]>=127 for v in rhythm_log)
    result["causal_samples"]=impact_count
    result["final_causal_credit"]=impact
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    import collections
    def summarize(n):
        logs=[v for v in rhythm_log if v['tick']<=n*105]
        records=[logs[i::6] for i in range(6)]
        assert all(len(x)==3*n for x in records)
        return dict(n=n,final=[r[-1]['period'] for r in records],
            hits=[next((x['tick'] for x in r if x['period']==cap),None) for r in records],
            simultaneous=sum(all(x['period']==cap for x in logs[i:i+6]) for i in range(0,len(logs),6)),
            cap_samples=sum(v['period']==cap for v in logs),total=len(logs),
            up_blocked=sum(v['previous_period']==cap and v['reason'] in ('excessive_readout_drift','settled_low_impact') for v in logs),
            moves=dict(collections.Counter(v['reason'] for v in logs if v['period']!=v['previous_period'])),
            calls=sum(v['updates'] for v in logs))
    brief={k:result[k] for k in ('dataset','case_id','arm','shard','period_ladder','correct','finish_reason','emitted_tokens','native_ticks','final_periods','layer_calls','adapter_sha','seconds','output','gold')}
    frames=[[x['period'] for x in rhythm_log[j:j+6]] for j in range(0,len(rhythm_log),6)]
    alt=[i for i,p in enumerate(frames) if all((p[k]==cap)!=(p[k-1]==cap) for k in range(6))]
    rank=sum(max(p[::2])<min(p[1::2]) or min(p[::2])>max(p[1::2]) for p in frames)
    brief.update(identity=identity,mode=mode,order=order,intervene=tape['at'] if tape else None,matched_ticks=min(done,len(tape['periods'])*35) if tape else 0,
        frames=len(frames),alternating=len(alt),rank_split=rank,three_at_cap=sum(p.count(cap)==3 for p in frames),
        first_alt=(min(alt)+1)*35 if alt else None,per_region=actual,
        emitted_sha=[hashlib.sha256(v['token'].encode()).hexdigest()[:16] for v in emissions])
    brief['windows']=[summarize(n) for n in sorted({8,32,64,96,128,256,512,len(emissions)}) if 0<n<=len(emissions)]
    (OUT/'summary.json').write_text(json.dumps(brief,indent=2))
    import collections
    votes=[]
    for rec in matrix:
        tops=[str(v[0]).strip() for v in rec["model_top"] if v]
        votes.append(max(collections.Counter(tops).values(),default=0)/6)
    completed=[v for v in matrix if v["offset"]==105]
    brief.update(owner_tokens=dict(collections.Counter(str(v["owner"]) for v in emissions)),
        mean_model_top_agreement=sum(votes)/max(1,len(votes)),
        mean_selected_candidate_model_support=sum(sum(float(q)>0 for q in v["emitted_per_model"]) for v in completed)/max(1,len(completed)))
    print("PERIOD_RESULT",json.dumps(brief),flush=True)
if __name__=="__main__":main()

