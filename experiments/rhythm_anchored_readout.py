"""Anchored tick readout with a bounded working state.

Earlier accelerated runs emitted an equal-weight string pool of six backbones and let
the regional state grow to many times the hidden state it is added to. Their zero-tick
control was already wrong on both mathematical problems. This file changes the readout
and the state rule, one change per arm, and leaves the native kernel, the checkpoint,
the routing schedule and every pretrained weight untouched.

  native        transformers greedy generation of the anchor backbone (reference)
  anchor        zero ticks; the anchor alone through the cached WSE path, then compared
                token for token with native on the same case
  uniform       zero ticks; the previous equal-weight six-backbone pool (the old static
                arm's pooling code, here in FP32 and at this file's token budget)
  tick_legacy   routed ticks, previous state rule and 0.05 gain, anchored readout
  tick_bounded  routed ticks, bounded state rule, anchored readout
  tick_free     tick_bounded with the trust region removed (beta fixed at 1)
  tick_solo     tick_bounded with cross-backbone messages zeroed
  gate          engine equivalence against rhythm_wse_accelerator, and anchor == native

Anchored readout. p0 is the anchor's own next-token distribution with zero regional
state. p1 is the mean of its six regional distributions with the tick state injected.
The emitted distribution is q_b proportional to p0^(1-b) p1^b, with the largest b in
[0,1] such that KL(q_b || p0) <= epsilon. b=0 is the anchor exactly. Tokens are the
anchor's own ids, so termination and markup are the anchor's.

Bounded state. With u = rho*g*scale*d/rms(d) and n the region's count of active updates,
s <- s + a_n*(u - s), a_n = (1-lam)/(1-lam^n): the bias-corrected running average of the
layer's normalised steps, read out with gain 1. Every a_n is in (0,1], so s stays a convex
combination of steps and rms(s) <= rho*max|g|*max(scale) at every tick, from the first one.
lam sets how long the state remembers and rho sets how large it is. Messages are then read
in the state's own units, tanh(s.send/(rho*scale)); the previous tanh(s.send/scale) would
see a state ten times smaller than its range and send almost nothing. The previous rule
(s <- lam*s + g*scale*d/rms(d), gain 0.05 at readout, gain 1 inside the recurrence) ties
the two together: it saturates at scale*|g|/(1-lam) = 100*|g|*scale.

Working state is held for the mutable tail position only. Frozen positions already live
in the per-layer caches, so no per-token tensor grows with the sequence.

Gold answers are used only after generation. No training. Frozen positions keep their
acquired state (the terminal-mutable policy of rhythm_wse_accelerator), so this is not
the dense recurrence.
"""
import argparse,copy,hashlib,json,math,random,resource,time,types
from pathlib import Path
import torch

LAM=.99;LEGACY_GAIN=.05;BANKS=("a_rec","a_suf","a_zero")

# ---------------------------------------------------------------- pure readout mathematics
def kl(lq,lp):return float((lq.exp()*(lq-lp)).sum())
def tilt(lp0,lp1,eps,beta_max=1.,iters=40):
    """Largest b<=beta_max with KL(q_b||p0)<=eps, q_b ~ p0^(1-b) p1^b. KL is nondecreasing
    in b (its derivative is b*Var_q[log p1/p0]), so bisection is exact up to 2^-iters."""
    q=lambda b:(lp0+b*(lp1-lp0)).log_softmax(-1)
    full=q(beta_max)
    if eps is None or kl(full,lp0)<=eps:return full,beta_max
    lo,hi=0.,beta_max
    for _ in range(iters):
        mid=(lo+hi)/2
        if kl(q(mid),lp0)<=eps:lo=mid
        else:hi=mid
    return q(lo),lo
def penalize(z,seen,penalty):
    """transformers RepetitionPenaltyLogitsProcessor, on raw logits."""
    if penalty==1. or seen.numel()==0:return z
    z=z.clone();v=z[...,seen];z[...,seen]=torch.where(v<0,v*penalty,v/penalty);return z
def regional_log_mean(z):return z.log_softmax(-1).logsumexp(0)-math.log(z.shape[0])
def loop_onset(ids,max_period=64,repeats=3):
    """First index from which some period<=max_period repeats `repeats` times. Reporting only."""
    n=len(ids)
    for i in range(n):
        for p in range(1,max_period+1):
            if i+p*repeats>n:break
            if all(ids[i+j]==ids[i+j+p] for j in range(p*(repeats-1))):return i
    return None
def self_test():
    g=torch.Generator().manual_seed(7)
    for _ in range(200):
        lp0=(torch.randn(500,generator=g)*3).log_softmax(-1);lp1=(torch.randn(500,generator=g)*3).log_softmax(-1)
        eps=float(torch.rand((),generator=g))*.5+1e-3
        lq,b=tilt(lp0,lp1,eps);assert kl(lq,lp0)<=eps*(1+1e-4)+1e-7 and 0<=b<=1
        assert torch.equal(tilt(lp0,lp1,eps,beta_max=0.)[0],lp0.log_softmax(-1))
        ks=[kl((lp0+x*(lp1-lp0)).log_softmax(-1),lp0) for x in (0.,.25,.5,.75,1.)]
        assert all(a<=c+1e-6 for a,c in zip(ks,ks[1:])),ks
        p0=lp0.exp();top=p0.topk(2).values
        # Pinsker: TV<=sqrt(eps/2), so the anchor's choice survives when its margin exceeds sqrt(2 eps).
        if float(top[0]-top[1])>math.sqrt(2*eps):assert int(lq.argmax())==int(lp0.argmax())
    assert loop_onset([1,2,3,4,5,6,7,5,6,7,5,6,7])==4 and loop_onset(list(range(40))) is None
    z=torch.tensor([[2.,-2.,1.]]);assert torch.allclose(penalize(z,torch.tensor([0,1]),2.),torch.tensor([[1.,-4.,1.]]))
    print("SELF_TEST",json.dumps(dict(tilt_cases=200,ok=True)),flush=True)

# ---------------------------------------------------------------- tail-state engine
block=crop=Boundary=decoder=DynamicCache=None
def load_engine():
    """Bound late so the readout mathematics above can be checked without the kernel."""
    global block,crop,Boundary,decoder,DynamicCache
    from transformers import DynamicCache as D
    from rhythm_wse_accelerator import block as b,crop as c,Boundary as B
    from rhythm_persistent_tick_session import decoder as d
    block,crop,Boundary,decoder,DynamicCache=b,c,B,d,D
def banks(r):
    out=[("a_rec",[r.layer],1.)]
    if r.a_anchor:
        suffix=list(r._core.layers[r._idx:])
        out+=[("a_suf",suffix,r.a_gain),("a_zero",suffix,None)]
    return out
def fill(r):
    """Move every frozen position into the caches, then keep only the mutable tail."""
    T=r.a_T
    for name,layers,gain in banks(r):
        cache,n=getattr(r,name)
        if n<T-1:
            lo=n-r.a_off;assert lo>=0
            h=r.h0[:,lo:-1] if gain is None else r.h0[:,lo:-1]+gain*r.s[:,lo:-1]
            for b in layers:h=block(r,b,h,n,cache)
            setattr(r,name,(cache,T-1))
    r.h0=r.h0[:,-1:].contiguous();r.s=r.s[:,-1:].contiguous();r.a_off=T-1
def bind(r,ids,carry):
    """ids: 1xT. Same policy as rhythm_wse_accelerator.shared_bind: states are kept on the
    common token prefix and the terminal state is copied to every new position."""
    core,head=decoder(r)
    if getattr(r,"a_ids",None) is None:
        r.a_ids=None;r.a_cache=DynamicCache();r._core=core;r.head=head;r.norm=core.norm
        r._idx=next(i for i,b in enumerate(core.layers) if b is r.layer)
        r.a_ms=torch.zeros(0);r.a_off=0;r.a_rec=(DynamicCache(),0);r.a_n=torch.zeros(6);r.a_smax=0.
        if r.a_anchor:r.a_suf=(DynamicCache(),0);r.a_zero=(DynamicCache(),0)
    T=ids.shape[1];old=r.a_ids;common=0
    if old is not None:
        n=min(old.shape[1],T);diff=(old[0,:n]!=ids[0,:n]).nonzero()
        common=int(diff[0]) if len(diff) else n
    common=min(common,T-1)  # the tail position is always recomputed
    crop(r.a_cache,common);got={}
    def stop(mod,args,kw):
        got["h"]=(args[0] if args else kw["hidden_states"]).detach();raise Boundary()
    hook=r.layer.register_forward_pre_hook(stop,with_kwargs=True)
    try:
        try:core(input_ids=ids[:,common:],attention_mask=torch.ones_like(ids),past_key_values=r.a_cache,use_cache=True,cache_position=torch.arange(common,T))
        except Boundary:pass
    finally:hook.remove()
    hn=got["h"].float();assert hn.shape[1]==T-common
    term=r.s[:,-1:].clone() if (carry and old is not None) else torch.zeros(6,1,hn.shape[-1])
    keep=max(0,common-r.a_off) if old is not None else 0
    new=term.expand(-1,T-common,-1)
    r.h0=torch.cat((r.h0[:,:keep],hn),1) if keep else hn
    r.s=torch.cat((r.s[:,:keep],new),1) if keep else new.clone()
    if not keep:r.a_off=common
    r.a_ms=torch.cat((r.a_ms[:common],hn.square().mean(-1)[0]))
    r.scale=r.a_ms.mean().sqrt().clamp_min(1e-5);r.a_smax=max(r.a_smax,float(r.scale))
    if not carry:r.a_n=torch.zeros(6)
    r.a_ids=ids.clone();r.a_T=T
    for name in BANKS:
        if hasattr(r,name):
            cache,n=getattr(r,name);n=min(n,common,T-1);crop(cache,n);setattr(r,name,(cache,n))
    fill(r)
def tick_update(r,source,active,isolated,g,m):
    public=active&~isolated;s=r.s[:,-1:]
    neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
    neighbor=neighbor*public[:,None,None]
    bridge=(torch.tanh(source/4)@r.bridge)*math.sqrt(r.d/4)*r.scale*.05
    cross=(m@r.recv)*math.sqrt(r.d/16)*r.scale*.05*public[:,None]
    h=r.h0[:,-1:]+s+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
    cache,n=r.a_rec;assert n==r.a_T-1
    d=block(r,r.layer,h,n,cache).float()-h;crop(cache,n)
    d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*r.scale
    step=g[:,None,None]*d
    r.a_n=r.a_n+active.float()
    if r.a_rule=="legacy":new=.99*s+step
    else:
        a=(1-LAM)/(1-LAM**r.a_n.clamp_min(1.))
        new=s+a[:,None,None]*(r.a_rho*step-s)
    r.s=torch.where(active[:,None,None],new,s)
def tail_read(r,name,h):
    cache,n=getattr(r,name);assert n==r.a_T-1
    for b in r._core.layers[r._idx:]:h=block(r,b,h,n,cache)
    crop(cache,n)
    return r.head(r.norm(h))[:,-1,:].float()
def unit_message(r,public):
    # Only the final position is exchanged, as in Ring.message, in units of the state bound.
    return torch.tanh((r.s[:,-1]@r.send)/(r.a_rho*r.scale))*public[:,None]
def state_ratio(r):return float((r.s[:,-1].square().mean(-1).sqrt()/r.scale).max())
def bound_ratio(r):
    """rms(s)/max(scale seen): the quantity the bounded rule keeps <= rho*max|g|."""
    return float(r.s[:,-1].square().mean(-1).sqrt().max())/max(r.a_smax,1e-9)
def natural_step(r):
    """rms(layer(h0)-h0)/scale at the tail with zero state: one layer's own step, for scale."""
    cache,n=r.a_rec;h=r.h0[:,-1:].expand(6,-1,-1)
    d=block(r,r.layer,h,n,cache).float()-h;crop(cache,n)
    return float(d.square().mean().sqrt()/r.scale)
def read_anchor(A,seen,penalty):
    """(log p0, log p1): zero-state anchor and tick-state regional mean, in the anchor's ids."""
    z0=penalize(tail_read(A,"a_zero",A.h0[:,-1:]),seen,penalty)
    z1=penalize(tail_read(A,"a_suf",A.h0[:,-1:]+A.a_gain*A.s[:,-1:]),seen,penalty)
    assert torch.isfinite(z0).all() and torch.isfinite(z1).all()
    return z0[0].log_softmax(-1),regional_log_mean(z1)

# ---------------------------------------------------------------- session wiring
def install(sess,anchor,rule,rho,solo=False,live=None,by_text=False):
    import rhythm_persistent_tick_session as ps
    sess.out="";sess.gen=[];sess.st=copy.deepcopy(ps.runtime);sess.calls=0;sess.selected=[0]*6;sess.edges.fill(0);sess.last=[-1]*6
    sess.history=[[] for _ in sess.rings];sess.emissions=0;sess.readouts=0
    sess.native_seconds=sess.layer_seconds=sess.readout_seconds=sess.bind_seconds=0.
    sess.a_anchor=anchor;sess.a_live=list(range(6)) if live is None else live;sess.a_by_text=by_text
    for k,r in enumerate(sess.rings):
        for a in ("a_ids","a_cache","a_ms","a_n","a_smax","s","h0")+BANKS:r.__dict__.pop(a,None)
        r.__dict__.pop("update",None);r.__dict__.pop("message",None)
        if rule=="bounded":r.message=types.MethodType(unit_message,r)
        r.a_rule=rule;r.a_rho=rho;r.a_gain=LEGACY_GAIN if rule=="legacy" else 1.;r.a_anchor=k==anchor
        r.a_prefix_ids=r.tok(r.prefix,add_special_tokens=False,return_tensors="pt").input_ids
        if solo:r.update=types.MethodType(lambda self,source,active,isolated,g,m:tick_update(self,source,active,isolated,g,torch.zeros_like(m)),r)
        else:r.update=types.MethodType(tick_update,r)
    def rebind(self,carry):
        start=time.perf_counter()
        for k in self.a_live:
            r=self.rings[k]
            if r.a_anchor and not self.a_by_text:ids=torch.cat((r.a_prefix_ids,torch.tensor([self.gen],dtype=torch.long)),1)
            else:ids=r.tok(r.prefix+self.out,add_special_tokens=False,return_tensors="pt").input_ids
            bind(r,ids,carry)
        if len(self.a_live)==6:self.x=torch.tanh((self.rings[0].h0[0,-1]@ps.P)/self.rings[0].scale)
        self.bind_seconds+=time.perf_counter()-start
    sess.rebind=types.MethodType(rebind,sess);sess.rebind(False)
    sess.a_natural=[natural_step(sess.rings[k]) for k in sess.a_live]
    if len(sess.a_live)==6:refresh(sess,-1)
def refresh(sess,tick):
    sess.sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in sess.rings]
    for k,v in enumerate(sess.sent):sess.history[k].append((tick,v.clone()))
def emit(sess,token_id=None,text=None):
    A=sess.rings[sess.a_anchor]
    if text is None:
        sess.gen.append(int(token_id))
        sess.out=A.tok.decode(sess.gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    else:sess.out+=text
    sess.emissions+=1;sess.rebind(True)
    if len(sess.a_live)==6:refresh(sess,sess.ticks-1)

@torch.no_grad()
def generate(sess,arm,budget,ticks,eps,penalty,wall,log):
    A=sess.rings[sess.a_anchor];trace=[];finish="length";started=time.perf_counter();peak=0.
    for i in range(budget):
        if time.perf_counter()-started>=wall:finish="wall_time";break
        t0=time.perf_counter()
        if arm!="anchor":
            sess.advance(ticks);peak=max(peak,max(bound_ratio(r) for r in sess.rings))
        t1=time.perf_counter()
        seen=A.a_ids[0].unique()
        if arm=="anchor":
            lp0=penalize(tail_read(A,"a_zero",A.h0[:,-1:]),seen,penalty)[0].log_softmax(-1);lq,beta,full=lp0,0.,0.
        else:
            lp0,lp1=read_anchor(A,seen,penalty);full=kl(lp1.log_softmax(-1),lp0)
            lq,beta=tilt(lp0,lp1,None if arm=="tick_free" else eps)
        sess.readouts+=1;sess.readout_seconds+=time.perf_counter()-t1
        top=lp0.exp().topk(2);tid=int(lq.argmax());a0=int(top.indices[0])
        rec=dict(step=i,id=tid,token=A.tok.decode([tid]),anchor_id=a0,flip=tid!=a0,beta=beta,kl_unconstrained=full,
                 kl_emitted=kl(lq,lp0),anchor_margin=float(top.values[0]-top.values[1]),
                 state_ratio=max(state_ratio(r) for r in sess.rings) if arm!="anchor" else 0.,
                 native_ticks=sess.ticks,layer_calls=sess.calls,seconds=time.perf_counter()-t0)
        trace.append(rec);log(rec)
        if tid in A.eos:finish="eos";break
        emit(sess,tid)
    return dict(finish_reason=finish,terminated=finish=="eos",trace=trace,peak_state_ratio=peak,seconds=time.perf_counter()-started)

@torch.no_grad()
def generate_uniform(sess,budget,ticks,wall,log):
    """The earlier static arm's code path (tail_fp32): real native ticks, zero regional calls."""
    from rhythm_wse_accelerator import reset,pool
    from rhythm_accelerated_math import static_advance
    reset(sess,"tail_fp32");sess.a_natural=None;trace=[];finish="length";started=time.perf_counter()
    for i in range(budget):
        if time.perf_counter()-started>=wall:finish="wall_time";break
        t0=time.perf_counter();static_advance(sess,ticks);_,m=pool(sess,"tail_fp32")
        rec=dict(step=i,token=m["choice"],margin=m["margin"],native_ticks=sess.ticks,seconds=time.perf_counter()-t0)
        trace.append(rec);log(rec)
        if not sess.emit(m):finish="eos";break
    return dict(finish_reason=finish,terminated=finish=="eos",trace=trace,peak_state_ratio=0.,seconds=time.perf_counter()-started)

@torch.no_grad()
def generate_native(A,budget,penalty,wall):
    ids=A.tok(A.prefix,add_special_tokens=False,return_tensors="pt").input_ids;started=time.perf_counter()
    pad=A.tok.pad_token_id if A.tok.pad_token_id is not None else A.tok.eos_token_id
    out=A.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=budget,max_time=wall,do_sample=False,use_cache=True,repetition_penalty=penalty,pad_token_id=pad)
    gen=out[0,ids.shape[1]:].tolist();done=bool(gen) and gen[-1] in A.eos
    return dict(ids=gen,output=A.tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                finish_reason="eos" if done else ("length" if len(gen)>=budget else "wall_time"),terminated=done,seconds=time.perf_counter()-started)

# ---------------------------------------------------------------- evaluation set
def cases(manifest,shard,shards,gsm,math):
    """Fixed before any run: the first `gsm`/`math` items of the manifest's own seed-0 shuffle.
    Its first four per dataset are the earlier smoke indices and are flagged as seen."""
    root=Path(manifest);m=json.loads((root/"manifest.json").read_text());rows=[]
    for name,count in (("gsm8k",gsm),("math500",math)):
        path=root/(name+".jsonl");assert hashlib.sha256(path.read_bytes()).hexdigest()==m[name]["sha256"]
        data=[json.loads(l) for l in path.read_text().splitlines()]
        order=list(range(len(data)));random.Random(0).shuffle(order)
        assert order[:4]==m[name]["smoke_indices"]
        rows+=[dict(dataset=name,index=i,seen_before=i in m[name]["smoke_indices"],**data[i]) for i in order[:count]]
    return [r for j,r in enumerate(rows) if j%shards==shard]

SYSTEM="Solve the mathematical problem carefully. Explain your reasoning and give the final answer in a boxed expression."
def retarget(sess,prompt,check=False):
    """Point the loaded rings at a new problem. Session builds exactly this prefix itself;
    with check=True that is asserted on the prompt the Session was constructed with."""
    for r in sess.rings:
        prefix=r.tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if check:assert r.prefix==prefix,"prefix differs from rhythm_long_math_lifetime.Session"
        r.prefix=prefix

def gate(sess,anchor,ticks,rho,penalty):
    """1. The tail engine under the legacy rule must reproduce rhythm_wse_accelerator tail_fp32.
       2. The anchor arm must reproduce transformers greedy generation of the anchor."""
    from rhythm_wse_accelerator import reset,pool
    forced=["To"," solve"," this"," problem",","," we"," start"," with"];A=sess.rings[anchor];ref=[];rows=[]
    reset(sess,"tail_fp32")
    for w in forced:
        sess.advance(ticks);zs,_=pool(sess,"tail_fp32");ref.append((zs[anchor].clone(),[float(r.s[:,-1].square().mean().sqrt()) for r in sess.rings]));sess.emit({"choice":w})
    install(sess,anchor,"legacy",rho,by_text=True)
    for i,w in enumerate(forced):
        sess.advance(ticks);z=tail_read(A,"a_suf",A.h0[:,-1:]+A.a_gain*A.s[:,-1:])
        mine=[float(r.s[:,-1].square().mean().sqrt()) for r in sess.rings]
        rows.append(dict(step=i,max_abs=float((z-ref[i][0]).abs().max()),top1_agreement=int((z.argmax(-1)==ref[i][0].argmax(-1)).sum()),
            mean_tv=float((z.softmax(-1)-ref[i][0].softmax(-1)).abs().sum(-1).mean()/2),state_rms_relative_error=max(abs(a-b)/max(b,1e-9) for a,b in zip(mine,ref[i][1]))))
        emit(sess,text=w)
    install(sess,anchor,"bounded",rho,live=[anchor]);a=generate(sess,"anchor",96,ticks,None,penalty,3600,lambda r:None)
    mine=[r["id"] for r in a["trace"]];b=generate_native(A,96,penalty,3600)["ids"]
    n=next((i for i,(x,y) in enumerate(zip(mine,b)) if x!=y),None)
    if n is None and len(mine)!=len(b):n=min(len(mine),len(b))
    return dict(engine_vs_accelerator=rows,anchor_equals_native=n is None,first_divergence=n,
                divergence_margin=None if n is None or n>=len(a["trace"]) else a["trace"][n]["anchor_margin"],compared_tokens=min(len(mine),len(b)))

def main(a):
    self_test();load_engine()
    import rhythm_persistent_tick_session as ps
    from rhythm_long_math_lifetime import Session
    from standard_math import SUFFIX,grade,check
    torch.set_num_threads(2);check()
    out=Path("anchored_results");out.mkdir(exist_ok=True)
    todo=cases(a.manifest,a.shard,a.shards,a.gsm,a.math);report=[]
    gmax=float(ps.weights["gates"].abs().max())
    print("ANCHORED_START",json.dumps(dict(arm=a.arm,shard=a.shard,cases=len(todo),anchor=ps.MODELS[a.anchor],epsilon=a.epsilon,rho=a.rho,penalty=a.penalty,ticks=a.ticks,stride=a.stride,budget=a.budget,gate_abs_max=gmax,state_bound=a.rho*gmax)),flush=True)
    sess=Session(todo[0]["problem"]+SUFFIX,"routed",a.stride);retarget(sess,todo[0]["problem"]+SUFFIX,check=True);A=sess.rings[a.anchor]
    if a.arm=="gate":
        g=gate(sess,a.anchor,a.ticks,a.rho,a.penalty)
        (out/"gate.json").write_text(json.dumps(g,indent=2));print("ANCHORED_GATE",json.dumps(g),flush=True)
        assert all(r["mean_tv"]<.02 for r in g["engine_vs_accelerator"]),"tail engine departs from the measured accelerator"
        return
    for c in todo:
        retarget(sess,c["problem"]+SUFFIX)
        log=lambda rec:print("ANCHORED_EMIT",json.dumps(dict(arm=a.arm,dataset=c["dataset"],index=c["index"],**rec)),flush=True)
        if a.arm=="native":
            for k in ("native_seconds","layer_seconds","readout_seconds","bind_seconds"):setattr(sess,k,0.)
            sess.a_natural=None
            r=generate_native(A,a.budget,a.penalty,a.wall_cap);ids=r.pop("ids");text=r.pop("output");r.update(trace=[],peak_state_ratio=0.)
        elif a.arm=="uniform":
            r=generate_uniform(sess,a.budget,a.ticks,a.wall_cap,log);text=sess.out;ids=A.tok(text,add_special_tokens=False).input_ids
        else:
            install(sess,a.anchor,"legacy" if a.arm=="tick_legacy" else "bounded",a.rho,solo=a.arm=="tick_solo",live=[a.anchor] if a.arm=="anchor" else None)
            r=generate(sess,a.arm,a.budget,a.ticks,a.epsilon,a.penalty,a.wall_cap,log);text=sess.out;ids=list(sess.gen)
            if a.arm=="anchor":
                # The floor: the zero-tick path must be the anchor's own greedy generation.
                nat=generate_native(A,a.budget,a.penalty,a.wall_cap)["ids"];mine=[t["id"] for t in r["trace"]]
                n=next((i for i,(x,y) in enumerate(zip(mine,nat)) if x!=y),None)
                if n is None and len(mine)!=len(nat):n=min(len(mine),len(nat))
                r.update(native_equal=n is None,native_first_divergence=n,native_divergence_margin=None if n is None or n>=len(r["trace"]) else r["trace"][n]["anchor_margin"])
        tr=r.pop("trace");flips=[t["step"] for t in tr if t.get("flip")]
        row=dict(arm=a.arm,dataset=c["dataset"],index=c["index"],id=c["id"],seen_before=c["seen_before"],gold=c["gold"],output=text,
            emitted_tokens=len(ids),loop_onset=loop_onset(ids),flips=len(flips),first_flip=flips[0] if flips else None,
            mean_beta=sum(t["beta"] for t in tr)/len(tr) if tr and "beta" in tr[0] else None,
            native_ticks=sess.ticks if a.arm not in ("native","anchor") else 0,layer_calls=sess.calls if a.arm.startswith("tick") else 0,
            native_seconds=sess.native_seconds,layer_seconds=sess.layer_seconds,readout_seconds=sess.readout_seconds,bind_seconds=sess.bind_seconds,
            tokens_per_second=len(ids)/max(r["seconds"],1e-9),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            natural_step_ratio=getattr(sess,"a_natural",None),epsilon=a.epsilon,rho=a.rho,penalty=a.penalty,ticks_per_token=a.ticks,stride=a.stride,max_tokens=a.budget,**r,**grade(text,c["gold"]))
        report.append(row);(out/f"{c['dataset']}-{c['index']}.json").write_text(json.dumps(dict(row,trace=tr,problem=c["problem"]),indent=2,allow_nan=False))
        print("ANCHORED_CASE",json.dumps(row),flush=True)
    (out/"report.json").write_text(json.dumps(dict(arm=a.arm,shard=a.shard,cases=report,limitations=[
        "frozen positions keep their acquired state; not the dense recurrence","greedy decoding",
        "send, receive and bridge maps are fixed random projections; nothing is trained",
        "CPU, two threads, single session","items flagged seen_before were executed in earlier runs"]),indent=2,allow_nan=False))
    print("ANCHORED_DONE",json.dumps(dict(arm=a.arm,shard=a.shard,cases=len(report),correct=sum(r["correct"] for r in report),terminated=sum(r["terminated"] for r in report))),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--arm",choices=["native","anchor","uniform","tick_legacy","tick_bounded","tick_free","tick_solo","gate"])
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    p.add_argument("--manifest");p.add_argument("--gsm",type=int,default=24);p.add_argument("--math",type=int,default=8)
    p.add_argument("--anchor",type=int,default=3);p.add_argument("--epsilon",type=float,default=.1);p.add_argument("--rho",type=float,default=.1)
    p.add_argument("--penalty",type=float,default=1.);p.add_argument("--budget",type=int,default=768)
    p.add_argument("--ticks",type=int,default=525);p.add_argument("--stride",type=int,default=105);p.add_argument("--wall-cap",type=int,default=2400)
    a=p.parse_args()
    if a.self_test:self_test()
    else:
        assert a.arm and a.manifest and a.ticks%105==0 and 105%a.stride==0
        main(a)
