"""End-to-end WSE acceleration: shared immutable prefix, incremental prefix cache,
and separately labelled terminal-mutable cached recurrence. All six backbones retained.
Reference replay uses identical forced prefixes and native tick budgets.
"""
import argparse,copy,inspect,json,math,resource,statistics,time,types
from pathlib import Path
import torch
from transformers import DynamicCache
import rhythm_persistent_tick_session as ps
from rhythm_long_math_lifetime import Session
from rhythm_whole_system import add_evidence,pick,EOS
from rhythm_persistent_tick_session import decoder

class Boundary(Exception):pass
def crop(cache,n):
    # Empty layers occur because we deliberately execute only a subset of layers.
    for l in cache.layers:
        if l.get_seq_length()>n:l.crop(n)

def shared_bind(r,continuation,carry):
    """The frozen prefix is identical across regions. Cache it once, and stop
    at the selected layer. This does not cache mutable suffix activations."""
    core,head=decoder(r);ids=r.tok(r.prefix+continuation,add_special_tokens=False,return_tensors="pt").input_ids
    old_ids=getattr(r,"_prefix_ids",None);old_h=getattr(r,"_prefix_h",None)
    old_s=getattr(r,"s",None);common=0
    if old_ids is not None:
        for a,b in zip(old_ids[0].tolist(),ids[0].tolist()):
            if a!=b:break
            common+=1
    if not hasattr(r,"_prefix_cache"):r._prefix_cache=DynamicCache()
    cache=r._prefix_cache
    crop(cache,common)
    captured={}
    def stop(mod,args,kw):
        captured["h"]=(args[0] if args else kw["hidden_states"]).detach()
        raise Boundary()
    if common<ids.shape[1]:
        hook=r.layer.register_forward_pre_hook(stop,with_kwargs=True)
        try:
            try:core(input_ids=ids[:,common:],attention_mask=torch.ones_like(ids),past_key_values=cache,use_cache=True,cache_position=torch.arange(common,ids.shape[1]))
            except Boundary:pass
        finally:hook.remove()
        assert "h" in captured
        h=captured["h"]
        if common:h=torch.cat((old_h[:,:common],h),dim=1)
    else:h=old_h[:,:common]
    assert h.shape[1]==ids.shape[1]
    r._prefix_h=h;r._prefix_ids=ids.clone()
    r.ids=ids.repeat(6,1);r.h0=h.float().expand(6,-1,-1).contiguous()
    r.scale=r.h0.square().mean().sqrt().clamp_min(1e-5)
    new=torch.zeros_like(r.h0)
    if carry and old_s is not None:
        if common:new[:,:common]=old_s[:,:common]
        if common<ids.shape[1]:new[:,common:]=old_s[:,-1:].expand(-1,ids.shape[1]-common,-1)
    r.s=new;r.norm=core.norm;r.head=head
    r._core=core;r._idx=next(i for i,b in enumerate(core.layers) if b is r.layer)
    r._common=common
    for bank in ("rec_bank","suffix_bank"):
        if hasattr(r,bank):
            cache,n=getattr(r,bank);n=min(n,common,ids.shape[1]-1);crop(cache,n);setattr(r,bank,(cache,n))

def block(r,b,h,start,cache=None):
    """Use the installed decoder's own attention and RoPE implementations.
    Explicit full causal mask supports both full and partial layer execution."""
    dtype=next(b.parameters()).dtype
    h=h.to(dtype);n=h.shape[1];pos=torch.arange(start,start+n)
    mask=torch.zeros((1,1,n,start+n),dtype=dtype)
    mask.masked_fill_(torch.arange(start+n)[None,:]>pos[:,None],torch.finfo(dtype).min)
    kw=dict(attention_mask=mask,position_ids=pos[None,:],cache_position=pos,
            position_embeddings=r._core.rotary_emb(h,pos[None,:]),use_cache=cache is not None)
    sig=inspect.signature(b.forward).parameters
    if "past_key_value" in sig and "past_key_values" not in sig:kw["past_key_value"]=cache
    else:kw["past_key_values"]=cache
    o=b(h,**kw)
    return o[0] if isinstance(o,(tuple,list)) else o

def full_read(r,h):
    for b in r._core.layers[r._idx:]:h=block(r,b,h,0)
    return r.head(r.norm(h.to(next(r.norm.parameters()).dtype))[:,-1:,:])[:,-1,:].float()

def cached_layers(r,h,bank,layers):
    """Cache only positions frozen under the terminal-mutable variant.
    Evaluate all changed positions on every invocation. Never reuse stale tail."""
    if not hasattr(r,bank):setattr(r,bank,(DynamicCache(),0))
    cache,n=getattr(r,bank);end=h.shape[1]-1
    assert n<=end
    if n<end:
        v=h[:,n:end]
        for b in layers:v=block(r,b,v,n,cache)
        n=end;setattr(r,bank,(cache,n))
    v=h[:,end:]
    for b in layers:v=block(r,b,v,end,cache)
    crop(cache,n)
    return v

def update_full(r,source,active,isolated,g,m):
    public=active&~isolated
    neighbor=(r.s.roll(1,0)*public.roll(1)[:,None,None]+r.s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
    neighbor=neighbor*public[:,None,None]
    bridge=(torch.tanh(source/4)@r.bridge)*math.sqrt(r.d/4)*r.scale*.05
    cross=(m@r.recv)*math.sqrt(r.d/16)*r.scale*.05*public[:,None]
    h=r.h0+r.s+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
    d=block(r,r.layer,h,0).float()-h
    d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*r.scale
    r.s=torch.where(active[:,None,None],.99*r.s+g[:,None,None]*d,r.s)

def update_tail(r,source,active,isolated,g,m):
    # Deliberate new state policy: past token positions retain their acquired
    # states but no longer change. This is NOT an exact dense acceleration.
    public=active&~isolated;s=r.s[:,-1:]
    neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
    neighbor=neighbor*public[:,None,None]
    bridge=(torch.tanh(source/4)@r.bridge)*math.sqrt(r.d/4)*r.scale*.05
    cross=(m@r.recv)*math.sqrt(r.d/16)*r.scale*.05*public[:,None]
    h=r.h0+r.s
    h[:,-1:]=h[:,-1:]+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
    d=cached_layers(r,h,"rec_bank",[r.layer]).float()-h[:,-1:]
    d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*r.scale
    r.s[:,-1:]=torch.where(active[:,None,None],.99*s+g[:,None,None]*d,s)

def cached_read(r,h):
    v=cached_layers(r,h,"suffix_bank",list(r._core.layers[r._idx:]))
    return r.head(r.norm(v))[:,-1,:].float()

def pool(sess,mode):
    start=time.perf_counter();p={};ac={};zs=[]
    for r in sess.rings:
        h=r.h0+.05*r.s
        z=ps.suffix_read(r,h) if mode=="reference" else (full_read(r,h) if mode=="shared_fp32" else cached_read(r,h))
        assert torch.isfinite(z).all()
        zs.append(z);add_evidence(p,r,z,1/6,sess.rings[3].tok,ac)
    choice,score,margin,top=pick(p)
    sess.readouts+=1;sess.readout_seconds+=time.perf_counter()-start
    return zs,dict(choice=choice,score=score,margin=margin,top=top)

def reset(sess,mode):
    sess.out="";sess.st=copy.deepcopy(ps.runtime);sess.calls=0;sess.selected=[0]*6;sess.edges.fill(0);sess.last=[-1]*6
    sess.history=[[] for _ in sess.rings];sess.emissions=0;sess.readouts=0
    sess.native_seconds=sess.layer_seconds=sess.readout_seconds=sess.bind_seconds=0.
    for r in sess.rings:
        for k in ("_prefix_ids","_prefix_h","_prefix_cache","rec_bank","suffix_bank","s"):
            if hasattr(r,k):delattr(r,k)
        if "update" in r.__dict__:delattr(r,"update")
        if mode=="tail_bf16":r.model.to(torch.bfloat16)
        if mode!="reference":r.update=types.MethodType(update_full if mode=="shared_fp32" else update_tail,r)
    if mode=="reference":sess.rebind=types.MethodType(Session.rebind,sess)
    else:
        def rebind(self,carry):
            start=time.perf_counter()
            for r in self.rings:shared_bind(r,self.out,carry)
            self.x=torch.tanh((self.rings[0].h0[0,-1]@ps.P)/self.rings[0].scale)
            self.bind_seconds+=time.perf_counter()-start
        sess.rebind=types.MethodType(rebind,sess)
    sess.rebind(False)
    sess.sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in sess.rings]
    for k,v in enumerate(sess.sent):sess.history[k].append((-1,v.clone()))

def compare(a,b):
    return dict(max_abs=max(float((x-y).abs().max()) for x,y in zip(a,b)),top1_agreement=sum(int((x.argmax(-1)==y.argmax(-1)).sum()) for x,y in zip(a,b)),mean_tv=sum(float((x.softmax(-1)-y.softmax(-1)).abs().sum(-1).mean()/2) for x,y in zip(a,b))/6)

@torch.no_grad()
def main(shard,steps,ticks,free_tokens):
    torch.set_num_threads(2)
    out=Path("wse_acceleration_results");out.mkdir(exist_ok=True)
    prompt="Find the range of the sum of squared arcsin and arccos of x. Explain the solution."
    if shard:prompt+=" Explain the domain, extrema, and algebra carefully."*8
    sess=Session(prompt,"routed",105)
    # Fixed input sequence for fair cost and output comparison; no gold answer.
    forced=["To"," solve"," this"," problem",","," we"," start"," with"]
    refs=[];report=[];base=None
    for mode in ("reference","shared_fp32","tail_fp32","tail_bf16"):
        try:
            reset(sess,mode)
            initial_bind=sess.bind_seconds
            # Before any recurrence, test cached-prefix+suffix path on zero state.
            z0,_=pool(sess,mode)
            if mode=="reference":ref0=z0
            check0=compare(ref0,z0)
            rows=[]
            for i in range(steps):
                start=time.perf_counter();b=sess.bind_seconds;r=sess.readout_seconds;u=sess.layer_seconds
                sess.advance(ticks);zs,m=pool(sess,mode);sess.emit({"choice":forced[i%len(forced)]})
                wall=time.perf_counter()-start
                if mode=="reference":refs.append((zs,m["choice"]))
                check=compare(refs[i][0],zs)
                row=dict(step=i,wall_seconds=wall,bind_seconds=sess.bind_seconds-b,readout_seconds=sess.readout_seconds-r,update_seconds=sess.layer_seconds-u,choice=m["choice"],reference_choice=refs[i][1],**check)
                rows.append(row);print("WSE_STEP",json.dumps(dict(mode=mode,**row)),flush=True)
            med=statistics.median(r["wall_seconds"] for r in rows)
            if base is None:base=med
            summary=dict(mode=mode,initial_bind_seconds=initial_bind,zero_state_check=check0,median_seconds_per_token=med,tokens_per_second=1/med,speedup=base/med,steps=rows,native_ticks=sess.ticks,layer_calls=sess.calls,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            # Free generation is a separate diagnostic, not a replacement for replay.
            if mode=="tail_bf16" and free_tokens:
                reset(sess,mode);started=time.perf_counter()
                for _ in range(free_tokens):
                    sess.advance(ticks);_,m=pool(sess,mode)
                    print("WSE_FREE",json.dumps(dict(ticks=sess.ticks,choice=m["choice"],seconds=time.perf_counter()-started)),flush=True)
                    if not sess.emit(m):break
                summary["free_output"]=sess.out;summary["free_seconds"]=time.perf_counter()-started;summary["free_tokens"]=sess.emissions
            report.append(summary);print("WSE_RESULT",json.dumps(summary,allow_nan=False),flush=True)
        except Exception as e:
            import traceback;traceback.print_exc()
            report.append(dict(mode=mode,error=repr(e)))
            print("WSE_ERROR",json.dumps(report[-1]),flush=True)
            if mode=="reference":raise
        (out/"report.json").write_text(json.dumps(dict(shard=shard,results=report,limitations=["terminal-mutable variants freeze historical regional states, a new recurrence policy","BF16 changes numerical precision","forced-prefix replay is not a correctness benchmark","CPU hardware only","target is 100x end-to-end, not achieved by assumption"]),indent=2,allow_nan=False))
    assert len([r for r in report if "error" not in r])>1,"no accelerator candidate completed"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--steps",type=int,default=4);p.add_argument("--ticks",type=int,default=525);p.add_argument("--free-tokens",type=int,default=32);a=p.parse_args();main(a.shard,a.steps,a.ticks,a.free_tokens)
