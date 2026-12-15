"""Terminal-mutable WSE from 2cb9ecc, bound directly to token IDs."""
import inspect
import math
import torch
from transformers import DynamicCache

def decoder(r):
    m=r.model.get_base_model() if hasattr(r.model,"get_base_model") else r.model
    return m.model,m.lm_head

class Boundary(Exception):pass
def crop(cache,n):
    # Empty layers occur because we deliberately execute only a subset of layers.
    for l in cache.layers:
        if l.get_seq_length()>n:l.crop(n)

def shared_bind(r,continuation,carry):
    """The frozen prefix is identical across regions. Cache it once, and stop
    at the selected layer. This does not cache mutable suffix activations."""
    core,head=decoder(r);ids=continuation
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
    for bank in ("rec_bank","suffix_bank","reference_bank"):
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
