import argparse,json,time,math,inspect,textwrap,resource
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
import transformers.models.qwen3.modeling_qwen3 as qm
import qwen_kv_reconstruction_16pass as w1
prev,base=w1.prev,w1.base
model,tok,core=w1.model,w1.tok,w1.core
B,L=w1.B,w1.L
original_project=prev.project
original_attention=base.original
cfg_global={}
CASES={
1:dict(name="matched_replay_control",kind="replay"),
2:dict(name="parallel_verification",kind="replay",batch=True),
3:dict(name="fused_historical_attention",kind="replay",sdpa=True),
4:dict(name="joint_kv_projection",kind="replay",fuse=True),
5:dict(name="token_identity_dictionary",kind="replay",dictionary=True),
6:dict(name="combined_execution",kind="replay",batch=True,sdpa=True,fuse=True,dictionary=True),
7:dict(name="cost_aware_width",kind="replay",batch=True,sdpa=True,fuse=True,dictionary=True,cost=True),
8:dict(name="pattern_and_cost_aware",kind="replay",batch=True,sdpa=True,fuse=True,dictionary=True,cost=True,hybrid=True),
9:dict(name="exact_normalized_input_control",kind="direct",bits=32,norm=True),
10:dict(name="normalized_input_8bit",kind="direct",bits=8,norm=True),
11:dict(name="normalized_input_6bit",kind="direct",bits=6,norm=True),
12:dict(name="rotated_normalized_input_6bit",kind="direct",bits=6,norm=True,rotate=True),
13:dict(name="cross_layer_residual_program",kind="direct",bits=6,norm=False,delta=True),
14:dict(name="outlier_corrected_input_5bit",kind="direct",bits=5,norm=True,outliers=True),
15:dict(name="compressed_input_draft_exact_verifier",kind="verified",bits=6,norm=True,batch=True,sdpa=True,fuse=True,cost=True),
16:dict(name="long_context_verified_reconstruction",kind="verified",bits=6,norm=True,rotate=True,batch=True,sdpa=True,fuse=True,dictionary=True,cost=True,long=True)
}
DEFAULT=dict(batch=False,sdpa=False,fuse=False,dictionary=False,cost=False,hybrid=False,long=False,bits=6,norm=True,rotate=False,delta=False,outliers=False)

def proj_norm(layer,h,start):
    a=layer.self_attn
    p,(cos,sin)=prev.positions(h,start)
    shape=(*h.shape[:-1],-1,a.head_dim)
    if cfg_global.get("fuse"):
        # Concatenate frozen matrices transiently; do not retain extra model weights.
        weight=torch.cat([a.k_proj.weight,a.v_proj.weight],dim=0)
        bias=None
        if a.k_proj.bias is not None:
            bias=torch.cat([a.k_proj.bias,a.v_proj.bias])
        both=F.linear(h,weight,bias)
        k,v=both.split([a.k_proj.out_features,a.v_proj.out_features],dim=-1)
    else:
        k,v=a.k_proj(h),a.v_proj(h)
    k=a.k_norm(k.reshape(shape)).transpose(1,2)
    v=v.reshape(shape).transpose(1,2)
    k,_=apply_rotary_pos_emb(k,k,cos,sin)
    return k,v

def project(layer,x,start):
    a=layer.self_attn
    if cfg_global.get("dictionary") and a.layer_idx==0 and x.shape[1]>1:
        # Before positional rotation, layer-zero projections depend only on token identity.
        unique,idx=torch.unique(x[0],dim=0,return_inverse=True)
        h=layer.input_layernorm(unique)
        k=a.k_norm(a.k_proj(h).reshape(h.shape[0],-1,a.head_dim))
        v=a.v_proj(h).reshape(h.shape[0],-1,a.head_dim)
        k=k.index_select(0,idx)[None].transpose(1,2)
        v=v.index_select(0,idx)[None].transpose(1,2)
        p,(cos,sin)=prev.positions(x,start)
        k,_=apply_rotary_pos_emb(k,k,cos,sin)
        return k,v
    return proj_norm(layer,layer.input_layernorm(x),start)

def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    if cfg_global.get("sdpa") and query.shape[-2]>1:
        k=qm.repeat_kv(key,module.num_key_value_groups)
        v=qm.repeat_kv(value,module.num_key_value_groups)
        mask=attention_mask[...,:k.shape[-2]] if attention_mask is not None else None
        z=F.scaled_dot_product_attention(query,k,v,attn_mask=mask,dropout_p=0.,is_causal=False,scale=scaling)
        return z.transpose(1,2).contiguous(),None
    return original_attention(module,query,key,value,attention_mask,scaling,dropout=dropout,**kwargs)

def block_mask(x,n):
    w=x.shape[1]
    mask=torch.zeros((w,n+w),dtype=x.dtype,device=x.device)
    mask[:,n:]=torch.full((w,w),torch.finfo(x.dtype).min,dtype=x.dtype,device=x.device).triu(1)
    return mask[None,None]

# Reuse the audited wave-one replay engine, changing only current-block verification.
src=textwrap.dedent(inspect.getsource(w1.Engine.verify))
old='outs=[prev.run_layer(layer,cur[:,j:j+1],c,n+j,None) for j in range(w)]'
assert old in src
src=src.replace(old,'outs=[prev.run_layer(layer,cur,c,n,block_mask(cur,n))] if self.cfg.get("batch_verify",False) and w>1 else [prev.run_layer(layer,cur[:,j:j+1],c,n+j,None) for j in range(w)]')
old2='for i,layer in enumerate(core.layers):'
assert old2 in src
src=src.replace(old2,'self.current_inputs={}\n    for i,layer in enumerate(core.layers):\n        if self.cfg.get("capture_inputs",False): self.current_inputs[i]=cur.detach().clone()',1)
w1.__dict__["block_mask"]=block_mask
exec(src,w1.__dict__)
w1.Engine.verify=w1.__dict__["verify"]

def hadamard(x):
    # Orthogonal Walsh-Hadamard transform within each group, self-inverse.
    g=x.shape[-1];y=x.contiguous()
    s=1
    while s<g:
        z=y.reshape(*y.shape[:-1],-1,2,s)
        a,b=z[...,0,:],z[...,1,:]
        y=torch.stack([a+b,a-b],dim=-2).reshape_as(y)
        s*=2
    return y/math.sqrt(g)

def pack(q,bits):
    q=np.asarray(q,dtype=np.uint8).reshape(-1)
    if bits==8:return q.tobytes()
    if bits==6:
        a=q.reshape(-1,4).astype(np.uint32)
        z=a[:,0]|(a[:,1]<<6)|(a[:,2]<<12)|(a[:,3]<<18)
        return np.stack([z&255,(z>>8)&255,(z>>16)&255],axis=1).astype(np.uint8).tobytes()
    if bits==4:
        a=q.reshape(-1,2);return (a[:,0]|(a[:,1]<<4)).tobytes()
    flags=((q[:,None]>>np.arange(bits,dtype=np.uint8))&1).astype(np.uint8)
    return np.packbits(flags.reshape(-1),bitorder="little").tobytes()

def unpack(data,bits,count):
    a=np.frombuffer(data,dtype=np.uint8)
    if bits==8:return a.copy()
    if bits==6:
        a=a.reshape(-1,3).astype(np.uint32)
        z=a[:,0]|(a[:,1]<<8)|(a[:,2]<<16)
        return np.stack([(z>>s)&63 for s in (0,6,12,18)],axis=1).astype(np.uint8).reshape(-1)
    if bits==4:return np.stack([a&15,a>>4],axis=1).reshape(-1)
    flags=np.unpackbits(a,bitorder="little",count=count*bits).reshape(-1,bits)
    return (flags*(1<<np.arange(bits))).sum(1).astype(np.uint8)

class Block:
    def __init__(self,x,cfg):
        self.cfg=cfg;self.shape=tuple(x.shape);self.bits=cfg["bits"];self.group=128
        if self.bits==32:
            self.raw=x.contiguous().clone();self.nbytes=B(self.raw)+32;return
        h=x.reshape(-1,self.group).float()
        if cfg["rotate"]:h=hadamard(h)
        qmax=(1<<(self.bits-1))-1
        scales=h.abs().amax(-1,keepdim=True).clamp_min(1e-12)/qmax
        q=(h/scales).round().clamp(-qmax,qmax)
        self.scales=scales.contiguous().numpy().tobytes()
        self.data=pack((q+qmax).to(torch.uint8).numpy(),self.bits)
        self.idx=self.corr=None
        if cfg["outliers"]:
            # Store exact FP32 corrections for the two highest-error coordinates in each group.
            error=h-q*scales
            idx=error.abs().topk(2,dim=-1).indices
            self.idx=idx.to(torch.uint8).contiguous().numpy().tobytes()
            self.corr=error.gather(1,idx).contiguous().numpy().tobytes()
        self.nbytes=len(self.data)+len(self.scales)+32+(len(self.idx)+len(self.corr) if self.idx is not None else 0)
    def decode(self):
        if self.bits==32:return self.raw
        n=int(np.prod(self.shape));g=self.group;qmax=(1<<(self.bits-1))-1
        q=torch.from_numpy(unpack(self.data,self.bits,n)).reshape(-1,g).float()-qmax
        s=torch.from_numpy(np.frombuffer(self.scales,dtype=np.float32).copy()).reshape(-1,1)
        h=q*s
        if self.idx is not None:
            idx=torch.from_numpy(np.frombuffer(self.idx,dtype=np.uint8).copy()).reshape(-1,2).long()
            corr=torch.from_numpy(np.frombuffer(self.corr,dtype=np.float32).copy()).reshape(-1,2)
            h.scatter_add_(1,idx,corr)
        if self.cfg["rotate"]:h=hadamard(h)
        return h.reshape(self.shape)

class CompactInputs:
    # Each layer's historical input is represented independently, or by a delta from the decoded previous layer.
    def __init__(self,states,cfg):
        self.cfg=cfg;self.blocks={i:[] for i in range(1,L)}
        self.n=0
        self.append(states)
    def size(self):return sum(b.nbytes for bs in self.blocks.values() for b in bs)
    def append(self,states):
        count=states[0].shape[1]
        last=states[0].float()
        for i in range(1,L):
            x=states[i].float()
            if self.cfg["norm"]:x=core.layers[i].input_layernorm(x)
            enc=x-last if self.cfg["delta"] else x
            block=Block(enc,self.cfg);self.blocks[i].append(block)
            last=last+block.decode() if self.cfg["delta"] else block.decode()
        self.n+=count
    def iterate(self,tape):
        last=core.embed_tokens(tape[None])
        yield 0,last,False
        for i in range(1,L):
            x=torch.cat([b.decode() for b in self.blocks[i]],dim=1)
            if self.cfg["delta"]:x=x+last
            last=x
            yield i,x,self.cfg["norm"]
    def materialize(self,tape):
        c=DynamicCache()
        peak=self.size()+B(tape)
        for i,h,normed in self.iterate(tape):
            k,v=proj_norm(core.layers[i],h,0) if normed else project(core.layers[i],h,0)
            c.update(k,v,i)
            peak=max(peak,self.size()+B(tape)+B(h)+sum(w1.pb(p) for p in c))
        return c,peak
    def step(self,tape,pivot,ref=None):
        # One layer at a time: historical transformer attention and MLP are not executed.
        t0=time.perf_counter();cur=core.embed_tokens(torch.tensor([[pivot]]));n=len(tape)
        states={};peak=self.size()+B(tape);keq=veq=0
        for i,h,normed in self.iterate(tape):
            states[i]=cur.detach().clone()
            layer=core.layers[i]
            k,v=proj_norm(layer,h,0) if normed else project(layer,h,0)
            if ref is not None:
                keq+=int(torch.equal(k,ref[i][0]));veq+=int(torch.equal(v,ref[i][1]))
            c=DynamicCache();c.update(k,v,i)
            cur=prev.run_layer(layer,cur,c,n,None)
            peak=max(peak,self.size()+B(tape)+B(h)+B(cur)+sum(B(x) for x in states.values())+w1.pb(prev.cache_pair(c,i)))
            del c,k,v
        z=model.lm_head(core.norm(cur))[0,-1].float()
        self.append(states)
        return z,time.perf_counter()-t0,peak,(keq,veq)

class Width:
    def __init__(self):
        self.p=.65;self.d=.15;self.v=.15;self.r=2.;self.width=8
    def update(self,proposed,emitted,dt,vt,dense):
        accepted=max(0,emitted-1)
        tested=min(proposed,accepted+1)
        if tested:self.p=.8*self.p+.2*accepted/tested
        if proposed:self.d=.8*self.d+.2*dt/proposed
        self.v=dense
        self.r=.8*self.r+.2*max(.001,vt-self.v*(proposed+1))
        def score(w):return (self.r+self.v*w+self.d*(w-1))/sum(self.p**j for j in range(w))
        self.width=min((1,2,4,8,12,16,24,32),key=score)

@torch.no_grad()
def run(pid):
    global cfg_global
    cfg=DEFAULT|CASES[pid];cfg_global={}
    prev.project=original_project;qm.eager_attention_forward=original_attention
    base.biases=None;base.capture=False
    problem=prev.problems["algorithm"]+" Provide detailed reasoning, step-by-step calculations and verification."
    if cfg["long"]:
        problem="Consider the following independent weighted graph examples.\n"+"\n".join(f"Example {i}: AB={i%19+1}, BC={i%11+2}, AC={i%29+8}. Check triangle inequality." for i in range(96))+"\nNow solve this separate problem: "+problem
    ids=tok.apply_chat_template([{"role":"user","content":problem}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    prompt=ids.shape[-1];obs={i:[] for i in range(L)}
    def hook(i):
        def f(module,args,kwargs):obs[i].append((args[0] if args else kwargs["hidden_states"]).detach().clone())
        return f
    hooks=[l.register_forward_pre_hook(hook(i),with_kwargs=True) for i,l in enumerate(core.layers)]
    r=model(input_ids=ids,use_cache=True);c=r.past_key_values;z=r.logits[0,-1].float();gen=[];historical_times=[]
    for j in range(384):
        t=int(z.argmax());gen.append(t)
        if j==383 or t==tok.eos_token_id:break
        ts=time.perf_counter();r=base.step(c,t,prompt+j);c=r.past_key_values;z=r.logits[0,-1].float();historical_times.append(time.perf_counter()-ts)
    for h in hooks:h.remove()
    if gen[-1]==tok.eos_token_id:raise RuntimeError("early EOS before pivot")
    states={i:torch.cat(xs,dim=1) for i,xs in obs.items()};del obs
    tape=torch.tensor(ids[0].tolist()+gen[:-1],dtype=torch.long);n0=len(tape);pivot=gen[-1]
    pairs=base.pairs_of(c);raw=sum(w1.pb(p) for p in pairs)
    horizon=256 if cfg["long"] else 128
    # Build every candidate before generating the held-out reference.
    setup=time.perf_counter();engine=None;compact=None
    if cfg["kind"] in ("direct","verified"):
        compact=CompactInputs(states,cfg)
    if cfg["kind"] in ("replay","verified"):
        ec=w1.DEFAULT|dict(codec="auto",draft=24 if cfg["kind"]=="replay" else 0,proposal="hybrid" if cfg["hybrid"] else "adaptive",width=16,batch_verify=cfg["batch"],capture_inputs=cfg["kind"]=="verified")
        levels=[1,19] if cfg["kind"]=="replay" else []
        engine=w1.Engine(tape.tolist(),states,pairs,prompt,levels,ec)
    del states
    def storage():
        if engine is not None:return engine.size()+(compact.size() if compact is not None else 0)
        return B(tape)+compact.size()
    initial=storage();setup_seconds=time.perf_counter()-setup
    print("PLAN "+json.dumps(dict(pass_id=pid,config=cfg,positions=n0,raw_bytes=raw,initial_bytes=initial,ratio=raw/initial,setup_seconds=setup_seconds)),flush=True)
    # Baseline uses the original, unmodified attention/projection path.
    ref=[];ref_logits=[];times=[];t=pivot
    for j in range(horizon):
        ts=time.perf_counter();r=base.step(c,t,n0+j);c=r.past_key_values;z=r.logits[0,-1].float();t=int(z.argmax())
        times.append(time.perf_counter()-ts);ref.append(t);ref_logits.append(z.clone())
        if t==tok.eos_token_id:break
    del c,r
    dense=float(np.mean(times))
    cfg_global=cfg;prev.project=project;qm.eager_attention_forward=attention
    controller=Width();exact=0;bitwise=True;maxerr=0.;peak=initial;maxfraction=initial/raw;dt=vt=0.;blocks=proposed=accepted=emitted_count=0;first=None;failure=False;trace=[];t=pivot
    while exact<len(ref):
        limit=len(ref)-exact
        if cfg["kind"]=="direct":
            z,sec,p,kveq=compact.step(tape,t,pairs if blocks==0 else None)
            emitted=[int(z.argmax())];logits=z[None];tape=torch.cat([tape,torch.tensor([t])])
            psec=0.;ppeak=0;guesses=0;vsec=sec;vpeak=p
            if first is None:first=kveq
        elif cfg["kind"]=="replay":
            if cfg["cost"]:engine.width=controller.width
            inp,psec,ppeak=engine.propose(t,limit)
            emitted,logits,s=engine.verify(inp,pairs if blocks==0 else None)
            guesses=len(inp)-1;vsec=s["seconds"];vpeak=s["peak"]
            if first is None:first=(s["initial_keys_equal"],s["initial_values_equal"])
        else:
            # Approximate state is only a proposal source. Exact replay verifies accepted tokens.
            ts=time.perf_counter()
            width=min(controller.width,limit)
            inp=[t];ppeak=storage()
            if width>1:
                dc,pp=compact.materialize(engine.tape);ppeak=max(ppeak,pp+engine.size())
                for j in range(width-1):
                    r=base.step(dc,inp[-1],len(engine.tape)+j);dc=r.past_key_values
                    zz=r.logits[0,-1].float()
                    ppeak=max(ppeak,storage()+sum(w1.pb(p) for p in dc))
                    top=zz.topk(2)
                    if float(top.values[0]-top.values[1])<.15:break
                    inp.append(int(top.indices[0]))
                    if inp[-1]==tok.eos_token_id:break
                del dc,r
            psec=time.perf_counter()-ts
            emitted,logits,s=engine.verify(inp,pairs if blocks==0 else None)
            # Update proposal representation only from verified historical activations.
            ts=time.perf_counter()
            capture_bytes=sum(B(x) for x in engine.current_inputs.values())
            compact.append({i:x[:,:len(emitted)] for i,x in engine.current_inputs.items()})
            engine.current_inputs={}
            guesses=len(inp)-1;vsec=s["seconds"]+time.perf_counter()-ts
            vpeak=s["peak"]+compact.size()+capture_bytes
            if first is None:first=(s["initial_keys_equal"],s["initial_values_equal"])
        if blocks==0:del pairs
        blocks+=1;dt+=psec;vt+=vsec;peak=max(peak,ppeak,vpeak);proposed+=guesses;accepted+=len(emitted)-1;emitted_count+=len(emitted)
        current_n=len(engine.tape) if engine is not None else len(tape)
        maxfraction=max(maxfraction,storage()/(raw*current_n/n0))
        if cfg["cost"]:controller.update(guesses,len(emitted),psec,vsec,float(np.median(historical_times)))
        trace.append(dict(block=blocks,proposed=guesses,emitted=len(emitted),seconds=psec+vsec,storage=storage(),next_width=controller.width))
        for j,y in enumerate(emitted):
            bitwise &= torch.equal(logits[j],ref_logits[exact]);maxerr=max(maxerr,float((logits[j]-ref_logits[exact]).abs().max()))
            if y!=ref[exact]:failure=True;break
            exact+=1
        t=emitted[-1]
        if failure:break
        if blocks==1 or blocks%8==0:print("PROGRESS "+json.dumps(dict(pass_id=pid,exact_prefix=exact,blocks=blocks,storage_fraction=maxfraction)),flush=True)
    result=dict(pass_id=pid,name=cfg["name"],config=cfg,positions=n0,original_bytes=raw,initial_persistent_bytes=initial,initial_ratio=raw/initial,final_persistent_bytes=storage(),max_persistent_fraction=maxfraction,budget_pass=maxfraction<=.1,peak_named_bytes=peak,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_prefix=exact,tested=len(ref),exact_match=exact==len(ref),bitwise_logits=bool(bitwise),max_logit_error=maxerr,initial_keys_equal=first[0],initial_values_equal=first[1],setup_seconds=setup_seconds,blocks=blocks,proposed_guesses=proposed,accepted_guesses=accepted,tokens_per_block=emitted_count/blocks,proposal_seconds=dt,verification_seconds=vt,seconds_per_emitted_token=(dt+vt)/emitted_count,dense_seconds_per_token=dense,slowdown=(dt+vt)/emitted_count/dense,uses_future_queries=False,trace=trace)
    with open("kv-wave2-%02d.json"%pid,"w") as f:json.dump(result,f,indent=2)
    print("RESULT "+json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--pass-id",type=int,choices=range(1,17),required=True);run(p.parse_args().pass_id)
