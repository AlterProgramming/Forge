import argparse, math, json, time, inspect, textwrap
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
import qwen_kv_wave2_peak as p
w2,w1,prev,base=p.w2,p.w1,p.prev,p.base
model,tok,core=p.model,p.tok,p.core
B,L=p.B,p.L
OPTIONS={
 "four":dict(avg=4,mode="uniform",group=128,resident=0,width=16),
 "five":dict(avg=5,mode="uniform",group=64,resident=0,width=16),
 "mixed5":dict(avg=5,mode="mixed",group=128,resident=0,width=16),
 "mixed6":dict(avg=6,mode="mixed",group=128,resident=0,width=16),
 "resident4":dict(avg=6,mode="uniform",group=128,resident=4,width=32),
 "resident8":dict(avg=6,mode="uniform",group=128,resident=8,width=32),
 "resident12":dict(avg=6,mode="uniform",group=128,resident=12,width=32),
 "wide64":dict(avg=6,mode="uniform",group=128,resident=8,width=64)
}
CURRENT={}
ALLOC={}
PLAN_SECONDS=0.
PLAN_ERRORS={}
class Block:
    def __init__(self,x,bits,g):
        self.shape=tuple(x.shape);self.bits=bits;self.g=g
        h=x.reshape(-1,g).float()
        m=(1<<(bits-1))-1
        scales=h.abs().amax(-1,keepdim=True).clamp_min(1e-12)/m
        q=(h/scales).round().clamp(-m,m)
        self.scale=scales.contiguous().numpy().tobytes()
        self.data=w2.pack((q+m).to(torch.uint8).numpy(),bits)
        self.nbytes=len(self.scale)+len(self.data)+32
    def decode(self):
        q=torch.from_numpy(w2.unpack(self.data,self.bits,int(np.prod(self.shape)))).reshape(-1,self.g).float()
        s=torch.from_numpy(np.frombuffer(self.scale,dtype=np.float32).copy()).reshape(-1,1)
        return ((q-((1<<(self.bits-1))-1))*s).reshape(self.shape)

def attn_probe(layer,h,keys,values):
    a=layer.self_attn; n=h.shape[1]; m=min(24,n); start=n-m
    x=h[:,start:];shape=(*x.shape[:-1],-1,a.head_dim)
    q=a.q_norm(a.q_proj(x).reshape(shape)).transpose(1,2)
    _,(cos,sin)=prev.positions(x,start)
    q,_=apply_rotary_pos_emb(q,q,cos,sin)
    k=w2.qm.repeat_kv(keys,a.num_key_value_groups);v=w2.qm.repeat_kv(values,a.num_key_value_groups)
    mask=torch.arange(n)[None,:]<=torch.arange(start,n)[:,None]
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask[None,None],dropout_p=0.,scale=a.scaling)

def allocate(states,cfg):
    global PLAN_ERRORS
    if CURRENT["mode"]=="uniform":return {i:int(CURRENT["avg"]) for i in range(1,L)}
    errors={};opts=[3,4,5,6,7,8]
    for i in range(1,L):
        layer=core.layers[i];h=layer.input_layernorm(states[i])
        k,v=w2.proj_norm(layer,h,0); y=attn_probe(layer,h,k,v)
        errors[i]={}
        denom=float(y.square().mean().clamp_min(1e-12))
        for b in opts:
            hq=Block(h,b,CURRENT["group"]).decode()
            kq,vq=w2.proj_norm(layer,hq,0)
            z=attn_probe(layer,h,kq,vq)
            errors[i][b]=float((z-y).square().mean())/denom
    # A fixed total bit budget. Each candidate is selected from historical query errors only.
    cap=int(CURRENT["avg"]*(L-1))
    dp={0:(0.,{})}
    for i in range(1,L):
        nd={}
        for used,(loss,assign) in dp.items():
            for b in opts:
                n=used+b
                if n>cap:continue
                val=loss+errors[i][b]
                if n not in nd or val<nd[n][0]:nd[n]=(val,assign|{i:b})
        dp=nd
    PLAN_ERRORS=errors
    return min(dp.values(),key=lambda z:z[0])[1]

class Compact:
    def __init__(self,states,cfg):
        global ALLOC,PLAN_SECONDS
        self.cfg=cfg;self.blocks={i:[] for i in range(1,L)};self.n=0
        t=time.perf_counter();self.alloc=allocate(states,cfg);PLAN_SECONDS=time.perf_counter()-t
        ALLOC=self.alloc
        self.append(states)
    def append(self,states):
        for i in range(1,L):
            h=core.layers[i].input_layernorm(states[i].float())
            self.blocks[i].append(Block(h,self.alloc[i],CURRENT["group"]))
        self.n+=states[0].shape[1]
    def size(self):return sum(b.nbytes for bs in self.blocks.values() for b in bs)
    def get(self,i,tape):
        if i==0:return core.embed_tokens(tape[None]),False
        return torch.cat([b.decode() for b in self.blocks[i]],dim=1),True
    def iterate(self,tape):
        for i in range(L):
            h,n=self.get(i,tape);yield i,h,n

class Draft:
    def __init__(self,compact,tape,bits):
        self.compact=compact;self.tape=tape;self.n=len(tape);self.suffix={};self.codes={};self.peak=0;self.steps=0
        # Retain a subset evenly over depth, to avoid concentrating all savings in one region.
        count=CURRENT["resident"]
        self.keep=set(np.linspace(0,L-1,count,dtype=int).tolist()) if count else set()
        for i in sorted(self.keep):
            h,normed=compact.get(i,tape)
            k,v=w2.proj_norm(core.layers[i],h,0) if normed else w2.project(core.layers[i],h,0)
            self.codes[i]=(p.TensorCode(k,8),p.TensorCode(v,8))
            self.peak=max(self.peak,self.size()+B(h)+B(k)+B(v))
    def size(self):
        return sum(c.size() for q in self.codes.values() for c in q)+sum(w1.pb(q) for q in self.suffix.values())
    def step(self,t):
        cur=core.embed_tokens(torch.tensor([[t]]))
        for i,layer in enumerate(core.layers):
            h=None
            if i in self.codes:k,v=(c.get() for c in self.codes[i])
            else:
                h,normed=self.compact.get(i,self.tape)
                k,v=w2.proj_norm(layer,h,0) if normed else w2.project(layer,h,0)
            c=DynamicCache();c.update(k,v,i)
            if i in self.suffix:c.update(*self.suffix[i],i)
            old=prev.cache_pair(c,i)
            cur=prev.run_layer(layer,cur,c,self.n+self.steps,None)
            new=prev.cache_pair(c,i)
            suffix=tuple(x[:,:,self.n:].contiguous().clone() for x in new)
            work=B(cur)+B(k)+B(v)+w1.pb(old)+w1.pb(new)+w1.pb(suffix)+(B(h) if h is not None else 0)
            self.peak=max(self.peak,self.size()+work)
            self.suffix[i]=suffix
            del c,k,v,old,new,suffix,h
        self.steps+=1
        return model.lm_head(core.norm(cur))[0,-1].float()
class Width(w2.Width):
    def __init__(self):
        super().__init__();self.width=min(16,CURRENT["width"])
    def update(self,proposed,emitted,dt,vt,dense):
        accepted=max(0,emitted-1);tested=min(proposed,accepted+1)
        if tested:self.p=.8*self.p+.2*accepted/tested
        if proposed:self.d=.8*self.d+.2*dt/proposed
        self.v=dense;self.r=.8*self.r+.2*max(.001,vt-self.v*(proposed+1))
        def score(w):return (self.r+self.v*w+self.d*(w-1))/sum(self.p**j for j in range(w))
        self.width=min([w for w in (1,2,4,8,12,16,24,32,48,64) if w<=CURRENT["width"]],key=score)
# Reuse the same matched baseline and held-out verification as the completed audit.
src=textwrap.dedent(inspect.getsource(p.run))
old='with open("kv-peak-"+case+"-"+problem+".json","w") as f:json.dump(result,f,indent=2)'
assert old in src
src=src.replace(old,'result.update(allocation=ALLOC,allocation_seconds=PLAN_SECONDS,design=CURRENT,historical_probe_errors=PLAN_ERRORS)\n    with open("kv-wave34-"+case+"-"+problem+".json","w") as f:json.dump(result,f,indent=2)')
p.__dict__.update(ALLOC=ALLOC,PLAN_SECONDS=PLAN_SECONDS,CURRENT=CURRENT,PLAN_ERRORS=PLAN_ERRORS)
# Functions resolve their globals at runtime; execute in this module with the original dependencies.
globals().update({k:v for k,v in p.__dict__.items() if k not in globals() and not k.startswith("__")})
exec(src,globals())
runner=run
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--case",choices=OPTIONS,required=True);parser.add_argument("--problem",choices=prev.problems,required=True);a=parser.parse_args()
    CURRENT.update(OPTIONS[a.case]);w2.CompactInputs=Compact;w2.Width=Width
    CASES[a.case]=dict(bits=8,name=a.case)
    runner(a.case,a.problem)
