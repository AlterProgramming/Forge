"""36-region extension of the verified 463M any-tick benchmark.
Six frozen pretrained backbones, six independent states each.
Within-ring communication preserved; cross-ring edges form two triangles with matching bridges.
No gold answer enters recurrence, no token exchanges, no training.
"""
import argparse,hashlib,json,time,resource,math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from qwen_six_rhythm_inherited import model,tok,layer,runtime,weights,trace,P,B,cp,adapter_sha
from qwen_463m_anytick_calc import SYSTEM,TASKS
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
OUT=Path("expanded36_results");OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
class Ring:
    def __init__(self,model,tok,layer,name,seed):
        self.model=model;self.tok=tok;self.layer=layer;self.name=name
        self.d=model.config.hidden_size
        gen=torch.Generator().manual_seed(seed)
        self.send=torch.linalg.qr(torch.randn(self.d,16,generator=gen)).Q
        self.recv=torch.linalg.qr(torch.randn(self.d,16,generator=gen)).Q.T
        self.bridge=B if name=="Qwen/Qwen3-0.6B" else torch.linalg.qr(torch.randn(self.d,4,generator=gen)).Q.T
        self.digit_ids=torch.tensor([tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)])
        assert all(len(tok.encode(str(i),add_special_tokens=False))==1 for i in range(10))
        assert self.digit_ids.unique().numel()==10
    def logits(self):
        return self.model(input_ids=self.ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
    def initialize(self,prompt):
        self.ids=self.tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors="pt").repeat(6,1)
        saved={}
        def capture(mod,args,kwargs):saved.update(args=args,kwargs=kwargs.copy())
        hook=self.layer.register_forward_pre_hook(capture,with_kwargs=True)
        try:self.z=self.logits()
        finally:hook.remove()
        self.args,self.kw=saved["args"],saved["kwargs"]
        self.h0=(self.args[0] if self.args else self.kw["hidden_states"]).detach().clone()
        self.scale=self.h0.square().mean().sqrt().clamp_min(1e-5)
        self.s=torch.zeros_like(self.h0)
        assert torch.allclose(self.read(self.h0),self.z,atol=1e-5,rtol=1e-5)
    def read(self,h):
        def inject(mod,a,k):
            return ((h,*a[1:]),k) if a else (a,{**k,"hidden_states":h})
        hook=self.layer.register_forward_pre_hook(inject,with_kwargs=True)
        try:return self.logits()
        finally:hook.remove()
    def message(self,public):
        # Only the final prompt position is exchanged across heterogeneous tokenizers.
        return torch.tanh((self.s[:,-1]@self.send)/self.scale)*public[:,None]
    def update(self,source,active,isolated,g,m):
        public=active&~isolated
        neighbor=(self.s.roll(1,0)*public.roll(1)[:,None,None]+self.s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
        neighbor=neighbor*public[:,None,None]
        bridge=(torch.tanh(source/4)@self.bridge)*math.sqrt(self.d/4)*self.scale*.05
        cross=(m@self.recv)*math.sqrt(self.d/16)*self.scale*.05*public[:,None]
        h=self.h0+self.s+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
        o=self.layer(h,*self.args[1:],**self.kw) if self.args else self.layer(**{**self.kw,"hidden_states":h})
        o=o[0] if isinstance(o,(tuple,list)) else o
        d=o-h
        d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*self.scale
        self.s=torch.where(active[:,None,None],.99*self.s+g[:,None,None]*d,self.s)
    def score(self,z,target):
        assert torch.isfinite(z).all()
        lp=z.log_softmax(-1);p=lp.exp();tid=int(self.digit_ids[target])
        nums=z[:,self.digit_ids]
        v,ix=p.topk(20,dim=-1)
        return dict(p=p[:,tid].tolist(),rank=(1+(z>z[:,tid,None]).sum(-1)).tolist(),digit_rank=(1+(nums>nums[:,target,None]).sum(-1)).tolist(),digit_conditional_p=nums.softmax(-1).tolist(),top1=[self.tok.decode([int(k)]) for k in z.argmax(-1)],top20_ids=ix.tolist(),top20_p=v.tolist(),entropy=(-(p*lp).sum(-1)).tolist())
def load_small(name,seed):
    t=AutoTokenizer.from_pretrained(name)
    m=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    return Ring(m,t,m.model.layers[m.config.num_hidden_layers//2],name,seed)
@torch.no_grad()
def main(shard):
    start=time.perf_counter()
    rings=[Ring(model,tok,layer,"Qwen/Qwen3-0.6B",1001),load_small("HuggingFaceTB/SmolLM2-135M-Instruct",1002),load_small("HuggingFaceTB/SmolLM2-360M-Instruct",1003),load_small("Qwen/Qwen2.5-0.5B-Instruct",1004),load_small("HuggingFaceTB/SmolLM-135M-Instruct",1005),load_small("HuggingFaceTB/SmolLM-360M-Instruct",1006)]
    assert len(rings)==6
    topology=[[k//3*3+(k%3-1)%3,k//3*3+(k%3+1)%3,(k+3)%6] for k in range(6)]
    print("TOPOLOGY",json.dumps(topology),flush=True)
    print("MODELS",json.dumps([dict(name=r.name,hidden=r.d,layers=r.model.config.num_hidden_layers,parameters=sum(p.numel() for p in r.model.parameters())) for r in rings]),flush=True)
    summaries=[]
    for i,j in TASKS[shard::13]:
        target=i+j;prompt=f"ROLE: CALCULATE\nVALUES: X={i},Y={j}\nOPERATION: SUM\nANSWER:"
        for r in rings:r.initialize(prompt)
        r=rings[0];x=torch.tanh((r.h0[0,-1]@P)/r.scale)
        states,active,isolated,counts=trace(x,False)
        baseline=[r.score(r.z,target) for r in rings]
        rows=[]
        for t in range(105):
            public=active[t]&~isolated[t]
            # Synchronous exchange: all messages are from pre-tick states.
            messages=[r.message(public) for r in rings]
            g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
            for k,r in enumerate(rings):
                incoming=sum(messages[n] for n in topology[k])/len(topology[k])
                r.update(states[t],active[t],isolated[t],g,incoming)
            rows.append([r.score(r.read(r.h0+.05*r.s),target) for r in rings])
            if (t+1)%21==0:print("PROGRESS",i,j,t+1,flush=True)
        groups=[]
        for k,r in enumerate(rings):
            observations=[(m[k]["p"][a],t+1,a+1,m[k]["rank"][a],m[k]["digit_rank"][a]) for t,m in enumerate(rows) for a in range(6)]
            best=max(observations,key=lambda v:v[0])
            groups.append(dict(model=r.name,baseline_p=baseline[k]["p"][0],baseline_rank=baseline[k]["rank"][0],baseline_digit_rank=baseline[k]["digit_rank"][0],baseline_top1=baseline[k]["top1"][0],best_p=best[0],best_tick=best[1],best_region=best[2],rank_at_peak=best[3],best_rank=min(v[3] for v in observations),top1=sum(v[3]==1 for v in observations),digit_top1=sum(v[4]==1 for v in observations),first_top1=next(([v[1],v[2]] for v in observations if v[3]==1),None),first_digit_top1=next(([v[1],v[2]] for v in observations if v[4]==1),None)))
        summary=dict(x=i,y=j,target=target,groups=groups,observations=3780)
        (OUT/f"case-{i}-{j}.json").write_text(json.dumps(dict(prompt=prompt,target=target,baseline=baseline,ticks=rows,summary=summary),allow_nan=False))
        summaries.append(summary)
        (OUT/"summary.json").write_text(json.dumps(dict(checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,models=[r.name for r in rings],regions=36,ticks=105,topology=topology,intermediate_tokens=0,rows=summaries,seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,limitations=["six-state source trace broadcast to six rings; not a native 36-region inherited checkpoint","new cross-backbone projections untrained","each model has its own tokenizer and baseline","retrospective any-tick selection","single-digit tasks; not general capability","shared frozen weights within each ring"]),indent=2))
        print("CASE",json.dumps(summary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);a=p.parse_args()
    assert 0<=a.shard<13
    main(a.shard)
