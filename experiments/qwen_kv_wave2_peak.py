import argparse,json,time,math,resource
import numpy as np
import torch
from transformers import DynamicCache
import qwen_kv_computation_wave2 as w2
w1,prev,base=w2.w1,w2.prev,w2.base
model,tok,core=w2.model,w2.tok,w2.core
B,L=w2.B,w2.L
CASES={
"dense":dict(bits=32,name="matched_dense_draft"),
"fp16":dict(bits=16,name="half_precision_temporary_draft"),
"int8":dict(bits=8,name="int8_temporary_draft"),
"int4":dict(bits=4,name="int4_temporary_draft"),
"stream":dict(bits=0,name="layer_streamed_draft")
}
class TensorCode:
    def __init__(self,x,bits):
        self.bits=bits;self.shape=x.shape
        self.scale=None
        if bits==32:self.data=x.contiguous()
        elif bits==16:self.data=x.half()
        else:
            m=127 if bits==8 else 7
            self.scale=x.abs().amax(dim=-1,keepdim=True).clamp_min(1e-12)/m
            q=(x/self.scale).round().clamp(-m,m)
            if bits==8:self.data=q.to(torch.int8)
            else:
                q=(q+m).to(torch.uint8)
                self.data=(q[...,0::2]|(q[...,1::2]<<4)).contiguous()
    def size(self):return B(self.data)+(B(self.scale) if self.scale is not None else 0)
    def get(self):
        if self.bits>=16:return self.data.float()
        if self.bits==8:q=self.data.float()
        else:q=torch.stack([self.data&15,self.data>>4],dim=-1).reshape(self.shape).float()-7
        return q*self.scale
class Draft:
    def __init__(self,compact,tape,bits):
        self.compact=compact;self.tape=tape;self.bits=bits;self.n=len(tape)
        self.suffix={};self.codes={};self.peak=0
        if bits:
            for i,h,normed in compact.iterate(tape):
                k,v=w2.proj_norm(core.layers[i],h,0) if normed else w2.project(core.layers[i],h,0)
                self.codes[i]=(TensorCode(k,bits),TensorCode(v,bits))
                self.peak=max(self.peak,self.size()+B(h)+B(k)+B(v))
                del k,v
    def size(self):
        return sum(c.size() for p in self.codes.values() for c in p)+sum(w1.pb(p) for p in self.suffix.values())
    def step(self,t):
        j=self.steps if hasattr(self,"steps") else 0
        cur=core.embed_tokens(torch.tensor([[t]]))
        iterator=self.compact.iterate(self.tape) if self.bits==0 else ((i,None,False) for i in range(L))
        for i,h,normed in iterator:
            layer=core.layers[i]
            if self.bits==0:k,v=w2.proj_norm(layer,h,0) if normed else w2.project(layer,h,0)
            else:k,v=(c.get() for c in self.codes[i])
            c=DynamicCache();c.update(k,v,i)
            if i in self.suffix:c.update(*self.suffix[i],i)
            old=prev.cache_pair(c,i)
            cur=prev.run_layer(layer,cur,c,self.n+j,None)
            new=prev.cache_pair(c,i)
            suffix=tuple(x[:,:,self.n:].contiguous().clone() for x in new)
            work=B(cur)+B(k)+B(v)+w1.pb(old)+w1.pb(new)+w1.pb(suffix)
            if h is not None:work+=B(h)
            self.peak=max(self.peak,self.size()+work)
            self.suffix[i]=suffix
            del c,k,v,old,new,suffix
        self.steps=j+1
        return model.lm_head(core.norm(cur))[0,-1].float()
@torch.no_grad()
def run(case,problem):
    cfg=w2.DEFAULT|dict(bits=6,norm=True,batch=True,sdpa=True,fuse=True,cost=True)
    w2.cfg_global={};prev.project=w2.original_project;w2.qm.eager_attention_forward=w2.original_attention
    base.biases=None;base.capture=False
    ids=tok.apply_chat_template([{"role":"user","content":prev.problems[problem]+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    prompt=ids.shape[-1];obs={i:[] for i in range(L)}
    def hook(i):
        def f(module,args,kwargs):obs[i].append((args[0] if args else kwargs["hidden_states"]).detach().clone())
        return f
    hooks=[l.register_forward_pre_hook(hook(i),with_kwargs=True) for i,l in enumerate(core.layers)]
    r=model(input_ids=ids,use_cache=True);c=r.past_key_values;z=r.logits[0,-1].float();gen=[];hist_times=[]
    for j in range(384):
        t=int(z.argmax());gen.append(t)
        if j==383 or t==tok.eos_token_id:break
        ts=time.perf_counter();r=base.step(c,t,prompt+j);c=r.past_key_values;z=r.logits[0,-1].float();hist_times.append(time.perf_counter()-ts)
    for h in hooks:h.remove()
    if gen[-1]==tok.eos_token_id:raise RuntimeError("early EOS")
    states={i:torch.cat(xs,dim=1) for i,xs in obs.items()};del obs
    tape=torch.tensor(ids[0].tolist()+gen[:-1],dtype=torch.long);n0=len(tape);pivot=gen[-1]
    pairs=base.pairs_of(c);raw=sum(w1.pb(p) for p in pairs)
    compact=w2.CompactInputs(states,cfg)
    ec=w1.DEFAULT|dict(codec="auto",draft=0,proposal="adaptive",width=16,batch_verify=True,capture_inputs=True)
    engine=w1.Engine(tape.tolist(),states,pairs,prompt,[],ec)
    del states
    def storage():return engine.size()+compact.size()
    initial=storage()
    print("PLAN "+json.dumps(dict(case=case,problem=problem,positions=n0,ratio=raw/initial,initial_bytes=initial)),flush=True)
    ref=[];ref_logits=[];times=[];t=pivot
    for j in range(128):
        ts=time.perf_counter();r=base.step(c,t,n0+j);c=r.past_key_values;z=r.logits[0,-1].float();t=int(z.argmax())
        times.append(time.perf_counter()-ts);ref.append(t);ref_logits.append(z.clone())
        if t==tok.eos_token_id:break
    del c,r
    w2.cfg_global=cfg;prev.project=w2.project;w2.qm.eager_attention_forward=w2.attention
    controller=w2.Width();t=pivot;exact=0;bitwise=True;err=0.;blocks=guesses=accepted=emitted_total=0
    peak=initial;draft_peak=0;verify_peak=0;dt=vt=0.;maxfraction=initial/raw;failure=False;trace=[]
    while exact<len(ref):
        ts=time.perf_counter();width=min(controller.width,len(ref)-exact);inp=[t];pp=storage()
        if width>1:
            if case=="dense":
                dc,dp=compact.materialize(engine.tape);pp=max(pp,dp+engine.size())
                for j in range(width-1):
                    r=base.step(dc,inp[-1],len(engine.tape)+j);dc=r.past_key_values;zz=r.logits[0,-1].float()
                    pp=max(pp,storage()+sum(w1.pb(p) for p in dc))
                    top=zz.topk(2)
                    if float(top.values[0]-top.values[1])<.15:break
                    inp.append(int(top.indices[0]))
                    if inp[-1]==tok.eos_token_id:break
                del dc,r
            else:
                draft=Draft(compact,engine.tape,CASES[case]["bits"])
                for j in range(width-1):
                    zz=draft.step(inp[-1]);top=zz.topk(2)
                    if float(top.values[0]-top.values[1])<.15:break
                    inp.append(int(top.indices[0]))
                    if inp[-1]==tok.eos_token_id:break
                pp=max(pp,storage()+draft.peak)
                del draft
        psec=time.perf_counter()-ts
        emitted,logits,s=engine.verify(inp,pairs if blocks==0 else None)
        if blocks==0:del pairs
        ts=time.perf_counter();capture=sum(B(x) for x in engine.current_inputs.values())
        compact.append({i:x[:,:len(emitted)] for i,x in engine.current_inputs.items()})
        engine.current_inputs={}
        vsec=s["seconds"]+time.perf_counter()-ts;vp=s["peak"]+compact.size()+capture
        blocks+=1;guesses+=len(inp)-1;accepted+=len(emitted)-1;emitted_total+=len(emitted)
        dt+=psec;vt+=vsec;draft_peak=max(draft_peak,pp);verify_peak=max(verify_peak,vp);peak=max(peak,pp,vp)
        maxfraction=max(maxfraction,storage()/(raw*len(engine.tape)/n0))
        controller.update(len(inp)-1,len(emitted),psec,vsec,float(np.median(hist_times)))
        trace.append(dict(block=blocks,proposed=len(inp)-1,emitted=len(emitted),draft_seconds=psec,verify_seconds=vsec,draft_peak=pp,verify_peak=vp,width_next=controller.width))
        for j,y in enumerate(emitted):
            bitwise &= torch.equal(logits[j],ref_logits[exact]);err=max(err,float((logits[j]-ref_logits[exact]).abs().max()))
            if y!=ref[exact]:failure=True;break
            exact+=1
        t=emitted[-1]
        if failure:break
        if blocks==1 or blocks%8==0:print("PROGRESS "+json.dumps(dict(case=case,problem=problem,exact=exact,blocks=blocks)),flush=True)
    dense=float(np.mean(times))
    result=dict(case=case,problem=problem,positions=n0,original_bytes=raw,initial_persistent_bytes=initial,initial_ratio=raw/initial,max_persistent_fraction=maxfraction,budget_pass=maxfraction<=.1,peak_named_bytes=peak,draft_peak_named_bytes=draft_peak,verify_peak_named_bytes=verify_peak,peak_ratio_vs_initial_dense=raw/peak,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_prefix=exact,tested=len(ref),exact_match=exact==len(ref),bitwise_logits=bool(bitwise),max_logit_error=err,blocks=blocks,proposed_guesses=guesses,accepted_guesses=accepted,tokens_per_block=emitted_total/blocks,proposal_seconds=dt,verification_seconds=vt,seconds_per_emitted_token=(dt+vt)/emitted_total,dense_seconds_per_token=dense,slowdown=(dt+vt)/emitted_total/dense,uses_future_queries=False,trace=trace)
    with open("kv-peak-"+case+"-"+problem+".json","w") as f:json.dump(result,f,indent=2)
    print("RESULT "+json.dumps({k:v for k,v in result.items() if k!="trace"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",choices=CASES,required=True);p.add_argument("--problem",choices=prev.problems,default="algorithm");a=p.parse_args();run(a.case,a.problem)
